# Information Theory and Divergences <a id="chap_mdl-information-theory" name="chap_mdl-information-theory"></a>

## Table of Contents

- [Entropy, Cross-Entropy, and KL Divergence](#sec_mdl-information_theory)
  - [Information and Entropy](#information-and-entropy)
    - [Self-Information](#self-information)
    - [Entropy](#entropy)
    - [Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy)
    - [Maximum Entropy on a Finite Set](#maximum-entropy-on-a-finite-set)
  - [KL Divergence and Cross-Entropy](#kl-divergence-and-cross-entropy)
    - [The Kullback--Leibler Divergence](#the-kullback-leibler-divergence)
    - [Gibbs' Inequality](#gibbs-inequality)
    - [Cross-Entropy](#cross-entropy)
    - [The Chain Rule for KL Divergence](#subsec_mdl-kl-chain-rule)
  - [The Classification Loss](#the-classification-loss)
    - [The Irreducible Loss](#subsec_mdl-irreducible-loss)
    - [Proper Scoring Rules](#proper-scoring-rules)
    - [Label Smoothing](#label-smoothing)
    - [Knowledge Distillation](#subsec_mdl-distillation)
  - [Entropy and KL Divergence for Densities](#entropy-and-kl-divergence-for-densities)
    - [Differential Entropy](#subsec_mdl-differential-entropy)
    - [KL Divergence Between Gaussians](#kl-divergence-between-gaussians)
    - [Maximum Entropy and the Gaussian](#subsec_mdl-gaussian-max-entropy)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Codes, Compression, and Perplexity](#sec_mdl-coding-compression)
  - [Symbol Codes](#symbol-codes)
    - [Prefix Codes and the Kraft Inequality](#subsec_mdl-kraft)
    - [Shannon Lengths and the Entropy Bound](#shannon-lengths-and-the-entropy-bound)
    - [Mismatched Codes and Cross-Entropy](#mismatched-codes-and-cross-entropy)
  - [Stream Codes and Description Length](#stream-codes-and-description-length)
    - [Arithmetic Coding](#subsec_mdl-arithmetic-coding)
    - [A Language Model as a Compressor](#subsec_mdl-lm-compressor)
    - [Minimum Description Length](#subsec_mdl-mdl)
  - [Entropy Rate and Typical Sequences](#entropy-rate-and-typical-sequences)
    - [The Entropy Rate](#subsec_mdl-entropy-rate)
    - [Typical Sequences](#subsec_mdl-aep)
  - [Perplexity](#perplexity)
    - [Perplexity as a Branching Factor](#subsec_mdl-perplexity)
    - [The Perplexity Floor](#the-perplexity-floor)
    - [Perplexity across Tokenizers](#perplexity-across-tokenizers)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [f-Divergences](#sec_mdl-divergences-distances)
  - [The f-Divergence Family](#the-f-divergence-family)
    - [Divergences and Metrics](#sec_mdl-what-is-a-divergence)
    - [The f-Divergence Template](#sec_mdl-f-divergences)
    - [Common Divergence Functions](#common-divergence-functions)
    - [The Local Quadratic](#the-local-quadratic)
  - [Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl)
  - [Total Variation, Pinsker's Inequality, and Data Processing](#sec_mdl-tv-pinsker)
    - [Total Variation](#total-variation)
    - [Pinsker's Inequality](#pinsker-s-inequality)
    - [Data Processing](#subsec_mdl-f-div-data-processing)
  - [The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)
    - [Derivation of the Bound](#derivation-of-the-bound)
    - [The Original GAN](#the-original-gan)
    - [Limits of the Bound](#limits-of-the-bound)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Test Functions and Transport](#sec_mdl-test-functions-transport)
  - [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd)
    - [Classes of Test Functions](#classes-of-test-functions)
    - [Mean Features and Kernels](#mean-features-and-kernels)
    - [Estimation from Samples](#estimation-from-samples)
    - [The Witness](#the-witness)
  - [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport)
    - [Transport Plans](#transport-plans)
    - [Kantorovich--Rubinstein Duality](#kantorovich-rubinstein-duality)
    - [Transport on the Line](#transport-on-the-line)
    - [Entropic Regularization and Sinkhorn Iterations](#subsec_mdl-sinkhorn)
  - [Fixed Kernels and Trained Critics](#fixed-kernels-and-trained-critics)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Score-Based Comparisons](#sec_mdl-scores)
  - [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence)
    - [The Score](#the-score)
    - [The Fisher Divergence](#the-fisher-divergence)
    - [Mixing Weights of Distant Modes](#mixing-weights-of-distant-modes)
  - [Stein's Identity](#sec_mdl-stein-discrepancy)
    - [Score Matching](#score-matching)
    - [A Test for Samples](#a-test-for-samples)
  - [The Kernel Stein Discrepancy](#sec_mdl-ksd)
  - [Training Objectives and Their Divergences](#sec_mdl-divergence-objective-map)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Mutual Information](#sec_mdl-mutual-information)
  - [Measures of Dependence](#sec_mdl-mi-recap)
    - [Joint and Conditional Entropy](#joint-and-conditional-entropy)
    - [Mutual Information](#mutual-information)
    - [The Gaussian Pair](#subsec_mdl-mi-gaussian)
    - [Pointwise Mutual Information](#subsec_mdl-pmi)
    - [Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation)
  - [Processing and Prediction](#processing-and-prediction)
    - [Conditional Mutual Information and the Chain Rule](#conditional-mutual-information-and-the-chain-rule)
    - [The Data-Processing Inequality](#subsec_mdl-dpi)
    - [Fano's Inequality](#subsec_mdl-fano)
    - [The Loss Certificate](#subsec_mdl-loss-certificate)
  - [Communication and Compression](#communication-and-compression)
    - [Channel Capacity](#subsec_mdl-channel-capacity)
    - [Rate–Distortion](#subsec_mdl-rate-distortion)
  - [The Information Bottleneck](#sec_mdl-information-bottleneck)
    - [The Bottleneck Objective](#the-bottleneck-objective)
    - [The Gaussian Information Bottleneck](#subsec_mdl-gaussian-bottleneck)
    - [The Variational Information Bottleneck](#subsec_mdl-variational-bottleneck)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Estimating Mutual Information](#sec_mdl-mi-estimation)
  - [A Pair with Known Information](#a-pair-with-known-information)
  - [Nonparametric Estimation](#sec_mdl-mi-hard)
    - [Histograms](#subsec_mdl-mi-high-dim)
    - [The KSG Estimator](#subsec_mdl-ksg)
    - [KSG in High Dimension](#subsec_mdl-ksg-dimension)
    - [Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free)
    - [The Compression-Phase Debate](#subsec_mdl-compression-debate)
  - [Variational Lower Bounds](#sec_mdl-mi-variational-bounds)
    - [The Barber–Agakov Bound](#the-barberagakov-bound)
    - [The Donsker–Varadhan Bound](#the-donskervaradhan-bound)
    - [The NWJ Bound](#the-nwj-bound)
  - [InfoNCE](#sec_mdl-infonce)
    - [The Contrastive Loss](#the-contrastive-loss)
    - [The InfoNCE Bound](#the-infonce-bound)
    - [The Ceiling with an Exact Critic](#subsec_mdl-infonce-ceiling)
    - [Exact Critics Compared](#subsec_mdl-exact-critics)
    - [Training a Critic](#subsec_mdl-infonce-learned-critic)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_mdl-information-theory-further-reading)
  - [Entropy and Losses](#entropy-and-losses)
    - [Calibration after Training](#calibration-after-training)
    - [Entropy Relative to a Reference](#entropy-relative-to-a-reference)
  - [Codes and Compression](#codes-and-compression)
    - [Compression without a Model](#compression-without-a-model)
    - [Bits-Back Coding](#bits-back-coding)
    - [Description Length beyond Two-Part Codes](#description-length-beyond-two-part-codes)
    - [The Constant of a Scaling Law](#the-constant-of-a-scaling-law)
  - [Comparing Distributions](#comparing-distributions)
    - [Rényi Divergences and Privacy](#renyi-divergences-and-privacy)
    - [Information Geometry](#information-geometry)
    - [Sinkhorn Divergences and Sliced Wasserstein](#sinkhorn-divergences-and-sliced-wasserstein)
    - [Lipschitz Critics in Wasserstein GANs](#lipschitz-critics-in-wasserstein-gans)
    - [Stein Variational Gradient Descent](#stein-variational-gradient-descent)
  - [Mutual Information](#mutual-information-2)
    - [Codes That Approach Capacity](#codes-that-approach-capacity)
    - [Learned Lossy Compression](#learned-lossy-compression)
  - [Estimating Mutual Information](#estimating-mutual-information)
    - [Upper Bounds](#upper-bounds)
    - [Bias and Variance of the Bounds](#bias-and-variance-of-the-bounds)
    - [Noisy Networks and the Bottleneck View](#noisy-networks-and-the-bottleneck-view)
  - [General Information Theory Resources](#general-information-theory-resources)

Most models in this book are trained by minimizing a cross-entropy loss: it turns the informal goal of assigning high probability to observed outcomes into a smooth objective for gradient descent. Yet what does that loss number actually measure? When a language model reports 1.2 nats per character, how low could it possibly go, and what are we comparing when we replace cross-entropy with the KL penalty of a variational autoencoder or the critic of a generative adversarial network?

Claude Shannon answered these questions in 1948 while asking how efficiently a message can cross a noisy line. His measure of unpredictability, *entropy*, sets the hard floor below which no model's cross-entropy can fall ([Entropy and Cross-Entropy](08_chapter_linear-classification.md#subsec_info_theory_basics)). Three consequences run throughout deep learning. First, cross-entropy exceeds data entropy by the *KL divergence* from data to model, vanishing only when the two match. Second, a model's total loss in bits is literally a compressed file size up to two overhead bits, giving language-model perplexity ([Perplexity and Smoothing](13_chapter_recurrent-neural-networks.md#subsec_perplexity)) a direct operational meaning. Third, learned critics provide only lower bounds on divergences and shared information: in contrastive learning, identifying one partner among $N$ candidates certifies at most $\log N$ nats, and weak adversarial critics ([Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives)) can make distant distributions appear close.

The chapter unfolds in three parts. The first develops entropy and cross-entropy ([Section 37.1](#sec_mdl-information_theory)) and connects log-loss directly to lossless compression and perplexity ([Section 37.2](#sec_mdl-coding-compression)). The second addresses a critical failure of density-ratio divergences ([Section 37.3](#sec_mdl-divergences-distances)): whenever model samples fail to overlap the data, KL diverges and bounded $f$-divergences saturate with zero gradient. Comparing expectations of smooth test functions or optimal transport costs ([Section 37.4](#sec_mdl-test-functions-transport)) restores informative gradients, while matching log-density slopes ([Section 37.5](#sec_mdl-scores)) compares unnormalized models without intractable partition functions. The third part studies pairs of random variables through mutual information, data processing, Fano's inequality, and the information bottleneck ([Section 37.6](#sec_mdl-mutual-information)), culminating in sample-based estimation and InfoNCE ([Section 37.7](#sec_mdl-mi-estimation)); these final two sections are self-contained after [Section 37.1](#sec_mdl-information_theory) if you wish to save transport and scores until [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans) and [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion).

We assume familiarity with Jensen's inequality ([Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization)), conditional distributions, and maximum likelihood ([Chapter 36](33_chapter_mdl-probability-statistics.md#chap_mdl-probability-statistics)). Error-correcting codes, Kolmogorov complexity, and information geometry are surveyed in [Further Reading](#sec_mdl-information-theory-further-reading).

## Entropy, Cross-Entropy, and KL Divergence <a id="sec_mdl-information_theory" name="sec_mdl-information_theory"></a>

A loss curve is the first thing we inspect when a classifier trains, and we
quickly learn to read its shape: a falling curve is good news, while a flat one
is suspicious. The numbers on its vertical axis are harder to interpret. So far
we can explain only one of them. A freshly initialized classifier with ten
classes reports a loss of about $2.30$, a value that
[Section 4.2](09_chapter_multilayer-perceptrons.md#sec_mlp-implementation) used as a sanity check on an untrained network.
That number is $\ln 10$, the cost of naming one of ten labels when the model
still considers all ten equally likely. The other end of the curve raises deeper
questions. Is a final loss of $0.6$ good? When a curve levels off, is the
plateau a bug in training or an unavoidable property of the data? And if some of
the labels are wrong, how low can any model hope to go?

The cross-entropy loss is the average of $-\log q(y)$, which measures how
surprised the model is by the label $y$ that actually occurred. This average
splits naturally into two pieces. The first is the *entropy*: the average
surprise experienced by someone who already knows the true distribution of the
labels. Because entropy is fixed by the data themselves, no model can reduce it.
The second piece is the *Kullback--Leibler (KL) divergence*: the extra surprise
incurred by using an imperfect model instead of the truth. It is never negative,
and it vanishes only when the model matches the true distribution. A loss value
can therefore be judged only against this irreducible floor.

We already encountered two of these ideas in the previous chapter: maximum
likelihood minimizes a cross-entropy ([Cross-Entropy and the Entropy Floor](33_chapter_mdl-probability-statistics.md#subsec_mdl-nll-crossentropy)),
and the KL divergence is never negative
([Maximum Entropy](33_chapter_mdl-probability-statistics.md#subsec_mdl-max-entropy-derivation)), a result known as Gibbs'
inequality. Whereas those facts served as tools there, here they are our main
subject. We begin with a deck of cards and a four-symbol source, where entropy
simply counts yes/no questions. From there we compare pairs of distributions,
return to our classifier to find its loss floor, and finally examine what
changes when targets are softened or when outcomes are continuous real numbers.

The base of the logarithm is merely a choice of unit: base $2$ measures
information in *bits*, while base $e$ measures it in *nats*. **We work in nats
throughout**, matching the natural logarithm `log` used in numerical libraries
and in reported training losses. Bits are more convenient when counting yes/no
questions, so we mark quantities in bits with a subscript $2$, as in $H_2$ for
entropy. One bit equals $\ln 2 \approx 0.693$ nats.
[Table: Symbols of the information theory chapter](#tab_mdl-it-notation) collects the symbols used across this chapter.

Symbols of the information theory chapter. The binary entropy $H_b(p)$ is a function of a number, not of a random variable. The mutual information $I(X;Y)$ and the last five rows are defined in later sections.

<a id="tab_mdl-it-notation" name="tab_mdl-it-notation"></a>

| Symbol | Meaning | Unit |
|:--|:--|:--|
| $I(x) = -\log p(x)$ | self-information (surprisal) of the outcome $x$ (by convention the letter is shared with the mutual information $I(X;Y)$) | nats |
| $H(X)$, $H(P)$ | entropy of a discrete random variable or distribution; a subscript $2$, as in $H_2$ and $\textrm{CE}_2$, marks bits | nats |
| $H_b(p)$ | binary entropy of a coin with heads probability $p$ | nats |
| $h(X)$ | differential entropy of a continuous random variable | nats, depends on the units of $X$ |
| $D_{\textrm{KL}}(P \Vert Q)$ | KL divergence from $P$ to $Q$ | nats |
| $\textrm{CE}(P, Q)$ | cross-entropy from $P$ to $Q$ | nats |
| $k$ | number of classes (size of the set of outcomes) | |
| $n$ | number of examples, or of symbols in a message; the dimension in $\mathbb{R}^n$ | |
| $\mathbf{p}$, $\mathbf{q}$ | probability vectors on $k$ classes (truth, model) | |
| $\mathbf{z}$ | logits, with $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |
| $\epsilon$ | label-smoothing mass (in later sections, a noise variable) | |
| $\tau$ | temperature | |
| $\rho$ | label-noise rate: the probability that a recorded label is not the clean class | |
| $H(X \mid Y)$, $I(X;Y)$ | conditional entropy, mutual information | nats |
| $D_f(P \Vert Q)$ | f-divergence with divergence function $f$ | |
| $T$ | critic: a function whose averages under two distributions bound a divergence | |
| $g$ | test function of an integral probability metric | |
| $\gamma$ | coupling (transport plan) of two distributions | |
| $N$ | number of points in each of two samples that are compared; number of candidates in a contrastive batch | |

<a id="information-theory-imports" name="information-theory-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Information and Entropy <a id="information-and-entropy" name="information-and-entropy"></a>

#### Self-Information <a id="self-information" name="self-information"></a>

Consider four reports about a freshly shuffled deck of cards. "I see a card"
conveys nothing, because the event is certain. "I see a heart" narrows the
outcome to one of four equally likely suits, "It is the three of spades" singles
out one of $52$ equally likely cards, and reporting the order of the entire deck
identifies one of $52!$ possible orderings. The less probable an event is, the
more we learn by observing it. Shannon (Shannon, 1948) quantified this
idea with the *self-information* of an outcome $x$ that occurs with probability
$p(x)$,

$$
I(x) = -\log p(x).
$$

This quantity is also called the *surprisal* of the outcome, the term used in
[Entropy and Cross-Entropy](08_chapter_linear-classification.md#subsec_info_theory_basics): the less we expected an outcome, the more
it surprises us. Importantly, the surprise belongs to whoever assigned the
probability, so a confidently wrong model finds ordinary events deeply
surprising. A certain event carries zero information, and halving an outcome's
probability adds $\ln 2$ nats (one bit) to its surprisal. The first three card
reports carry $0$, $\ln 4 \approx 1.39$, and $\ln 52 \approx 3.95$ nats. In
bits, where one bit is the information gained from a single fair coin flip, they
carry $0$, $2$, and $5.70$.

Why choose a logarithm? We want three properties: a certain event carries zero
information, rarer events carry more information, and the information of two
independent events adds up. Because independent probabilities multiply, the
third requirement reads $I(p_1 p_2) = I(p_1) + I(p_2)$. The only decreasing
functions satisfying this identity are positive multiples of $-\log p$
(Csiszar (2008); Exercise
[Uniqueness of self-information](#ex_mdl-information-theory-show-that-self-information) works through the
proof). Choosing the constant multiple simply chooses the unit.

![Self-information $I(x) = -\log p(x)$ in nats as a function of the probability $p$. Certain events ($p = 1$) carry zero information, a fair coin ($p = \tfrac{1}{2}$) carries $\ln 2 \approx 0.693$ nats, and the curve diverges as $p \to 0$.](img/mdl-it-self-info-curve.svg)

<a id="fig_mdl-self-info-curve" name="fig_mdl-self-info-curve"></a>

[Figure: Self-information $I(x) = -\log p(x)$ in nats as a function of the…](#fig_mdl-self-info-curve) plots the curve: it is decreasing and convex,
hits zero at $p = 1$, and diverges as $p \to 0$. The fourth card report, the
order of the entire deck, sits far out on this curve at $\ln 52!$. We can
compute its value via the log-gamma function, $\ln 52! = \ln \Gamma(53)$,
without ever forming the 68-digit integer $52!$.

<a id="information-theory-self-information" name="information-theory-self-information"></a>

```python
deck_order = math.lgamma(53)          # ln 52! without forming 52!
print(f'the order of the deck: {deck_order:.2f} nats '
      f'= {deck_order / math.log(2):.1f} bits')
```

Naming the order of a shuffled deck carries $156$ nats, roughly as much
information as $226$ fair coin flips.

#### Entropy <a id="entropy" name="entropy"></a>

We can compute a surprisal only after an outcome arrives. Beforehand, we can ask
how surprised we expect to be on average. Let $X$ be a discrete random variable
taking the value $x_i$ with probability $p_i$. Its *entropy* is the expected
self-information of its outcome,

$$
H(X) = -\mathbb{E}_{x \sim P}[\log p(x)] = -\sum_i p_i \log p_i,
$$

<p align="right">(37.1.1)</p>

<a id="eq_mdl-ent_def" name="eq_mdl-ent_def"></a>

with the convention $0 \log 0 = 0$, justified by continuity ($t \log t \to 0$
as $t \to 0$): an impossible outcome contributes nothing. Because the entropy
depends only on the distribution $P$ of $X$, we write $H(P)$ and $H(X)$
interchangeably.

On a finite set, entropy in bits has a concrete operational meaning: it counts
the average number of yes/no questions a good questioner needs to identify the
outcome. Take the distribution $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ on
four symbols $a, b, c, d$. We will carry this example through the section and
call it the *dyadic source*, since all of its probabilities are powers of
$\tfrac12$. A good questioner first asks "Is it $a$?", settling the matter half
the time. If not, they ask "Is it $b$?", and then "Is it $c$?", where "no"
leaves only $d$. The expected number of questions is

$$
\tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3
= 1.75,
$$

which matches the entropy in bits:
$H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bits, or $1.213$ nats. Each outcome is identified in $\log_2(1/p_i)$
questions, which is its self-information in bits.

By contrast, a questioner who ignores the probabilities asks "Is it $a$ or $b$?"
and then "Which of the two?", always needing $2$ questions. Notice that a
questioning strategy is a binary code in disguise: write $1$ for yes and $0$ for
no, and the sequence of answers that identifies an outcome becomes its codeword,
here $1$, $01$, $001$, and $000$ for $a$, $b$, $c$, and $d$. The average
question count matched the entropy here because every probability was a power of
$\tfrac12$. In the language of codes, [Section 37.2](#sec_mdl-coding-compression)
proves that the count is never far off: for any distribution on a finite set,
the best strategy needs between $H_2$ and $H_2 + 1$ questions on average.

In code, the function `entropy` masks out zero probabilities, implementing
$0 \log 0 = 0$. We will reuse it throughout the section, starting with the
dyadic source.

<a id="information-theory-definition" name="information-theory-definition"></a>

```python
def entropy(p):
    """Entropy of a probability vector, in nats (0 log 0 = 0 by masking)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))

p_dyadic = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])
h = entropy(p_dyadic)
print(f'H = {h:.3f} nats = {h / math.log(2):.2f} bits')
```

It returns the $1.75$ bits that we counted in questions.

Because $0 \le p_i \le 1$, every term $-p_i \log p_i$ is non-negative, so
$H(X) \ge 0$, with equality only for a point mass (a variable whose outcome is
certain). Notice also that entropy depends only on the list of probabilities,
not on the numerical values or names of the outcomes. A variable taking the
values $1$, $100$, $10^6$, and $10^9$ with the dyadic probabilities still has an
entropy of $1.75$ bits.

#### Joint and Conditional Entropy <a id="subsec_mdl-joint-conditional-entropy" name="subsec_mdl-joint-conditional-entropy"></a>

In machine learning, a label always comes paired with an input, and a character
comes after the text preceding it. We therefore need both the entropy of two
variables taken together and the entropy remaining in one variable once the
other is known. The first requires nothing new: a pair $(X, Y)$ with joint
probability mass function $p(x, y)$ is simply a single random variable whose
outcomes are pairs, so its *joint entropy* is
$H(X, Y) = -\mathbb{E}[\log p(X, Y)]$. The *conditional entropy* is the average
surprisal left in $Y$ once $X$ is observed,

$$
H(Y \mid X) = -\mathbb{E}[\log p(Y \mid X)] = \sum_x p(x)\, H(Y \mid X = x),
$$

where $H(Y \mid X = x)$ is the entropy of the conditional distribution
$p(\cdot \mid x)$. Because $\log p(x, y) = \log p(x) + \log p(y \mid x)$, taking
expectations on both sides yields the *chain rule* for entropy:

$$
H(X, Y) = H(X) + H(Y \mid X).
$$

<p align="right">(37.1.2)</p>

<a id="eq_mdl-entropy-chain-rule" name="eq_mdl-entropy-chain-rule"></a>

In words, the entropy of a pair is the entropy of the first variable plus the
uncertainty that remains in the second once the first is known. Applied
repeatedly, the chain rule gives
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$: the
entropy of a sequence is the sum of the entropies of its symbols, each
conditioned on all preceding symbols. A language model predicts text in this
same left-to-right order, one symbol at a time.

The questions game illustrates this identity directly. Let $X$ be the answer to
the first question, "Is it $a$?", and let $Y$ be the outcome of the dyadic
source. Because the answer is a fair coin, $H_2(X) = 1$ bit. After "yes",
nothing remains to ask ($0$ bits). After "no", the outcome is $b$, $c$, or $d$
with probabilities $(\tfrac12, \tfrac14, \tfrac14)$, whose entropy is $1.5$
bits. Averaging over the two answers gives
$H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bits. By the
chain rule, $H_2(X, Y) = 1 + 0.75 = 1.75$ bits: the first answer supplies one
bit and the remaining questions supply the rest. This sum equals $H_2(Y)$, as it
must: knowing the outcome $Y$ completely determines the answer $X$, so
$H(X \mid Y) = 0$, and the chain rule in the reverse order reads
$H(X, Y) = H(Y) + 0$.

#### Maximum Entropy on a Finite Set <a id="maximum-entropy-on-a-finite-set" name="maximum-entropy-on-a-finite-set"></a>

How large can the entropy of a variable with $k$ outcomes be? Let us start with
the smallest case, a single coin flip. A Bernoulli variable with heads
probability $p$ has the *binary entropy*

$$
H_b(p) = -p \log p - (1-p) \log(1-p),
$$

which is a function of the scalar $p$ rather than of a random variable.
[Figure: The binary entropy $H_b(p)$ in nats, symmetric about…](#fig_mdl-bernoulli-entropy) plots this curve. The entropy vanishes at
$p \in \{0, 1\}$, where the outcome is certain, and reaches its peak at the fair
coin, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nats (one bit). A biased coin with
$p = 0.1$ has $H_b(0.1) \approx 0.325$ nats, because its outcome is much easier
to guess.

![The binary entropy $H_b(p)$ in nats, symmetric about $p = \tfrac{1}{2}$, where it peaks at $\ln 2 \approx 0.693$ nats. At the deterministic endpoints $p = 0$ and $p = 1$, the outcome carries no surprise and the entropy vanishes. The curve is concave: any chord lies below it.](img/mdl-it-bernoulli-entropy.svg)

<a id="fig_mdl-bernoulli-entropy" name="fig_mdl-bernoulli-entropy"></a>

Notice that the curve is concave: the chord joining any two of its points lies
below the curve. It peaks at the uniform coin, and the same principle holds for
any finite number of outcomes. If $X$ takes at most $k$ values, then

$$
H(X) \leq \log k,
$$

with equality if and only if $X$ is uniform over all $k$ values. The uniform
distribution spreads its probability mass as evenly as possible, making the
outcome maximally hard to guess. For four outcomes, the upper bound is
$\log_2 4 = 2$ bits, which sits $0.25$ bits above the $1.75$ bits of the dyadic
source. We postpone the proof for a moment until Gibbs' inequality is in place,
at which point it takes just a single line. Since that inequality compares two
distributions, we turn to comparing distributions next.

### KL Divergence and Cross-Entropy <a id="kl-divergence-and-cross-entropy" name="kl-divergence-and-cross-entropy"></a>

#### The Kullback--Leibler Divergence <a id="the-kullback-leibler-divergence" name="the-kullback-leibler-divergence"></a>

Suppose we want to measure how badly a model $Q$ misrepresents a true
distribution $P$. Information theory answers this with the *Kullback--Leibler
(KL) divergence*, also known as *relative entropy* (Kullback & Leibler, 1951):
the average extra surprisal incurred by someone who believes $Q$ when outcomes
are actually drawn from $P$. In the questions game, the KL divergence in bits is
the average number of extra questions that a strategy designed for $Q$ needs on
outcomes drawn from $P$, up to rounding to whole questions. Let $P$ and $Q$ have
probability mass functions (or densities) $p$ and $q$. The KL divergence from
$P$ to $Q$ is

$$
D_{\textrm{KL}}(P\|Q) = \mathbb{E}_{x \sim P} \left[ \log \frac{p(x)}{q(x)} \right].
$$

<p align="right">(37.1.3)</p>

<a id="eq_mdl-kl_def" name="eq_mdl-kl_def"></a>

The quantity inside the expectation is
$\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$, which is the surprisal of
the believer in $Q$ minus the surprisal of the believer in $P$. It is positive
where $Q$ underestimates an outcome ($q(x) < p(x)$) and negative where $Q$
overestimates it. The KL divergence averages this difference under the true
distribution $P$.

Because $P$ supplies both the samples and the numerator, the definition is
asymmetric: in general, $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$.
Outcomes with $p(x) = 0$ contribute nothing, following the convention
$0 \log(0/q) = 0$. If any outcome has $p(x) > 0$ while $q(x) = 0$, however, then
$D_{\textrm{KL}}(P\|Q) = +\infty$.

A small numerical example makes the definition concrete, and we will carry it
through the rest of the section. Let $P = (0.6, 0.3, 0.1)$ be the truth and
$Q = (0.2, 0.5, 0.3)$ a model on three outcomes. Then

$$
D_{\textrm{KL}}(P\|Q)
= 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3}
= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
$$

whereas the reverse direction gives $D_{\textrm{KL}}(Q\|P) = 0.365$ nats. In
bits, the two directions are $0.571$ and $0.527$. Not only do they differ, but
the first value tells us that a questioner who believes $Q$ asks $0.57$ more
questions per outcome than necessary, averaged over long runs of outcomes drawn
from $P$.

Here is the discrete KL divergence in code, implementing $0 \log 0 = 0$ by
masking out the zero probabilities of $P$, just as we did in `entropy`. We
evaluate it on our running pair in both directions, as well as on a model
$Q' = (0.5, 0.5, 0)$ that declares the third outcome impossible.

<a id="information-theory-definition-2" name="information-theory-definition-2"></a>

```python
def kl_divergence(p, q):
    """KL(P || Q) for two probability vectors, in nats; inf where q = 0 < p."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    if np.any(q[m] == 0):
        return float('inf')
    return float(np.dot(p[m], np.log(p[m] / q[m])))

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
print(f'KL(P||Q) = {kl_divergence(p, q):.4f} nats, '
      f'KL(Q||P) = {kl_divergence(q, p):.4f} nats')
print(f"KL(P||Q') = {kl_divergence(p, [0.5, 0.5, 0.0])}")
```

The second line is the one to remember. The model $Q'$ assigns zero probability
to an outcome that occurs one time in ten, and its KL divergence is infinite: a
model that declares an event impossible is infinitely surprised when that event
happens.

#### Gibbs' Inequality <a id="gibbs-inequality" name="gibbs-inequality"></a>

Could the average extra surprisal ever be negative? If it could, a wrong model
would be less surprised on average than the truth itself. Gibbs' inequality
(Gibbs, 1902) rules that out: no model beats the truth on average. Because
everything that follows rests on this result, we prove it in full as a
consequence of averaging a concave function. For any concave function $f$ and any
random variable $X$ with finite mean, *Jensen's inequality* states that

$$
\mathbb{E}[f(X)] \le f(\mathbb{E}[X]).
$$

In words, averaging first and applying $f$ second yields the larger value. When
$X$ takes two values, this is simply the statement that the chord lies below the
curve in [Figure: The binary entropy $H_b(p)$ in nats, symmetric about…](#fig_mdl-bernoulli-entropy). If $f$ is strictly concave,
equality holds only when $X$ is constant with probability one
([Jensen's Inequality](32_chapter_mdl-optimization.md#subsec_mdl-jensen) proves the general case). We need Jensen's
inequality for just one function, the logarithm, which is strictly concave: the
logarithm of an average is at least the average of the logarithms.

**Proposition (Gibbs' inequality).** *For any distributions $P$ and $Q$ on
the same space,*

$$
D_{\textrm{KL}}(P\|Q) \geq 0,
$$

*with equality if and only if $P = Q$.*

**Proof.** If $q(x) = 0$ for some $x$ with $p(x) > 0$, then the divergence is
$+\infty$ and there is nothing to prove, so assume otherwise. Rewrite the
divergence as minus the average of $\log(q(x)/p(x))$ under $x \sim P$, and apply
Jensen's inequality to the logarithm:

$$
\begin{aligned}
D_{\textrm{KL}}(P\|Q)
&= -\mathbb{E}_{x\sim P}\!\left[\log\frac{q(x)}{p(x)}\right]
\geq -\log \mathbb{E}_{x\sim P}\!\left[\frac{q(x)}{p(x)}\right] \\
&= -\log \!\!\sum_{x\,:\,p(x)>0}\!\! q(x)
= -\log Q(\textrm{supp}\,P)
\geq 0.
\end{aligned}
$$

The leading minus sign flips Jensen's "at most" into "at least". The rest of the
proof happens in the second line. The expectation runs over the support of $P$,
the set of outcomes with $p(x) > 0$. The factors $p(x)$ cancel, leaving the
total $Q$-probability of that support, a number at most $1$, whose negative
logarithm is therefore non-negative. For continuous densities, the same steps
hold with integrals in place of sums. For equality to hold, both inequalities
must be tight. Because the logarithm is strictly concave, the first is an
equality only when $q(x)/p(x)$ equals a constant $c$ for $P$-almost every $x$
(that is, outside a set of $P$-probability zero), and the second requires
$Q(\textrm{supp}\,P) = 1$. Summing (or integrating) $q = c\,p$ over the support
of $P$ then forces $c = 1$, so $q = p$ (again outside a set of probability zero
for densities). $\blacksquare$

The proof rests on a single idea. Averaged over the truth, the ratio $q/p$ is at
most $1$, so its logarithm averages to at most $0$, with equality only when
$q/p$ does not vary at all (meaning $q = p$). A model incurs no extra surprisal
only when it is right.

Gibbs' inequality immediately settles the uniform upper bound we left unproved.
For any distribution $P$ on $k$ outcomes and the uniform distribution $U$ on the
same set, $D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$,
which is non-negative and vanishes only when $P = U$.

It also proves that conditioning cannot increase entropy on average. Compare the
joint distribution of a pair $(X, Y)$ with the product of its marginals. The
log-ratio is $\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$,
whose expectation under the joint distribution is $H(Y) - H(Y \mid X)$. Because
that expectation is a KL divergence,

$$
H(Y) - H(Y \mid X) = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X\, p_Y) \ge 0,
$$

with equality if and only if $X$ and $Y$ are independent. On average, knowing
$X$ never makes $Y$ more uncertain. A *particular* observation, however, can.
Suppose $Y$ is tails for certain when $X = 0$, and a fair coin when $X = 1$,
where $X = 1$ occurs one time in five. Overall, $Y$ lands heads with probability
$0.1$, so $H(Y) = H_b(0.1) \approx 0.325$ nats. Observing $X = 1$ raises our
uncertainty about $Y$ to $\ln 2 \approx 0.693$ nats, yet the conditional entropy
averages over both outcomes of $X$, giving
$H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nats, less than half of $H(Y)$.

#### Cross-Entropy <a id="cross-entropy" name="cross-entropy"></a>

Classifiers are trained with a close relative of the KL divergence. The
*cross-entropy* from $P$ to $Q$ is the average surprisal of a believer in $Q$ on
outcomes drawn from $P$,

$$
\textrm{CE}(P, Q) = -\mathbb{E}_{x \sim P} [\log q(x)].
$$

<p align="right">(37.1.4)</p>

<a id="eq_mdl-ce_def" name="eq_mdl-ce_def"></a>

Adding and subtracting $\log p(x)$ inside the expectation, which is valid
whenever $H(P)$ is finite, splits the model's surprisal into the truth's own
entropy plus the excess divergence:

$$
\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P\|Q).
$$

<p align="right">(37.1.5)</p>

<a id="eq_mdl-ce_decomp" name="eq_mdl-ce_decomp"></a>

Cross-entropy is therefore an irreducible entropy floor plus a non-negative
excess: by Gibbs' inequality, $\textrm{CE}(P, Q) \ge H(P)$, with equality if and
only if $Q = P$. For our running pair,
$\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nats
and $H(P) = 0.898$ nats; their difference, $0.396$ nats, is the KL divergence we
computed earlier. Because $H(P)$ does not depend on $Q$, minimizing the
cross-entropy with respect to $Q$ is equivalent to minimizing the KL divergence.
Maximum likelihood on discrete data does precisely this: its average negative
log-likelihood is the cross-entropy from the empirical data distribution to the
model ([Cross-Entropy and the Entropy Floor](33_chapter_mdl-probability-statistics.md#subsec_mdl-nll-crossentropy)).

[Figure: The decomposition Eq. 37.1.5 for the dyadic source…](#fig_mdl-code-length-bars) illustrates this decomposition in the
questions game for the dyadic source $P$ and the uniform model
$U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$. Asking questions adapted to $P$
takes $H_2(P) = 1.75$ questions on average. Asking two fixed questions under the
uniform strategy takes $\textrm{CE}_2(P, U) = 2$ questions, so the waste is
$D_{\textrm{KL}}(P\|U) = 0.25$ bits. Since a questioning strategy is a binary
code, these same numbers are average codeword lengths in bits per symbol. (For
this particular pair, the reverse divergence $D_{\textrm{KL}}(U\|P)$ also
happens to equal $0.25$ bits, which is why we used a different pair earlier to
show that KL divergence is asymmetric.)

![The decomposition Eq. 37.1.5 for the dyadic source $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ and the uniform model $U$, in bits. Asking questions adapted to $P$ takes $H_2(P) = 1.75$ questions on average, asking two fixed questions takes $\textrm{CE}_2(P, U) = 2.0$, and the waste is $D_{\textrm{KL}}(P\|U) = 0.25$ bits.](img/mdl-it-code-length-bars.svg)

<a id="fig_mdl-code-length-bars" name="fig_mdl-code-length-bars"></a>

#### The Chain Rule for KL Divergence <a id="subsec_mdl-kl-chain-rule" name="subsec_mdl-kl-chain-rule"></a>

Entropy splits along a pair: the surprise in $(X, Y)$ is the surprise in $X$
plus the remaining surprise in $Y$
([Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy)). The KL divergence splits the
same way, and for the same reason. Let $P_{X,Y}$ and $Q_{X,Y}$ be two joint
distributions, factored as $p(x, y) = p(x)\,p(y \mid x)$ and
$q(x, y) = q(x)\,q(y \mid x)$. The logarithm of the ratio $p(x, y)/q(x, y)$ is
then a sum of two terms, and taking expectations under $P_{X,Y}$ yields the
*chain rule* for KL divergence:

$$
D_{\textrm{KL}}(P_{X,Y}\|Q_{X,Y}) = D_{\textrm{KL}}(P_X\|Q_X) + \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(P_{Y \mid x}\|Q_{Y \mid x})\big].
$$

<p align="right">(37.1.6)</p>

<a id="eq_mdl-kl-chain" name="eq_mdl-kl-chain"></a>

A wrong model of the pair pays for its error about $X$, and then, on average,
for its error about $Y$ once $X$ is known. Note that the average runs over the
truth $P_X$, not over the model. The identity is one line of algebra, yet the
rest of the book leans on three of its consequences.

First, KL divergence adds over independent coordinates. If $X$ and $Y$ are
independent under both $P$ and $Q$, the conditional term no longer depends on
$x$, and the divergence of the pair is the sum of the two divergences. Ten
independent draws from our running pair thus separate $P$ from $Q$ by
$10 \cdot 0.396 = 3.96$ nats, which is why long samples tell two
distributions apart so much better than short ones. Second, the divergence
between two joint distributions is at least the divergence between their
marginals, because the conditional term is non-negative by Gibbs' inequality.
Throwing a variable away can only make two distributions harder to tell apart.
Latent variable models rely on this: the joint divergence over data and latents
is, up to a constant, the objective they can compute, and it exceeds the
divergence over the data alone by the conditional term, the gap of the evidence
lower bound ([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)). Third, applying the rule repeatedly to a
sequence gives

$$
D_{\textrm{KL}}(P_{X_1, \ldots, X_n}\|Q_{X_1, \ldots, X_n}) = \sum_{i=1}^n \mathbb{E}_{x_{<i} \sim P}\big[D_{\textrm{KL}}(P_{X_i \mid x_{<i}}\|Q_{X_i \mid x_{<i}})\big],
$$

so the excess loss of an autoregressive model on a whole sequence is the sum
of its excess losses at the individual steps. Predicting each next token well
is therefore the same task as modeling the entire sequence well, and
[Perplexity as a Branching Factor](#subsec_mdl-perplexity) uses this decomposition to bound the loss of
every language model from below.

### The Classification Loss <a id="the-classification-loss" name="the-classification-loss"></a>

In a $k$-class classification problem, the target for a single example is the
one-hot distribution placing all its mass on the recorded label $y$, while the
model outputs a predicted distribution $\mathbf{q} = (q_1, \ldots, q_k)$. The
cross-entropy [Eq. 37.1.4](#eq_mdl-ce_def) between them collapses to a single term,
$-\log q_y$, which is simply the model's surprisal at the observed label.
Averaged over $n$ examples with labels $y_i$ and predictions $\mathbf{q}_i$,
this gives the *cross-entropy loss*

$$
\textrm{CE} = -\frac{1}{n} \sum_{i=1}^n \log q_{i, y_i},
$$

measured in nats. Deep learning frameworks compute this loss directly from the
*logits* $\mathbf{z}$, the unnormalized scores whose softmax is $\mathbf{q}$.
They apply a numerically stable log-softmax internally, because forming the
probabilities first can overflow for large logits and underflow to $\log 0$ for
very negative ones ([A Stable Cross-Entropy Loss](08_chapter_linear-classification.md#subsec_softmax-implementation-revisited);
[Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization.md#subsec_mdl-stable-softmax) derives the stable form). In the
subsections that follow, we unpack what this loss tells us about noise in the
data, probability calibration, and softened targets.

#### The Irreducible Loss <a id="subsec_mdl-irreducible-loss" name="subsec_mdl-irreducible-loss"></a>

At the start of the section, we asked how low the loss can go when some labels
are wrong. On a fixed training set, the answer is uninformative: a network large
enough to memorize the dataset can fit every recorded label, the wrong ones
included, and drive the training loss toward zero. The question has real content
only on fresh examples that the model has not seen, and there the one-hot target
is not the full truth. In real data, the label is rarely a deterministic
function of the input: the same image may receive different labels due to
genuine ambiguity or annotation errors. The truth for an input $\mathbf{x}$ is
the conditional distribution from which its label is drawn, and the recorded
label is a single sample from it.

Suppose the input $\mathbf{x}$ and label $y \in \{1, \ldots, k\}$ follow a joint
distribution, where $p(\cdot \mid \mathbf{x})$ is the true conditional
distribution of the label and $q(\cdot \mid \mathbf{x})$ is any model's
prediction. As the number of fresh examples grows, their average loss converges
to its expectation over $(\mathbf{x}, y)$, which we call the *population loss*.
No model can push this population loss below the average entropy of the label
given the input.

**Proposition (the irreducible classification loss).** *The population
cross-entropy loss of any model satisfies*

$$
\begin{aligned}
\mathbb{E}_{(\mathbf{x}, y)}\big[-\log q(y \mid \mathbf{x})\big]
&= \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big]
+ \mathbb{E}_{\mathbf{x}}\big[D_{\textrm{KL}}\big(p(\cdot \mid \mathbf{x}) \,\|\, q(\cdot \mid \mathbf{x})\big)\big] \\
&\ge \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big],
\end{aligned}
$$

<p align="right">(37.1.7)</p>

<a id="eq_mdl-irreducible-loss" name="eq_mdl-irreducible-loss"></a>

*with equality if and only if $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ for almost every $\mathbf{x}$ (that is, for all inputs outside a
set of probability zero).*

**Proof.** Condition on $\mathbf{x}$. The inner expectation over $y$ is the
cross-entropy $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$,
so the decomposition [Eq. 37.1.5](#eq_mdl-ce_decomp) applies pointwise at every
$\mathbf{x}$ (all entropies are finite, at most $\log k$). Taking the outer
expectation over $\mathbf{x}$ gives the identity. By Gibbs' inequality, every
KL term is non-negative, and an average of non-negative terms vanishes if and
only if almost all of them are zero. $\blacksquare$

This floor is the conditional entropy of the label given the input
([Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy)). It is an intrinsic property of
the data: no architecture, extra training data, or longer training schedule can
lower it. Of all the results in this section, this is the one to keep in mind
whenever you read a loss curve. Three cases illustrate what it implies:

* A model that predicts the uniform distribution suffers a cross-entropy of
  $\ln k$ on every input regardless of the labels, giving the familiar $2.30$
  nats for $k = 10$.
* When the label is a deterministic function of the input, every
  $H(p(\cdot \mid \mathbf{x}))$ is zero, and a perfect model achieves a loss of
  $0$.
* Under symmetric label noise, the clean class is determined by the input, while
  the recorded label matches the clean class with probability $1 - \rho$ and
  each of the remaining $k - 1$ classes with probability $\rho/(k-1)$. At every
  input, the conditional entropy is
  $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$.
  For $\rho = 0.1$ and $k = 10$, this floor is $0.325 + 0.220 = 0.545$ nats. As
  long as $1 - \rho > \rho/(k-1)$, predicting the clean class remains optimal,
  so the highest achievable accuracy is $1 - \rho$ (here $90\%$).

Before running the next cell, pause and guess the loss of a confident predictor
that assigns probability $0.99$ to the clean class in this noisy setting. It is
right nine times out of ten, and nearly certain every time. The code compares it
against the uniform predictor and the *Bayes predictor*, which reports the true
conditional distribution $q = p$.

<a id="mdl-information-theory-the-irreducible-loss" name="mdl-information-theory-the-irreducible-loss"></a>

```python
k, rho = 10, 0.1
p_noisy = np.array([1 - rho] + [rho / (k - 1)] * (k - 1))  # clean class first
predictors = {'uniform': np.full(k, 1 / k),
              'confident 0.99': np.array([0.99] + [0.01 / (k - 1)] * (k - 1)),
              'Bayes q = p': p_noisy}
print(f'floor = H(p) = {entropy(p_noisy):.3f} nats')
for name, q_hat in predictors.items():
    ce = float(-np.dot(p_noisy, np.log(q_hat)))
    print(f'{name:15s} CE = {ce:.3f} nats')
```

The overconfident predictor suffers a loss of $0.689$, well above the floor:
every flipped label catches it by surprise, and its high confidence costs far
more on the tenth of labels that are flipped than it gains on the rest. Only the
Bayes predictor reaches the floor.

We can now answer the question from the opening: is a final loss of $0.6$ good?
On clean labels, where the floor is zero, $0.6$ still leaves plenty of room for
a better model. On these noisy labels, however, it sits within $0.06$ nats of
the floor and leaves almost none. A plateau at the floor is simply a property of
the data; only a plateau above the floor points to a limitation of the model or
its training. Bear in mind that all of this applies to fresh data. On a
held-out split, a loss *below* the floor cannot come from a better model, and
Exercise [The label-noise floor](#ex_mdl-information-theory-label-noise-floor) asks what it
signals instead.

So far we derived the loss floor for a single penalty ($-\log q_y$), for
unmodified one-hot labels, and for countable outcomes. In the remainder of this
section we relax each of these three assumptions in turn, examining other
penalties, softened targets, and continuous real-valued outcomes.

#### Proper Scoring Rules <a id="proper-scoring-rules" name="proper-scoring-rules"></a>

The loss floor is achieved only by the true conditional probabilities, which is
just the property we want if we intend to interpret a classifier's outputs as
probabilities. Decision theory gives this property a name. A *scoring rule*
assigns a penalty $S(\mathbf{q}, y)$ for reporting the probability vector
$\mathbf{q}$ when class $y$ actually occurs. The rule is *proper* if truthful
reporting is optimal: when labels follow $\mathbf{p}$, the expected
penalty $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ is minimized by
reporting $\mathbf{q} = \mathbf{p}$. It is *strictly proper* if this truthful
report is the unique minimizer. The cross-entropy loss is the *log score*
$S(\mathbf{q}, y) = -\log q_y$, and Gibbs' inequality shows that it is strictly
proper: its expected penalty is $\textrm{CE}(\mathbf{p}, \mathbf{q})$, which is
uniquely minimized at $\mathbf{q} = \mathbf{p}$.

Consequently, at the population optimum over a model class rich enough to
contain the truth, a classifier trained with cross-entropy outputs the true
conditional probabilities. In particular, its predictions are *calibrated*:
among all inputs for which the model predicts probability $0.8$ for a given
class, that class actually occurs $80\%$ of the time. (A finite training set or
a restricted model class can still leave a trained network miscalibrated in
practice.)

The log score is not the only strictly proper scoring rule. The *Brier score*,
$S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, is strictly proper as
well, and unlike the log score it imposes a bounded penalty on confident errors
where $-\log q_y$ diverges (Gneiting & Raftery, 2007). Exercise
[Other scoring rules](#ex_mdl-information-theory-scoring-rule-is-strictly) computes its excess
penalty and examines a seemingly reasonable rule that turns out to be improper.

#### Label Smoothing <a id="label-smoothing" name="label-smoothing"></a>

Until now, our training target has been the one-hot label. Replacing it with a
softer target changes both what the loss asks of the logits and where its floor
lies, and there is a practical reason to do so. One-hot targets demand something
a softmax layer cannot actually produce: assigning probability $1$ to the true
class requires its logit to be infinitely larger than all the others. As a
result, the loss has no finite minimizer, and gradient descent keeps pushing the
logits further apart for as long as training runs. *Label smoothing*
(Szegedy et al., 2016) fixes this by mixing the one-hot target
$\mathbf{e}_y$ with a fraction $\epsilon$ of the uniform distribution over all
$k$ classes:

$$
\mathbf{p}^\epsilon = (1 - \epsilon)\, \mathbf{e}_y + \frac{\epsilon}{k}\, \mathbf{1}.
$$

<p align="right">(37.1.8)</p>

<a id="eq_mdl-label-smoothing-target" name="eq_mdl-label-smoothing-target"></a>

Under this target, the true class receives probability $1 - \epsilon +
\epsilon/k$ and every other class receives $\epsilon/k$. The training objective
is the ordinary cross-entropy $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$
against this smoothed target (the same loss used in
[Section 7.6](12_chapter_convolutional-modern.md#sec_training_recipes)). It is minimized at
$\mathbf{q} = \mathbf{p}^\epsilon$, which a softmax achieves with a finite gap
between the logit of the true class and each competing logit:

$$
z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k}
= \log\!\Big(1 + \frac{k(1-\epsilon)}{\epsilon}\Big).
$$

For $k = 10$ classes and $\epsilon = 0.1$, this optimal logit gap is
$\ln 91 \approx 4.51$, and the loss at the optimum equals the entropy of the
smoothed target, $H(\mathbf{p}^\epsilon) = 0.500$ nats.

It is instructive to see how quickly the logits drift without smoothing.
Consider a single example whose logits start at zero, updated by gradient
descent with step size $1$. The gradient of the cross-entropy with respect to
the logits is $\mathbf{q} - \mathbf{p}^\epsilon$. With a one-hot target, all
wrong classes stay tied, and each step widens the gap $g$ between the true
class and the rest by $(1 - q_y) + q_j = k/(e^g + k - 1)$, which is
approximately $k e^{-g}$ once $g$ is large. Incrementing $g$ by $k e^{-g}$
multiplies $e^g$ by $e^{k e^{-g}} \approx 1 + k e^{-g}$, thereby adding roughly
$k$ to $e^g$ on each step. After $t$ steps we therefore expect $e^g \approx kt$,
or $g \approx \ln(kt)$. The gap never stops growing, though its growth is
logarithmic: ten times as many steps add only $\ln 10 \approx 2.30$. After
$10{,}000$ steps, we expect $g \approx \ln 10^5 \approx 11.51$. The next cell
runs this gradient descent both without and with smoothing.

<a id="information-theory-label-smoothing" name="information-theory-label-smoothing"></a>

```python
k, checkpoints = 10, (10, 100, 1000, 10000)
for eps in (0.0, 0.1):
    p_eps = np.full(k, eps / k)
    p_eps[0] += 1 - eps                   # the true class first
    z = np.zeros(k)                       # the logits of one example
    for step in range(1, checkpoints[-1] + 1):
        q = np.exp(z - z.max())
        z -= q / q.sum() - p_eps          # gradient step, step size 1
        if step in checkpoints:
            log_q = z - z.max() - np.log(np.exp(z - z.max()).sum())
            print(f'eps = {eps}  step {step:5d}  gap = {z[0] - z[1]:5.2f}  '
                  f'loss = {-p_eps @ log_q:.4f}')
print(f'optimum for eps = 0.1: gap = ln 91 = {math.log(91):.2f}, '
      f'loss = H(p_eps) = {entropy(p_eps):.4f}')
```

With one-hot targets, the logit gap reaches $4.29$, $6.87$, $9.21$, and $11.51$.
Our approximation $\ln(kt)$ predicts $4.61$, $6.91$, $9.21$, and $11.51$: the
actual gap starts slightly below the estimate (where $k e^{-g}$ is still rough)
and agrees to two decimal places from $1{,}000$ steps onward. Meanwhile, the
loss keeps inching downward without ever reaching zero. In a neural network
large enough to fit its training set, this unbounded drift manifests as weights
that keep growing and predicted probabilities near $1$ on every training
example, mislabeled ones included. With $\epsilon = 0.1$, by contrast, the gap
settles at $4.51$ by step $100$ and stays there, while the loss comes to rest at
$0.500$.

Training now has a finite optimum, though a smoothed model must be interpreted
with care. Even when it predicts the smoothed target without error, its training
loss plateaus at $H(\mathbf{p}^\epsilon)$ rather than zero. Moreover, its
outputs are no longer the true conditional probabilities: no class can receive
probability greater than $1 - \epsilon + \epsilon/k$ (here $0.91$). In practice,
$\epsilon = 0.1$ is the standard choice, and the training recipe of
[Section 7.6](12_chapter_convolutional-modern.md#sec_training_recipes) adopts it. Exercise
[Label smoothing on ambiguous inputs](#ex_mdl-information-theory-label-smoothing) explores what label smoothing
does to the logits of the incorrect classes.

#### Knowledge Distillation <a id="subsec_mdl-distillation" name="subsec_mdl-distillation"></a>

Soft targets can also come from another trained model. *Knowledge distillation*
(Hinton et al., 2015) trains a compact *student* network to imitate a
larger *teacher* network. Instead of training on a one-hot label, the
student trains on the teacher's full probability distribution over classes. The
fact that a handwritten "2" resembles a "7" much more than it resembles a "0" is
information a one-hot label discards; it lives in the teacher's logits for the
wrong classes. (Exercise [Label smoothing on ambiguous inputs](#ex_mdl-information-theory-label-smoothing)
asks why a teacher trained with label smoothing passes on less of this
information.)

As with any fixed target distribution, the loss is minimized when the student
reproduces the target itself, so the decomposition [Eq. 37.1.5](#eq_mdl-ce_decomp)
adds nothing new here. What does call for explanation is the scale of the loss,
which carries a factor that looks arbitrary at first glance.

Because a well-trained teacher's softmax outputs are nearly one-hot, the
probabilities it assigns to wrong classes are usually too tiny to exert much
pull on the student. We therefore *soften* both distributions first by dividing
the logits by a *temperature* $\tau > 0$ before applying the softmax:

$$
p_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{tea}}/\tau)_j, \qquad
q_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{stu}}/\tau)_j.
$$

Setting $\tau > 1$ compresses the gaps between logits and shifts probability
mass toward the wrong classes. The distillation loss is the KL divergence
between these softened distributions, multiplied by $\tau^2$:

$$
\mathcal{L}_{\textrm{distill}}
= \tau^2\, D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big).
$$

<p align="right">(37.1.9)</p>

<a id="eq_mdl-distill-loss" name="eq_mdl-distill-loss"></a>

This loss vanishes if and only if the student matches the softened teacher. To
see why the factor $\tau^2$ is needed, let us differentiate the unscaled KL term
with respect to a student logit. Only the cross-entropy part
$-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ depends on the student, and the
derivative of a log-softmax at temperature $\tau$ is the familiar
softmax-minus-target expression scaled by $1/\tau$:

$$
\frac{\partial}{\partial z^{\textrm{stu}}_j}
D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)}\big)
= \frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big).
$$

Each student logit is thus nudged by the difference between the student's and
teacher's softened probabilities for that class, divided by $\tau$.

At high temperatures, that probability difference shrinks too. Subtracting the
mean logit $\bar z$ leaves the softmax unchanged, and for large $\tau$ we can
expand $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ to first order.
Because the centered deviations $z_j - \bar z$ sum to zero, the softmax
denominator is approximately $k$, giving
$\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$.
Consequently, $q_j^{(\tau)} - p_j^{(\tau)}$ shrinks like $1/\tau$, and the
unscaled gradient shrinks like $1/\tau^2$:

$$
\frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big)
\;\approx\; \frac{1}{k\,\tau^2}\Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
- \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big).
$$

Multiplying the loss by $\tau^2$ cancels this decay and keeps the gradient
magnitude roughly constant as $\tau$ varies. That stability is essential in
practice because the distillation loss is rarely used in isolation: it is
typically added, with a fixed weight, to the standard cross-entropy loss on the
hard labels. Without the $\tau^2$ factor, tuning $\tau$ would inadvertently
change the relative weight of the two losses. With it, the temperature controls
only how much of the teacher's small wrong-class probabilities the student sees.

Let us verify this scaling numerically using teacher logits $(5, 2, -1)$ and
student logits $(3, 3, 0)$. Both vectors have mean $2$, so $\tau^2$ times the
gradient should converge to
$\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$, which has
norm $0.816$. In the cell below, we use automatic differentiation to compute the
gradient of the unscaled KL term across five temperatures and compare its norm
before and after multiplying by $\tau^2$.

<a id="information-theory-distillation" name="information-theory-distillation"></a>

```python
z_tea = torch.tensor([5.0, 2.0, -1.0])
z_stu = torch.tensor([3.0, 3.0, 0.0], requires_grad=True)
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    p_tau = torch.softmax(z_tea / tau, 0)
    kl = (p_tau * (torch.log(p_tau) - torch.log_softmax(z_stu / tau, 0))).sum()
    g = torch.autograd.grad(kl, z_stu)[0].numpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = limit.detach().numpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

Without the $\tau^2$ factor, the gradient collapses: its norm drops from $0.64$
at $\tau = 1$ to $0.0021$ at $\tau = 20$, roughly three hundred times smaller,
and the final doubling of $\tau$ divides it by about four, just as $1/\tau^2$
predicts. With the factor included, the norm stays between $0.64$ and $0.92$. It
slightly overshoots the asymptotic limit $0.816$, peaks near $\tau = 5$, and
then settles back slowly at a rate of order $1/\tau$ (still reading $0.854$ at
$\tau = 20$). Notice also that at $\tau = 1$ the loss reduces to the ordinary KL
divergence, and for a one-hot teacher (whose entropy is zero) it becomes the
ordinary cross-entropy loss, so standard supervised training is a special case.

### Entropy and KL Divergence for Densities <a id="entropy-and-kl-divergence-for-densities" name="entropy-and-kl-divergence-for-densities"></a>

So far every outcome has been discrete and countable. A regression target, by
contrast, is a real number described by a probability density, so sums become
integrals. The KL divergence survives this transition intact, whereas entropy
does not: continuous entropy can become negative and depends on the units in
which the variable is measured. Consequently, the negative log-likelihood loss
of a continuous model can fall below zero, and its floor shifts whenever we
rescale the data. What retains its absolute meaning is the excess above the
floor, and with it the difference in loss between any two models evaluated on
the same data. (On a first reading, you may skip these three subsections and
resume at the final paragraph of the section.)

#### Differential Entropy <a id="subsec_mdl-differential-entropy" name="subsec_mdl-differential-entropy"></a>

For a continuous random variable $X$ with density $p$, replacing the sum in the
discrete entropy with an integral gives the *differential entropy*:

$$
h(X) = -\int p(x) \log p(x) \,dx.
$$

<p align="right">(37.1.10)</p>

<a id="eq_mdl-diff-ent-def" name="eq_mdl-diff-ent-def"></a>

This is the expected negative log-density, and density values are not
probabilities: they carry units of $1/x$ and can easily exceed $1$. We use a
lowercase $h$ to distinguish differential entropy from the discrete $H$, because
the two behave quite differently.

The simplest example already shows why. The uniform density on $[0, a]$ equals
$1/a$ throughout the interval, so
$h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$. When $a = \tfrac12$, this
gives $-\ln 2 \approx -0.693$ nats, a negative entropy that no discrete
distribution can ever have. Worse yet, measuring the very same length in
centimetres instead of metres multiplies $a$ by $100$ and adds
$\ln 100 \approx 4.61$ nats to $h$, even though the underlying uncertainty has
not changed at all.

The same kind of shift happens under any smooth change of variables. If
$y = g(x)$ is invertible with derivative $g'$, then the density of $Y$ at $g(x)$
is $p_X(x)/\lvert g'(x)\rvert$, and therefore

$$
h(Y) = h(X) + \mathbb{E}\big[\log\lvert g'(X)\rvert\big].
$$

For a random vector $\mathbf{x} \in \mathbb{R}^n$, both the definition and this
transformation rule keep the exact same form, with an integral over
$\mathbb{R}^n$ and the Jacobian determinant
$\lvert\det \partial g/\partial \mathbf{x}\rvert$ replacing $\lvert g'\rvert$.
Stretching a variable increases its differential entropy, while compressing it
drives the entropy down without bound. As we will derive in
[Maximum Entropy and the Gaussian](#subsec_mdl-gaussian-max-entropy), a Gaussian with standard deviation
$\sigma$ has differential entropy $h = \tfrac12 \log(2\pi e \sigma^2)$, which
turns negative as soon as $\sigma < (2\pi e)^{-1/2} \approx 0.24$.

Fortunately, the KL divergence does not share this sensitivity to units. If we
apply the same change of variables to both the data density $p$ and a model
density $q$, both are divided by the same Jacobian factor, which cancels inside
the ratio $p/q$. The KL divergence is therefore invariant to invertible
reparameterizations. For two uniform densities $p_1$ on $[0, a_1]$ and $p_2$ on
$[0, a_2]$ with $a_1 \le a_2$, for example,
$\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$: for $a_1 = \tfrac12$ and
$a_2 = 1$, this is $\ln 2 \approx 0.693$ nats whether measured in metres or in
centimetres. The cross-entropy $-\mathbb{E}_P[\log q]$ used to train a
continuous model shifts by the same constant as $h$, and since that constant
does not depend on the model, both the gradients and the minimizer remain
unchanged. Whenever $h(p)$ is finite, the decomposition
[Eq. 37.1.5](#eq_mdl-ce_decomp) still holds with $h$ in place of $H$, so maximum
likelihood for densities minimizes $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$
at the population level.

Note also that differential entropy is not simply the limit of discrete entropy
under fine binning. Partition the real line into cells of width $\Delta$, and
let $X_\Delta$ record which cell contains $X$. For a point $x_i$ inside cell
$i$, $P(X_\Delta = i) \approx p(x_i)\Delta$, and

$$
H(X_\Delta) + \log \Delta \to h(X) \quad \textrm{as } \Delta \to 0
$$

whenever $p$ is regular enough for the Riemann sums to converge to the integrals
(for instance, when $p$ is continuous and both $p$ and $p \log p$ are
Riemann-integrable). The discrete entropy $H(X_\Delta)$ itself diverges like
$\log(1/\Delta)$, because a finer grid always demands more yes/no questions,
and $h(X)$ is the finite offset that remains after subtracting that growth. For
the uniform
density on $[0, 1]$ with $\Delta = \tfrac18$, all eight cells are equally
likely, so $H_2(X_\Delta) = 3$ bits and $\log_2 \Delta = -3$, which sum to
$0 = h$. Exercise [Quantized entropy against differential entropy](#ex_mdl-information-theory-quantized-entropy) proves
this limit and tests it numerically on a Gaussian.

#### KL Divergence Between Gaussians <a id="kl-divergence-between-gaussians" name="kl-divergence-between-gaussians"></a>

When a regression model predicts a real number along with its uncertainty, it
most often outputs a Gaussian: a mean and a variance. Comparing such a model
with
the data, or comparing two Gaussian models against each other, requires the KL
divergence between two Gaussians, which has a clean closed form. For
$P = \mathcal{N}(\mu_1, \sigma_1^2)$ and $Q = \mathcal{N}(\mu_2, \sigma_2^2)$,

$$
D_{\textrm{KL}}\!\left(\mathcal{N}(\mu_1,\sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2,\sigma_2^2)\right)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$

<p align="right">(37.1.11)</p>

<a id="eq_mdl-gaussian_kl" name="eq_mdl-gaussian_kl"></a>

The formula combines a log ratio of standard deviations with the variance and
squared mean error of $P$, both measured relative to the model's variance
$\sigma_2^2$. As Gibbs' inequality guarantees, it is non-negative and vanishes
only when $\mu_1 = \mu_2$ and $\sigma_1 = \sigma_2$. It is also visibly
asymmetric, because $\sigma_1$ and $\sigma_2$ enter in different ways. Exercise
[Gaussian KL divergence](#ex_mdl-information-theory-gaussian-kl) derives this expression directly
from the definition.

Start with the simplest case: a unit mean shift with equal variances,
$P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(1, 1)$. Here the formula reduces to
$(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nat in either direction. Now let the
variances differ instead: take $P = \mathcal{N}(0, 1)$ and
$Q = \mathcal{N}(0, 4)$, so $\sigma_2 = 2$. Plugging in gives
$D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nats,
whereas the reverse direction gives
$D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nats, more than
$2.5$ times larger.

[Figure: Where the KL divergence between $\mathcal{N}(0,1)$ and…](#fig_mdl-kl-integrand) reveals where each divergence comes from. In both
directions, the integrand changes sign at $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$,
where the two densities cross. In panel (a), the wide model explains narrow
data: it is too surprised in the core ($|x| < 1.36$, contributing $+0.424$) and
slightly less surprised than the truth in the tails (contributing $-0.106$). In
panel (b), the narrow model must explain wide data: the core contributes
$-0.240$, while the tails, where the narrow model assigns tiny probability to
outcomes that actually occur, contribute a hefty $+1.046$.

![Where the KL divergence between $\mathcal{N}(0,1)$ and $\mathcal{N}(0,4)$ comes from. (a) The narrow distribution explained by the wide model: a positive core and slightly negative tails sum to $0.318$ nats. (b) The wide distribution explained by the narrow model: the tails, where the narrow model assigns little probability, contribute $1.05$ nats against a core of $-0.24$, for a total of $0.807$. The sign changes at $|x| = 1.36$ in both directions.](img/mdl-it-kl-integrand.svg)

<a id="fig_mdl-kl-integrand" name="fig_mdl-kl-integrand"></a>

A narrow model is far more surprised by wide data than a wide model is by narrow
data. In general, KL divergence penalizes a model severely whenever outcomes
occur that it had nearly ruled out, but stays mild when the model merely spreads
extra probability over regions where no data appear. What this asymmetry means
for fitting generative models in one direction versus the other is the subject
of [Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl).

The definition also suggests a general way to estimate a KL divergence when no
closed form exists: draw samples from $P$ and average $\log p(x) - \log q(x)$.
Because we will rely on sample-based estimates later, it is worth checking how
accurate they are on this Gaussian pair. The next cell implements both the
closed form and the Monte Carlo estimator together with its standard error.

<a id="information-theory-example-1" name="information-theory-example-1"></a>

```python
def gaussian_kl(mu1, sigma1, mu2, sigma2):
    """Closed-form KL(N(mu1, sigma1^2) || N(mu2, sigma2^2)), in nats."""
    return (math.log(sigma2 / sigma1)
            + (sigma1 ** 2 + (mu1 - mu2) ** 2) / (2 * sigma2 ** 2)
            - 0.5)

def gaussian_log_pdf(x, mu, sigma):
    """Log-density of N(mu, sigma^2) at x."""
    return (-0.5 * math.log(2 * math.pi * sigma ** 2)
            - (x - mu) ** 2 / (2 * sigma ** 2))

def mc_kl(mu1, sigma1, mu2, sigma2, n=200000):
    """Monte Carlo estimate of the same KL from n samples x ~ P, with its
    standard error."""
    x = np.random.default_rng().normal(loc=mu1, scale=sigma1, size=n)
    r = gaussian_log_pdf(x, mu1, sigma1) - gaussian_log_pdf(x, mu2, sigma2)
    return float(r.mean()), float(r.std() / math.sqrt(n))
```

For the mean shift, we can predict the estimator's accuracy in advance. The
log-ratio is $\log p(x) - \log q(x) = \tfrac12 - x$, which has variance $1$
under $P$, so the average of $n = 2 \cdot 10^5$ samples has standard error
$1/\sqrt{n} = 0.0022$.

For the pair with different variances, however, the two directions are not
equally easy to estimate. Up to sign, both average the same function,
$\ln 2 - \tfrac38 x^2$, but one samples from the narrow Gaussian while the other
samples from the wide one, where $x^2$ fluctuates four times as much. Let us
estimate all three divergences and check.

<a id="information-theory-example-2" name="information-theory-example-2"></a>

```python
pairs = {'N(0,1) || N(1,1)': (0.0, 1.0, 1.0, 1.0),
         'N(0,1) || N(0,4)': (0.0, 1.0, 0.0, 2.0),
         'N(0,4) || N(0,1)': (0.0, 2.0, 0.0, 1.0)}
print(f'{"P || Q":18s} {"closed":>7s} {"sampled":>8s} {"std err":>8s}')
for name, args in pairs.items():
    estimate, std_err = mc_kl(*args)
    print(f'{name:18s} {gaussian_kl(*args):7.4f} {estimate:8.4f} {std_err:8.4f}')
```

The standard errors come out to $0.0022$, $0.0012$, and $0.0047$, and every
estimate lands within a few standard errors of the closed form. Notice that the
direction sampling from the wide Gaussian is four times noisier than its
reverse, meaning it requires sixteen times as many samples to reach the same
accuracy. Panel (b) of [Figure: Where the KL divergence between $\mathcal{N}(0,1)$ and…](#fig_mdl-kl-integrand) explains why: most of
this divergence comes from the tails, where the log-ratio is large and samples
are sparse. We will encounter this same sampling difficulty at a much larger
scale in [Section 37.7](#sec_mdl-mi-estimation).

#### Maximum Entropy and the Gaussian <a id="subsec_mdl-gaussian-max-entropy" name="subsec_mdl-gaussian-max-entropy"></a>

On a finite set, the uniform distribution maximizes uncertainty. Which density
on the real line plays the same role? Without any constraint, none does: no
density can be uniform on all of $\mathbb{R}$, and stretching a density raises
its differential entropy without limit. Suppose instead that we fix the two
moments a Gaussian model reports, the mean $\mu$ and variance $\sigma^2$. Among
all densities with those two moments, the Gaussian has the largest differential
entropy. In this precise sense, a Gaussian noise model makes the fewest
assumptions: it commits to a mean and a variance, and to nothing else.

The proof mirrors our one-line argument for the uniform bound, with a single
twist. In the discrete case, $-\log u(x) = \log k$ was constant across all
outcomes, so every distribution $P$ had the same cross-entropy $\log k$ to the
uniform model. Here, let $\varphi$ denote the Gaussian density with mean $\mu$
and variance $\sigma^2$. Its surprisal
$-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$
is no longer constant, but it is a quadratic function of $x$, and the
expectation of a quadratic depends on $P$ solely through the two moments we
fixed. For every density $P$ with mean $\mu$ and variance $\sigma^2$,

$$
\textrm{CE}(P, \varphi)
= \tfrac{1}{2}\log(2\pi\sigma^2) + \frac{\mathbb{E}_P\big[(x-\mu)^2\big]}{2\sigma^2}
= \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{1}{2}
= \tfrac{1}{2}\log(2\pi e \sigma^2).
$$

Remarkably, the cross-entropy to $\varphi$ does not depend on which such $P$
generated the data. Setting $P = \varphi$ reduces cross-entropy to entropy, so
this constant is the Gaussian's own differential entropy, the closed form we
quoted earlier. For any other density $P$ with the same moments, the
decomposition [Eq. 37.1.5](#eq_mdl-ce_decomp) (with $h$ in place of $H$) and Gibbs'
inequality yield

$$
h(P) = \textrm{CE}(P, \varphi) - D_{\textrm{KL}}(P\|\varphi)
\leq \tfrac{1}{2}\log(2\pi e \sigma^2) = h(\mathcal{N}(\mu, \sigma^2)),
$$

<p align="right">(37.1.12)</p>

<a id="eq_mdl-gaussian-max-entropy" name="eq_mdl-gaussian-max-entropy"></a>

with equality if and only if $P = \mathcal{N}(\mu, \sigma^2)$. (If
$h(P) = -\infty$, the inequality holds trivially.) The gap in this bound,
$D_{\textrm{KL}}(P\|\varphi)$, also has a direct interpretation: it is the
excess loss incurred by the best possible Gaussian model when the data are not
Gaussian (Exercise [The excess loss of a Gaussian model](#ex_mdl-information-theory-gaussian-excess)).

The uniform and Gaussian distributions are two instances of a single principle.
Whenever a candidate density's surprisal averages to the same constant under
every distribution satisfying the constraints, that candidate maximizes entropy
among all of them. [Maximum Entropy](33_chapter_mdl-probability-statistics.md#subsec_mdl-max-entropy-derivation) establishes this
result in full generality for constraints on the expectations of arbitrary
statistics, where the maximizing distributions form an exponential family. The
geometric distribution on the non-negative integers $\{0, 1, 2, \ldots\}$ is a
third example: its surprisal is affine in the outcome, so it maximizes entropy
among all distributions on the non-negative integers with a given mean.

Let us step back and see what remains open. Earlier, the discrete model $Q'$
assigned zero probability to an outcome that actually occurred, making its KL
divergence infinite; the narrow Gaussian of [Figure: Where the KL divergence between $\mathcal{N}(0,1)$ and…](#fig_mdl-kl-integrand) came
close, accumulating most of its divergence in tails it had nearly ruled out. A
generative model that maps a few random numbers into an image places all of its
probability mass on a thin surface inside pixel space. If real data do not lie
on that exact surface, the KL divergence is infinite regardless of whether the
surface passes right next to the data or miles away.
[Section 37.3](#sec_mdl-divergences-distances) shows that every divergence built from
the density ratio $p/q$ shares this blindness, and
[Section 37.4](#sec_mdl-test-functions-transport) develops comparison measures that can
still tell near from far. A second question lies even closer at hand. Earlier we
counted yes/no questions and read them as binary codewords, but only for a
dyadic source whose surprisals were whole numbers of bits.
[Section 37.2](#sec_mdl-coding-compression) constructs codes for arbitrary sources and
asks how close a real compressor can get to the entropy.

### Summary <a id="summary" name="summary"></a>

A cross-entropy loss measures a model's average surprisal on the data. It
decomposes into the entropy of the data, which no model can lower, plus the KL
divergence from the data to the model, which by Gibbs' inequality is never
negative and vanishes only for the true distribution. Any loss value must
therefore be judged against its irreducible floor, the conditional entropy of
the label given the input, which on fresh data only the true conditional
probabilities can reach. That floor is zero when the input uniquely determines
the label, and $H_b(\rho) + \rho \log(k-1)$ under symmetric label noise at rate
$\rho$.

In bits, the entropy of a finite source equals the average number of yes/no
questions needed to identify an outcome (to within one question) and is at most
$\log_2 k$ for $k$ outcomes. Softening the targets shifts the optimum: label
smoothing creates a finite optimal logit gap with a positive loss floor, while
knowledge distillation matches a softened teacher, with the factor $\tau^2$
keeping the gradient scale steady as the temperature changes. For continuous
densities, differential entropy can be negative and shifts with the units of
measurement, whereas both the KL divergence and the minimizer of the
cross-entropy remain invariant.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-information-theory-show-that-self-information" name="ex_mdl-information-theory-show-that-self-information"></a>**Uniqueness of self-information.** ● Show that self-information is
   unique up to scale: if a strictly decreasing function $I(p)$ on $(0, 1]$
   satisfies $I(1) = 0$ and $I(p_1 p_2) = I(p_1) + I(p_2)$ for all
   $p_1, p_2 \in (0, 1]$, then $I(p) = -c \log p$ for some constant
   $c > 0$. Work with the function $g(t) = I(e^{-t})$ for $t \geq 0$.

1. <a id="ex_mdl-information-theory-label-noise-floor" name="ex_mdl-information-theory-label-noise-floor"></a>[code] **The label-noise floor.** Labels on $k$ classes are correct with
   probability $1-\rho$ and otherwise uniform over the other $k-1$ classes,
   independently of the input.
    1. Assume that the clean label is a function of the input. Show that the
       population cross-entropy of any classifier is at least
       $H_b(\rho) + \rho\log(k-1)$, that the optimal prediction is the noisy
       conditional distribution itself, and that the optimal accuracy is
       $1-\rho$ whenever $1 - \rho > \rho/(k-1)$.
    1. Evaluate the floor for $k = 10$ and $\rho = 0.05, 0.1, 0.2$.
    1. A colleague reports a validation loss of $0.40$ nats on a 10-class
       data set known to have $10\%$ such noise in every split. List
       possible explanations, and say which of them the floor rules out and
       which it does not.
    1. Train the softmax regression of [Section 3.3](08_chapter_linear-classification.md#sec_softmax_scratch) on
       Fashion-MNIST with $10\%$ of the training and test labels flipped in
       this way. Compare the test loss with $0.545$ and the test accuracy with
       $90\%$. The gap is large. Which assumption of (a) does Fashion-MNIST
       violate, what does the linear model's own error add, and how could
       you estimate the floor that does apply?

1. <a id="ex_mdl-information-theory-scoring-rule-is-strictly" name="ex_mdl-information-theory-scoring-rule-is-strictly"></a>**Other scoring rules.** A scoring rule $S(\mathbf{q}, y)$ is strictly
   proper if the expected penalty
   $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ is uniquely minimized
   at $\mathbf{q} = \mathbf{p}$. For the log score, this property is Gibbs'
   inequality.
    1. Show that the expected Brier score, with
       $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, exceeds the
       expected Brier score of the truthful report by
       $\|\mathbf{q} - \mathbf{p}\|^2$, so that the Brier score is strictly
       proper (Gneiting & Raftery, 2007).
    1. The linear score $S(\mathbf{q}, y) = -q_y$ rewards the probability
       placed on the observed class. Which report minimizes its expected
       penalty? Is the linear score proper? What does a classifier trained
       with it report for an input whose label is class $1$ with probability
       $0.6$ and class $2$ with probability $0.4$?

1. <a id="ex_mdl-information-theory-label-smoothing" name="ex_mdl-information-theory-label-smoothing"></a>**Label smoothing on ambiguous inputs.** ● Label smoothing trains with
   the target [Eq. 37.1.8](#eq_mdl-label-smoothing-target).
    1. In the training distribution, an input $\mathbf{x}$ carries the
       label $y$ with probability $p(y \mid \mathbf{x})$. Show that the
       expected smoothed loss for this input is minimized by
       $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$. How can
       $p(\cdot \mid \mathbf{x})$ be recovered from $\mathbf{q}^*$? What is
       the largest probability that the minimizer can assign to a class?
    1. For one example with logits $\mathbf{z}$ and
       $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$, the gradient of
       $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ with respect to $z_j$
       is $q_j - p^\epsilon_j$. For $\epsilon > 0$, show that all
       wrong-class logits are equal at every stationary point.
    1. With one-hot targets ($\epsilon = 0$), the gradient with respect to a
       wrong-class logit is $q_j$, and the loss has no stationary point.
       Show that gradient descent on the logits of one example still shrinks
       the gap between two wrong-class logits, and explain why this
       shrinkage stalls as $q_y \to 1$. In a network, the logits of all
       examples are computed from shared features. Which differences between
       wrong-class logits can therefore survive training with
       $\epsilon = 0$? Why does training with $\epsilon > 0$ remove them?
    1. Muller et al. (2019) observe that teachers trained
       with label smoothing produce worse students under the distillation
       loss [Eq. 37.1.9](#eq_mdl-distill-loss). Explain this observation with the
       results of (b) and (c).

1. <a id="ex_mdl-information-theory-distillation-high-temperature" name="ex_mdl-information-theory-distillation-high-temperature"></a>[code] **Distillation at high temperature.** ●
   Hinton et al. (2015) state in their Section 2.1 that, at
   high temperature, distillation reduces to matching zero-mean logits by
   squared error.
    1. Write $q_j = p_j(1 + u_j)$, so that $\sum_j p_j u_j = 0$, and expand
       $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$
       to second order to obtain

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Combine this expansion with the large-$\tau$ approximation of
       $\mathrm{softmax}(\mathbf{z}/\tau)$ in
       [Knowledge Distillation](#subsec_mdl-distillation) to show that, as $\tau \to \infty$,

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. Evaluate $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$
       for $\tau = 1, 2, 5, 10, 100$ with the logits `z_tea` $= (5, 2, -1)$
       and `z_stu` $= (3, 3, 0)$ of [Knowledge Distillation](#subsec_mdl-distillation), and
       compare it with the limit.
    1. At low temperature, which teacher logits have almost no influence on
       the loss? Hinton et al. (2015) argue that this can be an
       advantage and also a drawback. Give one argument for each side,
       based on what the teacher's own cross-entropy training does to these
       logits.

1. <a id="ex_mdl-information-theory-quantized-entropy" name="ex_mdl-information-theory-quantized-entropy"></a>[code] **Quantized entropy against differential entropy.** Let $X$ have
   density $p$, and let $X_\Delta$ record which cell
   $[i\Delta, (i+1)\Delta)$ contains $X$.
    1. Show that $H(X_\Delta) + \log \Delta \to h(X)$ as $\Delta \to 0$ when
       $p$ is continuous and $p$ and $p \log p$ are Riemann-integrable. Write
       $P(X_\Delta = i) = p(x_i)\Delta$ for some $x_i$ in the cell, by the
       mean value theorem for integrals.
    1. Check the limit by hand for the uniform density on $[0, 1]$ with
       $\Delta = \tfrac18$. What happens for a cell width that does not
       divide $1$, such as $\Delta = 0.3$?
    1. Compute $H(X_\Delta) + \log \Delta$ numerically for
       $X \sim \mathcal{N}(0, 1)$ with $\Delta = 0.5, 0.1, 0.01$, using the
       Gaussian distribution function for the cell probabilities, and compare
       it with $h = \tfrac12\log(2\pi e) \approx 1.4189$ nats. (At
       $\Delta = 0.5$ you should find $1.4292$.)
    1. Why does $H(X_\Delta)$ itself diverge as $\Delta \to 0$? A regression
       target is binned into cells of width $\Delta$ and predicted with a
       softmax classifier. Which quantity does its loss approach at best,
       and what must be added to it before it can be compared with the
       negative log-density of a continuous model?

1. <a id="ex_mdl-information-theory-gaussian-kl" name="ex_mdl-information-theory-gaussian-kl"></a>**Gaussian KL divergence.** Let $P = \mathcal{N}(\mu_1, \sigma_1^2)$.
    1. Derive the closed form [Eq. 37.1.11](#eq_mdl-gaussian_kl) by writing out
       $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ and using
       $\mathbb{E}_{x \sim P}[x] = \mu_1$ and
       $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$.
    1. Let $Q$ have mean $\mu_1 + \delta$ and standard deviation
       $\sigma_1 e^{\eta}$. Expand both $D_{\textrm{KL}}(P\|Q)$ and
       $D_{\textrm{KL}}(Q\|P)$ to second order in $\delta$ and $\eta$. At
       which order do the two directions first differ?
    1. Evaluate the second-order approximation for $P = \mathcal{N}(0, 1)$
       and $Q = \mathcal{N}(0, 4)$, and compare it with the exact values
       $0.318$ and $0.807$ nats of the two directions.

1. <a id="ex_mdl-information-theory-gaussian-excess" name="ex_mdl-information-theory-gaussian-excess"></a>**The excess loss of a Gaussian model.** A regression model reports a
   Gaussian $\mathcal{N}(m, s^2)$ for a target whose density $P$ has mean
   $\mu$, variance $\sigma^2$ and a finite differential entropy.
    1. Show that $\textrm{CE}(P, \mathcal{N}(m, s^2))$ is smallest at
       $m = \mu$ and $s^2 = \sigma^2$, and that this best Gaussian model
       exceeds the floor $h(P)$ by
       $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$, where $\varphi$ is
       the density of $\mathcal{N}(\mu, \sigma^2)$.
    1. Evaluate the excess for the uniform density on $[0, a]$, which has
       variance $a^2/12$, and for the Laplace density
       $\tfrac{1}{2b} e^{-|x|/b}$, which has variance $2b^2$ and
       differential entropy $1 + \log(2b)$. (You should find about $0.176$
       and $0.072$ nats.)
    1. Neither answer depends on the scale $a$ or $b$. Explain why without
       computing, from what [Differential Entropy](#subsec_mdl-differential-entropy) says
       about a change of units.
    1. The Gaussian has the largest entropy for a given variance, so no
       density has a higher floor. Is there also a largest excess? Consider
       densities that concentrate near the two points $\mu \pm \sigma$.
       What does your answer say about a Gaussian model for a target with
       two well-separated modes?

[Discussions](https://d2l.discourse.group/t/1104)

## Codes, Compression, and Perplexity <a id="sec_mdl-coding-compression" name="sec_mdl-coding-compression"></a>

In [Section 37.1](#sec_mdl-information_theory), we interpreted entropy and
cross-entropy as average codeword lengths, suggesting that a model reaching
a loss of $x$ bits per symbol should be able to compress a text to roughly
$x$ bits per symbol. Yet we only verified that claim for one convenient
source whose surprisals happened to be whole numbers of bits; we never
constructed a code for any other distribution. Until we actually build such
a code, the connection between log-loss and file size remains an analogy.
This section closes that gap by asking two questions: can we construct a
code whose length matches a model's log-loss, and how close do practical
compressors come to that limit?

Everyday compressors already hint at the answer. Take *The Time Machine*,
the novel from [Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence), cleaned down to 173,428
characters over a 27-symbol alphabet (the 26 lowercase letters plus space).
The general-purpose compressor `zlib`, which replaces repeated strings with
back-references and then codes symbols individually, stores the text in
$2.84$ bits per character. By contrast, a tiny counting model that predicts
each character from the three characters before it, updating its counts as
it reads, compresses the same text to $2.55$ bits per character. Better
prediction yields a shorter file, and this section explains why. Once a
code turns log-loss into file size, a loss such as the $1.2$ nats per
character from the chapter introduction becomes a concrete storage rate,
and comparing two models becomes as direct as comparing the lengths of the
files they produce.

We build toward that result in four steps. First, we ask how short
codewords can be when a receiver must parse a binary stream with no
separators between symbols. Second, we measure the penalty of forcing
every codeword to use a whole number of bits, and we build a stream code
that avoids paying that penalty on every symbol. Third, we turn to real
text, where each character depends on the past, to see how short a file can
possibly get and how the cost of learning a model enters the total length.
Finally, we connect these code lengths to perplexity, the metric language
models report on held-out text. Throughout the section we work in bits
rather than nats because codewords are binary strings; recall that $x$ bits
equal $x \ln 2$ nats.

Alongside the book's standard imports, we need `re` for text preprocessing
and `zlib` as our baseline compressor.

<a id="mdl-coding-compression-codes-compression-and-perplexity" name="mdl-coding-compression-codes-compression-and-perplexity"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-coding-compression-codes-compression-and-perplexity-1" name="mdl-coding-compression-codes-compression-and-perplexity-1"></a>

```python
import re
import zlib
```

### Symbol Codes <a id="symbol-codes" name="symbol-codes"></a>

Let us start with the simplest communication problem. A sender observes a
stream of symbols drawn independently from a distribution $P$ over $k$
outcomes and must transmit them as a single binary string with no
separators between symbols, while the receiver must recover the original
sequence unambiguously.

#### Prefix Codes and the Kraft Inequality <a id="subsec_mdl-kraft" name="subsec_mdl-kraft"></a>

In a symbol code, each outcome $i$ is assigned a binary string, its
*codeword*, of length $\ell_i$. How can the receiver tell where one codeword
ends and the next begins without a delimiter? The simplest guarantee is
that no codeword is a prefix of any other; such a code is called
*prefix-free*, or simply a *prefix code*. Telephone numbers follow the same
rule: once the digits you have dialed match a valid number, no longer
number starts with that same sequence, so the exchange immediately knows
the number is complete. For four symbols, the code $0, 10, 110, 111$ is
prefix-free, and the incoming stream `110010111` can be parsed in only one
way, as `110|0|10|111`.

![The prefix-free code $0, 10, 110, 111$ as a binary tree. Each codeword is the path from the root to a leaf (left edge $0$, right edge $1$), and no codeword passes through another. A leaf at depth $\ell$ claims a fraction $2^{-\ell}$ of the tree; here the four leaves exhaust the entire budget, $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$. The symbols $a, b, c, d$ and their probabilities belong to the dyadic source from the previous section.](img/mdl-it-kraft-tree.svg)

<a id="fig_mdl-kraft-tree" name="fig_mdl-kraft-tree"></a>

Visualizing a prefix code as a binary tree ([Figure: The prefix-free code $0, 10, 110, 111$ as a binary tree](#fig_mdl-kraft-tree))
immediately reveals the constraint on codeword lengths. A codeword of
length $\ell$ ends at a leaf of depth $\ell$ and rules out every descendant
below it, claiming a fraction $2^{-\ell}$ of the full tree. Because
different codewords cannot overlap, the fractions they claim must fit
inside a single tree, a total budget of $1$, which makes short codewords
expensive. The lengths $(1, 2, 3, 3)$ in the figure spend
$\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$, using up the entire tree.
By contrast, four codewords of length $1$ would require a budget of $2$,
which is impossible since only two binary strings of length $1$ exist. The
lengths $(1, 2, 4)$ spend $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$ and
fit comfortably with room to spare, for example as $0, 10, 1100$.

The same tree also describes a strategy for the yes/no questions game of
[Section 37.1](#sec_mdl-information_theory). Each internal node poses a binary
question, and each codeword records the sequence of answers leading to a
symbol. Taking $0$ for yes, the code $0, 10, 110, 111$ asks "Is it the
first symbol?", then "Is it the second?", then "Is it the third?". The
previous section used $1$ for yes and obtained the mirror image,
$1, 01, 001, 000$.

**Proposition (Kraft inequality).** *A prefix-free binary code with
codeword lengths $\ell_1, \ldots, \ell_k$ exists if and only if*

$$
\sum_{i=1}^k 2^{-\ell_i} \leq 1.
$$

<p align="right">(37.2.1)</p>

<a id="eq_mdl-kraft" name="eq_mdl-kraft"></a>

**Proof.** Associate each binary codeword $c$ of length $\ell$ with the
half-open interval $[0.c,\, 0.c + 2^{-\ell})$, consisting of all real
numbers in $[0, 1)$ whose binary expansion begins with $c$. For instance,
the codeword $10$ corresponds to $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$, which has width $2^{-2}$. In
[Figure: The prefix-free code $0, 10, 110, 111$ as a binary tree](#fig_mdl-kraft-tree), this interval represents the leaf for $b$
together with the entire subtree removed beneath it. Any two such *dyadic*
intervals are either nested or disjoint: if $c$ is a prefix of $c'$, every
number starting with $c'$ also starts with $c$, so the intervals are
nested; otherwise $c$ and $c'$ disagree at some position within the shorter
length, so no number can start with both and the intervals are disjoint. A
prefix-free code therefore corresponds to disjoint intervals inside
$[0, 1)$, whose total width $\sum_i 2^{-\ell_i}$ can be at most $1$.

Conversely, suppose the lengths satisfy [Eq. 37.2.1](#eq_mdl-kraft). Sort them in
nondecreasing order, $\ell_1 \leq \cdots \leq \ell_k$, and place intervals
of width $2^{-\ell_i}$ side by side starting from $0$. The $i$-th interval
begins at $s_i = \sum_{m < i} 2^{-\ell_m}$ and ends at
$s_i + 2^{-\ell_i} \leq 1$. Because every preceding length satisfies
$\ell_m \leq \ell_i$, every term $2^{-\ell_m}$ in $s_i$ is an integer
multiple of $2^{-\ell_i}$, and hence $s_i$ itself is an integer multiple of
$2^{-\ell_i}$. The $i$-th interval is therefore the dyadic interval of the
codeword given by the first $\ell_i$ binary digits of $s_i$. Since these
intervals are disjoint, the first part of the proof guarantees that no
codeword is a prefix of another. $\blacksquare$

Notably, Kraft's budget is not an artifact of insisting on prefix-free
codes. A code is called *uniquely decodable* if every concatenation of
codewords parses in only one way, even if some codewords are prefixes of
others. McMillan proved that every uniquely decodable code must still
satisfy [Eq. 37.2.1](#eq_mdl-kraft) (McMillan, 1956)
(Exercise [McMillan's theorem](#ex_mdl-coding-compression-mcmillan)). Thus any set of
codeword lengths achievable by a uniquely decodable code is already
achievable by a prefix code, so restricting our attention to prefix codes
loses nothing.

#### Shannon Lengths and the Entropy Bound <a id="shannon-lengths-and-the-entropy-bound" name="shannon-lengths-and-the-entropy-bound"></a>

Knowing the budget, we can now ask which codeword lengths minimize the
expected length $\mathbb{E}[\ell] = \sum_i p_i \ell_i$. Frequent symbols
clearly deserve shorter codewords, yet assigning a length-$1$ codeword
already consumes half of the entire Kraft budget.

To find the ideal balance, let us temporarily relax the integer constraint
and treat the lengths $\ell_i$ as real numbers. Leaving budget unspent can
never help, since shortening any codeword strictly reduces
$\mathbb{E}[\ell]$, so the optimum must satisfy $\sum_i 2^{-\ell_i} = 1$.
By Lagrange's method for equality-constrained optimization
([Constrained Optimization and Lagrange Multipliers](31_chapter_mdl-calculus.md#subsec_mdl-lagrange)), the gradient of the objective must be
proportional to the gradient of the constraint at the minimum. The
derivative of $\mathbb{E}[\ell]$ with respect to $\ell_i$ is $p_i$, while
the derivative of $\sum_i 2^{-\ell_i}$ is $-2^{-\ell_i}\ln 2$. Hence
$2^{-\ell_i} = c\, p_i$ for a single constant $c$ across all $i$. Summing
both sides over $i$ forces $c = 1$, giving the optimal real lengths and the
resulting expected length:

$$
\ell_i = \log_2 \frac{1}{p_i},
\qquad
\mathbb{E}[\ell] = \sum_i p_i \log_2 \frac{1}{p_i} = H_2(P).
$$

Each symbol's ideal length is simply its *surprisal* $\log_2(1/p_i)$, the
self-information of [Section 37.1](#sec_mdl-information_theory) measured in
bits, and the resulting expected length is the binary entropy $H_2(P)$. Of
course, actual codewords must have integer lengths. For the dyadic source
$P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, the surprisals $1, 2, 3, 3$
are already integers, so the code of [Figure: The prefix-free code $0, 10, 110, 111$ as a binary tree](#fig_mdl-kraft-tree) achieves
$\mathbb{E}[\ell] = 1.75$ bits $= H_2(P)$ with zero waste. For
$P = (0.6, 0.3, 0.1)$, the first of this chapter's running pair of
distributions, the surprisals are $0.74$, $1.74$, and $3.32$ bits.
Rounding each up to the next integer produces the *Shannon lengths*
$1, 2, 4$, the same profile that fit the binary tree with room to spare.
Its Kraft sum is $0.8125$, and its expected length is
$\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bits, compared with
$H_2(P) = 1.295$.

Even with carefully chosen integer lengths, no prefix code can beat the
entropy, and Shannon lengths never exceed it by more than one bit. Both
bounds follow from a single identity from
[Section 37.1](#sec_mdl-information_theory), the cross-entropy decomposition,
restated here in bits (where the subscript $2$ and superscript $(2)$ denote
base-$2$ logarithms). The expected log-loss of a model $Q$ on data drawn
from $P$ splits into the entropy of $P$ and the Kullback–Leibler
divergence from $P$ to $Q$:

$$
\textrm{CE}_2(P, Q) = -\sum_i p_i \log_2 q_i
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q),
\qquad D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0.
$$

<p align="right">(37.2.2)</p>

<a id="eq_mdl-ce2-decomp" name="eq_mdl-ce2-decomp"></a>

Here the nonnegativity of the KL divergence is Gibbs' inequality: no model
can achieve a lower expected log-loss than the true entropy of the source,
and equality holds only when $Q = P$. For our running pair, $P = (0.6, 0.3,
0.1)$ and $Q = (0.2, 0.5, 0.3)$, the three quantities are
$1.867 = 1.295 + 0.571$ bits (up to rounding in the last decimal place).

**Proposition (entropy bounds the code length).** *Let $P$ be a
distribution with $p_i > 0$ for all $i$ (symbols of zero probability need
no codeword). Every prefix-free binary code satisfies
$\mathbb{E}[\ell] \geq H_2(P)$, with equality if and only if
$p_i = 2^{-\ell_i}$ for every $i$. Conversely, the* Shannon code *with
lengths $\ell_i = \lceil \log_2 (1/p_i) \rceil$ is prefix-free and satisfies
$\mathbb{E}[\ell] < H_2(P) + 1$.*

**Proof.** For the lower bound, we compare the code against the probability
distribution it implicitly defines. Let $Z = \sum_i 2^{-\ell_i}$, which
satisfies $Z \leq 1$ by the Kraft inequality, and define the normalized
distribution $q_i = 2^{-\ell_i}/Z$. Solving for $\ell_i$ gives
$\ell_i = -\log_2 q_i - \log_2 Z$, and taking the expectation under $P$
yields

$$
\mathbb{E}[\ell] = \sum_i p_i \ell_i
= -\sum_i p_i \log_2 q_i - \log_2 Z
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q) - \log_2 Z
\geq H_2(P).
$$

<p align="right">(37.2.3)</p>

<a id="eq_mdl-code-length-decomp" name="eq_mdl-code-length-decomp"></a>

Both excess terms are nonnegative: $D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$
by Gibbs' inequality, and $-\log_2 Z \geq 0$ because $Z \leq 1$. Equality
requires both to vanish, meaning $Q = P$ and $Z = 1$, or equivalently
$p_i = 2^{-\ell_i}$ for all $i$. For the upper bound, the Shannon lengths
satisfy $2^{-\ell_i} \leq p_i$, so $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$;
they therefore pass Kraft's test and define a valid prefix code. Since each
ceiling adds strictly less than one bit, $\ell_i < \log_2(1/p_i) + 1$, and
averaging under $P$ gives $\mathbb{E}[\ell] < H_2(P) + 1$. $\blacksquare$

The identity [Eq. 37.2.3](#eq_mdl-code-length-decomp) is even more informative
than the bound it establishes: it shows that a prefix code can waste bits
in only two ways: by implying a distribution $Q$ that differs from $P$, or
by leaving part of its Kraft budget unspent ($Z < 1$). For our running
distribution $P$, the Shannon code wastes $1.6 - 1.295 = 0.305$ bits per
symbol, of which only $0.005$ bits come from mismatch while $0.300$ bits
come from unspent budget.

Together, the two halves of the proposition sandwich the optimal expected
length of any symbol code between $H_2(P)$ and $H_2(P) + 1$ bits. This is
precisely the bound on the expected number of yes/no questions promised in
[Section 37.1](#sec_mdl-information_theory). The entropy floor is attained only
when every probability is an exact power of $\tfrac12$.

How much of that one-bit overhead can a smarter symbol code recover?
Huffman's algorithm (Huffman, 1952) constructs an optimal prefix code
by repeatedly merging the two least probable symbols into a single combined
symbol (Exercise [Huffman codes](#ex_mdl-coding-compression-huffman)), and it is the
symbol coder used inside `zlib`. On our running $P$, Huffman's algorithm
chooses the lengths $1, 2, 2$ and averages $1.4$ bits, just $0.1$ bits above
the entropy, eliminating two-thirds of the Shannon code's waste. Yet even an
optimal symbol code faces an unavoidable wall: no codeword can be shorter
than $1$ bit, and on a highly skewed source that single-bit floor swallows
almost the entire savings.

Consider a source that emits `a` with probability $0.9$ and `b` with
probability $0.1$. Its entropy is $0.47$ bits per symbol, and each `a`
carries only $\log_2(1/0.9) = 0.15$ bits of surprisal. Still, every symbol
code must spend at least one full bit on every `a`, more than six times its
information content. If `a` occurs with probability $0.999$, the entropy
drops to $0.011$ bits per symbol, yet any symbol code still spends $1$ bit.
That "$+1$" penalty is the cost of rounding once per symbol. Coding blocks
of $n$ symbols at a time amortizes it: treating an $n$-symbol block as a
single symbol from a larger alphabet rounds up only once per block, driving
the per-symbol overhead below $1/n$. Even coding *pairs* of `a`/`b` symbols
with Huffman's algorithm immediately lowers the rate from $1$ bit down to
$0.645$ bits per original symbol.

#### Mismatched Codes and Cross-Entropy <a id="mismatched-codes-and-cross-entropy" name="mismatched-codes-and-cross-entropy"></a>

In practice, we rarely know the true data distribution $P$; instead, we
build our code from a model $Q$. The Shannon code for $Q$ assigns lengths
$\ell_i = \lceil \log_2 (1/q_i) \rceil$, which requires $q_i > 0$ for every
symbol that $P$ can emit. When this code is used on data actually generated
by $P$, its expected length satisfies

$$
\textrm{CE}_2(P, Q) \;\leq\; \mathbb{E}_P[\ell] \;<\; \textrm{CE}_2(P, Q) + 1,
$$

<p align="right">(37.2.4)</p>

<a id="eq_mdl-wrong-code-length" name="eq_mdl-wrong-code-length"></a>

because $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ holds for every
symbol $i$, and averaging under $P$ preserves both inequalities.
Cross-entropy is therefore the expected length of a code designed for the
model $Q$, up to a single bit of rounding, and by
[Eq. 37.2.2](#eq_mdl-ce2-decomp) the KL divergence is the exact penalty paid for
using $Q$ instead of the true distribution $P$.

Let us verify these bounds numerically. The cell below constructs the
Shannon code for a model `q`, evaluates its expected length under a data
distribution `p`, and reports the Kraft sum alongside the cross-entropy. We
test both sources from this section under matched and mismatched codes: the
dyadic source paired with a uniform model, and our running $P$ paired with
$Q = (0.2, 0.5, 0.3)$.

<a id="information-theory-coding" name="information-theory-coding"></a>

```python
def shannon_lengths(q):
    return [math.ceil(math.log2(1 / q_i)) for q_i in q]

def code_report(name, p, q):
    """The Shannon code built from q, used on data from p (all in bits)."""
    ells = shannon_lengths(q)
    kraft = sum(2 ** -ell for ell in ells)
    avg = sum(p_i * ell for p_i, ell in zip(p, ells))
    ce2 = -sum(p_i * math.log2(q_i) for p_i, q_i in zip(p, q))
    print(f'{name:<16} lengths {ells}  Kraft {kraft:.4f}  '
          f'E[ell] {avg:.3f}  CE2 {ce2:.3f}')

dyadic, uniform = [1/2, 1/4, 1/8, 1/8], [1/4] * 4
p, q = [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]
code_report('dyadic, own', dyadic, dyadic)
code_report('dyadic, uniform', dyadic, uniform)
code_report('P, own', p, p)
code_report('P, code from Q', p, q)
```

The two matched rows reproduce our hand calculations: here `CE2` equals
the entropy, and the expected lengths are $1.75$ and $1.6$ bits. The
mismatched rows reveal the cost of using the wrong model. Building a
Shannon code from $Q$ gives lengths $3, 1, 2$, inadvertently assigning the
longest codeword to the most frequent symbol of $P$. On data from $P$, it
averages $2.3$ bits per symbol, landing squarely inside the interval
$1.867 \leq 2.3 < 2.867$ predicted by [Eq. 37.2.4](#eq_mdl-wrong-code-length).
The uniform code assigns two bits to every symbol of the dyadic source;
nothing is rounded, so the lower bound holds with equality, and
$2.0 = 1.75 + 0.25$ bits splits cleanly into the entropy plus a KL
divergence of $0.25$ bits. Finally, the Kraft column shows how much budget
each code leaves unused: none for the dyadic source, $0.1875$ for the
Shannon code of $P$, and $0.125$ for the code built from $Q$.

Notice one subtlety: the bound [Eq. 37.2.4](#eq_mdl-wrong-code-length) applies
specifically to the Shannon code of $Q$, not to every code one might build
from $Q$. Huffman's code for $Q$ has lengths $2, 1, 2$, spends the full
Kraft budget, and averages only $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bits on
data from $P$. There is no contradiction: its implied distribution is
$(\tfrac14, \tfrac12, \tfrac14)$ rather than $Q$, and that dyadic
distribution happens to sit closer to $P$. As
[Eq. 37.2.3](#eq_mdl-code-length-decomp) showed, a code's excess length depends
only on the distribution it implies and its unspent budget; $Q$ matters
only through the codeword lengths it produces.

### Stream Codes and Description Length <a id="stream-codes-and-description-length" name="stream-codes-and-description-length"></a>

A symbol code pays a rounding penalty on every symbol. Next we build a code
that rounds only once per message, connect it directly to a language model,
and then ask how to account for the cost of describing the model itself.

#### Arithmetic Coding <a id="subsec_mdl-arithmetic-coding" name="subsec_mdl-arithmetic-coding"></a>

Coding blocks of symbols eliminates the per-symbol rounding loss, but it
runs straight into a combinatorial wall: a codebook for blocks of $100$
binary symbols would require $2^{100}$ entries, far too many to store. What
we really want is the efficiency of a block code without its lookup table: a
single codeword for the entire message, computed on the fly from the
message itself. Codes of this kind are called *stream codes*, and
*arithmetic coding* (Rissanen, 1976; Witten et al., 1987) is the
classic construction. Rather than looking up a codeword, arithmetic coding
represents the message as a subinterval of $[0, 1)$.
[Figure: Arithmetic coding of the message aaaaaaaaba under the model…](#fig_mdl-arith-intervals) illustrates the idea on the ten-symbol
message `aaaaaaaaba`, generated by our skewed source with
$q(\texttt{a}) = 0.9$ and encoded under the true model.

![Arithmetic coding of the message aaaaaaaaba under the model $q(\texttt{a}) = 0.9$. (a) Each symbol narrows the current interval to the subinterval allocated to it by the model; after ten symbols the remaining width is $w = 0.9^9 \cdot 0.1 = 0.0387$, the probability of the message. (b) The final interval is encoded by a dyadic interval lying wholly inside it. Neither dyadic interval of length $2^{-5}$ that overlaps it fits completely inside, whereas the interval of length $2^{-6}$ from $0.390625$ to $0.40625$ does. Its binary address 011001 is the codeword: six bits for a message whose surprisal is $4.69$ bits.](img/mdl-it-arith-intervals.svg)

<a id="fig_mdl-arith-intervals" name="fig_mdl-arith-intervals"></a>

The encoder maintains a current interval, initially $[0, 1)$. To encode the
next symbol $x_i$, it partitions the current interval into one slice per
possible symbol, with widths proportional to the model's conditional
probabilities $q(\cdot \mid x_{<i})$, and keeps only the slice
corresponding to the symbol that actually occurred. Each step multiplies
the interval width by the probability of the observed symbol, so after
processing $x_1, \ldots, x_n$ the final interval has width

$$
w = \prod_{i=1}^n q(x_i \mid x_{<i}),
$$

which is exactly the probability the model assigns to the whole message.
Because distinct messages of length $n$ land in disjoint intervals, any
point inside the final interval uniquely identifies the message: a decoder
that replays the same model checks which slice contains the transmitted
number, outputs the corresponding symbol, and narrows its own interval in
lockstep. The decoder also needs to know when to stop, either by knowing $n$
in advance or by including a dedicated end-of-message symbol, and we set
that framing cost aside here. All that remains is to specify a point inside
the final interval in binary, and the dyadic intervals from the Kraft proof
do this cleanly.

Any interval of width $w$ is guaranteed to contain a dyadic interval of
length $2^{-\ell}$ once we choose $\ell = \lceil \log_2(1/w) \rceil + 1$.
Why? Because this choice ensures $2^{-\ell} \leq w/2$, so the first
multiple of $2^{-\ell}$ at or above the interval's left endpoint falls
within its left half, and the dyadic interval of length $2^{-\ell}$
starting there cannot overshoot the right endpoint. Panel (b) of
[Figure: Arithmetic coding of the message aaaaaaaaba under the model…](#fig_mdl-arith-intervals) shows both cases: the dyadic intervals of
length $2^{-5}$ protrude past the edges of the final interval, whereas one
of length $2^{-6}$ fits completely inside. Since
$\ell < \log_2(1/w) + 2$, the resulting codeword length satisfies

$$
\ell \;<\; \sum_{i=1}^n \log_2 \frac{1}{q(x_i \mid x_{<i})} + 2,
$$

<p align="right">(37.2.5)</p>

<a id="eq_mdl-arith-bound" name="eq_mdl-arith-bound"></a>

meaning the message is encoded in its total surprisal under the model plus
at most two extra bits (for a known message length $n$). Rounding now
happens once for the entire message rather than once per symbol. Moreover,
codewords for different length-$n$ messages identify dyadic intervals
inside disjoint message intervals, so by the first half of the Kraft proof
they form a prefix code over messages. The entropy lower bound therefore
applies to whole messages just as it did to single symbols: no matter what
model we choose, the expected code length can never fall below the entropy
of the message.

Let us run this interval-narrowing procedure on `aaaaaaaaba` and compare
its length against the symbol-by-symbol Shannon code. The cell below tracks
the interval, extracts the binary codeword, verifies that its dyadic
interval fits inside the final interval, and prints both bit counts.

<a id="mdl-information-theory-from-symbol-codes-to-arithmetic-coding" name="mdl-information-theory-from-symbol-codes-to-arithmetic-coding"></a>

```python
msg = 'aaaaaaaaba'                    # nine a's, one b
q = {'a': 0.9, 'b': 0.1}              # an i.i.d. model of the source

lo, hi = 0.0, 1.0
for ch in msg:                        # keep the observed symbol's slice
    width = hi - lo
    if ch == 'a':                     # 'a' owns the left 90% of the interval
        hi = lo + width * q['a']
    else:                             # 'b' owns the right 10%
        lo = lo + width * q['a']

ell = math.ceil(-math.log2(hi - lo)) + 1      # codeword length
m = math.ceil(lo * 2 ** ell)                  # first multiple of 2^-ell >= lo
assert lo <= m / 2 ** ell and (m + 1) / 2 ** ell <= hi
surprisal = -math.log2(math.prod(q[ch] for ch in msg))
shannon_bits = sum(math.ceil(math.log2(1 / q[ch])) for ch in msg)
print(f'final interval [{lo:.4f}, {hi:.4f}), width {hi - lo:.4f}')
print(f'surprisal {surprisal:.2f} bits, codeword {m:0{ell}b} ({ell} bits)')
print(f'symbol-by-symbol Shannon code: {shannon_bits} bits')
```

The final width $0.0387$ matches the product $0.9^9 \cdot 0.1$ as
expected. The message has $4.69$ bits of surprisal, and arithmetic coding
stores it in $6$ bits (`011001`), whereas the symbol-by-symbol Shannon code
needs $13$ bits because it spends a full bit on each of the nine cheap
`a`'s. Because this particular string has the source's average composition
(nine `a`'s and one `b`), its surprisal equals $10\, H_2(0.9, 0.1) = 4.69$
bits; a message with two `b`'s would require more bits.

Naive floating-point narrowing only works for short messages. Since the
width shrinks by a factor $q$ at every step, after roughly a hundred
symbols the two endpoints become indistinguishable within the $53$-bit
significand of a double-precision float
(Exercise [Exact arithmetic coding](#ex_mdl-information-theory-exact-arithmetic-coding)).
Practical arithmetic coders solve this using fixed-width integer arithmetic
and emit leading bits as soon as both endpoints agree on them, keeping the
working interval rescaled to full precision
(Witten et al., 1987). With rescaling, a message can be
arbitrarily long and the two-bit overhead vanishes per symbol: a text of
$n$ symbols is stored in $n$ times the model's average log-loss in bits.

#### A Language Model as a Compressor <a id="subsec_mdl-lm-compressor" name="subsec_mdl-lm-compressor"></a>

Nothing in arithmetic coding assumed that symbols are independent. Any
conditional model $q(\cdot \mid x_{<i})$ can drive the interval narrowing,
provided encoder and decoder compute the same next-symbol
probabilities bit for bit in finite precision. Pair an autoregressive
language model with an arithmetic coder, and you have a lossless
compressor: given a shared tokenizer, model, and coder, any document
compresses to its total surprisal under the model plus at most two bits. (A
practical file format adds minor framing overhead, and if the model itself
is fixed in advance, both sides must already possess it.)

The simplest model that learns on the fly is a counting model. An
*adaptive order-$m$ model* predicts each character from the $m$ characters
immediately preceding it, its *context* $s$, using

$$
q(x \mid s) = \frac{c(s, x) + \tfrac12}{c(s) + \tfrac{k}{2}},
$$

where $c(s, x)$ counts how many times $x$ has followed $s$ so far,
$c(s) = \sum_x c(s, x)$ is the total count for context $s$, and $k$ is the
alphabet size. Adding $\tfrac12$ to every count guarantees that no
character ever receives zero probability (which would cost infinitely many
bits). Crucially, the model updates its counts *after* coding each
character. Because the decoder performs the same updates on the
characters it has already recovered, encoder and decoder stay in lockstep
and no model parameters ever need to be transmitted.

Let us test this compressor on *The Time Machine*. The first cell downloads
and cleans the text down to lowercase letters and spaces, then defines a
function that computes the adaptive code length in bits per character.

<a id="mdl-coding-compression-a-language-model-as-a-compressor-1" name="mdl-coding-compression-a-language-model-as-a-compressor-1"></a>

```python
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
with open(fname) as f:
    text = re.sub('[^A-Za-z]+', ' ', f.read()).lower()   # 26 letters, space

def adaptive_bits(text, m, k):
    """Bits per character of the adaptive order-m model with half counts."""
    counts, totals, bits = {}, {}, 0.0
    for i, ch in enumerate(text):
        s = text[max(0, i - m):i]                # the context
        c = counts.setdefault(s, {})
        bits -= math.log2((c.get(ch, 0) + 0.5) / (totals.get(s, 0) + k / 2))
        c[ch] = c.get(ch, 0) + 1                 # learn after coding
        totals[s] = totals.get(s, 0) + 1
    return bits / len(text)
```

Next we evaluate contexts of length zero through four and compare them
against `zlib` at its highest compression level. Longer contexts predict
better once their counts are populated, yet they also have far more counts
to learn; the output shows where that tradeoff turns.

<a id="mdl-coding-compression-a-language-model-as-a-compressor-2" name="mdl-coding-compression-a-language-model-as-a-compressor-2"></a>

```python
k, n = len(set(text)), len(text)
freq = [text.count(ch) / n for ch in set(text)]
h_freq = -sum(f * math.log2(f) for f in freq)
print(f'{n} characters over {k} symbols, letter-frequency entropy '
      f'{h_freq:.3f} bits')
bits = [adaptive_bits(text, m, k) for m in range(5)]
for m, b in enumerate(bits):
    print(f'order {m}: {b:.2f} bits/char = {b * math.log(2):.2f} '
          f'nats/char, perplexity 2^bits = {2 ** b:.2f}')
print(f'zlib -9: {8 * len(zlib.compress(text.encode(), 9)) / n:.2f} bits/char')
print(f'order 0 minus the letter-frequency entropy: {bits[0] - h_freq:.4f} '
      f'bits/char, {(bits[0] - h_freq) * n:.0f} bits in all')
```

Adding context drops the code length from $4.08$ bits per character with no
context down to $2.55$ bits per character with three characters of context,
beating `zlib`'s $2.84$. Adding a fourth character, however, reverses the
gain: the order-$4$ model climbs back up to $2.78$ bits per character. Most
of its $27^4 \approx 530{,}000$ possible contexts appear too rarely in the
novel for the model to learn their next-character probabilities, and every
extra bit spent while those counts warm up goes directly into the file.

By contrast, with no context at all there is very little to learn. The
first line of output reports the entropy of the novel's empirical letter
frequencies, $4.078$ bits per character, which is the rate a context-free coder would
achieve if it knew those frequencies in advance. The order-$0$ model starts
from scratch, and the final line measures the exact cost of learning them:
just $0.0011$ bits per character, or $183$ bits across the entire book.
Learning $26$ letter frequencies is cheap; learning half a million contexts
is not. (We will return to the nats and perplexity columns in
[Perplexity as a Branching Factor](#subsec_mdl-perplexity).)

An adaptive model avoids sending parameters, at the cost of predicting
poorly early in the file while it learns. A pretrained model takes the
opposite trade-off: it compresses every file well from the very first byte,
provided its weights have already been shared once.
Deletang et al. (2023) demonstrate this trade-off with a
70-billion-parameter language model. Driving an arithmetic coder with its
next-token probabilities compresses ImageNet image patches to $43.4\%$ of
their raw size (compared with $58.5\%$ for PNG) and LibriSpeech audio to
$16.4\%$ (compared with $30.3\%$ for FLAC). Those figures exclude the model
itself: at two bytes per parameter, the weights occupy $140$ GB against
$1$ GB for each dataset, and once the model size is counted it no longer
beats the standard codecs.

#### Minimum Description Length <a id="subsec_mdl-mdl" name="subsec_mdl-mdl"></a>

In our *The Time Machine* experiment, each adaptive model paid for learning
its counts as it went. Remove that charge and the ranking flips completely:
if we first gather counts from the entire novel and then score the same
novel with those counts, order $4$ beats order $3$, order $5$ beats order
$4$, and so on, because a larger lookup table can simply memorize the text
(Exercise [Adaptive context-model compression](#ex_mdl-information-theory-adaptive-compression)). Judged
solely by how well it fits the data in hindsight, a richer model never
loses. Yet a receiver who does not already possess the model must first be
sent its description. The *minimum description length* (MDL) principle
resolves this by choosing the model $\mathcal{M}$ that minimizes the total
code length of the model and the data together:

$$
\hat{\mathcal{M}}
=\mathop{\mathrm{argmin}}_{\mathcal{M}}
\bigl[L(\mathcal{M})+L(\mathcal{D}\mid \mathcal{M})\bigr],
$$

<p align="right">(37.2.6)</p>

<a id="eq_mdl-mdl" name="eq_mdl-mdl"></a>

where $L(\mathcal{M})$ is the number of bits needed to specify the model
and $L(\mathcal{D}\mid\mathcal{M})$ is the log-loss of the data
$\mathcal{D}$ under that model, which is its code length in bits by the
previous subsections. Under MDL, a more elaborate model is preferred only
if it saves more bits on the data than it costs to describe. In this sense MDL is Occam's razor quantified in bits. Moreover,
when the model description comes from a prior distribution via
$L(\mathcal{M}) = -\log_2 P(\mathcal{M})$, minimizing the sum is
minimizing minus the log prior minus the log likelihood, so MDL coincides
with maximum a posteriori estimation ([MAP Estimation and Regularization](33_chapter_mdl-probability-statistics.md#subsec_mdl-map)).

A simple coin-flipping example makes both terms concrete. Suppose
$n = 1{,}000$ flips produce $600$ heads. The fair-coin hypothesis
$\mathcal{M}_0$ has no parameters to transmit and codes each flip in $1$
bit, giving $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bits. The
biased-coin hypothesis $\mathcal{M}_1$ must first transmit its bias
$\theta$, which requires choosing a finite precision. Because the sample
proportion of heads in $n$ flips fluctuates on the scale of $1/\sqrt{n}$,
sending digits of $\theta$ finer than $1/\sqrt{n}$ wastes bits describing
sampling noise
(Exercise [Two-part code for a coin](#ex_mdl-information-theory-two-part-coin)). A grid of
spacing $1/\sqrt{n}$ on $(0, 1)$ has $\sqrt{n}$ points, so naming the
closest grid point costs
$L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$
bits. Given $\theta$, the data take
$L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$
bits, for a total of $976 < 1{,}000$ bits. MDL therefore selects the biased
coin: spending $5$ bits on the parameter saves $29$ bits on the data. Had
we observed only $520$ heads, the data savings would be just $1.2$
bits, less than the $5$-bit parameter cost, and MDL would keep the fair coin.
Charging $\tfrac12 \log_2 n$ bits per real parameter in this fashion is
known as the *Bayesian information criterion*.

In fact, our *The Time Machine* experiment was already applying MDL. An
adaptive code length is a valid complete description of the data, with the
cost of learning the model folded directly into the bit stream. For the
order-$0$ model, that learning cost is tiny: charging
$\tfrac12 \log_2 n \approx 8.7$ bits for each of the $26$ free letter
frequencies predicts about $226$ bits, reasonably close to the $183$ bits
we actually observed (the criterion retains only the leading asymptotic
term). For the order-$4$ model, learning a separate distribution for every
observed context cost more bits than the fourth character of context saved,
so the adaptive code length automatically favored order $3$.

Notice that a naive parameter count would have missed the mark badly here.
The order-$4$ model formally has $27^4 \cdot 26 \approx 14$ million free
frequencies; at $8.7$ bits each, the Bayesian information criterion would
assess a penalty of $120$ million bits for a novel that takes only $1.4$
million bits uncompressed at eight bits per character. Parameter-counting
asymptotics assume far more data than parameters. In reality, most of those
four-character contexts never appear, and the adaptive code charges nothing
for them. Whenever a model has more parameters than data, including modern
neural networks, the adaptive code length is the description length that
remains meaningful.

### Entropy Rate and Typical Sequences <a id="entropy-rate-and-typical-sequences" name="entropy-rate-and-typical-sequences"></a>

Up to now we have taken a model as given and measured the length of its
code. Now we turn the question around: for a source with memory, how short
can the code of the *best possible* model be?

#### The Entropy Rate <a id="subsec_mdl-entropy-rate" name="subsec_mdl-entropy-rate"></a>

For independent symbols, the fundamental compression floor is the
single-symbol entropy. Real text, however, is full of dependence: after `q`
comes `u`, and after `th` comes `e` or `a` far more often than `z`. To
analyze sources with memory, suppose the sequence $X_1, X_2, \ldots$ is
*stationary*, meaning that the joint distribution of any block of symbols
is unchanged when shifted in time.

We draw on the joint and conditional entropies introduced in
[Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy). For the remainder of this
section, $H$ denotes entropy in bits for random variables, while
$H_2(p_1, \ldots, p_k)$ continues to denote the binary entropy of an
explicit probability vector. The joint entropy $H(X_1, \ldots, X_n)$ treats
an entire $n$-symbol block as a single random variable, while the
conditional entropy
$H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$
measures the expected log-loss of the best possible next-symbol predictor,
namely the true source itself. Applying the chain rule
$H(X, Y) = H(X) + H(Y \mid X)$ repeatedly breaks the block entropy into a
sum of conditional entropies,
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. The *entropy rate*
of the source is the limiting conditional entropy, or equivalently the
limiting entropy per symbol of long blocks:

$$
H_{\textrm{rate}} = \lim_{n \to \infty} \frac{1}{n} H(X_1, \ldots, X_n)
= \lim_{n \to \infty} H(X_n \mid X_{<n}).
$$

<p align="right">(37.2.7)</p>

<a id="eq_mdl-entropy_rate" name="eq_mdl-entropy_rate"></a>

Because the block entropy is the sum of $n$ conditional entropies, the
first expression is the running average of the terms whose limit appears in
the second. For any stationary source, both limits exist and coincide, and
$\tfrac1n H(X_1, \ldots, X_n)$ decreases monotonically toward
$H_{\textrm{rate}}$ (Cover & Thomas, 1999), facts we take as given. The
intuition is straightforward: conditioning never increases entropy
([Section 37.1](#sec_mdl-information_theory)), so each additional symbol of
context can only reduce next-symbol uncertainty, and the running average of
a nonincreasing sequence is itself nonincreasing. When symbols are
independent and identically distributed, both limits reduce immediately to
$H(X_1)$.

A two-state Markov chain shows how strongly memory lowers the floor.
Suppose the chain emits `a` or `b`, staying at its current symbol with
probability $0.9$ and switching with probability $0.1$. By symmetry, both
symbols occur equally often, so a single symbol viewed in isolation has
entropy $H(X_1) = 1$ bit. Given the previous symbol, however, the next
symbol behaves like a biased coin with probability $0.1$ of switching, so
$H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bits, and looking further back
adds no new information. Memory alone cuts the fundamental floor from $1$
bit per symbol down to $0.47$
(Exercise [Entropy rate of a two-state chain](#ex_mdl-coding-compression-markov-entropy-rate) analyzes
the general asymmetric two-state chain).

For any stationary source, no uniquely decodable code can average fewer
than $H_{\textrm{rate}}$ bits per symbol. Indeed, any code for blocks of
$n$ symbols is a symbol code over the alphabet of $n$-symbol blocks; by the
entropy bound (extended to uniquely decodable codes via McMillan's
theorem), it must spend at least $H(X_1, \ldots, X_n)$ bits per block, and
monotonicity guarantees $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$.

Just as importantly, this floor is achievable. An arithmetic coder driven
by the source's true conditional probabilities spends strictly less than
the message's surprisal plus two bits by [Eq. 37.2.5](#eq_mdl-arith-bound). Since
the expected surprisal of an $n$-symbol block under its own distribution is
$H(X_1, \ldots, X_n)$, the coder averages less than
$\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bits per symbol, which converges
to $H_{\textrm{rate}}$ as $n$ grows.

In a classic experiment, Shannon asked people to guess the next letter of
printed English and concluded that its entropy rate lies between roughly
$0.6$ and $1.3$ bits per character (Shannon, 1951), far below the
$\log_2 27 = 4.75$ bits required for uniformly random letters and spaces.
Notice that any working compressor establishes an *upper* bound on the
entropy rate: our order-$3$ counting model's $2.55$ bits per character is
one such upper bound, whereas no compressor can ever prove a lower bound.
Returning to the chapter introduction, a language model with a loss of
$1.2$ nats per character achieves $1.73$ bits per character, well below our
counting model's $2.55$, yet still above the top of Shannon's range.

The best upper bounds today come from large language models. Driving an
arithmetic coder, the model of Deletang et al. (2023)
compresses Wikipedia text to less than one bit per byte, inside Shannon's
range. Three caveats apply before we read this as the entropy rate of
English: the size of the model is not counted, some of the test text may
have been seen in training, and a byte of Wikipedia markup is not a symbol
of Shannon's $27$-letter alphabet. Where the true rate lies below these
bounds, nobody knows.

#### Typical Sequences <a id="subsec_mdl-aep" name="subsec_mdl-aep"></a>

So far we have bounded *average* code lengths. What does a single long
message look like, and how many likely messages actually exist? Answering
this illuminates entropy from a second angle, as an exponent counting the
set of likely messages. Nothing in the rest of the section relies on this
subsection, so you may skip it on a first reading. To keep the numbers
concrete, consider independent binary symbols that equal $1$ with
probability $0.3$, in messages of length $n = 200$.

The single most probable message is all zeros, with probability
$0.7^{200} = 2^{-103}$. A message with $60$ ones, the expected count, has
probability $0.3^{60}\, 0.7^{140} = 2^{-176.3}$, which equals $2^{-nH}$
where $H = H_2(0.3, 0.7) = 0.881$ bits; there are
$\binom{200}{60} = 2^{172.2}$ such messages. Meanwhile, the total number of
strings peaks at $100$ ones, with $2^{195.9}$ strings, but each one has
probability $2^{-225}$, so all of them combined carry only $2^{-29}$ of the
total probability mass. Most messages are unlikely, and the most likely
message is unrepresentative.

Write $x_{1:n}$ for the sequence $x_1, \ldots, x_n$. Because the symbols
are independent, the surprisal per symbol is a sample mean of i.i.d. random
variables, each with expectation $H = H_2(P)$. By the law of large numbers,
that sample mean converges in probability to its expectation:

$$
-\frac{1}{n}\log_2 P(X_{1:n})
=\frac{1}{n}\sum_{i=1}^n -\log_2 p(X_i)
\xrightarrow{P} H.
$$

<p align="right">(37.2.8)</p>

<a id="eq_mdl-aep" name="eq_mdl-aep"></a>

For any fixed tolerance $\delta > 0$, a long message therefore has
surprisal within $n\delta$ of $nH$ bits with probability approaching one.
This phenomenon is the *asymptotic equipartition property* (AEP), and the
messages it captures form the *typical set* at tolerance $\delta$:

$$
A_\delta = \Big\{x_{1:n} :\ \Big|-\frac1n \log_2 P(x_{1:n}) - H\Big| < \delta\Big\}.
$$

<p align="right">(37.2.9)</p>

<a id="eq_mdl-typical-set" name="eq_mdl-typical-set"></a>

**Proposition (AEP).** *Let $X_1, \ldots, X_n$ be independent draws from a
distribution $P$ on a finite alphabet with binary entropy $H$, and let
$\delta > 0$. Then: (i) $P(A_\delta) \to 1$ as $n \to \infty$; (ii) every
$x_{1:n} \in A_\delta$ satisfies
$2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$; and (iii)
$|A_\delta| \leq 2^{n(H+\delta)}$, while
$|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ whenever
$P(A_\delta) \geq 1-\eta$.*

**Proof.** Part (i) is immediate from [Eq. 37.2.8](#eq_mdl-aep), and part (ii)
simply exponentiates the defining inequality of $A_\delta$. For part (iii),
summing the bounds in (ii) over all members of $A_\delta$ yields
$1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ and
$1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$, from which
both size bounds follow directly. $\blacksquare$

On the exponential scale, then, almost all probability mass concentrates on
roughly $2^{nH}$ typical sequences, each occurring with probability roughly
$2^{-nH}$. Keep in mind that "roughly" hides a factor of $2^{\pm n\delta}$,
which is substantial at finite lengths: for $n = 200$ and $\delta = 0.1$,
that slack is $2^{20}$.

The AEP leads directly to Shannon's source-coding theorem
(Shannon, 1948; Cover & Thomas, 1999). To compress, assign each sequence in
$A_\delta$ a fixed-length index of $\lceil n(H+\delta) \rceil$ bits and
declare failure on any atypical message. The number of bits spent per
source symbol is called the *rate* of the code; here the rate is
$H + \delta$ (up to rounding), and the failure probability
$P(A_\delta^c) \to 0$. Since $\delta > 0$ can be made arbitrarily small,
every rate above $H$ is achievable. (Prepending a single flag bit and
falling back to an uncompressed copy for atypical messages makes the code
strictly lossless at the same asymptotic rate.) Conversely, any
fixed-length code of rate $R < H$ has only $2^{nR}$ codewords, so it can
represent a set $B$ of at most $2^{nR}$ messages. Choosing
$\delta < H - R$, we find

$$
P(B) \leq P(B \cap A_\delta) + P(A_\delta^c)
< 2^{nR}\, 2^{-n(H-\delta)} + P(A_\delta^c) \to 0.
$$

Thus every fixed-length code operating at a rate below $H$ fails with
probability tending to one. The same theorem holds for stationary ergodic
sources with $H_{\textrm{rate}}$ in place of $H$, a generalization we grant
without proof (Cover & Thomas, 1999).

For our Bernoulli source we can count the typical set *exactly*, since all
messages with the same number $j$ of ones share the same probability. The
cell below groups all $2^{200}$ binary strings by $j$, sums the counts and
probabilities of the groups that satisfy the typicality condition at
$\delta = 0.1$, and compares the resulting size against the benchmark
$2^{nH} = 2^{176.3}$.

<a id="mdl-information-theory-typical-sequences-and-the-source-coding-theorem" name="mdl-information-theory-typical-sequences-and-the-source-coding-theorem"></a>

```python
n, p, delta = 200, 0.3, 0.1
j = np.arange(n + 1)                                 # number of ones
log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
log2_count = (log_fact[n] - log_fact[j] - log_fact[n - j]) / np.log(2)
bits_per_symbol = -(j * np.log2(p) + (n - j) * np.log2(1 - p)) / n
log2_prob_j = log2_count - n * bits_per_symbol       # log2 P(j ones)
h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
typical = np.abs(bits_per_symbol - h) < delta
log2_size = np.logaddexp2.reduce(log2_count[typical])
prob = (2 ** log2_prob_j[typical]).sum()
print(f'H = {h:.3f} bits/symbol, nH = {n * h:.1f} bits')
print(f'typical: 2^{log2_size:.1f} of 2^{n} strings, '
      f'{j[typical].min()} <= j <= {j[typical].max()}')
print(f'probability they carry: {prob:.4f}')
print(f'bounds: {prob:.3f} * 2^{n * (h - delta):.1f} <= |A| '
      f'<= 2^{n * (h + delta):.1f}')
```

The $2^{188.8}$ typical strings, those containing between $44$ and $76$
ones, make up only one in $2^{11}$ of all binary strings, yet together they
carry probability $0.989$. Their count exceeds $2^{nH}$ by a factor of
several thousand because $\delta = 0.1$ admits strings with up to $76$ ones, which are far
more numerous than those near $60$; still, the size stays comfortably
within the proposition's bounds of $0.989 \cdot 2^{156.3}$ and
$2^{196.3}$. Let us plot both the probability and the fraction of strings
as a function of $j$ to see how cleanly they separate.

<a id="mdl-coding-compression-typical-sequences-1" name="mdl-coding-compression-typical-sequences-1"></a>

```python
d2l.plot(j, [log2_prob_j, log2_count - n], 'j (number of ones)', 'log2',
         legend=['probability', 'fraction of strings'],
         ylim=[-60, 0])
```

The two curves peak far apart. Probability mass peaks at $j = 60$, where
strings account for only a $2^{-28}$ fraction of all possibilities; the
count of strings peaks at $j = 100$, where their combined probability is
just $2^{-29}$. The single most probable string ($j = 0$, all zeros) has
probability $2^{-103}$ and drops completely off the chart. Typical
sequences are neither the most probable strings nor the most numerous ones;
they live in the narrow band where the product of count and individual
probability is largest.

The typical set is a powerful tool for proofs, though a clumsy practical
coder. Indexing it directly costs $189$ bits for every typical string, $13$
bits above $nH = 176.3$, and fails on roughly one message in a hundred. By
contrast, arithmetic coding with the true model is strictly lossless and
averages under $nH + 2 = 178.3$ bits by [Eq. 37.2.5](#eq_mdl-arith-bound). What
the typical set gives us is geometric intuition: a long message almost
surely reflects the source's true composition, and roughly $2^{nH}$
messages share that composition.

### Perplexity <a id="perplexity" name="perplexity"></a>

In practice, language models rarely report their performance as a file
size. Instead, they report a single number on held-out text, *perplexity*,
which is simply the code length of this section expressed in a different
unit.

#### Perplexity as a Branching Factor <a id="subsec_mdl-perplexity" name="subsec_mdl-perplexity"></a>

Given a text of $n$ tokens and a model assigning next-token probabilities
$q(\cdot \mid x_{<i})$, the average log-loss per token in nats and its
exponential, the *perplexity* (Jelinek et al., 1977), are
defined as

$$
\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i}),
\qquad
\textrm{PPL} = \exp(\textrm{CE})
= \Big(\prod_{i=1}^n q(x_i \mid x_{<i})\Big)^{-1/n}.
$$

<p align="right">(37.2.10)</p>

<a id="eq_mdl-perplexity-def" name="eq_mdl-perplexity-def"></a>

Written without distribution arguments, $\textrm{CE}$ denotes the model's
empirical loss on this particular text; its expectation over texts drawn
from the source is the cross-entropy between source and model. The second
expression shows that perplexity is the inverse geometric mean of the
probabilities assigned to the observed tokens. As introduced in
[Perplexity and Smoothing](13_chapter_recurrent-neural-networks.md#subsec_perplexity), perplexity has an immediate interpretation as
an *effective branching factor*: a model that spreads its probability
uniformly over $k$ tokens at every step has perplexity $k$, whereas a
perfect predictor on a deterministic sequence has perplexity $1$.

The *The Time Machine* results in [A Language Model as a Compressor](#subsec_mdl-lm-compressor) make
this concrete on character-level text. A completely uninformed model would
guess uniformly among all $27$ symbols, giving a perplexity of $27$.
Learning letter frequencies alone cuts the perplexity to $16.91$ (roughly
$17$ equally likely choices per character), and using three characters of
context brings it down to $5.84$: on average, the model is about as
uncertain about the next character as you are about the roll of a six-sided
die. Note that our code computed perplexity as $2$ raised to the bits per
character, whereas [Eq. 37.2.10](#eq_mdl-perplexity-def) uses $e$ raised to the
nats per character; both yield the same number because
$\textrm{PPL} = b^{\textrm{CE}_b}$ for any logarithm base $b$
(Exercise [Perplexity across tokenizers](#ex_mdl-information-theory-show-that-perplexity-does)).

#### The Perplexity Floor <a id="the-perplexity-floor" name="the-perplexity-floor"></a>

Just as code length cannot drop below the entropy rate, perplexity has a
fundamental floor: for a stationary source, the expected perplexity is at
least $2^{H_{\textrm{rate}}}$. Because $\textrm{CE}$ is measured in nats
while $H_{\textrm{rate}}$ in [Eq. 37.2.7](#eq_mdl-entropy_rate) is measured in
bits, a factor of $\ln 2$ converts between the two.

**Proposition (perplexity floor).** *Let $X_1, \ldots, X_n$ be drawn from a
stationary source, let $q$ be any model, and let $\textrm{CE}$ and
$\textrm{PPL}$ be the empirical loss and perplexity
[Eq. 37.2.10](#eq_mdl-perplexity-def) on this text under $q$. Then*

$$
\mathbb{E}[\textrm{CE}] \geq H_{\textrm{rate}} \ln 2,
\qquad
\mathbb{E}[\textrm{PPL}] = \mathbb{E}\big[e^{\textrm{CE}}\big] \geq 2^{H_{\textrm{rate}}}.
$$

<p align="right">(37.2.11)</p>

<a id="eq_mdl-ppl-floor" name="eq_mdl-ppl-floor"></a>

**Proof.** Fix any prefix $x_{<i}$. The model's expected next-token loss
given $x_{<i}$ is the cross-entropy between the true conditional
distribution $p(\cdot \mid x_{<i})$ and $q(\cdot \mid x_{<i})$, which by
Gibbs' inequality is at least the conditional entropy of the source.
Averaging over prefixes gives
$\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$. Because the log-probability of a sequence decomposes as
$\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$, summing over $i$ and
dividing by $n$ yields
$\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$, where the second inequality follows from the
monotone decrease of the block entropy per symbol. Finally, since $e^x$ is
convex, Jensen's inequality gives
$\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$. $\blacksquare$

In short, no model can be less perplexed on average than the intrinsic
randomness of the source permits. To get a sense of scale, suppose a text
had an entropy rate of one bit per character, a value inside Shannon's
range for English. Then no character-level model could beat an expected
perplexity of $2$, one fair coin flip per letter, and our order-$3$
counting model's $5.84$ would sit far above the floor. For real text the
floor is as uncertain as the entropy rate itself, which we know only
through upper bounds.

Notice carefully that the proposition bounds an *expectation*; the
perplexity of a single short text can easily dip below the floor. Consider
again our source that emits `a` with probability $0.9$, whose floor is
$2^H = 1.38$. Even under the true model, a ten-symbol string scores below
$1.38$ whenever it contains no `b` at all, which occurs with probability
$0.9^{10} = 35\%$. Even for a long text from this source, the perplexity
still falls below $2^H$ nearly half the time, though by a margin that
vanishes as length grows. More
generally, for an ergodic source scored by the true model, the perplexity
of a single long text converges to $2^{H_{\textrm{rate}}}$ as
$n \to \infty$, a fact we grant.

#### Perplexity across Tokenizers <a id="perplexity-across-tokenizers" name="perplexity-across-tokenizers"></a>

Because perplexity is averaged per token, its value depends directly on the
tokenizer, so two models can be compared by raw perplexity only when they
share the same tokenizer. [Bits per Byte](13_chapter_recurrent-neural-networks.md#subsec_bits-per-byte) demonstrates
this pitfall across three tokenizers and resolves it by dividing total
surprisal by the number of bytes in the text. In the language of this
section, that fix simply converts perplexity back into a code length per
unit of raw text. A text of $n_{\textrm{char}}$ characters split into
$n_{\textrm{tok}}$ tokens has total code length
$n_{\textrm{tok}} \log_2 \textrm{PPL}$ bits, giving

$$
\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\, \log_2 \textrm{PPL},
$$

<p align="right">(37.2.12)</p>

<a id="eq_mdl-bpc" name="eq_mdl-bpc"></a>

where the denominator depends solely on the text itself. When every
character is one byte, as in our 27-symbol text, bits per character are
identical to the bits per byte used in the main text.

Every quantity in this section, from code length to perplexity, relies on
one crucial requirement: both encoder and decoder must be able to evaluate
the model's probability $q(x_i \mid x_{<i})$ for each symbol. When two
distributions are accessible only through samples, as when comparing a
generative model's outputs against real data, no such code exists.
[Section 37.3](#sec_mdl-divergences-distances) and
[Section 37.4](#sec_mdl-test-functions-transport) develop ways to compare
distributions when we have only samples to work with.

### Summary <a id="summary-2" name="summary-2"></a>

A model's log-loss is a file size once we pair it with the right
code. Any symbol-by-symbol prefix code must round each codeword to a whole
number of bits, placing its optimal expected length between $H_2(P)$ and
$H_2(P) + 1$ bits. Arithmetic coding removes that per-symbol penalty by
rounding only once per message: driven by any next-symbol model, including
an autoregressive language model, it compresses a sequence into its total
surprisal plus at most two bits. Under a mismatched model $Q$, the expected
code length is the cross-entropy $\textrm{CE}_2(P, Q)$, and the KL
divergence measures the overhead of using $Q$ instead of $P$. On
*The Time Machine*, an adaptive order-$3$ counting model compresses the
text to $2.55$ bits per character and beats `zlib`, whereas order $4$ does
worse because the bits spent learning its rarer contexts outweigh what the
extra character saves, illustrating the minimum description length principle.
For stationary sources with memory, no uniquely decodable code averages
fewer bits per symbol than the entropy rate $H_{\textrm{rate}}$. Finally,
perplexity is simply this code length exponentiated: it acts as an
effective branching factor, obeys the expected lower bound
$2^{H_{\textrm{rate}}}$, and can be compared across different tokenizers
only after converting back to bits per character or bits per byte.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-coding-compression-mcmillan" name="ex_mdl-coding-compression-mcmillan"></a>**McMillan's theorem.** A code is uniquely decodable if every
   concatenation of codewords parses in only one way.
    1. Show that the code $\{0, 01, 011\}$ is uniquely decodable but not
       prefix-free, and check that it satisfies the Kraft inequality.
    1. Prove that every uniquely decodable code satisfies the Kraft
       inequality [Eq. 37.2.1](#eq_mdl-kraft). Hint: expand
       $\big(\sum_i 2^{-\ell_i}\big)^m$ as a sum over all strings of $m$
       codewords of $2^{-(\textrm{total length})}$, and group the strings
       by their total length $L$, where $m \leq L \leq m \ell_{\max}$.
       Unique decodability allows at most $2^L$ strings of total length
       $L$, so the sum is at most $m \ell_{\max}$. Take $m$-th roots and let
       $m \to \infty$.

1. <a id="ex_mdl-coding-compression-huffman" name="ex_mdl-coding-compression-huffman"></a>**Huffman codes.** Huffman's algorithm (Huffman, 1952) builds a
   prefix code by repeatedly merging the two least probable symbols into
   one symbol of their summed probability, and then assigning $0$ and $1$
   to the two members of each merge.
    1. Run it on $P = (0.6, 0.3, 0.1)$ and on $(0.4, 0.3, 0.2, 0.1)$. Report
       the codeword lengths and the expected length of each code, next to
       the Shannon code and $H_2$.
    1. Prove that Huffman's code has the smallest expected length of all
       prefix codes. First show that in an optimal code $p_i > p_j$ implies
       $\ell_i \leq \ell_j$, and that the two longest codewords have the
       same length and can be taken to be siblings in the tree. Then show
       that merging the two least probable symbols $i, j$ reduces the
       problem by one symbol with
       $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$, where $\ell'$
       are the lengths of the merged code. Conclude by induction.
       Hint: exchange two codewords and compare the expected lengths.
    1. For the source that emits `a` with probability $0.9$,
       show that every symbol code spends at least one bit per symbol. Then
       code *pairs* of symbols as a four-symbol source with Huffman's
       algorithm and check the text's $0.645$ bits per original symbol. Do
       the same for triples. How does the slack over the entropy compare
       with the bound $1/n$ in each case?
    1. Consider the linear guessing code with lengths
       $1, 2, \ldots, k-1, k-1$. Sort the probabilities,
       $p_1 \geq \cdots \geq p_k$, and show that Huffman's algorithm can
       return these lengths whenever $p_i \geq \sum_{j > i} p_j$ for every
       $i$, so that linear guessing is then an optimal prefix code. The
       source $(0.4, 0.3, 0.2, 0.1)$ violates the condition. Is linear
       guessing optimal for it?

1. <a id="ex_mdl-information-theory-exact-arithmetic-coding" name="ex_mdl-information-theory-exact-arithmetic-coding"></a>[code] **Exact arithmetic coding.** ● The interval narrowing of
   [Arithmetic Coding](#subsec_mdl-arithmetic-coding) stores `lo` and `hi` as
   floating-point numbers. Draw a message of $n = 1000$ symbols, each of
   which is `a` with probability $0.9$ and `b` otherwise.
    1. Run the floating-point narrowing on this message with the model
       $q(\texttt{a}) = 0.9$. After how many symbols does `hi - lo` first
       differ from the product of the probabilities by more than $0.1\%$,
       and after how many does it become zero? Relate both answers to the
       $53$-bit significand of a double-precision number.
    1. Repeat the narrowing with exact rationals (`fractions.Fraction`).
       Name a point of the final interval as the text's cell does, write a
       decoder that replays the model to recover the message, and compare
       the code length with the surprisal of the message and with
       $n H_2(0.9, 0.1)$.
    1. Encode the same message with the mismatched model
       $q(\texttt{a}) = 0.7$. Compare the increase in code length with
       $n D_{\textrm{KL}}^{(2)}(P \| Q)$. Why do the two numbers differ for
       a single message?

1. <a id="ex_mdl-information-theory-adaptive-compression" name="ex_mdl-information-theory-adaptive-compression"></a>[extended] **Adaptive context-model compression.** ●● The text's
   `adaptive_bits` is a complete description length in the sense of
   [Eq. 37.2.6](#eq_mdl-mdl), with the cost of learning the model inside it.
   By [Eq. 37.2.5](#eq_mdl-arith-bound), an arithmetic coder driven by its
   predictions spends at most two bits more. Blier & Ollivier (2018)
   use such prequential codes to measure the description length of deep
   networks.
    1. Extend the text's experiment to $m = 0, 1, \ldots, 8$. For each $m$,
       compare the adaptive code length with the per-character
       cross-entropy of the order-$m$ model whose counts are taken from the
       entire text, and with `zlib`.
    1. Explain why the adaptive code length has a minimum over $m$ while
       the cross-entropy of the fitted model keeps falling. Which order does
       MDL select? Which term of [Eq. 37.2.6](#eq_mdl-mdl) does the cross-entropy
       of the fitted model leave out?
    1. Design an adaptive model that combines contexts of several orders,
       for example by falling back to shorter contexts when a long context
       has few counts. Report a table of bits per character for every model
       you tried, together with `zlib`, and a paragraph on the design choice
       that mattered most.

1. <a id="ex_mdl-information-theory-two-part-coin" name="ex_mdl-information-theory-two-part-coin"></a>**Two-part code for a coin.** ● A sequence $\mathcal{D}$ of $n$ coin
   flips contains $j$ heads, and $\hat\theta = j/n$. Hypothesis
   $\mathcal{M}_0$ is the fair coin: it has no parameter to describe, and
   $L(\mathcal{D} \mid \mathcal{M}_0) = n$ bits. Hypothesis
   $\mathcal{M}_1$ is a coin with bias $\theta$. Its encoder sends the point
   $\theta_q$ nearest to $\hat\theta$ on a grid of spacing $\Delta$ in
   $(0, 1)$, which costs $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bits, and the
   decoder knows $n$ and $\Delta$.
    1. Use the decomposition [Eq. 37.2.2](#eq_mdl-ce2-decomp) to show that
       $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$, where the KL
       divergence is that of the Bernoulli distributions with these
       parameters. In nats, this KL divergence is
       $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$
       to second order. Derive the expansion, and show that the total
       length [Eq. 37.2.6](#eq_mdl-mdl) of $\mathcal{M}_1$ exceeds
       $n H_2(\hat\theta, 1 - \hat\theta)$ by at most about
       $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bits.
    1. Which spacing $\Delta$ minimizes this bound? The decoder must know
       $\Delta$ before it decodes $\theta_q$. Why can the code therefore not
       use the minimizer? Show that the spacing $\Delta = 1/\sqrt{n}$, which
       depends on $n$ alone, gives an excess of
       $\tfrac{1}{2}\log_2 n + O(1)$ bits whenever $\hat\theta$ stays
       bounded away from $0$ and $1$.
    1. Take $n = 1000$ and the approximation
       $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bits. The
       text showed that $\mathcal{M}_1$ wins at $j = 600$ by $24$ bits.
       Which hypothesis wins at $j = 520$? Approximately how far from $n/2$ must $j$ lie for
       $\mathcal{M}_1$ to win, and how many standard deviations $\sqrt{n}/2$
       of $j$ under the fair coin is that?

1. <a id="ex_mdl-coding-compression-markov-entropy-rate" name="ex_mdl-coding-compression-markov-entropy-rate"></a>**Entropy rate of a two-state chain.** A chain on $\{\texttt{a},
   \texttt{b}\}$ moves from `a` to `b` with probability $0.1$ and from `b`
   to `a` with probability $0.3$, and it starts from its stationary
   distribution.
    1. Find the stationary distribution and $H(X_1)$ in bits.
    1. Show that $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$
       bits, where $\pi$ is the stationary distribution and $r_s$ is the
       exit probability of state $s$, and that the entropy rate equals this
       value. Compute it.
    1. Show that $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ and that it decreases to
       $H_{\textrm{rate}}$.
    1. Consider two limits. With both exit probabilities equal to
       $\tfrac12$ the chain is i.i.d. and the rate is $1$ bit. With both
       exit probabilities equal to $r$, the rate tends to $0$ as $r \to 0$,
       while $H(X_1)$ stays at $1$ bit. What does $H(X_1)$ say about how
       well the chain compresses?
    1. [code] Simulate $10^5$ steps of the first chain and code them with
       the text's `adaptive_bits` at orders $0$, $1$ and $2$. Which orders
       reach the rate, and what does the order-$0$ length converge to?

1. <a id="ex_mdl-information-theory-typical-sets" name="ex_mdl-information-theory-typical-sets"></a>[code] **Typical and high-probability sets.** ● The code of
   [Typical Sequences](#subsec_mdl-aep) declares a binary string of length $n = 200$
   from a Bernoulli source with $p = 0.3$ typical when its surprisal per
   symbol lies within $\delta = 0.1$ bit of the entropy $H$ in bits. It
   finds $2^{188.8}$ typical strings, inside the bounds
   $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ of the AEP
   proposition and well above $2^{nH} = 2^{176.3}$.
    1. Which string is the most probable one? Compute its surprisal per
       symbol and decide whether it is typical. Why does this string not
       matter for compression?
    1. Let $A$ be the typical set and let $B$ be any set of strings with
       $P(B) \geq 1 - \eta$. Show that
       $P(A \cap B) \geq 1 - \eta - P(A^c)$, and conclude that
       $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$.
    1. The smallest set with probability at least $0.9$ collects strings in
       order of decreasing probability. Group the strings by their number
       $j$ of ones, as the code does, and compute $\tfrac{1}{n}\log_2$ of
       the size of this set for $n = 200$, $1000$, $5000$, and $20000$.
       Compare it with $H$ and with $\tfrac{1}{n}\log_2 |A_\delta|$ at the
       same $n$. Which of the two sets grows like $2^{nH}$, and why does
       the typical set with a fixed $\delta$ not?

   *Adapted from David Tse,
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf),
   Problem 6.*

1. <a id="ex_mdl-information-theory-show-that-perplexity-does" name="ex_mdl-information-theory-show-that-perplexity-does"></a>**Perplexity across tokenizers.** Perplexity is computed per token, so
   it depends on how a text is split into tokens.
    1. Show that $b^{\textrm{CE}_b}$ is the same number for every log base
       $b$, where $\textrm{CE}_b$ is the per-token cross-entropy in
       base-$b$ units.
    1. Two language models are evaluated on the same text of $10^6$
       characters. The tokenizer of model A splits it into
       $2.5 \times 10^5$ tokens, and A reaches a per-token perplexity of
       $20$. The tokenizer of model B splits it into $6.7 \times 10^5$
       tokens, and B reaches a per-token perplexity of $8$. Convert both
       results to bits per character with [Eq. 37.2.12](#eq_mdl-bpc). Which model
       predicts the text better?
    1. Take the entropy rate of the text to be one bit per character, a
       value inside the range that Shannon (1951) estimated for
       English. By [Eq. 37.2.11](#eq_mdl-ppl-floor) the
       expected per-token perplexity is at least $2^{H}$, where $H$ is the
       entropy rate per *token* in bits. What is the lowest perplexity any
       model can reach in expectation with the tokenizer of A, and with
       that of B? How far is each model from its floor?
    1. Explain in two sentences why the two perplexities cannot be compared
       directly while the two values of bits per character can.

[Discussions](https://d2l.discourse.group/t/36865)

## f-Divergences <a id="sec_mdl-divergences-distances" name="sec_mdl-divergences-distances"></a>

Throughout this book, whenever we fit a model by maximum likelihood, we measure
how well it matches the data with a single number: the KL divergence. As we saw
at the end of [Section 37.1](#sec_mdl-information_theory), however, KL divergence has a
glaring blind spot: it jumps to infinity the moment a model assigns zero
probability to an event that actually occurs. A classifier rarely runs into this
problem, because a softmax layer never outputs an exact zero. A generative
network that maps a low-dimensional noise vector into image space runs into it
immediately, because its samples lie on a thin surface in image space that can
miss the real data altogether. How else can we compare two distributions, and
which comparisons can still distinguish a model that is nearly right from one
that is far off?

The simplest possible example already reveals what can go wrong. Suppose the
data sit at a single point, $P = \delta_0$, while the model places all its mass
at a single point a distance $d$ away, $Q = \delta_d$. Intuitively, a model at
$d = 0.01$ is nearly right and one at $d = 100$ is far off, so a useful loss
should tell them apart. [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table) shows what five
standard comparisons report.

Five comparisons of the point masses $\delta_0$ and $\delta_d$. The MMD row uses the RBF kernel with length scale $1$.

<a id="tab_mdl-point-mass-table" name="tab_mdl-point-mass-table"></a>

| comparison | $d = 0.01$ | $d = 1$ | $d = 100$ |
|:----|----:|----:|----:|
| KL divergence $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |
| Jensen--Shannon divergence | $\log 2$ | $\log 2$ | $\log 2$ |
| total variation distance | $1$ | $1$ | $1$ |
| maximum mean discrepancy $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |
| Wasserstein distance $W_1$ | $0.01$ | $1$ | $100$ |

Look closely at the table: three of the five rows do not budge as $d$ varies. A
model trained with any of those three receives the same loss at $d = 0.01$ as at
$d = 100$, and therefore zero gradient with respect to $d$. The original
generative adversarial network (GAN) of [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans) sat in this
predicament, since its objective reduces to the Jensen--Shannon row up to
constants.

Those three frozen rows belong to a single family. KL divergence compares $P$
and $Q$ through the ratio $p/q$ of their densities. If we keep that density
ratio and vary the convex function applied to it, we obtain a broad family
called the *f-divergences*. All of its members share one proof of
non-negativity, one method for estimation from samples, and one structural
reason for being blind to the distance $d$. The remaining two rows, which do
move with $d$, avoid the density ratio altogether; we will study them in
[Section 37.4](#sec_mdl-test-functions-transport).

Once the family is in place, we will address three questions that recur
throughout deep learning. First, does it matter which distribution comes first
in KL, the data as in maximum likelihood or the model as in variational
inference ([Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl))? Second, what does a small
divergence actually guarantee to someone trying to tell $P$ from $Q$
([Total Variation, Pinsker's Inequality, and Data Processing](#sec_mdl-tv-pinsker))? Third, what can we still compute when both
distributions are known only through samples ([The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual))?
[Section 37.2](#sec_mdl-coding-compression) ended on that last question, and adversarial
training rests on its answer.

Throughout this section, all logarithms are natural, so KL and Jensen--Shannon
divergences are measured in nats. We write $P$ for the data or target
distribution and $Q$ for the model, $p$ and $q$ for their probability mass
functions or densities, and $u = p/q$ for their *density ratio*.

<a id="divergences-distances-imports" name="divergences-distances-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-divergences-distances-divergences-and-distances-between-distributions-2" name="mdl-divergences-distances-divergences-and-distances-between-distributions-2"></a>

```python
from scipy import integrate, optimize
```

We can check every entry of [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table) directly in code.
The next cell represents $\delta_0$ and $\delta_d$ as the probability vectors
$(1, 0)$ and $(0, 1)$ on the two-point support $\{0, d\}$ and evaluates each
comparison from its definition. Three of these definitions follow in this
section and the other two in the next.

<a id="mdl-divergences-distances-divergences-and-distances-between-distributions-1" name="mdl-divergences-distances-divergences-and-distances-between-distributions-1"></a>

```python
def kl_div(p, q):
    """D_KL(P||Q) on a finite support: 0 log 0 = 0, and inf if q = 0 < p."""
    s = p > 0
    with np.errstate(divide='ignore'):
        return np.sum(p[s] * np.log(p[s] / q[s]))

def five_comparisons(atoms, p, q, ell=1.0):
    """KL, JS, TV, RBF MMD^2 and W1 between pmfs p, q on sorted atoms."""
    m = (p + q) / 2                                   # the mixture for JS
    K = np.exp(-(atoms[:, None] - atoms[None, :]) ** 2 / (2 * ell ** 2))
    F_gap = np.abs(np.cumsum(p) - np.cumsum(q))[:-1]  # |F_P - F_Q| between atoms
    return {'KL': kl_div(p, q), 'JS': (kl_div(p, m) + kl_div(q, m)) / 2,
            'TV': np.abs(p - q).sum() / 2, 'MMD^2': (p - q) @ K @ (p - q),
            'W1': np.sum(F_gap * np.diff(atoms))}

delta_0, delta_d = np.array([1.0, 0.0]), np.array([0.0, 1.0])  # on atoms (0, d)
for d in (0.01, 1.0, 100.0):
    vals = five_comparisons(np.array([0.0, d]), delta_0, delta_d)
    print(f'd = {d:6}: ' + '  '.join(f'{k} {v:.4g}' for k, v in vals.items()))
```

### The f-Divergence Family <a id="the-f-divergence-family" name="the-f-divergence-family"></a>

Before generalizing KL divergence, let us pin down the minimum properties that
any comparison between two distributions should satisfy. The f-divergence
family then emerges naturally when we ask which ingredients the non-negativity
proof of KL truly uses.

#### Divergences and Metrics <a id="sec_mdl-what-is-a-divergence" name="sec_mdl-what-is-a-divergence"></a>

At a minimum, a "distance between distributions" should vanish when the two
distributions coincide and stay strictly positive when they differ. A
**divergence** is any function of two distributions with this property:

$$
D(P, Q) \geq 0, \qquad D(P, Q) = 0 \quad \textrm{if and only if} \quad P = Q.
$$

Nothing else is required. A **metric**, like the Euclidean distance
$\|\mathbf{x} - \mathbf{y}\|$ between two vectors
([Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra)), must additionally be symmetric,
$D(P, Q) = D(Q, P)$, and obey the triangle inequality,
$D(P, R) \leq D(P, Q) + D(Q, R)$. KL divergence is a divergence: Gibbs'
inequality ([Section 37.1](#sec_mdl-information_theory)) guarantees that
$D_{\textrm{KL}}(P\|Q) \geq 0$, with equality only when $P = Q$. It fails both
metric axioms, however, and a pair of univariate Gaussians shows both failures
immediately. As we computed in that section, the KL divergence between two
Gaussians is

$$
D_{\textrm{KL}}\big(\mathcal{N}(\mu_1, \sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2, \sigma_2^2)\big)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$

<p align="right">(37.3.1)</p>

<a id="eq_mdl-dd-gaussian-kl" name="eq_mdl-dd-gaussian-kl"></a>

For $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(0, 4)$, this formula gives
$D_{\textrm{KL}}(P\|Q) \approx 0.318$ nats in one direction and
$D_{\textrm{KL}}(Q\|P) \approx 0.807$ nats in the other, so KL is not
symmetric. The triangle inequality fails for a different reason. Take three
unit-variance Gaussians centered at $0$, $1$, and $2$: the formula gives
$D_{\textrm{KL}} = \tfrac{1}{2}$ for each adjacent pair, yet $2$ for the outer
pair, and $2 > \tfrac{1}{2} + \tfrac{1}{2}$. Because KL grows like the *square*
of the distance between the means, it behaves like a squared Euclidean distance
rather than a true length.

Neither failure needs repair. Minimizing a divergence uses neither symmetry nor
the triangle inequality, and the asymmetry of KL turns out to be a genuine
modeling choice ([Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl)). Still, whenever a proof
needs to chain comparisons from $P$ to $Q$ and from $Q$ to $R$, the triangle
inequality becomes essential. Fortunately, the family we are about to construct
includes true metrics as well.

#### The f-Divergence Template <a id="sec_mdl-f-divergences" name="sec_mdl-f-divergences"></a>

Gibbs' inequality is what makes KL a valid divergence. Let us inspect its proof
closely, because any other function that shares the same two properties will
yield a divergence too.

First, rewrite KL as an expectation under $Q$ of a function of the density
ratio $u(x) = p(x)/q(x)$:

$$
D_{\textrm{KL}}(P\|Q) = \sum_x p(x) \log\frac{p(x)}{q(x)}
= \sum_x q(x)\, \frac{p(x)}{q(x)} \log\frac{p(x)}{q(x)}
= \mathbb{E}_{x \sim Q}\big[u(x) \log u(x)\big].
$$

Viewed this way, KL weights each outcome by $Q$ and penalizes its density ratio
through the function $u \log u$. Let us check this formula on our running
example from [Section 37.1](#sec_mdl-information_theory), the discrete pair
$P = (0.6, 0.3, 0.1)$ and $Q = (0.2, 0.5, 0.3)$. Here the ratios are $u = 3$,
$0.6$, and $\tfrac13$, weighted by $0.2$, $0.5$, and $0.3$:

$$
\begin{aligned}
0.2\,(3 \log 3) &+ 0.5\,(0.6 \log 0.6) + 0.3\,\big(\tfrac13 \log \tfrac13\big) \\
&= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
\end{aligned}
$$

matching the KL divergence we found earlier.

Second, look at the proof of non-negativity. In
[Section 37.1](#sec_mdl-information_theory), we applied Jensen's inequality once to
$-\log(q/p)$ under $P$. Run instead under $Q$ on the function $u \log u$, that
same one-step argument uses only two facts: the function is convex, and it
equals zero at $u = 1$. Nothing stops us from replacing $u \log u$ by any
function with those two properties. Let $f : (0, \infty) \to \mathbb{R}$ be
convex with $f(1) = 0$, and define $f(0) = \lim_{u \downarrow 0} f(u)$, which
may be $+\infty$. Assume for now that $p(x) = 0$ wherever $q(x) = 0$, written
$P \ll Q$, so that an expectation under $Q$ sees all of $P$. The
**f-divergence** of $P$ with respect to $Q$ is (Csiszar, 1967)

$$
D_f(P\|Q) = \mathbb{E}_{x \sim Q}\!\left[ f\!\left( \frac{p(x)}{q(x)} \right) \right].
$$

<p align="right">(37.3.2)</p>

<a id="eq_mdl-f-div-def" name="eq_mdl-f-div-def"></a>

Point by point, the ratio $u = p/q$ measures how much $P$ over- or
under-represents $x$ relative to $Q$, and $f$ assigns a penalty that vanishes
when $u = 1$. We call $f$ the *divergence function*. Much of the literature
calls it the generator of the divergence, and our code below stores these
functions in a dictionary named `generators`. In the prose, however, we reserve
the word *generator* for a network that produces samples, as in
[Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives).

To pin down when the divergence equals zero, we need one mild refinement of
convexity: we call $f$ *strictly convex at $1$* if some line through $(1, 0)$
lies strictly below $f$ everywhere else, meaning $f(u) > c\,(u - 1)$ for all
$u \neq 1$ and some slope $c$.

**Proposition (non-negativity).** *For any convex $f$ with $f(1) = 0$ and
$P \ll Q$,*

$$
D_f(P\|Q) \geq 0,
$$

*and if $f$ is strictly convex at $1$, then $D_f(P\|Q) = 0$ if and only if
$P = Q$.*

**Proof.** Jensen's inequality ([Jensen's Inequality](32_chapter_mdl-optimization.md#subsec_mdl-jensen)) states that
$\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ for any convex $f$ and random variable
$U$. Apply it to $U = u(x)$ with $x \sim Q$. Everything rests on a single
identity: the density ratio averages to one under $Q$, since
$\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$. Therefore

$$
D_f(P\|Q) = \mathbb{E}_Q[f(u)] \geq f(\mathbb{E}_Q[u]) = f(1) = 0.
$$

For the equality case, take the supporting line $c\,(u - 1)$ lying strictly
below $f$ away from $1$. Then $D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$,
and the gap is the expectation of $f(u) - c\,(u - 1)$, which is strictly
positive wherever $u \neq 1$. Hence $D_f(P\|Q) = 0$ forces $u(x) = 1$ at every
$x$ with $q(x) > 0$, meaning $P = Q$. $\blacksquare$

The identity $\mathbb{E}_Q[u] = 1$ that powered this proof has a second handy
consequence we will use repeatedly: adding any multiple $c\,(u - 1)$ to $f$
leaves every divergence unchanged, because $\mathbb{E}_Q[c\,(u - 1)] = 0$. The
functions $u \log u$ and $u \log u - u + 1$, for example, define the same KL
divergence.

So far we have assumed $P \ll Q$, yet our opening point-mass example violates
that condition. A generative model starts training in the same regime, with its
samples and the data occupying disjoint regions, so we must extend $D_f$ to
handle zeros in $q$. Outcomes with $p(x) = q(x) = 0$ contribute nothing. Where
$p(x) = 0 < q(x)$, the contribution is simply $q(x)\, f(0)$, as the definition
already says. Where $q(x) = 0 < p(x)$, the ratio blows up, so we define the
contribution as the limit of $q\, f(p/q)$ as $q \downarrow 0$. Substituting
$t = p/q$ rewrites this as $p\, f(t)/t$, whose limit is $p(x)\, f'(\infty)$
with $f'(\infty) := \lim_{t \to \infty} f(t)/t$. For a convex function $f$, the
secant $f(t)/t$ and the derivative $f'(t)$ share the same limit at infinity,
which explains the notation. Either $f(0)$ or $f'(\infty)$ may be $+\infty$.

Now apply this rule to the point masses $\delta_0$ and $\delta_d$ for any
$d \neq 0$. At $x = 0$ we have $q = 0 < p = 1$, and at $x = d$ we have
$p = 0 < q = 1$, so

$$
D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \qquad \textrm{for every } d \neq 0.
$$

Notice that $d$ has vanished from the right-hand side. This tells us something
far stronger than [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table) alone showed: *every*
f-divergence is constant on disjoint supports. It cannot distinguish a near
miss from a distant one, so a model trained on it gets zero gradient from the
distance separating the supports. For KL, $f(u) = u \log u$ gives $f(0) = 0$
and $f'(\infty) = \lim_{t \to \infty} \log t = \infty$, reproducing the first
row of [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table). The other two frozen rows follow as
soon as we write down their divergence functions.

#### Common Divergence Functions <a id="common-divergence-functions" name="common-divergence-functions"></a>

Each row of [Table: Common divergence functions](#tab_mdl-f-div-generators) corresponds to one choice of
$f$, and [Figure: Six divergence functions, with the smooth curves shifted by…](#fig_mdl-f-div-generators) plots six of these curves side by
side. The column $f''(1)$, recording the curvature at $u = 1$, will play a
central role in the next subsection.

Common divergence functions. Each row gives the function $f$ of one divergence, its curvature at $u = 1$, whether the divergence is symmetric, and whether it (or its square root) is a metric.

<a id="tab_mdl-f-div-generators" name="tab_mdl-f-div-generators"></a>

| Divergence | $f(u)$ | $f''(1)$ | Symmetric? | Metric? |
|:----|:----|:----|:----|:----|
| Kullback--Leibler (forward) | $u \log u$ | $1$ | no | no |
| reverse KL | $-\log u$ | $1$ | no | no |
| Pearson $\chi^2$ | $(u - 1)^2$ | $2$ | no | no |
| squared Hellinger $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | yes | $d_{\mathrm{H}}$ is a metric |
| total variation | $\tfrac{1}{2}\lvert u - 1 \rvert$ | none (corner) | yes | yes |
| Jensen--Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | yes | $\sqrt{\textrm{JS}}$ is a metric |
| $\alpha$-divergence ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | only at $\alpha = \tfrac{1}{2}$ | square root at $\alpha = \tfrac{1}{2}$ |

![Six divergence functions, with the smooth curves shifted by $f'(1)(u-1)$ so that each touches zero tangentially at $u=1$ without changing its divergence. Near $u=1$ the smooth curves are parabolas with the curvatures $1, 1, 2, \tfrac12, \tfrac14$ listed in the table, while total variation has a sharp corner instead. Away from $u=1$ they penalize disagreement very differently: reverse KL blows up as $u \to 0$, KL and $\chi^2$ grow superlinearly, and total variation grows linearly.](img/mdl-it-f-div-generators.svg)

<a id="fig_mdl-f-div-generators" name="fig_mdl-f-div-generators"></a>

**Reverse KL** uses $f(u) = -\log u$, because
$\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$.
Swapping the arguments of KL is therefore just another choice of $f$, so both
directions sit side by side in the same table. Exercise
[Divergence functions and argument order](#ex_mdl-divergences-distances-recover-kl-reverse-kl)a gives the general
recipe for swapping the arguments of any f-divergence.

**Total variation** uses $f(u) = \tfrac{1}{2}|u - 1|$, which simplifies to
$\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$.
We write it as $\textrm{TV}(P, Q)$. It is half the $\ell_1$ distance between
the probability vectors; on our running pair,
$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$. We will unpack what this
number means for distinguishing $P$ from $Q$ in [Total Variation, Pinsker's Inequality, and Data Processing](#sec_mdl-tv-pinsker).
On the point masses, its divergence function gives
$f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$, accounting for the third row of
[Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table).

**Pearson's $\chi^2$ divergence** uses the parabola $f(u) = (u - 1)^2$, giving
$\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$. On the running pair, it evaluates to
$0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$. Notice how heavily a mismatch is
weighted where $Q$ is small: the first outcome alone, where $q = 0.2$,
contributes $0.8$ of the total.

The **Jensen--Shannon divergence** (Lin, 1991) symmetrizes KL by comparing
both distributions against their even mixture $M = \tfrac{1}{2}(P + Q)$ (with
mass function $m$):

$$
\textrm{JS}(P, Q)
= \frac{1}{2} D_{\textrm{KL}}(P \,\|\, M)
+ \frac{1}{2} D_{\textrm{KL}}(Q \,\|\, M).
$$

<p align="right">(37.3.3)</p>

<a id="eq_mdl-js-def" name="eq_mdl-js-def"></a>

Because $M$ puts mass wherever either $P$ or $Q$ does, the ratios $p/m$ and
$q/m$ can never blow up: $p/m = 2p/(p + q) \leq 2$, so each KL term is at most
$\log 2$. Hence JS is symmetric and bounded, $0 \leq \textrm{JS}(P, Q) \leq \log 2$,
and it hits its ceiling $\log 2$ only when $P$ and $Q$ have disjoint supports
(where $p/m = 2$ wherever $p > 0$). Remarkably, its square root is a true
metric (Endres & Schindelin, 2003). Writing [Eq. 37.3.3](#eq_mdl-js-def) in terms
of the ratio $u$ yields the divergence function in the table (Exercise
[Divergence functions and argument order](#ex_mdl-divergences-distances-recover-kl-reverse-kl)c), which satisfies
$f(0) = f'(\infty) = \tfrac12 \log 2$. Their sum is $\log 2$, the second row of
[Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table). Our single identity
$D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ has now explained all three
frozen rows.

The **squared Hellinger divergence** is
$d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$. Its
square root $d_{\mathrm{H}}$ is simply the Euclidean distance between the
vectors $\sqrt{p}$ and $\sqrt{q}$, which immediately makes $d_{\mathrm{H}}$ a
metric (Exercise
[Metrics among divergences](#ex_mdl-divergences-distances-prove-that-total-variation)b).

The final row of the table is a continuous family inside the family, the
**$\alpha$-divergences** (Amari, 2016), generated by

$$
f_\alpha(u)=\frac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}.
$$

<p align="right">(37.3.4)</p>

<a id="eq_mdl-alpha-generator" name="eq_mdl-alpha-generator"></a>

For every $\alpha \neq 0, 1$, this function is convex with $f_\alpha(1) = 0$
and curvature $f_\alpha''(1) = 1$. As $\alpha \to 1$ it approaches
$u\log u - u + 1$, and as $\alpha \to 0$ it approaches $-\log u + u - 1$. Since
adding a multiple of $u - 1$ changes no divergence, the two limits recover
forward and reverse KL. Halfway between them, at $\alpha = \tfrac12$, we get
$2(\sqrt{u} - 1)^2$ (twice squared Hellinger), while $\alpha = 2$ gives half of
$\chi^2$. A single parameter $\alpha$ therefore interpolates smoothly from
reverse KL through Hellinger to forward KL and on to $\chi^2$ (Exercise
[Divergence functions and argument order](#ex_mdl-divergences-distances-recover-kl-reverse-kl)d connects this
family to Rényi's divergence).

Let us evaluate the first six rows on our running pair in both argument orders.
KL should print $0.396$ and $0.365$ nats, matching
[Section 37.1](#sec_mdl-information_theory), while TV and $\chi^2(P\|Q)$ should match
the hand calculations above.

<a id="divergences-distances-f-table" name="divergences-distances-f-table"></a>

```python
def f_divergence(f, p, q):
    """D_f(P||Q) = sum_x q(x) f(p(x)/q(x)); nats for KL/JS, else unitless."""
    return np.sum(q * f(p / q))

generators = {
    'KL':          lambda u: u * np.log(u),
    'reverse KL':  lambda u: -np.log(u),
    'chi^2':       lambda u: (u - 1) ** 2,
    'Hellinger^2': lambda u: (np.sqrt(u) - 1) ** 2,
    'TV':          lambda u: 0.5 * np.abs(u - 1),
    'JS':          lambda u: u / 2 * np.log(u) - (u + 1) / 2 * np.log((u + 1) / 2),
}

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
for name, f in generators.items():
    print(f'{name:12s} D_f(P||Q) = {f_divergence(f, p, q):.4f}   '
          f'D_f(Q||P) = {f_divergence(f, q, p):.4f}')
```

As expected, the KL row is asymmetric, and the reverse-KL row is simply the KL
row with its columns swapped. The $\chi^2$ row is asymmetric too ($1.0133$
against $0.8000$). By contrast, squared Hellinger ($0.1862$), TV ($0.4$), and
JS are symmetric, with JS at $0.0911$ nats sitting well below its ceiling of
$\log 2 \approx 0.693$. Six divergences have looked at the same pair of
distributions and returned values spanning an order of magnitude, from $0.09$
to $1.01$. Yet if we multiply KL by $2$, squared Hellinger by $4$, and JS by
$8$, the three rescaled values are $0.79$, $0.74$, and $0.73$. Why would three
quite different functions of the density ratio nearly agree, and where did the
factors $2$, $4$, and $8$ come from?

#### The Local Quadratic <a id="the-local-quadratic" name="the-local-quadratic"></a>

The curves in [Figure: Six divergence functions, with the smooth curves shifted by…](#fig_mdl-f-div-generators) behave very differently far
from $u = 1$. Near $u = 1$, however, they collapse into a single function up to
a constant factor, which is perhaps the most surprising property of the entire
family. Nothing later in this section depends on this subsection, so you can
skip it on a first reading.

Because adding a linear term $c\,(u - 1)$ leaves every divergence unchanged,
neither the value $f(1) = 0$ nor the slope $f'(1)$ affects $D_f$. The first
property that distinguishes one smooth divergence function from another is its
curvature $f''(1)$. Near $u = 1$, every smooth $f$ looks like the parabola
$\tfrac12 f''(1)(u - 1)^2$, and the expectation of $(u - 1)^2$ under $Q$ is
none other than the $\chi^2$ divergence,
$\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$. Let
$r = \max_x |u(x) - 1|$ measure how far the density ratio strays from $1$.

**Proposition (local quadratic).** *Let $P \ll Q$, let $0 < r < 1$, let $f$ be
three times differentiable on $[1 - r, 1 + r]$ with $|f'''| \leq B$ there, and
let $|u(x) - 1| \leq r$ for every $x$ with $q(x) > 0$. Then*

$$
\left| D_f(P\|Q) - \frac{f''(1)}{2}\, \chi^2(P\|Q) \right|
\leq \frac{B r}{6}\, \chi^2(P\|Q).
$$

<p align="right">(37.3.5)</p>

<a id="eq_mdl-f-div-local" name="eq_mdl-f-div-local"></a>

**Proof.** Since $f(1) = 0$, Taylor's theorem with remainder gives
$f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$ with
$|R(u)| \leq B |u - 1|^3 / 6$. Take $\mathbb{E}_Q$ term by term. The linear
term vanishes because $\mathbb{E}_Q[u - 1] = 0$, eliminating the only
first-order difference between one $f$ and another. The quadratic term becomes
$\tfrac12 f''(1)\, \chi^2(P\|Q)$, and the remainder satisfies
$\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$.
$\blacksquare$

In short, $D_f \approx \tfrac12 f''(1)\, \chi^2$ with a relative error
proportional to $r$: whenever $P$ is close to $Q$, all smooth f-divergences are
scalar multiples of one another. The factors $2$, $4$, and $8$ we applied to
KL, squared Hellinger, and JS are simply $2/f''(1)$, and the target all three
products approximate is $\chi^2(P\|Q) = 1.013$. On our running pair they still
fall about a quarter short, which is no surprise: the largest ratio is $3$, so
$r = 2$, outside the proposition's hypothesis $r < 1$. To watch the quadratic
approximation tighten, let us slide $P$ toward $Q$ along the line segment
$P_t = Q + t\,(P - Q)$. This scales every $u - 1$ by $t$, giving $r = 2t$. For
four smooth divergences, we print the ratio
$D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$, which should
converge to $1$ at a rate proportional to $t$.

<a id="mdl-divergences-distances-the-local-quadratic" name="mdl-divergences-distances-the-local-quadratic"></a>

```python
curvature = {'KL': 1.0, 'reverse KL': 1.0, 'Hellinger^2': 0.5, 'JS': 0.25}
for t in (0.5, 0.1, 0.01):
    p_t = q + t * (p - q)                     # moves P_t toward Q as t -> 0
    chi2 = f_divergence(generators['chi^2'], p_t, q)
    ratios = [f_divergence(generators[name], p_t, q) / (c / 2 * chi2)
              for name, c in curvature.items()]
    print(f't = {t:4}: ' + '  '.join(f'{name} {r:.3f}'
                                     for name, r in zip(curvature, ratios)))
```

At $t = 0.5$, the four divergences sit at roughly $75\%$ to $85\%$ of their
quadratic approximations; at $t = 0.1$ they exceed $91\%$, and at $t = 0.01$
they exceed $99\%$. Between the last two rows $t$ drops tenfold and each
shortfall drops nearly tenfold too, matching the linear factor $r$ in the
proposition. The bound itself is conservative: for KL at $t = 0.1$ we have
$r = 0.2$ and $|f'''(u)| = 1/u^2 \leq 1/0.8^2$, which allows a relative error
of about $10\%$, whereas the actual gap is only $4\%$. The takeaway for
optimization is practical: smooth f-divergences disagree meaningfully only on
distant distributions, which is the regime early in training when the model is
still far from the data.

Inside a parametric family, this common local quadratic is governed by the
Fisher information matrix
$\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ of [Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood). For
a small parameter step $\mathbf{h}$, the density ratio of
$q_{\boldsymbol{\theta} + \mathbf{h}}$ to $q_{\boldsymbol{\theta}}$ expands as
$u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$.
Therefore
$\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$, so every smooth $D_f$ has Hessian
$f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ at $\mathbf{h} = \mathbf{0}$. The
natural gradient of [Section 35.5](32_chapter_mdl-optimization.md#sec_mdl-adaptive-stochastic-methods), though
usually motivated by KL divergence, would yield the same update under any
smooth f-divergence. Total variation is the lone exception in our table: its
divergence function has a corner at $u = 1$ and no second derivative there, and
Exercise [Local quadratic regime](#ex_mdl-divergences-distances-sharpness-pinsker-coins-biases)b
explores how that changes its behavior as $P$ approaches $Q$.

### Forward and Reverse KL <a id="sec_mdl-fwd-vs-rev-kl" name="sec_mdl-fwd-vs-rev-kl"></a>

Maximum likelihood, the training criterion behind most models in this book,
minimizes KL divergence with the data in the first argument. Variational
inference minimizes KL divergence with the model in the first argument. Both
orders appear as separate rows in [Table: Common divergence functions](#tab_mdl-f-div-generators), and when
we fit a model $Q_{\boldsymbol{\theta}}$ (with density $q_{\boldsymbol{\theta}}$)
to a target $P$ that lies outside the model family, they push the model in
opposite directions:

* **Forward KL**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$,
  takes its expectation over the *truth*. Whenever $q_{\boldsymbol{\theta}}(x) \to 0$
  at a point where $p(x) > 0$, the divergence blows up. Forward KL is therefore
  *zero-avoiding*, or *mode-covering*: the model must stretch to cover every
  mode of the data, that is, every region where $p$ concentrates, even if that
  forces it to spill mass across empty regions $P$ never visits.
* **Reverse KL**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$,
  takes its expectation over the *model*. Here the model is penalized heavily
  for placing mass where the truth has none, while any mode the model ignores
  contributes nothing to the objective. Reverse KL is therefore *zero-forcing*,
  or *mode-seeking*: the model locks onto the portion of the target it can
  explain well.

In practice, the choice of direction is often settled by what we can actually
compute. Forward KL requires samples from $P$ and the density of the model, and
minimizing it is just maximum likelihood: [Cross-Entropy and the Entropy Floor](33_chapter_mdl-probability-statistics.md#subsec_mdl-nll-crossentropy)
shows that the average negative log-likelihood equals the cross-entropy from
the empirical distribution to the model, which differs from forward KL only by
a constant independent of $\boldsymbol{\theta}$. Reverse KL requires samples
from the model and the density of the target, and it works even when the target
density is known only up to a normalizing constant. Variational inference
([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)) sits in this setting: its target $P$ is a
posterior with an intractable normalizer, so it minimizes
$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ over tractable approximations
$Q_{\boldsymbol{\theta}}$.

When samples and densities are available on both sides, however, the direction
becomes a genuine design choice. A student network distilled from a teacher
 spreads out to cover everything the teacher
might say when the teacher comes first, and concentrates on the teacher's
likeliest outputs when the student comes first. Similarly, the KL penalty in
[Section 15.3](21_chapter_deep-reinforcement-learning.md#sec_regularized) places the learned policy first, keeping it away from
actions that the reference policy never takes.

If the model family contains $P$, both directions recover $P$. They part ways
when the model is *misspecified*, and the clearest illustration is fitting a
single Gaussian to a bimodal mixture. For forward KL, no optimization is even
needed. Because forward KL equals a constant minus $\mathbb{E}_P[\log q(X)]$,
its minimizer is the maximum-likelihood Gaussian with $P$ replacing the
empirical distribution, and maximum likelihood in an exponential family matches
the expected sufficient statistics ([Maximum Likelihood as Moment Matching](33_chapter_mdl-probability-statistics.md#subsec_mdl-moment-matching)):
$\mu^* = \mathbb{E}_P[X]$ and $(\sigma^*)^2 = \textrm{Var}_P(X)$, provided the
variance is finite. Reverse KL has no such closed-form solution, and it can
have a separate local minimum near each mode.

For the bimodal mixture
$P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$, we can predict
the forward fit in advance. Its mean is $0.7(-2) + 0.3(2) = -0.8$. Its variance
is the within-component variance plus the between-component variance, which for
weights $w_1$, $w_2$ and means separated by $\Delta$ equals $w_1 w_2 \Delta^2$,
giving $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$. For the reverse fit, we run a
derivative-free optimizer over $\boldsymbol{\theta} = (\mu, \log\sigma)$ from
two starting points, once at the origin and once near the smaller mode,
evaluating each KL by numerical quadrature on a grid. For each fit, the next
cell reports the mean, standard deviation, and both divergences.

<a id="divergences-distances-fwd-rev-kl" name="divergences-distances-fwd-rev-kl"></a>

```python
w, mus, sigmas = np.array([0.7, 0.3]), np.array([-2.0, 2.0]), np.array([0.6, 0.6])
x = np.linspace(-8.0, 8.0, 4001)

def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

log_p = lambda x: log_mix(x, w, mus, sigmas)

def log_q(x, theta):
    mu, log_sigma = theta
    return (-0.5 * np.log(2 * np.pi) - log_sigma
            - (x - mu) ** 2 / (2 * np.exp(2 * log_sigma)))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)

fwd = lambda th: kl(log_p(x), log_q(x, th), x)     # D_KL(P || Q_theta)
rev = lambda th: kl(log_q(x, th), log_p(x), x)     # D_KL(Q_theta || P)

th_fwd = optimize.minimize(fwd, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev = optimize.minimize(rev, x0=[0.0, 0.0], method='Nelder-Mead').x
th_rev2 = optimize.minimize(rev, x0=[2.5, -0.5], method='Nelder-Mead').x

print(f'{"fit":26s}{"mu":>8s}{"sigma":>7s}'
      f'{"forward KL":>12s}{"reverse KL":>12s}')
for name, th in [('forward-KL fit', th_fwd), ('reverse-KL fit', th_rev),
                 ('reverse-KL fit, 2nd start', th_rev2)]:
    print(f'{name:26s}{th[0]:+8.3f}{np.exp(th[1]):7.3f}'
          f'{fwd(th):12.3f}{rev(th):12.3f}')

d2l.plot(x, [np.exp(log_p(x)), np.exp(log_q(x, th_fwd)),
             np.exp(log_q(x, th_rev))], 'x', 'density',
         legend=['target P (mixture)', 'forward-KL fit', 'reverse-KL fit'],
         figsize=(6, 3))
```

The forward fit matches our calculation: $\mu = -0.800$ and
$\sigma = 1.929 \approx \sqrt{3.72}$. It is a broad bell curve draped over both
modes, putting substantial mass in the valley between them where $P$ has almost
none. The first reverse fit lands at $\mu = -1.998$, $\sigma = 0.603$: it hugs
the dominant component and leaves almost no mass on the minor one. Its reverse
KL, $0.356$ nats, is close to $\log(1/0.7) \approx 0.357$, the cost of treating
the $70\%$ component as if it were the entire distribution. When started near
the minor mode, the optimizer settles instead on $\mu = +1.995$, with reverse
KL $1.202$ nats, close to $\log(1/0.3) \approx 1.204$. Which mode a variational
approximation captures therefore depends on its initialization.

Because reverse KL averages under the model, any mode the model fails to visit
is never inspected. The objective only notices that the chosen mode carries
weight $0.7$ (or $0.3$) instead of $1$. That is why variational posteriors
notoriously underestimate uncertainty: here the reverse fit has standard
deviation $0.60$, whereas the target's is $1.93$.

The last two columns highlight how sharply the two criteria disagree on the
same model. Forward KL, the maximum-likelihood criterion, penalizes the
dominant-mode fit at $5.98$ nats (more than ten times the $0.558$ nats of the
broad fit) and the minor-mode fit at $14.5$ nats. In both cases, the dropped
mode sits more than six of the model's standard deviations away from its mean,
where $\log q$ is deeply negative (Exercise
[Cost of dropping a mode](#ex_mdl-divergences-distances-mode-dropping)c). Reverse KL ranks the
first two fits in the opposite order, $0.356$ nats against $1.27$: what it
cannot forgive is the broad fit's mass sitting in the empty valley between the
modes.

Our boundary rules for vanishing densities capture this contrast in the limit.
For forward KL, $f(u) = u \log u$ has $f'(\infty) = \infty$, so placing zero
model mass where $P$ has positive mass costs infinity, while $f(0) = 0$ means
placing model mass where $P$ has none adds no boundary term at all. For
reverse KL, $f(u) = -\log u$, those two values swap places.

### Total Variation, Pinsker's Inequality, and Data Processing <a id="sec_mdl-tv-pinsker" name="sec_mdl-tv-pinsker"></a>

Knowing that a divergence equals $0.4$ tells us very little on its own until we
know what that number actually guarantees. For total variation, the operational
meaning is completely transparent, and Pinsker's inequality passes much of that
meaning on to KL divergence.

#### Total Variation <a id="total-variation" name="total-variation"></a>

The divergence function $\tfrac12|u - 1|$ is the simplest entry in
[Table: Common divergence functions](#tab_mdl-f-div-generators): it penalizes only the absolute distance of
the ratio from $1$. Its divergence, half the $\ell_1$ distance between $p$ and
$q$, admits a second, equivalent form that makes the number immediately
interpretable. Total variation is the largest gap between the probabilities
that $P$ and $Q$ assign to any event $A$:

$$
\textrm{TV}(P, Q) = \frac{1}{2} \sum_x \lvert p(x) - q(x) \rvert
= \sup_{A} \,\lvert P(A) - Q(A) \rvert.
$$

<p align="right">(37.3.6)</p>

<a id="eq_mdl-tv-def" name="eq_mdl-tv-def"></a>

If $\textrm{TV}(P, Q) = 0.03$, no event whatsoever can separate the two
distributions by more than three percentage points. The supremum is achieved by
the event $A^\star = \{x : p(x) > q(x)\}$ of outcomes that $P$ favors over $Q$.
To verify this, pick any event $A$. Then
$P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$,
because switching from $A$ to $A^\star$ only adds non-negative terms and drops
non-positive ones. Since $\sum_x (p(x) - q(x)) = 0$, the positive and negative
parts of $p - q$ have equal total magnitude, so the right-hand side equals
$\tfrac12 \sum_x |p(x) - q(x)|$; the same bound applies to $Q(A) - P(A)$.

On our running pair, $A^\star$ consists of the first outcome alone, giving
$\textrm{TV} = 0.6 - 0.2 = 0.4$, as we found earlier. [Figure: Two equal-variance densities and the regions where they disagree](#fig_mdl-tv-area)
illustrates the same geometry for two continuous densities. Total variation is
also a true metric: both forms are manifestly symmetric, and the triangle
inequality follows directly from the $\ell_1$ formula (Exercise
[Metrics among divergences](#ex_mdl-divergences-distances-prove-that-total-variation)a).

![Two equal-variance densities and the regions where they disagree. The lobe where $p > q$ and the lobe where $q > p$ have equal area, and that common area is the total variation distance. The event attaining the supremum is $A^\star = \{p > q\}$, here the half-line left of the crossing: guessing $P$ there and $Q$ elsewhere is the optimal single-sample test.](img/mdl-it-tv-area.svg)

<a id="fig_mdl-tv-area" name="fig_mdl-tv-area"></a>

The supremum form gives TV a concrete statistical meaning. Imagine handing a
tester a single sample, drawn with equal probability $\tfrac12$ from $P$ or
from $Q$, and asking which distribution generated it. Any deterministic test
answers "$P$" when the sample falls in some region $A$, and "$Q$" otherwise,
succeeding with probability

$$
\tfrac12 P(A) + \tfrac12 \big(1 - Q(A)\big)
= \tfrac12 \big(1 + P(A) - Q(A)\big) \leq \tfrac12 \big(1 + \textrm{TV}(P, Q)\big),
$$

with equality at $A = A^\star$. Every test takes this form for some $A$ (a
randomized test merely averages deterministic ones and cannot do better), so
even the optimal tester beats a fair coin flip by at most $\textrm{TV}/2$. On
our running pair, the optimal test answers "$P$" on the first outcome and is
right $70\%$ of the time. Both the discriminator of a GAN (trying to tell real
data from generated samples) and a detector of machine-generated text are
testers of this kind, and total variation sets a hard ceiling on how accurate
either can be from a single sample.

#### Pinsker's Inequality <a id="pinsker-s-inequality" name="pinsker-s-inequality"></a>

Total variation bounds every statistical test, while KL divergence is what we
can usually compute or control in practice because neural network losses are
built from log-probabilities. Pinsker's inequality bridges the two: a small KL
divergence certifies that no test can reliably tell $P$ from $Q$. Policy trust
regions in [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) are a classic example: the monotonic improvement
guarantee is proved in terms of total variation, yet enforced through a bound
on KL.

**Proposition (Pinsker's inequality).** (Pinsker, 1964; Csiszar, 1967)
*For distributions $P$ and $Q$ on a finite or countable set,*

$$
\textrm{TV}(P, Q) \;\leq\; \sqrt{ \tfrac{1}{2}\, D_{\textrm{KL}}(P\|Q) }.
$$

<p align="right">(37.3.7)</p>

<a id="eq_mdl-pinsker" name="eq_mdl-pinsker"></a>

**Proof.** *Step 1: two outcomes.* Write $\textrm{Ber}(a)$ for a coin with
heads probability $a$. For $a \in [0, 1]$ and $b \in (0, 1)$, we have
$D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$
and $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$. We therefore
need to show that
$\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ is
non-negative. Fix $b$. Clearly $\rho(b) = 0$, the first derivative
$\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ also vanishes at
$a = b$, and for $0 < a < 1$ the second derivative is

$$
\rho''(a) = \frac{1}{a(1-a)} - 4 \geq 0,
$$

because $a(1-a) \leq \tfrac{1}{4}$. A convex function with both value and slope
zero at $a = b$ is non-negative everywhere on $(0, 1)$, and by continuity (with
$0 \log 0 = 0$) at the endpoints $a = 0$ and $a = 1$ as well. If $b$ is $0$ or
$1$, the KL divergence is infinite unless $a = b$, so the inequality holds
trivially.

*Step 2: reduction to two outcomes.* Let $A^\star = \{p > q\}$, and set
$a = P(A^\star)$ and $b = Q(A^\star)$, so that $\textrm{TV}(P, Q) = a - b$.
Coarsening the space by merging all outcomes inside $A^\star$ into one bucket
and all outcomes outside $A^\star$ into another can only *decrease* KL. That
follows from the log-sum inequality: for non-negative numbers $v_i$ and $w_i$,

$$
\sum_i v_i \log\frac{v_i}{w_i} \geq \big(\sum_i v_i\big) \log \frac{\sum_i v_i}{\sum_i w_i},
$$

which is itself one application of Jensen's inequality to $t \mapsto t\log t$.
Applying it separately to $A^\star$ and its complement gives

$$
D_{\textrm{KL}}(P\|Q) \;\geq\; D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) \;\geq\; 2(a - b)^2
= 2\,\textrm{TV}(P, Q)^2,
$$

which rearranges to [Eq. 37.3.7](#eq_mdl-pinsker). $\blacksquare$

On our running pair, Pinsker's inequality reads
$0.4 \leq \sqrt{0.396/2} = 0.445$, and we can trace Step 2 by hand. Merging the
second and third outcomes collapses the pair to two coins, $(0.6, 0.4)$ and
$(0.2, 0.8)$. Their TV distance remains $0.4$, their KL divergence drops from
$0.396$ to $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nats, and Step 1 lower
bounds that by $2\,(0.4)^2 = 0.32$.

For a coin of bias $0.6$ compared with a fair coin, KL is
$0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nats, while $2\,(0.1)^2 = 0.02$: for
nearly equal coins, Pinsker's inequality is almost tight. Crucially, however,
there is no useful converse. A model that puts $q = 0$ on a single rare outcome
has infinite KL even when its TV distance is tiny. The bound also becomes
vacuous for well-separated distributions, since TV can never exceed $1$: two
unit-variance Gaussians separated by $50$ have $\textrm{TV} \approx 1$, whereas
[Eq. 37.3.1](#eq_mdl-dd-gaussian-kl) gives KL $= 50^2/2 = 1250$ nats.

How tight is Pinsker's bound on typical distributions, and can the constant
$\tfrac12$ be improved? To check the first question, we sample $10{,}000$
random pairs of distributions on five outcomes uniformly from the simplex. To
check the second, we let two coins approach each other at $a = b = \tfrac12$:
Step 1 lost nothing to second order there, so the ratio
$\textrm{TV}/\sqrt{\textrm{KL}/2}$ should climb all the way to $1$.

<a id="divergences-distances-pinsker" name="divergences-distances-pinsker"></a>

```python
rng = np.random.default_rng()
pr, qr = rng.dirichlet(np.ones(5), 10000), rng.dirichlet(np.ones(5), 10000)
tv = 0.5 * np.abs(pr - qr).sum(axis=1)
kl_pq = np.sum(pr * np.log(pr / qr), axis=1)
ratio = tv / np.sqrt(kl_pq / 2)
print(f'TV / sqrt(KL/2) over 10,000 random pairs: median {np.median(ratio):.2f}, '
      f'max {ratio.max():.3f}')
for delta in (0.1, 0.01, 0.001):
    a, b = np.array([0.5, 0.5]), np.array([0.5 + delta, 0.5 - delta])
    print(f'coins 1/2 vs 1/2 + {delta:5}: TV / sqrt(KL/2) = '
          f'{delta / np.sqrt(kl_div(a, b) / 2):.6f}')
grid = np.linspace(0, 3, 100)
d2l.plot([kl_pq[:2000], grid], [tv[:2000], np.sqrt(grid / 2)], 'KL (nats)',
         'TV', legend=['random pairs', 'sqrt(KL/2)'], fmts=('.', '-'),
         xlim=[0, 3], figsize=(4.5, 3))
```

Every point in the scatter plot falls beneath the curve $\sqrt{\textrm{KL}/2}$.
The median pair sits near $0.8$ of the bound, and the tightest of the $10{,}000$
random pairs comes within a few hundredths of $1$. Once $\textrm{KL} > 2$, the
curve rises above $1$ and the bound becomes vacuous. For nearly fair coins, the
ratio climbs through $0.9899$, $0.9999$, and $0.999999$, confirming that the
constant $\tfrac{1}{2}$ cannot be tightened further (Exercise
[Local quadratic regime](#ex_mdl-divergences-distances-sharpness-pinsker-coins-biases)c).
Pinsker's original proof had a weaker constant; the sharp factor $\tfrac{1}{2}$
is due to Csiszar (1967) and, independently, to Kullback and Kemperman.

#### Data Processing <a id="subsec_mdl-f-div-data-processing" name="subsec_mdl-f-div-data-processing"></a>

Can a feature extractor, a quantizer, or any other post-processing step make
two distributions easier to tell apart? In Pinsker's proof, merging outcomes
could only decrease KL, and the chain rule of
[The Chain Rule for KL Divergence](#subsec_mdl-kl-chain-rule) showed the same for discarding one variable
of a pair.
The same principle holds for every f-divergence and
every form of processing. A *channel* $\kappa(y \mid x)$ is any rule,
deterministic or randomized, that transforms an input $x$ into an output $y$.
Passing $P$ through the channel produces the output distribution
$(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$, and passing $Q$ produces
$Q\kappa$ analogously.

**Proposition (data processing for f-divergences).** *For any channel $\kappa$,
convex $f$ with $f(1) = 0$, and $P \ll Q$ on a finite or countable set,*

$$
D_f(P\kappa \,\|\, Q\kappa) \;\leq\; D_f(P\|Q).
$$

<p align="right">(37.3.8)</p>

<a id="eq_mdl-f-div-dpi" name="eq_mdl-f-div-dpi"></a>

**Proof.** Since $\sum_y \kappa(y \mid x) = 1$, we can expand
$D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$. Fix
an output $y$ with $(Q\kappa)(y) > 0$. The normalized weights
$\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ sum to one over $x$, and averaging the
density ratios $p(x)/q(x)$ under these weights yields
$(P\kappa)(y)/(Q\kappa)(y)$. Applying Jensen's inequality to the inner sum
therefore bounds it below by
$(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$, which is the $y$-th term
of $D_f(P\kappa\|Q\kappa)$. Any output $y$ with $(Q\kappa)(y) = 0$ must have
$\kappa(y \mid x) = 0$ wherever $q(x) > 0$, hence $(P\kappa)(y) = 0$ as well,
contributing nothing to either side. Summing over $y$ completes the proof.
$\blacksquare$

No matter which divergence function we pick, processing data can never make two
distributions more distinguishable. In deep learning, this inequality is often
read in reverse: a divergence measured on learned features, quantized outputs,
or any other summary of the data is always a lower bound on the divergence
between the raw inputs. Merging outcomes in Pinsker's proof is simply the
deterministic channel $x \mapsto \mathbf{1}(x \in A^\star)$. On our running
pair, it lowered KL from $0.396$ to $0.382$, and it lowers $\chi^2$ from
$1.013$ to $0.16/0.2 + 0.16/0.8 = 1$. The KL special case is also the engine
behind the data-processing inequality for mutual information in
[The Data-Processing Inequality](#subsec_mdl-dpi).

An invertible transformation acts as a channel in both directions, forcing
equality in [Eq. 37.3.8](#eq_mdl-f-div-dpi): every f-divergence is invariant to
relabeling outcomes or rescaling the axes. By contrast, the last two rows of
[Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table) do change when you rescale the axis. What
those distances gain in geometric sensitivity to $d$, they give up in scale
invariance.

### The Fenchel Conjugate and the Critic Bound <a id="sec_mdl-f-gan-dual" name="sec_mdl-f-gan-dual"></a>

Suppose we have a generative network that produces samples from a distribution
$Q$, alongside a dataset of samples from the true distribution $P$. Neither
collection of samples gives us access to the density ratio $p(x)/q(x)$ required
by [Eq. 37.3.2](#eq_mdl-f-div-def). Can we still estimate $D_f$ from samples alone?
As it turns out, we can lower-bound any f-divergence using only expectations
under $P$ and $Q$, and that lower bound turns any divergence into an
adversarial training objective.

#### Derivation of the Bound <a id="derivation-of-the-bound" name="derivation-of-the-bound"></a>

The key tool is the convex conjugate from [The Convex Conjugate](32_chapter_mdl-optimization.md#subsec_mdl-convex-conjugate).
For a convex function $f$, its conjugate is defined by

$$
f^*(t) = \sup_{u}\, \big( ut - f(u) \big),
$$

so that $-f^*(t)$ is the vertical intercept of the tangent line to $f$ with
slope $t$ ([Figure: A convex divergence function, here $f(u)=u\log u$, is the upper…](#fig_mdl-f-gan-tangent-bound)). For $f(u) = u \log u$, the
supremum occurs where $\log u + 1 = t$, giving $f^*(t) = e^{t-1}$. Because a
convex function always lies above every one of its tangent lines, we obtain the
Fenchel--Young inequality:

$$
f(u) \geq ut - f^*(t) \quad \textrm{for all } t,
$$

<p align="right">(37.3.9)</p>

<a id="eq_mdl-fenchel-young" name="eq_mdl-fenchel-young"></a>

with equality whenever $t$ matches the slope of $f$ at $u$, namely
$t = f'(u)$.

![A convex divergence function, here $f(u)=u\log u$, is the upper envelope of its tangent lines. The tangent of slope $t$ has vertical intercept $-f^*(t)$, here $-e^{t-1}$. Keeping a single tangent gives the Fenchel--Young lower bound, and taking the supremum over slopes recovers $f(u)$. Applying this inequality pointwise to the density ratio yields the critic bound.](img/mdl-it-f-gan-tangent-bound.svg)

<a id="fig_mdl-f-gan-tangent-bound" name="fig_mdl-f-gan-tangent-bound"></a>

Now apply [Eq. 37.3.9](#eq_mdl-fenchel-young) *pointwise inside the divergence*,
letting the slope vary with $x$. Specifically, pick any function $T(x)$, called
the **critic**, and substitute $u = p(x)/q(x)$ and $t = T(x)$.

**Proposition (critic bound).** *Let $f$ be convex and differentiable with
$f(1) = 0$, let $P \ll Q$, and let $T$ be any critic with
$\mathbb{E}_P|T| < \infty$ and $\mathbb{E}_Q|f^*(T)| < \infty$. Then*

$$
D_f(P\|Q) \;\geq\; \mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))].
$$

<p align="right">(37.3.10)</p>

<a id="eq_mdl-f-gan-bound" name="eq_mdl-f-gan-bound"></a>

*Moreover, the supremum of the right-hand side over all critics equals
$D_f(P\|Q)$, and it is attained by $T^\star(x) = f'\big(p(x)/q(x)\big)$
wherever $T^\star$ is finite*
(Nguyen et al., 2010; Nowozin et al., 2016).

**Proof.** Multiply [Eq. 37.3.9](#eq_mdl-fenchel-young) at $u = p(x)/q(x)$ and
$t = T(x)$ by $q(x) \geq 0$:

$$
q(x)\, f\!\left(\frac{p(x)}{q(x)}\right)
\;\geq\; p(x)\, T(x) - q(x)\, f^*(T(x)).
$$

Summing (or integrating) over $x$ yields [Eq. 37.3.10](#eq_mdl-f-gan-bound). Because
Fenchel--Young holds with equality at $t = f'(u)$, choosing
$T^\star(x) = f'(p(x)/q(x))$ turns the inequality into an equality at every
$x$, and therefore in expectation as well. $\blacksquare$

Both terms on the right-hand side of [Eq. 37.3.10](#eq_mdl-f-gan-bound) are simple
expectations, of $T$ over real data and of $f^*(T)$ over generated samples,
requiring no explicit densities at all. We can therefore parameterize $T$ as a
neural network and train it on minibatches to maximize the bound. For KL
divergence, the bound reads
$D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ for
every critic $T$. The **f-GAN** of Nowozin et al. (2016) (after
which [Eq. 37.3.10](#eq_mdl-f-gan-bound) is also called the f-GAN bound) turns this
variational form into a two-player game: the critic maximizes the bound so that
it tracks the divergence, while the generator producing $Q$ minimizes it.
[Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives) implements and trains such pairs.

#### The Original GAN <a id="the-original-gan" name="the-original-gan"></a>

The original GAN of Goodfellow et al. (2014) falls right
out of this framework when we choose $f(u) = u\log u - (u+1)\log(u+1)$. Its
convex conjugate is $f^*(t) = -\log(1 - e^t)$ for $t < 0$. If we write the
critic as the logarithm of a discriminator $D(x) \in (0, 1)$, setting
$T = \log D$, the critic bound becomes the familiar binary cross-entropy game:

$$
\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]
= \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))].
$$

The optimal critic $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ corresponds to
the Bayes-optimal discriminator $D^\star = p/(p + q)$. Comparing with the
Jensen--Shannon divergence function $f_{\textrm{JS}}$ in
[Table: Common divergence functions](#tab_mdl-f-div-generators), we find that
$f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$: twice the
Jensen--Shannon function, plus a linear term in $u - 1$ (which changes no
divergence) and the constant $f(1) = -\log 4$ (which only shifts the value). At
$D^\star$, the minimax game therefore achieves $2\,\textrm{JS}(P, Q) - \log 4$,
which on our running pair equals $2(0.0911) - 1.386 = -1.204$.

#### Limits of the Bound <a id="limits-of-the-bound" name="limits-of-the-bound"></a>

In practice, the critic bound runs into two limitations, and we can measure the
first one directly. Because the bound is tight only at $T^\star$, an
undertrained critic reports less than the true divergence. Let us watch how a
critic closes that gap as it trains.

On our discrete running pair, expectations are simple sums and a critic is just
a vector of three numbers, one per outcome. Take the $\chi^2$ divergence, with
$f(u) = (u-1)^2$, conjugate $f^*(t) = t + t^2/4$, and optimal critic
$T^\star = 2(p/q - 1)$. (Here the conjugate takes the supremum over all real
$u$; Exercise [Conjugates and critics](#ex_mdl-divergences-distances-derive-convex-conjugate)a
derives it and checks that this loses nothing at $T^\star$.) Starting from
$T = 0$, where the bound is $0$, we run gradient ascent with step size $1$ on
the bound, whose derivative with respect to $T(x)$ is
$p(x) - q(x)\,\big(1 + T(x)/2\big)$. By the proposition, the ascent must climb
from below toward $\chi^2(P\|Q) = 1.0133$. As a sanity check, the final line
also evaluates an overconfident critic $2T^\star$ that points in the right
direction but overshoots by a factor of two.

<a id="divergences-distances-f-gan-bound" name="divergences-distances-f-gan-bound"></a>

```python
def fgan_bound(T, p, q, f_star):
    """E_P[T] - E_Q[f*(T)]: a lower bound on D_f(P||Q) for any critic T."""
    return np.sum(p * T) - np.sum(q * f_star(T))

chi2_star = lambda t: t + t ** 2 / 4    # conjugate of f(u) = (u - 1)^2
exact = f_divergence(generators['chi^2'], p, q)
T, bounds = np.zeros(3), []             # untrained critic: one number per outcome
for step in range(51):
    bounds.append(fgan_bound(T, p, q, chi2_star))
    T = T + (p - q * (1 + T / 2))       # ascent step 1 along p - q f*'(T)
shown = (0, 1, 2, 5, 10, 20, 50)
print(f'exact chi^2(P||Q) = {exact:.4f}')
print('steps ' + ''.join(f'{s:8d}' for s in shown))
print('bound ' + ''.join(f'{bounds[s]:8.4f}' for s in shown))
T_star = 2 * (p / q - 1)                # the optimal critic f'(p/q)
print(f'overconfident critic 2 T*: bound = '
      f'{fgan_bound(2 * T_star, p, q, chi2_star):.4f}')
d2l.plot(np.arange(51), [bounds, [exact] * 51], 'ascent steps', 'value',
         legend=['bound', 'chi^2(P||Q)'], figsize=(4.5, 2.8))
```

After five steps, the critic certifies $0.70$ out of $1.01$ (about $70\%$ of
the true divergence); after ten steps it reaches $90\%$, and after twenty
steps $99\%$. At no point does the bound overshoot the true value. Even the
overconfident critic $2T^\star$ reports zero, no better than an untrained
critic. With exact expectations, any adversarial divergence estimate is an
underestimate, and the number itself never reveals how much is missing. When
expectations are replaced by finite-sample averages, it remains a valid lower
bound (in expectation) only on fresh samples that were not used to train the
critic.

The gradient update also reveals where the missing divergence hides. Because
$T(x)$ moves at a rate proportional to $q(x)$, the critic learns slowest where
the model's samples are rarest. On our running pair, that is the first outcome,
where the density ratio is largest and most of the divergence lives
(Exercise [Conjugates and critics](#ex_mdl-divergences-distances-derive-convex-conjugate)b).

The second limitation brings us back to disjoint supports, now viewed from the
critic's perspective. Extending $T^\star = f'(p/q)$ formally beyond the
hypothesis $P \ll Q$, the ratio equals $\infty$ on the data support and $0$ on
the model support, so $T^\star$ takes the constant value $f'(\infty)$ on one
and $f'(0)$ on the other. Because the generator updates its parameters using
the gradient of the critic evaluated at its own samples, a critic that is
locally constant there provides zero gradient. The generator receives no signal
telling it which way to move.

Both limitations stem from the same root: the density ratio $p/q$. Finite
samples never hand us $p/q$ directly, and whenever the supports separate, the
ratio collapses to $0$ or $\infty$ and erases all trace of how far apart the
distributions sit. In [Section 37.4](#sec_mdl-test-functions-transport), we turn to
comparisons that do not rely on density ratios at all.

### Summary <a id="summary-3" name="summary-3"></a>

KL divergence is one member of a broad family: an f-divergence averages a
convex function of the density ratio $p/q$ under $Q$. Jensen's inequality
guarantees non-negativity for every member, all smooth members agree up to
their curvature $f''(1)$ when $P$ and $Q$ are close, and no post-processing of
the data can increase any f-divergence. Choosing the direction of KL is a
modeling decision: forward KL (maximum likelihood) stretches to cover every
mode, whereas reverse KL (variational inference) can lock onto a single one.
Operationally, the best single-sample test distinguishing $P$ from $Q$ succeeds
with probability $\tfrac12(1 + \textrm{TV})$, and Pinsker's inequality bounds
TV by $\sqrt{D_{\textrm{KL}}/2}$. Using the convex conjugate, any critic
lower-bounds $D_f$ via expectations over $P$ and $Q$ alone, which is how
adversarial training estimates divergences from samples. Yet every member
shares the same blind spot of the density ratio: on disjoint supports, $D_f$
freezes at the constant $f(0) + f'(\infty)$, regardless of how near or far the
supports lie.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-divergences-distances-recover-kl-reverse-kl" name="ex_mdl-divergences-distances-recover-kl-reverse-kl"></a>**Divergence functions and argument order.** Each row of
   [Table: Common divergence functions](#tab_mdl-f-div-generators) is one choice of $f$ in the
   template [Eq. 37.3.2](#eq_mdl-f-div-def).
    1. For a divergence function $f$, define $f^\diamond(u) = u\, f(1/u)$. Show that
       $f^\diamond$ is convex with $f^\diamond(1) = 0$ and that
       $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$. Compute $f^\diamond$ for the KL
       function $u \log u$ and for the $\chi^2$ function $(u - 1)^2$, and
       write the divergence that the second one defines as a sum over $x$.
    1. Adding $c\,(u - 1)$ to $f$ does not change the divergence.
       Show that $D_f$ is symmetric whenever
       $f^\diamond(u) = f(u) + c\,(u - 1)$ for some constant $c$. Check this
       condition for the rows of [Table: Common divergence functions](#tab_mdl-f-div-generators) that are
       marked symmetric, and show that
       $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ for the
       function [Eq. 37.3.4](#eq_mdl-alpha-generator). Use this identity to
       confirm the entry of the $\alpha$-divergence row in the "Symmetric?"
       column.
    1. Expand [Eq. 37.3.3](#eq_mdl-js-def) in terms of the ratio $u = p/q$ and
       recover the Jensen--Shannon
       function of [Table: Common divergence functions](#tab_mdl-f-div-generators).
    1. *Rényi divergence.* For $\alpha > 0$, $\alpha \neq 1$, define
       $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ (Renyi, 1961). Show that
       $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ and that $D_\alpha$ is an increasing function of
       $D_{f_\alpha}$. Deduce that $D_\alpha \geq 0$ and that $D_\alpha$
       satisfies the data-processing inequality [Eq. 37.3.8](#eq_mdl-f-div-dpi).
       Find $\lim_{\alpha \to 0} D_\alpha(P\|Q)$, and explain why it is $0$
       whenever $p$ and $q$ are positive on the same outcomes. Why does the
       Rényi family therefore *not* reach reverse KL as $\alpha \to 0$, while
       $D_{f_\alpha}$ does?

1. <a id="ex_mdl-divergences-distances-prove-that-total-variation" name="ex_mdl-divergences-distances-prove-that-total-variation"></a>**Metrics among divergences.** The last column of
   [Table: Common divergence functions](#tab_mdl-f-div-generators) records which divergences are
   metrics.
    1. Prove the triangle inequality for TV from its half-$\ell_1$ form.
    1. Show that the Hellinger distance $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$
       is the Euclidean distance between the vectors
       $\big(\sqrt{p(x)}\big)_x$ and $\big(\sqrt{q(x)}\big)_x$, so that
       $d_{\mathrm{H}}$ is a metric. Find three distributions on two outcomes
       for which both $d_{\mathrm{H}}^2$ and JS violate the triangle
       inequality.

1. <a id="ex_mdl-divergences-distances-mode-dropping" name="ex_mdl-divergences-distances-mode-dropping"></a>**Cost of dropping a mode.** A model $Q$ misses part of a data
   distribution $P$.
    1. Let $P = (1 - w)\, Q + w R$ with $0 < w < 1$, where $R$ is a
       distribution on a set to which $Q$ assigns probability zero. Compute
       $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$,
       $\textrm{TV}(P, Q)$ and $d_{\mathrm{H}}^2(P, Q)$ as functions of $w$.
       Which direction of KL penalizes the missing mass? How do the finite
       divergences behave as $w \to 0$?
    1. Now let
       $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ with
       separation $\Delta = |m_2 - m_1|$, and let the model
       $Q = \mathcal{N}(m_1, s^2)$ keep only the first component. Show that
       $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ for every $\Delta$, with
       equality in the limit $\Delta \to \infty$, and relate the limit to
       (a). Use the bound to explain the two reverse-KL values, $0.356$ and
       $1.202$ nats, that the fit of a Gaussian to the mixture prints.
    1. Assume that the components are well separated, so that almost every
       $x$ has non-negligible density under at most one of them. Show that
       $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$. Evaluate the approximation for
       the mixture of that experiment, and check it
       with `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)`. The experiment
       prints two values in its forward-KL column to compare with:
       $5.981$ nats at the reverse-KL fit, whose parameters
       $(-1.998, 0.603)$ are not quite $(-2, 0.6)$, and $0.558$ nats at the
       forward fit.

1. <a id="ex_mdl-divergences-distances-sharpness-pinsker-coins-biases" name="ex_mdl-divergences-distances-sharpness-pinsker-coins-biases"></a>**Local quadratic regime.** The proposition
   [Eq. 37.3.5](#eq_mdl-f-div-local) bounds the gap between $D_f$ and
   $\tfrac12 f''(1)\, \chi^2$.
    1. Exercise [Gaussian KL divergence](#ex_mdl-information-theory-gaussian-kl)b of
       [Section 37.1](#sec_mdl-information_theory) finds the order at which the two
       directions of the Gaussian KL divergence first differ. Which property
       of the KL and reverse-KL functions explains that order? Carry the
       Taylor expansion of the proof one term further, and show that the
       ratio which the local-quadratic experiment prints is
       $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$ with
       $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$, about $0.49$
       for the running pair. Compute $f'''(1)/f''(1)$ for the four functions.
       Why is the shortfall of reverse KL at $t = 0.01$ twice that of KL, and
       why do squared Hellinger and JS print the same value there?
    1. The total-variation function $\tfrac{1}{2}|u - 1|$ has no second
       derivative at $1$. Let $P_t = Q + t\,(P - Q)$ for
       $t \in (0, 1]$. How do $\textrm{TV}(P_t, Q)$ and
       $\chi^2(P_t\|Q)$ scale with $t$? Explain from this why Pinsker's
       inequality [Eq. 37.3.7](#eq_mdl-pinsker) bounds TV by the square root of
       KL and not by a multiple of KL.
    1. Let $P$ and $Q$ be coins with heads probabilities $b$ and
       $b + \delta$. Use the proposition to show that
       $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$.
       Exercise [Two-part code for a coin](#ex_mdl-information-theory-two-part-coin)a of
       [Section 37.2](#sec_mdl-coding-compression) obtains the same expansion
       directly from the Bernoulli KL divergence. The factor
       $1/\big(b(1-b)\big)$ is the Fisher information of the
       coin ([Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)). Find the limit of
       $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ as $\delta \to 0$, and the
       values of $b$ for which Pinsker's inequality is tight in this limit.
       The coin experiment that follows Pinsker's inequality takes
       $b = \tfrac{1}{2}$ and prints a ratio of $0.999999$ at
       $\delta = 10^{-3}$. Why does the ratio approach $1$ at the rate
       $\delta^2$ and not $\delta$?

1. <a id="ex_mdl-divergences-distances-hellinger-bretagnolle-huber" name="ex_mdl-divergences-distances-hellinger-bretagnolle-huber"></a>**Hellinger bounds and testing.** ● Pinsker's inequality is vacuous
   once $D_{\textrm{KL}} > 2$. Let
   $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$
   be the Bhattacharyya coefficient.
    1. Prove that $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$,
       using $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$.
    1. Prove that
       $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$
       with the Cauchy--Schwarz inequality of
       [Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops), and rewrite the
       bound as $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$.
    1. Use Jensen's inequality to show that
       $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$, and conclude
       the Bretagnolle--Huber inequality
       $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$
       (Bretagnolle & Huber, 1978; Canonne, 2022). For which values of
       $D_{\textrm{KL}}$ is it tighter than [Eq. 37.3.7](#eq_mdl-pinsker)?
    1. A test sees $n$ independent samples, all from $P$ or all from $Q$,
       each case with probability $\tfrac{1}{2}$. Use (c) and the
       additivity of KL over independent samples from
       [The Chain Rule for KL Divergence](#subsec_mdl-kl-chain-rule) to show that every test
       errs with probability at least $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$.
       How many samples does an error probability of at most $\eta$
       require? Why can Pinsker's inequality not give a bound of this kind?

1. <a id="ex_mdl-divergences-distances-derive-convex-conjugate" name="ex_mdl-divergences-distances-derive-convex-conjugate"></a>**Conjugates and critics.** The critic bound [Eq. 37.3.10](#eq_mdl-f-gan-bound)
   needs the conjugate $f^*$ of the divergence function.
    1. Derive the conjugate $f^*(t) = t + t^2/4$ of the $\chi^2$ function
       $f(u) = (u - 1)^2$, taking the supremum over $u \in \mathbb{R}$, and
       its optimal critic $T^\star = 2(p/q - 1)$. Redo the computation over
       the function's domain $u \in (0, \infty)$, and show that the
       supremum is $t + t^2/4$ for $t \geq -2$ and $-1$ for $t \leq -2$.
    1. Use the $\mathbb{R}$-conjugate. Show that for every critic $T$ the
       gap between $\chi^2(P\|Q)$ and the bound equals
       $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$. Deduce that a
       scaled critic $T = c\,T^\star$ certifies
       $\chi^2(P\|Q)\,(2c - c^2)$, which explains the value that the
       experiment prints for $2T^\star$. Show that one ascent step of the
       experiment multiplies $T(x) - T^\star(x)$ by $1 - q(x)/2$. Which
       outcome of the running pair accounts for most of the gap after ten
       steps, and why? For which step sizes does the ascent converge?
    1. Compute the conjugate of the total-variation function
       $f(u) = \tfrac{1}{2}|u - 1|$ over $u \in (0, \infty)$. Show that
       critics with values in $[-\tfrac{1}{2}, \tfrac{1}{2}]$ suffice to
       maximize the bound, and conclude that
       $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$
       over all functions $g$ with $|g| \leq \tfrac{1}{2}$, a supremum of
       the kind that [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd) studies. Which $g$ attains
       it?

[Discussions](https://d2l.discourse.group/t/36835)

## Test Functions and Transport <a id="sec_mdl-test-functions-transport" name="sec_mdl-test-functions-transport"></a>

A model whose samples miss the data learns nothing from an f-divergence: on
disjoint supports, every member of that family reduces to a constant
([The f-Divergence Template](#sec_mdl-f-divergences)), and a constant has zero gradient. That
diagnosis came from an extreme example, two point masses. Real distributions
usually have spread: two Gaussians overlap everywhere because their tails
never reach zero. Does a little overlap bring the gradient back? The f-divergences also left us with a practical burden: because
they depend on the density ratio $p/q$, which raw samples do not provide, we
had to train a critic network just to estimate the divergence
([The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)). Can we compare two distributions from samples
alone, with no critic at all?

To answer the first question with numbers, let the data distribution be
$P = \mathcal{N}(0, 1)$ and the model be $Q = \mathcal{N}(d, 1)$, the same
bell curve shifted by $d$ standard deviations, where $d$ is the model's single
parameter. Below, after importing the libraries we need, we evaluate the five
comparisons from [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table) on this pair along with
their slopes in $d$, which are the gradients the model would receive during
training. The formulas used in the code are derived in the previous section
and this one; for now, focus only on the printed numbers, which we will refer
to as the opening table.

<a id="mdl-test-functions-transport-test-functions-and-transport-1" name="mdl-test-functions-transport-test-functions-and-transport-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-test-functions-transport-test-functions-and-transport-2" name="mdl-test-functions-transport-test-functions-and-transport-2"></a>

```python
from scipy import optimize
from scipy.stats import norm
```

<a id="mdl-test-functions-transport-test-functions-and-transport-3" name="mdl-test-functions-transport-test-functions-and-transport-3"></a>

```python
def js(d, x=np.linspace(-12, 20, 6401)):
    """JS divergence of N(0, 1) and N(d, 1) by quadrature on the grid x."""
    log_p, log_q = norm.logpdf(x), norm.logpdf(x, loc=d)
    log_m = np.logaddexp(log_p, log_q) - math.log(2)    # log of the mixture
    terms = np.exp(log_p) * (log_p - log_m) + np.exp(log_q) * (log_q - log_m)
    return terms.sum() * (x[1] - x[0]) / 2

comparisons = {                       # N(0, 1) against N(d, 1), RBF ell = 1
    'KL': lambda d: d ** 2 / 2,
    'JS': js,
    'TV': lambda d: 2 * norm.cdf(d / 2) - 1,
    'MMD^2': lambda d: 2 / math.sqrt(3) * (1 - math.exp(-d ** 2 / 6)),
    'W1': lambda d: d}
h = 1e-3                              # step of the central difference
print('   d' + ''.join(f'{name:>8s} {"slope":>7s}' for name in comparisons))
for d in (0.5, 1.0, 2.0, 4.0, 8.0):
    print(f'{d:4.1f}' + ''.join(
        f'{f(d):8.3f} {(f(d + h) - f(d - h)) / (2 * h):7.1e}'
        for f in comparisons.values()))
```

When the two Gaussians are half a standard deviation apart, all five slopes
lie between $0.1$ and $1$, so any of these objectives would train the model
effectively. By $d = 8$, however, the Jensen--Shannon divergence has saturated at $0.693$
and total variation at $1.000$ (the same constants $\log 2$ and $1$ we saw for
disjoint point masses), and both slopes have fallen to roughly $10^{-4}$. Overlapping tails do not rescue them. The KL divergence still has a
healthy slope equal to $d$ itself, but only because a Gaussian model assigns
positive density to every data point; an implicit generator whose samples lie
on a low-dimensional surface has no such density. That leaves the two
distances that remained informative for point masses. $\textrm{MMD}^2$ grows
initially but stalls by $d = 8$, reaching $1.155$ with a slope below
$10^{-4}$. Only $W_1$ stays linear, equaling $d$ with a slope of $1$ at every
separation.

Neither MMD nor $W_1$ relies on the density ratio $p/q$. Instead, MMD compares
how $P$ and $Q$ *average* a class of functions: averages can be estimated
directly from samples, and the choice of function class governs how far apart
two distributions can be and still produce a useful signal. $W_1$ begins from a geometric question: how far must probability mass travel
to reshape one distribution into the other? Surprisingly, it turns out to be a
comparison of averages as well. Two results organize the rest of this section. Over a fixed
set of features, the comparison of averages admits a closed form with no
auxiliary network to train. Meanwhile, the minimum cost of moving mass equals
the largest gap in averages over functions of slope at most one, which is the
duality behind the Wasserstein GAN ([Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives)). Throughout,
$P$ denotes the data and $Q$ the model, and we work with concrete examples on
the real line.

### Integral Probability Metrics and MMD <a id="sec_mdl-ipm-mmd" name="sec_mdl-ipm-mmd"></a>

#### Classes of Test Functions <a id="classes-of-test-functions" name="classes-of-test-functions"></a>

Total variation is a proper metric, yet it still flattened out in the opening
table. Its variational form explains both why that happened and how to fix it:
total variation is the largest disagreement between $P$ and $Q$ over the
probability of any event $A$ ([Total Variation, Pinsker's Inequality, and Data Processing](#sec_mdl-tv-pinsker)), namely
$\textrm{TV}(P, Q) = \sup_A |P(A) - Q(A)|$. Since the probability of an event
is simply the expectation of its indicator function, total variation is a
supremum, taken over a class of functions, of the difference between two
averages. Nothing forces us to restrict ourselves to indicator functions.
Given any class $\mathcal{G}$ of *test functions* $g$, the **integral
probability metric** (IPM) (Muller, 1997) is defined as

$$
\textrm{IPM}_{\mathcal{G}}(P, Q)
= \sup_{g \in \mathcal{G}} \,\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{x \sim Q}[g(x)] \big).
$$

<p align="right">(37.4.1)</p>

<a id="eq_mdl-ipm-def" name="eq_mdl-ipm-def"></a>

Think of $\mathcal{G}$ as a panel of auditors, each scoring points in the
space; the IPM reports the largest gap in average score that any auditor on
the panel can uncover. Every class we consider is symmetric, meaning $-g$
belongs to $\mathcal{G}$ whenever $g$ does, so the gap is always non-negative
and symmetric in $P$ and $Q$. Whether the IPM vanishes only when $P = Q$, as
the word "metric" promises, depends on whether $\mathcal{G}$ is rich enough to
distinguish any two distinct distributions. The critic of
[The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual) played a similar auditing role, but with a crucial
difference: in the variational bound
$D_f(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$, the convex conjugate
$f^*$ automatically keeps an unconstrained critic $T$ in check. In an IPM, $g$
is averaged directly under both $P$ and $Q$, so nothing constrains $g$ except
membership in $\mathcal{G}$. Everything therefore hinges on choosing the right
class.

Three function classes take center stage here:

- Bounded functions with $|g| \leq \tfrac{1}{2}$ recover total variation. An
  indicator function minus $\tfrac{1}{2}$ satisfies this bound, the constant
  cancels in the difference of averages, and $g = \tfrac{1}{2}\,\textrm{sign}(p - q)$
  attains the supremum.
- Functions that are linear in a fixed set of features yield the **maximum
  mean discrepancy** (MMD) (Gretton et al., 2012), which we
  construct next.
- Functions with slope at most one yield the Wasserstein distance, covered in
  detail in [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport).

Why not simply choose the largest possible class $\mathcal{G}$ every time? A
useful class must satisfy two competing requirements, and making $\mathcal{G}$
too large breaks the first. First, sample averages must track true
expectations. While samples let us estimate expectations directly without a
density ratio, an overly rich panel of auditors will always find spurious gaps
between finite samples. For example, two independent samples of $1{,}000$
points drawn from the *same* continuous distribution share no points at all.
The indicator function of the first sample averages to $1$ on the first sample
and $0$ on the second, so the empirical total variation is $1$ regardless of
whether $P$ and $Q$ are identical. To avoid this, $\mathcal{G}$ must be small
or smooth enough to exclude such spiky functions.

Second, the gap should keep growing as $P$ and $Q$ move farther apart, which
requires $\mathcal{G}$ to contain functions that grow with distance. Total
variation has none: because its test functions are bounded by $\tfrac{1}{2}$,
its gap can never exceed $1$. The largest disagreement occurs on the event
$\{p > q\}$, which for the two Gaussians in the opening table is the half-line
$x < d/2$. Computing the probability of that half-line under both Gaussians
gives $\textrm{TV} = \Phi(d/2) - \Phi(-d/2) = 2\Phi(d/2) - 1$, where $\Phi$ is
the standard normal cumulative distribution function (CDF). That value reaches
$0.954$ at $d = 4$ and lies within $10^{-4}$ of $1$ at $d = 8$. Once a step
function separates the two bell curves almost completely, pushing them farther
apart changes the score by virtually nothing. Total variation fails both
requirements, and we will judge our next two classes against both.

#### Mean Features and Kernels <a id="mean-features-and-kernels" name="mean-features-and-kernels"></a>

Let us build a better class from the ground up, starting from the smallest
possible panel of auditors and testing each step on a single pair:
$P = \mathcal{N}(0, 1)$ against $Q = \mathcal{N}(0, 4)$, which share the same
mean but differ in variance.

Start with the simplest choice, linear test functions $g(x) = w\, x$ with
$|w| \leq 1$. Here
$\mathbb{E}_P g - \mathbb{E}_Q g = w\,(\mathbb{E}_P X - \mathbb{E}_Q X)$, so
taking the supremum over $|w| \leq 1$ gives $|\mathbb{E}_P X - \mathbb{E}_Q X|$,
the distance between the two means. That panel is blind to variance, and on
our test pair it reports $0$.

To see spread as well as location, add a second feature. Define the feature
map $\boldsymbol{\varphi}(x) = (x, x^2)$ and take linear combinations
$g(x) = \mathbf{w}^\top \boldsymbol{\varphi}(x)$ with $\|\mathbf{w}\| \leq 1$.
Writing $\mathbf{m}_P = \mathbb{E}_P[\boldsymbol{\varphi}(x)]$ for the *mean
feature* of $P$ (and similarly $\mathbf{m}_Q$ for $Q$), the gap in averages is
$\mathbb{E}_P g - \mathbb{E}_Q g = \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)$.
By the Cauchy--Schwarz inequality, the maximum of a linear function over the
unit ball is simply the Euclidean norm of its coefficient vector:

$$
\textrm{MMD}(P, Q) = \sup_{\|\mathbf{w}\| \leq 1} \mathbf{w}^\top(\mathbf{m}_P - \mathbf{m}_Q)
= \|\mathbf{m}_P - \mathbf{m}_Q\|.
$$

<p align="right">(37.4.2)</p>

<a id="eq_mdl-mmd-features" name="eq_mdl-mmd-features"></a>

Thus MMD is the distance between the mean feature vectors of $P$ and $Q$, and
the supremum has disappeared altogether. On our test pair, the mean features
are $\mathbf{m}_P = (0, 1)$ and $\mathbf{m}_Q = (0, 4)$, giving
$\textrm{MMD}^2 = 0^2 + 3^2 = 9$: the comparison now detects differences in
both means and second moments.

Next, expand the squared norm. Because the product of two expectations equals
the expectation of a product over independent draws, we can write
$\|\mathbf{m}_P\|^2 = \mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$
for independent $x, x' \sim P$. Doing the same for independent $y, y' \sim Q$
and the cross term gives
$\|\mathbf{m}_P - \mathbf{m}_Q\|^2 =
\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle +
\mathbb{E}\langle\boldsymbol{\varphi}(y), \boldsymbol{\varphi}(y')\rangle -
2\,\mathbb{E}\langle\boldsymbol{\varphi}(x), \boldsymbol{\varphi}(y)\rangle$.
Notice that the features $\boldsymbol{\varphi}(x)$ never appear alone; only
their inner products do. Defining the **kernel**
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x')\rangle$,
we obtain

$$
\textrm{MMD}^2(P, Q)
= \mathbb{E}_{x, x' \sim P}[k(x, x')] + \mathbb{E}_{y, y' \sim Q}[k(y, y')]
- 2\, \mathbb{E}_{x \sim P, y \sim Q}[k(x, y)].
$$

<p align="right">(37.4.3)</p>

<a id="eq_mdl-mmd2" name="eq_mdl-mmd2"></a>

This expression has an immediate geometric reading: the first two terms
measure average similarity *within* $P$ and *within* $Q$, while the third
measures similarity *across* them. When draws from $P$ and $Q$ intermingle,
within-sample and cross-sample similarities match and the three terms cancel;
when they separate into distinct clusters, the within terms dominate. Our
first step corresponds to the *linear kernel* $k(x, x') = x x'$, and our
second to the *quadratic kernel* $k(x, x') = x x' + x^2 x'^2$.

Even the quadratic kernel still has a blind spot: any two distributions with
the same mean and variance have distance zero. Adding $x^3$, then $x^4$, and
so on would never end. The decisive step is therefore to choose the kernel
directly as a similarity measure, without ever writing down a finite list of
features. The *RBF kernel* $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ treats two
points as similar when they lie within roughly a *length scale* $\ell$ of each
other. Although we chose it directly, it is still an inner product of
features: factoring it as
$e^{-x^2/(2\ell^2)}\, e^{-x'^2/(2\ell^2)}\, e^{x x'/\ell^2}$ and expanding the
last factor as a power series reveals an inner product over infinitely many
features $\varphi_j(x) = x^j e^{-x^2/(2\ell^2)} / (\ell^j \sqrt{j!})$ for
$j = 0, 1, 2, \ldots$, which are damped monomials of every order with rapidly
decaying weights. Our panel now contains infinitely many auditors, yet
evaluating its verdict still requires only the three averages in
[Eq. 37.4.3](#eq_mdl-mmd2). In $\mathbb{R}^n$, we simply replace $(x - x')^2$ with
$\|x - x'\|^2$ and nothing else changes.

With this kernel, no blind spot remains: $\textrm{MMD}(P, Q) = 0$ if and only
if $P = Q$ (Gretton et al., 2012), making RBF-MMD a true
metric. Kernels with this property are called *characteristic*; the linear and
quadratic kernels are not.

For Gaussians, we can evaluate the RBF expectations in closed form. If
$Z \sim \mathcal{N}(\mu, s^2)$, a standard Gaussian integral gives

$$
\mathbb{E}\big[e^{-Z^2/(2\ell^2)}\big]
= \Big(1 + \frac{s^2}{\ell^2}\Big)^{-1/2} \exp\!\Big(-\frac{\mu^2}{2(\ell^2 + s^2)}\Big).
$$

<p align="right">(37.4.4)</p>

<a id="eq_mdl-rbf-gaussian-integral" name="eq_mdl-rbf-gaussian-integral"></a>

Because the difference of two independent Gaussians is again Gaussian with the
sum of their variances, we can read off all three terms of [Eq. 37.4.3](#eq_mdl-mmd2)
immediately. On our test pair $\mathcal{N}(0, 1)$ versus $\mathcal{N}(0, 4)$
at $\ell = 1$, the differences $x - x'$, $y - y'$, and $x - y$ all have mean
zero and variances $2$, $8$, and $5$, yielding
$\textrm{MMD}^2 = 3^{-1/2} + 9^{-1/2} - 2 \cdot 6^{-1/2} \approx 0.094$. For
the two shifted Gaussians of the opening table, the same integral gives
$\tfrac{2}{\sqrt{3}}\big(1 - e^{-d^2/6}\big)$ (Exercise
[MMD in closed form](#ex_mdl-divergences-distances-q-mathcaln-delta)a). For the point masses
of [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table), there is no averaging to do at all, and
[Eq. 37.4.3](#eq_mdl-mmd2) immediately gives $1 + 1 - 2k(0, d) = 2 - 2e^{-d^2/2}$,
matching the fourth row of that table. In both cases, only the cross term
depends on $d$, and it decays rapidly once $d$ exceeds a few length scales.
The gap therefore flattens out, failing our second requirement: an RBF auditor
is smooth, but nearsighted.

#### Estimation from Samples <a id="estimation-from-samples" name="estimation-from-samples"></a>

Where a kernel shines is our first requirement: reliable estimation from
samples. Given finite samples from $P$ and $Q$, each expectation in
[Eq. 37.4.3](#eq_mdl-mmd2) becomes an average over pairs of points. To obtain an
unbiased estimator (Gretton et al., 2012), we omit the
diagonal terms pairing a point with itself, which would otherwise bias the
within-sample averages upward. Below, we evaluate this estimator on
$N = 1{,}000$ draws from $\mathcal{N}(0, 1)$ and $1{,}000$ draws from
$\mathcal{N}(0, 4)$ under the linear, quadratic, and RBF kernels, whose
population values we just computed as $0$, $9$, and $0.094$. For the RBF
kernel, we also test two additional pairs: a second independent sample from
$\mathcal{N}(0, 1)$ (population value $0$), and a shifted sample from
$\mathcal{N}(0.5, 1)$ (population value $0.047$ in the opening table). The
goal is to see how tightly the sample estimates track these population values.

<a id="divergences-distances-mmd" name="divergences-distances-mmd"></a>

```python
def mmd2_unbiased(x, y, k):
    """Unbiased MMD^2 between samples x and y for the kernel k(a, b)."""
    kxx = k(x[:, None], x[None, :])
    kyy = k(y[:, None], y[None, :])
    n, m = len(x), len(y)
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
            + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
            - 2 * k(x[:, None], y[None, :]).mean())

linear = lambda a, b: a * b                         # features phi(x) = x
quadratic = lambda a, b: a * b + a ** 2 * b ** 2    # features (x, x^2)
rbf = lambda a, b: np.exp(-(a - b) ** 2 / 2)        # RBF kernel, ell = 1

rng = np.random.default_rng()
n = 1000
x_p = rng.standard_normal(n)                # P = N(0, 1)
y_var = 2 * rng.standard_normal(n)          # N(0, 4)
y_same = rng.standard_normal(n)             # N(0, 1) again
y_shift = rng.standard_normal(n) + 0.5      # N(0.5, 1)
for name, y, k, pop in [
        ('linear,    N(0,1) vs N(0,4)', y_var, linear, 0.0),
        ('quadratic, N(0,1) vs N(0,4)', y_var, quadratic, 9.0),
        ('RBF,       N(0,1) vs N(0,4)', y_var, rbf,
         3 ** -0.5 + 9 ** -0.5 - 2 * 6 ** -0.5),
        ('RBF,       N(0,1) vs N(0,1)', y_same, rbf, 0.0),
        ('RBF,       N(0,1) vs N(0.5,1)', y_shift, rbf,
         2 / np.sqrt(3) * (1 - np.exp(-1 / 24)))]:
    print(f'{name:30s} MMD^2 = {mmd2_unbiased(x_p, y, k):+.4f}  '
          f'(population {pop:.4f})')
```

The linear kernel returns a number close to zero because the two means match.
Specifically, its unbiased estimate equals the squared difference of the two
sample means minus an estimate of that difference's variance, roughly
$(1 + 4)/1{,}000 = 0.005$; as a result, it rarely dips much below $-0.005$,
while about one run in twenty exceeds $+0.015$. The quadratic kernel lands
near $9$, give or take $3$, because fourth powers amplify sampling noise.
Under the RBF kernel, the estimate is roughly $0.094 \pm 0.03$ for the
variance-shifted pair and $0.047 \pm 0.02$ for the mean-shifted pair, so the
sampling error can be a noticeable fraction of the signal. Between two
independent samples from the *same* $\mathcal{N}(0, 1)$ distribution, however,
the RBF estimate is remarkably tight, staying within a few thousandths of zero
(and occasionally dipping slightly below it) because the first-order sampling
errors in the three averages cancel out. Where total variation reported a spurious gap of
$1$ between two samples from the same distribution, the RBF kernel sees none.

In short, the RBF estimator has relatively large error when measuring a
non-zero gap, yet extraordinary precision when $P = Q$. That makes it a
powerful *two-sample test*: with $1{,}000$ points per sample, an RBF
$\textrm{MMD}^2$ of even a few hundredths is strong evidence that the two
distributions differ, obtained without training a critic or evaluating a
single density.

#### The Witness <a id="the-witness" name="the-witness"></a>

Because an IPM is defined as a supremum, it is natural to ask which test
function actually achieved the maximum gap. For MMD, the supremum in
[Eq. 37.4.2](#eq_mdl-mmd-features) is attained by
$\mathbf{w}^\star \propto \mathbf{m}_P - \mathbf{m}_Q$. The resulting test
function, known as the **witness**, is
$g^\star(x) \propto \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}(x)\rangle = \mathbb{E}_P[k(x, X)] - \mathbb{E}_Q[k(x, Y)]$,
which again requires only kernel evaluations. For our shifted Gaussians
$\mathcal{N}(0, 1)$ and $\mathcal{N}(0.5, 1)$, the two densities are mirror
images across $x = 0.25$, so the population witness changes sign right at
$0.25$. Below, we estimate the witness from our samples on a grid and plot it
alongside the two densities. We also print $\mathbb{E}_P g - \mathbb{E}_Q g$
for the unscaled witness
$g = \langle \mathbf{m}_P - \mathbf{m}_Q, \boldsymbol{\varphi}\rangle$, which
equals $\|\mathbf{m}_P - \mathbf{m}_Q\|^2 = \textrm{MMD}^2$, estimated here
with the self-pairs included.

<a id="mdl-divergences-distances-integral-probability-metrics-and-mmd-1" name="mdl-divergences-distances-integral-probability-metrics-and-mmd-1"></a>

```python
g = lambda s: (rbf(s[:, None], x_p[None, :]).mean(axis=1)    # the unscaled
               - rbf(s[:, None], y_shift[None, :]).mean(axis=1))  # witness
grid = np.linspace(-4.0, 4.5, 400)
witness = g(grid)
print(f'witness changes sign at x = {grid[np.argmax(witness < 0)]:.2f}')
print(f'E_P g - E_Q g = {g(x_p).mean() - g(y_shift).mean():.4f}')
d2l.plot(grid, [witness / np.abs(witness).max(), norm.pdf(grid),
                norm.pdf(grid, loc=0.5)], 'x', '',
         legend=['witness (scaled)', 'p = N(0, 1)', 'q = N(0.5, 1)'],
         figsize=(5, 3))
```

As expected, the witness is positive where $P$ has higher density and negative
where $Q$ has higher density, crossing zero near $x = 0.25$ (with $1{,}000$
points per sample, the crossing fluctuates by a tenth or two across runs). The
printed gap matches the unbiased estimate from the previous cell to within
about $0.001$, with the small discrepancy coming from the self-pairs.

The tails of the witness plot reveal something even more important than the
crossing. To shrink the gap $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$, a generative
model must push each of its samples uphill along $g$, so the slope of the
witness at a model sample is the gradient signal that sample receives. Between
the two bell curves, the witness is steep and provides a strong pull toward
the data. A few length scales out in the tails, however, the witness flattens
to zero, leaving any distant model sample with almost no gradient. We are
seeing the $\textrm{MMD}^2$ column of the opening table from the vantage point
of a single sample.

Fixed-kernel MMD therefore plays two distinct roles in practice: as a
non-parametric two-sample test, and as a training objective for generative
models that avoids adversarial optimization (Li et al., 2015). For
instance, the kernel inception distance used to evaluate image generators
([Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan)) is simply the unbiased MMD estimator applied to deep
image features with a cubic kernel. Choosing the length scale $\ell$ carefully
is essential: at $\ell = 1$, the slope at $d = 8$ collapsed to
$7 \times 10^{-5}$ (Exercise
[MMD in closed form](#ex_mdl-divergences-distances-q-mathcaln-delta)b explores larger scales).
In practice, one often sets $\ell$ to the median pairwise distance between
samples or sums RBF kernels across multiple length scales, the strategy used
when training a GAN *generator* with MMD in [Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives).

### Optimal Transport and the Wasserstein Distance <a id="sec_mdl-optimal-transport" name="sec_mdl-optimal-transport"></a>

One column of the opening table never flattened out. $W_1$ kept a constant
slope of $1$ because it incorporates the geometry of the underlying space,
which f-divergences ignore and a fixed kernel sees only locally. Under
$W_1$, the point mass $\delta_{0.01}$ is close to $\delta_0$ simply because
its mass need only travel a distance of $0.01$. The idea goes back to 1781,
when Gaspard Monge asked how to move a pile of earth into a pit of equal
volume with the least total work. That minimum work is a natural measure of
how far apart two distributions are.

#### Transport Plans <a id="transport-plans" name="transport-plans"></a>

Consider two discrete distributions supported on the six points
$0, 1, \ldots, 5$ of the real line, with $P$ concentrated on the left and $Q$
on the right, as shown in the top left panel of
[Figure: Transport on the line](#fig_mdl-ot-transport-plan). To reshape $P$ into $Q$, we must specify
how much mass moves from each source $x$ to each destination $y$. Such a
*transport plan* is a joint distribution $\gamma$ over pairs $(x, y)$ whose
marginals are $P$ and $Q$: the total mass leaving each $x$ equals $P(x)$, and
the total mass arriving at each $y$ equals $Q(y)$. In probability theory, a
transport plan is also called a *coupling* of $P$ and $Q$. The
**Wasserstein-1 distance** (also known as the earth mover's distance) is the
minimum expected distance traveled over all valid plans. Writing $\Pi(P, Q)$
for the set of all couplings of $P$ and $Q$ on $\mathbb{R}^n$ with finite
first moments,

$$
W_1(P, Q) = \inf_{\gamma \in \Pi(P, Q)} \mathbb{E}_{(x, y) \sim \gamma}\big[ \|x - y\| \big].
$$

<p align="right">(37.4.5)</p>

<a id="eq_mdl-w1-primal" name="eq_mdl-w1-primal"></a>

The subscript $1$ refers to the first power of the distance; we will meet the
squared-distance version $W_2$ shortly. Between two point masses $\delta_0$
and $\delta_d$, there is only one possible plan, moving all mass from $0$ to
$d$, so $W_1(\delta_0, \delta_d) = |d|$, with gradient $\pm 1$ for $d \neq 0$.
For the two shifted Gaussians of the opening table, translating every point by
$d$ is a valid plan of cost $d$, and no plan can do better because
$\mathbb{E}_\gamma|x - y| \geq |\mathbb{E}_\gamma[x - y]| = d$ for every
coupling $\gamma$. In both cases, $W_1$ recovers the separation $d$ itself,
providing the clean gradient signal that f-divergences lack.

![Transport on the line. Top left: a transport plan between two distributions on six points; each ribbon carries mass from a point of $P$ (top) to a point of $Q$ (bottom), with width proportional to the mass moved. Bottom left: the CDFs of $P$ and $Q$; the shaded area between them is $1.7$. Right: for two point masses separated by $d$, the Jensen--Shannon divergence (in nats) stays flat at $\log 2$, whereas $W_1$ (in units of $x$) grows linearly with $d$.](img/mdl-it-ot-transport-plan.svg)

<a id="fig_mdl-ot-transport-plan" name="fig_mdl-ot-transport-plan"></a>

#### Kantorovich--Rubinstein Duality <a id="kantorovich-rubinstein-duality" name="kantorovich-rubinstein-duality"></a>

As a computational recipe, [Eq. 37.4.5](#eq_mdl-w1-primal) looks intimidating: it
minimizes over joint distributions $\gamma$, which are awkward even to
parameterize from samples. On finite point sets, however, it is a familiar
optimization problem: a linear program. The unknowns are the entries of the
plan, and both the transport cost and the marginal constraints are linear in
those entries. Every linear program has a *dual* problem that maximizes over
multipliers for its constraints ([The Dual Problem](32_chapter_mdl-optimization.md#subsec_mdl-dual-problem)). For
optimal transport, the dual replaces the search over joint distributions with
a maximization over a single function, and that reformulation is what makes
$W_1$ practical in deep learning.

**Proposition (Kantorovich--Rubinstein duality).** *For distributions $P$ and
$Q$ on $\mathbb{R}^n$ with finite first moments,*

$$
W_1(P, Q) = \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_{x \sim P}[g(x)] - \mathbb{E}_{y \sim Q}[g(y)] \big),
$$

<p align="right">(37.4.6)</p>

<a id="eq_mdl-kr-dual" name="eq_mdl-kr-dual"></a>

*where the supremum runs over all 1-Lipschitz functions $g$, meaning
$|g(x) - g(y)| \leq \|x - y\|$ for all $x, y$.*

An infimum over couplings has turned into a supremum over a single test
function: $W_1$ is precisely the IPM [Eq. 37.4.1](#eq_mdl-ipm-def) over functions
with slope at most $1$, the third class we promised earlier. A 1-Lipschitz
auditor cannot make sudden jumps, so it cannot memorize individual sample
points the way an indicator function does. Yet unlike bounded functions or RBF
kernels, it can grow without limit, satisfying our second requirement. On the
two shifted Gaussians of the opening table, for example, $g(x) = -x$ is
1-Lipschitz and has expectations $0$ under $P$ and $-d$ under $Q$, achieving a
gap of $d = W_1(P, Q)$. Better still, its gradient points toward the data with
magnitude $1$ everywhere, no matter how far a model sample lies from the data.

Because a neural network can approximate such a test function, the **WGAN**
(Arjovsky et al., 2017) trains the dual objective
[Eq. 37.4.6](#eq_mdl-kr-dual) directly, using a neural critic constrained to be
approximately 1-Lipschitz in the role of $g$. [Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives)
compares this objective with other adversarial losses and trains such a
critic, whose slope a gradient penalty pulls toward one.
[Section 16.4](22_chapter_generative-adversarial-networks.md#sec_gan_convergence) shows why later recipes center their penalties
at zero instead: a penalty that prefers unit slope keeps pushing a generator
that already matches the data, while one centered at zero only keeps the
critic's gradient small at the samples and enforces no Lipschitz constraint.
Keep in mind that when a critic is only
approximately Lipschitz and restricted to a neural architecture, the score it
reports is no longer exact $W_1$.

#### Transport on the Line <a id="transport-on-the-line" name="transport-on-the-line"></a>

We prove Kantorovich--Rubinstein duality in one dimension, where the argument
also delivers a closed-form formula requiring no optimization at all;
Peyre & Cuturi (2019) give the proof in higher dimensions. The intuition
is simply to count how much mass crosses each point $t \in \mathbb{R}$. To the
left of $t$ (including $t$), $P$ holds mass $F_P(t)$ and $Q$ holds mass
$F_Q(t)$, so any valid transport plan must move at least $|F_P(t) - F_Q(t)|$
of mass across $t$. Moreover, a parcel moved from $x$ to $y$ crosses every $t$
between $x$ and $y$, so its distance $|x - y|$ equals the length of the
interval of points it crosses. Summing over all parcels, the total transport
cost is the integral over $t$ of the total mass crossing $t$.

**Proposition ($W_1$ on the line).** *For distributions $P$ and $Q$ on
$\mathbb{R}$ with CDFs $F_P$, $F_Q$ and finite first moments,*

$$
W_1(P, Q) = \int_{-\infty}^{\infty} \lvert F_P(t) - F_Q(t) \rvert \, dt
= \sup_{\|g\|_{\textrm{Lip}} \leq 1}
\big( \mathbb{E}_P[g] - \mathbb{E}_Q[g] \big),
$$

<p align="right">(37.4.7)</p>

<a id="eq_mdl-w1-cdf" name="eq_mdl-w1-cdf"></a>

*so Kantorovich--Rubinstein duality holds on the real line.*

**Proof.** *Step 1: Every plan costs at least the area between the CDFs.* For
$(X, Y) \sim \gamma$, write
$|X - Y| = \int \mathbf{1}(t \textrm{ lies between } X \textrm{ and } Y)\, dt$.
Because the integrand is non-negative, we may exchange expectation and
integration:

$$
\begin{aligned}
\mathbb{E}_\gamma|X - Y|
&= \int \Big( \gamma(X \leq t < Y) + \gamma(Y \leq t < X) \Big)\, dt \\
&\geq \int \big| \gamma(X \leq t < Y) - \gamma(Y \leq t < X) \big|\, dt.
\end{aligned}
$$

The key step is simplifying the difference inside the last integral. Adding
and subtracting $\gamma(X \leq t, Y \leq t)$ gives
$\gamma(X \leq t < Y) - \gamma(Y \leq t < X) = \gamma(X \leq t) - \gamma(Y \leq t) = F_P(t) - F_Q(t)$,
since $\gamma$ has marginals $P$ and $Q$. Thus every transport plan costs at
least $\int |F_P - F_Q|$.

*Step 2: One plan achieves this lower bound.* Match quantiles directly: send
the lowest tenth of $P$ to the lowest tenth of $Q$, and so on up the line.
Formally, let $U$ be uniform on $(0, 1)$ and set $X = F_P^{-1}(U)$ and
$Y = F_Q^{-1}(U)$, where the quantile function
$F^{-1}(\lambda) = \inf\{x : F(x) \geq \lambda\}$ for $\lambda \in (0, 1)$
satisfies $F^{-1}(\lambda) \leq t$ if and only if $\lambda \leq F(t)$. This
defines a valid coupling because $\Pr(X \leq t) = \Pr(U \leq F_P(t)) = F_P(t)$
and similarly for $Y$. We call it the *monotone plan*, since $X$ and $Y$
increase together. Under this coupling,
$\gamma(X \leq t < Y) = \Pr\big(F_Q(t) < U \leq F_P(t)\big)$ and
$\gamma(Y \leq t < X) = \Pr\big(F_P(t) < U \leq F_Q(t)\big)$. At every $t$, at
least one of these two probabilities is zero, meaning the monotone plan never
sends mass in both directions across the same point. The inequality in Step 1
therefore holds with equality, so the minimum transport cost equals the area
between the CDFs.

*Step 3: No 1-Lipschitz test function beats any plan.* This *weak duality*
argument holds in every dimension. For any 1-Lipschitz function $g$ and any
coupling $\gamma$, we have $g(x) - g(y) \leq \|x - y\|$ pointwise; taking the
expectation under $\gamma$ immediately gives
$\mathbb{E}_P[g] - \mathbb{E}_Q[g] \leq \mathbb{E}_\gamma\|x - y\|$ (compare
the weak duality of [The Dual Problem](32_chapter_mdl-optimization.md#subsec_mdl-dual-problem)).

*Step 4: One 1-Lipschitz test function achieves the area.* It suffices to
consider functions of the form $g(x) = g(0) + \int_0^x g'(t)\, dt$ with
$|g'| \leq 1$: every such $g$ is 1-Lipschitz, and Step 3 already bounds all
others. The constant $g(0)$ cancels in $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$.
Rewriting
$\int_0^X g'(t)\,dt = \int_0^{\infty} g'(t)\, \mathbf{1}(X > t)\, dt - \int_{-\infty}^0 g'(t)\, \mathbf{1}(X \leq t)\, dt$
and exchanging expectation and integration (justified by Fubini's theorem from
[Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus), given the finite first moments) yields

$$
\mathbb{E}_P[g] - \mathbb{E}_Q[g] = \int_{-\infty}^{\infty} g'(t)\, \big( F_Q(t) - F_P(t) \big)\, dt.
$$

Choosing $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ turns the right-hand
side into $\int |F_P(t) - F_Q(t)|\, dt$. Combining all four steps, the
supremum over 1-Lipschitz functions is at least the area (Step 4) and at most
the minimum plan cost (Step 3), which equals the area (Steps 1 and 2).
$\blacksquare$

On the real line, then, $W_1$ is simply the area between the two CDFs, and for
two equal-sized samples it reduces to the mean absolute difference of the
sorted values (Exercise
[One-dimensional transport](#ex_mdl-divergences-distances-eqref-eq-mdl-w1)a). It is remarkable that
a full linear program collapses so cleanly. Let us verify this collapse on the
six-point example from [Figure: Transport on the line](#fig_mdl-ot-transport-plan). Across the five
intervals between adjacent atoms, the CDF gaps are $0.25$, $0.35$, $0.5$,
$0.35$, and $0.25$, summing to $1.7$, the shaded area in the figure. The code
below computes $W_1$ in three ways: by summing the five CDF gaps, by solving
the $36$-variable linear program over $6 \times 6$ transport matrices with row
sums $p$ and column sums $q$, and by constructing the monotone plan of Step 2
(where each route carries the overlap of the corresponding quantile intervals)
and evaluating its cost. Finally, it checks whether the linear program
returned the monotone plan.

<a id="divergences-distances-w1" name="divergences-distances-w1"></a>

```python
atoms = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
p_w = np.array([0.30, 0.20, 0.25, 0.10, 0.10, 0.05])
q_w = np.array([0.05, 0.10, 0.10, 0.25, 0.20, 0.30])

F_p, F_q = np.cumsum(p_w), np.cumsum(q_w)
w1_cdf = np.sum(np.abs(F_p - F_q)[:-1] * np.diff(atoms))

C = np.abs(atoms[:, None] - atoms[None, :])      # cost matrix |x_i - y_j|
n_atoms = len(atoms)
A_eq = np.zeros((2 * n_atoms, n_atoms * n_atoms))
for i in range(n_atoms):
    A_eq[i, i * n_atoms:(i + 1) * n_atoms] = 1   # row sums    = p
    A_eq[n_atoms + i, i::n_atoms] = 1            # column sums = q
res = optimize.linprog(C.ravel(), A_eq=A_eq,
                       b_eq=np.concatenate([p_w, q_w]), method='highs')
plan_lp = res.x.reshape(n_atoms, n_atoms)
# Monotone plan (Step 2): source i holds the quantiles (F_p[i-1], F_p[i]],
# destination j holds (F_q[j-1], F_q[j]]; route i -> j carries their overlap
lo_p, lo_q = F_p - p_w, F_q - q_w
mono = np.clip(np.minimum(F_p[:, None], F_q[None, :])
               - np.maximum(lo_p[:, None], lo_q[None, :]), 0, None)
print(f'W1 from the CDF gaps     : {w1_cdf:.4f}')
print(f'W1 from the LP           : {res.fun:.4f}')
print(f'cost of the monotone plan: {np.sum(mono * C):.4f}')
print(f'LP plan = monotone plan  : {np.allclose(plan_lp, mono)}, '
      f'mass the LP plan moves leftward: {np.tril(plan_lp, -1).sum():.2f}')
```

All three methods agree on $W_1 = 1.7$: summing five CDF gaps gives the exact
same answer as solving a $36$-variable linear program. The last line, however,
holds a small surprise: the linear program did not return the monotone plan.
Instead, it found a different plan with the exact same cost, which likewise
moves zero mass to the left.

The optimal $W_1$ plan is therefore not unique here, and the reason is easy to
spot. Because $F_P \geq F_Q$ everywhere, no mass ever needs to move leftward.
For *any* plan that moves mass strictly rightward ($y \geq x$), we have
$|x - y| = y - x$, so its total cost equals the difference of the two means,
$3.35 - 1.65 = 1.7$, regardless of how the routes cross. The monotone plan
drawn in the figure is simply one of many equally good plans.

Two tools that appear elsewhere in the book replace the absolute distance with
its square: the Fréchet inception distance for evaluating image generators
([Section 16.5](22_chapter_generative-adversarial-networks.md#sec_dcgan)), and minibatch optimal transport in flow matching, which
pairs noise with data by minimizing squared distance
([Section 38.7](35_chapter_mdl-dynamics.md#sec_mdl-flow-matching-transport)). The **Wasserstein-2 distance**
averages the squared distance and takes the square root afterwards:
$W_2(P, Q) = \big(\inf_{\gamma} \mathbb{E}_\gamma \|x - y\|^2\big)^{1/2}$.
Under a squared cost, crossing two transport ribbons always costs strictly
more than uncrossing them, so on the line the monotone plan becomes the
*unique* optimum (Exercise
[One-dimensional transport](#ex_mdl-divergences-distances-eqref-eq-mdl-w1)d). Between two
one-dimensional Gaussians with means $\mu_1, \mu_2$ and standard deviations
$\sigma_1, \sigma_2$, it evaluates cleanly to
$W_2^2 = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$ (Exercise
[$W_2$ between Gaussians and the Fréchet distance](#ex_mdl-test-functions-transport-w2-gaussians)a). The Fréchet inception
distance is the multivariate counterpart of this formula applied to Gaussians
fitted to image features, with covariance matrices replacing the variances.

#### Entropic Regularization and Sinkhorn Iterations <a id="subsec_mdl-sinkhorn" name="subsec_mdl-sinkhorn"></a>

This subsection may be skipped on a first reading. Beyond one dimension, there
is in general no closed-form CDF formula, and the linear program over $N$
points on each side has $N^2$ variables. The standard way to make optimal
transport fast and differentiable is **entropic regularization**
(Cuturi, 2013): given a cost matrix $\mathbf{C}$ and a regularization
strength $\varepsilon > 0$, we add
$\varepsilon \sum_{ij} \gamma_{ij} (\log \gamma_{ij} - 1)$ to the transport
cost $\sum_{ij} \gamma_{ij} C_{ij}$. Because any valid plan satisfies
$\sum_{ij}\gamma_{ij} = 1$, this extra term equals $-\varepsilon$ times the
entropy of $\gamma$ plus a constant; it discourages plans that concentrate all
their mass on a few sharp routes. Entropic regularization is what turned
optimal transport into a practical loss function for deep learning, enabling
generative models to be trained directly on regularized transport costs
(Genevay et al., 2018).

Remarkably, the regularized problem solves almost in closed form. Forming the
Lagrangian ([The Dual Problem](32_chapter_mdl-optimization.md#subsec_mdl-dual-problem)) with a multiplier $\xi_i$ for
each row-sum constraint $\sum_j \gamma_{ij} = p_i$ and a multiplier $\zeta_j$
for each column-sum constraint $\sum_i \gamma_{ij} = q_j$, and setting the
derivative with respect to $\gamma_{ij}$ to zero, we obtain
$C_{ij} + \varepsilon \log \gamma_{ij} - \xi_i - \zeta_j = 0$, or
$\gamma_{ij} = e^{-(C_{ij} - \xi_i - \zeta_j)/\varepsilon}$. Each route
carries mass decaying exponentially in how far its cost $C_{ij}$ exceeds
$\xi_i + \zeta_j$, measured in units of $\varepsilon$. In matrix form,

$$
\boldsymbol{\gamma}_\varepsilon = \textrm{diag}(\mathbf{a})\, \mathbf{K}\, \textrm{diag}(\mathbf{b}),
\qquad \mathbf{K} = e^{-\mathbf{C}/\varepsilon} \textrm{ (entrywise)},
$$

<p align="right">(37.4.8)</p>

<a id="eq_mdl-sinkhorn-form" name="eq_mdl-sinkhorn-form"></a>

where $\mathbf{a} = e^{\boldsymbol{\xi}/\varepsilon}$ and
$\mathbf{b} = e^{\boldsymbol{\zeta}/\varepsilon}$ are positive scaling
vectors. The regularized plan is simply the *Gibbs kernel* $\mathbf{K}$ (a
matrix of positive weights, unrelated to the kernels of MMD), rescaled row by
row and column by column. Only $\mathbf{a}$ and $\mathbf{b}$ remain to be
found, and each set of marginal constraints determines one of them: with
$\mathbf{b}$ fixed, setting $\mathbf{a} = \mathbf{p} / (\mathbf{K}\mathbf{b})$
(entrywise) enforces the row sums $\mathbf{p}$; with $\mathbf{a}$ fixed,
setting $\mathbf{b} = \mathbf{q} / (\mathbf{K}^\top \mathbf{a})$ enforces the
column sums $\mathbf{q}$.

The **Sinkhorn iterations** alternate these two updates, updating $\mathbf{b}$
and then $\mathbf{a}$ until both marginals match. After the $\mathbf{a}$
update the row sums are exact, so we stop once the column sums match
$\mathbf{q}$ within $10^{-9}$. Every step requires only two matrix-vector
products, making the algorithm fast on GPUs and trivial to differentiate
through. Below we report the *entropic cost*, meaning the transport cost
$\sum_{ij} (\gamma_\varepsilon)_{ij} C_{ij}$ of the regularized plan (without
the entropy penalty). As $\varepsilon \to 0$, this cost approaches the exact
unregularized optimum, but convergence slows dramatically
(Peyre & Cuturi, 2019) and the entries of $\mathbf{K}$ can underflow;
production implementations therefore work in log-space on $\log \mathbf{a}$
and $\log \mathbf{b}$ (Exercise
[Entropic transport and Sinkhorn divergences](#ex_mdl-divergences-distances-sinkhorn-divergences)b).

To see how small $\varepsilon$ must be, and how expensive a small
$\varepsilon$ becomes, we apply Sinkhorn to the six-point example with the
squared cost $C_{ij} = (x_i - x_j)^2$, where the monotone plan of
[Figure: Transport on the line](#fig_mdl-ot-transport-plan) is the unique optimum and its ten active
routes cost $W_2^2 = 3.5$. The cell below verifies this optimum with a linear
program and runs Sinkhorn at three values of $\varepsilon$, reporting the
iteration count, entropic cost, and number of routes carrying mass above
$10^{-3}$.

<a id="divergences-distances-sinkhorn" name="divergences-distances-sinkhorn"></a>

```python
def sinkhorn(p, q, C, eps, tol=1e-9, max_iters=10 ** 6):
    """Entropic OT by Sinkhorn iterations, stopped once the column sums are
    within tol of q (L1); returns the plan, its cost and the iterations."""
    K = np.exp(-C / eps)                         # the Gibbs kernel
    a = np.ones_like(p)
    for it in range(1, max_iters + 1):
        b = q / (K.T @ a)                        # match the column sums
        a = p / (K @ b)                          # match the row sums ...
        if np.abs(b * (K.T @ a) - q).sum() < tol:  # ... columns still right?
            break
    plan = a[:, None] * K * b[None, :]
    return plan, np.sum(plan * C), it

C2 = (atoms[:, None] - atoms[None, :]) ** 2      # squared cost (x_i - y_j)^2
res2 = optimize.linprog(C2.ravel(), A_eq=A_eq,
                        b_eq=np.concatenate([p_w, q_w]), method='highs')
print(f'squared cost, LP optimum : {res2.fun:.5f}')
plans, eps_values = [], (2.0, 0.5, 0.1)
for eps in eps_values:
    plan, cost, iters = sinkhorn(p_w, q_w, C2, eps)
    plans.append(plan)
    print(f'epsilon = {eps}: {iters:6d} iterations, entropic cost = '
          f'{cost:.5f}, routes above 1e-3 = {(plan > 1e-3).sum()}')
d2l.show_heatmaps(d2l.tensor(np.stack(plans)[None]), 'destination j',
                  'source i', titles=[f'epsilon = {e}' for e in eps_values],
                  figsize=(9, 2.8), cmap='Blues')
```

The linear program confirms $W_2^2 = 3.5$. At $\varepsilon = 2$, the
regularized plan smears each source's mass across many destinations ($25$ of
the $36$ routes carry more than $10^{-3}$), pushing the cost up to $4.06$. At
$\varepsilon = 0.5$, the plan tightens to $14$ active routes with cost $3.57$.
By $\varepsilon = 0.1$, only the ten routes of the monotone plan survive, and
the cost reaches $3.50002$, within $2 \times 10^{-5}$ of the exact optimum. In
the heatmaps, a blurry band sharpens into a clean staircase. The natural scale
for $\varepsilon$ is the cost gap between competing routes, which is of order
$1$ on this grid; setting $\varepsilon$ to a tenth of that scale recovers the
optimum accurately.

The iteration counts reveal the catch. Sinkhorn needed about $50$ iterations
at $\varepsilon = 2$ and about $190$ at $\varepsilon = 0.5$, but roughly
$150{,}000$ at $\varepsilon = 0.1$. Cutting $\varepsilon$ by a factor of five
increased the work by a factor of more than $800$. Sinkhorn iterations are fast
only when you can afford a blurred transport plan (Exercise
[Sinkhorn iterations at small $\varepsilon$](#ex_mdl-test-functions-transport-sinkhorn-iterations)b tracks this
growth quantitatively).

### Fixed Kernels and Trained Critics <a id="fixed-kernels-and-trained-critics" name="fixed-kernels-and-trained-critics"></a>

MMD and $W_1$ split our two requirements right down the middle. A fixed kernel
defines a small, smooth function class: MMD reduces to three sample averages,
and its estimation error from $N$ points decays as $O(N^{-1/2})$ in *any*
dimension (Gretton et al., 2012). Kernels do not escape the
curse of dimension that way, unfortunately. The error rate is dimension-free,
but the size of the signal is not: with a fixed kernel, the population MMD
between two given distributions typically shrinks as the dimension grows
(Ramdas et al., 2015), which is why the kernel inception
distance and MMD losses are computed on learned features, not on raw pixels.
A fixed kernel also loses sight of the data beyond a few length scales. By
contrast, 1-Lipschitz functions provide a
steady gradient at every separation, which is exactly what a model far from
its data needs. However, even though they cannot jump like indicators, the
class of all 1-Lipschitz functions is still enormous in high dimensions: for
two samples in dimension $n > 2$, the empirical $W_1$ error decays only as
$O(N^{-1/n})$ (Weed & Bach, 2019). In $100$ dimensions, halving that
estimation error would require $2^{100}$ times as much data. Nobody estimates
$W_1$ directly from high-dimensional samples that way. Instead, a WGAN critic
searches over a much smaller class of neural networks, while Sinkhorn
iterations handle smaller discrete matching problems.

Both kernels and adversarial critics start by drawing samples from the model.
For some generative models, sampling itself is the bottleneck, and
[Section 37.5](#sec_mdl-scores) asks how we can compare two distributions without
drawing model samples at all.

### Summary <a id="summary-4" name="summary-4"></a>

Overlapping tails do not rescue f-divergences: when two unit Gaussians sit
eight standard deviations apart, both the Jensen--Shannon divergence and total
variation have slopes near $10^{-4}$. Integral probability metrics sidestep
density ratios by comparing how $P$ and $Q$ average a class of test functions,
and the choice of class determines both sample efficiency and how far the
metric can see. Test functions linear in fixed features yield MMD, the
distance between mean feature vectors: it evaluates in closed form as three
kernel averages with no critic to train, and estimates at rate $O(N^{-1/2})$
regardless of dimension, though the MMD itself tends to shrink as the
dimension grows and an RBF kernel goes blind beyond a few length scales. Functions of slope at most one yield $W_1$, the minimum mass-times-distance
cost of transporting $P$ into $Q$, which maintains slope one at every
separation and underpins the Wasserstein GAN critic. In one dimension, $W_1$
collapses to the area between the two CDFs; in higher dimensions, it requires
either a trained critic or, on small discrete problems, Sinkhorn iterations
with entropic regularization.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-divergences-distances-q-mathcaln-delta" name="ex_mdl-divergences-distances-q-mathcaln-delta"></a>[code] **MMD in closed form.** Use the Gaussian integral
   [Eq. 37.4.4](#eq_mdl-rbf-gaussian-integral) for the RBF kernel with length scale
   $\ell$, with $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(d, 1)$.
    1. Show that
       $\textrm{MMD}^2 = \frac{2\ell}{\sqrt{\ell^2 + 2}}
       \big(1 - e^{-d^2/(2(\ell^2 + 2))}\big)$, and check that $\ell = 1$
       gives the $\textrm{MMD}^2$ column of the opening table. Which length
       scale maximizes $\textrm{MMD}^2$ for small shifts $d$? What happens
       as $\ell \to 0$ and as $\ell \to \infty$?
    1. Evaluate the slope in $d$ at $d = 8$ for $\ell = 1$, $4$ and $16$.
       What do the three values say about the length scale for a model that
       starts far from its data?

1. <a id="ex_mdl-divergences-distances-eqref-eq-mdl-w1" name="ex_mdl-divergences-distances-eqref-eq-mdl-w1"></a>[code] **One-dimensional transport.** ● On the real line, $W_1$ is the
   area between the CDFs [Eq. 37.4.7](#eq_mdl-w1-cdf).
    1. For two empirical distributions on samples $x_1, \ldots, x_N$ and
       $y_1, \ldots, y_N$ of equal size, use the monotone plan of the proof
       to show that $W_1 = \tfrac{1}{N} \sum_i |x_{(i)} - y_{(i)}|$, the mean
       absolute difference of the sorted values. Check this against the
       linear program of the six-point example on two random samples of
       size $7$.
    1. Compute the sorted-sample $W_1$ between `x_p` and `y_shift` and
       between `x_p` and `y_same` of the MMD experiment. Then average it
       over $20$ pairs of independent samples of size $N$ from
       $\mathcal{N}(0, 1)$, for $N \in \{10^2, 10^3, 10^4\}$, and find the
       rate at which it decreases. The estimate is never negative. Why does
       this rule out unbiasedness when $P = Q$?
    1. Change `q_w` to $(0.40, 0.05, 0.05, 0.10, 0.10, 0.30)$, so that the
       two CDFs cross, and rerun the cell that computes $W_1$. Build the test
       function $g$ with $g(0) = 0$ and slope
       $\textrm{sign}\big(F_Q(t) - F_P(t)\big)$ between neighboring atoms, as
       in Step 4 of the proof, and check that
       $\mathbb{E}_P[g] - \mathbb{E}_Q[g]$ equals the LP value. For every
       route $(i, j)$ that carries mass in the LP solution `plan_lp`, compare
       $g(x_i) - g(x_j)$ with $|x_i - x_j|$. Why must the two agree on every
       such route for any optimal plan and any optimal test function?
    1. *Uniqueness under the squared cost.* Suppose a plan moves mass from
       $x$ to $y'$ and from $x'$ to $y$, with $x < x'$ and $y < y'$, so that
       the two ribbons cross. Show that under the squared cost, sending the
       same mass from $x$ to $y$ and from $x'$ to $y'$ saves
       $2(x' - x)(y' - y)$ per unit of mass, and deduce that the monotone
       plan is the only optimal one. What does the same exchange save under
       the cost $|x - y|$ when all four moves go rightward? Find two ribbons
       that cross in `plan_lp`, the plan that the linear program returned for
       the six-point example, and check your answer on them.

1. <a id="ex_mdl-test-functions-transport-optimal-critics" name="ex_mdl-test-functions-transport-optimal-critics"></a>**Optimal critics on the line.** Step 4 of the proof of
   [Eq. 37.4.7](#eq_mdl-w1-cdf) shows that a test function with slope
   $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ attains $W_1$.
    1. For $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(d, 1)$ with $d > 0$,
       show that $F_P > F_Q$ everywhere, so that Step 4 returns
       $g(x) = -x$, the critic that the text found by inspection.
    1. For $P = \mathcal{N}(0, 1)$ and $Q = \mathcal{N}(0, 4)$, show that
       the two CDFs cross only at $0$, that $g(x) = -|x|$ is optimal, and
       that $W_1 = \sqrt{2/\pi} \approx 0.80$. (For
       $X \sim \mathcal{N}(0, \sigma^2)$, $\mathbb{E}|X| = \sigma\sqrt{2/\pi}$.)
       The linear kernel reported $0$ on this pair. Which way does the
       critic move the samples of $Q$?
    1. Let $P = \tfrac12 \delta_0 + \tfrac12 \delta_3$ and
       $Q = \tfrac12 \delta_1 + \tfrac12 \delta_3$. Find $W_1(P, Q)$ and
       describe every optimal critic of the form used in Step 4. Then show
       in general that such a critic is optimal if and only if
       $g'(t) = \textrm{sign}\big(F_Q(t) - F_P(t)\big)$ at almost every $t$
       with $F_P(t) \neq F_Q(t)$, the points that mass has to cross, while
       its slope elsewhere is free.
    1. A WGAN critic is often trained with a penalty on
       $(|g'(x)| - 1)^2$ at points $x$ between the data and the generated
       samples (Gulrajani et al., 2017). Explain this choice
       by (c). Which critics are optimal when $P = Q$, and which of them does
       the penalty prefer? [Section 16.4](22_chapter_generative-adversarial-networks.md#sec_gan_convergence) shows what follows
       for training.

1. <a id="ex_mdl-test-functions-transport-w2-gaussians" name="ex_mdl-test-functions-transport-w2-gaussians"></a>[code] **$W_2$ between Gaussians and the Fréchet distance.** On the
   line the monotone plan $X = F_P^{-1}(U)$, $Y = F_Q^{-1}(U)$ is optimal
   for the squared cost.
    1. Show that for $P = \mathcal{N}(\mu_1, \sigma_1^2)$ and
       $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ the monotone plan is
       $Y = \mu_2 + (\sigma_2/\sigma_1)(X - \mu_1)$, and deduce that
       $W_2^2(P, Q) = (\mu_1 - \mu_2)^2 + (\sigma_1 - \sigma_2)^2$. With the
       same plan, recover $W_1 = |\mu_1 - \mu_2|$ for equal variances, the
       $W_1$ column of the opening table.
    1. Let both standard deviations be $\sigma$ and the means $d$ apart. Then
       $W_2^2 = d^2$ for every $\sigma$, while the KL divergence between the
       two Gaussians is $d^2/(2\sigma^2)$. What do the two report as
       $\sigma \to 0$, when the Gaussians become the point masses of
       [Table: Five comparisons of the point masses $\delta_0$ and $\delta_d$](#tab_mdl-point-mass-table)?
    1. In $\mathbb{R}^n$ the squared $W_2$ between
       $\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1)$ and
       $\mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)$ is the
       squared *Fréchet distance*
       $\|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|^2 + \textrm{tr}\big(\boldsymbol{\Sigma}_1 + \boldsymbol{\Sigma}_2 - 2\,(\boldsymbol{\Sigma}_1^{1/2} \boldsymbol{\Sigma}_2 \boldsymbol{\Sigma}_1^{1/2})^{1/2}\big)$
       (Dowson & Landau, 1982). Check that it reduces to (a) for $n = 1$
       and, for diagonal covariance matrices, to the sum of (a) over the
       coordinates. Prove the diagonal case directly: the squared cost is a
       sum over coordinates, so no plan costs less than the sum of the
       coordinatewise optima, and the monotone plans of the coordinates
       together attain it.
    1. The Fréchet inception distance fits a Gaussian to each of two feature
       distributions and reports the squared Fréchet distance between the
       fits. Let $P$ be the mixture
       $0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$ and
       $Q = \mathcal{N}(-0.8, 3.72)$, which has the same mean and variance.
       What is the Fréchet distance between the two fits? Estimate
       $W_2^2(P, Q)$ from $10^5$ sorted draws of each (you should find about
       $0.63$). What does a Fréchet distance of zero certify, and what does
       it not?

1. <a id="ex_mdl-divergences-distances-sinkhorn-divergences" name="ex_mdl-divergences-distances-sinkhorn-divergences"></a>[code] **Entropic transport and Sinkhorn divergences.** ●● Regularize the
   transport LP of the six-point example by the divergence from the
   independent plan,

   $$
   \textrm{OT}_\varepsilon(P, Q) = \min_{\gamma}\, \sum_{i, j} \gamma_{ij} C_{ij}
   + \varepsilon\, D_{\textrm{KL}}\big(\gamma \,\|\, p\, q^\top\big),
   $$

   where $\gamma$ ranges over the plans with row sums $p$ and column sums
   $q$.
    1. Show that
       $D_{\textrm{KL}}(\gamma \,\|\, p\, q^\top) = -H(\gamma) + H(P) + H(Q)$
       for every such plan, where $H$ denotes the entropy, so that `sinkhorn`
       returns the minimizer. Show that
       $\textrm{OT}_\varepsilon(P, Q) \to \sum_{i, j} p_i q_j C_{ij}$
       as $\varepsilon \to \infty$, and that
       $\textrm{OT}_\varepsilon(P, P) > 0$ for every $\varepsilon > 0$
       unless $P$ is a point mass. With $C_{ij} = |x_i - x_j|$, show that
       the distributions $P$ on the atoms that minimize the limit
       $\sum_{i, j} p_i q_j C_{ij}$ put all their mass on medians of $Q$,
       for `q_w` the atoms $3$ and $4$. What would a model trained on
       $\textrm{OT}_\varepsilon$ with a large $\varepsilon$ learn?
    1. The Sinkhorn divergence
       $S_\varepsilon(P, Q) = \textrm{OT}_\varepsilon(P, Q)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(P, P)
       - \tfrac{1}{2} \textrm{OT}_\varepsilon(Q, Q)$ removes this bias
       (Genevay et al., 2018; Feydy et al., 2019).
       Compute $S_\varepsilon(P, Q)$ for `p_w` and `q_w` with the absolute
       cost `C` at $\varepsilon \in \{10^{-3}, 10^{-2}, \ldots, 10^3\}$. At
       $\varepsilon = 10^{-3}$ the entries of $\mathbf{K}$ underflow, so
       carry out the Sinkhorn updates on $\log \mathbf{a}$ and
       $\log \mathbf{b}$ there, with `scipy.special.logsumexp`. Check that
       $S_\varepsilon$ approaches $W_1$ as $\varepsilon \to 0$ and
       $\tfrac{1}{2} \mathcal{E}(P, Q)$ as $\varepsilon \to \infty$, where
       $\mathcal{E}(P, Q) = 2\mathbb{E}|X - Y| - \mathbb{E}|X - X'| - \mathbb{E}|Y - Y'|$
       is the energy distance (Szekely & Rizzo, 2013), the expression
       [Eq. 37.4.3](#eq_mdl-mmd2) with $-|x - y|$ in place of the kernel. Derive
       the second limit from (a).

1. <a id="ex_mdl-test-functions-transport-sinkhorn-iterations" name="ex_mdl-test-functions-transport-sinkhorn-iterations"></a>[code] **Sinkhorn iterations at small $\varepsilon$.** ● Use `sinkhorn`,
   `p_w` and `q_w` of the six-point example.
    1. *Stopping early.* Call `sinkhorn` with the squared cost `C2` at
       $\varepsilon = 0.1$ and `max_iters=5000`, so that the loop ends before
       the column sums have settled. The cost that it returns is below the
       optimum $3.5$. Print the column sums of the returned matrix minus
       `q_w`. Which destinations receive too little, and why does that lower
       the cost? Why can no matrix with row sums `p_w` and column sums `q_w`
       cost less than $3.5$?
    1. *The number of iterations.* Count the iterations that `sinkhorn`
       needs with `C2` at
       $\varepsilon \in \{2, 1, 0.5, 0.3, 0.2, 0.15, 0.1\}$, and plot the
       logarithm of the count against $1/\varepsilon$. What kind of growth do
       the points at small $\varepsilon$ show, and what count does it predict
       for $\varepsilon = 0.05$?
    1. *Ties.* Under the absolute cost `C` every plan that moves mass only
       rightward is optimal for `p_w` and `q_w`. Run `sinkhorn` with `C` at
       $\varepsilon = 0.1$ and $0.02$. How many routes carry mass? Show that
       the limit plan has the form $\gamma_{ij} = a_i b_j$ for $j \geq i$
       and $0$ otherwise. On plans the regularizer is $-\varepsilon$ times
       the entropy plus a constant. Use this to explain why the limit is the
       plan of largest entropy among the optimal plans.

[Discussions](https://d2l.discourse.group/t/36895)

## Score-Based Comparisons <a id="sec_mdl-scores" name="sec_mdl-scores"></a>

A softmax layer turns ten logits into probabilities by exponentiating them and
dividing by their sum, and nobody gives that sum a second thought. Now imagine
letting a neural network assign a score not to ten classes, but to every
possible input. By convention the sign is reversed: the network outputs an
energy $E(\mathbf{x})$ that is low for plausible inputs (where a logit would be
high) and high for implausible ones, defining a density proportional to
$\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. The sum over ten classes becomes
an integral over all possible inputs,
$Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$, which in high dimensions is
completely intractable. Such an *energy-based model* can tell us how plausible
an input is relative to another, but not its actual probability.

None of the distribution comparisons we have developed so far can handle this
situation. Maximum likelihood requires the normalized density
$q = \tilde{q}/Z$. Sample-based methods, whether built from a critic
([The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)), a kernel, or a transport plan
([Section 37.4](#sec_mdl-test-functions-transport)), avoid $Z$, but they require
drawing samples from the model, and an energy function does not hand out
samples. Each sample must be generated by a long random walk taking many small
noisy steps toward lower energy, with every step requiring a gradient through
the network ([Sampling with a Score](35_chapter_mdl-dynamics.md#sec_mdl-langevin-sampling)).

Computing a single gradient, however, is cheap: it costs just one backward
pass, and it turns out to be all we need. The gradient of $\log \tilde{q}$ with
respect to the input $\mathbf{x}$, which measures the slope of the log-density,
eliminates $Z$ completely because a constant has zero slope. This gradient is
called the *score*, and in this section we compare distributions using scores
alone. The mean squared difference between two scores gives the objective of
score matching, which underlies diffusion models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)).
Yet comparing slopes comes with an important blind spot that anyone training a
score-based model should understand: because a slope is purely local, it cannot
tell how probability mass is divided between modes that lie far apart. We will
measure just how blind it is.

As in the previous sections, $P$ denotes the data distribution, which we observe
only through samples, and $Q$ denotes the model, which we now know only through
its score $s_Q$. We ask two central questions: what does a difference of slopes
tell us about two distributions (and what does it miss), and how can we compare
slopes at all when the data, a finite set of points, have no slope?
[Learning the Score](35_chapter_mdl-dynamics.md#sec_mdl-score-matching) builds directly on these two answers. We also
explore a third question, how to test whether a sample came from a model we
cannot sample from, which can be skipped on a first reading. Finally, we pull
all the comparisons from this chapter together into a table of training
objectives and practical guidance on choosing among them.

<a id="mdl-scores-score-based-comparisons-1" name="mdl-scores-score-based-comparisons-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-scores-score-based-comparisons-2" name="mdl-scores-score-based-comparisons-2"></a>

```python
from scipy import integrate
```

Our running examples are one-dimensional Gaussians and mixtures of two
Gaussians. We start with three small helpers: `log_components` and `log_mix`
evaluate the log-density of a Gaussian mixture stably by factoring out the
largest term so the tails do not underflow
([Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization.md#subsec_mdl-stable-softmax)), and `kl` computes the KL divergence
between two densities on a grid in nats.

<a id="mdl-scores-score-based-comparisons-3" name="mdl-scores-score-based-comparisons-3"></a>

```python
def log_components(x, w, mus, sigmas):
    """log(w_k N(x; mu_k, sigma_k^2)) for every component k; shape (k, len(x))."""
    return (np.log(w)[:, None] - 0.5 * np.log(2 * np.pi * sigmas[:, None] ** 2)
            - (x - mus[:, None]) ** 2 / (2 * sigmas[:, None] ** 2))

def log_mix(x, w, mus, sigmas):
    """Log-density of the mixture sum_k w_k N(mu_k, sigma_k^2), computed stably."""
    c = log_components(x, w, mus, sigmas)
    c_max = c.max(axis=0)
    return c_max + np.log(np.exp(c - c_max).sum(axis=0))

def kl(log_a, log_b, x):
    """D_KL(A||B) by quadrature on the grid x; in nats."""
    return integrate.trapezoid(np.exp(log_a) * (log_a - log_b), x)
```

### The Score and the Fisher Divergence <a id="sec_mdl-fisher-divergence" name="sec_mdl-fisher-divergence"></a>

#### The Score <a id="the-score" name="the-score"></a>

At every point in space, the score answers a simple geometric question: in
which direction does the density rise, and how steeply? Formally, for a
distribution $P$ with a differentiable density $p$, the **score** is the
gradient of the log-density *with respect to the data point*:

$$
s_P(\mathbf{x}) = \nabla_{\mathbf{x}} \log p(\mathbf{x}).
$$

<p align="right">(37.5.1)</p>

<a id="eq_mdl-score-def" name="eq_mdl-score-def"></a>

Be careful not to confuse this with classical statistics, where "score" refers
to the gradient of the log-likelihood with respect to the *parameters*
([Section 36.6](33_chapter_mdl-probability-statistics.md#sec_mdl-maximum_likelihood)); here, we differentiate with respect to
$\mathbf{x}$. For a one-dimensional Gaussian $\mathcal{N}(\mu, \sigma^2)$, the
score is simply

$$
s(x) = -\frac{x - \mu}{\sigma^2},
$$

which acts like a spring pulling $x$ back toward the mean $\mu$ with stiffness
$1/\sigma^2$. For a mixture $p = \sum_k w_k\, p_k$, applying the chain rule
gives $s(x) = \sum_k r_k(x)\, s_k(x)$, where $r_k(x) = w_k p_k(x) / p(x)$ is
the posterior probability, or *responsibility*, that $x$ came from component $k$.
Each point therefore feels a weighted combination of the component springs.
Near any mode, that mode's responsibility is close to $1$, so the point feels
that mode's spring alone; along the valley between modes, the responsibilities
smoothly hand control from one attractor to the next, as illustrated in
[Figure: The score field of a two-component Gaussian mixture](#fig_mdl-score-field). We implement this formula directly below,
computing the responsibilities in log space for numerical stability.

![The score field of a two-component Gaussian mixture. Arrows show the gradient of the log-density: near each mode the field acts as a spring pulling toward that mode's mean, and along the valley between modes the responsibilities hand points off from one attractor to the other. Density contours are underlaid for reference.](img/mdl-it-score-field.svg)

<a id="fig_mdl-score-field" name="fig_mdl-score-field"></a>

<a id="divergences-distances-score" name="divergences-distances-score"></a>

```python
def mix_score(x, w, mus, sigmas):
    """Score of a Gaussian mixture: responsibility-weighted component scores."""
    r = np.exp(log_components(x, w, mus, sigmas) - log_mix(x, w, mus, sigmas))
    return np.sum(r * -(x - mus[:, None]) / sigmas[:, None] ** 2, axis=0)
```

What makes the score so useful for energy-based models is that it ignores any
normalizing constant. If $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, then

$$
\nabla_{\mathbf{x}} \log q(\mathbf{x})
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x})
- \nabla_{\mathbf{x}} \log Z
= \nabla_{\mathbf{x}} \log \tilde{q}(\mathbf{x}),
$$

because $Z$ does not depend on $\mathbf{x}$. For example, the unnormalized
quartic density $\tilde{q}(x) = e^{-x^4/4}$ has the score $-x^3$, and we can
evaluate it everywhere without ever learning that $Z \approx 2.56$.

#### The Fisher Divergence <a id="the-fisher-divergence" name="the-fisher-divergence"></a>

Because scores drop $Z$, any comparison built from scores applies directly to
unnormalized models. The most natural choice is the mean squared difference
between the two score fields averaged under the data, known as the **Fisher
divergence**:

$$
D_{\textrm{F}}(P\|Q) = \frac{1}{2}\, \mathbb{E}_{\mathbf{x} \sim P}\!\left[
\big\| s_P(\mathbf{x}) - s_Q(\mathbf{x}) \big\|^2 \right].
$$

<p align="right">(37.5.2)</p>

<a id="eq_mdl-fisher-div-def" name="eq_mdl-fisher-div-def"></a>

Clearly $D_{\textrm{F}}(P\|Q) \geq 0$, and it is a genuine divergence, zero if
and only if $P = Q$ ([Divergences and Metrics](#sec_mdl-what-is-a-divergence)), provided both
densities are strictly positive on the same connected region. On a connected
region, matching scores force $\log p - \log q$ to be constant, and because
both densities must integrate to $1$, that constant must be zero.

Comparing two Gaussians reveals an important difference between the Fisher
divergence and the KL divergence. When both distributions have variance
$\sigma^2$ and their means are a distance $\Delta$ apart, their scores differ
by the constant $\Delta/\sigma^2$ at every $x$, so

$$
D_{\textrm{F}} = \frac{\Delta^2}{2\sigma^4}
\qquad \textrm{whereas} \qquad
D_{\textrm{KL}} = \frac{\Delta^2}{2\sigma^2},
$$

using the Gaussian KL formula from [Section 37.1](#sec_mdl-information_theory). When
$\sigma = 1$, the two values match. Now rescale the coordinate $x$ by a factor
of $2$, doubling both $\Delta$ and $\sigma$: the KL divergence stays unchanged,
whereas the Fisher divergence drops to a quarter of its previous value. Unlike
KL divergence, which is dimensionless (measured in nats), the Fisher divergence
carries units of $1/x^2$, as a squared slope must. Its numerical value therefore
depends on how the data are scaled, so a score-matching loss on one dataset
cannot be compared directly with the loss on another, nor interpreted as a
coding budget in nats. Exercise
[Fisher divergence and Stein moments](#ex_mdl-divergences-distances-fisher-stein)a works out the case of unequal
variances.

#### Mixing Weights of Distant Modes <a id="mixing-weights-of-distant-modes" name="mixing-weights-of-distant-modes"></a>

The expectation in [Eq. 37.5.2](#eq_mdl-fisher-div-def) averages a difference of
slopes over the data distribution $P$. When the data have multiple
well-separated modes, these two ingredients combine badly. Consider two
mixtures built from the exact same Gaussian components, but with swapped
mixing weights:

$$
P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1),
\qquad w = 0.7 \textrm{ against } w = 0.3.
$$

As distributions, these two mixtures are far apart. Once the modes are well
separated, their KL divergence approaches that of the discrete weight vectors
$(0.7, 0.3)$ and $(0.3, 0.7)$, which is
$0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nats regardless of how
large $m$ becomes.

Their scores, however, barely differ at all. Near either mode, that mode's
responsibility is close to $1$ in *both* mixtures, so both score fields reduce
to that mode's spring. Explicitly (as derived in Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)b), the score of $P_w$ is

$$
s_w(x) = -x + m \tanh(m x - c_w), \qquad c_w = \tfrac{1}{2} \log\frac{w}{1 - w}.
$$

This expression behaves like the spring $-(x + m)$ far to the left, the spring
$-(x - m)$ far to the right, and transitions between them near $x = c_w/m$.
Notice that the mixing weight $w$ enters *only* through the location of that
transition. At $m = 5$, the transition sits at $x = 0.085$ for $w = 0.7$ and at
$x = -0.085$ for $w = 0.3$, right in the middle of the empty valley between the
two modes, where the density is $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$.
The data almost never visit the one place where the two scores disagree. Let us
compute both divergences by quadrature as $m$ increases; we expect the KL
divergence to stay near $0.339$ nats while the Fisher divergence collapses
roughly like $e^{-m^2/2}$.

<a id="mdl-divergences-distances-the-score-and-the-fisher-divergence-1" name="mdl-divergences-distances-the-score-and-the-fisher-divergence-1"></a>

```python
xs = np.linspace(-14.0, 14.0, 14001)
w_a, w_b, unit = np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.ones(2)
for m in (1.0, 3.0, 5.0):
    mus_m = np.array([-m, m])
    log_a, log_b = log_mix(xs, w_a, mus_m, unit), log_mix(xs, w_b, mus_m, unit)
    score_gap = mix_score(xs, w_a, mus_m, unit) - mix_score(xs, w_b, mus_m, unit)
    fisher = 0.5 * integrate.trapezoid(np.exp(log_a) * score_gap ** 2, xs)
    print(f'm = {m:.0f}: KL = {kl(log_a, log_b, xs):.3f} nats, '
          f'Fisher = {fisher:.1e}')
```

As expected, the KL divergence settles at $0.339$ nats while the Fisher
divergence plunges by more than four orders of magnitude, from about $0.1$ down
to roughly $4 \times 10^{-6}$. At $m = 5$ it is on the order of
$e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$, just as the nearly empty
valley predicted. A loss built purely from scores cannot see how probability
mass is divided between distant modes. That is why we insisted on a *connected*
region earlier: on two disconnected regions, identical scores allow
$\log p - \log q$ to take a different constant on each region. Consequently, a
model trained by minimizing the Fisher divergence can get the location and
shape of every mode right and still place $30\%$ of its mass where the data
place $70\%$ (Wenliang & Kanagawa, 2020).

Fortunately, adding noise fills the valley. If we add independent Gaussian
noise of standard deviation $2$ to both mixtures, each component's variance
grows from $1$ to $5$. Modes that were ten standard deviations apart are now
only $4.5$ standard deviations apart, raising the density in the valley from
$1.5 \times 10^{-6}$ to roughly $0.015$. Now the data actually visit the region
where the two scores disagree (Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)c quantifies the gain).
This is a major reason why diffusion models perturb data with noise across many
scales before matching scores; [Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising) measures this
exact blind spot on trained neural networks.

### Stein's Identity <a id="sec_mdl-stein-discrepancy" name="sec_mdl-stein-discrepancy"></a>

The Fisher divergence suffers from a second, even more immediate obstacle: it
depends on $s_P$, the score of the data distribution, yet we only observe data
as samples. A finite set of points has no slope. To see where $s_P$ enters, let
us expand the square in one dimension:

$$
D_{\textrm{F}}(P\|Q) = \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big]
- \mathbb{E}_P\big[s_P\, s_Q\big] + \tfrac{1}{2}\, \mathbb{E}_P\big[s_Q^2\big].
$$

<p align="right">(37.5.3)</p>

<a id="eq_mdl-fisher-expanded" name="eq_mdl-fisher-expanded"></a>

The third term is an expectation over the data of a function supplied by the
model, so we can estimate it directly from samples. The first term does not
depend on $Q$ at all, so it is an irrelevant constant when fitting or ranking
models. All the trouble sits in the middle cross term, where the unknown data
score multiplies the model score. Remarkably, a single identity satisfied by
every smooth density eliminates that cross term completely. We state and prove
it for a one-dimensional density, and then put it to work twice: first on the
data distribution to remove the cross term, and second on the model
distribution to test whether a sample came from $Q$.

**Proposition (Stein's identity).** *Let $p > 0$ be a differentiable density
on $\mathbb{R}$ with score $s = (\log p)'$, and let $g$ be differentiable with
$g(x)\, p(x) \to 0$ as $x \to \pm\infty$, $\mathbb{E}_p|g'| < \infty$, and
$\mathbb{E}_p|g\, s| < \infty$. Then*

$$
\mathbb{E}_{x \sim p}\big[ g'(x) + g(x)\, s(x) \big] = 0.
$$

<p align="right">(37.5.4)</p>

<a id="eq_mdl-stein-identity" name="eq_mdl-stein-identity"></a>

**Proof.** By definition $s = p'/p$, so $p' = s\, p$. Integrating by parts
([Integration by Parts](31_chapter_mdl-calculus.md#subsec_mdl-integration-by-parts)) gives

$$
\int g'\, p\, dx = \big[ g\, p \big]_{-\infty}^{\infty} - \int g\, p'\, dx
= -\int g\, s\, p\, dx,
$$

where the boundary term vanishes and both integrals converge by the assumptions
on $g$. $\blacksquare$

For the standard normal distribution, $s(x) = -x$, and Stein's identity reads
$\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Setting $g(x) = x$, for instance,
immediately yields $\mathbb{E}[X^2] = 1$. This Gaussian case is Stein's lemma
(Stein, 1981), and the general form is due to (Stein, 1986). What
makes the identity so powerful is that it converts knowledge of a slope into an
equation about expectations, and expectations are what samples can
estimate.

#### Score Matching <a id="score-matching" name="score-matching"></a>

Suppose the data distribution $P$ has a smooth density, even though we only see
samples from it. Applying Stein's identity to $P$ (with $s = s_P$) and choosing
the model's score as the test function ($g = s_Q$) gives
$\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$. The cross term in
[Eq. 37.5.3](#eq_mdl-fisher-expanded) therefore becomes $-\mathbb{E}_P[s_Q']$,
eliminating $s_P$ entirely:

$$
D_{\textrm{F}}(P\|Q) = \mathbb{E}_{x \sim P}\Big[ \tfrac{1}{2}\, s_Q(x)^2 + s_Q'(x) \Big]
+ \tfrac{1}{2}\, \mathbb{E}_P\big[s_P^2\big].
$$

<p align="right">(37.5.5)</p>

<a id="eq_mdl-score-matching-line" name="eq_mdl-score-matching-line"></a>

Integration by parts has shifted the derivative off the data, which have none,
and onto the model. Since the trailing term $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$
is the same for every model, minimizing the Fisher divergence is equivalent to
minimizing the first expectation: an average over data points of quantities the
model itself supplies, requiring neither $Z$ nor $s_P$. This procedure is
called *score matching*; Hyvarinen (2005) introduced it specifically to
fit unnormalized models, demonstrating it on natural image patches.

Our unnormalized quartic from [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence) shows how
cleanly this works in practice. Introduce a scale parameter $\theta > 0$ via
$\tilde{q}_\theta(x) = e^{-\theta x^4/4}$, which gives $s_Q(x) = -\theta x^3$
and $s_Q'(x) = -3\theta x^2$. Writing a bar for the sample average over the
data, the model-dependent part of [Eq. 37.5.5](#eq_mdl-score-matching-line) is
estimated by a simple quadratic in $\theta$:

$$
\overline{\tfrac{1}{2}\, s_Q^2 + s_Q'}
= \tfrac{1}{2}\, \theta^2\, \overline{x^6} - 3\, \theta\, \overline{x^2},
\qquad \textrm{which is minimized at} \qquad
\hat\theta = \frac{3\, \overline{x^2}}{\overline{x^6}}.
$$

Just two sample moments fit the parameter, without ever integrating
$e^{-\theta x^4/4}$. Maximum likelihood requires $Z(\theta)$ and leads to a
different estimator (Exercise [An unnormalized quartic](#ex_mdl-scores-unnormalized-quartic)),
though for a Gaussian model the two estimators coincide (Exercise
[Score matching for a Gaussian model](#ex_mdl-scores-gaussian-score-matching)).

In one dimension, $s_Q'$ is just a single extra derivative. In $\mathbb{R}^n$,
however, it becomes the trace of the Jacobian, a sum of $n$ second derivatives
(one per coordinate), turning the single backward pass that computed the score
into $n$ backward passes, which is far too expensive for images.
[Learning the Score](35_chapter_mdl-dynamics.md#sec_mdl-score-matching) extends score matching to $\mathbb{R}^n$,
shows how adding noise to the data avoids computing these second derivatives,
and derives the training loss of diffusion models from the result.

#### A Test for Samples <a id="a-test-for-samples" name="a-test-for-samples"></a>

Stein's identity also works in the opposite direction: to test whether a given
sample came from a model $Q$. Applied to the model itself, the identity states
that for every valid test function $g$, the quantity $g' + g\, s_Q$ has mean
zero under $Q$. The linear operator mapping $g$ to $g' + g\, s_Q$ is called
the *Stein operator* of $Q$. If the sample average of $g' + g\, s_Q$ is far
from zero for some $g$, we have evidence that the sample was not drawn from
$Q$. Notice what this check needs: only the model's score evaluated at the
sample points, with no normalizing constant $Z$ and no samples from the model.

How much can a single test function catch? Let the model be
$Q = \mathcal{N}(0, 1)$, whose score is $-x$, so the Stein operator maps $g$ to
$g'(x) - x\, g(x)$. Choosing $g(x) = 1$ yields $-x$, which checks the sample
mean; choosing $g(x) = x$ yields $1 - x^2$, which checks the second moment
against $1$. As a third choice without a simple moment interpretation, let us
try $g(x) = \sin x$. Below we draw $200{,}000$ points from three sources: the
true model $\mathcal{N}(0, 1)$, a shifted distribution $\mathcal{N}(0.5, 1)$,
and a widened distribution $\mathcal{N}(0, 4)$, and print each test average
alongside its standard error. From the first two moments alone, we expect
$-0.5$ and $1 - 1.25 = -0.25$ on the shifted sample, and $0$ and $1 - 4 = -3$
on the widened one.

<a id="divergences-distances-stein" name="divergences-distances-stein"></a>

```python
rng = np.random.default_rng()
n = 200_000
# Stein operator of the model Q = N(0, 1), whose score is -x:  g'(x) - x g(x)
tests = [('g = 1', np.ones_like, np.zeros_like),
         ('g = x', lambda t: t, np.ones_like),
         ('g = sin x', np.sin, np.cos)]
samples = [('N(0, 1)', rng.normal(0.0, 1.0, n)),
           ('N(0.5, 1)', rng.normal(0.5, 1.0, n)),
           ('N(0, 4)', rng.normal(0.0, 2.0, n))]
print(f'{"sample":10s}' + ''.join(f'{name:>18s}' for name, _, _ in tests))
for s_name, x in samples:
    vals = [g_prime(x) - x * g(x) for _, g, g_prime in tests]
    print(f'{s_name:10s}' + ''.join(f'{v.mean():+10.3f} ± {v.std() / np.sqrt(n):.3f}'
                                    for v in vals))
```

On the model's own sample, every average lands within a couple of standard
errors of zero. All three test functions readily catch the shifted sample,
reporting about $-0.50$, $-0.25$, and $-0.15$. The widened sample tells a
different story: because its mean is still zero, $g = 1$ reports a value near
zero (within a hundredth or so), completely missing a fourfold error in
variance. Only $g(x) = x$ (near $-3$) and $g(x) = \sin x$ (near $-0.4$) flag
the mismatch. Any individual test function probes only one aspect of the
sample, and a wrong distribution can easily agree with the model on that
aspect.

To see why $g = 1$ catches the shift but misses the variance, note that any
smooth data distribution $P$ satisfies its own Stein identity,
$\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$. Substituting this into the model's
Stein expectation gives

$$
\mathbb{E}_P\big[ g' + g\, s_Q \big] = \mathbb{E}_P\big[ (s_Q - s_P)\, g \big].
$$

<p align="right">(37.5.6)</p>

<a id="eq_mdl-stein-score-diff" name="eq_mdl-stein-score-diff"></a>

Thus the test average is simply the difference between the two scores, weighted
by $g$. For the shifted sample, that score gap is the constant
$-x + (x - 0.5) = -0.5$, which $g = 1$ captures completely. For the widened
sample, the score gap is $-x + x/4 = -\tfrac{3}{4}x$, an odd function whose
integral against any symmetric density is zero when weighted by $g = 1$. No
single test function can be correlated with every possible score difference.

### The Kernel Stein Discrepancy <a id="sec_mdl-ksd" name="sec_mdl-ksd"></a>

Since one test function checks only one property, we do what
[Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd) did for the maximum mean discrepancy (MMD): we test
over an entire family of functions at once, namely all functions in the unit
ball of a reproducing kernel feature space, and take the largest violation.
Remarkably, this supremum over infinitely many test functions once again
reduces to a closed form built from kernel evaluations on pairs of data points.

Let $\mathcal{A}_Q$ denote the Stein operator of $Q$, defined by
$(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$. Stein's identity states that
$\mathbb{E}_Q[\mathcal{A}_Q g] = 0$, so we measure how badly $P$ violates the
model's identity by $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$.

Consider test functions of the form
$g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ with feature map
$\boldsymbol{\varphi}$ and $\|\mathbf{w}\| \leq 1$. By linearity, the Stein
operator acts directly on the features:
$(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$,
where $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$.
By the Cauchy--Schwarz inequality, the supremum of
$\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ over the unit
ball is simply $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$. Squaring this
norm gives $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$
for two independent draws $x, x' \sim P$. Expanding the inner product produces
four terms, each expressed in terms of the kernel
$k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$
and its partial derivatives:

$$
\begin{aligned}
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}(x') \rangle &= \partial_x k, \qquad
\langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}'(x') \rangle = \partial_{x'} k, \\
\langle \boldsymbol{\varphi}'(x), \boldsymbol{\varphi}'(x') \rangle &= \partial_x \partial_{x'} k.
\end{aligned}
$$

Collecting these four terms with the score weights defines the **Stein kernel**
of $Q$:

$$
\begin{aligned}
k_Q(x, x') &= s_Q(x)\, s_Q(x')\, k(x, x') + s_Q(x)\, \partial_{x'} k(x, x') \\
&\quad + \partial_x k(x, x')\, s_Q(x') + \partial_x \partial_{x'} k(x, x').
\end{aligned}
$$

<p align="right">(37.5.7)</p>

<a id="eq_mdl-stein-kernel" name="eq_mdl-stein-kernel"></a>

The squared **kernel Stein discrepancy** (KSD) is then the expectation of the
Stein kernel over two independent draws from the data:

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ k_Q(x, x') \big].
$$

<p align="right">(37.5.8)</p>

<a id="eq_mdl-ksd-def" name="eq_mdl-ksd-def"></a>

Because this expectation depends only on $P$, a sample $x_1, \ldots, x_N$ from
$P$ yields the unbiased estimator

$$
\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)} \sum_{i \neq j} k_Q(x_i, x_j),
$$

the same off-diagonal pairwise average used for MMD. In statistics, an average
of this form over distinct tuples is called a U-statistic, hence the function
name `ksd2_ustat` below.

To understand what KSD actually measures, apply [Eq. 37.5.6](#eq_mdl-stein-score-diff)
to each coordinate of $\boldsymbol{\varphi}$. This yields
$\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$,
and squaring the norm gives

$$
\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}\big[ (s_Q - s_P)(x)\, k(x, x')\, (s_Q - s_P)(x') \big].
$$

<p align="right">(37.5.9)</p>

<a id="eq_mdl-ksd-score-diff" name="eq_mdl-ksd-score-diff"></a>

Thus KSD is a kernel-smoothed cousin of the Fisher divergence
$D_{\textrm{F}}(P\|Q)$: instead of squaring the score gap at each point
individually, it multiplies the score gap across pairs of data points weighted
by $k(x, x')$. Unfortunately, this means KSD inherits the mode-weight blind
spot, and makes it even worse. For the separated mixtures of
[The Score and the Fisher Divergence](#sec_mdl-fisher-divergence), *both* points in a pair must now land in
the empty valley where the scores differ, so $\mathrm{KSD}^2$ decays roughly
like $e^{-m^2}$, the square of the Fisher divergence rate (Exercise
[Score blindness to mixing weights](#ex_mdl-divergences-distances-score-blindness)e).

When both scores are known, [Eq. 37.5.9](#eq_mdl-ksd-score-diff) lets us predict the
exact population value. Let the data be $P = \mathcal{N}(0, 1)$, and test it
against three candidate models. Against the true model $\mathcal{N}(0, 1)$, the
score gap vanishes and $\mathrm{KSD}^2 = 0$. Against the shifted model
$\mathcal{N}(1, 1)$, the score gap is $-(x - 1) - (-x) = 1$ everywhere, so
$\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. For the RBF kernel
$k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ with length scale $\ell$, this is the
same Gaussian integral we met in [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd): since
$X - X' \sim \mathcal{N}(0, 2)$, the expectation equals
$(1 + 2/\ell^2)^{-1/2}$, which at $\ell = 1$ gives
$\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

Our third candidate is the unnormalized quartic $\tilde{q}(x) = e^{-x^4/4}$
from [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence), whose normalizing constant we never
need. Its score is $-x^3$, making the score gap $x - x^3$; the resulting double
integral in [Eq. 37.5.9](#eq_mdl-ksd-score-diff) has no elementary closed form, so
`ksd2_population` below evaluates it by quadrature on a grid (which we can do
here only because we know the true data density for our synthetic benchmark).

For the one-dimensional RBF kernel, the derivatives in
[Eq. 37.5.7](#eq_mdl-stein-kernel) are
$\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$,
$\partial_x k = -\frac{x - x'}{\ell^2}\, k$, and
$\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$.
In the code below, `dk_dy` is the derivative with respect to the second
argument and `kappa` stores the matrix of values $k_Q(x_i, x_j)$. We test a
single sample of $2{,}000$ points from $\mathcal{N}(0, 1)$ against all three
models, passing `ksd2_ustat` nothing more than each model's score function.

<a id="divergences-distances-ksd" name="divergences-distances-ksd"></a>

```python
def ksd2_ustat(x, score, ell=1.0):
    """U-statistic KSD^2 with the RBF kernel exp(-(a-b)^2 / (2 ell^2))."""
    d = x[:, None] - x[None, :]
    k = np.exp(-d ** 2 / (2 * ell ** 2))
    dk_dx = -d / ell ** 2 * k
    dk_dy = d / ell ** 2 * k
    d2k = (1 / ell ** 2 - d ** 2 / ell ** 4) * k
    s = score(x)
    kappa = (s[:, None] * s[None, :] * k + s[:, None] * dk_dy
             + dk_dx * s[None, :] + d2k)
    n = len(x)
    return (kappa.sum() - np.trace(kappa)) / (n * (n - 1))

def ksd2_population(score, ell=1.0):
    """KSD^2 of the data P = N(0, 1) against a model with this score, from
    the score difference s_Q - s_P weighted by the kernel, by quadrature."""
    t = np.linspace(-10.0, 10.0, 2001)
    h = np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi) * (score(t) + t)
    k = np.exp(-(t[:, None] - t[None, :]) ** 2 / (2 * ell ** 2))
    return h @ k @ h * (t[1] - t[0]) ** 2

x_p = rng.standard_normal(2000)          # the data sample, P = N(0, 1)
for name, s in [('true model  N(0,1)', lambda t: -t),
                ('wrong model N(1,1)', lambda t: -(t - 1)),
                ('quartic exp(-x^4/4)', lambda t: -t ** 3)]:
    print(f'KSD^2 vs the {name:19s}: {ksd2_ustat(x_p, s):+.4f}  '
          f'(population {ksd2_population(s):.4f})')
```

Against the true model, the estimate falls within a few thousandths of zero
(and may even be slightly negative, as any unbiased estimator of zero can be).
Against the shifted model, it lands close to our predicted $1/\sqrt{3} \approx 0.58$,
typically within about $0.1$. Against the quartic, it is several tenths,
clearly far from zero. Here the population value is $0.32$, though a single sample can
easily miss it by $0.1$ or more because the cubic score $-x^3$ grows rapidly in
the tails, letting a handful of extreme points dominate the average.

Notice that across all three tests, only the score function changed. The data
sample was fixed, we never sampled from any model, and the quartic's
normalizing constant $Z \approx 2.56$ never appeared in the code.

With the RBF kernel, a population value of zero is trustworthy: for smooth data
densities under mild regularity conditions on the scores,
$\mathrm{KSD}^2(P, Q) = 0$ if and only if $P = Q$
(Liu et al., 2016; Chwialkowski et al., 2016). Still, our
two-mixture example is a useful caution: "nonzero in theory" does not prevent
the value from being astronomically small for distributions that are
far apart.

Extending KSD to $\mathbb{R}^n$ changes only the notation: $g$ becomes a vector
field, the Stein operator becomes $s_Q^\top g + \nabla \cdot g$, the scalar
products in [Eq. 37.5.7](#eq_mdl-stein-kernel) become vector inner products, and the
last term becomes $\sum_i \partial_{x_i} \partial_{x'_i} k$. In practice, KSD
serves as a goodness-of-fit test for unnormalized models and as a diagnostic
for MCMC samplers. Applying the Stein operator to the kernel itself also gives
a deterministic update direction that nudges particles toward $Q$, an algorithm
known as Stein variational gradient descent (Liu & Wang, 2016). None of the
training objectives in this book use KSD directly.

### Training Objectives and Their Divergences <a id="sec_mdl-divergence-objective-map" name="sec_mdl-divergence-objective-map"></a>

Across the previous two sections we built three major families of distribution
comparisons, and this section added two score-based comparisons.
[Figure: The ratio, test-function, and transport families and their shared…](#fig_mdl-divergence-taxonomy) maps out the three families and the
divergences they share. It omits the Fisher divergence, which lies outside all
three families, as well as KSD: although KSD has the form of an integral
probability metric (a supremum over test functions), its test class depends on
the model's score and therefore changes with $Q$.

![The ratio, test-function, and transport families and their shared members. f-divergences average a convex function of the density ratio, integral probability metrics maximize mean differences over a class of test functions, and optimal-transport distances measure the minimum cost of moving mass. Total variation belongs to the first two families and Wasserstein-1 to the last two. (Total variation is also a transport cost that charges 1 for moving mass by any nonzero distance, omitted from the diagram for clarity.) Boxed names are metrics; JS and the squared Hellinger divergence $d_{\mathrm{H}}^2$ are squares of metrics.](img/mdl-it-divergence-taxonomy.svg)

<a id="fig_mdl-divergence-taxonomy" name="fig_mdl-divergence-taxonomy"></a>

[Table: Training objectives, ordered by what they need, and the divergences…](#tab_mdl-divergence-objectives) organizes the training objectives built
on these comparisons. For each objective, the table lists what it requires from
the model and the data, along with the divergence it minimizes in the ideal
limit of exact expectations and, for adversarial objectives, an optimal critic
(the auxiliary network trained to tell real and generated samples apart in
[The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)). The fourth column revisits the diagnostic test
case that opened [Section 37.3](#sec_mdl-divergences-distances): data concentrated at
a single point $P = \delta_0$ and model samples at $Q = \delta_d$ a distance
$d$ away. Any comparison that stays constant as $d$ varies leaves such a model
with no gradient pointing toward the data.

Training objectives, ordered by what they need, and the divergences they minimize when averages are exact and the critic is optimal. The column on point masses is the value for $\delta_0$ against $\delta_d$ with $d \neq 0$; $f(0)$ and $f'(\infty)$ are the limits of $f(u)$ at $0$ and of $f(u)/u$ at infinity, and the MMD entry uses the RBF kernel with length scale $\ell$.

<a id="tab_mdl-divergence-objectives" name="tab_mdl-divergence-objectives"></a>

| What the objective needs | Objective | Divergence | Two point masses $d$ apart | Treated in |
|:----|:----|:----|:----|:----|
| model density at data points | maximum likelihood (autoregressive models, flows) | forward KL | $\infty$ | [Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl) |
| samples of both, through a critic | original GAN | Jensen--Shannon | $\log 2$, constant | [The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual) |
| samples of both, through a critic | f-GAN | the chosen $D_f$ | $f(0) + f'(\infty)$, constant | [The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual) |
| samples of both, no critic for a fixed kernel | moment matching, two-sample tests | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, flat beyond a few $\ell$ | [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd) |
| samples of both, a 1-Lipschitz critic | WGAN | $W_1$ | $d$ | [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport) |
| model samples, the model's density at them, the unnormalized target | variational inference, VAE posterior | reverse KL | $\infty$ | [Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl) |
| model score, data samples | score matching, diffusion models | Fisher | undefined (a point mass has no score) | [The Score and the Fisher Divergence](#sec_mdl-fisher-divergence) |
| model score, data samples | goodness-of-fit tests, sampler quality | KSD | undefined (a point mass has no score) | [The Kernel Stein Discrepancy](#sec_mdl-ksd) |

Read from top to bottom, the table serves as a practical decision guide because
its rows are ordered by what a model can provide. Whenever you can evaluate the
model's normalized density, and it stays positive wherever data may appear,
train by maximum likelihood: forward KL needs only the data, gives an unbiased
sample estimate, and penalizes leaving any data mode uncovered. When a model
can only generate samples, you have three options. Training a learned critic as
in a GAN ([Section 16.1](22_chapter_generative-adversarial-networks.md#sec_basic_gan)) is the standard choice for sample-only
models of complex data like images, where we do not know ahead of time which
features distinguish real samples from generated ones. Today these are mostly
one-step generators distilled from diffusion models and the decoders of latent
autoencoders. The drawbacks of a learned critic are that the estimated
divergence is biased downward and flattens out when the model is far
from the data ([The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)). The optimal 1-Lipschitz critic
has no such flat stretch, because $W_1$ keeps a constant slope at every
distance. Trained critics need not behave like their optimal versions, though:
in the experiment of [Trained Critics from a Separated Start](22_chapter_generative-adversarial-networks.md#subsec_gan_objectives_separated_start) a trained
logistic critic still slopes at far generated samples, and a $W_1$ critic held
near unit slope by the usual two-sided gradient penalty carries its generator
to the data and then past it. A fixed
kernel avoids training a second network altogether and achieves $O(N^{-1/2})$
estimation error in any dimension ([Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd)), making it ideal
for two-sample tests and sample evaluation. It is usually applied to learned
features, because the MMD of a fixed kernel weakens as the dimension of raw
data grows, and its gradient vanishes beyond a few length scales.

The final three rows cover settings where a normalizing constant is unknown.
When the *target* density is unnormalized while the *model* provides both
samples and a tractable density (as in variational inference), reverse KL
applies, at the risk of collapsing onto a single mode. When the model itself is
known only through its score, the Fisher divergence (via score matching) is the
natural choice, provided we add noise across scales so it does not lose sight
of distant mode weights, just as diffusion models do
([Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising)).

This table tells us *which* comparison each objective targets, but not how
reliably we can estimate it from finite data. Every sample-based estimator from
the last three sections (the critic bound, $\textrm{MMD}^2$, and
$\mathrm{KSD}^2$) carries estimation error, and the critic bound is biased low
to boot. The next two sections shift from comparing two distributions to
measuring dependence between two random variables:
[Section 37.6](#sec_mdl-mutual-information) uses KL divergence to define how much one
variable tells us about another, and [Section 37.7](#sec_mdl-mi-estimation) asks how
much dependence a sample of $n$ pairs can actually certify.

### Summary <a id="summary-5" name="summary-5"></a>

Even when a model's normalizing constant is intractable, we can compare it to
data through its score, the gradient of the log-density with respect to the
input, because the constant disappears upon differentiation. The Fisher
divergence averages the squared gap between the data and model scores, and
Stein's identity eliminates the unknown data score via a single integration by
parts, yielding score matching. Because scores are purely local, however, they
cannot see how probability mass is split between distant modes: for two
mixtures separated by ten standard deviations, the Fisher divergence drops to
$4 \times 10^{-6}$ while the KL divergence remains $0.339$ nats. Applying
Stein's identity to the model instead gives the kernel Stein discrepancy, which
tests samples using only the model's score. Ultimately, the right training
objective is determined by what your model can supply: a normalized density,
samples, or a score.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-divergences-distances-fisher-stein" name="ex_mdl-divergences-distances-fisher-stein"></a>**Fisher divergence and Stein moments.** Recall that the score of
   $\mathcal{N}(\mu, \sigma^2)$ is $-(x - \mu)/\sigma^2$.
    1. Compute the Fisher divergence [Eq. 37.5.2](#eq_mdl-fisher-div-def) between
       $\mathcal{N}(\mu_1, \sigma_1^2)$ and $\mathcal{N}(\mu_2, \sigma_2^2)$
       in closed form, and verify that it reduces to
       $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ when the variances are equal. Is the
       Fisher divergence symmetric?
    1. Apply Stein's identity [Eq. 37.5.4](#eq_mdl-stein-identity) for
       $\mathcal{N}(0, 1)$ to $g(x) = x^k$ to derive the recursion
       $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$, and use it to compute
       $\mathbb{E}[X^4]$ and $\mathbb{E}[X^6]$. What does $g(x) = 1$ yield for
       any density satisfying the conditions of the identity?
    1. Suppose a distribution $P$ on $\mathbb{R}$ has finite moments of all
       orders and satisfies $\mathbb{E}_P[g'(X) - X g(X)] = 0$ for every
       polynomial $g$. Using the fact that the normal distribution is uniquely
       determined by its moments, explain why $P = \mathcal{N}(0, 1)$. Now let
       $P(X = 1) = P(X = -1) = \tfrac{1}{2}$, and show that it satisfies the
       identity for every polynomial $g$ of degree at most $2$, yet fails for
       $g(x) = x^3$. What does this imply for a goodness-of-fit test that
       checks Stein's identity only on polynomials up to a fixed degree?

1. <a id="ex_mdl-divergences-distances-score-blindness" name="ex_mdl-divergences-distances-score-blindness"></a>[code] **Score blindness to mixing weights.** ● Let
   $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$.
    1. The text computes $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ and
       $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ for $m \in \{1, 3, 5\}$. Extend the
       computation to $m \in \{1, \ldots, 6\}$. Show that the KL divergence
       approaches $0.4 \log\tfrac{7}{3} \approx 0.339$, and determine the decay
       rate of the Fisher divergence by fitting $\log D_{\textrm{F}}$ against
       $m^2$.
    1. Derive the score formula $s_w(x) = -x + m \tanh(m x - c_w)$ from the
       component responsibilities. Show that $s_{0.7}$ and $s_{0.3}$ differ
       most at $x = 0$, by $0.8\,m$, and substitute $u = m x$ into the Fisher
       divergence integral to show that it scales as $C\, m\, e^{-m^2/2}$ for
       large $m$, where $C$ depends only on the weights. Compare this with your
       fitted rate in (a). What does this imply for the mixing weights learned
       by score matching (Wenliang & Kanagawa, 2020)?
    1. Add independent $\mathcal{N}(0, \sigma^2)$ noise to samples of both
       mixtures, turning each component into $\mathcal{N}(\pm m, 1 + \sigma^2)$.
       Repeat (a) at $m = 5$ for $\sigma \in \{0, 0.5, 1, 2\}$. How does adding
       noise affect each divergence? Heavy noise reveals the mixing weights but
       blurs each mode's shape, whereas light noise does the reverse. Why can a
       model that matches scores across multiple noise levels recover both
       (Song, 2019)?
    1. Let $P_t$ and $Q_t$ denote two distributions after adding independent
       $\mathcal{N}(0, t)$ noise to both. For two Gaussians of equal variance
       $\sigma^2$ (raised to $\sigma^2 + t$ by the noise), verify from the
       closed forms in the text that
       $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$.
       This identity holds for every pair of smooth densities. Confirm it using
       a finite difference for the two mixtures at $m = 5$ and
       $t \in \{1, 4, 9\}$, and conclude that
       $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$.
       At which noise level is the Fisher divergence largest? What does this
       integral tell us about matching scores at a single noise level versus
       across all noise levels (Song et al., 2021)?
    1. The kernel Stein discrepancy shares the same blind spot. Evaluate
       [Eq. 37.5.9](#eq_mdl-ksd-score-diff) for the two mixtures by quadrature on a
       grid, using the RBF kernel with $\ell = 1$ and $m \in \{1, 3, 5\}$, and
       compare with the Fisher divergences in the text (at $m = 5$ you should
       find roughly $10^{-11}$). Adapt `ksd2_population` from the text,
       replacing $\mathcal{N}(0, 1)$ with $P_{0.7}$ as the data distribution.
       Where must both points of a pair fall to contribute, and how wide is
       that region relative to $\ell$? Conclude that $\mathrm{KSD}^2$ decays
       like $e^{-m^2}$. Would choosing a smaller length scale help?

1. <a id="ex_mdl-scores-gaussian-score-matching" name="ex_mdl-scores-gaussian-score-matching"></a>**Score matching for a Gaussian model.** Let the data distribution $P$ have
   mean $a$ and variance $v$, take the model $Q = \mathcal{N}(\mu, \sigma^2)$,
   and write $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ for the
   model-dependent part of [Eq. 37.5.5](#eq_mdl-score-matching-line).
    1. Show that $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$, and
       verify that it is minimized at $\mu = a$ and $\sigma^2 = v$, regardless
       of the rest of $P$. Compare this with the Gaussian that minimizes
       forward KL divergence ([Forward and Reverse KL](#sec_mdl-fwd-vs-rev-kl)).
    1. At the minimum, $J = -1/(2v)$, so the Fisher divergence from $P$ to its
       best Gaussian approximation is
       $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$. Apply Stein's
       identity for $P$ to $g(x) = x - a$, followed by the Cauchy--Schwarz
       inequality, to prove that $\mathbb{E}_P[s_P^2] \geq 1/v$, with equality
       if and only if $P$ is Gaussian. Which density of a given variance has
       the smallest mean squared score?
    1. Reparameterize the model as
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$.
       Show that $J$ is a quadratic function of $\boldsymbol{\theta}$, so score
       matching reduces to solving two linear equations in the data moments.
       Show that the same holds for any exponential-family model
       $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$.
       What would maximum likelihood need to compute instead?

1. <a id="ex_mdl-scores-unnormalized-quartic" name="ex_mdl-scores-unnormalized-quartic"></a>[code] **An unnormalized quartic.** Let
   $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ with $\theta > 0$.
    1. Compute the score. Apply Stein's identity with $g(x) = x$ and with
       $g(x) = x^3$ to show that under the model $\mathbb{E}[X^4] = 1/\theta$
       and $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$, without computing
       the normalizing constant. Can Stein's identity with a polynomial $g$
       also determine $\mathbb{E}[X^2]$?
    1. The text derives the score-matching estimator
       $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$, where a bar denotes
       the sample average. Show that the normalizing constant scales as
       $Z(\theta) = \theta^{-1/4} Z(1)$ and that maximum likelihood yields
       $\hat\theta = 1 / \overline{x^4}$. Use part (a) to argue that both
       estimators converge to the true $\theta$ on a large sample from the
       model, even though they are different functions of the data.
    1. If $U$ follows a Gamma distribution with shape $\tfrac{1}{4}$ and scale
       $1$, then $(4U/\theta)^{1/4}$ with a random sign has density
       $\tilde{q}_\theta / Z(\theta)$. Draw $1{,}000$ points at $\theta = 1$,
       compute both estimates, and repeat $2{,}000$ times. Which estimator has
       the smaller standard deviation, and by what factor? What does score
       matching trade away in exchange for avoiding $Z$?
    1. Now suppose the data are standard normal (as in the KSD experiment), so
       no quartic model is exact. On a large sample, the two estimators in (b)
       converge to $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ and
       $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Evaluate `ksd2_population` at the
       scores of both fits, and find the $\theta$ that minimizes it. Three
       criteria have selected three different quartics. Why is this not a
       contradiction, and under what condition would all three agree?

1. <a id="ex_mdl-scores-ksd-length-scale" name="ex_mdl-scores-ksd-length-scale"></a>[code] **The length scale of the Stein kernel.** Let the data be
   $P = \mathcal{N}(0, 1)$, as in the KSD experiment, and use the RBF kernel
   with length scale $\ell$.
    1. For the model $\mathcal{N}(\mu, 1)$, use [Eq. 37.5.9](#eq_mdl-ksd-score-diff)
       to show that $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$. What is
       its limit as $\ell \to \infty$? Which single test function $g$ produces
       that same limit as the square of $\mathbb{E}_P[g' + g\, s_Q]$?
    1. For the model $\mathcal{N}(0, 4)$, whose score is $-x/4$, show that
       $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$.
       (Hint: rewrite $X X'$ in terms of the independent variables $X + X'$ and
       $X - X'$.) Show that this value is maximized at $\ell = 1$, the standard
       deviation of the data, and approaches zero as $\ell \to \infty$. Explain
       this limit using your answer to (a).
    1. Check both formulas with `ksd2_population` at
       $\ell \in \{0.25, 1, 4, 16\}$, and compute the corresponding four values
       for the quartic model with score $-x^3$. Why can no single length scale
       be optimal against every wrong model?

[Discussions](https://d2l.discourse.group/t/36896)

## Mutual Information <a id="sec_mdl-mutual-information" name="sec_mdl-mutual-information"></a>

The previous sections compared two distributions over the same variable,
such as a data distribution and a model. Many questions in deep learning
concern a pair of variables instead: an image and its caption, two crops of
the same photograph, or a sentence and its translation. How much does one
variable tell us about the other?

The standard measure of dependence, the correlation coefficient, detects only
linear relationships. Consider $X\sim\mathcal N(0,1)$ and let
$Y=X^2+0.3\,\epsilon$, where $\epsilon\sim\mathcal N(0,1)$ is independent
noise. Because $X^3$ is symmetric around zero,
$\textrm{Cov}(X,Y)=\mathbb{E}[X^3]=0$, so the correlation between $X$ and $Y$
is zero. Yet $X$ nearly determines $Y$: once we know $X$, $Y$ varies only by
noise of standard deviation $0.3$, whereas on its own $Y$ spreads roughly from
$0$ to $9$. The quantity we define in this section captures this dependence
readily—in fact, it credits this pair with more shared information than a
bivariate Gaussian with correlation $0.9$.

What we want is a measure that equals zero if and only if two variables are
independent, grows as their dependence strengthens, and remains unchanged when
either variable is re-expressed in different coordinates. We already have the
exact tool needed to build it: the KL divergence $D_{\textrm{KL}}(P\|Q)$ from
[Section 37.1](#sec_mdl-information_theory), which by Gibbs' inequality is always
nonnegative and vanishes only when $P=Q$. Taking $P$ to be the true joint
distribution of the pair and $Q$ to be the product distribution the pair would
follow if its components were independent gives the *mutual information*
$I(X;Y)$.

Defining mutual information is straightforward; its real value lies in what
follows from it. We establish three fundamental results. First, processing a
variable cannot increase its mutual information with anything else, so no layer
of a neural network carries more information about the input than the layer
below it. Second, a classifier cannot reach a given error rate unless its input
carries a minimum amount of information about the label. Third, the test loss
of any probabilistic model directly certifies a lower bound on that
information. We then turn to Shannon's two foundational questions (how much
information a noisy channel can carry and how little a lossy compressor must
keep) and a third question that grows out of compression: what should a learned
representation keep? Throughout this section we assume the underlying
distributions are known; estimating mutual information from samples alone is a
harder problem that we take up in [Section 37.7](#sec_mdl-mi-estimation).

As before, we work in nats, where $1$ bit $=\ln 2\approx0.693$ nats. All
logarithms are natural; we write $\log$ in general formulas and $\ln$ when
evaluating numerical values. We denote the binary entropy by
$H_b(p)=-p\log p-(1-p)\log(1-p)$.

<a id="mutual-information-imports" name="mutual-information-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Measures of Dependence <a id="sec_mdl-mi-recap" name="sec_mdl-mi-recap"></a>

To keep every definition concrete, we evaluate each one first on a single
$2 \times 2$ probability table, which will return as a running example
throughout the section.

#### Joint and Conditional Entropy <a id="joint-and-conditional-entropy" name="joint-and-conditional-entropy"></a>

Let $X$ be a fair bit, and let $Y$ be a copy of $X$ that is flipped with
probability $\delta=0.1$. We can read $X$ as a bit sent over a noisy line and
$Y$ as the bit received, or read $Y$ as a binary label and $X$ as a noisy
feature that agrees with it $90\%$ of the time. Because the table is symmetric,
nothing below depends on which interpretation we choose. With rows indexing
$x\in\{0,1\}$ and columns indexing $y\in\{0,1\}$, the joint distribution is

$$
p_{X,Y}=\begin{pmatrix}0.45&0.05\\0.05&0.45\end{pmatrix},
$$

and summing rows and columns gives the marginals $p_X=p_Y=(\tfrac12,\tfrac12)$.
We call this pair the *flipped bit*. Throughout, subscripts name the variables
of a distribution, and we drop them when the arguments already make the
distribution clear, as in the conditional $p(y\mid x)$.

Beyond the individual entropies $H(X)$ and $H(Y)$, a pair of random variables
has two natural entropies, both introduced in
[Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy). The *joint entropy* is the
entropy of the pair viewed as a single random variable—here one with four
outcomes:

$$H(X, Y) = -\mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p_{X, Y}(x, y)].$$

<p align="right">(37.6.1)</p>

<a id="eq_mdl-joint_ent_def" name="eq_mdl-joint_ent_def"></a>

For our table, $H(X,Y)=-2(0.45\ln0.45)-2(0.05\ln0.05)=1.018$ nats. That is
larger than the $0.693$ nats of a single fair bit, but smaller than the $1.386$
nats of two independent fair bits.

The *conditional entropy* measures the surprise remaining in $Y$ once $X$ is
known. It is the average entropy of the conditional rows
$p(y\mid x)=p_{X,Y}(x,y)/p_X(x)$:

$$H(Y \mid X) = - \mathbb{E}_{(x, y) \sim P_{X,Y}} [\log p(y \mid x)] = \sum_x p_X(x)\, H(Y \mid X = x).$$

<p align="right">(37.6.2)</p>

<a id="eq_mdl-cond_ent_def" name="eq_mdl-cond_ent_def"></a>

For the flipped bit, the two rows are $(0.9,0.1)$ and $(0.1,0.9)$, each with
entropy $H_b(0.1)=0.325$ nats, so $H(Y\mid X)=0.325$ nats. Even after observing
$X$, $Y$ still retains $0.325$ of its original $0.693$ nats of surprise.

Notice that the three numbers satisfy $1.018=0.693+0.325$. This is the chain
rule $H(X,Y)=H(X)+H(Y\mid X)$ from
[Joint and Conditional Entropy](#subsec_mdl-joint-conditional-entropy): the surprise in the pair equals
the surprise in $X$ plus the additional surprise in $Y$ once $X$ is known.

#### Mutual Information <a id="mutual-information" name="mutual-information"></a>

Conditional entropy captures the part of the surprise in $Y$ that $X$ cannot
explain. What we want now is the part the two variables share. If $X$ and $Y$
were independent, their joint distribution would be the product of their
marginals, $P_X \otimes P_Y$, placing $p_X(x)\,p_Y(y)$ in every cell. The
*mutual information* is the KL divergence from the actual joint distribution to
that independent product:

$$I(X; Y) = D_{\textrm{KL}}\big(P_{X,Y} \,\|\, P_X \otimes P_Y\big) = \mathbb{E}_{(x, y) \sim P_{X,Y}} \left[ \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)} \right].$$

<p align="right">(37.6.3)</p>

<a id="eq_mdl-mut_ent_def" name="eq_mdl-mut_ent_def"></a>

For the flipped bit, the product of the marginals puts $0.25$ in every cell.
The ratio of the joint probability to the independent product is therefore
$0.45/0.25=1.8$ on the diagonal, where $X$ and $Y$ agree, and $0.05/0.25=0.2$
off the diagonal, where they disagree. Averaging the log-ratios under the joint
distribution gives

$$
I(X;Y)=0.9\ln1.8+0.1\ln0.2=0.529-0.161=0.368\textrm{ nats}.
$$

Agreements occur $1.8$ times as often as independence predicts, and
disagreements one fifth as often; mutual information is simply the expected
logarithm of this factor. Because a KL divergence also measures the extra code
length incurred by using the wrong model ([Section 37.2](#sec_mdl-coding-compression)),
$I(X;Y)$ is the number of nats per pair wasted by a code that treats $X$ and
$Y$ as independent. We encounter this exact penalty in
[Section 17.9](23_chapter_diffusion-models.md#sec_diffusion-discrete), when a network predicts two masked tokens
independently.

We can also read [Eq. 37.6.3](#eq_mdl-mut_ent_def) one row of the table at a time.
Dividing numerator and denominator by $p_X(x)$ turns the ratio into
$p(y\mid x)/p_Y(y)$, rewriting the expectation over pairs as an average over
$x$ of the KL divergence between the conditional and marginal distributions of
$Y$:

$$I(X;Y)=\mathbb{E}_{x\sim P_X}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p_Y(y)\big)\Big].$$

<p align="right">(37.6.4)</p>

<a id="eq_mdl-mi-conditional-form" name="eq_mdl-mi-conditional-form"></a>

In this form, mutual information measures how far, on average, observing $x$
shifts the distribution of $Y$ away from its marginal. For the flipped bit,
each conditional row, $(0.9,0.1)$ or $(0.1,0.9)$, lies
$0.9\ln1.8+0.1\ln0.2=0.368$ nats from the marginal $(0.5,0.5)$. This
asymmetric perspective is especially natural when the two variables play
different roles, such as an input and the output of a noisy encoder, and we
will return to it in [The Information Bottleneck](#sec_mdl-information-bottleneck).

**Proposition (properties of mutual information).** *For any pair $(X,Y)$,
$I(X;Y)=I(Y;X)\ge0$, with equality if and only if $X$ and $Y$ are
independent. When the entropies involved are finite,*

$$
I(X;Y)=H(X)+H(Y)-H(X,Y)=H(X)-H(X\mid Y)=H(Y)-H(Y\mid X).
$$

**Proof.** Swapping $X$ and $Y$ leaves the ratio in [Eq. 37.6.3](#eq_mdl-mut_ent_def)
unchanged, which proves symmetry. Nonnegativity and the equality condition
follow immediately from Gibbs' inequality applied to $P_{X,Y}$ and
$P_X \otimes P_Y$: the KL divergence is nonnegative and vanishes if and only if
$p_{X,Y}(x,y) = p_X(x)\,p_Y(y)$ everywhere, which is the definition of
independence. To obtain the entropy identities, split the logarithm of the
ratio into three terms and take expectations:

$$
I(X; Y) = \mathbb{E}\left[\log p_{X,Y}(x,y)\right] - \mathbb{E}\left[\log p_X(x)\right] - \mathbb{E}\left[\log p_Y(y)\right] = -H(X,Y) + H(X) + H(Y).
$$

Substituting the chain rule in its two orders,
$H(X,Y) = H(Y) + H(X \mid Y)=H(X)+H(Y\mid X)$, yields the remaining two forms.
$\blacksquare$

Thus $X$ says exactly as much about $Y$ as $Y$ says about $X$. The final
identity interprets mutual information as a reduction in uncertainty: observing
$X$ lowers the surprise in $Y$ from $H(Y)$ to $H(Y\mid X)$—for the flipped bit,
from $0.693$ down to $0.325$ nats. Nonnegativity also implies the
subadditivity bound $H(X,Y)\le H(X)+H(Y)$, with equality only at independence:
a pair never carries more surprise than its components taken separately.
[Figure: Mutual information $I(X;Y)$ as the overlap of the entropies $H(X)$…](#fig_mdl-mi-overlap) illustrates these relationships visually; each
identity in the proposition is simply a different way of reading off the area
of the overlap.

![Mutual information $I(X;Y)$ as the overlap of the entropies $H(X)$ and $H(Y)$: the crescents are the conditional entropies $H(X\mid Y)$ and $H(Y\mid X)$, the union is the joint entropy $H(X,Y)$, and the three equivalent expressions for $I(X;Y)$ follow by reading off the areas.](img/mdl-it-mi-overlap.svg)

<a id="fig_mdl-mi-overlap" name="fig_mdl-mi-overlap"></a>

The function `mutual_information` below implements the divergence form for any
discrete joint table, and we will reuse it throughout the section. The cell
also checks the identity $I(X;Y) = H(Y) - H(Y\mid X)$ by averaging the row
entropies.

<a id="mutual-information-joint-conditional" name="mutual-information-joint-conditional"></a>

```python
p_xy = np.array([[0.45, 0.05],    # rows x, columns y: a fair bit X and
                 [0.05, 0.45]])   # its copy Y, flipped with probability 0.1

def entropy(p):
    """Entropy of a p.m.f. of any shape, in nats (0 log 0 = 0)."""
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def mutual_information(p_xy):
    """I(X;Y) of a discrete joint p.m.f. (rows x, columns y), in nats."""
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    m = p_xy > 0                                  # 0 log 0 = 0
    return float((p_xy[m] * np.log(p_xy[m] / (p_x * p_y)[m])).sum())

p_x, p_y = p_xy.sum(axis=1), p_xy.sum(axis=0)     # marginals from the joint
H_rows = sum(p_x[i] * entropy(p_xy[i] / p_x[i]) for i in range(2))   # H(Y|X)
I = mutual_information(p_xy)
print(f'I(X;Y) = {I:.4f} nats (KL form) = {entropy(p_y) - H_rows:.4f} '
      f'(H(Y) - H(Y|X)) = {I / np.log(2):.3f} bits')
```

Both expressions return $0.3681$ nats, or $0.531$ bits: a copy that flips one
time in ten still conveys just over half a bit about the original.

#### The Gaussian Pair <a id="subsec_mdl-mi-gaussian" name="subsec_mdl-mi-gaussian"></a>

So far we have worked with discrete tables, whereas most variables in deep
learning (activations, gradients, and embeddings) are continuous. One continuous
case can be computed completely by hand: the bivariate Gaussian. It will serve
as our second running example and form the foundation for both the
rate–distortion curve and the information bottleneck later in this section. For
continuous densities, discrete entropies are replaced by the differential
entropies $h$ of [Differential Entropy](#subsec_mdl-differential-entropy), which can be
negative and depend on the units of measurement. The KL definition of mutual
information suffers from neither drawback. Because the chain-rule algebra never
relied on discreteness, $I(X;Y)=h(X)+h(Y)-h(X,Y)=h(Y)-h(Y\mid X)$ whenever
these quantities are finite, where $h(Y\mid X)$ denotes the differential
entropy of the conditional density $p(y\mid x)$, averaged over $x$.

**Proposition (Gaussian mutual information).** *If $(X, Y)$ is bivariate
Gaussian with variances $\sigma_X^2,\sigma_Y^2>0$ and correlation coefficient
$\rho$, $\rho^2<1$, then*

$$I(X; Y) = -\tfrac{1}{2} \log\left(1 - \rho^2\right).$$

<p align="right">(37.6.5)</p>

<a id="eq_mdl-gaussian_mi" name="eq_mdl-gaussian_mi"></a>

**Proof.** We use $I(X;Y)=h(Y)-h(Y\mid X)$. A Gaussian variable with variance
$\sigma^2$ has differential entropy $\tfrac12\log(2\pi e\sigma^2)$
([Maximum Entropy and the Gaussian](#subsec_mdl-gaussian-max-entropy)), so
$h(Y)=\tfrac12\log(2\pi e\sigma_Y^2)$. Conditioned on $X=x$, $Y$ remains
Gaussian with variance $\sigma_Y^2(1-\rho^2)$, regardless of $x$. This is the
variance of the residual left after subtracting the best linear prediction of
$Y$ from $X$, and for a bivariate Gaussian that residual is independent of $X$
([Conditioning](33_chapter_mdl-probability-statistics.md#subsec_mdl-mvn-conditioning)). Hence
$h(Y\mid X)=\tfrac12\log\big(2\pi e\sigma_Y^2(1-\rho^2)\big)$, and subtracting
gives $-\tfrac12\log(1-\rho^2)$. $\blacksquare$

The result depends solely on $1-\rho^2$, the fraction of $Y$'s variance left
unexplained by $X$. Notice that the units of $Y$ have cancelled out—our first
glimpse of the coordinate invariance proved in
[Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation).

When $\rho = 0$, the variables are independent and $I(X;Y) = 0$. As
$\rho \to \pm 1$, the joint density collapses onto a straight line and
$I(X;Y) \to \infty$. Between those extremes, $\rho = 0.5$ yields $0.144$ nats,
$\rho = 0.9$ yields $0.830$ nats, and $\rho = 0.99$ yields $1.959$ nats. The
bivariate Gaussian with standard normal marginals and $\rho=0.9$ will reappear
throughout this section; we refer to it as the *Gaussian pair at $\rho=0.9$*.

As the limit $\rho \to \pm 1$ shows, mutual information can indeed be infinite.
This phenomenon will come up twice later—for deterministic layers of a neural
network and for the encoder of the information bottleneck. If $Y=X$ for a
continuous random variable $X$, knowing $X$ pins down $Y$ to infinitely many
decimal places, and the same holds whenever $Y$ is a deterministic function of
$X$ that takes no single value with positive probability. By contrast, infinite
mutual information is impossible when $Y$ is discrete with finite entropy: then
$I(X;Y)=H(Y)-H(Y\mid X)\le H(Y)$ regardless of $X$, where $H(Y\mid X)$ averages
the entropy of $p(\cdot\mid x)$ over $x$. For a standard normal $X$, for
instance, the sign of $X$ carries exactly $\ln 2$ nats. This same ceiling caps
the Jensen–Shannon divergence of [Section 16.1](22_chapter_generative-adversarial-networks.md#sec_basic_gan) at $\ln 2$: as shown
there, it equals the mutual information between a sample and the binary label
identifying its source.

#### Pointwise Mutual Information <a id="subsec_mdl-pmi" name="subsec_mdl-pmi"></a>

Mutual information averages over all pairs of outcomes, which hides which
specific pairs drive the dependence. Often a single pair is what we care about:
does seeing the word *new* make the next word *york* much more likely than
chance? The summand inside [Eq. 37.6.3](#eq_mdl-mut_ent_def) answers this directly.
It is the *pointwise mutual information*,

$$\textrm{pmi}(x, y) = \log\frac{p_{X, Y}(x, y)}{p_X(x)\, p_Y(y)},$$

<p align="right">(37.6.6)</p>

<a id="eq_mdl-pmi_def" name="eq_mdl-pmi_def"></a>

which compares how often the specific pair $(x, y)$ occurs with how often it
would occur if $X$ and $Y$ were independent. A positive pmi indicates that the
two outcomes attract (they co-occur more often than chance predicts), a
negative pmi indicates that they repel, and
$I(X;Y) = \mathbb{E}_{(x,y) \sim P_{X,Y}}[\textrm{pmi}(x,y)]$ is their average
attraction. For the flipped bit, the pmi is $\ln1.8=+0.588$ on the two agreeing
cells and $\ln0.2=-1.609$ on the two disagreeing cells—the exact logarithms we
averaged earlier.

Pointwise mutual information is a classic tool in natural language processing
(Church & Hanks, 1990), where it separates *collocations*, word pairs that
naturally belong together, from words that co-occur simply because both are
common. Suppose we count consecutive word pairs (bigrams) in a small corpus and
tally how often each of *new*, *machine*, and *the* is followed by *york*,
*learning*, or *day*:

| count | york | learning | day |
| :-- | --: | --: | --: |
| **new** | 38 | 3 | 9 |
| **machine** | 1 | 46 | 3 |
| **the** | 11 | 21 | 168 |

Raw counts are misleading here. "The day" is by far the most frequent pair
($168$ occurrences versus $38$ for "new york") simply because *the* and *day*
are both high-frequency words. The code below divides each joint frequency by
the product of its two marginal word frequencies, prints the resulting pmi for
four pairs, and reports the mutual information of the full table.

<a id="mutual-information-pmi-corpus" name="mutual-information-pmi-corpus"></a>

```python
counts = np.array([[38., 3., 9.],      # new york / new learning / new day
                   [1., 46., 3.],      # machine ...
                   [11., 21., 168.]])  # the ...
first, second = ['new', 'machine', 'the'], ['york', 'learning', 'day']

p = counts / counts.sum()
pmi = np.log(p / (p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)))
for (i, j) in [(0, 0), (1, 1), (2, 2), (2, 0)]:
    print(f'pmi({first[i]}, {second[j]}) = {pmi[i, j]:6.3f} nats '
          f'(count {counts[i, j]:.0f})')
print(f'I(first; second) = {float((p * pmi).sum()):.4f} nats')
```

Once we correct for the marginals, the true collocations rise to the top:
"new york" scores $1.52$ nats and "machine learning" scores $1.37$, whereas the
frequent pair "the day" reaches only $0.34$. Meanwhile, "the york" is negative
at $-1.11$ nats, occurring roughly three times less often than independence
would predict. The mutual information of the table, $0.41$ nats, summarizes how
strongly the first word constrains the second on average. This same marginal
correction reappears in learned word embeddings
([Word Embedding (word2vec)](25_chapter_natural-language-processing-pretraining.md#sec_word2vec)): by training a skip-gram model to
distinguish observed pairs of neighboring words from $K$ random pairs, we
implicitly factorize the matrix of shifted pointwise mutual informations,
$\textrm{pmi}(x,y)-\log K$ (Levy & Goldberg, 2014), as Exercise
[Negative sampling as shifted PMI](#ex_mdl-mutual-information-negative-sampling-pmi) of
[Section 37.7](#sec_mdl-mi-estimation) derives.

#### Mutual Information and Correlation <a id="sec_mdl-mi-nonlinear-correlation" name="sec_mdl-mi-nonlinear-correlation"></a>

The correlation coefficient $\rho(X,Y)=\textrm{Cov}(X,Y)/(\sigma_X\sigma_Y)$ of
[Section 36.2](33_chapter_mdl-probability-statistics.md#sec_mdl-joint-distributions) detects only linear dependence: having
$\rho(X,Y)=0$ does not imply independence. Mutual information, by contrast,
vanishes if and only if the variables are independent. Returning to our opening
example makes this difference concrete.

Let $X \sim \mathcal{N}(0, 1)$ and $Y = X^2 + 0.3\,\epsilon$ with independent
$\epsilon \sim \mathcal{N}(0,1)$, a pair whose correlation is $\rho=0$. Writing
$I(X;Y)=h(Y)-h(Y\mid X)$ lets us evaluate the mutual information using
one-dimensional integrals. Conditioned on $X=x$, the only randomness left in
$Y$ is the additive noise, and shifting a distribution by the known constant
$x^2$ leaves differential entropy unchanged, so
$h(Y\mid X)=h(0.3\,\epsilon)=\tfrac12\ln(2\pi e\cdot0.09)=0.215$ nats. Before
computing $h(Y)$ numerically, we can bound it analytically: $Y$ has variance
$\textrm{Var}(X^2)+0.09=2.09$, and among all densities with a given variance
the Gaussian maximizes differential entropy
([Maximum Entropy and the Gaussian](#subsec_mdl-gaussian-max-entropy)), giving
$h(Y)\le\tfrac12\ln(2\pi e\cdot2.09)=1.79$ nats and thus
$I(X;Y)\le1.79-0.215=1.57$ nats. Because the marginal density of $Y$ is a
continuous mixture over $x$,
$p_Y(y)=\int\mathcal N(x;0,1)\,\mathcal N(y;x^2,0.09)\,dx$, with no closed
form, we integrate it numerically to obtain $h(Y)$.

<a id="mdl-mutual-information-mutual-information-as-nonlinear-correlation-1" name="mdl-mutual-information-mutual-information-as-nonlinear-correlation-1"></a>

```python
normal = lambda t, var: np.exp(-t**2 / (2 * var)) / np.sqrt(2 * np.pi * var)
xs = np.linspace(-6, 6, 6001)              # quadrature grid for X
ys = np.linspace(-2.5, 30, 6501)           # grid for Y = X^2 + 0.3 eps
dx, dy = xs[1] - xs[0], ys[1] - ys[0]
p_Y = np.concatenate([                     # p_Y(y) = int N(x;0,1) N(y;x^2,0.09) dx
    (normal(xs, 1) * normal(c[:, None] - xs**2, 0.09)).sum(axis=1) * dx
    for c in np.array_split(ys, 13)])      # 13 chunks keep memory small
h_Y = float(-(p_Y[p_Y > 0] * np.log(p_Y[p_Y > 0])).sum() * dy)
h_noise = 0.5 * np.log(2 * np.pi * np.e * 0.09)   # h(Y|X) = h(0.3 eps)
print(f'h(Y) = {h_Y:.3f}, h(Y|X) = {h_noise:.3f}, '
      f'I(X;Y) = h(Y) - h(Y|X) = {h_Y - h_noise:.3f} nats')
```

The pair shares $1.141$ nats. This sits well below our Gaussian upper bound of
$1.57$ nats because the density of $Y$—concentrated near zero with a long right
tail—is far from Gaussian. At the same time, it exceeds the $0.830$ nats of the
Gaussian pair at $\rho=0.9$, even though its linear correlation is zero.
[Figure: Three pairs compared by correlation and by mutual information](#fig_mdl-mi-corr-vs-mi) compares all three cases side by side.

![Three pairs compared by correlation and by mutual information. (a) A Gaussian pair with correlation $0.9$. (b) $Y=X^2+0.3\epsilon$, whose correlation vanishes by symmetry even though $X$ nearly determines $Y$; note the different vertical scale in (b). (c) An independent pair. Correlation cannot distinguish (b) from (c), whereas mutual information ranks (b) above (a).](img/mdl-it-mi-corr-vs-mi.svg)

<a id="fig_mdl-mi-corr-vs-mi" name="fig_mdl-mi-corr-vs-mi"></a>

Correlation and mutual information differ in a second fundamental way: their
behavior under changes of coordinates. Measuring temperature in Fahrenheit
instead of Celsius, or recording a price on a logarithmic scale, changes
nothing about how informative that variable is about anything else, so a
principled measure of dependence should remain invariant.

**Proposition (reparameterization invariance).** *Let $\phi$ and $\psi$ be
invertible maps of the values of $X$ and of $Y$. Then
$I(\phi(X);\psi(Y))=I(X;Y)$.*

**Proof.** For discrete variables, invertible maps simply relabel the outcomes:
the joint distribution of $(\phi(X), \psi(Y))$ assigns the same probabilities
as that of $(X, Y)$ to the relabeled outcomes, leaving the sum in
[Eq. 37.6.3](#eq_mdl-mut_ent_def) unchanged. For continuous variables, we prove the
smooth case here to show the mechanism; [The Data-Processing Inequality](#subsec_mdl-dpi) removes the
smoothness assumption. Suppose $\phi$ and $\psi$ are continuously
differentiable with continuously differentiable inverses, and change variables
via $(x, y) \mapsto (\phi(x), \psi(y))$. The joint density of the transformed
pair at $(\phi(x),\psi(y))$ is
$p_{X,Y}(x,y)\,|\det D\phi(x)|^{-1}|\det D\psi(y)|^{-1}$, while the two
marginal densities pick up the factors $|\det D\phi(x)|^{-1}$ and
$|\det D\psi(y)|^{-1}$. Those Jacobian factors cancel in the density ratio, so
the integrand of [Eq. 37.6.3](#eq_mdl-mut_ent_def) takes the same value at
corresponding points, and its expectation is unchanged. A set of exceptional
points of probability zero, such as the origin for $x\mapsto x^3$, does not
affect the integral. $\blacksquare$

Differential entropy lacks this invariance because its Jacobian factor has
nothing to cancel against, which is why $h$ depends on units. Correlation is
preserved only by affine transformations (up to sign). Applying the invertible
map $x\mapsto x^3$ to the first coordinate of the Gaussian pair at $\rho=0.9$,
for example, leaves mutual information fixed at $0.830$ nats, while the
correlation drops from $0.9$ to $3\rho/\sqrt{15}=0.697$ (since
$\mathbb{E}[X^3Y]=3\rho$ and $\textrm{Var}(X^3)=15$ for standard normal $X$).
Mutual information asks whether two variables carry information about each
other in *any* coordinates, not whether they happen to lie along a straight
line.

### Processing and Prediction <a id="processing-and-prediction" name="processing-and-prediction"></a>

We now establish the three results promised in the introduction. The first two
are fundamental limits: processing data cannot create information, and
accurate prediction requires a minimum amount of it. Both follow from a single
identity, the chain rule for mutual information. The third result turns the
cross-entropy loss of any probabilistic model into a direct lower bound on the
information carried by its input.

#### Conditional Mutual Information and the Chain Rule <a id="conditional-mutual-information-and-the-chain-rule" name="conditional-mutual-information-and-the-chain-rule"></a>

Let us extend the flipped bit by one step. Suppose $Z$ is produced by flipping
$Y$ once more, independently, with probability $0.2$—a fair bit sent over two
noisy lines in series, or a label followed by a noisy feature and a noisy copy
of that feature ([Figure: Two flips in series: a fair bit $X$ is flipped with probability $0.1$…](#fig_mdl-it-bsc-chain)). Two flips in series act as a
single flip: the bit arrives inverted if and only if exactly one of the two
lines flips it, which happens with probability $0.1\cdot0.8+0.9\cdot0.2=0.26$.
The pair $(X,Z)$ is therefore a flipped bit with $\delta=0.26$, giving
$I(X;Z)=\ln2-H_b(0.26)=0.120$ nats. The second noisy line has wiped out two
thirds of the $0.368$ nats that $Y$ carried.

![Two flips in series: a fair bit $X$ is flipped with probability $0.1$ to give $Y$, and $Y$ is flipped with probability $0.2$ to give $Z$; the two flips compose to a single flip with probability $0.26$. The second flip removes two thirds of the information, and $I(X;Z\mid Y)=0$ expresses that $Z$ knows nothing about $X$ that $Y$ does not already know.](img/mdl-it-bsc-chain.svg)

<a id="fig_mdl-it-bsc-chain" name="fig_mdl-it-bsc-chain"></a>

With three variables, a new question arises: how much information do $X$ and
$Y$ share once $Z$ is already known? Just as entropy has a conditional version,
so does mutual information:

$$I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z),$$

<p align="right">(37.6.7)</p>

<a id="eq_mdl-cond_mi_def" name="eq_mdl-cond_mi_def"></a>

where $H(X\mid Y,Z)$ is the conditional entropy of $X$ given the pair $(Y,Z)$.
Writing each conditional entropy as an expectation and combining the logarithms
yields the divergence form
$I(X; Y \mid Z) = \mathbb{E}_{z}\big[D_{\textrm{KL}}(P_{X,Y \mid z}\,\|\, P_{X \mid z} \otimes P_{Y \mid z})\big]$,
which is simply the ordinary mutual information averaged over the conditional
distributions for each value of $z$. Because it is an expectation of KL
divergences, $I(X; Y \mid Z)$ is always nonnegative, and it equals zero if and
only if $X$ and $Y$ are conditionally independent given $Z$.

This definition lets us split the information that the pair $(Y,Z)$ carries
about $X$ into two pieces. Subtracting and adding $H(X\mid Z)$ inside
$I(X;Y,Z)=H(X)-H(X\mid Y,Z)$ gives

$$
I(X; Y, Z) = \underbrace{H(X) - H(X \mid Z)}_{I(X;\, Z)}
+ \underbrace{H(X \mid Z) - H(X \mid Y, Z)}_{I(X;\, Y \mid Z)}.
$$

This identity is the *chain rule for mutual information*, and it holds in full
generality when each term is written in KL form. In words, what $(Y,Z)$ tells
us about $X$ equals what $Z$ tells us plus what $Y$ adds once $Z$ is known. We
can equally well condition on $Y$ first. For our two flips in series, the two
orderings decompose the same total in two ways. Because $Z$ is generated from
$Y$ and independent noise, once $Y$ is known $Z$ adds nothing further about
$X$: $I(X;Z\mid Y)=0$, so putting $Y$ first gives
$I(X;Y,Z)=I(X;Y)+0=0.368$ nats. Putting $Z$ first splits the same $0.368$ nats
as $I(X;Z)+I(X;Y\mid Z)=0.120+I(X;Y\mid Z)$, leaving $I(X;Y\mid Z)=0.248$ nats.
Here conditioning on $Z$ reduced what $Y$ reveals about $X$, because $Z$
already holds part of that information. As we will see in the next subsection,
however, conditioning can also *increase* mutual information.

#### The Data-Processing Inequality <a id="subsec_mdl-dpi" name="subsec_mdl-dpi"></a>

In a neural network, each hidden layer is computed from the layer below it,
which in turn is computed from the input. Can such processing ever create
information about the input that the earlier layer did not already contain? For
the two noisy lines the answer was no, and the reason has nothing to do with
bits in particular.

Three random variables $X, Y, Z$ form a *Markov chain*, written $X \to Y \to Z$,
when $Z$ depends on $(X, Y)$ solely through $Y$, meaning
$p(z \mid x, y) = p(z \mid y)$. This captures the exact structure of sequential
processing: $Y$ is produced from $X$ (a measurement, feature map, or hidden
layer), and $Z$ is then computed from $Y$ alone, possibly with fresh
randomness. Equivalently, $X$ and $Z$ are conditionally independent given $Y$,
so $I(X; Z \mid Y) = 0$.

**Proposition (data-processing inequality).** *If $X \to Y \to Z$ is a
Markov chain and the entropies involved are finite, then*

$$
I(X; Z) \leq I(X; Y),
$$

*with equality if and only if $I(X; Y \mid Z) = 0$, that is, if and only if
$X \to Z \to Y$ is also a Markov chain* (Cover & Thomas, 1999).

**Proof.** Expand $I(X; Y, Z)$ by the chain rule in both orders:

$$
I(X; Z) + I(X; Y \mid Z) = I(X; Y, Z) = I(X; Y) + I(X; Z \mid Y).
$$

By the Markov property the last term vanishes, leaving
$I(X; Z) = I(X; Y) - I(X; Y \mid Z) \leq I(X; Y)$, since conditional mutual
information is nonnegative. Equality holds if and only if
$I(X; Y \mid Z) = 0$. $\blacksquare$

No processing of $Y$, whether deterministic or randomized, can increase the
information it carries about $X$. For our two flips in series, the inequality
simply reads $0.120 \le 0.368$.

Notice that this inequality relies strictly on the Markov chain structure, not
on conditioning in general: outside a Markov chain, conditioning can create
dependence where none existed. Suppose $X$ and $Y$ are independent fair bits
and $Z = X \oplus Y$ is their exclusive or. Marginally $X$ and $Y$ share zero
information, yet once $Z$ is revealed, $Y$ determines $X$ completely. The
code below computes the mutual informations for both the two flips in series
and this XOR triple.

<a id="mutual-information-dpi-check" name="mutual-information-dpi-check"></a>

```python
def cond_mi(p_abc):
    """I(A;B|C) of a joint p.m.f. indexed [a, b, c], in nats."""
    p_ac, p_bc, p_c = p_abc.sum(1), p_abc.sum(0), p_abc.sum((0, 1))
    m = p_abc > 0                                  # 0 log 0 = 0
    ratio = ((p_abc * p_c[None, None, :])[m]
             / (p_ac[:, None, :] * p_bc[None, :, :])[m])
    return float((p_abc[m] * np.log(ratio)).sum())

flip = lambda d: np.array([[1 - d, d], [d, 1 - d]])   # p(output | input)
p_xyz = 0.5 * flip(0.1)[:, :, None] * flip(0.2)[None, :, :]   # X -> Y -> Z
I_xy, I_xz = mutual_information(p_xyz.sum(2)), mutual_information(p_xyz.sum(1))
I_xz_y, I_xy_z = cond_mi(p_xyz.transpose(0, 2, 1)), cond_mi(p_xyz)
print(f'I(X;Y) = {I_xy:.4f}, I(X;Z) = {I_xz:.4f}, '
      f'I(X;Z|Y) = {I_xz_y:.4f}, I(X;Y|Z) = {I_xy_z:.4f}')
print(f'I(X;Y,Z) by the chain rule: {I_xz + I_xy_z:.4f} = {I_xy + I_xz_y:.4f}')
p_xor = np.zeros((2, 2, 2))
for a, b in np.ndindex(2, 2):
    p_xor[a, b, a ^ b] = 0.25          # independent fair bits, Z = X xor Y
print(f'XOR: I(X;Y) = {mutual_information(p_xor.sum(2)):.4f}, '
      f'I(X;Y|Z) = {cond_mi(p_xor):.4f} nats')
```

For the two flips, $I(X; Z \mid Y) = 0$ confirms the Markov property
numerically, and both chain-rule decompositions of $I(X; Y, Z)$ yield $0.3681$
nats. For the exclusive or, conditioning on $Z$ boosts the mutual information
between $X$ and $Y$ from $0$ to the full $\ln2=0.693$ nats of a bit.

When does processing lose no information at all? By the proposition, equality
holds if and only if $X\to Z\to Y$ is also a Markov chain, meaning $Z$ retains
everything $Y$ tells us about $X$. An invertible transformation $Z=g(Y)$
certainly achieves this, since $Y$ can be recovered from $Z$. Yet a map can
also discard part of $Y$ without losing information about $X$, as long as
whatever it discards is unrelated to $X$. For example, the total number of
heads in a sequence of coin flips preserves everything the sequence says about
the coin's bias, because the order of the flips carries no information about
that bias. Any summary $T(Y)$ with this property (so that $p(x \mid y)$ depends
on $y$ only through $T(y)$, and therefore $I(X;T(Y))=I(X;Y)$) is called a
*sufficient statistic*. The sufficient statistics of an exponential family
([Section 36.4](33_chapter_mdl-probability-statistics.md#sec_mdl-exponential-family)) are precisely summaries of this kind,
with $Y$ playing the role of the data and $X$ the parameter $\theta$ (equipped
with a prior so that $I(\theta;Y)$ is well defined).

The data-processing inequality itself requires neither finite entropies nor
densities. Because mutual information is a KL divergence, and no map of the
data, random or deterministic, can increase a KL divergence
([Data Processing](#subsec_mdl-f-div-data-processing) proves this for countable sets, and
it holds in full generality), Exercise
[Data processing from $f$-divergences](#ex_mdl-mutual-information-dpi-from-f-divergence) turns that fact into a
general proof of the inequality. Applying the inequality once to an invertible
map and once to its inverse also yields the reparameterization invariance of
[Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation) without needing smoothness.

When applied to deep networks, the data-processing inequality is easy to
misread. The layers of a network form a Markov chain
$X \to Z_1 \to Z_2 \to \cdots$, so $I(X; Z_\ell)$ cannot increase with depth
$\ell$. From here to the end of this part, let $Y$ denote a prediction label
rather than the middle variable of a chain. Whatever a network knows about the
label must pass through the input, so $Y \to X \to Z_1 \to Z_2 \to \cdots$ is
also a Markov chain, and $I(Y; Z_\ell)$ cannot increase with $\ell$ either. No
architecture can conjure up label information that was absent from the input,
and no later layer can recover information that an earlier layer threw away.

This does *not* mean depth is unhelpful. Hidden layers do not add information
about the label; rather, they reorganize existing information so that a simple
final layer can read it out. Suppose the label $Y$ is a fair bit, and the input
$X \in \mathbb{R}^2$ is uniform on the circle of radius $1$ when $Y=0$ and on
the circle of radius $2$ when $Y=1$. The input determines the label exactly, so
$I(Y;X)=\ln2$, yet no straight line separates two concentric circles. The best
linear classifier places its decision boundary tangent to the inner circle: it
classifies the entire inner circle correctly, along with the one third of the
outer circle that lies beyond the line, achieving an accuracy of $2/3$. Now
apply a single nonlinear feature $Z=\|X\|^2$, which takes only the values $1$
and $4$. A simple threshold between them classifies every point perfectly, even
though $I(Y;Z)=\ln2$ is no larger than $I(Y;X)$. The transformation added no
information, yet made all of it linearly readable. Exercise
[Information versus usable information](#ex_mdl-mutual-information-usable-information) formalizes a notion of
usable information that counts only what a restricted family of classifiers can
extract.

One final caution applies to the input chain $X \to Z_1 \to Z_2 \to \cdots$.
For a deterministic layer, $H(Z_\ell\mid X)=0$. If the representation is
discrete or quantized, $I(X;Z_\ell)$ simply reduces to the entropy
$H(Z_\ell)$; if it is continuous, $I(X;Z_\ell)$ is typically infinite
([The Gaussian Pair](#subsec_mdl-mi-gaussian)). As a measure of how much a layer retains
about its input, $I(X;Z_\ell)$ is therefore meaningful only when the layer
injects noise or produces a discrete output.

#### Fano's Inequality <a id="subsec_mdl-fano" name="subsec_mdl-fano"></a>

Accurate prediction demands mutual information. A classifier that achieves
$5\%$ error across $1{,}000$ classes must receive an input carrying most of the
label's entropy, and Fano's inequality tells us exactly how much.

**Proposition (Fano's inequality).** *Let $Y$ take values in a set of $k$
elements, let $\hat Y=g(X)$ be any estimate of $Y$ computed from $X$ and
taking values in the same set, and let $P_e=P(\hat Y\ne Y)$ be its error
probability. Then*

$$H_b(P_e) + P_e \log(k - 1) \geq H(Y \mid X) = H(Y) - I(X; Y).$$

<p align="right">(37.6.8)</p>

<a id="eq_mdl-fano" name="eq_mdl-fano"></a>

The left-hand side has a clean coding interpretation as the cost of repairing
the estimate $\hat Y$: it takes $H_b(P_e)$ nats to specify whether $\hat Y$ is
wrong, and whenever it is wrong (with probability $P_e$), at most $\log(k-1)$
nats to specify which of the remaining $k-1$ labels is correct. Anyone who has
both the estimate and the repair knows $Y$ exactly, so the repair cannot cost
less than the uncertainty about $Y$ left by $\hat Y$—which, by data
processing, is at least the uncertainty left by $X$.

The proof turns this intuition into an exact bound using a single device: an
indicator variable for whether an error occurred. The rest is just the chain
rule.

**Proof.** Let $W = \mathbf{1}\{\hat Y \neq Y\}$ be the error indicator. We
expand $H(W, Y \mid \hat Y)$, the remaining uncertainty about both the error and
the true label given the estimate, in two ways. First, $W$ is completely
determined by $(Y,\hat Y)$ and therefore adds no entropy, so
$H(W, Y \mid \hat Y) = H(Y \mid \hat Y)$. Second, the chain rule gives
$H(W, Y \mid \hat Y) = H(W \mid \hat Y) + H(Y \mid W, \hat Y)$, and we bound
each term separately:

* Conditioning cannot increase entropy, since
  $H(W)-H(W\mid\hat Y)=I(W;\hat Y)\ge0$. Therefore
  $H(W \mid \hat Y) \leq H(W) = H_b(P_e)$.
* When $W=0$, the label equals $\hat Y$ and has zero uncertainty. When $W=1$
  (which happens with probability $P_e$), the label must be one of the $k-1$
  values other than $\hat Y$, so its entropy is at most $\log(k-1)$. Averaging
  over $W$ gives $H(Y \mid W, \hat Y) \leq P_e \log(k-1)$.

Combining both bounds yields $H(Y\mid\hat Y)\le H_b(P_e)+P_e\log(k-1)$.
Finally, because $\hat Y$ is computed solely from $X$, the triple
$Y \to X \to \hat Y$ forms a Markov chain, and the data-processing inequality
gives $I(Y; \hat Y) \leq I(Y; X)$, or equivalently
$H(Y \mid \hat Y) \geq H(Y \mid X)$. $\blacksquare$

Notice that the count of $k-1$ remaining labels in the second step relies on
$\hat Y$ taking values inside the same label set. If the classifier is allowed
to answer "abstain", then $\log k$ must replace $\log(k-1)$, and the stated
inequality breaks down: for a fair bit $Y$ independent of $X$ and a classifier
that always abstains, $P_e=1$ and the left-hand side becomes $H_b(1)+\ln1=0$,
which lies below $H(Y\mid X)=\ln2$.

In the simplest case, Fano's bound is exact. For the flipped bit with the
estimate $\hat Y=X$, we have $P_e=0.1$ and $k=2$, so the left-hand side equals
$H_b(0.1)+0.1\ln1=0.325$, matching $H(Y\mid X)$ exactly.

No classifier, regardless of architecture or training procedure, can beat
Fano's bound. For $1{,}000$ balanced classes, $H(Y)=\ln1000=6.91$ nats;
rearranging [Eq. 37.6.8](#eq_mdl-fano) for $I(X;Y)$ shows the minimum mutual
information required to achieve each target error rate.

<a id="mutual-information-fano" name="mutual-information-fano"></a>

```python
H_b = lambda p: -p * np.log(p) - (1 - p) * np.log(1 - p)   # binary entropy
k = 1000
for p_e in (0.01, 0.05, 0.2, 0.5):
    need = np.log(k) - H_b(p_e) - p_e * np.log(k - 1)
    print(f'P_e = {p_e:4.2f}: I(X;Y) >= {need:.3f} of log k = {np.log(k):.3f} nats')
```

Reaching $5\%$ error requires at least $6.36$ of the $6.91$ nats of label
entropy ($92\%$ of the total), and even a classifier that is wrong half the time
needs $2.76$ nats, or two fifths of the total.

#### The Loss Certificate <a id="subsec_mdl-loss-certificate" name="subsec_mdl-loss-certificate"></a>

Fano's inequality turns a classification error rate into a lower bound on
mutual information. A language model, however, is not evaluated by hard error
rate; like almost every model trained by maximum likelihood, it reports a
cross-entropy loss instead. That loss yields a lower bound on mutual
information as well, and the proof takes only three lines.

**Proposition (a loss certifies information).** *Let $q(y\mid x)$ be any
model of the label given the input, with cross-entropy loss
$L=\mathbb{E}[-\log q(Y\mid X)]$ under $P_{X,Y}$. Then*

$$I(X;Y)\;\ge\;H(Y)-L,$$

<p align="right">(37.6.9)</p>

<a id="eq_mdl-info-certificate" name="eq_mdl-info-certificate"></a>

*and for $k$ balanced classes, $I(X;Y)\ge\log k-L$.*

**Proof.** By definition, $I(X;Y)=H(Y)-H(Y\mid X)$. For each $x$, the
cross-entropy of $q(\cdot\mid x)$ under $p(\cdot\mid x)$ exceeds the true
conditional entropy of $p(\cdot\mid x)$ by
$D_{\textrm{KL}}(p(\cdot\mid x)\,\|\,q(\cdot\mid x))\ge0$
([Section 37.1](#sec_mdl-information_theory)). Averaging over $x$ yields
$H(Y\mid X)\le L$, and subtracting from $H(Y)$ completes the proof.
$\blacksquare$

Because held-out test loss estimates $L$, the test loss of any classifier or
language model directly certifies a lower bound on the information its input
carries. For example, a $10$-class classifier on balanced labels with a test
loss of $0.3$ nats certifies that its input carries at least
$\ln10-0.3=2.0$ of the label's $2.30$ nats. The bound holds even if the model
is poorly calibrated or badly trained; a weaker model simply certifies a
smaller lower bound. This is the variational bound of
Barber & Agakov (2003) with a classifier acting as the decoder, and
[Variational Lower Bounds](#sec_mdl-mi-variational-bounds) develops it into a broader family of
mutual information estimators.

The certificate is tight if and only if $q(y\mid x)$ matches the true
conditional distribution $p(y\mid x)$. On the flipped bit, a model that
predicts $\hat Y=X$ with confidence $c$ has expected loss
$L=-0.9\log c-0.1\log(1-c)$, which we evaluate below across four confidence
levels.

<a id="mdl-mutual-information-fano-s-inequality-1" name="mdl-mutual-information-fano-s-inequality-1"></a>

```python
for c in (0.6, 0.8, 0.9, 0.99):
    L = -(0.9 * np.log(c) + 0.1 * np.log(1 - c))   # cross-entropy of q
    print(f'confidence {c:4.2f}: loss {L:.4f}, '
          f'certifies I(X;Y) >= {np.log(2) - L:.4f} nats')
```

Only the calibrated model ($c=0.9$) certifies the full $0.368$ nats. An
overconfident model ($c=0.99$) pays a steep penalty whenever it errs and
certifies only $0.22$ nats, while an underconfident one ($c=0.6$) certifies
$0.14$ nats. Yet all four models make identical hard predictions and err $10\%$
of the time, so Fano's inequality, which sees only the error rate, certifies the
full $0.368$ nats for every one of them. Cross-entropy loss sees the predicted
probabilities as well, and penalizes miscalibration. Both results upper-bound
the same conditional entropy $H(Y\mid X)$ (Fano via an error rate and the
certificate via a loss), turning each upper bound into a lower bound on $I(X;Y)$.
In fact, the two are even more closely connected than they appear: Exercise
[The loss certificate and Fano](#ex_mdl-mutual-information-certificate-and-fano) shows that Fano's bound
is itself the loss certificate of one specific model, and that a well-calibrated
classifier that knows when it is uncertain can certify strictly more.

### Communication and Compression <a id="communication-and-compression" name="communication-and-compression"></a>

Shannon posed two foundational engineering questions whose answers turn out to
be a maximum and a minimum of mutual information: how much information a noisy
channel can reliably carry, and how little information a lossy compressor must
keep. Readers focused on representation learning may skim channel capacity on a
first pass, whereas rate–distortion theory is essential because the final part
of this section builds directly on it.

#### Channel Capacity <a id="subsec_mdl-channel-capacity" name="subsec_mdl-channel-capacity"></a>

How much information can survive a communication line that flips each bit
independently with probability $\delta$? A memoryless *channel* is specified by
a conditional distribution $p(y\mid x)$ applied independently to each input
symbol, with each transmitted symbol counting as one use of the channel. Our
flipped bit is exactly such a channel, with input $X$ and output $Y$. Although
the channel noise is fixed, the sender is free to choose the input distribution
$p(x)$. The *capacity* of the channel is the maximum mutual information
achievable over all choices of input distribution, measured in nats per use:

$$
C=\max_{p(x)} I(X;Y).
$$

<p align="right">(37.6.10)</p>

<a id="eq_mdl-channel-capacity" name="eq_mdl-channel-capacity"></a>

A sender who transmits mostly zeros underuses the channel, since such an input
carries little entropy to begin with. Shannon's channel coding theorem gives
this quantity its operational meaning. Defining the *rate* of a code as the
number of nats of message it delivers per channel use, Shannon showed that by
encoding long blocks of symbols one can transmit reliably—with error
probability as small as desired—at any rate below $C$, whereas reliable
communication is impossible at any rate above $C$
(Shannon, 1948; Cover & Thomas, 1999). We state this theorem without proof.

For the bit-flipping channel, known as the *binary symmetric channel*,
computing the capacity takes a single line. Write $I(X;Y)=H(Y)-H(Y\mid X)$.
Every row of $p(y\mid x)$ is $(1-\delta,\delta)$ up to ordering, so
$H(Y\mid X)=H_b(\delta)$ regardless of the input distribution. Meanwhile,
$H(Y)\le\ln2$, with equality if and only if $Y$ is uniform. Because
$P(Y=1)=\delta+P(X=1)(1-2\delta)$, whenever $\delta\ne\tfrac12$ the output is
uniform if and only if the input is uniform. Hence

$$C=\ln 2-H_b(\delta)\quad\textrm{nats per use},$$

<p align="right">(37.6.11)</p>

<a id="eq_mdl-bsc-capacity" name="eq_mdl-bsc-capacity"></a>

achieved by the uniform input. At $\delta=0.1$, this recovers the $0.368$ nats
of our flipped bit (whose input was already uniform); for the two lines in
series ($\delta=0.26$), capacity drops to $0.120$ nats. At $\delta=\tfrac12$,
the output is independent of the input and capacity vanishes. At $\delta=1$,
capacity returns to the full $\ln2$ nats, since a receiver who knows every bit
is inverted can simply flip it back: noise destroys information only to the
extent that the receiver cannot predict it. The code below first sweeps the
input distribution for the $\delta=0.1$ channel, and then sweeps the flip
probability $\delta$ under a uniform input.

<a id="mdl-mutual-information-channel-capacity" name="mdl-mutual-information-channel-capacity"></a>

```python
inputs = (0.1, 0.3, 0.5, 0.7, 0.9)
I_in = [mutual_information(np.array([[1 - a], [a]]) * flip(0.1)) for a in inputs]
print('P(X=1):', '  '.join(f'{a:6.2f}' for a in inputs))
print('I(X;Y):', '  '.join(f'{v:6.4f}' for v in I_in))
deltas = (0.0, 0.1, 0.26, 0.5, 1.0)
C = [np.log(2) - entropy(np.array([d, 1 - d])) for d in deltas]
print('delta: ', '  '.join(f'{d:6.2f}' for d in deltas))
print('C:     ', '  '.join(f'{c:6.4f}' for c in C))
```

An input that sends a $1$ only $10\%$ of the time has only $H_b(0.1)=0.325$
nats to offer and gets $0.146$ of them through—two fifths of what the uniform
input achieves. The left panel of [Figure: Shannon's two operational curves, in nats](#fig_mdl-it-capacity-rd) plots the
capacity as a function of $\delta$. Neural networks contain channels of their
own: dropout erases a feature with probability $\alpha$ and passes it through
otherwise, and Exercise [Binary channels](#ex_mdl-information-theory-binary-channels)
shows that a binary feature can push at most $(1-\alpha)\ln2$ nats through it.

![Shannon's two operational curves, in nats. Left: the capacity $C=\ln2-H_b(\delta)$ of the binary symmetric channel, with the flipped bit ($\delta=0.1$) and the two flips in series ($\delta=0.26$) marked; a channel that flips with probability $1/2$ carries nothing, while one that always flips carries the full $\ln2$. Right: the Gaussian rate–distortion function for a source of variance $\sigma_X^2=1$; the rate diverges as $D\to0$ and reaches zero once $D$ meets the source variance.](img/mdl-it-capacity-rd.svg)

<a id="fig_mdl-it-capacity-rd" name="fig_mdl-it-capacity-rd"></a>

#### Rate–Distortion <a id="subsec_mdl-rate-distortion" name="subsec_mdl-rate-distortion"></a>

Lossless compression requires $H(X)$ nats per symbol
([Section 37.2](#sec_mdl-coding-compression)), which means an exact lossless code for
a continuous source would require infinitely many nats. In practice, an
approximate reconstruction is usually all we need: an image codec may perturb
pixels slightly, and a learned representation may deliberately discard
irrelevant detail. Suppose we choose a nonnegative *distortion* measure
$d(x,\hat x)\ge0$ scoring how well $\hat x$ reconstructs $x$, and allow an
average distortion of at most $D$. How few nats per sample are required? The
*rate–distortion function* answers this as the minimum mutual information an
encoder $p(\hat x\mid x)$ must retain to stay within the distortion budget:

$$
R(D)=\inf_{p(\hat x\mid x):\;\mathbb{E}[d(X,\hat X)]\le D} I(X;\hat X).
$$

<p align="right">(37.6.12)</p>

<a id="eq_mdl-rate-distortion" name="eq_mdl-rate-distortion"></a>

A tighter distortion budget demands more information. Shannon's rate–distortion
theorem mirrors the channel coding theorem, with the rate now measuring the
nats a code spends per source sample: block codes operating at any rate above
$R(D)$ can achieve average distortion $D$, whereas no code below $R(D)$ can
(Shannon, 1959).

In practice, it is usually easier to replace the hard distortion constraint
with a penalty, minimizing $I(X;\hat X)+\lambda\,\mathbb{E}[d(X,\hat X)]$ over
all encoders for a multiplier $\lambda>0$. Every encoder corresponds to a point
in the distortion–rate plane lying on or above the curve $R(D)$, and the
penalized objective is constant along straight lines of slope $-\lambda$.
Because $R(D)$ is convex, the minimum occurs where a line of slope $-\lambda$
touches the curve from below: larger $\lambda$ selects lower distortion at a
higher rate. The information bottleneck of
[The Information Bottleneck](#sec_mdl-information-bottleneck) is formulated in exactly this
Lagrangian form.

**Proposition (Gaussian rate–distortion).** *For a source
$X\sim\mathcal N(0,\sigma_X^2)$ under squared error
$d(x,\hat x)=(x-\hat x)^2$,*

$$
R(D)=\frac12\log\frac{\sigma_X^2}{D}
\quad (0<D<\sigma_X^2),
\qquad R(D)=0\quad(D\ge\sigma_X^2).
$$

<p align="right">(37.6.13)</p>

<a id="eq_mdl-gaussian-rd" name="eq_mdl-gaussian-rd"></a>

Inverting this formula for distortion gives $D=\sigma_X^2 e^{-2R}$: every
additional bit of rate ($\ln2$ nats) cuts the squared error by a factor of
four.

**Proof.** The lower bound is the main step, and it rests on a single fact from
[Maximum Entropy and the Gaussian](#subsec_mdl-gaussian-max-entropy): among all densities with variance
$s^2$, the Gaussian maximizes differential entropy at $\tfrac12\log(2\pi e s^2)$,
which increases with $s^2$. Take any encoder satisfying
$\mathbb{E}[(X-\hat X)^2]\le D$. Then

$$
\begin{aligned}
I(X;\hat X)&=h(X)-h(X\mid\hat X)=h(X)-h(X-\hat X\mid\hat X)\\
&\ge h(X)-h(X-\hat X)\\
&\ge \tfrac12\log(2\pi e\sigma_X^2)-\tfrac12\log(2\pi eD)=\tfrac12\log\frac{\sigma_X^2}{D}.
\end{aligned}
$$

The second equality holds because subtracting the known value $\hat X$ merely
shifts the conditional density without changing its entropy. The first
inequality uses the fact that conditioning cannot increase entropy, and the
second applies the Gaussian maximum-entropy bound, since the reconstruction
error $X-\hat X$ has variance at most $\mathbb{E}[(X-\hat X)^2]\le D$. When
$D\ge\sigma_X^2$, a constant encoder that transmits nothing and always outputs
the mean $0$ already meets the budget, so $R(D)=0$.

It remains to construct an encoder that achieves this bound for $D<\sigma_X^2$.
Set $\sigma_X^2=1$ and add independent Gaussian noise: $Z=X+\sigma\epsilon$
with $\epsilon\sim\mathcal N(0,1)$ and $\sigma>0$. Then
$\textrm{Cov}(X,Z)=1$ and $\textrm{Var}(Z)=1+\sigma^2$, giving squared
correlation $\rho_{XZ}^2=1/(1+\sigma^2)$. Applying [Eq. 37.6.5](#eq_mdl-gaussian_mi)
gives the mutual information retained by this encoder:

$$I(X;X+\sigma\epsilon)=\tfrac12\log\left(1+\sigma^{-2}\right).$$

<p align="right">(37.6.14)</p>

<a id="eq_mdl-gaussian-channel" name="eq_mdl-gaussian-channel"></a>

Now reconstruct $X$ using the conditional mean
$\hat X=\mathbb{E}[X\mid Z]=Z/(1+\sigma^2)$, the optimal linear regression of
$X$ on $Z$ with slope $\textrm{Cov}(X,Z)/\textrm{Var}(Z)$. Its mean squared
error is the conditional variance $D=1-1/(1+\sigma^2)=\sigma^2/(1+\sigma^2)$,
which sweeps across the entire interval $(0,1)$ as $\sigma$ varies. Because
$\hat X$ is an invertible rescaling of $Z$, we have
$I(X;\hat X)=\tfrac12\log(1+\sigma^{-2})=\tfrac12\log(1/D)$. For a general
variance $\sigma_X^2$, simply rescale $X$ and $\hat X$. $\blacksquare$

The encoder used in this proof—a signal corrupted by independent Gaussian
noise—is known as a *Gaussian channel* with signal-to-noise ratio
$\sigma^{-2}$, and [Eq. 37.6.14](#eq_mdl-gaussian-channel) is its capacity (Exercise
[The Gaussian channel](#ex_mdl-mutual-information-gaussian-channel)). The forward noising
process of a diffusion model ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) is precisely such a
channel: regardless of the data distribution, a coordinate noised to
signal-to-noise ratio $s$ carries at most $\tfrac12\log(1+s)$ nats about its
clean value. The code below simulates this encoder on one million samples at
$\sigma^2=1/9$, $1$, and $3$ (corresponding to $D=0.1$, $0.5$, and $0.75$) and
verifies its squared error.

<a id="mdl-mutual-information-rate-distortion" name="mdl-mutual-information-rate-distortion"></a>

```python
rng = np.random.default_rng()
x = rng.standard_normal(1_000_000)
for s2 in (1 / 9, 1.0, 3.0):                              # sigma^2
    z = x + np.sqrt(s2) * rng.standard_normal(x.size)     # encoder
    x_hat = z / (1 + s2)                                  # E[X | Z]
    D = s2 / (1 + s2)
    mse = np.mean((x - x_hat)**2)
    print(f'sigma^2 = {s2:5.3f}: D = {D:.3f}, MSE {mse:.3f}, '
          f'I(X;Z) = R(D) = {0.5 * np.log(1 + 1 / s2):.3f} nats')
```

The empirical squared errors match $D$ to within a few thousandths: a
distortion of $D=0.1$ costs $1.15$ nats per sample, $D=0.5$ costs $0.35$ nats
(half a bit), and $D=0.75$ costs $0.14$ nats.

Keep in mind that this noisy encoder achieves $R(D)$ as a mutual information,
not yet as an actual file size. A practical code must map samples to discrete
bit strings, and it approaches the rate–distortion curve only by coding long
blocks of samples jointly. Any scalar code that quantizes one sample at a time
stays strictly above the curve. The simplest example keeps only the sign of
$X$: it spends $\ln2=0.693$ nats and reconstructs $\pm\sqrt{2/\pi}$ (the mean
of $|X|$), incurring squared error $1-2/\pi=0.363$, whereas the
rate–distortion curve asks only $0.506$ nats for that distortion.

The right panel of [Figure: Shannon's two operational curves, in nats](#fig_mdl-it-capacity-rd) shows the full curve. As
$D\to0$, the required rate climbs without bound—reflecting the infinite
information in an exact copy of a continuous variable—and drops to $0$ once
$D$ reaches $\sigma_X^2$. That steep climb near $D=0$ explains why modern image
generators compress images before modeling them: the finest, nearly
imperceptible pixel details consume the vast majority of the bits, so
[Section 17.7](23_chapter_diffusion-models.md#sec_diffusion-latent) delegates them to an autoencoder.

### The Information Bottleneck <a id="sec_mdl-information-bottleneck" name="sec_mdl-information-bottleneck"></a>

A good representation should keep what predicts the label and discard the rest.
At first glance, discarding anything might seem counterproductive, since the
data-processing inequality tells us that throwing away information can never
improve the Bayes-optimal predictor. In practice, however, irrelevant details
carry a real cost. A photograph of a dog also encodes the lighting, the lawn,
and where in the frame the dog happens to stand. Storing all of those nuances
costs extra nats, and a classifier trained on finitely many images can easily
mistake them for genuine cues to the label. The information bottleneck
formalizes this trade-off using two mutual informations: it is a
rate–distortion problem in which the label itself defines the distortion.

#### The Bottleneck Objective <a id="the-bottleneck-objective" name="the-bottleneck-objective"></a>

Let $Z$ be a representation of an input $X$ generated by a stochastic encoder
$p(z\mid x)$, and let $Y$ be the target label. When $Z$ is continuous, the
encoder must be stochastic, because a deterministic map would typically yield
$I(X;Z)=\infty$ ([The Gaussian Pair](#subsec_mdl-mi-gaussian)). The *information
bottleneck* (Tishby et al., 1999) seeks a representation $Z$ that
retains as little of $X$ as possible while preserving as much about $Y$ as
possible:

$$\min_{p(z \mid x)}\; I(X; Z) - \beta\, I(Y; Z).$$

<p align="right">(37.6.15)</p>

<a id="eq_mdl-ib_lagrangian" name="eq_mdl-ib_lagrangian"></a>

Here $I(X;Z)$ is the rate—how much information the representation keeps about
the input—while $I(Y;Z)$, weighted by $\beta>0$, is the information it keeps
about the label. Because the encoder sees only $X$, the variables form a Markov
chain $Y\to X\to Z$, and the data-processing inequality constrains
$I(Y; Z) \leq \min\{I(X; Y),\, I(X; Z)\}$. A representation can never know more
about the label than the input does, nor can it predict well without keeping
input information.

The multiplier $\beta$ governs the trade-off, and its two extremes are easy to
understand. Whenever $\beta\le1$, keeping nothing is optimal: by the inequality
above, $I(X;Z)-\beta I(Y;Z)\ge(1-\beta)\,I(X;Z)\ge0$, and a constant encoder
that ignores $X$ completely achieves $I(X;Z)=I(Y;Z)=0$. When the constant
encoder is optimal, we say the bottleneck *collapses*. Conversely, as $\beta$
grows large, the label term dominates and the encoder preserves whatever helps
predict $Y$. In that limit, $I(Y;Z)$ approaches its ceiling $I(X;Y)$, and the
representation approaches a *minimal sufficient statistic*: the coarsest
summary of $X$ that still predicts $Y$ as well as $X$ itself. Of course, when
the encoder is restricted to a parametric family—as every neural network
is—it may stop short of that ceiling.

**Proposition (the bottleneck as a rate–distortion problem).** *If
$Y\to X\to Z$ is a Markov chain, then*

$$
I(Y;Z)=I(X;Y)-\mathbb{E}_{(x,z)\sim P_{X,Z}}\Big[D_{\textrm{KL}}\big(p(y\mid x)\,\|\,p(y\mid z)\big)\Big].
$$

<p align="right">(37.6.16)</p>

<a id="eq_mdl-ib-as-rd" name="eq_mdl-ib-as-rd"></a>

**Proof.** Expand $I(Y;X,Z)$ via the chain rule in both orders:
$I(Y;Z)+I(Y;X\mid Z)=I(Y;X)+I(Y;Z\mid X)$. The Markov property gives
$I(Y;Z\mid X)=0$. Writing the remaining conditional mutual information in KL
form yields
$I(Y;X\mid Z)=\mathbb{E}_{(x,z)}\big[D_{\textrm{KL}}(p(y\mid x,z)\,\|\,p(y\mid z))\big]$,
and the Markov property simplifies $p(y\mid x,z)$ to $p(y\mid x)$.
$\blacksquare$

Substituting [Eq. 37.6.16](#eq_mdl-ib-as-rd) into the objective turns
[Eq. 37.6.15](#eq_mdl-ib_lagrangian) into
$I(X;Z)+\beta\,\mathbb{E}[d(X,Z)]-\beta I(X;Y)$, with distortion
$d(x,z)=D_{\textrm{KL}}(p(y\mid x)\,\|\,p(y\mid z))$. Since the final term
$\beta I(X;Y)$ does not depend on the encoder, the information bottleneck is
precisely the Lagrangian form of a rate–distortion problem. Instead of asking a
designer to hand-craft a distortion metric, the label supplies it
automatically: a code $z$ is a faithful representation of $x$ whenever it
predicts $Y$ just as accurately as $x$ does. Unlike ordinary rate–distortion,
however, this distortion depends on the encoder itself through $p(y\mid z)$,
making optimization considerably harder.

#### The Gaussian Information Bottleneck <a id="subsec_mdl-gaussian-bottleneck" name="subsec_mdl-gaussian-bottleneck"></a>

In one special setting, every quantity in the information bottleneck can be
solved in closed form (Chechik et al., 2005). Take $(X, Y)$
to be our Gaussian pair at $\rho = 0.9$, for which $I(X; Y) = 0.830$ nats, and
use the additive-noise encoder from [Rate–Distortion](#subsec_mdl-rate-distortion):

$$
Z = X + \sigma\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),
$$

parameterized solely by the noise scale $\sigma$. The rate $I(X;Z)$ is already
given by [Eq. 37.6.14](#eq_mdl-gaussian-channel). For the label,
$\textrm{Cov}(Y,Z)=\textrm{Cov}(Y,X)=\rho$ and $\textrm{Var}(Z)=1+\sigma^2$,
so $\rho_{YZ}^2=\rho^2/(1+\sigma^2)$. Applying [Eq. 37.6.5](#eq_mdl-gaussian_mi)
gives both mutual informations:

$$
I(X; Z) = \tfrac{1}{2}\log\left(1 + \sigma^{-2}\right), \qquad
I(Y; Z) = -\tfrac{1}{2}\log\left(1 - \frac{\rho^2}{1 + \sigma^2}\right).
$$

<p align="right">(37.6.17)</p>

<a id="eq_mdl-gaussian-ib-info" name="eq_mdl-gaussian-ib-info"></a>

As $\sigma$ decreases from $\infty$ to $0$, the representation moves smoothly
from knowing nothing about $X$ to knowing $X$ exactly, and its label
information rises from $0$ to the data-processing ceiling of $0.830$ nats.

To visualize this trade-off directly, write $u=I(X;Z)$ for the rate (reserving
$R$ for the rate–distortion function $R(D)$). Inverting
[Eq. 37.6.17](#eq_mdl-gaussian-ib-info) gives $\sigma^{-2}=e^{2u}-1$, hence
$1/(1+\sigma^2)=1-e^{-2u}$, expressing label information directly as a function
of rate:

$$
I(Y;Z)=-\tfrac12\log\big(1-\rho^2(1-e^{-2u})\big),\qquad
\frac{d\,I(Y;Z)}{du}=\frac{\rho^2}{\rho^2+(1-\rho^2)\,e^{2u}}.
$$

The derivative decreases monotonically from $\rho^2$ at $u=0$ toward $0$, so
the curve is strictly concave. Leaving the origin with slope $\rho^2=0.81$, the
first nat of input information buys at most $0.81$ nats of label information,
and each subsequent nat yields diminishing returns as $I(Y;Z)$ approaches
$I(X;Y)$. Chechik et al. (2005) proved that for a Gaussian
pair no encoder, linear or nonlinear, can surpass this curve, making it the exact
optimal frontier; we use that result without proof. For any chosen $\beta$, the
minimizer of the Lagrangian selects a single *operating point* along this
frontier.

**Proposition (operating point and collapse).** *In the Gaussian bottleneck
with $\rho^2<1$, the Lagrangian $u-\beta\,I(Y;Z)$ is convex in $u$, with
derivative $1-\beta\rho^2$ at $u=0$. For $\beta\le1/\rho^2$ its minimum is
$u=0$, the constant encoder. For $\beta>1/\rho^2$ the minimizer and its label
information are*

$$
u^*=\frac12\log\frac{\rho^2(\beta-1)}{1-\rho^2},\qquad I(Y;Z)^*=\frac12\log\frac{\beta-1}{\beta(1-\rho^2)}.
$$

<p align="right">(37.6.18)</p>

<a id="eq_mdl-ib-threshold" name="eq_mdl-ib-threshold"></a>

**Proof.** Because $I(Y;Z)$ is concave in $u$, the Lagrangian $u-\beta I(Y;Z)$
is convex, with derivative $1-\beta\rho^2/(\rho^2+(1-\rho^2)e^{2u})$. At $u=0$,
this derivative equals $1-\beta\rho^2$. Whenever $\beta\rho^2\le1$, the
derivative is nonnegative at $u=0$ and strictly increasing, so the minimum over
$u\ge0$ occurs at $u=0$. Otherwise, setting the derivative to zero gives
$\rho^2+(1-\rho^2)e^{2u}=\beta\rho^2$, or
$e^{2u}=\rho^2(\beta-1)/(1-\rho^2)$. Substituting
$\rho^2e^{-2u}=(1-\rho^2)/(\beta-1)$ into
$I(Y;Z)=-\tfrac12\log(1-\rho^2+\rho^2e^{-2u})$ yields the second expression.
$\blacksquare$

Earlier, the general data-processing argument guaranteed collapse for
$\beta\le1$. For the Gaussian pair at $\rho=0.9$, collapse actually extends all
the way to $\beta\le1/\rho^2=1.235$. Below that threshold, every nat of rate
adds $1$ to the objective while reducing it by at most $\beta\rho^2\le1$,
because the frontier's slope never exceeds its initial value $\rho^2$. Above
the threshold, increasing $\beta$ slides the operating point up the frontier
toward the ceiling: $\beta=2$ gives $u^*=\tfrac12\ln(0.81/0.19)=0.725$ nats of
rate and $0.484$ nats of label information, while $\beta=16$ reaches $2.079$
and $0.798$ nats. [Figure: The information plane of the Gaussian bottleneck with $\rho = 0.9$](#fig_mdl-ib-tradeoff) plots this frontier and its
operating points in the *information plane*, with rate $I(X;Z)$ on the
horizontal axis and label information $I(Y;Z)$ on the vertical axis.

![The information plane of the Gaussian bottleneck with $\rho = 0.9$. The concave frontier traces the largest attainable $I(Y;Z)$ at each rate $I(X;Z)$; the shaded region above it is infeasible, and the dashed ceiling is the data-processing limit $I(X;Y) = -\tfrac{1}{2}\log(1-\rho^2) \approx 0.830$ nats. The frontier leaves the origin with slope $\rho^2$, and the multiplier selects the point where the slope equals $1/\beta$; for $\beta\le1/\rho^2\approx1.23$ that point collapses to the origin.](img/mdl-it-ib-tradeoff.svg)

<a id="fig_mdl-ib-tradeoff" name="fig_mdl-ib-tradeoff"></a>

A phase transition this sharp is worth checking numerically: the proposition
predicts that the optimal encoder keeps nothing at $\beta=1.2$ yet retains
information at $\beta=1.25$. Below, we minimize the Lagrangian directly over a
grid of $4{,}001$ noise scales without invoking the closed-form solution.

<a id="mutual-information-ib-plane" name="mutual-information-ib-plane"></a>

```python
rho = 0.9
sigma = np.logspace(-2, 2, 4001)                  # encoder Z = X + sigma eps
I_xz = 0.5 * np.log(1 + sigma**-2)
I_yz = -0.5 * np.log(1 - rho**2 / (1 + sigma**2))
for beta in (1.2, 1.25, 1.5, 2, 4, 16):
    i = np.argmin(I_xz - beta * I_yz)             # Lagrangian on the grid
    u = (0.5 * np.log(rho**2 * (beta - 1) / (1 - rho**2))
         if beta * rho**2 > 1 else 0.0)           # closed-form optimum
    print(f'beta = {beta:5.2f}: I(X;Z) grid {I_xz[i]:.3f}, closed form {u:.3f};'
          f' I(Y;Z) = {I_yz[i]:.3f}')
```

The grid search and the closed-form solution agree to a thousandth of a nat,
confirming the collapse threshold right where the proposition predicts: at
$\beta=1.2$ the constant encoder is optimal, whereas by $\beta=1.25$ the
encoder already retains $0.032$ nats. Notice that this exact same encoder with
noise scale $\sigma$ also achieves the rate–distortion curve $R(D)$ for squared
error at $D=\sigma^2/(1+\sigma^2)$. Rate–distortion judges the encoder by how
well it reconstructs $X$, whereas the information bottleneck judges it by how
well it predicts $Y$.

#### The Variational Information Bottleneck <a id="subsec_mdl-variational-bottleneck" name="subsec_mdl-variational-bottleneck"></a>

For a Gaussian pair we could compute both mutual informations in the bottleneck
objective analytically. On real data we can compute neither, because the true
joint distribution is unknown: all we observe are samples $(x,y)$ paired with
an encoder $p(z\mid x)$ that we choose. The *variational information
bottleneck* (Alemi et al., 2017) makes the objective trainable
by replacing each mutual information with a tractable bound that can be
estimated from samples.

For the label term, we already have the needed bound. Introduce a decoder
$q(y\mid z)$ (a classifier predicting the label from the representation) with
cross-entropy loss $L_Z=\mathbb{E}[-\log q(Y\mid Z)]$. Applying the loss
certificate [Eq. 37.6.9](#eq_mdl-info-certificate) to the pair $(Z,Y)$ immediately
gives $I(Y;Z)\ge H(Y)-L_Z$.

Because we want to *minimize* the rate $I(X;Z)$, we need an upper bound on it
instead. Write the rate in the conditional form
[Eq. 37.6.4](#eq_mdl-mi-conditional-form),
$I(X;Z)=\mathbb{E}_x\big[D_{\textrm{KL}}(p(z\mid x)\,\|\,p(z))\big]$. While
the encoder $p(z\mid x)$ is known, the aggregated marginal $p(z)$ is not, since
it averages $p(z\mid x)$ over the unknown data distribution. Replace $p(z)$ by
any fixed prior density $r(z)$ of our choice, such as a standard normal. Using
the identity
$\log\frac{p(z\mid x)}{r(z)}=\log\frac{p(z\mid x)}{p(z)}+\log\frac{p(z)}{r(z)}$
and taking expectations over $x$ and $z$ gives

$$\mathbb{E}_x\Big[D_{\textrm{KL}}\big(p(z\mid x)\,\|\,r(z)\big)\Big]=I(X;Z)+D_{\textrm{KL}}\big(p(z)\,\|\,r(z)\big)\;\ge\;I(X;Z).$$

<p align="right">(37.6.19)</p>

<a id="eq_mdl-vib-rate-bound" name="eq_mdl-vib-rate-bound"></a>

Any mismatch between our chosen prior $r$ and the true marginal $p(z)$ can only
inflate the rate bound; Exercise [The rate bound of a variational autoencoder](#ex_mdl-mutual-information-vae-rate)
calculates this gap explicitly for a Gaussian encoder. Combining both bounds
shows that the KL term on the left-hand side of [Eq. 37.6.19](#eq_mdl-vib-rate-bound)
plus $\beta L_Z$ upper-bounds the bottleneck objective
[Eq. 37.6.15](#eq_mdl-ib_lagrangian) up to the constant $\beta H(Y)$. Because both
terms are simple expectations over training examples, a neural network can
minimize this bound directly with stochastic gradient descent.

Anyone who has trained a variational autoencoder will recognize the left-hand
side of [Eq. 37.6.19](#eq_mdl-vib-rate-bound) immediately. A variational autoencoder
([Section 17.7](23_chapter_diffusion-models.md#sec_diffusion-latent)) is precisely this same construction with the
input serving as its own label: an encoder $p(z\mid x)$, a fixed prior $r(z)$,
and a decoder that reconstructs $x$ from $z$ instead of predicting a separate
class label. Its training loss is the reconstruction error plus a weighted KL
penalty. Viewed through our lens, that KL penalty is an upper bound on the
rate, capping how many nats the latent code can store about the input, while the
reconstruction error plays the role of distortion. Only the placement of the
trade-off weight differs: [Eq. 37.6.15](#eq_mdl-ib_lagrangian) multiplies the
preserved information by $\beta$, whereas a variational autoencoder places its
weight on the KL rate term, so a large KL weight there corresponds to a small
$\beta$ here.

The decoder's cross-entropy loss and the KL divergence to a prior are the only
quantities in this section that can be evaluated from samples alone—giving a
lower bound on one mutual information and an upper bound on another. Every
other number we computed relied on knowing the joint distribution, which we
never have for real images or text. In [Section 37.7](#sec_mdl-mi-estimation), we ask
how much about mutual information can be estimated from samples alone.

### Summary <a id="summary-6" name="summary-6"></a>

Mutual information is the KL divergence between a joint distribution and the
product of its marginals,
$I(X;Y)=D_{\textrm{KL}}(P_{X,Y}\,\|\,P_X\otimes P_Y)$; it vanishes if and only
if $X$ and $Y$ are independent and is invariant under invertible
reparameterizations of either variable. Unlike linear correlation, it detects
nonlinear dependence—assigning $1.14$ nats to $X$ and $Y=X^2+0.3\epsilon$ even
though their correlation is zero. By the data-processing inequality, sequential
processing cannot create information, though neural network layers can
rearrange existing information to make it easier for a classifier to read.
Fano's inequality turns any target error rate into a minimum requirement on
mutual information, and the cross-entropy loss $L$ of any probabilistic model
certifies $I(X;Y)\ge H(Y)-L$. Shannon's channel capacity and rate–distortion
function arise as the maximum of mutual information over inputs and its minimum
over lossy encoders. Finally, the information bottleneck
$\min I(X;Z)-\beta I(Y;Z)$ casts representation learning as a rate–distortion
problem whose distortion is supplied by the label: for a Gaussian pair it
collapses until $\beta$ exceeds $1/\rho^2$, and in its variational form its
rate penalty becomes the familiar KL regularizer of a variational autoencoder.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-mutual-information-rare-pairs" name="ex_mdl-mutual-information-rare-pairs"></a>[code] **Rare pairs and PMI.** Pointwise mutual information
   [Eq. 37.6.6](#eq_mdl-pmi_def) corrects co-occurrence counts for the frequencies
   of the two words ([Pointwise Mutual Information](#subsec_mdl-pmi)).
    1. Show that
       $\textrm{pmi}(x, y) \leq \min\{-\log p_X(x), -\log p_Y(y)\}$. When is
       each of the two bounds attained?
    1. Extend `counts` by a fourth first word *sri* and a fourth second word
       *lanka* that occur only in the bigram "sri lanka", with count $2$.
       Recompute the pmi of "new york", "machine learning", "the day", and
       "sri lanka", and repeat with count $1$. Zero counts give
       $\textrm{pmi} = -\infty$ and make `(p * pmi).sum()` return `nan`, so
       restrict sums to the nonzero cells, as `mutual_information` does.
    1. Compare the contributions $p_{X,Y}(x, y)\,\textrm{pmi}(x, y)$ of "new
       york" and "sri lanka" to $I(X;Y)$. Then add $1$ to every count and
       recompute both pmi values. Which of these scores would you use to rank
       collocations, and why?

1. <a id="ex_mdl-mutual-information-usable-information" name="ex_mdl-mutual-information-usable-information"></a>**Information versus usable information.** A label $Y$ is a fair bit.
   Given $Y = 0$ the input $X \in \mathbb{R}^2$ is uniform on the circle of
   radius $1$, and given $Y = 1$ it is uniform on the circle of radius $2$.
   A representation computes $Z = \|X\|^2$.
    1. Show that $I(Y;Z) = I(Y;X) = \ln 2$, although $x \mapsto \|x\|^2$ is
       not invertible. Which condition for equality in the data-processing
       inequality of [The Data-Processing Inequality](#subsec_mdl-dpi) holds?
    1. Show that no linear classifier
       $\hat y = \mathbf{1}(\mathbf{w}^\top \mathbf{x} + b > 0)$ classifies
       every input correctly, whereas a threshold on $Z$ does.
    1. The layers of a network form a Markov chain
       $X \to Z_1 \to Z_2 \to \cdots$. Show that the error of the best
       classifier of any kind that reads $Z_\ell$ cannot fall as $\ell$
       grows. The accuracy of a linear classifier fit to $Z_\ell$ often
       rises with $\ell$ all the same. Why is there no contradiction?
    1. Xu et al. (2020) measure the information that a family
       $\mathcal{V}$ of predictors $q(y \mid x)$ can extract. Let
       $H_{\mathcal{V}}(Y \mid X) = \inf_{q \in \mathcal{V}} \mathbb{E}[-\log q(Y \mid X)]$,
       and let $H_{\mathcal{V}}(Y)$ be the same infimum over the predictors
       in $\mathcal{V}$ that ignore their input. The *usable information* is

       $$I_{\mathcal{V}}(X \to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y \mid X).$$

       Let $\mathcal{V}$ be logistic regression on the given input. Show that
       $I_{\mathcal{V}}(X \to Y) = 0$ and $I_{\mathcal{V}}(Z \to Y) = \ln 2$.
       For $X$, use that the expected logistic loss is convex in
       $(\mathbf{w}, b)$ and unchanged when $\mathbf{w}$ is rotated. Which
       inequality of [The Data-Processing Inequality](#subsec_mdl-dpi) does $I_{\mathcal{V}}$ violate?

1. <a id="ex_mdl-mutual-information-synergy-conditioning-can-create" name="ex_mdl-mutual-information-synergy-conditioning-can-create"></a>**Synergy and the Venn diagram.** Let $X$ and $Y$ be independent fair
   bits and $Z = X \oplus Y$ their exclusive or, for which the section
   computed $I(X;Y) = 0$ and $I(X;Y \mid Z) = \ln 2$.
    1. Which of the Markov chains $X \to Z \to Y$, $X \to Y \to Z$, and
       $Y \to X \to Z$ hold? What does the data-processing inequality
       therefore say about this triple?
    1. In a three-variable version of [Figure: Mutual information $I(X;Y)$ as the overlap of the entropies $H(X)$…](#fig_mdl-mi-overlap), the
       area common to all three disks would be the *interaction information*
       $I(X;Y;Z) = I(X;Y) - I(X;Y \mid Z)$. Prove that
       $I(X;Y;Z) = H(X) + H(Y) + H(Z) - H(X,Y) - H(X,Z) - H(Y,Z) + H(X,Y,Z)$,
       and conclude that $I(X;Y;Z)$ is symmetric in its three arguments.
    1. Evaluate $I(X;Y;Z)$ for the triple of (a) and for three copies
       $X = Y = Z$ of one fair bit. What do the two values imply for a
       three-disk diagram of entropies?

   *Adapted from Thomas M. Cover and Joy A. Thomas,
   [Elements of Information Theory, 2nd ed.](https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959),
   Exercise 2.25, and David J. C. MacKay,
   [Information Theory, Inference, and Learning Algorithms](https://www.inference.org.uk/itprnn/book.pdf),
   Exercise 8.8.*

1. <a id="ex_mdl-mutual-information-dpi-from-f-divergence" name="ex_mdl-mutual-information-dpi-from-f-divergence"></a>[code] **Data processing from $f$-divergences.** For any channel
   $\kappa$ that maps an input to a random output, and any two
   distributions $P$ and $Q$ of the input, the output distributions satisfy
   $D_f(P\kappa\,\|\,Q\kappa)\le D_f(P\,\|\,Q)$ for every $f$-divergence
   ([Data Processing](#subsec_mdl-f-div-data-processing)). The KL divergence and
   $\chi^2(P\|Q)=\sum_x p(x)^2/q(x)-1$ are two of them.
    1. Let $X\to Y\to Z$ be a Markov chain. Take $P=P_{X,Y}$,
       $Q=P_X\otimes P_Y$, and the channel $\kappa$ that maps $(x,y)$ to
       $(x,z)$ with $z\sim p(z\mid y)$. Show that $P\kappa=P_{X,Z}$ and
       $Q\kappa=P_X\otimes P_Z$, and conclude that $I(X;Z)\le I(X;Y)$.
    1. Which part of the section's data-processing proposition does this
       route not deliver?
    1. For the two flips in series, with probabilities $0.1$ and $0.2$,
       compute the KL divergence and the $\chi^2$ divergence of each joint
       table from the product of its marginals, before and after the second
       flip.
    1. Show that for a fair input through the flip channel with probability
       $\delta$, $\chi^2(P_{X,Y}\,\|\,P_X\otimes P_Y)=(1-2\delta)^2$, and
       check your numbers from (c). Conclude that a further flip with
       probability $\delta'$ multiplies this divergence by
       $(1-2\delta')^2$, here by $0.36$. Is the ratio $I(X;Z)/I(X;Y)$ from
       (c) the same factor?

1. <a id="ex_mdl-mutual-information-fano-converse" name="ex_mdl-mutual-information-fano-converse"></a>**Fano and a converse.** ● Fano's inequality [Eq. 37.6.8](#eq_mdl-fano) bounds
   from below the error of any estimate $\hat Y = g(X)$ of a label $Y$ with
   $k$ values.
    1. Let $\hat Y(x) = \arg\max_y p(y \mid x)$ be the most probable label.
       Show that its error satisfies $P_e \leq 1 - e^{-H(Y \mid X)}$. Bound
       $\max_y p(y \mid x)$ from below by
       $\sum_y p(y \mid x)^2=\mathbb{E}[p(Y\mid X)\mid X=x]$, then apply
       Jensen's inequality once, to
       $\mathbb{E}[p(Y\mid X)]=\mathbb{E}\big[e^{\log p(Y\mid X)}\big]$.
    1. An observation $X$ carries $I(X;Y) = 9$ nats about a balanced
       $10{,}000$-class label $Y$. Use [Eq. 37.6.8](#eq_mdl-fano) and (a) to
       bracket the error of the best classifier. The inequality
       [Eq. 37.6.8](#eq_mdl-fano) has no closed-form solution for $P_e$, so solve
       it numerically. What does the width of this interval say about
       predicting a downstream error rate from a mutual information?

1. <a id="ex_mdl-mutual-information-certificate-and-fano" name="ex_mdl-mutual-information-certificate-and-fano"></a>**The loss certificate and Fano.** A classifier of $k=10$ balanced
   classes has test error $P_e=0.08$ and test loss $L=0.30$ nats.
    1. How many nats of $I(X;Y)$ does Fano's inequality [Eq. 37.6.8](#eq_mdl-fano)
       certify, and how many does the loss certificate
       [Eq. 37.6.9](#eq_mdl-info-certificate)?
    1. For any estimate $\hat Y=g(X)$ with error probability $P_e$, let the
       model $q(y\mid x)$ put probability $1-P_e$ on $y=g(x)$ and spread
       $P_e$ evenly over the other $k-1$ labels. Show that its cross-entropy
       loss is $H_b(P_e)+P_e\log(k-1)$, and conclude that Fano's inequality
       is the loss certificate of this model. Which of the four models
       evaluated in [The Loss Certificate](#subsec_mdl-loss-certificate) is it?
    1. The classifier of (a) reports a smaller loss than the model that (b)
       builds from its decisions. What must its confidences do for that to
       happen? Give a pair $(X,Y)$ with a binary label and a model with
       error rate $P_e$ that certifies more than Fano's inequality does.

1. <a id="ex_mdl-information-theory-binary-channels" name="ex_mdl-information-theory-binary-channels"></a>**Binary channels.** ● Work in nats with the binary entropy $H_b$.
    1. A *Z-channel* passes a $0$ unchanged and turns a $1$ into a $0$ with
       probability $\tfrac12$. Compute $I(X;Y)=H(Y)-H(Y\mid X)$ as a function
       of $a=P(X=1)$, and show that it is largest at $a=\tfrac25$, where it
       equals $\ln\tfrac54$ nats. Why does the best input send the unreliable
       symbol less than half the time, and why not never?
    1. A feature takes the values $\pm 1$ and passes through dropout with
       rate $\alpha$, which replaces it by $0$ with probability $\alpha$
       and rescales it otherwise. Show that this *binary erasure channel*
       has capacity $(1 - \alpha)\ln2$ nats.
    1. Find the flip probability $\delta$ at which the binary symmetric
       channel has the same capacity as dropout with $\alpha = 0.5$. Why
       does a flipped bit cost more capacity than an erased one?

1. <a id="ex_mdl-mutual-information-gaussian-channel" name="ex_mdl-mutual-information-gaussian-channel"></a>**The Gaussian channel.** Let $Y=X+N$ with noise
   $N\sim\mathcal N(0,\sigma_N^2)$ independent of $X$, and let the input
   obey the power constraint $\mathbb{E}[X^2]\le P$.
    1. Show that $I(X;Y)=h(Y)-h(N)$ for any input with a density.
    1. Among densities with variance $s^2$, the Gaussian has the largest
       differential entropy, $\tfrac12\log(2\pi e s^2)$. Use this to show
       $h(Y)\le\tfrac12\log\big(2\pi e(P+\sigma_N^2)\big)$, and conclude that
       the capacity is $C=\tfrac12\log(1+P/\sigma_N^2)$, attained by a
       Gaussian input.
    1. Evaluate $C$ at signal-to-noise ratios $P/\sigma_N^2=1,10,100$, in
       nats and in bits. Show that at high signal-to-noise ratio each
       doubling of $P$ adds about $\tfrac12\ln2$ nats, half a bit.
    1. A diffusion model replaces a coordinate $X$ of the data, scaled so
       that $\mathbb{E}[X^2]=1$, by $\sqrt{a}\,X+\sqrt{1-a}\,\epsilon$ with
       $0<a<1$ and independent $\epsilon\sim\mathcal N(0,1)$. Show that the
       noised coordinate carries at most $\tfrac12\log\frac{1}{1-a}$ nats
       about $X$, whatever the distribution of $X$, and evaluate the bound at
       $a=0.5$ and $a=0.01$. For which data is it attained?

1. <a id="ex_mdl-mutual-information-vae-rate" name="ex_mdl-mutual-information-vae-rate"></a>**The rate bound of a variational autoencoder.** Let
   $X\sim\mathcal N(0,1)$, let the encoder be $Z=X+\sigma\epsilon$ as in
   [The Gaussian Information Bottleneck](#subsec_mdl-gaussian-bottleneck), so that
   $p(z\mid x)=\mathcal N(z;x,\sigma^2)$, and let the prior be
   $r=\mathcal N(0,1)$. Use
   $D_{\textrm{KL}}\big(\mathcal N(\mu,s^2)\,\|\,\mathcal N(0,1)\big)=\tfrac12(\mu^2+s^2-1-\log s^2)$.
    1. Compute the three terms of [Eq. 37.6.19](#eq_mdl-vib-rate-bound) and check
       the identity. By how many nats does the KL penalty overstate the rate
       at $\sigma=1$?
    1. Rescale the code to $Z'=Z/\sqrt{1+\sigma^2}$. Show that
       $I(X;Z')=I(X;Z)$ and that the bound is now an equality.
    1. The rate does not depend on the units of the code, and the bound does.
       Which prior $r$ makes the bound an equality for a given encoder? What
       does minimizing the KL penalty therefore do to the code, besides
       lowering its rate?

[Discussions](https://d2l.discourse.group/t/36836)

## Estimating Mutual Information <a id="sec_mdl-mi-estimation" name="sec_mdl-mi-estimation"></a>

Every mutual information we have computed so far came from a closed-form joint
density. In practice, data never come with a density attached. Instead, we are
given a collection of pairs, such as spoken sentences with their transcripts or
search queries with the documents that answered them, and from those samples
alone we want to quantify how much one member of a pair reveals about the other.
Representation learning pushes this one step further: it trains models to make
that shared information large, turning the estimate itself into a training
objective.

A familiar contrastive loss makes the challenge concrete. Systems such as SimCLR
and CLIP train on paired *views* of the same example, such as two random crops
of a photograph or an image paired with its caption. Given one view, the model
learns to identify its true partner among a batch of candidates, say $128$ of
them, by minimizing a cross-entropy loss known as the InfoNCE loss. Papers
frequently subtract this loss from $\ln 128 = 4.85$ and report the difference as
the mutual information between the two views. Yet that difference can never
exceed $4.85$ nats, no matter how much information the views actually share: a
model that picks the right partner every time has only proved that it can
distinguish $128$ candidates. Because we both train models on such quantities
and interpret them as measurements, we need to distinguish a genuine measurement
from a lower bound, and to separate the slack of a bound from the error of a
learned model.

There are two main ways to estimate mutual information from samples. The direct
approach counts samples, either inside histogram bins or within nearest-neighbor
regions; it works well for small amounts of information between low-dimensional
variables, but breaks down for vectors. The second approach replaces the unknown
densities with a learned model arranged so that the resulting expectation is a
lower bound on $I(X; Y)$, and then maximizes that bound. Two results anchor the
rest of this section: the fundamental limit on what any estimator can guarantee
without distributional assumptions ([Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free)),
and the variational bound behind the InfoNCE loss together with its logarithmic
ceiling ([InfoNCE](#sec_mdl-infonce)).

<a id="mdl-mi-estimation-estimating-mutual-information-1" name="mdl-mi-estimation-estimating-mutual-information-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-mi-estimation-estimating-mutual-information-3" name="mdl-mi-estimation-estimating-mutual-information-3"></a>

```python
from scipy.spatial.distance import cdist
from scipy.special import digamma, logsumexp
```

### A Pair with Known Information <a id="a-pair-with-known-information" name="a-pair-with-known-information"></a>

To judge an estimator fairly, we need a benchmark whose exact mutual information
we already know. Throughout this section we use the standard bivariate Gaussian
pair from [The Gaussian Pair](#subsec_mdl-mi-gaussian) with correlation $\rho$, which shares

$$I(X; Y) = -\tfrac{1}{2}\log\left(1 - \rho^2\right)$$

nats: $0.83$ nats at $\rho = 0.9$ and $1.96$ nats at $\rho = 0.99$. All
logarithms in this section are natural.

The variational bounds we will derive rely on the *pointwise mutual information*
([Pointwise Mutual Information](#subsec_mdl-pmi)),
$\textrm{pmi}(x, y) = \log \frac{p(x, y)}{p(x)\,p(y)}$, which measures how much
more likely a specific pair $(x, y)$ is under the joint distribution than under
independence. For our standard Gaussian pair, the pmi is a simple quadratic
function:

$$\textrm{pmi}(x, y) = -\tfrac{1}{2}\log(1 - \rho^2) - \frac{x^2 - 2\rho x y + y^2}{2(1 - \rho^2)} + \frac{x^2 + y^2}{2}.$$

Two identities follow immediately from this definition. First, averaging
$\textrm{pmi}(x, y)$ over pairs drawn from the joint distribution gives
$I(X; Y)$. Second, averaging its exponential $e^{\textrm{pmi}(x, y)}$ over
*independent* draws of $x$ and $y$ gives $1$, because
$p(x)\,p(y)\,e^{\textrm{pmi}(x, y)} = p(x, y)$ integrates to $1$. Let us verify
both identities on samples. For the second identity, we break the dependence by
pairing each $x$ with the $y$ from the next sample in the array. We call these
*mismatched pairs*; each one is an independent draw from $P_X \otimes P_Y$, and
we will reuse this simple trick whenever a bound requires independent pairs.

<a id="mdl-mi-estimation-estimating-mutual-information-2" name="mdl-mi-estimation-estimating-mutual-information-2"></a>

```python
def gauss_pair(rng, rho, n):
    """Samples of the standard Gaussian pair; n is a count or a shape."""
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return x, y

def mi_gauss(rho):
    """I(X;Y) of the pair, in nats."""
    return -0.5 * np.log(1 - rho**2)

def pmi_gauss(x, y, rho):
    """Pointwise mutual information pmi(x, y) of the pair, in nats."""
    c = 1 - rho**2
    return (-0.5 * np.log(c) - (x**2 - 2 * rho * x * y + y**2) / (2 * c)
            + (x**2 + y**2) / 2)

rng = np.random.default_rng()
x, y = gauss_pair(rng, 0.9, 200_000)
print(f'I(X;Y) = {mi_gauss(0.9):.3f} nats, mean pmi over pairs = '
      f'{pmi_gauss(x, y, 0.9).mean():.3f}')
print(f'mean exp(pmi) over independent pairs = '
      f'{np.exp(pmi_gauss(x, np.roll(y, 1), 0.9)).mean():.3f}')
```

Both sample averages match their theoretical values to within about $0.01$.
Every variational bound in this section builds on these two identities, and it
is the second one that will cause almost all of our statistical trouble. At
$\rho = 0.9$, $e^{\textrm{pmi}}$ is well behaved: its variance over independent
pairs is $e^{2I} - 1$ (Exercise [Heavy tails of the exponentiated pmi](#ex_mdl-mi-estimation-heavy-tails)),
which is only $4.3$ here. At $I = 6$, however, that variance explodes to
$160{,}000$, leaving the same $200{,}000$-sample average uncertain by roughly
$0.9$.

### Nonparametric Estimation <a id="sec_mdl-mi-hard" name="sec_mdl-mi-hard"></a>

The most direct way to estimate a probability distribution from data is to count
how many samples fall into each region of space. The key design choice is how to
define those regions. We begin with the simplest choice: a fixed grid.

#### Histograms <a id="subsec_mdl-mi-high-dim" name="subsec_mdl-mi-high-dim"></a>

The histogram estimator partitions the range of each variable into $b$
equal-width intervals, counts how many samples land in each of the $b \times b$
cells, and plugs the resulting empirical frequencies into the discrete formula
for mutual information. Despite its simplicity, this estimator suffers from two
competing biases that push in opposite directions.

The first bias pulls the estimate *down*. Replacing a continuous value by its
bin index applies a deterministic function to $X$, and by the data-processing
inequality ([The Data-Processing Inequality](#subsec_mdl-dpi)) any function of $X$ shares at most as
much information with $Y$ as $X$ itself does. Binning can therefore only destroy
information, and the loss is severe whenever the dependence is narrower than a
bin. At $\rho = 0.99$, for example, the conditional standard deviation of $y$
given $x$ is $\sqrt{1 - \rho^2} = 0.14$. Dividing a sample that spans roughly
$[-4.5, 4.5]$ into $10$ bins produces cells of width $0.9$, more than six times
wider than the conditional spread.

The second bias pulls the estimate *up*. The plug-in estimate is the KL
divergence between the empirical joint table and the product of its row and
column marginals. It is therefore always nonnegative, and equals zero only if
the table factorizes exactly. Even when $X$ and $Y$ are completely independent,
random sampling fluctuations prevent exact factorization, so noise masquerades
as dependence. The fewer samples each cell contains, the worse this upward bias
becomes.

On top of these two errors, a histogram has a hard ceiling. Its estimate cannot
exceed the entropy of the binned $X$, and $b$ bins can carry at most $\log b$
nats: just $2.30$ nats for ten bins, no matter how tightly $X$ and $Y$ are
linked. We will encounter a version of this ceiling in every estimator in this
section: no method can report more information than the logarithm of the number
of states it can distinguish.

Let us implement this estimator as `binned_mi` and test it on $200{,}000$
samples from four distributions using $b = 10$, $40$, and $160$: an independent
pair, the Gaussian pair at $\rho = 0.9$ and $\rho = 0.99$, and the parabolic
pair $Y = X^2 + 0.3\,\epsilon$ from
[Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation), which has zero linear correlation
yet shares $1.141$ nats.

<a id="mutual-information-gaussian-binned" name="mutual-information-gaussian-binned"></a>

```python
def binned_mi(x, y, bins):
    """Plug-in MI of the bins x bins histogram of (x, y), in nats."""
    p = np.histogram2d(x, y, bins=bins)[0] / len(x)       # cell frequencies
    q = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    nz = p > 0                                            # occupied cells
    return float((p[nz] * np.log(p[nz] / q[nz])).sum())

mi_parabola = 1.141  # by quadrature, sec_mdl-mi-nonlinear-correlation
n = 200_000
x = rng.standard_normal(n)
pairs = {'rho = 0': (gauss_pair(rng, 0.0, n), 0.0),
         'rho = 0.9': (gauss_pair(rng, 0.9, n), mi_gauss(0.9)),
         'rho = 0.99': (gauss_pair(rng, 0.99, n), mi_gauss(0.99)),
         'parabola': ((x, x**2 + 0.3 * rng.standard_normal(n)), mi_parabola)}
print('pair        truth  b = 10  b = 40  b = 160')
for name, ((u, v), truth) in pairs.items():
    print(f'{name:10}  {truth:5.3f}'
          + ''.join(f'  {binned_mi(u, v, b):6.3f}' for b in (10, 40, 160)))
```

Both biases show up clearly in the table. With $b = 10$, every dependent pair
reads low: roughly $0.6$ instead of $0.83$ nats at $\rho = 0.9$, and only about
half the true value at $\rho = 0.99$ and for the parabola. With $b = 160$, the
independent pair is credited with a few hundredths of a nat, and the pair at
$\rho = 0.9$ actually overshoots its true value, something coarse binning alone
could never cause. At $\rho = 0.99$ with $b = 160$, the estimate lands within
about $0.01$ of the truth, but only through a fortunate cancellation of opposite
errors; the row directly above shows the same grid overshooting. When the true
value is unknown, nothing in the table tells us which column to trust.

A third weakness is sensitivity to coordinates. Applying an invertible
transformation to either variable leaves mutual information unchanged
([Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation)), yet it distorts a fixed-width
grid. Suppose we replace $x$ with $x^3$ in the Gaussian pair at $\rho = 0.9$.
The largest of $200{,}000$ standard normal draws is around $\pm 4.5$, so $x^3$
spans roughly $\pm 90$. Each of $40$ equal-width bins is then about $4.5$ wide,
which packs roughly nine out of ten samples into the two or three bins around
zero. A clean fix is to bin the *ranks*, meaning each value's position in the
sorted sample. Any strictly increasing map preserves ranks, and every rank bin
automatically holds the same number of samples.

<a id="mdl-mutual-information-mutual-information-as-nonlinear-correlation-2" name="mdl-mutual-information-mutual-information-as-nonlinear-correlation-2"></a>

```python
x, y = gauss_pair(rng, 0.9, n)
rank = lambda a: np.argsort(np.argsort(a))       # position in sorted order
print(f'true I = {mi_gauss(0.9):.3f} nats; histograms with b = 40:')
for name, u in (('x', x), ('x**3', x**3)):
    print(f'{name:4}: correlation {np.corrcoef(u, y)[0, 1]:.3f}, '
          f'raw {binned_mi(u, y, 40):.3f}, '
          f'ranks {binned_mi(rank(u), rank(y), 40):.3f} nats')
```

Even though the true mutual information remains $0.830$ nats, cubing $x$ drops
the linear correlation from $0.90$ to about $0.7$ and slashes the raw histogram
estimate to between $0.3$ and $0.5$ nats (with the exact value depending on the
few extreme draws that set the bin span). Binning the ranks, by contrast, gives
the exact same estimate for $x$ and $x^3$, digit for digit, and stays within
$0.02$ nats of the truth.

Ranks fix the coordinate problem, but nothing can save histograms from high
dimension. A pair of five-dimensional vectors requires a ten-dimensional grid;
putting just ten bins along each axis creates $10^{10}$ cells, almost all of
which will be empty for any realistic sample size. To handle vectors, an
estimator must let the data themselves set the resolution, using small regions
where samples are dense and larger ones where they are sparse.

#### The KSG Estimator <a id="subsec_mdl-ksg" name="subsec_mdl-ksg"></a>

The estimator of Kraskov et al. (2004), known as KSG,
replaces fixed histogram cells with adaptive nearest-neighbor regions around
each data point. It is the standard nonparametric tool for pairs of
low-dimensional variables. (This subsection and the next can be skipped on a
first reading.)

KSG measures distances using the largest coordinate difference (the Chebyshev,
or $\ell_\infty$, distance), so that a ball of radius $r$ is a square in two
dimensions and a hypercube in higher dimensions. Around each sample point $i$,
we draw the smallest box in the joint $(x, y)$ space that reaches its $m$-th
nearest neighbor, and let $r_i$ denote the half-width of that box. By
construction, this box contains a fraction $m/n$ of the $n$ samples, giving a
local estimate of the joint probability mass near $(x_i, y_i)$.

Next, we measure the two marginal probabilities at the exact same scale $r_i$.
Let $n_x^{(i)}$ be the number of other samples falling strictly inside the
vertical strip $|x - x_i| < r_i$, and let $n_y^{(i)}$ be the number falling
strictly inside the horizontal strip $|y - y_i| < r_i$. Sharing the half-width
$r_i$ is what lets raw counts stand in for probability densities: if the
densities are roughly constant across the box, the box holds probability mass
about $p(x_i, y_i)\,(2r_i)^2$ while the two strips hold about
$p(x_i)\,2r_i$ and $p(y_i)\,2r_i$. When we divide the box fraction by the
product of the two strip fractions, the geometric factors $2r_i$ cancel out.
Taking the logarithm produces a local estimate of the pointwise mutual
information computed purely by counting. [Figure: The KSG count at one sample point $i$ (the star), with $m = 3$](#fig_mdl-ksg-box) illustrates
these three counts at a single point.

![The KSG count at one sample point $i$ (the star), with $m = 3$. The box of half-width $r_i$ reaches the third nearest neighbor in the joint plane (the ring on its left edge, which lies in the horizontal strip and counts toward $n_y^{(i)}$ only), while two neighbors lie strictly inside. The vertical strip of the same half-width holds $n_x^{(i)}$ other samples and the horizontal strip holds $n_y^{(i)}$ (blue and green dots lie in one strip only). Each summand of the estimator is approximately $\log\frac{m/n}{(n_x/n)(n_y/n)}$, a pointwise mutual information computed from counts.](img/mdl-it-ksg-box.svg)

<a id="fig_mdl-ksg-box" name="fig_mdl-ksg-box"></a>

Averaging these local log ratios across all $n$ points estimates $I(X; Y)$,
with one finite-sample correction. Taking the logarithm of a small count is a
biased estimate of a log probability: for the box reaching the $m$-th of
$n - 1$ neighbors, the expected log probability mass is
$\mathbb{E}[\log p] = \psi(m) - \psi(n)$ rather than $\log(m/n)$, where
$\psi = (\log \Gamma)'$ is the digamma function (we omit the derivation).
Replacing logarithms with $\psi$ gives the KSG estimator:

$$\hat{I}_{\textrm{KSG}} = \psi(m) + \psi(n) - \frac{1}{n} \sum_{i=1}^{n} \left(\psi\left(n_x^{(i)} + 1\right) + \psi\left(n_y^{(i)} + 1\right)\right).$$

<p align="right">(37.7.1)</p>

<a id="eq_mdl-ksg" name="eq_mdl-ksg"></a>

Because $\psi(j) \approx \log j$ for large $j$, each summand is approximately
$\log\frac{m\,n}{n_x^{(i)}\, n_y^{(i)}}$, matching the local log ratio of the
box fraction to the product of the strip fractions. The $+1$ inside the strip
terms aligns them with the box: $\psi(m)$ corresponds to a box whose boundary
passes through its $m$-th neighbor, so a strip containing $n_x^{(i)}$ points
strictly inside is treated as if its boundary passed through the
$(n_x^{(i)} + 1)$-th point. Both strip counts use strict inequalities and
exclude point $i$ itself, so a neighbor lying right on a strip boundary is not
counted. Because every radius $r_i$ adapts automatically to the local sample
density, there is no bin width or kernel bandwidth to tune.

We can compute all neighbor counts at once from the $n \times n$ matrices of
Chebyshev distances in $x$ and $y$ using `cdist`, taking their elementwise
maximum for the joint distance.

<a id="mdl-mutual-information-the-curse-of-estimation" name="mdl-mutual-information-the-curse-of-estimation"></a>

```python
def ksg_counts(x, y, m=5):
    """Strip counts n_x, n_y of every sample point; x, y are (n, d)."""
    dx, dy = cdist(x, x, 'chebyshev'), cdist(y, y, 'chebyshev')
    d = np.maximum(dx, dy)                       # joint Chebyshev distance
    np.fill_diagonal(d, np.inf)
    r = np.partition(d, m - 1, axis=1)[:, m - 1]  # half-width: m-th neighbor
    n_x = (dx < r[:, None]).sum(axis=1) - 1      # strict, self excluded
    n_y = (dy < r[:, None]).sum(axis=1) - 1
    return n_x, n_y

def ksg_mi(x, y, m=5):
    """KSG nearest-neighbor estimate of I(X;Y) in nats; x, y are (n, d)."""
    n_x, n_y = ksg_counts(x, y, m)
    return float(digamma(m) + digamma(len(x))
                 - (digamma(n_x + 1) + digamma(n_y + 1)).mean())
```

Because every summand in [Eq. 37.7.1](#eq_mdl-ksg) depends solely on neighbor counts,
counting alone places a hard ceiling on what KSG can report.

**Proposition (sample-size ceiling of KSG).** *For any sample of $n$ points
in which no two joint distances from the same point are equal,*

$$\hat{I}_{\textrm{KSG}} \leq \psi(n) - \psi(m),$$

<p align="right">(37.7.2)</p>

<a id="eq_mdl-ksg-ceiling" name="eq_mdl-ksg-ceiling"></a>

*with equality when $Y = X$.*

**Proof.** Without distance ties, exactly $m - 1$ samples lie strictly closer
to point $i$ than its $m$-th neighbor. Since the joint Chebyshev distance is
the larger of the two coordinate distances, each of these $m - 1$ points
satisfies both $|x_j - x_i| < r_i$ and $|y_j - y_i| < r_i$, so it lies in both
strips: $n_x^{(i)} \geq m - 1$ and $n_y^{(i)} \geq m - 1$. Because $\psi$ is
strictly increasing, every summand is at most
$\psi(m) + \psi(n) - 2\psi(m) = \psi(n) - \psi(m)$. When $Y = X$, the joint
and marginal distances coincide, so both strips contain only the $m - 1$ points
strictly inside the box and every summand attains the bound. $\blacksquare$

For $n = 2{,}000$ and $m = 5$, this ceiling is $\psi(2000) - \psi(5) = 6.09$
nats, close to $\log(n/m) = 5.99$. Even for $Y = X$ with continuous $X$, where
the true mutual information is infinite, KSG reports $6.1$ nats, and doubling
the sample size raises that ceiling by only about $\log 2$. We are seeing the
histogram's $\log b$ ceiling again, with adaptive neighborhoods in place of
bins: a neighbor-counting estimator can report at most the logarithm of the
number of distinct neighborhoods the sample affords, roughly $n/m$.

#### KSG in High Dimension <a id="subsec_mdl-ksg-dimension" name="subsec_mdl-ksg-dimension"></a>

Unfortunately, in higher dimensions KSG breaks down well below its sample-size
ceiling, and for a geometric reason. Consider $d$ independent copies of our
Gaussian pair, each with $\rho = 0.9$, so that $X$ and $Y$ are $d$-dimensional
vectors. Because the log density ratio splits into a sum of $d$ independent
terms, mutual information is additive across independent coordinates, making
the true value $d \times 0.83$ nats.

KSG relies on the joint and marginal densities being nearly constant across
each neighbor box, an assumption that collapses as dimension grows. With
$n = 2{,}000$ and $m = 5$, each box captures a fraction $m/n = 0.0025$ of the
sample. If points were spread uniformly across $2d$ dimensions, such a box
would span a fraction $(m/n)^{1/(2d)}$ of the data's width along every axis:
$0.05$ at $d = 1$, jumping to $0.47$ at $d = 4$ and $0.83$ at $d = 16$. Yet the
dependence lives inside a thin band around $y = \rho x$: given $x$, each
coordinate of $y$ has standard deviation $\sqrt{1 - \rho^2} = 0.44$, roughly
$0.07$ of the total span (about $-3.3$ to $3.3$) of the sample. A box many
times wider than that band smears out the dependence just like an overly coarse
histogram bin. Let us run KSG on $2{,}000$ samples for $d = 1, 2, 4, 8, 16$,
recording both the estimate and the average strip count, along with the
$Y = X$ case that attains the ceiling.

<a id="mdl-mi-estimation-ksg-in-dimension" name="mdl-mi-estimation-ksg-in-dimension"></a>

```python
n, rho = 2000, 0.9
print(' d  true I    KSG  mean strip count')
for dim in (1, 2, 4, 8, 16):
    x, y = gauss_pair(rng, rho, (n, dim))        # dim independent pairs
    n_x, n_y = ksg_counts(x, y)
    print(f'{dim:2d}  {dim * mi_gauss(rho):6.2f}  {ksg_mi(x, y):5.2f}  '
          f'{(n_x.mean() + n_y.mean()) / 2:16.1f}')
x = rng.standard_normal((n, 1))
print(f'Y = X:  KSG = {ksg_mi(x, x):.2f}, '
      f'ceiling psi(n) - psi(m) = {digamma(n) - digamma(5):.2f} nats')
```

In one and two dimensions, KSG stays within about $0.1$ nat of the truth. By
$d = 4$, it drops to roughly $2.5$ nats against a true value of $3.3$, nearly a
full nat low. After that it stalls: at both $d = 8$ and $d = 16$, KSG reports
just under $3$ nats even as the true mutual information doubles from $6.6$ to
$13.3$. Notice that the sample-size ceiling is not what stops it here, since
$3$ nats is less than half of the $6.1$-nat ceiling printed for $Y = X$.

The average strip counts expose why the estimate stalls. Each summand is
approximately $\log\frac{m\,n}{n_x n_y}$, so the estimate can climb only if
the marginal strips empty out. They drop from about $70$ points at $d = 1$ to
about $31$ at $d = 4$, and then level off near $26$. To keep boxes as local at
$d = 16$ as they were at $d = 1$, we would need $m/n = 0.05^{32}$, requiring a
sample of roughly $10^{42}$ points. The sample size needed to maintain local
neighborhoods grows exponentially with the dimension.

#### Limits of Distribution-Free Estimation <a id="subsec_mdl-mi-distribution-free" name="subsec_mdl-mi-distribution-free"></a>

Perhaps a more clever estimator could bypass this bottleneck. To test that
hope, let us ask for something weaker than an exact measurement: a *lower
bound*. Specifically, we seek a function $B$ of $n$ samples such that
$B \leq I(X; Y)$ with probability at least $0.95$ *for every distribution* of
the pair $(X, Y)$. (Any confidence level above $1/2$ would work just as well.)
Lower bounds are also what representation learning wants, since we want to be
confident that two views share a large amount of information.

The simplest possible case already reveals the fundamental barrier. Set
$Y = X$ for a discrete variable $X$, so that $I(X; Y) = H(X)$. If an estimator
treats the discrete symbols as arbitrary labels with no built-in metric or
ordering, it cannot exploit *which* symbols appeared. All it can inspect is the
pattern of repetitions: how many distinct values appeared once, how many
appeared twice, and so on. This summary is called the *type* of the sample, and
we assume $B$ depends only on it. Four short steps establish the limit, with
the third step doing the real work:

1. Let $X$ be uniform over $M$ symbols and draw $n$ samples. Any given pair of
   draws collides with probability $1/M$, so by the union bound the probability
   that *some* two of the $n(n-1)/2$ pairs coincide is at most $n(n-1)/(2M)$.
1. Apply the $0.95$ guarantee to the uniform distribution on $M = n^2$ symbols,
   whose entropy is $2 \log n$: on a sample drawn from *this* distribution,
   $B \leq 2 \log n$ with probability at least $0.95$.
1. By the first step, a sample of size $n$ from $M = n^2$ symbols consists of
   $n$ distinct values with probability greater than $\tfrac{1}{2}$. Because
   two events whose probabilities sum to more than $1$ must overlap, there
   exists at least one all-distinct sample on which $B \leq 2 \log n$.
1. Every sample of $n$ distinct values has the exact same type, so $B$ must
   return the same value (at most $2 \log n$) on *every* all-distinct sample,
   no matter what distribution actually generated it.

Now test this bound on a uniform distribution over $M = 2^{256}$ symbols, whose
entropy is $256 \ln 2 = 177$ nats. With $n = 10^6$ samples, all draws are
distinct with probability at least $1 - 4.3 \times 10^{-66}$, and on that
sample $B$ can certify at most $2 \log 10^6 = 27.6$ nats. A million samples
cannot guarantee $177$ nats; in fact, they cannot even guarantee $30$. Exercise
[Entropy bounds from samples](#ex_mdl-mutual-information-entropy-bounds-samples) sharpens the constant
and asks how many samples would be needed.

McAllester & Stratos (2020) proved the general theorem without restricting
the estimator to depend only on the sample type:

> **Theorem (McAllester–Stratos, informal).** Any distribution-free lower
> bound on $I(X; Y)$ that holds with fixed confidence from $n$ samples is
> $O(\log n)$.

The invariance of mutual information lies behind this barrier. Because any
invertible relabelling of $X$ or $Y$ leaves $I(X; Y)$ unchanged
([Mutual Information and Correlation](#sec_mdl-mi-nonlinear-correlation)), an estimator that makes no
assumptions about the coordinates must behave consistently under every possible
relabelling, leaving only the pattern of repetitions to work with. To break
past $O(\log n)$, an estimator must assume something about the data. KSG
assumes that coordinate distances are meaningful and that densities are smooth,
yielding an estimate with no finite-sample guarantee. The variational bounds of
[Variational Lower Bounds](#sec_mdl-mi-variational-bounds) can report numbers larger than
$\log n$, and in [Exact Critics Compared](#subsec_mdl-exact-critics) we will see how much we
can actually trust them when they do.

#### The Compression-Phase Debate <a id="subsec_mdl-compression-debate" name="subsec_mdl-compression-debate"></a>

The two limitations we have just seen, coordinate-dependent histograms and the
logarithmic sample ceiling, shed light on a famous debate in deep learning.
Shwartz-Ziv & Tishby (2017) trained a small classifier on the $4{,}096$
binary patterns of $12$ bits, binned the activations of each hidden layer $Z$
throughout training, and plotted estimates of $I(X; Z)$ and $I(Y; Z)$ for input
$X$ and label $Y$. They observed a brief *fitting* phase in which both
quantities rose, followed by a long *compression* phase in which $I(X; Z)$
dropped while $I(Y; Z)$ remained high, and proposed that this compression
explains why deep networks generalize. Later,
Saxe et al. (2018) showed that this compression phase appears
with saturating activations like $\tanh$, but disappears with ReLU
activations, even though ReLU networks generalize just as well.

What was the histogram actually measuring? In a deterministic network, the
binned activation $Z_{\textrm{bin}}$ is a deterministic function of the input
$X$. Consequently, $H(Z_{\textrm{bin}} \mid X) = 0$, and the binned estimate
simplifies to $I(X; Z_{\textrm{bin}}) = H(Z_{\textrm{bin}})$, simply the
entropy of the binned activations. That quantity can never exceed the logarithm
of the number of inputs, $\ln 4096 = 8.3$ nats, and it drops whenever distinct
inputs collapse into the same histogram cell, exactly what happens when
training drives saturating $\tanh$ units into the two outer bins near $\pm 1$.
The true mutual information $I(X; Z)$ itself never moves: as long as distinct
inputs produce distinct activations, $I(X; Z) = H(X)$ for a finite input set,
and for continuous inputs $I(X; Z)$ is infinite
([The Gaussian Pair](#subsec_mdl-mi-gaussian)). The plotted curves track how activations
cluster across fixed bins, a property of the estimator rather than of the
network's true mutual information (Exercise
[Compression phase at small scale](#ex_mdl-mutual-information-compression-phase)).

### Variational Lower Bounds <a id="sec_mdl-mi-variational-bounds" name="sec_mdl-mi-variational-bounds"></a>

Because counting cannot measure large mutual information in high dimensions,
variational methods change the goal. Rather than estimating the unknown
densities in $\log\frac{p(x, y)}{p(x)\,p(y)}$ directly, we introduce an
auxiliary model arranged so that its expected score is guaranteed to be a
*lower bound* on $I(X; Y)$, no matter how imperfect the model is. Training the
model to maximize that expectation tightens the bound without ever overshooting
$I(X; Y)$. Estimation thus becomes optimization. Its output carries two
distinct sources of error: approximation error from the auxiliary model, which
may fall short of the optimal one, and sampling error, because we must replace
population expectations with finite batch averages.

We examine four variational bounds in turn, unified in a single framework by
Poole et al. (2019). The first uses a normalized decoder
(Barber–Agakov). The next two use an unnormalized scoring function, yielding
the Donsker–Varadhan (DV) bound and the bound of Nguyen, Wainwright, and Jordan
(NWJ). The fourth, InfoNCE, is important enough to merit its own section. Every
proof relies on a single tool, Gibbs' inequality
([Section 37.1](#sec_mdl-information_theory)): a KL divergence is always nonnegative.

#### The Barber–Agakov Bound <a id="the-barberagakov-bound" name="the-barberagakov-bound"></a>

The simplest variational bound replaces the unknown posterior $p(x \mid y)$ with
a tractable model $q(x \mid y)$.

**Proposition (Barber–Agakov bound).** *For any conditional density
$q(x \mid y)$,*

$$I(X; Y) \geq H(X) + \mathbb{E}_{(x,y) \sim P_{X,Y}}\left[\log q(x \mid y)\right],$$

<p align="right">(37.7.3)</p>

<a id="eq_mdl-ba_bound" name="eq_mdl-ba_bound"></a>

*with equality if and only if $q(x \mid y) = p(x \mid y)$. For continuous
$X$, the differential entropy $h(X)$ replaces $H(X)$.*

**Proof.** Starting from $I(X; Y) = H(X) - H(X \mid Y)$, we subtract the
right-hand side of [Eq. 37.7.3](#eq_mdl-ba_bound):

$$
\begin{aligned}
I(X; Y) - H(X) - \mathbb{E}\left[\log q(x \mid y)\right]
&= \mathbb{E}\left[\log \frac{p(x \mid y)}{q(x \mid y)}\right] \\
&= \mathbb{E}_{y}\left[D_{\textrm{KL}}\big(p(\cdot \mid y) \,\|\, q(\cdot \mid y)\big)\right]
\geq 0.
\end{aligned}
$$

The inequality follows from Gibbs' inequality applied for each $y$ and averaged
over $P_Y$. Equality holds if and only if the KL divergence vanishes for every
$y$, meaning $q(x \mid y) = p(x \mid y)$. $\blacksquare$

The Barber–Agakov bound (Barber & Agakov, 2003) gives an
information-theoretic reading of an encoder–decoder: if a decoder $q(x \mid y)$
reconstructs $X$ from $Y$ with low cross-entropy, then $X$ and $Y$ must share a
large amount of information. Its practical limitation is the term $H(X)$, which
is usually unknown. Fortunately, $H(X)$ does not depend on $q$, so *maximizing*
the bound over $q$ never requires knowing it. Writing
$H(X) = -\mathbb{E}[\log p(x)]$ yields the equivalent ratio form
$I(X; Y) \geq \mathbb{E}\left[\log \left(q(x \mid y)/p(x)\right)\right]$, which
will be the key step in proving the InfoNCE bound.

Throughout this section, we say that a model *certifies* the value of its
bound. Keep in mind that this certification holds at the level of population
expectations; a finite batch average only estimates the certified value and can
fluctuate above or below it.

A standard classifier is a familiar special case. By the symmetry of mutual
information, we can swap $X$ and $Y$ and treat a classifier $q(y \mid x)$ as a
decoder of the label. This recovers the loss certificate of
[The Loss Certificate](#subsec_mdl-loss-certificate): for $k$ balanced classes and held-out
cross-entropy $L$, $I(X; Y) \geq \log k - L$. Because $L \geq 0$, a $10$-class
classifier can never certify more than $\ln 10 = 2.30$ nats. InfoNCE will take
the exact same form.

Our Gaussian pair illustrates how much a mismatched decoder can lose. Training a
predictor by squared error alone corresponds to a unit-variance Gaussian
decoder $q(x \mid y) = \mathcal{N}(x; a y, 1)$. Since
$h(X) = \tfrac{1}{2}\log(2\pi e)$, the Barber–Agakov bound evaluates to
$\tfrac{1}{2} - \tfrac{1}{2}\mathbb{E}[(X - aY)^2] = \tfrac{1}{2} - \tfrac{1}{2}(1 - 2a\rho + a^2)$,
which peaks at $a = \rho$ with value $\rho^2/2$. At $\rho = 0.9$, this decoder
certifies only $0.41$ nats out of the true $0.83$, and no matter how close
$\rho$ gets to $1$, it can never certify more than $\tfrac{1}{2}$ nat. The
missing information is the penalty for fixing the decoder's variance at $1$
instead of matching the true conditional variance $1 - \rho^2$ (Exercise
[Barber–Agakov with a Gaussian decoder](#ex_mdl-mutual-information-ba-gaussian-decoder)).

#### The Donsker–Varadhan Bound <a id="the-donskervaradhan-bound" name="the-donskervaradhan-bound"></a>

Our second bound removes both requirements of Barber–Agakov: it needs neither
$H(X)$ nor a normalized density $q$. Because mutual information is the KL
divergence from the joint distribution to the product of its marginals
([Section 37.6](#sec_mdl-mutual-information)), any lower bound on KL divergence
immediately bounds $I(X; Y)$. The Donsker–Varadhan bound achieves this using an
arbitrary scoring function $T$, called a *critic* (as in
[The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual)), with no normalization constraint whatsoever.

**Proposition (Donsker–Varadhan bound).** *For distributions $P$ and $Q$ and
any function $T$ for which $\mathbb{E}_P[T]$ is defined and
$\mathbb{E}_Q[e^T] < \infty$,*

$$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \log \mathbb{E}_Q\left[e^{T}\right],$$

<p align="right">(37.7.4)</p>

<a id="eq_mdl-dv_bound" name="eq_mdl-dv_bound"></a>

*with equality if and only if $T = \log \frac{dP}{dQ} + c$ for some constant
$c$. When $P \ll Q$ and the divergence is finite, the supremum over $T$
attains $D_{\textrm{KL}}(P \| Q)$, giving the Donsker–Varadhan
representation of KL divergence* (Donsker & Varadhan, 1983).

**Proof.** If $P$ is not absolutely continuous with respect to $Q$, the
left-hand side is infinite and the inequality is trivial. Otherwise, use the
critic to reweight $Q$: define the *tilted distribution* $\tilde{Q}$ with
density $\tilde{q}(x) = q(x)\, e^{T(x)} / Z$, where $Z = \mathbb{E}_Q[e^T]$ is
the normalizing constant. Then

$$
\begin{aligned}
D_{\textrm{KL}}(P \| Q) - \left(\mathbb{E}_P[T] - \log Z\right)
&= \mathbb{E}_P\left[\log \frac{p}{q} - T + \log Z\right] \\
&= \mathbb{E}_P\left[\log \frac{p}{\tilde{q}}\right]
= D_{\textrm{KL}}(P \| \tilde{Q}) \geq 0
\end{aligned}
$$

by Gibbs' inequality. Equality holds if and only if $P = \tilde{Q}$, which
means $p/q = e^{T}/Z$, or equivalently $T = \log(p/q) + \log Z$. $\blacksquare$

The slack in the bound is simply $D_{\textrm{KL}}(P \| \tilde{Q})$, so a critic
is accurate precisely when tilting $Q$ by $e^T$ reproduces $P$. Notice also
that shifting $T$ by any constant $c$ cancels between the two terms. Setting
$P = P_{X,Y}$ and $Q = P_X \otimes P_Y$ gives a lower bound on mutual
information for any critic $T(x, y)$:

$$
I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - \log \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right],
$$

whose optimal critic is $\textrm{pmi}(x, y)$ up to an arbitrary additive
constant. In practice, we estimate the first expectation by averaging $T$ over
observed pairs and the second by averaging $e^T$ over mismatched pairs from the
same minibatch. Parameterizing $T$ with a neural network yields *MINE* (mutual
information neural estimation) (Belghazi et al., 2018).

#### The NWJ Bound <a id="the-nwj-bound" name="the-nwj-bound"></a>

Although the Donsker–Varadhan bound is tight in expectation, the logarithm
outside $\mathbb{E}_Q[e^T]$ creates a subtle bias on minibatches. Because
$\log$ is concave, Jensen's inequality implies that the logarithm of a batch
average is on average smaller than the logarithm of the true expectation.
Subtracting a smaller number pushes the batch estimate
$\overline{T} - \log \overline{e^T}$ *upward* on average, an undesirable
property for an estimator of a lower bound.

We can eliminate the logarithm using the elementary tangent inequality
$\log z \leq z/e$, which holds for all $z > 0$ with equality at $z = e$.
Applying it to $Z = \mathbb{E}_Q[e^T]$ in [Eq. 37.7.4](#eq_mdl-dv_bound) gives, for
every critic $T$,

$$I(X; Y) \geq \mathbb{E}_{P_{X,Y}}[T] - e^{-1}\, \mathbb{E}_{P_X \otimes P_Y}\left[e^{T}\right].$$

<p align="right">(37.7.5)</p>

<a id="eq_mdl-nwj_bound" name="eq_mdl-nwj_bound"></a>

This is the *NWJ bound* (Nguyen et al., 2010). For any fixed
critic $T$, NWJ is never larger than DV, matching it only when $Z = e$. It is
tight at $T^* = 1 + \textrm{pmi}$: whereas DV is invariant to adding a constant
to the critic, NWJ pins that constant to $1$. Writing
$e^{-1}\, \mathbb{E}_Q[e^T] = \mathbb{E}_Q[e^{T-1}]$ shows that NWJ is simply
the general f-divergence dual bound of [The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual) specialized
to the KL divergence,
$D_{\textrm{KL}}(P \| Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T-1}]$,
derived there from the convex conjugate of $u \log u$. For KL divergence,
Donsker–Varadhan strictly sharpens that general bound.

Because no logarithm wraps the second expectation, evaluating
[Eq. 37.7.5](#eq_mdl-nwj_bound) on a minibatch yields an *unbiased* estimate of the
lower bound. Unbiased, however, does not mean reliable. At the optimal critic,
$e^{T^*-1} = e^{\textrm{pmi}}$ is the density ratio $p(x,y)/(p(x)p(y))$. Its
expectation over independent pairs is $1$, but when $X$ and $Y$ are strongly
dependent, that expectation is dominated by a tiny fraction of huge values
mixed among many values near zero. Any batch that happens to miss those rare
spikes severely underestimates the second term and therefore overshoots the
bound. We will quantify and measure this behavior in
[Exact Critics Compared](#subsec_mdl-exact-critics).

### InfoNCE <a id="sec_mdl-infonce" name="sec_mdl-infonce"></a>

#### The Contrastive Loss <a id="the-contrastive-loss" name="the-contrastive-loss"></a>

Because the exponential term $e^T$ in the DV and NWJ bounds is unnormalized, a
single extreme pair can dominate an entire batch. InfoNCE avoids this
instability by normalizing *within* the batch, forcing the candidates to compete
against one another. Specifically, we draw one *positive* pair
$(x, y^+) \sim P_{X,Y}$, calling $x$ the *anchor*, together with $N - 1$
*negatives* $y_2, \ldots, y_N$ drawn independently from the marginal $P_Y$. We
score all $N$ candidates with a critic $T(x, y)$ and pass the scores through a
softmax to predict which candidate is the true partner. The *InfoNCE loss*
(Oord et al., 2018) is the resulting cross-entropy:

$$\mathcal{L}_{\textrm{NCE}} = -\mathbb{E}\left[\log \frac{e^{T(x, y^+)}}{e^{T(x, y^+)} + \sum_{j=2}^{N} e^{T(x, y_j)}}\right],$$

<p align="right">(37.7.6)</p>

<a id="eq_mdl-infonce_def" name="eq_mdl-infonce_def"></a>

where the expectation runs over both the positive pair and the $N - 1$
negatives. The corresponding mutual information estimate subtracts this loss
from $\log N$:

$$\hat{I}_{\textrm{NCE}} = \log N - \mathcal{L}_{\textrm{NCE}}.$$

<p align="right">(37.7.7)</p>

<a id="eq_mdl-infonce_est" name="eq_mdl-infonce_est"></a>

Some papers write the denominator as an average
$\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}$, in which case the expected log ratio
directly equals $\hat{I}_{\textrm{NCE}}$. Conceptually, $\mathcal{L}_{\textrm{NCE}}$
is simply an $N$-class cross-entropy whose classes are the other examples in the
batch rather than fixed labels. This is the training objective behind CPC,
SimCLR, and CLIP
(Oord et al., 2018; Chen et al., 2020; Radford, 2021),
where $x$ and $y$ are two views or two modalities of the same example and the
remaining examples in the batch serve as negatives.

![The InfoNCE task. Left: an anchor $x$ is scored by the critic against its positive partner $y^+$, drawn jointly with it, and $N-1$ negatives drawn independently from the marginal; the rays carry the scores $T(x, y_j)$. Right: a softmax over the $N$ scores must identify the positive. The resulting cross-entropy certifies $I(X;Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}$, a bound that can never exceed $\log N$.](img/mdl-it-infonce-pos-neg.svg)

<a id="fig_mdl-infonce-pos-neg" name="fig_mdl-infonce-pos-neg"></a>

[Figure: The InfoNCE task](#fig_mdl-infonce-pos-neg) illustrates the setup. In the smallest
nontrivial case, $N = 2$, the model faces a single negative and the loss
reduces to binary cross-entropy: telling the true partner from one distractor.
Even a perfect model can then demonstrate only that it chose the right option
out of two, so the estimate is capped at $\ln 2 = 0.69$ nats.

#### The InfoNCE Bound <a id="the-infonce-bound" name="the-infonce-bound"></a>

The following proposition confirms that minimizing the InfoNCE loss certifies a
lower bound on mutual information, and shows where the $\log N$ ceiling comes
from (Poole et al., 2019).

**Proposition (InfoNCE bound).** *For any measurable critic $T$ and any
$N \geq 1$,*

$$I(X; Y) \geq \log N - \mathcal{L}_{\textrm{NCE}}.$$

<p align="right">(37.7.8)</p>

<a id="eq_mdl-infonce_bound" name="eq_mdl-infonce_bound"></a>

*Moreover, the right-hand side is at most $\log N$.*

**Proof.** Label the candidates $y_1 = y^+, y_2, \ldots, y_N$ and collect them
into a single random bag $V = (Y_1, \ldots, Y_N)$, where the negatives
$Y_{2:N}$ are independent of $(X, Y_1)$. The strategy is to replace $Y$ with
the bag $V$, construct a normalized conditional distribution over bags given
$X$, and invoke the Barber–Agakov bound.

*Step 1: independent negatives add no information.* By the chain rule for
mutual information ([Section 37.6](#sec_mdl-mutual-information)),
$I(X; Y_1, Y_{2:N}) = I(X; Y_1) + I(X; Y_{2:N} \mid Y_1)$. Because $Y_{2:N}$ is
independent of $(X, Y_1)$, it remains independent of $X$ given $Y_1$. The
second term is therefore $0$, giving $I(X; V) = I(X; Y)$.

*Step 2: the softmax ratio defines a normalized model.* Here is the key
calculation. Define the rescaled softmax score

$$
\gamma(x, v) = \frac{e^{T(x, y_1)}}{\frac{1}{N}\sum_{j=1}^N e^{T(x, y_j)}},
$$

which takes values in $(0, N]$. Let $p(v)$ be the distribution of a bag of $N$
independent draws from $P_Y$, including the first slot. Because all $N$ entries
are i.i.d., permuting them leaves $p(v)$ unchanged. Consequently, all $N$
ratios $e^{T(x, Y_i)} / \left(\frac{1}{N}\sum_j e^{T(x, Y_j)}\right)$ have the
same expectation under $p(v)$, and for every fixed $x$ we have

$$
\begin{aligned}
\mathbb{E}_{p(v)}\left[\gamma(x, V)\right]
&= \frac{1}{N}\sum_{i=1}^{N} \mathbb{E}_{p(v)}\left[\frac{e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] \\
&= \mathbb{E}_{p(v)}\left[\frac{\frac{1}{N}\sum_{i} e^{T(x, Y_i)}}{\frac{1}{N}\sum_{j} e^{T(x, Y_j)}}\right] = 1.
\end{aligned}
$$

Thus $q(v \mid x) = p(v)\, \gamma(x, v)$ is a valid conditional probability
distribution over bags.

*Step 3: apply Barber–Agakov to the bag.* Because $Y_1$ has marginal $P_Y$ and
is independent of $Y_{2:N}$, the marginal distribution of $V$ is also $p(v)$.
Applying the ratio form of [Eq. 37.7.3](#eq_mdl-ba_bound) to $(X, V)$ with the roles
of the two variables swapped (using the symmetry of $I$) gives

$$
I(X; V) \geq \mathbb{E}_{p(x, v)}\left[\log \frac{q(v \mid x)}{p(v)}\right]
= \mathbb{E}\left[\log \gamma(X, V)\right]
= \log N - \mathcal{L}_{\textrm{NCE}}.
$$

The final equality holds because $\log \gamma$ equals $\log N$ plus the
log-softmax probability assigned to the positive. Combining this with Step 1
proves the bound. Finally, since the softmax probability of the positive cannot
exceed $1$, we have $\mathcal{L}_{\textrm{NCE}} \geq 0$, and hence the
right-hand side is at most $\log N$. $\blacksquare$

Intuitively, picking the true partner out of $N$ candidates, even with zero
error, demonstrates at most $\log N$ nats: the information contained in a
single choice among $N$ alternatives. No critic can squeeze more information
out of that task, just as a $10$-class classifier could never certify more than
$\ln 10$ nats. Increasing $N$ raises the ceiling, which is one motivation
given for the large batches of contrastive methods such as CPC, SimCLR, and
CLIP. It is not the whole story: as we will see at the end of the section, a
tighter bound is not what makes a representation good. The loss is
minimized by any critic of the form $T^*(x, y) = \textrm{pmi}(x, y) + c(x)$,
where $c(x)$ is an arbitrary function of the anchor alone (Exercise
[Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)).

#### The Ceiling with an Exact Critic <a id="subsec_mdl-infonce-ceiling" name="subsec_mdl-infonce-ceiling"></a>

One might naturally expect that with the exact critic $T = \textrm{pmi}$,
$\hat{I}_{\textrm{NCE}}$ tracks the true $I(X; Y)$ all the way up to $\log N$
and then flattens out at a sharp corner. Substituting $T = \textrm{pmi}$ into
[Eq. 37.7.7](#eq_mdl-infonce_est) reveals a softer, and more sobering, behavior:

$$\hat{I}_{\textrm{NCE}} = I(X; Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

The estimate equals the true mutual information minus a slack term, which is
nonnegative by the proposition. We can estimate the size of this slack with a
quick back-of-the-envelope calculation. Inside the logarithm sits an average of
$N$ terms: the $N - 1$ negatives are independent of $x$, so each has mean $1$
(the second identity we checked at the start of the section), contributing
roughly $1$ to the average; meanwhile, the positive contributes
$e^{\textrm{pmi}(x, y^+)}/N$, which is roughly $e^I / N$ for a typical pair.
Replacing the random average by this typical value yields

$$\hat{I}_{\textrm{NCE}} \approx I - \log\left(1 + \frac{e^I}{N}\right) = -\log\left(e^{-I} + \frac{1}{N}\right).$$

<p align="right">(37.7.9)</p>

<a id="eq_mdl-infonce-smooth-min" name="eq_mdl-infonce-smooth-min"></a>

The right-hand side is a smooth minimum of $I$ and $\log N$. It tracks $I$
closely when $e^I \ll N$, approaches $\log N$ when $e^I \gg N$, and bends well
below both in the transition region: right at $I = \log N$, it reads
$\log N - \log 2$, falling $0.69$ nats short. Our initial guess forgot that the
positive sits inside its own denominator alongside negatives that average $1$;
the positive dominates the denominator only once $e^I$ greatly exceeds $N$.

Because replacing a heavy-tailed average with its mean is a rough heuristic, we
should check [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) empirically. For $N = 128$ and
$I = 4$, it predicts $3.6$ nats even though the ceiling $\ln 128 = 4.85$ still
looks comfortably far away. Below, we score all $N \times N$ pairs in a batch
simultaneously: row $i$ pairs anchor $x_i$ with every $y_j$, so its diagonal
entry is the positive and the $N - 1$ off-diagonal entries are its negatives.
Although the rows share candidates, the bound remains valid (Exercise
[In-batch negatives and the symmetric loss](#ex_mdl-mi-estimation-in-batch-negatives)). Let us sweep $I(X; Y)$ for
$N = 16$, $128$, and $1024$ (ceilings $2.77$, $4.85$, and $6.93$ nats) and
compare the empirical estimates against the truth.

<a id="mutual-information-log-n-ceiling" name="mutual-information-log-n-ceiling"></a>

```python
def infonce_bound(f):
    """log N minus the InfoNCE loss of an N x N score matrix f[i, j]."""
    return np.log(len(f)) + np.mean(np.diag(f) - logsumexp(f, axis=1))

def exact_scores(x, y, rho):
    """The exact critic T = pmi on all N x N pairs (x_i, y_j) of a batch."""
    return pmi_gauss(x[:, None], y[None, :], rho)

true_mi = np.array([0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7])
rhos = np.sqrt(1 - np.exp(-2 * true_mi))                 # invert mi_gauss
Ns = (16, 128, 1024)
ests = np.array([[np.mean([infonce_bound(exact_scores(*gauss_pair(rng, r, N), r))
                            for _ in range(200 if N <= 128 else 50)])
                  for r in rhos] for N in Ns])              # (N, level)
ceilings = [[np.log(N)] * len(true_mi) for N in Ns]
d2l.plot(true_mi, [*ests, true_mi, *ceilings], 'true I(X;Y) (nats)',
         'InfoNCE estimate (nats)',
         legend=[f'N = {N}' for N in Ns] + ['truth'] + [f'ln {N}' for N in Ns],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'C0:', 'C1:', 'C2:'),
         figsize=(5.5, 3), legend_loc='outside')
for I in (1, 4, 7):
    k = list(true_mi).index(I)
    print(f'I = {I}:  ' + '   '.join(f'N = {N}: {e:.2f}'
                                     for N, e in zip(Ns, ests[:, k])))
```

None of the curves has a sharp corner. Each peels away from the diagonal early
and bends smoothly toward its ceiling, with all nine printed values falling
within $0.1$ nat of [Eq. 37.7.9](#eq_mdl-infonce-smooth-min). At $I = 1$, every batch
size lands within about $0.1$ nat of the truth. By $I = 4$, a batch of $128$
reports only $3.7$ nats, and even $N = 1024$ begins to lag slightly behind. At
$I = 7$, just past its ceiling of $6.93$, $N = 1024$ reports only $6.3$.

Two exact facts explain why this happens. First, the average inside the
logarithm is at least the positive's own term $e^{\textrm{pmi}(x, y^+)}/N$, so
the slack is at least $\mathbb{E}[\textrm{pmi}(x, y^+)] - \log N = I - \log N$,
recovering the $\log N$ ceiling. Second, the slack disappears only in the limit
$N \to \infty$ (Exercise [Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)). The
hard ceiling $\log N$ is merely the crudest symptom of this finite-batch slack.

This smooth compression also makes the estimate difficult to invert. With
$N = 128$, a reading of $3.7$ corresponds to $4$ nats and a reading near $4.75$
corresponds to $7$ nats, squeezing every true value from $4$ nats to infinity
into the top $1.2$ nats of the scale.

Image classification puts these numbers in perspective. Suppose two views of an
image each determine its class among $1{,}000$ balanced categories. Because the
label is a function of either view, the data-processing inequality
([The Data-Processing Inequality](#subsec_mdl-dpi)) implies that the two views share at least the
entropy of the label, $\ln 1000 = 6.91$ nats. An InfoNCE loss with $N = 128$
candidates can never certify anything close to that, and even with $N = 1024$
the estimate reads only $6.3$ when the true shared information is $7$. Whether
two views retain enough information for fine-grained classification simply
cannot be read off such a number.

#### Exact Critics Compared <a id="subsec_mdl-exact-critics" name="subsec_mdl-exact-critics"></a>

We can now compare DV, NWJ, and InfoNCE on equal footing: batch size $N = 128$,
each given the exact optimal critic $T^* = 1 + \textrm{pmi}$ (adding a constant
leaves InfoNCE unchanged). DV and NWJ draw their independent pairs from the $N$
mismatched pairs of the batch, and the heavy-tailed behavior we noted earlier
lets us predict what will happen before running a single line of code.

A typical joint pair has pmi close to $I$. Under the product distribution
$P_X \otimes P_Y$, such a pair occurs with probability roughly $e^{-I}$, since
$p(x)\,p(y) = p(x, y)\,e^{-\textrm{pmi}}$. In other words, roughly one
mismatched pair in $e^I$ looks plausible enough to pass for a genuine pair.
Each of these *rare pairs* carries a huge weight $e^{\textrm{pmi}} \approx e^I$,
and together they account for the entire expectation $\mathbb{E}[e^{\textrm{pmi}}] = 1$.
A batch of size $N$ contains roughly $N e^{-I}$ such pairs on average: about
six at $I = 3$, two at $I = 4$, and only $0.3$ at $I = 6$.

As long as a batch contains several rare pairs, its sample average of
$e^{\textrm{pmi}}$ stays near $1$ and all three bounds should agree. Once the
expected count $N e^{-I}$ drops below $1$, most batches contain no rare pairs
at all. Call such a batch *starved*. On a starved batch, the average of
$e^{\textrm{pmi}}$ is close to zero: NWJ then reports the batch mean of $T^*$
minus almost nothing (about $I + 1$, one nat too high), while DV subtracts the
logarithm of a tiny number and overshoots by many nats.

Because NWJ is unbiased, something must balance those starved batches. That
counterweight is a *hit* batch, one that happens to contain a mismatched pair
with $e^{\textrm{pmi}} \geq N$. A single such pair adds at least $1$ to the
batch mean of $e^{\textrm{pmi}}$ and drags NWJ down by at least a nat, leaving
it near $I$ or occasionally far below. At $I = 6$, a rare pair has
$e^{\textrm{pmi}} \approx e^6 = 403 > N$, so every batch that contains one is a
hit batch. With an average of $0.3$ rare pairs per batch, roughly one batch in
four should be hit, while most of the remaining batches are starved.

InfoNCE behaves completely differently. Because it normalizes within the batch,
a convincing negative affects at most one row of the softmax. It should stay
steady right where [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) predicts, around $4.6$
nats at $I = 6$. Notice that the crossover $N e^{-I} \approx 1$ occurs at
$I \approx \ln N$. The logarithm of the batch size limits DV and NWJ just as
much as it limits InfoNCE; DV and NWJ simply hide that limit behind exploding
variance instead of a visible ceiling.

Let us test these predictions by drawing $200$ batches at each level of $I$.
Because heavy-tailed distributions distort sample means and standard
deviations, we report the median and interquartile range for each bound, along
with the sample mean for NWJ. The final two columns track the fraction of
starved batches (mean $e^{\textrm{pmi}} < 0.1$) and the fraction of hit batches
($\max e^{\textrm{pmi}} \geq N$), and the plot compares the three medians.

<a id="mutual-information-perfect-critic-bounds" name="mutual-information-perfect-critic-bounds"></a>

```python
def quartiles(a):
    """Median and quartiles of a list of batch values, as text."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return f'{med:5.2f} [{q1:5.2f}, {q3:5.2f}]'

N, true_mi = 128, np.array([0.5, 1, 2, 3, 4, 5, 6])
medians = []
# Last two columns: share of batches whose mean e^pmi over mismatched pairs
# is below 0.1, and share holding a mismatched pair with e^pmi >= N.
print(f'{"I":>3}  {"DV median [IQR]":20}  {"NWJ median [IQR]":20}  '
      f'{"NWJ mean":>8}  {"InfoNCE median [IQR]":20}  {"<0.1":>4}  {">=N":>4}')
for I in true_mi:
    rho, batches = np.sqrt(1 - np.exp(-2 * I)), []
    for _ in range(200):
        x, y = gauss_pair(rng, rho, N)
        T_joint = 1 + pmi_gauss(x, y, rho)               # T* on true pairs
        T_prod = 1 + pmi_gauss(x, np.roll(y, 1), rho)    # T* on mismatched
        e_pmi = np.exp(T_prod - 1)                       # e^pmi, mismatched
        batches.append((T_joint.mean() - (logsumexp(T_prod) - np.log(N)),  # DV
                        T_joint.mean() - e_pmi.mean(),                     # NWJ
                        infonce_bound(exact_scores(x, y, rho)),
                        e_pmi.mean() < 0.1, e_pmi.max() >= N))
    dv, nwj, nce, low, rare = np.array(batches).T
    medians.append([np.median(a) for a in (dv, nwj, nce)])
    print(f'{I:3.1f}  {quartiles(dv)}  {quartiles(nwj)}  {nwj.mean():8.2f}'
          f'  {quartiles(nce)}  {low.mean():4.0%}  {rare.mean():4.0%}')
d2l.plot(true_mi, [*np.array(medians).T, true_mi, [np.log(N)] * len(true_mi)],
         'true I(X;Y) (nats)', 'median batch value (nats)',
         legend=['DV', 'NWJ', 'InfoNCE', 'truth', 'ln N'], ylim=[0, 8],
         fmts=('C0-', 'C1-', 'C2-', 'k--', 'k:'), figsize=(5.5, 3),
         legend_loc='outside')
```

Up to $I = 3$, all three medians stay within about $0.2$ nat of the truth,
almost no batch is starved or hit, and InfoNCE displays the tightest spread.
Beyond that point, starved batches appear right on schedule: at most about one
in ten at $I = 4$, roughly a third at $I = 5$, and more than half at $I = 6$.

In the $I = 6$ row, NWJ's median climbs to about $7 = I + 1$ with its upper
quartile sitting right on top of it, meaning that half of all batches overshoot
by roughly a full nat. The quarter or so of hit batches drag the sample mean
back to within about half a nat of $6$. DV fares even worse: its median sits
several nats above the truth, and its upper quartile reaches into the tens,
sending its curve right off the top of the plot. InfoNCE, by contrast, reads a
rock-steady $4.6$ nats with an interquartile range under $0.1$.

We can also calculate NWJ's spread analytically. Its mismatched-pair term is a
batch average of $e^{\textrm{pmi}}$, whose variance is $(e^{2I} - 1)/N$. At
$I = 6$ and $N = 128$, that works out to a standard deviation of $36$ nats,
driven by extreme hit batches so rare that $200$ draws rarely contain one
(Exercise [Heavy tails of the exponentiated pmi](#ex_mdl-mi-estimation-heavy-tails)).

None of this contradicts the variational inequalities, which hold for
population expectations. Rather, it shows how variational bounds reconcile with
the distribution-free limit of [Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free).
InfoNCE cannot exceed $\log N$ (with $N$ at most the sample size), so it obeys
the logarithmic limit by construction. DV and NWJ are free to report larger
numbers, but whenever they do, their batch estimates cease to be reliable
lower bounds.

#### Training a Critic <a id="subsec_mdl-infonce-learned-critic" name="subsec_mdl-infonce-learned-critic"></a>

In real applications we do not know the true pmi, so the critic must be
learned from data. When a contrastive loss reports less than the true mutual
information, how do we tell whether the shortfall comes from an imperfect
critic or from the slack of the bound itself? To answer this, let us train a
dual-encoder critic of the exact form used by CLIP and SimCLR: two small
networks $g, h : \mathbb{R} \to \mathbb{R}^{16}$ embed $x$ and $y$, and the
critic is their inner product $T(x, y) = g(x)^\top h(y)$. Computing all
$N \times N$ scores for a batch then takes just one matrix multiplication of
the two embedding matrices, reducing $N^2$ network evaluations to $2N$. We
generate two disjoint pools of $4{,}096$ pairs at $\rho = 0.99$ (true
information $1.96$ nats), one for training and one for evaluation.

<a id="mdl-mi-estimation-training-a-critic-1" name="mdl-mi-estimation-training-a-critic-1"></a>

```python
rho, n_pool = 0.99, 4096
x_tr, y_tr = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
x_ev, y_ev = (a.astype(np.float32) for a in gauss_pair(rng, rho, n_pool))
```

Each encoder is a multilayer perceptron with two hidden layers of $64$ ReLU
units and Glorot-uniform initialization. On the resulting $N \times N$ score
matrix, the InfoNCE loss is simply standard multi-class cross-entropy where the
target class for row $i$ is $i$, the index of its diagonal positive pair.

<a id="mdl-mi-estimation-training-a-critic-2" name="mdl-mi-estimation-training-a-critic-2"></a>

```python
def encoder(d_out=16, hidden=64):
    """An MLP that embeds a scalar in d_out dimensions."""
    net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, d_out))
    for layer in net[::2]:                          # the Linear layers
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    return net

def scores(g, h, x, y):
    """All N x N critic values T(x_i, y_j) = g(x_i) . h(y_j)."""
    return g(x[:, None]) @ h(y[:, None]).T

def infonce_loss(f):
    """Cross-entropy of each row's softmax at its positive, the diagonal."""
    return torch.nn.functional.cross_entropy(f, torch.arange(len(f)))

g, h = encoder(), encoder()
```

We train for $1{,}000$ Adam steps with learning rate $10^{-3}$ on minibatches
of $N = 128$ pairs sampled from the training pool, then wrap the trained model
as `critic_np` so it accepts NumPy arrays just like `exact_scores`.

<a id="mutual-information-infonce-train" name="mutual-information-infonce-train"></a>

```python
opt = torch.optim.Adam([*g.parameters(), *h.parameters()], lr=1e-3)
N = 128
for step in range(1000):
    idx = rng.choice(n_pool, N, replace=False)
    loss = infonce_loss(scores(g, h, torch.tensor(x_tr[idx]),
                               torch.tensor(y_tr[idx])))
    opt.zero_grad()
    loss.backward()
    opt.step()

def critic_np(a, b):
    """The trained critic on NumPy inputs, as an N x N NumPy array."""
    with torch.inference_mode():
        return scores(g, h, torch.tensor(a), torch.tensor(b)).numpy()
```

To separate critic error from bound slack cleanly, we evaluate both the learned
critic and the exact critic on the *same* held-out batches. Below, we partition
the evaluation pool into disjoint batches of size $N \in \{2, 8, 32, 128\}$ and
average the InfoNCE bound across them. Notice that a critic trained at $N = 128$
can be evaluated at any other batch size, because the optimal critic
$\textrm{pmi}(x, y) + c(x)$ does not depend on $N$.

<a id="mdl-mi-estimation-training-a-critic-3" name="mdl-mi-estimation-training-a-critic-3"></a>

```python
def infonce_eval(score, x, y, N):
    """Mean InfoNCE bound over the disjoint batches of N pairs in (x, y)."""
    return np.mean([infonce_bound(score(x[i:i + N], y[i:i + N]))
                    for i in range(0, len(x), N)])

exact_np = lambda a, b: exact_scores(a, b, rho)   # the exact critic T = pmi

print('   N   ln N   learned   exact')
for N_ev in (2, 8, 32, 128):
    print(f'{N_ev:4d}  {np.log(N_ev):5.2f}  '
          f'{infonce_eval(critic_np, x_ev, y_ev, N_ev):7.2f}  '
          f'{infonce_eval(exact_np, x_ev, y_ev, N_ev):6.2f}')
print(f'true I(X;Y) = {mi_gauss(rho):.2f} nats')
```

Across every batch size, the learned critic matches the exact critic to within
a few hundredths of a nat. The remaining gap to the true $1.96$ nats therefore
belongs entirely to the bound, closing gradually as $N$ increases until both
critics reach about $1.9$ nats at $N = 128$. Look closely at $N = 8$: the
ceiling $\ln 8 = 2.08$ already sits above the true value of $1.96$, so the
shortfall of roughly $0.55$ nat is not caused by hitting the ceiling. It is the
smooth-minimum slack of the bound, which [Eq. 37.7.9](#eq_mdl-infonce-smooth-min)
predicts at about $0.6$ nat. Of course, a scalar Gaussian pair gives the critic
an easy task; in high dimensions, critic approximation error is no longer
negligible, and without a known ground truth the two sources of error cannot be
disentangled.

Contrastive systems such as SimCLR modify the critic slightly: they normalize
the embeddings $z_x$ and $z_y$ to unit length and divide their cosine
similarity by a *temperature* $\tau$, setting
$T(x, y) = \textrm{sim}(z_x, z_y)/\tau$ (Chen et al., 2020).
The temperature controls how sharply the softmax separates candidates, and it
introduces a second ceiling of its own. Because cosine similarity lies in
$[-1, 1]$, no two scores can differ by more than $2/\tau$, so a cosine critic
can never certify $2/\tau$ nats or more regardless of how large $N$ is
(Exercise [Temperature of a cosine critic](#ex_mdl-mutual-information-temperature)): that caps the bound
below $4$ nats at $\tau = 0.5$ and below $20$ nats at $\tau = 0.1$. A large
temperature can therefore bottle up the bound well before the batch size does.

In practice, which estimator should we choose? For a pair of one- or
two-dimensional variables sharing at most a few nats, nearest-neighbor counting
is the right tool: KSG landed within about $0.1$ nat of the truth in that
regime. For high-dimensional vectors, none of the estimators in this section
can accurately measure a large mutual information, so the question shifts from
*how much* information two views share to *at least how much*. InfoNCE answers
that question reliably: train it with as many negatives as memory allows and
interpret $\log N - \mathcal{L}_{\textrm{NCE}}$ strictly as a lower bound. A
reading within a nat or so of $\log N$ tells us only that the views share at
least that much, while a low reading could simply reflect a weak critic. As for
DV and NWJ, they have no sweet spot of their own: several nats below $\log N$,
where their batch estimates remain trustworthy, InfoNCE is nearly as accurate
and far steadier; higher up, their typical minibatch overshoots.

Finally, a tighter lower bound does not automatically produce a better
representation. Tschannen et al. (2020) showed that
downstream task performance correlates poorly with the tightness of the mutual
information bound being maximized: looser bounds often yield stronger
representations, and architectural choices for the encoder and critic matter at
least as much as the estimated information. Two fundamental questions thus
remain open: how to estimate large mutual information reliably in high
dimensions, and why maximizing loose variational bounds still produces such
effective representations.

### Summary <a id="summary-7" name="summary-7"></a>

From finite samples alone, mutual information can be measured directly only
when the variables are low-dimensional and the shared information is modest.
Beyond that regime, every estimator is constrained by the logarithm of the
number of outcomes it can distinguish: $\log b$ for a histogram with $b$ bins,
roughly $\log(n/m)$ for KSG nearest-neighbor counts (which saturate far below
even that ceiling in high dimensions), and $O(\log n)$ for any
distribution-free lower bound. Variational methods sidestep density estimation
by maximizing a lower bound parameterized by a decoder or a critic. InfoNCE,
the cross-entropy objective of contrastive learning, is low-variance and well
behaved, yielding roughly $-\log(e^{-I} + 1/N)$ with an exact critic and never
exceeding $\log N$ for $N$ candidates. Donsker–Varadhan and NWJ have no hard
ceiling, yet their minibatch estimates remain reliable only a couple of nats
below $\log N$. On our Gaussian benchmark, a learned dual-encoder critic
matched the exact pmi critic to within a few hundredths of a nat, confirming
that the observed gap belonged to the bound itself. Even so, the tightness of
an information bound does not by itself predict the quality of a learned
representation.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-mi-estimation-heavy-tails" name="ex_mdl-mi-estimation-heavy-tails"></a>**Heavy tails of the exponentiated pmi.** ● Let $(X, Y)$ be the Gaussian
   pair with correlation $\rho$, $I = -\tfrac{1}{2}\log(1 - \rho^2)$, and
   $Q = P_X \otimes P_Y$. Under $Q$ the mean of $e^{\textrm{pmi}}$ is $1$
   for every $\rho$, although a typical independent pair has
   $e^{\textrm{pmi}}$ near $0$ when $\rho$ is close to $1$.
    1. Show that
       $\mathbb{E}_Q[e^{2\,\textrm{pmi}}] = \int p^2/q = 1/(1 - \rho^2) = e^{2I}$,
       so that $e^{\textrm{pmi}}$ has variance $e^{2I} - 1$ under $Q$.
       *Hint:* the integrand is proportional to a Gaussian density with
       precision matrix $2\boldsymbol{\Sigma}^{-1} - \mathbf{I}$, where
       $\boldsymbol{\Sigma}$ is the covariance of the pair, and
       $\det(2\boldsymbol{\Sigma}^{-1} - \mathbf{I}) = 1$.
    1. A random permutation of a batch leaves on average one $y$ paired with
       its own $x$. Show that such a fixed point adds $e^{\textrm{pmi}}/N$ to
       the batch mean of $e^{\textrm{pmi}}$ over the permuted pairs, with
       expectation $e^{2I}/N$: $0.43$, $23$ and $1270$ at $I = 2, 4, 6$ with
       $N = 128$. Why does `np.roll` avoid this?
    1. For the NWJ critic $T^* = 1 + \textrm{pmi}$, show that the batch
       estimate has mean $I$ when the mismatched pairs are independent draws,
       and that its mismatched-pair term then has variance $(e^{2I} - 1)/N$:
       standard deviations of $0.65$, $4.8$ and $36$ nats at $I = 2, 4, 6$
       with $N = 128$. Show that the rolled pairs $(x_j, y_{j+1})$ of the cell
       give the same variance for $N \geq 3$, although neighboring terms
       share a variable. *Hint:* condition on the shared pair.

1. <a id="ex_mdl-mutual-information-ba-gaussian-decoder" name="ex_mdl-mutual-information-ba-gaussian-decoder"></a>**Barber–Agakov with a Gaussian decoder.** Take the standard bivariate
   Gaussian pair with correlation $\rho$, whose information is
   $-\tfrac{1}{2}\log(1 - \rho^2)$, and the decoders
   $q(x \mid y) = \mathcal{N}(x; a y, s^2)$ with parameters $a \in \mathbb{R}$
   and $s^2 > 0$. In the bound [Eq. 37.7.3](#eq_mdl-ba_bound), use the
   differential entropy $h(X) = \tfrac{1}{2}\log(2\pi e)$.
    1. Evaluate the right-hand side of [Eq. 37.7.3](#eq_mdl-ba_bound) as a
       function of $a$ and $s^2$. Maximize it over both parameters and show
       that the maximum is the true information.
    1. The text fixes $s^2 = 1$, which is what training with the squared
       error alone amounts to, and finds the best bound $\rho^2/2$. Show
       that its gap to the true information is
       $D_{\textrm{KL}}\big(\mathcal{N}(0, 1 - \rho^2) \,\|\, \mathcal{N}(0, 1)\big)$,
       as the proof of the proposition says it must be. How does the gap
       behave as $\rho \to 1$?
    1. Let $\hat{x}(y)$ be any predictor of $X$ with mean squared error $D$.
       Use the decoder $\mathcal{N}(x; \hat{x}(y), D)$ to show that
       $I(X; Y) \geq -\tfrac{1}{2}\log D$. What is the corresponding bound
       when $X \sim \mathcal{N}(0, v)$? Compare it with the Gaussian
       rate–distortion function $R(D) = \tfrac{1}{2}\log(v/D)$ for $D < v$
       of [Rate–Distortion](#subsec_mdl-rate-distortion), the least information any
       description of $X$ needs to reach squared error $D$.

1. <a id="ex_mdl-mutual-information-temperature" name="ex_mdl-mutual-information-temperature"></a>**Temperature of a cosine critic.** SimCLR-style systems score candidates
   with $T(x, y) = s(x, y)/\tau$, where
   $s(x, y) = \textrm{sim}(z_x, z_y) \in [-1, 1]$ is a cosine similarity and
   $\tau > 0$ is the temperature. For one anchor $x$, write
   $s_j = s(x, y_j)$, with $y_1 = y^+$ the positive, and let $\ell$ be the
   loss inside the expectation [Eq. 37.7.6](#eq_mdl-infonce_def).
    1. Show that
       $\mathcal{L}_{\textrm{NCE}} \geq \log\big(1 + (N-1)e^{-2/\tau}\big)$,
       and hence $\hat{I}_{\textrm{NCE}} < 2/\tau$ for every $N$. Evaluate
       the ceiling $\log N - \log\big(1 + (N-1)e^{-2/\tau}\big)$ for $N = 4096$
       and $\tau \in \{1, 0.5, 0.1\}$ (you should find about $2.0$, $4.0$ and
       $8.3$ nats). When does the temperature rather than the batch size
       limit the bound?
    1. Show that $\partial \ell / \partial s_j = p_j/\tau$ for every negative
       $j \geq 2$, where $p_j$ is the softmax probability of candidate $j$.
       Express $\partial \ell / \partial s_1$ through the $p_j$.
    1. Show that $\tau \ell \to \max\{0, \max_{j \geq 2} s_j - s_1\}$ as
       $\tau \to 0$, and that

       $$\ell = \log N - \frac{1}{\tau}\Big(s_1 - \frac{1}{N}\sum_{j=1}^N s_j\Big) + O(\tau^{-2}) \quad \textrm{as } \tau \to \infty.$$

       Which negatives drive the gradient in each limit
       (Wang & Liu, 2021)?

1. <a id="ex_mdl-mutual-information-entropy-bounds-samples" name="ex_mdl-mutual-information-entropy-bounds-samples"></a>**Entropy bounds from samples.** ●
   [Limits of Distribution-Free Estimation](#subsec_mdl-mi-distribution-free) states the theorem of
   McAllester & Stratos (2020) informally and proves a version of it
   for entropy; this problem sharpens and applies that proof. Draw a sample
   $S$ of $n$ i.i.d. values from a discrete distribution $p$. The *type* of
   $S$ records, for each $i \geq 1$, how many distinct values occur exactly
   $i$ times in $S$; it forgets which values these are. Let $B$ be a
   function of the type that is a lower confidence bound for every discrete
   distribution: $P_{S \sim p^n}\big(B \leq H(p)\big) \geq 0.95$ for every
   $p$. Let $\mathcal{T}_0$ be the type of a sample of $n$ distinct values.
    1. The text applies the guarantee to the uniform distribution on $n^2$
       values. Show that any integer $M \geq n^2/1.9$ serves as well, so
       that $B(\mathcal{T}_0) \leq \log M$. By how much does this improve
       on $2 \log n$?
    1. Let $p$ be uniform on $M = 2^{256}$ values. How large must $n$ be
       before $2 \log n$ reaches $H(p)$? What does this say about measuring
       the entropy of a cryptographic key from samples?

1. <a id="ex_mdl-mutual-information-optimal-critic" name="ex_mdl-mutual-information-optimal-critic"></a>**Optimal InfoNCE critic.** ● For one anchor $x$ and one bag
   $v = (y_1, \ldots, y_N)$ with $y_1 = y^+$, write
   $\ell(x, v) = -\log\big(e^{T(x, y_1)} / \sum_{j=1}^N e^{T(x, y_j)}\big)$,
   so that $\mathcal{L}_{\textrm{NCE}}$ of [Eq. 37.7.6](#eq_mdl-infonce_def) is
   its expectation.
    1. Show that replacing $T(x, y)$ by $T(x, y) + c(x)$, for any function
       $c$, leaves $\mathcal{L}_{\textrm{NCE}}$ unchanged.
    1. Shuffle the bag so that the positive sits at a uniformly random
       position $J$ and the other $N - 1$ positions hold the negatives. Show
       that

       $$P(J = i \mid x, y_1, \ldots, y_N) = \frac{e^{\textrm{pmi}(x, y_i)}}{\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}}.$$

       Use Gibbs' inequality to conclude that every critic
       $T(x, y) = \textrm{pmi}(x, y) + c(x)$ minimizes
       $\mathcal{L}_{\textrm{NCE}}$.
    1. For this critic, show that

       $$\hat{I}_{\textrm{NCE}} = I(X;Y) - \mathbb{E}\left[\log \frac{1}{N}\sum_{j=1}^N e^{\textrm{pmi}(x, y_j)}\right].$$

       Use the law of large numbers to argue that the correction tends to
       zero as $N \to \infty$ when $I(X;Y)$ is finite. Evaluate the
       correction by Monte Carlo at $\rho = 0.99$ and $N = 8$, and compare it
       with the gap between the exact-critic value (about $1.4$) and the
       truth ($1.96$) in [Training a Critic](#subsec_mdl-infonce-learned-critic).
    1. The approximation [Eq. 37.7.9](#eq_mdl-infonce-smooth-min) replaces the
       negatives' share of the average by $1$ and $\textrm{pmi}(x, y^+)$ by
       $I$. Use Jensen's inequality to show that the first replacement
       lowers the estimate and the second raises it. Which of the two wins
       in the table of [The Ceiling with an Exact Critic](#subsec_mdl-infonce-ceiling)?

1. <a id="ex_mdl-mi-estimation-in-batch-negatives" name="ex_mdl-mi-estimation-in-batch-negatives"></a>**In-batch negatives and the symmetric loss.** The cells of
   [Training a Critic](#subsec_mdl-infonce-learned-critic) score all $N \times N$ pairs
   of a batch of $N$ independent pairs $(x_i, y_i)$ and use row $i$'s
   off-diagonal entries as the negatives of anchor $x_i$.
    1. Show that each row satisfies the hypotheses of the InfoNCE
       proposition: its candidates $y_j$, $j \neq i$, are draws from $P_Y$
       that are independent of $(x_i, y_i)$. Conclude that the mean row loss
       $\mathcal{L}$ certifies $I(X; Y) \geq \log N - \mathcal{L}$ in
       expectation.
    1. The rows share candidates, so their losses are dependent. Does this
       affect the validity of the bound, the expectation of the mean row
       loss, or its variance?
    1. CLIP uses the symmetric loss, the mean of the row-wise and the
       column-wise cross-entropies. Show that it bounds $I(X; Y)$ in the same
       way, with the same ceiling $\log N$.
    1. A joint critic $T(x, y)$, a network applied to the concatenated
       pair, needs $N^2$ network evaluations for the scores of a batch,
       where the separable critic $g(x)^\top h(y)$ needs $2N$. Evaluate both
       counts for CLIP's batches of $N = 32{,}768$. A separable critic
       cannot represent every function of the pair. Show that the pmi of
       the Gaussian pair is separable with embeddings of three dimensions,
       and that two suffice for InfoNCE.

1. <a id="ex_mdl-mutual-information-negative-sampling-pmi" name="ex_mdl-mutual-information-negative-sampling-pmi"></a>**Negative sampling as shifted PMI.** ● Skip-gram with negative
   sampling, the training method of word2vec, scores a center word $w$ and
   a context word $o$ by the inner product
   $s(w, o) = \mathbf{u}_o^\top \mathbf{v}_w$ of their vectors. It learns to
   tell the pairs that occur in a corpus from pairs whose context word is
   one of $K$ noise words drawn from a distribution $P$. Let $p(w, o)$ be
   the frequency of the pair among all (center, context) pairs of the
   corpus, with marginals $p(w)$ and $p(o)$. Averaged over the corpus, the
   loss is

   $$\ell = -\sum_{w, o} p(w, o) \log \sigma\big(s(w, o)\big) - K \sum_{w} p(w) \sum_{o} P(o) \log \sigma\big(-s(w, o)\big),$$

   where $\sigma(s) = 1/(1 + e^{-s})$ is the sigmoid. Assume that the
   embeddings have enough dimensions for every score $s(w, o)$ to be chosen
   independently.
    1. Show that $\ell$ is minimized at
       $s^*(w, o) = \log \frac{p(w, o)}{p(w)\, P(o)} - \log K$, which equals
       $\textrm{pmi}(w, o) - \log K$ when $P$ is the unigram distribution
       $p(o)$ (Levy & Goldberg, 2014).
    1. word2vec draws noise words with probability proportional to their
       count raised to the power $0.75$. Show that $s^*$ then differs from
       $\textrm{pmi}(w, o) - \log K$ by a term that depends on $o$ alone.
       For which context words is this term negative? How does it act on
       pairs of rare words, such as the "sri lanka" of Exercise
       [Rare pairs and PMI](#ex_mdl-mutual-information-rare-pairs) of
       [Section 37.6](#sec_mdl-mutual-information)?
    1. Compare $s^*$ with the optimal InfoNCE critic of Exercise
       [Optimal InfoNCE critic](#ex_mdl-mutual-information-optimal-critic)b. Why does the
       binary classification of negative sampling fix the additive term that
       InfoNCE leaves free?

1. <a id="ex_mdl-mutual-information-compression-phase" name="ex_mdl-mutual-information-compression-phase"></a>[extended] **Compression phase at small scale.** ●●
   Shwartz-Ziv & Tishby (2017) studied fully connected tanh networks of
   widths 12-10-7-5-4-3-2 on the $4096$ binary input patterns of $12$ bits.
   For each hidden layer $Z$ they binned every unit's activation into $30$
   equal intervals of $[-1, 1]$ and computed $I(X;Z)$ and $I(Y;Z)$ from the
   binned values. [The Compression-Phase Debate](#subsec_mdl-compression-debate) describes the
   debate about the compression phase they reported.
    1. Let $X$ be uniform on the $4096$ patterns and let $Z_{\textrm{bin}}$
       be the binned layer of a deterministic network. Show that the binned
       estimate of $I(X;Z)$ equals $H(Z_{\textrm{bin}})$ and never exceeds
       $\ln 4096 \approx 8.32$ nats. When does it decrease during training?
    1. Fix a random vector $\mathbf{w} \in \mathbb{R}^{12}$ and let $Y = 1$
       when $\mathbf{w}^\top \mathbf{x}$ exceeds its median over the $4096$
       patterns. Train the tanh network, with a softmax over its two output
       units, by SGD with the cross-entropy loss on a random $85\%$ of the
       patterns. Plot the trajectory of every hidden layer in the
       information plane $\big(I(X;Z), I(Y;Z)\big)$ over training.
    1. Repeat (b) with ReLU hidden units, binning each unit into $30$ equal
       intervals between $0$ and its largest activation over the run.
    1. Record the fraction of tanh units with $|z| > 0.99$ during training.
       Does the decrease of the binned $I(X;Z)$ in (b) track this fraction?
       Which conclusions about compression survive the change of activation
       in (c) (Saxe et al., 2018)?

[Discussions](https://d2l.discourse.group/t/36866)

## Further Reading <a id="sec_mdl-information-theory-further-reading" name="sec_mdl-information-theory-further-reading"></a>

The main sections of this chapter stick to results that we can prove cleanly
and check on small examples. Each short note below picks up where a section
left off, covering neighboring ideas that did not make the core path. If you
are short on time, start with the three topics that show up most directly in
everyday practice: model calibration, the irreducible-loss constant in scaling
laws, and the bias--variance trade-off of mutual-information estimators.
Bits-back coding is also well worth reading simply because the trick is so
clever. Channel capacity and information geometry can easily wait, and nothing
later in the book depends on this page.

### Entropy and Losses <a id="entropy-and-losses" name="entropy-and-losses"></a>

#### Calibration after Training <a id="calibration-after-training" name="calibration-after-training"></a>

In principle, minimizing the population log-loss recovers the true conditional
class probabilities ([The Irreducible Loss](#subsec_mdl-irreducible-loss)), which are
automatically calibrated. Trained neural networks, however, rarely sit at that
optimum. As Guo et al. (2017) famously observed, modern
networks tend to err in one particular direction: they are overconfident.
One-hot training labels are a major culprit. Because they reward pushing the
winning logit infinitely far ahead of the rest
([Section 37.1](#sec_mdl-information_theory)), once a network classifies the training
set perfectly, the only way it can keep lowering the loss is to push its
logits further and further apart. Late in training, the same authors see
held-out log-loss begin to climb even while held-out classification error
stays flat: the network is overfitting its probability estimates rather than
its decisions. Temperature scaling ([Section 3.4](08_chapter_linear-classification.md#sec_classification)) fixes much
of this with a single scalar fitted on a held-out validation set. It is the
same temperature parameter used in distillation, repurposed here to soften
overconfident predictions.

How far can a post-hoc recalibration like this go? Let
$\bar{\mathbf{p}}(\mathbf{q})$ denote the actual empirical class frequencies
among all inputs for which the model outputs the probability vector
$\mathbf{q}$. Since any cross-entropy decomposes into an entropy plus a KL
divergence, applying that identity conditionally at each predicted vector
$\mathbf{q}$ splits the held-out log-loss into two pieces:

$$
\mathbb{E}\big[-\log q_y\big]
= \mathbb{E}_{\mathbf{q}}\big[D_{\textrm{KL}}\big(\bar{\mathbf{p}}(\mathbf{q}) \,\|\, \mathbf{q}\big)\big]
+ \mathbb{E}_{\mathbf{q}}\big[H\big(\bar{\mathbf{p}}(\mathbf{q})\big)\big].
$$

The first term measures miscalibration in nats: it vanishes if and only if
events actually happen as often as the model's predicted probabilities claim.
The second term is the uncertainty that still remains about the true label
even after we know the model's prediction. Any post-hoc remapping of the
predicted probabilities can drive the first term toward zero, but it can never
reduce the second. Temperature scaling is simply a one-parameter family of
such remappings, which makes it wonderfully simple, though a single scalar
cannot fix a model that is overconfident on some classes and underconfident on
others. More generally, every proper scoring rule admits an analogous
decomposition into a divergence term and an entropy term
(Gneiting & Raftery, 2007).

#### Entropy Relative to a Reference <a id="entropy-relative-to-a-reference" name="entropy-relative-to-a-reference"></a>

In [Differential Entropy](#subsec_mdl-differential-entropy), we saw an awkward quirk of
differential entropy: switching units from meters to centimeters shifts it up
by $\ln 100$. A KL divergence, by contrast, does not budge, because both
densities inside the ratio rescale by the same factor. We can give entropy the
same coordinate invariance by measuring it against a reference density $m$,
defining $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$. Ordinary
differential entropy $h$ is just the special case $m = 1$ in whatever units we
happened to pick. Because a uniform density of one per meter is not the same
measure as one per centimeter, that $\ln 100$ shift was really a hidden change
of reference. Jaynes (1968) derives this relative form as the limit of
discrete entropies on increasingly fine grids; with it, the maximum-entropy
principle takes the natural form "stay as close to the reference measure as
the constraints allow." Up to a sign, the KL penalty in a variational
autoencoder ([The Variational Information Bottleneck](#subsec_mdl-variational-bottleneck)) is an entropy of
this kind with the prior playing the role of $m$, which is why it remains
invariant under smooth reparameterizations of the latent space.

### Codes and Compression <a id="codes-and-compression" name="codes-and-compression"></a>

#### Compression without a Model <a id="compression-without-a-model" name="compression-without-a-model"></a>

Every compressor in [Section 37.2](#sec_mdl-coding-compression) relies on an explicit
probabilistic model to predict the next symbol. The Lempel–Ziv family does
away with that requirement altogether. LZ77 (Ziv & Lempel, 1977) replaces
any repeated substring with a short pointer back to an earlier occurrence,
while LZ78 (Ziv & Lempel, 1978) builds up a dictionary of phrases on the
fly as it scans the file. Remarkably, both algorithms are *universal*: for any
stationary ergodic source (roughly, one whose long-run statistics are revealed
by a single long sample), their average code length approaches the true entropy
rate as the file grows, even though nobody tells them anything about the
source in advance. In practice, however, convergence to that limit is slow. On
*The Time Machine*, `zlib` (which pairs LZ77 with Huffman coding) uses $2.84$
bits per character, whereas the simple counting model of
[A Language Model as a Compressor](#subsec_mdl-lm-compressor), which predicts each character from the
three characters before it, already gets down to $2.55$.

#### Bits-Back Coding <a id="bits-back-coding" name="bits-back-coding"></a>

A latent-variable model such as a variational autoencoder cannot directly
drive the arithmetic coder of [Arithmetic Coding](#subsec_mdl-arithmetic-coding). The
coder needs the exact marginal probability $p(x)$, whereas the model only
gives us the ELBO ([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)), a lower bound on
$\log p(x)$ built from an approximate posterior $q(z \mid x)$. Surprisingly,
that lower bound still corresponds to an achievable file length, thanks to a
clever duality: decoding a compressed stream is mathematically the same as
sampling. If you feed random bits into a decoder designed for $q(z \mid x)$,
it consumes roughly $\log_2 1/q(z \mid x)$ bits and outputs a latent sample
$z$ drawn from $q$.

*Bits-back coding* turns this observation into a practical scheme. Suppose the
sender already has a compressed file holding earlier data points; because good
compression removes redundancy, the bits at the end of that file look
indistinguishable from random coin flips. To encode a new data point $x$, the
sender borrows $\log_2 1/q(z \mid x)$ bits from the end of the file and
"decodes" them with $q(z \mid x)$ to draw a latent $z$. The sender then
encodes $x$ using $p(x \mid z)$ and $z$ using the prior $p(z)$, appending both
to the file. To unpack $x$, the receiver reverses the process: it decodes $z$
from the prior, decodes $x$ from $p(x \mid z)$, and then *re-encodes* $z$
using $q(z \mid x)$, which puts the borrowed bits right back where they came
from. Overall, the file grew by $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ bits
and shrank by $\log_2 1/q(z \mid x)$ bits, so its expected net growth under
$q$ is the negative ELBO. Because the receiver must undo the sender's
operations in last-in, first-out order, the underlying coder has to behave
like a stack. The bits-back argument itself goes back to
Wallace (1990) and Hinton & Van-Camp (1993), and
Frey & Hinton (1997) built the first working coder from it on top of
traditional arithmetic coding, which behaves like a queue instead. Asymmetric numeral systems (Duda, 2013) are naturally
stack-based, and using them Townsend et al. (2019) demonstrated
compressing MNIST with a small variational autoencoder at rates right near its
negative ELBO.

#### Description Length beyond Two-Part Codes <a id="description-length-beyond-two-part-codes" name="description-length-beyond-two-part-codes"></a>

The two-part code of [Minimum Description Length](#subsec_mdl-mdl) encodes the model parameters
explicitly at some chosen precision, which makes the total description length
sensitive to how finely we discretize the parameter space. A *prequential*
code avoids sending any parameters at all. Instead, it encodes each data point
using the model fitted to the points seen so far, just like the adaptive
counting model in [A Language Model as a Compressor](#subsec_mdl-lm-compressor), so the cost of learning
the model is absorbed directly into the data code length.
Blier & Ollivier (2018) used prequential coding to compress the training
labels of deep neural networks and obtained far shorter codes than either
two-part codes or variational codes (which apply bits-back coding to the
network weights). Even a heavily overparameterized network compresses its
labels when measured this way. Grunwald (2007) develops
both prequential codes and normalized maximum likelihood, the code that
minimizes worst-case regret relative to the best model in the class chosen in
hindsight. Pushing this compression viewpoint to its theoretical extreme leads
to Kolmogorov complexity, the length of the shortest computer program that
outputs the data, which unifies all of these ideas, though it is famously
uncomputable (Li & Vitanyi, 2019).

#### The Constant of a Scaling Law <a id="the-constant-of-a-scaling-law" name="the-constant-of-a-scaling-law"></a>

In [Section 11.6](17_chapter_transformers.md#sec_scaling-laws), the held-out loss of language models across
many scales is modeled as a constant $E$ plus two power-law terms, one
decaying with the number of parameters and the other with the number of
training tokens (Hoffmann, 2022). It is tempting to read $E$ as
the true entropy of natural text, and in the best case $E$ does correspond to
the entropy rate per token ([The Entropy Rate](#subsec_mdl-entropy-rate)), the floor
below which no expected loss can fall. In practice, however, $E$ is only a
fitted regression constant extrapolated from losses that all sit well above
it, not a direct measurement of the entropy rate. Earlier work by
Kaplan (2020) fit similar scaling curves with no additive
constant at all, an approximation that must eventually break down at large
enough scale because the loss cannot fall below the entropy floor. Keep in
mind, too, that $E$ is measured per token: constants fitted under different
tokenizers cannot be compared directly until both are converted to bits per
byte ([Bits per Byte](13_chapter_recurrent-neural-networks.md#subsec_bits-per-byte)).

### Comparing Distributions <a id="comparing-distributions" name="comparing-distributions"></a>

#### Rényi Divergences and Privacy <a id="renyi-divergences-and-privacy" name="renyi-divergences-and-privacy"></a>

How much does a randomized algorithm leak about a single training record when
we run it repeatedly? Differential privacy formalizes this leak as a
divergence between the algorithm's output distributions on two datasets that
differ in just that one record. Because differentially private SGD injects
noise at every gradient step and runs for thousands of iterations, we need a
divergence that composes cleanly across independent steps. The Rényi
divergence of order $\alpha$ (Renyi, 1961),

$$
D_\alpha(P\|Q) = \frac{1}{\alpha - 1}\log\sum_x p(x)^\alpha q(x)^{1-\alpha},
$$

has this property. Notice that the logarithm sits *outside* the sum,
whereas an f-divergence applies its convex function inside. Because the sum
factorizes over independent coordinates, the logarithm turns that product into
a sum, so $D_\alpha$ adds cleanly over independent steps, just like KL
divergence does and unlike $\chi^2$ or total variation distance. Rényi
differential privacy (Mironov, 2017) bounds $D_\alpha$ for a single noisy
step and then sums that bound over the entire training run. While KL
divergence also adds across steps, it only controls the log-density ratio
$\log(p(x)/q(x))$ on average. Because $D_\alpha$ increases monotonically with
$\alpha$, interpolating from KL divergence as $\alpha \to 1$ to the worst-case
log-ratio as $\alpha \to \infty$, choosing a larger order $\alpha$ protects
against rare, high-leakage outputs as well.
Van-Erven & Harremoes (2014) provide a thorough catalog of these limits
and inequalities, and Exercise
[Divergence functions and argument order](#ex_mdl-divergences-distances-recover-kl-reverse-kl)d of
[Section 37.3](#sec_mdl-divergences-distances) connects $D_\alpha$ to the
$\alpha$-divergences.

#### Information Geometry <a id="information-geometry" name="information-geometry"></a>

In [Section 37.3](#sec_mdl-divergences-distances), a quick Taylor expansion showed
that every smooth f-divergence between $q_{\boldsymbol\theta + \mathbf{h}}$
and $q_{\boldsymbol\theta}$ reduces, to second order, to the quadratic form
$\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$
in the Fisher information matrix. That might look like an algebraic
coincidence, yet Chentsov's theorem shows that it could not have turned out
any other way. A positive-definite quadratic form assigns a length to every
infinitesimal step $\mathbf{h}$, turning the space of distributions into a
Riemannian manifold (measuring local steps, whereas the metrics of
[Divergences and Metrics](#sec_mdl-what-is-a-divergence) measure global distances between two
distributions). For distributions on finite sets, Chentsov proved that the
Fisher information is, up to a positive constant, the *only* Riemannian metric
that remains invariant when the raw data are replaced by a sufficient
statistic (Cencov, 1982). Every f-divergence shares this invariance:
since the data can be resampled from a sufficient statistic without knowing
$\boldsymbol\theta$, the data-processing inequality of
[Data Processing](#subsec_mdl-f-div-data-processing) applies in both directions, forcing
equality. Consequently, the local quadratic approximation of any smooth
f-divergence must be a multiple of the Fisher information. Taking gradient
steps whose length is measured in this geometry yields the natural gradient,
which K-FAC approximates with one Kronecker product per layer
([Structured Preconditioners](32_chapter_mdl-optimization.md#subsec_mdl-preconditioning-ladder)), and the KL trust region of
[Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) is, to second order, a ball in this very metric.
Amari (2016) develops this geometric perspective in full, showing how
maximum likelihood and both steps of the EM algorithm
([Section 36.7](33_chapter_mdl-probability-statistics.md#sec_mdl-latent-em-elbo)) can be understood as orthogonal
projections.

#### Sinkhorn Divergences and Sliced Wasserstein <a id="sinkhorn-divergences-and-sliced-wasserstein" name="sinkhorn-divergences-and-sliced-wasserstein"></a>

Turning an optimal transport distance into a practical loss on high-dimensional
minibatches runs into two obstacles: computational cost and statistical bias.
Entropic regularization ([Entropic Regularization and Sinkhorn Iterations](#subsec_mdl-sinkhorn)) solves the
computational problem, yet it introduces a subtle bias: the regularized
transport cost from a distribution to itself is strictly nonzero, so a model
trained to minimize it tends to shrink toward a narrower distribution than the
data. The Sinkhorn divergence of Exercise
[Entropic transport and Sinkhorn divergences](#ex_mdl-divergences-distances-sinkhorn-divergences) in
[Section 37.4](#sec_mdl-test-functions-transport) fixes this by subtracting the
average of the two self-transport costs. Beyond that exercise lies the theorem
that makes it a trustworthy training objective: on a bounded domain, using the
Euclidean distance or its square as the ground cost, the Sinkhorn divergence
is nonnegative, equals zero if and only if the two distributions agree, and
converges to zero if and only if the model converges in distribution to the
data (Feydy et al., 2019).

The *sliced* Wasserstein distance takes a completely different route. If we
project two high-dimensional samples onto a single one-dimensional line,
optimal transport reduces to simply sorting the projected values
([Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport)). Averaging this one-dimensional cost
over many random directions produces the sliced Wasserstein distance
(Bonneel et al., 2015). The catch in high dimensions is that a
random direction rarely aligns with the subspace where two distributions
actually differ. To get around this, Deshpande et al. (2018)
train a discriminator to extract informative features and compute the sliced
Wasserstein distance in that learned feature space instead of raw pixels.

#### Lipschitz Critics in Wasserstein GANs <a id="lipschitz-critics-in-wasserstein-gans" name="lipschitz-critics-in-wasserstein-gans"></a>

The Kantorovich–Rubinstein dual in [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport)
optimizes over 1-Lipschitz functions, a constraint that an ordinary neural
network does not satisfy out of the box. [Section 16.2](22_chapter_generative-adversarial-networks.md#sec_gan_objectives)
compares the three main ways to enforce it (weight clipping, spectral
normalization, and gradient penalties), while [Section 16.4](22_chapter_generative-adversarial-networks.md#sec_gan_convergence)
examines gradient penalties in detail. In particular, the penalty of
Gulrajani et al. (2017) nudges the critic's gradient norm
toward one at random points interpolated between real and generated samples,
reflecting the geometric fact that an optimal critic has unit slope along the
transport rays connecting matched points (Exercise
[Optimal critics on the line](#ex_mdl-test-functions-transport-optimal-critics)d of
[Section 37.4](#sec_mdl-test-functions-transport)).

#### Stein Variational Gradient Descent <a id="stein-variational-gradient-descent" name="stein-variational-gradient-descent"></a>

Drawing samples from a distribution $Q$ known only through its score $s_Q$
ordinarily requires running a long stochastic random walk
([Section 37.5](#sec_mdl-scores)). In [The Kernel Stein Discrepancy](#sec_mdl-ksd), we saw that the kernel
Stein discrepancy measures how far a sample distribution $P$ sits from such a
model $Q$. Stein variational gradient descent (Liu & Wang, 2016) turns that
discrepancy into a deterministic algorithm that actively transports a set of
particles toward $Q$. Starting from any initial cloud of points with
distribution $P$, each particle $y$ moves in small steps along the velocity
field

$$
v(y) = \mathbb{E}_{x \sim P}\big[k(x, y)\, s_Q(x) + \nabla_x k(x, y)\big].
$$

The two terms inside the expectation play complementary roles. The first is a
kernel-weighted average of the scores near $y$, which steers particles uphill
toward regions of higher probability density. The second is a repulsive force
that pushes $y$ away from its neighbors, taking over the role of random noise
in Langevin dynamics; without it, every particle would collapse onto a single
mode. When normalized to the unit ball of the reproducing kernel Hilbert space
from [The Kernel Stein Discrepancy](#sec_mdl-ksd), this velocity field is the steepest descent
direction for $D_{\textrm{KL}}(P\|Q)$, reducing the KL divergence at rate
$\|v\| = \mathrm{KSD}(P, Q)$. Remarkably, the same Stein operator serves both
as a goodness-of-fit test and as a particle transport rule. Although the
particles still require many small steps, the updates are deterministic and
the particles spread out cooperatively, which makes the method well suited to
approximating a posterior with only a few dozen particles, such as the weights
of a small neural network in the original paper.

### Mutual Information <a id="mutual-information-2" name="mutual-information-2"></a>

#### Codes That Approach Capacity <a id="codes-that-approach-capacity" name="codes-that-approach-capacity"></a>

Shannon's channel coding theorem ([Channel Capacity](#subsec_mdl-channel-capacity))
guarantees that reliable communication is possible at every rate below channel
capacity, but his proof relies on random codebooks that take exponential time
to decode. Bridging the gap between that existence theorem and practical
hardware took decades. Low-density parity-check (LDPC) codes, decoded
efficiently by passing messages along a sparse factor graph, come remarkably
close to capacity in practice (Richardson & Urbanke, 2008). Polar codes
(Arikan, 2009) go a step further: they are the first explicit code family
provably shown to achieve capacity on symmetric binary-input channels, with
both encoding and decoding running in $O(n \log n)$ operations for block
length $n$. Modern 5G wireless standards put both families to work.

#### Learned Lossy Compression <a id="learned-lossy-compression" name="learned-lossy-compression"></a>

In [Rate–Distortion](#subsec_mdl-rate-distortion), we derived the exact rate--distortion
curve for a Gaussian source. For natural photographs, no closed-form
rate--distortion function is known, so any learned image codec represents a
practical operating point somewhere above that unknown frontier.
Balle et al. (2017) train three components jointly: an
encoder, a decoder, and an *entropy model* that defines a learned probability
distribution over the quantized latent representation. Because rounding has
zero gradient almost everywhere, they replace quantization with additive
uniform noise during training. Their objective minimizes $R + \lambda D$,
where the rate $R$ is the arithmetic-coding length of the latent under the
entropy model ([Section 37.2](#sec_mdl-coding-compression)) and $D$ is the
reconstruction distortion of the decoded image; varying $\lambda$ traces out
the codec's rate--distortion curve by selecting the point with slope
$-\lambda$. In follow-up work, Balle et al. (2018) condition
the entropy model on a second, smaller latent called a *hyperprior*, which
captures spatial variations in image complexity and substantially lowers the
bit rate at the same visual quality.

### Estimating Mutual Information <a id="estimating-mutual-information" name="estimating-mutual-information"></a>

#### Upper Bounds <a id="upper-bounds" name="upper-bounds"></a>

Every variational estimator developed in [Section 37.7](#sec_mdl-mi-estimation) is a
*lower* bound on mutual information. That is useful when you want to maximize
shared information, but it cannot certify that a learned representation keeps
*little* information about a sensitive or protected attribute it is supposed
to discard. Obtaining a genuine upper bound requires access to the conditional
density $p(z \mid x)$, which a stochastic encoder provides. The variational
information bottleneck ([The Variational Information Bottleneck](#subsec_mdl-variational-bottleneck)) is one
such upper bound, using a fixed marginal approximation $r(z)$. The contrastive
log-ratio upper bound, or CLUB (Cheng et al., 2020), removes the need
for $r(z)$ altogether: it averages $\log p(z \mid x)$ over matched pairs in a
minibatch and subtracts the average over mismatched pairs. When $p(z \mid x)$
is the true encoder density, CLUB is an upper bound in expectation. Between a
representation and a protected attribute, however, no analytic conditional
density is available, so one must fit a neural network in its place. The upper
bound then holds only if the fitted conditional is closer in KL divergence to
the true joint distribution than to the product of the marginals, a condition
that cannot be verified without the very density we were missing in the first
place.

#### Bias and Variance of the Bounds <a id="bias-and-variance-of-the-bounds" name="bias-and-variance-of-the-bounds"></a>

Even when given the exact optimal critic, variational bounds face a sharp
trade-off: NWJ is unbiased on average but suffers from high variance, whereas
InfoNCE is low-variance but capped at $\log N$
([Exact Critics Compared](#subsec_mdl-exact-critics)). Poole et al. (2019)
introduce a single mixing parameter that smoothly interpolates between the two
bounds, letting you dial along this trade-off. Worse still,
Song & Ermon (2020b) prove that the variance explosion is fundamental
rather than an artifact of any one objective: for both NWJ and
Donsker--Varadhan bounds, the estimator variance grows exponentially with the
true mutual information, even with an exact critic. Their proposed fix clips
the critic's density ratio, which tames the variance at the cost of
introducing bias. In short, every available remedy shifts error between
variance and bias rather than eliminating it.

Because ground-truth mutual information is rarely known on real data, the same
authors suggest self-consistency sanity checks that require no known answer: a
reliable estimator should remain unchanged when a deterministic function of
one variable is appended to that variable, and it should double when a single
pair $(X, Y)$ is replaced by two independent copies of itself. On image
datasets, the standard estimators they evaluate fail these basic tests. As a
practical rule of thumb, always compare a reported mutual information estimate
of several nats against the logarithm of the batch size, and trust an
estimator on your own data only after verifying that it passes these
consistency checks there.

#### Noisy Networks and the Bottleneck View <a id="noisy-networks-and-the-bottleneck-view" name="noisy-networks-and-the-bottleneck-view"></a>

The compression debate of [The Compression-Phase Debate](#subsec_mdl-compression-debate) began when
Tishby & Zaslavsky (2015) proposed plotting each layer of a neural
network against the information bottleneck frontier
([The Information Bottleneck](#sec_mdl-information-bottleneck)), which tracks the maximum $I(Y; Z)$
achievable for a given $I(X; Z)$. As we saw in that subsection, however, the
idea runs into a mathematical snag: in a deterministic network fed continuous
inputs, $I(X; Z)$ is formally infinite, leaving no finite compression curve
to track. Goldfeld et al. (2019) make the question well
posed by injecting small Gaussian noise into the hidden activations, which
renders $I(X; Z)$ finite. Under this noisy model, $I(X; Z)$ can indeed
decrease during training, and the authors trace that drop to geometric
clustering as hidden representations from the same class pull closer together.
This clustering, they argue, is what earlier binned mutual-information
estimates on deterministic networks were really picking up all along.

### General Information Theory Resources <a id="general-information-theory-resources" name="general-information-theory-resources"></a>

**Books**

- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X): the classic graduate reference that develops entropy, KL divergence (here called relative entropy), mutual information, and their chain rules from first principles, alongside source coding, channel capacity, and rate--distortion theory; accompanies [Section 37.1](#sec_mdl-information_theory), [Section 37.2](#sec_mdl-coding-compression), and [Section 37.6](#sec_mdl-mutual-information).
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/): freely available online; weaves information theory and machine learning together throughout, with chapters on symbol codes and stream codes (including arithmetic coding) that accompany [Section 37.2](#sec_mdl-coding-compression).
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908): a modern graduate text geared toward statistics and machine learning, whose treatment of f-divergences, variational representations, and data processing accompanies [Section 37.3](#sec_mdl-divergences-distances) and [Section 37.6](#sec_mdl-mutual-information); the [MIT 6.441 lecture notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) from which the book grew are freely available.
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/): covers Wasserstein distances, entropic regularization, and Sinkhorn iterations for data science, supporting the transport half of [Section 37.4](#sec_mdl-test-functions-transport); the full text is also on [arXiv](https://arxiv.org/abs/1803.00567).
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/): develops statistical learning as data compression through two-part and universal codes, expanding on [Minimum Description Length](#subsec_mdl-mdl); the core ideas are also presented in a [freely available tutorial](https://arxiv.org/abs/math/0406077).

**Courses, tutorials, and software**

- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/): an accessible course with public, student-scribed [lecture notes](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf) covering entropy, prefix codes, and typical sets, accompanying [Section 37.1](#sec_mdl-information_theory) and [Section 37.2](#sec_mdl-coding-compression).
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/): an intuitive visual introduction that builds from codeword lengths to entropy, cross-entropy, and mutual information; accompanies [Section 37.1](#sec_mdl-information_theory), [Section 37.2](#sec_mdl-coding-compression), and [Section 37.6](#sec_mdl-mutual-information).
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/): a clear walkthrough comparing the KL, Jensen--Shannon, and Wasserstein losses for generative models, paralleling [Section 37.3](#sec_mdl-divergences-distances) and [Section 37.4](#sec_mdl-test-functions-transport).
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/): an open-source Python library providing solvers for both exact optimal transport and entropically regularized Sinkhorn iterations, useful for computing the distances of [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport) on your own datasets.
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/): an accessible tutorial explaining why score functions avoid normalizing constants and how score matching fits them to data (covering [Section 37.5](#sec_mdl-scores)) before moving on to sampling and diffusion models.

**Foundational papers**

- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668): pairs an arithmetic coder with a language model's next-token probabilities, the exact idea demonstrated in [A Language Model as a Compressor](#subsec_mdl-lm-compressor).
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709): shows that any f-divergence yields an adversarial training objective via its Fenchel conjugate lower bound, as derived in [The Fenchel Conjugate and the Critic Bound](#sec_mdl-f-gan-dual).
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html): introduces the maximum mean discrepancy, its unbiased two-sample estimator, and the resulting hypothesis test from [Integral Probability Metrics and MMD](#sec_mdl-ipm-mmd).
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875): replaces the Jensen--Shannon divergence with the Wasserstein-1 distance so that gradients remain informative even when supports do not overlap; accompanies [Optimal Transport and the Wasserstein Distance](#sec_mdl-optimal-transport).
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html): fits unnormalized models by matching the gradient of the log-density to that of the data and eliminating the unknown data score via integration by parts, the two key steps of [Section 37.5](#sec_mdl-scores).
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html): tests whether a sample comes from a model known only through its score using pairwise kernel evaluations, as presented in [The Kernel Stein Discrepancy](#sec_mdl-ksd).
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057): formulates the problem of compressing $X$ while preserving information about $Y$, the framework studied in [The Information Bottleneck](#sec_mdl-information-bottleneck).
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641): estimates the mutual information of continuous variables from nearest-neighbor distances, the estimator of [The KSG Estimator](#subsec_mdl-ksg) on which scikit-learn's [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) is built.
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922): unifies the Barber--Agakov, Donsker--Varadhan, NWJ, and InfoNCE bounds in a single framework and analyzes their bias--variance trade-offs, accompanying [Variational Lower Bounds](#sec_mdl-mi-variational-bounds).
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748): introduces the InfoNCE loss as a lower bound on mutual information for self-supervised representation learning, as developed in [InfoNCE](#sec_mdl-infonce).

[Discussions](https://d2l.discourse.group/t/36867)
