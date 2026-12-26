# Probability and Statistical Learning <a id="chap_mdl-probability-statistics" name="chap_mdl-probability-statistics"></a>

## Table of Contents

- [Random Variables](#sec_mdl-random_variables)
  - [Densities](#densities)
    - [From Bins to a Density](#from-bins-to-a-density)
    - [Probability as Area](#probability-as-area)
    - [The Cumulative Distribution Function](#the-cumulative-distribution-function)
    - [Quantiles and Inverse-Transform Sampling](#quantiles-and-inverse-transform-sampling)
  - [Mean and Variance](#mean-and-variance)
    - [The Mean](#the-mean)
    - [Variance and Standard Deviation](#variance-and-standard-deviation)
  - [Tails](#tails)
    - [Markov's and Chebyshev's Inequalities](#markov-s-and-chebyshev-s-inequalities)
    - [Heavy Tails](#heavy-tails)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Joint Distributions and Transformations](#sec_mdl-joint-distributions)
  - [Joint and Conditional Densities](#joint-and-conditional-densities)
    - [Joint and Marginal Densities](#joint-and-marginal-densities)
    - [Conditional Densities and Independence](#conditional-densities-and-independence)
    - [Conditional Expectation](#subsec_mdl-conditional-expectation)
  - [Covariance and Correlation](#covariance-and-correlation)
    - [Covariance](#subsec_mdl-covariance)
    - [Correlation](#correlation)
    - [The Covariance Matrix](#the-covariance-matrix)
  - [Transformations of Random Variables](#transformations-of-random-variables)
    - [The One-Dimensional Rule](#subsec_mdl-change-of-variables)
    - [The Multivariate Rule](#the-multivariate-rule)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Distributions](#sec_mdl-distributions)
  - [Discrete Distributions](#discrete-distributions)
    - [Bernoulli](#bernoulli)
    - [Binomial](#binomial)
    - [Poisson](#poisson)
    - [Categorical and Multinomial](#categorical-and-multinomial)
  - [Continuous Distributions](#continuous-distributions)
    - [Exponential](#exponential)
    - [Uniform](#uniform)
    - [Gaussian](#subsec_mdl-gaussian-clt)
    - [Laplace](#laplace)
  - [The Multivariate Gaussian](#the-multivariate-gaussian)
    - [Contours and Eigenvectors](#subsec_mdl-mvn-contours)
    - [Linear Maps and Sampling](#subsec_mdl-mvn-linear-maps)
    - [Conditioning](#subsec_mdl-mvn-conditioning)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [The Exponential Family](#sec_mdl-exponential-family)
  - [One Form for Many Distributions](#one-form-for-many-distributions)
    - [The Bernoulli in Exponential Form](#the-bernoulli-in-exponential-form)
    - [Definition and Members](#definition-and-members)
    - [Distributions Outside the Family](#distributions-outside-the-family)
  - [Maximum Entropy](#subsec_mdl-max-entropy-derivation)
    - [Entropy and a Loaded Die](#entropy-and-a-loaded-die)
    - [The Maximum-Entropy Proposition](#the-maximum-entropy-proposition)
  - [The Log-Partition Function](#the-log-partition-function)
    - [The Moment Property](#the-moment-property)
    - [Maximum Likelihood as Moment Matching](#subsec_mdl-moment-matching)
    - [Generalized Linear Models](#subsec_mdl-glm)
  - [Origins of the Softmax](#subsec_mdl-softmax-origins)
    - [Noisy Choices and Gumbel Noise](#noisy-choices-and-gumbel-noise)
    - [Temperature and the Boltzmann Distribution](#temperature-and-the-boltzmann-distribution)
    - [The Categorical as an Exponential Family](#the-categorical-as-an-exponential-family)
  - [Conjugate Priors](#conjugate-priors)
    - [The Beta Prior on a Coin](#the-beta-prior-on-a-coin)
    - [Conjugacy for Every Exponential Family](#conjugacy-for-every-exponential-family)
    - [Gamma–Poisson and Dirichlet–Multinomial](#subsec_mdl-other-conjugate-pairs)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Statistics](#sec_mdl-statistics)
  - [Estimators and Their Sampling Distribution](#estimators-and-their-sampling-distribution)
    - [Estimators and the Sample Proportion](#estimators-and-the-sample-proportion)
    - [Bias and Variance](#bias-and-variance)
    - [The Sample Variance](#the-sample-variance)
    - [The Bias–Variance Decomposition](#subsec_mdl-bias-variance-decomposition)
    - [The Shrunk Mean and the Trade-off](#the-shrunk-mean-and-the-trade-off)
    - [Consistency and Efficiency](#consistency-and-efficiency)
    - [Monte Carlo Estimation](#subsec_mdl-monte-carlo)
  - [Hypothesis Testing](#hypothesis-testing)
    - [Comparison of Two Models](#comparison-of-two-models)
    - [The Permutation Test](#subsec_mdl-permutation-test)
    - [The $z$-Test](#the-z-test)
    - [Two Kinds of Error and Power](#subsec_mdl-power)
    - [Sample Size](#sample-size)
    - [Paired Comparisons](#subsec_mdl-paired-comparisons)
    - [Multiple Testing](#multiple-testing)
  - [Confidence Intervals](#subsec_mdl-confidence-intervals)
    - [Definition and Interpretation](#definition-and-interpretation)
    - [The Gaussian Interval](#the-gaussian-interval)
    - [Tests and Intervals](#tests-and-intervals)
    - [The Delta Method](#subsec_mdl-delta-method)
  - [The Bootstrap](#subsec_mdl-bootstrap)
    - [The Plug-in Principle](#the-plug-in-principle)
    - [Bootstrap Standard Errors](#bootstrap-standard-errors)
    - [Failures of the Bootstrap](#failures-of-the-bootstrap)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Maximum Likelihood](#sec_mdl-maximum_likelihood)
  - [The Maximum Likelihood Principle](#the-maximum-likelihood-principle)
    - [The Coin](#the-coin)
    - [The Negative Log-Likelihood](#subsec_mdl-nll)
  - [Losses as Negative Log-Likelihoods](#losses-as-negative-log-likelihoods)
    - [Cross-Entropy and the Entropy Floor](#subsec_mdl-nll-crossentropy)
    - [Densities](#subsec_mdl-mle-densities)
    - [Gaussian Noise and Squared Error](#subsec_mdl-gaussian-mse)
  - [Accuracy of the Maximum Likelihood Estimate](#subsec_mdl-mle-estimator-theory)
    - [The Score and Fisher Information](#the-score-and-fisher-information)
    - [The Error Bar of the Coin](#subsec_mdl-coin-error-bar)
    - [Consistency and Asymptotic Normality](#consistency-and-asymptotic-normality)
    - [The Cramér--Rao Bound](#subsec_mdl-cramer-rao)
    - [Limits of the Theory](#subsec_mdl-mle-limits)
  - [MAP Estimation and Regularization](#subsec_mdl-map)
    - [Gaussian Prior and Weight Decay](#subsec_mdl-gaussian-prior-weight-decay)
    - [Beta Prior and Pseudo-Counts](#subsec_mdl-beta-map)
    - [Posterior Mode and Posterior Distribution](#subsec_mdl-map-vs-posterior)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Latent Variables, EM, and the ELBO](#sec_mdl-latent-em-elbo)
  - [Mixture Models](#mixture-models)
  - [The Evidence Lower Bound](#the-evidence-lower-bound)
  - [Expectation--Maximization](#expectation-maximization)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Bayesian Computation](#sec_mdl-bayesian-computation)
  - [The Posterior of Bayesian Logistic Regression](#sec_mdl-bayes-target)
    - [The Model and Its Unnormalized Posterior](#the-model-and-its-unnormalized-posterior)
    - [The Gradient and the Hessian](#the-gradient-and-the-hessian)
    - [The Posterior Mode and the Laplace Approximation](#subsec_mdl-bayes-laplace)
    - [A Grid Reference](#a-grid-reference)
    - [The Plug-in and the Posterior Predictive](#the-plug-in-and-the-posterior-predictive)
  - [Rejection and Importance Sampling](#sec_mdl-bayes-importance)
    - [Rejection Sampling](#subsec_mdl-bayes-rejection)
    - [Importance Weights](#importance-weights)
    - [The Effective Sample Size](#the-effective-sample-size)
    - [Proposals for the Logistic Posterior](#proposals-for-the-logistic-posterior)
  - [Markov Chain Monte Carlo](#sec_mdl-bayes-mcmc)
    - [The Metropolis Rule](#the-metropolis-rule)
    - [Detailed Balance and Stationarity](#detailed-balance-and-stationarity)
    - [Diagnostics for Markov Chain Mixing](#subsec_mdl-bayes-mcmc-diagnostics)
    - [Proposal Scale and Mixing Failures](#proposal-scale-and-mixing-failures)
  - [Variational Inference](#sec_mdl-bayes-approximations)
    - [The Evidence Lower Bound](#the-evidence-lower-bound-2)
    - [The Direction of the KL Divergence](#the-direction-of-the-kl-divergence)
    - [A Mean-Field Gaussian Fit](#a-mean-field-gaussian-fit)
  - [Comparison of the Methods](#sec_mdl-bayes-decision-map)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Concentration Inequalities](#sec_mdl-concentration-generalization)
  - [Exponential Tail Bounds](#exponential-tail-bounds)
    - [Chebyshev's Rate](#chebyshev-s-rate)
    - [The Chernoff Method](#the-chernoff-method)
    - [The Fair Coin](#the-fair-coin)
    - [Hoeffding's Lemma and Hoeffding's Inequality](#hoeffding-s-lemma-and-hoeffding-s-inequality)
    - [The Fair Coin in Numbers](#subsec_mdl-tail-bounds-numerical)
    - [Sub-Gaussian and Sub-Exponential Variables](#sub-gaussian-and-sub-exponential-variables)
  - [Probability in High Dimension](#probability-in-high-dimension)
    - [The Thin Shell](#subsec_mdl-thin-shell)
    - [Near-Orthogonality of Random Directions](#near-orthogonality-of-random-directions)
    - [The Thin Shell in Numbers](#subsec_mdl-measuring-shell)
    - [Consequences for Deep Learning](#subsec_mdl-concentration-dl)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Uniform Convergence and Generalization](#sec_mdl-generalization-bounds)
  - [Uniform Convergence](#uniform-convergence)
    - [The Best of Many Coins](#subsec_mdl-best-of-many-coins)
    - [Finite Classes and the Union Bound](#subsec_mdl-finite-class)
  - [Rademacher Complexity](#rademacher-complexity)
    - [Correlation with Random Signs](#subsec_mdl-rademacher-definition)
    - [The Uniform Convergence Theorem](#subsec_mdl-rademacher-theorem)
    - [The Linear Class](#subsec_mdl-linear-class)
    - [Rademacher Complexity in Numbers](#subsec_mdl-coin-flips-code)
  - [Interpolation and Double Descent](#interpolation-and-double-descent)
    - [The Minimum-Norm Interpolant](#subsec_mdl-min-norm-interpolant)
    - [A Double-Descent Sweep](#subsec_mdl-double-descent-example)
    - [Benign Overfitting](#subsec_mdl-benign-overfitting)
  - [Summary](#summary-10)
  - [Exercises](#exercises-10)
- [Naive Bayes](#sec_mdl-naive_bayes)
  - [Bayes' Rule for Classification](#bayes-rule-for-classification)
    - [The Generative Route](#the-generative-route)
    - [The Naive Assumption](#the-naive-assumption)
    - [A Two-Word Spam Filter](#a-two-word-spam-filter)
  - [Learning by Counting](#learning-by-counting)
    - [Maximum Likelihood and Smoothing](#maximum-likelihood-and-smoothing)
    - [Scores in Log Space](#scores-in-log-space)
    - [Linear Decision Boundaries](#linear-decision-boundaries)
  - [Fashion-MNIST by Counting](#fashion-mnist-by-counting)
    - [Binary Pixels](#binary-pixels)
    - [Templates and Samples](#templates-and-samples)
    - [Checking the Assumption](#checking-the-assumption)
    - [Test Accuracy](#test-accuracy)
  - [Evaluating the Classifier](#evaluating-the-classifier)
    - [Error Bars](#error-bars)
    - [Confusions and Weights](#confusions-and-weights)
    - [Calibration](#calibration)
  - [Summary](#summary-11)
  - [Exercises](#exercises-11)
- [Further Reading](#sec_mdl-probability-statistics-further-reading)
  - [Probability Models](#probability-models)
    - [Distributions Without Atoms or Densities](#distributions-without-atoms-or-densities)
    - [Heavy Tails and Stable Laws](#heavy-tails-and-stable-laws)
    - [Choice Models and Irrelevant Alternatives](#choice-models-and-irrelevant-alternatives)
  - [Estimation and Testing](#estimation-and-testing)
    - [Better Bootstrap Intervals](#better-bootstrap-intervals)
    - [Conformal Prediction](#conformal-prediction)
    - [Confidence Sequences](#confidence-sequences)
  - [Computing with Posteriors](#computing-with-posteriors)
    - [Gibbs Sampling and Hamiltonian Monte Carlo](#gibbs-sampling-and-hamiltonian-monte-carlo)
    - [Posteriors of Neural Networks](#posteriors-of-neural-networks)
  - [Concentration and Learning Theory](#concentration-and-learning-theory)
    - [Bounded Differences and Lipschitz Functions](#bounded-differences-and-lipschitz-functions)
    - [VC Dimension and Covering Numbers](#vc-dimension-and-covering-numbers)
    - [PAC-Bayes Bounds](#pac-bayes-bounds)
    - [Algorithmic Stability](#algorithmic-stability)
  - [Classifiers from Counts](#classifiers-from-counts)
    - [Calibration Beyond One Temperature](#calibration-beyond-one-temperature)
    - [Semi-Supervised Naive Bayes](#semi-supervised-naive-bayes)
  - [General Probability and Statistics Resources](#general-probability-and-statistics-resources)

Throughout the main text, we train regression models with squared error and
classifiers with cross-entropy ([Section 2.1](07_chapter_linear-regression.md#sec_linear_regression),
[Section 3.1](08_chapter_linear-classification.md#sec_softmax)), report accuracies on finite test sets, and pick models
by comparing validation scores ([Section 2.6](07_chapter_linear-regression.md#sec_generalization_basics)). Every
one of those steps draws an inference from a finite sample. Consider a coin
that lands heads $9$ times in $13$ flips: its empirical bias is
$9/13 \approx 0.69$, yet a fair coin produces at least nine heads more than
one time in eight. A test accuracy is that same coin flipped once per test
example, and this chapter develops the mathematics that explains when finite
samples support reliable conclusions and when they mislead us.

Sorting out sample uncertainty rests on four distinct ideas: a *distribution*
describing how outcomes vary; an *estimator* mapping a sample to a number,
whose spread across hypothetical samples differs from a *posterior*
conditioned on the single sample in front of us; and a *generalization bound*
certifying when low error on a finite sample guarantees low error on fresh
data.

We take these four ideas in order. First, we establish continuous densities
([Section 36.1](#sec_mdl-random_variables)), joint distributions and Jacobian
transformations ([Section 36.2](#sec_mdl-joint-distributions)), the standard named
distributions ([Section 36.3](#sec_mdl-distributions)), and their unification in the
exponential family ([Section 36.4](#sec_mdl-exponential-family)), which explains why
linear, logistic, and softmax regression all share the gradient "prediction
minus observation." Next, [Section 36.5](#sec_mdl-statistics) develops error bars,
hypothesis tests, confidence intervals, and the bootstrap, while
[Section 36.6](#sec_mdl-maximum_likelihood) derives our training losses from maximum
likelihood and links parameter variance to Fisher curvature. Hidden variables
motivate the evidence lower bound and expectation--maximization
([Section 36.7](#sec_mdl-latent-em-elbo)), followed by Laplace, Monte Carlo, Markov
chain Monte Carlo, and variational approximations when posteriors lack closed
forms ([Section 36.8](#sec_mdl-bayesian-computation)). Finally,
[Section 36.9](#sec_mdl-concentration-generalization) proves finite-sample tail
bounds and high-dimensional shell concentration,
[Section 36.10](#sec_mdl-generalization-bounds) extends them to post-selection uniform
convergence ([Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization)), and
[Section 36.11](#sec_mdl-naive_bayes) puts distributions, smoothing, and calibration to
work on image classification.

Readers familiar with [Section 1.6](06_chapter_preliminaries.md#sec_prob) can skim the opening moment algebra,
and [Section 36.8](#sec_mdl-bayesian-computation) and [Section 36.11](#sec_mdl-naive_bayes)
can be skipped on a first pass without breaking later dependencies. Full
entropy and divergence theory continues in
[Chapter 37](34_chapter_mdl-information-theory.md#chap_mdl-information-theory), while measure theory, time series, and
nonparametric extensions are surveyed in
[Further Reading](#sec_mdl-probability-statistics-further-reading).

## Random Variables <a id="sec_mdl-random_variables" name="sec_mdl-random_variables"></a>

In [Section 1.6](06_chapter_preliminaries.md#sec_prob), we built probability by counting. A die has six faces, a
label belongs to one of ten classes, and the probability of an event is simply
the sum of the probabilities of its outcomes. Most of the numbers a neural
network works with are not like that. A pixel intensity, a weight drawn at
initialization, or the Gaussian noise that a diffusion model adds to an image
can each take any value in an interval, and there are far too many values to
list one by one. What, then, is the probability of a single one of them?

Think of a dart thrown at a round board so carelessly that it is equally
likely to land anywhere on the board, and suppose it comes to rest at half the
radius from the center. Asked how likely that was, we would round the
distance (say, to between $0.45$ and $0.55$ radii), which happens about one time
in ten. Asking for one more digit of precision makes the probability ten times
smaller, and another digit makes it ten times smaller again. With infinitely
many digits, the probability is zero, and yet the dart clearly landed
somewhere.

The way out is to stop asking for the probability of a single point and ask
instead how fast probability accumulates near it. Each time we narrow the
interval tenfold, its probability drops tenfold, so the ratio of probability
to width stays constant. This probability per unit length is the *density*.
With it, every tool of discrete probability carries over to quantities that
vary continuously, with sums replaced by integrals.

Some of what follows revisits [Section 1.6](06_chapter_preliminaries.md#sec_prob), now extended to continuous
variables and backed by proofs: we already motivated the mean and variance
there, so we move straight to their continuous forms and algebra. Alongside
them, we introduce the density itself, a general method for drawing samples
from the cumulative distribution function, the tail bounds of Markov and
Chebyshev, and a bell-shaped density whose tails are so heavy that both bounds
fail. If you carry only two results out of this section, make them the
relationship between the density and the cumulative distribution function
[Eq. 36.1.4](#eq_mdl-cdf_deriv) and Markov's inequality [Eq. 36.1.12](#eq_mdl-markov), from
which the rest of this chapter's tail bounds descend. We follow the dart
throughout, focusing on a single number, its distance from the center, and
leave its two coordinates and transformations of densities for
[Section 36.2](#sec_mdl-joint-distributions).

<a id="random-variables-imports" name="random-variables-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Densities <a id="densities" name="densities"></a>

We develop the idea of a density in three steps: first at a single point, as
the limit of ever narrower bins; next over an interval, as an area under a
curve; and finally through the function that accumulates that area, which also
gives us a practical way to draw random samples.

#### From Bins to a Density <a id="from-bins-to-a-density" name="from-bins-to-a-density"></a>

To make "probability per unit length" precise, we first need the probability
that the dart lands within a given range of distances. Let $R$ be the dart's
distance from the center of a board of radius $1$. The dart lands within
distance $r$ of the center whenever it hits the disk of radius $r$. Because
every part of the board is equally likely, this probability is simply that
disk's share of the board's area:

$$
P(R\le r)=\frac{\pi r^2}{\pi}=r^2,\qquad 0\le r\le 1.
$$

Half the radius holds only a quarter of the probability, because it holds only
a quarter of the area. A bin of width $\epsilon$ centered at $0.5$ therefore
has probability $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$, which
produces the numbers from our opening example:

| bin | width $\epsilon$ | probability | probability $/\ \epsilon$ |
|:--|--:|--:|--:|
| $[0.45, 0.55]$ | $0.1$ | $0.1$ | $1$ |
| $[0.495, 0.505]$ | $0.01$ | $0.01$ | $1$ |
| $[0.4995, 0.5005]$ | $0.001$ | $0.001$ | $1$ |

Each tenfold narrowing divides the probability by ten, leaving the ratio
unchanged. That limiting ratio is the quantity we want to name. The
*probability density* of a random variable $X$ at $x$ is the probability per
unit length near $x$,

$$
p(x)=\lim_{\epsilon\downarrow0}\frac{P(x\le X<x+\epsilon)}{\epsilon},
$$

wherever this limit exists. Equivalently, for a short interval, the
probability is approximately its length times the density,

$$P(x\leq X<x+\epsilon)\approx\epsilon\, p(x),$$

<p align="right">(36.1.1)</p>

<a id="eq_mdl-pdf_def" name="eq_mdl-pdf_def"></a>

with an error that shrinks faster than $\epsilon$. This describes the density
one point at a time, which is all we need for now; we give the formal
definition in terms of intervals in the next subsection. For our dart at any
distance $r$ in $(0,1)$, the interval $[r,r+\epsilon)$ has probability
$(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$. Dividing by the width $\epsilon$
gives $2r+\epsilon$, and letting $\epsilon\to 0$ yields

$$p(r)=2r,\qquad 0\le r\le 1.$$

The density grows linearly from the center to the rim, mirroring the
circumference of the circle at radius $r$: there is simply more board farther
out. At $r=0.5$ the density equals $1$, matching the ratio in the table above.

Notice that a density is not a probability. At $r=0.9$, the dart's density is
$1.8$, and a variable that is equally likely to land anywhere in $[0,0.1]$ has
density $10$ on that interval, since it packs a total probability of $1$ into
a length of $0.1$. A density can take any non-negative value, though it can
exceed $10$ only on a set of total length less than $1/10$, or else the
probability of that set would exceed $1$. Think of a density as a rate, much
like speed. A car's speed tells you how fast distance accumulates, not how far
the car has traveled. In the same way, a density of $1.8$ at $r=0.9$ tells you
how fast probability accumulates as $r$ increases past $0.9$, not how much
probability sits at the point $0.9$ itself.

Because a single point has zero length, it also carries zero probability. For
every $\epsilon>0$, the point $x$ lies inside $[x,x+\epsilon)$, so $P(X=x)$ is
at most about $\epsilon\,p(x)$, which vanishes as $\epsilon$ shrinks to zero.
Thus, for any random variable with a density,

$$P(X=x)=0\qquad\textrm{for every } x.$$

This resolves our opening puzzle: the dart lands at distance $0.5$ with
probability zero, just as it does at every other exact distance, and yet it
must land somewhere. In continuous probability, an event of probability zero
is not impossible.

A single point that does carry positive probability is called an *atom*. A
variable with a density has no atoms, whereas a discrete variable such as a
die roll consists entirely of atoms. Some variables have both. For example,
the output of a ReLU unit fed a standard normal input equals $0$ with
probability $\tfrac12$ (an atom) and spreads the remaining half of its
probability over $(0,\infty)$ with a density (Exercise
[Rectified Gaussian](#ex_mdl-random-variables-rectified-gaussian) works out the details).

The table above came from an exact area formula, but a simulation needs no
formula at all. To throw darts uniformly at the circular board, a computer can
throw them uniformly at the surrounding square $[-1,1]^2$ and keep only those
that land inside the circle, which leaves every part of the board equally
likely. Below, we count the fraction of darts falling in each of our three
bins and divide by the bin width.

<a id="random-variables-density-to-probability" name="random-variables-density-to-probability"></a>

```python
rng = np.random.default_rng()
xy = rng.uniform(-1, 1, size=(4 * 10**6, 2))           # darts on the square
on_board = (xy**2).sum(axis=1) <= 1                    # keep those on the board
r_dart = np.linalg.norm(xy[on_board], axis=1)          # distances R
for width in [0.1, 0.01, 0.001]:
    prob = np.mean(np.abs(r_dart - 0.5) <= width / 2)  # fraction in the bin
    print(f'width {width:<5}  probability {prob:.5f}  ratio {prob / width:.3f}')
```

As expected, each tenfold narrowing reduces the fraction tenfold while keeping
the ratio close to $1=p(0.5)$. What the exact table hid, however, is how noisy
a very narrow bin becomes in practice. Roughly $3.1$ million of the four
million darts land on the board, and only about $3{,}000$ of those fall into
the bin of width $0.001$, so the final ratio fluctuates by a few percent from
run to run.

#### Probability as Area <a id="probability-as-area" name="probability-as-area"></a>

So far we have read the density off from the probabilities of tiny intervals.
Now let us reverse the direction: given a density, how do we find the
probability of a full interval? Partition the real line into bins
$[\epsilon i,\epsilon(i+1))$ of width $\epsilon$. By [Eq. 36.1.1](#eq_mdl-pdf_def),
each bin has probability roughly $\epsilon\,p(\epsilon i)$, and because the
bins are disjoint, their probabilities add. Summing widths times heights forms
a Riemann sum, which approaches the area under the curve, namely the integral
([Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus)), as $\epsilon$ shrinks to zero. Since
$X$ must take some real value, all bins together have probability one:

$$
1=P(X\in\mathbb{R})\approx\sum_i \epsilon\, p(\epsilon i)
\;\xrightarrow[\epsilon\to0]{}\; \int_{-\infty}^{\infty} p(x)\,dx .
$$

Summing only the bins between $a$ and $b$ suggests that the probability of an
interval is simply the area under the density above it. Strictly speaking,
this argument is motivation rather than a proof: there are roughly
$1/\epsilon$ bins, and their individual errors, each small compared with
$\epsilon$, sum to a negligible total only if they shrink uniformly across
$x$. To put things on solid footing, we turn this area formula into our formal
definition.

**Definition.** A random variable $X$ *has the density* $p$ when $p\ge0$ and,
for all $a<b$,

$$P(X\in(a, b]) = \int_{a}^{b} p(x)\,dx.$$

<p align="right">(36.1.2)</p>

<a id="eq_mdl-pdf_int_int" name="eq_mdl-pdf_int_int"></a>

Letting $a\to-\infty$ and $b\to\infty$ confirms that the total area under any
density is $1$. In fact, these two conditions, non-negativity ($p\ge 0$) and
unit total area, are all a function needs to qualify as a valid density.
[Figure: A probability density $p(x)$](#fig_mdl-prob-pdf-area) illustrates this definition for a density with
two peaks. Our dart passes the test as well: for $0\le a<b\le 1$, the integral
$\int_a^b 2r\,dr=b^2-a^2$ recovers the area-based probability $P(a<R\le b)$,
confirming that $2r$ is indeed its density. In particular, the probability of
landing in the outer half of the radius is $\int_{0.5}^1 2r\,dr=1-0.25=0.75$:
fully three quarters of the board lies more than half the radius from the
center.

![A probability density $p(x)$. The total area under the curve is $1$; the probability that $X$ lands in the interval from $a$ to $b$ is the area of the shaded slab above it, $\int_a^b p(x)\,dx$. The density itself is not a probability (it may exceed $1$); only its integral over an interval is.](img/mdl-prob-pdf-area.svg)

<a id="fig_mdl-prob-pdf-area" name="fig_mdl-prob-pdf-area"></a>

#### The Cumulative Distribution Function <a id="the-cumulative-distribution-function" name="the-cumulative-distribution-function"></a>

Often it is convenient to work with a function whose values are genuine
probabilities, and one that handles discrete and continuous variables alike.
The *cumulative distribution function* (c.d.f.) of $X$ gives the probability
that $X$ lands at or below $x$. When $X$ has a density, this is simply the
area under the density to the left of $x$:

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(t)\,dt.
$$

<p align="right">(36.1.3)</p>

<a id="eq_mdl-cdf_def" name="eq_mdl-cdf_def"></a>

In other words, $F$ sweeps across the real line from left to right,
accumulating probability as it goes. It starts at $0$ as $x\to-\infty$ and
rises to $1$ as $x\to\infty$. It can never decrease, because the non-negative
density $p$ only adds area, and whenever $X$ has a density, $F$ is continuous.
For our dart, we computed it at the very beginning: $F(r)=0$ for $r<0$,
$F(r)=r^2$ for $0\le r\le 1$, and $F(r)=1$ for $r>1$. That function is where we
started, and the density $2r$ came directly from it.

Unlike a density, the c.d.f. is defined for every random variable. A fair coin
that reports $0$ or $1$ has

$$
F(x) = \begin{cases}
0 & x < 0, \\
\tfrac12 & 0 \le x < 1, \\
1 & x \ge 1,
\end{cases}
$$

which is a *staircase* that jumps upward by the probability of each atom.
Because $F(x)=P(X\le x)$ includes any atom sitting right at $x$, the function
takes the upper value at every jump. More generally, every c.d.f. is
*right-continuous*, meaning $\lim_{y\downarrow x}F(y)=F(x)$. A mixed variable
combines both behaviors: the ReLU output mentioned earlier has a c.d.f. that
is $0$ for $x<0$, jumps to $\tfrac12$ at $x=0$, and then climbs smoothly
toward $1$. A single function therefore unifies discrete, continuous, and
mixed random variables; [Figure: Three cumulative distribution functions](#fig_mdl-prob-cdf-types) shows one of each.

![Three cumulative distribution functions. (a) The dart's distance from the center: $F(r)=r^2$ rises continuously from $0$ to $1$. (b) A fair coin reporting $0$ or $1$: a staircase that jumps by $\tfrac12$ at each atom and takes the upper value there (filled dots). (c) The ReLU of a standard Gaussian: $F$ is $0$ for $x<0$, jumps to $\tfrac12$ at $x=0$, and from there follows the Gaussian c.d.f. $\Phi(x)$.](img/mdl-prob-cdf-types.svg)

<a id="fig_mdl-prob-cdf-types" name="fig_mdl-prob-cdf-types"></a>

When a density exists, the c.d.f. and the density carry the same information:
integrating $p$ produces $F$, and differentiating $F$ recovers $p$. This
brings back our opening limit of shrinking bins, now established as a theorem.

**Proposition (density is the derivative of the c.d.f.).** *If $X$ has a
density $p$ that is continuous at $x$, then $F$ is differentiable at $x$ and*

$$
F'(x) = p(x).
$$

<p align="right">(36.1.4)</p>

<a id="eq_mdl-cdf_deriv" name="eq_mdl-cdf_deriv"></a>

*In particular, the probability per unit length
$P(x\le X<x+\epsilon)/\epsilon$ tends to $p(x)$ as $\epsilon\downarrow0$.*

**Proof.** By [Eq. 36.1.3](#eq_mdl-cdf_def), $F$ is the area-so-far function of $p$.
The fundamental theorem of calculus says that the derivative of an area-so-far
function is the integrand at every point where the integrand is continuous
([Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus)). For the second statement, the single
point $x$ has probability at most $\int_{x-\delta}^{x}p(t)\,dt$ for every
$\delta>0$, and these integrals tend to zero with $\delta$. Including or
excluding an endpoint therefore changes nothing, so
$P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$, and the ratio is simply a
difference quotient of $F$. $\blacksquare$

For the dart, $F'(r)=2r$ on $(0,1)$, recovering the density we found from the
bins. [Figure: Left: a density $p$ with the area over the interval from $a$ to $b$…](#fig_mdl-prob-pdf-cdf) places the two functions side by side:
the shaded area $\int_a^b p$ on the left equals the vertical rise $F(b)-F(a)$
on the right.

![Left: a density $p$ with the area over the interval from $a$ to $b$ shaded. Right: the matching c.d.f. $F(x)=\int_{-\infty}^x p$, an increasing curve from $0$ to $1$; the rise $F(b)-F(a)$ equals the shaded area on the left. The density is the slope of the c.d.f. $\left(F'=p\right)$ and the c.d.f. is the accumulated area under the density.](img/mdl-prob-pdf-cdf.svg)

<a id="fig_mdl-prob-pdf-cdf" name="fig_mdl-prob-pdf-cdf"></a>

#### Quantiles and Inverse-Transform Sampling <a id="quantiles-and-inverse-transform-sampling" name="quantiles-and-inverse-transform-sampling"></a>

Computers give us ready access to random numbers that are equally likely to
fall anywhere between $0$ and $1$. To simulate the dart, or any other
continuous distribution, we need a way to turn those uniform draws into
samples from our target distribution.

Our building block is the simplest density of all. A random variable $U$ is
*uniform on $[0,1]$* if its density is $1$ on $[0,1]$ and $0$ elsewhere. Every
subinterval of $[0,1]$ then has probability equal to its length, and the
c.d.f. is simply $F_U(u)=u$ for $0\le u\le 1$.

The c.d.f. maps a value $x$ to a probability level $u$. Reversing that map,
asking for the value below which a given fraction $u$ of the probability lies,
yields the *quantile function*. Whenever $F$ is continuous and strictly
increasing on the interval $I$ where $0<F<1$, it maps $I$ one-to-one onto
$(0,1)$, and its inverse $F^{-1}:(0,1)\to I$ is the quantile function. Its
values at $u=0.25, 0.5, 0.75$ are the *quartiles*, with the middle quartile
$F^{-1}(0.5)$ called the *median*. For our dart, $F(r)=r^2$ inverts to
$F^{-1}(u)=\sqrt{u}$, giving quartiles of $0.5$, $0.707$, and $0.866$. Notice
that the median dart lands at $0.707$, well past half the radius, because
three quarters of the board lies beyond $0.5$.

Remarkably, the quantile function is also a universal sampler.

**Proposition (inverse-transform sampling).** *Let $F$ be a continuous c.d.f.
that is strictly increasing on the interval $I$ where $0<F<1$, and let
$U$ be uniform on $[0,1]$. Then $X=F^{-1}(U)$ has c.d.f. $F$.*

**Proof.** With probability one, $U$ lies in $(0,1)$, so $X$ is defined and
lies in $I$. For $x$ in $I$, the events $F^{-1}(U)\le x$ and $U\le F(x)$
coincide, because $F$ is increasing on $I$. Since $U$ is uniform on $[0,1]$,
the second event has probability equal to the length of $[0,F(x)]$:

$$
P\bigl(F^{-1}(U)\le x\bigr) = P\bigl(U\le F(x)\bigr) = F(x).
$$

For $x$ to the left of $I$, $F(x)=0$ and $X>x$ always; for $x$ to the right of
$I$, $F(x)=1$ and $X\le x$ always. $\blacksquare$

Notice that this hypothesis allows $F$ to be flat outside an interval, just as
the dart's c.d.f. is ($F=0$ for $r<0$ and $F=1$ for $r>1$). Replacing $F^{-1}$
with the *generalized inverse* $F^{-}(u)=\min\{x:F(x)\ge u\}$ removes the
hypothesis altogether and samples staircase c.d.f.s as well.

For the dart, inverse-transform sampling gives $R=\sqrt{U}$. It is tempting to
take the shortcut $R=U$, and we can see immediately why that fails without
running a single line of code: $R=U$ places half the darts inside $r<0.5$,
where only a quarter belong. [Figure: Inverse-transform sampling](#fig_mdl-prob-inverse-transform) shows
the geometry of the construction on our two-bump density. Wherever the density
is high, the c.d.f. rises steeply, so an evenly spaced set of levels on the
vertical axis is compressed into a tight cluster of samples on the horizontal
axis.

![Inverse-transform sampling. Uniform levels $U$ on the vertical axis (left) reflect through the c.d.f. $F$ down to values $x=F^{-1}(U)$ on the horizontal axis. Where $F$ is steep, that is, where the density $p=F'$ is large, a uniform spread of levels is compressed into a dense cluster of samples, so the histogram of reflected points reproduces $p$.](img/mdl-prob-inverse-transform.svg)

<a id="fig_mdl-prob-inverse-transform" name="fig_mdl-prob-inverse-transform"></a>

We now have two completely different ways to generate the dart's distance:
throwing darts at the square and keeping those on the board, or simply
computing $\sqrt{U}$. The cell below compares the two, alongside the naive
shortcut $R=U$.

<a id="mdl-random-variables-quantiles-and-inverse-transform-sampling" name="mdl-random-variables-quantiles-and-inverse-transform-sampling"></a>

```python
u = rng.uniform(size=10**6)
r = np.sqrt(u)                                         # R = F^{-1}(U)
print(f'P(R < 0.5): darts {np.mean(r_dart < 0.5):.3f}, sqrt(U) '
      f'{np.mean(r < 0.5):.3f}, naive U {np.mean(u < 0.5):.3f}')
print(f'mean distance: darts {r_dart.mean():.3f}, sqrt(U) {r.mean():.3f}')
```

The two valid methods agree. Both place a quarter of their distances below
$0.5$, and both have a mean distance close to $0.667$, a number we will derive
in the next subsection. The naive shortcut $U$ puts half its samples below
$0.5$ because it spreads distances evenly across $[0,1]$, ignoring the fact
that the board has far more area near the rim than near the center.

### Mean and Variance <a id="mean-and-variance" name="mean-and-variance"></a>

A density specifies an entire distribution, yet two summary numbers often tell
us most of what we need to know: where the distribution is centered, and how
widely it spreads. [Section 1.6](06_chapter_preliminaries.md#sec_prob) introduced both for discrete variables
and motivated their use; here we extend them to densities and prove the
algebraic rules we rely on.

#### The Mean <a id="the-mean" name="the-mean"></a>

The mean averages the values of $X$, weighting each by its probability. For a
variable with a density, slicing the real line into bins of width $\epsilon$
as before shows that the bin at $\epsilon i$ contributes its value $\epsilon
i$ times its probability, roughly $\epsilon\,p(\epsilon i)$, and the resulting
sum tends to an integral. The *mean*, or *expectation*, of $X$ is therefore

$$
\mu_X=\mathbb{E}[X]=\sum_i x_i\,p_i\quad\textrm{(discrete)},\qquad
\mu_X=\mathbb{E}[X]=\int_{-\infty}^{\infty} x\,p(x)\,dx\quad\textrm{(density)}.
$$

<p align="right">(36.1.5)</p>

<a id="eq_mdl-exp_def" name="eq_mdl-exp_def"></a>

Just as in the discrete case, the mean acts as a balance point: a thin rod
with mass density $p$ along its length balances at $\mu_X$. For this
definition to make sense, we require $\sum_i|x_i|\,p_i<\infty$ in the discrete
case and $\int|x|\,p(x)\,dx<\infty$ for a density. When that condition fails,
the mean does not exist, and we will soon meet a concrete density where this
happens. Using the same probability weights lets us average any function
$g(X)$ directly,

$$
\mathbb{E}[g(X)]=\sum_i g(x_i)\,p_i,\qquad
\mathbb{E}[g(X)]=\int_{-\infty}^{\infty} g(x)\,p(x)\,dx,
$$

again provided the sum or integral of $|g|$ is finite. Notice how convenient
this is: we weight the values of $g$ by the probabilities of $X$, without
first having to work out the distribution of the transformed variable $g(X)$.
This rule is famously called the *law of the unconscious statistician*,
because it is so natural to apply that one easily forgets it is a theorem
rather than the definition of $\mathbb{E}[g(X)]$. Keep in mind that
$\mathbb{E}[g(X)]$ generally differs from $g(\mathbb{E}[X])$; when $g$ is
convex, Jensen's inequality ([Jensen's Inequality](32_chapter_mdl-optimization.md#subsec_mdl-jensen)) tells us which of
the two is larger.

For our dart,

$$
\mathbb{E}[R]=\int_0^1 r\cdot 2r\,dr=\tfrac23 .
$$

The mean distance is $0.667$, not $0.5$, again because the board has more area
near the rim than near the center. Notice also that the mean sits slightly
below the median $0.707$: the relatively few darts that land near the center
pull the average downward more than they shift the middle value.

The property of expectation we use most often is linearity. We relied on it in
[Section 1.6](06_chapter_preliminaries.md#sec_prob); here we prove it.

**Proposition (linearity of expectation).** *For random variables $X,Y$ whose
means exist and constants $c,d$,*

$$
\mathbb{E}[cX+d]=c\,\mathbb{E}[X]+d,
\qquad
\mathbb{E}[X+Y]=\mathbb{E}[X]+\mathbb{E}[Y].
$$

<p align="right">(36.1.6)</p>

<a id="eq_mdl-exp_linear" name="eq_mdl-exp_linear"></a>

**Proof.** Both identities follow from the linearity of the sum (or integral)
that defines the mean. For the first,
$\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$, using $\sum_i p_i=1$. For the second, let $p_{ij}$ be
the probability that $(X,Y)=(x_i,y_j)$, the joint distribution of the pair as
in [Section 1.6](06_chapter_preliminaries.md#sec_prob). Splitting the sum and recognizing the marginals
$\sum_j p_{ij}=P(X=x_i)$ and $\sum_i p_{ij}=P(Y=y_j)$ gives

$$
\mathbb{E}[X+Y]=\sum_{i,j}(x_i+y_j)\,p_{ij}
=\sum_{i,j} x_i\,p_{ij} + \sum_{i,j} y_j\,p_{ij} = \mathbb{E}[X]+\mathbb{E}[Y].
$$

For densities, the exact same computation runs with integrals over a joint
density, the continuous counterpart of $p_{ij}$, which
[Section 36.2](#sec_mdl-joint-distributions) defines. $\blacksquare$

Crucially, the second identity requires no independence at all: the mean of a
sum equals the sum of the means no matter how tightly $X$ and $Y$ depend on
each other. Every time we take the expected loss as an average over a dataset,
we are relying on this fact.

#### Variance and Standard Deviation <a id="variance-and-standard-deviation" name="variance-and-standard-deviation"></a>

The mean tells us where a distribution sits, but nothing about how tightly it
clusters there. As in [Section 1.6](06_chapter_preliminaries.md#sec_prob), we measure spread by the average
squared distance from the mean, called the *variance*,

$$\sigma_X^2 = \textrm{Var}(X) = \mathbb{E}\bigl[(X-\mu_X)^2\bigr],$$

<p align="right">(36.1.7)</p>

<a id="eq_mdl-var_def" name="eq_mdl-var_def"></a>

which is defined whenever $\mathbb{E}[X^2]<\infty$. Expanding the square and
applying linearity [Eq. 36.1.6](#eq_mdl-exp_linear), treating $\mu_X$ as a constant,
yields a form that is usually much easier to compute: the mean of the square
minus the square of the mean,

$$
\textrm{Var}(X)
 = \mathbb{E}\bigl[X^2 - 2\mu_X X + \mu_X^2\bigr]
 = \mathbb{E}[X^2] - 2\mu_X\,\mathbb{E}[X] + \mu_X^2
 = \mathbb{E}[X^2] - \mu_X^2.
$$

<p align="right">(36.1.8)</p>

<a id="eq_mdl-var_comp" name="eq_mdl-var_comp"></a>

For a variable with a density, the mean and variance are therefore given by
the two integrals

$$
\mu_X = \int_{-\infty}^\infty x\,p(x)\,dx,
\qquad
\sigma^2_X = \int_{-\infty}^\infty x^2 p(x)\,dx - \mu_X^2 .
$$

<p align="right">(36.1.9)</p>

<a id="eq_mdl-cont_mean_var" name="eq_mdl-cont_mean_var"></a>

For the dart, $\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$, so
$\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$. For the uniform
variable $U$ on $[0,1]$, $\mu_U=\int_0^1 u\,du=\tfrac12$ and
$\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$.

Rescaling units or centering data are affine transformations. Under an affine
map $cX+d$, the shift $d$ drops out of the variance while the scale factor $c$
comes out squared. Indeed, linearity gives $\mu_{cX+d}=c\mu_X+d$, so the
deviation from the mean is $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$; squaring and taking
the expectation gives

$$
\textrm{Var}(cX+d) = c^2\,\textrm{Var}(X).
$$

<p align="right">(36.1.10)</p>

<a id="eq_mdl-var_affine" name="eq_mdl-var_affine"></a>

Two further properties are worth keeping in mind. First, variance is never
negative, and it equals zero if and only if $X$ is constant with probability
one, since the expectation of the non-negative quantity $(X-\mu_X)^2$ can
vanish only when that quantity is zero with probability one. Second, variances
of independent random variables add ([Section 1.6](06_chapter_preliminaries.md#sec_prob)); we will prove this
in [Covariance](#subsec_mdl-covariance), along with the covariance term that
replaces independence when variables interact.

Because variance squares the deviations, it carries squared units, such as
dollars squared for a profit measured in dollars. Taking its square root
restores the original units and gives the *standard deviation*,

$$
\sigma_X = \sqrt{\textrm{Var}(X)},
$$

<p align="right">(36.1.11)</p>

<a id="eq_mdl-std_def" name="eq_mdl-std_def"></a>

which scales linearly under affine maps as $\sigma_{cX+d}=|c|\,\sigma_X$. For
our dart, $\sigma_R=\sqrt{1/18}\approx 0.236$, measured in units of the
board's radius.

### Tails <a id="tails" name="tails"></a>

The standard deviation sets a natural scale for typical fluctuations around
the mean. A natural next question is how much probability can sit far out in
the tails when all we know is the mean, or the mean and variance. Two classic
inequalities answer this for every distribution at once. Both bounds are quite
crude, yet surprisingly they are the sharpest possible without extra
assumptions, as a simple three-point distribution will demonstrate. We then
turn to a bell-shaped density that has neither a mean nor a variance, showing
what those two assumptions were protecting us from.

#### Markov's and Chebyshev's Inequalities <a id="markov-s-and-chebyshev-s-inequalities" name="markov-s-and-chebyshev-s-inequalities"></a>

The first bound uses only the mean and applies to any non-negative random
variable. Its proof takes a single line, yet nearly every tail bound in this
chapter comes from applying it to a well-chosen function of the variable.

**Proposition (Markov's inequality).** *If $X\ge 0$ has a mean and $t>0$,
then*

$$
P(X \ge t) \le \frac{\mathbb{E}[X]}{t}.
$$

<p align="right">(36.1.12)</p>

<a id="eq_mdl-markov" name="eq_mdl-markov"></a>

**Proof.** Let $\mathbf{1}_{X\ge t}$ be the indicator variable that equals $1$
when $X\ge t$ and $0$ otherwise. Then $X \ge t\,\mathbf{1}_{X\ge t}$ for every
outcome: when $X\ge t$ the right-hand side is $t\le X$, and otherwise it is
$0\le X$. Taking expectations of both sides and using
$\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$ gives
$\mathbb{E}[X]\ge t\,P(X\ge t)$. $\blacksquare$

Geometrically, on $[0,\infty)$ the step function that is $0$ below $t$ and $t$
from $t$ onward stays underneath the line $y=x$
([Figure: Geometry of Markov's inequality](#fig_mdl-prob-markov-step)), so its average value
$t\,P(X\ge t)$ must stay underneath the average value of $X$. Setting $t$ to
ten times the mean gives an immediate rule of thumb: at most a tenth of any
non-negative population can exceed ten times its average, whether we are
looking at incomes, file sizes, or gradient norms.

![Geometry of Markov's inequality. For $x\ge0$ the step function $t\,\mathbf{1}\{x\geq t\}$ (orange) lies under the line $y=x$ (blue), so its average $t\,P(X\geq t)$ cannot exceed $\mathbb{E}[X]$. The shaded gap is what the bound gives away.](img/mdl-prob-markov-step.svg)

<a id="fig_mdl-prob-markov-step" name="fig_mdl-prob-markov-step"></a>

Because Markov's inequality uses only the mean, it is necessarily crude.
Applying it to the squared deviation $(X-\mu_X)^2$, whose mean is the
variance, bounds both tails at once. This result is due to Bienaymé and
Chebyshev (Chebyshev, 1867).

**Proposition (Chebyshev's inequality).** *For any $X$ with finite, nonzero
variance and any $\alpha>0$,*

$$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}.$$

<p align="right">(36.1.13)</p>

<a id="eq_mdl-chebyshev" name="eq_mdl-chebyshev"></a>

**Proof.** The variable $Z=(X-\mu_X)^2$ is non-negative with mean
$\textrm{Var}(X)=\sigma_X^2$, and the event $|X-\mu_X|\ge\alpha\sigma_X$ is
identical to the event $Z\ge\alpha^2\sigma_X^2$. Since $\sigma_X>0$, the
threshold $t=\alpha^2\sigma_X^2$ is positive, so Markov's inequality
[Eq. 36.1.12](#eq_mdl-markov) gives
$P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$.
$\blacksquare$

In particular, at most $1\%$ of any distribution can lie ten or more standard
deviations from its mean. Running the same proof with an absolute threshold
$\epsilon>0$ in place of $\alpha\sigma_X$ gives an equivalent form that
requires only finite variance and also covers the degenerate case
$\sigma_X=0$:

$$
P\bigl(|X-\mu_X| \ge \epsilon\bigr) \le \frac{\textrm{Var}(X)}{\epsilon^2}.
$$

For our dart, $\mu_R=0.667$ and $\sigma_R=0.236$. Two standard deviations
below the mean is $0.195$, while two above lies outside the board altogether,
so $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$, far smaller
than Chebyshev's bound of $\tfrac14$.

Given how loose $\tfrac14$ is for the dart, can a bound valid for every
distribution be sharpened? Not without further assumptions, and a distribution
supported on just three points proves it. Let $X$ take the values $a-2$ and
$a+2$ with probability $q$ each, and $a$ with the remaining probability
$1-2q$, where $0<q\le\tfrac12$. We call this the *three-atom example*. By
symmetry its mean is $a$, and its variance is
$\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$, so $\sigma_X=2\sqrt{2q}$. Take
$\alpha=2$. As $q$ shrinks, the threshold $2\sigma_X=4\sqrt{2q}$ shrinks with
it, while the two outer atoms stay fixed at distance $2$ from $a$.
[Figure: Chebyshev's bound on the three-atom example: masses $q$, $1-2q$, $q$…](#fig_mdl-prob-chebyshev) shows the three resulting regimes. When
$q>\tfrac18$, the threshold exceeds $2$, so neither outer atom falls in the
tail and the probability is $0$. At $q=\tfrac18$, the threshold lands right at
$2$, giving $\sigma_X=1$ and placing $a\pm 2$ two standard deviations from the
mean; both outer atoms now count, their total probability is $2q=\tfrac14$,
and Chebyshev's bound holds with equality. When $q<\tfrac18$, both outer atoms
still lie beyond the threshold, and their combined mass $2q$ falls below
$\tfrac14$.

![Chebyshev's bound on the three-atom example: masses $q$, $1-2q$, $q$ drawn as vertical bars at $a-2$, $a$, $a+2$, with the threshold distance $\alpha\sigma_X=4\sqrt{2q}$ for $\alpha=2$ marked as a horizontal bracket from $a-\alpha\sigma_X$ to $a+\alpha\sigma_X$. The three panels show the regimes $q>1/8$, $q=1/8$ (where the bound is attained with equality), and $q<1/8$. Orange atoms lie at or beyond the threshold and count toward the event $|X-a|\ge\alpha\sigma_X$.](img/mdl-prob-chebyshev.svg)

<a id="fig_mdl-prob-chebyshev" name="fig_mdl-prob-chebyshev"></a>

The same construction settles every $\alpha\ge 1$. Choosing
$q=1/(2\alpha^2)$, which is at most $\tfrac12$, gives
$\sigma_X=2\sqrt{2q}=2/\alpha$, so the threshold $\alpha\sigma_X=2$ lands
squarely on the outer atoms and $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$.
Equality holds, proving that no constant smaller than $1/\alpha^2$ can work
for all distributions. (For $\alpha<1$, the bound exceeds $1$ and says
nothing.)

Chebyshev's inequality therefore captures the worst case over all
distributions with a given variance. For the distributions we usually
encounter, it is quite loose. A Gaussian with mean $\mu$ and standard
deviation $\sigma$, the bell curve with density
$e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ studied in full in
[Gaussian](#subsec_mdl-gaussian-clt), puts far less probability beyond two and
three standard deviations than Chebyshev allows:

| distance from the mean | Chebyshev's bound | Gaussian |
|:--|--:|--:|
| $2\sigma$ or more | $25\%$ | $4.6\%$ |
| $3\sigma$ or more | $11\%$ | $0.27\%$ |

The worst-case distribution concentrates all of its tail mass at a single
distance, just as our three-atom example does. Typical distributions spread
their tails out and thin them rapidly.

#### Heavy Tails <a id="heavy-tails" name="heavy-tails"></a>

Chebyshev's inequality requires a finite variance, and the mean itself
requires $\int|x|\,p(x)\,dx<\infty$. Surprisingly, both conditions can fail
for a smooth, harmless-looking bell curve. The *Cauchy distribution* has the
density

$$
p(x)=\frac{1}{\pi(1+x^2)} .
$$

This is a valid density, since $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$. Unlike a Gaussian, whose tails plummet like
$e^{-x^2/2}$, the Cauchy tails decay only algebraically, like $1/(\pi x^2)$.
The second moment fails first. Integrating over $[-L,L]$ gives

$$
\int_{-L}^{L} x^2 p(x)\,dx=\frac{2}{\pi}\bigl(L-\arctan L\bigr),
$$

which evaluates to $5.43$, $62.7$, and $636$ at $L=10$, $100$, and $1000$,
growing without bound because the integrand $x^2/(\pi(1+x^2))$ approaches the
nonzero constant $1/\pi$. Hence $\mathbb{E}[X^2]=\infty$, and the Cauchy
distribution has no finite variance.

The mean fails in a subtler way. Because the integrand $x\,p(x)$ is odd, it is
tempting to declare the mean to be $0$ by symmetry, and indeed
$\int_{-L}^{L}x\,p(x)\,dx=0$ for every $L$. However, the definition of
expectation requires absolute convergence, and

$$
\int_{-L}^{L}|x|\,p(x)\,dx=\frac1\pi\log(1+L^2)
$$

grows without bound as $L\to\infty$. Consequently, the Cauchy mean does not
exist. Without absolute convergence, the value of the integral depends on how
the limits are taken: over the lopsided interval $[-L,2L]$, for example,

$$
\int_{-L}^{2L}x\,p(x)\,dx=\frac{1}{2\pi}\log\frac{1+4L^2}{1+L^2}
\;\xrightarrow[L\to\infty]{}\;\frac{\log 2}{\pi}\approx0.221 .
$$

With no mean to settle toward, what happens when we average independent Cauchy
draws? One might still hope that averaging $1000$ draws lands closer to $0$
than a single draw, which falls outside $[-1,1]$ with probability
$P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$. The cell below plots the running
mean of $10^5$ Cauchy draws alongside that of $10^5$ standard Gaussian draws,
and then counts how many of $1000$ separate averages (each over $1000$ Cauchy
draws) still lie farther than $1$ from $0$.

<a id="random-variables-cauchy-diverges" name="random-variables-cauchy-diverges"></a>

```python
n = 10**5
idx = np.unique(np.logspace(0, 5, 500).astype(int)) - 1  # log-spaced n
running_mean = lambda x: (np.cumsum(x) / np.arange(1, n + 1))[idx]
d2l.plot(idx + 1, [running_mean(rng.standard_normal(n)),
                   running_mean(rng.standard_cauchy(n))],
         'n', 'running mean', legend=['Gaussian', 'Cauchy'],
         xscale='log', ylim=[-4, 4], figsize=(5, 3))
averages = rng.standard_cauchy((1000, 1000)).mean(axis=1)
print(f'averages of 1000 Cauchy draws with |average| > 1: '
      f'{np.mean(np.abs(averages) > 1):.2f}')
```

The Gaussian running mean settles smoothly toward $0$. The Cauchy running mean
never settles: it lurches in sudden jumps, each triggered by a single extreme
draw, and an order-one jump can strike at any $n$. Averaging brings no
improvement at all. Roughly half of the averages of $1000$ draws still lie
farther than $1$ from $0$, matching the fraction for a single draw. In fact,
as we state without proof, the average of $n$ independent standard Cauchy
variables has the same distribution as a single standard Cauchy variable.

A distribution is called *heavy-tailed* when its tails decay more slowly than
every exponential $e^{-\lambda t}$ with $\lambda>0$. Power-law tails, where
$P(|X|>t)$ decays like $t^{-\alpha}$, are the canonical example: they force
every moment $\mathbb{E}[|X|^k]$ with $k\ge\alpha$ to be infinite, with the
Cauchy distribution corresponding to $\alpha=1$. Heavy tails do not
automatically imply infinite moments, however; the log-normal distribution,
which we derive in [The One-Dimensional Rule](#subsec_mdl-change-of-variables), is heavy-tailed
yet has all moments finite. Heavy tails matter in deep learning because sample
averages over them converge slowly or fail to converge altogether. Minibatch
gradient noise, for
example, has been argued to be heavy-tailed
(Simsekli et al., 2019), a hypothesis that Exercise
[Averages of heavy tails](#ex_mdl-random-variables-heavy-tail-averages) lets you test.

Everything in this section dealt with one number at a time, whereas our dart
lands in a plane and has two coordinates. Those two coordinates turn out to be
uncorrelated yet far from independent, and making sense of that requires
densities over the plane, which we take up in
[Section 36.2](#sec_mdl-joint-distributions).

### Summary <a id="summary" name="summary"></a>

A continuous random variable assigns probability zero to every individual
value, so we describe its distribution through a density, the probability per
unit length. Integrating the density over an interval gives that interval's
probability, the c.d.f. accumulates this area from left to right with $F'=p$,
and inverting the c.d.f. turns uniform noise into samples from the
distribution. Markov's and Chebyshev's inequalities bound the tails of any
distribution using only its mean or variance; Chebyshev's bound is tight in
the worst case yet loose for typical distributions. Heavy-tailed distributions
like the Cauchy have neither a mean nor a variance, and averaging their draws
does nothing to reduce their spread. Above all, carry Markov's inequality
forward: every tail bound in [Section 36.9](#sec_mdl-concentration-generalization)
descends from it.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-random-variables-power-law-tail" name="ex_mdl-random-variables-power-law-tail"></a>**Power-law tail.** Let $X$ have the density $p(x) = 1/x^2$ for
   $x \ge 1$ and $p(x) = 0$ otherwise.
    1. Verify that $p$ is a density, and compute $P(X > 2)$ and the c.d.f.
       $F(x)$ for every real $x$.
    1. Find the quantile function $F^{-1}(u)$ for $u \in (0, 1)$, the
       median, and the other two quartiles. Write down the
       inverse-transform sampler $X = F^{-1}(U)$ of
       [Figure: Inverse-transform sampling](#fig_mdl-prob-inverse-transform) for this distribution.
    1. Show that $\mathbb{E}[X] = \infty$. Clipping $X$ at a level $c > 1$, as
       gradient clipping does for a gradient norm, gives $\min(X, c)$.
       Compute $\mathbb{E}[\min(X, c)]$, and describe how it grows with $c$.
    1. For the Cauchy density $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$, derive
       the values of $\int_{-L}^{L} x\,p_C(x)\,dx$ and
       $\int_{-L}^{2L} x\,p_C(x)\,dx$ quoted in the text, and their limits
       as $L \to \infty$. What do the two limits say about the mean of the
       Cauchy distribution? Why can no such ambiguity arise for
       the mean of the non-negative variable $X$ of part (a)?

1. <a id="ex_mdl-random-variables-rectified-gaussian" name="ex_mdl-random-variables-rectified-gaussian"></a>**Rectified Gaussian.** Let $X \sim \mathcal{N}(0, 1)$ have the standard
   Gaussian density $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ and c.d.f.
   $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$, and let $Y = \max(0, X)$. This is
   the output of a ReLU unit
   with a standard normal pre-activation, a common model of a unit at
   initialization.
    1. Express the c.d.f. $F_Y$ through $\Phi$ and sketch it. Where does
       $Y$ have an atom, and what is its mass? Is $Y$ discrete, does it
       have a density, or is it mixed?
    1. Explain why $Y$ has no density. For a strictly monotone,
       continuously differentiable transformation $Y = g(X)$, the
       change-of-variables rule of [The One-Dimensional Rule](#subsec_mdl-change-of-variables)
       gives the density $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$. Which
       of its hypotheses fails for the ReLU?
    1. Clipping to $[-c, c]$ for a threshold $c > 0$, as the hard-tanh
       activation does for $c = 1$, gives $C = \min(\max(X, -c), c)$. Write
       down the c.d.f. of $C$, and find the threshold $c$ at which the atoms
       of $C$ together hold $10\%$ of the probability. The equation has no
       closed-form solution; use tabulated values of $\Phi$, or `math.erf`
       with $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$.
    1. Show that $\mathbb{E}[Y^2] = \tfrac12$ and
       $\mathbb{E}[Y] = 1/\sqrt{2\pi}$. Hint: write
       $X^2 = Y^2 + \min(0, X)^2$ and use the symmetry of $X$. The
       He initialization of [He Initialization](09_chapter_multilayer-perceptrons.md#subsec_he_init) multiplies the weight
       variance by $2$; which of these two moments does the factor
       compensate for?

1. <a id="ex_mdl-random-variables-logistic-calibration" name="ex_mdl-random-variables-logistic-calibration"></a>[code] **Logistic distribution and calibration.** The logistic
   distribution has the c.d.f.
   $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$.
    1. Find its density with [Eq. 36.1.4](#eq_mdl-cdf_deriv) and its quantile
       function. What are its quartiles?
    1. Let $X$ have a continuous, strictly increasing c.d.f. $F$. Show that
       $F(X)$ is uniform on $[0, 1]$. This is the converse of
       inverse-transform sampling.
    1. A probabilistic regression model predicts for each input $i$ a
       logistic distribution for the target $y_i$, centered at the correct
       location $\mu_i$ but with a scale $s$, that is, the c.d.f.
       $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$. The actual errors
       $y_i - \mu_i$ follow the standard logistic distribution. Draw $10^4$
       errors with the quantile function from (a), compute
       $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$ for
       $s \in \{0.5, 1, 2\}$, and plot the three histograms of the $u_i$.
       Which shape reveals predicted distributions that are too narrow, and
       which reveals distributions that are too wide? Such histograms are a
       standard check of the calibration of probabilistic forecasts
       (Gneiting et al., 2007).

1. <a id="ex_mdl-random-variables-one-sided-chebyshev" name="ex_mdl-random-variables-one-sided-chebyshev"></a>**One-sided Chebyshev.** ● Chebyshev's inequality
   [Eq. 36.1.13](#eq_mdl-chebyshev) bounds both tails at once. Cantelli's
   inequality bounds one tail: for $X$ with mean $\mu$ and variance
   $\sigma^2$, and for every $t > 0$,

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. For every $u \ge 0$, apply Markov's inequality [Eq. 36.1.12](#eq_mdl-markov)
       to $(X - \mu + u)^2$ to show that
       $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$. Choose $u$ to prove
       Cantelli's inequality.
    1. Write the bound for $t = \alpha\sigma$, and compare it with
       [Eq. 36.1.13](#eq_mdl-chebyshev) at $\alpha = 1$ and $\alpha = 2$.
    1. For given $\mu$, $\sigma$ and $t$, find a distribution on two points
       with mean $\mu$ and variance $\sigma^2$ that attains the bound.

1. <a id="ex_mdl-random-variables-heavy-tail-averages" name="ex_mdl-random-variables-heavy-tail-averages"></a>[extended] **Averages of heavy tails.** ●●
   Simsekli et al. (2019) argued that the gradient
   noise of SGD in deep networks is heavy-tailed and better described by an
   $\alpha$-stable distribution, whose variance is infinite for
   $\alpha < 2$, than by a Gaussian. This project measures how a Monte Carlo
   average behaves in that regime and then tests the premise on a small
   model. The Pareto density $p(x) = \alpha x^{-\alpha-1}$ on $x \ge 1$, with
   $\alpha > 0$, contains the density of problem
   [Power-law tail](#ex_mdl-random-variables-power-law-tail) as the case $\alpha = 1$.
    1. Generalize problem [Power-law tail](#ex_mdl-random-variables-power-law-tail)b
       and c to this family: show that $\mathbb{E}[X^k] < \infty$ exactly
       when $k < \alpha$, compute the mean $\mu$ for $\alpha > 1$, and write
       down an inverse-transform sampler.
    1. Let $1 < \alpha < 2$, so that the mean is finite but the variance is
       not. Show that the largest of $n$ independent draws exceeds $t$ with
       probability close to $n t^{-\alpha}$ when $n t^{-\alpha}$ is small,
       and find the scale $t_n$ that the largest draw typically reaches.
       Argue heuristically that the error $|\bar X_n - \mu|$ of the sample
       mean is of order $n^{1/\alpha - 1}$ rather than $n^{-1/2}$. The
       generalized central limit theorem that Simsekli et al. invoke makes
       this argument precise.
    1. For $\alpha \in \{1.5, 2.5, 3\}$ and $n \in \{10, 10^2, \ldots, 10^5\}$,
       estimate the median of $|\bar X_n - \mu|$ over $400$ repetitions, and
       fit the slope of the logarithm of the median error against $\log n$.
       Compare the slope at $\alpha = 1.5$ with the rate $n^{1/\alpha - 1}$
       from (b). Compare the slopes at $\alpha = 2.5$ and $\alpha = 3$ with
       the rate $n^{-1/2}$ that holds when the variance is finite.
    1. In each repetition, form the interval
       $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$, where $\hat\sigma_n$ is
       the sample standard deviation; for Gaussian averages it covers $\mu$
       with probability about $95\%$. Record how often it covers $\mu$.
       Explain the coverage at $\alpha = 1.5$ and $n = 10^5$, given that
       $\hat\sigma_n$ is finite in every run. What does this imply for error
       bars computed from heavy-tailed samples, such as minibatch gradients?
    1. The Hill estimator (Hill, 1975) estimates the tail index from
       the $k$ largest of $m$ positive draws
       $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ as

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       Check it on $10^5$ Pareto draws for $\alpha \in \{1.5, 3\}$ and
       $k \in \{10^2, 10^3, 10^4\}$. Then train the softmax regression
       of [Concise Implementation](08_chapter_linear-classification.md#sec_softmax_concise). At the trained parameters, collect
       the coordinates of the difference between the minibatch gradient and
       the full-batch gradient over $1000$ minibatches, for batch sizes $32$
       and $256$. Plot $\hat\alpha_k$ of their absolute values against $k$
       for both batch sizes. Is the estimate below $2$? How much does the
       conclusion depend on $k$?

[Discussions](https://d2l.discourse.group/t/1094)

## Joint Distributions and Transformations <a id="sec_mdl-joint-distributions" name="sec_mdl-joint-distributions"></a>

In [Section 36.1](#sec_mdl-random_variables), we reduced our dart on a board of radius
$1$ to a single number: its distance $R$ from the center, which has density
$2r$. A dart actually lands at a point, however, with both a horizontal
coordinate $X$ and a vertical coordinate $Y$. Most quantities we model in
machine learning arrive in groups like this. An image consists of thousands of
pixels whose values depend on one another, and every supervised learning
problem pairs an input with a target. Knowing the density of each variable on
its own is not enough, because separate densities say nothing about how the
variables move together.

Two questions guide us in this section. The first is what one variable tells us
about another. If the dart lands near the top of the board, at $Y=0.9$, then
$X$ must lie within $0.44$ of the center line, so observing $Y$ certainly tells
us something about $X$. Yet, surprisingly, we will find that our best single
guess for $X$ is still $0$ no matter what $Y$ is, and that the covariance
between the two coordinates is zero. Dependence, predictability, and
correlation are three distinct ideas, and we need the joint density of the pair
to tell them apart. The second question is what happens to a density when we
transform a random variable, as when a neural network layer acts on its input
or a sampler reshapes uniform noise. We already saw that the dart's distance
can be drawn as $R=\sqrt U$ from a uniform variable $U$, and taking the square
root turns a flat density into the linear density $2r$. Clearly, a
transformation does more to a density than simply relabel its axis.

Three results from this section will carry most of the weight later in the
book: the law of total variance [Eq. 36.2.5](#eq_mdl-tower), the conditional mean as
the best squared-error predictor [Eq. 36.2.6](#eq_mdl-best_predictor), and the
change-of-variables formula [Eq. 36.2.14](#eq_mdl-cov_density). The covariance matrix
and the geometric remark that a correlation is a cosine can safely be skipped
on a first reading.

<a id="mdl-joint-distributions-joint-distributions-and-transformations-1" name="mdl-joint-distributions-joint-distributions-and-transformations-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-joint-distributions-joint-distributions-and-transformations-2" name="mdl-joint-distributions-joint-distributions-and-transformations-2"></a>

```python
rng = np.random.default_rng()
```

### Joint and Conditional Densities <a id="joint-and-conditional-densities" name="joint-and-conditional-densities"></a>

Everything we might want to ask about a pair of continuous random variables is
captured by a single function of two arguments. Let us define that function,
and then see how to extract three essential quantities from it: the
distribution of one coordinate on its own, the distribution of one coordinate
once the other is observed, and the average of one given the other, which is
what a regression model estimates.

#### Joint and Marginal Densities <a id="joint-and-marginal-densities" name="joint-and-marginal-densities"></a>

Just as a one-dimensional density measures probability per unit length over
short intervals, its two-dimensional counterpart measures probability per unit
area over small squares. The *joint density* $p_{X,Y}$ of a pair $(X,Y)$ gives
the probability of landing in a small square of side $\epsilon$ at $(x,y)$ as
roughly its area times the density,

$$
P\bigl(X\in[x,x+\epsilon],\ Y\in[y,y+\epsilon]\bigr)\approx\epsilon^2\,p_{X,Y}(x,y).
$$

As in one dimension, tiling a region $\mathcal D$ of the plane with such
squares leads to the property we take as the formal definition: $p_{X,Y}\ge0$,
and $P((X,Y)\in\mathcal{D})=\iint_{\mathcal{D}} p_{X,Y}(x,y)\,dx\,dy$, so that
the total volume under the joint density over the whole plane equals $1$. For
$n$ variables, the same definition holds with $n$-dimensional boxes and
$n$-fold integrals.

For our dart, every part of the unit disk is equally likely and the board has
area $\pi$, so the joint density is $p_{X,Y}(x,y)=1/\pi$ inside the disk and
$0$ outside. Notice that even though this density is flat on the disk, it
cannot be written as a function of $x$ times a function of $y$: the circular
edge of the board ties the two coordinates together.

Often we know a joint density, yet we only care about the distribution of one
coordinate on its own, called its *marginal distribution*. A thin vertical
strip $X\in[x,x+\epsilon]$ has probability about $\epsilon\,p_X(x)$. Slicing
that strip into small squares along $y$ and adding their probabilities gives

$$
\epsilon\,p_X(x) \approx \sum_i P\bigl(X\in[x,x{+}\epsilon],\ Y\in[\epsilon i,\epsilon(i{+}1)]\bigr)
                 \approx \sum_i \epsilon^{2}\,p_{X,Y}(x,\epsilon i).
$$

Canceling one factor of $\epsilon$ and recognizing the remaining sum as a
Riemann sum in $y$, we obtain

$$
p_X(x) = \int_{-\infty}^\infty p_{X, Y}(x, y)\,dy.
$$

<p align="right">(36.2.1)</p>

<a id="eq_mdl-marginal" name="eq_mdl-marginal"></a>

In words, the marginal density at $x$ is the joint density integrated up the
vertical strip at $x$, as illustrated in [Figure: A continuous joint density $p_{X,Y}(x,y)$ shown by its contours, with…](#fig_mdl-prob-marginal): we
simply *integrate out* the variable we do not need. For the dart, the vertical
strip at $x$ crosses the board from $-\sqrt{1-x^2}$ to $\sqrt{1-x^2}$, giving

$$
p_X(x)=\int_{-\sqrt{1-x^2}}^{\sqrt{1-x^2}}\frac1\pi\,dy=\frac2\pi\sqrt{1-x^2},
\qquad -1\le x\le 1,
$$

which traces out a semicircle. As a quick check, $\int_{-1}^1\sqrt{1-x^2}\,dx$
is the area of half the unit disk, $\pi/2$, so $p_X$ indeed integrates to $1$.
Even though the joint density is flat, the marginal density is curved: a
vertical strip through the middle of the board is longer than one near the rim.

![A continuous joint density $p_{X,Y}(x,y)$ shown by its contours, with one vertical strip at $x$ highlighted. Integrating the joint density up that strip, over all $y$, gives the height of the marginal density $p_X(x)$ plotted along the $\mathit{x}$-axis below. Sweeping the strip across $x$ traces out the whole marginal.](img/mdl-prob-marginal.svg)

<a id="fig_mdl-prob-marginal" name="fig_mdl-prob-marginal"></a>

#### Conditional Densities and Independence <a id="conditional-densities-and-independence" name="conditional-densities-and-independence"></a>

Once we observe that $Y=y$, how should our density for $X$ change? For discrete
variables, the answer is simply $P(X=x\mid Y=y)=P(X=x,Y=y)/P(Y=y)$. With
continuous densities, however, that formula divides zero by zero because
$P(Y=y)=0$. The way out is the same limiting argument that defined the density
in the first place: we condition on a thin horizontal strip
$Y\in[y,y+\epsilon]$, which has positive probability, and then let the strip
shrink. Applying our square approximation to the numerator and the one-variable
rule to the denominator gives

$$
P\bigl(X\in[x,x+\epsilon]\bigm| Y\in[y,y+\epsilon]\bigr)
\approx\frac{\epsilon^2\,p_{X,Y}(x,y)}{\epsilon\,p_Y(y)}
=\epsilon\,\frac{p_{X,Y}(x,y)}{p_Y(y)}.
$$

Inside the strip, the probability of a short $x$-interval is its length
$\epsilon$ times $p_{X,Y}(x,y)/p_Y(y)$. That ratio is the probability per unit
length of $X$ given $Y=y$, so we define the *conditional density* as

$$
p_{X\mid Y}(x\mid y) = \frac{p_{X,Y}(x,y)}{p_Y(y)}, \qquad p_Y(y) > 0.
$$

<p align="right">(36.2.2)</p>

<a id="eq_mdl-cond_density" name="eq_mdl-cond_density"></a>

For every fixed $y$ with $p_Y(y)>0$, this is a valid density in $x$: it is
non-negative, and by the marginal rule [Eq. 36.2.1](#eq_mdl-marginal) it integrates
to $p_Y(y)/p_Y(y)=1$. Geometrically, we slice the joint density along the
horizontal line $Y=y$ and rescale that cross-section to unit area. For the
dart, the horizontal line $Y=y$ cuts across the board on the chord
$[-\sqrt{1-y^2},\sqrt{1-y^2}]$, so

$$
p_{X\mid Y}(x\mid y)=\frac{1/\pi}{(2/\pi)\sqrt{1-y^2}}=\frac{1}{2\sqrt{1-y^2}}
\qquad\textrm{for } |x|\le\sqrt{1-y^2}.
$$

Given $Y=y$, the horizontal position $X$ is uniform along the chord at height
$y$. Because that chord shrinks as $|y|$ grows, observing $Y$ changes
the distribution of $X$.

Rearranging [Eq. 36.2.2](#eq_mdl-cond_density) gives the *chain rule*
$p_{X,Y}(x,y)=p_{X\mid Y}(x\mid y)\,p_Y(y)$. Writing the joint density both
ways, $p_{X\mid Y}\,p_Y=p_{Y\mid X}\,p_X$, and solving for $p_{X\mid Y}$ yields
*Bayes' rule for densities*,

$$
p_{X\mid Y}(x\mid y) = \frac{p_{Y\mid X}(y\mid x)\,p_X(x)}{p_Y(y)}.
$$

<p align="right">(36.2.3)</p>

<a id="eq_mdl-bayes_density" name="eq_mdl-bayes_density"></a>

Just as Bayes' theorem did for discrete variables in [Section 1.6](06_chapter_preliminaries.md#sec_prob), this
identity turns a model of how $Y$ is generated from $X$ into a distribution
over $X$ after seeing $Y$.

In the special case where observing $Y$ tells us nothing new about $X$, so that
$p_{X\mid Y}(x\mid y)=p_X(x)$ whenever $p_Y(y)>0$, we call the two variables
*independent* and write $X\perp Y$. By the chain rule, independence is
equivalent to saying that the joint density factorizes,
$p_{X,Y}(x,y)=p_X(x)\,p_Y(y)$ (up to sets of probability zero): multiply by
$p_Y(y)$ to go one way and divide by it to go the other.

Intuitively, independence means that the conditional density of $X$ is the same
function of $x$, with the same location and the same shape, at every height
$y$. Consider the joint density $p_{X,Y}(x,y)=4xy$ on the unit square
$[0,1]^2$. Its marginal is $p_Y(y)=\int_0^1 4xy\,dx=2y$, which gives
$p_{X\mid Y}(x\mid y)=4xy/(2y)=2x$ regardless of $y$, so $X\perp Y$. The dart
is the opposite case: its conditional density is uniform at every $y$, yet it
lives on a chord whose length depends on $y$.

As [Figure: Conditioning as slicing](#fig_mdl-prob-conditional-slice) shows, having the same shape is not
enough for independence. For a correlated pair, the conditional densities at
three heights share the same shape but have shifted centers, so the pair is
dependent; only when the joint density factorizes do all three slices coincide.

![Conditioning as slicing. Left: a joint density with three horizontal slices at $y_0=-1,0,1$. Right: each slice renormalized to unit area is the conditional density $p(x\mid y_0)$. Top: a correlated pair; the three conditionals have the same shape but shifted centers, so the conditional depends on $y_0$ and the pair is dependent. Bottom: a pair whose joint factorizes; the three conditionals coincide, which is independence.](img/mdl-prob-conditional-slice.svg)

<a id="fig_mdl-prob-conditional-slice" name="fig_mdl-prob-conditional-slice"></a>

Independence also gives a clean formula for the density of a sum. When
$X\perp Y$, the pair $(X,X+Y)$ has joint density $p_X(x)\,p_Y(s-x)$ at $(x,s)$,
and integrating out $x$ via [Eq. 36.2.1](#eq_mdl-marginal) leaves the *convolution*
$p_{X+Y}(s)=\int p_X(x)\,p_Y(s-x)\,dx$.

#### Conditional Expectation <a id="subsec_mdl-conditional-expectation" name="subsec_mdl-conditional-expectation"></a>

A regression model predicts a target from an input. To stay consistent with the
previous subsection, we keep $X$ as the target and $Y$ as the observed input
(whereas the main text writes the pair the other way around). Training with
squared loss searches for a function $h$ that makes $\mathbb{E}[(X-h(Y))^2]$ as
small as possible. Which function is best? Within any thin strip $Y\approx y$,
the model must predict a single number for an entire spread of possible
targets. For any random variable $X$, the constant $c$ closest to it in mean
squared distance is its mean $\mu_X$, since expanding the square around $\mu_X$
gives $\mathbb{E}[(X-c)^2]=\textrm{Var}(X)+(\mu_X-c)^2$. That suggests
predicting the average of $X$ inside each strip. Accordingly, the *conditional
expectation* of $X$ given $Y=y$ is the mean of the conditional density,

$$
\mathbb{E}[X\mid Y{=}y] = \int x\,p_{X\mid Y}(x\mid y)\,dx.
$$

<p align="right">(36.2.4)</p>

<a id="eq_mdl-cond_exp" name="eq_mdl-cond_exp"></a>

It is simply the average of $X$ among all outcomes with $Y=y$. As $y$ varies,
$\mathbb{E}[X\mid Y{=}y]$ traces out a function of $y$; evaluated at the random
variable $Y$, it becomes a random variable $\mathbb{E}[X\mid Y]$ that depends
on $Y$ alone. The same strip average defines
$\mathbb{E}[g(X,Y)\mid Y{=}y]=\int g(x,y)\,p_{X\mid Y}(x\mid y)\,dx$ for any
function $g$. Because a factor $h(Y)$ is constant within each strip, it pulls
straight out of the conditional expectation:

$$
\mathbb{E}[h(Y)\,g(X,Y)\mid Y]=h(Y)\,\mathbb{E}[g(X,Y)\mid Y].
$$

Similarly, the spread of $X$ within a strip is the *conditional variance*
$\textrm{Var}(X\mid Y)=\mathbb{E}[X^2\mid Y]-(\mathbb{E}[X\mid Y])^2$, which
is just the computational variance identity of [Section 36.1](#sec_mdl-random_variables) applied inside each
strip.

Intuitively, averaging the strip averages should recover the overall average,
and the overall variance should split into the spread within strips plus the
spread between them. Both statements hold, and the second turns out to be
especially useful.

**Proposition (laws of total expectation and variance).** *Let $X,Y$ have a
joint density, and let $X$ have finite variance (for discrete pairs, the same
identities hold with integrals replaced by sums). Then*

$$
\begin{aligned}
\mathbb{E}[X] &= \mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr], \\
\textrm{Var}(X) &= \mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr] + \textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr).
\end{aligned}
$$

<p align="right">(36.2.5)</p>

<a id="eq_mdl-tower" name="eq_mdl-tower"></a>

**Proof.** For the first identity, known as the *tower property*, write out the
inner expectation and apply the chain rule
$p_{X\mid Y}(x\mid y)\,p_Y(y)=p_{X,Y}(x,y)$ to reassemble the strips into the
joint density:

$$
\mathbb{E}\bigl[\mathbb{E}[X\mid Y]\bigr]
 = \int\!\Bigl(\int x\,p_{X\mid Y}(x\mid y)\,dx\Bigr)p_Y(y)\,dy
 = \iint x\,p_{X,Y}(x,y)\,dx\,dy
 = \mathbb{E}[X].
$$

Values of $y$ with $p_Y(y)=0$, where the conditional density is undefined,
contribute to neither side because $Y$ lands there with probability zero. The
same computation with $g(x,y)$ in place of $x$ gives
$\mathbb{E}\bigl[\mathbb{E}[g(X,Y)\mid Y]\bigr]=\mathbb{E}[g(X,Y)]$. For the
second identity, expand both terms on the right. Applying the tower property to
$X^2$ gives

$$
\begin{aligned}
\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
&=\mathbb{E}\bigl[\mathbb{E}[X^2\mid Y]\bigr]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr] \\
&=\mathbb{E}[X^2]-\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr].
\end{aligned}
$$

Applying $\textrm{Var}(Z)=\mathbb{E}[Z^2]-(\mathbb{E}[Z])^2$ ([Section 36.1](#sec_mdl-random_variables)) to the random variable
$\mathbb{E}[X\mid Y]$, whose mean is $\mathbb{E}[X]$ by the tower property,
gives

$$
\textrm{Var}\bigl(\mathbb{E}[X\mid Y]\bigr)
=\mathbb{E}\bigl[(\mathbb{E}[X\mid Y])^2\bigr]-\mathbb{E}[X]^2 .
$$

Adding the two lines, the middle term $\mathbb{E}[(\mathbb{E}[X\mid Y])^2]$
cancels and leaves $\mathbb{E}[X^2]-\mathbb{E}[X]^2=\textrm{Var}(X)$.
$\blacksquare$

The second identity is often called *Eve's law*, after the pattern E, V, V, E
on its right-hand side. It splits the total variance of $X$ into two pieces:
the average variance within each strip, which knowing $Y$ can never remove, and
the variance of the strip averages themselves, which is the portion that $Y$
explains. Statisticians use this decomposition to attribute variation in data
to groups under the name analysis of variance. As we now show, the same
decomposition also settles our regression question.

**Proposition (the conditional mean is the best squared-error predictor).**
*Let $X$ have finite variance, and let $h$ be any function with
$\mathbb{E}[h(Y)^2]<\infty$. Then*

$$
\mathbb{E}\bigl[(X-h(Y))^2\bigr]
=\mathbb{E}\bigl[\textrm{Var}(X\mid Y)\bigr]
+\mathbb{E}\bigl[(\mathbb{E}[X\mid Y]-h(Y))^2\bigr].
$$

<p align="right">(36.2.6)</p>

<a id="eq_mdl-best_predictor" name="eq_mdl-best_predictor"></a>

**Proof.** Write $m(Y)=\mathbb{E}[X\mid Y]$ and split the prediction error into
two parts, $X-h(Y)=(X-m(Y))+(m(Y)-h(Y))$. Squaring produces two squared terms
and a cross term, and only the cross term requires care. The expectation of the
first square is $\mathbb{E}[\textrm{Var}(X\mid Y)]$ by the tower property. The
cross term $2(X-m(Y))(m(Y)-h(Y))$ has conditional mean zero: the factor
$m(Y)-h(Y)$ depends on $Y$ alone and pulls out of the strip average, leaving
$\mathbb{E}[X-m(Y)\mid Y]=m(Y)-m(Y)=0$. By the tower property, its overall mean
is zero as well. $\blacksquare$

Look at the two terms on the right. The first does not depend on $h$ at all,
while the second is non-negative and vanishes when $h(Y)=\mathbb{E}[X\mid Y]$.
Thus the conditional mean is the optimal predictor under squared error, and no
predictor can achieve a lower expected squared error than the average
within-strip variance. A network trained with squared loss is therefore
estimating $\mathbb{E}[\textrm{target}\mid\textrm{input}]$, which is how
[Section 2.1](07_chapter_linear-regression.md#sec_linear_regression) interprets its model (written there as
$\mathbb{E}[y\mid\mathbf x]$).

Two examples make this decomposition concrete. First, return to the dart and
try to predict $X$ from $Y$. Given $Y=y$, the horizontal coordinate $X$ is
uniform on a chord symmetric about $0$, so $\mathbb{E}[X\mid Y=y]=0$. A uniform
variable on an interval of half-width $w$ has variance $w^2/3$, which gives
$\textrm{Var}(X\mid Y=y)=(1-y^2)/3$. By symmetry
$\mathbb{E}[X^2]=\mathbb{E}[Y^2]=\tfrac12\mathbb{E}[R^2]=\tfrac14$, so Eve's
law yields

$$
\textrm{Var}(X)=\mathbb{E}\Bigl[\frac{1-Y^2}{3}\Bigr]+\textrm{Var}(0)
=\frac{1-1/4}{3}+0=\frac14 .
$$

All of the variance stays in the unexplained term. Knowing $Y$ narrows the
range of $X$ without ever shifting its center, so the best squared-error
predictor of $X$ from $Y$ is the constant $0$, even though $X$ and $Y$ are
dependent.

For a second example, draw a binary label $Z$ that equals $1$ with probability
$0.2$ and $0$ with probability $0.8$. Given $Z=1$, draw $X$ from the normal
distribution $\mathcal N(3,1)$ with mean $3$ and variance $1$; given $Z=0$,
draw $X$ from $\mathcal N(-1,1)$. This mixture produces the two-bump density of
[Figure: A probability density $p(x)$](#fig_mdl-prob-pdf-area). Its overall mean is
$0.2\cdot3+0.8\cdot(-1)=-0.2$. Within each component the variance is $1$, so
$\mathbb{E}[\textrm{Var}(X\mid Z)]=1$. Between the components, $\mathbb{E}[X\mid
Z]$ takes the values $3$ and $-1$, whose variance is
$0.2\cdot0.8\cdot(3-(-1))^2=2.56$. The total variance is therefore $3.56$, and
the label $Z$ explains $2.56/3.56=72\%$ of it. In a sample of one million
draws, the empirical within- and between-component terms will land near $1$ and
$2.56$. Before running the code, ask yourself: will their sum match the sample
variance only roughly, or exactly?

<a id="mdl-random-variables-conditional-expectation" name="mdl-random-variables-conditional-expectation"></a>

```python
n = 10**6
z = rng.uniform(size=n) < 0.2                          # component label Z
x = np.where(z, rng.normal(3, 1, n), rng.normal(-1, 1, n))
w = np.array([np.mean(~z), np.mean(z)])                # P(Z=0), P(Z=1)
cond_mean = np.array([x[~z].mean(), x[z].mean()])      # E[X | Z]
within = w @ np.array([x[~z].var(), x[z].var()])       # E[Var(X | Z)]
between = w @ (cond_mean - x.mean())**2                # Var(E[X | Z])
print(f'Var(X) {x.var():.3f} = within {within:.3f} + between {between:.3f}')
```

Exactly. Each piece lands close to its theoretical value ($1$ and $2.56$),
with sampling noise in the third decimal place, yet their sum equals the sample
variance in every run up to rounding in the last printed digit. Eve's law is an
exact identity for the sample itself, with the empirical group fractions and
group variances playing the roles of probabilities and conditional variances.

### Covariance and Correlation <a id="covariance-and-correlation" name="covariance-and-correlation"></a>

The conditional mean describes how the average of $X$ moves with $Y$, which
makes it an entire function. Often we prefer a single summary number: do $X$
and $Y$ tend to be large together, or does one tend to be large when the other
is small? The covariance is that number. It has two limitations that the rest
of this section addresses or exposes: it carries the units of both variables,
which the correlation removes, and it detects only straight-line trends, which
no rescaling can fix.

#### Covariance <a id="subsec_mdl-covariance" name="subsec_mdl-covariance"></a>

[Section 1.6](06_chapter_preliminaries.md#sec_prob) defined the *covariance* as the expected product of the two
deviations from their means. For discrete $X,Y$ taking $(x_i,y_j)$ with
probability $p_{ij}$, it is

$$\sigma_{XY} = \textrm{Cov}(X, Y) = \sum_{i, j} (x_i - \mu_X)(y_j-\mu_Y)\,p_{ij} = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y],$$

<p align="right">(36.2.7)</p>

<a id="eq_mdl-cov_def" name="eq_mdl-cov_def"></a>

where the second form follows by expanding the product, just as in the
computational form of the variance. In particular,
$\textrm{Cov}(X,X)=\textrm{Var}(X)$. Throughout this section we assume both
variances are finite; since $|xy|\le(x^2+y^2)/2$, the expectation of $XY$ is
then guaranteed to exist.

As a concrete example, let $X\in\{1,3\}$ and $Y\in\{-1,3\}$ with joint
probabilities

$$
\begin{aligned}
P(X{=}1, Y{=}{-}1) &= \tfrac{\theta}{2}, &\quad P(X{=}1, Y{=}3) &= \tfrac{1-\theta}{2}, \\
P(X{=}3, Y{=}{-}1) &= \tfrac{1-\theta}{2}, &\quad P(X{=}3, Y{=}3) &= \tfrac{\theta}{2},
\end{aligned}
$$

for a parameter $\theta\in[0,1]$. We will refer to this as the *four-cell
example*. Each variable takes its two values with probability $\tfrac12$, so
$\mu_X=2$ and $\mu_Y=1$. The expectation of the product is

$$
\mathbb{E}[XY]=\tfrac12\bigl(-\theta+3(1-\theta)-3(1-\theta)+9\theta\bigr)=4\theta,
$$

which gives $\textrm{Cov}(X,Y)=4\theta-2$: it is $+2$ at $\theta=1$, $-2$ at
$\theta=0$, and $0$ at $\theta=\tfrac12$.

For continuous variables with a joint density, the sum becomes a double
integral,

$$
\sigma_{XY} = \iint (x-\mu_X)(y-\mu_Y)\,p_{X,Y}(x, y)\,dx\,dy ,
$$

<p align="right">(36.2.8)</p>

<a id="eq_mdl-cov_cont" name="eq_mdl-cov_cont"></a>

averaging the product of deviations over the joint density. For our dart, both
coordinates have mean $0$, and
$\textrm{Cov}(X,Y)=\mathbb{E}[XY]=\frac1\pi\iint_{\textrm{disk}}xy\,dx\,dy=0$,
because the integrand is odd in $x$ while the disk is symmetric. Yet $X$ and
$Y$ are dependent, as the shrinking chords showed. Covariance looks only for a
linear trend, and the dart's circular dependence has none, so zero covariance
does not imply independence ([Section 1.6](06_chapter_preliminaries.md#sec_prob) gives a discrete example,
$Y=X^2$). [Figure: The dart's coordinates are dependent, yet unpredictable in mean and…](#fig_mdl-prob-dart-three-questions) shows both facts on the
disk.

![The dart's coordinates are dependent, yet unpredictable in mean and uncorrelated. (a) The chord at height $Y=0.9$ confines $X$ to $|X|\le0.44$, while a chord near the middle is far longer, so $X$ depends on $Y$. Every chord is centered on $x=0$ (green dots), so $\mathbb{E}[X\mid Y]=0$. (b) The product $xy$ is positive on two quadrants and negative on the other two, all of equal area, so $\mathrm{Cov}(X,Y)=0$.](img/mdl-prob-dart-three-questions.svg)

<a id="fig_mdl-prob-dart-three-questions" name="fig_mdl-prob-dart-three-questions"></a>

Covariance also carries the units of both variables. In
[Figure: Top row: scatter clouds of $(X,Y)$ pairs with covariance tuned…](#fig_mdl-prob-covariance), the bottom row plots the exact same draws as
the top row, but with $Y$ restated in cents instead of dollars. Every sample
covariance jumps by a factor of $100$, even though none of the point clouds
changes shape. Without the units, only the sign of a covariance is meaningful;
the correlation coefficient below removes the units altogether.

![Top row: scatter clouds of $(X,Y)$ pairs with covariance tuned negative, zero, and positive (left to right), $Y$ in dollars: negative covariance tilts the cloud down-right, zero leaves it round, positive tilts it up-right. Bottom row: the identical draws with $Y$ restated in cents. Every sample covariance is multiplied by $100$ while each panel's correlation $\rho$ (in its top corner) is unchanged: the magnitude of covariance carries units, only its sign is scale-free.](img/mdl-prob-covariance.svg)

<a id="fig_mdl-prob-covariance" name="fig_mdl-prob-covariance"></a>

Covariance is linear in each argument. Adding a constant shifts both the
variable and its mean by the same amount, so shifts drop out of the deviations,
while multiplicative factors pull straight out:
$\textrm{Cov}(cX+d,Y)=c\,\textrm{Cov}(X,Y)$. Likewise, the deviation of a sum
is the sum of the deviations, so
$\textrm{Cov}(X+Z,Y)=\textrm{Cov}(X,Y)+\textrm{Cov}(Z,Y)$ by linearity of
expectation, and the same rules hold in the second slot. Moreover, independent
variables always have zero covariance: whenever the joint density factorizes,
the double integral for $\mathbb{E}[XY]$ splits into
$\mathbb{E}[X]\,\mathbb{E}[Y]$.

Covariance also completes the rule for the variance of a sum. Write
$\tilde X=X-\mu_X$ and $\tilde Y=Y-\mu_Y$. By linearity, $X+Y$ has mean
$\mu_X+\mu_Y$ and therefore deviation $\tilde X+\tilde Y$. Expanding
$\mathbb{E}[(\tilde X+\tilde Y)^2]=\mathbb{E}[\tilde X^2]+2\,\mathbb{E}[\tilde X\tilde Y]+\mathbb{E}[\tilde Y^2]$
yields

$$
\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y).
$$

<p align="right">(36.2.9)</p>

<a id="eq_mdl-var_sum" name="eq_mdl-var_sum"></a>

When $X$ and $Y$ are independent, the covariance vanishes and the variances
simply add.

The most important consequence of this rule is what happens when we average
many draws. Expanding the square of a sum of $n$ deviations in the same way
gives $\textrm{Var}(\sum_i X_i)=\sum_i\sum_j\textrm{Cov}(X_i,X_j)$. Suppose
$X_1,\ldots,X_n$ are independent with common variance $\sigma^2$. Every cross
term vanishes, so the sum has variance $n\sigma^2$, and scaling by $c=1/n$
divides that variance by $n^2$. The average
$\bar X_n=\frac1n\sum_{i=1}^n X_i$ therefore has variance

$$
\textrm{Var}(\bar X_n)=\frac{1}{n^2}\cdot n\sigma^2=\frac{\sigma^2}{n}.
$$

<p align="right">(36.2.10)</p>

<a id="eq_mdl-var_mean" name="eq_mdl-var_mean"></a>

Averaging $n$ independent draws divides the variance by $n$ and the standard
deviation by $\sqrt n$: to halve the typical error, you need four times as many
draws. This $\sigma/\sqrt n$ scaling underpins every *Monte Carlo* estimate, in
which an average of simulated samples stands in for an expectation
([Monte Carlo Estimation](#subsec_mdl-monte-carlo)). For our dart, the average distance of $n$
independent throws has variance $1/(18n)$, so $556$ darts suffice to bring its
standard deviation down to $0.01$. Notice that the $\sigma/\sqrt n$ rate
requires a finite variance. The *law of large numbers* itself, which states
that $\bar X_n$ converges to the mean, requires only a finite mean
([Section 36.5](#sec_mdl-statistics)). The Cauchy distribution has neither, and
averages of its draws never settle down no matter how large $n$ becomes.

#### Correlation <a id="correlation" name="correlation"></a>

Whether the covariance $4\theta-2$ in our four-cell example counts as large
depends on the units of $X$ and $Y$. To strip away the units, we divide by the
two standard deviations, which carry the exact same units. The *correlation
coefficient* is

$$\rho(X, Y) = \frac{\textrm{Cov}(X, Y)}{\sigma_{X}\sigma_{Y}}.$$

<p align="right">(36.2.11)</p>

<a id="eq_mdl-cor_def" name="eq_mdl-cor_def"></a>

[Section 1.6](06_chapter_preliminaries.md#sec_prob) stated that $\rho$ always lies between $-1$ and $1$. Let us
prove that bound and see exactly when equality holds.

**Proposition (correlation bound).** *For any $X,Y$ with finite, nonzero
variances, $-1\le\rho(X,Y)\le 1$. Equality holds if and only if $Y=cX+d$ with
probability one for constants $c\ne0$ and $d$, with $\rho=1$ when $c>0$ and
$\rho=-1$ when $c<0$.*

**Proof.** A variance is never negative, so $\textrm{Var}(tX+Y)\ge 0$ for every
real $t$. Applying the variance-of-a-sum rule and the affine scaling rule turns
this into a quadratic in $t$,

$$
\textrm{Var}(tX+Y) = \textrm{Var}(X)\,t^2 + 2\,\textrm{Cov}(X,Y)\,t + \textrm{Var}(Y) \;\ge\; 0
\quad\textrm{for every } t.
$$

A quadratic with a positive leading coefficient that never dips below zero can
have at most one real root, so its discriminant must be non-positive:

$$
\bigl(2\,\textrm{Cov}(X,Y)\bigr)^2 - 4\,\textrm{Var}(X)\,\textrm{Var}(Y)\le 0,
\qquad\textrm{that is}\qquad
\textrm{Cov}(X,Y)^2 \le \textrm{Var}(X)\,\textrm{Var}(Y).
$$

Dividing both sides by $\sigma_X^2\sigma_Y^2$ gives $\rho^2\le 1$. If
$\rho^2=1$, the discriminant vanishes and the quadratic has a double root
$t^\star$ satisfying $\textrm{Var}(t^\star X+Y)=0$. A random variable with zero
variance is constant with probability one, so $Y=-t^\star X+d$ with probability
one, and $t^\star\ne0$ because $\textrm{Var}(Y)>0$. Conversely, if $Y=cX+d$
with $c\ne0$, then $\textrm{Cov}(X,Y)=c\,\textrm{Var}(X)$ and
$\sigma_Y=|c|\sigma_X$, giving $\rho=c/|c|=\pm1$. $\blacksquare$

The correlation measures how tightly $X$ and $Y$ hug a straight line, together
with the sign of that line's slope, but it ignores the magnitude of the slope:
$Y=0.5X$ and $Y=2X$ both have $\rho=1$. In the four-cell example, $\sigma_X=1$
and $\sigma_Y=2$, so $\rho=(4\theta-2)/2=2\theta-1$, sweeping from $-1$ to $1$
as $\theta$ goes from $0$ to $1$. [Figure: Correlation measures the tightness and sign of a linear relation, not…](#fig_mdl-prob-correlation) highlights
two blind spots of $\rho$: two point clouds with the same correlation but
different slopes, and a cloud lying on a parabola whose correlation is zero.

![Correlation measures the tightness and sign of a linear relation, not its slope: (a) and (b) have the same $\rho\approx0.9$ at slopes $0.5$ and $2$. It also misses a nonlinear relation: in (c) $Y$ is a function of $X$ and $\rho\approx0$.](img/mdl-prob-correlation.svg)

<a id="fig_mdl-prob-correlation" name="fig_mdl-prob-correlation"></a>

Notice that the proof above is the classic proof of the Cauchy--Schwarz
inequality $|\mathbf u^\top\mathbf v|\le\|\mathbf u\|\,\|\mathbf v\|$, and this
is no coincidence: correlation is literally a cosine. On the space of mean-zero
random variables with finite variance, the expected product acts as an inner
product (treating two variables as identical when they agree with probability
one). For the centered variables $\tilde X$ and $\tilde Y$, this inner product
is $\langle \tilde X,\tilde Y\rangle=\mathbb{E}[\tilde X\tilde Y]=\textrm{Cov}(X,Y)$,
the induced length is the standard deviation
$\|\tilde X\|=\sqrt{\mathbb{E}[\tilde X^2]}=\sigma_X$, and the correlation is
the cosine $\langle \tilde X,\tilde Y\rangle/(\|\tilde X\|\,\|\tilde Y\|)$.
Geometrically, uncorrelated variables are orthogonal, and $\rho=\pm1$ means
they are parallel.

#### The Covariance Matrix <a id="the-covariance-matrix" name="the-covariance-matrix"></a>

When we track $n$ variables at once, there is a covariance for every pair, and
the natural way to organize them is in a matrix. For a random vector
$\mathbf X=(X_1,\ldots,X_n)^\top$ with mean $\boldsymbol\mu$, the *covariance
matrix* is the expected outer product of the deviation with itself,

$$
\boldsymbol\Sigma=\mathbb{E}\bigl[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\bigr],
\qquad \Sigma_{ij}=\textrm{Cov}(X_i,X_j).
$$

<p align="right">(36.2.12)</p>

<a id="eq_mdl-cov_matrix" name="eq_mdl-cov_matrix"></a>

Its diagonal holds the individual variances, while the off-diagonal entries
hold the pairwise covariances. Because $\textrm{Cov}(X_i,X_j)=\textrm{Cov}(X_j,X_i)$,
the matrix is symmetric. It is also positive semidefinite: for any fixed vector
$\mathbf a$, the scalar projection $\mathbf a^\top\mathbf X=\sum_i a_iX_i$ has
deviation $\mathbf a^\top(\mathbf X-\boldsymbol\mu)$, so

$$
\textrm{Var}(\mathbf a^\top\mathbf X)
 = \mathbb{E}\bigl[\mathbf a^\top(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top\mathbf a\bigr]
 = \mathbf a^\top \boldsymbol\Sigma\,\mathbf a \;\ge\; 0 .
$$

In words, the quadratic form $\mathbf a^\top\boldsymbol\Sigma\,\mathbf a$ is
simply the variance of the data projected onto the direction $\mathbf a$, and a
variance can never be negative. For the dart,
$\boldsymbol\Sigma=\operatorname{diag}(\tfrac14,\tfrac14)$: its coordinates are
uncorrelated and equally spread. Later in the book, the eigenvectors of
$\boldsymbol\Sigma$ appear as the directions of principal component analysis
([Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank)) and as the axes of the multivariate Gaussian's
elliptical contours ([Section 36.3](#sec_mdl-distributions)).

### Transformations of Random Variables <a id="transformations-of-random-variables" name="transformations-of-random-variables"></a>

Machine learning transforms random variables constantly: an activation function
acts on a pre-activation, a sampler reshapes uniform noise, and a normalizing
flow warps a simple Gaussian into a complex data distribution. If $X$ has a
known density and we set $Y=g(X)$, what is the density of $Y$?

#### The One-Dimensional Rule <a id="subsec_mdl-change-of-variables" name="subsec_mdl-change-of-variables"></a>

The first guess you might try, $p_Y(y)=p_X(g^{-1}(y))$, is wrong, and our dart
already shows why. Its distance can be generated as $R=\sqrt U$ with $U$
uniform on $[0,1]$, yet this map turns the flat density of $U$ into the slanted
density $2r$. The reason is that probability mass, not density height, is
conserved under a transformation. A narrow interval of width $\Delta x$ around
$x$ carries probability about $p_X(x)\,\Delta x$, and $g$ sends it to an
interval of width about $\Delta y=|g'(x)|\,\Delta x$ around $y=g(x)$, which
must carry the same probability:

$$
p_Y(y)\,|g'(x)|\,\Delta x\approx p_X(x)\,\Delta x .
$$

Wherever $g$ stretches the line, the same probability is spread over a wider
interval, so the density must thin out by the stretch factor $|g'(x)|$;
wherever $g$ compresses the line, the density must rise.
[Figure: Change of variables](#fig_mdl-prob-change-of-variables) illustrates these two equal-area
strips for $Y=e^X$.

![Change of variables. An interval of width $\Delta x$ under $p_X$ (bottom) is mapped by $g$ to an interval of width $\Delta y=g'(x)\,\Delta x$ under $p_Y$ (left). The two shaded areas are the same probability, so where $g$ stretches ($\Delta y>\Delta x$) the density $p_Y$ must be lower by the factor $|g'(x)|$. Here $X\sim\mathcal N(0,1)$ and $Y=e^X$.](img/mdl-prob-change-of-variables.svg)

<a id="fig_mdl-prob-change-of-variables" name="fig_mdl-prob-change-of-variables"></a>

**Proposition (change of variables in one dimension).** *Let $X$ have a
density $p_X$ that is continuous on an open interval $I$ with $P(X\in I)=1$,
and let $g:I\to\mathbb{R}$ be continuously differentiable with $g'\ne0$ on
$I$, so that $g$ is strictly monotone and one-to-one. Then $Y=g(X)$ has the
density*

$$
p_Y(y) = p_X\!\big(g^{-1}(y)\big)\,\left|\frac{d g^{-1}}{dy}(y)\right|
$$

<p align="right">(36.2.13)</p>

<a id="eq_mdl-cov_density_1d" name="eq_mdl-cov_density_1d"></a>

*on the interval $g(I)$, and $0$ outside it.*

**Proof.** Suppose first that $g$ is increasing. Then $g(X)\le y$ holds
precisely when $X\le g^{-1}(y)$, so the c.d.f.s satisfy $F_Y(y)=F_X(g^{-1}(y))$
for $y\in g(I)$. Differentiating via the chain rule and $F_X' = p_X$
([Section 36.1](#sec_mdl-random_variables)) gives $p_Y(y)=p_X(g^{-1}(y))\,\frac{dg^{-1}}{dy}(y)$.
If $g$ is decreasing instead, then $g(X)\le y$ holds when $X\ge g^{-1}(y)$, so
$F_Y(y)=1-F_X(g^{-1}(y))$. Its derivative introduces a minus sign, which
cancels the negative sign of $dg^{-1}/dy$; taking the absolute value covers
both cases at once. In either case, $F_Y$ is continuously differentiable on
$g(I)$, which carries all of the probability, so by the fundamental theorem of
calculus its derivative is a density of $Y$. $\blacksquare$

Read in words, the new density at $y$ is the old density evaluated at the point
that maps to $y$, multiplied by the local compression factor of the inverse
map. Since $dg^{-1}/dy=1/g'(x)$ at $x=g^{-1}(y)$, this is the exact same
$1/|g'(x)|$ factor we obtained from the stretching argument.

Inverse-transform sampling is a change of variables, and the rule immediately
recovers the dart's distance density from its sampler. Take $X=U$ uniform on
$I=(0,1)$ and $g(u)=\sqrt u$, so $g^{-1}(r)=r^2$ and $|dg^{-1}/dr|=2r$.
Equation [Eq. 36.2.13](#eq_mdl-cov_density_1d) gives $p_R(r)=1\cdot 2r$, the density
of the dart's distance.

When $g$ is not one-to-one, several input points can map to the same output
$y$, and their probability contributions simply add:

$$
p_Y(y)=\sum_{x:\,g(x)=y}\frac{p_X(x)}{|g'(x)|},
$$

for values $y$ with finitely many preimages, each satisfying $g'(x)\ne0$. For
$Y=X^2$ and $y>0$, the two preimages $\pm\sqrt y$ both have $|g'|=2\sqrt y$, so
$p_Y(y)=[p_X(\sqrt y)+p_X(-\sqrt y)]/(2\sqrt y)$. The hypothesis $g'\ne0$
really matters. The ReLU activation has $g'=0$ on the entire negative half-line
$(-\infty,0)$, collapsing all of that mass onto the single point $0$ and
producing a point atom rather than a pure density
(Exercise [Rectified Gaussian](#ex_mdl-random-variables-rectified-gaussian)).

As a worked example, let $X\sim\mathcal N(0,1)$ have the standard normal
density $p_X(x)=e^{-x^2/2}/\sqrt{2\pi}$, and set $Y=e^X$. Here
$g^{-1}(y)=\log y$ and $|dg^{-1}/dy|=1/y$ for $y>0$, so the change-of-variables
rule produces the *log-normal* density

$$
p_Y(y) = \frac{1}{y\sqrt{2\pi}}\,\exp\!\Big(-\tfrac12(\log y)^2\Big), \qquad y>0.
$$

The leading factor $1/y$ is the change-of-variables correction. Setting the
derivative of $\log p_Y(y)=-\log y-\tfrac12(\log y)^2+\textrm{const}$ to zero
gives $\log y=-1$, so the true density peaks at $y=e^{-1}\approx0.368$. By
contrast, the naive guess $p_X(\log y)$ peaks at $y=1$, and it is not even a
valid density: substituting $y=e^x$, its total area is
$\int p_X(x)\,e^x\,dx=\mathbb{E}[e^X]=e^{1/2}\approx1.65$ (completing the
square gives $x-x^2/2=\tfrac12-\tfrac12(x-1)^2$).

The same calculation gives all moments
$\mathbb{E}[Y^k]=\mathbb{E}[e^{kX}]=e^{k^2/2}$, every one of them finite. Even
so, the upper tail $P(Y>t)=P(X>\log t)$ decays more slowly than any exponential
in $t$. The log-normal distribution is therefore heavy-tailed, yet unlike the
Cauchy distribution it still has finite moments of every order.

Let us plot a histogram of $10^5$ samples of $e^X$ alongside both candidate
curves. We already know the naive curve encloses $0.65$ too much area; before
looking at the figure, try guessing where that excess sits.

<a id="random-variables-change-of-variables" name="random-variables-change-of-variables"></a>

```python
y = np.exp(rng.standard_normal(10**5))                 # Y = e^X
edges = np.linspace(0, 5, 101)
mids = (edges[:-1] + edges[1:]) / 2
hist = np.histogram(y, edges)[0] / (len(y) * (edges[1] - edges[0]))
p_X = lambda x: np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
d2l.plot(mids, [hist, p_X(np.log(mids)) / mids, p_X(np.log(mids))],
         'y', 'p(y)', figsize=(5, 3),
         legend=['histogram of exp(X)', 'log-normal', 'naive p_X(log y)'])
```

The histogram tracks the log-normal density closely up to sampling noise, with
its peak well to the left of $y=1$, near $e^{-1}$. The naive curve puts the
peak in the wrong place: because it equals the true density multiplied by $y$,
it falls below the data for $y<1$ and rises above it for $y>1$, by a factor
that keeps growing into the tail.

#### The Multivariate Rule <a id="the-multivariate-rule" name="the-multivariate-rule"></a>

In several dimensions, a transformation stretches areas and volumes rather than
lengths, so the stretch factor becomes a determinant. Start with the simplest
case, a linear map $\mathbf Y=\mathbf A\mathbf X$ with
$\mathbf A=\operatorname{diag}(2,3)$. This map turns a unit square into a
$2\times3$ rectangle of area $6=\det\mathbf A$. Because the rectangle must
carry the same probability as the original square, the density of $\mathbf Y$
must be one-sixth the density of $\mathbf X$ at the corresponding point:
$p_{\mathbf Y}(\mathbf y)=p_{\mathbf X}(\mathbf A^{-1}\mathbf y)/6$.

For a nonlinear map, the local stretch varies from point to point, and the
change-of-variables theorem for multiple integrals accounts for it
([Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus)). Let $g$ be a continuously differentiable
bijection between two regions of $\mathbb{R}^n$ with a continuously
differentiable inverse, and write $J_{g^{-1}}$ for the Jacobian matrix of
partial derivatives of the inverse. Locally, $g^{-1}$ scales volume by
$|\det J_{g^{-1}}|$, so substituting $\mathbf x=g^{-1}(\mathbf y)$ in an
integral over the preimage of a region $\mathcal D$ gives

$$
\int_{g^{-1}(\mathcal D)} f(\mathbf x)\,d\mathbf x=\int_{\mathcal D} f\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

Now let $\mathbf Y=g(\mathbf X)$. The event $\mathbf Y\in\mathcal D$ is the
same as the event $\mathbf X\in g^{-1}(\mathcal D)$, so applying the theorem
with $f=p_{\mathbf X}$ yields

$$
P(\mathbf Y\in \mathcal D)=\int_{g^{-1}(\mathcal D)}p_{\mathbf X}(\mathbf x)\,d\mathbf x
=\int_{\mathcal D} p_{\mathbf X}\bigl(g^{-1}(\mathbf y)\bigr)\,\bigl|\det J_{g^{-1}}(\mathbf y)\bigr|\,d\mathbf y .
$$

The integrand on the right is therefore the density of $\mathbf Y$:

$$
\begin{aligned}
p_{\mathbf Y}(\mathbf y) &= p_{\mathbf X}\!\big(g^{-1}(\mathbf y)\big)\,\big|\det J_{g^{-1}}(\mathbf y)\big|, \\
\log p_{\mathbf Y}(\mathbf y) &= \log p_{\mathbf X}(\mathbf x) - \log\big|\det J_{g}(\mathbf x)\big| \\
&\quad\textrm{(equivalently, at }\mathbf x = g^{-1}(\mathbf y)\textrm{)}.
\end{aligned}
$$

<p align="right">(36.2.14)</p>

<a id="eq_mdl-cov_density" name="eq_mdl-cov_density"></a>

The second line uses $J_{g^{-1}}(\mathbf y)=J_g(\mathbf x)^{-1}$. Passing a
sample through $g$ simply subtracts the log of the local volume stretch from
its log-density. Because $\log|\det(J_2 J_1)| = \log|\det J_1| + \log|\det J_2|$,
a composition of maps subtracts the sum of their log-determinants. This is the
exact mechanism by which *normalizing flows* compute exact likelihoods: they
stack invertible layers whose log-determinants are cheap to evaluate
(Rezende, 2015), and
[Continuous Normalizing Flows](35_chapter_mdl-dynamics.md#sec_mdl-continuous-normalizing-flows) builds one whose layers are the
steps of a differential equation.
Exercise [Affine coupling layer and Box--Muller](#ex_mdl-random-variables-affine-coupling) implements a coupling
layer from scratch.

Our dart provides one last illustration. Describe its position in polar
coordinates, the distance $R$ and the angle $\Theta$, via
$(x,y)=(r\cos\theta,r\sin\theta)$. The Jacobian determinant of this map from
$(r,\theta)$ to $(x,y)$ is
$\cos\theta\cdot r\cos\theta-(-r\sin\theta)\sin\theta=r$, so the multivariate
rule yields

$$
p_{R,\Theta}(r,\theta)=\frac1\pi\cdot r=2r\cdot\frac{1}{2\pi},
\qquad 0\le r\le1,\ 0\le\theta<2\pi .
$$

The joint density factorizes cleanly. The angle $\Theta$ is uniform on
$[0,2\pi)$, the distance $R$ recovers the density $2r$ once more (now straight
from a Jacobian), and the two variables are independent. In Cartesian
coordinates, the dart's $X$ and $Y$ were dependent; in the right coordinate
system, the exact same dart is described by two independent variables.

This section leaves one central question about averages open. We now know that
the average of $n$ independent draws has variance $\sigma^2/n$
[Eq. 36.2.10](#eq_mdl-var_mean), but we do not yet know its distribution. Chebyshev's
inequality ([Section 36.1](#sec_mdl-random_variables)) turns that variance into a
bound of $\sigma^2/(n\epsilon^2)$ on the probability that the average errs by
$\epsilon$ or more, yet for bounded or Gaussian draws this bound is far too
pessimistic: the true error probability drops exponentially fast in $n$. We
will determine which distribution an average approaches in
[Gaussian](#subsec_mdl-gaussian-clt), and establish the exponential decay rate in
[Section 36.9](#sec_mdl-concentration-generalization). Before tackling either,
however, we need a richer catalog of distributions than the dart alone.

### Summary <a id="summary-2" name="summary-2"></a>

Marginal densities come from integrating out unneeded variables, and
conditional densities come from slicing the joint density along a thin strip
and renormalizing. The conditional mean is the optimal squared-error predictor,
and the law of total variance splits a variable's variance into the part that
the conditioning variable explains and the part it cannot. Covariance and
correlation measure linear association rather than general dependence, and
averaging $n$ independent draws with finite variance reduces the variance to
$\sigma^2/n$. Under a smooth invertible map, a density is divided by the local
volume stretch, given by the absolute Jacobian determinant. Our dart brings all
of these ideas together: its Cartesian coordinates are dependent yet
uncorrelated, while in polar coordinates they become two independent variables.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-random-variables-uncorrelated-dependent" name="ex_mdl-random-variables-uncorrelated-dependent"></a>**Uncorrelated but dependent.** Whitening, for example with the
   principal components of [Section 33.5](30_chapter_mdl-linear-algebra.md#sec_mdl-svd-low-rank), makes
   coordinates uncorrelated. The following pair has Gaussian coordinates
   and zero covariance. Let $X \sim \mathcal{N}(0, 1)$, let $S$ be a random
   sign independent of $X$ with $P(S = 1) = P(S = -1) = \tfrac12$, and let
   $Y = SX$.
    1. Show that $Y \sim \mathcal{N}(0, 1)$ by computing its c.d.f., and
       that $\textrm{Cov}(X, Y) = 0$.
    1. Compare $P(|X| \le 1, |Y| \le 1)$ with
       $P(|X| \le 1)\,P(|Y| \le 1)$. Are $X$ and $Y$ independent?
    1. Show that $X + Y$ has an atom at $0$, so that $X + Y$ is not
       Gaussian. With probability one the point $(X, Y)$ lies on one of the
       two lines $y = \pm x$, and a double integral over a line is zero,
       because a line has no area. Conclude that the pair $(X, Y)$ has no
       joint density, although each coordinate has one.

1. <a id="ex_mdl-random-variables-using-textrmvar-x-y" name="ex_mdl-random-variables-using-textrmvar-x-y"></a>**Averaging correlated estimates.** The text derives
   $\textrm{Var}(\bar X_n) = \sigma^2/n$ for independent draws. Averages of
   dependent estimates behave differently.
    1. Let $Y_1, \ldots, Y_n$ each have variance $\sigma^2$, with
       correlation $\rho$ between every pair, as the predictions of $n$
       ensemble members trained on the same data might. Show that

       $$\textrm{Var}\Bigl(\frac1n\sum_{i=1}^n Y_i\Bigr) = \sigma^2\Bigl(\rho + \frac{1-\rho}{n}\Bigr).$$

       What does averaging achieve as $n \to \infty$?
    1. Use $\mathbf{a}^\top \boldsymbol\Sigma\, \mathbf{a} \ge 0$ for the
       covariance matrix $\boldsymbol\Sigma$ of $Y_1, \ldots, Y_n$ to show
       that $\rho \ge -1/(n-1)$. Give variables that attain this bound.

1. <a id="ex_mdl-random-variables-sigmoid-gaussian" name="ex_mdl-random-variables-sigmoid-gaussian"></a>[code] **Sigmoid of a Gaussian.** Let $X \sim \mathcal{N}(0, s^2)$ be
   the pre-activation of a sigmoid unit, and let
   $Y = \operatorname{sigmoid}(X)$, whose inverse is
   $\operatorname{logit}(y) = \log\bigl(y/(1-y)\bigr)$.
    1. Use [Eq. 36.2.13](#eq_mdl-cov_density_1d) to find the density $p_Y$ on
       $(0, 1)$.
    1. For which $s$ is $y = \tfrac12$ a local minimum of $p_Y$? Writing
       $\log p_Y$ as a function of $z = \operatorname{logit}(y)$ simplifies
       the computation.
    1. Modify the `#random-variables-change-of-variables` cell to compare a
       histogram of $Y$ with $p_Y$ for $s \in \{1, \sqrt{2}, 3\}$. What does
       the histogram at $s = 3$ imply for the derivative
       $\operatorname{sigmoid}'(X) = Y(1 - Y)$, through which
       backpropagation passes the gradient of these units?

1. <a id="ex_mdl-random-variables-best-predictor" name="ex_mdl-random-variables-best-predictor"></a>**Explained variance.** ● A regression model $h$ predicts a target $X$
   from an input $Y$. The fraction of the variance that it explains is
   $R^2 = 1 - \mathbb{E}\bigl[(X - h(Y))^2\bigr]/\textrm{Var}(X)$.
    1. Use [Eq. 36.2.6](#eq_mdl-best_predictor) and the law of total variance
       [Eq. 36.2.5](#eq_mdl-tower) to show that every predictor has
       $R^2 \le \textrm{Var}\bigl(\mathbb{E}[X \mid Y]\bigr)/\textrm{Var}(X)$.
       Evaluate this ceiling for the two-component mixture of the text,
       predicting $X$ from the label $Z$, and for the dart, predicting $X$
       from $Y$.
    1. Given the input, the target is $-1$ or $+1$ with probability
       $\tfrac12$ each. Which prediction minimizes the expected squared
       error, and how often does the target take that value? Which
       predictions minimize the expected absolute error
       $\mathbb{E}\bigl[|X - h(Y)|\bigr]$?

1. <a id="ex_mdl-random-variables-affine-coupling" name="ex_mdl-random-variables-affine-coupling"></a>[code] **Affine coupling layer and Box--Muller.** ● Normalizing flows
   stack invertible maps whose log-determinants in
   [Eq. 36.2.14](#eq_mdl-cov_density) are cheap to compute. The affine coupling
   layer of RealNVP (Dinh, 2017) maps $\mathbf{x} \in
   \mathbb{R}^2$ to

   $$y_1 = x_1, \qquad y_2 = x_2\, e^{s(x_1)} + t(x_1),$$

   where $s$ and $t$ are arbitrary functions, for example small neural
   networks.
    1. Write down the inverse map and the Jacobian $J_g(\mathbf{x})$. Show
       that $\log|\det J_g(\mathbf{x})| = s(x_1)$, however complicated $s$
       and $t$ are.
    1. Let $X_1$ and $X_2$ be independent standard normal variables, and
       take $s(x_1) = \tanh(x_1)$ and $t(x_1) = x_1^2/2$. Use
       [Eq. 36.2.14](#eq_mdl-cov_density) to write $\log p_{\mathbf{Y}}(\mathbf{y})$
       in closed form. With NumPy, evaluate $p_{\mathbf{Y}}$ on a grid over
       $[-6, 6] \times [-12, 24]$ with spacing $0.02$ and check that its
       Riemann sum is close to $1$. Check the log-determinant against the
       determinant of a finite-difference Jacobian at a few random points.
    1. The first coordinate passes through the layer unchanged. What is the
       distribution of $Y_1$, whatever $s$ and $t$ are? How must a second
       coupling layer be arranged so that the composition can change both
       marginals, and what is the log-determinant of the composition?
    1. Flows can also run from uniform noise to Gaussians. Let $U_1, U_2$
       be independent and uniform on $(0, 1)$, and set
       $R = \sqrt{-2\log U_1}$, $\Theta = 2\pi U_2$, and
       $(Z_1, Z_2) = (R\cos\Theta, R\sin\Theta)$. Find the density of $R$
       with the one-dimensional rule, then the joint density of
       $(R, \Theta)$, and change to Cartesian coordinates with the polar
       Jacobian of the text to show that $Z_1$ and $Z_2$ are independent
       standard normal variables. This is the Box--Muller method. Check
       with $10^5$ samples that the sample covariance matrix of
       $(Z_1, Z_2)$ is close to the identity.

[Discussions](https://d2l.discourse.group/t/36880)

## Distributions <a id="sec_mdl-distributions" name="sec_mdl-distributions"></a>

In [Section 36.1](#sec_mdl-random_variables) and [Section 36.2](#sec_mdl-joint-distributions),
we developed a general language for random quantities: probability mass
functions, densities, expectations, and variances. Every predictive model in
deep learning speaks this language, whether it says so explicitly or not. A
binary classifier outputs a single number, the probability that the label is 1.
A language model outputs a probability for every token in its vocabulary,
constrained to sum to one. A regression network predicts a real number and is
trained by minimizing squared error. In each case, the model is implicitly
choosing a probability distribution for its labels, and that choice fixes the
loss function it minimizes. Which distributions are these, where do they come
from, and how do we compute their means and variances?

Surprisingly, a single coin flip will carry us through almost the entire
answer. Suppose a coin lands heads 9 times in 13 flips. If the coin is fair,
how unusual is that outcome? Answering this question requires the distribution
of the number of heads in repeated flips, which happens to be the exact same
distribution that governs how many test examples a classifier gets right. As we
will see shortly, the probability of seeing 9 heads is about 9%.

The central idea of this section is that a handful of fundamental distributions
all grow out of that one coin flip. Counting heads over a fixed number of flips
gives the binomial distribution. Taking many flips that each rarely come up
heads leads to the Poisson distribution, and the waiting time until the next
rare event gives the exponential distribution. Adding up many ordinary flips
and rescaling them produces the Gaussian. Because each distribution is built
from simpler pieces, its mean and variance follow directly from the
construction, each time by a short and revealing argument.

Choosing the right distribution is not merely a matter of notation. A count
model whose variance is too small, for instance, will make every error bar
computed from it deceptively narrow. Three results in this section matter well
beyond it: the Poisson limit and its waiting times, the central limit theorem,
and the conditioning formula for Gaussian vectors. By contrast, the discrete
uniform, Gamma, and Laplace distributions can be skimmed on a first reading.

[Figure: Every distribution in this section grows out of a single coin flip](#fig_mdl-prob-family-tree) maps out how the distributions we will study
are constructed from one another.

![Every distribution in this section grows out of a single coin flip. Solid arrows construct a new distribution (through a sum, a waiting time, a random sign, a vector of coordinates, or equal probabilities), while dashed arrows take a limit as the number of trials or points grows. The Poisson and exponential distributions describe the same stream of events, counted in windows and timed between arrivals.](img/mdl-prob-family-tree.svg)

<a id="fig_mdl-prob-family-tree" name="fig_mdl-prob-family-tree"></a>

<a id="distributions-imports" name="distributions-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Discrete Distributions <a id="discrete-distributions" name="discrete-distributions"></a>

A discrete random variable takes values in a countable set, such as $\{0,1\}$
or $\{0,1,2,\dots\}$. Its distribution is specified by a probability mass
function (pmf) $P(X=k)\ge0$ satisfying $\sum_k P(X=k)=1$. Its mean is
$\mathbb{E}[X]=\sum_k k\,P(X=k)$, and its variance is
$\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$.
[Figure: Four probability mass functions on the running examples](#fig_mdl-prob-discrete-pmfs) previews the discrete distributions we
will meet in this part, evaluated on our running examples.

![Four probability mass functions on the running examples. Bernoulli$(9/13)$: a single flip of a coin matching the observed frequency of heads. Binomial$(13,\frac{1}{2})$: the number of heads in 13 fair flips, with the orange stem highlighting $P(X=9)=715/8192\approx0.087$. Poisson$(4)$: server requests per minute at an average rate of four. A categorical distribution over four classes produced by the logits $(2, 1, 0.1, -1)$, shown against the uniform probability $1/4$. The binomial and Poisson distributions peak near their means ($6.5$ and $4$) and share a vertical scale; the two panels with fewer outcomes share another.](img/mdl-prob-discrete-pmfs.svg)

<a id="fig_mdl-prob-discrete-pmfs" name="fig_mdl-prob-discrete-pmfs"></a>

#### Bernoulli <a id="bernoulli" name="bernoulli"></a>

The simplest random quantity has just two outcomes: a coin comes up heads or
tails, a user clicks an ad or ignores it, a classifier gets an example right or
wrong. A single number describes this experiment completely: the probability
$p$ of the outcome we label $1$.

A *Bernoulli* random variable $X\sim\mathrm{Bernoulli}(p)$ takes the value $1$
with probability $p$ and $0$ with probability $1-p$, where $0\le p\le1$. Both
cases combine neatly into a single formula:

$$
P(X=x) = p^{x}(1-p)^{1-x}, \qquad x\in\{0,1\}.
$$

<p align="right">(36.3.1)</p>

<a id="eq_mdl-bernoulli_pmf" name="eq_mdl-bernoulli_pmf"></a>

Here the exponent acts as a switch: when $x=1$ the formula reduces to $p$, and
when $x=0$ it reduces to $1-p$.

The moments are easy to compute (as in [Section 1.6](06_chapter_preliminaries.md#sec_prob)). The mean is simply
$\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$. Because $X$ takes only the values $0$
and $1$, we have $X^2=X$, so $\mathbb{E}[X^2]=p$ as well. The variance is
therefore $\textrm{Var}(X)=p-p^2=p(1-p)$, the product of the two outcome
probabilities. It vanishes when the outcome is certain ($p=0$ or $p=1$) and
reaches its maximum of $\tfrac14$ for a fair coin ($p=\tfrac12$).

In deep learning, a binary classifier outputs an estimate $\hat p$ of the
probability that the label $y$ equals $1$. By [Eq. 36.3.1](#eq_mdl-bernoulli_pmf),
the negative log-probability it assigns to the observed label is
$-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$, which is the *binary
cross-entropy* loss. Training a classifier with binary cross-entropy is
therefore equivalent to fitting a Bernoulli distribution to each label.

Two different coins will appear in what follows, and it pays to keep them
distinct. Our opening question asks about a fair coin, $p=\tfrac12$. By
contrast, the coin whose probability matches our observed data has
$p=9/13\approx0.69$, and a single flip of it has variance
$\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$.

#### Binomial <a id="binomial" name="binomial"></a>

Returning to our opening puzzle, we want to know the distribution of the number
of heads in 13 fair flips, and in particular how likely it is to see 9.

Let us start with the smallest nontrivial case, two flips. The four possible
outcomes are TT, HT, TH, and HH, giving

$$
P(X=0)=(1-p)^2,\qquad P(X=1)=2p(1-p),\qquad P(X=2)=p^2 .
$$

The factor of $2$ in $P(X=1)$ counts the two ways to arrange one head and one
tail, and by the binomial expansion the three probabilities sum to
$(p+1-p)^2=1$.

In general, the number of heads in $n$ flips is a sum of $n$ indicator
variables, one per flip. If the flips $X_1,\dots,X_n$ are independent and each
follows $\mathrm{Bernoulli}(p)$ with the same $p$, their sum follows the
*binomial* distribution:

$$
X = \sum_{i=1}^{n} X_i \sim \mathrm{Binomial}(n,p).
$$

<p align="right">(36.3.2)</p>

<a id="eq_mdl-binomial_sum" name="eq_mdl-binomial_sum"></a>

There are $\binom nk$ ways to choose which $k$ of the $n$ flips land heads, and
by independence each specific ordering has probability $p^k(1-p)^{n-k}$.
Multiplying the number of orderings by the probability of any one ordering
gives the binomial pmf:

$$
P(X=k) = \binom{n}{k}\,p^k(1-p)^{n-k}, \qquad k=0,1,\dots,n.
$$

<p align="right">(36.3.3)</p>

<a id="eq_mdl-binomial_pmf" name="eq_mdl-binomial_pmf"></a>

For $n=2$, this reproduces the three probabilities above. For our fair coin, 9
heads in 13 flips can occur in $\binom{13}{9}=715$ different orderings, each
with probability $2^{-13}=1/8192$, so

$$
P(X=9) = \frac{715}{8192} \approx 0.087 .
$$

The probability of seeing 9 heads *or more* is
$(715+286+78+13+1)/8192$, which equals $1093/8192\approx0.133$. Whether a tail probability of
$13.3\%$ is enough reason to doubt the fairness of the coin is a statistical
question that we set aside for now.

**Mean and variance.** Computing $\sum_k k\,P(X=k)$ directly from the pmf would
be tedious. Instead, the sum representation [Eq. 36.3.2](#eq_mdl-binomial_sum) gives
both moments in one line. Because expectation is linear for any collection of
random variables, dependent or not,

$$
\mathbb{E}[X] = \sum_{i=1}^n \mathbb{E}[X_i] = np .
$$

For the variance, recall from [Section 36.2](#sec_mdl-joint-distributions) that
independent variables have zero covariance, so the variance of a sum of
*independent* variables is the sum of their variances:

$$
\textrm{Var}(X) = \sum_{i=1}^n \textrm{Var}(X_i) = np(1-p).
$$

Thus $n$ independent flips have $n$ times the mean and $n$ times the variance
of a single flip. For 13 fair flips, the mean is $6.5$, the variance is $3.25$,
and the standard deviation is $\sqrt{3.25}\approx1.80$. Seeing 9 heads places
us $(9-6.5)/1.80\approx1.4$ standard deviations above the mean.

Notice that the two moment formulas rely on different assumptions, a
distinction that is easy to overlook. The mean $np$ holds even if the flips are
dependent, and if flip $i$ has its own probability $p_i$ the mean simply
becomes $\sum_i p_i$. The variance formula, however, critically requires
independence. If our 13 "flips" were actually a single fair flip copied 13
times, $X$ would take only the values $0$ or $13$, and its variance would be
$13^2\cdot\tfrac14=42.25$, thirteen times larger than $np(1-p)$.

**The successive ratio.** Evaluating [Eq. 36.3.3](#eq_mdl-binomial_pmf) directly
involves factorials, which overflow quickly when $n$ is large. Fortunately, we
can compute the entire pmf without a single factorial by looking at the ratio
of consecutive probabilities, where all factorials cancel:

$$
\frac{\binom{n}{k+1}}{\binom nk}
= \frac{k!\,(n-k)!}{(k+1)!\,(n-k-1)!} = \frac{n-k}{k+1},
\qquad\text{so}\qquad
\frac{P(X=k+1)}{P(X=k)} = \frac{n-k}{k+1}\cdot\frac{p}{1-p}.
$$

This ratio has a direct combinatorial meaning. Starting from a set of $k$
heads, we can pick any of the $n-k$ remaining tails and flip it to a head;
each resulting set of $k+1$ heads is reached in $k+1$ ways, and the factor
$p/(1-p)$ swaps the probability of a tail for that of a head. Starting from
$P(X=0)=(1-p)^n$ and multiplying repeatedly by this ratio generates the entire
pmf. Moreover, the ratio exceeds $1$ while $k+1<(n+1)p$ and drops below $1$
thereafter, proving that the binomial pmf rises smoothly to a single peak near
its mean and then falls.

The recursion takes just three lines of Python. We package it as a reusable
function, since we will compare both the Poisson limit and the Gaussian bell
against it below.

<a id="distributions-binomial" name="distributions-binomial"></a>

```python
def binomial_pmf(n, p, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) by the successive ratio."""
    pmf = [(1 - p) ** n]
    for k in range(kmax):
        pmf.append(pmf[-1] * max(n - k, 0) / (k + 1) * p / (1 - p))
    return np.array(pmf)

n, p = 13, 0.5
pmf = binomial_pmf(n, p, n)
print(f'P(X=9): by the ratio {pmf[9]:.4f}, by counting {math.comb(13, 9) / 2**13:.4f}')
print(f'P(X>=9) = {pmf[9:].sum():.4f}')
print(f'mean np = {n * p}, variance np(1-p) = {n * p * (1 - p)}')
```

As expected, the ratio recursion reproduces $715/8192\approx0.0873$ and the
tail probability $0.1334$.

#### Poisson <a id="poisson" name="poisson"></a>

Many real-world counts have no natural upper limit $n$. Suppose a web server
receives requests at an average rate of $\lambda=4$ per minute, with no fixed
cap on how many might arrive. How likely is a completely silent minute, or a
sudden burst of 10 or more requests?

To connect this to our coin-flipping machinery, imagine dividing the minute
into $n$ tiny subintervals. Our model makes two simplifying assumptions: each
subinterval is short enough that two requests never arrive in the same slice,
and the slices act as independent trials with equal arrival probability $4/n$.
Under these assumptions, the total count in a minute follows
$\mathrm{Binomial}(n,4/n)$. Its mean is $n\cdot\tfrac4n=4$ for every $n$, and
its variance $4(1-\tfrac4n)$ creeps steadily toward $4$. The probability of a
silent minute is $(1-\tfrac4n)^n$, which equals $0.0115$ at $n=20$, $0.0169$ at
$n=100$, and $0.0182$ at $n=1000$, converging to $e^{-4}\approx0.0183$. The
probabilities stabilize as the slices grow finer, pointing to a clean limiting
distribution.

**Derivation of the limit.** Consider $\mathrm{Binomial}(n,\lambda/n)$ for a
fixed count $k$ as $n\to\infty$. Rewriting the binomial pmf exposes four
factors, three of which have elementary limits:

$$
\begin{aligned}
\binom{n}{k}\Bigl(\frac\lambda n\Bigr)^k\Bigl(1-\frac\lambda n\Bigr)^{n-k}
&= \underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to\,1}
  \cdot \frac{\lambda^k}{k!} \\
&\quad\cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{n}}_{\to\,e^{-\lambda}}
  \cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{-k}}_{\to\,1} .
\end{aligned}
$$

The first factor is a product of $k$ fractions that each approach $1$; the
third is the classic limit $(1-\lambda/n)^n\to e^{-\lambda}$ that defines the
exponential function; and the last approaches $1$ because $k$ is held fixed.
The same argument works for any sequence of success probabilities $p_n$ with
$np_n\to\lambda$, since $(1-p_n)^n\to e^{-\lambda}$ still holds. This result
is known as the *law of rare events*, and the surviving factors give the
*Poisson* pmf with rate $\lambda>0$:

$$
P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k=0,1,2,\dots
$$

<p align="right">(36.3.4)</p>

<a id="eq_mdl-poisson_pmf" name="eq_mdl-poisson_pmf"></a>

We write $X\sim\mathrm{Poisson}(\lambda)$. Whenever a count arises from many
independent opportunities, each individually unlikely, with a fixed expected
total $\lambda$, the Poisson distribution appears. Its probabilities sum to one
immediately from the Taylor series $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$.

**Mean and variance.** We can read both moments directly from the pmf. In the
sum for $\mathbb{E}[X]$, the $k=0$ term vanishes, the factor $k$ cancels
against $k!$, and shifting the index to $j=k-1$ leaves the total probability
of a Poisson variable:

$$
\mathbb{E}[X] = \sum_{k\ge1} k\,\frac{e^{-\lambda}\lambda^k}{k!}
= \lambda\sum_{k\ge1}\frac{e^{-\lambda}\lambda^{k-1}}{(k-1)!}
= \lambda\sum_{j\ge0}\frac{e^{-\lambda}\lambda^{j}}{j!} = \lambda .
$$

Applying the exact same trick to $k(k-1)$ yields
$\mathbb{E}[X(X-1)]=\lambda^2$, from which the variance follows:

$$
\textrm{Var}(X) = \mathbb{E}[X(X-1)] + \mathbb{E}[X] - \mathbb{E}[X]^2
= \lambda^2+\lambda-\lambda^2 = \lambda .
$$

A defining signature of the Poisson distribution is that its mean and variance
are equal. For our web server, $P(X=0)=e^{-4}\approx0.018$,
$P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$, and $P(X\ge10)\approx0.008$: a
silent minute happens roughly once an hour, and a burst of ten or more requests
about once every two hours. This equality of mean and variance is also a sharp
diagnostic. If observed request counts over many minutes show a variance
several times larger than their mean, then at least one of our modeling
assumptions has broken down (perhaps traffic fluctuates over the hour, or
requests trigger cascading follow-up requests), and error bars from a Poisson
model will be dangerously narrow. The standard remedy, letting the Poisson rate
itself be random, is explored in exercise
[Gamma--Poisson mixture](#ex_mdl-distributions-gamma-poisson-mixture).

**The Poisson process.** Extending our slicing picture across the entire
timeline with rate $\lambda$ per unit time gives a model of events arriving in
continuous time. Any window of length $t$ contains $nt$ slices, so its event
count is $\mathrm{Binomial}(nt,\lambda/n)$, which converges to
$\mathrm{Poisson}(\lambda t)$. Non-overlapping windows draw from disjoint
slices, making their counts independent. This continuous-time stream of events
is the *Poisson process* with rate $\lambda$. In the next part, we will see
that the waiting times between its events follow the exponential distribution.

Like the binomial, the Poisson pmf obeys a simple successive ratio,
$P(X=k+1)/P(X=k)=\lambda/(k+1)$. Let us use it to compute our server
probabilities and check the moments against $100{,}000$ simulated minutes.

<a id="distributions-poisson" name="distributions-poisson"></a>

```python
rng = np.random.default_rng()

def poisson_pmf(lam, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) = e^-lam by the ratio lam/(k+1)."""
    pmf = [math.exp(-lam)]
    for k in range(kmax):
        pmf.append(pmf[-1] * lam / (k + 1))
    return np.array(pmf)

pmf = poisson_pmf(4.0, 60)
print(f'P(0) = {pmf[0]:.3f}, P(4) = {pmf[4]:.3f}, P(X>=10) = {pmf[10:].sum():.3f}')
counts = rng.poisson(4.0, 100000)
print(f'100,000 simulated minutes: mean {counts.mean():.2f}, '
      f'variance {counts.var(ddof=1):.2f}')
```

The simulated counts have both mean and variance right around $4$.

**The binomial-to-Poisson limit.** How quickly does $\mathrm{Binomial}(n,4/n)$
converge to $\mathrm{Poisson}(4)$? Let us overlay their pmfs and measure the
discrepancy using the *total-variation distance*,
$\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$, which equals the
largest difference between the probabilities that the two distributions assign
to any event.

<a id="distributions-binomial-to-poisson" name="distributions-binomial-to-poisson"></a>

```python
ns, ks = (5, 20, 100), np.arange(15)
d2l.plot(ks, [binomial_pmf(n, 4 / n, 14) for n in ns] + [poisson_pmf(4.0, 14)],
         xlabel='k', ylabel='P(X=k)', fmts=('o-', 's--', '^-.', 'k*:'),
         legend=[f'Binomial({n}, 4/{n})' for n in ns] + ['Poisson(4)'],
         figsize=(5, 3))
for n in (20, 100, 1000):
    tv = 0.5 * np.abs(binomial_pmf(n, 4 / n, 60) - poisson_pmf(4.0, 60)).sum()
    print(f'n = {n:4d}: total-variation distance {tv:.3f}')
```

At $n=5$, the binomial cannot exceed five requests and its peak sits noticeably
too high. By $n=100$, the two pmfs are visually indistinguishable. The
total-variation distance drops from $0.056$ at $n=20$ to $0.010$ at $n=100$ and
$0.001$ at $n=1000$, shrinking roughly in proportion to $1/n$.

#### Categorical and Multinomial <a id="categorical-and-multinomial" name="categorical-and-multinomial"></a>

A classifier with $K$ classes, or a language model predicting the next token
from a vocabulary, chooses among more than two outcomes. The categorical
distribution is simply a $K$-sided coin.

A *categorical* random variable takes values in $\{1,\dots,K\}$ with
probabilities specified by a vector $\mathbf p=(p_1,\dots,p_K)$, where
$p_k\ge0$ and $\sum_k p_k=1$:

$$
P(X=k) = p_k .
$$

<p align="right">(36.3.5)</p>

<a id="eq_mdl-categorical_pmf" name="eq_mdl-categorical_pmf"></a>

When $K=2$, this reduces to the Bernoulli distribution. In neural networks, we
rarely predict probabilities directly; instead, the network outputs
unconstrained real scores $z_1,\dots,z_K$ called *logits*, and converts them
into a categorical distribution via the *softmax* function:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} .
$$

<p align="right">(36.3.6)</p>

<a id="eq_mdl-softmax" name="eq_mdl-softmax"></a>

Exponentiating guarantees that every entry is positive, and dividing by the
sum ensures they add to one. For example, the logits $\mathbf z=(2,1,0.1,-1)$
produce $\mathbf p\approx(0.638,0.235,0.095,0.032)$. Writing the true class as
a one-hot vector $\mathbf y$, the negative log-probability assigned to the
observed label is $-\log p_y=-\sum_k y_k\log p_k$, which is the *softmax
cross-entropy* loss of [The Cross-Entropy Loss](08_chapter_linear-classification.md#subsec_softmax-regression-loss-func). Just as
binary cross-entropy fits a Bernoulli distribution, softmax cross-entropy fits
a categorical distribution to each label.

**The discrete uniform.** The simplest categorical distribution gives every
outcome the same probability. On $\{1,\dots,n\}$ with $p_k=1/n$, this is the
*discrete uniform* distribution $\mathrm{Unif}\{1,\dots,n\}$: a fair die, or an
index drawn uniformly at random. Its mean and variance follow from the standard
sums $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ and
$\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$:

$$
\begin{aligned}
\mathbb{E}[X] &= \frac1n\sum_{i=1}^n i = \frac{n+1}{2}, \\
\textrm{Var}(X) &= \frac{(n+1)(2n+1)}{6} - \frac{(n+1)^2}{4} \\
&= \frac{(n+1)\bigl(2(2n+1)-3(n+1)\bigr)}{12} = \frac{n^2-1}{12}.
\end{aligned}
$$

The mean sits right at the midpoint, while the variance grows like $n^2$
because the outcomes span a range of length $n-1$. For a fair six-sided die,
the mean is $3.5$ and the variance is $35/12\approx2.92$.

**The multinomial.** Just as repeating a Bernoulli trial $n$ times yields the
binomial, drawing $n$ independent samples from a categorical distribution and
tallying how often each class appears yields the *multinomial* distribution.
The count vector $\mathbf x=(x_1,\dots,x_K)$, constrained by $\sum_k x_k=n$,
has pmf

$$
P(\mathbf x) = \frac{n!}{x_1!\cdots x_K!}\,\prod_{k=1}^{K} p_k^{x_k}.
$$

<p align="right">(36.3.7)</p>

<a id="eq_mdl-multinomial_pmf" name="eq_mdl-multinomial_pmf"></a>

As with the binomial, the leading multinomial coefficient counts the number of
orderings of $n$ draws that yield the counts $\mathbf x$, and the product gives
the probability of any single ordering. For $K=2$, the coefficient reduces to
$\binom{n}{x_1}$ and we recover the binomial ($13!/(9!\,4!)=715$). Looking at
any single class $k$ in isolation, each draw either lands in class $k$ or does
not, so $x_k\sim\mathrm{Binomial}(n,p_k)$ with $\mathbb{E}[x_k]=np_k$ and
$\textrm{Var}(x_k)=np_k(1-p_k)$. Across all classes jointly, the count vector
has mean $n\mathbf p$ and covariance matrix
$n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$, derived
in exercise [Covariance of the multinomial](#ex_mdl-distributions-multinomial-covariance). Notice that
every off-diagonal entry is negative: because the total number of draws $n$ is
fixed, extra counts in one class must come at the expense of the others. When
$n=1$, the count vector is simply the one-hot encoding of a single categorical
draw.

Let us compute the softmax probabilities for our example logits and draw
$10{,}000$ samples from the resulting categorical distribution to check the
empirical frequencies.

<a id="distributions-categorical" name="distributions-categorical"></a>

```python
z = np.array([2.0, 1.0, 0.1, -1.0])          # logits for K = 4 classes
p_cat = np.exp(z) / np.exp(z).sum()           # softmax
draws = rng.choice(4, size=10000, p=p_cat)
print('softmax p   =', p_cat.round(3))
print('frequencies =', (np.bincount(draws, minlength=4) / 10000).round(3))
```

The empirical frequencies match $\mathbf p$ to within about a percentage point.

### Continuous Distributions <a id="continuous-distributions" name="continuous-distributions"></a>

A continuous random variable is described by a probability density function
$p(x)\ge0$ satisfying $\int p(x)\,dx=1$. Probabilities are areas under the
density curve, and expectations and variances are integrals, as in
[Section 36.1](#sec_mdl-random_variables). We begin with the exponential distribution,
because the Poisson process has already handed it to us.

#### Exponential <a id="exponential" name="exponential"></a>

Let us return to our web server. The Poisson distribution tells us how many
requests arrive in a minute. An engineer configuring a timeout asks a closely
related question about the same stream of traffic: how long will we wait until
the next request arrives?

Remarkably, the two questions share an answer. Waiting more than one minute for
the next request is the exact same event as observing zero requests during that
minute, so $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$, the Poisson
probability we already computed. [Figure: One stream of requests arriving at an average rate of four per…](#fig_mdl-prob-poisson-timeline)
illustrates how both distributions describe a single stream of events.

![One stream of requests arriving at an average rate of four per minute, viewed two ways. (a) Event times over three minutes: the unit windows contain $N = 4$, $2$, and $5$ requests, while $T_1$, $T_2$, and $T_3$ are the first three waiting times. (b) The number of requests in a minute follows Poisson$(4)$, so a silent minute has probability $e^{-4}\approx0.018$. (c) The probability that a wait exceeds $t$ minutes is $e^{-4t}$, a straight line on a logarithmic axis; waiting longer than a minute and seeing a silent minute are the same event.](img/mdl-prob-poisson-timeline.svg)

<a id="fig_mdl-prob-poisson-timeline" name="fig_mdl-prob-poisson-timeline"></a>

The exact same reasoning applies to any duration $t\ge0$. In a Poisson process
with rate $\lambda$, the waiting time $T$ from time $0$ until the first event
exceeds $t$ if and only if the interval $[0,t]$ contains zero events. Since the
count in $[0,t]$ follows $\mathrm{Poisson}(\lambda t)$, we obtain

$$
P(T>t) = P\bigl(N(t)=0\bigr) = e^{-\lambda t}, \qquad t\ge0 .
$$

The cumulative distribution function is therefore $F(t)=1-e^{-\lambda t}$, and
differentiating it gives the density of the *exponential* distribution with
rate $\lambda>0$:

$$
p(t) = \lambda e^{-\lambda t}\quad (t\ge0),
\qquad
p(t) = 0\quad (t<0),
\qquad
F(t) = 1 - e^{-\lambda t},
\qquad T\sim\mathrm{Exp}(\lambda).
$$

<p align="right">(36.3.8)</p>

<a id="eq_mdl-exponential_pdf" name="eq_mdl-exponential_pdf"></a>

In other words, the density measures the rate at which the probability of an
empty window decays. Because future slices of a Poisson process after any
arrival are fresh independent trials, the waiting time after each event has the
same distribution: the gaps between consecutive arrivals are independent
$\mathrm{Exp}(\lambda)$ random variables.

**Mean and variance.** Two quick integrations by parts give the moments. Using
$\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$
and
$\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$,
the substitution $u=\lambda t$ yields

$$
\mathbb{E}[T] = \int_0^\infty t\,\lambda e^{-\lambda t}\,dt = \frac1\lambda,
\qquad
\mathbb{E}[T^2] = \frac{2}{\lambda^2},
\qquad
\textrm{Var}(T) = \frac{2}{\lambda^2}-\frac1{\lambda^2} = \frac1{\lambda^2}.
$$

As intuition demands, a higher arrival rate means shorter waits. At four
requests per minute, the average wait is $\tfrac14$ minute, or 15 seconds. The
median $m$ solves $F(m)=\tfrac12$, giving $m=\log2/\lambda\approx10.4$ seconds:
half of all waits last less than about 10 seconds even though the mean is 15.
Because the density peaks at $t=0$ and trails off in a long right tail, the
mean is pulled well above the median.

**Memorylessness.** Suppose you have already waited $s$ minutes without seeing
a request. What is the probability that you will have to wait at least $t$
minutes more?

$$
P(T>s+t \mid T>s)
= \frac{P(T>s+t)}{P(T>s)}
= \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}}
= e^{-\lambda t}
= P(T>t).
$$

Time already spent waiting tells you nothing at all about the remaining wait.
Among all continuous distributions on $(0,\infty)$, the exponential is the only
one with this *memoryless* property, as exercise
[Converse of memorylessness](#ex_mdl-distributions-memoryless-converse) proves. Memorylessness also
marks the boundary of where the model applies. A light bulb whose filament
wears down with use is more likely to fail in the next hour the older it gets,
so its lifetime is not exponential.

**The Gamma distribution.** What if we ask for the time $T_k$ until the $k$-th
request arrives? Since $T_k$ is the sum of $k$ independent exponential waits,
linearity of expectation and independence immediately give its mean $k/\lambda$
and variance $k/\lambda^2$. Its density also drops straight out of the Poisson
process: the $k$-th arrival occurs after time $t$ if and only if at most $k-1$
events occur in $[0,t]$, so

$$
P(T_k>t) = P\bigl(N(t)\le k-1\bigr) = \sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}.
$$

When we differentiate the $j$-th term with respect to $t$, the product rule
produces
$-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$.
Notice how the second piece cancels the first piece of the previous term. The
entire sum telescopes, leaving only the first piece of the final ($j=k-1$)
term:

$$
p(t) = -\frac{d}{dt}P(T_k>t) = \frac{\lambda^k\,t^{k-1}e^{-\lambda t}}{(k-1)!},
\qquad t>0 .
$$

For $k=1$, we recover the exponential density. To extend this family beyond
integer $k$, we replace $(k-1)!$ with the *Gamma function*
$\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$ for $z>0$. Integration by parts
shows that $\Gamma(z+1)=z\,\Gamma(z)$, and since $\Gamma(1)=1$, we have
$\Gamma(n+1)=n!$ for every nonnegative integer $n$. This defines the *Gamma
distribution* with shape $\alpha>0$ and rate $\beta>0$:

$$
p(t) = \frac{\beta^{\alpha}\,t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)},
\qquad t>0,
\qquad T\sim\mathrm{Gamma}(\alpha,\beta).
$$

<p align="right">(36.3.9)</p>

<a id="eq_mdl-gamma_pdf" name="eq_mdl-gamma_pdf"></a>

Substituting $u=\beta t$ reduces the integral of $p(t)$ to
$\Gamma(\alpha)/\Gamma(\alpha)=1$, and the same substitution yields
$\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ and
$\textrm{Var}(T)=\alpha/\beta^2$. When $\alpha=k$ and $\beta=\lambda$, these
match the moments of the $k$-th waiting time. For our web server, the 4th
request arrives after an average of $1$ minute with standard deviation $0.5$
minutes, and $P(T_4>1)=P(N(1)\le3)\approx0.43$: in 43% of minutes, fewer than
four requests arrive, even though four is the average.

**Sampling.** Recall from [Section 36.1](#sec_mdl-random_variables) that the
inverse-transform method converts a uniform draw $U$ into a sample from any
continuous distribution with an invertible c.d.f. $F$ by computing
$X=F^{-1}(U)$. For the exponential distribution, $F^{-1}(q)=-\log(1-q)/\lambda$,
so $T=-\log(1-U)/\lambda$. Although $1-U$ and $U$ have the same distribution,
writing $1-U$ matters in practice: random number generators return values in
$[0,1)$, where $U=0$ can occur and $-\log U$ would overflow to infinity.

If our connection between the Poisson process and the exponential distribution
is airtight, we should be able to run the construction backwards: generate
independent exponential gaps, accumulate them into arrival times, and recover
Poisson counts per minute. Let us test this with $60{,}000$ gaps at rate $4$
and inspect the first $10{,}000$ minutes.

<a id="distributions-exponential" name="distributions-exponential"></a>

```python
lam = 4.0                                       # requests per minute
gaps = -np.log(1 - rng.random(60000)) / lam     # inverse transform: Exp(lam)
times = np.cumsum(gaps)                         # event times, about 15,000 min
counts = np.bincount(times[times < 10000].astype(int), minlength=10000)
print(f'requests per minute: mean {counts.mean():.2f}, variance {counts.var(ddof=1):.2f}')
print(f'silent minutes {np.mean(counts == 0):.4f},   waits over 1 min '
      f'{np.mean(gaps > 1):.4f},   e^-4 = {math.exp(-4):.4f}')
print(f'mean wait {gaps.mean():.3f} min,   minutes with at most 3 requests '
      f'{np.mean(counts <= 3):.3f}')
```

The simulated counts indeed have mean and variance close to $4$. Both the
fraction of silent minutes and the fraction of waits longer than a minute sit
right around $e^{-4}$, and the fraction of minutes with at most three requests
matches the Gamma prediction $P(T_4>1)\approx0.43$. Generating exponential gaps
reproduces Poisson counts.

#### Uniform <a id="uniform" name="uniform"></a>

Every sampler in this section starts from the same raw material: a number drawn
uniformly at random from $[0,1)$. That distribution, generalized to any finite
interval, is the continuous uniform distribution.

The *uniform* distribution $U(a,b)$ on an interval $[a,b]$ with $a<b$ has a
constant density, fixed by the requirement that it integrate to one:

$$
p(x) = \begin{cases}\frac{1}{b-a} & x\in[a,b],\\ 0 & \text{otherwise.}\end{cases}
$$

<p align="right">(36.3.10)</p>

<a id="eq_mdl-cont_uniform_pdf" name="eq_mdl-cont_uniform_pdf"></a>

Every subinterval of equal length receives the same probability, namely its
length divided by $b-a$. Both moments follow by direct integration. For the
variance, it is cleaner to center the interval at its midpoint so that it runs
from $-c$ to $c$ with $c=\tfrac{b-a}2$:

$$
\mathbb{E}[X] = \int_a^b \frac{x}{b-a}\,dx = \frac{b^2-a^2}{2(b-a)} = \frac{a+b}{2},
\qquad
\textrm{Var}(X) = \int_{-c}^{c} \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}.
$$

In particular, $U(0,1)$ has mean $\tfrac12$ and variance $\tfrac1{12}$, while
$U(-\sqrt3,\sqrt3)$ has variance $(2\sqrt3)^2/12=1$. Notice how this formula is
the continuous limit of the discrete uniform: $n$ equally likely points spaced
$h$ apart have variance $h^2(n^2-1)/12$, which converges to $(b-a)^2/12$ as
the points fill $[a,b]$ with $nh=b-a$. Through the inverse transform, $U(0,1)$
can be reshaped into any continuous distribution, as we just did for the
exponential. Visually, the uniform has flat density, hard edges, and no tails
at all, so it looks nothing like a Gaussian. That makes it the ideal test case
when we watch the central limit theorem turn sums of uniforms into a bell curve
below.

#### Gaussian <a id="subsec_mdl-gaussian-clt" name="subsec_mdl-gaussian-clt"></a>

Our successive ratio computes any binomial probability to high precision, yet
it does not tell us what the distribution looks like as a whole. Is there a
simple closed-form expression for its shape near the peak? Remarkably, there
is, and only the mean and variance of the coin appear in it. This brings us to
the most important distribution in probability and machine learning.

**The log-ratio near the mean.** Let $q=1-p$, and measure the count by its
distance $x$ from the mean, so $k=np+x$. Substituting this into the binomial's
successive ratio gives

$$
\frac{P(X=k+1)}{P(X=k)} = \frac{(n-k)\,p}{(k+1)\,q}
= \frac{(nq-x)\,p}{(np+x+1)\,q}
= \frac{1-x/(nq)}{1+(x+1)/(np)} .
$$

When $x$ is on the order of the standard deviation $\sqrt{npq}$ and $n$ is
large, both $x/(nq)$ and $(x+1)/(np)$ are small. Taking the logarithm and
applying the linear approximation $\log(1+\epsilon)\approx\epsilon$ yields

$$
\log\frac{P(X=k+1)}{P(X=k)} \approx -\frac{x}{nq}-\frac{x+1}{np}
= -\frac{x}{npq}-\frac{1}{np},
$$

where we combined the fractions using $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$.
To leading order, each step from $\log P(X=k)$ to $\log P(X=k+1)$ changes
linearly with the distance $x$ from the mean, at slope $-1/(npq)$. What kind
of function has a linearly changing step? A parabola. Indeed, the parabola
$-x^2/(2npq)$ changes by

$$
-\frac{(x+1)^2-x^2}{2npq} = -\frac{x}{npq}-\frac{1}{2npq}
$$

as $x$ increases by $1$. This matches the step of $\log P$ up to a tiny
constant $(p-q)/(2npq)$, which vanishes altogether for a fair coin and in
general accumulates to only $O(1/\sqrt n)$ over the $\sqrt{npq}$ steps around
the peak. We conclude that

$$
\log P(X=np+x) \approx C-\frac{x^2}{2npq}
$$

for some constant $C$, at every count $k=np+x$ within a few standard deviations
of the mean, regardless of whether $np$ is an integer (for our 13 flips,
$np=6.5$). Exponentiating both sides, we see that near its peak the binomial
takes the shape of a bell curve, $e^{C}e^{-x^2/(2npq)}$, centered at the mean
with width set by its standard deviation $\sqrt{npq}$. Because we dropped
higher-order remainders informally, this is a derivation sketch rather than a
rigorous proof; the rigorous version is the *de Moivre–Laplace theorem*, the
earliest form of the central limit theorem.

**The normalizer.** To determine the constant $C$, we use the fact that the
probabilities must sum to one. Since integer counts are spaced $1$ apart, the
sum of the bell over all $k$ is closely approximated by the integral
$e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$. Everything therefore reduces to
evaluating $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$. At first glance this
integral looks hopeless, because $e^{-x^2/2}$ has no elementary antiderivative.
The classic trick is to compute $I^2$ instead: as a double integral over the
plane, switching to polar coordinates $x=r\cos\theta$, $y=r\sin\theta$ with
area element $dx\,dy=r\,dr\,d\theta$ makes the integrand elementary:

$$
\begin{aligned}
I^2 &= \int_{-\infty}^{\infty}\!\int_{-\infty}^{\infty} e^{-(x^2+y^2)/2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty e^{-r^2/2}\,r\,dr\,d\theta \\
&= 2\pi\,\Bigl[-e^{-r^2/2}\Bigr]_0^\infty = 2\pi .
\end{aligned}
$$

Hence $I=\sqrt{2\pi}$. The extra factor of $r$ from the polar Jacobian gives
$r\,e^{-r^2/2}$ the elementary antiderivative $-e^{-r^2/2}$, which
$e^{-x^2/2}$ alone lacks. Changing variables via $x=\sqrt{npq}\,u$ then gives
$\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$, fixing
$e^C=1/\sqrt{2\pi npq}$ and leaving

$$
P(X=np+x)\approx \frac{1}{\sqrt{2\pi npq}}\,e^{-x^2/(2npq)} .
$$

Let us test this on our 13 fair flips, where $npq=3.25$ and $k=9$ corresponds
to $x=2.5$: the bell gives $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$,
surprisingly close to the exact value $0.0873$ even for so small an $n$. Below,
we measure how quickly the bell approximation sharpens as $n$ grows.

<a id="mdl-distributions-gaussian-2" name="mdl-distributions-gaussian-2"></a>

```python
for n in (13, 100, 1000):
    k = np.arange(n + 1)
    bell = np.exp(-(k - n / 2)**2 / (n / 2)) / np.sqrt(np.pi * n / 2)
    exact = binomial_pmf(n, 0.5, n)
    peak = n // 2
    print(f'n = {n:4d}: relative error at the peak {abs(bell[peak] / exact[peak] - 1):.2%}')
print(f'n = 13, k = 9: bell {np.exp(-2.5**2 / 6.5) / np.sqrt(np.pi * 6.5):.4f},'
      f' exact {binomial_pmf(13, 0.5, 13)[9]:.4f}')
```

At $n=13$ and $k=9$, the bell is only about 3% low, and its relative error at
the peak falls from $1.7\%$ at $n=13$ to $0.25\%$ at $n=100$ and $0.03\%$ at
$n=1000$, shrinking roughly like $1/n$.

**The standard Gaussian.** The parabolic exponent suggests a natural rescaling.
The standardized count $Y^{(n)}=(X-np)/\sqrt{npq}$ has mean $0$ and variance
$1$ for every $n$, and its possible values are spaced $1/\sqrt{npq}$ apart.
In these units, our bell approximation reads
$P(X=k)\approx\phi(y)/\sqrt{npq}$ at $y=(k-np)/\sqrt{npq}$: a smooth density
$\phi(y)$ multiplied by the grid spacing, where

$$
\phi(y) = \frac{1}{\sqrt{2\pi}}\,e^{-y^2/2}.
$$

This is the density of the *standard Gaussian* $\mathcal N(0,1)$, the limiting
distribution of the standardized binomial. It integrates to one because
$I=\sqrt{2\pi}$, and its mean is $0$ by symmetry around the origin. For the
variance, integrating by parts with $u=x$ and $dv=x\,e^{-x^2/2}\,dx$ gives

$$
\int_{-\infty}^{\infty} x^2\,\frac{e^{-x^2/2}}{\sqrt{2\pi}}\,dx
= \frac{1}{\sqrt{2\pi}}\Bigl(\bigl[-x\,e^{-x^2/2}\bigr]_{-\infty}^{\infty}
+ \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\Bigr) = 0 + 1 = 1 .
$$

Thus the standard Gaussian has variance $1$. Shifting $Y$ by $\mu$ and scaling
by $\sigma>0$ produces $X=\mu+\sigma Y$. By the change-of-variables formula of
[Section 36.2](#sec_mdl-joint-distributions), its density is
$\phi((x-\mu)/\sigma)/\sigma$, which defines the general *Gaussian* (or normal)
distribution:

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\Bigl(-\frac{(x-\mu)^2}{2\sigma^2}\Bigr),
\qquad X\sim\mathcal N(\mu,\sigma^2).
$$

<p align="right">(36.3.11)</p>

<a id="eq_mdl-gaussian_pdf" name="eq_mdl-gaussian_pdf"></a>

Because $X=\mu+\sigma Y$, its mean is $\mu$ and its variance is $\sigma^2$: the
two parameters are directly the first two moments, with $\sigma$ controlling
the width of the bell.

**The central limit theorem.** Looking back at our derivation, surprisingly
little about coin flips entered the final shape beyond their mean and variance.
In fact, the general theorem needs nothing else. Let $X_1,X_2,\dots$ be
independent and identically distributed random variables with mean $\mu$ and
finite variance $0<\sigma^2<\infty$, and let $S_n=\sum_{i=1}^n X_i$. Then for
every real number $y$,

$$
\lim_{n\to\infty} P\Bigl(\frac{S_n-n\mu}{\sigma\sqrt n}\le y\Bigr) = \Phi(y)
= \int_{-\infty}^{y}\phi(u)\,du .
$$

<p align="right">(36.3.12)</p>

<a id="eq_mdl-clt" name="eq_mdl-clt"></a>

In words, the standardized sum of many independent copies of *any* distribution
with finite variance converges to the standard Gaussian. For Bernoulli
summands, this is the de Moivre–Laplace theorem; for the general proof, see
(Wasserman, 2013). Only the mean and variance of the individual summands
survive in the limit, which is why quantities built from many small independent
effects, such as sensor or measurement noise, so reliably look Gaussian.

**Sums of uniforms.** The central limit theorem is even more striking when
watched in action. Let us start from $U(0,1)$, which is completely flat with
sharp edges and zero tails, sum $n$ independent draws, standardize by the mean
$n/2$ and standard deviation $\sqrt{n/12}$, and compare the resulting
histograms with $\phi$.

<a id="mdl-distributions-gaussian-1" name="mdl-distributions-gaussian-1"></a>

```python
ns, x = (1, 2, 8, 32), np.arange(-4, 4, 0.01)
curves = []
for n in ns:                                   # standardized sums of n uniforms
    s = (rng.random((100000, n)).sum(1) - n / 2) / np.sqrt(n / 12)
    hist, edges = np.histogram(s, bins=80, range=(-4, 4), density=True)
    curves.append(np.interp(x, (edges[:-1] + edges[1:]) / 2, hist))
curves.append(np.exp(-x**2 / 2) / np.sqrt(2 * np.pi))     # N(0, 1) density
d2l.plot(x, curves, xlabel='standardized sum', ylabel='density',
         legend=[f'n = {n}' for n in ns] + ['N(0, 1)'])
```

At $n=1$ we see the flat plateau of the uniform, and at $n=2$ a sharp triangle.
Already by $n=8$, the histogram closely tracks the Gaussian bell, and by $n=32$
the two curves are indistinguishable at the resolution of the plot.

The finite-variance assumption, however, cannot be dropped. As we saw in
[Section 36.1](#sec_mdl-random_variables), averages of Cauchy draws never settle down
no matter how many samples we average, whereas the average of $n$ standard
Gaussians follows $\mathcal N(0,1/n)$ and concentrates tightly around zero.

**Gaussian noise and squared error.** When a regression network predicts
$\hat y$ and models the observed label as $y\sim\mathcal N(\hat y,\sigma^2)$,
the negative log-probability it assigns to $y$ is
$-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$. Up to a
positive scale factor and an additive constant, this is the squared error loss
([Squared Loss and Gaussian Noise](07_chapter_linear-regression.md#subsec_normal_distribution_and_squared_loss)).

#### Laplace <a id="laplace" name="laplace"></a>

Because squared error grows quadratically, a residual of $10$ is penalized a
hundred times more heavily than a residual of $1$, allowing a handful of
outliers to pull a fit far off course. A loss that grows only linearly, the
absolute error, corresponds to a heavier-tailed noise distribution
([Choosing a Loss from a Noise Model](07_chapter_linear-regression.md#subsec_linreg-loss-menu)).

To construct it, take a fair random sign $S$ with
$P(S=1)=P(S=-1)=\tfrac12$, together with an independent exponential variable
$E$ of mean $b>0$ (rate $1/b$), and set $X=\mu+SE$. Whenever $S=1$, $X$ lies
above $\mu$ with $X-\mu=E$, so for $x>\mu$ the density is
$\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$. By symmetry, the same expression holds
below $\mu$ with $x-\mu$ replaced by $|x-\mu|$. This gives the *Laplace*
distribution:

$$
p(x) = \frac{1}{2b}\,e^{-|x-\mu|/b},
\qquad X\sim\mathrm{Laplace}(\mu,b).
$$

<p align="right">(36.3.13)</p>

<a id="eq_mdl-laplace_pdf" name="eq_mdl-laplace_pdf"></a>

Each half of the distribution carries half the mass of an exponential. The
density is symmetric around $\mu$, comes to a sharp peak there, and decays
exponentially on both sides.

**Mean and variance.** Both moments follow immediately from $X=\mu+SE$. By
independence, $\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$, so
$\mathbb{E}[X]=\mu$. And since $S^2=1$ always, the variance is simply the
exponential's second moment, $2/\lambda^2$ with $\lambda=1/b$:

$$
\textrm{Var}(X) = \mathbb{E}\bigl[S^2E^2\bigr] = \mathbb{E}[E^2] = 2b^2 .
$$

**Laplace noise and absolute error.** If a regression network models the label
as $y\sim\mathrm{Laplace}(\hat y,b)$, its negative log-probability is
$-\log p(y)=|y-\hat y|/b+\log 2b$, which is the absolute error up to scaling
and a constant. Used as a prior over model weights, the Laplace density yields
the $\ell_1$ penalty $\|\mathbf w\|_1$ of the LASSO (Tibshirani, 1996).
Moreover, when fitting a location parameter $\mu$ to data $x_1,\dots,x_m$,
maximizing the Laplace probability minimizes $\sum_i|x_i-\mu|$, which is
achieved at the sample median. Whereas a single corrupted point can drag the
sample mean arbitrarily far, it shifts the median by at most one rank.

**Tails.** [Figure: Three densities with unit variance: the uniform on…](#fig_mdl-prob-continuous-pdfs) compares the uniform,
Gaussian, and Laplace densities scaled to have the same variance. At matched
variance $\sigma^2=2b^2$, the probability that a Laplace variable lands more
than three standard deviations from its center is
$P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$, compared with
$0.0027$ for the Gaussian: roughly five times as much tail mass.

![Three densities with unit variance: the uniform on $[-\sqrt{3},\sqrt{3}]$, the standard Gaussian, and the Laplace with $b=1/\sqrt{2}$. (a) Densities on a linear scale. (b) The same densities on a logarithmic scale, where the Gaussian is a parabola, the Laplace forms two straight lines, and the uniform is a flat plateau ending at $\pm\sqrt{3}$. Beyond three standard deviations, the Laplace carries about five times the tail probability of the Gaussian.](img/mdl-prob-continuous-pdfs.svg)

<a id="fig_mdl-prob-continuous-pdfs" name="fig_mdl-prob-continuous-pdfs"></a>

Let us verify this tail comparison directly by sampling the Laplace from its
construction (a random sign times an exponential) and counting how often draws
exceed three standard deviations.

<a id="distributions-laplace" name="distributions-laplace"></a>

```python
b, m = 1.0, 200000
lap = rng.choice([-1.0, 1.0], m) * rng.exponential(b, m)   # S * E
sigma = math.sqrt(2) * b                                    # matched sd
gau = rng.normal(0.0, sigma, m)
print(f'sample variances: Laplace {lap.var(ddof=1):.2f}, '
      f'Gaussian {gau.var(ddof=1):.2f}   (2b^2 = 2)')
print(f'P(|X| > 3 sd): Laplace {np.mean(np.abs(lap) > 3 * sigma):.4f}, '
      f'Gaussian {np.mean(np.abs(gau) > 3 * sigma):.4f}')
```

Both sample variances land right around $2$, while the tail fractions beyond
three standard deviations come out near $0.014$ and $0.003$.

### The Multivariate Gaussian <a id="the-multivariate-gaussian" name="the-multivariate-gaussian"></a>

In deep learning, random quantities are rarely scalars: image noise, latent
representations in a generative model, and predictions across a batch of inputs
are all vectors whose coordinates interact. The multivariate Gaussian is the
one distribution over correlated vectors that remains analytically tractable
under nearly every operation we care about. As our running example, consider a
pair of coordinates with variance $2$ each and covariance $1$:

$$
\boldsymbol\Sigma = \begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

#### Contours and Eigenvectors <a id="subsec_mdl-mvn-contours" name="subsec_mdl-mvn-contours"></a>

The *multivariate Gaussian* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ on
$\mathbb R^d$ is parameterized by a mean vector $\boldsymbol\mu$ and a
symmetric, positive definite covariance matrix $\boldsymbol\Sigma$. Its density
is

$$
p(\mathbf x) = \frac{1}{(2\pi)^{d/2}|\boldsymbol\Sigma|^{1/2}}
\exp\!\Bigl(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\Bigr),
$$

<p align="right">(36.3.14)</p>

<a id="eq_mdl-mvn_pdf" name="eq_mdl-mvn_pdf"></a>

where $|\boldsymbol\Sigma|$ denotes the determinant of $\boldsymbol\Sigma$.
When $d=1$, this reduces to [Eq. 36.3.11](#eq_mdl-gaussian_pdf). Because $\mathbf x$
enters the density solely through the quadratic form in the exponent, the
density is constant on the level sets where that quadratic form is constant.
What geometry do these contours have?

**The running example by hand.** Take $\boldsymbol\mu=\mathbf 0$ and rotate
the coordinate axes by $45^\circ$ into the sum and difference coordinates
$u=(x_1+x_2)/\sqrt2$ and $w=(x_1-x_2)/\sqrt2$. Their variances and covariance
follow directly from the entries of $\boldsymbol\Sigma$:

$$
\textrm{Var}(u) = \frac{2+2+2\cdot1}{2} = 3,
\qquad
\textrm{Var}(w) = \frac{2+2-2\cdot1}{2} = 1,
\qquad
\textrm{Cov}(u,w) = \frac{2-2}{2} = 0 .
$$

In these rotated coordinates, the covariance matrix is diagonal. The new axes
are simply the eigenvectors $\mathbf v_1=(1,1)/\sqrt2$ and
$\mathbf v_2=(1,-1)/\sqrt2$ of $\boldsymbol\Sigma$, with eigenvalues
$\gamma_1=3$ and $\gamma_2=1$ (indeed,
$\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$).

**The general case.** By the spectral theorem, every symmetric matrix admits an
orthonormal basis of eigenvectors,
$\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$
with $\mathbf V^\top\mathbf V=\mathbf I$, and positive definiteness ensures
that every eigenvalue satisfies $\gamma_i>0$. Passing to the eigen-coordinates
$\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$ turns the quadratic form
into a simple weighted sum of squares:

$$
(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)
= \mathbf u^\top\operatorname{diag}(\gamma_1^{-1},\dots,\gamma_d^{-1})\,\mathbf u
= \sum_{i=1}^d \frac{u_i^2}{\gamma_i}.
$$

The level set where this sum equals $r^2$ is an ellipsoid aligned with the
eigenvectors $\mathbf v_i$, with half-axis lengths $r\sqrt{\gamma_i}$. Thus the
contours of any multivariate Gaussian are ellipsoids whose principal axes are
the eigenvectors of $\boldsymbol\Sigma$, stretched in proportion to the
standard deviations $\sqrt{\gamma_i}$. For our running example, they are
ellipses tilted at $45^\circ$ with axis ratio $\sqrt3:1$
([Figure: The running bivariate Gaussian with covariance $\boldsymbol{\Sigma}$…](#fig_mdl-prob-mvn-contours), left). Because
$|\boldsymbol\Sigma|=\prod_i\gamma_i$, the density also splits in $\mathbf u$
into a product of $d$ one-dimensional Gaussians: along the eigenvector
directions, the coordinates are independent with variances $\gamma_i$. In the
special case $\boldsymbol\Sigma=\sigma^2\mathbf I$, the contours are spheres
and the original coordinates are already independent.

![The running bivariate Gaussian with covariance $\boldsymbol{\Sigma}$ having rows $(2, 1)$ and $(1, 2)$. (a) 400 samples and three density contours on which the quadratic form in the exponent equals $1$, $4$, and $9$. The ellipse axes lie along the eigenvectors of $\boldsymbol{\Sigma}$ with half-lengths proportional to $\sqrt{\gamma_1} = \sqrt{3}$ and $\sqrt{\gamma_2} = 1$; the arrows $\mathbf{v}_1$ and $\mathbf{v}_2$ reach the middle contour. (b) Observing $x_2 = 2$ slices the density along the dashed line, yielding the conditional density $\mathcal{N}(1, \frac{3}{2})$ for $x_1$. Across all slices, the conditional means lie along $x_1 = x_2/2$, and the conditional variance stays fixed at $3/2$.](img/mdl-prob-mvn-contours.svg)

<a id="fig_mdl-prob-mvn-contours" name="fig_mdl-prob-mvn-contours"></a>

One caveat is worth flagging early. In high dimensions, our low-dimensional
intuition of a bell concentrated near the mean can mislead: a standard Gaussian
vector in $\mathbb R^d$ almost always has norm close to $\sqrt d$, and two
independent draws are nearly orthogonal. We prove both facts in
[Section 36.9](#sec_mdl-concentration-generalization).

#### Linear Maps and Sampling <a id="subsec_mdl-mvn-linear-maps" name="subsec_mdl-mvn-linear-maps"></a>

In practice, we routinely build new Gaussian vectors from existing ones by
mixing coordinates or projecting onto a subspace. Both are linear maps, and a
key reason Gaussians are so convenient is that linear maps preserve
Gaussianity. We prove this first for invertible square matrices, which is all
we need for sampling; rectangular projections will follow in the next
subsection once we show that any subvector of a Gaussian is itself Gaussian.

**Proposition (invertible linear maps).** Let
$\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ in $\mathbb R^d$,
let $\mathbf A$ be an invertible $d\times d$ matrix, and let
$\mathbf b\in\mathbb R^d$. Then

$$
\mathbf A\mathbf x+\mathbf b\sim\mathcal N\bigl(\mathbf A\boldsymbol\mu+\mathbf b,\;\mathbf A\boldsymbol\Sigma\mathbf A^\top\bigr).
$$

**Proof.** By linearity of expectation, the stated mean and covariance hold
for any distribution with finite second moments:
$\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$
equals $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$. It remains only to check that the
transformed density is Gaussian. By the change-of-variables formula of
[Section 36.2](#sec_mdl-joint-distributions), the density of
$\mathbf y=\mathbf A\mathbf x+\mathbf b$ is
$p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$.
Setting $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$, the exponent
rewrites as
$-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$,
while the normalizing factor satisfies
$|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$.
Thus $p_{\mathbf y}$ is the Gaussian density with the claimed mean and
covariance. $\blacksquare$

Invertibility is necessary here. If
$\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$, the
two output coordinates are always identical and
$\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$
is singular. The resulting random vector lives entirely along the line
$y_1=y_2$ and has no two-dimensional density in the plane.

**Sampling by a matrix factor.** How do we draw from
$\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ when our random number generator
only produces independent standard normals? Stack $d$ independent draws into
$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$, whose joint density is the
product of $d$ copies of $\phi$. For any square matrix $\mathbf L$ satisfying
$\mathbf L\mathbf L^\top=\boldsymbol\Sigma$, $\mathbf L$ is necessarily
invertible (since $\boldsymbol\Sigma$ is positive definite), and our
proposition guarantees that $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ is
Gaussian with mean $\boldsymbol\mu$ and covariance
$\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$.

In short, multiplying by a matrix factor turns independent noise into
correlated noise. Because $\mathbf x$ is a smooth, differentiable function of
$\boldsymbol\mu$ and $\mathbf L$ for a fixed draw $\mathbf z$, this same
construction is the *reparameterization trick* that lets variational
autoencoders backpropagate through stochastic layers
([Score-Function and Pathwise Gradients](31_chapter_mdl-calculus.md#subsec_mdl-stochastic-gradient-estimators)). The fastest factor to
compute is the *Cholesky factor*: every symmetric positive definite matrix
admits a unique decomposition $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ where
$\mathbf L$ is lower triangular with positive diagonal entries. For our running
example, matching entries of $\mathbf L\mathbf L^\top$ to $\boldsymbol\Sigma$
one by one gives $L_{11}=\sqrt2$, then $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$,
and finally $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$; indeed,
$L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$.

Any other square-root factor works equally well, such as the eigen-factor
$\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$.
As exercise [Two factors of one covariance](#ex_mdl-distributions-two-factors) shows, any two factors of
the same $\boldsymbol\Sigma$ differ only by an orthogonal matrix. In practice,
library samplers differ: many use the Cholesky factor, whereas NumPy's
`multivariate_normal` defaults to a factor obtained from the singular value
decomposition.

Rather than calling a library sampler, let us implement the Cholesky recipe
directly so we can see the mechanism at work, and verify both the sample
covariance and its eigenvalues.

<a id="distributions-mvn" name="distributions-mvn"></a>

```python
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])
L = np.linalg.cholesky(Sigma)                   # Sigma = L L^T
x = rng.standard_normal((400000, 2)) @ L.T      # each row is x = L z
C = np.cov(x.T)
print('L =', L.round(3).tolist())
print('sample covariance =', C.round(2).tolist())
print('its eigenvalues   =', np.linalg.eigvalsh(C).round(2))
```

The Cholesky factor matches our hand calculation, the empirical covariance
agrees with $\boldsymbol\Sigma$ to within about $0.01$, and its eigenvalues sit
close to $1$ and $3$.

#### Conditioning <a id="subsec_mdl-mvn-conditioning" name="subsec_mdl-mvn-conditioning"></a>

Frequently we observe some coordinates of a Gaussian vector and want to infer
the rest. In our running example, if we observe $x_2=2$, where should we expect
$x_1$ to lie? Partition the vector into two blocks
$\mathbf x=(\mathbf x_1,\mathbf x_2)$ and partition its mean and covariance
conformably:

$$
\boldsymbol\mu = \begin{pmatrix}\boldsymbol\mu_1\\\boldsymbol\mu_2\end{pmatrix},
\qquad
\boldsymbol\Sigma = \begin{pmatrix}\boldsymbol\Sigma_{11} & \boldsymbol\Sigma_{12}\\
\boldsymbol\Sigma_{21} & \boldsymbol\Sigma_{22}\end{pmatrix}.
$$

The trick behind Gaussian conditioning is geometric and clean: subtract from
$\mathbf x_1$ the linear prediction of $\mathbf x_1$ based on $\mathbf x_2$.
What remains is a residual that carries zero information about $\mathbf x_2$.

**Proposition (residual and marginal).** Let
$\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Then the
residual $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ is independent of
$\mathbf x_2$, and the marginal distribution of the second block is
$\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$.

**Proof.** Because $\boldsymbol\Sigma_{22}$ is a principal diagonal block of a
positive definite matrix, it is positive definite and hence invertible. By
construction, the residual is uncorrelated with $\mathbf x_2$:
$\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$.
The linear map $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ corresponds to the
square block matrix
$\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$,
whose determinant is $1$, so $(\mathbf r,\mathbf x_2)$ is jointly Gaussian by
our proposition on invertible linear maps. Since its off-diagonal covariance
blocks vanish ($\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$), its covariance
matrix is block diagonal. Consequently, the inverse covariance is block
diagonal as well, the quadratic form in the exponent splits cleanly into a
function of $\mathbf r$ plus a function of $\mathbf x_2$, and the determinant
factors into the product of the two block determinants. The joint density
therefore factors into a Gaussian density in $\mathbf r$ times a Gaussian
density in $\mathbf x_2$: the two blocks are independent, and $\mathbf x_2$ has
mean $\boldsymbol\mu_2$ and covariance $\boldsymbol\Sigma_{22}$.
$\blacksquare$

The entire proof turns on choosing $\mathbf B$ to make the residual
uncorrelated with $\mathbf x_2$. As a bonus, the second claim proves that any
marginal subvector of a Gaussian vector is itself Gaussian (for the first
block, simply swap the block order, which is an invertible linear map). That
immediately settles the rectangular linear maps we postponed earlier.

**Corollary (wide matrices).** If $\mathbf A$ is an $m\times d$ matrix of full
row rank $m\le d$ and $\mathbf b\in\mathbb R^m$, then
$\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$.
Indeed, we can augment $\mathbf A$ with $d-m$ additional rows to form an
invertible $d\times d$ matrix; its image of $\mathbf x$ is Gaussian, and
$\mathbf A\mathbf x+\mathbf b$ is simply the first block of that image.

Conditioning on $\mathbf x_2$ is now effortless. Because
$\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ and $\mathbf r$ is independent of
$\mathbf x_2$, fixing $\mathbf x_2$ merely shifts the Gaussian variable
$\mathbf r$ by the known vector $\mathbf B\mathbf x_2$. The residual has mean
$\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ and covariance
$\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$,
which equals $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$,
so $\mathbf x_1\mid\mathbf x_2$ is Gaussian with parameters

$$
\begin{aligned}
\boldsymbol\mu_{1\mid 2} &= \boldsymbol\mu_1 + \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2), \\
\boldsymbol\Sigma_{1\mid 2} &= \boldsymbol\Sigma_{11} - \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}.
\end{aligned}
$$

<p align="right">(36.3.15)</p>

<a id="eq_mdl-mvn_conditional" name="eq_mdl-mvn_conditional"></a>

Two features of [Eq. 36.3.15](#eq_mdl-mvn_conditional) stand out: the conditional mean
is an affine function of the observed block $\mathbf x_2$, and the conditional
covariance does not depend on the observed value at all. In our running
example, $\mathbf B=\tfrac12$, so observing $x_2=2$ gives conditional mean
$\tfrac12\cdot2=1$ and conditional variance $2-1\cdot\tfrac12\cdot1=\tfrac32$.
Thus $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$, matching the horizontal slice at $x_2=2$
shown in [Figure: The running bivariate Gaussian with covariance $\boldsymbol{\Sigma}$…](#fig_mdl-prob-mvn-contours) (right).

Notice how $\mathbf B$ is the linear regression matrix predicting
$\mathbf x_1$ from $\mathbf x_2$: the multiple of $\mathbf x_2$ whose
subtraction leaves zero correlation. In a multivariate Gaussian, conditional
expectation *is* linear regression read straight off the covariance matrix.
Meanwhile, the conditional covariance, known in linear algebra as the *Schur
complement* of $\boldsymbol\Sigma_{22}$
([Block Matrices and Low-Rank Updates](30_chapter_mdl-linear-algebra.md#subsec_mdl-block-matrices)), never exceeds $\boldsymbol\Sigma_{11}$,
because the subtracted term
$\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ is
positive semidefinite. Observing $x_2$ shrinks our uncertainty about $x_1$ from
variance $2$ down to $\tfrac32$. When $\mathbf x_2$ represents observed values
of an unknown function and $\mathbf x_1$ its values at new test inputs, this
formula becomes Gaussian process regression ([Gaussian Processes](39_chapter_gaussian-processes.md#chap_gp)).

A careful reader may object that zero covariance does not in general imply
independence. That is true, and our proof relied on something stronger: that
$(\mathbf r,\mathbf x_2)$ is *jointly* Gaussian. Without joint Gaussianity,
the conclusion breaks down. For example, let $Z\sim\mathcal N(0,1)$ and let
$S$ be an independent fair random sign. Then $SZ$ is also marginally
$\mathcal N(0,1)$ and satisfies
$\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$, yet $|SZ|=|Z|$, so
the two variables are strongly dependent.

We can also check Gaussian conditioning directly on our Cholesky samples,
without using any matrix formula: simply keep the samples whose $x_2$ falls
within $0.05$ of $2$, inspect the distribution of their $x_1$ values, and check
the residual $r=x_1-\tfrac12x_2$.

<a id="mdl-distributions-conditioning" name="mdl-distributions-conditioning"></a>

```python
r = x[:, 0] - 0.5 * x[:, 1]                     # residual x1 - B x2, B = 1/2
print(f'Cov(r, x2) = {np.cov(r, x[:, 1])[0, 1]:.3f},  Var(r) = {r.var(ddof=1):.3f}')
near = x[np.abs(x[:, 1] - 2) < 0.05, 0]         # x1 of samples with x2 near 2
print(f'{near.size} samples with x2 near 2: mean of x1 {near.mean():.2f}, '
      f'variance {near.var(ddof=1):.2f}')
```

As predicted, the residual has covariance near $0$ with $x_2$ and variance
near $\tfrac32$. Roughly four thousand samples fall inside the slice, and their
$x_1$ values have mean close to $1$ and variance close to $\tfrac32$, matching
$\mathcal N(1,\tfrac32)$.

Two natural questions remain open. First, nearly all of the distributions we
have met share a single algebraic template, which
[Section 36.4](#sec_mdl-exponential-family) exploits to unify their losses, gradients,
and conjugate updates. Second, our opening calculation of $715/8192$ assumed
that the coin was fair; inferring an unknown bias from 13 flips and quantifying
our uncertainty about it is the subject of [Section 36.5](#sec_mdl-statistics).

### Summary <a id="summary-3" name="summary-3"></a>

The table below collects the distributions introduced in this section, in the
order they appeared. In the categorical and multinomial rows, each draw is
represented as a one-hot vector, matching how cross-entropy loss encodes class
labels.

| Distribution | pmf or pdf | Mean | Variance | Model assumption |
|:----------|:------------|:----|:-------|:------------|
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | one yes/no outcome |
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ fixed, independent trials, one $p$ |
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | many rare independent chances; mean equals variance |
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | one of $K$ outcomes |
| $\mathrm{Multinomial}(n,\mathbf p)$ | [Eq. 36.3.7](#eq_mdl-multinomial_pmf) | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ fixed, independent draws |
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | equally likely values |
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$, $t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | constant event rate (no ageing) |
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | time of the $\alpha$-th event (integer $\alpha$) |
| $U(a,b)$ | $1/(b-a)$ on $[a,b]$ | $(a+b)/2$ | $(b-a)^2/12$ | equal-length intervals equally likely |
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | sum of many small independent effects, finite variance |
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | symmetric, exponential tails |
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | [Eq. 36.3.14](#eq_mdl-mvn_pdf) | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | jointly Gaussian coordinates |

Several other important distributions appear elsewhere in this chapter: the
Cauchy in [Section 36.1](#sec_mdl-random_variables), the log-normal in
[Section 36.2](#sec_mdl-joint-distributions), the Beta and Dirichlet in
[Section 36.4](#sec_mdl-exponential-family), and the negative binomial, geometric, and
Student's $t$ in exercises
[Gamma--Poisson mixture](#ex_mdl-distributions-gamma-poisson-mixture),
[Exercise: Converse of memorylessness](#ex_mdl-distributions-memoryless-converse), and
[Exercise: The Student-$t$ as a Gamma scale mixture](#ex_mdl-distributions-student-t).

A compact family of distributions models the labels and noise of most machine
learning systems, and each distribution's negative log-probability yields a
standard training loss. All of them grow out of a single coin flip via sums,
limits, waiting times, random signs, or correlated vectors. Those constructions
give us each distribution's mean, variance, and sampling algorithm in just a
few lines. The central limit theorem explains why the Gaussian emerges whenever
many small, independent effects with finite variance add together. Finally,
multivariate Gaussians remain closed under linear transformations and
conditioning, where conditioning one block on another reduces directly to
linear regression.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-distributions-gamma-poisson-mixture" name="ex_mdl-distributions-gamma-poisson-mixture"></a>**Gamma--Poisson mixture.** Let the Poisson rate itself be random,
   $\lambda\sim\mathrm{Gamma}(\alpha,\beta)$ with the density
   [Eq. 36.3.9](#eq_mdl-gamma_pdf), and let $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$.
    1. Use the law of total expectation
       $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ and the law
       of total variance

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       to compute $\mathbb{E}[X]$ and $\textrm{Var}(X)$. Write the variance in
       terms of the mean $m=\alpha/\beta$ and the shape $\alpha$. In which
       limit of $\alpha$ and $\beta$ does the Poisson reappear?
    1. Show that $X$ has the *negative binomial* pmf

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$

       by integrating out $\lambda$ with the help of the Gamma normalizer.
    1. A count dataset has sample mean $2$ and sample variance $6$. Choose
       $\alpha$ and $\beta$ so that the model matches both. Which named
       distribution results?

1. <a id="ex_mdl-distributions-memoryless-converse" name="ex_mdl-distributions-memoryless-converse"></a>**Converse of memorylessness.** ● The exponential distribution is
   memoryless. This problem proves the converse.
    1. Let $X>0$ be a continuous random variable whose survival function
       $G(t)=P(X>t)$ satisfies $G(s+t)=G(s)\,G(t)$ for all $s,t\ge0$. Show
       that $G(t)=e^{-\lambda t}$ for some $\lambda>0$. Start from $G(1)$,
       extend the formula to rational $t$, and then use that $G$ is
       nonincreasing. Why can $G(1)$ be neither $0$ nor $1$?
    1. Let $X$ take values in $\{1,2,\dots\}$ and satisfy
       $P(X>s+t\mid X>s)=P(X>t)$ for all integers $s,t\ge0$. Show that $X$ is
       geometric, $P(X>t)=(1-p)^t$ for some $p\in(0,1]$.

1. <a id="ex_mdl-distributions-word-burstiness" name="ex_mdl-distributions-word-burstiness"></a>[extended] **Burstiness of word counts.** ●● Church & Gale (1995)
   found that word counts in text vary across documents more than a Poisson
   model allows, and that Poisson mixtures such as the negative binomial fit
   them better. Reproduce the finding at small scale on
   *The Time Machine* ([Section 8.2](13_chapter_recurrent-neural-networks.md#sec_text-sequence)). Download the text with
   `d2l.download(d2l.DATA_URL + 'timemachine.txt')`, keep only letters as
   `d2l.TimeMachine._preprocess` does, split it into words, and cut the word
   sequence into consecutive chunks of $L=500$ words, which play the role of
   documents.
    1. For each of the words "the", "and", "of", "time", "traveller",
       "weena" and "morlocks", count its occurrences in every chunk, and
       compute the ratio of the sample variance to the sample mean of the
       counts. Which ratio does a Poisson model predict? Which words deviate
       most from it?
    1. Fit a Poisson and a negative binomial model
       (problem [Gamma--Poisson mixture](#ex_mdl-distributions-gamma-poisson-mixture)b) to the
       counts of each word by maximum likelihood, and compare the maximized
       log-likelihoods. Parameterize the negative binomial by its mean $m$
       and its shape $\alpha$. The maximum-likelihood $m$ is the sample mean,
       so only $\alpha$ requires a one-dimensional search, for example on a
       logarithmic grid.
    1. For each word, compare the empirical fraction of chunks that do not
       contain the word, and the empirical *adaptation*
       $P(X\ge2\mid X\ge1)$, with the predictions of both fitted models. What
       does the adaptation measure, and why does a Poisson model
       underestimate it for a name such as "traveller"?
    1. Repeat (a) for chunk lengths $L\in\{100,250,500,2000\}$. Assume that
       the rate of a word in a chunk is $L$ times a per-word rate drawn from a
       Gamma distribution with a fixed shape. Use problem
       [Gamma--Poisson mixture](#ex_mdl-distributions-gamma-poisson-mixture)a to predict how the
       variance-to-mean ratio grows with $L$, and compare the prediction with
       your measurements.

1. <a id="ex_mdl-distributions-student-t" name="ex_mdl-distributions-student-t"></a>**The Student-$t$ as a Gamma scale mixture.** ● A Gaussian whose precision
   (inverse variance) is itself random has heavier tails than any Gaussian.
   The result is Student's $t$ distribution, which
   [Section 36.5](#sec_mdl-statistics) uses for the mean of a small sample. Let $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$ with the density
   [Eq. 36.3.9](#eq_mdl-gamma_pdf) (shape and rate both $\nu/2$, for some $\nu>0$),
   and let $X\mid\tau\sim\mathcal N(\mu,1/\tau)$.
    1. Integrate $\tau$ out to show that $X$ has the density

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       *Student's $t$ distribution* with $\nu$ degrees of freedom. *Hint:*
       $\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$ for $a,c>0$.
    1. Show that $p(x)$ decays like $|x|^{-(\nu+1)}$, so that
       $\mathbb{E}|X-\mu|^k$ is finite only for $k<\nu$. Which distribution
       of [Section 36.1](#sec_mdl-random_variables) is the case $\nu=1$?
    1. Show that $\textrm{Var}(X)=\nu/(\nu-2)$ for $\nu>2$ by the law of total
       variance,

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

    1. [code] Draw $10^5$ samples for $\nu=3$ and $\mu=0$ by the mixture
       recipe (first $\tau$, then $X$), and compare the fraction with
       $|X|>3$ with the Gaussian's $0.0027$. Then draw $10^4$ sample means of
       20 draws each and compare their standard deviation with
       $\sqrt{3/20}$.

1. <a id="ex_mdl-distributions-two-factors" name="ex_mdl-distributions-two-factors"></a>**Two factors of one covariance.** ● Let
   $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$.
    1. Compute the Cholesky factor $\mathbf L$ by hand, and the eigen-factor
       $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$
       from the eigenvectors and eigenvalues found in the text.
       Verify $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$.
    1. Show that any two invertible factors with
       $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ satisfy
       $\mathbf M_2=\mathbf M_1\mathbf Q$ with $\mathbf Q$ orthogonal (*hint:*
       set $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$). What is the distribution
       of $\mathbf Q\mathbf z$ for $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$?
       Conclude that $\boldsymbol\mu+\mathbf M_1\mathbf z$ and
       $\boldsymbol\mu+\mathbf M_2\mathbf z$ have the same distribution.
    1. *Whitening.* Show that $\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$
       has covariance $\mathbf I$ when
       $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$. Explain why
       computing $\mathbf z$ for one $\mathbf x$ takes about $d^2$ operations
       once $\mathbf L$ is known, against about $d^3/3$ for computing
       $\mathbf L$.
    1. [code] Sample $10{,}000$ points by each factor, print both empirical
       covariances, whiten the Cholesky samples with a triangular solve, and
       print the covariance of the result.

1. <a id="ex_mdl-distributions-poisson-process" name="ex_mdl-distributions-poisson-process"></a>**Superposition, thinning, and the order of arrivals.** ● Requests reach a
   server from two independent sources, which are Poisson processes with
   rates $\lambda_1$ and $\lambda_2$.
    1. Show that the merged stream is a Poisson process with rate
       $\lambda_1+\lambda_2$. Use the slicing picture, or show by the binomial
       theorem that the sum of independent $\mathrm{Poisson}(\lambda_1)$ and
       $\mathrm{Poisson}(\lambda_2)$ counts is
       $\mathrm{Poisson}(\lambda_1+\lambda_2)$.
    1. Each request of a rate-$\lambda$ process is logged independently with
       probability $q$. Show that the logged requests form a Poisson process
       with rate $q\lambda$: condition on the number of requests and sum a
       binomial over a Poisson. With $\lambda=4$ per minute and $q=\tfrac14$,
       what is the probability that a minute logs nothing?
    1. Given that exactly $n$ events fell in $[0,t]$, show that their times
       have the distribution of $n$ independent $U(0,t)$ draws, sorted. Use
       the slicing picture: every slice is equally likely to hold an event.
    1. [code] Simulate a rate-$4$ process for $1{,}000$ minutes by exponential
       gaps, thin it with $q=\tfrac14$, and check that the thinned counts per
       minute have mean and variance close to $1$. Collect the positions
       within the minute of the events in minutes with exactly three events,
       and check that their histogram is flat.

1. <a id="ex_mdl-distributions-multinomial-covariance" name="ex_mdl-distributions-multinomial-covariance"></a>**Covariance of the multinomial.** ● Write the multinomial count vector as
   $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$, a sum of $n$ independent one-hot
   vectors with $P(Y_i=k)=p_k$.
    1. Show that $\mathbb{E}[\mathbf e_Y]=\mathbf p$ and
       $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$,
       and hence that $\mathbb{E}[\mathbf x]=n\mathbf p$ and
       $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$.
       Read off $\textrm{Var}(x_k)=np_k(1-p_k)$ and
       $\textrm{Cov}(x_j,x_k)=-np_jp_k$ for $j\ne k$. Why is every covariance
       negative?
    1. Show that $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$, and explain this
       by the constraint $\sum_kx_k=n$.
    1. For 12 rolls of a fair die, compute $\textrm{Var}(x_k)$,
       $\textrm{Cov}(x_j,x_k)$, and the correlation between two counts.
    1. Show that $x_k$ alone is $\mathrm{Binomial}(n,p_k)$ by grouping the
       other $K-1$ classes into one.

[Discussions](https://d2l.discourse.group/t/1098)

## The Exponential Family <a id="sec_mdl-exponential-family" name="sec_mdl-exponential-family"></a>

Linear regression, logistic regression, and softmax regression each minimize a
different loss function. Yet when we differentiate those losses with respect to
the model weights, all three yield the exact same training rule: the input
multiplied by the difference between the prediction and the observation. When
three seemingly separate derivations converge on one formula, there is usually
a single structure underneath. The catalogue of [Section 36.3](#sec_mdl-distributions),
where each distribution's mean and variance seemed to require its own clever
algebraic trick, points to the same suspicion.

Consider the coin that runs through this chapter, which landed heads 9 times
in 13 flips. The natural estimate of its bias is $9/13\approx0.69$. If we fit
a logistic-regression model with only a bias term to those same 13 flips, it
arrives at $9/13$ by an indirect route: its final layer computes the log-odds
$\log(9/4)\approx0.81$, and a sigmoid maps that number back to $9/13$. Why take
this detour through the log-odds instead of working directly with the
probability?

One idea explains both puzzles. Nearly every distribution in our catalogue can
be written in a single canonical form, where the parameters enter only through
the exponential of a linear combination of a few data statistics. Distributions
with this structure form the *exponential family*, and for a coin, the
parameter sitting in the exponent is precisely the log-odds. Remarkably, four
central properties follow from this form alone: the mean and variance are
simply the first two derivatives of a single function; maximum likelihood
becomes a convex optimization problem whose gradient is always prediction minus
observation; the softmax emerges automatically when we model class labels; and
a prior of the same form updates by adding counts.

For deep learning, the second property is the central result, and the first is
what proves it ([Maximum Likelihood as Moment Matching](#subsec_mdl-moment-matching) and
[Generalized Linear Models](#subsec_mdl-glm)). Together, they tell us which loss function to pair
with a new kind of label, such as a count, and when a maximum-likelihood fit
has no finite solution at all, as happens when a coin lands heads on every
single flip. Two parts of this section can be skipped on a first reading: the
maximum-entropy derivation ([Maximum Entropy](#subsec_mdl-max-entropy-derivation)), which
explains where the exponential form comes from, and the alternative derivations
of the softmax from noisy choices and statistical physics.

<a id="mdl-exponential-family-the-exponential-family" name="mdl-exponential-family-the-exponential-family"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### One Form for Many Distributions <a id="one-form-for-many-distributions" name="one-form-for-many-distributions"></a>

Let us start with the simplest distribution in our catalogue, a single coin
flip, and rewrite it until the log-odds appears on its own. That small bit of
algebra will show us what the general form has to look like.

#### The Bernoulli in Exponential Form <a id="the-bernoulli-in-exponential-form" name="the-bernoulli-in-exponential-form"></a>

A coin with bias $p$ lands heads ($x=1$) with probability $p$ and tails
($x=0$) with probability $1-p$. In the previous section we wrote both cases in
one expression, $p^x(1-p)^{1-x}$. To see how the outcome $x$ and the parameter
$p$ interact, take the logarithm and group the terms that contain $x$:

$$
\log P(X=x) = x\log p + (1-x)\log(1-p) = x\log\frac{p}{1-p} + \log(1-p).
$$

Notice how cleanly the two roles separate: the outcome enters only through $x$
multiplied by the log-odds $\log\frac{p}{1-p}$, while the second term depends
on $p$ alone. Let us give the log-odds a name, $\eta=\log\frac{p}{1-p}$, and
rewrite the second term in terms of $\eta$. Solving for $p$ yields
$p=e^\eta/(1+e^\eta)$, so $1-p=1/(1+e^\eta)$ and
$\log(1-p)=-\log(1+e^\eta)$. Exponentiating both sides gives

$$
P(X=x) = \exp\bigl(x\eta - \log(1+e^\eta)\bigr), \qquad x\in\{0,1\}.
$$

The coin's probability is now the exponential of a linear function of $x$,
minus a term that does not depend on $x$ at all. That second term is simply
the normalizer: the two unnormalized weights are $e^{0}=1$ and $e^\eta$, and
they sum to $1+e^\eta$.

Three ingredients from this expression will reappear throughout the section.
The *statistic* $T(x)=x$ is the part of the outcome that matters. The
*natural parameter* $\eta$ multiplies it; for the Bernoulli distribution, this
is the log-odds, also known as the *logit*. Finally, the *log-partition
function* $A(\eta)=\log(1+e^\eta)$ is the logarithm of the normalizer, a
function you may recognize as the *softplus*. Reading our earlier substitution
in reverse,

$$
p = \frac{e^\eta}{1+e^\eta} = \operatorname{sigmoid}(\eta),
\qquad \operatorname{sigmoid}(\eta)=\frac{1}{1+e^{-\eta}}.
$$

The sigmoid of logistic regression is therefore nothing more than the map from
the coin's natural parameter back to its mean. Nobody had to invent it.

For our running coin example, the empirical bias $9/13$ corresponds to the
natural parameter

$$
\hat\eta = \log\frac{9/13}{4/13} = \log\frac94 \approx 0.811,
$$

and the sigmoid takes it right back:
$\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$.
Shortly, we will see why $\hat\eta$ is the maximum-likelihood value of the
log-odds, and what the curvature of the loss around $\hat\eta$ tells us about
how uncertain that estimate is.

#### Definition and Members <a id="definition-and-members" name="definition-and-members"></a>

Our rewriting of the Bernoulli had three moving parts: a statistic of the
data, a parameter that multiplies it, and a normalizer. Generalizing to several
statistics at once, while allowing a fixed, parameter-free weight on each
outcome, gives a single template that captures most of our catalogue.

A family of distributions is an *exponential family* if its probability mass
or density function can be written as

$$
p(\mathbf x\mid\boldsymbol\eta) = h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)\bigr).
$$

<p align="right">(36.4.1)</p>

<a id="eq_mdl-exp_family" name="eq_mdl-exp_family"></a>

In this form, the data and the parameters interact only through the inner
product $\boldsymbol\eta^\top T(\mathbf x)$. The *base measure*
$h(\mathbf x)\ge0$ assigns a fixed weight to each outcome independently of the
parameters, and the region where $h>0$ defines the support of the distribution.
The *natural parameters* $\boldsymbol\eta\in\mathbb R^d$ are the adjustable
parameters, and the *sufficient statistics* $T(\mathbf x)\in\mathbb R^d$ are
the features of the data they multiply. The *log-partition function* is the
logarithm of the normalizing constant,

$$
A(\boldsymbol\eta) = \log\int h(\mathbf x)\,\exp\bigl(\boldsymbol\eta^\top T(\mathbf x)\bigr)\,d\mathbf x,
$$

<p align="right">(36.4.2)</p>

<a id="eq_mdl-log_partition" name="eq_mdl-log_partition"></a>

with an integral for continuous densities and a sum for discrete $\mathbf x$.
In plain terms, $A$ is whatever constant makes [Eq. 36.4.1](#eq_mdl-exp_family)
integrate or sum to one, and the valid natural parameters are those for which
$A(\boldsymbol\eta)$ is finite. The Bernoulli distribution is the special case
$h(x)=1$, $T(x)=x$, and $A(\eta)=\log(1+e^\eta)$.

Why are the features $T(\mathbf x)$ called *sufficient*? Because they hold
everything the data can tell us about $\boldsymbol\eta$. For $n$ independent
observations, the joint likelihood factors as

$$
\prod_{i=1}^n p(\mathbf x_i\mid\boldsymbol\eta)
= \Bigl(\prod_{i=1}^n h(\mathbf x_i)\Bigr)
\exp\Bigl(\boldsymbol\eta^\top\sum_{i=1}^n T(\mathbf x_i) - nA(\boldsymbol\eta)\Bigr).
$$

The parameters touch the data only through the sum $\sum_i T(\mathbf x_i)$.
Any two datasets that share the same sum produce likelihoods differing only by
a constant factor independent of $\boldsymbol\eta$, so they yield the same
parameter estimates. For a coin, this sum is simply the total number of heads.
Any permutation of the 13 flips has the same probability under every bias, so
once we know that 9 flips came up heads, the order in which they appeared adds
nothing further about the coin.

Matching pieces against [Eq. 36.4.1](#eq_mdl-exp_family) quickly identifies the
other members of the family. For a Poisson distribution with rate $\lambda$,
the probability of $k$ events is
$\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$,
so we read off $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$, and
$A(\eta)=e^\eta=\lambda$. A Gaussian with unknown mean and variance needs two
statistics. Expanding the square in its exponent and collecting the terms in
$x$ and $x^2$ gives

$$
\frac{1}{\sqrt{2\pi}}\exp\Bigl(\underbrace{\tfrac{\mu}{\sigma^2}}_{\eta_1}\,x
+ \underbrace{\bigl(-\tfrac{1}{2\sigma^2}\bigr)}_{\eta_2}\,x^2
- \underbrace{\bigl(\tfrac{\mu^2}{2\sigma^2}+\log\sigma\bigr)}_{A(\boldsymbol\eta)}\Bigr),
$$

so $T(x)=(x,x^2)^\top$ and $h(x)=1/\sqrt{2\pi}$. Notice that the second
natural parameter must be strictly negative: when $\eta_2<0$, the factor
$e^{\eta_2 x^2}$ supplies the Gaussian's rapid tail decay, whereas for
$\eta_2\ge0$ the normalizing integral for $A$ diverges.
[Table: Members of the exponential family](#tab_mdl-exp-family-members) collects these and several other common
members.

Members of the exponential family. In each row the probability or density is $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$; the binomial requires a fixed number of trials $n$ and the Laplace a fixed location $\mu$.

<a id="tab_mdl-exp-family-members" name="tab_mdl-exp-family-members"></a>

| distribution | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |
|:--|:--|:--|:--|:--|
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |
| Binomial($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |
| Categorical, one-hot $\mathbf y$ | $1$ | $\mathbf y$ | logits $\mathbf z$ | $\log\sum_k e^{z_k}$ |
| Exponential($\lambda$) | $1$ for $x\ge0$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |
| $\mathcal N(\mu,\sigma^2)$ | $1/\sqrt{2\pi}$ | $(x,x^2)$ | $\bigl(\frac{\mu}{\sigma^2},-\frac{1}{2\sigma^2}\bigr)$ | $-\frac{\eta_1^2}{4\eta_2}-\frac12\log(-2\eta_2)$ |
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

The categorical row expresses class probabilities through the logits, giving
rise to the softmax, whose origins we explore in
[Origins of the Softmax](#subsec_mdl-softmax-origins). Two further members live in higher
dimensions: the multivariate Gaussian, with sufficient statistics $\mathbf x$
and $\mathbf x\mathbf x^\top$ and natural parameters
$\boldsymbol\Sigma^{-1}\boldsymbol\mu$ and $-\frac12\boldsymbol\Sigma^{-1}$,
and the multinomial with a fixed number of draws. Keep in mind that the split
among $h$, $\boldsymbol\eta$, and $T$ is not unique. The one redundancy that
will matter later sits in the categorical row: because the $K$ entries of a
one-hot vector always sum to one, one of the $K$ logits is redundant
([Maximum Likelihood as Moment Matching](#subsec_mdl-moment-matching)).

#### Distributions Outside the Family <a id="distributions-outside-the-family" name="distributions-outside-the-family"></a>

Not every distribution fits inside [Eq. 36.4.1](#eq_mdl-exp_family), and the two
classic exceptions fail for illuminatingly different reasons.

First, consider the uniform distribution $U(0,\theta)$, whose density is
$1/\theta$ on $[0,\theta]$ and zero outside. Here the support itself moves with
the parameter $\theta$. By contrast, every exponential family has a fixed
support, the set where $h>0$, because the exponential factor never vanishes. A
moving support changes estimation fundamentally. Suppose we observe three
draws: $0.1$, $0.2$, and $0.9$. The likelihood is $\theta^{-3}$ whenever
$\theta\ge0.9$ and $0$ whenever $\theta<0.9$ (a smaller $\theta$ could never
have generated $0.9$), so the maximum-likelihood estimate is the sample
maximum, $\hat\theta=\max_i x_i=0.9$.

Inside an exponential family, as we will prove shortly, maximum likelihood
always equates the model's mean of the sufficient statistic to its sample
average. Applying that recipe here sets the mean $\theta/2$ equal to
$\bar x=0.4$, yielding $\theta=0.8$, a value under which the observed draw
$0.9$ is impossible. Because the uniform likelihood depends on the data through
their maximum rather than a sum, the machinery of this section does not apply.
Exercise [A support that moves](#ex_mdl-maximum-likelihood-moving-support) in
[Section 36.6](#sec_mdl-maximum_likelihood) compares how these two estimators behave
as the sample size grows.

Heavy-tailed distributions fall outside the family for a second reason. The
*Student-$t$* distribution arises by taking a Gaussian whose precision
$1/\sigma^2$ is itself random; averaging over that precision replaces the
rapidly decaying $e^{-x^2}$ tails with polynomial ones (Exercise
[The Student-$t$ as a Gamma scale mixture](#ex_mdl-distributions-student-t) derives its density). With unit scale
and $\nu$ degrees of freedom, the likelihood of $n$ observations is a product
of factors $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$, which cannot be
compressed into any fixed number of sums of the data. In fact, a classical
theorem of Pitman, Koopman, and Darmois states that among regular families with
fixed support, only exponential families possess a sufficient statistic of
fixed dimension (Darmois, 1935; Koopman, 1936; Pitman, 1936).

As a practical consequence, the convexity of the negative log-likelihood, which
we will prove holds for every exponential family, can break down outside it.
For a Student-$t$ distribution, when the data fall into two well-separated
clusters, the negative log-likelihood for the location $\mu$ develops a
separate local minimum near each cluster.

### Maximum Entropy <a id="subsec_mdl-max-entropy-derivation" name="subsec_mdl-max-entropy-derivation"></a>

So far, the exponential form has appeared simply by rewriting familiar
distributions. A deeper question asks where this form comes from in the first
place. Suppose all we know about a random quantity is the average value of a
few of its statistics. Which distribution should we choose? Remarkably, the
distribution that assumes nothing beyond those averages is always a member of
the exponential family.

#### Entropy and a Loaded Die <a id="entropy-and-a-loaded-die" name="entropy-and-a-loaded-die"></a>

To make "assumes nothing beyond the averages" precise, we need a way to
measure how spread out, or uncommitted, a distribution is. For a distribution
$p=(p_1,\dots,p_K)$ on a finite set, the *entropy* is

$$
H[p] = -\sum_{k=1}^K p_k\log p_k,
$$

measured in nats, with the convention $0\log0=0$. Each term weights the
surprise $-\log p_k$ of outcome $k$ by its probability, so entropy is simply
the average surprise. A fair six-sided die assigns every face a surprise of
$\log6$, giving an entropy of $\log6\approx1.79$ nats. A die that always lands
on six holds no surprises at all and has entropy $0$. Among all distributions
on $K$ outcomes, the uniform distribution achieves the largest possible
entropy, $\log K$, a fact we will prove in a moment.

E. T. Jaynes framed the problem with a concrete puzzle (Jaynes, 1957).
Suppose someone tells you that a six-sided die averages $4.5$ rather than
$3.5$, and nothing else. Many distributions on $\{1,\dots,6\}$ have mean
$4.5$. Putting probability $1/2$ on $3$ and $1/2$ on $6$ is one of them, yet
it boldly asserts that $1$, $2$, $4$, and $5$ can never occur, a claim with no
support in what we were told. Its entropy is only $\log2\approx0.69$.

Jaynes's *principle of maximum entropy* selects, among all distributions
matching the known averages, the one with the largest entropy, the least
committal choice consistent with our knowledge. Let us state the answer before
proving it. The unique maximizer is an *exponential tilt* of the uniform
distribution,

$$
p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \qquad k=1,\dots,6,
$$

with $\eta$ tuned so that the mean equals $4.5$. The distribution concentrated
on threes and sixes surrendered $\log6-\log2\approx1.10$ of the fair die's
$1.79$ nats to hit this mean. Before running the code below, pause and guess
how much entropy the exponential tilt has to give up. Because the mean of the
tilt increases monotonically with $\eta$, simple bisection finds the exact
value of $\eta$.

<a id="mdl-exponential-family-entropy-and-a-loaded-die" name="mdl-exponential-family-entropy-and-a-loaded-die"></a>

```python
k = np.arange(1, 7)
def tilt(eta):                                   # p_k proportional to exp(eta k)
    w = np.exp(eta * k)
    return w / w.sum()

lo, hi = -5.0, 5.0
for _ in range(50):                              # bisection: the mean increases with eta
    eta = (lo + hi) / 2
    lo, hi = (eta, hi) if (tilt(eta) * k).sum() < 4.5 else (lo, eta)
p = tilt(eta)
print('eta =', round(eta, 3), ' p =', p.round(3))
print('H =', round(-(p * np.log(p)).sum(), 3), ' log 6 =', round(np.log(6), 3))
```

The resulting distribution is geometric across the faces: each face is
$e^{0.371}\approx1.45$ times as likely as the face below it. Its entropy is
$1.61$ nats, giving up only $0.18$ nats compared with the fair die, and
setting $\eta=0$ recovers the fair die. [Figure: Maximum-entropy distributions of a die whose average roll is fixed at…](#fig_mdl-prob-maxent-die)
compares the exponential tilts for three different required means.

![Maximum-entropy distributions of a die whose average roll is fixed at $3.5$, $4.5$, and $5.5$ (black triangles). Each is an exponential tilt $p_k\propto e^{\eta k}$ of the uniform distribution; as the required mean rises, the tilt $\eta$ grows and the entropy $H$ falls.](img/mdl-prob-maxent-die.svg)

<a id="fig_mdl-prob-maxent-die" name="fig_mdl-prob-maxent-die"></a>

Notice that this tilt already has the exponential-family form
[Eq. 36.4.1](#eq_mdl-exp_family), with $h\equiv1$ on the six faces, statistic
$T(k)=k$, and natural parameter $\eta$. Fixing the mean of a statistic and
maximizing entropy led us straight to the exponential of a multiple of that
statistic. That is no coincidence of the die.

#### The Maximum-Entropy Proposition <a id="the-maximum-entropy-proposition" name="the-maximum-entropy-proposition"></a>

To state the general theorem, we need one small extension of entropy, because
some outcome spaces carry natural baseline weights. For a distribution $q$ and
a base measure $h$, the *entropy relative to* $h$ is

$$
H_h[q] = -\sum_{\mathbf x} q(\mathbf x)\log\frac{q(\mathbf x)}{h(\mathbf x)}
$$

for discrete outcomes, with an integral in place of the sum for continuous
densities. Setting $h\equiv1$ recovers the ordinary entropy defined above.

The proof compares any candidate distribution $q$ directly against a member
$p$ of the exponential family. Given two distributions $p$ and $q$ on the same
space, with $p(\mathbf x)>0$ wherever $q(\mathbf x)>0$, the
*Kullback--Leibler divergence* of $q$ from $p$ is
$D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$ summed over outcomes with $q>0$, or
the corresponding integral for densities (Cover & Thomas, 1999).
[Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory) studies entropy and this divergence in
depth. All we need here is one elementary fact, proved by a single tangent
line: because the logarithm is concave, $\log u\le u-1$ for every $u>0$, with
equality only at $u=1$ ([Figure: The tangent-line bound $\log u\le u-1$](#fig_mdl-prob-gibbs-tangent)).

![The tangent-line bound $\log u\le u-1$. The concave logarithm (blue) lies below its tangent at $u=1$ (orange) for every $u>0$ and touches it only there.](img/mdl-prob-gibbs-tangent.svg)

<a id="fig_mdl-prob-gibbs-tangent" name="fig_mdl-prob-gibbs-tangent"></a>

**Lemma (Gibbs' inequality).** *The Kullback--Leibler divergence is never
negative,*

$$
D_{\textrm{KL}}(q\|p) = \sum_{\mathbf x:\,q(\mathbf x)>0} q(\mathbf x)\log\frac{q(\mathbf x)}{p(\mathbf x)} \ge 0,
$$

<p align="right">(36.4.3)</p>

<a id="eq_mdl-exp_family_gibbs" name="eq_mdl-exp_family_gibbs"></a>

*with equality if and only if $q=p$.*

**Proof.** Apply the tangent-line bound $\log u \le u-1$ with
$u=p(\mathbf x)/q(\mathbf x)$ and sum over all outcomes with $q(\mathbf x)>0$:

$$
-D_{\textrm{KL}}(q\|p) = \sum_{q>0} q\log\frac pq \le \sum_{q>0} q\Bigl(\frac pq-1\Bigr) = \sum_{q>0} p - 1 \le 0.
$$

Equality in the first inequality requires $p=q$ wherever $q>0$. That forces
$\sum_{q>0}p=1$, leaving $p$ with no remaining probability mass outside the
support of $q$, so $p=q$ everywhere. $\blacksquare$

**Proposition (maximum entropy).** *Let
$p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$
be a member of an exponential family, and let $q$ be any distribution (with
a density, in the continuous case) that vanishes wherever $h$ vanishes, has a
finite mean statistic $\mathbb{E}_q[T(\mathbf x)]$, and matches $p$ on that
mean: $\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$. Then
$H_h[q]\le H_h[p]$, with equality if and only if $q=p$.*

**Proof.** Split the logarithm in $H_h[q]$ by inserting $p$:
$\log\frac qh=\log\frac qp+\log\frac ph$. The first term yields
$-D_{\textrm{KL}}(q\|p)\le0$ by Gibbs' inequality, which applies because $p>0$
wherever $h>0$. The second term is linear in the sufficient statistic,
$\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$, so $q$ enters only
through its mean of $T$:

$$
-\sum_{\mathbf x} q\log\frac ph = -\boldsymbol\eta^\top\mathbb{E}_q[T] + A(\boldsymbol\eta)
= -\boldsymbol\eta^\top\mathbb{E}_p[T] + A(\boldsymbol\eta) = H_h[p].
$$

The middle equality uses the mean constraint, and the last repeats the same
calculation with $p$ in place of $q$. Combining the two terms gives
$H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$, with equality only when
$q=p$. $\blacksquare$

The key step is the second one: because $\log(p/h)$ is linear in $T$, the
cross term depends on $q$ solely through $\mathbb{E}_q[T]$, which the
constraint holds fixed. In plain words, *whenever a member of the exponential
family satisfies the mean constraints, it is the unique distribution of largest
entropy among all distributions that satisfy them*. Remarkably, no Lagrange
multipliers are needed, and the proof certifies a global maximum rather than
merely a stationary point.

For the loaded die, the tilt with $\eta\approx0.371$ belongs to the family
with $h\equiv1$ and $T(k)=k$ and has mean $4.5$, so it is the unique
maximizer. Three familiar distributions follow immediately as corollaries:

* *No constraint* ($T\equiv0$): every $q$ is admissible, and the maximizer is
  $p\propto h$, provided $h$ has a finite sum. On a finite set with
  $h\equiv1$, this is the uniform distribution with entropy $\log K$; the fair
  die is the case $K=6$.
* *Mean and variance on $\mathbb R$*: with $T(x)=(x,x^2)$ and constant $h$,
  the maximizer is the Gaussian. Because a constant $h$ shifts $H_h$ by a
  fixed constant, the Gaussian has the largest entropy among all densities
  with a prescribed mean and variance.
* *Mean on the counts* $\{0,1,2,\dots\}$ with $T(k)=k$: taking $h(k)=1/k!$
  makes the maximizer of $H_h$ with mean $m$ the Poisson distribution with
  rate $\lambda=m$, whereas taking $h\equiv1$ yields the geometric
  distribution $p_k=(1-r)r^k$ with $r=m/(1+m)$. The base measure decides which
  distribution emerges, as Exercise
  [Maximum entropy on the integers](#ex_mdl-distributions-max-entropy-integers) explores.

Be careful not to drop the hypothesis that some member of the family meets the
constraints. Suppose we fix only the mean $m$ on all of $\mathbb R$, with
$h\equiv1$. The candidate density $e^{\eta x}$ is not integrable on
$\mathbb R$ for any $\eta$, so no member exists. Nor does any maximizer exist
at all: the Gaussian $\mathcal N(m,s^2)$ has mean $m$ and entropy
$\frac12\log(2\pi e s^2)$, which grows without bound as $s\to\infty$.

### The Log-Partition Function <a id="the-log-partition-function" name="the-log-partition-function"></a>

In the catalogue of [Section 36.3](#sec_mdl-distributions), every mean and variance
seemed to demand its own trick: $X^2=X$ for the Bernoulli, a sum of
independent flips for the binomial, an index shift in the series for the
Poisson, and integration by parts for the Gaussian. Inside the exponential
family, all of those calculations collapse into one operation: differentiating
the log-partition function $A$. The first derivative gives the mean, the
second gives the variance, and the very same function governs maximum
likelihood.

#### The Moment Property <a id="the-moment-property" name="the-moment-property"></a>

Recall that $A(\boldsymbol\eta)$ is the logarithm of an integral or sum of
exponentials $\exp(\boldsymbol\eta^\top T(\mathbf x))$. Differentiating such a
logarithm pulls down a factor of $T(\mathbf x)$, weighted by the probability
of $\mathbf x$, which is simply the expectation of $T$.

**Proposition (mean of the sufficient statistics).** *For an
exponential-family distribution [Eq. 36.4.1](#eq_mdl-exp_family),*

$$
\nabla_{\boldsymbol\eta} A(\boldsymbol\eta) = \mathbb{E}[T(\mathbf x)].
$$

<p align="right">(36.4.4)</p>

<a id="eq_mdl-exp_family_moment" name="eq_mdl-exp_family_moment"></a>

**Proof.** Differentiate [Eq. 36.4.2](#eq_mdl-log_partition) under the integral
sign. This interchange is justified in the interior of the set of natural
parameters where $A(\boldsymbol\eta)<\infty$ (Folland, 1999); that set is
convex (by Hölder's inequality), and we take $\boldsymbol\eta$ in its interior
from here on. Writing
$Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$,
the chain rule gives $\nabla A = (\nabla Z)/Z$, where

$$
\nabla_{\boldsymbol\eta} Z
= \int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x .
$$

Dividing by $Z=e^{A}$ brings the factor $e^{-A}$ inside the integral,
completing the density [Eq. 36.4.1](#eq_mdl-exp_family):

$$
\begin{aligned}
\nabla_{\boldsymbol\eta} A
&= \frac{1}{Z}\int h(\mathbf x)\,T(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x)}\,d\mathbf x \\
&= \int T(\mathbf x)\,\underbrace{h(\mathbf x)\,e^{\boldsymbol\eta^\top T(\mathbf x) - A(\boldsymbol\eta)}}_{p(\mathbf x\mid\boldsymbol\eta)}\,d\mathbf x
= \mathbb{E}[T(\mathbf x)] . \quad\blacksquare
\end{aligned}
$$

Differentiating $\nabla A=(\nabla Z)/Z$ a second time, under the same
interchange, produces the covariance matrix of the sufficient statistics:

$$
\nabla^2 A
= \frac{\nabla^2 Z}{Z} - \frac{(\nabla Z)(\nabla Z)^\top}{Z^2}
= \mathbb{E}[T\,T^\top] - \mathbb{E}[T]\,\mathbb{E}[T]^\top
= \textrm{Cov}(T).
$$

In short, the slope of $A$ is the mean of $T$, and its curvature is the
covariance of $T$. Because every covariance matrix is positive semidefinite
($\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$
for all $\mathbf v$; [Positive Definiteness](30_chapter_mdl-linear-algebra.md#subsec_mdl-psd)), the log-partition function $A$
is always convex.

Let us check this on two familiar examples. For the coin,
$A(\eta)=\log(1+e^\eta)$ gives $A'(\eta)=\operatorname{sigmoid}(\eta)=p$, the
Bernoulli mean, and
$A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$,
its variance. At $\hat\eta=\log\frac94$, these evaluate to $9/13\approx0.692$
and $\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$. For the
Poisson distribution, $A(\eta)=e^\eta$ is its own derivative, so at
$\lambda=4$ ($\eta=\log4$) both $A'$ and $A''$ equal $4$. Since moments are
just derivatives, automatic differentiation computes them directly for any $A$
we can write in code. Let us verify both cases.

<a id="distributions-exp-family" name="distributions-exp-family"></a>

```python
def derivatives(A, eta):
    """First and second derivative of the scalar function A at eta."""
    eta = torch.tensor(eta, dtype=torch.float64, requires_grad=True)
    (dA,) = torch.autograd.grad(A(eta), eta, create_graph=True)
    (d2A,) = torch.autograd.grad(dA, eta)
    return dA.item(), d2A.item()

cases = [('Bernoulli', torch.nn.functional.softplus, math.log(9 / 4), 9 / 13, 36 / 169),
         ('Poisson', torch.exp, math.log(4), 4, 4)]
for name, A, eta, mean, var in cases:
    dA, d2A = derivatives(A, eta)
    print(f"{name:9s} A' = {dA:.4f} (mean {mean:.4f})  A'' = {d2A:.4f} (variance {var:.4f})")
```

Both derivatives match the analytical mean and variance to all four printed
digits. Notice how the Poisson's famous equality of mean and variance, which
required a power-series calculation in the catalogue, now reduces to a single
line: $A=A'=A''$ for $A(\eta)=e^\eta$.

#### Maximum Likelihood as Moment Matching <a id="subsec_mdl-moment-matching" name="subsec_mdl-moment-matching"></a>

The moment property turns maximum likelihood into a remarkably clean condition
on expectations: the fitted model must reproduce the sample average of the
sufficient statistics. Given independent observations
$\mathbf x_1,\dots,\mathbf x_n$, taking the negative logarithm of the product
likelihood from [Eq. 36.4.1](#eq_mdl-exp_family) gives

$$
-\sum_{i=1}^{n} \log p(\mathbf x_i\mid\boldsymbol\eta)
= n\,A(\boldsymbol\eta) - \boldsymbol\eta^\top \sum_{i=1}^{n} T(\mathbf x_i)
- \sum_{i=1}^{n} \log h(\mathbf x_i).
$$

<p align="right">(36.4.5)</p>

<a id="eq_mdl-exp_family_nll" name="eq_mdl-exp_family_nll"></a>

Here the data enter solely through the sum $\sum_{i=1}^n T(\mathbf x_i)$.
Because $A$ is convex and the second term is linear in $\boldsymbol\eta$, the
negative log-likelihood is convex in $\boldsymbol\eta$. Setting its gradient
to zero and applying the moment property [Eq. 36.4.4](#eq_mdl-exp_family_moment)
yields

$$
\nabla A(\hat{\boldsymbol\eta}) = \bar T, \qquad \bar T=\frac1n\sum_{i=1}^n T(\mathbf x_i).
$$

Maximum likelihood therefore sets the model's expected sufficient statistic
equal to its observed sample average, a principle called *moment matching*.
And because the objective is convex, any solution to this equation is
automatically a global minimizer.

Let us see what this gives for our coin with 9 heads in 13 flips. Its negative
log-likelihood is $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$. The derivative
$13\operatorname{sigmoid}(\eta)-9$ vanishes precisely where
$\operatorname{sigmoid}(\hat\eta)=9/13$, which gives
$\hat\eta=\log\frac94\approx0.811$. At this minimum, the loss equals

$$
13\log\frac{13}{4} - 9\log\frac94 \approx 8.02 \text{ nats},
$$

which is 13 times the entropy of a coin with bias $9/13$,
$-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$. At the
optimum, the average loss per flip equals the entropy of the fitted coin.

This identity holds for every exponential family with $h\equiv1$: the
average negative log-likelihood at $\hat{\boldsymbol\eta}$ is
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$, while the
entropy of the fitted distribution is
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$.
Because $\nabla A(\hat{\boldsymbol\eta})=\bar T$, the two numbers coincide.

The second derivative of the loss at the minimum is
$13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$. Large
curvature means the loss climbs steeply away from $\hat\eta$, pinning down the
log-odds tightly. Thirteen flips leave plenty of wiggle room: moving by
$1/\sqrt{2.77}\approx0.60$ away from $\hat\eta\approx0.81$ raises the loss by
only about half a nat. [Section 36.6](#sec_mdl-maximum_likelihood) identifies this
curvature as the Fisher information and turns it into an error bar.
[Figure: Left: the Bernoulli log-partition function $A(\eta)=\log(1+e^\eta)$…](#fig_mdl-prob-log-partition) illustrates both the tangent of $A$ at
$\hat\eta$ and the shape of the negative log-likelihood.

![Left: the Bernoulli log-partition function $A(\eta)=\log(1+e^\eta)$ with its asymptotes and its tangent at $\hat\eta=\log(9/4)$, whose slope is the mean $9/13$. Right: the negative log-likelihood $13A(\eta)-x\eta$ for $x=9$ heads in 13 flips, with its minimum at $\hat\eta$, and for $x=13$ heads, which decreases for every $\eta$ and has no finite minimizer.](img/mdl-prob-log-partition.svg)

<a id="fig_mdl-prob-log-partition" name="fig_mdl-prob-log-partition"></a>

There is an important caveat: the moment-matching equation
$\nabla A(\hat{\boldsymbol\eta})=\bar T$ has a solution only if $\bar T$ is
a mean that some member of the family can actually attain. For a Bernoulli
coin, the attainable means are $\operatorname{sigmoid}(\eta)$ for real $\eta$,
namely the open interval $(0,1)$. If all 13 flips come up heads, then
$\bar T=1$ lies on the boundary and is not attainable. The negative
log-likelihood becomes $13A(\eta)-13\eta=13\log(1+e^{-\eta})$, which drops
monotonically for every $\eta$: it equals $9.01$ at $\eta=0$, $0.087$ at
$\eta=5$, and $0.0006$ at $\eta=10$. It approaches $0$ without ever reaching
it, so no finite minimizer exists; the fitted probability approaches $1$ as
$\hat\eta\to\infty$.

Logistic regression hits the exact same wall whenever a hyperplane separates
the two classes in the training set: the loss keeps decreasing as the weights
scale up, driving them toward infinity. Adding a prior on the parameters
(which we introduce at the end of this section) or using weight decay restores
a finite optimum; Exercise
[Boundaries: separable data and rare outcomes](#ex_mdl-maximum-likelihood-small-samples-boundary) in
[Section 36.6](#sec_mdl-maximum_likelihood) works out the details.

When a minimizer does exist, it is unique whenever the negative log-likelihood
is strictly convex. That holds if $\textrm{Cov}(T)$ is positive definite,
meaning no nontrivial linear combination of the sufficient statistics is
constant across the support. Such a parameterization is called *minimal*. The
categorical distribution parameterized by all $K$ logits is not minimal: the
$K$ one-hot coordinates always sum to one, so adding the same constant to
every logit leaves all probabilities unchanged. As a result, its negative
log-likelihood is flat along the direction $\mathbf 1$, and its minimizers
form a line rather than a point. Deep learning libraries keep all $K$ logits
anyway and exploit this shift invariance to subtract the largest logit before
exponentiating for numerical stability ([Concise Implementation](08_chapter_linear-classification.md#sec_softmax_concise)).

#### Generalized Linear Models <a id="subsec_mdl-glm" name="subsec_mdl-glm"></a>

Supervised learning models predict a conditional distribution over a label $y$
given an input $\mathbf x$. A *generalized linear model* chooses that
distribution from an exponential family [Eq. 36.4.1](#eq_mdl-exp_family) and lets
the input enter through a linear map $\mathbf W^\top\mathbf x$ (folding any
bias term into a constant feature). The cleanest choice sets this linear map
directly equal to the natural parameter,
$\boldsymbol\eta = \mathbf W^\top\mathbf x$, a pairing known as the
*canonical link*. Writing
$\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$
for the model's predicted mean of the sufficient statistic, the negative
log-likelihood of a single example is
$A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$. By the moment
property [Eq. 36.4.4](#eq_mdl-exp_family_moment), its gradient with respect to
$\boldsymbol\eta$ is simply $\boldsymbol\mu(\mathbf x) - T(y)$. Applying the
chain rule through $\boldsymbol\eta = \mathbf W^\top\mathbf x$ immediately
gives

$$
\nabla_{\mathbf W}\bigl(-\log p(y\mid\mathbf x)\bigr)
= \mathbf x\,\bigl(\boldsymbol\mu(\mathbf x) - T(y)\bigr)^\top .
$$

<p align="right">(36.4.6)</p>

<a id="eq_mdl-glm-gradient" name="eq_mdl-glm-gradient"></a>

Whatever the exponential family, the gradient is always the input multiplied
by the prediction error: predicted mean minus observed statistic. With the
moment property in hand, the mystery from the opening of this section resolves
in two lines. Moreover, the loss is convex in $\mathbf W$, since it composes
the convex function $A$ with a linear function of $\mathbf W$ and adds a
linear term. Note that this tidy gradient belongs specifically to the
canonical link: the probit model in [Origins of the Softmax](#subsec_mdl-softmax-origins) feeds
the same linear score into a Gaussian CDF instead, and its gradient picks up
an extra factor that varies with the prediction. Four familiar models arise
simply by swapping the exponential family:

| label $y$ | family | $T(y)$ | mean $\boldsymbol\mu(\mathbf x)$ | model |
|:--|:--|:--|:--|:--|
| real number | Gaussian, variance 1 | $y$ | $\eta$ | linear regression |
| yes or no | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | logistic regression |
| one of $K$ classes | categorical | one-hot $\mathbf y$ | $\mathrm{softmax}(\boldsymbol\eta)$ | softmax regression |
| count | Poisson | $y$ | $e^{\eta}$ | Poisson regression |

To see the rule on a less familiar label, consider a Poisson model for count
data. If the model predicts a mean of $e^\eta=3$ for an input and the observed
count is $y=5$, then the gradient of the loss with respect to $\eta$ is
$3-5=-2$. A gradient descent step therefore increases $\eta$ and pushes the
predicted mean upward toward $5$.

In the first row, fixing the Gaussian variance at $1$ puts the quadratic term
$e^{-y^2/2}$ into the base measure $h(y)$, so the negative log-likelihood
reduces to the squared loss of [Section 2.1](07_chapter_linear-regression.md#sec_linear_regression) up to an
additive constant. A deep neural network keeps this final layer intact (a
linear map into natural parameters followed by the family's negative
log-likelihood), while replacing the raw input $\mathbf x$ with learned
representations. Although the overall loss is no longer convex in the network
weights, its gradient with respect to the natural parameters at the output
layer remains prediction minus observation (Bishop, 2006).

### Origins of the Softmax <a id="subsec_mdl-softmax-origins" name="subsec_mdl-softmax-origins"></a>

Throughout the main text, classifiers convert a vector of $K$ logits
$\mathbf z$ into class probabilities using the *softmax*,

$$
\mathrm{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad k=1,\dots,K.
$$

<p align="right">(36.4.7)</p>

<a id="eq_mdl-exp_family_softmax" name="eq_mdl-exp_family_softmax"></a>

We just saw this map emerge from the categorical row of our exponential-family
tables. It has obvious desirable properties: each probability increases with
its own logit, and all probabilities are positive and sum to one. Yet many
other maps share those properties; normalizing $\log(1+e^{z_k})$ instead of
$e^{z_k}$, for instance, also produces positive probabilities that preserve
the ranking of the logits. What sets the softmax apart is that logit
differences are log-odds: $z_i-z_j=\log(p_i/p_j)$. Remarkably, three
independent arguments from three different fields all converge on this exact
formula: a model of noisy human choices, the Boltzmann distribution of
statistical physics, and the exponential family. The third is the shortest and
is the only one the rest of this section relies on.

#### Noisy Choices and Gumbel Noise <a id="noisy-choices-and-gumbel-noise" name="noisy-choices-and-gumbel-noise"></a>

The first argument models how discrete labels are generated in the first
place. Imagine a decision maker, such as a shopper choosing a product or an
annotator labeling an image, who assigns each option $k$ an underlying score
$z_k$ but makes occasional errors. A natural way to model noisy selection is to add
independent random noise $\epsilon_k$ to every score and pick the option with
the highest perturbed score:

$$
y = \operatorname*{argmax}_{k}\,(z_k+\epsilon_k).
$$

Under this model, the probability of class $k$ is the chance that option $k$
wins the noisy contest, so its formula is determined by the distribution of
the noise. Gaussian noise is the first thing most people try. With two options
and $\epsilon_k\sim\mathcal N(0,s^2)$, option 1 wins whenever
$\epsilon_2-\epsilon_1<z_1-z_2$. Because the difference
$\epsilon_2-\epsilon_1$ is itself Gaussian with variance $2s^2$, the winning
probability is

$$
P(y=1) = \Phi\Bigl(\frac{z_1-z_2}{\sqrt2\,s}\Bigr),
$$

where $\Phi$ denotes the standard Gaussian CDF (and $\phi$ its density). This
is the *probit* model: the choice probability depends only on the score gap,
measured in units of the noise scale.

Unfortunately, the probit model loses its closed form as soon as there are
more than two options. The probability that option $k$ beats all $K-1$ rivals
becomes an integral of a product of $K-1$ Gaussian CDFs, which has no
elementary formula and would have to be integrated numerically, along with its
gradient, for every training example at every step.

Switching from Gaussian to Gumbel noise eliminates that integral completely.
The standard *Gumbel* distribution has the CDF $G(x)=\exp(-e^{-x})$. It arises
naturally in extreme-value theory as the limiting distribution of the
suitably shifted and scaled maximum of many independent draws from an exponentially
decaying tail, such as a Gaussian or exponential distribution
(Gumbel, 1954), and McFadden (1974) introduced it to model
economic choice.

**Proposition (Gumbel noise gives the softmax).** *If
$\epsilon_1,\dots,\epsilon_K$ are independent standard Gumbel random
variables, then the noisy argmax follows the softmax distribution,*

$$
P\Bigl(\operatorname*{argmax}_j\,(z_j+\epsilon_j)=k\Bigr) = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} .
$$

**Proof.** Let $S=\sum_j e^{z_j}$. Each perturbed score $z_j+\epsilon_j$ has
CDF $G(t-z_j)=\exp(-e^{z_j}e^{-t})$. Conditioned on option $k$ achieving a
score of $t=z_k+\epsilon_k$, independence implies that all other $K-1$ options
fall below $t$ with probability
$\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$.
Multiplying by the density $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ of
$t=z_k+\epsilon_k$, integrating over $t$, and substituting $v=e^{-t}$ yields

$$
P(y=k) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp\bigl(-Se^{-t}\bigr)\,dt
= e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{S} . \quad\blacksquare
$$

The calculation succeeds because a product of Gumbel CDFs is still a Gumbel
CDF. Across all $K$ options, the maximum score satisfies
$P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$, meaning
the winning score is simply a standard Gumbel variable shifted by the
log-sum-exp $\log\sum_j e^{z_j}$. Viewed this way, log-sum-exp acts as a
smooth maximum of the logits, and its gradient, the softmax, gives the
probability that each option achieves that maximum. Exercise
[Exponential races](#ex_mdl-distributions-exponential-races) offers a second proof of the
same identity using competing exponential waiting times.

Read in reverse, the proposition doubles as a sampling algorithm: to draw a
category from $\mathrm{softmax}(\mathbf z)$, add independent standard Gumbel
noise to each logit and take the argmax. This is the widely used *Gumbel-max
trick*.

For the remainder of [Origins of the Softmax](#subsec_mdl-softmax-origins), we follow the main
text and use $T$ to denote a temperature rather than a sufficient statistic.
Because
$\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$
for any $T>0$, scaling the Gumbel noise by $T$ samples from
$\mathrm{softmax}(\mathbf z/T)$: noisier decisions correspond to higher
temperatures. Let us test the Gumbel-max trick directly by drawing $10^5$
choices over four logits at $T=1$ and $T=2$ and comparing the empirical win
rates against the exact softmax probabilities.

<a id="mdl-exponential-family-noisy-choices-and-gumbel-noise" name="mdl-exponential-family-noisy-choices-and-gumbel-noise"></a>

```python
z = np.array([2.0, 1.0, 0.1, -1.0])                      # four logits
softmax = lambda v: np.exp(v) / np.exp(v).sum()
rng = np.random.default_rng()
n = 100_000
for T in (1.0, 2.0):                                      # noise scale = temperature
    winners = np.argmax(z + T * rng.gumbel(size=(n, 4)), axis=1)
    freq = np.bincount(winners, minlength=4) / n
    print(f'T = {T:.0f}: argmax frequencies {freq.round(3)}')
    print(f'      softmax(z / T)        {softmax(z / T).round(3)}'
          f'  max diff {np.abs(freq - softmax(z / T)).max():.3f}')
```

The empirical frequencies agree with $\mathrm{softmax}(\mathbf z/T)$ to within
a few thousandths, right at the Monte Carlo noise floor for $10^5$ draws.
Doubling the noise scale flattens the win rates in the exact same way as
halving the logits.

With two options, the difference of two independent standard Gumbel random
variables follows the logistic distribution, whose CDF is
$\operatorname{sigmoid}(x)=1/(1+e^{-x})$, so this *logit* model yields
$P(y=1)=\operatorname{sigmoid}(z_1-z_2)$. Because the sigmoid closely tracks a
rescaled Gaussian CDF ($|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$ for all
$x$), fitted probit and logit models produce nearly identical probabilities on
ordinary examples. Where they diverge is in the tails: on a confidently
mislabeled outlier, the logit loss grows only linearly in the score difference,
whereas the probit loss grows quadratically, allowing outliers to pull a
probit fit much harder (Exercise [Probit and logit](#ex_mdl-distributions-probit-logit)).

#### Temperature and the Boltzmann Distribution <a id="temperature-and-the-boltzmann-distribution" name="temperature-and-the-boltzmann-distribution"></a>

The second argument comes from statistical physics, where the exact same
exponential law governs energy states. A physical system in thermal
equilibrium at temperature $T$, such as a molecule in a gas, occupies a state
$k$ of energy $E_k$ with probability

$$
p_k = \frac{\exp\bigl(-E_k/(k_{\mathrm B}T)\bigr)}{\sum_j \exp\bigl(-E_j/(k_{\mathrm B}T)\bigr)},
$$

where $k_{\mathrm B}$ is Boltzmann's constant. Lower-energy states are more
probable, and the temperature $T$ controls how sharply probability
concentrates on them. Boltzmann discovered this distribution for gas
molecules, and Gibbs (1902) built statistical mechanics upon it. If we
measure temperature in energy units (setting $k_{\mathrm B}=1$) and identify
energies with negative logits ($E_k=-z_k$), the Boltzmann law becomes
$\mathrm{softmax}(\mathbf z/T)$. In this language, a logit is a negative
energy, and the most likely class is simply the lowest-energy state.

Our maximum-entropy proposition derives the same formula without invoking
physics at all. A physicist fixes the mean energy and assumes nothing else; in
classification, the analogous constraint fixes the average logit
$\sum_k p_k z_k$. Take the $K$ classes as outcomes with $h\equiv1$ and treat
the logit $z_k$ as the statistic. Among all distributions on the $K$ classes
achieving a prescribed average logit (strictly between the smallest and
largest entries of $\mathbf z$), the maximum-entropy distribution is
$p_k\propto e^{\eta z_k}$. Whenever the target average exceeds the unweighted
mean of the logits, $\eta>0$, and setting $T=1/\eta$ recovers
$\mathrm{softmax}(\mathbf z/T)$. As $T$ cools from $\infty$ down to $0$, the
average logit rises smoothly from the mean of the logits to their maximum. For
the logits $\mathbf z=(2,1,0.1,-1)$ in our simulation, the standard softmax
($T=1$) achieves an average logit of $1.49$, sitting between the unweighted mean
$0.525$ and the maximum $2$.

#### The Categorical as an Exponential Family <a id="the-categorical-as-an-exponential-family" name="the-categorical-as-an-exponential-family"></a>

The third argument is the one we already uncovered earlier in this section.
Encoding a class label as a one-hot vector $\mathbf y$, the categorical
distribution is $P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$
with log-partition function $A(\mathbf z)=\log\sum_k e^{z_k}$, an exponential
family whose natural parameters are the logits. By the moment property, its
mean is $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$.
Its negative log-likelihood is automatically convex in $\mathbf z$, and by
[Eq. 36.4.6](#eq_mdl-glm-gradient), its gradient is simply
$\mathrm{softmax}(\mathbf z)-\mathbf y$.

All three arguments arrive at the same function, yet each illuminates a
different facet of it: noisy choices give us an exact sampler, the Boltzmann
distribution explains temperature scaling, and the exponential family hands us
a convex loss and its effortless gradient.

### Conjugate Priors <a id="conjugate-priors" name="conjugate-priors"></a>

Maximum likelihood compresses 9 heads in 13 flips into a single number,
$9/13$. A point estimate alone cannot tell us how confident to be in it:
9 heads in 13 flips and 900 heads in 1300 flips produce the exact same ratio.
Representing our knowledge as a probability distribution over the coin's bias
captures that uncertainty directly, and ideally it should absorb each new flip
through a simple update rather than starting from scratch.

From here on, we treat the bias itself as an unknown random quantity and
denote it by $\theta$, matching the notation of the upcoming sections. A
distribution over $\theta$ before seeing the data is a *prior*. Bayes' rule
multiplies the prior by the likelihood and normalizes the result,
$p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$, producing the *posterior*.
A prior is *conjugate* to a likelihood when the posterior belongs to the very
same family of distributions as the prior, so that observing data merely
updates its parameters.

#### The Beta Prior on a Coin <a id="the-beta-prior-on-a-coin" name="the-beta-prior-on-a-coin"></a>

A prior on a coin's bias must be a density supported on $[0,1]$. Viewed as a
function of $\theta$, the likelihood of $x$ heads in $n$ flips is
$\theta^x(1-\theta)^{n-x}$, so a prior with the same algebraic form combines
with it simply by adding exponents. Its normalizing constant uses the Gamma
function $\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ from
[Section 36.3](#sec_mdl-distributions), which generalizes the factorial via
$\Gamma(z+1)=z\,\Gamma(z)$ and $\Gamma(n+1)=n!$. The *Beta* distribution with
parameters $a,b>0$ has the density

$$
\mathrm{Beta}(\theta\mid a,b) = \frac{\theta^{a-1}(1-\theta)^{b-1}}{B(a,b)}, \qquad 0\le\theta\le1,
$$

<p align="right">(36.4.8)</p>

<a id="eq_mdl-beta_pdf" name="eq_mdl-beta_pdf"></a>

where the normalizer $B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$
equals $\Gamma(a)\Gamma(b)/\Gamma(a+b)$. The mean follows effortlessly from
this normalizer, since multiplying the density by $\theta$ simply increments
$a$ by one:

$$
\mathbb{E}[\theta]
= \frac{1}{B(a,b)}\int_0^1 \theta^{a}(1-\theta)^{b-1}\,d\theta
= \frac{B(a+1,b)}{B(a,b)}
= \frac{a}{a+b},
$$

where we used $\Gamma(a+1)=a\,\Gamma(a)$ and
$\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ to cancel the Gamma factors. Applying the
same trick twice yields the variance; writing $m=a/(a+b)$ for the mean,

$$
\textrm{Var}(\theta) = \frac{ab}{(a+b)^2(a+b+1)} = \frac{m(1-m)}{a+b+1}.
$$

Larger values of $a+b$ concentrate the density more tightly around its mean,
while $a=b=1$ gives the flat uniform density on $[0,1]$.

Now suppose we observe $x$ heads in $n$ flips. Multiplying the prior by the
likelihood adds the exponents directly,

$$
\underbrace{\theta^{a-1}(1-\theta)^{b-1}}_{\text{prior}}\cdot
\underbrace{\theta^{x}(1-\theta)^{n-x}}_{\text{likelihood}}
= \theta^{(a+x)-1}(1-\theta)^{(b+n-x)-1},
$$

which, once normalized, is again a Beta density with parameters shifted by the
observed counts:

$$
\theta \mid x \;\sim\; \mathrm{Beta}\bigl(a+x,\ b+n-x\bigr).
$$

<p align="right">(36.4.9)</p>

<a id="eq_mdl-beta_posterior" name="eq_mdl-beta_posterior"></a>

This update has a clean *pseudo-count* interpretation: $a$ and $b$ act as
prior counts of heads and tails, and seeing $x$ heads and $n-x$ tails simply
adds them to the tally. The posterior mean,

$$
\mathbb{E}[\theta\mid x] = \frac{a+x}{a+b+n},
$$

is the fraction of heads after folding in those pseudo-counts. It sits between
the prior mean $a/(a+b)$ and the maximum-likelihood estimate $x/n$, converging
to $x/n$ as $n$ grows large.

Be careful about one subtle distinction: how many flips the prior is worth
depends on which summary you compute. When both posterior parameters exceed
$1$, the posterior mode is $(a+x-1)/(a+b+n-2)$, so the prior contributes
$a-1$ heads and $b-1$ tails to the mode. To keep the convention clear once
and for all: *$a$ and $b$ are the pseudo-counts of the posterior mean, whereas
$a-1$ and $b-1$ are those of the posterior mode*. Under the uniform prior
$\mathrm{Beta}(1,1)$, the mean includes one imagined head and one imagined
tail, while the mode includes none.

Returning to our chapter's coin with the uniform prior, 9 heads in 13 flips
update $\mathrm{Beta}(1,1)$ to $\mathrm{Beta}(10,5)$. Its posterior mean is
$10/15=2/3$, a classic formula known as *Laplace's rule of succession*,
$(x+1)/(n+2)$ (Laplace, 1814). Its mode $9/13$ coincides with the
maximum-likelihood estimate, and its standard deviation is
$\sqrt{(2/3)(1/3)/16}\approx0.118$.

If we instead see 90 heads in 130 flips, the posterior sharpens to
$\mathrm{Beta}(91,41)$, with mean $0.689$ and standard deviation $0.040$.
Collecting ten times as many flips shrinks the standard deviation by a factor
of $2.9\approx\sqrt{133/16}$: posterior uncertainty narrows at the $1/\sqrt n$
rate, the same scaling we will see for standard errors in
[Section 36.5](#sec_mdl-statistics).

What probability should we assign to the next flip landing heads? Given
$\theta$, that probability is $\theta$; averaging over our posterior beliefs
yields
$P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$.
For our coin, that predictive probability is $2/3$: Laplace's rule directly
gives the probability of the next head.

Conjugacy saved us from computing the normalizing integral in Bayes' rule.
What if our prior is not conjugate? In one dimension, we can simply evaluate
the product of prior and likelihood on a fine grid of $\theta$ values and
normalize the sum. Consider a Gaussian prior on the natural parameter,
$\eta\sim\mathcal N(0,1)$, the same kind of prior that
[Section 36.8](#sec_mdl-bayesian-computation) places on logistic-regression weights.
It expresses a belief that the coin is probably near fair, and it is not
conjugate to the Bernoulli likelihood: by a change of variables, its density
in $\theta$ is $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$, where $\phi$ is the
standard Gaussian density, which is not a Beta density. Let us compute the
posterior under both priors on the same grid and compare their summaries.

<a id="distributions-conjugate" name="distributions-conjugate"></a>

```python
x, n = 9, 13                                     # 9 heads in 13 flips
theta = np.linspace(0, 1, 100_001)[1:-1]         # interior grid points
eta = np.log(theta) - np.log1p(-theta)           # natural parameter
priors = {'Beta(1, 1)': np.ones_like(theta),     # densities in theta
          'eta ~ N(0, 1)': np.exp(-eta**2 / 2) / (theta * (1 - theta))}
for name, prior in priors.items():
    post = prior * theta**x * (1 - theta)**(n - x)
    post /= post.sum()                           # grid weights sum to one
    mean = post @ theta
    sd = math.sqrt(post @ (theta - mean)**2)
    print(f'{name:13s}: mean {mean:.3f}, sd {sd:.3f}, '
          f'mode {theta[post.argmax()]:.3f}')
```

Under the uniform prior, the grid recovers the exact moments of
$\mathrm{Beta}(10,5)$: mean $0.667$, standard deviation $0.118$, and mode
$9/13\approx0.692$. Placing a Gaussian prior on the log-odds pulls the
posterior closer to a fair coin, lowering the mean to $0.644$, the mode to
$0.665$, and the standard deviation slightly to $0.111$. A grid handles the
non-conjugate prior just as easily as the conjugate one, but only because
$\theta$ is scalar; [Section 36.8](#sec_mdl-bayesian-computation) develops methods
that scale to high-dimensional parameter vectors.
[Figure: Bayesian updating of a coin's bias $\theta$](#fig_mdl-prob-beta-posterior) visualizes how the Beta posterior
sharpens as flips accumulate.

![Bayesian updating of a coin's bias $\theta$. Left: the flat $\mathrm{Beta}(1,1)$ prior. Middle: the $\mathrm{Beta}(10,5)$ posterior after 9 heads in 13 flips of a coin with true bias $\theta^\ast=0.7$ (dashed), with mean $2/3$ and standard deviation $0.12$. Right: the $\mathrm{Beta}(91,41)$ posterior after 130 flips, with standard deviation $0.04$. Each update adds observed heads and tails to the pseudo-counts, and the posterior width shrinks like $1/\sqrt{n}$.](img/mdl-prob-beta-posterior.svg)

<a id="fig_mdl-prob-beta-posterior" name="fig_mdl-prob-beta-posterior"></a>

#### Conjugacy for Every Exponential Family <a id="conjugacy-for-every-exponential-family" name="conjugacy-for-every-exponential-family"></a>

At first glance, the Beta update looks like a lucky algebraic coincidence. In
fact, it is a universal property of exponential families: every exponential
family admits a conjugate prior, and updating it always amounts to adding the
sufficient statistics.

**Proposition (conjugate prior).** *Consider a likelihood
[Eq. 36.4.1](#eq_mdl-exp_family) and the prior on its natural parameters*

$$
p(\boldsymbol\eta) \propto \exp\bigl(\boldsymbol\nu^\top\boldsymbol\eta - \kappa\,A(\boldsymbol\eta)\bigr),
$$

<p align="right">(36.4.10)</p>

<a id="eq_mdl-exp_family_conjugate" name="eq_mdl-exp_family_conjugate"></a>

*where $\boldsymbol\nu\in\mathbb R^d$ and $\kappa\in\mathbb R$ are chosen so
that the density is normalizable. After $n$ independent observations
$\mathbf x_1,\dots,\mathbf x_n$, the posterior retains the exact same form,
with $\boldsymbol\nu$ updated to $\boldsymbol\nu+\sum_i T(\mathbf x_i)$ and
$\kappa$ updated to $\kappa+n$.*

**Proof.** Dropping factors that do not depend on $\boldsymbol\eta$, the
likelihood contributes
$\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$.
Multiplying it by the prior combines the exponents in a single line:

$$
e^{\boldsymbol\nu^\top\boldsymbol\eta-\kappa A(\boldsymbol\eta)}\cdot
e^{\boldsymbol\eta^\top\sum_iT(\mathbf x_i)-nA(\boldsymbol\eta)}
= e^{(\boldsymbol\nu+\sum_iT(\mathbf x_i))^\top\boldsymbol\eta-(\kappa+n)A(\boldsymbol\eta)} .
$$

Normalizing this product gives the posterior, which therefore belongs to the
same family with the updated parameters $\boldsymbol\nu+\sum_i T(\mathbf x_i)$
and $\kappa+n$. $\blacksquare$

The prior's parameters $\boldsymbol\nu$ and $\kappa$, called
*hyperparameters*, behave like *pseudo-data*: $\boldsymbol\nu$ acts as a prior
sum of sufficient statistics and $\kappa$ as a prior sample size
(Bishop, 2006). For the Bernoulli coin, this prior is written in terms of
the logit $\eta=\log\frac{\theta}{1-\theta}$; changing variables from $\eta$
to $\theta$ transforms it into $\mathrm{Beta}(\nu,\kappa-\nu)$, and the
general update $\nu\to\nu+x$, $\kappa\to\kappa+n$ reproduces the Beta update
$a\to a+x$, $b\to b+n-x$. Exercise
[Conjugate priors from natural parameters](#ex_mdl-distributions-conjugate-recipe) works through this change of
variables, including its Jacobian.

#### Gamma–Poisson and Dirichlet–Multinomial <a id="subsec_mdl-other-conjugate-pairs" name="subsec_mdl-other-conjugate-pairs"></a>

Two more widely used conjugate pairs follow the same pattern, one for event
rates and one for categorical probabilities over words or classes. Viewed as a
function of the rate $\lambda$, the likelihood of $n$ Poisson counts
$x_1,\dots,x_n$ is proportional to $\lambda^{\sum_i x_i}e^{-n\lambda}$. The
matching conjugate prior is the *Gamma* distribution with shape $a>0$ and rate
$b>0$, whose density is
$\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$
for $\lambda>0$ (with mean $a/b$). Multiplying prior and likelihood yields the
posterior $\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$, so the prior
encodes $a$ imagined events spread across $b$ imagined time periods. Exercise
[Conjugate priors from natural parameters](#ex_mdl-distributions-conjugate-recipe) derives this pair directly from
the general proposition.

To generalize the Beta prior from two outcomes to $K$ categories, we use the
*Dirichlet* distribution, a density over probability vectors $\mathbf p$ with
$p_k\ge0$ and $\sum_k p_k=1$. With concentration parameters $a_k>0$, its
density is

$$
\mathrm{Dir}(\mathbf p\mid\mathbf a)=\frac{\Gamma(\sum_ka_k)}{\prod_k\Gamma(a_k)}\prod_{k=1}^K p_k^{a_k-1},
$$

which has mean $\mathbb{E}[p_k]=a_k/\sum_j a_j$ and reduces to the Beta
distribution when $K=2$. Observing category counts $x_1,\dots,x_K$ gives a
likelihood proportional to $\prod_k p_k^{x_k}$, so the posterior is
$\mathrm{Dir}(\mathbf a+\mathbf x)$: each category's observed count is added
to its pseudo-count.

To see why this matters in practice, suppose a three-word vocabulary produces
the counts $(3,0,1)$. The maximum-likelihood estimate $(0.75,0,0.25)$ assigns
probability zero to the unseen second word, which would make any future
document containing that word seem impossible. Placing a uniform prior
$\mathrm{Dir}(1,1,1)$ on $\mathbf p$ yields the posterior
$\mathrm{Dir}(4,1,2)$, whose mean is
$(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$. Adding one to every count before
normalizing, known as *add-one smoothing*, is simply the posterior mean under
this Dirichlet prior; the Naive Bayes classifier in
[Section 36.11](#sec_mdl-naive_bayes) uses the two-class case.

Closed-form posteriors are the exception rather than the rule: outside
conjugate pairs, Bayesian inference requires numerical approximation
([Section 36.8](#sec_mdl-bayesian-computation)). Before tackling that, however, we
need an answer to a more basic question about point estimates. From 13 flips
we obtained $9/13$, a single number without an error bar: how far might $9/13$
be from the true bias, and does a coin with 11 heads in 13 flips really differ
from one with 9? [Section 36.5](#sec_mdl-statistics) takes up these questions.

### Summary <a id="summary-4" name="summary-4"></a>

Nearly every distribution in our catalogue shares the exponential-family form
$h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$,
where data and parameters interact solely through the inner product
$\boldsymbol\eta^\top T(\mathbf x)$, and maximizing entropy under fixed
average statistics produces this exact form. Differentiating the
log-partition function $A$ generates moments: $\nabla A$ is the mean of $T$
and $\nabla^2 A$ is its covariance, which immediately proves that $A$ is
convex. Consequently, maximum likelihood is a convex optimization problem
that matches the model's expected sufficient statistics to their sample
averages, admitting a finite solution whenever that sample average is
attainable. Pairing an exponential family with its canonical link yields a
generalized linear model whose gradient is always input times prediction minus
observation, unifying linear, logistic, softmax, and Poisson regression while
explaining why non-canonical links such as the probit behave differently. The
softmax emerges as the mean map of the categorical family (as well as from
Gumbel noise and the Boltzmann distribution). Finally, every exponential
family admits a conjugate prior updated simply by adding sufficient
statistics; for a coin, $\mathrm{Beta}(a,b)$ contributes $a$ and $b$
pseudo-counts to the posterior mean and $a-1$ and $b-1$ to the mode.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-distributions-exponential-races" name="ex_mdl-distributions-exponential-races"></a>**Exponential races.** Let $X_1,\dots,X_m$ be independent with
   $X_i\sim\mathrm{Exp}(\lambda_i)$, for example the waiting times for the next
   event in $m$ independent event streams.
    1. Show that $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$.
    1. Show that the $j$-th stream fires first with probability
       $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$.
    1. Let $V_1,\dots,V_K$ be independent $\mathrm{Exp}(1)$ variables and let
       $\mathbf z\in\mathbb R^K$ be a vector of logits. Use (b) to show that
       $\operatorname{argmax}_k\,(z_k-\log V_k)$ is distributed according to
       the softmax probabilities [Eq. 36.4.7](#eq_mdl-exp_family_softmax). Because
       $-\log V_k$ has the standard Gumbel distribution, this is a second
       proof that Gumbel noise gives the softmax.

1. <a id="ex_mdl-distributions-max-entropy-integers" name="ex_mdl-distributions-max-entropy-integers"></a>**Maximum entropy on the integers.** Consider distributions
   $(p_0,p_1,p_2,\dots)$ on $\{0,1,2,\dots\}$ with a fixed mean $m>0$.
    1. Maximize the Shannon entropy $H[p]=-\sum_k p_k\log p_k$ subject to
       $\sum_k p_k=1$ and $\sum_k k\,p_k=m$, using Lagrange multipliers
       ([Equality Constraints and Lagrange Multipliers](32_chapter_mdl-optimization.md#subsec_mdl-lagrange-multipliers)). Show that the stationary
       point is a geometric distribution $p_k=(1-r)\,r^k$, and express $r$
       through $m$.
    1. Repeat the derivation for the entropy relative to $h(k)=1/k!$,
       $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$, and show that the
       stationary point is $\mathrm{Poisson}(m)$.
    1. At $m=4$, compute the Shannon entropy of both distributions
       numerically. Which one is larger, and why must it be? Compare
       $P(X\ge15)$ under the two distributions. Which assumption about large
       counts does the choice of base measure encode?
    1. A stationary point of a Lagrangian need not be a maximum. Use the
       maximum-entropy proposition to prove that the two distributions of
       (a) and (b) are the global maximizers, by exhibiting each as a member
       of an exponential family whose mean equals $m$.

1. <a id="ex_mdl-distributions-log-partition-moments" name="ex_mdl-distributions-log-partition-moments"></a>**Moments from the log-partition.** The moment property
   [Eq. 36.4.4](#eq_mdl-exp_family_moment) and its second-order form
   $\nabla^2A=\textrm{Cov}(T)$ turn moment calculations into
   differentiation.
    1. For the Poisson, $A(\eta)=e^\eta$. Derive the mean and the variance
       from $A$. Which property of the function $A$ makes them equal?
    1. For the Gaussian, the natural parameters are $\eta_1=\mu/\sigma^2$
       and $\eta_2=-1/(2\sigma^2)$. Show that
       $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$, and differentiate it to
       recover $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ and
       $\textrm{Cov}(x,x^2)$.
    1. The Laplace distribution with a fixed location $\mu$ and scale $b$ has
       the sufficient statistic $T(x)=|x-\mu|$. Write it in the form
       [Eq. 36.4.1](#eq_mdl-exp_family), and use $A$ to compute
       $\mathbb{E}\,|x-\mu|$ and $\textrm{Var}|x-\mu|$. Check the result
       against the Laplace variance $2b^2$.
    1. For $n$ Gaussian observations, write the two moment-matching
       equations $\nabla A(\hat{\boldsymbol\eta})=\bar T$ and solve them for
       $\hat\mu$ and $\hat\sigma^2$. What happens for $n=1$? Relate your
       answer to the condition that $\bar T$ be an attainable mean.

1. <a id="ex_mdl-distributions-probit-logit" name="ex_mdl-distributions-probit-logit"></a>[code] **Probit and logit.** For two classes with the score difference
   $m=z_1-z_2$, the logit model gives $P(y=1)=\operatorname{sigmoid}(m)$ and
   the probit model with noise scale $s$ gives
   $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$.
    1. Show that the difference of two independent standard Gumbel variables
       has the CDF $\operatorname{sigmoid}(x)$. The standard Gumbel
       distribution has variance $\pi^2/6$. Find the scale $c$ for which the
       distribution with CDF $\operatorname{sigmoid}(cx)$ has variance 1,
       like the standard Gaussian.
    1. Find numerically the scale $c$ that minimizes
       $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$, and the value of this
       maximum. Why is this scale smaller than the one of (a)?
    1. An example of class 2 lies on the wrong side of the decision
       boundary, with $m>0$. Show that its negative log-likelihood
       $-\log\operatorname{sigmoid}(-m)$ under the logit model lies between
       $m$ and $m+e^{-m}$, and that its derivative with respect to $m$ is
       less than 1. Use the bounds
       $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ for $x>0$ to
       show that its negative log-likelihood
       $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ under the probit model grows like
       $m^2/(4s^2)$, and that its derivative grows linearly in $m$.
    1. Draw 100 inputs $x\sim\mathcal N(1,1)$ of class 1 and 100 inputs
       $x\sim\mathcal N(-1,1)$ of class 2, and let $m=wx+b$. Fit $(w,b)$ by
       maximum likelihood under both models. Then add three examples at
       $x=6$ labeled as class 2, and fit again. For each model, compute the
       ratio of the slope $w$ with these mislabeled examples to the slope
       without them, and explain the difference between the models with (c).
       Compute $\log\Phi$ with a numerically stable routine such as
       `scipy.special.log_ndtr`.

1. <a id="ex_mdl-distributions-minimal-categorical" name="ex_mdl-distributions-minimal-categorical"></a>**Minimal categorical family.** ● Code a categorical outcome as a one-hot
   vector $\mathbf x\in\{0,1\}^K$ with class probabilities
   $\mathbf p=\mathrm{softmax}(\mathbf z)$, written as an exponential family
   with $T(\mathbf x)=\mathbf x$, natural parameters $\mathbf z$ and
   $A(\mathbf z)=\log\sum_ke^{z_k}$.
    1. Compute $\nabla^2 A(\mathbf z)$ and show that it equals the
       covariance $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$
       of the one-hot vector $\mathbf x$. Every one-hot vector satisfies
       $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$. Show that
       $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$, and that the gradient of
       the negative log-likelihood of a dataset is orthogonal to $\mathbf 1$
       at every $\mathbf z$. Gradient descent with a small step size runs on
       the logits from a starting point $\mathbf z_0$, and every class
       occurs in the data. Which function of $\mathbf z$ does gradient
       descent never change? Which of the minimizers does it therefore
       approach?
    1. Fix $z_K=0$. This gives a minimal representation with
       $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ and
       $T(\mathbf x)=(x_1,\dots,x_{K-1})$. Show that $\nabla^2A(\boldsymbol\eta)$
       is positive definite whenever every $p_k>0$. Given class counts
       $n_1,\dots,n_K$, solve the moment-matching condition
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$ for the maximum-likelihood
       $\hat{\boldsymbol\eta}$. What happens when some class has $n_k=0$?

1. <a id="ex_mdl-distributions-poisson-regression" name="ex_mdl-distributions-poisson-regression"></a>[code] **Poisson regression.** ● A generalized linear model for counts
   makes the natural parameter of a Poisson an affine function of the
   features: $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$ with
   $\eta_i=\mathbf w^\top\mathbf x_i+b$.
    1. Use the negative log-likelihood [Eq. 36.4.5](#eq_mdl-exp_family_nll) to
       write the loss as a function of $(\mathbf w,b)$, and compute its
       gradient and Hessian. Show that the loss is convex. Which equations
       does a zero gradient impose on the fitted means
       $\hat m_i=e^{\hat\eta_i}$?
    1. Generate $n=1000$ examples with $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$,
       $\mathbf w=(-0.3,1.0)$ and $b=0.5$. Starting from zero, fit
       $\mathbf u=(\mathbf w,b)$ with Newton's method, which repeats
       the step $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$
       for the loss $L$, and check the equations of (a) at the solution.
    1. Multiply each rate by an independent $g_i\sim\mathrm{Gamma}(1,1)$,
       which has mean $1$, so that the counts become overdispersed while their
       conditional means stay $e^{\eta_i}$. Fit the Poisson model to $200$
       such datasets and to $200$ datasets without the multiplier. Compare
       the mean and the standard deviation of the estimates across datasets.
       Explain the behavior of the mean with the equations of (a).

1. <a id="ex_mdl-distributions-conjugate-recipe" name="ex_mdl-distributions-conjugate-recipe"></a>**Conjugate priors from natural parameters.** ● For a scalar natural
   parameter $\eta$, the conjugate prior
   [Eq. 36.4.10](#eq_mdl-exp_family_conjugate) reads
   $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$, and $n$
   observations update it by $\nu\to\nu+\sum_i T(x_i)$ and
   $\kappa\to\kappa+n$.
    1. For the Poisson, $\eta=\log\lambda$ and $A(\eta)=e^\eta$. Change
       variables from $\eta$ to $\lambda$, including the Jacobian, and show
       that the prior on $\lambda$ is a Gamma distribution. Identify its shape
       and rate, and check that the update reproduces the Gamma posterior
       of [Gamma–Poisson and Dirichlet–Multinomial](#subsec_mdl-other-conjugate-pairs).
    1. For the Bernoulli, $\eta=\log\frac{\theta}{1-\theta}$ and
       $A(\eta)=\log(1+e^\eta)$. Show that the prior on $\theta$ is
       $\mathrm{Beta}(\nu,\kappa-\nu)$, and find the values of $(\nu,\kappa)$
       for which it is normalizable.
    1. Take the flat prior on the logit, $\nu=\kappa=0$. Which density on
       $\theta$ does it induce, and is that density normalizable? After $x$
       heads in $n$ flips, when is the posterior normalizable, and what is
       its mean? Compare it with the mean of the posterior
       [Eq. 36.4.9](#eq_mdl-beta_posterior) under the uniform prior
       $\mathrm{Beta}(1,1)$ on $\theta$. What does the comparison say about
       the phrase "a flat prior"?

[Discussions](https://d2l.discourse.group/t/36862)

## Statistics <a id="sec_mdl-statistics" name="sec_mdl-statistics"></a>

Every model in this book is eventually judged by a number computed on held-out
data: a test accuracy, a validation loss, or a benchmark score. We tend to
treat that number as an intrinsic property of the model, yet it also reflects
the particular examples that happened to land in the test set. Suppose a
classifier answers 912 of 1,000 test questions correctly, giving an accuracy of
91.2%. On a different set of 1,000 questions from the same source, it would
score slightly higher or slightly lower, so 91.2% is really one realization of
a random variable. Now suppose a second model answers 921 of those same
questions correctly. Is it actually better, or did this particular batch of
questions happen to favor it?

Statistics answers questions like this by asking how an estimate would fluctuate
across all the alternative samples we never drew. Those fluctuations follow a
distribution, the *sampling distribution* of the estimate, and every tool in
this section is built to describe it or reason with it. Its center and spread
tell us whether an estimate is systematically off target and how widely it
scatters. A hypothesis test checks whether an observed difference fits
comfortably inside the scatter that chance alone would produce. A confidence
interval collects all parameter values that the data cannot rule out. And when
no closed-form formula describes the sampling distribution, the bootstrap
simulates it directly from the data in hand.

In deep learning, these tools matter because almost every engineering decision
rests on comparing noisy numbers: which model to deploy, which hyperparameter
wins, or whether a new idea helped. Acting on a gap smaller than its own noise
is no better than flipping a coin. Whereas the earlier sections of this chapter
described how data behave when the underlying distribution is known, this
section works in the opposite direction, turning observed data into estimates
with honest error bars. The data need not even come from the outside world.
When we approximate an expectation by averaging samples generated on a computer
(a Monte Carlo estimate), the result is just another sample mean, so the same
theory gives its error bar ([Monte Carlo Estimation](#subsec_mdl-monte-carlo)). Likewise, test
accuracy behaves like a coin tossed once per question, so the coin from earlier
sections (9 heads in 13 flips) will reappear along the way as a sanity check.

If you remember only three ideas from this section, make them these: mean
squared error splits cleanly into squared bias plus variance; a $p$-value is
uniformly distributed when the null hypothesis is true; and a confidence
interval is simply the set of parameter values that a hypothesis test fails to
reject. On a first reading, you can safely skim the discussions of consistency
and the delta method. Keep one caveat in mind throughout: every guarantee below
assumes that the estimator or test was chosen *before* looking at the data. At
the end of the section, we will see how easily those guarantees break down when
they are not.

<a id="statistics-imports" name="statistics-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-statistics-statistics-1" name="mdl-statistics-statistics-1"></a>

```python
from scipy.stats import norm
```

<a id="mdl-statistics-statistics-2" name="mdl-statistics-statistics-2"></a>

```python
rng = np.random.default_rng()
```

### Estimators and Their Sampling Distribution <a id="estimators-and-their-sampling-distribution" name="estimators-and-their-sampling-distribution"></a>

Before we can decide how much to trust that 91.2% accuracy, we need a precise
name for the rule that produced it and a simple probability model for how the
test questions arrived.

#### Estimators and the Sample Proportion <a id="estimators-and-the-sample-proportion" name="estimators-and-the-sample-proportion"></a>

An *estimator* is any rule that turns a sample $x_1,\ldots,x_n$ into a number
$\hat\theta_n$ intended to approximate an unknown parameter $\theta$. The
sample mean, the sample median, and the fraction of correct answers on a test
set are all estimators. Because the data are random, $\hat\theta_n$ is random
too, and its distribution across repeated samples of size $n$ is its
*sampling distribution*.

To model our classifier's test accuracy, let $x_i=1$ if the model answers
question $i$ correctly and $x_i=0$ otherwise. Assuming the test questions are
drawn independently from a large pool on which the classifier's true accuracy
is $\theta$, the indicators $x_i$ are i.i.d. Bernoulli random variables with
mean $\theta$. Our estimate is the sample proportion $\hat\theta$ of correct
answers among the $n$ questions. By linearity of expectation,
$\mathbb{E}[\hat\theta]=\theta$, and as in [Section 1.6](06_chapter_preliminaries.md#sec_prob), its variance
is $\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$. In other words, the sample
proportion is centered right on the true accuracy, and its typical error
shrinks at the rate $1/\sqrt n$. Plugging in $\theta=0.912$ and $n=1{,}000$
gives a standard deviation of
$\sqrt{0.912\cdot0.088/1000}\approx0.0090$, or about 0.9 percentage points. By
the central limit theorem, the sampling distribution is closely approximated by
a Gaussian, so roughly 95% of test sets yield an accuracy within $\pm1.8$
percentage points of $\theta$.

Rather than relying on formulas alone, we can observe this sampling
distribution directly. Let us simulate 10,000 independent test sets of 1,000
questions for a classifier whose true accuracy is $0.912$, and check the mean
and spread of the resulting accuracies.

<a id="statistics-estimator-metrics" name="statistics-estimator-metrics"></a>

```python
theta, n = 0.912, 1000
acc = rng.binomial(n, theta, 10000) / n      # accuracy on 10,000 test sets
print(f'mean {acc.mean():.4f}, std {acc.std():.4f}, '
      f'formula {np.sqrt(theta * (1 - theta) / n):.4f}')
```

Just as the formula predicted, the simulated accuracies cluster around $0.912$
with a standard deviation of $0.0090$. That cloud of 10,000 numbers, representing
accuracies on hypothetical test sets we never drew, is the object that every
tool in this section reasons about.

Now return to our second model, which answered 921 questions correctly. If its
score had been measured on a separate, independent test set of 1,000 questions,
the observed gap of $0.009$ between the two accuracies would have a standard
deviation of $\sqrt{0.0090^2+0.0085^2}\approx0.012$, where $0.0085$ comes from
evaluating the same formula at $0.921$. A gap of $0.009$ is only about 0.7 of
its own standard error, nowhere near enough to separate the two models. Here,
however, both models were evaluated on the *same* 1,000 questions. In
[Paired Comparisons](#subsec_mdl-paired-comparisons), we will see how much sharper the
comparison becomes once we take advantage of that shared test set.

#### Bias and Variance <a id="bias-and-variance" name="bias-and-variance"></a>

An estimator can miss the truth in two distinct ways: it can aim off center on
average, or it can scatter widely around its own average. The *bias* of
$\hat\theta_n$ measures the first kind of error, the systematic offset between
the estimator's average value and the true parameter,

$$
\textrm{Bias}(\hat\theta_n) = \mathbb{E}[\hat\theta_n] - \theta ,
$$

<p align="right">(36.5.1)</p>

<a id="eq_mdl-bias" name="eq_mdl-bias"></a>

where the expectation is taken over the random draw of the sample. When the
bias is zero for every possible value of $\theta$, we call the estimator
*unbiased*. The *variance* measures the second kind of error, how widely
$\hat\theta_n$ fluctuates around its own center, and its square root is the
*standard error*,

$$
\textrm{Var}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n - \mathbb{E}[\hat\theta_n])^2\bigr],
\qquad
\textrm{se}(\hat\theta_n) = \sqrt{\textrm{Var}(\hat\theta_n)} .
$$

<p align="right">(36.5.2)</p>

<a id="eq_mdl-var_est" name="eq_mdl-var_est"></a>

Put simply, bias tells us where the estimates land on average, while standard
error tells us how far a typical draw lands from that average. In our accuracy
example, the sample proportion has bias $0$ and standard error $0.009$. Notice
that variance is measured around the estimator's own mean, not around $\theta$:
a stubborn rule that ignores the data completely and always outputs $0.5$ has
zero variance, so all of its error comes from bias.

#### The Sample Variance <a id="the-sample-variance" name="the-sample-variance"></a>

The sample proportion is unbiased, which might make unbiasedness seem
automatic. Yet a biased estimator shows up immediately as soon as we try to
compute a standard error from data. The standard error of a sample mean depends
on the population variance $\sigma^2$, which is almost never known and must be
estimated from the same sample. The most natural choice is the *plug-in
variance*, the average squared deviation from the sample mean $\bar x$,

$$
s_0^2 = \frac1n\sum_{i=1}^n (x_i-\bar x)^2 .
$$

Surprisingly, $s_0^2$ is systematically too small. Why? Because $\bar x$ is the
unique point that minimizes the sum of squared deviations for *this* particular
sample. Measuring deviations from the true mean $\mu$, a different point, always
yields a larger sum, so replacing $\mu$ by $\bar x$ shrinks the numerator.

The smallest nontrivial sample, $n=2$, makes the size of this shrinkage
obvious. Here the sample mean is simply the midpoint of $x_1$ and $x_2$, so
both deviations equal $\pm(x_1-x_2)/2$, giving

$$
\sum_{i=1}^2 (x_i-\bar x)^2 = \frac{(x_1-x_2)^2}{2} .
$$

Because $x_1$ and $x_2$ are independent with mean $\mu$ and variance
$\sigma^2$, their difference $x_1-x_2$ has mean $0$ and variance $2\sigma^2$.
The right-hand side therefore has expectation $\sigma^2$. If we divide by
$n=2$, we get $\sigma^2/2$ on average, only half the true variance. Dividing by
$n-1=1$ instead recovers $\sigma^2$ on average. Remarkably, the exact same
$n-1$ correction removes the bias for every sample size $n$.

**Proposition (unbiased sample variance).** *Let $x_1,\ldots,x_n$ be i.i.d.
with mean $\mu$ and finite variance $\sigma^2$, and let $n\ge2$. Then*

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i-\bar x)^2
\qquad\textrm{satisfies}\qquad
\mathbb{E}[s^2] = \sigma^2 .
$$

<p align="right">(36.5.3)</p>

<a id="eq_mdl-unbiased-var" name="eq_mdl-unbiased-var"></a>

**Proof.** To compare the deviations around $\bar x$ with those around $\mu$,
write $x_i-\bar x=(x_i-\mu)-(\bar x-\mu)$ and expand the square. Using
$\sum_i(x_i-\mu)=n(\bar x-\mu)$ to simplify the cross term gives

$$
\begin{aligned}
\sum_{i=1}^n (x_i-\bar x)^2
 &= \sum_{i=1}^n (x_i-\mu)^2 - 2(\bar x-\mu)\cdot n(\bar x-\mu) + n(\bar x-\mu)^2 \\
 &= \sum_{i=1}^n (x_i-\mu)^2 - n(\bar x-\mu)^2 .
\end{aligned}
$$

The cross term is twice the final term with the opposite sign, so centering at
$\bar x$ instead of $\mu$ subtracts $n(\bar x-\mu)^2$ from the sum of squares.
Now take expectations of both sides. Each term $\mathbb{E}[(x_i-\mu)^2]$ equals
$\sigma^2$, so the first sum has expectation $n\sigma^2$. Meanwhile, the sample
mean has variance $\sigma^2/n$, so $\mathbb{E}[n(\bar x-\mu)^2]=\sigma^2$. The
sum of squared deviations therefore has expectation $(n-1)\sigma^2$, and
dividing by $n-1$ yields $\mathbb{E}[s^2]=\sigma^2$. $\blacksquare$

A helpful way to remember this factor is through *degrees of freedom*. The $n$
deviations $x_i-\bar x$ are constrained to sum to zero, so only $n-1$ of them
can vary freely: estimating $\bar x$ from the data uses up one degree of
freedom. The plug-in variance $s_0^2$ has bias
$\frac{n-1}{n}\sigma^2-\sigma^2=-\sigma^2/n$, which matters at small $n$ and
vanishes as the sample grows.

One caveat is worth noting: unbiasedness does not survive nonlinear
transformations. By Jensen's inequality applied to the concave square-root
function, $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, with strict
inequality whenever $s$ is not constant. For Gaussian data at $n=2$, the sample
standard deviation is $s=|x_1-x_2|/\sqrt2$, whose expectation is
$\mathbb{E}[s]=\sigma\sqrt{2/\pi}\approx0.80\,\sigma$. Thus, taking the square
root of an unbiased variance estimate still underestimates the standard
deviation by 20% on average.

In numerical libraries, you choose between these two denominators with a
"delta degrees of freedom" flag: `np.var(x, ddof=0)` divides by $n$, while
`np.var(x, ddof=1)` divides by $n-1$.

#### The Bias–Variance Decomposition <a id="subsec_mdl-bias-variance-decomposition" name="subsec_mdl-bias-variance-decomposition"></a>

To see bias and variance interact, let us construct an estimator that
deliberately trades one for the other. Suppose we observe $n=30$ noisy
measurements $x_i\sim\mathcal N(\theta,\sigma^2)$ with $\theta=1$ and
$\sigma=4$. The ordinary sample mean $\bar x$ is unbiased, with variance
$\sigma^2/n=16/30\approx0.533$ (standard error $0.73$). Now consider the
*shrunk mean* $c\,\bar x$ for a factor $0<c<1$, which pulls the sample mean
toward $0$. Pulling toward zero introduces a bias of
$c\theta-\theta=(c-1)\theta$, but it also compresses the variance to
$c^2\sigma^2/n$. At $c=0.65$, the bias is $-0.35$, while the standard error
drops sharply from $0.73$ to $0.47$. [Figure: Sampling distributions of two estimators of $\theta=1$ from 30 draws…](#fig_mdl-sampling-distribution)
shows both sampling distributions side by side.

![Sampling distributions of two estimators of $\theta=1$ from 30 draws of $\mathcal N(1,16)$. Left: the sample mean $\bar x$, with bias 0 and standard error 0.73. Right: the shrunk mean $0.65\,\bar x$, with bias $-0.35$ and standard error 0.47. Bias is the offset of the center from $\theta$; standard error is the width.](img/mdl-prob-sampling-distribution.svg)

<a id="fig_mdl-sampling-distribution" name="fig_mdl-sampling-distribution"></a>

Which estimator is actually better? The shrunk mean is systematically off
target, yet because it scatters much less, any single draw from it often lands
closer to $\theta$ than $\bar x$ does. To settle the comparison, we need a
single score that accounts for both errors at once. The *mean squared error*
(MSE) is the average squared distance from the estimator to the true parameter,

$$
\textrm{MSE}(\hat\theta_n) = \mathbb{E}\bigl[(\hat\theta_n-\theta)^2\bigr] .
$$

<p align="right">(36.5.4)</p>

<a id="eq_mdl-mse_est" name="eq_mdl-mse_est"></a>

Conveniently, the MSE decomposes cleanly into the two quantities we just
defined.

**Proposition (bias–variance decomposition).** *If $\hat\theta_n$ has finite
variance, then*

$$
\textrm{MSE}(\hat\theta_n) = \textrm{Bias}(\hat\theta_n)^2 + \textrm{Var}(\hat\theta_n) .
$$

<p align="right">(36.5.5)</p>

<a id="eq_mdl-bias-variance" name="eq_mdl-bias-variance"></a>

**Proof.** Let $m=\mathbb{E}[\hat\theta_n]$ be the center of the estimator,
and add and subtract $m$ inside the square:

$$
(\hat\theta_n-\theta)^2 = (\hat\theta_n-m)^2 + 2(\hat\theta_n-m)(m-\theta) + (m-\theta)^2 .
$$

Now take expectations term by term. The first term gives
$\textrm{Var}(\hat\theta_n)$, and the third is the constant
$\textrm{Bias}(\hat\theta_n)^2$. The cross term vanishes because $m-\theta$ is
a constant and $\mathbb{E}[\hat\theta_n-m]=0$ by definition of $m$.
$\blacksquare$

There is a nice geometric way to picture this identity: it is Pythagoras'
theorem in disguise. If we treat random variables as vectors equipped with the
inner product $\langle U,V\rangle=\mathbb{E}[UV]$, then the zero-mean
fluctuation $\hat\theta_n-m$ is orthogonal to every constant $a$, since
$\langle\hat\theta_n-m,\,a\rangle=a\,\mathbb{E}[\hat\theta_n-m]=0$. Writing the
total error $\hat\theta_n-\theta$ as the sum of this fluctuation and the
constant bias $m-\theta$ therefore breaks it into two perpendicular legs of
lengths $\textrm{se}$ and $|\textrm{Bias}|$, whose squared lengths sum to the
squared hypotenuse $\textrm{MSE}$. From this viewpoint, $\mathbb{E}[X]$ is the
orthogonal projection of $X$ onto the subspace of constants, the same
projection we met in [Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops) with
expectation playing the role of the dot product.
[Figure: The bias–variance decomposition as Pythagoras' theorem for estimators…](#fig_mdl-stat-mse-triangle) illustrates this right triangle.

![The bias–variance decomposition as Pythagoras' theorem for estimators of $\theta=1$ from 30 draws of $\mathcal N(1,16)$. Each estimator sits at horizontal coordinate $|\textrm{bias}|$ and vertical coordinate $\textrm{se}$, so its distance from the origin is $\sqrt{\textrm{MSE}}$. Shrinking $\bar x$ to $0.65\,\bar x$ adds a horizontal leg of 0.35 but cuts the vertical leg from 0.73 to 0.47, reducing the hypotenuse to 0.59 and placing it inside the dashed circle of estimators as accurate as $\bar x$. The sample median is unbiased but lies outside the circle.](img/mdl-prob-stat-mse-triangle.svg)

<a id="fig_mdl-stat-mse-triangle" name="fig_mdl-stat-mse-triangle"></a>

With the decomposition in hand, we can rank estimators quantitatively. For our
30-observation problem, the formula predicts an MSE of $0.533$ for the sample
mean (all variance) and $0.123+0.225=0.348$ for the shrunk mean $0.65\,\bar x$.
What about the sample median? By symmetry of the Gaussian it is unbiased,
though we do not yet have a formula for its variance. Let us simulate 10,000
data sets of size 30 and compare all three estimators empirically.

<a id="statistics-sampling-distribution" name="statistics-sampling-distribution"></a>

```python
theta, sigma, n = 1.0, 4.0, 30
data = rng.normal(theta, sigma, (10000, n))   # 10,000 data sets of size 30
estimates = {'mean': data.mean(axis=1),
             '0.65 * mean': 0.65 * data.mean(axis=1),
             'median': np.median(data, axis=1)}
```

For each estimator in `estimates`, we now compute its empirical squared bias,
variance, and total MSE across the 10,000 simulated datasets and compare the
sum $\textrm{Bias}^2 + \textrm{Var}$ against our analytical predictions:

<a id="statistics-verify-decomposition" name="statistics-verify-decomposition"></a>

```python
predicted = {'mean': sigma**2 / n,            # bias^2 + variance, by formula
             '0.65 * mean': (0.35 * theta)**2 + 0.65**2 * sigma**2 / n,
             'median': None}                  # no formula yet
print(f'{"estimator":>12} {"bias^2":>7} {"var":>6} {"MSE":>6} {"predicted":>9}')
for name, est in estimates.items():
    bias2 = (est.mean() - theta) ** 2
    var = est.var()                           # a plain average: divides by the count
    mse = ((est - theta) ** 2).mean()
    pred = '-' if predicted[name] is None else f'{predicted[name]:.3f}'
    print(f'{name:>12} {bias2:7.3f} {var:6.3f} {mse:6.3f} {pred:>9}')
```

The simulation confirms the formulas: the sample mean has an MSE near $0.53$,
while the shrunk mean lands at $0.12+0.23=0.35$. The sample median trails at
about $0.80$; even though it is unbiased, its variance is roughly half again as
large as that of $\bar x$. Notice the takeaway: a biased estimator can clearly
outperform an unbiased one, and being unbiased is no guarantee of accuracy.

#### The Shrunk Mean and the Trade-off <a id="the-shrunk-mean-and-the-trade-off" name="the-shrunk-mean-and-the-trade-off"></a>

This comparison immediately raises a practical question: how much bias should
we accept in exchange for lower variance? For the shrunk mean $c\,\bar x$, we
can solve this trade-off in closed form. Substituting its bias and variance
into [Eq. 36.5.5](#eq_mdl-bias-variance) gives

$$
\textrm{MSE}(c) = (1-c)^2\theta^2 + c^2\frac{\sigma^2}{n} .
$$

As we shrink $c$ toward zero, the squared bias grows while the variance falls.
Differentiating with respect to $c$ and setting
$-2(1-c)\theta^2+2c\,\sigma^2/n=0$ yields the optimal shrinkage factor and its
minimum error,

$$
c^\star = \frac{\theta^2}{\theta^2+\sigma^2/n},
\qquad
\textrm{MSE}(c^\star) = \frac{\theta^2\,\sigma^2/n}{\theta^2+\sigma^2/n} < \frac{\sigma^2}{n} .
$$

Notice that the optimal shrinkage always beats the unshrunk sample mean, and it
helps most when the noise $\sigma^2/n$ is large relative to the signal
$\theta^2$. For our running numbers ($\theta=1$, $\sigma=4$, $n=30$), the
formula gives $c^\star=1/1.533\approx0.65$, the factor we chose earlier, and
cuts the MSE from $0.533$ down to $0.348$.
[Figure: Squared bias and variance of the shrunk mean $c\,\bar x$ as functions…](#fig_mdl-bias-variance-u-curve) plots both error components and their
sum against $c$. Here the classic U-shaped curve is exact, since it is simply
the sum of a decreasing parabola and an increasing one.

![Squared bias and variance of the shrunk mean $c\,\bar x$ as functions of $c$, for $\theta=1$, $\sigma=4$, and $n=30$. Their sum, the MSE, reaches its minimum at $c^\star\approx0.65$, dropping to 0.35 compared with 0.53 for the unshrunk sample mean at $c=1$.](img/mdl-prob-bias-variance-u-curve.svg)

<a id="fig_mdl-bias-variance-u-curve" name="fig_mdl-bias-variance-u-curve"></a>

Of course, there is a catch: $c^\star$ depends on the unknown parameter
$\theta$, so we cannot compute it directly from data. Worse, picking a fixed
shrinkage factor without knowing $\theta$ can backfire badly. If the true mean
were $\theta=10$, using the same $c=0.65$ would incur a bias of $-3.5$ and an
MSE of $12.25+0.23\approx12.5$, more than twenty times worse than the $0.533$
of $\bar x$. Shrinking toward $0$ helps only when the truth actually lies near
$0$. Exercise [Shrinking the sample mean](#ex_mdl-statistics-shrinking-mean) explores what happens
when we plug an estimate of $\theta$ into $c^\star$, and exercise
[Stein's paradox](#ex_mdl-statistics-stein) reveals a famous surprise: in three or more
dimensions, a similar data-driven shrinkage beats the sample mean for *every*
value of $\theta$.

This same bias–variance trade-off governs supervised prediction. At any fixed
input $x$, the prediction $\hat f(x)$ of a model trained on a random data set
is an estimator of the true regression function $f^*(x)$. Its expected squared
error on a fresh label equals the MSE of that estimator plus the irreducible
variance of the label noise ([Section 2.6](07_chapter_linear-regression.md#sec_generalization_basics)). Across many model families, adding
flexibility reduces bias while increasing variance, and regularization acts
much like the shrinkage factor $c$ (Geman et al., 1992). Keep
in mind, though, that test error in modern overparameterized models does not
always trace a simple U-shape: beyond the interpolation threshold where a
model fits its training data exactly, test error can descend a second time
([A Double-Descent Sweep](#subsec_mdl-double-descent-example)).

#### Consistency and Efficiency <a id="consistency-and-efficiency" name="consistency-and-efficiency"></a>

Bias and variance evaluate an estimator at a fixed sample size $n$. A separate
question is what happens as we gather more and more data: does the estimate
eventually lock onto the truth? We say that an estimator $\hat\theta_n$ is
*consistent* if it *converges in probability* to $\theta$, meaning

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)\to 0
\quad\textrm{as } n\to\infty,\ \textrm{for every } \varepsilon>0 ,
$$

written $\hat\theta_n\xrightarrow{P}\theta$. Intuitively, for any tolerance
$\varepsilon>0$, the probability of missing $\theta$ by more than $\varepsilon$
shrinks to zero as the sample grows.

The bias–variance decomposition gives us a quick way to check consistency.
Applying Markov's inequality ([Section 36.1](#sec_mdl-random_variables)) to the nonnegative random
variable $(\hat\theta_n-\theta)^2$ with threshold $\varepsilon^2$ bounds the
probability of a large error directly by the MSE:

$$
P\bigl(|\hat\theta_n-\theta|>\varepsilon\bigr)
\le \frac{\textrm{MSE}(\hat\theta_n)}{\varepsilon^2}
= \frac{\textrm{Bias}(\hat\theta_n)^2+\textrm{Var}(\hat\theta_n)}{\varepsilon^2} .
$$

Consequently, if both the bias and the variance vanish as $n\to\infty$, the
estimator is guaranteed to be consistent. Neither condition is enough on its
own. Keeping only the first observation, $\hat\theta_n=x_1$, is unbiased for
every $n$, yet its variance stays stuck at $\sigma^2$ so it never converges.
Conversely, $\bar x+1$ has variance $\sigma^2/n\to0$, yet it converges to the
wrong value. The plug-in variance $s_0^2$ illustrates the happy middle ground:
even though it is biased at every finite $n$, its bias $-\sigma^2/n$ and
variance (assuming a finite fourth moment) both vanish as $n$ grows, so it is
consistent.

Applying this bound to the sample mean yields the foundational result that
makes averaging work.

**Proposition (weak law of large numbers).** *If $x_1,\ldots,x_n$ are i.i.d.
with mean $\mu$ and finite variance $\sigma^2$, then the sample mean
$\bar x_n=\frac1n\sum_{i=1}^n x_i$ satisfies*

$$
P\bigl(|\bar x_n - \mu| > \varepsilon\bigr) \le \frac{\sigma^2}{n\,\varepsilon^2}
\quad\textrm{for every } \varepsilon > 0,
\qquad\textrm{so}\qquad
\bar x_n \xrightarrow{P} \mu .
$$

<p align="right">(36.5.6)</p>

<a id="eq_mdl-lln" name="eq_mdl-lln"></a>

**Proof.** By linearity of expectation, $\mathbb{E}[\bar x_n]=\mu$, so the bias
is zero. Because the variables are independent, the variance of their sum is
the sum of their variances, giving $\textrm{Var}(\bar x_n)=n\sigma^2/n^2=\sigma^2/n$.
Substituting $\textrm{MSE}=\sigma^2/n$ into the Markov bound above produces the
inequality, whose right-hand side tends to zero as $n\to\infty$. $\blacksquare$

In fact, the law holds under the weaker assumption of a finite mean
$\mathbb{E}|x_1|<\infty$, though the proof is longer (Wasserman, 2013).
This simple theorem underpins much of machine learning: it explains why a Monte
Carlo estimate of an integral converges, why accuracy on a large test set
reflects true accuracy, and why average training loss tracks expected loss.
That said, the bound itself is quite loose. For our 91.2%-accurate classifier
on 1,000 questions, it only guarantees that the test accuracy misses $\theta$
by more than 3 percentage points with probability at most
$0.0803/(1000\cdot0.03^2)\approx0.09$, whereas the Gaussian approximation puts
that probability near $0.001$. Its real strength is generality: it assumes
nothing beyond finite variance. In [Section 36.9](#sec_mdl-concentration-generalization),
we will derive far tighter bounds when stronger tail assumptions hold.

Consistency is only a baseline; it does not distinguish between two consistent
estimators. Among unbiased estimators, the one with smaller variance is more
*efficient*, meaning it achieves the same precision with fewer samples. For
Gaussian data, both the sample mean and the sample median are unbiased for
$\mu$, but for large $n$ the median's variance is roughly
$\frac{\pi}{2}\,\sigma^2/n$ (exercise [Standard error of the median](#ex_mdl-statistics-median-se)).
The median therefore requires about $\pi/2\approx1.57$ times as much data to
match the mean's standard error, giving it an efficiency of
$2/\pi\approx64\%$. Our $n=30$ simulation already hinted at this ratio: $0.80$
against $0.53$. By contrast, the sample proportion achieves the smallest
possible variance of any unbiased estimator of a Bernoulli parameter, a
fundamental lower limit known as the Cramér–Rao bound
([The Cramér--Rao Bound](#subsec_mdl-cramer-rao)).

#### Monte Carlo Estimation <a id="subsec_mdl-monte-carlo" name="subsec_mdl-monte-carlo"></a>

Up to now, our samples came from external data: test questions, noisy
measurements, or training runs. Yet the law of large numbers does not care
where the samples come from, which turns the sample mean into a powerful
computational tool. Most expectations we encounter in deep learning (an expected
loss, a normalizing constant, or the gradient of either) are integrals with no
closed form, often spanning thousands of dimensions where numerical grids are
hopelessly expensive. Even when we cannot build a grid, we can usually draw
samples. The idea goes back to the earliest electronic computers
(Metropolis & Ulam, 1949): to approximate $\mathbb{E}[g(X)]$ for a random
variable $X$ with density $p$, draw independent samples $x_1,\dots,x_n$ from
$p$ and average the function values,

$$
\mathbb{E}[g(X)] \approx \frac{1}{n}\sum_{i=1}^n g(x_i).
$$

<p align="right">(36.5.7)</p>

<a id="eq_mdl-monte-carlo" name="eq_mdl-monte-carlo"></a>

You can think of a **Monte Carlo** estimate as a Riemann sum whose evaluation
points are chosen at random with equal weight $1/n$, automatically placing more
points where the density $p$ is high. By the law of large numbers
[Eq. 36.5.6](#eq_mdl-lln), this average is unbiased and converges to
$\mathbb{E}[g(X)]$ as $n\to\infty$. Its convergence rate is governed by its
variance: if $X_1,\dots,X_n$ are i.i.d. with density $p$ and
$\sigma^2=\textrm{Var}(g(X))$ is finite, then

$$
\textrm{Var}\Bigl(\frac1n\sum_{i=1}^ng(X_i)\Bigr)=\frac{\sigma^2}{n}.
$$

<p align="right">(36.5.8)</p>

<a id="eq_mdl-mc-variance" name="eq_mdl-mc-variance"></a>

There is nothing mathematically new here: this is just the $\sigma^2/n$
variance of a sample mean from the law of large numbers, with $g(X_i)$ playing
the role of $x_i$ ([Section 36.2](#sec_mdl-joint-distributions)). What is remarkable is the consequence.
The root-mean-square error shrinks as $\sigma/\sqrt n$. On the face of it, that
is slow: gaining one extra decimal digit of accuracy requires 100 times as many
samples. Yet the dimension of $x$ never appears in the exponent, and that
dimension-independence is the entire reason sampling works in high dimensions.
The one essential requirement is finite variance; as we saw in
[Section 36.1](#sec_mdl-random_variables), heavy tails can derail an average (see
exercise [Averages of heavy tails](#ex_mdl-random-variables-heavy-tail-averages)).

Compare this with a deterministic grid. Reaching grid spacing $\epsilon$ in $d$
dimensions requires $N=\epsilon^{-d}$ evaluation points. The left-endpoint rule
of [Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus) has error proportional to
$\epsilon=N^{-1/d}$, and a second-order rule such as the *midpoint rule*
(evaluating each cell at its center) improves this to $\epsilon^2=N^{-2/d}$.
Monte Carlo, meanwhile, keeps its $N^{-1/2}$ rate in every dimension. In one
dimension, the midpoint grid wins easily; at $d=4$, the exponents tie; by
$d=10$, the grid slows to $N^{-1/5}$ while Monte Carlo still converges at
$N^{-1/2}$. Although the numerator $\sigma$ can still grow with $d$, the
exponent never degrades (exercise
[Grids against Monte Carlo](#ex_mdl-integral-calculus-grids-monte-carlo)).

Let us see this $1/\sqrt n$ rate in action on a concrete integral:
$\int_0^1e^{-x^2}dx=\mathbb{E}[e^{-U^2}]$ for $U$ uniform on $[0,1]$. Its exact
value is $\tfrac{\sqrt\pi}2\operatorname{erf}(1)=0.746824$. Below, we track the
running average across powers of ten, comparing the actual error against the
predicted scale $\sigma/\sqrt n$, where $\sigma=\mathrm{sd}(e^{-U^2})\approx0.2$
is estimated from the samples.

<a id="integral-monte-carlo" name="integral-monte-carlo"></a>

```python
exact = math.sqrt(math.pi) / 2 * math.erf(1)
g = np.exp(-rng.uniform(size=10**5)**2)             # g(U), U uniform on [0, 1]
running = np.cumsum(g) / np.arange(1, 10**5 + 1)    # average of the first n
sigma = g.std()
for n in [10, 100, 1000, 10000, 100000]:
    print(f'n={n:<6}  estimate={running[n - 1]:.5f}  '
          f'error={abs(running[n - 1] - exact):.1e}  sigma/sqrt(n)={sigma / n**0.5:.1e}')
print(f'exact (sqrt(pi)/2) erf(1) = {exact:.6f}')
```

The observed errors track the predicted $\sigma/\sqrt n$ scale closely, though
each row is still just one random realization: a single error rarely exceeds
$\sigma/\sqrt n$ by more than a factor of two or three, and occasionally drops
well below it. To see how the error behaves continuously across sample sizes,
let us plot one running average at 200 log-spaced values of $n$ alongside the
root-mean-square error over 200 independent runs, which is the exact quantity
predicted by [Eq. 36.5.8](#eq_mdl-mc-variance).

<a id="mdl-integral-calculus-monte-carlo-estimation-1" name="mdl-integral-calculus-monte-carlo-estimation-1"></a>

```python
n = np.unique(np.logspace(1, 5, 200).astype(int))
sq = np.zeros(len(n))
for _ in range(200):                                # 200 independent runs
    g_run = np.exp(-rng.uniform(size=10**5)**2)
    sq += (np.cumsum(g_run)[n - 1] / n - exact)**2
rms = np.sqrt(sq / 200)                             # root-mean-square error
ratio = rms * np.sqrt(n) / sigma
print(f'RMS error / (sigma/sqrt(n)) over all n: {ratio.min():.2f} to {ratio.max():.2f}')
d2l.plot(n, [np.abs(running[n - 1] - exact), rms, sigma / np.sqrt(n)],
         'samples n', 'error', xscale='log', yscale='log',
         legend=['one run', 'RMS over 200 runs', 'sigma / sqrt(n)'])
```

Notice the difference between the two curves. A single running average wanders
above and below the theoretical line because its values at nearby $n$ share
almost all the same samples, and it plunges sharply whenever the error crosses
zero. By contrast, the root-mean-square error averaged over 200 independent runs
stays within about 20% of $\sigma/\sqrt n$ at every $n$, falling steadily with
slope $-\tfrac12$ across all four orders of magnitude.

### Hypothesis Testing <a id="hypothesis-testing" name="hypothesis-testing"></a>

An error bar tells us how uncertain a single estimate is, but most decisions
in machine learning compare two of them: did a new architecture, optimizer, or
regularization trick actually beat the baseline? In this subsection, we first
build a comparison test from scratch by simulation, then derive its closed-form
counterpart, and finally ask how much data an experiment needs to reliably
detect a real gain.

#### Comparison of Two Models <a id="comparison-of-two-models" name="comparison-of-two-models"></a>

Training a neural network is inherently random: weight initialization, data
shuffling, and dropout masks all vary with the random seed, so running the exact
same training script twice produces slightly different test accuracies. Suppose
we train model A and model B across 20 seeds each and record their test
accuracies. Imagine that seed-to-seed noise shifts a single run by roughly one
percentage point, while model B is truly better by 0.8 percentage points.
Given only those 40 numbers, can we tell that B is better? The natural summary
is the difference between the two mean accuracies, which will serve as our
*test statistic*.

Every hypothesis test begins by formulating the skeptical claim it tries to
overturn. Here, the *null hypothesis* $H_0$ asserts that both lists of
accuracies come from the same distribution, so the two models perform equally
well on average. The *alternative hypothesis* $H_A$ asserts that their
distributions differ. We then ask: if $H_0$ were true, how surprising would it
be to see a gap at least as large as ours? If the gap would be very unlikely
under chance alone, we *reject* $H_0$; otherwise, we *fail to reject* it. That
asymmetric phrasing is deliberate: failing to reject $H_0$ does not prove the
models are equal, just as a verdict of "not guilty" in court does not prove
innocence.

#### The Permutation Test <a id="subsec_mdl-permutation-test" name="subsec_mdl-permutation-test"></a>

To judge whether an observed gap is surprising under $H_0$, we need to know its
distribution when $H_0$ holds, called the *null distribution*. Remarkably, we
can construct this distribution directly from the data without assuming
Gaussianity or any other parametric form, using a *permutation test*
(Fisher, 1935). The logic is simple: if both lists truly came from the
same distribution, then the labels "A" and "B" carry no information at all. Any
reassignment of the 40 numbers into two groups of 20 would have been just as
likely as the split we observed. By shuffling the labels, recomputing the mean
gap, and repeating this $R$ times, we map out the range of gaps that pure chance
produces. The helper below vectorizes all $R$ shuffles at once and counts how
often a shuffled gap is at least as large in magnitude as the observed one.

<a id="mdl-statistics-the-permutation-test-1" name="mdl-statistics-the-permutation-test-1"></a>

```python
def perm_p(acc_a, acc_b, rng, R=2000):
    """Two-sided permutation p-value and the R shuffled gaps."""
    k = len(acc_a)
    observed = acc_b.mean() - acc_a.mean()
    pooled = np.tile(np.concatenate([acc_a, acc_b]), (R, 1))
    shuffled = rng.permuted(pooled, axis=1)    # R relabelings
    gaps = shuffled[:, k:].mean(1) - shuffled[:, :k].mean(1)
    p = (1 + (np.abs(gaps) >= abs(observed)).sum()) / (R + 1)
    return p, gaps
```

Including the observed labeling as one of the $R+1$ shuffles yields the
*$p$-value*,

$$
p = \frac{1+\#\{r:\ |\textrm{gap}_r|\ge|\textrm{gap}_{\textrm{obs}}|\}}{R+1} ,
$$

which estimates the probability, under $H_0$, of observing a gap at least as
extreme as the one we actually saw. A tiny $p$-value means that such a large
gap would rarely occur if the labels were meaningless. Notice that this
$p$-value is *two-sided*: large gaps in either direction count against $H_0$.
(If we asked only whether B beats A, a one-sided test would count only shuffled
gaps at least as large as the observed positive gap.)

Before looking at the data, we commit to a *significance level* $\alpha$,
conventionally $\alpha=0.05$, and agree to reject $H_0$ whenever $p\le\alpha$.
Let us run one simulated experiment with the numbers above to see the test in
action.

<a id="statistics-permutation-test" name="statistics-permutation-test"></a>

```python
k = 20                                       # training seeds per model
acc_a = rng.normal(0.850, 0.010, k)          # per-seed accuracy, model A
acc_b = rng.normal(0.858, 0.010, k)          # model B: a true gap of 0.008
p, gaps = perm_p(acc_a, acc_b, rng, R=10000)
observed = acc_b.mean() - acc_a.mean()
print(f'observed gap {observed:.4f}, permutation p-value {p:.3f}')
```

Because each experiment draws fresh seeds, the observed gap fluctuates around
the true $0.008$ from run to run. In most runs, $p$ drops below $0.05$ and the
test rejects $H_0$, yet in a noticeable minority of runs it fails to reject, as
may happen here. With a full percentage point of seed noise, 20 seeds per model
are not always enough to catch a 0.8-point gain. Shortly, we will measure
precisely how often this happens and see that it reflects the experiment's
sample size rather than a defect in the test.

Plotting a histogram of the shuffled gaps alongside the observed gap (and its
negative mirror image) lets us see the null distribution visually.

<a id="mdl-statistics-the-permutation-test-2" name="mdl-statistics-the-permutation-test-2"></a>

```python
counts, edges = np.histogram(gaps, bins=50)
centers = (edges[:-1] + edges[1:]) / 2
top = counts.max()
d2l.plot([centers, [observed] * 2, [-observed] * 2],
         [counts, [0, top], [0, top]], 'gap under label shuffling', 'count',
         legend=['shuffled gaps', '±observed gap'],
         fmts=('-', 'm--', 'm--'))
```

Even though the permutation test assumed nothing about the shape of the data,
the shuffled gaps settle into a neat bell curve centered at zero, with the
observed gap typically landing out in one tail. Best of all, this exact same
recipe works for *any* two-group summary statistic: a difference of medians,
error rates, or validation losses. (When comparing means in closed form, its
classical counterpart is Welch's $t$-test.) Every hypothesis test follows the
same discipline: state $H_0$ and $H_A$, fix $\alpha$ and choose a sample size
large enough to detect a meaningful effect, and only then collect the data,
compute the $p$-value, and reject $H_0$ if $p\le\alpha$.

#### The $z$-Test <a id="the-z-test" name="the-z-test"></a>

While shuffling builds the null distribution empirically, assuming Gaussian
data with a known variance gives us closed-form formulas for both the $p$-value
and the detection rate. Suppose $x_1,\ldots,x_n$ are i.i.d.
$\mathcal N(\mu,\sigma^2)$ with $\sigma$ known, and we wish to test
$H_0\!:\mu=0$. We standardize the sample mean by its standard error to form the
test statistic

$$
T = \frac{\sqrt n\,\bar x}{\sigma} .
$$

Under $H_0$, $\bar x\sim\mathcal N(0,\sigma^2/n)$, so $T$ follows a standard
normal distribution. Write $\Phi$ for the standard normal c.d.f. and $z_q$ for
its $q$-quantile, defined by $\Phi(z_q)=q$ (for instance,
$z_{0.975}\approx1.96$). The two-sided $p$-value is $2(1-\Phi(|T|))$, so the
condition $p\le\alpha$ is equivalent to $|T|\ge z_{1-\alpha/2}$. At
$\alpha=0.05$, we reject $H_0$ whenever the sample mean lands more than $1.96$
standard errors away from $0$. [Figure: Rejection region of the two-sided $z$-test at $\alpha=0.05$](#fig_mdl-statistical_significance)
highlights these two rejection tails.

![Rejection region of the two-sided $z$-test at $\alpha=0.05$. Under $H_0$, the standardized statistic follows a standard normal distribution: the central region holds probability $1-\alpha=0.95$, while the two tails beyond $\pm1.96$ together hold $\alpha$. Observing a statistic in either tail would be rare under $H_0$, so we reject $H_0$.](img/mdl-prob-significance.svg)

<a id="fig_mdl-statistical_significance" name="fig_mdl-statistical_significance"></a>

Our two-model comparison has a direct two-sample version of this test. With $k$
independent seeds per model and per-seed standard deviation $\sigma$, the mean
gap $\bar x_B-\bar x_A$ has variance $2\sigma^2/k$, so
$T=(\bar x_B-\bar x_A)/(\sigma\sqrt{2/k})$ is standard normal under $H_0$.
Plugging in $\sigma=0.01$ and $k=20$ yields a standard error of $0.0032$ for the
gap. A true improvement of $0.008$ therefore sits $2.5$ standard errors above
zero, past the $1.96$ threshold, though not by a comfortable margin.

#### Two Kinds of Error and Power <a id="subsec_mdl-power" name="subsec_mdl-power"></a>

Any hypothesis test can misfire in two ways, and good experimental design keeps
both under control. A *type I error* (or false positive) occurs when we reject
a true $H_0$, claiming an improvement that does not exist. A *type II error*
(or false negative) occurs when we fail to reject a false $H_0$, missing a
genuine improvement. Their probabilities are

$$
\alpha = P(\textrm{reject } H_0 \mid H_0 \textrm{ true}),
\qquad
\beta = P(\textrm{fail to reject } H_0 \mid H_0 \textrm{ false}),
$$

where $\beta$ is evaluated at a specific alternative, such as a true gap of 0.8
percentage points. The complement $1-\beta$ is called the *power* of the test:
the probability that the experiment actually detects that real effect.
[Figure: The $2\times 2$ decision matrix of a hypothesis test, showing correct…](#fig_mdl-type-i-ii-matrix) summarizes the four possible outcomes.

![The $2\times 2$ decision matrix of a hypothesis test, showing correct decisions on the diagonal, type I error (rate $\alpha$) and type II error (rate $\beta$) off the diagonal, and statistical power ($1-\beta$) in the correct-rejection cell.](img/mdl-prob-type-i-ii-matrix.svg)

<a id="fig_mdl-type-i-ii-matrix" name="fig_mdl-type-i-ii-matrix"></a>

Why does the simple rule "reject when $p\le\alpha$" guarantee a type I error
rate of exactly $\alpha$? Because under $H_0$, the $p$-value is uniformly
distributed on $[0,1]$. This fact is worth proving: not only does it explain
what a significance level means, it is also the key to understanding multiple
testing later on.

**Proposition ($p$-values are uniform under the null).** *Let the test
statistic $T$ have a continuous c.d.f. $F$ under $H_0$, and let $p=1-F(T)$
(one-sided) or $p=2\min\{F(T),1-F(T)\}$ (two-sided). Then
$P_{H_0}(p\le\alpha)=\alpha$ for every $\alpha\in[0,1]$.*

**Proof.** We first show that $U=F(T)$ is uniform on $[0,1]$. For any
$u\in(0,1)$, let $t_u$ be the largest value of $t$ satisfying $F(t)=u$; such a
value exists because $F$ is continuous and runs from $0$ to $1$. Since $F$ is
nondecreasing, $F(T)\le u$ holds if and only if $T\le t_u$, which gives
$P(U\le u)=F(t_u)=u$. For the one-sided $p$-value, it follows immediately that
$P(1-U\le\alpha)=P(U\ge1-\alpha)=\alpha$. For the two-sided $p$-value, the
event $2\min\{U,1-U\}\le\alpha$ means either $U\le\alpha/2$ or
$U\ge1-\alpha/2$; these two disjoint events each have probability $\alpha/2$,
so their union has probability $\alpha$. $\blacksquare$

For the permutation $p$-value, an even simpler counting argument gives the same
guarantee. Under $H_0$, the observed labeling and the $R$ random shuffles are
completely exchangeable, so the observed gap is equally likely to fall at any
of the $R+1$ ranks. Consequently, $p\le\alpha$ happens only when the observed
gap ranks among the $\lfloor\alpha(R+1)\rfloor$ largest in magnitude, yielding
$P_{H_0}(p\le\alpha)\le\alpha$ (ties can only increase $p$). That is why the
$+1$ in the numerator and denominator matters: it ensures that a level-$\alpha$
test rejects a true null at most a fraction $\alpha$ of the time.

What happens to the distribution of $p$-values when $H_0$ is false? To see the
contrast, let us simulate 2,000 two-sample $z$-tests with 20 seeds per model,
first with no true gap and then with our true gap of $0.008$, and histogram the
resulting $p$-values into ten equal bins.

<a id="mdl-statistics-two-kinds-of-error-and-power-1" name="mdl-statistics-two-kinds-of-error-and-power-1"></a>

```python
se = 0.010 * np.sqrt(2 / k)                  # se of the gap, k seeds per model
for gap in (0.0, 0.008):
    acc_a = rng.normal(0.850, 0.010, (2000, k))
    acc_b = rng.normal(0.850 + gap, 0.010, (2000, k))
    T = (acc_b.mean(axis=1) - acc_a.mean(axis=1)) / se
    p = 2 * norm.sf(np.abs(T))                # two-sided z-test p-values
    hist = np.histogram(p, bins=10, range=(0, 1))[0] / 2000
    print(f'gap {gap:.3f}:', ' '.join(f'{h:.2f}' for h in hist),
          f'  p <= 0.05: {np.mean(p <= 0.05):.2f}')
```

When $H_0$ holds (gap $0.000$), the histogram is flat: roughly one-tenth of
the $p$-values fall in each bin, and about 5% land at or below $0.05$. When
there is a real gap of $0.008$, the $p$-values pile up sharply near zero:
about 80% fall below $0.1$, and 70% to 74% fall at or below $0.05$. That
rejection fraction is the power of the test, which our closed-form formula
below predicts to be $0.72$.

Before deriving that formula, it is worth guarding against two classic
misreadings of a $p$-value (Wasserstein & Lazar, 2016). First, a $p$-value
is the probability of seeing data at least this extreme *assuming $H_0$ is
true*; it is *not* the probability that $H_0$ is true (which would require a
prior and Bayes' rule). Second, a large $p$-value does not prove that $H_0$
holds; it only tells us that the experiment failed to detect an effect,
perhaps because it lacked the power to do so.

Let us compute that power explicitly for the one-sample $z$-test. When the true
mean is $\mu\ne0$, the statistic $T$ is normal with mean $\sqrt n\,\mu/\sigma$
and variance 1. Defining the *standardized effect* $\delta=|\mu|/\sigma$ (the
effect size measured in units of the noise), the test rejects whenever
$|T|\ge z_{1-\alpha/2}$, which happens with probability

$$
1-\beta \approx \Phi\bigl(\delta\sqrt n - z_{1-\alpha/2}\bigr) ,
$$

after dropping the negligible opposite tail $\Phi(-\delta\sqrt n-z_{1-\alpha/2})$.
Thus power rises with the effect size $\delta$ and with $\sqrt n$. For a large
effect $\delta=1$, even $n=8$ observations give power
$\Phi(2.83-1.96)\approx0.81$.

In our two-sample model comparison, the statistic has mean $\delta\sqrt{k/2}$
with $\delta=0.008/0.010=0.8$, so the $z$-test power with $k$ seeds per model
is $\Phi(0.8\sqrt{k/2}-1.96)$: about $0.72$ with 20 seeds, and only $0.24$ with
5 seeds. Because that formula assumes we know $\sigma$ in advance, let us check
how the permutation test, which estimates nothing ahead of time, performs
across 400 fresh simulated experiments for each seed budget.

<a id="mdl-statistics-two-kinds-of-error-and-power-2" name="mdl-statistics-two-kinds-of-error-and-power-2"></a>

```python
def power(k, gap, rng, num_experiments=400):
    """Fraction of fresh experiments in which the permutation test rejects."""
    rejections = 0
    for _ in range(num_experiments):
        acc_a = rng.normal(0.850, 0.010, k)
        acc_b = rng.normal(0.850 + gap, 0.010, k)
        rejections += perm_p(acc_a, acc_b, rng)[0] <= 0.05
    return rejections / num_experiments

for k in (20, 5):
    print(f'{k:2d} seeds: rejects in {power(k, 0.008, rng):.2f} of runs, '
          f'formula {norm.cdf(0.8 * np.sqrt(k / 2) - 1.96):.2f}')
```

Across 400 runs, the permutation test rejects in about 70% of experiments with
20 seeds and only about 20% with 5 seeds (each rate fluctuates by roughly two
percentage points from run to run). Both numbers sit slightly below the
$z$-test formula because the permutation test effectively estimates the noise
from the data, which costs a small amount of power. Even with 20 seeds, then,
our experiment misses a genuine 0.8-point gain roughly three times in ten; with
only 5 seeds, it misses four times in five. Failing to reject with a power of
$0.2$ tells us almost nothing. In practice, experimenters typically aim for a
power of at least $0.8$.

#### Sample Size <a id="sample-size" name="sample-size"></a>

Rather than discovering after the fact that an experiment was underpowered, we
can plan the sample size up front. Setting the power formula equal to
$1-\beta$ gives $\delta\sqrt n-z_{1-\alpha/2}=z_{1-\beta}$, and solving for
$n$ yields the sample size needed to detect a standardized effect $\delta$ at
significance level $\alpha$ with power $1-\beta$:

$$
n = \frac{\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}} .
$$

<p align="right">(36.5.9)</p>

<a id="eq_mdl-power-sample-size" name="eq_mdl-power-sample-size"></a>

Notice the steep $1/\delta^2$ scaling: cutting the target effect size in half
requires four times as much data. For the standard benchmark of $\alpha=0.05$
and power $0.8$, we have $z_{0.975}\approx1.960$ and $z_{0.8}\approx0.842$,
which simplifies to the handy rule of thumb $n\approx7.85/\delta^2$.
[Figure: Power of the two-sided $z$-test at $\alpha=0.05$ versus sample size…](#fig_mdl-power) plots the resulting power curves across effect sizes.

![Power of the two-sided $z$-test at $\alpha=0.05$ versus sample size $n$, with one curve per standardized effect $\delta$. Each curve starts near $\alpha$ (dotted line), where the test rejects only by chance, and climbs toward $1$. The dashed line marks the $0.8$ power target, reached at $n\propto 1/\delta^2$: about 8 observations for $\delta=1$, rising to about 78,500 for $\delta=0.01$.](img/mdl-prob-power.svg)

<a id="fig_mdl-power" name="fig_mdl-power"></a>

When comparing two independent groups of $k$ observations each with common
standard deviation $\sigma$, the variance of the difference doubles to
$\textrm{Var}(\bar x_B-\bar x_A)=2\sigma^2/k$. Accordingly, the required
sample size per group doubles as well:

$$
k = \frac{2\bigl(z_{1-\alpha/2} + z_{1-\beta}\bigr)^{2}}{\delta^{2}},
\qquad \delta = \frac{|\mu_B-\mu_A|}{\sigma} .
$$

<p align="right">(36.5.10)</p>

<a id="eq_mdl-two-sample-size" name="eq_mdl-two-sample-size"></a>

For our model comparison with $\delta=0.8$, reaching 80% power requires
$k=2\cdot7.85/0.64\approx25$ seeds per model, which explains why 20 seeds fell
just shy of the mark.

#### Paired Comparisons <a id="subsec_mdl-paired-comparisons" name="subsec_mdl-paired-comparisons"></a>

Let us now return to our opening puzzle: two classifiers that scored 912 and
921 out of 1,000. Earlier we noted that treating their scores as independent
left the gap buried in noise. Crucially, though, both models answered the
*same* 1,000 questions. Some questions are easy for both models and others are
hard for both, and an unpaired analysis lumps all of that shared question
difficulty into the noise.

A *paired* comparison strips out that shared variation by working directly with
the per-question differences $d_i\in\{-1,0,1\}$, defined as model B's
correctness minus model A's on question $i$. Whenever both models agree,
$d_i=0$. Suppose they disagree on 41 questions: model B alone is right on 25,
and model A alone is right on 16, giving the net lead of $+9$ (0.9 percentage
points). Under the null hypothesis that the two models are interchangeable,
each disagreement is like a fair coin flip, equally likely to favor A or B. The
appropriate null simulation therefore flips the sign of each nonzero $d_i$ at
random, a procedure known as the *sign-flip permutation test*. Let us run it
on these 41 disagreements.

<a id="mdl-statistics-paired-comparisons" name="mdl-statistics-paired-comparisons"></a>

```python
d = np.r_[np.ones(25), -np.ones(16), np.zeros(959)]   # B only, A only, agree
nonzero = d[d != 0]                                    # agreements never change
signs = rng.choice([-1, 1], size=(100000, len(nonzero)))
flipped = (signs * nonzero).sum(axis=1) / len(d)       # gaps under H_0
p = (1 + (np.abs(flipped) >= abs(d.mean())).sum()) / (len(flipped) + 1)
print(f'gap {d.mean():.3f}, sign-flip p-value {p:.2f}')
```

The sign-flip test returns $p\approx0.21$ (replacing random sign flips with the
exact binomial probability gives McNemar's test). Compare this with an unpaired
analysis of the exact same counts, which yields a gap of only $0.7$ standard
errors and $p\approx0.47$. Pairing cuts the standard error of the gap in half,
from $0.012$ down to $\sqrt{41}/1000\approx0.006$, because the 959 questions on
which the models agree no longer inject noise. Even so, a 25-to-16 split among
41 disagreements is still too small to be convincing: a nine-question margin on
a 1,000-question test does not establish that model B is better.

Pairing matters most when you design an evaluation from scratch.
Suppose two models have true accuracies of 90% and 91% and disagree on 4% of
questions (B alone right on 2.5%, A alone on 1.5%). Then $d_i$ has mean $0.01$
and variance $\mathbb{E}[d_i^2]-0.01^2=0.04-0.0001=0.0399$, giving a
standardized effect of $\delta=0.01/\sqrt{0.0399}\approx0.050$. By
[Eq. 36.5.9](#eq_mdl-power-sample-size), a paired test reaches 80% power with about
$7.85\cdot0.0399/0.01^2\approx3{,}100$ questions. By contrast, evaluating the
two models on separate, independent test sets leaves an unpaired variance of
$0.9\cdot0.1+0.91\cdot0.09=0.1719$ per pair of questions, requiring roughly
$7.85\cdot0.1719/0.01^2\approx13{,}500$ questions *per model*.

In this example, pairing shrinks each test set by more than a factor of four
and reduces total labeling effort by nearly a factor of nine, and the savings
grow even larger when the two models agree more frequently. The practical rule
is clear: always evaluate competing models on the same test set and analyze
the per-question differences. The same principle applies to random seeds: when
two models share the same training seeds, flip the signs of the per-seed
differences (exercise [Paired comparisons](#ex_mdl-statistics-paired-comparisons)).

#### Multiple Testing <a id="multiple-testing" name="multiple-testing"></a>

Every significance guarantee so far, $P(\textrm{reject}\mid H_0)=\alpha$,
assumes we run a *single* test chosen in advance. In machine learning, however,
hyperparameter sweeps routinely run dozens of comparisons at once. Suppose you
compare 20 new configurations against a baseline when none of them is actually
better, testing each at $\alpha=0.05$. If the tests are independent, the
probability that at least one configuration falsely looks significant is
$1-0.95^{20}\approx0.64$. Cherry-picking only the winners, or repeatedly
tweaking an analysis until $p\le\alpha$ (*$p$-hacking*), reliably turns pure
noise into publishable-looking gains.

The simplest safeguard is the *Bonferroni correction* (Bonferroni, 1936):
when running $m$ tests, lower each individual threshold to $\alpha/m$. Writing
$A_j$ for the event that test $j$ falsely rejects a true null, the union bound
gives

$$
P\Bigl(\bigcup_{j=1}^m A_j\Bigr) \le \sum_{j=1}^m P(A_j) = m\cdot\frac{\alpha}{m} = \alpha .
$$

Notice how remarkably general this bound is: it caps the probability of making
*any* false discovery at $\alpha$ without assuming anything about how the $m$
tests are correlated. For 20 independent tests run at $0.05/20$, the chance of
at least one false positive drops from $0.64$ to
$1-(1-0.0025)^{20}\approx0.049$.

Unfortunately, when $m$ reaches the hundreds or thousands, dividing by $m$
makes the Bonferroni threshold so strict that genuine discoveries get buried.
In large-scale screening, statisticians instead control the *false discovery
rate*, the expected fraction of false positives among the hypotheses we reject.
The Benjamini–Hochberg procedure (Benjamini & Hochberg, 1995) keeps this
rate at or below $\alpha$ whenever the $p$-values are independent or positively
dependent; exercise [Multiple comparisons](#ex_mdl-statistics-multiple-comparisons) introduces
the rule and tests it in simulation.

### Confidence Intervals <a id="subsec_mdl-confidence-intervals" name="subsec_mdl-confidence-intervals"></a>

A $p$-value answers a binary question about a single candidate parameter value.
In practice, we usually want more: the entire range of parameter values
consistent with the data, reported directly as an error bar around our
estimate.

#### Definition and Interpretation <a id="definition-and-interpretation" name="definition-and-interpretation"></a>

A *confidence interval* is produced by a rule guaranteed to capture the fixed,
unknown parameter in a specified fraction of repeated experiments
(Neyman, 1937). Formally, a $1-\alpha$ confidence interval is a random
interval $C_n$, computed from the data, satisfying

$$
P_\theta(C_n \ni \theta) \ge 1 - \alpha \quad \textrm{for every } \theta .
$$

<p align="right">(36.5.11)</p>

<a id="eq_mdl-confidence" name="eq_mdl-confidence"></a>

We deliberately write $C_n\ni\theta$ rather than $\theta\in C_n$ to emphasize
where the randomness sits: $\theta$ is a fixed number, while the interval
$C_n$ shifts from one data set to the next. The probability $1-\alpha$ is a
property of the *procedure*. Across many independent experiments, at least 95%
of the resulting 95% confidence intervals will cover $\theta$. Any single
interval you compute either contains $\theta$ or misses it, and the interval
itself carries no hint of which happened. [Figure: One hundred 95% confidence intervals, each constructed from its own…](#fig_mdl-prob-coverage)
illustrates this with 100 intervals drawn from 100 independent samples. Many
intervals used in practice satisfy this guarantee only in the large-sample
limit: an *asymptotic* $1-\alpha$ interval satisfies
$\liminf_{n\to\infty}P_\theta(C_n\ni\theta)\ge1-\alpha$ for every $\theta$.

![One hundred 95% confidence intervals, each constructed from its own independent sample, plotted against the fixed true mean (dashed line). Most intervals cover the truth while the orange ones miss. The 95% guarantee describes the long-run hit rate of the procedure; an individual interval gives no sign of whether it succeeded.](img/mdl-prob-coverage.svg)

<a id="fig_mdl-prob-coverage" name="fig_mdl-prob-coverage"></a>

#### The Gaussian Interval <a id="the-gaussian-interval" name="the-gaussian-interval"></a>

Let us start with the cleanest case, where every step is exact. Suppose
$x_1,\ldots,x_n$ are i.i.d. $\mathcal N(\mu,\sigma^2)$ with $\sigma$ known.
Because $\bar x\sim\mathcal N(\mu,\sigma^2/n)$, setting the half-width to
$h=z_{1-\alpha/2}\,\sigma/\sqrt n$ ensures that $\bar x$ lands within $h$ of
$\mu$ with probability $1-\alpha$. Now flip that inequality around so it reads
as a statement about $\mu$:

$$
|\bar x-\mu|\le h
\quad\Longleftrightarrow\quad
\mu\in[\bar x-h,\ \bar x+h] .
$$

Hence $P_\mu(\mu\in[\bar x-h,\bar x+h])=1-\alpha$ for every $\mu$. That
simple algebraic reversal is the entire idea behind a confidence interval. At
$\alpha=0.05$, the interval is $\bar x\pm1.96\,\sigma/\sqrt n$.

In real problems $\sigma$ is rarely known, so we substitute the sample standard
deviation $s$ from [Eq. 36.5.3](#eq_mdl-unbiased-var). Once $s$ is estimated from
the data, the studentized statistic $T=(\bar x-\mu)/(s/\sqrt n)$ is no longer
normal. For Gaussian data, it follows Student's $t$ distribution with $n-1$
degrees of freedom (Student, 1908), which has heavier tails than the
normal distribution to account for the extra randomness in $s$. (We take this
distribution on faith here; exercise [The Student-$t$ as a Gamma scale mixture](#ex_mdl-distributions-student-t)
derives it as a Gaussian with random precision.) Replacing $z_{1-\alpha/2}$ by
the $t$-quantile $t_{n-1,1-\alpha/2}$ yields

$$
\left[\bar x - t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n},\; \bar x + t_{n-1,1-\alpha/2}\,\frac{s}{\sqrt n}\right] ,
$$

<p align="right">(36.5.12)</p>

<a id="eq_mdl-t-interval" name="eq_mdl-t-interval"></a>

which achieves coverage $1-\alpha$ for Gaussian data at every $n\ge2$. At small
sample sizes, this distinction matters enormously: $t_{n-1,0.975}$ is $12.71$
for $n=2$, $2.776$ for $n=5$, and $1.984$ for $n=100$, converging toward $1.96$
as $n$ grows. The workhorse interval used throughout applied work simply plugs
in the large-sample limit,

$$
\left[\bar x - 1.96\,\frac{s}{\sqrt n},\; \bar x + 1.96\,\frac{s}{\sqrt n}\right] ,
$$

<p align="right">(36.5.13)</p>

<a id="eq_mdl-gauss_confidence" name="eq_mdl-gauss_confidence"></a>

an asymptotic 95% interval that is slightly too narrow at every finite $n$. For
Gaussian data, its actual coverage is $P(|t_{n-1}|\le1.96)$, which is close to
nominal at $n=100$ ($0.947$) but drops to $0.878$ at $n=5$.

What if the data are not Gaussian? By the central limit theorem
([Gaussian](#subsec_mdl-gaussian-clt)), $\sqrt n(\bar x-\mu)/\sigma$ converges to
a standard normal whenever the variance is finite, and $s$ converges to
$\sigma$ by the law of large numbers. Consequently,
[Eq. 36.5.13](#eq_mdl-gauss_confidence) remains an asymptotic 95% interval for the
mean of *any* distribution with finite variance. How large $n$ needs to be
depends on the shape of the data: skewed distributions need more samples
(exercise [Coverage at small $n$](#ex_mdl-statistics-coverage-small-n)), and accuracies close to
100% need far more, since many test sets produce a perfect score with zero
sample variance (exercise [Delta method near a boundary](#ex_mdl-statistics-delta-boundary)). In all
cases, the half-width scales as $1/\sqrt n$, so cutting an error bar in half
takes four times the data.

Because a test accuracy is the mean of 0/1 indicators with
$s^2\approx\hat\theta(1-\hat\theta)$, the same formula gives
$\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/n}$, known as the *Wald
interval*. Let us evaluate it for our 1,000-question classifier and for our
running coin example (9 heads in 13 flips).

<a id="statistics-confidence-interval" name="statistics-confidence-interval"></a>

```python
for n_correct, n in ((912, 1000), (9, 13)):
    theta_hat = n_correct / n
    half = 1.96 * np.sqrt(theta_hat * (1 - theta_hat) / n)
    print(f'{n_correct:3d} of {n:4d}: '
          f'({theta_hat - half:.3f}, {theta_hat + half:.3f})')
```

For the classifier, we obtain $91.2\%\pm1.8$ percentage points. For the coin,
the interval $(0.44,0.94)$ comfortably includes $\tfrac12$, confirming that 13
flips are far too few to conclude the coin is biased. Pinning its bias down to
$\pm0.05$ would take roughly $1.96^2\cdot0.69\cdot0.31/0.05^2\approx330$ flips.

It is illuminating to contrast this with a Bayesian *credible interval* for the
same coin. A Bayesian analysis treats $\theta$ itself as random, puts a prior
on it, and reports an interval containing posterior probability $1-\alpha$
given the observed flips. With a uniform prior, the posterior is
$\mathrm{Beta}(10,5)$ ([Section 36.4](#sec_mdl-exponential-family)), whose central
95% credible interval (between the 2.5% and 97.5% posterior quantiles) is
$(0.42,0.87)$. Although the numbers look similar here, the two intervals make
fundamentally different claims. The credible interval says that, under the
chosen prior, $\theta$ lies in $(0.42,0.87)$ with probability $0.95$. The
confidence interval says that its construction procedure traps the fixed true
$\theta$ in at least 95% of repeated experiments, regardless of what $\theta$
is. Keep in mind, too, that the Wald interval meets its guarantee only
asymptotically: with 13 flips, its actual coverage is around 91% at
$\theta=\frac12$ and drops below 50% at $\theta=0.05$.

Because coverage is a frequency across repeated experiments, we can test it
directly by simulation. Let us draw 1,000 independent data sets of $n=100$
standard normal observations, compute the asymptotic interval
[Eq. 36.5.13](#eq_mdl-gauss_confidence) on each, and count how many cover the true
mean $0$.

<a id="mdl-statistics-a-gaussian-example-1" name="mdl-statistics-a-gaussian-example-1"></a>

```python
mu, n, trials = 0.0, 100, 1000
data = rng.normal(mu, 1.0, (trials, n))           # one row = one data set
mu_hat = data.mean(axis=1)
se = data.std(axis=1, ddof=1) / np.sqrt(n)
hits = np.abs(mu_hat - mu) <= 1.96 * se           # does the interval contain mu?
print(f'first interval ({mu_hat[0] - 1.96 * se[0]:.3f}, '
      f'{mu_hat[0] + 1.96 * se[0]:.3f}) contains 0: {hits[0]}')
print(f'{hits.sum()} of {trials} intervals contain the true mean '
      f'(nominal 950, exact 947)')
```

The first interval covers $0$ in about 95% of runs, and the total hit count
centers around 947 (typically within $\pm14$) rather than 950. That three-hit
shortfall is not random noise. At $n=100$, the exact $t$-quantile is
$t_{99,0.975}=1.984$ instead of $1.96$, so the true coverage of the 1.96
interval is $P(|t_{99}|\le1.96)=0.947$. The $\pm14$ scatter around 947 is
simply two binomial standard deviations,
$2\sqrt{1000\cdot0.947\cdot0.053}\approx14$. This same recipe gives the error
bar on a mean accuracy across $k$ training seeds: take the seed-to-seed
standard deviation divided by $\sqrt k$, and multiply by the appropriate
quantile.

#### Tests and Intervals <a id="tests-and-intervals" name="tests-and-intervals"></a>

You may have noticed that the number $1.96$ just appeared twice: once as the
rejection threshold of the $z$-test, and again as the multiplier in the
Gaussian confidence interval. That is no coincidence; tests and confidence
intervals are two sides of the exact same coin.

Consider Gaussian data with known $\sigma$. A two-sided $z$-test of
$H_0\!:\mu=\mu_0$ fails to reject $H_0$ precisely when
$|T|\le z_{1-\alpha/2}$, where $T=\sqrt n(\bar x-\mu_0)/\sigma$. Rearranging
that inequality gives $|\bar x-\mu_0|\le h$ with
$h=z_{1-\alpha/2}\,\sigma/\sqrt n$, which simply states that
$\mu_0\in[\bar x-h,\,\bar x+h]$. In short, *a 95% confidence interval is the
set of null values that a 5% hypothesis test keeps*. Its coverage guarantee
follows immediately from the test's type I error rate: for every $\mu$,
$P_\mu(\mu\in[\bar x-h,\bar x+h])=1-P_\mu(\textrm{the test of }H_0\!:\mu\textrm{ rejects})=1-\alpha$.

What makes this duality so useful is that it works for *any* family of
hypothesis tests. If for every candidate $\theta_0$ we have a level-$\alpha$
test of $H_0\!:\theta=\theta_0$, then collecting all values $\theta_0$ that the
test does not reject automatically forms a $1-\alpha$ confidence set by the
same one-line argument. Whenever an explicit formula fails or misbehaves, we
can invert a test instead. For example, if a model answers 29 of 30 questions
correctly, the Wald interval absurdly extends past an accuracy of $1$, whereas
inverting an exact binomial test produces a valid interval inside $[0,1]$
(exercise [Delta method near a boundary](#ex_mdl-statistics-delta-boundary)).

This duality also suggests a better habit when comparing two models: report a
confidence interval for the difference, such as
$\bar x_B-\bar x_A\pm1.96\,\sigma\sqrt{2/k}$ across $k$ seeds. It excludes $0$
if and only if the hypothesis test rejects, while also showing you how large
the improvement might actually be.

#### The Delta Method <a id="subsec_mdl-delta-method" name="subsec_mdl-delta-method"></a>

Often we care not about $\hat\theta$ itself, but about a smooth function
$g(\hat\theta)$ of it: the log-odds of an accuracy, the ratio of two losses,
or a relative error reduction. How do we propagate our error bar through $g$?
When $g$ is differentiable at $\theta$, a first-order Taylor expansion gives

$$
g(\hat\theta)\approx g(\theta)+g'(\theta)\,(\hat\theta-\theta) .
$$

Locally around $\theta$, the function $g$ simply rescales small deviations by
its slope $|g'(\theta)|$. Taking standard deviations and plugging in
$\hat\theta$ for the unknown $\theta$ in $g'$ yields the *delta method*
(Wasserman, 2013):

$$
\textrm{se}\bigl(g(\hat\theta)\bigr) \approx \bigl|g'(\hat\theta)\bigr|\,\textrm{se}(\hat\theta) .
$$

<p align="right">(36.5.14)</p>

<a id="eq_mdl-delta-method" name="eq_mdl-delta-method"></a>

Let us try it on a concrete number. An accuracy of $\hat\theta=0.90$ on
$n=1{,}000$ questions has standard error
$\textrm{se}(\hat\theta)=\sqrt{0.9\cdot0.1/1000}\approx0.0095$. Its log-odds
$g(\hat\theta)=\log\frac{\hat\theta}{1-\hat\theta}\approx2.20$ has derivative
$g'(\hat\theta)=1/(\hat\theta(1-\hat\theta))\approx11.1$, so the standard error
of the log-odds is roughly $11.1\cdot0.0095\approx0.105$.

The same linearization extends directly to a vector of estimates
$\hat{\boldsymbol\theta}$ with covariance matrix $\boldsymbol\Sigma$, giving
$\textrm{Var}(g(\hat{\boldsymbol\theta}))\approx\nabla g^\top\boldsymbol\Sigma\,\nabla g$.
Notice that the off-diagonal covariances in $\boldsymbol\Sigma$ matter: if you
take the ratio of two losses measured on the same test set, the numerator and
denominator fluctuate together.

Like any linear approximation, the delta method has clear limits. First, it
requires $g'(\theta)\ne0$: at a stationary point such as
$g(\theta)=(\theta-\frac12)^2$ evaluated at $\theta=\frac12$, the linear term
vanishes and $g(\hat\theta)$ fluctuates at the faster rate $1/n$ rather than
$1/\sqrt n$. Second, $\hat\theta$ must stay inside a region where $g$ is nearly
linear, which breaks down for an accuracy very close to 100% (exercise
[Delta method near a boundary](#ex_mdl-statistics-delta-boundary)). And when a statistic has no handy
derivative at all, we need a completely different approach: resampling.

### The Bootstrap <a id="subsec_mdl-bootstrap" name="subsec_mdl-bootstrap"></a>

Every standard error we have computed so far came from an analytic formula.
Yet many quantities we care about in practice, such as a sample median, an AUC,
or a BLEU score, fluctuate from test set to test set just like accuracy does,
without offering a tidy formula for their variance. The bootstrap solves this
by simulating the sampling distribution directly from the data. Below, we first
verify the method on a case whose answer we know, then apply it where no simple
formula is available, and finally examine two instructive ways it can fail.

#### The Plug-in Principle <a id="the-plug-in-principle" name="the-plug-in-principle"></a>

If we knew the true data-generating distribution $F$, finding the sampling
distribution of *any* statistic would be effortless: just draw thousands of
fresh data sets from $F$ and recompute the statistic on each. Of course, we do
not know $F$. The *bootstrap* (Efron, 1979) makes one bold substitution:
it replaces the unknown $F$ with the *empirical distribution* $\hat F_n$, which
places probability $1/n$ on each of the $n$ observed data points. Drawing a
new sample of size $n$ from $\hat F_n$ is simply sampling $n$ points from our
data *with replacement*. The entire algorithm takes three steps:

1. Draw $n$ points from the observed sample with replacement to create a
   *bootstrap resample* (some original points appear multiple times, others not
   at all).
2. Recompute the statistic $\hat\theta^*$ on that resample.
3. Repeat $R$ times to collect replicates $\hat\theta^*_1,\ldots,\hat\theta^*_R$.

The standard deviation of those $R$ replicates estimates
$\textrm{se}(\hat\theta)$, and their $\alpha/2$ and $1-\alpha/2$ quantiles form
the *percentile confidence interval*. [Figure: The ordinary bootstrap](#fig_mdl-bootstrap) illustrates
the workflow. Behind its simplicity lie two key assumptions: the observations
are i.i.d., and the statistic varies smoothly under small perturbations of the
data.

![The ordinary bootstrap. Starting from one observed sample (top left), we draw many resamples of the same size with replacement (bottom left, where tick heights count how many times each observation was selected) and recompute the statistic, here the median. The histogram of replicates (right) approximates the sampling distribution around $\hat\theta$ (dashed line): its standard deviation estimates the standard error, and its central quantiles form a percentile interval. The histogram looks jagged because any resample's median must equal one of a few observed values; this mild lumpiness turns into outright failure for the maximum.](img/mdl-prob-bootstrap.svg)

<a id="fig_mdl-bootstrap" name="fig_mdl-bootstrap"></a>

#### Bootstrap Standard Errors <a id="bootstrap-standard-errors" name="bootstrap-standard-errors"></a>

Before trusting the bootstrap on a hard statistic, let us check it against a
formula we already know. Our opening test set had 912 correct and 88 incorrect
answers, with theoretical standard error $0.0090$. Let us resample those 1,000
binary indicators 5,000 times and see if the bootstrap recovers the same
number.

<a id="statistics-bootstrap-contrast" name="statistics-bootstrap-contrast"></a>

```python
correct = np.r_[np.ones(912), np.zeros(88)]          # the opening's test set
idx = rng.integers(0, len(correct), (5000, len(correct)))  # 5,000 resamples
boot = correct[idx].mean(axis=1)                     # accuracy of each resample
print(f'bootstrap se {boot.std(ddof=1):.4f}, '
      f'formula {np.sqrt(0.912 * 0.088 / 1000):.4f}')
```

The two estimates match to within a few percent. Now let us turn to a statistic
without a practical closed-form standard error: the median of 200 draws from
the exponential distribution with mean 1, a right-skewed distribution whose
true median $\log2\approx0.69$ sits below its mean. An asymptotic formula for
the median's standard error does exist, namely $1/(2f(m)\sqrt n)$, where $f(m)$
is the density evaluated at the median $m$ (exercise
[Standard error of the median](#ex_mdl-statistics-median-se)), but in real life we do not know $f(m)$.
In our synthetic experiment we *do* know it, $f(m)=e^{-\log2}=\frac12$, giving
a theoretical benchmark of $1/\sqrt{200}\approx0.071$ against which we can
judge the bootstrap.

<a id="statistics-bootstrap" name="statistics-bootstrap"></a>

```python
data = rng.exponential(1.0, 200)    # its median's se formula needs the unknown density
theta_hat = np.median(data)
idx = rng.integers(0, len(data), (10000, len(data)))  # resample with replacement
boot = np.median(data[idx], axis=1)                   # one median per resample
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f'median {theta_hat:.3f}, bootstrap se {boot.std(ddof=1):.3f}, '
      f'95% percentile interval ({lo:.3f}, {hi:.3f})')
```

Without ever being told the density, the bootstrap typically lands near $0.07$.
Across different data sets, the sample median fluctuates around $\log2$ (usually
within $0.15$), and the bootstrap standard error itself varies between roughly
$0.05$ and $0.11$. Why so much variation? Because the median of any resample
must equal one of the few original data points sitting near the middle of the
sample, making the bootstrap distribution lumpy and sensitive to the random
gaps between those points. Consequently, the percentile interval is somewhat
coarse and occasionally barely covers $\log2$. Even so, the median is smooth
enough for the bootstrap to remain valid, since the underlying density at the
median is strictly positive.

#### Failures of the Bootstrap <a id="failures-of-the-bootstrap" name="failures-of-the-bootstrap"></a>

It is just as important to know when the bootstrap breaks. Both of its core
assumptions, smoothness and independence, can fail in practice.

First, the bootstrap fails when a statistic depends too sharply on extreme data
points. The classic counterexample is the sample maximum. Let
$x_1,\ldots,x_n$ be i.i.d. uniform on $[0,\theta]$, with estimator
$\hat\theta=\max_i x_i$. Any bootstrap resample achieves the exact same maximum
$\hat\theta$ unless all $n$ draws happen to miss the single largest
observation, which gives

$$
P(\hat\theta^*=\hat\theta)=1-\Bigl(1-\frac1n\Bigr)^n \;\to\; 1-\frac1e\approx0.63 .
$$

Thus, the bootstrap distribution piles 63% of its probability mass onto a single
point, even though the true sampling distribution of $\hat\theta$ is continuous.
Worse still, no resample can ever exceed $\hat\theta$, which is strictly below
$\theta$, so the percentile interval has zero chance of containing $\theta$.

Second, the bootstrap fails when you resample units that are not independent, a
common trap in modern NLP and vision benchmarks. Consider a
reading-comprehension benchmark containing $G$ passages with $m$ questions per
passage. If a model misunderstands a passage, it tends to miss several of its
questions at once. Suppose correctness indicators for two questions on the same
passage have correlation $\rho$, while different passages are independent. Then
the overall accuracy has variance

$$
\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr) ,
$$

which is inflated by a factor of $1+(m-1)\rho$ compared with $Gm$ independent
questions. A naive bootstrap that resamples individual questions ignores this
within-passage correlation and understates the standard error by
$\sqrt{1+(m-1)\rho}$. Even at $m=20$ and a modest correlation of $\rho=0.1$,
that understates the error bar by a factor of $\sqrt{2.9}\approx1.7$
(Miller, 2024). The fix is straightforward: resample whole passages
instead of individual questions (exercise [Clustered test sets](#ex_mdl-statistics-clustered)).

We end this section with two important questions left open. First, we have
studied how to evaluate and put error bars on a given estimator, but we have
not yet asked how to *construct* a good estimator in the first place, or how
tightly any estimator can pin down a parameter;
[Section 36.6](#sec_mdl-maximum_likelihood) answers both questions through the
likelihood function and its curvature. Second, every guarantee in this section
assumed a single estimator or hypothesis test fixed *before* seeing the data.
A model chosen because it achieved the highest score on a validation set does
not satisfy that assumption: picking the winner from many candidates is multiple
testing in disguise. In [Section 36.10](#sec_mdl-generalization-bounds), we will ask
how large a sample we need for our guarantees to hold simultaneously across an
entire family of models.

### Summary <a id="summary-5" name="summary-5"></a>

Any number computed from random data is itself a random variable, and its
sampling distribution across hypothetical alternative data sets determines how
far we can trust it. Because mean squared error splits into squared bias plus
variance, a biased estimator such as the shrunk mean can outperform the
unbiased sample mean. Viewing an integral as an expectation turns the sample
mean into Monte Carlo estimation, whose $\sigma/\sqrt n$ error rate never
degrades with dimension, unlike deterministic grids. A hypothesis test rejects
the null hypothesis when an observed difference would be rare by chance; since
a $p$-value is uniform under the null, rejecting when $p\le\alpha$ controls the
false-positive rate at $\alpha$, while statistical power grows with the
standardized effect times $\sqrt n$ and increases dramatically when competing
models are paired on the same questions. A confidence interval is simply the
set of parameter values that a hypothesis test fails to reject. Finally, when
no analytic standard error exists, the bootstrap simulates the sampling
distribution by resampling the data, working well for smooth statistics of
independent observations while breaking down for extremes like the maximum and
for clustered test sets.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-statistics-shrinking-mean" name="ex_mdl-statistics-shrinking-mean"></a>[code] **Shrinking the sample mean.** The text found that the shrunk mean
   $c\,\bar x$ of $x_1,\ldots,x_n$ i.i.d. $\mathcal N(\theta,\sigma^2)$ has
   the smallest MSE at $c^\star=\theta^2/(\theta^2+\sigma^2/n)$.
    1. Extend the text's simulation of the sample mean, the shrunk mean
       and the median to a grid of factors $c\in[0,1]$ at
       $\theta=1$, $\sigma=4$ and $n=30$. Plot the squared bias, the
       variance and the MSE against $c$ with `d2l.plot`, and compare the
       empirical minimizer with $c^\star$.
    1. Shrink toward a point $a$ instead of $0$, with the estimator
       $a+c(\bar x-a)$. Compute its MSE and its optimal factor. Which $a$
       would you choose, and what does the answer say about the choice of
       $0$ in the text?
    1. $c^\star$ is not an estimator, because it contains $\theta$. Plug in
       $\bar x$ for $\theta$ and $s^2$ for $\sigma^2$, giving
       $\hat c=\bar x^2/(\bar x^2+s^2/n)$, and measure the MSE of
       $\hat c\,\bar x$ by simulation at $\theta\in\{0,1,3,10\}$. Where does
       it beat $\bar x$, and where does it lose? Exercise
       [Stein's paradox](#ex_mdl-statistics-stein) shows that in three or more
       dimensions a similar substitution wins for every $\theta$.

   *Hint for (c):* at $\theta=0$ the plug-in factor is itself noisy; look at
   its distribution.

1. <a id="ex_mdl-statistics-multiple-comparisons" name="ex_mdl-statistics-multiple-comparisons"></a>[code] **Multiple comparisons.** A hyperparameter sweep compares many
   configurations with one baseline, so it runs many tests at once.
    1. Twenty models, none of them better than the baseline, are each
       compared with it by an independent test at $\alpha=0.05$. Compute the
       probability that at least one comparison is significant, and the same
       probability at the Bonferroni threshold $\alpha/20$. Show that the
       Bonferroni correction holds the probability of at least one false
       positive at or below $\alpha$ even when the tests are dependent.
    1. The Benjamini–Hochberg procedure (Benjamini & Hochberg, 1995)
       sorts the $m$ $p$-values, $p_{(1)}\le\cdots\le p_{(m)}$, finds the
       largest $k$ with $p_{(k)}\le k\alpha/m$, and rejects the $k$
       hypotheses with the smallest $p$-values. Simulate a sweep of $m=200$
       configurations, of which $m_0=180$ have no effect. Draw the
       $z$-statistics from $\mathcal N(0,1)$ for these and from
       $\mathcal N(3,1)$ for the other $20$, and compute the two-sided
       $p$-values `2 * norm.sf(np.abs(z))`. Over $1{,}000$ repetitions,
       report the average numbers of true and false discoveries and the
       average false-discovery proportion (the fraction of rejections that
       are false, or $0$ without rejections) for the uncorrected threshold
       $0.05$, for Bonferroni and for Benjamini–Hochberg. For independent
       tests, Benjamini–Hochberg guarantees an expected false-discovery
       proportion of at most $\alpha m_0/m$. Does the simulation agree?

1. <a id="ex_mdl-statistics-coverage-small-n" name="ex_mdl-statistics-coverage-small-n"></a>[code] **Coverage at small $n$.** The interval
   [Eq. 36.5.13](#eq_mdl-gauss_confidence) uses the Gaussian quantile $1.96$ in
   place of the $t$-quantile, and it assumes approximately Gaussian sample
   means.
    1. Run the coverage simulation of the text (1,000 intervals from
       standard normal data sets) with
       $n\in\{2,5,10,30,100\}$ and $100{,}000$ trials, and record the
       coverage of the interval. Then replace $1.96$ by the $97.5\%$
       quantile of the $t$-distribution with $n-1$ degrees of freedom, which
       is $12.71$, $2.776$, $2.262$, $2.045$ and $1.984$ for these $n$, and
       record the coverage again.
    1. Set $n=2$ and replace $1.96$ by $1.0$, the $75\%$ quantile of the
       $t$-distribution with one degree of freedom, so that the interval has
       $50\%$ coverage. Compute the coverage separately for the intervals
       shorter and longer than the median width. Does the difference
       contradict [Eq. 36.5.11](#eq_mdl-confidence)? Would you read a short interval
       as a sign of a precise estimate?
    1. Draw the data from the exponential distribution with mean $1$ at
       $n=10$, keeping the $t$-quantile $2.262$. Measure the coverage, and
       count separately the intervals that lie entirely below and entirely
       above the true mean. Explain the asymmetry from the shape of the
       distribution.

1. <a id="ex_mdl-statistics-delta-boundary" name="ex_mdl-statistics-delta-boundary"></a>[code] **Delta method near a boundary.** By [Eq. 36.5.14](#eq_mdl-delta-method),
   an accuracy $\hat\theta=0.90$ measured on $n=1{,}000$ test examples has a
   log-odds $\log\frac{\hat\theta}{1-\hat\theta}$ with standard error about
   $0.105$.
    1. Simulate $100{,}000$ test sets by drawing the number of correct
       predictions from the binomial distribution with $n=1{,}000$ and
       $\theta=0.9$. Compare the standard deviation of the log-odds with the
       delta-method value.
    1. Repeat with $\theta=0.999$. Estimate the fraction of test sets with
       $\hat\theta=1$, compare it with its exact value, and state the
       log-odds of such a test set.
    1. Which assumption behind the first-order expansion fails at
       $\theta=0.999$? Compute the expected number of incorrect answers,
       $n(1-\theta)$, for both values of $\theta$, and explain why this
       count, rather than $n$ alone, decides whether the delta method and
       the Wald interval can be trusted.
    1. A benchmark has 30 questions, and a model answers 29 of them
       correctly. Compute the Wald interval
       $\hat\theta\pm1.96\sqrt{\hat\theta(1-\hat\theta)/30}$ and note where
       it ends. Then invert a test: for each $\theta_0$ on a fine grid of
       $[0.5,1]$, compute the exact two-sided $p$-value of $H_0\!:\theta=\theta_0$,
       $\min\{1,\,2\min\{P_{\theta_0}(K\le29),\,P_{\theta_0}(K\ge29)\}\}$ with
       $K\sim\mathrm{Binomial}(30,\theta_0)$, and collect the $\theta_0$ that
       it keeps at $\alpha=0.05$. Compare the two intervals, and their
       coverage at $\theta=0.95$ over $100{,}000$ simulated benchmarks.

1. <a id="ex_mdl-statistics-paired-comparisons" name="ex_mdl-statistics-paired-comparisons"></a>[code] **Paired comparisons.** ● Two models evaluated on the same test
   examples or the same seeds share part of their noise, and a paired test
   removes it.
    1. In the text the two models disagree on 41 questions, 25 to 16. Under
       $H_0$ the number of questions that only B gets right is
       $\mathrm{Binomial}(41,\tfrac12)$. Compute the exact two-sided
       $p$-value and compare it with the Monte Carlo value of the
       sign-flip cell in [Paired Comparisons](#subsec_mdl-paired-comparisons). Then fix
       the net gap at 9 and vary the number of disagreements: compute $p$
       for 9 to 0, 17 to 8, 25 to 16 and 55 to 46. What decides the
       verdict, the gap or the number of disagreements?
    1. Model the per-seed accuracies with a seed effect that both models
       share: for seed $s$, the accuracies are $0.850+u_s+e_{A,s}$ and
       $0.858+u_s+e_{B,s}$, where $u_s\sim\mathcal N(0,0.01^2)$ and
       $e_{A,s},e_{B,s}\sim\mathcal N(0,0.003^2)$ are independent. Implement
       the sign-flip test on the per-seed differences as an exact test:
       with $k$ seeds, enumerate all $2^k$ sign patterns instead of drawing
       random ones. Over $1{,}000$ experiments with $10$ seeds, compare its
       power with that of the unpaired permutation test `perm_p`.
    1. Repeat with $5$ seeds. What is the smallest two-sided $p$-value that
       the exact sign-flip test can return, and what does it imply at
       $\alpha=0.05$? A Monte Carlo version that draws $999$ random sign
       patterns, as `perm_p` draws random shuffles, rejects in a few
       percent of these experiments. Why?

1. <a id="ex_mdl-statistics-median-se" name="ex_mdl-statistics-median-se"></a>**Standard error of the median.** ● Let $x_1,\ldots,x_n$ be i.i.d. with
   c.d.f. $F$, median $m$, and density $f(m)>0$ at the median. The sample
   median $\hat m$ is at most $m+t$ exactly when at least half of the
   observations are at most $m+t$.
    1. The empirical c.d.f. $\hat F_n(m+t)$ has mean $F(m+t)$ and variance
       $F(m+t)\bigl(1-F(m+t)\bigr)/n$. Use the central limit theorem to show
       that $P(\hat m\le m+t)\approx\Phi\bigl(2\sqrt n\,f(m)\,t\bigr)$ for
       small $t$, and conclude that
       $\textrm{se}(\hat m)\approx 1/\bigl(2f(m)\sqrt n\bigr)$. Relate
       the factor $1/f(m)$ to the slope $g'$ in [Eq. 36.5.14](#eq_mdl-delta-method).
    1. Evaluate the approximation for the exponential distribution with
       mean $1$ at $n=200$, and compare it with the bootstrap standard error
       that your run of the text's bootstrap of the median prints. Rerun
       the cell several times: the printed value moves between about $0.05$
       and $0.11$. Why does the bootstrap estimate of a median's standard error
       vary this much from data set to data set, when the bootstrap estimate
       of a mean's standard error does not?
    1. Compute the ratio $\textrm{Var}(\hat m)/\textrm{Var}(\bar x)$ for
       large $n$ for Gaussian data and for Laplace data. Which estimator of
       the location would you choose for heavy-tailed data?

   *Hint for (b):* a resample's median is one of a few observed values near
   $\hat m$, and the spacing of those values is random.

1. <a id="ex_mdl-integral-calculus-grids-monte-carlo" name="ex_mdl-integral-calculus-grids-monte-carlo"></a>[code] **Grids against Monte Carlo.** ●
   [Monte Carlo Estimation](#subsec_mdl-monte-carlo) compares exponents: with
   $N$ evaluations in $d$ dimensions, a second-order grid has error of order
   $N^{-2/d}$ and Monte Carlo of order $N^{-1/2}$. Test this comparison on
   $f(\mathbf x)=\exp(-\|\mathbf x\|^2)$ over $[0,1]^d$, whose integral is
   $\bigl(\tfrac{\sqrt\pi}{2}\operatorname{erf}(1)\bigr)^d$ by Fubini's product
   rule ([Section 34.6](31_chapter_mdl-calculus.md#sec_mdl-integral_calculus)).
    1. Implement the midpoint rule on the full grid of $m^d$ cubes and the
       Monte Carlo average [Eq. 36.5.7](#eq_mdl-monte-carlo) over $N=m^d$ uniform
       samples. For $d\in\{1,2,4,5,6\}$ and $N$ up to about $10^6$, plot the
       relative error against $N$ on log-log axes, using for Monte Carlo the
       root mean squared error over $20$ repetitions. Do the slopes match
       the predicted exponents?
    1. At $d=4$ the exponents tie. Which method is more accurate there?
       What sets the constant in front of each rate, and how does each
       constant change with $d$?
    1. Both errors can be predicted. The midpoint sum of $f$ is a product of
       one-dimensional midpoint sums. The root mean squared error of Monte
       Carlo is $\mathrm{sd}\bigl(f(\mathbf U)\bigr)/\sqrt N$ by
       [Eq. 36.5.8](#eq_mdl-mc-variance), for $\mathbf U$ uniform on $[0,1]^d$, and
       the product rule factors $\mathbb{E}\bigl[f(\mathbf U)^2\bigr]$ into
       one-dimensional integrals. Compute both predicted relative errors for
       $d\in\{4,5,6\}$ at $N\approx 10^5$ and compare them with your
       measurements. At which $d$ do the two methods break even? How reliably
       do $20$ repetitions decide the comparison at that $d$?

1. <a id="ex_mdl-statistics-clustered" name="ex_mdl-statistics-clustered"></a>[code] **Clustered test sets.** ● Evaluation sets often consist of
   clusters of related items, such as several questions about one passage,
   and the i.i.d. bootstrap then understates the standard error
   (Miller, 2024). A test set has $G$ clusters of $m$ items each, its
   expected accuracy is $\theta$, the correctness indicators of two items in
   the same cluster have correlation $\rho$, and items in different clusters
   are independent.
    1. Show that the average of $m$ variables with common variance $v$ and
       pairwise correlation $\rho$ has variance $v\bigl(1+(m-1)\rho\bigr)/m$,
       and conclude that the accuracy $\hat\theta$ on the test set has
       variance
       $$\textrm{Var}(\hat\theta)=\frac{\theta(1-\theta)}{Gm}\bigl(1+(m-1)\rho\bigr).$$
    1. Simulate $G=100$ and $m=20$, drawing a cluster accuracy
       $\theta_g\sim\mathrm{Beta}(6.3,2.7)$ for each cluster and
       conditionally independent items given $\theta_g$. These choices give
       $\theta=0.7$ and $\rho=1/(6.3+2.7+1)=0.1$. Over $300$ test sets,
       compare the standard deviation of $\hat\theta$ with the average
       i.i.d. bootstrap standard error, which resamples items as in the
       text's bootstrap of the accuracy, and with the average cluster
       bootstrap standard error, which resamples whole clusters, using
       $R=1{,}000$ resamples for each. By which factor does the i.i.d.
       bootstrap understate the standard error? Compare the factor with
       the prediction of (a).

1. <a id="ex_mdl-statistics-stein" name="ex_mdl-statistics-stein"></a>[code] **Stein's paradox.** ●● Observe $\mathbf x\sim\mathcal
   N(\boldsymbol\theta,\mathbf I_d)$ and measure an estimator by its risk
   $\mathbb{E}\|\hat{\boldsymbol\theta}-\boldsymbol\theta\|^2$, the MSE with
   squares replaced by squared norms. The estimator $\mathbf x$ has risk $d$
   for every $\boldsymbol\theta$. James & Stein (1961) showed that for
   $d\ge3$ the estimator
   $$\hat{\boldsymbol\theta}_{\textrm{JS}}=\left(1-\frac{d-2}{\|\mathbf x\|^2}\right)\mathbf x$$
   has smaller risk for every $\boldsymbol\theta$.
    1. Prove Stein's lemma (Stein, 1981): if $z\sim\mathcal N(\theta,1)$
       and $h$ is differentiable with $\mathbb{E}|h'(z)|<\infty$, then
       $\mathbb{E}[(z-\theta)h(z)]=\mathbb{E}[h'(z)]$. Integrate by parts.
    1. For an estimator $\mathbf x+\mathbf g(\mathbf x)$ with $\mathbf g$
       weakly differentiable (here: differentiable away from the origin,
       with $\mathbb{E}\|\mathbf g(\mathbf x)\|^2<\infty$), show that its
       risk is
       $$d+\mathbb{E}\|\mathbf g(\mathbf x)\|^2+2\sum_{i=1}^d\mathbb{E}\left[\frac{\partial g_i}{\partial x_i}(\mathbf x)\right].$$
       Use this identity to show that
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$ has risk
       $d-(d-2)^2\,\mathbb{E}\bigl[1/\|\mathbf x\|^2\bigr]$. Where does the
       argument need $d\ge3$?
    1. Simulate the risks of $\mathbf x$, of
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$, and of the positive-part
       estimator $\max\bigl(0,1-(d-2)/\|\mathbf x\|^2\bigr)\mathbf x$ for
       $d=10$ and $\|\boldsymbol\theta\|\in\{0,1,2,5,10,20\}$, and plot them
       against $\|\boldsymbol\theta\|$.
    1. Write the optimal factor $c^\star$ for $c\,\mathbf x$ in $d$
       dimensions, the analogue of the text's $c^\star$. Which function of
       the data replaces the unknown quantity in
       $\hat{\boldsymbol\theta}_{\textrm{JS}}$, and why does this substitute
       become accurate as $d$ grows? Compare with exercise
       [Shrinking the sample mean](#ex_mdl-statistics-shrinking-mean)c.

1. <a id="ex_mdl-statistics-peeking" name="ex_mdl-statistics-peeking"></a>[extended] **Peeking at a running test.** ●● An A/B test, or an
   evaluation during training, is often watched while the data arrive and
   stopped as soon as the result looks significant
   (Johari et al., 2017). Let $x_1,x_2,\ldots$ be i.i.d.
   $\mathcal N(\mu,1)$, let $H_0\!:\mu=0$, and let $S_n=\sum_{i\le n}x_i$.
   The $z$-test at time $n$ rejects when $|S_n|/\sqrt n\ge1.96$.
    1. Simulate $4{,}000$ runs of length $N=10{,}000$ under $H_0$. Estimate
       the probability that at least one of $K$ equally spaced looks rejects,
       for $K\in\{1,2,5,10,100,1000,10000\}$. The law of the iterated
       logarithm implies that this probability tends to one as monitoring
       continues indefinitely. How fast does it grow in your table?
    1. Put the prior $\mathcal N(0,\tau^2)$ on $\mu$ and define the mixture
       likelihood ratio
       $$\Lambda_n=\int\prod_{i=1}^n\frac{p(x_i\mid\mu)}{p(x_i\mid0)}\,\mathcal N(\mu;0,\tau^2)\,d\mu.$$
       Show that
       $\Lambda_n=(1+n\tau^2)^{-1/2}\exp\bigl(\tau^2S_n^2/(2(1+n\tau^2))\bigr)$,
       and that under $H_0$ it is a martingale:
       $\mathbb{E}[\Lambda_{n+1}\mid x_1,\ldots,x_n]=\Lambda_n$.
    1. Ville's inequality, which we take on faith, states that a nonnegative
       martingale with $\Lambda_0=1$ satisfies
       $P(\sup_n\Lambda_n\ge1/\alpha)\le\alpha$. Conclude that rejecting at
       the first $n$ with $\Lambda_n\ge1/\alpha$ has type I error at most
       $\alpha$, however often the data are inspected. Derive the rejection
       boundary for $|S_n|$, and compare its growth in $n$ with that of the
       fixed boundary $1.96\sqrt n$.
    1. Check the type I error of the sequential test by simulation for
       $\tau^2\in\{0.01,0.1,1\}$. Then set $\mu=0.2$, and take the
       fixed-sample $z$-test whose $n$ follows from
       [Eq. 36.5.9](#eq_mdl-power-sample-size) for power $0.8$ as the reference.
       For each of the three values of $\tau^2$, report the power of the
       sequential test by that $n$, its median stopping time, and its power
       by $N$. How does the choice of $\tau^2$ affect these numbers? What
       does a test that is valid at every look give up, and what does it gain?

[Discussions](https://d2l.discourse.group/t/1102)

## Maximum Likelihood <a id="sec_mdl-maximum_likelihood" name="sec_mdl-maximum_likelihood"></a>

Suppose we flip a coin thirteen times and see nine heads and four tails.
Anyone would estimate the probability of heads as $9/13\approx 0.69$. Yet two
natural questions follow immediately: why that particular number, and how much
should we trust it? Could the coin still be fair?

One principle answers both questions: choose the parameters under which the
observed data are most probable. This is the principle of *maximum
likelihood*, and it underlies nearly every training loss in this book. For the
coin, it returns $9/13$. For a neural network, it turns an assumption about
noise in the targets into the loss we minimize: squared error and
cross-entropy, which earlier chapters adopted because they work well, both
arise in this way. Remarkably, the same loss also tells us how tightly the
data pin down the parameters. The more sharply the loss curves around its
minimum, the smaller the error bar, and for our coin that curvature will tell
us whether thirteen flips are enough to rule out a fair coin.

Earlier, [Section 36.5](#sec_mdl-statistics) measured the error of estimators given
in closed form, such as a sample mean or a sample proportion. Here the
estimator is defined by an optimization problem, and its error bar comes
directly out of the loss itself. We first show how the standard losses of
earlier chapters follow from maximum likelihood. We then turn to the heart of
the section: how accurate is the maximum-likelihood estimate? Its main result,
that the estimation error becomes Gaussian as the sample grows with a variance
set by the curvature of the loss, is the one to remember. Finally, seeing
three heads in a row shows what goes wrong when data are scarce, and how a
prior belief held before seeing the data turns into a regularizer. Models in
which part of every observation is hidden follow in
[Section 36.7](#sec_mdl-latent-em-elbo).

<a id="maximum-likelihood-imports" name="maximum-likelihood-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Maximum Likelihood Principle <a id="the-maximum-likelihood-principle" name="the-maximum-likelihood-principle"></a>

A probabilistic model assigns a probability to every data set it could have
generated. Once the data are in hand, we turn this viewpoint around: hold the
observed data fixed and ask how probable they are under each candidate setting
of the parameters.

Let $\boldsymbol{\theta}$ denote the parameters of a model and $X$ the
observed data set. The **likelihood** is the probability of the observed data
(or, for continuous data, its density) viewed as a function of the parameters,
$P(X\mid\boldsymbol{\theta})$. The **maximum likelihood estimate** (MLE) is
the parameter setting that maximizes this function,

$$
\hat{\boldsymbol{\theta}}
 = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}
   P(X \mid \boldsymbol{\theta}).
$$

<p align="right">(36.6.1)</p>

<a id="eq_mdl-mle" name="eq_mdl-mle"></a>

Among all candidate parameters, the MLE is the one under which what we
actually observed was most probable. Notice that this rule treats
$\boldsymbol{\theta}$ as an unknown constant rather than a random variable: it
assigns probabilities to data sets, never to parameter values. That
distinction will matter when we introduce priors in [MAP Estimation and Regularization](#subsec_mdl-map).

#### The Coin <a id="the-coin" name="the-coin"></a>

A biased coin is the simplest model on which we can work the principle all the
way through. Its single parameter is the probability $\theta$ of heads. In
[Section 36.3](#sec_mdl-distributions) we called this number $p$; now that it is an
unknown to be estimated, we write $\theta$. Because the flips are independent,
their probabilities multiply, so a specific sequence with $n_H$ heads and
$n_T$ tails has probability

$$
P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}.
$$

<p align="right">(36.6.2)</p>

<a id="eq_mdl-coin-like" name="eq_mdl-coin-like"></a>

Viewed as a function of $\theta$, this expression is the likelihood. For our
thirteen-flip sequence HHHTHTTHHHHHT, with $n_H=9$ heads and $n_T=4$ tails, it
is $\theta^9(1-\theta)^4$. A fair coin assigns this sequence probability
$2^{-13}\approx 1.2\times10^{-4}$, whereas a coin with $\theta=9/13$ assigns
it $3.3\times10^{-4}$, about $2.7$ times as much.

To locate the maximum, we take the logarithm first. Because the logarithm is
strictly increasing, it leaves the location of the maximum unchanged while
turning the product into a sum that is effortless to differentiate. Setting
the derivative to zero gives

$$
\frac{d}{d\theta}\Big[9\log\theta + 4\log(1-\theta)\Big]
  = \frac{9}{\theta} - \frac{4}{1-\theta} = 0
  \quad\Longrightarrow\quad 9(1-\theta) = 4\theta
  \quad\Longrightarrow\quad \hat\theta = \frac{9}{13}.
$$

The endpoints $\theta=0$ and $\theta=1$ assign probability zero to any
sequence containing both heads and tails, so the maximum must lie in the
interior $(0,1)$, and this stationary point is indeed the global maximizer.
Repeating the same calculation for the general likelihood
[Eq. 36.6.2](#eq_mdl-coin-like) yields

$$
\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0
\quad\Longrightarrow\quad
\hat\theta = \frac{n_H}{n_H+n_T}.
$$

The MLE of a coin's bias is simply the observed frequency of heads, just as
intuition demands. Look closely at the derivative, however: encoding each flip
as $x\in\{0,1\}$ (with $x=1$ for heads and $x=0$ for tails), the derivative is
a sum of one term per flip, $x/\theta-(1-x)/(1-\theta)$. Each term is the
gradient of a single observation's log-probability, and it will take center
stage when we measure the accuracy of $\hat\theta$.

Now suppose the same frequency had come from ten times as many flips, $90$
heads in $130$. The point estimate cannot change, since it depends only on the
ratio. What changes is how sharply the data single it out. Below, we plot both
likelihoods, dividing each by its maximum so that the two curves share a
single vertical axis.

<a id="maximum-likelihood-a-concrete-example" name="maximum-likelihood-a-concrete-example"></a>

```python
theta = np.linspace(0.001, 0.999, 999)

def likelihood(theta, n_H, n_T):  # divided by its maximum
    lik = theta**n_H * (1 - theta)**n_T
    return lik / lik.max()

d2l.plot(theta, [likelihood(theta, 9, 4), likelihood(theta, 90, 40)], 'theta',
         'likelihood / max', legend=['9 of 13', '90 of 130'])
```

Both curves peak at $9/13\approx 0.69$, but the second is about three times
narrower. Later in this section we will turn the width of this peak into a
precise error bar.

#### The Negative Log-Likelihood <a id="subsec_mdl-nll" name="subsec_mdl-nll"></a>

The coin gave us a closed-form answer. A model with millions of parameters has
none, so we must optimize numerically, and in floating-point arithmetic the
raw likelihood is unusable. With $n$ independent data points, it is a product
of $n$ probabilities,

$$
P(X\mid\boldsymbol{\theta}) = \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}),
$$

each lying in $[0,1]$. A billion factors near $1/2$ multiply to roughly
$(1/2)^{10^9}$, which underflows to zero in every floating-point format long
before we can compute a gradient.

Taking the logarithm turns that product into a sum that stays comfortably in
range:

$$
\log\!\big((1/2)^{10^9}\big) = 10^9 \cdot \log(1/2) \approx -6.93\times10^{8}.
$$

Maximizing the likelihood is therefore equivalent to maximizing the
*log-likelihood* $\log P(X\mid\boldsymbol{\theta})$. Because optimization
routines are written to minimize losses rather than maximize objectives, we
flip the sign and define the **negative log-likelihood** (NLL):

$$
\ell(\boldsymbol{\theta}) = -\log P(X\mid\boldsymbol{\theta})
  = -\sum_{i=1}^n \log p(x_i\mid\boldsymbol{\theta}).
$$

<p align="right">(36.6.3)</p>

<a id="eq_mdl-nll" name="eq_mdl-nll"></a>

The NLL is a sum of one term per observation, measuring the surprise of the
model at each data point. For the coin it reads
$\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$, and nothing
stops us from minimizing it by gradient descent as if no closed form existed.
Below, we run gradient descent on nearly nine million flips and compare the
result with $n_H/(n_H+n_T)$.

<a id="maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood" name="maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood"></a>

```python
n_H = 8675309
n_T = 256245
theta = torch.tensor(0.5, requires_grad=True)
lr = 1e-9
for _ in range(100):
    loss = -(n_H * torch.log(theta) + n_T * torch.log(1 - theta))
    loss.backward()
    with torch.no_grad():
        theta -= lr * theta.grad
    theta.grad.zero_()
theta, n_H / (n_H + n_T)
```

Gradient descent lands on $0.9713$, matching the observed frequency to all
printed digits. The learning rate $10^{-9}$ looks tiny, and summing the loss
forces it on us: the gradient of a loss summed over nearly nine million flips
carries a factor of $n$, so the largest stable step size shrinks in proportion
([The Quadratic Model and the Condition Number](32_chapter_mdl-optimization.md#subsec_mdl-quadratic-model)). This is why minibatch losses throughout
this book average over examples rather than summing them.

Taking the logarithm also gives the gradient a clean additive form,

$$
\nabla_{\boldsymbol{\theta}}\, \ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \frac{\nabla_{\boldsymbol{\theta}}\, p(x_i\mid\boldsymbol{\theta})}{p(x_i\mid\boldsymbol{\theta})},
$$

with one independent term per example, whereas applying the product rule
directly to the likelihood would produce $n$ products of $n-1$ factors. As a
result, a random minibatch of examples yields an unbiased estimate of
$\nabla\ell$, which is what makes stochastic gradient descent possible.

### Losses as Negative Log-Likelihoods <a id="losses-as-negative-log-likelihoods" name="losses-as-negative-log-likelihoods"></a>

For the coin, we derived the NLL directly from a probabilistic model. In
earlier chapters, by contrast, we wrote down training losses such as squared
error and cross-entropy directly and used them because they worked. Most of
those standard losses turn out to be negative log-likelihoods in disguise,
which means that choosing a loss function amounts to choosing a probabilistic
model of the data.

#### Cross-Entropy and the Entropy Floor <a id="subsec_mdl-nll-crossentropy" name="subsec_mdl-nll-crossentropy"></a>

A classifier's training loss is an average NLL, and its training curve often
levels off at a positive value rather than reaching zero. To understand what
that value represents and how low it can possibly go, let us rewrite the
average NLL as a sum over distinct outcomes rather than over individual
examples. Let $\hat p_{\textrm{data}}$ be the *empirical distribution* of the
sample: an outcome $x$ that appears $n_x$ times among the $n$ observations
receives probability $\hat p_{\textrm{data}}(x) = n_x/n$, its observed
frequency. For our coin sequence, $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$
and $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$.

We now regroup the sum over data points into a sum over *distinct outcomes*,
pooling all observations with $x_i = x$. On the coin, the nine heads pool
into nine copies of $\log p_{\boldsymbol{\theta}}(\textrm{H})$, so heads
enters the average with weight $9/13$ and tails with weight $4/13$. In
general,

$$
\begin{aligned}
\frac{1}{n}\,\ell(\boldsymbol{\theta})
  &= -\frac{1}{n}\sum_{i=1}^n \log p_{\boldsymbol{\theta}}(x_i)
  = -\sum_{x} \frac{n_x}{n}\,\log p_{\boldsymbol{\theta}}(x) \\
  &= -\sum_{x} \hat p_{\textrm{data}}(x)\,\log p_{\boldsymbol{\theta}}(x)
  = \textrm{CE}\!\left(\hat p_{\textrm{data}},\, p_{\boldsymbol{\theta}}\right).
\end{aligned}
$$

The right-hand side is the *cross-entropy* from the empirical distribution to
the model, $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$. Because scaling by the
positive constant $1/n$ does not move the minimizer, maximum likelihood for
discrete outcomes is equivalent to minimizing cross-entropy. One line of
regrouping explains why a classification loss carries that name.

How low can this cross-entropy go? It splits cleanly into a piece fixed by
the data and a piece controlled by the model. Recall from
[Maximum Entropy](#subsec_mdl-max-entropy-derivation) that the entropy of a distribution
$p$ on a finite set is $H(p) = -\sum_x p(x)\log p(x)$, its average surprise.
The Kullback--Leibler (KL) divergence
$D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ measures the
average extra surprise of using $q$ when $p$ holds
([Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory) develops both in full). Throughout, we
use natural logarithms, so all three quantities are measured in *nats*. Adding
and subtracting $\sum_x p(x)\log p(x)$ gives

$$
\textrm{CE}(p, q) = -\sum_x p(x)\log q(x)
  = -\sum_x p(x)\log p(x) + \sum_x p(x)\log\frac{p(x)}{q(x)}
  = H(p) + D_{\textrm{KL}}(p\,\|\,q).
$$

Notice that the entropy depends on $p$ alone; only the KL divergence depends
on the model $q$. By Gibbs' inequality ([Maximum Entropy](#subsec_mdl-max-entropy-derivation)), the
KL divergence is never negative and vanishes only when $q=p$.

Setting $p=\hat p_{\textrm{data}}$ and $q=p_{\boldsymbol{\theta}}$, we see
that the training loss can never drop below the entropy of the observed
frequencies, and it touches that floor only if the model family can reproduce
those frequencies exactly. All that training can reduce is the KL divergence
from the empirical frequencies to the model. For our coin, the floor is
$H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nats. A fair-coin model has cross-entropy $\log 2 = 0.693$ nats,
leaving a KL gap of $0.076$ nats; a model with $\theta=0.9$ leaves a gap of
$0.164$ nats. [Figure: Per-flip cross-entropy for the coin data ($9$ heads and $4$ tails) as…](#fig_mdl-mle-kl) plots the entire curve.

![Per-flip cross-entropy for the coin data ($9$ heads and $4$ tails) as a function of the model bias $\theta$. The loss never falls below the entropy of the observed frequencies, $0.617$ nats (dashed line), touches that floor at the MLE $9/13$, and exceeds it at any other $\theta$ by the KL divergence from the data frequencies to the model (orange): $0.076$ nats at $\theta=1/2$ and $0.164$ nats at $\theta=0.9$.](img/mdl-prob-mle-kl.svg)

<a id="fig_mdl-mle-kl" name="fig_mdl-mle-kl"></a>

The same identity applies to a classifier. A classifier models
$p_{\boldsymbol{\theta}}(y\mid\mathbf x)$, and its average NLL averages
$-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ over the training set.
Grouping examples by their input recovers the cross-entropy decomposition at
each distinct input, with the empirical label frequencies at that input
playing the role of $\hat p_{\textrm{data}}$ (Exercise
[The cross-entropy floor](#ex_mdl-maximum-likelihood-cross-entropy-floor)). For one-hot labels
and a softmax output, this average NLL is precisely the softmax cross-entropy
loss of [Section 3.1](08_chapter_linear-classification.md#sec_softmax). In a typical data set, every training input
appears only once, so the empirical label distribution at each input is
one-hot and the training-loss floor is zero regardless of how noisy the labels
are. The irreducible floor that practitioners encounter appears on held-out
data, where the expected loss cannot fall below the conditional entropy of the
labels given the inputs ([The Irreducible Loss](34_chapter_mdl-information-theory.md#subsec_mdl-irreducible-loss)).

A language model is the same classifier with a very large set of labels: the
input is the text so far, the label is the next token, and training minimizes
the average NLL per token. It is usually reported through its exponential, the
*perplexity* ([Perplexity and Smoothing](13_chapter_recurrent-neural-networks.md#subsec_perplexity)), which is the number of equally
likely tokens that would cause the same average surprise. Here the held-out
floor is far from zero. Most sentences can continue in many reasonable ways,
so the conditional entropy of the next token is large, and no model, however
big, can push its held-out loss below it.

#### Densities <a id="subsec_mdl-mle-densities" name="subsec_mdl-mle-densities"></a>

For continuous data, defining the likelihood takes one extra step. The
probability of observing any single exact real number is zero, so taken
literally the likelihood would be $0$ for every $\boldsymbol{\theta}$ and
could not distinguish one parameter setting from another. Instead, we ask for
each observation to match only within a small tolerance $\epsilon$, and then
note that $\epsilon$ drops out of the optimization.

For i.i.d. observations $x_1,\ldots,x_n$ with density
$p(x\mid\boldsymbol{\theta})$, the probability that every $X_i$ falls in an
interval of width $\epsilon$ around $x_i$ is, to first order in $\epsilon$,

$$
P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i \mid \boldsymbol{\theta}\big)
  \approx \epsilon^n \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}).
$$

Taking the negative logarithm gives

$$
-\log P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i\mid\boldsymbol{\theta}\big)
  \approx -n\log\epsilon - \sum_{i} \log p(x_i\mid\boldsymbol{\theta}).
$$

The tolerance $\epsilon$ enters only through the additive constant
$-n\log\epsilon$, which does not depend on $\boldsymbol{\theta}$. Requiring
four digits of precision or four hundred shifts that constant without moving
the minimizer, so we drop it and minimize
$-\sum_i \log p(x_i\mid\boldsymbol{\theta})$, just as in the discrete case.
Keep in mind that a density value is not itself a probability: only the
product $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ approximates a probability,
so $p$ carries the inverse units of $x$ and can exceed $1$.

The population form of the cross-entropy identity carries over directly to
continuous data. The average negative log-density on the sample remains our
objective, and its expectation under the true data-generating density
$p_\star$ is

$$
\begin{aligned}
\mathbb{E}_{x\sim p_\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  &= h(p_\star) + D_{\textrm{KL}}(p_\star\,\|\,p_{\boldsymbol{\theta}}), \\
h(p_\star) &= -\int p_\star(x)\log p_\star(x)\,dx,
\end{aligned}
$$

by the same add-and-subtract argument with integrals replacing sums. Because
the *differential entropy* $h(p_\star)$ does not depend on
$\boldsymbol{\theta}$, maximum likelihood at the population level still
minimizes a KL divergence. The finite-sample identity of the discrete case has
no continuous counterpart, since the empirical distribution of $n$ distinct
real numbers is not a density.

#### Gaussian Noise and Squared Error <a id="subsec_mdl-gaussian-mse" name="subsec_mdl-gaussian-mse"></a>

The standard regression loss emerges from the same principle as soon as we
specify a model for noise in the targets.
[Squared Loss and Gaussian Noise](07_chapter_linear-regression.md#subsec_normal_distribution_and_squared_loss) derived this connection
for linear regression, and nothing in that derivation relies on the model
being linear. Suppose each target equals the model's prediction plus Gaussian
noise of *fixed* variance, $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ with
$\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$. Summing the negative
logarithm of the Gaussian density
$(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ over $n$
independent examples gives

$$
-\log \prod_{i=1}^n \mathcal{N}(y_i;\,\hat y_i,\,\sigma^2)
  = \frac{1}{2\sigma^2}\sum_{i=1}^n (y_i-\hat y_i)^2 + \frac{n}{2}\log(2\pi\sigma^2).
$$

<p align="right">(36.6.4)</p>

<a id="eq_mdl-gaussian-nll" name="eq_mdl-gaussian-nll"></a>

Because the variance $\sigma^2$ is fixed, the second term is constant in
$\boldsymbol{\theta}$ and the leading factor $1/(2\sigma^2)$ is a positive
constant. Minimizing this NLL is therefore equivalent to minimizing
$\sum_i (y_i-\hat y_i)^2$: squared-error regression is maximum likelihood
under the assumption of Gaussian residuals. The same recipe connects many
familiar losses, including the four listed below, to the NLL of a conditional
distribution $p(y\mid\mathbf x)$. Each row follows by taking the negative
logarithm of the distribution and dropping constants that do not depend on
$\boldsymbol{\theta}$.

| Noise model $p(y\mid\mathbf x)$ | Negative log-likelihood $-\log p(y\mid\mathbf x)$ | Deep-learning loss |
|----|----|----|
| Gaussian, fixed variance $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | mean squared error (MSE) |
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | binary cross-entropy (BCE) |
| Categorical (one-hot $y$) | $-\sum_k y_k \log \hat p_k$ | softmax cross-entropy |
| Laplace, fixed scale $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | mean absolute error (MAE) |

For all of these losses, choosing a loss function is choosing a noise model.
Not every useful loss arises this way, however: the hinge loss of support
vector machines has no normalizing constant independent of the model's output,
so it is not the NLL of any conditional distribution, even up to an additive
constant (Exercise [Losses that are not likelihoods](#ex_mdl-maximum-likelihood-losses-not-likelihoods)).

The choice of noise model matters the moment an outlier enters the data.
Suppose we fit a single constant $c$ to five sensor readings
$\{1,2,3,4,100\}$, where the last reading comes from a faulty sensor. Under
Gaussian noise we minimize $\tfrac12\sum_i(y_i-c)^2$, whose derivative
$-\sum_i(y_i-c)$ vanishes at the sample mean, $c=22$. Under Laplace noise we
minimize $\sum_i\lvert y_i-c\rvert$, a sum of V-shaped curves whose slope at
$c$ equals the number of readings below $c$ minus the number above. That slope
is negative to the left of the median and positive to the right, so the
minimum sits at the median, $c=3$. Had the fifth reading been $5$, both noise
models would have returned $3$. As [Figure: Fitting a single constant $c$ to the readings $1, 2, 3, 4, 100$](#fig_mdl-mle-gauss-laplace)
illustrates, the faulty reading drags the Gaussian fit all the way to $22$
while leaving the Laplace fit untouched.

![Fitting a single constant $c$ to the readings $1, 2, 3, 4, 100$. (a) Per-example negative log-likelihood as a function of the residual: quadratic for Gaussian noise, V-shaped for Laplace noise. (b) The summed squared loss forms a parabola whose minimum, the mean $22$, is pulled far toward the outlier. (c) The summed absolute loss has a kink at every reading (black ticks) and reaches its minimum at the median $3$; every point pulls on $c$ with one unit of slope, no matter how far away it lies.](img/mdl-prob-mle-gauss-laplace.svg)

<a id="fig_mdl-mle-gauss-laplace" name="fig_mdl-mle-gauss-laplace"></a>

### Accuracy of the Maximum Likelihood Estimate <a id="subsec_mdl-mle-estimator-theory" name="subsec_mdl-mle-estimator-theory"></a>

We can now return to our opening question: how sure should we be about $9/13$?
For a sample proportion, [Section 36.5](#sec_mdl-statistics) gave the standard error
$\sqrt{\hat\theta(1-\hat\theta)/n}$, which estimates the standard deviation of
$\hat\theta$ across repeated samples. In a general model, however, the MLE is
not a simple sample average, so we need a general way to read an error bar
directly off the loss. Two ingredients do the job: the per-example gradient we
met for the coin, and the curvature of the NLL.

#### The Score and Fisher Information <a id="the-score-and-fisher-information" name="the-score-and-fisher-information"></a>

The **score** of a single observation is the gradient of its log-probability
with respect to the parameters,

$$
s(x;\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta}).
$$

This generalizes the coin's per-flip gradient to any probabilistic model, and
the equation $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ is the
first-order optimality condition that locates the MLE.

A remarkable property of the score is that, at the true parameter, its
expected value is zero. To see why, differentiate the normalization condition
$\int p(x\mid\boldsymbol{\theta})\,dx = 1$ under the integral sign:

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int p(x\mid\boldsymbol{\theta})\,dx
  = \int \nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int s(x;\boldsymbol{\theta})\, p(x\mid\boldsymbol{\theta})\,dx
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big],
\end{aligned}
$$

where the third equality uses the log-derivative identity
$\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$.
In words, averaged over data drawn from the model, the gradient of the
log-likelihood vanishes at the parameter that generated the data. Because the
score has mean zero, its covariance matrix equals its second moment. That
covariance is the **Fisher information** (Fisher, 1925),

$$
\begin{aligned}
I(\boldsymbol{\theta}) &= \textrm{Var}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big]
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,s(x;\boldsymbol{\theta})^\top\,\big] \\
  &= -\,\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big].
\end{aligned}
$$

<p align="right">(36.6.5)</p>

<a id="eq_mdl-fisher" name="eq_mdl-fisher"></a>

The middle equality reflects the mean-zero property. The last equality is the
*information identity*: the variance of the score equals the expected
curvature of the NLL. It follows by differentiating
$\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ once more, again moving the
derivative inside the integral. The product rule splits the derivative into
two terms,

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int s(x;\boldsymbol{\theta})\,p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int \nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\; p(x\mid\boldsymbol{\theta})\,dx
  + \int s(x;\boldsymbol{\theta})\,\big(\nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\big)^\top dx.
\end{aligned}
$$

Substituting $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ in the second integral
turns it into $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$, leaving

$$
\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big]
  + \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s\,s^\top\,\big] = \mathbf 0,
$$

which rearranges directly to the last equality of [Eq. 36.6.5](#eq_mdl-fisher).
Intuitively, a sharply curved NLL pins the parameter down tightly, whereas a
flat one leaves it loosely determined. The Fisher information measures the
curvature of a single observation's NLL, averaged over data drawn from the
model.

Both derivations moved a derivative inside an integral without comment. The
results that follow rest on a short list of *regularity conditions*, which we
collect once here:

- the density is twice continuously differentiable in $\boldsymbol{\theta}$;
- its support, the set of $x$ with $p(x\mid\boldsymbol{\theta})>0$, does not
  depend on $\boldsymbol{\theta}$;
- differentiation and integration may be interchanged (the tool of
  [Section 34.7](31_chapter_mdl-calculus.md#sec_mdl-expectation-gradients)), which justifies the second
  equality in each derivation above and is the step a moving support would
  break;
- the true parameter lies in the interior of the parameter space;
- the Fisher information is finite and nonsingular.

Exercises [Symmetries of a ReLU network](#ex_mdl-maximum-likelihood-relu-symmetries) and
[Exercise: A support that moves](#ex_mdl-maximum-likelihood-moving-support) show concretely what breaks
when the Fisher information is singular or when the support moves with the
parameter.

Let us compute $I(\theta)$ on three models of increasing richness. First, for
the coin, a single flip $x\in\{0,1\}$ has log-likelihood
$\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, so its score and
second derivative are

$$
s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta},
\qquad
\frac{d}{d\theta}\, s(x;\theta) = -\frac{x}{\theta^2} - \frac{1-x}{(1-\theta)^2}.
$$

Taking $-\mathbb{E}[\,\cdot\,]$ with $\mathbb{E}[x]=\theta$ gives the per-flip
Fisher information and its inverse divided by $n$,

$$
I(\theta) = \frac{1}{\theta} + \frac{1}{1-\theta} = \frac{1}{\theta(1-\theta)},
\qquad
\frac{I(\theta)^{-1}}{n} = \frac{\theta(1-\theta)}{n}.
$$

<p align="right">(36.6.6)</p>

<a id="eq_mdl-coin-fisher" name="eq_mdl-coin-fisher"></a>

Notice that the per-flip information is smallest at $\theta = 1/2$: a fair
coin is the hardest to pin down, because each flip carries the least
information about the bias.

Next, a two-parameter model illustrates the matrix form. For a Gaussian with
mean $\mu$ and standard deviation $\sigma$, the NLL of one observation is
$\log\sigma + (x-\mu)^2/(2\sigma^2)$ up to a constant. Its second derivative
with respect to $\mu$ is $1/\sigma^2$, while its second derivative with
respect to $\sigma$ is $-1/\sigma^2+3(x-\mu)^2/\sigma^4$, which has
expectation $2/\sigma^2$. The mixed derivative $2(x-\mu)/\sigma^3$ has
expectation zero, so the off-diagonal entries vanish and
$I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$. The NLL curves
twice as sharply in $\sigma$ as in $\mu$, meaning the data pin down the scale
more tightly than the mean. [Figure: Negative log-likelihood of a Gaussian's parameters $(\mu,\sigma)$ for…](#fig_mdl-prob-mle-fisher) shows this bowl
for $30$ draws.

![Negative log-likelihood of a Gaussian's parameters $(\mu,\sigma)$ for $n=30$ draws from $\mathcal{N}(1, 1.5^2)$, with the MLE marked by the dot. The dashed ellipse shows $I(\hat\mu,\hat\sigma)^{-1}/n$: it closely traces the innermost contour, where the NLL sits one half above its minimum, and it is wider along $\mu$ than along $\sigma$.](img/mdl-prob-mle-fisher.svg)

<a id="fig_mdl-prob-mle-fisher" name="fig_mdl-prob-mle-fisher"></a>

For both the coin and the Gaussian, the MLE is a sample average, so we could
have worked out its spread without Fisher information. A model whose MLE is
not an average shows what the theory adds. The *Cauchy location
model* has density

$$
p(x\mid\theta) = \frac{1}{\pi\big(1+(x-\theta)^2\big)},
$$

a symmetric bell centered at $\theta$ whose tails are so heavy that, as
[Section 36.1](#sec_mdl-random_variables) showed, its mean does not exist. Writing
$u = x-\theta$, the score is $s = 2u/(1+u^2)$ and its derivative is
$\partial_\theta s = -2(1-u^2)/(1+u^2)^2$. We can find the Fisher information
at sight by a trigonometric substitution: let $u=\tan\varphi$. Since
$d\varphi = du/(1+u^2)$, the angle $\varphi$ of a standard Cauchy variable is
uniform on $(-\pi/2,\pi/2)$, and

$$
s = \frac{2\tan\varphi}{1+\tan^2\varphi} = \sin 2\varphi,
\qquad\textrm{so}\qquad
I = \mathbb{E}\big[\sin^2 2\varphi\big] = \frac12 .
$$

Each Cauchy observation therefore carries half a unit of information about its
center, the same as a Gaussian observation with $\sigma^2=2$. Notice also that
the score never exceeds $1$ in magnitude and decays to zero for far-away
points, which is why extreme outliers barely budge the MLE.

Even when no closed-form trick exists, automatic differentiation computes both
forms of $I$ directly. The cell below draws $10{,}000$ Cauchy observations at
$\theta^\star=0$ and prints the mean score, the variance of the score, and
minus the mean curvature. Using the uniform-angle representation, the Monte
Carlo standard errors of these three estimates are about $0.007$, $0.004$, and
$0.008$.

<a id="maximum-likelihood-fisher-information" name="maximum-likelihood-fisher-information"></a>

```python
def log_p(theta, x):  # log density of the Cauchy location model
    return -torch.log1p((x - theta)**2) - np.log(np.pi)

x = torch.tensor(np.random.default_rng().standard_cauchy(10_000),
                 dtype=torch.float32)  # theta* = 0
score = torch.func.vmap(torch.func.grad(log_p), in_dims=(None, 0))
curv = torch.func.vmap(torch.func.grad(torch.func.grad(log_p)),
                       in_dims=(None, 0))
s, h = score(torch.tensor(0.0), x), curv(torch.tensor(0.0), x)
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

`torch.func.grad` differentiates the log-density of one observation, and
`vmap` maps it over all $10{,}000$ observations; applying `grad` twice gives
the curvature.

The three sample estimates land within two or three standard errors of their
theoretical values $0$, $0.5$, and $0.5$.

#### The Error Bar of the Coin <a id="subsec_mdl-coin-error-bar" name="subsec_mdl-coin-error-bar"></a>

The Fisher information gives us the error bar for $9/13$ that we asked for at
the start of the section. In the next subsection we will show that, for large
$n$, the MLE has variance approximately $1/\big(nI(\theta)\big)$. Taking that
result on trust for a moment, we can apply it right away. For the coin,
$1/(nI)=\theta(1-\theta)/n$ by [Eq. 36.6.6](#eq_mdl-coin-fisher), and plugging in
$\hat\theta$ for the unknown $\theta$ yields the estimated standard error

$$
\widehat{\textrm{se}} = \sqrt{\frac{\hat\theta(1-\hat\theta)}{n}}
  = \sqrt{\frac{(9/13)(4/13)}{13}} = 0.128.
$$

Thus $\hat\theta = 0.69 \pm 0.13$. The approximate $95\%$ confidence interval
$\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ comfortably contains
$1/2$, so thirteen flips cannot distinguish this coin from a fair one. Pinning
$\theta$ down to $\pm0.05$ at $95\%$ confidence would require roughly
$1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$
flips.

Crucially, the exact same number comes straight out of the loss itself. The
second derivative of the coin's NLL evaluated at $\hat\theta$ is

$$
\ell''(\hat\theta) = \frac{n_H}{\hat\theta^2} + \frac{n_T}{(1-\hat\theta)^2}
  = \frac{9}{(9/13)^2} + \frac{4}{(4/13)^2} = 61.0,
$$

and $1/\sqrt{61.0} = 0.128$. For the coin, this agreement is exact: since
$n_H=n\hat\theta$ and $n_T=n(1-\hat\theta)$, the observed curvature equals
$n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$. For any model that
satisfies our regularity conditions, the same relationship holds approximately
at large $n$. After fitting a model, we can compute the curvature of the NLL
at its minimum (its Hessian) and take one over its square root as the error bar.
For a vector of parameters, the individual error bars are the square roots of
the diagonal entries of the inverse Hessian. A deep neural network violates
these regularity conditions, and [Limits of the Theory](#subsec_mdl-mle-limits) explains what
survives of this recipe there. Curvature also explains the likelihood plot at
the opening of the section: ten times the data multiplies the curvature by ten
and narrows the peak by $\sqrt{10}\approx 3.2$.

#### Consistency and Asymptotic Normality <a id="consistency-and-asymptotic-normality" name="consistency-and-asymptotic-normality"></a>

Why is the variance of the MLE approximately $1/(nI)$? To answer that, we
first need assurance that the MLE heads toward the right value at all, and
then a description of how it fluctuates around that target. Three tools from
earlier sections do the work. From [Section 36.5](#sec_mdl-statistics) we use
consistency ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$)
and the weak law of large numbers. From
[Section 36.3](#sec_mdl-distributions) we use the central limit theorem, which states
that a sum of $n$ i.i.d. mean-zero terms with variance $v$, divided by
$\sqrt n$, converges in distribution ($\xrightarrow{d}$) to $\mathcal N(0,v)$.

The cross-entropy identity of [Cross-Entropy and the Entropy Floor](#subsec_mdl-nll-crossentropy) explains
why the MLE approaches the true parameter. Suppose the data are drawn from the
model with true parameter $\boldsymbol{\theta}^\star$. Because the average NLL
is an average of i.i.d. terms, the law of large numbers implies that it
converges to the population NLL,

$$
\mathbb{E}_{\boldsymbol{\theta}^\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  = H(p_{\boldsymbol{\theta}^\star})
  + D_{\textrm{KL}}\big(p_{\boldsymbol{\theta}^\star}\,\|\,p_{\boldsymbol{\theta}}\big),
$$

with differential entropy $h$ replacing $H$ for continuous densities
([Densities](#subsec_mdl-mle-densities)). By Gibbs' inequality
([Maximum Entropy](#subsec_mdl-max-entropy-derivation)), this objective attains its minimum where the
KL divergence vanishes, namely at $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$.
That minimizer is unique if the model is **identifiable**, meaning distinct
parameter vectors always define distinct distributions. Neural networks are
not identifiable: permuting the hidden units of a layer along with their
incoming and outgoing weights changes the parameter vector without changing
the function computed. For such models, consistency is a statement about the
fitted distribution, or about the equivalence class of parameters producing
it, rather than about a single parameter vector.

We state the consistency guarantee without proof (Wasserman, 2013). The
MLE is consistent when four conditions hold: the data are i.i.d. from
$p_{\boldsymbol{\theta}^\star}$; the model is identifiable; the population
optimum is well separated, so no $\boldsymbol{\theta}$ far from
$\boldsymbol{\theta}^\star$ comes arbitrarily close to the optimal value (on a
compact parameter set with a continuous objective, uniqueness suffices); and
the average NLL converges to the population NLL uniformly in
$\boldsymbol{\theta}$. Uniformity is the subtle requirement that is easy to
overlook: the law of large numbers guarantees convergence at each fixed
$\boldsymbol{\theta}$, and pointwise convergence alone does not force the
minimizers to converge. For the coin, of course, no theorem is needed:
$\hat\theta = n_H/n\to\theta^\star$ directly by the law of large numbers.

Consistency tells us where $\hat{\boldsymbol{\theta}}$ lands. To get an error
bar, we need the size and shape of its fluctuations around
$\boldsymbol{\theta}^\star$. For a scalar parameter $\theta$, the derivation
takes three short steps, and its one clever idea is to Taylor-expand the
first-order optimality condition rather than the NLL itself. Write
$S_n(\theta)=\sum_i s(x_i;\theta)$ for the total score.

**I.** By definition, the MLE solves $S_n(\hat\theta)=0$. Expanding
$S_n(\hat\theta)$ to first order around $\theta^\star$ gives

$$
0 = S_n(\hat\theta) \approx S_n(\theta^\star) + S_n'(\theta^\star)\,(\hat\theta-\theta^\star).
$$

**II.** Solving for the estimation error and multiplying by $\sqrt n$ writes
it as a ratio of two averages,

$$
\sqrt n\,(\hat\theta-\theta^\star) \approx
\frac{S_n(\theta^\star)/\sqrt n}{-S_n'(\theta^\star)/n}.
$$

**III.** The numerator is a sum of $n$ i.i.d. scores, each with mean zero and
variance $I(\theta^\star)$, divided by $\sqrt n$; by the central limit theorem
it converges in distribution to $\mathcal N\big(0, I(\theta^\star)\big)$. The
denominator is the average of $n$ i.i.d. terms
$-\partial_\theta s(x_i;\theta^\star)$ whose expectation is $I(\theta^\star)$
by the information identity; by the law of large numbers it converges to
$I(\theta^\star)$. Dividing a Gaussian of variance $I$ by the constant $I$
produces a Gaussian of variance $I/I^2=1/I$.

Notice how cleanly the two forms of Fisher information meet here: the
numerator uses the variance of the score, while the denominator uses the
expected curvature. The information identity makes both equal to the same
number $I$, which is why the final formula is so simple. The vector case
follows the exact same algebra with matrices, yielding the covariance
$I^{-1}II^{-1}=I^{-1}$. A rigorous proof also bounds the Taylor remainder,
which is the role of the integrable curvature bound in the proposition below.

**Proposition (asymptotic normality).** *Under the regularity conditions, the
conditions for consistency above, and a bound
$\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$
with $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ for all
$\boldsymbol{\theta}$ near $\boldsymbol{\theta}^\star$,*

$$
\sqrt{n}\,\big(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\big)
  \;\xrightarrow{d}\; \mathcal{N}\!\big(\mathbf{0},\; I(\boldsymbol{\theta}^\star)^{-1}\big)
$$

<p align="right">(36.6.7)</p>

<a id="eq_mdl-asymptotic-normality" name="eq_mdl-asymptotic-normality"></a>

(Wasserman, 2013). We will not prove this beyond the three steps above,
but it is the central result of the section: the error bar, the efficiency of
the MLE, and the limits of the theory all rest on it. In plain terms, the
estimation error of the MLE is approximately Gaussian, shrinks at the rate
$1/\sqrt n$, and has covariance given by the inverse Fisher information. At
finite $n$ we use the approximation
$\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$,
which is the error bar we applied to the coin. In particular, halving the
error bar requires four times as much data. When the model is misspecified,
the variance and curvature forms of $I$ no longer coincide, and the covariance
becomes the "sandwich" formula of [Limits of the Theory](#subsec_mdl-mle-limits).

To test asymptotic normality in a nontrivial setting, we need a model whose
MLE is not a sample mean, and the Cauchy location model fits the bill. Its
likelihood equation $\sum_i 2u_i/(1+u_i^2)=0$ has no closed-form solution, so
we solve it numerically with **Fisher scoring**, which is Newton's method with
the expected curvature $nI=n/2$ substituted for the observed curvature:

$$
\theta \leftarrow \theta + \frac{S_n(\theta)}{nI} = \theta + \frac{2}{n}\,S_n(\theta).
$$

Replacing the observed curvature by $nI$ is more than a convenience: the
expected curvature is always positive, whereas the observed curvature of a
Cauchy NLL can turn negative away from the minimum, causing a plain Newton
step to head uphill. We initialize each run at the sample median, which is
already close to the solution, and fit $4{,}000$ data sets of $n=100$
observations at $\theta^\star=0$ using ten scoring steps each. If the
asymptotic approximation is already accurate at $n=100$, the histogram of
$\sqrt n\,\hat\theta$ should match $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

<a id="mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works" name="mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works"></a>

```python
reps, n = 4000, 100
x = np.random.default_rng().standard_cauchy((reps, n))  # theta* = 0
theta = np.median(x, axis=1)
for _ in range(10):  # Fisher scoring: theta += S_n / (n I) with I = 1/2
    u = x - theta[:, None]
    theta += (2 / n) * (2 * u / (1 + u**2)).sum(axis=1)
z = np.sqrt(n) * theta  # sqrt(n) (theta_hat - theta*)
hist, edges = np.histogram(z, bins=40, range=(-5, 5), density=True)
grid = np.linspace(-5, 5, 201)
d2l.plot([(edges[:-1] + edges[1:]) / 2, grid],
         [hist, np.exp(-grid**2 / 4) / np.sqrt(4 * np.pi)],
         'sqrt(n) * theta_hat', 'density', legend=['4,000 data sets', 'N(0, 2)'])
print(f'standard deviation of sqrt(n) * theta_hat: {z.std():.2f}')
```

The histogram tracks the predicted curve in center, width, and height. Across
runs, the standard deviation of $\sqrt n\,\hat\theta$ lands between roughly
$1.40$ and $1.47$, close to the asymptotic limit $\sqrt2\approx 1.41$; at
$n=100$ the variance still sits a few percent above its limiting value.

#### The Cramér--Rao Bound <a id="subsec_mdl-cramer-rao" name="subsec_mdl-cramer-rao"></a>

Is a variance of $1/(nI)$ good, or could a cleverer estimator beat it? As it
turns out, the Fisher information also sets a hard floor that no estimator
which is right on average can break through. Recall from
[Section 36.5](#sec_mdl-statistics) that an estimator $\tilde\theta$ is *unbiased* if
$\mathbb{E}_\theta[\tilde\theta]=\theta$ for every $\theta$.

**Proposition (Cramér--Rao bound).** *Under the regularity conditions, any
unbiased estimator $\tilde\theta$ of a scalar parameter from $n$ i.i.d.
observations satisfies*

$$
\textrm{Var}\big(\tilde\theta\big) \;\ge\; \frac{1}{n\,I(\theta)}
$$

<p align="right">(36.6.8)</p>

<a id="eq_mdl-cramer-rao" name="eq_mdl-cramer-rao"></a>

(Cramer, 1946; Radhakrishna-Rao, 1945). In other words, no unbiased
estimator can be more precise than the curvature of the likelihood permits.
The proof takes just three lines, and its single idea is to correlate the
estimator with the score.

**Proof.** Let $S_n=\partial_\theta\log P(X\mid\theta)$ be the score of the
entire data set, a sum of $n$ independent per-example scores; it has mean zero
and variance $nI(\theta)$. Unbiasedness states that
$\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$. Differentiating both sides
under the integral sign and substituting $\partial_\theta P = P\,S_n$ yields

$$
1 = \int \tilde\theta(X)\,S_n\,P(X\mid\theta)\,dX
  = \mathbb{E}\big[\tilde\theta\,S_n\big]
  = \textrm{Cov}\big(\tilde\theta,\,S_n\big),
$$

where the last equality uses $\mathbb{E}[S_n]=0$. Applying the
Cauchy--Schwarz inequality for covariances gives
$1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$.
$\blacksquare$

Unbiasedness enters through the "$1$" on the left-hand side, while fixed
support enters when we differentiate under the integral sign; Exercise
[A support that moves](#ex_mdl-maximum-likelihood-moving-support) exhibits an unbiased
estimator that beats the bound when the support moves with $\theta$. For a
vector parameter, the bound generalizes to
$\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$
in the positive semidefinite order.

The MLE's limiting variance [Eq. 36.6.7](#eq_mdl-asymptotic-normality) matches this
floor exactly, making the MLE *asymptotically efficient*: in the large-sample
limit, no unbiased estimator achieves smaller variance. For the coin, the
floor is attained at every finite $n$, not merely in the limit, because
$n_H/n$ is an unbiased sample mean with variance $\theta(1-\theta)/n = 1/(nI)$.
In general, however, the MLE reaches the floor only as $n\to\infty$. At finite
$n$ it can be biased, in which case the bound does not apply to it, as we will
see next for the Gaussian variance.

How much does asymptotic efficiency matter in practice? On the Cauchy location
model, the sample median is a natural competitor and the sample mean is the
naive one; by symmetry, both the MLE and the median are unbiased. The
Cramér--Rao floor for $n$ times the variance is $1/I=2$, whereas the
asymptotic theory of the median predicts $\pi^2/4\approx 2.47$. Before reading
the output below, pause to guess what the sample mean will do. The cell reuses
our $4{,}000$ data sets.

<a id="mdl-maximum-likelihood-the-cram-r-rao-bound" name="mdl-maximum-likelihood-the-cram-r-rao-bound"></a>

```python
print(f'n Var(MLE) = {n * theta.var():.2f}, '
      f'n Var(median) = {n * np.median(x, axis=1).var():.2f}, '
      f'n Var(mean) = {n * x.mean(axis=1).var():.3g}')
```

The MLE lands between roughly $1.9$ and $2.2$, right near the floor of $2$,
while the median sits near $2.5$; the MLE achieves the same error bar with
about $20\%$ fewer observations. The sample mean, meanwhile, exhibits an
enormous variance that fluctuates wildly from run to run: the average of $n$
independent Cauchy variables is still Cauchy, so averaging never helps at all.

#### Limits of the Theory <a id="subsec_mdl-mle-limits" name="subsec_mdl-mle-limits"></a>

The guarantees above hold under the stated regularity conditions and in the
limit $n\to\infty$. Each of the first four cases below breaks one of those
conditions and is worked out in the exercises. The fifth case, a misspecified
model, is the regime every deep-learning practitioner lives in, so we examine
it here.

- *Finite-sample bias.* The MLE of a Gaussian's variance divides the sum of
  squared residuals by $n$, underestimating $\sigma^2$ on average by the
  factor $(n-1)/n$ ([Section 36.5](#sec_mdl-statistics)). The MLE is optimal in the
  limit, not unbiased at every $n$.
- *The boundary.* When a true parameter sits near the edge of its range, such
  as a coin with bias $0.95$, the Gaussian approximation needs far more data
  to become accurate: what governs it is the expected count of the rare
  outcome, not $n$ alone. On the boundary itself, the MLE may not even exist
  (Exercise [Boundaries: separable data and rare outcomes](#ex_mdl-maximum-likelihood-small-samples-boundary)).
- *A support that moves with the parameter.* For the uniform distribution on
  $[0,\theta]$, the MLE is $\max_i x_i$. Its error shrinks at rate $1/n$
  rather than $1/\sqrt n$, and an unbiased rescaling beats the Cramér--Rao
  floor (Exercise [A support that moves](#ex_mdl-maximum-likelihood-moving-support)).
- *Singular information.* The rescaling symmetry of a ReLU network gives the
  Fisher matrix $I$ a null vector, so $I^{-1}$ does not exist (Exercise
  [Symmetries of a ReLU network](#ex_mdl-maximum-likelihood-relu-symmetries)).

*Misspecification.* When no member $p_{\boldsymbol{\theta}}$ of the model
family matches the true data-generating distribution, the MLE converges to the
parameter that minimizes the KL divergence to the truth (White, 1982).
The expected score still vanishes at that limit, but the variance of the
score, $B$, and the expected curvature of the NLL, $A$, no longer agree.
Step III of our derivation then yields variance $B/A^2$ instead of $1/I$, or
in matrix form the *sandwich* covariance
$\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ (Exercise
[Misspecification and the sandwich](#ex_mdl-maximum-likelihood-sandwich)). Consider, for example, fitting a
Poisson model with rate $\lambda$ to overdispersed counts that have mean $m$
and variance $m+m^2/\alpha$. Because the Poisson MLE is the sample mean, it
still recovers $m$, with true variance $(m+m^2/\alpha)/n$. Yet the Poisson
model's Fisher information $I=1/\lambda$ predicts variance $m/n$, which is too
small by the factor $1+m/\alpha$, which is $3$ when $m=4$ and $\alpha=2$.

A deep neural network is both misspecified and non-identifiable, so we cannot
attach classical error bars to individual weights. What the theory still
supports are statements about the fitted predictive distribution, which
parameter symmetries leave unchanged. The Fisher matrix itself will reappear
twice later in this book: as the local curvature (Hessian) of the KL
divergence between neighboring distributions in a parametric family
([Section 37.3](34_chapter_mdl-information-theory.md#sec_mdl-divergences-distances)), and as the preconditioner used by
natural-gradient optimization ([Section 35.5](32_chapter_mdl-optimization.md#sec_mdl-adaptive-stochastic-methods)).

### MAP Estimation and Regularization <a id="subsec_mdl-map" name="subsec_mdl-map"></a>

Thirteen flips gave us a sensible estimate; three flips can break maximum
likelihood completely. Suppose three flips come up HHH. The MLE is
$\hat\theta=3/3=1$, which assigns probability zero to tails, so the very first
tail we observe later incurs an infinite NLL. Any count-based classifier that
encounters a feature-class combination it never saw during training faces the
exact same pathology. Nobody who has ever handled a coin believes that three
heads prove tails is impossible. We need a principled way to express, before
seeing any data, that coins are rarely completely one-sided.

A probability distribution over the parameters captures such prior knowledge.
Maximum likelihood had no room for it, because it placed probabilities only on
data sets. Introducing a **prior** $p(\boldsymbol{\theta})$, Bayes' rule
combines the prior with the likelihood to produce a distribution over the
parameters given the observed data:

$$
p(\boldsymbol{\theta}\mid X)
  = \frac{P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})}{P(X)},
\qquad
P(X) = \int P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})\,d\boldsymbol{\theta}.
$$

<p align="right">(36.6.9)</p>

<a id="eq_mdl-bayes-theta" name="eq_mdl-bayes-theta"></a>

The left-hand side is the **posterior**, representing our updated belief after
seeing the data. The denominator is the **evidence**, the marginal probability
of the data averaged over all parameter values; crucially, it does not depend
on $\boldsymbol{\theta}$. The **maximum a posteriori** (MAP) estimate is the
mode (peak) of the posterior. Because the evidence is constant in
$\boldsymbol{\theta}$, maximizing the posterior and taking negative logarithms
gives

$$
\begin{aligned}
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  &= \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}\, P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}) \\
  &= \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\,
    \Big[\underbrace{-\textstyle\sum_i \log p(x_i\mid\boldsymbol{\theta})}_{\textrm{data fit (NLL)}}
       \;\underbrace{-\log p(\boldsymbol{\theta})}_{\textrm{penalty}}\Big].
\end{aligned}
$$

<p align="right">(36.6.10)</p>

<a id="eq_mdl-map" name="eq_mdl-map"></a>

MAP estimation therefore minimizes the familiar NLL plus an additive penalty,
the negative log-prior. A prior that assigns low probability to extreme
parameter values penalizes them, playing the exact role of a regularizer. For
HHH, a prior equivalent to adding one imaginary head and one imaginary tail
(the $\mathrm{Beta}(2,2)$ prior below) yields
$\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. A subsequent tail then costs
$-\log(1/5)=1.6$ nats, a finite surprise rather than an infinite one.

#### Gaussian Prior and Weight Decay <a id="subsec_mdl-gaussian-prior-weight-decay" name="subsec_mdl-gaussian-prior-weight-decay"></a>

Weight decay, the standard regularizer in deep learning, is the MAP penalty of
a Gaussian prior. This holds for weight decay in its $L_2$-penalty form;
the decoupled variant used with Adam ([Decoupled Weight Decay (AdamW)](15_chapter_optimization.md#sec_adamw)) is no longer
exactly a MAP penalty. [Section 2.7](07_chapter_linear-regression.md#sec_weight_decay) derived the correspondence
for linear regression; here we state it in the notation of this section for any model
with Gaussian target noise. Assume each parameter is a priori small and
independent, $\theta_j \sim \mathcal{N}(0,\tau^2)$, where $\tau$ reflects the
typical magnitude we expect. The prior density is proportional to
$\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$, so its
negative logarithm equals $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$ up
to a constant. Combining this with the Gaussian NLL [Eq. 36.6.4](#eq_mdl-gaussian-nll),
the MAP objective [Eq. 36.6.10](#eq_mdl-map) becomes

$$
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  = \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\;
    \frac{1}{2\sigma^2}\sum_{i}(y_i-\hat y_i)^2
      + \frac{1}{2\tau^2}\lVert\boldsymbol{\theta}\rVert_2^2 .
$$

Multiplying through by the positive constant $\sigma^2/n$ leaves the minimizer
unchanged and recovers the weight-decay objective of [Section 2.7](07_chapter_linear-regression.md#sec_weight_decay),

$$
\frac{1}{n}\sum_{i=1}^n \frac12\big(y_i-\hat y_i\big)^2 + \frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert_2^2,
\qquad \lambda = \frac{\sigma^2}{n\tau^2}.
$$

Leaving the bias $b$ unpenalized, as this book usually does, corresponds to a
flat prior on $b$. Notice that the penalty weight $\lambda$ in the averaged
loss shrinks as $1/n$: the prior matters most when data are scarce and fades
away as the sample grows. [Weight Decay and Norm Constraints](32_chapter_mdl-optimization.md#subsec_mdl-weight-decay-duality) interprets
the same penalty equivalently as a constraint on the norm of the weights.

Replacing the Gaussian prior with a *Laplace* prior
$p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$ of
scale $s$ produces the $L_1$ penalty $\lVert\boldsymbol{\theta}\rVert_1/s$,
whose sharp kink at zero encourages exact zeros and thus sparse parameter
vectors. [Figure: Maximum a posteriori balances data against prior](#fig_mdl-prob-map-prior) illustrates this tug-of-war in one
dimension: the NLL pulls toward the MLE, the negative log-prior pulls toward
the prior mean, and the MAP estimate settles in between.

![Maximum a posteriori balances data against prior. The negative log-likelihood (blue) is minimized at the MLE; adding the negative log of a Gaussian prior centered at the prior mean (orange, dashed) produces the MAP objective (green), pulling the minimum from the MLE toward the prior mean. A tighter prior (smaller $\tau$) pulls harder, whereas as $\tau\to\infty$ the prior flattens and MAP reduces to the MLE.](img/mdl-prob-map-prior.svg)

<a id="fig_mdl-prob-map-prior" name="fig_mdl-prob-map-prior"></a>

The same diagram makes both limiting cases immediate. As the prior flattens
($\tau\to\infty$ or $s\to\infty$), the penalty disappears; and as the sample
size $n$ grows, the NLL deepens in proportion to $n$ while the prior stays
fixed. In either limit, MAP converges back to the MLE.

#### Beta Prior and Pseudo-Counts <a id="subsec_mdl-beta-map" name="subsec_mdl-beta-map"></a>

For the coin, the parameter $\theta$ lives on $[0,1]$, making the Beta family
the natural prior. A $\mathrm{Beta}(a,b)$ prior with $a,b>0$ has density
proportional to $\theta^{a-1}(1-\theta)^{b-1}$. Multiplying by the coin
likelihood [Eq. 36.6.2](#eq_mdl-coin-like) simply adds the observed counts to the
exponents, so the posterior remains in the Beta family, the conjugate update
of [Section 36.4](#sec_mdl-exponential-family):

$$
p(\theta\mid X) \;\propto\; \theta^{\,n_H + a - 1}\,(1-\theta)^{\,n_T + b - 1}.
$$

This posterior has the exact functional form of a coin likelihood with
$n_H+a-1$ heads and $n_T+b-1$ tails. Whenever both exponents are positive,
maximizing it is identical to finding the coin's MLE: "head exponent over total
exponent":

$$
\hat\theta_{\textrm{MAP}} \;=\; \frac{n_H + a - 1}{n + a + b - 2},
\qquad n = n_H + n_T.
$$

<p align="right">(36.6.11)</p>

<a id="eq_mdl-beta-map" name="eq_mdl-beta-map"></a>

For the posterior mode, then, the prior acts as $a-1$ imaginary heads and
$b-1$ imaginary tails appended to the sample before taking the empirical
frequency. This matches the convention in [Section 36.4](#sec_mdl-exponential-family):
$a$ and $b$ are the *pseudo-counts* of the posterior mean, whereas $a-1$ and
$b-1$ are those of the posterior mode. A $\mathrm{Beta}(2,2)$ prior adds one
imaginary flip of each outcome to the mode, shifting our $9/13\approx 0.692$
to $(9+1)/(13+2) = 2/3$ and HHH to $4/5$. A strong $\mathrm{Beta}(30,30)$
prior anchors the MAP estimate near $1/2$ until the observed flips outweigh
its $58$ imaginary ones.

These two summaries meet in a classic formula. Under the flat prior
$\mathrm{Beta}(1,1)$, the posterior mean is Laplace's rule of succession,
$(n_H+1)/(n+2)$ (Laplace, 1814), widely known in count-based classifiers as
add-one smoothing. That same ratio is the MAP estimate under
$\mathrm{Beta}(2,2)$, whereas MAP under the flat $\mathrm{Beta}(1,1)$ prior
just returns the plain MLE. Add-one smoothing is therefore a posterior mean
under a flat prior, not a flat-prior MAP estimate.

#### Posterior Mode and Posterior Distribution <a id="subsec_mdl-map-vs-posterior" name="subsec_mdl-map-vs-posterior"></a>

The posterior mode has a subtle weakness: it depends on how we parameterize
the model. Under a nonlinear change of variables, a probability density is
multiplied by a Jacobian factor, which shifts its peak even though the
probabilities of all regions stay identical. A $\mathrm{Beta}(1,1)$ prior is
flat in $\theta$, yet the exact same belief expressed in terms of the log-odds
$\eta=\log\frac{\theta}{1-\theta}$ is not flat, and taking the MAP estimate in
$\eta$ produces $10/15$ rather than $9/13$ (Exercise
[MAP in log-odds](#ex_mdl-maximum-likelihood-map-log-odds)). The likelihood has no
Jacobian because its values are data probabilities attached directly to points
in parameter space. Consequently, the MLE is **equivariant**: if $\hat\theta$
is the MLE of $\theta$, then $g(\hat\theta)$ is the MLE of $g(\theta)$ for any
one-to-one transformation $g$ (Wasserman, 2013). For instance, the MLE of
the coin's log-odds is simply $\log\frac{9/13}{4/13}=\log\frac94$. This is why
maximum likelihood is defined without a prior, rather than as "MAP with a flat
prior", whose answer would shift whenever we rewrote the parameter.
Equivariance has a trade-off of its own: as the same exercise shows, no
estimator can be both equivariant and unbiased under every reparameterization.

An even deeper limitation is that MAP, just like the MLE, collapses our
knowledge into a single parameter vector. The full posterior
$p(\boldsymbol{\theta}\mid X)$ captures how uncertain the parameters remain
after seeing the data. Making predictions by averaging over that uncertainty,
$\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$,
accounts for parameter uncertainty, whereas plugging in the mode discards it.
Because such integrals rarely have closed forms, approximating them is the
focus of [Section 36.8](#sec_mdl-bayesian-computation).

A more immediate obstacle comes first. Everything in this section assumed that
we can write down the probability of each observation directly as a function
of the parameters. When each data point comes from one of several hidden
sources and we do not observe which one, that probability becomes a sum over
the hidden possibilities, and the logarithm of a sum no longer splits cleanly
into simple terms. [Section 36.7](#sec_mdl-latent-em-elbo) shows what to optimize
instead.

### Summary <a id="summary-6" name="summary-6"></a>

Maximum likelihood selects the parameters under which the observed data are
most probable; in practice, this means minimizing the negative log-likelihood,
a sum of per-example surprises. Most standard training losses arise this way
from a choice of noise model: squared error from Gaussian noise, absolute
error from Laplace noise, and cross-entropy from discrete outcomes, where the
average loss can never fall below the entropy of the empirical frequencies.
The curvature of the same loss quantifies precision: under regularity
conditions, the MLE's error is approximately Gaussian with variance $1/(nI)$,
where the Fisher information $I$ is both the variance of the score and the
expected curvature of the NLL, matching the Cramér--Rao lower bound for
unbiased estimators. These classical guarantees break down when a model is
misspecified or non-identifiable, and deep neural networks are both. Finally,
introducing a prior turns MAP estimation into NLL plus a regularizer: a
Gaussian prior yields weight decay and a Beta prior adds pseudo-counts, though
the MAP estimate still reduces the posterior to a single point.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_mdl-maximum-likelihood-cross-entropy-floor" name="ex_mdl-maximum-likelihood-cross-entropy-floor"></a>**The cross-entropy floor.** For discrete outcomes the average NLL
   equals
   $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$
   by [Cross-Entropy and the Entropy Floor](#subsec_mdl-nll-crossentropy), so it cannot fall below the
   empirical entropy.
    1. Evaluate this floor in nats for the coin sequence with $9$ heads and
       $4$ tails, and the KL gap of the fair-coin model $\theta=1/2$.
    1. A classifier models $p(y\mid\mathbf x)$ and can represent any
       distribution over labels separately for each distinct input. Show
       that its smallest achievable average NLL on a training set is the
       empirical conditional entropy
       $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$.
       Evaluate it for a binary task in which each of $100$ distinct inputs
       occurs $10$ times and carries the wrong label in exactly one of its
       occurrences.
    1. Now every training input occurs once, as in a typical image data set.
       What is the floor of (b)? Why does a training loss near zero then say
       nothing about how noisy the labels are? Which quantity that we can
       measure has the population conditional entropy $H(Y\mid X)$ as its
       floor?

1. <a id="ex_mdl-maximum-likelihood-learned-noise-variance" name="ex_mdl-maximum-likelihood-learned-noise-variance"></a>**Learned noise variance.** The Gaussian NLL [Eq. 36.6.4](#eq_mdl-gaussian-nll)
   holds the variance $\sigma^2$ fixed. Here the variance is learned as well.
    1. Let one shared $\sigma^2$ be a parameter alongside
       $\boldsymbol{\theta}$. Minimize the NLL over $\sigma^2$ for fixed
       $\boldsymbol{\theta}$ and show that the remaining objective is
       $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ plus a
       constant. Is the minimizer over $\boldsymbol{\theta}$ still the
       least-squares fit?
    1. A network outputs a mean $\hat y(\mathbf x)$ and a variance
       $\hat\sigma^2(\mathbf x)>0$ for each input. Up to an additive
       constant, its NLL on the training set is

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Show that this objective is unbounded below if the network can fit
       one training point exactly while shrinking its variance. Which
       property of the Gaussian mixture likelihood in
       [Section 36.7](#sec_mdl-latent-em-elbo) has the same cause?
    1. Compute the gradient of example $i$'s term with respect to
       $\hat y(\mathbf x_i)$. Suppose that the predicted variance tracks the
       squared residual, $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ with
       $r_i=y_i-\hat y(\mathbf x_i)$. How does the size of the gradient then
       depend on $|r_i|$, and how does that compare with squared error? What
       does this weighting do to the fit of the mean in regions where the
       fit is currently poor (Seitzer et al., 2022)?

1. <a id="ex_mdl-maximum-likelihood-losses-not-likelihoods" name="ex_mdl-maximum-likelihood-losses-not-likelihoods"></a>**Losses that are not likelihoods.** Let $\phi(y,o)$ be a loss of a label
   $y$ and a model output $o$, and let $Z(o)=\sum_y e^{-\phi(y,o)}$. If
   $Z(o)$ does not depend on $o$, then $e^{-\phi(y,o)}/Z$ is a conditional
   distribution of $y$ given $o$ whose NLL is $\phi$ plus a constant, so
   minimizing $\phi$ is maximum likelihood.
    1. For labels $y\in\{-1,+1\}$, show that the logistic loss
       $\phi(y,o)=\log(1+e^{-yo})$ has $Z(o)=1$, and identify the
       probability that the model assigns to $y=+1$.
    1. Compute $Z(o)$ for the hinge loss $\phi(y,o)=\max(0,1-yo)$ of support
       vector machines, separately for $|o|\le1$ and for $|o|>1$. Conclude
       that the hinge loss is not the NLL, up to a constant, of any
       conditional distribution of $y$ given $o$. Which term must be added
       to the hinge loss to obtain the NLL of $e^{-\phi(y,o)}/Z(o)$, and how
       does that term behave as $|o|$ grows?
    1. For a real target $y$ and a prediction $\hat y$, take any loss of the
       residual, $\phi(y,\hat y)=\rho(y-\hat y)$ with
       $\int e^{-\rho(r)}\,dr<\infty$, such as the Huber loss. Show that
       $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ does not depend on $\hat y$.
       Why is the condition of this problem automatic for such regression
       losses but restrictive for classification losses?

1. <a id="ex_mdl-maximum-likelihood-small-samples-boundary" name="ex_mdl-maximum-likelihood-small-samples-boundary"></a>[code] **Boundaries: separable data and rare outcomes.** Maximum
   likelihood misbehaves when the best parameter sits on the edge of its
   range.
    1. Two labeled points, $x=-1$ with $y=0$ and $x=+1$ with $y=1$, are fit by
       logistic regression $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ without
       a bias. Show that the NLL is $2\log(1+e^{-w})$, that it decreases for
       every $w$ and tends to $0$, and that no finite $w$ attains it. Which
       coin sequence of the text has the same problem, and what does
       $w\to\infty$ predict for a new point at $x=0.1$?
    1. Add the prior $w\sim\mathcal N(0,\tau^2)$. Show that the MAP estimate
       solves $2\operatorname{sigmoid}(-w)=w/\tau^2$, and solve it
       numerically for $\tau=1$. Generalize: for any linearly separable data
       set the logistic NLL has infimum $0$ and no minimizer, and a Gaussian
       prior restores a finite MAP estimate.
    1. For the coin, the skewness of $\hat\theta=n_H/n$ is
       $(1-2\theta)/\sqrt{n\theta(1-\theta)}$. Evaluate it for $\theta=0.7$
       and for $\theta=0.95$ at $n=400$, and find the $n$ at which
       $\theta=0.95$ reaches the skewness that $\theta=0.7$ has at $n=400$.
       For $\theta$ near $1$, express the skewness through the expected
       number of tails $n(1-\theta)$. Why is it that count, and not $n$,
       which decides whether the Gaussian limit is accurate?
    1. Simulate $20{,}000$ data sets of $n=400$ flips
       (`rng.binomial(n, theta, 20000) / n`), and histogram
       $\sqrt n(\hat\theta-\theta)$ for $\theta=0.7$ and $\theta=0.95$
       against $\mathcal N\big(0,\theta(1-\theta)\big)$. Describe how the
       $\theta=0.95$ histogram departs from the curve.

1. <a id="ex_mdl-maximum-likelihood-map-log-odds" name="ex_mdl-maximum-likelihood-map-log-odds"></a>**MAP in log-odds.** Parameterize the coin by its log-odds
   $\eta=\log\frac{\theta}{1-\theta}$, so that
   $\theta=\operatorname{sigmoid}(\eta)$ and
   $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Keep the uniform prior
   $\mathrm{Beta}(1,1)$ on $\theta$ and the sequence with $9$ heads and $4$
   tails.
    1. Use the change-of-variables formula for densities,
       $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$ of
       [Section 36.2](#sec_mdl-joint-distributions) to find the prior density of $\eta$
       that this belief implies. Show that it is the logistic density
       $e^{-\eta}/(1+e^{-\eta})^2$, the distribution of $\log\frac{U}{1-U}$ for a
       uniform $U$, and explain the result with inverse-transform sampling,
       without a calculation.
    1. Find the MAP estimate of $\eta$ and map it back to $\theta$. Compare
       it with the MAP estimate in the $\theta$ parameterization, with the
       MLE $\log\frac94$ of [Posterior Mode and Posterior Distribution](#subsec_mdl-map-vs-posterior), and with
       Laplace's rule of succession.
    1. Repeat (b) for a general prior $\mathrm{Beta}(a,b)$ and counts
       $n_H,n_T$. Which summary of the posterior over $\theta$ does the
       log-odds MAP estimate reproduce?
    1. The MLE is equivariant, so the MLE of $\theta^2$ is $\hat\theta^2$.
       Show that its bias is
       $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$,
       and evaluate it at $\theta=9/13$, $n=13$. Conclude that no estimator
       can be both equivariant under all smooth one-to-one
       reparameterizations and unbiased for all of them.

1. <a id="ex_mdl-maximum-likelihood-relu-symmetries" name="ex_mdl-maximum-likelihood-relu-symmetries"></a>**Symmetries of a ReLU network.** ● Consider the network
   $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ with a
   scalar input $x$ and parameters
   $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$, and the regression model
   $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ with fixed
   $\sigma^2$. Identifiability is defined
   in [Accuracy of the Maximum Likelihood Estimate](#subsec_mdl-mle-estimator-theory).
    1. Show that replacing $(a_j,w_j)$ by $(c\,a_j,\,w_j/c)$ for any $c>0$
       leaves $f_{\boldsymbol{\theta}}$ unchanged. How many distinct
       parameter vectors with the same function does permuting the hidden
       units produce when no two units coincide?
    1. Show from [Eq. 36.6.5](#eq_mdl-fisher) that the Fisher information of this
       model is
       $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$.
       Differentiate the rescaling of (a) with respect to $c$ at $c=1$ to
       find a nonzero vector $\mathbf v$ with
       $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. Which hypothesis behind
       [Eq. 36.6.7](#eq_mdl-asymptotic-normality) fails?
    1. The Hessian entry of the mean squared error
       $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ with respect to
       $a_j$ is $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$. How does this entry
       change under the rescaling of (a)? Compute the entry for $w_j$, and
       explain why for a ReLU unit it contains no residual term (away from
       the kinks $w_jx_i=0$). How does it change under the rescaling? What
       does this imply for measures of the flatness of a minimum that are
       based on Hessian eigenvalues (Dinh et al., 2017)?

1. <a id="ex_mdl-maximum-likelihood-moving-support" name="ex_mdl-maximum-likelihood-moving-support"></a>**A support that moves.** ● Let $x_1,\ldots,x_n$ be independent and
   uniform on $[0,\theta]$ with unknown $\theta>0$. This model violates one
   of the regularity conditions of [Accuracy of the Maximum Likelihood Estimate](#subsec_mdl-mle-estimator-theory).
    1. Write the likelihood as a function of $\theta$ and show that the MLE
       is $\hat\theta=\max_i x_i$. Why does setting a derivative to zero not
       find it?
    1. Show that
       $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$
       for $0\le t\le n\theta$, and find the limit as $n\to\infty$. At which
       rate in $n$ does the error shrink, and is the limit Gaussian?
    1. On the support, the score is $s(x;\theta)=-1/\theta$. Compute
       $\mathbb{E}_\theta[s]$. Which step in the derivation of the mean-zero
       score fails (compare exercise
       [A moving support](31_chapter_mdl-calculus.md#ex_mdl-integral-calculus-moving-support)
       of [Section 34.7](31_chapter_mdl-calculus.md#sec_mdl-expectation-gradients))?
    1. The unbiased estimator $\tfrac{n+1}{n}\hat\theta$ has variance
       $\theta^2/(n(n+2))$. Compare it with the value
       $1/(n\,\mathbb{E}_\theta[s^2])$ that [Eq. 36.6.8](#eq_mdl-cramer-rao) would
       give as a floor. Which step of the proof of the bound fails here?

1. <a id="ex_mdl-maximum-likelihood-sandwich" name="ex_mdl-maximum-likelihood-sandwich"></a>[extended] **Misspecification and the sandwich.** ●● This problem carries
   out the heuristic derivation of asymptotic normality when the two forms of
   the Fisher information differ. When no member of the model family is the
   data-generating law, the MLE converges to the pseudo-true parameter
   $\boldsymbol{\theta}^\dagger$ that minimizes the population KL divergence
   ([Limits of the Theory](#subsec_mdl-mle-limits)), and its spread is no longer $I^{-1}/n$
   (White, 1982). Write
   $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   and
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$,
   with expectations under the data-generating law.
    1. Expand the first-order condition
       $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ to first order
       around $\boldsymbol{\theta}^\dagger$, and apply the central limit
       theorem to $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$
       to argue that

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       Why does $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$
       hold although the model is wrong? Show that the covariance reduces to
       the one in [Eq. 36.6.7](#eq_mdl-asymptotic-normality) when the model is
       correct.
    1. Fit a Poisson model with rate $\lambda$ to counts from a negative
       binomial distribution with mean $m$ and shape $\alpha$, whose variance
       is $m+m^2/\alpha$. Find $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$,
       and $\mathbf B$. By which factor does the inverse Fisher information
       understate the variance of $\hat\lambda$?
    1. Fit the Poisson regression $\log\lambda(x)=w_0+w_1x$ with one feature
       by Newton's method, which for this model reads
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$,
       with rows $(1, x_i)$ in $\mathbf Z$ and $\lambda_i=\lambda(x_i)$. An
       observation is now a pair $(x_i,y_i)$, and
       $\log p(y_i\mid x_i,\mathbf w)$ takes the place of
       $\log p(x\mid\boldsymbol{\theta})$ in $\mathbf A$ and $\mathbf B$;
       estimate both by sample averages at the fitted $\hat{\mathbf w}$.
       Generate $2{,}000$ data sets of $n=500$ pairs with
       $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$,
       and negative-binomial counts with $\alpha=2$: draw a rate from the
       Gamma distribution with shape $\alpha$ and mean $\lambda(x)$, then a
       Poisson count with that rate. Compare three standard errors of
       $\hat w_1$: from the inverse Fisher information, from the sandwich,
       and from the spread of $\hat w_1$ across data sets. Which fraction of
       the nominal $95\%$ intervals of the first two covers $w_1=0.5$?
       Repeat with $\alpha=10^6$.
    1. Exercise [Poisson regression](#ex_mdl-distributions-poisson-regression)c of
       [Section 36.4](#sec_mdl-exponential-family) shows that the Poisson fit still
       recovers $\mathbf w$ when the counts are overdispersed. Which part
       of the model would have to be wrong for $\mathbf w^\dagger$ to
       differ from $\mathbf w$? Which parameter does the sandwich interval
       of (c) cover in that case?

[Discussions](https://d2l.discourse.group/t/1096)

## Latent Variables, EM, and the ELBO <a id="sec_mdl-latent-em-elbo" name="sec_mdl-latent-em-elbo"></a>

Every likelihood we met in [Section 36.6](#sec_mdl-maximum_likelihood) was a clean
product of factors, one per observation, so taking logarithms turned it into a
sum we could differentiate term by term. That convenience rested on a quiet
assumption: that we get to observe everything the model generates.

In practice, we often miss a crucial piece of the data. Imagine collecting
$500$ measurements drawn from two distinct populations, $300$ from one and
$200$ from the other, only to discover that nobody recorded which population
produced which measurement. If those labels had survived, fitting the model
would take one line per population: a mixing fraction, a mean, and a variance.
Without them, the probability of each measurement becomes a sum over the two
populations it might have come from. Unfortunately, the logarithm of a sum
does not split apart; every parameter ends up entangled in every term, and
setting the gradient to zero leaves equations with no closed-form solution.
The same obstacle appears whenever a model explains observations through
hidden structure: the cluster of a customer, the topic of a document, or the
random code a generator turns into an image. Such unobserved quantities are
called *latent variables*.

The central idea of this section is simple and surprisingly effective: guess
what we cannot see using probabilities rather than hard labels, and then fit
the model as if those soft guesses were real data. What makes this idea work
is that our guess does not even have to be right. For *any* probabilistic
guess, the resulting easy objective lies below the true log-likelihood, and it
touches the log-likelihood precisely when the guess equals the posterior
distribution over the hidden labels. This lower bound is the key result to
remember. Expectation--maximization climbs it directly, while variational
inference and variational autoencoders climb it approximately whenever the
exact posterior is out of reach.

We will develop this one idea from start to finish: first setting up mixture
models, then deriving the lower bound and measuring its gap, and finally
running the resulting algorithm on our $500$ points, once from a starting point
where it recovers both populations and once from a symmetric start where it
gets stuck.

<a id="mdl-latent-em-elbo-latent-variables-em-and-the-elbo" name="mdl-latent-em-elbo-latent-variables-em-and-the-elbo"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Mixture Models <a id="mixture-models" name="mixture-models"></a>

Let us translate this missing-label puzzle into symbols. A probabilistic model
with a latent variable $z$ specifies a joint distribution over the hidden and
observed quantities,

$$
p(x, z\mid\boldsymbol{\theta}) = p(z\mid\boldsymbol{\theta})\, p(x \mid z, \boldsymbol{\theta}),
$$

of which we observe only $x$. To compute the likelihood of what we actually
saw, we must sum out all possible values of the hidden variable (or integrate
them out when $z$ is continuous), giving the *marginal* likelihood:

$$
p(x\mid\boldsymbol{\theta}) = \sum_{z} p(z\mid\boldsymbol{\theta})\, p(x\mid z, \boldsymbol{\theta}).
$$

<p align="right">(36.7.1)</p>

<a id="eq_mdl-marginal-lik" name="eq_mdl-marginal-lik"></a>

In words, the model's probability for $x$ adds up every way the model could
have generated $x$, one term for each value of the hidden variable.

The canonical example is the **Gaussian mixture model** (GMM). Here the latent
variable $z \in \{1,\ldots,K\}$ selects component $k$ with mixing probability
$\pi_k$, and the observation is then drawn from that component's Gaussian,
$x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. Putting the $n$
observations together, the negative log-likelihood (NLL) is

$$
\ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \log\Big(\sum_{k=1}^K \pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)\Big),
\qquad \boldsymbol{\theta} = (\pi_k, \mu_k, \sigma_k)_{k=1}^K.
$$

All the trouble comes from the sum sitting *inside* the logarithm. The
logarithm stops at the mixture and never reaches the individual Gaussian
densities, where it would otherwise cancel the exponential and leave a simple
quadratic. Compare this with the *complete-data* problem: if an oracle handed
us every label $z_i$, the likelihood would separate cleanly by component, and
maximum likelihood would reduce to estimators we already know. Each mixing
weight $\pi_k$ would simply be the fraction of points belonging to component
$k$, just like the coin-bias estimator $\hat\theta = n_H/n$ in
[Section 36.6](#sec_mdl-maximum_likelihood), while $\mu_k$ and $\sigma_k^2$ would be
the ordinary sample mean and variance of those points. Because the problem is
hard only when the labels are missing, a natural strategy suggests itself:
estimate the missing labels as probabilities, and then solve the easy
complete-data problem.

What does such a probabilistic guess look like for a single point? Consider
one observation at $x = 0.5$ under two equally weighted components,
$\mathcal{N}(-1, 1)$ and $\mathcal{N}(1, 1)$. Their densities at $x = 0.5$ are
proportional to $e^{-(1.5)^2/2} = e^{-1.125}$ and
$e^{-(0.5)^2/2} = e^{-0.125}$, so Bayes' rule assigns the left component the
posterior probability

$$
\frac{e^{-1.125}}{e^{-1.125}+e^{-0.125}} = \frac{1}{1+e} = 0.27.
$$

Rather than forcing a hard choice, Bayes' rule splits the point $27\%$ to
$73\%$ between the two components. Move the observation far to the right, say
to $x = 3$, and the posterior becomes $99.8\%$ certain it belongs to the right
component; place it at the midpoint $x = 0$, and the split is an even
$50\%$--$50\%$. The soft guess is confident where the data are clear and
appropriately undecided where the components overlap
([Figure: Soft assignment as a ratio of density heights, for two equally…](#fig_mdl-prob-soft-resp)).

![Soft assignment as a ratio of density heights, for two equally weighted components $\mathcal{N}(-1,1)$ and $\mathcal{N}(1,1)$. (a) At $x=0.5$ the densities have heights $h_1$ and $h_2$, and the left component receives the share $r_1=h_1/(h_1+h_2)=0.27$. (b) The two posterior probabilities $r_1(x)$ and $r_2(x)$: an even split at $x=0$, $0.27$ to $0.73$ at $x=0.5$, and $0.998$ for the right component at $x=3$.](img/mdl-prob-soft-resp.svg)

<a id="fig_mdl-prob-soft-resp" name="fig_mdl-prob-soft-resp"></a>

### The Evidence Lower Bound <a id="the-evidence-lower-bound" name="the-evidence-lower-bound"></a>

To turn this intuitive strategy into an algorithm with a mathematical
guarantee, we construct a lower bound on the log-likelihood in which the
logarithm moves back inside the sum. Let $q(z)$ be *any* probability
distribution over the latent variable, representing our soft guess. We
multiply and divide inside the marginal likelihood by $q(z)$ and apply
Jensen's inequality: because the logarithm is concave,
$\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$
([Jensen's Inequality](32_chapter_mdl-optimization.md#subsec_mdl-jensen)). This yields

$$
\log p(x\mid\boldsymbol{\theta})
  = \log \sum_z q(z)\, \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;\ge\; \sum_z q(z) \log \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;=:\; \mathcal{L}(q, \boldsymbol{\theta}).
$$

<p align="right">(36.7.2)</p>

<a id="eq_mdl-elbo" name="eq_mdl-elbo"></a>

Here the sums run over all $z$ with $q(z) > 0$. If $q$ happens to put zero
probability on some $z$ where the joint distribution is positive, the first
equality simply becomes $\ge$, so the bound still holds. Notice that the
marginal $p(x\mid\boldsymbol{\theta})$ plays the same role for the latent
variable $z$ that the evidence $P(X)$ (the denominator of Bayes' rule in
[MAP Estimation and Regularization](#subsec_mdl-map)) plays for model parameters: it is the probability of
the observed data after summing out everything unobserved. For that reason it
is also called the *evidence*, and the right-hand side
$\mathcal{L}(q, \boldsymbol{\theta})$ is called the **evidence lower bound**
(**ELBO**). Splitting the logarithm of the ratio separates the ELBO into two
transparent pieces:

$$
\mathcal{L}(q,\boldsymbol{\theta})
  = \mathbb{E}_{q}\big[\log p(x,z\mid\boldsymbol{\theta})\big] + H(q).
$$

The first term is the expected *complete-data* log-likelihood, our easy
objective averaged over the soft guess $q$. The second term is the entropy of
the guess, which does not depend on $\boldsymbol{\theta}$ at all. Even better,
we can measure the exact gap between the ELBO and the true log-likelihood: it
is a KL divergence, and both EM and variational inference rest on this single
identity.

**Proposition (the ELBO gap is a KL divergence).** *For every
$\boldsymbol{\theta}$ and every distribution $q$ that puts no mass outside the
support of the posterior $p(z\mid x,\boldsymbol{\theta})$,*

$$
\log p(x\mid\boldsymbol{\theta})
  = \mathcal{L}(q,\boldsymbol{\theta})
  + D_{\textrm{KL}}\big(q(z)\,\|\,p(z\mid x,\boldsymbol{\theta})\big).
$$

<p align="right">(36.7.3)</p>

<a id="eq_mdl-elbo-gap" name="eq_mdl-elbo-gap"></a>

*Hence $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$,
with equality if and only if $q$ equals the posterior
$p(z\mid x,\boldsymbol{\theta})$.*

**Proof.** Substitute Bayes' rule,
$p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$,
directly into the definition of the KL divergence:

$$
D_{\textrm{KL}}\big(q \,\|\, p(z\mid x,\boldsymbol{\theta})\big)
  = \mathbb{E}_q\!\left[\log \frac{q(z)\, p(x\mid\boldsymbol{\theta})}{p(x,z\mid\boldsymbol{\theta})}\right]
  = \log p(x\mid\boldsymbol{\theta}) - \mathcal{L}(q,\boldsymbol{\theta}),
$$

where $\log p(x\mid\boldsymbol{\theta})$ pulls straight out of the expectation
because it does not depend on $z$. Rearranging gives
[Eq. 36.7.3](#eq_mdl-elbo-gap). By Gibbs' inequality
([Maximum Entropy](#subsec_mdl-max-entropy-derivation)), the KL divergence is always nonnegative and
vanishes if and only if its two arguments match. $\blacksquare$

Let us check this identity on our concrete example $x = 0.5$ from the previous
subsection. There the true log-evidence is $\log p(x) = -1.42$. If we use the
undecided guess $q = (\tfrac{1}{2}, \tfrac{1}{2})$, the ELBO evaluates to
$-1.54$, and the missing $0.12$ nats are the exact KL divergence from
$(\tfrac{1}{2}, \tfrac{1}{2})$ to the posterior $(0.27, 0.73)$. In other
words, the bound falls short of the log-evidence by the mismatch between our
guess and the true posterior, and by nothing else. [Figure: The evidence and its lower bound](#fig_mdl-prob-elbo)
illustrates how this lower bound behaves as $\boldsymbol{\theta}$ varies.

![The evidence and its lower bound. For a fixed guess $q$, the ELBO $\mathcal{L}(q,\theta)$ lies below the evidence $\log p(x\mid\theta)$ at every $\theta$, and the vertical gap between the curves is the KL divergence from $q$ to the posterior $p(z\mid x,\theta)$. In EM, the E-step sets $q$ to the posterior at the current iterate $\theta^{(t)}$, closing the gap so the bound touches the evidence there; the M-step then climbs the bound to its peak $\theta^{(t+1)}$. Because the bound touches the evidence at $\theta^{(t)}$ and never rises above it, the evidence at $\theta^{(t+1)}$ is guaranteed to be at least as high as at $\theta^{(t)}$.](img/mdl-prob-elbo.svg)

<a id="fig_mdl-prob-elbo" name="fig_mdl-prob-elbo"></a>

### Expectation--Maximization <a id="expectation-maximization" name="expectation-maximization"></a>

The ELBO identity turns our difficult optimization problem into **coordinate
ascent** on $\mathcal{L}(q, \boldsymbol{\theta})$: maximize with respect to
one argument while holding the other fixed, swap roles, and repeat. Given a
dataset $X = \{x_1,\ldots,x_n\}$ of independent observations, the bound
applies to each observation separately and sums across the dataset, with one
guess $q_i$ per data point. The **expectation--maximization** (EM) algorithm
alternates between these two coordinates (Dempster et al., 1977):

* **E-step.** Hold $\boldsymbol{\theta}^{(t)}$ fixed and maximize over the
  guesses $q_i$. By the equality condition in [Eq. 36.7.3](#eq_mdl-elbo-gap), the
  optimal choice for every point is its exact posterior,
  $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$. This drives every
  KL gap to zero and makes the bound *tight* at the current parameters:
  $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.
* **M-step.** Hold the guesses $q_i^{(t)}$ fixed and maximize over the
  parameters $\boldsymbol{\theta}$:

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  where the entropy terms $H(q_i^{(t)})$ drop out because they do not depend
  on $\boldsymbol{\theta}$. We are back to the easy complete-data objective,
  with soft probabilities standing in for the missing oracle labels.

Why can we trust this alternating procedure? Because the geometry in
[Figure: The evidence and its lower bound](#fig_mdl-prob-elbo) guarantees that every single step improves (or at
worst preserves) the true log-likelihood.

**Proposition (EM never decreases the likelihood).** *Every EM iteration
satisfies $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.*

**Proof.** Chain together three one-line facts:

$$
\log P(X\mid\boldsymbol{\theta}^{(t+1)})
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\big)
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t)}\big)
  \;=\; \log P(X\mid\boldsymbol{\theta}^{(t)}).
$$

The first inequality is the ELBO bound [Eq. 36.7.2](#eq_mdl-elbo) evaluated at the
new parameters, the second holds because the M-step maximizes the bound over
$\boldsymbol{\theta}$, and the final equality is the tightness secured by the
E-step. $\blacksquare$

For our Gaussian mixture model, both steps come out in closed form. The E-step
computes the **responsibilities**, the posterior probabilities that point $i$
was generated by component $k$, just as we did by hand for $x = 0.5$:

$$
r_{ik} = \frac{\pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}
              {\sum_{j} \pi_j\, \mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}.
$$

The M-step then refits each component using responsibility-weighted counting
and averaging. Writing $n_k = \sum_i r_{ik}$ for the effective number of
points assigned to component $k$, we obtain

$$
\pi_k = \frac{n_k}{n}, \qquad
\mu_k = \frac{1}{n_k}\sum_{i} r_{ik}\, x_i, \qquad
\sigma_k^2 = \frac{1}{n_k}\sum_{i} r_{ik}\,(x_i - \mu_k)^2.
$$

<p align="right">(36.7.4)</p>

<a id="eq_mdl-gmm-mstep" name="eq_mdl-gmm-mstep"></a>

Notice how familiar these formulas are: they are the ordinary complete-data
estimators (mixing fraction, sample mean, and sample variance), simply softened.
Instead of casting one hard vote for a single component, each data point
divides its vote across the components according to its responsibilities. In
fact, if we force all components to share a single fixed variance $\sigma^2$
and shrink $\sigma^2 \to 0$, the responsibilities harden into $0/1$
assignments to the nearest mean, and EM reduces directly to the K-means
algorithm.

The entire algorithm takes only a dozen lines of code. Let us generate $300$
points from $\mathcal{N}(-2, 0.8^2)$ and $200$ from $\mathcal{N}(1.5, 0.6^2)$
and write a short function `em` for a one-dimensional mixture of $K$ Gaussians
that records the log-likelihood at every step alongside the final fitted
parameters.

<a id="maximum-likelihood-em-gmm" name="maximum-likelihood-em-gmm"></a>

```python
rng = np.random.default_rng()
x = np.concatenate([rng.normal(-2.0, 0.8, 300), rng.normal(1.5, 0.6, 200)])

def gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))

def em(x, pi, mu, sigma, steps):
    """EM for a 1-D Gaussian mixture: log-likelihood trace and final fit."""
    pi, mu, sigma = (np.array(v, dtype=float) for v in (pi, mu, sigma))
    lls = []
    for _ in range(steps):
        joint = pi * gauss(x[:, None], mu, sigma)  # (n, K)
        lls.append(np.log(joint.sum(axis=1)).sum())
        r = joint / joint.sum(axis=1, keepdims=True)  # E-step
        n_k = r.sum(axis=0)  # M-step
        pi, mu = n_k / len(x), (r * x[:, None]).sum(axis=0) / n_k
        sigma = np.sqrt((r * (x[:, None] - mu)**2).sum(axis=0) / n_k)
    return np.array(lls), pi, mu, sigma
```

Our proposition guarantees that the log-likelihood will never decrease, but it
says nothing about how quickly EM climbs. Let us test it from a rather poor
initial guess, two heavily overlapping unit-variance components centered at
$\pm 0.5$, run $30$ iterations, and inspect the first six log-likelihood values
alongside the final step.

<a id="mdl-maximum-likelihood-expectation-maximization-1" name="mdl-maximum-likelihood-expectation-maximization-1"></a>

```python
lls, pi, mu, sigma = em(x, [0.5, 0.5], [-0.5, 0.5], [1, 1], 30)
print('steps 0-5:', lls[:6].round(1), ' step 29:', lls[-1].round(1))
print(f'pi = {pi.round(2)}, mu = {mu.round(2)}, sigma = {sigma.round(2)}')
```

The log-likelihood climbs by roughly $400$ nats, rising from around
$-1{,}280$ to around $-860$ (both figures vary by a few tens of nats with the
random sample). Remarkably, almost the entire gain happens immediately: after
just six steps the log-likelihood is already within about a nat of its final
value, and the recovered weights, means, and scales land within about $0.2$ of
the true generating parameters $(0.6, 0.4)$, $(-2, 1.5)$, and $(0.8, 0.6)$.

Despite this clean convergence, EM comes with four limitations worth knowing.
The first is harmless: permuting the labels of the $K$ components produces
$K!$ identical copies of every maximum. This *label switching* is the same
non-identifiability we encounter when permuting the hidden units of a neural
network, and it does not make any solution worse than another.

The second limitation is more consequential: EM stops at the first stationary
point it hits, whether or not that point is a global maximum. A symmetric
initialization illustrates this sharply. Before running the next cell, pause
and predict what EM will do if both components start with the exact same mean
and scale.

<a id="mdl-maximum-likelihood-expectation-maximization-2" name="mdl-maximum-likelihood-expectation-maximization-2"></a>

```python
lls2, pi2, mu2, sigma2 = em(x, [0.5, 0.5], [0, 0], [1, 1], 30)
print(f'log-likelihood {lls2[0]:.1f} -> {lls2[-1]:.1f}, '
      f'{lls[-1] - lls2[-1]:.1f} below the previous fit')
print(f'pi = {pi2.round(2)}, mu = {mu2.round(2)}, sigma = {sigma2.round(2)}')
print(f'mean of x = {x.mean():.2f}, standard deviation of x = {x.std():.2f}')
```

The two components never break apart. Because they begin identically, they
receive identical responsibilities on every single data point, so the M-step
keeps them locked together. EM settles into the single-Gaussian fit, just the
overall mean and standard deviation of the entire dataset, more than $100$ nats
below the two-cluster solution. Every fixed point of EM is a stationary point
of the likelihood, not necessarily a maximum, which is why practitioners
restart EM from several random initializations. Random initialization breaks
this exact same symmetry among hidden units in a neural network layer
([Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability)): units that start equal receive equal
gradients and remain equal forever.

The third limitation is a quirk of continuous mixtures: the likelihood itself
is unbounded. Place the second component directly on top of the first data
point, $\mu_2 = x_1$, with weight $\pi_2 = 1/n$ and standard deviation
$\epsilon$. Its density at $x_1$ is $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$,
while the first component continues to cover the remaining $n - 1$ points,
giving

$$
\ell(\boldsymbol{\theta}) \le \log\big(n\sqrt{2\pi}\big) + \log\epsilon + \textrm{const},
$$

where the constant gathers the contribution of the other $n - 1$ points. As
$\epsilon \to 0$, the negative log-likelihood plunges to $-\infty$: the global
maximum-likelihood "solution" is simply an infinitely sharp spike perched on a
single data point ([Figure: The degenerate maximum of a Gaussian mixture likelihood](#fig_mdl-prob-gmm-spikes)). Imposing a lower floor on the variances, or placing a prior
over them, eliminates these degenerate spikes. Once the set of parameters at
least as good as the starting point is compact, every limit point of EM is
guaranteed to be a stationary point of the regularized problem
(Wu, 1983).

![The degenerate maximum of a Gaussian mixture likelihood. The first component (blue) covers $n-1$ of the data points (dots). The second (orange) sits on the remaining point, $\mu_2=x_1$, with standard deviation $\sigma_2=\epsilon$. As $\epsilon$ shrinks from $0.3$ to $0.1$ to $0.03$, its density at $x_1$ grows like $1/\epsilon$, and the likelihood grows with it without bound.](img/mdl-prob-gmm-spikes.svg)

<a id="fig_mdl-prob-gmm-spikes" name="fig_mdl-prob-gmm-spikes"></a>

The fourth limitation is what leads beyond EM altogether. Our monotonicity
proof depended on plugging the *exact* posterior into the E-step; whenever we
must settle for an approximate E-step, that guarantee disappears. A
*variational autoencoder* (Kingma & Welling, 2014), for example, keeps the
very same ELBO objective but replaces the exact per-point posterior with an
encoder neural network $q_{\boldsymbol{\phi}}(z\mid x)$ trained jointly with
the decoder, because a deep nonlinear generator has no closed-form posterior.
Instead of exact EM steps, it climbs the ELBO using stochastic gradients.

Here the bound outgrows the algorithm that introduced it. Nothing in the ELBO
requires the hidden variable $z$ to be a cluster label: if we put the model
parameters themselves in place of $z$, the posterior that the E-step asks for
is the posterior over parameters, the very object we were left wanting at the
end of [Section 36.6](#sec_mdl-maximum_likelihood). That posterior is rarely
available in closed form either, so [Section 36.8](#sec_mdl-bayesian-computation)
turns to the practical methods we use to approximate and sample from it.

### Summary <a id="summary-7" name="summary-7"></a>

When a model includes hidden variables, its marginal likelihood traps a sum
inside a logarithm, turning what would have been simple counting and averaging
into an optimization problem with no closed form. Introducing a probabilistic
guess $q$ over the hidden variables restores the easy complete-data objective
as a lower bound: the ELBO falls below the log-evidence by exactly the KL
divergence from $q$ to the true latent posterior. EM alternates between closing
that gap (the E-step) and maximizing the resulting bound over the parameters
(the M-step). Although every iteration is guaranteed never to decrease the
likelihood, EM can stop at non-optimal stationary points, requires a variance
floor or prior to prevent degenerate spikes in continuous mixtures, and needs
an exact posterior to keep its monotonicity guarantee.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-maximum-likelihood-em-missing-information" name="ex_mdl-maximum-likelihood-em-missing-information"></a>[code] **EM speed and missing information.** ● Consider the mixture
   $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ with known components
   $f_0=\mathcal N(\cdot\,;0,1)$ and $f_1=\mathcal N(\cdot\,;\Delta,1)$, in
   which only the mixing weight $\pi$ is unknown.
    1. Show that EM updates the weight by $\pi^{(t+1)}=M(\pi^{(t)})$ with
       $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ and responsibilities
       $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$.
    1. Near a fixed point $\hat\pi=M(\hat\pi)$, each iteration multiplies the
       error by approximately $M'(\hat\pi)$. Define the observed information
       $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$ at
       $\hat\pi$, and the complete-data information
       $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ that the labels would carry
       if they were observed (compare [Section 36.6](#sec_mdl-maximum_likelihood)). Show
       that

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Express both sides in terms of the responsibilities and use
       $\sum_i r_i(\hat\pi)=n\hat\pi$. Dempster et al. (1977)
       prove the general form of this result: the convergence rate of EM is
       governed by the fraction of information hidden by the latent variables.
    1. Draw $n=10{,}000$ points with $\pi=0.3$ for each
       $\Delta\in\{0.5,1,2,4\}$, run EM from $\pi^{(0)}=0.5$, and compare the
       measured ratio of successive errors against the prediction from (b).
       Taking $\hat\pi$ from a long run, how many iterations does each
       $\Delta$ need to bring the error below $10^{-6}$?
    1. What does the ratio $I_{\textrm{obs}}/I_{\textrm{com}}$ imply about the
       standard error of $\hat\pi$, compared with a dataset of the same size
       whose labels were observed?

1. <a id="ex_mdl-latent-elbo-by-hand" name="ex_mdl-latent-elbo-by-hand"></a>**The bound by hand.** Take the single observation $x=0.5$ and the two
   equally weighted components $\mathcal N(-1,1)$ and $\mathcal N(1,1)$ from
   the text.
    1. Compute $\log p(x)$, along with the ELBO [Eq. 36.7.2](#eq_mdl-elbo) for the
       uniform guess $q=(\tfrac12,\tfrac12)$ and for the posterior
       $q=(0.27,0.73)$, verifying the values quoted in the text.
    1. Verify [Eq. 36.7.3](#eq_mdl-elbo-gap) for the uniform guess by computing the
       KL divergence directly.
    1. A hard guess puts all of $q$ on the right component. Compute its ELBO
       and its gap. An algorithm that alternates hard guesses with M-steps
       still never decreases the ELBO; why is its log-likelihood no longer
       guaranteed to increase?

1. <a id="ex_mdl-latent-kmeans-limit" name="ex_mdl-latent-kmeans-limit"></a>**K-means as a limit.** Let all $K$ components of a Gaussian mixture share
   equal weights and a single fixed variance $\sigma^2$, so that only the means
   are fitted.
    1. Write the responsibilities $r_{ik}$ as a softmax of
       $-(x_i-\mu_k)^2/(2\sigma^2)$ over $k$. What quantity plays the role of
       the temperature? Show that as $\sigma^2\to0$, the responsibility of the
       nearest mean tends to $1$ whenever that nearest mean is unique.
    1. Show that the M-step [Eq. 36.7.4](#eq_mdl-gmm-mstep) then sets each mean to
       the average of the points assigned to it, and that the two steps
       together never increase $\sum_i (x_i-\mu_{z_i})^2$, where $z_i$ is the
       component assigned to point $i$.
    1. In the symmetric start from the text, both means begin at the same
       point. What does K-means do from such a start, and what does this imply
       about how an implementation should break ties?

[Discussions](https://d2l.discourse.group/t/36881)

## Bayesian Computation <a id="sec_mdl-bayesian-computation" name="sec_mdl-bayesian-computation"></a>

Throughout the Basics part of this book, we trained each model to a single
parameter vector, either by maximum likelihood or, with a regularizer, by the
maximum a posteriori (MAP) estimate at the peak of the posterior. In
[Section 36.6](#sec_mdl-maximum_likelihood), we went a step further and placed an error
bar on that estimate. Even then, our predictions still came from that single
vector, despite the fact that many other parameter vectors explain the training
data almost as well. How much do those plausible models disagree, and what
should we predict when they do?

Consider a concrete example: logistic regression with an intercept and a slope,
fitted to twenty labeled points whose inputs lie between $0$ and $4$. At a test
input of $-3$, well below the training data, the fitted MAP line assigns the
label $1$ a probability of about four in a thousand. Yet other parameter
vectors that fit the twenty points nearly as well disagree there by orders of
magnitude. If we average their predictions, weighting each vector by how
plausible it is given the data, the resulting probability is almost five times
larger. At an input of $2$, right inside the training data, the single-vector
and averaged predictions agree to within $0.01$. For a rare event, such as a
fraud alert or a medical diagnosis, a factor of five in the predicted
probability can change the decision we make.

That weighted average is the Bayesian prediction, and computing it is a problem
as old as Bayes' rule itself. The posterior distribution divides by the
evidence, an integral over all parameter vectors that rarely has a closed form.
In 1774, Laplace bypassed the integral by replacing the posterior of a
proportion with the Gaussian that matches its peak. In 1953, Metropolis and his
colleagues showed how to let a random walk visit states in proportion to a
distribution whose normalizing constant is unknown
(Metropolis et al., 1953). By the 1990s, researchers had
also turned the integration problem into an optimization problem. One unifying
trick runs through all of these methods: we can average over a distribution
known only up to a normalizing constant because every method relies solely on
ratios of densities, where the unknown constant cancels.

In this section, we develop four approaches by asking four questions in turn.
First, can we approximate the posterior by the Gaussian that matches its peak?
Second, can we draw from a simpler distribution and correct each draw? Third,
can a random walk spend time in each region in proportion to its posterior
mass? Fourth, can we optimize a simple distribution to be as close to the
posterior as possible? Each of the first three methods remedies a limitation of
the one before it, while the fourth replaces sampling with optimization. A
low-dimensional posterior is the cleanest setting for a distribution known only
up to a constant, though the same ideas reappear across the book;
[Comparison of the Methods](#sec_mdl-bayes-decision-map) maps out where each returns. All four
methods aim to compute the **posterior predictive** distribution of a label
$y_\star$ at a new input $\mathbf x_\star$,

$$
p(y_\star\mid\mathbf x_\star,\mathcal D)
=\int p(y_\star\mid\mathbf x_\star,\boldsymbol\theta)\,
       p(\boldsymbol\theta\mid\mathcal D)\,d\boldsymbol\theta,
$$

<p align="right">(36.8.1)</p>

<a id="eq_mdl-bayes-predictive" name="eq_mdl-bayes-predictive"></a>

which averages the predictions of every parameter vector, weighted by its
posterior density given the data $\mathcal D$.

<a id="bayesian-computation-imports" name="bayesian-computation-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Posterior of Bayesian Logistic Regression <a id="sec_mdl-bayes-target" name="sec_mdl-bayes-target"></a>

To compare approximation methods fairly, we need a posterior that has no closed
form yet can still be checked against the exact answer. Recall that a prior is
*conjugate* to a likelihood when the posterior stays in the same family as the
prior, just as a Beta prior on a coin stays Beta after any number of flips
([Section 36.4](#sec_mdl-exponential-family)). A Gaussian prior is not conjugate to
the logistic likelihood: we can evaluate the unnormalized posterior at any
parameter vector, but we cannot integrate it analytically. Because our running
example has only two parameters, however, a fine two-dimensional grid still
gives an exact reference against which every approximation can be judged.

#### The Model and Its Unnormalized Posterior <a id="the-model-and-its-unnormalized-posterior" name="the-model-and-its-unnormalized-posterior"></a>

In one-dimensional logistic regression, each binary label $y_i\in\{0,1\}$ has a
probability determined by a linear function of the input $x_i$,

$$
P(y_i=1\mid x_i,\boldsymbol\theta)
=\operatorname{sigmoid}(\theta_0+\theta_1x_i)
=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta),
\qquad
\operatorname{sigmoid}(z)=\frac{1}{1+e^{-z}},
$$

where $\mathbf z_i=(1,x_i)^\top$. The predicted probability crosses $\tfrac12$
where the linear function crosses zero, at $x=-\theta_0/\theta_1$, while the
slope $\theta_1$ controls how sharply the curve rises there. We place
independent Gaussian priors $\theta_j\sim\mathcal N(0,\tau^2)$ on the intercept
and slope, with prior standard deviation $\tau$. By Bayes' rule, the posterior
is proportional to the likelihood of the $n$ labels times the prior:

$$
p(\boldsymbol\theta\mid\mathcal D)
\propto
\left[\prod_{i=1}^n
 \operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)^{y_i}
 \big(1-\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)\big)^{1-y_i}\right]
\exp\!\left(-\frac{\|\boldsymbol\theta\|^2}{2\tau^2}\right).
$$

<p align="right">(36.8.2)</p>

<a id="eq_mdl-bayes-logistic-posterior" name="eq_mdl-bayes-logistic-posterior"></a>

The bracketed product is the likelihood and the exponential factor is the
prior. The missing normalizing constant is the **evidence**
$p(\mathcal D)=\int p(\mathcal D,\boldsymbol\theta)\,d\boldsymbol\theta$, an
integral over all parameter vectors that has no closed form. We denote the
right-hand side by $\widetilde p(\boldsymbol\theta)=p(\mathcal D,\boldsymbol\theta)$,
the *unnormalized posterior*, so that the normalized posterior is simply
$\widetilde p/p(\mathcal D)$.

For our running dataset, we take $n=20$ inputs drawn uniformly from $[0,4]$ and
generate labels from the true parameter vector $\boldsymbol\theta^\star=(-3,1.5)$,
whose probability curve crosses $\tfrac12$ at $x=2$ and rises from
$\operatorname{sigmoid}(-3)\approx0.05$ at $x=0$ to
$\operatorname{sigmoid}(3)\approx0.95$ at $x=4$. We set the prior variance to
$\tau^2=4$. With twenty data points, the posterior remains wide enough for
every approximation effect in this section to stand out clearly. Rather than
drawing a fresh dataset on each run, we fix one representative draw of twenty
points (selected as the most typical among 1,500 simulated datasets on the
posterior summaries measured below) so that we can quote concrete reference
numbers. Every sampler we run still uses fresh random numbers, so sampler
results are reported as typical ranges. In code, `log_joint` evaluates
$\log\widetilde p$, using `logaddexp(0, z)` for $\log(1+e^z)$ to prevent
overflow at large logits.

<a id="bayesian-computation-model" name="bayesian-computation-model"></a>

```python
rng = np.random.default_rng()
n, prior_var = 20, 4.0                        # prior_var is tau^2
theta_star = np.array([-3.0, 1.5])

def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))

x = np.array([0.1, 0.3, 0.3, 0.4, 0.8, 1.4, 1.5, 1.6, 1.8, 2.1,
              2.2, 2.3, 2.6, 2.7, 3.0, 3.1, 3.4, 3.5, 3.6, 3.7])
y = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1])
Z = np.column_stack([np.ones(n), x])          # rows z_i = (1, x_i)

def log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """log p(D, theta) up to a constant; theta has final dimension 2."""
    logits = np.einsum('...d,nd->...n', theta, Z)
    log_lik = (y * logits - np.logaddexp(0.0, logits)).sum(axis=-1)
    return log_lik - 0.5 * (theta**2).sum(axis=-1) / prior_var

print(f'{n} points, {y.sum()} of them labeled 1')
```

#### The Gradient and the Hessian <a id="the-gradient-and-the-hessian" name="the-gradient-and-the-hessian"></a>

Several methods below rely on the slope and curvature of $\log\widetilde p$, so
it pays to derive them once up front. Differentiating each log-likelihood term
$y_i\,\mathbf z_i^\top\boldsymbol\theta-\log(1+e^{\mathbf z_i^\top\boldsymbol\theta})$
gives $(y_i-p_i)\,\mathbf z_i$, where
$p_i=\operatorname{sigmoid}(\mathbf z_i^\top\boldsymbol\theta)$, while the
Gaussian prior contributes $-\boldsymbol\theta/\tau^2$. Stacking the input rows
$\mathbf z_i^\top$ into the $n\times2$ matrix $\mathbf Z$, we obtain the
gradient
$\nabla\log\widetilde p(\boldsymbol\theta)=\mathbf Z^\top(\mathbf y-\mathbf p)-\boldsymbol\theta/\tau^2$.
Its geometry is transparent: each training point nudges $\boldsymbol\theta$
along $\mathbf z_i$ in proportion to its prediction residual $y_i-p_i$, and the
prior gently pulls the parameters back toward the origin. Differentiating a
second time yields the negative Hessian

$$
\mathbf H(\boldsymbol\theta)
=-\nabla^2\log\widetilde p(\boldsymbol\theta)
=\mathbf Z^\top\operatorname{diag}\!\big(p_i(1-p_i)\big)\mathbf Z
+\tau^{-2}\mathbf I.
$$

<p align="right">(36.8.3)</p>

<a id="eq_mdl-bayes-hessian" name="eq_mdl-bayes-hessian"></a>

Here the data term is a weighted Gram matrix of the inputs. Because each weight
$p_i(1-p_i)\le\tfrac14$ peaks at $p_i=\tfrac12$, the points the model is most
uncertain about contribute the most curvature. Adding the prior term
$\tau^{-2}\mathbf I$ lifts every eigenvalue by at least $\tau^{-2}$, so
$\mathbf H(\boldsymbol\theta)$ is strictly positive definite everywhere. Thus
the log posterior is strictly concave and has a unique maximum. Even when the
training data are linearly separable, that maximum stays finite, because the
log-likelihood is never positive while the quadratic prior penalty drops
without bound in every direction.

<a id="mdl-bayesian-computation-the-gradient-and-the-hessian-1" name="mdl-bayesian-computation-the-gradient-and-the-hessian-1"></a>

```python
def grad_log_joint(theta, Z=Z, y=y, prior_var=prior_var):
    """Gradient of log p(D, theta); one row per row of theta."""
    theta = np.atleast_2d(theta)
    return (y - sigmoid(theta @ Z.T)) @ Z - theta / prior_var

def neg_hessian(theta, Z=Z, y=y, prior_var=prior_var):
    """H(theta) = Z^T diag(p (1 - p)) Z + I / tau^2."""
    p = sigmoid(Z @ theta)
    return Z.T @ (Z * (p * (1 - p))[:, None]) + np.eye(2) / prior_var
```

With only two parameters, writing these derivatives by hand is painless. For
larger models, we would implement only $\log\widetilde p$ and let automatic
differentiation supply the gradient and Hessian.

Notice that every method in this section accesses the posterior solely through
$\widetilde p$, whether via its values, its gradient, or its Hessian.

#### The Posterior Mode and the Laplace Approximation <a id="subsec_mdl-bayes-laplace" name="subsec_mdl-bayes-laplace"></a>

Our first and cheapest approximation builds directly on an optimization we
already know how to run. The peak of the posterior is the MAP estimate, the
penalized fit from [Section 36.6](#sec_mdl-maximum_likelihood), and Newton's method,
$\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf H(\boldsymbol\theta)^{-1}\nabla\log\widetilde p(\boldsymbol\theta)$,
reaches it in just a few iterations. One extra Hessian evaluation then turns
that point estimate into a Gaussian distribution.

Specifically, we fit a Gaussian centered at the mode
$\boldsymbol\theta_{\mathrm{MAP}}$. Expanding $\log\widetilde p$ to second
order around $\boldsymbol\theta_{\mathrm{MAP}}$, with
$\mathbf H=\mathbf H(\boldsymbol\theta_{\mathrm{MAP}})$, gives

$$
\log\widetilde p(\boldsymbol\theta)
\approx\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})
-\tfrac12(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}})^\top
\mathbf H(\boldsymbol\theta-\boldsymbol\theta_{\mathrm{MAP}}).
$$

<p align="right">(36.8.4)</p>

<a id="eq_mdl-bayes-laplace-taylor" name="eq_mdl-bayes-laplace-taylor"></a>

There is no linear term because the gradient vanishes at the mode. Up to an
additive constant, the right-hand side is simply the log density of a Gaussian
with mean $\boldsymbol\theta_{\mathrm{MAP}}$ and covariance $\mathbf H^{-1}$.
Exponentiating therefore gives the **Laplace approximation**,

$$
p(\boldsymbol\theta\mid\mathcal D)
\approx\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1}).
$$

<p align="right">(36.8.5)</p>

<a id="eq_mdl-bayes-laplace" name="eq_mdl-bayes-laplace"></a>

For this approximation to be well defined, $\log\widetilde p$ must be twice
differentiable at an interior mode with a positive definite negative Hessian
$\mathbf H$, both of which hold here. Intuitively, a sharp peak has large
curvature and therefore produces a narrow Gaussian with small variance. The
Gaussian matches the location and local curvature of the posterior's peak, and
nothing else.

A one-dimensional example makes the behavior immediately visible. Consider the
skewed posterior $\mathrm{Gamma}(4,1)$, whose unnormalized density is
$\theta^3e^{-\theta}$ for $\theta>0$. Its log density, $3\log\theta-\theta$,
has derivative $3/\theta-1$, which vanishes at the mode $\theta=3$, and
negative second derivative $3/\theta^2=\tfrac13$ there. The Laplace
approximation is therefore $\mathcal N(3,3)$, with standard deviation
$\sqrt{3}\approx1.73$. Because the exact posterior has mean $4$ and variance
$4$, the Gaussian sits too far to the left, is too narrow, and even places
$\Phi(-\sqrt3)\approx4.2\%$ of its mass below $\theta=0$, where the true
density is zero ([Figure: The Laplace approximation for a skewed one-dimensional posterior, the…](#fig_mdl-prob-bayes-laplace)).

Applying the same calculation to a coin that landed 9 heads and 4 tails under a
uniform prior recovers the maximum likelihood estimate $9/13$ and its standard
error $0.128$ from [The Error Bar of the Coin](#subsec_mdl-coin-error-bar). Under a flat prior, in
fact, the Laplace approximation is simply the MLE paired with its asymptotic
error bar (Exercise
[Laplace and parameterization](#ex_mdl-bayesian-computation-laplace-parameterization)).

![The Laplace approximation for a skewed one-dimensional posterior, the Gamma(4,1) density with mode 3. Left: the quadratic fit to the log density matches its value, slope, and curvature at the mode and nothing else. Right: after exponentiating, the Laplace Gaussian $\mathcal{N}(3,3)$ matches the peak but misses the skew, placing 4.2% of its mass (shaded orange) below the support boundary $\theta=0$ where the posterior is zero, while underestimating the right tail; the true mean is 4.](img/mdl-prob-bayes-laplace.svg)

<a id="fig_mdl-prob-bayes-laplace" name="fig_mdl-prob-bayes-laplace"></a>

Notice that the unknown evidence never enters the calculation:
$\log p(\mathcal D)$ is an additive constant in
$\log p(\boldsymbol\theta\mid\mathcal D)$, so it vanishes upon differentiation.
Better still, integrating the exponential of the right-hand side of
[Eq. 36.8.4](#eq_mdl-bayes-laplace-taylor) even yields an estimate of the evidence
itself,
$p(\mathcal D)\approx\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})(2\pi)^{d/2}\det(\mathbf H)^{-1/2}$
in $d$ dimensions (Exercise [Estimating the evidence](#ex_mdl-bayesian-computation-evidence)).

Because the Laplace approximation uses only local derivatives at a single peak,
it is blind to skewness, heavy tails, parameter boundaries, and additional
modes, and it centers the distribution at the mode rather than the mean.
Scaling is also an issue: for a neural network with $d$ parameters, $\mathbf H$
has $d^2$ entries, so practical applications typically keep only its diagonal
or restrict the approximation to the last layer.

In code, ten Newton steps starting from the origin locate the mode, and a
single matrix inverse yields the Laplace covariance.

<a id="bayesian-computation-map-predictive" name="bayesian-computation-map-predictive"></a>

```python
theta_map = np.zeros(2)
for _ in range(10):                                   # Newton's method
    theta_map += np.linalg.solve(neg_hessian(theta_map),
                                 grad_log_joint(theta_map)[0])
laplace_cov = np.linalg.inv(neg_hessian(theta_map))
laplace_sd = np.sqrt(np.diag(laplace_cov))
laplace_rho = laplace_cov[0, 1] / (laplace_sd[0] * laplace_sd[1])
print('MAP                :', theta_map.round(3))
print('Laplace sd         :', laplace_sd.round(3))
print('Laplace correlation:', round(laplace_rho, 3))
```

The posterior mode lies at $(-2.14,\,1.12)$, a shallower line than the
generating parameters $(-3,1.5)$. The Laplace standard deviations are $1.00$
for the intercept and $0.46$ for the slope, placing the true values a little
less than one standard deviation away in each coordinate. Notice also the
strong negative correlation, $-0.86$: a steeper line must start lower to pass
through the same cloud of points.

#### A Grid Reference <a id="a-grid-reference" name="a-grid-reference"></a>

To see how accurate the Laplace approximation really is, we need the exact
posterior as a benchmark. With only two parameters, we can evaluate
$\log\widetilde p$ on a fine $m\times m$ grid, subtract the maximum for
numerical stability, exponentiate, and normalize the weights to sum to one. In
$d$ dimensions, such a lattice requires $m^d$ evaluations, so grid integration
is purely a low-dimensional reference. Even in two dimensions we must know
where to place the box: we center the grid at $\boldsymbol\theta_{\mathrm{MAP}}$
and span seven Laplace standard deviations in each direction, leaving only a
negligible tail outside.

<a id="bayesian-computation-grid" name="bayesian-computation-grid"></a>

```python
k, m = 7, 241                    # half-width in Laplace sds, points per axis
grid_axes = [np.linspace(c - k * s, c + k * s, m)
             for c, s in zip(theta_map, laplace_sd)]
B0, B1 = np.meshgrid(*grid_axes, indexing='ij')
grid_theta = np.stack([B0.ravel(), B1.ravel()], axis=1)
grid_logp = log_joint(grid_theta)
grid_weight = np.exp(grid_logp - grid_logp.max())
grid_weight /= grid_weight.sum()
post_mean = grid_weight @ grid_theta
centered = grid_theta - post_mean
post_cov = (centered * grid_weight[:, None]).T @ centered
post_sd = np.sqrt(np.diag(post_cov))
post_rho = post_cov[0, 1] / (post_sd[0] * post_sd[1])
print('grid mean       :', post_mean.round(3), '  MAP:', theta_map.round(3))
print('grid sd         :', post_sd.round(3), '  Laplace:', laplace_sd.round(3))
print('grid correlation:', round(post_rho, 3))
print('(mean - MAP)/sd :', ((post_mean - theta_map) / post_sd).round(2))
```

The grid exposes the skewness that Laplace missed. The posterior mean of the
slope, $1.24$, sits a quarter of a posterior standard deviation above the MAP
estimate of $1.12$, while the intercept's mean, $-2.35$, sits a fifth of a
standard deviation below its MAP. The Laplace standard deviations are $4$ to
$5\%$ too narrow, and the correlation agrees to two digits. Those width errors
are modest; the more consequential discrepancy is that the posterior is skewed
toward steeper lines, so its mean and its mode do not coincide.

#### The Plug-in and the Posterior Predictive <a id="the-plug-in-and-the-posterior-predictive" name="the-plug-in-and-the-posterior-predictive"></a>

We can now answer our opening question directly. The *plug-in* prediction
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$
relies on the mode alone, whereas the posterior predictive
[Eq. 36.8.1](#eq_mdl-bayes-predictive) averages
$\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)$ across the grid
using the posterior weights. Let us compare both predictions at three test
inputs, $x_\star\in\{-3,2,7\}$, lying below, inside, and above the training
data, alongside the interval containing the middle 90% of predictions across
plausible parameter vectors.

<a id="mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1" name="mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-1"></a>

```python
x_new = np.array([-3.0, 2.0, 7.0])
Z_new = np.column_stack([np.ones(len(x_new)), x_new])
grid_probs = sigmoid(grid_theta @ Z_new.T)     # each grid vector's answer
plug_in = sigmoid(Z_new @ theta_map)
predictive = grid_weight @ grid_probs
for j, x0 in enumerate(x_new):
    order = np.argsort(grid_probs[:, j])
    cdf = np.cumsum(grid_weight[order])
    lo, hi = grid_probs[order[np.searchsorted(cdf, [0.05, 0.95])], j]
    print(f'x={x0:+.0f}: plug-in {plug_in[j]:.4f}, predictive '
          f'{predictive[j]:.4f}, middle 90%: [{lo:.2g}, {hi:.4f}]')
a = grid_theta @ Z_new[0]                      # logits at x = -3
mu = grid_weight @ a
s2 = grid_weight @ (a - mu)**2
print(f'x=-3, log scale: plug-in {np.log(plug_in[0]):.2f}, '
      f'mean logit {mu:.2f}, plus s^2/2 {mu + s2 / 2:.2f},')
print(f'                 log E[e^a] {np.log(grid_weight @ np.exp(a)):.2f}, '
      f'predictive {np.log(predictive[0]):.2f}')
```

Inside the training range at $x_\star=2$, the two predictions ($0.524$ and
$0.529$) agree to within $0.01$, and the plausible parameter vectors span a
moderate range from $0.32$ to $0.74$. Far outside the data at $x_\star=-3$, the
middle 90% of plausible predictions stretch across more than three orders of
magnitude, from $4\times10^{-5}$ to $0.09$, and the posterior predictive
($0.019$) is $4.6$ times the plug-in value ($0.0041$). At $x_\star=7$, the same
amplification occurs for the probability of label $0$ ($0.017$ versus $0.003$).
Because probabilities this close to $0$ or $1$ are easiest to compare on the
log-odds scale $\log\frac{P}{1-P}$, we plot both curves across a wider range
with the training inputs marked along the bottom.

<a id="mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2" name="mdl-bayesian-computation-the-plug-in-and-the-posterior-predictive-2"></a>

```python
def log_odds(p):
    return np.log(p) - np.log1p(-p)

xs = np.linspace(-4, 8, 121)
Z_xs = np.column_stack([np.ones_like(xs), xs])
plug_xs = Z_xs @ theta_map                       # log-odds of the plug-in
pred_xs = log_odds(grid_weight @ sigmoid(grid_theta @ Z_xs.T))
rug = np.full(n, min(plug_xs.min(), pred_xs.min()) - 1)
d2l.plot([xs, xs, x], [plug_xs, pred_xs, rug],
         xlabel='x', ylabel='log-odds of y = 1', fmts=('-', 'm--', 'k|'),
         legend=['plug-in (MAP)', 'posterior predictive', 'training inputs'],
         figsize=(5, 3))
```

On the log-odds scale, the plug-in prediction is simply the straight line
$\theta_0+\theta_1x$. Inside $[0,4]$, the posterior predictive hugs that line;
outside the training data, it bends back toward zero. Two competing effects
create this gap. First, the posterior mean has a steeper slope than the MAP
estimate, which pushes extreme predictions *away* from $\tfrac12$. Second,
averaging the sigmoid over a spread of logits pulls predictions *toward*
$\tfrac12$: far from the data, plausible parameter vectors with shallower
slopes produce much larger probabilities than the typical vector, and those
larger probabilities dominate the average.

Which effect wins, and by how much? A quick back-of-the-envelope calculation
estimates the size of the averaging effect. Where the probability is small,
$\operatorname{sigmoid}(a)\approx e^a$, so the predictive probability is
roughly the posterior average of $e^a$ for the logit
$a=\mathbf z_\star^\top\boldsymbol\theta$. If $a$ were Gaussian with mean $\mu$
and variance $s^2$, its moment generating function would give
$\mathbb{E}[e^a]=e^{\mu+s^2/2}$, raising the log-probability by $s^2/2$ above
the value at the mean logit. At $x_\star=-3$, the grid gives $s^2/2=2.87$,
which would predict a factor of $e^{2.87}\approx18$. Yet the actual factor is
$4.6$, a rise of only $1.51$ on the log scale. Where did the missing $1.36$
nats go? The last two lines of the code above walk from the plug-in to the
posterior predictive one step at a time:

| step at $x_\star=-3$ | log-probability | change |
|:--|:--:|--:|
| plug-in: the logit at the mode | $-5.49$ | |
| the posterior mean of the logit | $-6.06$ | $-0.57$ |
| add $s^2/2$, as for a Gaussian logit | $-3.19$ | $+2.87$ |
| average $e^a$ over the logit's actual distribution | $-3.66$ | $-0.47$ |
| average $\operatorname{sigmoid}(a)$ instead of $e^a$: the predictive | $-3.98$ | $-0.32$ |

Three downward corrections account for the entire difference between $2.87$ and
$1.51$. First, the $s^2/2$ boost starts from the mean logit rather than the
plug-in logit, and the steeper posterior mean sits $0.57$ lower. Second, the
logit is skewed rather than Gaussian: it has a long tail toward very negative
values and a shorter tail toward zero, where the average of $e^a$ gets almost
all of its mass, trimming another $0.47$. Third, the vectors that dominate the
average have probabilities at $x_\star=-3$ that are no longer tiny, so the
sigmoid bends below $e^a$ and subtracts the final $0.32$. Altogether,
$2.87-0.57-0.47-0.32=1.51$.

The Gaussian calculation is therefore a useful guide rather than an exact law:
it gets the direction, the rough scale, and the asymptotic dependence on
$x_\star$ right. Specifically, the logit variance
$\textrm{Var}(\theta_0)+2x_\star\textrm{Cov}(\theta_0,\theta_1)+x_\star^2\textrm{Var}(\theta_1)$
grows quadratically with distance from the data, whereas the mean shift grows
only linearly. Far from the training inputs, the variance term inevitably wins,
while inside the data both effects remain negligible (Exercise
[Moderated predictions](#ex_mdl-bayesian-computation-moderated-predictions)).

Notice that the larger predictive probability is not necessarily closer to the
data-generating truth. The true line gives
$\operatorname{sigmoid}(-3-1.5\cdot3)=\operatorname{sigmoid}(-7.5)\approx0.0006$
at $x_\star=-3$, which lies below both the plug-in and the posterior predictive
because twenty points cannot pin down the slope and the prior shrinks it toward
zero. That true probability does fall comfortably inside the 90% posterior
interval, as expected for a typical dataset. The posterior predictive does not
claim to know the true parameter; rather, it gives the exact probability of
$y_\star=1$ averaged over all parameter vectors consistent with the prior and
the twenty observations. The rest of this section asks how to compute such
averages when the parameter space is too large for a grid.

### Rejection and Importance Sampling <a id="sec_mdl-bayes-importance" name="sec_mdl-bayes-importance"></a>

The Laplace approximation is fast, but it centers on the mode and ignores
skewness. If we could draw samples directly from the exact posterior, their
empirical average would estimate any posterior expectation cleanly, capturing
skewness and tails automatically. The two methods in this section turn draws
from a tractable *proposal* distribution $q$ into exact or weighted draws from
the posterior, relying only on the ratio $\widetilde p/q$.

#### Rejection Sampling <a id="subsec_mdl-bayes-rejection" name="subsec_mdl-bayes-rejection"></a>

The simplest exact sampler draws candidates from $q$, keeps some, and discards
the rest. Choose a proposal $q$ that is easy to sample and evaluate, along with
a constant $M$ such that $Mq(\boldsymbol\theta)\ge\widetilde p(\boldsymbol\theta)$
for every $\boldsymbol\theta$, forming an envelope above the unnormalized
posterior. For each draw $\boldsymbol\theta\sim q$, we keep it with probability

$$
a(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}{M\,q(\boldsymbol\theta)}.
$$

<p align="right">(36.8.6)</p>

<a id="eq_mdl-bayes-rejection" name="eq_mdl-bayes-rejection"></a>

Geometrically, the acceptance probability is the ratio of the target height to
the envelope height at the proposed point. Every accepted draw is an exact
sample from $p(\boldsymbol\theta\mid\mathcal D)$, and the overall acceptance
rate is $p(\mathcal D)/M$. The verification takes two lines: a proposal lands
in an infinitesimal region $d\boldsymbol\theta$ around $\boldsymbol\theta$ with
probability $q(\boldsymbol\theta)\,d\boldsymbol\theta$ and is accepted with
probability $a(\boldsymbol\theta)$, so the joint probability of landing there
and being kept is $\widetilde p(\boldsymbol\theta)\,d\boldsymbol\theta/M$.
Integrating over all $\boldsymbol\theta$ yields the marginal acceptance
probability $\int\widetilde p/M=p(\mathcal D)/M$, and dividing the joint
density by this marginal gives the conditional density of a kept draw,
$\widetilde p(\boldsymbol\theta)/p(\mathcal D)=p(\boldsymbol\theta\mid\mathcal D)$.

Crucially, the unknown evidence appears only in the acceptance rate, never in
the accept-or-reject rule itself. If we choose the prior as the proposal $q$,
then $\widetilde p/q$ is simply the likelihood and $M$ is its maximum value: we
draw parameter vectors from the prior and keep each with probability equal to
its likelihood divided by the maximum likelihood.

To see how quickly rejection sampling degrades as data accumulate, consider the
coin with 9 heads and 4 tails under a uniform prior. The likelihood
$\theta^9(1-\theta)^4$ peaks at $\theta=9/13$ with height
$M=(9/13)^9(4/13)^4\approx3.3\times10^{-4}$, while the evidence is
$p(\mathcal D)=\int_0^1\theta^9(1-\theta)^4\,d\theta=9!\,4!/14!\approx1.0\times10^{-4}$,
giving an acceptance rate of $0.305$. Multiply the data by ten (90 heads and 40
tails) and the acceptance rate falls to $0.10$; multiply by a hundred and it
drops to $0.03$. Because the posterior width shrinks like $1/\sqrt n$ while the
prior stays fixed, the acceptance rate decays as $1/\sqrt n$ in one dimension
and as $n^{-d/2}$ in $d$ dimensions. A quick simulation with 100,000 draws from
the uniform prior confirms the calculation.

<a id="mdl-bayesian-computation-rejection-sampling" name="mdl-bayesian-computation-rejection-sampling"></a>

```python
N = 100_000
theta_coin = rng.random(N)                    # draws from the uniform prior
lik = theta_coin**9 * (1 - theta_coin)**4     # likelihood of 9 heads, 4 tails
M = (9 / 13)**9 * (4 / 13)**4                 # its maximum, at theta = 9/13
kept = theta_coin[rng.random(N) < lik / M]
print(f'acceptance {len(kept) / N:.3f}, mean {kept.mean():.3f}, '
      f'sd {kept.std():.3f}')
```

Two serious obstacles limit rejection sampling in practice. First, we must know
a valid upper bound $M$, which is rarely available outside simple models.
Second, even with a fixed number of observations per parameter, the acceptance
rate decays at least exponentially with the dimension $d$.

#### Importance Weights <a id="importance-weights" name="importance-weights"></a>

Rejection sampling throws away most of the draws it generates. Rather than
using the ratio $w=\widetilde p/q$ to flip a coin and discard candidates, we
can keep every draw and weight it by $w$. To see why this works, express any
posterior expectation as a ratio of two integrals and multiply and divide by
$q$ inside both:

$$
\begin{aligned}
\mathbb{E}_{p(\cdot\mid\mathcal D)}[h(\boldsymbol\theta)]
&=\frac{\int h\,\widetilde p\,d\boldsymbol\theta}{\int\widetilde p\,d\boldsymbol\theta}
=\frac{\int h\,\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta}
      {\int\frac{\widetilde p}{q}\,q\,d\boldsymbol\theta} \\
&=\frac{\mathbb{E}_q[w(\boldsymbol\theta)h(\boldsymbol\theta)]}
     {\mathbb{E}_q[w(\boldsymbol\theta)]},
\qquad
w(\boldsymbol\theta)=\frac{\widetilde p(\boldsymbol\theta)}
                           {q(\boldsymbol\theta)}.
\end{aligned}
$$

<p align="right">(36.8.7)</p>

<a id="eq_mdl-bayes-importance" name="eq_mdl-bayes-importance"></a>

The denominator $\mathbb{E}_q[w]$ equals the unknown evidence
$p(\mathcal D)=\int\widetilde p$, and we never need to compute it explicitly
because the same normalizing constant scales both numerator and denominator.
Replacing the two expectations with sample averages over draws
$\boldsymbol\theta_1,\ldots,\boldsymbol\theta_N\sim q$ gives
**self-normalized importance sampling**,
$\sum_sw_sh(\boldsymbol\theta_s)/\sum_sw_s$. By the law of large numbers, this
ratio converges to the exact posterior expectation as $N\to\infty$, though at
finite $N$ it carries a small bias because it is a ratio of two random
averages. Since products of many likelihood terms quickly underflow in floating
point, we always compute log-weights and subtract the largest log-weight before
exponentiating, just as in the log-sum-exp trick. When $q$ is the prior, the
importance weight reduces to the likelihood: every prior draw is weighted by
how well it explains the observed data.

#### The Effective Sample Size <a id="the-effective-sample-size" name="the-effective-sample-size"></a>

Keeping every draw does not mean every draw helps equally. A weighted sample in
which a single draw carries nearly all the weight is effectively worth just one
draw, no matter how large $N$ is. To quantify this, we define the
**effective sample size** (ESS) from the normalized weights
$\bar w_s=w_s/\sum_rw_r$:

$$
N_{\mathrm{eff}}=\frac{1}{\sum_{s=1}^N\bar w_s^2}.
$$

<p align="right">(36.8.8)</p>

<a id="eq_mdl-bayes-is-ess" name="eq_mdl-bayes-is-ess"></a>

When all weights are equal ($\bar w_s=1/N$), $N_{\mathrm{eff}}=N$; when one
draw takes all the weight, $N_{\mathrm{eff}}=1$. Roughly speaking, the ESS
estimates how many independent draws from the exact posterior the weighted
sample is worth. As we will soon see, however, it can still mislead in two
important ways.

**Proposition.** As $N\to\infty$,

$$
\frac{N_{\mathrm{eff}}}{N}\to\frac{(\mathbb{E}_q[w])^2}{\mathbb{E}_q[w^2]}
=\frac{1}{1+\chi^2(p\,\|\,q)},
\qquad
\chi^2(p\,\|\,q)=\int\frac{p^2}{q}\,d\boldsymbol\theta-1,
$$

<p align="right">(36.8.9)</p>

<a id="eq_mdl-bayes-ess-limit" name="eq_mdl-bayes-ess-limit"></a>

where $p$ is the normalized posterior. For the same proposal $q$, this limiting
efficiency is always at least the acceptance rate $p(\mathcal D)/M$ of
rejection sampling.

**Proof.** Dividing numerator and denominator of [Eq. 36.8.8](#eq_mdl-bayes-is-ess)
by $N^2$ gives
$N_{\mathrm{eff}}/N=(\frac1N\sum_sw_s)^2/(\frac1N\sum_sw_s^2)$, and the law
of large numbers applies to both averages. Substituting $w=p(\mathcal D)\,p/q$
yields $\mathbb{E}_q[w^2]=p(\mathcal D)^2\int p^2/q$ and
$\mathbb{E}_q[w]=p(\mathcal D)$, giving the $\chi^2$-divergence expression.
Finally, since $w\le M$, we have $\mathbb{E}_q[w^2]\le M\,\mathbb{E}_q[w]$, so
the limit is at least $\mathbb{E}_q[w]/M=p(\mathcal D)/M$. $\blacksquare$

The ESS is therefore an empirical measure of how closely $q$ matches $p$. In
the large-$N$ limit, importance sampling retains at least as many effective
draws as rejection sampling accepts, without ever needing an envelope bound $M$.
Returning to the coin with a uniform prior proposal,
$\mathbb{E}_q[w^2]=\int_0^1\theta^{18}(1-\theta)^8\,d\theta$, which gives a
limiting ESS fraction of $0.42$ compared with the rejection acceptance rate of
$0.305$. We can reuse the exact same draws from the rejection cell and simply
reweight them instead of discarding two-thirds of them.

<a id="mdl-bayesian-computation-the-effective-sample-size" name="mdl-bayesian-computation-the-effective-sample-size"></a>

```python
w = lik / lik.sum()                           # normalized weights
post_coin = w @ theta_coin
print(f'ESS fraction {1 / (w @ w) / N:.3f}, mean {post_coin:.3f}, '
      f'sd {np.sqrt(w @ (theta_coin - post_coin)**2):.3f}')
```

The limiting formula also exposes how sharply a poorly scaled proposal can
fail. For a one-dimensional Gaussian target with standard deviation $s_p$ and a
centered Gaussian proposal with standard deviation $s_q=rs_p$, the limiting ESS
fraction is $\sqrt{2r^2-1}/r^2$ (Exercise
[Predicting the weight ESS](#ex_mdl-bayesian-computation-weight-ess)). That curve equals $0.83$ at
$r=0.8$, peaks at $1$ when $r=1$, and declines gently to $0.66$ at $r=2$ and
$0.46$ at $r=3$. For $r\le1/\sqrt2$, however, it collapses abruptly to zero
because $\mathbb{E}_q[w^2]=\infty$. A proposal that is too narrow fails far
more catastrophically than one that is too wide.

Two conditions guarantee that the importance identity
[Eq. 36.8.7](#eq_mdl-bayes-importance) holds: $q(\boldsymbol\theta)>0$ everywhere
$\widetilde p(\boldsymbol\theta)>0$, and $\mathbb{E}_q|wh|<\infty$. For a
central limit theorem, and hence $O(1/\sqrt N)$ error bars, we additionally need
$\mathbb{E}_q[w^2]$ and $\mathbb{E}_q[w^2h^2]$ to be finite. Even when those
conditions hold, the finite-sample ESS can be dangerously optimistic, as
[Figure: Importance sampling of a two-mode target using two different…](#fig_mdl-prob-bayes-importance) illustrates.

![Importance sampling of a two-mode target using two different proposals; stems show the normalized weights of 24 draws. Left: a narrow proposal never visits the right-hand mode, so its weights look nearly uniform (ESS 23 of 24) even though its estimate is badly wrong. Right: a broader proposal covers both modes; its weights are less uniform (ESS 17 of 24), yet its estimate is far more accurate. The ESS measures weight inequality, not whether the proposal found all of the posterior mass.](img/mdl-prob-bayes-importance.svg)

<a id="fig_mdl-prob-bayes-importance" name="fig_mdl-prob-bayes-importance"></a>

#### Proposals for the Logistic Posterior <a id="proposals-for-the-logistic-posterior" name="proposals-for-the-logistic-posterior"></a>

How should we choose a proposal for our logistic regression posterior? Let us
compare two Gaussians, the prior with 20,000 draws and the Laplace approximation
with 5,000 draws, by recording the ESS as a fraction of the draws, the largest
normalized weight, and the error in the estimated posterior mean relative to
the grid reference, measured in units of posterior standard deviations.

<a id="bayesian-computation-importance" name="bayesian-computation-importance"></a>

```python
def gaussian_logpdf(samples, mean, cov):
    diff = samples - mean
    _, logdet = np.linalg.slogdet(cov)
    maha = np.einsum('ni,ij,nj->n', diff, np.linalg.inv(cov), diff)
    return -0.5 * (len(mean) * np.log(2 * np.pi) + logdet + maha)

def importance(log_target, mean, cov, N):
    """Self-normalized importance sampling from a Gaussian proposal."""
    samples = rng.multivariate_normal(mean, cov, N)
    log_w = log_target(samples) - gaussian_logpdf(samples, mean, cov)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return w @ samples, 1 / (w @ w), w.max()

for name, mean, cov, N in [('prior', np.zeros(2), prior_var * np.eye(2), 20000),
                           ('Laplace', theta_map, laplace_cov, 5000)]:
    estimate, ess, w_max = importance(log_joint, mean, cov, N)
    error = np.abs(estimate - post_mean) / post_sd
    print(f'{name:8s}: ESS {ess / N:.1%} of {N}, largest weight '
          f'{w_max:.4f}, error in sds {error.round(3)}')
```

Using the prior as the proposal yields an ESS of only about 4% of the
draws, because most prior samples land where the likelihood is negligible.
Aiming the proposal at the posterior with the Laplace Gaussian raises the ESS
dramatically: typically 80% to 90% of the draws are effective, although an
occasional run falls far lower.
Both proposals usually estimate the posterior mean within a few hundredths of a
posterior standard deviation of the grid reference, and rarely err by more than
$0.15$.

Yet the Laplace proposal hides a subtle defect that a typical ESS printout
never reveals. Far from the origin, the posterior's tails are governed by the
prior: along any ray $\boldsymbol\theta=t\mathbf v$, the log-likelihood decays
at most linearly in $t$ (Exercise
[Tails of the logistic posterior](#ex_mdl-bayesian-computation-posterior-tails)), whereas the log prior
decays quadratically as $-t^2/(2\tau^2)$. Consequently, for a Gaussian proposal
$\mathcal N(\mathbf m,\mathbf S)$, the integral
$\mathbb{E}_q[w^2]=\int\widetilde p^2/q$ diverges whenever any eigenvalue of
$\mathbf S$ falls below $\tau^2/2=2$. Here both eigenvalues of the Laplace
covariance (roughly $1.17$ and $0.05$) lie well below $2$, so the importance
weights have infinite variance in *every* direction, not just along a single
thin axis.

Why did our 5,000-draw run look so healthy? Because the region where the
weights blow up sits many Laplace standard deviations away, so most runs of
5,000 draws never stumble into it. In a few runs out of a hundred, however, a
single distant draw captures a huge share of the total weight and the ESS
plummets. A single run cannot expose this instability; only repeated runs or a
tail analysis can. Two simple fixes restore finite weight variance: replacing
the Gaussian with a heavier-tailed Student-$t$ proposal (Exercise
[Tails of the logistic posterior](#ex_mdl-bayesian-computation-posterior-tails)), or using a *defensive
mixture* such as
$q=0.9\,\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},\mathbf H^{-1})+0.1\,\text{prior}$.
Because the mixture density is always at least one-tenth of the prior density,
every weight is bounded above by ten times the likelihood, which never exceeds
$1$.

Importance sampling cancels the unknown evidence automatically, but it still
demands a single global proposal $q$ that covers the entire posterior. In high
dimensions, no simple global distribution can do that.

### Markov Chain Monte Carlo <a id="sec_mdl-bayes-mcmc" name="sec_mdl-bayes-mcmc"></a>

Rather than searching for one global proposal that blankets the whole
posterior, we can explore the parameter space through local moves, designing a
random walk that spends time in each region in proportion to its posterior
mass. Such a walk is a *Markov chain*: its next state depends only on its
current state through a *transition rule*
$T(\boldsymbol\theta'\mid\boldsymbol\theta)$, the probability of moving from
$\boldsymbol\theta$ to $\boldsymbol\theta'$. A distribution $\pi$ is
*stationary* for the chain if drawing the current state from $\pi$ leaves the
next state distributed as $\pi$ as well:

$$
\sum_{\boldsymbol\theta}\pi(\boldsymbol\theta)\,
T(\boldsymbol\theta'\mid\boldsymbol\theta)=\pi(\boldsymbol\theta')
\quad\text{for every }\boldsymbol\theta',
$$

<p align="right">(36.8.10)</p>

<a id="eq_mdl-bayes-stationary" name="eq_mdl-bayes-stationary"></a>

where the sum becomes an integral for continuous parameters. Our goal is to
construct a simple transition rule whose stationary distribution is the
posterior.

#### The Metropolis Rule <a id="the-metropolis-rule" name="the-metropolis-rule"></a>

The Metropolis algorithm builds such a chain from any symmetric proposal
$g(\boldsymbol\theta'\mid\boldsymbol\theta)=g(\boldsymbol\theta\mid\boldsymbol\theta')$,
such as a local Gaussian step
$\boldsymbol\theta'=\boldsymbol\theta+\mathbf L\boldsymbol\epsilon$. From the
current state $\boldsymbol\theta$, we propose a candidate
$\boldsymbol\theta'\sim g(\cdot\mid\boldsymbol\theta)$. If the candidate has
higher or equal posterior density,
$\widetilde p(\boldsymbol\theta')\ge\widetilde p(\boldsymbol\theta)$, we always
move to $\boldsymbol\theta'$. If it moves downhill, we accept it with
probability $\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$
and otherwise remain at $\boldsymbol\theta$. Crucially, a rejected proposal
repeats the current state, and that repeat counts as the next state in the
chain ([Figure: A Metropolis random walk on posterior contours](#fig_mdl-prob-bayes-metropolis)).

![A Metropolis random walk on posterior contours. From the starting square, each step proposes a local move: uphill moves are always accepted (path), downhill moves are accepted probabilistically, and rejected proposals (crosses) leave the chain in place for another step. In the long run, the fraction of time spent in any region matches its posterior mass.](img/mdl-prob-bayes-metropolis.svg)

<a id="fig_mdl-prob-bayes-metropolis" name="fig_mdl-prob-bayes-metropolis"></a>

Hastings (Hastings, 1970) generalized the rule to asymmetric proposals by
multiplying the density ratio by a correction factor,
$g(\boldsymbol\theta\mid\boldsymbol\theta')/g(\boldsymbol\theta'\mid\boldsymbol\theta)$,
that compensates for any directional bias in the proposal. A candidate is then
accepted with probability

$$
\alpha(\boldsymbol\theta,\boldsymbol\theta')
=\min\!\left(1,
\frac{\widetilde p(\boldsymbol\theta')\,
      g(\boldsymbol\theta\mid\boldsymbol\theta')}
     {\widetilde p(\boldsymbol\theta)\,
      g(\boldsymbol\theta'\mid\boldsymbol\theta)}\right).
$$

<p align="right">(36.8.11)</p>

<a id="eq_mdl-bayes-mh" name="eq_mdl-bayes-mh"></a>

Moves toward states that the proposal rarely visits are accepted more readily,
and when $g$ is symmetric the correction factor equals $1$. Once again, the
unknown evidence cancels in the ratio of $\widetilde p$ values.

The smallest possible chain illustrates why counting rejections is essential.
Consider two states with target distribution $\pi=(\tfrac14,\tfrac34)$, and a
symmetric proposal that always suggests the *other* state. From state $1$, the
target ratio is $3$, so the chain always jumps to state $2$. From state $2$,
the ratio is $\tfrac13$, so it jumps to state $1$ with probability $\tfrac13$
and stays at state $2$ with probability $\tfrac23$. Writing the transition
matrix with rows for the current state, we can check stationarity directly:

$$
\mathbf T=\begin{pmatrix}0&1\\\tfrac13&\tfrac23\end{pmatrix},
\qquad
\left(\tfrac14,\,\tfrac34\right)\mathbf T
=\left(\tfrac34\cdot\tfrac13,\;\tfrac14+\tfrac34\cdot\tfrac23\right)
=\left(\tfrac14,\,\tfrac34\right).
$$

If we discarded rejections and recorded only accepted moves, the sequence would
simply alternate $2, 1, 2, 1$, yielding $(\tfrac12,\tfrac12)$ instead of
$(\tfrac14,\tfrac34)$. It is precisely the repeated visits to state $2$ after
rejections that give state $2$ its proper weight
([Figure: The two-state Metropolis chain with target $\pi=(1/4,3/4)$](#fig_mdl-prob-bayes-two-state)).

![The two-state Metropolis chain with target $\pi=(1/4,3/4)$. The probability flow from state 1 to state 2 is $\frac14\cdot1$ and the return flow is $\frac34\cdot\frac13$; both equal $1/4$, so the occupation $(1/4,3/4)$ is preserved at every step. The self-loop represents rejected moves from state 2; recording only accepted moves would give $(1/2,1/2)$.](img/mdl-prob-bayes-two-state.svg)

<a id="fig_mdl-prob-bayes-two-state" name="fig_mdl-prob-bayes-two-state"></a>

#### Detailed Balance and Stationarity <a id="detailed-balance-and-stationarity" name="detailed-balance-and-stationarity"></a>

[Figure: The two-state Metropolis chain with target $\pi=(1/4,3/4)$](#fig_mdl-prob-bayes-two-state) captures the core mechanism behind
Metropolis–Hastings: in one step, the probability mass flowing from state $1$
to state $2$ equals the probability mass flowing back, so neither state gains
nor loses probability. When this pairwise equilibrium holds for every pair of
states, the target distribution is guaranteed to be stationary. If you remember
one theoretical result from this section, make it this one.

**Proposition.** If a transition rule satisfies *detailed balance*,

$$
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
=\pi(\boldsymbol\theta')\,T(\boldsymbol\theta\mid\boldsymbol\theta')
\quad\text{for all }\boldsymbol\theta,\boldsymbol\theta',
$$

<p align="right">(36.8.12)</p>

<a id="eq_mdl-bayes-detailed-balance" name="eq_mdl-bayes-detailed-balance"></a>

then $\pi$ is stationary for the chain. Moreover, the Metropolis–Hastings chain
satisfies detailed balance with $\pi\propto\widetilde p$.

**Proof.** Summing both sides of [Eq. 36.8.12](#eq_mdl-bayes-detailed-balance) over
$\boldsymbol\theta$ yields the left-hand side of
[Eq. 36.8.10](#eq_mdl-bayes-stationary), while the right-hand side simplifies to
$\pi(\boldsymbol\theta')\sum_{\boldsymbol\theta}T(\boldsymbol\theta\mid\boldsymbol\theta')=\pi(\boldsymbol\theta')$
because the transition probabilities from $\boldsymbol\theta'$ sum to $1$. For
the second claim, detailed balance is automatic when
$\boldsymbol\theta'=\boldsymbol\theta$. When
$\boldsymbol\theta'\ne\boldsymbol\theta$, a move occurs if and only if
$\boldsymbol\theta'$ is proposed and accepted, so

$$
\begin{aligned}
\pi(\boldsymbol\theta)\,T(\boldsymbol\theta'\mid\boldsymbol\theta)
&=\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta)\,
\alpha(\boldsymbol\theta,\boldsymbol\theta') \\
&=\min\big\{\pi(\boldsymbol\theta)\,g(\boldsymbol\theta'\mid\boldsymbol\theta),\;
\pi(\boldsymbol\theta')\,g(\boldsymbol\theta\mid\boldsymbol\theta')\big\},
\end{aligned}
$$

which is visibly symmetric in $\boldsymbol\theta$ and $\boldsymbol\theta'$.
Because the normalizing constant of $\pi$ cancels inside $\alpha$, we can
substitute $\widetilde p$ for $\pi$. $\blacksquare$

The key algebraic step is pulling $\pi g$ inside the minimum, which reveals the
symmetry at a glance. On a continuous state space, the point mass of rejected
moves requires slightly more care (Exercise
[Metropolis–Hastings acceptance](#ex_mdl-bayesian-computation-mh-acceptance)).

Stationarity alone does not guarantee that a chain converges to $\pi$ from an
arbitrary starting point. The chain must also be able to reach every region of
positive posterior mass, and it must not cycle deterministically between
regions. Under these two mild conditions, the long-run fraction of time the
chain spends in any region converges to its posterior probability.

Implementing Metropolis takes only a few lines. Below we shape the Gaussian
proposal using the Cholesky factor of the Laplace covariance,
$\mathbf L\mathbf L^\top=\mathbf H^{-1}$.

<a id="bayesian-computation-metropolis" name="bayesian-computation-metropolis"></a>

```python
def metropolis(log_target, start, proposal_chol, n_steps):
    current = np.array(start, dtype=float)
    current_logp = log_target(current)
    states, accepted = np.empty((n_steps, len(current))), 0
    for t in range(n_steps):
        proposal = current + proposal_chol @ rng.standard_normal(len(current))
        proposal_logp = log_target(proposal)
        if np.log(rng.random()) < proposal_logp - current_logp:   # accept
            current, current_logp = proposal, proposal_logp
            accepted += 1
        states[t] = current            # a rejection repeats the state
    return states, accepted / n_steps
```

We launch four independent chains of 12,000 steps each from over-dispersed
starting points scattered twice as widely as the Laplace Gaussian,
$\boldsymbol\theta_{\mathrm{MAP}}+2\mathbf L\boldsymbol\epsilon$, proposing
steps of size $1.1\,\mathbf L\boldsymbol\epsilon$. Because early states still
remember where each chain began, we discard the first 2,000 iterations of each
chain, the *warm-up* period, before computing averages.

<a id="mdl-bayesian-computation-detailed-balance-and-stationarity-1" name="mdl-bayesian-computation-detailed-balance-and-stationarity-1"></a>

```python
def run_chains(scale, n_chains=4, n_steps=12000, warmup=2000):
    L = np.linalg.cholesky(laplace_cov)
    chains, rates = [], []
    for _ in range(n_chains):
        start = theta_map + 2 * L @ rng.standard_normal(2)  # over-dispersed
        states, rate = metropolis(log_joint, start, scale * L, n_steps)
        chains.append(states[warmup:])
        rates.append(rate)
    return np.array(chains), np.array(rates)

chains, rates = run_chains(1.1)
print('acceptance rates:', rates.round(3))
```

Roughly half of all proposals are accepted across every chain. Remember that
the Metropolis acceptance rule, not the Gaussian proposal, determines the
stationary distribution, so a badly shaped proposal would slow the chain down
without introducing bias.

#### Diagnostics for Markov Chain Mixing <a id="subsec_mdl-bayes-mcmc-diagnostics" name="subsec_mdl-bayes-mcmc-diagnostics"></a>

Unlike independent samples, consecutive states in a Markov chain are
correlated, and every chain begins wherever we initialize it. Before trusting
any average computed from a chain, we ask three diagnostic questions and answer
each with a concrete metric.

*Have the chains forgotten their starting points and converged to the same
distribution?* Visually, a trace plot of each chain exposes sticking or drift,
while $\widehat R$ quantifies disagreement across chains. Given multiple chains
of $N$ states each, let $W$ denote the average within-chain variance and $B$
denote $N$ times the variance of the chain means. Then

$$
\widehat R^2=\frac{\frac{N-1}{N}W+\frac1NB}{W}.
$$

<p align="right">(36.8.13)</p>

<a id="eq_mdl-bayes-split-rhat" name="eq_mdl-bayes-split-rhat"></a>

The numerator estimates the total posterior variance and tends to overestimate
it while the chains remain separated, whereas $W$ underestimates it while each
chain has explored only a piece of the posterior. Thus $\widehat R$ compares
two variance estimates and approaches $1$ as the chains mix together. In
practice, we compute **split $\widehat R$** by splitting every chain into two
halves first, so that even a single drifting chain registers as two disagreeing
chains. Staying within $0.01$ of $1$ is necessary before trusting the output,
though never sufficient on its own: chains that all miss the same distant mode
will happily agree with one another.

*How many independent draws are these correlated states actually worth?* Let
$\rho_k$ be the autocorrelation between states $k$ steps apart. The integrated
autocorrelation time $\kappa=1+2\sum_{k\ge1}\rho_k$ counts how many chain
steps carry the same information as a single independent draw. Consequently,
$c$ chains of $N$ states each yield an effective sample size of
$N_{\mathrm{eff}}=cN/\kappa$, carrying the same meaning and symbol as in
importance sampling.

The simplest model of serial correlation is the first-order autoregressive
process, AR(1), given by $x_t=\phi x_{t-1}+\varepsilon_t$ with independent
noise $\varepsilon_t$ and $|\phi|<1$: at each step the chain retains a fraction
$\phi$ of its previous value. Its lag-$k$ autocorrelation is $\rho_k=\phi^k$,
which gives

$$
\kappa=1+2\sum_{k\ge1}\phi^k=\frac{1+\phi}{1-\phi}.
$$

At $\phi=0.9$, we get $\kappa=19$, meaning 10,000 states are worth only about
530 independent draws; at $\phi=0.99$, $\kappa=199$, leaving barely 50
independent draws.

Because estimated autocorrelations at very large lags are dominated by noise,
our implementation groups them into consecutive pairs $\rho_{2k}+\rho_{2k+1}$
and truncates the sum at the first negative pair. Production inference packages
refine both diagnostics further, using rank-normalized $\widehat R$ and
separate effective sample sizes for the bulk and tails of the distribution.

*How accurate is our estimated posterior mean?* By the Markov chain central
limit theorem, the **Monte Carlo standard error** (MCSE) of an estimated
posterior mean is the posterior standard deviation divided by
$\sqrt{N_{\mathrm{eff}}}$.

<a id="bayesian-computation-mcmc-diagnostics" name="bayesian-computation-mcmc-diagnostics"></a>

```python
def split_rhat(chains):
    """Split R-hat per coordinate; chains has shape (c, N, d)."""
    half = chains.shape[1] // 2
    halves = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    W = halves.var(axis=1, ddof=1).mean(axis=0)
    B = half * halves.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((half - 1) / half * W + B / half) / W)

def autocorrelation(x):
    """rho_k of one sequence for k = 0, ..., N - 1, by FFT."""
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * len(x))
    acov = np.fft.irfft(f * np.conj(f))[:len(x)]
    return acov / acov[0]

def chain_ess(chains):
    """c N / kappa per coordinate, summing rho in pairs (Geyer)."""
    c, N, d = chains.shape
    ess = np.empty(d)
    for j in range(d):
        rho = np.mean([autocorrelation(chain[:, j]) for chain in chains],
                      axis=0)
        pairs = rho[:N - 1:2] + rho[1:N:2]        # rho_2k + rho_2k+1
        negative = np.flatnonzero(pairs < 0)
        n_pairs = negative[0] if len(negative) else len(pairs)
        ess[j] = c * N / (-1 + 2 * pairs[:n_pairs].sum())
    return ess
```

Let us put these diagnostics to the test. If our error bar is calibrated, the
MCMC mean from our four chains should sit within roughly one MCSE of the exact
grid mean. We also check how closely the measured autocorrelation time $\kappa$
of the slope matches the AR(1) formula evaluated at the lag-1 autocorrelation
$\rho_1$.

<a id="mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1" name="mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-1"></a>

```python
flat = chains.reshape(-1, 2)
ess = chain_ess(chains)
mcmc_mean, mcmc_sd = flat.mean(axis=0), flat.std(axis=0, ddof=1)
mcse = mcmc_sd / np.sqrt(ess)
rho1 = np.mean([autocorrelation(chain[:, 1])[1] for chain in chains])
print('split R-hat       :', split_rhat(chains).round(3))
print('ESS               :', ess.round().astype(int), 'of', len(flat))
print('(MCMC - grid)/MCSE:', ((mcmc_mean - post_mean) / mcse).round(1))
print(f'slope: rho_1 {rho1:.2f}, AR(1) kappa {(1 + rho1) / (1 - rho1):.1f},'
      f' measured kappa {len(flat) / ess[1]:.1f}')
```

A trace plot of the first 600 post-warm-up iterations for the slope rounds out
our diagnostic checks.

<a id="mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2" name="mdl-bayesian-computation-diagnostics-for-markov-chain-mixing-2"></a>

```python
d2l.plot(np.arange(600), [chain[:600, 1] for chain in chains],
         xlabel='iteration', ylabel='slope', figsize=(6, 2.5))
```

The diagnostics look clean: split $\widehat R$ sits within $0.01$ of $1$, and
the four trace plots interleave closely. The ESS is roughly one-tenth of the
40,000 kept states, giving $\kappa\approx10$, right in line with the AR(1)
prediction from the lag-1 autocorrelation $\rho_1\approx0.8$. Most reassuringly,
the MCMC mean differs from the exact grid mean by roughly one MCSE, verifying
that our uncertainty estimate actually matches the true estimation error.

#### Proposal Scale and Mixing Failures <a id="proposal-scale-and-mixing-failures" name="proposal-scale-and-mixing-failures"></a>

The acceptance rate is the easiest number to print from a Metropolis run, yet
by itself it tells us very little. Let us rerun the four chains with the
proposal scale set to $0.05$ and to $10$ instead of $1.1$. Before looking at
the numbers, pause and guess which of the two extremes produces fewer effective
draws.

<a id="mdl-bayesian-computation-proposal-scale-and-mixing-failures" name="mdl-bayesian-computation-proposal-scale-and-mixing-failures"></a>

```python
for scale in [0.05, 10]:
    bad_chains, bad_rates = run_chains(scale)
    print(f'scale {scale:5}: acceptance {bad_rates.mean():.3f}, max R-hat '
          f'{split_rhat(bad_chains).max():.2f}, '
          f'min ESS {chain_ess(bad_chains).min():.0f}')
```

With tiny steps (scale $0.05$), roughly 97% of proposals are accepted, yet
$\widehat R$ rises well above $1.01$ and 40,000 iterations yield only a few
dozen effective draws because each step barely moves. With huge steps (scale
$10$), only about 2% of proposals are accepted and the chain gets stuck
repeating states for long stretches, though it still achieves a few hundred
effective draws. The optimal step size lies comfortably between these two
extremes (Exercise [Proposal scale](#ex_mdl-bayesian-computation-proposal-scale)). More
fundamentally, a blind random walk moves uphill only by luck, whereas a
proposal guided by the gradient of $\log\widetilde p$ drifts uphill by design.
Such gradient-informed moves arise from Langevin dynamics
([Sampling with a Score](35_chapter_mdl-dynamics.md#sec_mdl-langevin-sampling)), and their Metropolis-adjusted version is
developed in Exercise [Langevin proposals](#ex_mdl-bayesian-computation-mala).

### Variational Inference <a id="sec_mdl-bayes-approximations" name="sec_mdl-bayes-approximations"></a>

Sampling methods estimate each posterior expectation anew and always carry
Monte Carlo noise. *Variational inference* takes a fundamentally different
route, turning integration into optimization. We choose a tractable family of
distributions $q_\psi$ indexed by variational parameters $\psi$, optimize
$\psi$ so that $q_\psi$ approximates the posterior as closely as possible, and
then compute expectations under $q_\psi$ either in closed form or by fast
independent sampling.

#### The Evidence Lower Bound <a id="the-evidence-lower-bound-2" name="the-evidence-lower-bound-2"></a>

To optimize $q_\psi$, we need an objective that measures closeness to the
posterior without requiring the unknown normalizing constant $p(\mathcal D)$.
Fortunately, we already derived such an objective in
[Section 36.7](#sec_mdl-latent-em-elbo), where an approximating distribution $q$ over a
latent variable gave a lower bound on the log evidence whose gap was a KL
divergence. Treating the parameter vector
$\boldsymbol\theta$ as the latent variable and the dataset $\mathcal D$ as the
observation yields the exact same identity:

$$
\log p(\mathcal D)
=\underbrace{\mathbb{E}_{q_\psi}\big[\log p(\mathcal D,\boldsymbol\theta)
-\log q_\psi(\boldsymbol\theta)\big]}_{\mathcal L(\psi)}
+D_{\textrm{KL}}\big(q_\psi\,\|\,p(\cdot\mid\mathcal D)\big).
$$

<p align="right">(36.8.14)</p>

<a id="eq_mdl-bayes-elbo-gap" name="eq_mdl-bayes-elbo-gap"></a>

Since the KL divergence is always non-negative, $\mathcal L(\psi)$ is the
**evidence lower bound** (ELBO) of $q_\psi$,

$$
\mathcal L(\psi)
=\mathbb{E}_{q_\psi}
 [\log p(\mathcal D,\boldsymbol\theta)-\log q_\psi(\boldsymbol\theta)]
\le\log p(\mathcal D).
$$

<p align="right">(36.8.15)</p>

<a id="eq_mdl-bayes-vi-elbo" name="eq_mdl-bayes-vi-elbo"></a>

Because the two terms on the right-hand side of
[Eq. 36.8.14](#eq_mdl-bayes-elbo-gap) sum to the fixed constant $\log p(\mathcal D)$,
every unit increase in $\mathcal L(\psi)$ decreases
$D_{\textrm{KL}}(q_\psi\,\|\,p(\cdot\mid\mathcal D))$ by exactly one unit.
Maximizing the ELBO over $\psi$ is therefore equivalent to minimizing the KL
divergence, with the unknown evidence dropping out as an additive constant.
Every term inside the expectation can be evaluated pointwise, and the
expectation itself can be estimated easily using draws from $q_\psi$.

#### The Direction of the KL Divergence <a id="the-direction-of-the-kl-divergence" name="the-direction-of-the-kl-divergence"></a>

Notice the order of arguments in [Eq. 36.8.14](#eq_mdl-bayes-elbo-gap): variational
inference minimizes $D_{\textrm{KL}}(q\|p)=\int q\log(q/p)$, the *reverse* KL
divergence, with $q$ in the first slot. Because its integrand blows up wherever
$q>0$ while $p\approx0$, reverse KL penalizes $q$ heavily for placing mass
where the posterior has none. As a result, $q$ shrinks away from low-density
regions and tends to lock onto a single mode: reverse KL is *mode-seeking*. By
contrast, the *forward* divergence $D_{\textrm{KL}}(p\|q)=\int p\log(p/q)$
penalizes regions where $p>0$ and $q\approx0$, forcing $q$ to stretch across
all of the posterior's mass: forward KL is *mass-covering*. For a Gaussian
family, minimizing forward KL simply matches the posterior's exact mean and
covariance, but computing it requires expectations under the intractable
posterior $p$, whereas reverse KL needs only expectations under $q$.
[Figure: The direction of the KL divergence determines how an overly simple…](#fig_mdl-prob-bayes-kl-modes) contrasts the two behaviors on a bimodal
target.

![The direction of the KL divergence determines how an overly simple approximation fails. On a two-mode target, the reverse-KL Gaussian found by variational inference locks onto a single mode and underestimates uncertainty, whereas the forward-KL Gaussian covers both modes and places its peak in the low-density valley between them.](img/mdl-prob-bayes-kl-modes.svg)

<a id="fig_mdl-prob-bayes-kl-modes" name="fig_mdl-prob-bayes-kl-modes"></a>

#### A Mean-Field Gaussian Fit <a id="a-mean-field-gaussian-fit" name="a-mean-field-gaussian-fit"></a>

The simplest variational family is the *mean-field* Gaussian
$q=\mathcal N(\mathbf m,\operatorname{diag}(\mathbf s^2))$, which models the
parameters as independent. To compute gradients of the ELBO with respect to
$\mathbf m$ and $\log\mathbf s$, we reparameterize a draw as
$\boldsymbol\theta=\mathbf m+\mathbf s\odot\boldsymbol\epsilon$ with
$\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$. Because the noise
distribution does not depend on the variational parameters, we can move the
gradient inside the expectation
([Score-Function and Pathwise Gradients](31_chapter_mdl-calculus.md#subsec_mdl-stochastic-gradient-estimators)). The entropy
$-\mathbb{E}_q[\log q]$ equals $\sum_j\log s_j$ up to an additive constant,
giving the unbiased gradient formulas

$$
\nabla_{\mathbf m}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)],
\qquad
\nabla_{\log\mathbf s}\mathcal L
=\mathbb{E}[\nabla_{\boldsymbol\theta}\log p(\mathcal D,\boldsymbol\theta)
 \odot\mathbf s\odot\boldsymbol\epsilon]+\mathbf1,
$$

<p align="right">(36.8.16)</p>

<a id="eq_mdl-bayes-vi-gradients" name="eq_mdl-bayes-vi-gradients"></a>

where $\mathbf 1$ comes from differentiating the entropy $\sum_j\log s_j$ with
respect to $\log\mathbf s$. The first gradient shifts the mean uphill on
average; the second expands $q$ until the entropy's outward push balances the
posterior's downward curvature. Before running the optimizer on our logistic
posterior, we can predict what will happen by solving the Gaussian target case
exactly.

**Proposition.** For a Gaussian target
$p=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ with precision matrix
$\boldsymbol\Lambda$, the mean-field Gaussian minimizing
$D_{\textrm{KL}}(q\|p)$ has mean $\boldsymbol\mu$ and variances
$s_j^2=1/\Lambda_{jj}$, the *conditional* variances of the target. In two
dimensions with correlation $\rho$, each $s_j$ is $\sqrt{1-\rho^2}$ times the
true marginal standard deviation.

**Proof.** Dropping constants independent of $q$,
$D_{\textrm{KL}}(q\|p)=-\sum_j\log s_j+\tfrac12\mathbb{E}_q[(\boldsymbol\theta-\boldsymbol\mu)^\top\boldsymbol\Lambda(\boldsymbol\theta-\boldsymbol\mu)]$.
Because the coordinates are independent under $q$ with means $m_j$ and
variances $s_j^2$, all cross terms in the fluctuations vanish in expectation,
leaving
$\sum_j\Lambda_{jj}s_j^2+(\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf m-\boldsymbol\mu)$.
Since $\boldsymbol\Lambda$ is positive definite, the quadratic in $\mathbf m$
is minimized at $\mathbf m=\boldsymbol\mu$. Setting the derivative with respect
to $s_j$ to zero, $-1/s_j+\Lambda_{jj}s_j=0$, gives $s_j^2=1/\Lambda_{jj}$.
For $d=2$, inverting the $2\times2$ covariance matrix yields
$1/\Lambda_{jj}=\sigma_j^2(1-\rho^2)$, where $\sigma_j$ is the marginal
standard deviation. $\blacksquare$

A diagonal Gaussian cannot rotate its axes to align with a correlated
posterior, and under reverse KL it pays a steep penalty for spilling into
low-density corners. It therefore contracts to the width of a conditional slice
through the posterior rather than the full marginal width
([Figure: Diagonal Gaussians fitted to a correlated Gaussian posterior with…](#fig_mdl-prob-bayes-mean-field)). Notice that this contraction is
specifically a consequence of combining a factorized family with reverse KL: a
full-covariance Gaussian fitted by the exact same ELBO objective to a Gaussian
target recovers it without error. In our logistic regression example,
$\rho=-0.86$, so the proposition predicts that mean-field standard deviations
will be roughly $\sqrt{1-0.86^2}=0.51$ times the true marginal standard
deviations, about half as wide.

![Diagonal Gaussians fitted to a correlated Gaussian posterior with standard deviations $(1,0.5)$ and correlation $\rho=-0.85$, shown as 2-sd ellipses. Because a factorized family cannot tilt, reverse KL (orange) contracts to the conditional width, $\sqrt{1-\rho^2}\approx0.53$ times the marginal standard deviation, whereas forward KL (green) preserves the marginal width while spilling into low-density regions.](img/mdl-prob-bayes-mean-field.svg)

<a id="fig_mdl-prob-bayes-mean-field" name="fig_mdl-prob-bayes-mean-field"></a>

Let us check this prediction numerically. We initialize at the Laplace
approximation and run 3,000 iterations of stochastic gradient ascent using
[Eq. 36.8.16](#eq_mdl-bayes-vi-gradients), with 256 reparameterized draws per step and
a learning rate decaying as $1/\sqrt t$. Averaging the final 1,000 iterates
smooths out optimization noise, letting us compare the fitted standard
deviations directly against the proposition's prediction using the grid
correlation $\rho$.

<a id="bayesian-computation-variational" name="bayesian-computation-variational"></a>

```python
m_vi, log_s_vi = theta_map.copy(), np.log(laplace_sd)
m_avg, log_s_avg = np.zeros(2), np.zeros(2)
n_steps, n_avg = 3000, 1000
for t in range(1, n_steps + 1):
    eps = rng.standard_normal((256, 2))
    s_vi = np.exp(log_s_vi)
    g = grad_log_joint(m_vi + s_vi * eps)        # at theta = m + s * eps
    lr = 0.05 / np.sqrt(t)
    m_vi += lr * g.mean(axis=0)
    log_s_vi += lr * ((g * eps * s_vi).mean(axis=0) + 1)
    if t > n_steps - n_avg:                      # average the last iterates
        m_avg += m_vi / n_avg
        log_s_avg += log_s_vi / n_avg
s_avg = np.exp(log_s_avg)
print('             mean             sd')
print('grid      ', post_mean.round(3), post_sd.round(3))
print('Laplace   ', theta_map.round(3), laplace_sd.round(3))
print('mean-field', m_avg.round(3), s_avg.round(3))
print('predicted sd, grid sd * sqrt(1 - rho^2):',
      (post_sd * np.sqrt(1 - post_rho**2)).round(3))
```

The mean-field mean lands within roughly a tenth of a posterior standard
deviation of the grid mean, while its standard deviations shrink to about half
the true widths, matching our analytical predictions ($0.54$ and $0.25$) to
within $2\%$. The optimizer has converged cleanly, so the remaining discrepancy
comes entirely from the restrictive variational family. Richer families, such as
full-covariance Gaussians, mixtures, or normalizing flows, close that gap at
higher computational cost. Keep in mind that a converged ELBO only confirms that
optimization has finished *within the chosen family*; by itself, it never
certifies that the family actually fits the posterior.

### Comparison of the Methods <a id="sec_mdl-bayes-decision-map" name="sec_mdl-bayes-decision-map"></a>

We now have four distinct approximations to the exact same posterior. A single
plot brings them side by side on the marginal density of the slope $\theta_1$:
the exact grid curve, the Laplace and mean-field Gaussians, and a histogram of
the Metropolis samples.

<a id="bayesian-computation-comparison-plot" name="bayesian-computation-comparison-plot"></a>

```python
def gauss_pdf(t, mean, sd):
    return np.exp(-0.5 * ((t - mean) / sd)**2) / (sd * np.sqrt(2 * np.pi))

b1 = grid_axes[1]
exact = grid_weight.reshape(m, m).sum(axis=0) / (b1[1] - b1[0])
hist, edges = np.histogram(flat[:, 1], bins=60, density=True)
d2l.plot([b1, b1, b1, (edges[:-1] + edges[1:]) / 2],
         [exact, gauss_pdf(b1, theta_map[1], laplace_sd[1]),
          gauss_pdf(b1, m_avg[1], s_avg[1]), hist],
         xlabel='slope', ylabel='density', figsize=(5, 3),
         xlim=(post_mean[1] - 4 * post_sd[1], post_mean[1] + 4 * post_sd[1]),
         legend=['grid (exact)', 'Laplace', 'mean-field', 'Metropolis'])
```

The Metropolis histogram tracks the exact posterior faithfully, skewness and
all. The Laplace curve sits centered at the mode to the left of the true mean
and is slightly too narrow. The mean-field Gaussian is roughly half as wide as
the exact marginal, and by construction it reports a correlation of zero
against the true $\rho=-0.86$.

| Method | Representation | Main diagnostic | Characteristic failure |
|----|----|----|----|
| Grid | weighted points on a lattice | mass at the edge of the grid | cost $m^d$ in dimension $d$ |
| Laplace | one Gaussian at the mode | comparison with samples | skew, tails, boundaries, other modes |
| Rejection sampling | independent exact draws | acceptance rate | rate falls like $n^{-d/2}$; needs a bound $M$ |
| Importance sampling | independent weighted draws | weight ESS, largest weight, reruns | light-tailed or misplaced proposal |
| MCMC | correlated posterior draws | traces, split $\widehat R$, ESS, MCSE | slow mixing, unvisited modes |
| Variational inference | optimized member of a family | comparison with samples | family too narrow; factorized $q$ too confident |

Which method should you reach for in practice? With only a handful of
parameters, use a grid. For a smooth, unimodal posterior, the Laplace
approximation gives a fast first answer and a strong starting proposal. When an
expectation requires a trustworthy error bar, turn to MCMC paired with its
three diagnostics. Variational inference shines when posterior approximation
must sit inside a larger optimization loop, provided you remember that
factorized families underestimate uncertainty. Because neither Gaussian
approximation provides a self-contained accuracy check, both should be
validated against a sampler whenever feasible.

It is worth being candid about scale: none of these four methods scales cleanly
to the full parameter posterior of a large neural network. Importance weights
collapse as dimension grows, random-walk MCMC needs
progressively more steps per independent draw, the full Hessian has $d^2$
entries, and mean-field $q$ understates uncertainty by the correlation factor
we just derived. Worse still, a neural network's architectural symmetries
duplicate every posterior mode for every permutation and sign flip of its
hidden units (Exercise [A posterior with two modes](#ex_mdl-bayesian-computation-two-modes)).

For large networks, the most widely used answer to the question that opened
this section is simpler than any of the four methods. We train the same
network several times from different random initializations and average the
predicted probabilities. Such a *deep ensemble*
(Lakshminarayanan et al., 2017) is a crude Monte Carlo estimate
of the posterior predictive [Eq. 36.8.1](#eq_mdl-bayes-predictive), in which a
handful of independently trained networks stand in for posterior draws. Each
run settles in a different mode, so the average spans several modes, which a
single Laplace or mean-field fit cannot do. Where the members disagree,
typically far from the training data, the averaged prediction becomes less
confident. The members are not posterior samples, however, and nothing
guarantees that they should be weighted equally. Their errors are also
correlated, so adding members helps only up to a point: with pairwise
correlation $\rho$, the variance of the average never falls below the
fraction $\rho$ of a single member's variance (Exercise
[Averaging correlated estimates](#ex_mdl-random-variables-using-textrmvar-x-y) in
[Section 36.2](#sec_mdl-joint-distributions)).

The core ideas of this section nevertheless reappear throughout deep learning
wherever a distribution is known only up to a normalizing constant. The
evidence lower
bound trains variational autoencoders (Kingma & Welling, 2014)
([Section 17.7](23_chapter_diffusion-models.md#sec_diffusion-latent)), where an encoder network outputs $q$, as well
as discrete diffusion models ([Section 17.9](23_chapter_diffusion-models.md#sec_diffusion-discrete)). Importance
weights and effective sample size allow policy-gradient methods to reuse past
trajectories ([Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo)). And gradient-guided proposals, stripped of
their accept–reject step, become the Langevin samplers powering score-based
generative models ([Section 17.1](23_chapter_diffusion-models.md#sec_diffusion-denoising)). Finally, every sampling
method returns an empirical average over finitely many draws; the next section
asks how tightly such finite-sample averages concentrate around their
expectations when the draws are independent.

### Summary <a id="summary-8" name="summary-8"></a>

Training a model to a single parameter vector treats that point estimate as if
it were known with certainty. Far from the training data, plausible parameter
vectors can disagree by orders of magnitude, and averaging over them in the
posterior predictive can shift rare-event probabilities by a factor of several.
Computing that average requires integrating against a posterior known only up
to its normalizing constant. All four methods in this section sidestep the
unknown constant by working only with ratios or differences where it cancels:
local curvature at the mode (Laplace), density ratios $\widetilde p/q$
(rejection and importance sampling), acceptance ratios
$\widetilde p(\boldsymbol\theta')/\widetilde p(\boldsymbol\theta)$
(Metropolis–Hastings), and an optimization objective that differs from reverse
KL divergence by a constant (variational inference). The samplers bring built-in
diagnostics (weight ESS for importance sampling, and split $\widehat R$,
autocorrelation time $\kappa$, and MCSE for MCMC), while Gaussian approximations
must be checked against samples. Although full Bayesian inference remains
intractable for large neural networks, the evidence lower bound, importance
weights, and Langevin dynamics return across the book whenever we work with
unnormalized distributions.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_mdl-bayesian-computation-mh-acceptance" name="ex_mdl-bayesian-computation-mh-acceptance"></a>**Metropolis–Hastings acceptance.** The acceptance probability
   [Eq. 36.8.11](#eq_mdl-bayes-mh) turns any proposal into a chain that targets the
   posterior.
    1. On a continuous state space the transition kernel has a density part
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')$
       and an atom at the current state $\boldsymbol\theta$ of mass
       $r(\boldsymbol\theta)=1-\int g(\boldsymbol\theta'\mid\boldsymbol\theta)\alpha(\boldsymbol\theta,\boldsymbol\theta')\,d\boldsymbol\theta'$,
       the probability of a rejection. Show that the posterior is
       stationary, accounting for the atom. *Hint:* the atom contributes
       $\pi(\boldsymbol\theta')r(\boldsymbol\theta')$ to the density at
       $\boldsymbol\theta'$ after one step.
    1. An independence sampler proposes $\boldsymbol\theta'\sim q$
       regardless of the current state. Show that its acceptance probability
       is $\min(1,w(\boldsymbol\theta')/w(\boldsymbol\theta))$ with the
       importance weight $w$ of [Eq. 36.8.7](#eq_mdl-bayes-importance). What does
       the chain do after it reaches a state whose weight is far larger than
       the weights of typical proposals?
    1. Barker's rule accepts a symmetric proposal with probability
       $\widetilde p(\boldsymbol\theta')/(\widetilde
       p(\boldsymbol\theta)+\widetilde p(\boldsymbol\theta'))$. Show that it
       satisfies detailed balance. Write its transition matrix for the
       two-state chain of the text, and show that the Metropolis chain moves
       more often from both states. For a two-state chain the autocorrelation
       of any function of the state is $\rho_k=\lambda^k$, where $\lambda$ is
       the second eigenvalue of the transition matrix. Compute $\lambda$ and
       $\kappa=(1+\lambda)/(1-\lambda)$ for both rules. Which gives the smaller
       Monte Carlo error for the same number of steps? *Hint:* Barker gives
       the off-diagonal entries $3/4$ and $1/4$, against Metropolis' $1$ and
       $1/3$.

1. <a id="ex_mdl-bayesian-computation-proposal-scale" name="ex_mdl-bayesian-computation-proposal-scale"></a>[code] **Proposal scale.** The function `run_chains` multiplies the
   Cholesky factor of `laplace_cov` by a scale, $1.1$ in the text.
    1. Sweep the scale over $\{0.05,0.2,0.5,1.1,1.7,2.4,3,10\}$, keeping the
       12,000 steps per chain and the warm-up. For each value, record the
       acceptance rate, the split $\widehat R$, and the smallest ESS of
       `chain_ess` divided by the $48{,}000$ log-joint evaluations of the four
       chains. Plot the ESS per evaluation against the acceptance rate. Over
       which range of acceptance rates does the ESS per evaluation stay
       within a factor of two of its maximum?
    1. For a $d$-dimensional standard Gaussian target and the proposal
       $\mathcal N(\boldsymbol\theta,(\ell^2/d)\mathbf I)$,
       Roberts et al. (1997) show that as $d\to\infty$ the
       efficiency is largest at $\ell\approx2.38$, where the acceptance rate
       is about $0.234$. The logistic posterior is close to its Laplace
       approximation, so the Cholesky factor makes it roughly standard. Which
       scale does this result suggest for $d=2$? How do the best scale of
       your sweep and its acceptance rate compare?
    1. Which of the diagnostics of the text flag the run with scale $0.05$?
       Is the acceptance rate one of them? How far is that run's posterior
       mean from the grid mean, in units of its own MCSE?

1. <a id="ex_mdl-bayesian-computation-laplace-parameterization" name="ex_mdl-bayesian-computation-laplace-parameterization"></a>**Laplace and parameterization.** A coin shows 9 heads and 4 tails. Under
   a uniform prior, the posterior of its heads probability $\theta$ is
   $\mathrm{Beta}(10,5)$, with mean $2/3$, standard deviation $0.118$, and
   central $95\%$ interval $[0.419,0.872]$.
    1. The Laplace approximation [Eq. 36.8.5](#eq_mdl-bayes-laplace) in the
       parameter $\theta$ has mean $9/13$ and standard deviation $0.128$,
       as computed in the text. Give its central $95\%$ interval and the
       probability it places outside $[0,1]$.
    1. In the log-odds $\eta=\log(\theta/(1-\theta))$ the posterior density
       is proportional to
       $\operatorname{sigmoid}(\eta)^{10}(1-\operatorname{sigmoid}(\eta))^5$,
       because the Jacobian $d\theta/d\eta=\theta(1-\theta)$ adds one count to
       each side. Show that its mode is $\eta=\log2$, compute the curvature of
       the log density there, and map the central $95\%$ interval of the
       Laplace approximation back to $\theta$.
    1. Which of the two approximations is closer to the exact posterior?
       Why does the Laplace approximation depend on the parameterization,
       whereas the exact posterior probability of an event such as
       $\theta>1/2$ does not?

1. <a id="ex_mdl-bayesian-computation-moderated-predictions" name="ex_mdl-bayesian-computation-moderated-predictions"></a>[code] **Moderated predictions.** ● Under the Laplace approximation
   [Eq. 36.8.5](#eq_mdl-bayes-laplace), the logit
   $a=\mathbf z_\star^\top\boldsymbol\theta$ at a test input with
   $\mathbf z_\star=(1,x_\star)^\top$ is Gaussian with mean
   $\mu_a=\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}}$ and variance
   $s_a^2=\mathbf z_\star^\top\mathbf H^{-1}\mathbf z_\star$. The probit
   approximation $\operatorname{sigmoid}(a)\approx\Phi(\lambda a)$ with
   $\lambda^2=\pi/8$, where $\Phi$ is the standard normal c.d.f., turns the
   predictive integral [Eq. 36.8.1](#eq_mdl-bayes-predictive) into a closed form
   (MacKay, 1992).
    1. Show that
       $\mathbb{E}[\Phi(\lambda a)]=\Phi\bigl(\lambda\mu_a/\sqrt{1+\lambda^2s_a^2}\bigr)$
       for $a\sim\mathcal N(\mu_a,s_a^2)$. *Hint:* write $\Phi(\lambda a)$ as
       $P(U\le\lambda a)$ for an independent standard normal $U$. Conclude
       that the moderated prediction
       $\operatorname{sigmoid}\bigl(\mu_a/\sqrt{1+\pi s_a^2/8}\bigr)$ lies
       between $\operatorname{sigmoid}(\mu_a)$ and $1/2$.
    1. Compute the moderated predictions at $x_\star\in\{-3,2,7\}$ from
       `theta_map` and `laplace_cov`, and compare them with the plug-in and
       posterior predictive values that your run prints.
    1. Compute three quantities at the same inputs: the plug-in
       $\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta_{\mathrm{MAP}})$,
       the prediction at the posterior mean
       $\operatorname{sigmoid}(\mathbf z_\star^\top\mathbb{E}[\boldsymbol\theta\mid\mathcal D])$,
       and the posterior predictive
       $\mathbb{E}[\operatorname{sigmoid}(\mathbf z_\star^\top\boldsymbol\theta)\mid\mathcal D]$.
       Which of the two steps, from mode to mean and from mean to average,
       moves the prediction away from $1/2$, and which toward it? Why are
       both steps small at $x_\star=2$ but not at $x_\star=-3$ or
       $x_\star=7$?
       What does this imply for using the Laplace approximation to moderate
       overconfident predictions?

1. <a id="ex_mdl-bayesian-computation-weight-ess" name="ex_mdl-bayesian-computation-weight-ess"></a>[code] **Predicting the weight ESS.** ● By the proposition of the text,
   $N_{\mathrm{eff}}/N$ approaches $(\mathbb{E}_q[w])^2/\mathbb{E}_q[w^2]$ as
   the number $N$ of draws grows.
    1. Let the normalized target be $\mathcal N(\mu,s_p^2)$ and the proposal
       $\mathcal N(\nu,s_q^2)$ in one dimension, and let $r=s_q/s_p$. Show
       that for $s_q^2>s_p^2/2$

       $$\frac{\mathbb{E}_q[w^2]}{(\mathbb{E}_q[w])^2}=\frac{r^2}{\sqrt{2r^2-1}}\exp\!\left(\frac{(\mu-\nu)^2}{2s_q^2-s_p^2}\right),$$

       and that the ratio is infinite for $s_q^2\le s_p^2/2$. Which $r$
       minimizes the ratio when $\mu=\nu$?
    1. Approximate the posterior by independent Gaussians with the grid means
       and standard deviations, ignoring the correlation, so that the ratio
       factorizes over the coordinates. Predict the ESS of the 20,000
       prior-proposal draws and compare it with the printed value. Repeat for
       the prior proposals with $\tau=0.5$ and $\tau=10$: set `prior_var`
       $=\tau^2$ in the model cell, rerun the cells through the importance
       cell, and compare prediction and measurement. Which factor of the
       formula makes a narrow prior a poor proposal, and which makes a broad
       prior a poor one?
    1. Under the same approximation, for which coordinates of your run does
       the proposal $\mathcal N(\boldsymbol\theta_{\mathrm{MAP}},0.3\,\mathbf I)$
       have infinite weight variance? Run it ten times with 5,000 draws and
       record the ESS, the largest normalized weight, and the estimated
       posterior mean. Why does a run whose estimate looks plausible not show
       that the proposal is adequate?
    1. Rejection sampling from the prior keeps a draw with probability
       $L(\boldsymbol\theta)/\max L$, where $L$ is the likelihood and $\max L$
       its value at the maximum-likelihood estimate (for separable data, its
       supremum 1). Measure the acceptance rate on your data and on data with
       ten times as many points. Explain the decay with $n$ from the volume of the
       posterior, and compare the rate with the ESS fraction of importance
       sampling from the same prior.

1. <a id="ex_mdl-bayesian-computation-evidence" name="ex_mdl-bayesian-computation-evidence"></a>[code] **Estimating the evidence.** ● Let $q$ be a normalized proposal,
   let $w=p(\mathcal D,\boldsymbol\theta)/q(\boldsymbol\theta)$, and let
   $\hat Z_N=\frac1N\sum_{s=1}^Nw(\boldsymbol\theta_s)$ for independent draws
   $\boldsymbol\theta_s\sim q$.
    1. Show that $\hat Z_N$ is an unbiased estimate of $p(\mathcal D)$ and
       that $\mathbb{E}[\log\hat Z_N]\le\log p(\mathcal D)$. Show that
       $\mathbb{E}[\log\hat Z_1]$ is the ELBO [Eq. 36.8.15](#eq_mdl-bayes-vi-elbo) of
       $q$ and that $\mathbb{E}[\log\hat Z_N]$ does not decrease with $N$
       (Burda et al., 2016).
    1. The function `log_joint` omits the normalizing constant
       $-\log(2\pi\tau^2)$ of the two-dimensional prior. Add it, and compute
       $\log p(\mathcal D)$ in three ways: by summing the density over the
       grid and multiplying by the area of a grid cell, by $\hat Z_N$ with
       5,000 Laplace-proposal draws, and by the Laplace evidence
       $\log\widetilde p(\boldsymbol\theta_{\mathrm{MAP}})+\log2\pi-\tfrac12\log\det\mathbf H$.
       The Laplace estimate of $p(\mathcal D)$ comes out a few percent low,
       about $0.04$ in $\log p(\mathcal D)$. Which feature of
       the posterior, seen in the grid cell, explains the sign?
    1. Estimate the ELBO of the Laplace approximation and the mean-field fit
       using $10^5$ draws from each and report the MCSE of each estimate. By
       [Eq. 36.8.14](#eq_mdl-bayes-elbo-gap), the gap between $\log p(\mathcal D)$
       and the ELBO of $q$ is $D_{\textrm{KL}}(q\|p(\cdot\mid\mathcal D))$.
       Compare the two Gaussians by this divergence.

1. <a id="ex_mdl-bayesian-computation-two-modes" name="ex_mdl-bayesian-computation-two-modes"></a>[code] **A posterior with two modes.** ● Fifty observations are drawn as
   $y_i\sim\mathcal N(\theta^2,1)$ with the true value $\theta=1$, and
   $\theta$ has the prior $\mathcal N(0,4)$. The likelihood depends on
   $\theta$ only through $\theta^2$, just as the loss of a neural network
   does not change when the incoming weights, the bias, and the outgoing
   weights of a $\tanh$ hidden unit flip sign together. The posterior is
   therefore symmetric under $\theta\mapsto-\theta$.
    1. Compute the posterior on a one-dimensional grid. Report
       $\mathbb{E}[\theta\mid\mathcal D]$,
       $\mathbb{E}[\theta^2\mid\mathcal D]$, and the ratio of the posterior
       density at $\theta=0$ to its value at a mode.
    1. Show that the Gaussian that minimizes the forward divergence
       $D_{\textrm{KL}}(p\|q)$ matches the mean and the variance of $p$.
       Where does this Gaussian put its mode for the present posterior, and
       how plausible is that point under $p$?
    1. Fit three local approximations: the Laplace approximation at the
       positive mode, a one-dimensional Gaussian fitted by the ELBO ascent of
       the variational cell started at $m=0.5$, and four Metropolis chains
       with proposal standard deviation $0.2$ started at
       $\theta\in\{0.5,1,1.5,2\}$. Then rerun the chains from
       $\theta\in\{-2,-0.5,0.5,2\}$. Which methods report a single mode? For
       each run, which of its diagnostics (split $\widehat R$ and the ESS for
       the chains, the ELBO for the variational fit) reveal the problem?
    1. Which posterior expectations does a single-mode approximation still
       estimate correctly? A network with $h$ hidden $\tanh$ units has the
       sign flip of this problem for every unit and, in addition, the $h!$
       permutations of its hidden units (Exercise
       [Symmetries of a ReLU network](#ex_mdl-maximum-likelihood-relu-symmetries)). How many
       equivalent copies of a mode does its posterior have under an isotropic
       Gaussian prior? What does this suggest about approximating the
       posterior of a neural network by one of the methods of this section?

1. <a id="ex_mdl-bayesian-computation-posterior-tails" name="ex_mdl-bayesian-computation-posterior-tails"></a>[code] **Tails of the logistic posterior.** ●● A central limit theorem
   for importance sampling needs a finite second moment of the weights. The
   Laplace proposal of the importance cell usually reaches a high ESS.
   Throughout, $\tau^2=$ `prior_var` $=4$ is the prior variance in
   the posterior [Eq. 36.8.2](#eq_mdl-bayes-logistic-posterior).
    1. Fix a unit vector $\mathbf v$ and let $\boldsymbol\theta=t\mathbf v$.
       Show that the log-likelihood in
       [Eq. 36.8.2](#eq_mdl-bayes-logistic-posterior) equals $-c(\mathbf v)t+O(1)$
       as $t\to\infty$, where $c(\mathbf v)$ is the sum of
       $|\mathbf z_i^\top\mathbf v|$ over the observations with $y_i=1$ and
       $\mathbf z_i^\top\mathbf v<0$ or with $y_i=0$ and
       $\mathbf z_i^\top\mathbf v>0$. For which datasets is
       $c(\mathbf v)>0$ for every $\mathbf v$?
    1. Conclude that a Gaussian proposal $\mathcal N(\mathbf m,\mathbf S)$
       has $\mathbb{E}_q[w^2]=\infty$ when some eigenvalue of $\mathbf S$ is
       smaller than $\tau^2/2$, and $\mathbb{E}_q[w^2]<\infty$ when every
       eigenvalue of $\mathbf S$ exceeds $\tau^2/2$. Which of the two
       proposals of the importance cell has weights with finite variance?
       Compare this answer with the one that the formula of Exercise
       [Predicting the weight ESS](#ex_mdl-bayesian-computation-weight-ess)a gives for the Laplace
       proposal when the posterior is approximated by a Gaussian.
    1. Along each eigenvector of `laplace_cov`, in both directions, find the
       Mahalanobis distance from $\boldsymbol\theta_{\mathrm{MAP}}$ beyond
       which $\widetilde p^2/q$ exceeds its value at
       $\boldsymbol\theta_{\mathrm{MAP}}$. How likely is a single
       Laplace-proposal draw to land that far out? Reconcile your answer
       with the ESS that your run prints.
    1. Geweke (1989) builds importance densities from multivariate
       Student-$t$ approximations at the posterior mode. Use a Student-$t$
       proposal with $3$ degrees of freedom, location
       $\boldsymbol\theta_{\mathrm{MAP}}$, and scale matrix `laplace_cov`, and
       show that its weights have finite variance. Compare it with the
       Laplace proposal over 20 runs on the ESS and on the estimate of the
       tail probability $P(\theta_1>\bar\theta_1+3s_1\mid\mathcal D)$, where
       $\bar\theta_1$ and $s_1$ are the grid mean and standard deviation of
       the slope; for a reference value, evaluate the posterior on a grid
       twice as wide. Also try the defensive mixture of the text, and explain
       why its weights are bounded.

1. <a id="ex_mdl-bayesian-computation-mala" name="ex_mdl-bayesian-computation-mala"></a>[code] **Langevin proposals.** ●● The Metropolis-adjusted Langevin
   algorithm proposes
   $\boldsymbol\theta'=\boldsymbol\theta+\tfrac{\epsilon^2}{2}\mathbf
   C\nabla\log\widetilde p(\boldsymbol\theta)+\epsilon\,\mathbf
   C^{1/2}\boldsymbol\xi$ with $\boldsymbol\xi\sim\mathcal N(\mathbf
   0,\mathbf I)$ and a preconditioner $\mathbf C$; take $\mathbf C$ to be the
   Laplace covariance $\mathbf H^{-1}$ and $\mathbf C^{1/2}$ its Cholesky
   factor.
    1. Write down the proposal density
       $g(\boldsymbol\theta'\mid\boldsymbol\theta)$ and the Hastings
       factor of the acceptance rule [Eq. 36.8.11](#eq_mdl-bayes-mh). Why is the proposal not symmetric?
    1. Implement the sampler with `grad_log_joint` and run four chains for
       $\epsilon\in\{0.5,1,1.5\}$. Report the acceptance rate, the split
       $\widehat R$, and the ESS per gradient evaluation, and compare with
       the random walk's ESS per log-joint evaluation.
    1. Without the accept step the chain is the unadjusted Langevin
       algorithm. Run it at $\epsilon=1$ and compare its mean and standard
       deviations with the grid. Which of the two errors, the bias of the
       discretization or the Monte Carlo error, does the Metropolis step
       remove?

[Discussions](https://d2l.discourse.group/t/36833)

## Concentration Inequalities <a id="sec_mdl-concentration-generalization" name="sec_mdl-concentration-generalization"></a>

Whenever we report a model's test accuracy, we are reporting a measurement made
on a finite sample. In [Section 36.5](#sec_mdl-statistics), we attached an error bar to
that measurement, $\pm1.96\,\hat\sigma/\sqrt n$, by invoking the central limit
theorem. That Gaussian approximation is convenient and often accurate, but it is
exact only in the limit $n\to\infty$, and it relies on plugging in an estimated
standard deviation $\hat\sigma$. Earlier, in [Section 36.1](#sec_mdl-random_variables),
we saw a bound that holds with no approximations at every finite $n$, Chebyshev's
inequality, yet it turned out to be painfully weak. This leaves us with a natural
question: how far can a test-set error stray from the truth if we want a
guarantee that holds at the sample size we actually have, and remains useful
even when we demand that it almost never fail?

To make the gap concrete, consider a classifier that makes 830 mistakes on
10,000 test images, giving an observed error rate of 8.3%. Chebyshev's
inequality bounds the probability that the average of $n$ independent draws
misses its mean by $t$ or more by $\sigma^2/(nt^2)$. Because a 0/1 outcome has
variance at most $\sigma^2\leq\tfrac14$, Chebyshev guarantees that the true
error lies within $\pm2.2\%$ of 8.3% with 95% confidence. That is already wider
than the Gaussian interval, and worse still, it collapses when we demand high
reliability: ask for a guarantee that fails only once in a million, and
Chebyshev answers $\pm500\%$, which tells us nothing at all. Yet the true
probability that an average of 0/1 outcomes strays far from its mean decays
*exponentially* in $n$, not like $1/n$. A bound that captures this exponential
decay answers $\pm1.4\%$ at 95% confidence and $\pm2.7\%$ at one in a million.

The key trick behind these sharper bounds is surprisingly simple: apply Markov's
inequality not to the average itself, but to its exponential, which turns a sum
of independent terms into a product. Sergei Bernstein developed bounds of this
kind in the 1920s, Herman Chernoff used the method in 1952 to measure how
rapidly statistical tests become reliable, and Wassily Hoeffding gave in 1963
the clean form used throughout machine learning (Hoeffding, 1963).

Why would a practitioner ever ask for a guarantee that fails only once in a
million? In practice, we rarely evaluate just one model: a learner compares many
candidates and keeps the best. Guaranteeing that *none* of them looks good by
chance requires a tiny failure probability for each one, and only an
exponentially shrinking tail makes that affordable at a realistic sample size, a
theme we will develop fully in [Section 36.10](#sec_mdl-generalization-bounds). In this
section, we first use exponential tail bounds to size a test set for a desired
precision. We then apply the exact same machinery to the coordinates of a random
vector in $\mathbb{R}^d$, revealing two striking geometric facts: a standard
Gaussian vector in $\mathbb{R}^{784}$ almost always has length within a few
percent of 28, and two independent random directions are nearly orthogonal. Both
facts underpin neural network initialization and high-dimensional embeddings.

Three results from this section are worth committing to memory: the Chernoff
method [Eq. 36.9.1](#eq_mdl-chernoff), Hoeffding's confidence interval
[Eq. 36.9.5](#eq_mdl-hoeffding-interval), and the concentration of the Euclidean norm
[Eq. 36.9.10](#eq_mdl-norm-concentration).

<a id="mdl-concentration-generalization-concentration-and-generalization" name="mdl-concentration-generalization-concentration-and-generalization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-concentration-generalization-concentration-inequalities-1" name="mdl-concentration-generalization-concentration-inequalities-1"></a>

```python
rng = np.random.default_rng()
```

### Exponential Tail Bounds <a id="exponential-tail-bounds" name="exponential-tail-bounds"></a>

The Gaussian confidence interval is narrow because Gaussian tails decay like
$e^{-z^2/2}$, a rate inherited from the central limit theorem and therefore
guaranteed only in the limit of large $n$. We want that same rapid decay
combined with a guarantee that holds at every finite sample size. Before
building such a bound, let us see just how far Chebyshev's inequality falls
short of the truth.

#### Chebyshev's Rate <a id="chebyshev-s-rate" name="chebyshev-s-rate"></a>

Chebyshev's bound is simply Markov's inequality ([Section 36.1](#sec_mdl-random_variables)) applied
to a squared deviation. Consider the sample mean $\bar X$ of $n$ independent
draws, each with mean $\mu$ and finite variance $\sigma^2$. Because the
expected squared deviation is $\mathbb{E}[(\bar X-\mu)^2]=\textrm{Var}(\bar
X)=\sigma^2/n$, Markov's inequality yields

$$
P\bigl(|\bar X-\mu|\geq t\bigr)\leq\frac{\sigma^2}{nt^2}.
$$

Here the miss probability shrinks only like $1/n$. To push the failure
probability from $1$ down to $10^{-6}$ at a fixed deviation $t$, we must grow
the sample size a million-fold.

How small is the actual miss probability? The simplest setting where we can
compute it exactly is a fair coin. Let $\hat p$ denote the fraction of heads in
$n$ independent flips, and ask for the probability that $\hat p$ misses
$\tfrac12$ by $t=0.1$ or more. Each flip has variance $\tfrac14$, so
Chebyshev's bound is $0.25/(0.01\,n)=25/n$. The exact probability is a sum of
binomial probabilities, which we evaluate in log space so that $n=5{,}000$ does
not underflow to zero.

<a id="mdl-concentration-generalization-chebyshev-s-rate-1" name="mdl-concentration-generalization-chebyshev-s-rate-1"></a>

```python
def exact_tail(n, t):
    """P(|p_hat - 1/2| >= t) for n fair flips, a binomial sum in log space."""
    k = np.arange(n + 1)
    log_pmf = n * np.log(0.5) + np.concatenate(
        ([0.0], np.cumsum(np.log((n - k[1:] + 1) / k[1:]))))
    in_tail = log_pmf[np.abs(k / n - 0.5) >= t - 1e-12]  # fp-safe boundary
    m = in_tail.max()
    return np.exp(m) * np.exp(in_tail - m).sum()  # stable log-sum-exp
```

At $n=1{,}000$ Chebyshev allows a miss in one experiment out of forty. Before
reading the table, guess how often such a miss really happens.

<a id="mdl-concentration-generalization-chebyshev-s-rate-2" name="mdl-concentration-generalization-chebyshev-s-rate-2"></a>

```python
t = 0.1
print(f'{"n":>6} {"exact":>10} {"Chebyshev":>10}')
for n in (10, 100, 1000, 5000):
    print(f'{n:6d} {exact_tail(n, t):10.2e} {0.25 / (n * t**2):10.2e}')
```

At $n=10$ the exact tail is $0.75$ while the bound, $2.5$, is trivial. At
$n=100$ the bound drops to $0.25$, roughly four times the exact $0.057$. Beyond
that point the two curves part ways dramatically. At $n=1{,}000$ the exact tail
is $2.7\times10^{-10}$ whereas Chebyshev still allows $0.025$, eight orders of
magnitude larger; by $n=5{,}000$ the gap has widened to forty-two orders of
magnitude. Every tenfold increase in $n$ merely divides Chebyshev's bound by
ten, while the exact tail sheds a fixed number of decimal places for every
hundred flips: on a logarithmic scale it descends along a straight line.

Unfortunately, Chebyshev's bound cannot be tightened without assuming more about
the distribution. As we saw in [Section 36.1](#sec_mdl-random_variables), it holds with
equality for a distribution supported on three points, so no bound relying
solely on the mean and variance can improve upon it in general. A coin flip,
however, has far more structure than two finite moments: its values are bounded,
which keeps all of its higher moments small as well. To harness all moments at
once, we turn to the moment generating function.

#### The Chernoff Method <a id="the-chernoff-method" name="the-chernoff-method"></a>

To see how to use higher moments, look at what Markov's and Chebyshev's
inequalities have in common. Suppose a function $g$ lies everywhere above the
indicator $\mathbf 1\{x\geq t\}$, a *majorant* of the indicator. Taking
expectations immediately gives
$P(X\geq t)=\mathbb{E}[\mathbf 1\{X\geq t\}]\leq\mathbb{E}[g(X)]$. Markov's
inequality chooses the linear majorant $g(x)=x/t$ for a nonnegative $X$, while
Chebyshev's chooses the quadratic $g(x)=(x/t)^2$ (applied to the centered
deviation $X-\mu$). Now notice that for any $\lambda>0$, the exponential
$e^{\lambda(x-t)}$ also lies above the indicator across the entire real line.
Panel (a) of [Figure: A tail bound is the expectation of a function lying above the…](#fig_mdl-conc-majorants) compares all three majorants for a
nonnegative $X$. Since the bound is simply the average of $g(X)$, what determines
its tightness is how small $g$ stays where the probability mass of $X$ actually
sits.

![A tail bound is the expectation of a function lying above the indicator. (a) For a threshold $t=2$, the indicator $\mathbf{1}\{x\geq t\}$ (black) and three functions above it: Markov's $x/t$, Chebyshev's $(x/t)^2$, and Chernoff's $e^{\lambda(x-t)}$ with $\lambda=1.5$. The shaded bump marks where the mass of $X$ sits; each bound is the average of its function under that mass, and raising $\lambda$ makes the exponential small there. (b) The Chernoff exponent $-\lambda nt+n\lambda^2/8$ for the mean of $n=100$ fair coins at $t=0.1$. Every $\lambda>0$ gives a valid bound; the best, at the minimum $\lambda=4t$ of the parabola, is $e^{-2}$.](img/mdl-prob-conc-majorants.svg)

<a id="fig_mdl-conc-majorants" name="fig_mdl-conc-majorants"></a>

The expectation of this exponential has a standard name. The *moment generating
function* (MGF) of $X$ is $\mathbb{E}[e^{\lambda X}]$, viewed as a function of
$\lambda$ wherever the expectation is finite. For a fair coin centered at zero,
$Z\in\{-\tfrac12,\tfrac12\}$, it is simply
$\tfrac12(e^{\lambda/2}+e^{-\lambda/2})=\cosh(\lambda/2)$. The MGF is finite for
every $\lambda$ whenever $X$ is bounded, but it is infinite for every
$\lambda>0$ when the right tail decays only polynomially, as with a Student-$t$
variable; for such heavy-tailed variables, the exponential method below does not
apply.

Applying Markov's inequality to the nonnegative random variable $e^{\lambda X}$
gives the bound in one line. Because $x\mapsto e^{\lambda x}$ is strictly
increasing for $\lambda>0$, the event $\{X\geq t\}$ is identical to
$\{e^{\lambda X}\geq e^{\lambda t}\}$, so

$$
P(X \geq t)
 = P\bigl(e^{\lambda X} \geq e^{\lambda t}\bigr)
 \leq e^{-\lambda t}\,\mathbb{E}\bigl[e^{\lambda X}\bigr],
\qquad\textrm{hence}\qquad
P(X \geq t) \leq \inf_{\lambda > 0}\, e^{-\lambda t}\,
\mathbb{E}\bigl[e^{\lambda X}\bigr].
$$

<p align="right">(36.9.1)</p>

<a id="eq_mdl-chernoff" name="eq_mdl-chernoff"></a>

Every choice of $\lambda>0$ yields a valid upper bound; taking the infimum
simply keeps the tightest one. This two-step recipe is the *Chernoff method*.

There is a second, equally decisive reason why the exponential is the right
majorant. When $S=X_1+\cdots+X_n$ is a sum of independent random variables,
$e^{\lambda S}=\prod_{i=1}^n e^{\lambda X_i}$ becomes a product of independent
factors, and the expectation of a product of independent variables is the
product of their expectations:

$$
\mathbb{E}\bigl[e^{\lambda S}\bigr]=\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda X_i}\bigr].
$$

Thus the moment generating function of a sum factorizes into the product of the
MGFs of its terms, so the logarithm of the Chernoff bound splits into a sum of
$n$ pieces and scales linearly with $n$. No polynomial majorant enjoys this
property: $\mathbb{E}[S^4]$ does not factor into a product of fourth moments.
All that remains is to bound the MGF of a single summand.

#### The Fair Coin <a id="the-fair-coin" name="the-fair-coin"></a>

Let us work through the fair coin all the way to the end, since this simplest
case already contains every step of the general proof. A centered flip
$Z=X-\tfrac12$ takes the values $\pm\tfrac12$ with equal probability, so its MGF
is $\mathbb{E}[e^{\lambda Z}]=\cosh(\lambda/2)$. Comparing the Taylor series of
$\cosh u$ and $e^{u^2/2}$ term by term gives

$$
\cosh u=\sum_{k\geq0}\frac{u^{2k}}{(2k)!}
\leq\sum_{k\geq0}\frac{(u^2/2)^k}{k!}=e^{u^2/2},
$$

because $(2k)!\geq2\cdot4\cdots(2k)=2^kk!$: the even factors of $(2k)!$ alone
already produce $2^kk!$, and every odd factor is at least $1$. Setting
$u=\lambda/2$, we see that a single centered flip satisfies
$\mathbb{E}[e^{\lambda Z}]\leq e^{\lambda^2/8}$ for every $\lambda$. By
comparison, a Gaussian $\mathcal N(0,\sigma^2)$ has
$\mathbb{E}[e^{\lambda X}]=e^{\lambda^2\sigma^2/2}$ (found by completing the
square in the integral), so a centered coin's MGF is never larger than that of a
Gaussian with standard deviation $\tfrac12$.

Now consider $n$ independent flips. The event $\hat p-\tfrac12\geq t$ is the
same as $\sum_{i=1}^n Z_i\geq nt$, so the Chernoff method and the product rule
give

$$
P\bigl(\hat p-\tfrac12\geq t\bigr)
\leq e^{-\lambda nt}\prod_{i=1}^n\mathbb{E}\bigl[e^{\lambda Z_i}\bigr]
\leq\exp\Bigl(-\lambda nt+\frac{n\lambda^2}{8}\Bigr).
$$

The exponent is a simple parabola in $\lambda$. Panel (b) of
[Figure: A tail bound is the expectation of a function lying above the…](#fig_mdl-conc-majorants) plots it for $n=100$ and $t=0.1$, where it
equals $-10\lambda+12.5\lambda^2$. Any $\lambda>0$ gives a valid bound, for
example $e^{-0.875}\approx0.42$ at $\lambda=0.1$. The tightest bound sits at the
vertex of the parabola, $\lambda=4t$, where the exponent simplifies to
$-4nt^2+2nt^2=-2nt^2$. By symmetry the lower tail obeys the same bound, and
adding the two tails yields

$$
P\bigl(|\hat p-\tfrac12|\geq t\bigr)\leq2e^{-2nt^2}.
$$

The probability of straying by $t$ now decays exponentially in $nt^2$. At
$n=100$ and $t=0.1$ this gives $2e^{-2}\approx0.27$, and at $n=1{,}000$ it drops
to $2e^{-20}\approx4.1\times10^{-9}$, a dramatic improvement over Chebyshev's
$0.025$.

Why does the exponential majorant work so well? At the threshold $S=nt$, the
function $e^{\lambda(S-nt)}$ equals $1$, while at the mean $S=0$, where almost
all the probability mass sits, it shrinks to $e^{-\lambda nt}$, exponentially
small in $n$. What prevents us from pushing $\lambda$ to infinity is that the
function grows steeply for $S>0$, so upward fluctuations carry disproportionate
weight. The product of the MGFs, bounded by $e^{n\lambda^2/8}$, measures that
penalty, and the optimal $\lambda=4t$ strikes the exact balance between the two.

Notice that the entire derivation relied on just one property of the coin: the
MGF of a centered flip is bounded by $e^{\lambda^2/8}$, the MGF of a Gaussian
with standard deviation $\tfrac12$, which is half the coin's range. Hoeffding's
lemma generalizes this single step, showing that *every* random variable
confined to an interval $[a,b]$ obeys the same bound with $(b-a)/2$ in place of
$\tfrac12$.

#### Hoeffding's Lemma and Hoeffding's Inequality <a id="hoeffding-s-lemma-and-hoeffding-s-inequality" name="hoeffding-s-lemma-and-hoeffding-s-inequality"></a>

A test-set loss is rarely a fair coin. An error rate of 8.3% behaves like a
heavily biased coin, and a clipped loss takes a continuum of values rather than
just $0$ and $1$. We would like the fair coin's exponential bound to hold for
*any* bounded random variable. The lemma that delivers this is the main
technical step of the section, and its proof rests on one elementary fact about
variances.

**Proposition (variance of a bounded variable).** *If $Y$ takes values in
$[a,b]$, then $\textrm{Var}(Y)\leq(b-a)^2/4$, with equality when $Y$ takes
the values $a$ and $b$ with probability $\tfrac12$ each.*

**Proof.** The mean minimizes the expected squared deviation, since
$\mathbb{E}[(Y-c)^2]=\textrm{Var}(Y)+(\mathbb{E}[Y]-c)^2$ for every choice of
center $c$. Taking $c=(a+b)/2$, every point of $[a,b]$ lies within $(b-a)/2$ of
the midpoint, so

$$
\textrm{Var}(Y)\leq\mathbb{E}\Bigl[\Bigl(Y-\frac{a+b}{2}\Bigr)^2\Bigr]
\leq\Bigl(\frac{b-a}{2}\Bigr)^2.
$$

Both inequalities become equalities when $Y$ places equal mass at the two
endpoints $a$ and $b$. $\blacksquare$

The fair coin on $[0,1]$ is precisely this extreme case, with variance
$\tfrac14$. With this variance bound in hand, we can prove Hoeffding's lemma.

**Proposition (Hoeffding's lemma).** *Let $X$ be a random variable with
$\mathbb{E}[X]=0$ taking values in $[a,b]$. Then for every
$\lambda\in\mathbb{R}$,*

$$
\mathbb{E}\bigl[e^{\lambda X}\bigr] \leq \exp\!\left(\frac{\lambda^2 (b-a)^2}{8}\right).
$$

<p align="right">(36.9.2)</p>

<a id="eq_mdl-hoeffding-lemma" name="eq_mdl-hoeffding-lemma"></a>

**Proof.** We want to show that the log-MGF
$\psi(\lambda)=\log\mathbb{E}[e^{\lambda X}]$ grows no faster than the
parabola $\lambda^2(b-a)^2/8$. Because $X$ is bounded, $\psi$ is finite and
smooth everywhere, allowing us to differentiate under the expectation. At
$\lambda=0$, we have $\psi(0)=\log 1=0$ and

$$
\psi'(\lambda) = \frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]},
\qquad\textrm{so}\qquad
\psi'(0) = \mathbb{E}[X] = 0 .
$$

Just as for the log-partition function of an exponential family
([Section 36.4](#sec_mdl-exponential-family)), the second derivative of $\psi$ is a
variance. Define the *tilted* distribution $q_\lambda$ by reweighting the
distribution of $X$ by $e^{\lambda x}$ and normalizing. Under $q_\lambda$,
$\psi'(\lambda)$ is the mean of $X$, and differentiating once more gives

$$
\psi''(\lambda)
 = \frac{\mathbb{E}[X^2 e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}
 - \left(\frac{\mathbb{E}[X e^{\lambda X}]}{\mathbb{E}[e^{\lambda X}]}\right)^{\!2}
 = \textrm{Var}_{q_\lambda}(X).
$$

Crucially, exponential tilting only reweights points; it never moves mass
outside $[a,b]$. Our variance bound therefore holds for $q_\lambda$ at every
$\lambda$, giving $\psi''(\lambda)\leq(b-a)^2/4$. Taylor's theorem with the
Lagrange remainder now finishes the proof: for some $\xi$ between $0$ and
$\lambda$,

$$
\psi(\lambda)
 = \psi(0) + \lambda\,\psi'(0) + \frac{\lambda^2}{2}\,\psi''(\xi)
 \leq \frac{\lambda^2 (b-a)^2}{8},
$$

and exponentiating both sides yields [Eq. 36.9.2](#eq_mdl-hoeffding-lemma).
$\blacksquare$

In words, any bounded, centered random variable has a moment generating function
no larger than that of a Gaussian with standard deviation $(b-a)/2$. For a
centered coin, $b-a=1$, so the lemma immediately recovers the bound
$\cosh(\lambda/2)\leq e^{\lambda^2/8}$ that we proved by Taylor series. With
that single ingredient in place, our coin proof carries over verbatim to any
average of independent bounded variables.

**Proposition (Hoeffding's inequality).** *Let $X_1,\ldots,X_n$ be
independent random variables with $X_i\in[a,b]$, and let
$\bar X = \frac1n\sum_i X_i$. Then for every $t>0$,*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{2 n t^2}{(b-a)^2}\right).
$$

<p align="right">(36.9.3)</p>

<a id="eq_mdl-hoeffding" name="eq_mdl-hoeffding"></a>

**Proof.** Let $Z_i = X_i - \mathbb{E}[X_i]$. Each $Z_i$ has mean zero and lies
in an interval of length $b-a$, so Hoeffding's lemma applies to every term. For
any $\lambda>0$, the Chernoff method [Eq. 36.9.1](#eq_mdl-chernoff) and the product
rule give

$$
\begin{aligned}
P(\bar X - \mathbb{E}[\bar X] \geq t)
 &= P\Bigl(\sum_i Z_i \geq nt\Bigr)
 \leq e^{-\lambda n t} \prod_{i=1}^n \mathbb{E}\bigl[e^{\lambda Z_i}\bigr] \\
 &\leq \exp\!\left(-\lambda n t + \frac{n\lambda^2 (b-a)^2}{8}\right).
\end{aligned}
$$

This is the same parabola we minimized for the coin, with $(b-a)^2$ in place of
$1$. Its minimum occurs at $\lambda = 4t/(b-a)^2$, where the exponent equals
$-2nt^2/(b-a)^2$. Applying the same argument to $-Z_i$ bounds the lower tail by
the same quantity, and adding the two tails produces the factor of $2$.
$\blacksquare$

Thus the sample mean of $n$ independent bounded variables strays from its
expectation by $t$ with a probability that decays exponentially in $nt^2$,
where $t$ is measured in units of the range $b-a$. Notice what the bound does
*not* require: no Gaussianity, no variance estimate, and no asymptotic limit. It
asks only for boundedness and independence, and it holds at every finite $n$.
Independence, however, is a genuine requirement: the bound does not apply to
the correlated samples of a Markov chain.

Look back at the proof and you will notice we never actually needed all the
intervals to have the same length. If the independent centered variables satisfy
$Y_i\in[a_i,b_i]$, the product of Hoeffding's lemma bounds replaces $n(b-a)^2$
by $\sum_i(b_i-a_i)^2$, and the same quadratic minimization gives

$$
P\Bigl(\Bigl|\sum_iY_i\Bigr|\geq s\Bigr)
\leq2\exp\Bigl(-\frac{2s^2}{\sum_i(b_i-a_i)^2}\Bigr).
$$

<p align="right">(36.9.4)</p>

<a id="eq_mdl-hoeffding-unequal" name="eq_mdl-hoeffding-unequal"></a>

We will put this unequal-range version to work shortly when we analyze random
directions in high dimensions.

Let us translate Hoeffding's inequality into a practical test-set size. For
losses in $[0,1]$, we have $b-a=1$, so the failure probability is at most
$\delta$ once $n\geq\log(2/\delta)/(2t^2)$. To estimate an error rate within
$t=0.01$ with failure probability $\delta=0.05$, we need
$n\geq\log 40/(2\cdot10^{-4})=18{,}444.4$, or $18{,}445$ test examples. This is
the figure quoted in [Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization), roughly twice
the 9,604 examples suggested by the asymptotic Gaussian approximation.

Equivalently, setting the right-hand side of [Eq. 36.9.3](#eq_mdl-hoeffding) equal to
$\delta$ and solving for $t$ gives the confidence-interval form used in
practice: with probability at least $1-\delta$,

$$
\bigl|\bar X - \mathbb{E}[\bar X]\bigr|
 \leq (b-a)\sqrt{\frac{\log(2/\delta)}{2n}} .
$$

<p align="right">(36.9.5)</p>

<a id="eq_mdl-hoeffding-interval" name="eq_mdl-hoeffding-interval"></a>

Just like the Gaussian interval $\hat\mu\pm1.96\,\hat\sigma/\sqrt n$, the
half-width shrinks at the $1/\sqrt n$ rate, but it comes with a strict
finite-sample guarantee.

Returning to our classifier with 830 errors on 10,000 images at $\delta=0.05$,
Hoeffding gives $\pm1.36\%$, compared with the Gaussian interval
$\pm1.96\sqrt{0.083\cdot0.917/10^4}=\pm0.54\%$. The two differ only in their
constants: Hoeffding replaces the empirical standard deviation $\hat\sigma=0.28$
by its worst-case value $(b-a)/2=0.5$, and replaces the Gaussian quantile $1.96$
by $\sqrt{2\log(2/\delta)}=2.72$, making the interval $2.5$ times wider. Whenever
the actual spread of the data is much smaller than their range, Hoeffding is
inevitably conservative, a gap that Bernstein's inequality will close below.

One might wonder whether the constant $\tfrac18$ in Hoeffding's lemma can be
sharpened. It cannot: a variable placing probability $\tfrac12$ at each endpoint
of $[a,b]$ attains $\tfrac18$ to second order in $\lambda$ (Exercise
[Sub-Gaussian random signs](#ex_mdl-concentration-generalization-random-signs)).

#### The Fair Coin in Numbers <a id="subsec_mdl-tail-bounds-numerical" name="subsec_mdl-tail-bounds-numerical"></a>

Let us see how close Hoeffding's bound $2e^{-2nt^2}$ comes to the exact tail of
the fair coin at $t=0.1$. We print both alongside their ratio, and plot them
together with Chebyshev's bound against $n$ on a logarithmic scale.

<a id="mdl-concentration-generalization-the-tail-race-in-code" name="mdl-concentration-generalization-the-tail-race-in-code"></a>

```python
print(f'{"n":>6} {"exact":>10} {"Hoeffding":>10} {"ratio":>8}')
for n in (10, 100, 1000, 5000):
    hoeffding = 2 * np.exp(-2 * n * t**2)
    print(f'{n:6d} {exact_tail(n, t):10.2e} {hoeffding:10.2e} '
          f'{hoeffding / exact_tail(n, t):8.1f}')

ns = np.arange(10, 701, 10)
d2l.plot(ns, [np.array([exact_tail(n, t) for n in ns]),
              0.25 / (ns * t**2), 2 * np.exp(-2 * ns * t**2)],
         'n', 'P(|p_hat - 1/2| >= 0.1)',
         legend=['exact', 'Chebyshev', 'Hoeffding'], yscale='log')
```

At $n=10$ both bounds exceed $1$ and are uninformative. At $n=100$, Chebyshev's
$0.25$ is actually a touch tighter than Hoeffding's $0.27$: at small sample
sizes the leading constants decide, and Chebyshev benefits from knowing the
exact variance $\tfrac14$. Once $n$ grows, however, the exponential rate takes
over completely. Hoeffding stays within a factor of 15 of the exact tail at
$n=1{,}000$ and within a factor of 57 at $n=5{,}000$.

On the logarithmic plot, the exact tail and Hoeffding's bound trace nearly
parallel straight lines. The logarithm of Hoeffding's bound drops by
$2t^2=0.02$ per flip, while the exact tail drops by roughly $0.0201$ per flip.
That sharper slope is the Kullback–Leibler divergence
$D_{\textrm{KL}}(0.6\|0.5)=0.6\log1.2+0.4\log0.8$ between a biased coin with
probability $0.6$ and a fair coin ([Section 37.3](34_chapter_mdl-information-theory.md#sec_mdl-divergences-distances)).
Applying the Chernoff method with the exact MGF of a Bernoulli variable recovers
this exact rate (Exercise [Chernoff bound for coins](#ex_mdl-concentration-generalization-chernoff-coins)).

Of course, when $n$ is tiny, no inequality can create evidence that is not
there. Recall the coin from the chapter introduction that landed heads 9 times
in 13 flips, a deviation of $t=2.5/13$ from $\tfrac12$. Hoeffding's bound on
such a deviation is $2e^{-2\cdot13\cdot(2.5/13)^2}=2e^{-0.96}\approx0.77$,
which rules out nothing. Even the exact two-sided binomial probability is
$0.27$: thirteen flips simply cannot rule out a fair coin.

#### Sub-Gaussian and Sub-Exponential Variables <a id="sub-gaussian-and-sub-exponential-variables" name="sub-gaussian-and-sub-exponential-variables"></a>

Hoeffding's interval for our 8.3% classifier was 2.5 times wider than the
Gaussian interval because it knows only the range of a 0/1 loss and ignores its
small variance. *Bernstein's inequality* incorporates both.

**Proposition (Bernstein's inequality).** *Let $X_1,\ldots,X_n$ be
independent with $\textrm{Var}(X_i)\leq\sigma^2$ and
$|X_i-\mathbb{E}[X_i]|\leq M$. Then for every $t>0$,*

$$
P\bigl(|\bar X - \mathbb{E}[\bar X]| \geq t\bigr)
 \leq 2\exp\!\left(-\frac{n t^2}{2\bigl(\sigma^2 + M t/3\bigr)}\right).
$$

<p align="right">(36.9.6)</p>

<a id="eq_mdl-bernstein" name="eq_mdl-bernstein"></a>

Once again, the proof is the Chernoff method
(Boucheron et al., 2013), paired with an MGF bound that tracks both
the variance and the range (worked out in Exercise
[Bernstein's inequality](#ex_mdl-concentration-generalization-bernstein)). Look at the two regimes
in the denominator. When $t$ is small, $\sigma^2$ dominates $Mt/3$ and the bound
behaves like a Gaussian tail with the *true* variance $\sigma^2$. When $t$ is
large, the linear term $Mt/3$ takes over and the tail decays only exponentially
in $t$ rather than as a Gaussian in $t^2$.

How much does accounting for the variance help in practice? Consider a
classifier with a 2% error rate on $n=10{,}000$ test examples: each 0/1 loss has
variance $\sigma^2=0.02\cdot0.98$, while its centered deviation satisfies $M=1$.
Setting the right-hand side of [Eq. 36.9.6](#eq_mdl-bernstein) equal to $\delta$
produces a quadratic equation in $t$, namely
$nt^2/(2(\sigma^2+t/3))=\log(2/\delta)$. Below, we solve this quadratic at
$\delta=0.05$ for both our 8.3% and 2% error rates alongside Hoeffding and the
Gaussian interval, computing both the plug-in estimate (using the observed rate
in the variance) and a fully guaranteed version that we explain right after the
output.

<a id="mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables" name="mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables"></a>

```python
def half_widths(p, n, delta=0.05, z=1.96):
    """Hoeffding, Bernstein (plug-in, guaranteed), Gaussian half-widths."""
    L = np.log(2 / delta)
    hoeffding = np.sqrt(L / (2 * n))
    c = 2 * L / 3  # Bernstein with M = 1: n t^2 - c t - 2 L var = 0
    bernstein = lambda var: (c + np.sqrt(c**2 + 8 * n * L * var)) / (2 * n)
    plug_in = t = bernstein(p * (1 - p))
    for _ in range(20):  # true rate at most p + t: a fixed point in t
        t = bernstein((p + t) * (1 - p - t))
    return hoeffding, plug_in, t, z * np.sqrt(p * (1 - p) / n)
```

Evaluating `half_widths(p, 10000)` at both the $8.3\%$ and $2.0\%$ error rates
compares the resulting 95% confidence half-widths across all four methods:

<a id="mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1" name="mdl-concentration-generalization-sub-gaussian-and-sub-exponential-variables-1"></a>

```python
for p in (0.083, 0.02):
    hoeffding, plug_in, bernstein, gauss = half_widths(p, 10000)
    print(f'error {p:.1%}: Hoeffding ±{hoeffding:.2%}, Bernstein '
          f'±{plug_in:.2%} (plug-in) ±{bernstein:.2%} (guaranteed), '
          f'Gaussian ±{gauss:.2%}')
```

At a 2% error rate, Bernstein's plug-in half-width shrinks to $\pm0.39\%$,
compared with Hoeffding's $\pm1.36\%$: roughly three and a half times tighter,
and within a factor of $1.4$ of the asymptotic Gaussian $\pm0.27\%$. At 8.3%
error the improvement is smaller but still substantial, narrowing $\pm1.36\%$
down to $\pm0.76\%$.

Strictly speaking, those two plug-in numbers ($\pm0.39\%$ and $\pm0.76\%$) are
not yet true finite-sample guarantees. The code substituted the observed rate
$\hat p$ into the variance $p(1-p)$, whereas Bernstein's inequality requires an
upper bound on the *true* variance, the exact same plug-in objection we raised
against the Gaussian interval. Fortunately, fixing this is inexpensive. Whenever
the bound holds, the true error rate is at most $\hat p+t$, so we simply solve
the same equation with the worst-case variance $(\hat p+t)(1-\hat p-t)$.
Iterating this fixed-point equation (as the cell does) nudges the half-widths
only slightly, to the fully guaranteed $\pm0.43\%$ and $\pm0.79\%$. This gives a
sharp answer to our opening question: for the classifier with 830 errors on
10,000 images, its true error rate lies within about $0.8\%$ of 8.3% with 95%
confidence. Because practical models typically operate at error rates of a few
percent, variance-aware bounds make a real difference.

Stepping back, Hoeffding's proof relied on just one property of the summands:
their moment generating functions were bounded by that of a Gaussian. Naming
this property lets us extend the same proof to unbounded random variables, and
clarifies exactly where it stops working. A random variable $X$ is
**sub-Gaussian** with *variance proxy* $\sigma^2$ if its centered MGF never
exceeds that of $\mathcal N(0,\sigma^2)$:

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\sigma^2}{2}\right)
\qquad\textrm{for all } \lambda\in\mathbb{R}.
$$

<p align="right">(36.9.7)</p>

<a id="eq_mdl-subgaussian" name="eq_mdl-subgaussian"></a>

Any sub-Gaussian variable has tails at least as light as a Gaussian's: applying
the Chernoff method with $\lambda=t/\sigma^2$ yields
$P(|X-\mathbb{E}[X]|\geq t)\leq2e^{-t^2/(2\sigma^2)}$. Keep in mind that
$\sigma^2$ here is a *proxy*, not necessarily the true variance. Comparing both
sides of [Eq. 36.9.7](#eq_mdl-subgaussian) to second order in $\lambda$ shows that the
proxy is never smaller than $\textrm{Var}(X)$, and it can be far larger: a 0/1
outcome with 2% error has variance $0.0196$, yet Hoeffding's lemma supplies the
proxy $\tfrac14$, which is precisely why Hoeffding's interval was so wide.

Three standard families are sub-Gaussian. A Gaussian $\mathcal N(\mu,\sigma^2)$
has proxy $\sigma^2$ with equality; any variable on $[a,b]$ has proxy
$(b-a)^2/4$ by Hoeffding's lemma; and a uniform random sign $\xi\in\{-1,+1\}$
has proxy $1$, since $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$
by our earlier series comparison. Best of all, sub-Gaussianity is preserved by
averaging: if $X_1,\ldots,X_n$ are independent with proxy $\sigma^2$, the
product rule gives $\bar X$ the proxy $\sigma^2/n$, and therefore
$P(|\bar X-\mathbb{E}\bar X|\geq t)\leq2e^{-nt^2/(2\sigma^2)}$.

Not every well-behaved random variable is sub-Gaussian, however, and the very
next quantity we need is not. The squared length of a Gaussian vector is a sum
of squares of standard Gaussians, and for a single standard Gaussian $x$,
completing the square gives

$$
\mathbb{E}\bigl[e^{\lambda(x^2-1)}\bigr]=\frac{e^{-\lambda}}{\sqrt{1-2\lambda}}
\qquad\textrm{for }\lambda<\tfrac12,
$$

while the expectation diverges to infinity for every $\lambda\geq\tfrac12$.
Because the MGF blows up at $\lambda=\tfrac12$, [Eq. 36.9.7](#eq_mdl-subgaussian)
cannot hold for $x^2$ at any variance proxy: its right tail decays like
$e^{-t/2}$, too slowly for a Gaussian bound.

Even so, a Gaussian-shaped MGF bound *does* hold on a restricted window around
$\lambda=0$. We say that a random variable $X$ is **sub-exponential** with
parameters $(\nu,\alpha)$ if

$$
\mathbb{E}\bigl[e^{\lambda (X - \mathbb{E}[X])}\bigr] \leq \exp\!\left(\frac{\lambda^2\nu^2}{2}\right)
\qquad\textrm{for } |\lambda| \leq \frac{1}{\alpha}.
$$

<p align="right">(36.9.8)</p>

<a id="eq_mdl-subexponential" name="eq_mdl-subexponential"></a>

Here $\nu^2$ acts as a local variance proxy near $\lambda=0$, while $1/\alpha$
sets the half-width of the admissible window, capping how large a $\lambda$ the
Chernoff method may choose. In [The Thin Shell](#subsec_mdl-thin-shell) we will see that
$x^2$ is sub-exponential with $\nu=2$ and $\alpha=4$. When we apply the Chernoff
method to an average of sub-exponential variables, the optimization naturally
splits at the boundary of this window. You may skip the proof on a first
reading; the next subsection uses only the statement.

**Proposition (sub-exponential tail bound).** *Let $X_1,\ldots,X_n$ be
independent and $(\nu,\alpha)$-sub-exponential. Then for every $t>0$,*

$$
P\bigl(|\bar X-\mathbb{E}[\bar X]|\geq t\bigr)
\leq2\exp\!\left(-\frac n2\min\Bigl(\frac{t^2}{\nu^2},\,\frac{t}{\alpha}\Bigr)\right).
$$

<p align="right">(36.9.9)</p>

<a id="eq_mdl-subexponential-tail" name="eq_mdl-subexponential-tail"></a>

**Proof.** For any $0<\lambda\leq1/\alpha$, the Chernoff method and the product
rule bound $P(\bar X-\mathbb{E}[\bar X]\geq t)$ by
$\exp(-\lambda nt+n\lambda^2\nu^2/2)$. When $t\leq\nu^2/\alpha$, the
unconstrained minimizer $\lambda=t/\nu^2$ falls inside the window and yields
$e^{-nt^2/(2\nu^2)}$. When $t>\nu^2/\alpha$, that minimizer lies outside the
window, so we clamp $\lambda$ to the largest admissible value,
$\lambda=1/\alpha$. The exponent becomes $-nt/\alpha+n\nu^2/(2\alpha^2)$, which
is at most $-nt/\alpha+nt/(2\alpha)=-nt/(2\alpha)$ because $\nu^2/\alpha<t$.
Combining both regimes gives an exponent of at most
$-\tfrac n2\min(t^2/\nu^2,t/\alpha)$. The lower tail follows identically using
$\lambda\in[-1/\alpha,0)$. $\blacksquare$

The contrast with sub-Gaussian averages is now crystal clear. Averages of
bounded or sub-Gaussian variables enjoy Gaussian-type tails $e^{-ct^2}$ at every
scale. A sub-exponential average has that same Gaussian tail for moderate
deviations below $\nu^2/\alpha$, and then transitions to a slower exponential
tail $e^{-nt/(2\alpha)}$ farther out.

### Probability in High Dimension <a id="probability-in-high-dimension" name="probability-in-high-dimension"></a>

Up to now, our bounds have protected a single sample average. Now consider a
random vector in $\mathbb{R}^d$ with $d$ independent coordinates: both its
squared length and its inner products with other vectors are sums over those $d$
coordinates. Concentration inequalities therefore govern the geometry of
high-dimensional space. If you are jumping in here, you only need two results
from the first half of the section: the sub-exponential tail bound
[Eq. 36.9.9](#eq_mdl-subexponential-tail) for squared lengths, and the unequal-range
Hoeffding bound [Eq. 36.9.4](#eq_mdl-hoeffding-unequal) for inner products.

#### The Thin Shell <a id="subsec_mdl-thin-shell" name="subsec_mdl-thin-shell"></a>

Draw a standard Gaussian vector $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf
I_{784})$, which has as many coordinates as a $28\times28$ image. Its
probability density is highest at the origin. Surprisingly, however, the
probability that $\mathbf x$ lands within distance 14 of the origin (half its
typical length) is roughly $10^{-110}$, the chance that a sum of 784 squared
standard Gaussians is at most 196. No sample you could ever draw on a computer
will contain a point anywhere near the mode. Instead, a typical draw has norm
$28.0\pm0.7$.

The explanation is that $\|\mathbf x\|^2=\sum_{i=1}^d x_i^2$ is a sum of $d$
independent terms, each with mean $1$, so $\|\mathbf x\|^2/d$ is simply a sample
mean. Because $x_i^2$ is unbounded, Hoeffding's inequality does not apply, but
our sub-exponential bound handles it cleanly.

**Proposition (norm concentration).** *Let
$\mathbf x\sim\mathcal N(\mathbf 0,\mathbf I_d)$. For every
$0<\varepsilon\leq 1$,*

$$
P\!\left(\Bigl|\frac{\|\mathbf x\|}{\sqrt d} - 1\Bigr| \geq \varepsilon\right)
 \leq 2\exp\!\left(-\frac{d\,\varepsilon^2}{8}\right).
$$

<p align="right">(36.9.10)</p>

<a id="eq_mdl-norm-concentration" name="eq_mdl-norm-concentration"></a>

**Proof.** The argument proceeds in three short steps. First, a power-series
comparison (Exercise [Chi-square tail](#ex_mdl-concentration-generalization-chi-square-tail))
shows that the MGF of a centered square, $e^{-\lambda}/\sqrt{1-2\lambda}$,
satisfies

$$
\mathbb{E}\bigl[e^{\lambda (x_i^2 - 1)}\bigr] \leq e^{2\lambda^2}
\qquad\textrm{for } |\lambda| \leq \tfrac14 .
$$

<p align="right">(36.9.11)</p>

<a id="eq_mdl-chi2-mgf" name="eq_mdl-chi2-mgf"></a>

In the terminology of [Eq. 36.9.8](#eq_mdl-subexponential), $x_i^2$ is sub-exponential
with $\nu=2$ and $\alpha=4$. Second, applying the sub-exponential tail bound
[Eq. 36.9.9](#eq_mdl-subexponential-tail) with $n=d$ and $t=\varepsilon$ gives

$$
P\Bigl(\Bigl|\frac{\|\mathbf x\|^2}{d}-1\Bigr|\geq\varepsilon\Bigr)
\leq2\exp\Bigl(-\frac d2\min\Bigl(\frac{\varepsilon^2}{4},\frac{\varepsilon}{4}\Bigr)\Bigr)
=2e^{-d\varepsilon^2/8}
\qquad\textrm{for }\varepsilon\leq1.
$$

Third, we pass from the squared norm to the norm itself. Let
$z=\|\mathbf x\|/\sqrt d\geq0$. Whenever $|z-1|\geq\varepsilon$, we also have
$|z^2-1|=|z-1|\,(z+1)\geq\varepsilon$, since $z+1\geq1$. Thus the event for the
norm is contained in the event for the squared norm and inherits its upper
bound. $\blacksquare$

In short, the probability that the length of a standard Gaussian vector misses
$\sqrt d$ by a fixed fraction decays exponentially in the dimension $d$. Note
that the restriction $\varepsilon\leq1$ is an artifact of bounding the *squared*
norm, whose upper tail beyond $\varepsilon=1$ decays only exponentially as
$e^{-d\varepsilon/8}$ (Exercise
[Chi-square tail](#ex_mdl-concentration-generalization-chi-square-tail)). The norm itself
keeps a Gaussian tail at every scale: exceeding $(1+\varepsilon)\sqrt d$ forces
the squared norm above $(1+2\varepsilon+\varepsilon^2)d$, whose probability is
at most $e^{-d\min(s,s^2)/8}$ with $s=2\varepsilon+\varepsilon^2$; since
$s\geq\varepsilon^2$ and $s^2\geq4\varepsilon^2$, this is at most
$e^{-d\varepsilon^2/8}$.

How thick is this shell of typical norms? Since $\mathbb{E}[x^4]=3$, each
coordinate square has $\textrm{Var}(x^2)=3-1=2$, giving
$\textrm{Var}(\|\mathbf x\|^2)=2d$. Linearizing the square root around $d$ gives
$\|\mathbf x\|\approx\sqrt d+(\|\mathbf x\|^2-d)/(2\sqrt d)$, so the standard
deviation of $\|\mathbf x\|$ is approximately $\sqrt{2d}/(2\sqrt d)=1/\sqrt2
\approx0.71$, independent of the dimension. Remarkably, a standard Gaussian in
$\mathbb{R}^d$ concentrates on a thin shell of radius $\sqrt d$ whose thickness
stays of order one no matter how large $d$ becomes.

Why does all the probability mass sit so far from the mode? The joint density
$(2\pi)^{-d/2}e^{-\|\mathbf x\|^2/2}$ depends on $\mathbf x$ solely through its
radius $r=\|\mathbf x\|$, while the surface area of a sphere of radius $r$ grows
like $r^{d-1}$. Multiplying density by surface area, the distribution of the
radius $\|\mathbf x\|$ is proportional to $r^{d-1}e^{-r^2/2}$. As $r$ grows, the
volume factor $r^{d-1}$ explodes while the density $e^{-r^2/2}$ plummets; their
product peaks where the derivative of $(d-1)\log r-r^2/2$ vanishes, namely at
$r=\sqrt{d-1}$. Panel (a) of [Figure: The thin shell](#fig_mdl-conc-shell) illustrates this
competition between volume and density at $d=20$.

At a typical point of norm $\sqrt d$, the pointwise density is $e^{-d/2}$ times
its value at the origin (a tiny $10^{-170}$ when $d=784$), yet there is so much
more surface area at radius $\sqrt d$ that virtually all the mass lives there.
Panel (b) displays the exact density of
$\|\mathbf x\|$ from $d=2$ to $d=512$: the peaks march outward like $\sqrt d$
while their widths stay pinned near $1/\sqrt2$.

![The thin shell. (a) At $d=20$ the Gaussian density $e^{-r^2/2}$ falls with the radius $r$, the volume $r^{d-1}$ of the shell at radius $r$ grows, and their product, the density of $\|\mathbf{x}\|$, peaks at $\sqrt{d-1}$, far from the origin where the density is largest; each curve is scaled to maximum 1. (b) The exact density of $\|\mathbf{x}\|$ for $\mathbf{x}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$ and $d=2,8,32,128,512$. The centers move out like $\sqrt{d}$; the widths stay near $1/\sqrt{2}$.](img/mdl-prob-conc-shell.svg)

<a id="fig_mdl-conc-shell" name="fig_mdl-conc-shell"></a>

Notice that our bound captures the exponential scaling in $d$, though not the
exact numerical value. A norm below 14 at $d=784$ corresponds to
$\varepsilon=\tfrac12$, for which [Eq. 36.9.10](#eq_mdl-norm-concentration) gives
$2e^{-784/32}=2e^{-24.5}\approx5\times10^{-11}$, compared with the exact
$10^{-110}$. The constant $8$ in the denominator is loose, but the qualitative
conclusion, exponential decay in $d$, is right on target.

#### Near-Orthogonality of Random Directions <a id="near-orthogonality-of-random-directions" name="near-orthogonality-of-random-directions"></a>

In [Section 33.1](30_chapter_mdl-linear-algebra.md#sec_mdl-geometry-linear-algebraic-ops), we saw that the cosine of
the angle between a fixed unit vector and a random direction in $\mathbb{R}^d$
has variance $1/d$. Paired with Chebyshev's inequality, that gave a weak tail of
order $1/(d\varepsilon^2)$. Concentration sharpens this to an exponential tail,
which in turn lets us count how many random directions can be simultaneously
nearly orthogonal.

Random sign vectors provide the cleanest calculation. Fix any unit vector
$\mathbf u$ and draw independent uniform signs $x_i\in\{-1,+1\}$. Each term
$u_ix_i$ of the inner product $\langle\mathbf x,\mathbf u\rangle$ has mean zero
and lies in $[-|u_i|,|u_i|]$, an interval of length $2|u_i|$. Substituting these
ranges into our unequal-range Hoeffding bound [Eq. 36.9.4](#eq_mdl-hoeffding-unequal),
the denominator becomes $4\sum_i u_i^2=4$, leaving

$$
P\bigl(|\langle\mathbf x,\mathbf u\rangle| \geq s\bigr)
 \leq 2 e^{-s^2/2}.
$$

<p align="right">(36.9.12)</p>

<a id="eq_mdl-inner-product-tail" name="eq_mdl-inner-product-tail"></a>

The inner product of a random sign vector with any fixed unit vector stays of
order one with a Gaussian tail, because the $\pm|u_i|$ contributions largely
cancel. Meanwhile, the norm of $\mathbf x$ is $\sqrt d$. Setting
$s=\varepsilon\sqrt d$ immediately gives
$P(|\cos(\mathbf x,\mathbf u)|\geq\varepsilon)\leq2e^{-d\varepsilon^2/2}$. For a
standard Gaussian vector $\mathbf x$, the same behavior holds: the inner product
$\langle\mathbf x,\mathbf u\rangle$ is itself a standard Gaussian for every unit
vector $\mathbf u$, so it obeys the exact same tail $2e^{-s^2/2}$, and the thin shell
keeps $\|\mathbf x\|$ within a few percent of $\sqrt d$.

With an exponential tail in hand, we can control *many* pairs at once using one
extra tool: the *union bound*, which states that the probability that at least
one of several events occurs is at most the sum of their individual
probabilities, regardless of whether those events are independent. Take $m$
independent random sign vectors. They form $m(m-1)/2<m^2/2$ distinct pairs, and
any single pair has $|\cos|\geq\varepsilon$ with probability at most
$2e^{-d\varepsilon^2/2}$. By the union bound, the probability that *any* pair
exceeds $\varepsilon$ is at most $m^2e^{-d\varepsilon^2/2}$. Consequently, with
probability at least $1-\delta$, all pairwise cosines stay below $\varepsilon$
whenever $m\leq\sqrt\delta\,e^{d\varepsilon^2/4}$. In high dimensions, you can
pack *exponentially* many nearly orthogonal vectors into $\mathbb{R}^d$.

Let us plug in $d=784$ and $\delta=0.05$. Even this loose bound guarantees
roughly 570 directions with all pairwise $|\cos|<0.2$, and roughly $10^7$
directions with all pairwise $|\cos|<0.3$. And those are worst-case guarantees
over all pairs; a single typical pair has $|\cos|$ much smaller, around
$\sqrt{2/(\pi d)}\approx0.028$, the mean absolute value of a Gaussian with
standard deviation $1/\sqrt d$.

Of course, learned neural network embeddings are not independent random
vectors, and that is precisely why this calculation is useful. At $d=784$, a
cosine similarity of $0.3$ sits more than eight standard deviations
($1/\sqrt{784}=0.036$) above what independent random directions produce. Random
directions thus serve as the null model against which genuine geometric
structure in trained embeddings is measured.

#### The Thin Shell in Numbers <a id="subsec_mdl-measuring-shell" name="subsec_mdl-measuring-shell"></a>

Because our theoretical bounds have loose constants, let us measure the true
numbers directly. Our tangent-line argument predicts that the standard deviation
of $\|\mathbf x\|$ stays near $1/\sqrt2\approx0.71$ at every dimension $d$,
while the Gaussian approximation predicts a mean $|\cos|$ of
$\sqrt{2/(\pi d)}$. Below, we draw 10,000 pairs of standard Gaussian vectors at
$d=2,20,200,2000$ to test both predictions; notice that one row will not match.

<a id="mdl-distributions-multivariate-gaussian-1" name="mdl-distributions-multivariate-gaussian-1"></a>

```python
for d in (2, 20, 200, 2000):
    x, y = rng.standard_normal((2, 10000, d))
    nx = np.linalg.norm(x, axis=1)
    cos = (x * y).sum(1) / (nx * np.linalg.norm(y, axis=1))
    print(f'd = {d:4d}: mean ||x||/sqrt(d) = {(nx / np.sqrt(d)).mean():.3f}, '
          f'sd ||x|| = {nx.std():.2f}, mean |cos| = {np.abs(cos).mean():.4f}'
          f' vs {np.sqrt(2 / (np.pi * d)):.4f}')
```

As predicted, the standard deviation of the norm sits near $0.65$ at $d=2$ and
settles right around $0.7$ thereafter, even as the norm itself climbs from
roughly 1.3 to 45. The one row that does not match the asymptotic formula is
$d=2$, where the mean $|\cos|$ is about $0.64$: in the plane, the angle between
two isotropic vectors is uniform, giving $\mathbb{E}|\cos\theta|=2/\pi$, whereas
$\sqrt{2/(\pi d)}$ is a high-dimensional approximation. From $d=20$ onward, the
measured values (about $0.18$, $0.057$, and $0.018$) agree with the formula to
within a few percent.

Two follow-up questions make the geometry even more vivid. First, what fraction
of the probability mass lies within 10% of the typical norm, inside the shell
$(1\pm0.1)\sqrt d$? Second, do Euclidean distances still separate nearby points
from distant ones? To measure separation, we compute the *contrast* of a query
point, $(d_{\max}-d_{\min})/d_{\min}$ across its distances to 200 random points,
and report the median contrast over 100 queries.

<a id="mdl-concentration-generalization-measuring-the-shell" name="mdl-concentration-generalization-measuring-the-shell"></a>

```python
eps = 0.1
for d in (2, 20, 200, 2000):
    x = rng.standard_normal((10000, d))
    ratio = np.linalg.norm(x, axis=1) / np.sqrt(d)
    shell = np.mean(np.abs(ratio - 1) <= eps)          # mass in the 10% shell
    query, points = x[:100], x[100:300]                # 100 queries, 200 points
    dist = np.linalg.norm(query[:, None] - points[None], axis=2)  # (100, 200)
    contrast = (dist.max(1) - dist.min(1)) / dist.min(1)
    print(f'd = {d:4d}: mass in (1 ± 0.1) sqrt(d) = {shell:6.1%}, '
          f'median contrast = {np.median(contrast):.3f}')
```

At $d=2$, the 10% shell captures only about 15% of the mass; by $d=20$ it
captures roughly 47%, and by $d=200$ roughly 95%. That 95% matches our
tangent-line estimate: at $d=200$, the ratio $\|\mathbf x\|/\sqrt d$ has
standard deviation $1/\sqrt{2d}=0.05$, so $\pm0.1$ spans two standard
deviations on either side of the mean. By $d=2000$, all 10,000 draws land
inside the shell. Meanwhile, the median distance contrast collapses from around
30 at $d=2$ (fluctuating between roughly 25 and 40 from run to run) down to
about 1.2, 0.27, and finally 0.08. At $d=2000$, for a typical query, the
farthest of 200 random points is less than 10% farther away than the nearest.

#### Consequences for Deep Learning <a id="subsec_mdl-concentration-dl" name="subsec_mdl-concentration-dl"></a>

Three standard practices in deep learning rest directly on this high-dimensional
geometry.

**Initialization.** LeCun initialization (LeCun et al., 1998)
samples the entries of a $d\times d$ weight matrix independently with variance
$1/d$, and He initialization (He et al., 2015) uses variance $2/d$
for ReLU networks ([Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability)). The classical derivation
of these scales works in expectation over all random draws of the weights: at
LeCun's scale, each pre-activation $\langle\mathbf w,\mathbf x\rangle$ has
variance $\|\mathbf x\|^2/d$, which norm concentration keeps close to $1$ for
inputs with unit-variance coordinates. In practice, however, we initialize and
train a *single* network, not an average over infinitely many. Concentration
tells us when that expectation actually describes our one draw.

For a single He-initialized ReLU layer of width $d$, the ratio
$\rho=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$ of squared activation norms has
mean $1$ and variance $5/d$ (Exercise
[Activation norms through depth](#ex_mdl-concentration-generalization-depth-norms)), so one layer perturbs
the squared norm by roughly $\sqrt{5/d}$, or about 10% at $d=512$. Across $K$
layers, these multiplicative fluctuations add on a logarithmic scale, giving
$\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ a variance of roughly $5K/d$. The
expected-variance heuristic therefore describes a typical network only while
$K\ll d$. At $K=50$ and $d=512$, the log-variance reaches about $0.5$, meaning
the squared norm of a typical initialized network is already off by a factor of
two in either direction.

**Distances and nearest neighbors.** For two independent standard Gaussian
draws, the difference satisfies
$\mathbf x-\mathbf y\sim\mathcal N(\mathbf 0,2\mathbf I)$, so norm concentration
applies directly to $(\mathbf x-\mathbf y)/\sqrt2$: each pairwise distance falls
in $(1\pm\varepsilon)\sqrt{2d}$ except with probability $2e^{-d\varepsilon^2/8}$.
Applying the same union bound we used for directions places *all* pairwise
distances among $n$ points inside that narrow band simultaneously once
$d\geq(8/\varepsilon^2)\log(n^2/\delta)$, a threshold that grows only
logarithmically with $n$. When every distance is nearly the same, nearest and
farthest neighbors differ by only a small relative margin, just as our contrast
experiment showed. Real learned embeddings retain meaningful distance contrast
only because real data lie near a much lower-dimensional structure. On the
flip side, this same calculation yields a powerful tool: a random projection
down to $k$ dimensions preserves all pairwise distances among $n$ points once
$k$ is of order $\log n$, regardless of the ambient dimension (Exercise
[Random projections preserve distances](#ex_mdl-concentration-generalization-johnson-lindenstrauss)).

**Latent codes.** A generative decoder trained on latent codes
$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ almost exclusively sees inputs
whose norm is close to $\sqrt d$. Both the prior mean (norm $0$) and the
midpoint of the straight chord connecting two independent codes (norm close to
$\sqrt{d/2}$) lie deep in the empty interior where the decoder was never
trained. For this reason, practitioners typically interpolate between latent
codes along a spherical arc rather than a straight line, as
[Figure: Two ways to interpolate between latent codes…](#fig_mdl-conc-slerp-vs-lerp) illustrates (Exercise
[Latent interpolation](#ex_mdl-concentration-generalization-latent-interpolation)).

![Two ways to interpolate between latent codes $\mathbf{z}_1,\mathbf{z}_2\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$. (a) Both codes lie in the thin shell of radius $\sqrt d$ (shaded) and are nearly orthogonal. The straight chord (lerp) cuts through the interior, and its midpoint has norm about $\sqrt{d/2}$; the spherical arc (slerp) stays in the shell. (b) The norm along each path, divided by $\sqrt d$, for one random pair at $d=512$.](img/mdl-prob-conc-slerp-vs-lerp.svg)

<a id="fig_mdl-conc-slerp-vs-lerp" name="fig_mdl-conc-slerp-vs-lerp"></a>

One crucial limitation remains. Every bound in this section protects a single
quantity fixed *before* the data are drawn. A learning algorithm, by contrast,
inspects the data and picks the best model among many candidates *after* the
fact, and the best of many fair coins will always look biased. In
[Section 36.10](#sec_mdl-generalization-bounds), we show how to extend concentration
inequalities to account for that selection.

### Summary <a id="summary-9" name="summary-9"></a>

How far can an average of $n$ independent terms stray from its expectation at a
finite sample size $n$? Chebyshev's inequality gives a tail probability that
decays only like $1/n$, far too slowly when we need a guarantee that almost
never fails. The Chernoff method applies Markov's inequality to $e^{\lambda X}$,
turning the moment generating function of an independent sum into a product, and
then optimizes over $\lambda$. Combined with Hoeffding's lemma, this yields the
exponential tail $2e^{-2nt^2}$ for losses in $[0,1]$ and a finite-sample
confidence interval of half-width $\sqrt{\log(2/\delta)/(2n)}$; Bernstein's
inequality tightens this interval substantially whenever the variance is small
relative to the range. Applied to the $d$ coordinates of a random vector, the
same ideas show that a standard Gaussian concentrates on a thin shell of radius
$\sqrt d$ and thickness about $1/\sqrt2$, and that exponentially many random
directions are pairwise nearly orthogonal. Together, these results tell us how
to size test sets, when initialization heuristics hold for a single trained
network, and how to judge cosine similarities and distances in high-dimensional
embeddings.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_mdl-concentration-generalization-random-signs" name="ex_mdl-concentration-generalization-random-signs"></a>**Sub-Gaussian random signs.** A random sign $\xi$ takes the values $-1$
   and $+1$ with probability $\tfrac12$ each, so that
   $\mathbb{E}[e^{\lambda\xi}]=\cosh\lambda\leq e^{\lambda^2/2}$.
    1. Conclude with the Chernoff method [Eq. 36.9.1](#eq_mdl-chernoff) that the
       average $\bar\xi$ of $n$ independent random signs satisfies
       $P(|\bar\xi|\geq t)\leq 2e^{-nt^2/2}$.
    1. Hoeffding's lemma [Eq. 36.9.2](#eq_mdl-hoeffding-lemma) with $[a,b]=[-1,1]$
       also gives a variance proxy for $\xi$. Compare it with the bound
       $\cosh\lambda\leq e^{\lambda^2/2}$. Expand
       $\log\cosh\lambda=\lambda^2/2-\lambda^4/12+\cdots$ around
       $\lambda=0$, and explain why no constant smaller than $\tfrac18$ can
       replace the $\tfrac18$ in [Eq. 36.9.2](#eq_mdl-hoeffding-lemma) for all
       bounded variables.

1. <a id="ex_mdl-concentration-generalization-latent-interpolation" name="ex_mdl-concentration-generalization-latent-interpolation"></a>**Latent interpolation.** A generative model decodes latent codes
   $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$ with $d=512$. Let
   $\mathbf z_1,\mathbf z_2$ be two independent codes and
   $\mathbf z(\gamma)=(1-\gamma)\mathbf z_1+\gamma\mathbf z_2$ for
   $\gamma\in[0,1]$ their linear interpolation.
    1. Find the distribution of $\mathbf z(\gamma)$ and the approximate
       value of $\|\mathbf z(\gamma)\|$. At which $\gamma$ is the norm
       smallest?
    1. Use [Eq. 36.9.10](#eq_mdl-norm-concentration) to bound the probability that
       the midpoint $\mathbf z(\tfrac12)$ has norm at least $0.9\sqrt d$,
       that is, reaches the shell $(1\pm 0.1)\sqrt d$ in which typical codes
       lie. Then compute the exact probability, which is
       $P(\chi^2_{512}\geq 2\cdot0.81\cdot512)$ for a chi-square variable
       with 512 degrees of freedom (`scipy.stats.chi2.sf`). By how many
       orders of magnitude is the bound loose?
    1. Spherical interpolation (White, 2016) replaces the chord by the
       arc

       $$\tilde{\mathbf z}(\gamma)=\frac{\sin((1-\gamma)\theta)}{\sin\theta}\,\mathbf z_1+\frac{\sin(\gamma\theta)}{\sin\theta}\,\mathbf z_2,$$

       where $\theta$ is the angle between $\mathbf z_1$ and $\mathbf z_2$.
       Show that $\|\tilde{\mathbf z}(\gamma)\|=r$ for all $\gamma$ when
       $\|\mathbf z_1\|=\|\mathbf z_2\|=r$. Which value does $\theta$ take
       approximately for $d=512$, and why?

1. <a id="ex_mdl-concentration-generalization-chernoff-coins" name="ex_mdl-concentration-generalization-chernoff-coins"></a>[code] **Chernoff bound for coins.** ● Let $\hat p$ be the fraction of
   heads in $n$ independent flips of a coin with bias $p$, and let $a>p$.
    1. Apply the Chernoff method [Eq. 36.9.1](#eq_mdl-chernoff) to $n\hat p$, whose
       moment generating function is $(1-p+pe^\lambda)^n$. Optimize over
       $\lambda$ and show that $P(\hat p\geq a)\leq e^{-n\,D_{\textrm{KL}}(a\|p)}$,
       where
       $D_{\textrm{KL}}(a\|p)=a\log\frac ap+(1-a)\log\frac{1-a}{1-p}$.
    1. Show that $D_{\textrm{KL}}(a\|p)\geq 2(a-p)^2$ by examining the
       second derivative in $a$, so that the bound of (a) is never weaker
       than one side of Hoeffding's bound. Evaluate both exponents for
       $p=\tfrac12$ and $a=0.6$.
    1. Add the two-sided bound $2e^{-n\,D_{\textrm{KL}}(0.6\|0.5)}$ as a
       column to the table of [The Fair Coin in Numbers](#subsec_mdl-tail-bounds-numerical),
       for $n\in\{10,100,1000,5000\}$. The ratio of the exact tail to this
       bound still decreases with $n$. How does it scale with $n$, and what
       does the scaling say about the factor that the Chernoff method
       loses?

1. <a id="ex_mdl-concentration-generalization-chi-square-tail" name="ex_mdl-concentration-generalization-chi-square-tail"></a>**Chi-square tail.** ● The proof of [Eq. 36.9.10](#eq_mdl-norm-concentration)
   rests on the bound [Eq. 36.9.11](#eq_mdl-chi2-mgf) for $x^2-1$ with
   $x\sim\mathcal N(0,1)$, which the proof states without derivation.
    1. Show that $\mathbb{E}[e^{\lambda(x^2-1)}]=e^{-\lambda}/\sqrt{1-2\lambda}$
       for $\lambda<\tfrac12$ by completing the square in the Gaussian
       integral.
    1. Expand $\log\mathbb{E}[e^{\lambda(x^2-1)}]$ into a power series in
       $2\lambda$ and prove [Eq. 36.9.11](#eq_mdl-chi2-mgf). The series starts at
       the quadratic term.
    1. The proof of [Eq. 36.9.10](#eq_mdl-norm-concentration) takes
       $\lambda=\varepsilon/4$, which is admissible only for
       $\varepsilon\leq 1$. For $\varepsilon>1$, set $\lambda=\tfrac14$ and
       bound $P(\|\mathbf x\|^2\geq(1+\varepsilon)d)$. Does the result decay
       like $e^{-c\varepsilon^2}$ or like $e^{-c\varepsilon}$ in
       $\varepsilon$, and which regime of
       [Eq. 36.9.9](#eq_mdl-subexponential-tail) does it belong to?

1. <a id="ex_mdl-concentration-generalization-depth-norms" name="ex_mdl-concentration-generalization-depth-norms"></a>[code] **Activation norms through depth.** ● Consider a ReLU network of
   width $d$ and depth $K$ without biases,
   $\mathbf h_k=\mathrm{ReLU}(\mathbf W_k\mathbf h_{k-1})$, whose weights are
   independent draws from $\mathcal N(0,2/d)$ (He
   initialization, [Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability)). Let
   $\rho_k=\|\mathbf h_k\|^2/\|\mathbf h_{k-1}\|^2$. How such norms fluctuate
   with depth and width was analyzed by Hanin & Nica (2020).
    1. Show that, given $\mathbf h_{k-1}\ne\mathbf 0$, the ratio $\rho_k$ is
       distributed as $\frac2d\sum_{j=1}^d\mathrm{ReLU}(g_j)^2$ with
       independent $g_j\sim\mathcal N(0,1)$, whatever the direction of
       $\mathbf h_{k-1}$. Conclude that $\mathbb{E}[\rho_k]=1$ and
       $\textrm{Var}(\rho_k)=5/d$, using $\mathbb{E}[g^2]=1$ and
       $\mathbb{E}[g^4]=3$.
    1. Write $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$ as a sum of $K$
       independent terms ($\rho_k=0$ has probability $2^{-d}$ per layer;
       ignore it). Expand $\log\rho$ to second order around $1$ and predict
       the mean and variance of this sum in terms of $K/d$.
    1. Simulate $1{,}000$ networks for each width $d\in\{32,128\}$ and depth
       $K\in\{1,10,50\}$, each with a fresh standard Gaussian input. Compare
       the mean and variance of $\log(\|\mathbf h_K\|^2/\|\mathbf h_0\|^2)$
       with (b), and report the mean and the median of the ratio
       $\|\mathbf h_K\|^2/\|\mathbf h_0\|^2$ itself. The variance calculation
       of [Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability) gives
       $\mathbb{E}[\|\mathbf h_K\|^2/\|\mathbf h_0\|^2]=1$ at every depth.
       Repeat the run at $K=50$ and $d=32$ several times. Why does the
       sample mean over $1{,}000$ networks scatter so widely around $1$? Why
       does the expectation not describe a typical network there?

1. <a id="ex_mdl-concentration-generalization-johnson-lindenstrauss" name="ex_mdl-concentration-generalization-johnson-lindenstrauss"></a>[code] **Random projections preserve distances.** ● Let
   $\mathbf A\in\mathbb{R}^{k\times d}$ have independent $\mathcal N(0,1/k)$
   entries.
    1. Show that for a fixed $\mathbf v\neq\mathbf 0$ the ratio
       $\|\mathbf A\mathbf v\|^2/\|\mathbf v\|^2$ has the distribution of
       $\|\mathbf g\|^2/k$ with $\mathbf g\sim\mathcal N(\mathbf 0,\mathbf I_k)$,
       so that by [Eq. 36.9.10](#eq_mdl-norm-concentration)
       $P(|\|\mathbf A\mathbf v\|/\|\mathbf v\|-1|\geq\varepsilon)\leq
       2e^{-k\varepsilon^2/8}$. Hint: rotate so that $\mathbf v$ lies
       along the first axis.
    1. For $n$ points, apply (a) to the $n(n-1)/2$ differences and a union
       bound. Show that all pairwise distances are preserved within a
       factor $1\pm\varepsilon$ with probability at least $1-\delta$ once
       $k\geq(8/\varepsilon^2)\log(n^2/\delta)$, a bound that does not
       depend on $d$. This is the Johnson–Lindenstrauss lemma. Evaluate it
       for $n=1{,}000$, $\varepsilon=0.3$ and $\delta=0.05$.
    1. Verify it on $1{,}000$ standard Gaussian points in $d=2{,}000$.
       Project to $k\in\{50,200,800\}$ and report the largest distortion
       $|\|\mathbf A(\mathbf x_i-\mathbf x_j)\|/\|\mathbf x_i-\mathbf x_j\|-1|$
       over all pairs, together with the typical fluctuation
       $1/\sqrt{2k}$. Compute the pairwise distances from the Gram matrix,
       $\|\mathbf x_i-\mathbf x_j\|^2=\|\mathbf x_i\|^2+\|\mathbf x_j\|^2-2\,
       \mathbf x_i^\top\mathbf x_j$, not by broadcasting a
       $1{,}000\times1{,}000\times2{,}000$ array. Explain the ratio between
       the two numbers from the number of pairs. Already at $k=200$ the
       largest distortion is below $\varepsilon=0.3$, while (b) asked for a
       much larger $k$. Which part of the bound is loose: the constant 8 or
       the $\log n$?

1. <a id="ex_mdl-concentration-generalization-bernstein" name="ex_mdl-concentration-generalization-bernstein"></a>**Bernstein's inequality.** ● Let $X$ be centered with $|X|\leq M$ and
   $\textrm{Var}(X)=\sigma^2$.
    1. Show that $\mathbb{E}[X^k]\leq\sigma^2M^{k-2}$ for $k\geq2$, and
       hence that
       $\mathbb{E}[e^{\lambda X}]\leq1+\sigma^2(e^{\lambda M}-1-\lambda M)/M^2$
       for $\lambda>0$.
    1. Show that $e^u-1-u\leq u^2/(2(1-u/3))$ for $0\leq u<3$ by comparing
       $u^k/k!$ with $(u^2/2)(u/3)^{k-2}$, that is, by using
       $k!\geq2\cdot3^{k-2}$. Conclude with $1+y\leq e^y$ that
       $\mathbb{E}[e^{\lambda X}]\leq\exp(\lambda^2\sigma^2/(2(1-\lambda M/3)))$
       for $0<\lambda<3/M$.
    1. Apply the Chernoff method to an average of $n$ such variables with
       $\lambda=t/c$, where $c=\sigma^2+Mt/3$. Check that $\lambda<3/M$ and
       that $1-\lambda M/3=\sigma^2/c$, and conclude that the exponent is
       exactly $-nt^2/(2c)$, which proves [Eq. 36.9.6](#eq_mdl-bernstein).
    1. Show that (b) makes $X$ sub-exponential in the sense of
       [Eq. 36.9.8](#eq_mdl-subexponential) with $\nu^2=2\sigma^2$ and
       $\alpha=2M/3$.
    1. With $n=10{,}000$ and $\delta=0.05$, show that Bernstein's bound is
       weaker than Hoeffding's at the worst-case variance $\sigma^2=\tfrac14$
       of a 0/1 outcome. Below which variance does it win, and which error
       rates does that correspond to?

[Discussions](https://d2l.discourse.group/t/36834)

## Uniform Convergence and Generalization <a id="sec_mdl-generalization-bounds" name="sec_mdl-generalization-bounds"></a>

The previous section showed how to put an error bar on an average computed
from data. A classifier evaluated on 10,000 held-out images has a true error
within about 1.4 percentage points of its test error, with 95% confidence.
That guarantee rests on a condition that is easy to overlook: the classifier
must be fixed *before* the test images are drawn. In practice, we rarely work
that way. We train many configurations, inspect their validation scores, and
keep the best one. The score we report belongs to the winner of a contest,
and the winner is partly the configuration that got luckiest on the sample.

[Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization) introduced this problem together
with the remedy of Vapnik and Chervonenkis (Vapnik & Chervonenkis, 1971):
demand a guarantee that holds for every candidate function simultaneously, so
that it automatically covers whichever one the learner selects. When the list
of candidates is finite, the bound widens only with the logarithm of the
number of candidates. We briefly recall that finite-class result here and
pair it with a concrete experiment that shows just how much luck there is to
pick from: flip each of 1,000 fair coins 100 times and keep the coin with
the most heads. How many heads does it show?

The heart of this section, however, is the infinite function classes we
actually train. For them, a later idea measures the richness of a class by
how well it can fit pure coin-flip labels, its *Rademacher complexity*. This
measure explains why the capacity of a linear model depends on its weight
norm rather than its parameter count, and it also reveals where uniform
convergence reaches its limit: at models flexible enough to fit random
labels, such as the deep networks of the main text. In the final part, we
revisit the double-descent experiment of [Double Descent](09_chapter_multilayer-perceptrons.md#subsec_double_descent) in a
model simple enough that we can compute every piece of the mechanism in
closed form.

<a id="mdl-generalization-bounds-uniform-convergence-and-generalization" name="mdl-generalization-bounds-uniform-convergence-and-generalization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-generalization-bounds-uniform-convergence-and-generalization-1" name="mdl-generalization-bounds-uniform-convergence-and-generalization-1"></a>

```python
rng = np.random.default_rng()
```

### Uniform Convergence <a id="uniform-convergence" name="uniform-convergence"></a>

Evaluating a fixed model on a test set and training a learner differ only in
the order of two events: choosing the function and drawing the sample. Here
we measure how much reversing that order distorts the score, and how much
more data we need once the choice depends on the sample.

#### The Best of Many Coins <a id="subsec_mdl-best-of-many-coins" name="subsec_mdl-best-of-many-coins"></a>

Let us first state the single-function guarantee in the notation we will use
throughout this section. A sample
$S=\{(\mathbf x_1,y_1),\ldots,(\mathbf x_n,y_n)\}$ consists of $n$
independent draws from an unknown distribution, and a loss $\ell$ taking
values in $[0,1]$ scores each prediction, for instance the 0-1 loss, which is
$1$ for a mistake and $0$ otherwise.

The *empirical risk* of a function $f$ is its average loss on the sample,
$\hat R(f)=\frac1n\sum_{i=1}^n\ell(f(\mathbf x_i),y_i)$, while its *risk* is
its expected loss on a fresh draw, $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$.
(For the 0-1 loss, these are the empirical error $\epsilon_\mathcal{S}(f)$
and population error $\epsilon(f)$ of the main text.) When $f$ is fixed
before $S$ is drawn, $\hat R(f)$ is an average of $n$ independent terms in
$[0,1]$ with mean $R(f)$. Hoeffding's inequality
([Section 36.9](#sec_mdl-concentration-generalization)) therefore bounds
$P(|\hat R(f)-R(f)|\ge t)$ by $2e^{-2nt^2}$. Setting this failure
probability to $\delta=0.05$ and solving for $t$ yields the half-width
$\sqrt{\log(2/\delta)/(2n)}$, which the main text calls the Hoeffding
radius. For $n=10{,}000$ this gives $0.0136$, the 1.4 percentage points
quoted above.

A learner reverses the order of events. It searches a class $\mathcal F$ of
functions and returns the predictor $\hat f$ with the smallest empirical risk
$\hat R$ on the observed sample. Each $\hat R(f)$ fluctuates around its true
risk $R(f)$, and the learner naturally picks a function whose random
fluctuation happened to be favorable. Because $\hat R(\hat f)$ is the
minimum of many fluctuating quantities, an inequality that holds for each
fixed $f$ individually no longer covers it.

Our coin-flipping experiment shows just how large this selection effect can
be. Suppose we flip each of $k=1{,}000$ fair coins $m=100$ times. For a
single coin named in advance, Hoeffding's inequality at $\delta=0.05$ allows
a deviation of $\sqrt{\log 40/200}=0.136$ in the fraction of heads, so that
coin lands between 37 and 63 heads with probability at least 95% (the exact
probability is 99.3%). The best of the 1,000 coins carries no such
guarantee. Let us repeat the experiment 2,000 times and measure how far the
winning coin strays and how often it escapes the single-coin band.

<a id="mdl-generalization-bounds-the-best-of-many-coins" name="mdl-generalization-bounds-the-best-of-many-coins"></a>

```python
k, m, repeats = 1000, 100, 2000          # coins, flips per coin, experiments
best = rng.binomial(m, 0.5, size=(repeats, k)).max(axis=1) / m
one = np.sqrt(np.log(2 / 0.05) / (2 * m))       # Hoeffding, one fixed coin
many = np.sqrt(np.log(2 * k / 0.05) / (2 * m))  # union bound over k coins
print(f'best of {k} coins: median {np.median(best):.2f}, 90% of experiments '
      f'in [{np.percentile(best, 5):.2f}, {np.percentile(best, 95):.2f}]')
print(f'95% half-width: one coin {one:.3f}, all {k} coins {many:.3f}')
print(f'experiments in which the best coin leaves the one-coin band: '
      f'{np.mean(best > 0.5 + one):.0%}')
```

In a typical experiment, the best coin shows 66 heads, and in nine
experiments out of ten it lands between 64 and 69. It escapes the
single-coin band in 96% to 97% of runs, so a guarantee that holds for every
coin named in advance fails almost every time for the coin chosen
afterwards. None of the coins is biased. The winner is off by 16 percentage
points simply because we inspected 1,000 random fluctuations and kept the
largest.

[Figure: Expected histogram of the fraction of heads for 1,000 fair coins…](#fig_mdl-gen-best-of-many) makes the reason visible. Any individual
coin crosses the upper edge of the band with probability $0.0033$, a rare
event on its own; among 1,000 coins, however, about $3.3$ are expected to do
so. A tail that one coin almost never reaches becomes well populated once a
thousand coins are tossed.

![Expected histogram of the fraction of heads for 1,000 fair coins flipped 100 times each, shown on a logarithmic scale. Although the single-coin 95% Hoeffding band covers 99% of the coins, about 3.3 coins are expected above its upper edge, and the best coin typically lands near 0.66. The wider union-bound band for all 1,000 coins covers the best coin.](img/mdl-prob-gen-best-of-many.svg)

<a id="fig_mdl-gen-best-of-many" name="fig_mdl-gen-best-of-many"></a>

Model selection on a validation set is the exact same experiment with
different labels: each configuration is a coin, and each validation example
is a flip. Validation configurations share the same examples and have
different true errors, unlike our independent fair coins, yet the bound we
derive next requires neither independence across candidates nor equal means.

How, then, can we obtain a guarantee that still covers the chosen function?
Suppose the largest deviation across the entire class,

$$
\sup_{f\in\mathcal F}\ \bigl|\hat R(f) - R(f)\bigr|,
$$

is at most $t$. Then every function's empirical risk lies within $t$ of its
true risk, and in particular so does the function the learner picked. Bounds
on this supremum are called *uniform convergence* bounds
(Vapnik & Chervonenkis, 1971). Choosing after seeing the data becomes
safe once the guarantee holds for all candidates before the data arrive,
because whichever candidate we pick is already covered
([Figure: Uniform convergence](#fig_mdl-gen-uniform-sup)).

![Uniform convergence. The empirical risk $\hat R(f)$ (orange) stays within $t$ of the true risk $R(f)$ (blue) for every function in the class at once. The learner picks the minimizer $\hat f$ of the empirical risk, which sits in a downward dip below the true risk. The band covers that function as well, so $R(\hat f)\le\hat R(\hat f)+t$.](img/mdl-prob-gen-uniform-sup.svg)

<a id="fig_mdl-gen-uniform-sup" name="fig_mdl-gen-uniform-sup"></a>

#### Finite Classes and the Union Bound <a id="subsec_mdl-finite-class" name="subsec_mdl-finite-class"></a>

The simplest setting is a finite list of candidates fixed in advance, such
as a pre-specified grid of hyperparameter configurations. For this case the
main text already stated the result in
[Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization), and its proof takes only
two lines. Hoeffding's inequality bounds the probability that a single fixed
$f$ deviates by $t$ or more by $2e^{-2nt^2}$. Applying the union bound
([Section 36.9](#sec_mdl-concentration-generalization)) across all $|\mathcal F|$
candidates bounds the probability that *any* of them deviates by $t$ or more
by $2|\mathcal F|e^{-2nt^2}$. Setting this total failure probability equal
to $\delta$ and solving for $t$ gives our first uniform convergence theorem:
for a loss taking values in $[0,1]$ and an i.i.d. sample of size $n$, with
probability at least $1-\delta$,

$$
\bigl|\hat R(f) - R(f)\bigr|
 \le \sqrt{\frac{\log(2|\mathcal F|/\delta)}{2n}}
\qquad\textrm{simultaneously for every } f\in\mathcal F .
$$

<p align="right">(36.10.1)</p>

<a id="eq_mdl-finite-class" name="eq_mdl-finite-class"></a>

Compared with evaluating a single fixed function, choosing among
$|\mathcal F|$ candidates adds $\log|\mathcal F|$ inside the square root and
nothing more.

On our coin experiment, setting $|\mathcal F|=1{,}000$ and $n=100$ produces
a half-width of $\sqrt{\log(2{,}000/0.05)/200}=0.230$, so with probability
at least 95% every coin, the winning coin included, falls between 27 and 73
heads. The bound is admittedly conservative: the true probability that some
coin falls outside 27 to 73 heads is about 0.17%, well below the 5% budget.
Almost all of this factor-of-30 slack comes from Hoeffding's inequality on a
single coin, which leaves that range with probability $1.7\times10^{-6}$
where Hoeffding allows $5\times10^{-5}$; the union bound itself is nearly
tight for rare independent events. Conservative or not, the band is valid,
whereas the single-coin band was not.

For a validation set of 10,000 examples, the main text records the
half-widths: $0.014$ for a single function and $0.030$ for a million.
Solving [Eq. 36.10.1](#eq_mdl-finite-class) for the sample size $n$ makes the cost
of searching more transparent:

$$
n=\frac{\log(2/\delta)+\log|\mathcal F|}{2t^2}.
$$

Each additional unit of $\log|\mathcal F|$ requires $1/(2t^2)$ more
examples. At a tolerance of $t=0.01$, doubling the number of candidate
models costs $\log 2/(2\cdot 10^{-4})\approx3{,}500$ extra validation
examples.

This logarithmic dependence is a direct gift of Hoeffding's exponential
tail. If we used Chebyshev's inequality instead (noting that a $[0,1]$-valued
loss has variance at most $\tfrac14$), the same union bound would yield
$t=\sqrt{|\mathcal F|/(4n\delta)}$. For 2,000 configurations on 10,000
examples at $\delta=0.05$, Chebyshev gives $t=1$, spanning the entire range
of the loss and telling us nothing, whereas Hoeffding gives $t=0.024$.

The proof relies on one crucial hypothesis in its very first step: the
candidate class $\mathcal F$ must be fixed before the sample is drawn. A
public benchmark leaderboard violates this assumption whenever each new
submission is chosen after inspecting the test scores of earlier ones
(Dwork et al., 2015). Once the candidates adapt to the
holdout set, the error guarantee degrades from order $\sqrt{\log k/n}$ for
$k$ fixed candidates to order $\sqrt{k/n}$ for an adaptive majority vote
built from $k$ random guessers (exercise
[Leaderboard attack](#ex_mdl-concentration-generalization-leaderboard-attack)).

### Rademacher Complexity <a id="rademacher-complexity" name="rademacher-complexity"></a>

The function classes we actually train are infinite. Every weight vector
$\mathbf w\in\mathbb{R}^d$ defines a distinct linear classifier, and a union
bound over infinitely many events is vacuous. Classical learning theory gets
around this either by approximating the class with finitely many
representatives (covering numbers) or by counting how many distinct labelings
it can realize on $n$ points (the VC dimension, sketched in
[Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization)). Here we take a more direct
approach (Bartlett & Mendelson, 2002) that asks an operational question
any practitioner can test: how well can the class fit pure noise?

The two central results of this section live in this part: the uniform
convergence theorem [Eq. 36.10.3](#eq_mdl-rademacher-bound) and the complexity
bound $Br/\sqrt n$ for norm-bounded linear models,
[Eq. 36.10.5](#eq_mdl-linear-rademacher). The one subtle step is the
symmetrization argument in the proof of the first.

#### Correlation with Random Signs <a id="subsec_mdl-rademacher-definition" name="subsec_mdl-rademacher-definition"></a>

If a function class can fit labels that carry no signal at all, it can just
as easily fit the noise in real labels, and its empirical risk then tells us
very little about its true risk. To test a class's capacity for memorizing
noise, we feed it fictitious random labels. Let
$\varepsilon_1,\ldots,\varepsilon_n$ be independent fair random signs, each
taking the value $+1$ or $-1$ with probability $\tfrac12$; these are called
*Rademacher variables*. For a given sign vector $\boldsymbol\varepsilon$, the
average $\frac1n\sum_i\varepsilon_if(\mathbf x_i)$ measures how well $f$
correlates with those signs on the sample, and the supremum over $f\in\mathcal F$
measures the best correlation the class can achieve.

**Definition.** The *empirical Rademacher complexity* of a class
$\mathcal F$ of real-valued functions on the sample points
$S=(\mathbf x_1,\ldots,\mathbf x_n)$ is the expected best correlation the
class achieves with random signs,

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \mathbb{E}_{\boldsymbol\varepsilon}\!\left[\,
   \sup_{f\in\mathcal F}\ \frac1n \sum_{i=1}^n \varepsilon_i\, f(\mathbf x_i)
 \right],
$$

<p align="right">(36.10.2)</p>

<a id="eq_mdl-rademacher" name="eq_mdl-rademacher"></a>

and its *Rademacher complexity*
$\mathfrak R_n(\mathcal F)=\mathbb{E}_S[\widehat{\mathfrak R}_S(\mathcal F)]$
is the average of this quantity over random samples of size $n$.

A class that can match any sign pattern scores high, whereas a class with
little freedom scores near zero. The exact ceiling depends on the range of
the functions. If every $f\in\mathcal F$ takes values in $[-1,1]$, then
every correlation is at most $1$, and the class of *all* functions into
$[-1,1]$ achieves $1$ on distinct points by setting
$f(\mathbf x_i)=\varepsilon_i$ for every sign pattern. For a class taking
values in $[0,1]$, the maximum possible complexity is $\tfrac12$: the best
choice sets $f(\mathbf x_i)=1$ wherever $\varepsilon_i=+1$ and $0$
elsewhere, scoring the fraction of plus signs, which averages to $\tfrac12$.
An unbounded class, such as the linear functions we study shortly, has no
such ceiling: if it can interpolate every sign pattern on the sample, its
complexity is at least $1$, and can be larger still.

To get a feel for the numbers, consider the simplest nontrivial class: the
two constant functions $\{+1,-1\}$. Its best correlation with a sign vector
is $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, where
$\bar\varepsilon$ is the sample average of the signs. For $n=2$, the four
equally likely patterns $(+,+),(+,-),(-,+),(-,-)$ give
$|\bar\varepsilon|=1,0,0,1$, so $\widehat{\mathfrak R}_S=\tfrac12$. For
$n=4$, the sum of the signs is $\pm4$ with probability $\tfrac2{16}$, $\pm2$
with probability $\tfrac8{16}$, and $0$ otherwise, giving
$\widehat{\mathfrak R}_S=\tfrac38$. For large $n$, $\bar\varepsilon$ is
approximately normal with mean $0$ and variance $1/n$, so
$\widehat{\mathfrak R}_S\approx\sqrt{2/(\pi n)}$; at $n=100$, the exact
value is $0.0796$ compared with $0.0798$ from the normal approximation. Even
a class with just two functions correlates with noise at rate $1/\sqrt n$,
simply because the average of $n$ random signs fluctuates at that scale. By
contrast, a singleton class $\{f\}$ has complexity $0$: with nothing to
choose from, $\mathbb{E}[\frac1n\sum_i\varepsilon_if(\mathbf x_i)]=0$.

For a linear class, the best correlation has a clean geometric
interpretation, previewed in [Figure: Rademacher complexity of a linear class for eight unit vectors in the…](#fig_mdl-gen-rademacher): it is the
length of a signed sum of the input vectors, divided by $n$. We prove this
shortly in [The Linear Class](#subsec_mdl-linear-class).

![Rademacher complexity of a linear class for eight unit vectors in the plane and the class of unit-norm linear functions. (a) For a single sign pattern, filled dots denote $+1$ and hollow dots $-1$. The best correlation is achieved by the unit weight vector $\mathbf w^*$ aligned with the signed sum $\mathbf s=\sum_i\varepsilon_i\mathbf x_i$, and equals $\|\mathbf s\|/n=0.27$. (b) The exact distribution of the best correlation across all 256 sign patterns. Its mean, the empirical Rademacher complexity, is 0.316, compared with the bound $Br/\sqrt n=0.354$ proved in the text.](img/mdl-prob-gen-rademacher.svg)

<a id="fig_mdl-gen-rademacher" name="fig_mdl-gen-rademacher"></a>

A finite class taking values in $[-1,1]$ satisfies *Massart's lemma*,
$\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (exercise
[Massart's lemma and $\ell_1$ balls](#ex_mdl-concentration-generalization-massart-l1)), so its complexity
grows only logarithmically with the number of functions. More generally,
Rademacher complexity captures how freely a class can vary on the actual
sample points, regardless of how many parameters or members it has.

#### The Uniform Convergence Theorem <a id="subsec_mdl-rademacher-theorem" name="subsec_mdl-rademacher-theorem"></a>

We are now ready to show that Rademacher complexity controls the largest
gap between empirical risk and true risk across the entire class. One small
bookkeeping distinction comes first, because predictions and losses belong
to different function classes. The *predictor class* $\mathcal F$ contains
the models we fit, whereas the quantities whose averages we compare are the
losses. We therefore define the *loss class*

$$
\mathcal G=\bigl\{(\mathbf x,y)\mapsto\ell(f(\mathbf x),y):f\in\mathcal F\bigr\},
$$

whose functions take values in $[0,1]$. Writing $z=(\mathbf x,y)$ for a
labeled example, let $R(g)=\mathbb{E}[g(z)]$ and
$\hat R_S(g)=\frac1n\sum_ig(z_i)$ for $g\in\mathcal G$. The risk of a
predictor is simply the risk of its corresponding loss function.

**Proposition (uniform convergence via Rademacher complexity)**
(Bartlett & Mendelson, 2002). *Let $S=(z_1,\ldots,z_n)$ be an i.i.d.
sample and let $\mathcal G$ be a class of functions taking values in
$[0,1]$. Then with probability at least $1-\delta$,*

$$
R(g) \le \hat R_S(g) + 2\,\mathfrak R_n(\mathcal G)
 + \sqrt{\frac{\log(1/\delta)}{2n}}
\qquad\textrm{simultaneously for every } g\in\mathcal G .
$$

<p align="right">(36.10.3)</p>

<a id="eq_mdl-rademacher-bound" name="eq_mdl-rademacher-bound"></a>

Notice that this bound has the exact same three-part anatomy as the
finite-class bound: the empirical risk on the training sample, a complexity
term measuring the richness of the class, and a confidence term that would
appear even for a single fixed function. Here, the richness term is twice
the class's ability to fit random signs.

**Proof.** We first bound the expected worst-case gap,
$\mathbb{E}_S\bigl[\sup_g(R(g)-\hat R_S(g))\bigr]\le2\mathfrak R_n(\mathcal G)$,
in three steps; the high-probability statement follows from concentration.

I. *Ghost sample.* Introduce an independent copy
$S'=(z'_1,\ldots,z'_n)$ of the sample $S$, which serves purely as an
analytical device inside the proof. Because
$R(g)=\mathbb{E}_{S'}[\hat R_{S'}(g)]$, and because the supremum of an
expectation is always at most the expectation of the supremum, we obtain

$$
\mathbb{E}_S\Bigl[\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)\Bigr]
 \le \mathbb{E}_{S,S'}\Bigl[\sup_{g\in\mathcal G}\ \frac1n\sum_{i=1}^n
 \bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$

<p align="right">(36.10.4)</p>

<a id="eq_mdl-symmetrization" name="eq_mdl-symmetrization"></a>

The unknown population risk has been replaced by the empirical risk on a
fresh sample.

II. *Sign swap.* Swapping $z_i$ with $z'_i$ leaves the joint distribution of
$(S,S')$ completely unchanged, since both points are independent draws from
the same distribution. Yet that swap negates the $i$-th difference
$g(z'_i)-g(z_i)$ for every $g\in\mathcal G$ simultaneously. Consequently,
for any fixed choice of signs $\varepsilon_1,\ldots,\varepsilon_n\in\{-1,+1\}$,
multiplying the $i$-th difference by $\varepsilon_i$ does not change the
right-hand side of [Eq. 36.10.4](#eq_mdl-symmetrization). Averaging over random
signs leaves it unchanged as well:

$$
\mathbb{E}_{S,S'}\Bigl[\sup_{g}\ \frac1n\sum_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr]
 = \mathbb{E}_{S,S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\bigl(g(z'_i)-g(z_i)\bigr)\Bigr].
$$

III. *Split.* Since the supremum of a sum is at most the sum of the suprema,
the right-hand side is bounded above by

$$
\mathbb{E}_{S',\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 \varepsilon_i\,g(z'_i)\Bigr]
 + \mathbb{E}_{S,\boldsymbol\varepsilon}\Bigl[\sup_{g}\ \frac1n\sum_i
 (-\varepsilon_i)\,g(z_i)\Bigr]
 = 2\,\mathfrak R_n(\mathcal G),
$$

because $-\boldsymbol\varepsilon$ has the same distribution as
$\boldsymbol\varepsilon$, making both expectations equal to
$\mathfrak R_n(\mathcal G)$. This split is where the factor of $2$ comes
from.

To pass from the expectation to a high-probability bound, define
$\Phi(S)=\sup_g(R(g)-\hat R_S(g))$. Replacing a single sample point $z_i$
changes each empirical risk $\hat R_S(g)$ by at most $1/n$ (since $g$ takes
values in $[0,1]$), and therefore changes the supremum $\Phi(S)$ by at most
$1/n$. *McDiarmid's inequality* (McDiarmid, 1989), which generalizes
Hoeffding's inequality from sums to any function that no single input can
shift by much, then gives $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$
(exercise [McDiarmid's inequality](#ex_mdl-concentration-generalization-mcdiarmid-s-inequality)).
Setting the right-hand side to $\delta$ and combining with
$\mathbb{E}\Phi\le2\mathfrak R_n(\mathcal G)$ yields
[Eq. 36.10.3](#eq_mdl-rademacher-bound). $\blacksquare$

The intuition behind this *symmetrization* argument is remarkably clean. The
ghost sample stands in for the population. Because real and ghost points are
exchangeable, swapping any pair changes nothing in distribution, and once
those swaps are randomized, only coin flips remain: the worst-case gap
between training and population risk is governed by how well the class can
chase random signs.

One practical detail remains. The theorem states the bound in terms of the
expected complexity $\mathfrak R_n(\mathcal G)$, whereas on a real dataset
we can only evaluate the empirical complexity $\widehat{\mathfrak R}_S(\mathcal G)$
on the sample at hand. Because changing one sample point also moves
$\widehat{\mathfrak R}_S(\mathcal G)$ by at most $1/n$, a second application
of McDiarmid's inequality lets us substitute
$\widehat{\mathfrak R}_S(\mathcal G)$ for $\mathfrak R_n(\mathcal G)$ in
[Eq. 36.10.3](#eq_mdl-rademacher-bound) at the cost of widening the confidence term
to $3\sqrt{\log(2/\delta)/(2n)}$. Our numerical checks below use this
empirical form.

It is always worth checking a theorem at its extremes. For a singleton
class, $\mathfrak R_n=0$ and [Eq. 36.10.3](#eq_mdl-rademacher-bound) reduces
directly to one-sided Hoeffding. For a finite class, Massart's lemma
recovers the shape of [Eq. 36.10.1](#eq_mdl-finite-class), though with looser
constants: for 2,000 configurations on 10,000 examples, the complexity term
alone is $2\sqrt{2\log 2000/n}=0.078$, compared with the union bound's
entire half-width of $0.024$. Rademacher complexity pays a constant-factor
penalty on finite classes, in exchange for handling infinite classes
effortlessly. For binary classifiers, counting the labelings realizable on
$n$ points bounds $\mathfrak R_n$ by a constant times
$\sqrt{d_{\mathrm{VC}}\log n/n}$ (Boucheron, 2005), where
$d_{\mathrm{VC}}$ is the VC dimension from the main text, the largest number
of points on which the class can realize every possible labeling.

At the opposite extreme, any loss class taking values in $[0,1]$ satisfies
$\mathfrak R_n(\mathcal G)\le\tfrac12$. When equality holds, the complexity
term $2\mathfrak R_n(\mathcal G)$ equals $1$, and the bound becomes vacuous,
allowing any risk up to 100%. For binary classifiers taking values in
$\{-1,+1\}$ under the 0-1 loss $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, the
loss complexity and predictor complexity stand in an exact factor-of-two
ratio. Expanding the correlation gives
$\sum_i\varepsilon_ig(z_i)=\tfrac12\sum_i\varepsilon_i+\tfrac12\sum_i(-\varepsilon_iy_i)f(\mathbf x_i)$.
The first sum has mean zero and does not depend on $f$, while for fixed
labels $y_i\in\{-1,+1\}$, the products $-\varepsilon_iy_i$ are again
independent fair random signs. Taking the supremum and expectation yields

$$
\widehat{\mathfrak R}_S(\mathcal G)=\tfrac12\,\widehat{\mathfrak R}_S(\mathcal F).
$$

Therefore, if a binary predictor class can fit every sign pattern on the
sample, we have $\widehat{\mathfrak R}_S(\mathcal F)=1$, twice the loss
complexity is $1$, and the uniform convergence theorem promises nothing
better than an error rate below 100%.

#### The Linear Class <a id="subsec_mdl-linear-class" name="subsec_mdl-linear-class"></a>

A generalization theorem is only as useful as our ability to evaluate its
complexity term on classes we actually care about. For linear predictors
with a bounded weight norm, the calculation takes just four lines, and its
answer is surprisingly independent of the input dimension.

**Proposition (Rademacher complexity of a norm-bounded linear class).** *Let
$\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\|\mathbf w\|_2\le B\}$ and suppose every sample input satisfies
$\|\mathbf x_i\|_2\le r$. Then*

$$
\widehat{\mathfrak R}_S(\mathcal F)
 = \frac Bn\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_{i=1}^n\varepsilon_i\mathbf x_i\Bigr\|
 \le \frac{B\,r}{\sqrt n}.
$$

<p align="right">(36.10.5)</p>

<a id="eq_mdl-linear-rademacher" name="eq_mdl-linear-rademacher"></a>

**Proof.** The inner supremum has a closed form. By linearity of the inner
product and the Cauchy--Schwarz inequality, the maximum is attained by the
weight vector $\mathbf w$ of length $B$ pointing in the direction of the
signed sum:

$$
\sup_{\|\mathbf w\|\le B}\ \frac1n\sum_{i=1}^n
 \varepsilon_i \langle\mathbf w,\mathbf x_i\rangle
 = \sup_{\|\mathbf w\|\le B}\ \frac1n
   \Bigl\langle\mathbf w,\ \sum_i \varepsilon_i\mathbf x_i\Bigr\rangle
 = \frac Bn\,\Bigl\|\sum_{i=1}^n \varepsilon_i\mathbf x_i\Bigr\| .
$$

Taking the expectation over $\boldsymbol\varepsilon$ yields the equality in
the proposition. To obtain the upper bound, invoke the concavity of the
square root ($\mathbb{E}\|\cdot\|\le\sqrt{\mathbb{E}\|\cdot\|^2}$) and
expand the squared norm:

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl\|\sum_i\varepsilon_i\mathbf x_i\Bigr\|
 \le \sqrt{\sum_{i,j} \mathbb{E}[\varepsilon_i\varepsilon_j]\,
   \langle\mathbf x_i,\mathbf x_j\rangle}
 = \sqrt{\sum_i \|\mathbf x_i\|^2}
 \le r\sqrt n .
$$

All cross terms vanish because independent fair signs satisfy
$\mathbb{E}[\varepsilon_i\varepsilon_j]=0$ for $i\ne j$. Multiplying by
$B/n$ gives $Br/\sqrt n$. $\blacksquare$

Panel (a) of [Figure: Rademacher complexity of a linear class for eight unit vectors in the…](#fig_mdl-gen-rademacher) illustrates the first step of
this proof: for any sign pattern, the optimal weight vector simply aligns
with the signed sum of the inputs.

Remarkably, only one step in this proof introduces any slack. Because the
identity $\mathbb{E}\|\sum_i\varepsilon_i\mathbf x_i\|^2=\sum_i\|\mathbf x_i\|^2$
is exact, the entire gap comes from replacing the mean length of the signed
sum by its root-mean-square length. That inequality is tight whenever the
length varies little across sign patterns. For the eight points in the
figure, the slack is 11% ($0.316$ versus $0.354$). In two dimensions, a
signed sum of many well-spread unit vectors behaves like a two-dimensional
Gaussian vector, whose mean length is $\sqrt\pi/2\approx0.89$ times its
root-mean-square length, so the slack stays near 11% regardless of $n$. In
twenty dimensions, however, the length of the signed sum concentrates
tightly around its root-mean-square by the thin-shell phenomenon of
[The Thin Shell](#subsec_mdl-thin-shell), and the slack drops to about 1%.

Notice what is missing from [Eq. 36.10.5](#eq_mdl-linear-rademacher): the input
dimension $d$ does not appear at all. It enters only indirectly through $B$
and $r$. In this bound, the capacity of a linear model is governed by the
product of its weight norm and its input radius, whether it operates on ten
features or on a million. This gives a clean theoretical motivation for
weight decay ([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)): keeping $\|\mathbf w\|$ small
shrinks the function class that contains the trained model. Nor is this
dimension-free behavior restricted to linear models: a two-layer ReLU
network whose output weights have $\ell_1$ norm at most $B_1$ and whose
hidden weight vectors have $\ell_2$ norm at most $B_2$ has Rademacher
complexity at most $2B_1B_2r/\sqrt n$, regardless of its width (exercise
[Norms, not widths: a two-layer network](#ex_mdl-generalization-bounds-two-layer-norm-bound)).

A careful reader may raise a natural objection: the proposition requires
fixing the radius $B$ *before* seeing the data, whereas the norm of a
trained weight vector is known only *after* training. That objection is
valid, and a union bound over a ladder of radii resolves it. Apply the
theorem to each radius $B_j=2^j$ with failure probability
$\delta_j=\delta/(j(j+1))$ (which sum to $\delta$), and evaluate the bound
at the smallest $B_j$ containing the fitted weight vector. For
$\|\mathbf w\|>1$, this costs at most a factor of $2$ in the complexity
term and adds a mild $\sqrt{\log\log\|\mathbf w\|/n}$ penalty (exercise
[Margin bound](#ex_mdl-concentration-generalization-margin-bound)).

One link remains before we can turn [Eq. 36.10.5](#eq_mdl-linear-rademacher) into a
generalization bound for linear classifiers. The uniform convergence theorem
requires the complexity of the *loss* class $\mathcal G$, whereas our
proposition bounded the *predictor* class $\mathcal F$. A Lipschitz loss
bridges the two.

**Lemma (contraction)** (Boucheron et al., 2013). *Let
$\phi_1,\ldots,\phi_n:\mathbb{R}\to\mathbb{R}$ each be $L$-Lipschitz. Then
for any function class $\mathcal F$ and points $\mathbf x_1,\ldots,\mathbf x_n$,*

$$
\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}\sum_{i=1}^n
 \varepsilon_i\,\phi_i\bigl(f(\mathbf x_i)\bigr)\Bigr]
 \le L\,\mathbb{E}_{\boldsymbol\varepsilon}\Bigl[\sup_{f\in\mathcal F}
 \sum_{i=1}^n\varepsilon_i\,f(\mathbf x_i)\Bigr].
$$

<p align="right">(36.10.6)</p>

<a id="eq_mdl-contraction" name="eq_mdl-contraction"></a>

In plain terms, composing a function class with transformations that stretch
distances by at most $L$ can multiply its Rademacher complexity by at most
$L$. Allowing each $\phi_i$ to be different is precisely what a supervised
loss requires: at example $i$, $\phi_i$ is the map $u\mapsto\ell(u,y_i)$
with the label $y_i$ held fixed. No centering condition is needed, because
adding a constant $c$ to $\phi_i$ shifts the sum by $c\,\varepsilon_i$,
which has expectation zero. We state the contraction lemma without proof.

The uniform convergence theorem also requires losses bounded in $[0,1]$.
Common training losses such as hinge and logistic loss are unbounded: on our
norm-bounded linear class they can reach roughly $1+Br$, so applying the
theorem directly would require dividing by that maximum and bounding a
rescaled loss. A cleaner choice for analysis is a loss that is bounded from
the outset: the *ramp loss* applied to the classification margin
$u=yf(\mathbf x)$,

$$
\phi_\gamma(u)=\min\bigl\{1,\max\{0,\,1-u/\gamma\}\bigr\}.
$$

The ramp loss equals $1$ on a mistake ($u\le0$), drops to $0$ once a
prediction is correct by at least the margin $\gamma$ ($u\ge\gamma$), and
interpolates linearly in between. It upper-bounds the 0-1 loss everywhere
and is $(1/\gamma)$-Lipschitz, as [Figure: The ramp loss $\phi_\gamma$ (blue) as a function of the margin…](#fig_mdl-gen-ramp-margin) shows.

![The ramp loss $\phi_\gamma$ (blue) as a function of the margin $u=yf(\mathbf{x})$, together with the 0-1 loss $\mathbf{1}\{u\le0\}$ (dashed). The two agree except for $0<u<\gamma$ (shaded), where a prediction is correct by less than the margin and the ramp descends with slope $-1/\gamma$.](img/mdl-prob-gen-ramp-margin.svg)

<a id="fig_mdl-gen-ramp-margin" name="fig_mdl-gen-ramp-margin"></a>

Write $\hat R_\gamma(\mathbf w)=\frac1n\sum_i\phi_\gamma(y_i\langle\mathbf w,\mathbf x_i\rangle)$
for the empirical ramp loss on the sample. When every input satisfies
$\|\mathbf x\|\le r$, combining the contraction lemma with our linear-class
proposition bounds the loss-class complexity by $Br/(\gamma\sqrt n)$.
Plugging this into [Eq. 36.10.3](#eq_mdl-rademacher-bound) yields a *margin bound*:
with probability at least $1-\delta$, simultaneously for every $\mathbf w$
with $\|\mathbf w\|\le B$,

$$
P\bigl(y\langle\mathbf w,\mathbf x\rangle\le0\bigr)
 \le \hat R_\gamma(\mathbf w) + \frac{2Br}{\gamma\sqrt n}
 + \sqrt{\frac{\log(1/\delta)}{2n}} .
$$

<p align="right">(36.10.7)</p>

<a id="eq_mdl-margin-bound" name="eq_mdl-margin-bound"></a>

The left-hand side is the true classification error rate, while the
right-hand side is the training ramp loss plus two computable terms. To see
the scale of these numbers, take an illustrative setting with
$Br/\gamma=10$, $n=50{,}000$, and $\delta=0.05$ (choosing the ratio rather
than measuring it on a specific dataset). The complexity term is $0.089$ and
the confidence term is $0.005$, totaling $0.095$. Thus, with $B=10\gamma/r$
fixed in advance, any linear classifier in the class that separates its
training set with margin $\gamma$ is guaranteed, with 95% confidence, to
have a true error rate below $9.5\%$. By contrast, forcing a linear model to
fit random labels with margin $\gamma$ drives $Br/\gamma$ upward: past
$Br/\gamma\approx10.6$ the two penalty terms exceed $0.1$, and near
$Br/\gamma\approx110$ the complexity term alone reaches $1$, rendering the
bound vacuous.

#### Rademacher Complexity in Numbers <a id="subsec_mdl-coin-flips-code" name="subsec_mdl-coin-flips-code"></a>

Because [Eq. 36.10.5](#eq_mdl-linear-rademacher) expresses the empirical Rademacher
complexity of a linear class as an expected Euclidean norm, we can estimate
it directly by averaging over random sign vectors. Below we do this for 50
unit-norm points in $d=2$, $20$, and $1{,}000$ dimensions. Our slack
analysis predicts an estimate roughly 11% below the bound
$Br/\sqrt n=1/\sqrt{50}$ in two dimensions, and within about 1% of the bound
once we reach twenty dimensions.

<a id="mdl-concentration-generalization-coin-flips-in-code" name="mdl-concentration-generalization-coin-flips-in-code"></a>

```python
n, B, num_signs = 50, 1.0, 2000
signs = rng.choice([-1.0, 1.0], size=(num_signs, n))  # rows: sign vectors
for d in (2, 20, 1000):
    X = rng.standard_normal((n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)       # ||x_i|| = r = 1
    sup_corr = B * np.linalg.norm(signs @ X, axis=1) / n  # closed-form sup
    print(f'd = {d:4d}: Monte-Carlo R_S = {sup_corr.mean():.3f}, '
          f'bound B r / sqrt(n) = {B / np.sqrt(n):.3f}')
```

The Monte Carlo estimate lands around $0.125$ in the plane and between
$0.139$ and $0.141$ in 20 and 1,000 dimensions, right against the bound of
$0.141$, just as predicted. Increasing the dimension fifty-fold from 20 to
1,000 leaves the complexity unchanged.

At the opposite end of the spectrum lies a class rich enough to
*interpolate*, meaning it can reproduce any assignment of labels on the
training sample exactly. Consider least squares on $p=2n$ standard Gaussian
features, where the feature matrix $\boldsymbol\Phi\in\mathbb{R}^{n\times p}$
holds the feature vectors of the $n$ points as rows. Using the pseudoinverse
from [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra.md#subsec_mdl-pseudoinverse), the solution
$\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ returns the minimum-norm
interpolant for every sign vector $\boldsymbol\varepsilon$, achieving a
correlation of $1$ on every pattern by construction. Our proposition tells
us how large a weight ball is needed to hold all of these fits: any class
that interpolates every sign pattern must have $\widehat{\mathfrak R}_S\ge1$,
while [Eq. 36.10.5](#eq_mdl-linear-rademacher) bounds it by $Br/\sqrt n$, so any
ball containing all the interpolants must satisfy $Br/\sqrt n\ge1$. How
close to this lower limit do actual fits come? Next, we fit 2,000 random
sign vectors, compare their weight norms with the theoretical prediction
$\sqrt{n/(p-n-1)}$ (derived in exercise
[Fitting random signs](#ex_mdl-concentration-generalization-fitting-random-signs)), and
evaluate $Br/\sqrt n$ for the smallest ball enclosing them.

<a id="mdl-generalization-bounds-rademacher-complexity-in-numbers-1" name="mdl-generalization-bounds-rademacher-complexity-in-numbers-1"></a>

```python
p = 2 * n                                     # more features than points
Phi = rng.standard_normal((n, p))
W = np.linalg.pinv(Phi) @ signs.T             # min-norm fit of each sign vector
w_norm = np.linalg.norm(W, axis=0)
r = np.linalg.norm(Phi, axis=1).max()         # input radius: largest row norm
row_norm = np.linalg.norm(Phi, axis=1).mean()
print(f'mean ||w|| = {w_norm.mean():.2f} (predicted '
      f'{np.sqrt(n / (p - n - 1)):.2f}), largest {w_norm.max():.2f}')
print(f'typical fit: mean ||w|| * mean row norm / sqrt(n) = '
      f'{w_norm.mean() * row_norm / np.sqrt(n):.2f}')
print(f'r = {r:.1f}, B r / sqrt(n) with B = largest ||w||: '
      f'{w_norm.max() * r / np.sqrt(n):.1f}')
```

Each fit has a weight norm near $1$, and the rows of $\boldsymbol\Phi$ have
average length near $\sqrt p=10$, placing a typical fit at
$\|\mathbf w\|r/\sqrt n\approx1.4$. Across 2,000 sign patterns, the largest
weight norm falls between $1.3$ and $1.8$ and the longest row between $11$
and $12.5$, so the ball enclosing all 2,000 fits has $Br/\sqrt n$ between
$2$ and $3$. Interpolating pure noise therefore requires a norm only 1.5 to
3 times the theoretical floor: the linear-class bound $Br/\sqrt n$ remains
nearly tight even in the regime where it ceases to be informative.

The same arithmetic applies directly to neural networks. Consider the class
of all classifiers a given architecture can represent. Whenever training on
random signs $\boldsymbol\varepsilon$ finds a function matching them at
nearly every point, the supremum in [Eq. 36.10.2](#eq_mdl-rademacher) is close to
$1$ for that $\boldsymbol\varepsilon$; if this happens for typical sign
vectors, the Rademacher complexity itself is close to $1$. In
[Random Labels](09_chapter_multilayer-perceptrons.md#subsec_random_labels), an MLP fit random labels on its training
images with zero error, mirroring the image-classification experiments of
Zhang (2021). (Those experiments tested a few labelings
with ten classes, so they are empirical evidence rather than a formal
proof.) Twice the loss-class complexity is then close to $1$, and
[Eq. 36.10.3](#eq_mdl-rademacher-bound) allows any test error whatsoever. Yet the
very same network generalizes well when trained on real labels. Whatever
governs its test error is therefore invisible to any worst-case bound over
the entire function class: it depends on the data, the optimizer, and the
specific solution training reaches. To see how that works, we turn to a
model where the learned solution can be analyzed in closed form.

### Interpolation and Double Descent <a id="interpolation-and-double-descent" name="interpolation-and-double-descent"></a>

In [Double Descent](09_chapter_multilayer-perceptrons.md#subsec_double_descent), we swept the width $h$ of a network
whose hidden layer remained frozen at its random initialization. The test
error spiked at $h=n$, the exact threshold where interpolation first became
possible and the smallest singular value of the hidden representation
collapsed, and then descended again as $h$ grew further. Here we recreate
that construction on synthetic data where every piece of the mechanism can
be computed explicitly, adding two ingredients to the main text's account:
a closed-form formula for the fitted weights in terms of singular values,
and a decomposition of the test error into the part caused by the true
target and the part caused by label noise. The features are
$\boldsymbol\phi(\mathbf x)=\mathrm{ReLU}(\mathbf V\mathbf x)$ with a
frozen random matrix $\mathbf V$, known as a *random-features* model
(Rahimi & Recht, 2007), and we fit only the linear output head
$\mathbf w$. Readers on a first pass may skip this part without losing the
thread of the chapter.

#### The Minimum-Norm Interpolant <a id="subsec_mdl-min-norm-interpolant" name="subsec_mdl-min-norm-interpolant"></a>

To understand why the interpolation threshold $p=n$ behaves so dramatically,
let us write the solution in closed form. With $p$ features and $n$ training
points, stack the training feature vectors as the rows of
$\boldsymbol\Phi\in\mathbb{R}^{n\times p}$, and fit
$\mathbf w=\boldsymbol\Phi^+\mathbf y$. Below $p=n$, this is ordinary least
squares; above $p=n$, it is the interpolant of smallest Euclidean norm.

The minimum-norm interpolant is not an arbitrary choice among the many
interpolants: it is the one that training finds. The gradient of the squared
loss, $\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$, is a
combination of the training feature vectors, so gradient descent started at
$\mathbf w=\mathbf 0$ never leaves the row space of $\boldsymbol\Phi$. The
only interpolant in that row space is $\boldsymbol\Phi^+\mathbf y$, and
gradient descent converges to it without any penalty on the norm. This
preference of an optimizer for one solution among many that fit the data
equally well is called its *implicit bias*.

The singular value decomposition illuminates all three regimes: below, at,
and above the threshold. Suppose $\boldsymbol\Phi$ has full rank
$q=\min(n,p)$ and singular value decomposition
$\boldsymbol\Phi=\sum_{i=1}^q\sigma_i\mathbf u_i\mathbf v_i^\top$, with
$\sigma_1\ge\cdots\ge\sigma_q>0$. Then the pseudoinverse solution is

$$
\mathbf w=\boldsymbol\Phi^+\mathbf y=\sum_{i=1}^{q}
 \frac{\langle\mathbf u_i,\mathbf y\rangle}{\sigma_i}\,\mathbf v_i .
$$

<p align="right">(36.10.8)</p>

<a id="eq_mdl-svd-interpolant" name="eq_mdl-svd-interpolant"></a>

Each component of $\mathbf y$ along a left singular vector $\mathbf u_i$ is
divided by its singular value $\sigma_i$, so the smallest singular value
$\sigma_{\min}=\sigma_q$ acts as the strongest amplifier. Whatever component
of $\mathbf y$ falls along $\mathbf u_q$ enters $\mathbf w$ magnified by
$1/\sigma_{\min}$, and this amplification hits both label noise and the
part of the true target that the features approximate poorly.

When $p<n$, the fitted predictions $\boldsymbol\Phi\mathbf w$ simply project
$\mathbf y$ onto the $p$-dimensional span of the $\mathbf u_i$, leaving the
remainder as training residual. At $p=n$, however, those $n$ directions
span all of $\mathbb{R}^n$: the fit becomes exact, and no residual is left
to absorb the poorly represented component. A square random ReLU-feature
matrix is almost surely invertible, yet rarely *well* conditioned: its
smallest singular value is typically tiny, and by the condition-number
analysis of [The Condition Number](30_chapter_mdl-linear-algebra.md#subsec_mdl-condition-number), the solution shoots far
out along $\mathbf v_q$. Adding features beyond $p=n$ gives the matrix
extra room to span $\mathbb{R}^n$, and $\sigma_{\min}$ climbs back up.

Past the threshold, the solution norm can only decrease as we add features,
provided the feature sets are nested (the $(p+1)$-feature model keeps all
$p$ previous features and appends one more). This follows from the padding
argument of [Double Descent](09_chapter_multilayer-perceptrons.md#subsec_double_descent): assigning weight zero to the
new feature turns the minimum-norm $p$-feature interpolant into a valid
$(p+1)$-feature interpolant of identical norm, so the new minimum norm can
be no larger. Notice that this monotonicity relies on exact interpolation.
Below $p=n$, the least-squares fit does not interpolate, and its norm
actually *grows* with $p$: in the sweep below, it climbs from roughly $0.5$
at $p=2$ to nearly $2$ at $p=15$.

Our linear-class bound suggests a natural quantity to monitor along the
sweep: the *capacity product*
$\|\mathbf w\|\cdot\max_i\|\boldsymbol\phi(\mathbf x_i)\|/\sqrt n$, which
corresponds to $Br/\sqrt n$ for the smallest ball containing the fitted
weights. We borrow it purely as a diagnostic, not as a formal bound, because
this sweep uses squared loss on unbounded regression targets rather than a
bounded classification loss. Past the threshold, the feature radius grows
like $\sqrt p$ while $\|\mathbf w\|$ shrinks, so the product's net behavior
is not obvious in advance.

#### A Double-Descent Sweep <a id="subsec_mdl-double-descent-example" name="subsec_mdl-double-descent-example"></a>

Let us watch these quantities move together on a concrete problem. We draw
$n=40$ training points from a linear teacher
$y=\langle\boldsymbol\beta,\mathbf x\rangle$ in $d=15$ dimensions, with
$\|\boldsymbol\beta\|=1$ and Gaussian label noise of standard deviation
$0.1$. We construct nested ReLU random features and fit the linear head via
`pinv`, giving least squares below $p=40$ and the minimum-norm interpolant
above it. We sweep $p$ from $2$ to $400$, including $p=39$, $40$, and $41$
so the threshold peak is sharply resolved. At each $p$, we log the test
MSE, training MSE, $\|\mathbf w\|$, $\sigma_{\min}$, and the capacity
product, along with the two components of test error analyzed in
[Benign Overfitting](#subsec_mdl-benign-overfitting): the *clean part* (the test error
of fitting noise-free labels) and the *noise part* (the additional test
error injected by label noise). Taking medians across 20 independent trials
keeps the curves readable.

<a id="mdl-concentration-generalization-double-descent-in-twenty-five-lines" name="mdl-concentration-generalization-double-descent-in-twenty-five-lines"></a>

```python
n, n_test, d_in, p_max, trials, noise = 40, 500, 15, 400, 20, 0.1
p_grid = np.array([2, 5, 10, 15, 20, 25, 30, 35, 38, 39, 40, 41, 42, 45, 50,
                   60, 80, 120, 200, 400])
keys = ('test', 'train', 'norm', 's_min', 'capacity', 'clean', 'noise',
        'ratio_q', 'ratio')
stats = np.zeros((len(keys), trials, len(p_grid)))
ols = np.zeros(trials)                               # least squares on x itself
for tr in range(trials):
    beta = rng.standard_normal(d_in)
    beta /= np.linalg.norm(beta)                     # teacher: y = <beta, x>
    X, X_te = (rng.standard_normal((size, d_in)) for size in (n, n_test))
    y_clean, y_te = X @ beta, X_te @ beta
    y = y_clean + noise * rng.standard_normal(n)     # noisy training labels
    ols[tr] = np.mean((X_te @ np.linalg.lstsq(X, y, rcond=None)[0] - y_te) ** 2)
    V = rng.standard_normal((p_max, d_in)) / np.sqrt(d_in)
    Phi, Phi_te = np.maximum(X @ V.T, 0), np.maximum(X_te @ V.T, 0)
    for j, p in enumerate(p_grid):                   # nested feature prefixes
        F, F_te = Phi[:, :p], Phi_te[:, :p]
        P = np.linalg.pinv(F)                        # least squares / min norm
        w = P @ y
        r = np.linalg.norm(F, axis=1).max()          # feature radius
        _, S, Vt = np.linalg.svd(F, full_matrices=False)
        ratio = ((np.linalg.norm(F_te @ Vt.T, axis=0) ** 2 / n_test)
                 / (S ** 2 / n))                     # test/train feature power
        stats[:, tr, j] = (
            np.mean((F_te @ w - y_te) ** 2),                 # test MSE
            np.mean((F @ w - y) ** 2),                       # training MSE
            np.linalg.norm(w),                               # ||w||
            S.min(),                                         # sigma_min
            np.linalg.norm(w) * r / np.sqrt(n),              # capacity
            np.mean((F_te @ (P @ y_clean) - y_te) ** 2),     # clean part
            noise ** 2 * np.linalg.norm(F_te @ P) ** 2 / n_test,  # noise part
            ratio[-1], ratio.mean())                 # along v_q, average
med = dict(zip(keys, np.median(stats, axis=1)))
```

The figure below plots the medians of test MSE, solution norm, and the
capacity product on logarithmic axes.

<a id="mdl-generalization-bounds-a-double-descent-sweep-1" name="mdl-generalization-bounds-a-double-descent-sweep-1"></a>

```python
d2l.plot([p_grid] * 3 + [[n, n]],
         [med['test'], med['norm'], med['capacity'], [1e-2, 1e2]],
         'number of random features p', 'median over 20 runs',
         legend=['test MSE', '||w||', 'capacity', 'p = n'], xscale='log',
         yscale='log', fmts=('-', 'm--', 'g-.', 'k:'), figsize=(6, 3.5))
```

The table below prints the full breakdown at seven representative feature
counts. Its final two columns belong to
[Benign Overfitting](#subsec_mdl-benign-overfitting), and the last line reports the
classical baseline that fits least squares directly on the raw inputs.

<a id="mdl-generalization-bounds-a-double-descent-sweep-2" name="mdl-generalization-bounds-a-double-descent-sweep-2"></a>

```python
print('   p ' + ' '.join(f'{key:>8}' for key in keys))
for p in (15, 38, 40, 42, 50, 80, 400):
    row = [med[key][p_grid == p][0] for key in keys]
    print(f'{p:4d} ' + ' '.join(f'{v:8.2g}' for v in row))
print(f'least squares on the {d_in} raw inputs: test MSE {np.median(ols):.4f}')
```

The table reads best in three regimes: below the threshold, at the
threshold, and beyond it.

*Below the threshold*, the model behaves classically, with fewer parameters
than training points. Its test error first drops from roughly $1$ at $p=2$
to about $0.65$–$0.85$ near $p=15$, and then climbs again as $p$ approaches
$40$, tracing the familiar classical U-curve. Two caveats are essential
before we compare anything against this regime. First, even at its best,
this classical fit is weak: the targets have variance $1$ (the error of
always predicting zero), so the minimum of the U-curve removes no more than
about a third of the variance. Second, a far better classical model
exists. Because the true teacher is linear in the 15 raw inputs, ordinary
least squares on those raw inputs has expected test error
$0.01\cdot15/(40-15-1)\approx0.006$ (the noise variance times $d/(n-d-1)$
for $d=15$), confirmed by the last line of the output. The random-features
model is handicapped by design: it must reconstruct a linear function from
ReLU ridges, and forty points are far too few for that.

*At the threshold*, three columns move in lockstep. The training error
plummets from a few times $10^{-3}$ at $p=38$ to roughly $10^{-28}$, exact
interpolation up to floating-point precision. Simultaneously, the smallest
singular value drops to around $0.01$–$0.04$, several times smaller than at
$p=38$ or $p=42$. Because [Eq. 36.10.8](#eq_mdl-svd-interpolant) divides by
$\sigma_{\min}$, the solution explodes: $\|\mathbf w\|$ jumps to between
$10$ and $30$, and test MSE spikes to between $10$ and $70$, one to two
orders of magnitude above the U-curve minimum. Those ranges are wide because
the peak is heavy-tailed, just as for a square Gaussian matrix where
$\mathbb{E}[1/\sigma_{\min}^2]=\infty$; even a median over 20 trials
fluctuates noticeably from run to run.

*Beyond the threshold*, everything that spiked comes back down. The smallest
singular value recovers to roughly $2.8$ at $p=400$. As the padding argument
guarantees, $\|\mathbf w\|$ declines monotonically in every trial (not just
in the medians), reaching roughly $0.4$. Test MSE follows it downward, to
about $0.2$ at $p=80$ and $0.04$–$0.07$ at $p=400$. Meanwhile, one column
goes completely silent: training error sits at zero (up to floating point)
everywhere past $p=40$, so no criterion based on training loss can tell
$p=42$ apart from $p=400$, even though their test errors differ by more than
an order of magnitude. The solution norm, $\sigma_{\min}$, and the capacity
product all distinguish them clearly.

What, then, does this sweep actually prove? Less than the dramatic curve
might suggest at first glance. Within the nested family of random features,
the widest model beats every narrower one, including the best underparameterized
model, by roughly a factor of ten, even far past the point where it memorizes
all label noise. That is a genuine and surprising phenomenon. Yet it still
loses to ordinary least squares on the raw inputs by another factor of ten.
Whether an interpolating model can outperform a well-specified small model
is a separate question, and here the answer is no.

The capacity product peaks near 10 to 35 at $p=40$ and drops back to roughly
$1.2$–$1.3$ at $p=400$. It mirrors the shape of the test curve, but we
should not mistake it for a generalization certificate: no theorem in this
section covers unbounded squared loss, the product is not invariant to
rescaling the targets, and $B$ was read off the fitted solution rather than
fixed before seeing the data.

Finally, notice that label noise is *not* what causes the peak. Rerunning
the sweep with `noise = 0` produces a peak of almost the same height, and
the table shows why: at $p=40$, the clean part of the test error is already
larger than the noise part, typically several times larger. Because a linear
teacher cannot be written as a finite combination of ReLU features, the
approximation error along $\mathbf u_q$ is what $\sigma_{\min}$ divides. If
we replace the teacher with an exact linear combination of the first ten
features and remove the noise, the peak disappears altogether (exercise
[The square case](#ex_mdl-generalization-bounds-square-case)).

#### Benign Overfitting <a id="subsec_mdl-benign-overfitting" name="subsec_mdl-benign-overfitting"></a>

One puzzle remains. At $p=400$, the model interpolates every noisy training
label with zero residual, yet it achieves the lowest test error in the
sweep. Why does fitting the noise do so little damage there?

We can answer this by splitting the test error into two computable parts.
Write the noisy training labels as $\mathbf y=\mathbf y_0+\boldsymbol\xi$,
where $\mathbf y_0$ are the noise-free labels and $\boldsymbol\xi$ is
independent noise with variance $\sigma_\xi^2=0.01$ per example. By
linearity of the pseudoinverse,
$\mathbf w=\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi^+\boldsymbol\xi$,
so the test predictions split into
$\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0+\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$.
Because $\boldsymbol\xi$ has mean zero, the cross term vanishes in
expectation, leaving an exact decomposition of the expected test MSE over
$n_{\mathrm{te}}$ test points:

$$
\begin{aligned}
\mathbb{E}_{\boldsymbol\xi}\bigl[\textrm{test error}\bigr]
 &= \underbrace{\frac{1}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y_0-\mathbf y_{\mathrm{te}}\bigr\|^2}_{\textrm{clean part}} \\
 &\quad + \underbrace{\frac{\sigma_\xi^2}{n_{\mathrm{te}}}\bigl\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\bigr\|_F^2}_{\textrm{noise part}} .
\end{aligned}
$$

The `clean` and `noise` columns of our table print these two terms. At
$p=40$, the noise part is roughly $1$ to $4$ (a hundred times or more the
label-noise variance of $0.01$), and the clean part is larger still. By
$p=42$ the noise part drops to a few tenths, at $p=80$ to about $0.02$, and
at $p=400$ to just under $0.01$. Over the same stretch, the clean part
falls from roughly 8–60 at the peak to about $0.05$ at $p=400$, so most of
the improvement past the threshold comes from approximating the target
better.

Why does dividing by small singular values, the very mechanism that created
the spike at $p=40$, become nearly harmless at $p=400$? By
[Eq. 36.10.8](#eq_mdl-svd-interpolant), a noise component along $\mathbf u_i$
enters the weights scaled by $1/\sigma_i$ along $\mathbf v_i$, and shifts a
test prediction in proportion to the test feature's component along
$\mathbf v_i$. Using
$\|\boldsymbol\Phi_{\mathrm{te}}\boldsymbol\Phi^+\|_F^2=\sum_i\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/\sigma_i^2$
together with $\sigma_i^2=\|\boldsymbol\Phi\mathbf v_i\|^2$, the noise part
for $p\ge n$ takes the illuminating form

$$
\sigma_\xi^2\cdot\frac1n\sum_{i=1}^{n}
 \frac{\|\boldsymbol\Phi_{\mathrm{te}}\mathbf v_i\|^2/n_{\mathrm{te}}}
      {\|\boldsymbol\Phi\mathbf v_i\|^2/n} ,
$$

the noise variance multiplied by the average ratio of mean-squared test
feature energy to mean-squared training feature energy along each right
singular direction $\mathbf v_i$. A tiny singular value $\sigma_i$ only
causes trouble when test inputs carry substantial energy in that same
direction. At $p=n$, a tiny $\sigma_{\min}$ is an accident of the forty
training points: along $\mathbf v_q$, the test features are typically
thousands of times larger in mean square than the training features. At
$p=400$, by contrast, a small $\sigma_i$ marks a direction where the
features are small for training and test points alike. The final
two columns of the table confirm this: `ratio_q` (along $\mathbf v_q$) is
only about $2$, and `ratio` (averaged over all directions) sits just below
$1$, so the small denominator is cancelled by a small numerator. This is
the sense in which overfitting is called *benign*. Notice that benign means
*bounded*, not zero: at $p=400$, the predictions still carry roughly the
variance of a single noisy training label.

Bartlett et al. (2020) make this phenomenon precise for
linear regression through two effective ranks of the input covariance
matrix, which exercise
[Benign spectra](#ex_mdl-concentration-generalization-benign-spectra) computes directly.
In deep neural networks, the features themselves are learned and their
spectrum evolves throughout training, so a first-principles theory that
predicts a trained network's test error remains out of reach. Every formal
bound in this section covers the worst function in a class chosen before
seeing the data, whereas the predictor we deploy is the specific solution an
optimizer finds. Bridging that gap, with guarantees that depend on the
algorithm and the data rather than on the function class alone, is the central open
question this section leaves behind.

### Summary <a id="summary-10" name="summary-10"></a>

A concentration bound for a single function fixed before the data does not
cover a model chosen because it scored best on the sample. Uniform
convergence closes that gap by bounding the estimation error of every
function in the class simultaneously. For a finite class $\mathcal F$,
Hoeffding's inequality and the union bound achieve this at a cost of
$\log|\mathcal F|/(2t^2)$ additional examples at tolerance $t$. For
infinite classes, symmetrization with a ghost sample reduces the worst-case
gap to correlation with random signs, adding twice the Rademacher
complexity of the loss class to the empirical risk. For norm-bounded linear
models ($\|\mathbf w\|_2\le B$, $\|\mathbf x_i\|_2\le r$), this complexity
is at most $Br/\sqrt n$, independent of dimension. Uniform convergence
reaches its boundary on classes flexible enough to interpolate arbitrary
sign patterns, such as deep networks that fit random labels, where the bound
becomes vacuous. Our random-features sweep illustrates why generalization
can still succeed in that regime: test error spikes where $\sigma_{\min}$
collapses and falls as the minimum-norm interpolant shrinks, properties of
the learned solution rather than of the whole function class.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. <a id="ex_mdl-concentration-generalization-mcdiarmid-s-inequality" name="ex_mdl-concentration-generalization-mcdiarmid-s-inequality"></a>**McDiarmid's inequality.** ● The inequality of McDiarmid (1989)
   extends Hoeffding's from sums to functions with *bounded differences*.
   Suppose that changing only the $i$-th argument of $g(x_1,\ldots,x_n)$
   moves its value by at most $c_i$, and that $X_1,\ldots,X_n$ are
   independent. Then

   $$P\bigl(g(X_1,\ldots,X_n)-\mathbb{E}[g(X_1,\ldots,X_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right),$$

   and the same bound holds for the lower tail. Take this statement on
   faith; its proof uses martingales.
    1. Recover Hoeffding's inequality for an average of independent terms
       $X_i\in[a_i,b_i]$ from it.
    1. Let $\Phi(S)=\sup_{g\in\mathcal G}\bigl(R(g)-\hat R_S(g)\bigr)$ for a
       loss class $\mathcal G$ with values in $[0,1]$. Show that $\Phi$ has
       bounded differences $c_i=1/n$. Combine McDiarmid's inequality with the
       symmetrization bound $\mathbb{E}_S[\Phi(S)]\le 2\mathfrak R_n(\mathcal G)$
       of the text and derive [Eq. 36.10.3](#eq_mdl-rademacher-bound).
    1. For data in $[0,1]$, the sample mean has bounded differences $1/n$.
       Construct a sample of odd size $n$ in $[0,1]$ in which changing one
       point moves the sample median by $1$. What does this imply for using
       McDiarmid's inequality to put an error bar on the bootstrap estimate
       of the median in [Section 36.5](#sec_mdl-statistics)?

1. <a id="ex_mdl-concentration-generalization-massart-l1" name="ex_mdl-concentration-generalization-massart-l1"></a>**Massart's lemma and $\ell_1$ balls.** ● Massart's lemma for finite
   classes and the Rademacher complexity of $\ell_1$-bounded linear classes
   rest on one bound for the expected maximum of sub-Gaussian variables.
    1. Let $Z_1,\ldots,Z_N$ be centered and sub-Gaussian with variance proxy
       $\sigma^2$, that is,
       $\mathbb{E}[e^{\lambda Z_j}]\le e^{\lambda^2\sigma^2/2}$ for all
       $\lambda$, but not necessarily independent. Show that
       $\mathbb{E}[\max_j Z_j]\le\sigma\sqrt{2\log N}$ by bounding
       $e^{\lambda \mathbb{E}[\max_j Z_j]}$ by $\sum_j \mathbb{E}[e^{\lambda Z_j}]$ and
       optimizing over $\lambda>0$. Deduce Massart's lemma,
       $\widehat{\mathfrak R}_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$,
       for a finite class with values in $[-1,1]$.
    1. Let $\mathcal F=\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \|\mathbf w\|_1\le B\}$ and $\|\mathbf x_i\|_\infty\le r$ for all $i$.
       Follow the proof of [Eq. 36.10.5](#eq_mdl-linear-rademacher), with the
       duality $\sup_{\|\mathbf w\|_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\|\mathbf v\|_\infty$ in place of Cauchy--Schwarz, and show
       that $\widehat{\mathfrak R}_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$.
       Why does the dimension $d$ now enter, and why only logarithmically?
    1. Let the inputs lie in $\{-1,+1\}^d$ and let the target weight vector
       have $k$ nonzero entries, each equal to $\pm1$. Compare the bound
       of (b) with [Eq. 36.10.5](#eq_mdl-linear-rademacher), each with the smallest
       radius $B$ that contains the target. For which $k$ is the $\ell_1$
       bound smaller when $d=10^4$?

1. <a id="ex_mdl-concentration-generalization-margin-bound" name="ex_mdl-concentration-generalization-margin-bound"></a>**Margin bound.** ● Let $\mathcal F=\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\|\mathbf w\|_2\le B\}$ with $\|\mathbf x\|_2\le r$,
   let the labels be $y\in\{-1,+1\}$, and let the ramp loss
   $\phi_\gamma(u)=\min\{1,\max\{0,1-u/\gamma\}\}$ with a fixed $\gamma>0$
   act on the margin $u=yf(\mathbf x)$.
    1. Show that $\phi_\gamma(yf(\mathbf x))$ is at least the 0-1 loss
       $\mathbf 1\{yf(\mathbf x)\le 0\}$ and that $\phi_\gamma$ is
       $(1/\gamma)$-Lipschitz. Show that multiplying each prediction
       $f(\mathbf x_i)$ by a fixed label $y_i$ leaves
       $\widehat{\mathfrak R}_S(\mathcal F)$ unchanged.
    1. Combine (a), the contraction lemma [Eq. 36.10.6](#eq_mdl-contraction),
       [Eq. 36.10.3](#eq_mdl-rademacher-bound), and
       [Eq. 36.10.5](#eq_mdl-linear-rademacher) into [Eq. 36.10.7](#eq_mdl-margin-bound).
       For $n=50{,}000$ and $\delta=0.05$, find the largest ratio $Br/\gamma$
       for which the complexity and confidence terms together stay below
       $0.1$.
    1. The bound holds for a radius $B$ fixed before the data are drawn,
       whereas the norm of a trained weight vector is known only afterwards.
       Apply the bound with radius $B_j=2^j$ and confidence
       $\delta_j=\delta/(j(j+1))$ for every $j\ge1$, and take a union bound
       over $j$. State the bound that holds for a weight vector with
       $\|\mathbf w\|>1$ chosen after seeing the data. Show that the freedom
       to choose the radius costs at most a factor $2$ in the complexity term
       and an additional term of order $\sqrt{\log\log\|\mathbf w\|/n}$.

1. <a id="ex_mdl-concentration-generalization-fitting-random-signs" name="ex_mdl-concentration-generalization-fitting-random-signs"></a>[code] **Fitting random signs.** ● The second cell of
   [Rademacher Complexity in Numbers](#subsec_mdl-coin-flips-code) fits $2{,}000$ sign vectors
   $\boldsymbol\varepsilon\in\{-1,+1\}^n$ with
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ on $p=2n$ standard
   Gaussian features and measures the norms of the fits.
    1. Let $p<n$ and let $\boldsymbol\Phi$ have full column rank. Show that
       the correlation $\frac1n\sum_i\varepsilon_i(\boldsymbol\Phi\mathbf w)_i$
       has expectation $p/n$ over the signs. The matrix
       $\boldsymbol\Phi\boldsymbol\Phi^+$ is a projection.
    1. Let $p>n$, let $r$ be the largest row norm of $\boldsymbol\Phi$, and
       let $B$ be large enough that the class $\{\|\mathbf w\|\le B\}$
       contains an interpolant of every sign vector. Explain why
       $Br/\sqrt n$ cannot then be smaller than $1$. For a standard Gaussian
       $\boldsymbol\Phi$ with $p>n+1$,
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I_n/(p-n-1)$.
       Use this identity to predict the typical $\|\mathbf w\|$, and the
       typical value of $\|\mathbf w\|$ times a typical row norm of
       $\boldsymbol\Phi$ divided by $\sqrt n$, as functions of $p$ and
       $n$.
    1. Rerun the cell with $n=50$ for $p\in\{10,25,45,55,100,400,1000\}$
       (for $p<n$ print the correlation instead of the norm) and compare
       with (a) and (b). What happens to the capacity value of (b) as
       $p\to\infty$, and why does the version with the largest row norm stay
       above $1$?

1. <a id="ex_mdl-concentration-generalization-leaderboard-attack" name="ex_mdl-concentration-generalization-leaderboard-attack"></a>[code] **Leaderboard attack.** ●● A leaderboard reports the 0-1 loss of
   each submitted label vector on a holdout set of $n=4{,}000$ examples with
   labels $\mathbf y\in\{0,1\}^n$. The *boosting attack* of
   Blum & Hardt (2015) uses no knowledge of the task: submit $k$
   uniformly random label vectors, keep those with reported loss at most
   $\tfrac12$, and submit their coordinatewise majority vote. On fresh data,
   the majority vote has loss $\tfrac12$.
    1. Implement the attack for uniformly random $\mathbf y$ and
       $k\in\{10,30,100,300,1000,3000\}$, and record the reported loss of
       the majority vote. Compare its distance from $\tfrac12$ with the
       deviation that [Eq. 36.10.1](#eq_mdl-finite-class) allows for a
       pre-registered pool of $k+1$ models at $\delta=0.05$. From which $k$
       on does the attack exceed this deviation, and which hypothesis of the
       proposition does it violate?
    1. Blum & Hardt (2015) prove that the reported loss is
       $\tfrac12-\Omega(\sqrt{k/n})$ but do not give the constant. Derive it
       heuristically with Gaussian approximations: estimate the expected
       excess agreement with $\mathbf y$ of a kept vector, then the
       probability that the majority of about $k/2$ such vectors is correct
       on one coordinate. Compare the constant with the measurements
       of (a).
    1. The *Ladder* mechanism of Blum & Hardt (2015) releases a new
       score only when a submission beats the best released score by more
       than a step $\eta$, rounds it to a multiple of $\eta$, and otherwise
       repeats the previous score. Against the Ladder, the attacker can only
       keep the vectors that lowered the released score. Implement both for
       $\eta\in\{0.005,0.01\}$ and $k\in\{100,1000,3000\}$. How far below
       $\tfrac12$ does the majority vote now get, and how does this compare
       with the deviation of (a)?

1. <a id="ex_mdl-generalization-bounds-square-case" name="ex_mdl-generalization-bounds-square-case"></a>[code] **The square case.** ● Use the sweep of the double-descent
   experiment in [A Double-Descent Sweep](#subsec_mdl-double-descent-example).
    1. Show from the stored norms that the nesting monotonicity fails below
       the threshold, and explain why the padding argument does not apply
       there.
    1. At $p=n$, decompose $\mathbf w$ along [Eq. 36.10.8](#eq_mdl-svd-interpolant).
       Report, as a median over trials, the coefficient
       $|\langle\mathbf u_n,\mathbf y\rangle|/\sigma_{\min}$ of the smallest
       singular direction next to $\|\mathbf w\|$. Which share of the norm
       does this one direction carry?
    1. Rerun the sweep with `noise = 0`. Then replace the teacher by a target
       $y=\langle\mathbf c,\boldsymbol\phi_{1:10}(\mathbf x)\rangle$ that is an
       exact combination of the first ten features, with $\|\mathbf c\|=1$
       and no noise. Describe the two curves. In each case, what does
       $\sigma_{\min}$ divide? Why does the minimum-norm interpolant become
       *worse* as features are added when the target uses only ten of them?
    1. Add label noise of standard deviation $0.1$ to the target of (c).
       Where is the test error now highest, how does the peak compare with
       the noise variance, and where is the error lowest?

1. <a id="ex_mdl-concentration-generalization-benign-spectra" name="ex_mdl-concentration-generalization-benign-spectra"></a>[extended] **Benign spectra.** ●●
   Bartlett et al. (2020) characterize when the minimum-norm interpolant in linear regression has
   small excess risk, the mechanism that
   [Benign Overfitting](#subsec_mdl-benign-overfitting) describes in words. Let
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ with
   $\boldsymbol\Sigma=\operatorname{diag}(\lambda_1,\ldots,\lambda_p)$ and
   $\lambda_1\ge\lambda_2\ge\cdots$, let
   $y=\langle\boldsymbol\theta^*,\mathbf x\rangle+\xi$ with
   $\xi\sim\mathcal N(0,\sigma^2)$, stack $n<p$ training inputs into
   $\mathbf X\in\mathbb R^{n\times p}$, and let
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. The excess risk is
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^*)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^*)$.
    1. Show that its expectation over the noise is the sum of a bias term
       $\boldsymbol\theta^{*\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^*$, where
       $\mathbf P=\mathbf X^+\mathbf X$, and a variance term
       $\sigma^2\operatorname{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Implement both terms; no test set is needed.
    1. The paper's effective ranks are
       $\rho_k=\sum_{i>k}\lambda_i/\lambda_{k+1}$ and
       $\varrho_k=\bigl(\sum_{i>k}\lambda_i\bigr)^2/\sum_{i>k}\lambda_i^2$. With
       $k^*$ the smallest $k$ such that $\rho_k\ge bn$, the variance term is of
       order $\sigma^2(k^*/n+n/\varrho_{k^*})$ up to constants; take $b=1$. Use
       $n=100$, $\sigma=1$, five strong directions with $\lambda_i=1$ that
       contain a unit-norm $\boldsymbol\theta^*$, and $q$ weak directions
       with $\lambda_i=1/q$ each, for $q\in\{100,300,10^3,3\cdot10^3,10^4\}$.
       Compare the measured variance with $\sigma^2(k^*/n+n/\varrho_{k^*})$. What
       happens at $q=100$, and why?
    1. Repeat with power-law spectra $\lambda_i=i^{-\alpha}$ truncated at
       $p=40n$, for $\alpha\in\{0.5,1,2\}$, $\boldsymbol\theta^*=\mathbf e_1$,
       and $n\in\{50,100,200,400\}$. For which spectra does the excess risk
       decrease with $n$? For the others, does the bias or the variance
       fail, and how do $\rho_0/n$, $k^*/n$, and $n/\varrho_{k^*}$ show it?

1. <a id="ex_mdl-generalization-bounds-two-layer-norm-bound" name="ex_mdl-generalization-bounds-two-layer-norm-bound"></a>**Norms, not widths: a two-layer network.** ●● Let
   $\mathcal F_1=\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\|\mathbf v\|_2\le B_2\}$
   and
   $\mathcal F_2=\{\mathbf x\mapsto\sum_{j=1}^hw_j\,\mathrm{ReLU}(\langle\mathbf v_j,\mathbf x\rangle):\|\mathbf w\|_1\le B_1,\ \|\mathbf v_j\|_2\le B_2\}$,
   on points with $\|\mathbf x_i\|\le r$.
    1. Show that $\widehat{\mathfrak R}_S(\mathcal F_1)\le B_2r/\sqrt n$.
    1. Show that $\mathcal F_2$ is contained in $B_1$ times the convex hull of
       $\mathcal F_1\cup(-\mathcal F_1)$, and that taking the convex hull of a
       class does not change its empirical Rademacher complexity. Hint:
       $\sum_jw_jf_j=\|\mathbf w\|_1\sum_j\frac{|w_j|}{\|\mathbf w\|_1}(\pm f_j)$.
    1. Using $0\in\mathcal F_1$, show that
       $\mathbb{E}_{\boldsymbol\varepsilon}\sup_{f\in\mathcal F_1}|\sum_i\varepsilon_if(\mathbf x_i)|\le2n\,\widehat{\mathfrak R}_S(\mathcal F_1)$,
       and conclude that $\widehat{\mathfrak R}_S(\mathcal F_2)\le2B_1B_2r/\sqrt n$.
    1. The width $h$ does not appear in the bound. What does the bound say
       about weight decay on both layers? Why does it not explain the
       random-label experiment of [Random Labels](09_chapter_multilayer-perceptrons.md#subsec_random_labels)?

[Discussions](https://d2l.discourse.group/t/36863)

## Naive Bayes <a id="sec_mdl-naive_bayes" name="sec_mdl-naive_bayes"></a>

In [Concise Implementation](08_chapter_linear-classification.md#sec_softmax_concise), we trained softmax regression on
Fashion-MNIST by running gradient descent directly on the probability of the
label given the image. That fit produced 7,850 parameters (one weight for
each pixel and class, plus ten offsets), achieved about 83% accuracy, and
passed the calibration check of [Section 3.4](08_chapter_linear-classification.md#sec_classification). Yet gradient descent is not the only way to
build a classifier. We can instead describe how each class generates its
images, capturing what a typical coat or sandal looks like, and let Bayes'
rule invert that description into a prediction. How well does this
alternative work, and what do we give up by choosing it?

The immediate obstacle is scale. Describing how coats look means assigning a
probability to every possible picture. Even if we simplify each pixel to a
single bit (inked or blank), there are far more possible $28\times28$
pictures than atoms in the observable universe, while we have only 60,000
training images. The *naive Bayes* classifier sidesteps this obstacle with a
single bold assumption: once the class is known, the features tell us
nothing about one another.

This idea goes back to Maron's early work on sorting documents by the words
they contain (Maron, 1961), and it powered the spam filters of the
1990s (Sahami et al., 1998). Under the independence
assumption, a spam filter needs to know only how often each word appears in
spam versus ordinary email, and a garment classifier needs only how often
each pixel is inked in each class. Training reduces to counting, and
prediction reduces to multiplying.

Naive Bayes is the simplest *generative* classifier, built from a model of
how each class produces its inputs. It fits in a single pass through the
data without an optimizer, and it handles missing features cleanly by
dropping their factors. Its independence assumption is obviously false for
images, as it is for most real-world data, and no other model illustrates as
clearly what a false independence assumption does to a classifier's
decisions and probabilities.

This section serves as the chapter's case study. After the generalization
bounds of [Section 36.10](#sec_mdl-generalization-bounds), the mathematics here is
light; the value lies in bringing the chapter's tools together on one
concrete model. Maximum likelihood fits its parameters, a Beta posterior
smooths them, the bootstrap puts an error bar on its accuracy, and a
reliability check tests its probabilities.

The implementation below uses plain NumPy; the deep learning framework
supplies only the data loader.

<a id="naive-bayes-imports" name="naive-bayes-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdl-naive-bayes-naive-bayes-1" name="mdl-naive-bayes-naive-bayes-1"></a>

```python
d2l.use_svg_display()
```

### Bayes' Rule for Classification <a id="bayes-rule-for-classification" name="bayes-rule-for-classification"></a>

There are two routes to the probability of a label given an input. Earlier
in the book we learned that probability directly. Here we take the indirect
route through a model of the inputs, see why it is intractable in full
generality, and make it workable with the assumption that gives the
classifier its name.

#### The Generative Route <a id="the-generative-route" name="the-generative-route"></a>

A classifier assigns a label $y\in\{1,\ldots,K\}$ to an input $\mathbf x$.
If we knew the true posterior $p(y\mid\mathbf x)$ (the probability of each
label given the input), then the decision rule that is right most often
simply picks the most probable label,

$$\hat y=\operatorname*{argmax}_y\,p(y\mid\mathbf x).$$

For Fashion-MNIST, $K=10$. If each of the 784 pixels is recorded as inked or
blank, then $\mathbf x$ is one of $2^{784}$ binary patterns. Because
$784\log_{10}2=236.0$, that amounts to roughly $10^{236}$ distinct images. A
lookup table of $p(y\mid\mathbf x)$ would need a row for every pattern, and
60,000 training images leave virtually all of them empty.

Bayes' rule ([Section 36.2](#sec_mdl-joint-distributions)) rewrites the posterior as
$p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$. Since the
denominator $p(\mathbf x)$ does not depend on $y$, it cannot change which
class achieves the maximum:

$$\hat y=\operatorname*{argmax}_y\,p(\mathbf x\mid y)\,p(y).$$

For each class, the classifier multiplies how probable the image is under
that class by how common the class is overall. We call this product
$p(\mathbf x\mid y)\,p(y)$ the *Bayes numerator*. Dividing the $K$
numerators by their sum restores $p(\mathbf x)$ and recovers the full
posterior.

This splits classification into two broad families. A *generative
classifier* models how the inputs of each class arise, combining the class-conditional
distribution $p(\mathbf x\mid y)$ with the prior $p(y)$, and then
applies Bayes' rule. A *discriminative classifier* models $p(y\mid\mathbf x)$
directly and never describes how the inputs themselves are generated;
softmax regression ([Section 3.1](08_chapter_linear-classification.md#sec_softmax)) is the prototypical example.

You might reasonably object that Bayes' rule has not solved the scaling
problem: $p(\mathbf x\mid y)$ is still a distribution over $2^{784}$
patterns. That objection is right, and the chain rule of probability pinpoints
where the combinatorial explosion lives. Expanding one feature at a time,

$$p(\mathbf x\mid y)=p(x_1\mid y)\,p(x_2\mid x_1,y)\cdots p(x_d\mid x_1,\ldots,x_{d-1},y).$$

Each factor conditions on the entire history of earlier features, so the
final factor alone requires a table over $2^{d-1}$ histories. The next
subsection drops those histories altogether.

#### The Naive Assumption <a id="the-naive-assumption" name="the-naive-assumption"></a>

To estimate $p(\mathbf x\mid y)$ from a realistic dataset, we need far fewer
parameters. The naive assumption states, in plain words, that once we know
the garment class, learning that one pixel is inked tells us nothing further
about any other pixel. In symbols, the features are *conditionally
independent given the label*, so every factor in the chain rule forgets its
history:

$$p(\mathbf x\mid y) = \prod_{i=1}^d p(x_i\mid y).$$

<p align="right">(36.11.1)</p>

<a id="eq_mdl-naive_assumption" name="eq_mdl-naive_assumption"></a>

For binary pixels, each factor is determined by a single number: the
probability that pixel $i$ is inked in class $y$. An unrestricted
$p(\mathbf x\mid y)$ requires $2^{784}-1$ free probabilities per class,
whereas the factorized model requires only $784$. Each of those 784 numbers
is an ordinary frequency, which 6,000 training images per class estimate
with a standard error of at most $0.5/\sqrt{6000}\approx0.0065$
([Section 36.5](#sec_mdl-statistics)). Both models also need $K-1=9$ numbers for
the class prior.

Notice that this assumption is a joint condition on all $d$ features at once;
checking pairs of features is not enough to verify it. Within a single
class, suppose $x_1$ and $x_2$ are independent fair bits and
$x_3=x_1\oplus x_2$ equals $1$ when exactly one of them is $1$. Every pair
of features is independent, yet the third feature is completely determined
by the other two. As a result, the pattern $(1,1,1)$ has true probability
$0$, while the product of the three marginals assigns it $\tfrac18$
(exercise [XOR and the naive assumption](#ex_mdl-naive-bayes-xor)).

Drawn as a directed graph with an arrow from each variable to those it
directly influences, the factorization forms a star: the label $y$ is the
parent of every feature, and no edges connect the features to one another
([Figure: Conditional-independence structures](#fig_mdl-naive-independence), left). A richer model that preserves
conditional dependencies among features adds edges between them (right).

![Conditional-independence structures. Left: in naive Bayes, the label $y$ is a parent of every feature and no edges connect the features, representing $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$. Right: a model that retains conditional dependence among features adds edges between them.](img/mdl-prob-naive-independence.svg)

<a id="fig_mdl-naive-independence" name="fig_mdl-naive-independence"></a>

Substituting the factorization [Eq. 36.11.1](#eq_mdl-naive_assumption) into Bayes'
rule yields the *naive Bayes rule* (Maron, 1961):

$$\hat{y} = \operatorname*{argmax}_y \; p(y) \prod_{i=1}^d p(x_i\mid y).$$

<p align="right">(36.11.2)</p>

<a id="eq_mdl-naive_bayes" name="eq_mdl-naive_bayes"></a>

For images, this assumption is clearly false. Neighboring pixels of a
garment are inked together or blank together because they belong to the same
sleeve or the same hem. Below we will measure just how badly the assumption
fails on Fashion-MNIST, and what that failure does to the classifier.

#### A Two-Word Spam Filter <a id="a-two-word-spam-filter" name="a-two-word-spam-filter"></a>

Before scaling up to 784 pixels, let us work through the smallest possible
example by hand. Consider an email filter that inspects only two binary
features: whether a message contains the word "free" and whether it contains
"meeting". Suppose our training set has ten messages (4 spam and 6
ordinary) with the following counts:

| | spam (4 emails) | ordinary (6 emails) |
|---|---|---|
| contains "free" | 3 | 1 |
| contains "meeting" | 0 | 4 |

Simple counting supplies every number the model needs. The prior is
$\hat p(\text{spam})=4/10=0.4$. The word "free" appears in $3/4$ of the spam
and $1/6$ of the ordinary emails, while "meeting" appears in $0/4$ of the
spam and $4/6$ of the ordinary emails. Now suppose a new message contains
"free" and does not contain "meeting". Its two Bayes numerators are

$$
\text{spam: } 0.4\cdot\tfrac34\cdot\bigl(1-\tfrac04\bigr)=0.30,\qquad
\text{ordinary: } 0.6\cdot\tfrac16\cdot\bigl(1-\tfrac46\bigr)=\tfrac1{30}\approx0.033,
$$

which gives a posterior spam probability of $0.30/(0.30+0.033)=0.90$. The
same calculation is even more transparent in terms of odds. Each observed
feature multiplies the prior odds by its likelihood ratio—the probability of
what we saw under spam divided by its probability under ordinary email:

$$
\begin{aligned}
\frac{p(\text{spam}\mid\mathbf x)}{p(\text{ordinary}\mid\mathbf x)}
&=\underbrace{\frac{0.4}{0.6}}_{\text{prior}}\cdot
\underbrace{\frac{3/4}{1/6}}_{\text{"free"}}\cdot
\underbrace{\frac{1}{2/6}}_{\text{no "meeting"}} \\
&=\frac23\cdot4.5\cdot3=9.
\end{aligned}
$$

Odds of $9$ to $1$ correspond to a probability of $9/10$. The 784-pixel
classifier we build below performs this exact same calculation, only with
784 likelihood ratios instead of two. We will return to this tiny filter
three more times: when a count hits zero, when we move to logarithms, and
when a feature is counted twice.

### Learning by Counting <a id="learning-by-counting" name="learning-by-counting"></a>

The naive Bayes rule requires the class prior and one probability per class
and feature. Where do these estimates come from, and how can a computer
evaluate a product of 785 probabilities without losing them to numerical
underflow?

#### Maximum Likelihood and Smoothing <a id="maximum-likelihood-and-smoothing" name="maximum-likelihood-and-smoothing"></a>

In our spam filter, we simply plugged in observed frequencies. Maximum
likelihood justifies that choice and also reveals where it breaks down.
Write $\theta_{iy}=p(x_i=1\mid y)$ for the probability that feature $i$ is
active in class $y$. Suppose class $y$ appears $n_y$ times among $n$
training examples, and feature $i$ is active in $n_{iy}$ of those examples.
Under the naive Bayes factorization, the log-likelihood of the entire
training set decomposes into one term for the class prior and one
independent term for each class and feature:

$$\sum_y n_y\log p(y)+\sum_{y}\sum_{i=1}^d\Bigl[n_{iy}\log\theta_{iy}+(n_y-n_{iy})\log(1-\theta_{iy})\Bigr].$$

Each bracketed term is simply the log-likelihood of seeing $n_{iy}$ heads
in $n_y$ flips of a coin with bias $\theta_{iy}$, so every parameter can be
fitted on its own. Since the maximum-likelihood estimate of a coin's bias is
its observed frequency ([Section 36.6](#sec_mdl-maximum_likelihood)), we obtain
$\hat\theta_{iy}=n_{iy}/n_y$ and $\hat p(y)=n_y/n$.

Raw frequencies, however, carry a serious hazard. If feature $i$ never
appears in the training examples of class $y$, then $\hat\theta_{iy}=0$, and
any future example with feature $i$ active receives a Bayes numerator of $0$
for class $y$, regardless of what all its other features say. One feature
vetoes the class. Our two-word spam filter already has such a zero:
"meeting" never occurred in the four training spam emails, so a message
containing both "free" and "meeting" gets a spam numerator of
$0.4\cdot\frac34\cdot0=0$ and is declared ordinary with complete certainty.
We will check below how often a Fashion-MNIST pixel is never inked in a
given class.

The standard remedy is *Laplace smoothing* (Laplace, 1814): add one
imagined example with the feature active and one with it inactive, yielding

$$\hat\theta_{iy}=\frac{n_{iy}+1}{n_y+2}.$$

This nudges every estimate slightly toward $\tfrac12$ and guarantees that no
estimated probability is ever $0$ or $1$.

Laplace smoothing also has a clean Bayesian interpretation. Under a uniform
prior on $\theta$, observing $n_{iy}$ successes in $n_y$ trials yields the
posterior $\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$, whose mean is precisely
$(n_{iy}+1)/(n_y+2)$ ([Section 36.4](#sec_mdl-exponential-family)); Laplace called
this the rule of succession.

Returning to the two-word spam filter, smoothing changes the estimated
probabilities of "free" and "meeting" to $4/6$ and $1/6$ in spam, and to
$2/8$ and $5/8$ in ordinary email, while leaving the prior at $0.4$. The
message containing both words now has Bayes numerators
$0.4\cdot\frac46\cdot\frac16=0.044$ and
$0.6\cdot\frac28\cdot\frac58=0.094$, giving a spam probability of $0.32$
instead of $0$. Meanwhile, the first message ("free" without "meeting")
drops from $0.90$ to $0.80$, reflecting the fact that four spam emails are
modest evidence that spam never mentions a meeting.

#### Scores in Log Space <a id="scores-in-log-space" name="scores-in-log-space"></a>

Even with smoothing, evaluating the naive Bayes rule directly multiplies
$d+1$ numbers between $0$ and $1$, and for an image that product is
vanishingly small. If every factor were $\tfrac12$, the product of 784 of
them would be $2^{-784}\approx10^{-236}$. The smallest positive
single-precision floating-point number is about $1.4\cdot10^{-45}$ and the
smallest positive double-precision number is about $4.9\cdot10^{-324}$, so
the product immediately underflows to $0$ in single precision. Double
precision survives $2^{-784}$, but not the real image scores we will compute
below, some of which drop near $10^{-1000}$.

Taking logarithms turns the product into a sum. Because $\log$ is strictly
increasing, it leaves the winning class unchanged
([Section 35.8](32_chapter_mdl-optimization.md#sec_mdl-numerical-stability-conditioning) discusses this technique
in general). Defining the *class score* $s_y(\mathbf x)$ as the logarithm of
the Bayes numerator, the decision rule becomes

$$\hat{y} = \operatorname*{argmax}_y \; s_y(\mathbf x),\qquad s_y(\mathbf x)=\log p(y) + \sum_{i=1}^d \log p(x_i\mid y).$$

<p align="right">(36.11.3)</p>

<a id="eq_mdl-naive_bayes_log" name="eq_mdl-naive_bayes_log"></a>

A sum of 785 logarithms replaces a product of 785 probabilities, and every
term stays finite as long as no probability is $0$, which smoothing
guarantees. For the unsmoothed spam filter, the log scores of the first
message are $\log0.30=-1.20$ and $\log\frac1{30}=-3.40$; their difference,
$2.20=\log 9$, is simply the logarithm of the posterior odds we computed by
hand.

#### Linear Decision Boundaries <a id="linear-decision-boundaries" name="linear-decision-boundaries"></a>

For binary features, the class score simplifies into a remarkably familiar
form, and that form reveals which classifiers naive Bayes can represent. A
binary feature contributes $\log\theta_{iy}$ when it is active and
$\log(1-\theta_{iy})$ when it is inactive, so
$\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$. Grouping
the terms that multiply $x_i$ and the terms that do not gives

$$
s_y(\mathbf x)=\mathbf w_y^\top\mathbf x+b_y,\qquad
w_{iy}=\log\frac{\theta_{iy}}{1-\theta_{iy}},\qquad
b_y=\log p(y)+\sum_{i=1}^d\log(1-\theta_{iy}).
$$

<p align="right">(36.11.4)</p>

<a id="eq_mdl-naive_bayes_affine" name="eq_mdl-naive_bayes_affine"></a>

Each inked pixel adds $w_{iy}$, the log-odds that pixel $i$ is inked in
class $y$, and the offset $b_y$ is the score of a completely blank image.
Because every class score is affine in $\mathbf x$, the decision boundary
between any two classes, where their scores tie, is a hyperplane
(Bishop, 2006). This is the first of two results in this section worth
remembering: Bernoulli naive Bayes is a linear classifier in the very same
family as softmax regression, with parameter arrays of the exact same
shapes ($784\times10$ weights and $10$ offsets). The two methods differ only
in how they choose those numbers, by counting frequencies or by running
gradient descent on $p(y\mid\mathbf x)$. For two classes, the posterior
reduces to a sigmoid of the score difference,
$p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$,
which is identical in form to logistic regression
(exercise [Naive Bayes as logistic regression](#ex_mdl-naive-bayes-discussion-after-eqref-eq)).

Whether the boundary stays linear depends on the feature distribution.
Gaussian naive Bayes models each continuous feature $x_i$ in class $y$ as a
Gaussian with mean $\mu_{iy}$ and variance $\sigma_{iy}^2$, contributing
$-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ to the class score. If every feature
shares the same variance across all classes, the $x_i^2$ terms are identical
in every score, cancel in every pairwise comparison, and leave a linear
boundary. With class-specific variances, the $x_i^2$ terms survive and the
boundary becomes quadratic in each $x_i$, though still without cross terms
$x_ix_j$ (exercise [Gaussian class-conditionals](#ex_mdl-naive-bayes-gaussian-boundaries)).

The Gaussian case lets us visualize how much the fitting method matters. In
[Figure: Two routes to a linear classifier on the same data, where the two…](#fig_mdl-naive-genvdisc), the two features are strongly correlated
within each class, tilting both point clouds diagonally. Naive Bayes fits
each class with an axis-aligned Gaussian (equal variances in both classes,
so its boundary is a straight line). Because axis-aligned ellipses ignore
the tilt, the resulting boundary cuts across both clouds and misclassifies
19% of points. The right panel shows the linear boundary obtained by fitting
$p(y\mid\mathbf x)$ directly with enough data. It aligns with the tilt and
achieves a 7% error rate, which is optimal for this problem: no classifier
of any kind can do better.

![Two routes to a linear classifier on the same data, where the two features are correlated within each class. Left: the naive generative fit models each class as a Gaussian with independent features (ellipses at one and two standard deviations) and derives the boundary via Bayes' rule. Right: the linear boundary fitted directly to $p(y\mid\mathbf x)$. Error rates are population values for equal priors.](img/mdl-prob-naive-genvdisc.svg)

<a id="fig_mdl-naive-genvdisc" name="fig_mdl-naive-genvdisc"></a>

Historically, text rather than pixels has been the flagship application of
naive Bayes: a real spam filter is just our two-word example scaled to tens
of thousands of words (Manning et al., 2008). A document can
be represented either by which words appear or by how many times each word
occurs, and the class score is linear in both cases. Here we stay with
pixels; exercise [Two event models for text](#ex_mdl-naive-bayes-two-event-models) develops both
text event models and shows how they can disagree on the same document.

### Fashion-MNIST by Counting <a id="fashion-mnist-by-counting" name="fashion-mnist-by-counting"></a>

A two-word spam filter is easy to check by hand. Whether the same simple
counting still works on 784 visibly correlated pixels can only be settled by
trying it, and Fashion-MNIST lets us compare the outcome directly against
softmax regression on the very same images.

#### Binary Pixels <a id="binary-pixels" name="binary-pixels"></a>

Fashion-MNIST (Xiao et al., 2017) consists of 60,000 training
and 10,000 test images across ten garment classes, each a $28\times28$
grayscale grid ([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)). Because background pixels are
strictly $0$, we can turn each image into a binary vector by setting $x_i=1$
wherever pixel $i$ is positive (part of the garment) and $x_i=0$ on the
background. The loader provides the raw images for both splits, which we
flatten into vectors of 784 binary features.

<a id="naive-bayes-load" name="naive-bayes-load"></a>

```python
data = d2l.FashionMNIST()
def binarize(images):  # 1 where the pixel belongs to the garment
    return (images.reshape(-1, 784) > 0).astype(np.float32)

X, Y = binarize(data.train.data.numpy()), data.train.targets.numpy()
X_test, Y_test = binarize(data.val.data.numpy()), data.val.targets.numpy()
print(X.shape, X_test.shape, f'ink fraction {X.mean():.2f}')
```

Roughly half of all pixels are inked. Every class has 6,000 training images
and 1,000 test images, so the estimated prior is a uniform $0.1$ and adds
the same constant to every class score; we keep the prior term in the code
so the implementation remains general.

#### Templates and Samples <a id="templates-and-samples" name="templates-and-samples"></a>

Training requires just two counts: the number of images in each class,
$n_y$, and the number of those images in which each pixel is inked,
$n_{iy}$. The cell below stores the Laplace-smoothed estimates
$\hat\theta_{iy}$ in `P_xy`, one row per class. At the same time, it answers
the practical question we raised about smoothing: how many pixels are never
inked in the training images of a class, and how many test images happen to
ink one of them?

<a id="naive-bayes-train" name="naive-bayes-train"></a>

```python
n_y = np.bincount(Y, minlength=10)              # images per class
n_x = np.stack([X[Y == y].sum(axis=0) for y in range(10)])
P_y = n_y / n_y.sum()                           # prior p(y)
P_xy = (n_x + 1) / (n_y + 2)[:, None]           # smoothed theta_iy
print('prior:', P_y)
print('never-inked pixels per class:', (n_x == 0).sum(axis=1))
unseen = (X_test * (n_x[Y_test] == 0)).sum(axis=1) > 0
print('test images inking one of their class:', unseen.sum())
```

Zero counts are fairly rare here: four of the ten classes have none at all,
trousers have 13, and sneakers have 57 (since sneakers are flat and leave
the top of the frame blank). Across the entire test set, only 5 images ink a
pixel that their true class never inked during training. Without smoothing,
each of those five images would receive a score of $-\infty$ for its true
class and be misclassified no matter how strongly the other 783 pixels
supported it.

Because each row of `P_xy` records the fraction of training images in which
each pixel is inked, we can reshape the ten rows back into $28\times28$
images to see what the model has learned for each garment class.

<a id="naive-bayes-templates" name="naive-bayes-templates"></a>

```python
d2l.show_images(P_xy.reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

The resulting templates look like soft, blurred outlines of the ten
garments. Because each template is simply the per-pixel average of its
class, that blur reflects genuine variation in how garments are shaped and
positioned. Any model that matches the per-pixel frequencies of the data,
whether or not it assumes independence, produces the exact same templates;
the blur belongs to the data, not to the assumption. What the naive
assumption adds is the claim that these averages, together with the prior,
are all there is to know. To see what that claim implies, we can draw
synthetic images from the model by flipping an independent coin with
probability $\hat\theta_{iy}$ for every pixel.

<a id="mdl-naive-bayes-templates-and-samples-1" name="mdl-naive-bayes-templates-and-samples-1"></a>

```python
rng = np.random.default_rng()
samples = (rng.random((1000, 10, 784)) < P_xy).astype(np.float32)
d2l.show_images(samples[0].reshape(10, 28, 28), 2, 5,
                titles=data.text_labels(range(10)), cmap='gray');
```

Each sample captures the right overall silhouette, but its edges are ragged
and speckled because every boundary pixel is decided by its own independent
coin flip. We can quantify that visual difference directly. Scanning across
a row of a real image, ink and background switch only a few times; in a
model sample they should switch much more frequently. Below we compare both
the overall ink fraction and the average number of ink-to-background
switches per row across the training set and across 1,000 generated samples
per class.

<a id="mdl-naive-bayes-templates-and-samples-2" name="mdl-naive-bayes-templates-and-samples-2"></a>

```python
def switches(images):  # ink/background changes along a row, mean per row
    return np.abs(np.diff(images.reshape(-1, 28, 28), axis=2)).sum(axis=2).mean()

print(f'ink fraction: data {X.mean():.3f}, samples {samples.mean():.3f}')
print('switches per row, data:   ',
      np.round([switches(X[Y == y]) for y in range(10)], 1))
print('switches per row, samples:',
      np.round([switches(samples[:, y]) for y in range(10)], 1))
```

The samples carry the same overall amount of ink as the real data, as they
must since every pixel has the right marginal probability. Yet they jump
between ink and background far more often: roughly 5 switches per row
instead of 3 for pullovers, and about 8 instead of 3 for sandals and bags.
Real garments have smooth contours because neighboring pixels tend to agree,
and that local agreement is precisely what the independence assumption
discards.

#### Checking the Assumption <a id="checking-the-assumption" name="checking-the-assumption"></a>

Generated samples show the independence assumption failing across the image
as a whole; a single pair of pixels pins it down with concrete numbers.
Consider two neighboring pixels along the bottom hem of pullovers, in row 26
at columns 14 and 15. If those two pixels were conditionally independent
given the class, the fraction of pullovers with both inked would equal the
product of their individual ink fractions. Let us compare that product with
the actual joint frequency in both the training pullovers and the 1,000
sampled pullovers.

<a id="mdl-naive-bayes-checking-the-assumption" name="mdl-naive-bayes-checking-the-assumption"></a>

```python
i, j = 26 * 28 + 14, 26 * 28 + 15     # two neighbouring hem pixels
for name, Z in (('data', X[Y == 2]), ('model', samples[:, 2])):
    p_i, p_j, both = Z[:, i].mean(), Z[:, j].mean(), (Z[:, i] * Z[:, j]).mean()
    print(f'{name:5s}: P(i)={p_i:.2f}  P(j)={p_j:.2f}  '
          f'P(i)P(j)={p_i * p_j:.2f}  P(i,j)={both:.2f}')
```

Each pixel is inked in roughly 55% of the pullovers. Under independence,
both should be inked together in $0.55\times0.55\approx30\%$ of them. In the
actual data, both are inked in 54% of pullovers—nearly as often as either
pixel alone. A pullover's hem either reaches row 26 or stops short of it, so
these two neighboring pixels act almost like a single feature recorded
twice. The model's samples, by construction, match the product.

#### Test Accuracy <a id="test-accuracy" name="test-accuracy"></a>

To classify the test set, we use the affine form
[Eq. 36.11.4](#eq_mdl-naive_bayes_affine). We compute the weights $w_{iy}$ and
offsets $b_y$ from `P_xy` and `P_y`, score every test image against all ten
classes in a single matrix multiplication, and save the predictions for the
analysis that follows. Softmax regression reached about 83% accuracy with
scores of this exact same form; how much do we give up by counting instead?

<a id="naive-bayes-predict" name="naive-bayes-predict"></a>

```python
W = np.log(P_xy) - np.log1p(-P_xy)              # w_iy, log-odds per pixel
b = np.log1p(-P_xy).sum(axis=1) + np.log(P_y)   # b_y, score of a blank image
s = X_test @ W.T + b                            # s_y(x), shape (10000, 10)
pred = s.argmax(axis=1)
print(f'test accuracy {(pred == Y_test).mean():.4f}, training accuracy '
      f'{((X @ W.T + b).argmax(axis=1) == Y).mean():.4f}')
```

Naive Bayes classifies about 71% of the test images correctly, far above the
10% baseline of random guessing. Because counting involves no randomness,
this number is completely deterministic from run to run; we will put an
error bar on its sampling uncertainty shortly.

The training accuracy is just as informative. On the 60,000 images used to
fit it, the model is right 72% of the time—only one percentage point higher
than on unseen test images. A model that had overfit its training set would
show a wide gap between the two; here there is almost none. The errors are
therefore not caused by a shortage of training data. The model makes the
same mistakes on its own training set as on new images because its
assumptions are too restrictive: in the language of
[Section 36.5](#sec_mdl-statistics), the error is dominated by bias rather than
variance. Collecting more images would barely move the needle. What we need
is a better set of parameters, and our softmax regression comparison below
will confirm that a much better linear classifier exists within the very
same model family.

These log scores also let us check what would have happened had we evaluated
the raw product [Eq. 36.11.2](#eq_mdl-naive_bayes) directly. Since each score is
the natural logarithm of a Bayes numerator, dividing by $\log 10$ gives its
base-10 exponent. Let us compare the numerators against the smallest
positive single-precision number and the smallest *normal* double-precision
number, below which double precision begins to lose accuracy.

<a id="mdl-naive-bayes-test-accuracy-1" name="mdl-naive-bayes-test-accuracy-1"></a>

```python
log10 = s / np.log(10)                     # decimal exponent of each numerator
print(f'log10 of the numerators: largest {log10.max():.0f}, smallest '
      f'{log10.min():.0f}, median best {np.median(log10.max(axis=1)):.0f}')
f32 = -149 * np.log(2)     # log of 2**-149, the smallest positive float32
f64 = -1022 * np.log(2)    # log of 2**-1022, the smallest normal float64
print(f'images whose best numerator underflows float32: '
      f'{(s.max(axis=1) < f32).mean():.2f}')
print(f'numerators below the smallest normal float64: {(s < f64).mean():.2f}, '
      f'images whose best one is: {(s.max(axis=1) < f64).mean():.4f}')
print(f'accuracy of the raw float64 product: '
      f'{(np.exp(s).argmax(axis=1) == Y_test).mean():.4f}')
```

The Bayes numerators span roughly $10^{-32}$ down to $10^{-1000}$, with the
winning class of a typical image sitting near $10^{-81}$. For 96% of test
images, even the largest of the ten numerators falls below the smallest
positive single-precision float, so raw single-precision products would see
ten zeros and fail to classify them at all. In double precision, 44% of all
numerators drop below the smallest normal float64, though almost all of
those belong to losing classes. The largest numerator stays representable
for all but three images in ten thousand, so the raw float64 product matches
the log-space accuracy to within one image in ten thousand. Still, double
precision survives 784 pixels only with modest headroom: at $10^{-81}$ for a
typical winning score, an input four times as long would underflow float64
as well. Working in log space keeps every score comfortably within ordinary
floating-point range.

### Evaluating the Classifier <a id="evaluating-the-classifier" name="evaluating-the-classifier"></a>

A headline accuracy of 71% immediately raises three questions. How precise
is that estimate? Which confusions account for the remaining 29%? And can we
trust the probabilities the classifier reports?

#### Error Bars <a id="error-bars" name="error-bars"></a>

Our test accuracy is an average over 10,000 random test images, so a
different test sample would produce a slightly different number. Each test
image yields a single Bernoulli outcome, right or wrong. This is the same
coin toss that opened the chapter, flipped once per test image, so the
observed accuracy $\hat p$ is the sample mean of $n$ flips and has standard
error $\sqrt{\hat p(1-\hat p)/n}$ ([Section 36.5](#sec_mdl-statistics)). For
$\hat p=0.706$ and $n=10{,}000$,

$$\sqrt{\frac{0.706\cdot0.294}{10^4}}\approx0.0046,\qquad 1.96\times0.0046\approx0.009,$$

giving a 95% confidence interval extending about $0.9$ percentage points in
either direction. The bootstrap ([Section 36.5](#sec_mdl-statistics)) provides a
second, formula-free check: we resample the test images with replacement,
recompute the accuracy on each resample, and take the middle 95% of the
resulting distribution.

<a id="mdl-naive-bayes-calibration-1" name="mdl-naive-bayes-calibration-1"></a>

```python
rng = np.random.default_rng()
correct = pred == Y_test                           # per-image 0/1 outcomes
n, p = len(correct), correct.mean()
boot = correct[rng.integers(0, n, (1000, n))].mean(axis=1)  # 1,000 resamples
print(f'accuracy {p:.4f}, bootstrap 95% interval '
      f'({np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f})')
print(f'binomial half-width 1.96 se = {1.96 * np.sqrt(p * (1 - p) / n):.4f}')
```

The bootstrap interval runs from about 0.70 to 0.715, matching the binomial
half-width of $0.009$. We should therefore report the accuracy as
$71\%\pm0.9$ points; the digits after the decimal point in "70.59%" are
sampling noise. Note that when comparing two classifiers on the exact same
test set, their errors are correlated, so a paired analysis of per-image
differences is much sharper than comparing two separate confidence intervals
(exercise [Paired comparison](#ex_mdl-naive-bayes-paired-comparison)).

#### Confusions and Weights <a id="confusions-and-weights" name="confusions-and-weights"></a>

Overall accuracy tells us how often the classifier errs; the confusion
matrix of [Section 3.4](08_chapter_linear-classification.md#sec_classification) tells us *how* it errs. Following the
convention of [Section 3.3](08_chapter_linear-classification.md#sec_softmax_scratch), rows correspond to predicted
classes and columns to true classes, so each column traces where the 1,000
test images of a given garment end up.

<a id="mdl-naive-bayes-calibration-2" name="mdl-naive-bayes-calibration-2"></a>

```python
conf = np.zeros((10, 10), dtype=int)
np.add.at(conf, (pred, Y_test), 1)       # N[i, j]: class j predicted as i
print(conf)
```

A $10\times10$ table of counts is much easier to read when we pull out its
largest mistakes. Below we print the six largest off-diagonal entries,
formatted as true class to predicted class, along with each class's
individual accuracy (its diagonal entry divided by its column sum).

<a id="mdl-naive-bayes-confusions-and-weights-1" name="mdl-naive-bayes-confusions-and-weights-1"></a>

```python
names = data.text_labels(range(10))
off = conf - np.diag(np.diag(conf))      # errors only
order = np.argsort(off, axis=None, kind='stable')[::-1][:6]  # largest first
pairs = [f'{names[t]}->{names[q]} {off[q, t]}'  # true -> predicted
         for q, t in zip(*np.unravel_index(order, off.shape))]
print(', '.join(pairs[:3]))
print(', '.join(pairs[3:]))
print('per-class accuracy:', np.round(np.diag(conf) / conf.sum(axis=0), 2))
```

The mistakes are heavily concentrated. Coats are misclassified as pullovers
372 times and pullovers as coats 242 times; shirts are mistaken for
pullovers, coats, and t-shirts more than 200 times each; and sandals are
mistaken for sneakers 232 times. Trousers (91%) and sneakers (89%) are
easy, whereas coats (48%) and shirts (17%) are much harder. These are the
exact same two confusion groups that softmax regression struggled with in
[Section 3.3](08_chapter_linear-classification.md#sec_softmax_scratch)—the four upper-body garments and the three
types of footwear—but the counted model fares far worse on the upper-body
group: softmax regression recognized shirts 40% to 60% of the time, while
naive Bayes manages only about one in six.

Is 71% simply the ceiling for a linear classifier on binary pixels? Softmax
regression defines hyperplanes of the exact same form, but chooses its
weights by minimizing the cross-entropy of $p(y\mid\mathbf x)$. Let us train
softmax regression on these same binary pixels with minibatch stochastic
gradient descent so that only the fitting procedure differs. The update uses
the result from [Section 3.1](08_chapter_linear-classification.md#sec_softmax) that the gradient of the cross-entropy
with respect to the logits is simply the predicted probability vector minus
the one-hot label.

<a id="mdl-naive-bayes-confusions-and-weights-2" name="mdl-naive-bayes-confusions-and-weights-2"></a>

```python
rng = np.random.default_rng()
W_sr, b_sr = np.zeros((10, 784)), np.zeros(10)
for epoch in range(20):                  # minibatches of 256 images
    for idx in np.array_split(rng.permutation(len(X)), len(X) // 256):
        O = X[idx] @ W_sr.T + b_sr                   # logits
        E = np.exp(O - O.max(axis=1, keepdims=True))
        G = E / E.sum(axis=1, keepdims=True) - np.eye(10)[Y[idx]]
        W_sr -= 0.05 * G.T @ X[idx] / len(idx)       # mean-loss gradient
        b_sr -= 0.05 * G.mean(axis=0)
pred_sr = (X_test @ W_sr.T + b_sr).argmax(axis=1)
conf_sr = np.zeros((10, 10), dtype=int)
np.add.at(conf_sr, (pred_sr, Y_test), 1)
print(f'accuracy: softmax regression {(pred_sr == Y_test).mean():.3f}, '
      f'naive Bayes {(pred == Y_test).mean():.3f}')
print('pullover<->coat errors: softmax regression',
      conf_sr[2, 4] + conf_sr[4, 2], 'naive Bayes', conf[2, 4] + conf[4, 2])
```

Softmax regression reaches about 83% accuracy, twelve percentage points
ahead of naive Bayes, and roughly halves the errors between pullovers and
coats. The linear model family itself is therefore not the bottleneck; the
gap comes entirely from how counting sets the weights. We will pinpoint why
counting distorts those weights when we inspect calibration next.

First, looking directly at the naive Bayes weights shows what features the
classifier relies on to separate two classes. The score difference between
pullover and coat is an affine function with weight vector
$\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$: whenever pixel $i$
is inked rather than blank, it shifts the score toward pullover by entry $i$
of this vector. Let us plot this difference vector as a $28\times28$ image,
with red favoring pullover and blue favoring coat, and print its largest
entry along with the underlying counts.

<a id="mdl-naive-bayes-confusions-and-weights-3" name="mdl-naive-bayes-confusions-and-weights-3"></a>

```python
w = (W[2] - W[4]).reshape(28, 28)        # pullover minus coat, in nats
m = np.abs(w).max()
d2l.plt.imshow(w, cmap='RdBu_r', vmin=-m, vmax=m)
d2l.plt.colorbar()
k = np.abs(w).argmax()
print(f'largest |weight| {m:.1f} nats at row {k // 28}, column {k % 28}: '
      f'inked in {n_x[2, k]:.0f} pullovers and {n_x[4, k]:.0f} coats')
```

Red pixels run along both sides of the image and across the top rows, where
pullovers are inked more often than coats. Blue pixels fill the torso with
weights near $-1$, though it would be a mistake to read those blue pixels as
strong evidence for a coat when inked. Remember that each weight measures
the score of an inked pixel *relative* to a blank one. A torso pixel is
inked in roughly 99% of pullovers and more than 99.5% of coats, so seeing it
inked barely moves the needle—about $-0.01$ nats. The weight of $-1$ is
actually what the model adds in favor of pullover on the rare occasion when
a torso pixel is left blank. In practice, the decision is made along the
sides. Meanwhile, the single largest weight, about 3 nats, sits in a corner
that is inked in roughly twenty pullovers and zero coats, meaning its
magnitude is controlled largely by the Laplace pseudo-count rather than by
abundant data.

Before we critique the generative fit further, notice one genuine advantage
it holds over a discriminative model. If some pixels are missing at test
time, say hidden behind an occlusion, naive Bayes simply drops their factors
from the product. Under the generative model this is mathematically exact,
because marginalizing $p(x_i\mid y)$ over both values of an unobserved $x_i$
sums to $1$. Softmax regression has no corresponding marginalization rule
and must impute values for the missing pixels
(exercise [Missing pixels](#ex_mdl-naive-bayes-missing-pixels)).

#### Calibration <a id="calibration" name="calibration"></a>

The class scores do more than rank the ten classes. Exponentiating them
recovers the Bayes numerators, and normalizing recovers the denominator
$p(\mathbf x)$ we dropped earlier, so the model's posterior probabilities
are simply the softmax of its scores:

$$p(y\mid\mathbf x)=\frac{\exp s_y(\mathbf x)}{\sum_{y'}\exp s_{y'}(\mathbf x)}.$$

Every prediction therefore comes with a stated confidence, namely the
largest of these posterior probabilities. As in [Section 3.4](08_chapter_linear-classification.md#sec_classification),
a classifier is *calibrated* when its stated confidences match empirical
frequencies: among all predictions made with confidence $c$, a fraction $c$
should actually be correct. To test calibration, we group the test images
into confidence bins and compare the average claimed confidence with the
actual accuracy in each bin.

The *expected calibration error* (ECE) condenses this table into a single
number: the weighted average of the gap between claimed confidence and
achieved accuracy across bins, weighted by the fraction of test images in
each bin. Below we compute the softmax in its numerically stable form by
subtracting the largest score first ([Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization.md#subsec_mdl-stable-softmax)),
and we also print the median gap between the highest and second-highest
class scores.

<a id="mdl-naive-bayes-calibration-3" name="mdl-naive-bayes-calibration-3"></a>

```python
post = np.exp(s - s.max(axis=1, keepdims=True))      # softmax, stably
post /= post.sum(axis=1, keepdims=True)
c = post.max(axis=1)                                 # claimed confidence
print(f'mean confidence {c.mean():.3f}, accuracy {correct.mean():.3f}')
edges, ece = [0, 0.9, 0.99, 0.999, 1], 0
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (c > lo) & (c <= hi)
    ece += m.mean() * abs(c[m].mean() - correct[m].mean())
    print(f'({lo}, {hi}]: {m.sum():5d} images, claimed {c[m].mean():.3f}, '
          f'achieved {correct[m].mean():.3f}')
top2 = np.sort(s, axis=1)[:, -2:]
print(f'ECE {ece:.2f}, median top-two score gap '
      f'{np.median(top2[:, 1] - top2[:, 0]):.0f} nats')
```

The result is striking: on average, the model claims 99% confidence while
getting only 71% of its predictions right. Roughly 92% of all test images
land in the top bin, where the model claims certainty to three decimal
places yet is right only about 73% of the time. In the three lower bins, it
claims between 73% and 99.6% confidence while achieving only 35% to 42%
accuracy. Because every bin is overconfident, the expected calibration error
equals the gap between mean confidence and accuracy, about 0.29—compared
with under 0.03 for softmax regression in [Section 3.4](08_chapter_linear-classification.md#sec_classification). The
ranking of confidences still carries useful signal, since accuracy rises
from bin to bin, but the stated probabilities cannot be taken at face value.

The culprit is the same phenomenon we saw at the pullover hem: correlated
pixels are counted as independent pieces of evidence. The simplest version
of this failure is a single feature duplicated several times, and the
arithmetic takes three lines. Consider two classes with priors $\pi_0$ and
$\pi_1$ and a feature $x$ with likelihood ratio
$r(x)=p(x\mid y=1)/p(x\mid y=0)$. Suppose our dataset contains $k$ identical
copies of $x$. Because all $k$ copies always agree, they carry no more
information than a single copy, so the true log posterior odds are
$\log(\pi_1/\pi_0)+\log r(x)$. Naive Bayes, however, treats the copies as
conditionally independent, multiplies $k$ identical factors $p(x\mid y)$,
and reports

$$\log\frac{\pi_1}{\pi_0}+k\log r(x).$$

Duplicated evidence multiplies the log-odds by $k$. When the priors are
equal, multiplying the log-odds by a positive constant never flips its sign,
so naive Bayes predicts the exact same class for every $k$, yet it claims
posterior odds of $\bar r^k$ where $\bar r$ is right, with
$\bar r=\max(r,1/r)$. This is the second result in this section worth
remembering: the ranking survives, while the confidence collapses.

A concrete number makes the inflation vivid. Take a clue that is right 80%
of the time, with $p(x=1\mid y=1)=0.8$ and $p(x=1\mid y=0)=0.2$, so that
$r=4$ when the clue is active. A single copy gives the right confidence of
$0.80$. Storing two, three, four, and five copies pushes naive Bayes's
claimed confidence to $0.94$, $0.985$, $0.996$, and $0.999$, even though its
predictions are still right only 80% of the time. Duplicating the word
"free" in our two-word spam filter does the same thing: the odds of the
first message jump from $9$ to $\frac23\cdot4.5^2\cdot3=40.5$, raising its
stated spam probability to $0.976$.

Be careful not to overstate how safe the ranking is: the argument above
relies on equal priors, and that caveat matters. With prior odds
$\pi_1/\pi_0=1/5$ and $r=4$, a single copy gives posterior odds of $4/5$ and
correctly predicts class $0$; two copies give $16/5$ and flip the prediction
to class $1$. Repeated evidence can overwhelm a prior that a single
observation should not override. The ranking stays intact only when the
evidence already agrees with the prior or when one copy alone outweighs it.

On Fashion-MNIST, the 784 pixels are not literal copies of one another, but
large patches of them are tightly correlated. Our two hem pixels behaved
almost like one feature counted twice, and dozens of such correlated regions
pile up to create a median gap of about 60 nats between the highest and
second-highest class scores. Since $e^{-60}\approx10^{-26}$, the softmax
turns a 60-nat gap into a reported confidence of $1.000$. That naive Bayes
still ranks the classes usefully despite extreme overconfidence is a classic
property of the model (Domingos & Pazzani, 1997). Even so, the ranking is
not completely unscathed: correlated patches vary in size, so a broad region
of redundant pixels can easily outvote a smaller region carrying
independent information. This imbalance is a plausible explanation for the
twelve percentage points lost to softmax regression, which can down-weight
pixels that merely echo their neighbors, though our experiment alone does
not isolate that mechanism.

Overconfidence has a remarkably simple post-hoc repair, which we only name
here. Temperature scaling ([Section 3.4](08_chapter_linear-classification.md#sec_classification)) divides every class
score by a single scalar $T$ fitted on held-out validation data, leaving the
class rankings completely unchanged; for $k$ identical copies and equal
priors, setting $T=k$ recovers the exact posterior. Exercise
[Temperature scaling](#ex_mdl-naive-bayes-temperature-scaling) fits $T$ for our counted
model. Nor is overconfidence unique to naive Bayes: deep neural networks can
suffer from the same bias, though typically to a lesser degree and depending
on their architecture and training recipe
(Guo et al., 2017), so a reliability check is
good practice for any classifier whose probabilities will drive decisions.

One natural question remains open. With 6,000 images per class, the
discriminative fit won handily. With very few training examples, however,
the ranking often reverses: Ng & Jordan (2002) proved that naive Bayes
parameters converge after a number of examples logarithmic in the dimension
$d$, whereas logistic regression can require a number linear in $d$.
Exercise [Generative versus discriminative learning](#ex_mdl-naive-bayes-generative-vs-discriminative) explores
this crossover on pullovers and coats.

### Summary <a id="summary-11" name="summary-11"></a>

Bayes' rule turns a generative model of how each class produces its inputs
into a classifier, but estimating an unrestricted table of
$p(\mathbf x\mid y)$ over $10^{236}$ binary images is impossible. Assuming
conditional independence among features given the class reduces the model to
a single frequency per class and feature, smoothed by one Laplace
pseudo-count, so training reduces to counting. Because the log of the naive
Bayes numerator is affine in binary features, Bernoulli naive Bayes is a
linear classifier in the exact same model family as softmax regression.

On Fashion-MNIST, this counted classifier reaches about $71\%\pm0.9$
percentage points, twelve points below softmax regression fitted directly on
the same binary pixels. It reports an average confidence of 99%, because
correlated pixels are treated as independent evidence and duplicated
evidence multiplies the log-odds. That extreme overconfidence shows why
calibration should be checked whenever a classifier's probabilities are used
in practice.

### Exercises <a id="exercises-11" name="exercises-11"></a>

1. <a id="ex_mdl-naive-bayes-xor" name="ex_mdl-naive-bayes-xor"></a>**XOR and the naive assumption.** The four points $(0,0)$, $(0,1)$,
   $(1,0)$ and $(1,1)$ carry the labels $y=x_1\oplus x_2$, that is $0$, $1$,
   $1$ and $0$. Each point occurs once in the training set.
    1. Compute the maximum-likelihood estimates of $p(y)$ and
       $\theta_{iy}=p(x_i=1\mid y)$, and the class scores of all four
       points. Which predictions does the naive Bayes rule
       [Eq. 36.11.2](#eq_mdl-naive_bayes) make?
    1. Show that no choice of Bernoulli naive Bayes parameters classifies all
       four points correctly, using the affine form
       [Eq. 36.11.4](#eq_mdl-naive_bayes_affine) of the scores. Why can degenerate parameters
       $\theta_{iy}\in\{0,1\}$ not help? (Each class must give positive
       probability to its own two points.)
    1. Replace the two factors $p(x_1\mid y)\,p(x_2\mid y)$ by a joint table
       $p(x_1,x_2\mid y)$. In the language of Bayesian networks
       (Koller & Friedman, 2009), this adds the edge between $x_1$ and
       $x_2$ that the right panel of [Figure: Conditional-independence structures](#fig_mdl-naive-independence)
       shows. Estimate this model from the four points and show that it
       classifies them correctly. Why is its class score no longer affine in
       $\mathbf x$?
    1. Within one class, let $x_1$ and $x_2$ be independent fair bits and let
       $x_3=x_1\oplus x_2$. Show that every pair of the three features is
       independent. Compare the probability of each of the eight patterns
       with the product of the three marginals. Why can a check of all
       pairwise correlations within a class not confirm the assumption
       [Eq. 36.11.1](#eq_mdl-naive_assumption)?

1. <a id="ex_mdl-naive-bayes-discussion-after-eqref-eq" name="ex_mdl-naive-bayes-discussion-after-eqref-eq"></a>**Naive Bayes as logistic regression.** Consider two classes
   $y\in\{0,1\}$ with the prior $\pi_1=p(y=1)$ and the Bernoulli parameters
   $\theta_{iy}=p(x_i=1\mid y)$.
    1. Show that the naive Bayes posterior is
       $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$
       with $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ and
       $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$.
       Express $b$ through the $\theta_{iy}$ and $\pi_1$. Which sign does $w_i$
       have for a pixel that is inked more often in class $1$ than in class
       $0$?
    1. Show that, conversely, every pair $(\mathbf w,b)$ arises from some
       choice of $\theta_{iy}\in(0,1)$ and $\pi_1\in(0,1)$. Naive Bayes and
       logistic regression therefore define the same set of posteriors and
       differ in how they fit it.
    1. Suppose the two classes of the training set are linearly separable.
       How does the conditional likelihood of logistic regression change when
       a separating $(\mathbf w,b)$ is multiplied by a factor $t\to\infty$?
       What does this imply for the maximum-likelihood estimate of
       $(\mathbf w,b)$? Which $(\mathbf w,b)$ does naive Bayes with Laplace
       smoothing return on the same data?

1. <a id="ex_mdl-naive-bayes-gaussian-boundaries" name="ex_mdl-naive-bayes-gaussian-boundaries"></a>**Gaussian class-conditionals.** A single feature has
   $x\mid y=0\sim\mathcal N(0,1)$ and $x\mid y=1\sim\mathcal N(0,4)$, and both
   classes have prior $1/2$.
    1. Find the set of $x$ that the Bayes classifier assigns to class $1$.
       Why can no threshold on $x$ produce this set? Which transformed
       feature turns the boundary into a threshold?
    1. In $d$ dimensions, Gaussian naive Bayes with class-specific variances
       has the class score
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       Show that the boundary between two classes is a quadratic surface
       without cross terms $x_ix_j$.
    1. Two classes in two dimensions have equal priors and the
       class-conditionals $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ and
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$ with
       $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$
       for some $0<\rho<1$. Show that the difference of the two class scores
       is $2\rho x_1x_2/(1-\rho^2)$, so that the Bayes classifier assigns
       class $+$ exactly when $x_1x_2>0$, and that each single score also
       depends on $x_1^2+x_2^2$. The two classes have the same marginals, so
       Gaussian naive Bayes is at chance even with unlimited data. Under
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$,
       $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ (Sheppard's formula). Find
       the Bayes error as a function of $\rho$, and evaluate it for
       $\rho=0.1$ and $\rho=0.9$.

1. <a id="ex_mdl-naive-bayes-two-event-models" name="ex_mdl-naive-bayes-two-event-models"></a>**Two event models for text.** A vocabulary $V$ has the four words
   *goal*, *match*, *vote* and *poll*. The training set contains three
   sports documents, "goal goal match", "goal match match" and "match vote",
   and three politics documents, "vote poll poll", "vote vote match" and
   "poll vote". The multinomial model treats a document as a sequence of
   independent word draws from a class-specific distribution over $V$. The
   Bernoulli model records for each word of $V$ only whether it occurs in the
   document.
    1. Estimate both models with Laplace smoothing. For the multinomial
       model, add $1$ to each word count of a class and $|V|$ to the class's
       total count. For the Bernoulli model, estimate the probability that a
       word occurs by $(n_{iy}+1)/(n_y+2)$, where $n_{iy}$ counts the
       class-$y$ documents that contain word $i$.
    1. Classify the document "goal match poll poll" with both models. Which
       words drive each decision?
    1. Concatenate a document with itself $k$ times. How do the log posterior
       odds of the two models change? In real text, a word that has occurred
       once in a document tends to occur again (Church & Gale, 1995), a
       finding that exercise [Burstiness of word counts](#ex_mdl-distributions-word-burstiness)
       of [Section 36.3](#sec_mdl-distributions) reproduces. Which assumption of the
       multinomial model does this violate?

1. <a id="ex_mdl-naive-bayes-paired-comparison" name="ex_mdl-naive-bayes-paired-comparison"></a>[code] **Paired comparison.** The text compared naive Bayes with softmax
   regression by their accuracies, `pred` against `pred_sr`.
    1. Bootstrap the per-image difference in correctness, using the same
       resampled indices for both models, and report a 95% interval for the
       difference of the accuracies.
    1. Compare the width of this interval with that of the two marginal
       intervals and with the unpaired standard error
       $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. Compute the correlation of the two
       vectors of correctness, and use it to explain why pairing helps.
    1. Count the test images that both models get wrong, that only naive
       Bayes gets right, and that only softmax regression gets right. Which of
       these counts determine the difference of the accuracies? What would the
       table look like for a model that differs from naive Bayes only by
       correcting some of its errors?

1. <a id="ex_mdl-naive-bayes-duplicated-features" name="ex_mdl-naive-bayes-duplicated-features"></a>**Duplicated and correlated evidence.** Two classes have equal priors,
   and a binary feature has $p(x=1\mid y=1)=0.8$ and $p(x=1\mid y=0)=0.2$.
    1. A pipeline stores the feature $k$ times. Find the smallest $k$ for
       which naive Bayes claims at least 99.9% confidence for predictions that
       are right 80% of the time.
    1. Now store two copies that agree only partly: given $y$, the second
       copy equals the first with probability $q$ and is otherwise a fresh
       draw from the same class-conditional distribution. Show that both
       copies have the same marginal as $x$, so naive Bayes still claims
       $16/17\approx0.94$ when both copies are $1$. Show that the correct
       posterior is $r/(1+r)$ with $r=4(0.8+0.2q)/(0.2+0.8q)$, and evaluate it
       for $q\in\{1,0.75,0.5,0.25,0\}$. How does the over-count depend on the
       correlation of the copies?
    1. Show that dividing every class score by $T=k$ before the softmax
       restores the correct posterior in (a). Why are equal priors needed
       for this? (The prior term is divided by $k$ too.)

1. <a id="ex_mdl-naive-bayes-label-shift" name="ex_mdl-naive-bayes-label-shift"></a>[code] **Label shift.** Under label shift
   ([Section 3.6](08_chapter_linear-classification.md#sec_environment-and-distribution-shift)), the target prior
   $p_T(y)$ differs from the source prior $p_S(y)$, while
   $p(\mathbf x\mid y)$ stays the same.
    1. Show that the posterior under the target prior is
       $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$. Why
       does naive Bayes need no retraining to use it?
    1. Build a test set in which pullovers make up 90% of the images: all
       1,000 test pullovers and 111 images drawn at random from the other
       classes. Compare the accuracy of `pred` on it with that of the
       corrected rule of (a), with $p_T(\text{pullover})=0.9$ and
       $p_T(y)=1/90$ for every other class.
    1. The correction adds $\log 9\approx2.2$ nats to the pullover score and
       subtracts $2.2$ from the others. Compare this with the score gaps of
       the `#mdl-naive-bayes-calibration-3` cell and explain the size of the
       change you measured in (b).

1. <a id="ex_mdl-naive-bayes-temperature-scaling" name="ex_mdl-naive-bayes-temperature-scaling"></a>[code] **Temperature scaling.** ● Exercise
   [Duplicated and correlated evidence](#ex_mdl-naive-bayes-duplicated-features) shows that dividing the
   class scores by $T=k$ undoes a $k$-fold duplication of features. For
   Fashion-MNIST the effective duplication is unknown, and temperature
   scaling (Guo et al., 2017) fits $T$ on held-out data
   instead: the posterior becomes the softmax of $s_y(\mathbf x)/T$.
    1. Refit the model on the first $50{,}000$ training images, and choose
       $T$ by minimizing the average negative log-likelihood of the
       posterior on the remaining $10{,}000$. Why does $T$ not change the
       test accuracy?
    1. Apply the fitted $T$ to the scores of the same $50{,}000$-image model
       on the test set, and repeat the reliability table of the
       `#mdl-naive-bayes-calibration-3` cell with the bin edges $0$, $0.5$,
       $0.7$, $0.9$, $0.99$ and $1$. Compare the mean claimed confidence with
       the accuracy.
    1. In the setting of exercise
       [Duplicated and correlated evidence](#ex_mdl-naive-bayes-duplicated-features), show that the
       standard deviation of the score gap on real data is $\sqrt k$ times
       the standard deviation that the model predicts. Compute the square of
       this ratio for the pairs pullover/coat, t-shirt/shirt, and
       pullover/shirt, and compare it with the fitted $T$.
    1. Apply the prior correction of exercise
       [Label shift](#ex_mdl-naive-bayes-label-shift) to the temperature-scaled
       posterior, on the test set built there. Why does the corrected prior
       change many more predictions after temperature scaling?

1. <a id="ex_mdl-naive-bayes-missing-pixels" name="ex_mdl-naive-bayes-missing-pixels"></a>[code] **Missing pixels.** Hide a random half of the pixels of every test
   image with a Boolean mask `M` of the shape of `X_test` that is `True` for
   the visible pixels.
    1. Show that under the model, marginalizing a hidden pixel out of
       $p(\mathbf x\mid y)$ removes its factor, so that the score of the
       visible pixels is $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$.
       Implement it with two matrix products,
       `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`
       plus the log prior, and compare the accuracy with the 71% of the full
       images.
    1. Instead fill the hidden pixels with $0$, with $1$, or with the mean of
       the training images, and score with the affine form. Explain each
       accuracy from [Eq. 36.11.4](#eq_mdl-naive_bayes_affine); what does filling
       with $0$ add to the score of every class?
    1. Score softmax regression from the text on the images with hidden
       pixels set to $0$. Which operation does a discriminative model lack
       that the generative model used in (a)?

1. <a id="ex_mdl-naive-bayes-generative-vs-discriminative" name="ex_mdl-naive-bayes-generative-vs-discriminative"></a>[extended] **Generative versus discriminative learning.** ●●
   Ng & Jordan (2002) compare naive Bayes with logistic regression,
   which by exercise [Naive Bayes as logistic regression](#ex_mdl-naive-bayes-discussion-after-eqref-eq)
   fits the same family of posteriors by maximizing the conditional
   likelihood. They prove that the naive Bayes parameters approach their
   population values after a number of examples logarithmic in $d$. For
   logistic regression, the number of examples needed to approach its
   asymptotic error is at most linear in $d$, and in the worst case it is
   also at least linear in $d$. On many of their $15$ datasets, naive Bayes
   has the lower test error for small training sets and logistic regression
   for large ones.
    1. Let each class have at least $m$ training examples. Use Hoeffding's
       inequality ([Section 36.9](#sec_mdl-concentration-generalization)) and a union bound to show that
       all $2d$ unsmoothed estimates $\hat\theta_{iy}$ of a two-class model
       lie within $\varepsilon$ of their population values with probability
       at least $1-\delta$ when
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Evaluate the bound for $d=784$, $\varepsilon=0.05$ and $\delta=0.05$.
    1. A uniform bound on $|\hat\theta_{iy}-\theta_{iy}|$ does not by itself
       bound the change of the class scores. Why not, for the pixels with
       $\theta_{iy}$ close to $0$ or $1$, such as the corner pixel that
       carries the largest pullover-coat weight in the text? What must be
       assumed about the $\theta_{iy}$ for the scores to converge at the rate
       of the parameters?
    1. Restrict the data to pullovers and coats. For the total training-set
       sizes $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ and for all
       $12{,}000$ images, draw random training subsets that contain both
       classes, $20$ for each size up to $n=200$ and $5$ for each larger
       size. Fit naive Bayes with Laplace smoothing, and logistic regression
       without weight decay. For small $n$ the training data are linearly
       separable, and by exercise
       [Naive Bayes as logistic regression](#ex_mdl-naive-bayes-discussion-after-eqref-eq)c the logistic
       loss has no minimizer, so run a fixed number of full-batch gradient
       steps from zero initialization. Plot the average test errors of both
       classifiers against $n$ on a logarithmic axis with `d2l.plot`. In
       which range of $n$, if any, does naive Bayes have the lower error?
    1. Repeat (c) with synthetic data for which the naive assumption holds:
       draw balanced labels and sample each pixel independently from
       $\mathrm{Bernoulli}(\theta_{iy})$, with the $\theta_{iy}$ estimated
       from all training images of the two classes. How do the two learning
       curves and their asymptotic errors change?
    1. Theorem 4 of Ng & Jordan (2002) bounds the excess error of naive
       Bayes by the probability that the score gap of the population model
       falls near zero. Compare this probability for real pixels and for the
       synthetic data of (d), and explain how this comparison, together with
       the asymptotic errors of (c) and (d), accounts for the two pairs of
       learning curves.

[Discussions](https://d2l.discourse.group/t/1100)

## Further Reading <a id="sec_mdl-probability-statistics-further-reading" name="sec_mdl-probability-statistics-further-reading"></a>

The list at the end of this section collects books and courses that accompany
what this chapter teaches. First we turn to what the chapter leaves out.
Following the order of the chapter, each short entry begins from a limitation
of a method we covered and explains how the literature moves past it. Two of these ideas, conformal prediction and confidence
sequences, are immediately useful in practice, repairing the intervals and
tests of [Section 36.5](#sec_mdl-statistics) under the messy conditions of real
experiments. Others, such as the VC dimension, are chiefly of theoretical
interest, and some, like whether gradient noise is truly heavy-tailed, remain
actively debated. Nothing later in the book depends on this section, so treat
it as a map for exploring further.

### Probability Models <a id="probability-models" name="probability-models"></a>

We start with three extensions to our treatment of distributions: a subtle class
of distributions that slips between discrete and continuous, the limiting laws
for averages whose variance is infinite, and a classic quirk of the softmax
when options look alike.

#### Distributions Without Atoms or Densities <a id="distributions-without-atoms-or-densities" name="distributions-without-atoms-or-densities"></a>

In [Section 36.1](#sec_mdl-random_variables), we noted that a random variable with a
density has no point masses (atoms), and we treated every distribution as
discrete, continuous with a density, or a mixture of the two. Surprisingly,
the converse does not hold: having no atoms is not enough to guarantee a
density. To see why, build a random number in $[0, 1]$ in base $3$ using only
the digits $0$ and $2$, choosing each digit independently with a fair coin.
Its cumulative distribution function is continuous everywhere, so no single
point carries positive probability, yet all of its mass sits on the Cantor
set, whose total length is zero. No density function can integrate to $1$ over
a set of length zero.

The *Lebesgue decomposition* completes this classification: every probability
distribution on the real line is a mixture of a discrete part, a part with a
density, and a *singular continuous* part like the Cantor distribution. Having
a density corresponds precisely to being *absolutely continuous* with respect
to length, in which case the Radon--Nikodym theorem supplies the density.
Billingsley (1995) develops probability on this measure-theoretic
footing, where expectation becomes a single integral against the distribution
and the sums and integrals of our chapter appear simply as two special cases.

#### Heavy Tails and Stable Laws <a id="heavy-tails-and-stable-laws" name="heavy-tails-and-stable-laws"></a>

As [Section 36.1](#sec_mdl-random_variables) notes, the average of independent
Cauchy draws has the exact same Cauchy distribution, and exercise
[Averages of heavy tails](#ex_mdl-random-variables-heavy-tail-averages) shows that averages of
variables with power-law tails settle down far more slowly than the familiar
$1/\sqrt{n}$ rate. If they do not approach a Gaussian, what
do they converge to? When the tail $P(|X| > x)$ decays like $x^{-\alpha}$ with
$0 < \alpha < 2$, the variance is infinite, and properly centered sums scaled
by $n^{1/\alpha}$ rather than $\sqrt{n}$ converge to an *$\alpha$-stable* law.
The Cauchy distribution is the symmetric stable law with $\alpha = 1$, while
the Gaussian sits at the boundary $\alpha = 2$. Gnedenko & Kolmogorov (1954)
develop the classical theory of these limit laws.

In deep learning, heavy tails have attracted attention both in minibatch
gradient noise, which Simsekli et al. (2019) model as
$\alpha$-stable, and in the eigenvalue spectra of trained weight matrices
(Martin & Mahoney, 2021). Keep a grain of salt handy, though: every empirical
claim of this kind relies on estimating the tail index $\alpha$, and those
estimates can shift dramatically depending on how far out in the tail one
looks.

#### Choice Models and Irrelevant Alternatives <a id="choice-models-and-irrelevant-alternatives" name="choice-models-and-irrelevant-alternatives"></a>

In [Origins of the Softmax](#subsec_mdl-softmax-origins), we derived the softmax by adding
independent Gumbel noise to each option's score. A consequence of that
independence is that the odds ratio between any two choices,
$p_i / p_j = e^{z_i - z_j}$, ignores every other option on the menu. That
property breaks down as soon as two options are near-duplicates. Imagine a
commuter who splits evenly between driving a car and taking a red bus. If the
city adds an identical blue bus, the commuter should still drive half the time
and split the remaining half between the two buses. Under a softmax, however,
all three options receive probability $\tfrac{1}{3}$.

Allowing the noise of similar options to be correlated (as in a nested logit
model, or a probit model with correlated Gaussian noise) keeps the car's
probability near $\tfrac{1}{2}$, at the cost of losing closed-form choice
probabilities. McFadden (1974) derived the logit from Gumbel noise and
highlighted this restriction, known as Luce's *independence of irrelevant
alternatives*, as its central modeling limitation.

### Estimation and Testing <a id="estimation-and-testing" name="estimation-and-testing"></a>

The confidence intervals and hypothesis tests of [Section 36.5](#sec_mdl-statistics)
leaned on three conveniences: a Gaussian approximation, a known model for the
errors, or a sample size fixed before seeing the data. The three topics below
each show what happens when we give up one of those crutches.

#### Better Bootstrap Intervals <a id="better-bootstrap-intervals" name="better-bootstrap-intervals"></a>

The simple percentile bootstrap of [Section 36.5](#sec_mdl-statistics) inherits any
bias or skewness in the resampled estimates, so on small samples or skewed
statistics its actual coverage can fall noticeably short of its nominal level.
Two refinements fix most of the gap. The *studentized* bootstrap resamples the
self-normalized pivot $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$
rather than $\hat\theta^*$ itself, while the *BCa* (bias-corrected and
accelerated) interval shifts the percentile cutoffs to account for both bias
and the way the standard error varies with $\theta$. For one-sided intervals,
both refinements shrink the coverage error from order $1/\sqrt{n}$ down to
order $1/n$ (Hall, 1992). You rarely need them when reporting an accuracy
on thousands of test examples, but they pay off immediately on small
evaluation sets or ratios of error rates. DiCiccio & Efron (1996) give a
clear review of these methods.

#### Conformal Prediction <a id="conformal-prediction" name="conformal-prediction"></a>

A trained neural network hands us a point prediction, but it gives no
prediction interval with guaranteed coverage unless we are willing to assume a
parametric error model. *Split conformal prediction* sidesteps modeling
assumptions altogether. Using $n$ held-out calibration points, we score how
badly the model misses each one, for instance by the residual
$|y - f(\mathbf{x})|$. For a new input, we then return every label whose score
is at most the $\lceil(n+1)(1-\alpha)\rceil$-th smallest calibration score.

As long as the calibration and test points are exchangeable, the resulting
prediction set contains the true label with probability at least $1 - \alpha$,
for *any* model and *any* data distribution. The proof uses the same symmetry
behind the permutation test: under exchangeability, the rank of the test score
among all $n + 1$ scores is uniform. One caveat matters in practice: the
guarantee holds on average over inputs, not conditionally for each individual
input. Vovk et al. (2022) develop the full theory, and
Angelopoulos & Bates (2023) offer an accessible tutorial with code for
both classification and regression.

#### Confidence Sequences <a id="confidence-sequences" name="confidence-sequences"></a>

The $z$-test of [Section 36.5](#sec_mdl-statistics) assumes that you chose the sample
size $n$ before looking at a single outcome. If instead you peek at a running
experiment after every batch and stop the moment $p < 0.05$, a false alarm
becomes virtually certain if you watch long enough. Exercise
[Peeking at a running test](#ex_mdl-statistics-peeking) builds a Gaussian mixture martingale test
that stays valid no matter how often you check. *Confidence sequences* push
that idea to full intervals that hold simultaneously at every sample size $n$,
for any bounded or sub-Gaussian data rather than a single parametric model.
You pay for this freedom with wider intervals, though for the sharpest boundaries
the extra width grows remarkably slowly, only like $\sqrt{\log\log n}$.
Howard et al. (2021) construct these sequences from
nonnegative supermartingales, and Johari et al. (2017)
describe how always-valid $p$-values were deployed in a commercial A/B testing
platform.

### Computing with Posteriors <a id="computing-with-posteriors" name="computing-with-posteriors"></a>

In [Section 36.8](#sec_mdl-bayesian-computation), we worked with a single Markov
chain, the random-walk Metropolis algorithm, on a two-parameter posterior. Real
Bayesian models have thousands or millions of parameters, which calls for
sharper samplers and scalable approximations.

#### Gibbs Sampling and Hamiltonian Monte Carlo <a id="gibbs-sampling-and-hamiltonian-monte-carlo" name="gibbs-sampling-and-hamiltonian-monte-carlo"></a>

Random-walk Metropolis ([Markov Chain Monte Carlo](#sec_mdl-bayes-mcmc)) requires tuning a
proposal scale in every direction and inches forward by small diffusive steps.
When a posterior is high-dimensional or tightly correlated, the chain wastes
most of its time wandering back and forth. *Gibbs sampling* avoids proposal
tuning by updating one coordinate at a time from its exact conditional
distribution, so every move is accepted; the catch is that those conditionals
must be easy to sample, and strong correlations between coordinates still slow
it down (Geman & Geman, 1984).

*Hamiltonian Monte Carlo* takes a more physical approach: it treats
$-\log\tilde{p}$ as a potential energy, injects a random momentum, and uses
gradients to simulate the resulting trajectory for many steps. Because the
dynamics nearly conserve energy, a single proposal can glide far across the
posterior and still be accepted with high probability. Neal (2011)
gives a lucid introduction to the method and its tuning, and
Hoffman & Gelman (2014) automate the trajectory length with the No-U-Turn
Sampler, which became the default engine behind Stan.

#### Posteriors of Neural Networks <a id="posteriors-of-neural-networks" name="posteriors-of-neural-networks"></a>

Every algorithm in [Section 36.8](#sec_mdl-bayesian-computation) evaluates the full
log-joint across the entire dataset at every step, and the Laplace
approximation requires storing and inverting a $d \times d$ Hessian. Neither
is feasible for a neural network with millions of parameters and millions of
training examples. *Stochastic-gradient Langevin dynamics* adapts the
unadjusted Langevin update of exercise
[Langevin proposals](#ex_mdl-bayesian-computation-mala) by plugging in minibatch gradients
and a shrinking step size, trading away the Metropolis acceptance check for a
per-step cost identical to ordinary SGD (Welling & Teh, 2011). Laplace
approximations scale up in a different way, by keeping only the most
informative slice of the curvature: a Kronecker-factored block per layer, or
the Hessian of the last layer alone. Daxberger et al. (2021)
show that these lightweight approximations often match far costlier Bayesian
methods at a tiny fraction of the compute.

### Concentration and Learning Theory <a id="concentration-and-learning-theory" name="concentration-and-learning-theory"></a>

The first two topics below generalize the tools of
[Section 36.9](#sec_mdl-concentration-generalization) and
[Section 36.10](#sec_mdl-generalization-bounds) beyond simple averages and Rademacher
complexity. The last two take up the puzzle on which our theory sections
closed: how to prove guarantees for the specific solution an algorithm
actually finds, rather than for the worst function lurking in its hypothesis
class.

#### Bounded Differences and Lipschitz Functions <a id="bounded-differences-and-lipschitz-functions" name="bounded-differences-and-lipschitz-functions"></a>

The Chernoff method in [Section 36.9](#sec_mdl-concentration-generalization) relies
on having a sum of independent terms. Many quantities we care about, such as
the largest gap between true risk and empirical risk across a whole model
class, depend on independent inputs without being simple sums. *McDiarmid's
inequality* generalizes Hoeffding's bound to such functions: replace "each
term lies in an interval of length $c_i$" with "changing input $i$ alone moves
the function by at most $c_i$," and the very same tail bound
$e^{-2t^2/\sum_i c_i^2}$ still holds, proved by replacing the product of
moment generating functions with a martingale.

Gaussian vectors enjoy an even cleaner property: for a standard Gaussian
vector in any dimension $d$, every $L$-Lipschitz function $f$ obeys
$P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$. Because the Euclidean norm
is $1$-Lipschitz, its fluctuations around the thin shell stay order $1$ no
matter how large $d$ grows. Boucheron et al. (2013) give a
comprehensive treatment of both results and the machinery behind them.

#### VC Dimension and Covering Numbers <a id="vc-dimension-and-covering-numbers" name="vc-dimension-and-covering-numbers"></a>

In [Section 36.10](#sec_mdl-generalization-bounds), we controlled infinite hypothesis
classes through their Rademacher complexity. The classical alternative counts
how many distinct labelings a class can produce on a finite set of points.
Suppose a binary classifier family cannot realize all $2^{d+1}$ labelings of
any $d+1$ points (for example, linear halfspaces in $\mathbb{R}^m$ have
$d = m + 1$). Sauer's lemma then guarantees that the class produces at most
$(en/d)^d$ labelings on any $n \ge d$ points, and a union bound over those
labelings yields a generalization gap of order $\sqrt{d \log n / n}$, the
celebrated argument of Vapnik & Chervonenkis (1971). For real-valued
function classes, one instead covers the class at each resolution $\epsilon$
by finitely many representatives; a technique called *chaining* sums across
scales and shaves off the extra $\log n$ factor (Vershynin, 2018).

#### PAC-Bayes Bounds <a id="pac-bayes-bounds" name="pac-bayes-bounds"></a>

Every bound in [Section 36.10](#sec_mdl-generalization-bounds) guards against the
worst function in a hypothesis class fixed before seeing the data. A
*PAC-Bayes* bound shifts perspective: it evaluates a posterior distribution
$Q$ over functions chosen *after* observing the data, measured against a prior
$P$ fixed beforehand. The class complexity term is then replaced by
$D_{\textrm{KL}}(Q\|P)/n$ under a square root (McAllester, 1999). Even
if the full hypothesis class is enormous, a posterior that stays close to the
prior pays only a small complexity penalty. Building on this idea,
Dziugaite & Roy (2017) optimized a Gaussian posterior around the weights
found by SGD and produced nonvacuous generalization bounds on a binary MNIST
task for stochastic networks with far more parameters than training examples.

#### Algorithmic Stability <a id="algorithmic-stability" name="algorithmic-stability"></a>

The random-label experiment ([Random Labels](09_chapter_multilayer-perceptrons.md#subsec_random_labels)) makes clear that
the class of functions a neural network *can* represent is vastly larger than
the subset SGD actually visits on real data. *Algorithmic stability* bounds
the learning algorithm rather than the hypothesis class. If swapping out any
single training example shifts the loss of the learned model on any test point
by at most $\beta$, then the expected generalization gap is also of order
$\beta$, and McDiarmid's inequality lifts that expectation into a
high-probability bound (Bousquet & Elisseeff, 2002). For smooth, Lipschitz
convex losses, SGD is stable with $\beta$ proportional to the sum of its step
sizes divided by $n$, giving tighter guarantees when training takes fewer or
smaller steps (Hardt et al., 2016).

### Classifiers from Counts <a id="classifiers-from-counts" name="classifiers-from-counts"></a>

We close with two continuations of [Section 36.11](#sec_mdl-naive_bayes): repairing
miscalibrated probabilities when a single temperature is not enough, and using
a generative classifier to learn from unlabeled data, something a purely
discriminative fit cannot do directly.

#### Calibration Beyond One Temperature <a id="calibration-beyond-one-temperature" name="calibration-beyond-one-temperature"></a>

Temperature scaling (exercise
[Temperature scaling](#ex_mdl-naive-bayes-temperature-scaling)) works when a classifier's
scores are accurate up to a single multiplicative scale. When the distortion
is more complex, richer maps help. *Platt scaling* fits both a slope and an
offset inside a logistic curve mapping binary scores to probabilities
(Platt, 1999), while isotonic regression fits any nondecreasing function;
Zadrozny & Elkan (2002) applied isotonic regression to calibrate naive
Bayes and other classifiers. The trade-off is familiar: a more flexible
calibrator requires more held-out data to avoid overfitting, and for modern
deep networks a single temperature often works just as well
(Guo et al., 2017).

#### Semi-Supervised Naive Bayes <a id="semi-supervised-naive-bayes" name="semi-supervised-naive-bayes"></a>

In many real problems, labeled examples are expensive while unlabeled inputs
are plentiful. Because naive Bayes models how each class generates its
features, an unlabeled example fits naturally into the likelihood by treating
its missing class as a latent variable. The EM algorithm of
[Section 36.7](#sec_mdl-latent-em-elbo) then alternates between computing class
posteriors for the unlabeled examples and updating the word or pixel counts
using those posteriors as fractional labels.
Nigam et al. (2000) demonstrated substantial accuracy gains
in text classification when only a handful of documents were labeled, while
also warning that unlabeled data can hurt when the generative model fits the
data poorly.

### General Probability and Statistics Resources <a id="general-probability-and-statistics-resources" name="general-probability-and-statistics-resources"></a>

**Books**

- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/): an inviting introduction to random variables, expectation, conditioning, and the named distributions of [Section 36.1](#sec_mdl-random_variables) and [Section 36.3](#sec_mdl-distributions); a free PDF accompanies Harvard's Stat 110.
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): Chapter 6 offers a self-contained review of probability and distributions, including the exponential family of [Section 36.4](#sec_mdl-exponential-family).
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): a crisp, computer-scientist-friendly treatment of estimation, testing, confidence intervals, and the bootstrap, covering [Section 36.5](#sec_mdl-statistics) and [Section 36.6](#sec_mdl-maximum_likelihood); the companion page includes errata, code, and datasets.
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/): explores the bootstrap, large-scale testing, and the relationship between frequentist and Bayesian inference, complementing [Section 36.5](#sec_mdl-statistics).
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): covers the exponential family, mixture models and EM ([Section 36.7](#sec_mdl-latent-em-elbo)), and the Laplace and variational approximations of [Section 36.8](#sec_mdl-bayesian-computation); Microsoft Research provides a free PDF.
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html): develops machine learning through probability and decision theory, including MAP estimation ([Section 36.6](#sec_mdl-maximum_likelihood)) and generative classifiers ([Section 36.11](#sec_mdl-naive_bayes)), with a free draft and runnable notebooks.
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html): weaves inference together with information theory; its chapters on Laplace's method, Monte Carlo methods, and variational inference accompany [Section 36.8](#sec_mdl-bayesian-computation).
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): covers priors, posteriors, Markov chain Monte Carlo with its diagnostics, and practical Bayesian workflow for [Section 36.8](#sec_mdl-bayesian-computation); the third edition is available as a free PDF.
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): develops concentration inequalities, sub-Gaussian variables, and high-dimensional geometry, extending [Section 36.9](#sec_mdl-concentration-generalization).
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): derives uniform convergence, Rademacher complexity, and margin bounds as in [Section 36.10](#sec_mdl-generalization-bounds); the authors provide a free PDF.

**Courses and video lectures**

- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): provides lecture videos, problem sets, and more than 250 practice problems with solutions for [Section 36.1](#sec_mdl-random_variables) and [Section 36.3](#sec_mdl-distributions).
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube): contains the complete lecture series on probability, distributions, and conditioning.

**Tutorials and notes**

- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): reviews random variables, expectation, variance, Gaussian distributions, and multivariate probability for machine learning, serving as a concise companion to [Section 36.1](#sec_mdl-random_variables).

[Discussions](https://d2l.discourse.group/t/36864)
