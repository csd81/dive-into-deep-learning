# Probability and Statistical Learning — Part 6 of 9

Part 6 of 9 of [Probability and Statistical Learning](33_chapter_mdl-probability-statistics.md).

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

Earlier, [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) measured the error of estimators given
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
 = \mathop{\mathrm{argmax}}\_{\boldsymbol{\theta}}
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
[Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions) we called this number $p$; now that it is an
unknown to be estimated, we write $\theta$. Because the flips are independent,
their probabilities multiply, so a specific sequence with $n\_H$ heads and
$n\_T$ tails has probability

$$
P(X \mid \theta) = \theta^{n\_H}(1-\theta)^{n\_T}.
$$

<p align="right">(36.6.2)</p>

<a id="eq_mdl-coin-like" name="eq_mdl-coin-like"></a>

Viewed as a function of $\theta$, this expression is the likelihood. For our
thirteen-flip sequence HHHTHTTHHHHHT, with $n\_H=9$ heads and $n\_T=4$ tails, it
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
\frac{n\_H}{\theta} - \frac{n\_T}{1-\theta} = 0
\quad\Longrightarrow\quad
\hat\theta = \frac{n\_H}{n\_H+n\_T}.
$$

The MLE of a coin's bias is simply the observed frequency of heads, just as
intuition demands. Look closely at the derivative, however: encoding each flip
as $x\in\\{0,1\\}$ (with $x=1$ for heads and $x=0$ for tails), the derivative is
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
P(X\mid\boldsymbol{\theta}) = \prod\_{i=1}^n p(x\_i\mid\boldsymbol{\theta}),
$$

each lying in $[0,1]$. A billion factors near $1/2$ multiply to roughly
$(1/2)^{10^9}$, which underflows to zero in every floating-point format long
before we can compute a gradient.

Taking the logarithm turns that product into a sum that stays comfortably in
range:

$$
\log\\!\big((1/2)^{10^9}\big) = 10^9 \cdot \log(1/2) \approx -6.93\times10^{8}.
$$

Maximizing the likelihood is therefore equivalent to maximizing the
*log-likelihood* $\log P(X\mid\boldsymbol{\theta})$. Because optimization
routines are written to minimize losses rather than maximize objectives, we
flip the sign and define the **negative log-likelihood** (NLL):

$$
\ell(\boldsymbol{\theta}) = -\log P(X\mid\boldsymbol{\theta})
  = -\sum\_{i=1}^n \log p(x\_i\mid\boldsymbol{\theta}).
$$

<p align="right">(36.6.3)</p>

<a id="eq_mdl-nll" name="eq_mdl-nll"></a>

The NLL is a sum of one term per observation, measuring the surprise of the
model at each data point. For the coin it reads
$\ell(\theta) = -\big(n\_H\log\theta + n\_T\log(1-\theta)\big)$, and nothing
stops us from minimizing it by gradient descent as if no closed form existed.
Below, we run gradient descent on nearly nine million flips and compare the
result with $n\_H/(n\_H+n\_T)$.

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
([The Quadratic Model and the Condition Number](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-quadratic-model)). This is why minibatch losses throughout
this book average over examples rather than summing them.

Taking the logarithm also gives the gradient a clean additive form,

$$
\nabla\_{\boldsymbol{\theta}}\\, \ell(\boldsymbol{\theta})
  = -\sum\_{i=1}^n \frac{\nabla\_{\boldsymbol{\theta}}\\, p(x\_i\mid\boldsymbol{\theta})}{p(x\_i\mid\boldsymbol{\theta})},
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
examples. Let $\hat p\_{\textrm{data}}$ be the *empirical distribution* of the
sample: an outcome $x$ that appears $n\_x$ times among the $n$ observations
receives probability $\hat p\_{\textrm{data}}(x) = n\_x/n$, its observed
frequency. For our coin sequence, $\hat p\_{\textrm{data}}(\textrm{H}) = 9/13$
and $\hat p\_{\textrm{data}}(\textrm{T}) = 4/13$.

We now regroup the sum over data points into a sum over *distinct outcomes*,
pooling all observations with $x\_i = x$. On the coin, the nine heads pool
into nine copies of $\log p\_{\boldsymbol{\theta}}(\textrm{H})$, so heads
enters the average with weight $9/13$ and tails with weight $4/13$. In
general,

$$
\begin{aligned}
\frac{1}{n}\\,\ell(\boldsymbol{\theta})
  &= -\frac{1}{n}\sum\_{i=1}^n \log p\_{\boldsymbol{\theta}}(x\_i)
  = -\sum\_{x} \frac{n\_x}{n}\\,\log p\_{\boldsymbol{\theta}}(x) \\
  &= -\sum\_{x} \hat p\_{\textrm{data}}(x)\\,\log p\_{\boldsymbol{\theta}}(x)
  = \textrm{CE}\\!\left(\hat p\_{\textrm{data}},\\, p\_{\boldsymbol{\theta}}\right).
\end{aligned}
$$

The right-hand side is the *cross-entropy* from the empirical distribution to
the model, $\textrm{CE}(p,q)=-\sum\_x p(x)\log q(x)$. Because scaling by the
positive constant $1/n$ does not move the minimizer, maximum likelihood for
discrete outcomes is equivalent to minimizing cross-entropy. One line of
regrouping explains why a classification loss carries that name.

How low can this cross-entropy go? It splits cleanly into a piece fixed by
the data and a piece controlled by the model. Recall from
[Maximum Entropy](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-max-entropy-derivation) that the entropy of a distribution
$p$ on a finite set is $H(p) = -\sum\_x p(x)\log p(x)$, its average surprise.
The Kullback--Leibler (KL) divergence
$D\_{\textrm{KL}}(p\\,\\|\\,q) = \sum\_x p(x)\log\frac{p(x)}{q(x)}$ measures the
average extra surprise of using $q$ when $p$ holds
([Section 37.1](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#sec_mdl-information_theory) develops both in full). Throughout, we
use natural logarithms, so all three quantities are measured in *nats*. Adding
and subtracting $\sum\_x p(x)\log p(x)$ gives

$$
\textrm{CE}(p, q) = -\sum\_x p(x)\log q(x)
  = -\sum\_x p(x)\log p(x) + \sum\_x p(x)\log\frac{p(x)}{q(x)}
  = H(p) + D\_{\textrm{KL}}(p\\,\\|\\,q).
$$

Notice that the entropy depends on $p$ alone; only the KL divergence depends
on the model $q$. By Gibbs' inequality ([Maximum Entropy](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-max-entropy-derivation)), the
KL divergence is never negative and vanishes only when $q=p$.

Setting $p=\hat p\_{\textrm{data}}$ and $q=p\_{\boldsymbol{\theta}}$, we see
that the training loss can never drop below the entropy of the observed
frequencies, and it touches that floor only if the model family can reproduce
those frequencies exactly. All that training can reduce is the KL divergence
from the empirical frequencies to the model. For our coin, the floor is
$H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ nats. A fair-coin model has cross-entropy $\log 2 = 0.693$ nats,
leaving a KL gap of $0.076$ nats; a model with $\theta=0.9$ leaves a gap of
$0.164$ nats. Figure: Per-flip cross-entropy for the coin data ($9$ heads and $4$ tails) as… plots the entire curve.

![Per-flip cross-entropy for the coin data ($9$ heads and $4$ tails) as a function of the model bias $\theta$. The loss never falls below the entropy of the observed frequencies, $0.617$ nats (dashed line), touches that floor at the MLE $9/13$, and exceeds it at any other $\theta$ by the KL divergence from the data frequencies to the model (orange): $0.076$ nats at $\theta=1/2$ and $0.164$ nats at $\theta=0.9$.](img/mdl-prob-mle-kl.svg)

<a id="fig_mdl-mle-kl" name="fig_mdl-mle-kl"></a>

The same identity applies to a classifier. A classifier models
$p\_{\boldsymbol{\theta}}(y\mid\mathbf x)$, and its average NLL averages
$-\log p\_{\boldsymbol{\theta}}(y\_i\mid\mathbf x\_i)$ over the training set.
Grouping examples by their input recovers the cross-entropy decomposition at
each distinct input, with the empirical label frequencies at that input
playing the role of $\hat p\_{\textrm{data}}$ (Exercise
[The cross-entropy floor](#ex_mdl-maximum-likelihood-cross-entropy-floor)). For one-hot labels
and a softmax output, this average NLL is precisely the softmax cross-entropy
loss of [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax). In a typical data set, every training input
appears only once, so the empirical label distribution at each input is
one-hot and the training-loss floor is zero regardless of how noisy the labels
are. The irreducible floor that practitioners encounter appears on held-out
data, where the expected loss cannot fall below the conditional entropy of the
labels given the inputs ([The Irreducible Loss](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-irreducible-loss)).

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

For i.i.d. observations $x\_1,\ldots,x\_n$ with density
$p(x\mid\boldsymbol{\theta})$, the probability that every $X\_i$ falls in an
interval of width $\epsilon$ around $x\_i$ is, to first order in $\epsilon$,

$$
P\big(X\_i \in [x\_i, x\_i+\epsilon]\ \forall i \mid \boldsymbol{\theta}\big)
  \approx \epsilon^n \prod\_{i=1}^n p(x\_i\mid\boldsymbol{\theta}).
$$

Taking the negative logarithm gives

$$
-\log P\big(X\_i \in [x\_i, x\_i+\epsilon]\ \forall i\mid\boldsymbol{\theta}\big)
  \approx -n\log\epsilon - \sum\_{i} \log p(x\_i\mid\boldsymbol{\theta}).
$$

The tolerance $\epsilon$ enters only through the additive constant
$-n\log\epsilon$, which does not depend on $\boldsymbol{\theta}$. Requiring
four digits of precision or four hundred shifts that constant without moving
the minimizer, so we drop it and minimize
$-\sum\_i \log p(x\_i\mid\boldsymbol{\theta})$, just as in the discrete case.
Keep in mind that a density value is not itself a probability: only the
product $\epsilon\\, p(x\_i\mid\boldsymbol{\theta})$ approximates a probability,
so $p$ carries the inverse units of $x$ and can exceed $1$.

The population form of the cross-entropy identity carries over directly to
continuous data. The average negative log-density on the sample remains our
objective, and its expectation under the true data-generating density
$p\_\star$ is

$$
\begin{aligned}
\mathbb{E}\_{x\sim p\_\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  &= h(p\_\star) + D\_{\textrm{KL}}(p\_\star\\,\\|\\,p\_{\boldsymbol{\theta}}), \\
h(p\_\star) &= -\int p\_\star(x)\log p\_\star(x)\\,dx,
\end{aligned}
$$

by the same add-and-subtract argument with integrals replacing sums. Because
the *differential entropy* $h(p\_\star)$ does not depend on
$\boldsymbol{\theta}$, maximum likelihood at the population level still
minimizes a KL divergence. The finite-sample identity of the discrete case has
no continuous counterpart, since the empirical distribution of $n$ distinct
real numbers is not a density.

#### Gaussian Noise and Squared Error <a id="subsec_mdl-gaussian-mse" name="subsec_mdl-gaussian-mse"></a>

The standard regression loss emerges from the same principle as soon as we
specify a model for noise in the targets.
[Squared Loss and Gaussian Noise](07_chapter_linear-regression-01-linear-regression.md#subsec_normal_distribution_and_squared_loss) derived this connection
for linear regression, and nothing in that derivation relies on the model
being linear. Suppose each target equals the model's prediction plus Gaussian
noise of *fixed* variance, $y\_i \sim \mathcal{N}(\hat y\_i, \sigma^2)$ with
$\hat y\_i = f\_{\boldsymbol{\theta}}(\mathbf{x}\_i)$. Summing the negative
logarithm of the Gaussian density
$(2\pi\sigma^2)^{-1/2}\exp\\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ over $n$
independent examples gives

$$
-\log \prod\_{i=1}^n \mathcal{N}(y\_i;\\,\hat y\_i,\\,\sigma^2)
  = \frac{1}{2\sigma^2}\sum\_{i=1}^n (y\_i-\hat y\_i)^2 + \frac{n}{2}\log(2\pi\sigma^2).
$$

<p align="right">(36.6.4)</p>

<a id="eq_mdl-gaussian-nll" name="eq_mdl-gaussian-nll"></a>

Because the variance $\sigma^2$ is fixed, the second term is constant in
$\boldsymbol{\theta}$ and the leading factor $1/(2\sigma^2)$ is a positive
constant. Minimizing this NLL is therefore equivalent to minimizing
$\sum\_i (y\_i-\hat y\_i)^2$: squared-error regression is maximum likelihood
under the assumption of Gaussian residuals. The same recipe connects many
familiar losses, including the four listed below, to the NLL of a conditional
distribution $p(y\mid\mathbf x)$. Each row follows by taking the negative
logarithm of the distribution and dropping constants that do not depend on
$\boldsymbol{\theta}$.

| Noise model $p(y\mid\mathbf x)$ | Negative log-likelihood $-\log p(y\mid\mathbf x)$ | Deep-learning loss |
|----|----|----|
| Gaussian, fixed variance $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | mean squared error (MSE) |
| Bernoulli | $-\\,y\log\hat p - (1-y)\log(1-\hat p)$ | binary cross-entropy (BCE) |
| Categorical (one-hot $y$) | $-\sum\_k y\_k \log \hat p\_k$ | softmax cross-entropy |
| Laplace, fixed scale $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | mean absolute error (MAE) |

For all of these losses, choosing a loss function is choosing a noise model.
Not every useful loss arises this way, however: the hinge loss of support
vector machines has no normalizing constant independent of the model's output,
so it is not the NLL of any conditional distribution, even up to an additive
constant (Exercise [Losses that are not likelihoods](#ex_mdl-maximum-likelihood-losses-not-likelihoods)).

The choice of noise model matters the moment an outlier enters the data.
Suppose we fit a single constant $c$ to five sensor readings
$\\{1,2,3,4,100\\}$, where the last reading comes from a faulty sensor. Under
Gaussian noise we minimize $\tfrac12\sum\_i(y\_i-c)^2$, whose derivative
$-\sum\_i(y\_i-c)$ vanishes at the sample mean, $c=22$. Under Laplace noise we
minimize $\sum\_i\lvert y\_i-c\rvert$, a sum of V-shaped curves whose slope at
$c$ equals the number of readings below $c$ minus the number above. That slope
is negative to the left of the median and positive to the right, so the
minimum sits at the median, $c=3$. Had the fifth reading been $5$, both noise
models would have returned $3$. As Figure: Fitting a single constant $c$ to the readings $1, 2, 3, 4, 100$
illustrates, the faulty reading drags the Gaussian fit all the way to $22$
while leaving the Laplace fit untouched.

![Fitting a single constant $c$ to the readings $1, 2, 3, 4, 100$. (a) Per-example negative log-likelihood as a function of the residual: quadratic for Gaussian noise, V-shaped for Laplace noise. (b) The summed squared loss forms a parabola whose minimum, the mean $22$, is pulled far toward the outlier. (c) The summed absolute loss has a kink at every reading (black ticks) and reaches its minimum at the median $3$; every point pulls on $c$ with one unit of slope, no matter how far away it lies.](img/mdl-prob-mle-gauss-laplace.svg)

<a id="fig_mdl-mle-gauss-laplace" name="fig_mdl-mle-gauss-laplace"></a>

### Accuracy of the Maximum Likelihood Estimate <a id="subsec_mdl-mle-estimator-theory" name="subsec_mdl-mle-estimator-theory"></a>

We can now return to our opening question: how sure should we be about $9/13$?
For a sample proportion, [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) gave the standard error
$\sqrt{\hat\theta(1-\hat\theta)/n}$, which estimates the standard deviation of
$\hat\theta$ across repeated samples. In a general model, however, the MLE is
not a simple sample average, so we need a general way to read an error bar
directly off the loss. Two ingredients do the job: the per-example gradient we
met for the coin, and the curvature of the NLL.

#### The Score and Fisher Information <a id="the-score-and-fisher-information" name="the-score-and-fisher-information"></a>

The **score** of a single observation is the gradient of its log-probability
with respect to the parameters,

$$
s(x;\boldsymbol{\theta}) = \nabla\_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta}).
$$

This generalizes the coin's per-flip gradient to any probabilistic model, and
the equation $\sum\_i s(x\_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ is the
first-order optimality condition that locates the MLE.

A remarkable property of the score is that, at the true parameter, its
expected value is zero. To see why, differentiate the normalization condition
$\int p(x\mid\boldsymbol{\theta})\\,dx = 1$ under the integral sign:

$$
\begin{aligned}
\mathbf 0
  &= \nabla\_{\boldsymbol{\theta}} \int p(x\mid\boldsymbol{\theta})\\,dx
  = \int \nabla\_{\boldsymbol{\theta}}\\, p(x\mid\boldsymbol{\theta})\\,dx \\
  &= \int s(x;\boldsymbol{\theta})\\, p(x\mid\boldsymbol{\theta})\\,dx
  = \mathbb{E}\_{\boldsymbol{\theta}}\\!\big[\\,s(x;\boldsymbol{\theta})\\,\big],
\end{aligned}
$$

where the third equality uses the log-derivative identity
$\nabla\_{\boldsymbol{\theta}}\\, p = p\\,\nabla\_{\boldsymbol{\theta}} \log p = p\\,s$.
In words, averaged over data drawn from the model, the gradient of the
log-likelihood vanishes at the parameter that generated the data. Because the
score has mean zero, its covariance matrix equals its second moment. That
covariance is the **Fisher information** (Fisher, 1925),

$$
\begin{aligned}
I(\boldsymbol{\theta}) &= \textrm{Var}\_{\boldsymbol{\theta}}\\!\big[\\,s(x;\boldsymbol{\theta})\\,\big]
  = \mathbb{E}\_{\boldsymbol{\theta}}\\!\big[\\,s(x;\boldsymbol{\theta})\\,s(x;\boldsymbol{\theta})^\top\\,\big] \\
  &= -\\,\mathbb{E}\_{\boldsymbol{\theta}}\\!\big[\nabla^2\_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big].
\end{aligned}
$$

<p align="right">(36.6.5)</p>

<a id="eq_mdl-fisher" name="eq_mdl-fisher"></a>

The middle equality reflects the mean-zero property. The last equality is the
*information identity*: the variance of the score equals the expected
curvature of the NLL. It follows by differentiating
$\mathbb{E}\_{\boldsymbol{\theta}}[s]=\mathbf 0$ once more, again moving the
derivative inside the integral. The product rule splits the derivative into
two terms,

$$
\begin{aligned}
\mathbf 0
  &= \nabla\_{\boldsymbol{\theta}} \int s(x;\boldsymbol{\theta})\\,p(x\mid\boldsymbol{\theta})\\,dx \\
  &= \int \nabla^2\_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\\; p(x\mid\boldsymbol{\theta})\\,dx
  {} + \int s(x;\boldsymbol{\theta})\\,\big(\nabla\_{\boldsymbol{\theta}}\\, p(x\mid\boldsymbol{\theta})\big)^\top dx.
\end{aligned}
$$

Substituting $\nabla\_{\boldsymbol{\theta}}\\, p = p\\,s$ in the second integral
turns it into $\mathbb{E}\_{\boldsymbol{\theta}}[\\,s\\,s^\top]$, leaving

$$
\mathbb{E}\_{\boldsymbol{\theta}}\\!\big[\nabla^2\_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big]
  {} + \mathbb{E}\_{\boldsymbol{\theta}}\\!\big[\\,s\\,s^\top\\,\big] = \mathbf 0,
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
- its support, the set of $x$ with $p(x\mid\boldsymbol{\theta})\gt 0$, does not
  depend on $\boldsymbol{\theta}$;
- differentiation and integration may be interchanged (the tool of
  [Section 34.7](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-expectation-gradients)), which justifies the second
  equality in each derivation above and is the step a moving support would
  break;
- the true parameter lies in the interior of the parameter space;
- the Fisher information is finite and nonsingular.

Exercises [Symmetries of a ReLU network](#ex_mdl-maximum-likelihood-relu-symmetries) and
[Exercise: A support that moves](#ex_mdl-maximum-likelihood-moving-support) show concretely what breaks
when the Fisher information is singular or when the support moves with the
parameter.

Let us compute $I(\theta)$ on three models of increasing richness. First, for
the coin, a single flip $x\in\\{0,1\\}$ has log-likelihood
$\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, so its score and
second derivative are

$$
s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta},
\qquad
\frac{d}{d\theta}\\, s(x;\theta) = -\frac{x}{\theta^2} - \frac{1-x}{(1-\theta)^2}.
$$

Taking $-\mathbb{E}[\\,\cdot\\,]$ with $\mathbb{E}[x]=\theta$ gives the per-flip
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
$I(\mu,\sigma)=\mathrm{diag}(1/\sigma^2,\\,2/\sigma^2)$. The NLL curves
twice as sharply in $\sigma$ as in $\mu$, meaning the data pin down the scale
more tightly than the mean. Figure: Negative log-likelihood of a Gaussian's parameters $(\mu,\sigma)$ for… shows this bowl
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
[Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables) showed, its mean does not exist. Writing
$u = x-\theta$, the score is $s = 2u/(1+u^2)$ and its derivative is
$\partial\_\theta s = -2(1-u^2)/(1+u^2)^2$. We can find the Fisher information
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

Thus $\hat\theta = 0.69 \pm 0.13$. The approximate $95\\%$ confidence interval
$\hat\theta\pm1.96\\,\widehat{\textrm{se}}=[0.44,\\,0.94]$ comfortably contains
$1/2$, so thirteen flips cannot distinguish this coin from a fair one. Pinning
$\theta$ down to $\pm0.05$ at $95\\%$ confidence would require roughly
$1.96^2\\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$
flips.

Crucially, the exact same number comes straight out of the loss itself. The
second derivative of the coin's NLL evaluated at $\hat\theta$ is

$$
\ell''(\hat\theta) = \frac{n\_H}{\hat\theta^2} + \frac{n\_T}{(1-\hat\theta)^2}
  = \frac{9}{(9/13)^2} + \frac{4}{(4/13)^2} = 61.0,
$$

and $1/\sqrt{61.0} = 0.128$. For the coin, this agreement is exact: since
$n\_H=n\hat\theta$ and $n\_T=n(1-\hat\theta)$, the observed curvature equals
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
earlier sections do the work. From [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) we use
consistency ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$)
and the weak law of large numbers. From
[Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions) we use the central limit theorem, which states
that a sum of $n$ i.i.d. mean-zero terms with variance $v$, divided by
$\sqrt n$, converges in distribution ($\xrightarrow{d}$) to $\mathcal N(0,v)$.

The cross-entropy identity of [Cross-Entropy and the Entropy Floor](#subsec_mdl-nll-crossentropy) explains
why the MLE approaches the true parameter. Suppose the data are drawn from the
model with true parameter $\boldsymbol{\theta}^\star$. Because the average NLL
is an average of i.i.d. terms, the law of large numbers implies that it
converges to the population NLL,

$$
\mathbb{E}\_{\boldsymbol{\theta}^\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  = H(p\_{\boldsymbol{\theta}^\star})
  {} + D\_{\textrm{KL}}\big(p\_{\boldsymbol{\theta}^\star}\\,\\|\\,p\_{\boldsymbol{\theta}}\big),
$$

with differential entropy $h$ replacing $H$ for continuous densities
([Densities](#subsec_mdl-mle-densities)). By Gibbs' inequality
([Maximum Entropy](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-max-entropy-derivation)), this objective attains its minimum where the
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
$p\_{\boldsymbol{\theta}^\star}$; the model is identifiable; the population
optimum is well separated, so no $\boldsymbol{\theta}$ far from
$\boldsymbol{\theta}^\star$ comes arbitrarily close to the optimal value (on a
compact parameter set with a continuous objective, uniqueness suffices); and
the average NLL converges to the population NLL uniformly in
$\boldsymbol{\theta}$. Uniformity is the subtle requirement that is easy to
overlook: the law of large numbers guarantees convergence at each fixed
$\boldsymbol{\theta}$, and pointwise convergence alone does not force the
minimizers to converge. For the coin, of course, no theorem is needed:
$\hat\theta = n\_H/n\to\theta^\star$ directly by the law of large numbers.

Consistency tells us where $\hat{\boldsymbol{\theta}}$ lands. To get an error
bar, we need the size and shape of its fluctuations around
$\boldsymbol{\theta}^\star$. For a scalar parameter $\theta$, the derivation
takes three short steps, and its one clever idea is to Taylor-expand the
first-order optimality condition rather than the NLL itself. Write
$S\_n(\theta)=\sum\_i s(x\_i;\theta)$ for the total score.

**I.** By definition, the MLE solves $S\_n(\hat\theta)=0$. Expanding
$S\_n(\hat\theta)$ to first order around $\theta^\star$ gives

$$
0 = S\_n(\hat\theta) \approx S\_n(\theta^\star) + S\_n'(\theta^\star)\\,(\hat\theta-\theta^\star).
$$

**II.** Solving for the estimation error and multiplying by $\sqrt n$ writes
it as a ratio of two averages,

$$
\sqrt n\\,(\hat\theta-\theta^\star) \approx
\frac{S\_n(\theta^\star)/\sqrt n}{-S\_n'(\theta^\star)/n}.
$$

**III.** The numerator is a sum of $n$ i.i.d. scores, each with mean zero and
variance $I(\theta^\star)$, divided by $\sqrt n$; by the central limit theorem
it converges in distribution to $\mathcal N\big(0, I(\theta^\star)\big)$. The
denominator is the average of $n$ i.i.d. terms
$-\partial\_\theta s(x\_i;\theta^\star)$ whose expectation is $I(\theta^\star)$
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

**Proposition (asymptotic normality).** Under the regularity conditions, the
conditions for consistency above, and a bound
$\lVert\nabla^2\_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$
with $\mathbb{E}\_{\boldsymbol{\theta}^\star}[M(x)]\lt \infty$ for all
$\boldsymbol{\theta}$ near $\boldsymbol{\theta}^\star$,

$$
\sqrt{n}\\,\big(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\big)
  \\;\xrightarrow{d}\\; \mathcal{N}\\!\big(\mathbf{0},\\; I(\boldsymbol{\theta}^\star)^{-1}\big)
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
likelihood equation $\sum\_i 2u\_i/(1+u\_i^2)=0$ has no closed-form solution, so
we solve it numerically with **Fisher scoring**, which is Newton's method with
the expected curvature $nI=n/2$ substituted for the observed curvature:

$$
\theta \leftarrow \theta + \frac{S\_n(\theta)}{nI} = \theta + \frac{2}{n}\\,S\_n(\theta).
$$

Replacing the observed curvature by $nI$ is more than a convenience: the
expected curvature is always positive, whereas the observed curvature of a
Cauchy NLL can turn negative away from the minimum, causing a plain Newton
step to head uphill. We initialize each run at the sample median, which is
already close to the solution, and fit $4{,}000$ data sets of $n=100$
observations at $\theta^\star=0$ using ten scoring steps each. If the
asymptotic approximation is already accurate at $n=100$, the histogram of
$\sqrt n\\,\hat\theta$ should match $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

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
runs, the standard deviation of $\sqrt n\\,\hat\theta$ lands between roughly
$1.40$ and $1.47$, close to the asymptotic limit $\sqrt2\approx 1.41$; at
$n=100$ the variance still sits a few percent above its limiting value.

#### The Cramér--Rao Bound <a id="subsec_mdl-cramer-rao" name="subsec_mdl-cramer-rao"></a>

Is a variance of $1/(nI)$ good, or could a cleverer estimator beat it? As it
turns out, the Fisher information also sets a hard floor that no estimator
which is right on average can break through. Recall from
[Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) that an estimator $\tilde\theta$ is *unbiased* if
$\mathbb{E}\_\theta[\tilde\theta]=\theta$ for every $\theta$.

**Proposition (Cramér--Rao bound).** Under the regularity conditions, any
unbiased estimator $\tilde\theta$ of a scalar parameter from $n$ i.i.d.
observations satisfies

$$
\textrm{Var}\big(\tilde\theta\big) \\;\ge\\; \frac{1}{n\\,I(\theta)}
$$

<p align="right">(36.6.8)</p>

<a id="eq_mdl-cramer-rao" name="eq_mdl-cramer-rao"></a>

(Cramer, 1946; Radhakrishna-Rao, 1945). In other words, no unbiased
estimator can be more precise than the curvature of the likelihood permits.
The proof takes just three lines, and its single idea is to correlate the
estimator with the score.

**Proof.** Let $S\_n=\partial\_\theta\log P(X\mid\theta)$ be the score of the
entire data set, a sum of $n$ independent per-example scores; it has mean zero
and variance $nI(\theta)$. Unbiasedness states that
$\int\tilde\theta(X)\\,P(X\mid\theta)\\,dX=\theta$. Differentiating both sides
under the integral sign and substituting $\partial\_\theta P = P\\,S\_n$ yields

$$
1 = \int \tilde\theta(X)\\,S\_n\\,P(X\mid\theta)\\,dX
  = \mathbb{E}\big[\tilde\theta\\,S\_n\big]
  = \textrm{Cov}\big(\tilde\theta,\\,S\_n\big),
$$

where the last equality uses $\mathbb{E}[S\_n]=0$. Applying the
Cauchy--Schwarz inequality for covariances gives
$1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S\_n)=\textrm{Var}(\tilde\theta)\\,nI(\theta)$.
$\blacksquare$

Unbiasedness enters through the " $1$" on the left-hand side, while fixed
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
$n\_H/n$ is an unbiased sample mean with variance $\theta(1-\theta)/n = 1/(nI)$.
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
about $20\\%$ fewer observations. The sample mean, meanwhile, exhibits an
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
  factor $(n-1)/n$ ([Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)). The MLE is optimal in the
  limit, not unbiased at every $n$.
- *The boundary.* When a true parameter sits near the edge of its range, such
  as a coin with bias $0.95$, the Gaussian approximation needs far more data
  to become accurate: what governs it is the expected count of the rare
  outcome, not $n$ alone. On the boundary itself, the MLE may not even exist
  (Exercise [Boundaries: separable data and rare outcomes](#ex_mdl-maximum-likelihood-small-samples-boundary)).
- *A support that moves with the parameter.* For the uniform distribution on
  $[0,\theta]$, the MLE is $\max\_i x\_i$. Its error shrinks at rate $1/n$
  rather than $1/\sqrt n$, and an unbiased rescaling beats the Cramér--Rao
  floor (Exercise [A support that moves](#ex_mdl-maximum-likelihood-moving-support)).
- *Singular information.* The rescaling symmetry of a ReLU network gives the
  Fisher matrix $I$ a null vector, so $I^{-1}$ does not exist (Exercise
  [Symmetries of a ReLU network](#ex_mdl-maximum-likelihood-relu-symmetries)).

*Misspecification.* When no member $p\_{\boldsymbol{\theta}}$ of the model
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
([Section 37.3](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-divergences-distances)), and as the preconditioner used by
natural-gradient optimization ([Section 35.5](32_chapter_mdl-optimization-05-adaptive-methods.md#sec_mdl-adaptive-stochastic-methods)).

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
  = \frac{P(X\mid\boldsymbol{\theta})\\,p(\boldsymbol{\theta})}{P(X)},
\qquad
P(X) = \int P(X\mid\boldsymbol{\theta})\\,p(\boldsymbol{\theta})\\,d\boldsymbol{\theta}.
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
\hat{\boldsymbol{\theta}}\_{\textrm{MAP}}
  &= \mathop{\mathrm{argmax}}\_{\boldsymbol{\theta}}\\, P(X\mid\boldsymbol{\theta})\\,p(\boldsymbol{\theta}) \\
  &= \mathop{\mathrm{argmin}}\_{\boldsymbol{\theta}}\\,
    \Big[\underbrace{-\textstyle\sum\_i \log p(x\_i\mid\boldsymbol{\theta})}\_{\textrm{data fit (NLL)}}
       \\;\underbrace{-\log p(\boldsymbol{\theta})}\_{\textrm{penalty}}\Big].
\end{aligned}
$$

<p align="right">(36.6.10)</p>

<a id="eq_mdl-map" name="eq_mdl-map"></a>

MAP estimation therefore minimizes the familiar NLL plus an additive penalty,
the negative log-prior. A prior that assigns low probability to extreme
parameter values penalizes them, playing the exact role of a regularizer. For
HHH, a prior equivalent to adding one imaginary head and one imaginary tail
(the $\mathrm{Beta}(2,2)$ prior below) yields
$\hat\theta\_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. A subsequent tail then costs
$-\log(1/5)=1.6$ nats, a finite surprise rather than an infinite one.

#### Gaussian Prior and Weight Decay <a id="subsec_mdl-gaussian-prior-weight-decay" name="subsec_mdl-gaussian-prior-weight-decay"></a>

Weight decay, the standard regularizer in deep learning, is the MAP penalty of
a Gaussian prior. This holds for weight decay in its $L\_2$-penalty form;
the decoupled variant used with Adam ([Decoupled Weight Decay (AdamW)](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw)) is no longer
exactly a MAP penalty. [Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay) derived the correspondence
for linear regression; here we state it in the notation of this section for any model
with Gaussian target noise. Assume each parameter is a priori small and
independent, $\theta\_j \sim \mathcal{N}(0,\tau^2)$, where $\tau$ reflects the
typical magnitude we expect. The prior density is proportional to
$\exp\\!\big(-\lVert\boldsymbol{\theta}\rVert\_2^2/(2\tau^2)\big)$, so its
negative logarithm equals $\lVert\boldsymbol{\theta}\rVert\_2^2/(2\tau^2)$ up
to a constant. Combining this with the Gaussian NLL [Eq. 36.6.4](#eq_mdl-gaussian-nll),
the MAP objective [Eq. 36.6.10](#eq_mdl-map) becomes

$$
\hat{\boldsymbol{\theta}}\_{\textrm{MAP}}
  = \mathop{\mathrm{argmin}}\_{\boldsymbol{\theta}}\\;
    \frac{1}{2\sigma^2}\sum\_{i}(y\_i-\hat y\_i)^2
      {} + \frac{1}{2\tau^2}\lVert\boldsymbol{\theta}\rVert\_2^2 .
$$

Multiplying through by the positive constant $\sigma^2/n$ leaves the minimizer
unchanged and recovers the weight-decay objective of [Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay),

$$
\frac{1}{n}\sum\_{i=1}^n \frac12\big(y\_i-\hat y\_i\big)^2 + \frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert\_2^2,
\qquad \lambda = \frac{\sigma^2}{n\tau^2}.
$$

Leaving the bias $b$ unpenalized, as this book usually does, corresponds to a
flat prior on $b$. Notice that the penalty weight $\lambda$ in the averaged
loss shrinks as $1/n$: the prior matters most when data are scarce and fades
away as the sample grows. [Weight Decay and Norm Constraints](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-weight-decay-duality) interprets
the same penalty equivalently as a constraint on the norm of the weights.

Replacing the Gaussian prior with a *Laplace* prior
$p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert\_1/s}$ of
scale $s$ produces the $L\_1$ penalty $\lVert\boldsymbol{\theta}\rVert\_1/s$,
whose sharp kink at zero encourages exact zeros and thus sparse parameter
vectors. Figure: Maximum a posteriori balances data against prior illustrates this tug-of-war in one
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
the natural prior. A $\mathrm{Beta}(a,b)$ prior with $a,b\gt 0$ has density
proportional to $\theta^{a-1}(1-\theta)^{b-1}$. Multiplying by the coin
likelihood [Eq. 36.6.2](#eq_mdl-coin-like) simply adds the observed counts to the
exponents, so the posterior remains in the Beta family, the conjugate update
of [Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family):

$$
p(\theta\mid X) \\;\propto\\; \theta^{\\,n\_H + a - 1}\\,(1-\theta)^{\\,n\_T + b - 1}.
$$

This posterior has the exact functional form of a coin likelihood with
$n\_H+a-1$ heads and $n\_T+b-1$ tails. Whenever both exponents are positive,
maximizing it is identical to finding the coin's MLE: "head exponent over total
exponent":

$$
\hat\theta\_{\textrm{MAP}} \\;=\\; \frac{n\_H + a - 1}{n + a + b - 2},
\qquad n = n\_H + n\_T.
$$

<p align="right">(36.6.11)</p>

<a id="eq_mdl-beta-map" name="eq_mdl-beta-map"></a>

For the posterior mode, then, the prior acts as $a-1$ imaginary heads and
$b-1$ imaginary tails appended to the sample before taking the empirical
frequency. This matches the convention in [Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family):
$a$ and $b$ are the *pseudo-counts* of the posterior mean, whereas $a-1$ and
$b-1$ are those of the posterior mode. A $\mathrm{Beta}(2,2)$ prior adds one
imaginary flip of each outcome to the mode, shifting our $9/13\approx 0.692$
to $(9+1)/(13+2) = 2/3$ and HHH to $4/5$. A strong $\mathrm{Beta}(30,30)$
prior anchors the MAP estimate near $1/2$ until the observed flips outweigh
its $58$ imaginary ones.

These two summaries meet in a classic formula. Under the flat prior
$\mathrm{Beta}(1,1)$, the posterior mean is Laplace's rule of succession,
$(n\_H+1)/(n+2)$ (Laplace, 1814), widely known in count-based classifiers as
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
$\int p(x\mid\boldsymbol{\theta})\\,p(\boldsymbol{\theta}\mid X)\\,d\boldsymbol{\theta}$,
accounts for parameter uncertainty, whereas plugging in the mode discards it.
Because such integrals rarely have closed forms, approximating them is the
focus of [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation).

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
   $H(\hat p\_{\textrm{data}})+D\_{\textrm{KL}}(\hat p\_{\textrm{data}}\\,\\|\\,p\_{\boldsymbol{\theta}})$
   by [Cross-Entropy and the Entropy Floor](#subsec_mdl-nll-crossentropy), so it cannot fall below the
   empirical entropy.
    1. Evaluate this floor in nats for the coin sequence with $9$ heads and
       $4$ tails, and the KL gap of the fair-coin model $\theta=1/2$.
    1. A classifier models $p(y\mid\mathbf x)$ and can represent any
       distribution over labels separately for each distinct input. Show
       that its smallest achievable average NLL on a training set is the
       empirical conditional entropy
       $\sum\_{\mathbf x}\hat p\_{\textrm{data}}(\mathbf x)\\,H\big(\hat p\_{\textrm{data}}(\cdot\mid\mathbf x)\big)$.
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
       $\tfrac n2\log\big(\tfrac1n\sum\_i(y\_i-\hat y\_i)^2\big)$ plus a
       constant. Is the minimizer over $\boldsymbol{\theta}$ still the
       least-squares fit?
    1. A network outputs a mean $\hat y(\mathbf x)$ and a variance
       $\hat\sigma^2(\mathbf x)\gt 0$ for each input. Up to an additive
       constant, its NLL on the training set is

       $\displaystyle \sum\_{i=1}^n\Big[\frac{(y\_i-\hat y(\mathbf x\_i))^2}{2\hat\sigma^2(\mathbf x\_i)}+\frac12\log\hat\sigma^2(\mathbf x\_i)\Big].$

       Show that this objective is unbounded below if the network can fit
       one training point exactly while shrinking its variance. Which
       property of the Gaussian mixture likelihood in
       [Section 36.7](#sec_mdl-latent-em-elbo) has the same cause?
    1. Compute the gradient of example $i$'s term with respect to
       $\hat y(\mathbf x\_i)$. Suppose that the predicted variance tracks the
       squared residual, $\hat\sigma^2(\mathbf x\_i)\approx r\_i^2$ with
       $r\_i=y\_i-\hat y(\mathbf x\_i)$. How does the size of the gradient then
       depend on $|r\_i|$, and how does that compare with squared error? What
       does this weighting do to the fit of the mean in regions where the
       fit is currently poor (Seitzer et al., 2022)?

1. <a id="ex_mdl-maximum-likelihood-losses-not-likelihoods" name="ex_mdl-maximum-likelihood-losses-not-likelihoods"></a>**Losses that are not likelihoods.** Let $\phi(y,o)$ be a loss of a label
   $y$ and a model output $o$, and let $Z(o)=\sum\_y e^{-\phi(y,o)}$. If
   $Z(o)$ does not depend on $o$, then $e^{-\phi(y,o)}/Z$ is a conditional
   distribution of $y$ given $o$ whose NLL is $\phi$ plus a constant, so
   minimizing $\phi$ is maximum likelihood.
    1. For labels $y\in\\{-1,+1\\}$, show that the logistic loss
       $\phi(y,o)=\log(1+e^{-yo})$ has $Z(o)=1$, and identify the
       probability that the model assigns to $y=+1$.
    1. Compute $Z(o)$ for the hinge loss $\phi(y,o)=\max(0,1-yo)$ of support
       vector machines, separately for $|o|\le1$ and for $|o|\gt 1$. Conclude
       that the hinge loss is not the NLL, up to a constant, of any
       conditional distribution of $y$ given $o$. Which term must be added
       to the hinge loss to obtain the NLL of $e^{-\phi(y,o)}/Z(o)$, and how
       does that term behave as $|o|$ grows?
    1. For a real target $y$ and a prediction $\hat y$, take any loss of the
       residual, $\phi(y,\hat y)=\rho(y-\hat y)$ with
       $\int e^{-\rho(r)}\\,dr\lt \infty$, such as the Huber loss. Show that
       $Z(\hat y)=\int e^{-\rho(y-\hat y)}\\,dy$ does not depend on $\hat y$.
       Why is the condition of this problem automatic for such regression
       losses but restrictive for classification losses?

1. <a id="ex_mdl-maximum-likelihood-small-samples-boundary" name="ex_mdl-maximum-likelihood-small-samples-boundary"></a>[code] **Boundaries: separable data and rare outcomes.** Maximum
   likelihood misbehaves when the best parameter sits on the edge of its
   range.
    1. Two labeled points, $x=-1$ with $y=0$ and $x=+1$ with $y=1$, are fit by
       logistic regression $P(y=1\mid x)=\mathrm{sigmoid}(wx)$ without
       a bias. Show that the NLL is $2\log(1+e^{-w})$, that it decreases for
       every $w$ and tends to $0$, and that no finite $w$ attains it. Which
       coin sequence of the text has the same problem, and what does
       $w\to\infty$ predict for a new point at $x=0.1$?
    1. Add the prior $w\sim\mathcal N(0,\tau^2)$. Show that the MAP estimate
       solves $2\mathrm{sigmoid}(-w)=w/\tau^2$, and solve it
       numerically for $\tau=1$. Generalize: for any linearly separable data
       set the logistic NLL has infimum $0$ and no minimizer, and a Gaussian
       prior restores a finite MAP estimate.
    1. For the coin, the skewness of $\hat\theta=n\_H/n$ is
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
   $\theta=\mathrm{sigmoid}(\eta)$ and
   $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Keep the uniform prior
   $\mathrm{Beta}(1,1)$ on $\theta$ and the sequence with $9$ heads and $4$
   tails.
    1. Use the change-of-variables formula for densities,
       $p\_\eta(\eta)=p\_\theta(\theta)\\,\lvert d\theta/d\eta\rvert$ of
       [Section 36.2](33_chapter_mdl-probability-statistics-02-joint-distributions-and-transformations.md#sec_mdl-joint-distributions) to find the prior density of $\eta$
       that this belief implies. Show that it is the logistic density
       $e^{-\eta}/(1+e^{-\eta})^2$, the distribution of $\log\frac{U}{1-U}$ for a
       uniform $U$, and explain the result with inverse-transform sampling,
       without a calculation.
    1. Find the MAP estimate of $\eta$ and map it back to $\theta$. Compare
       it with the MAP estimate in the $\theta$ parameterization, with the
       MLE $\log\frac94$ of [Posterior Mode and Posterior Distribution](#subsec_mdl-map-vs-posterior), and with
       Laplace's rule of succession.
    1. Repeat (b) for a general prior $\mathrm{Beta}(a,b)$ and counts
       $n\_H,n\_T$. Which summary of the posterior over $\theta$ does the
       log-odds MAP estimate reproduce?
    1. The MLE is equivariant, so the MLE of $\theta^2$ is $\hat\theta^2$.
       Show that its bias is
       $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$,
       and evaluate it at $\theta=9/13$, $n=13$. Conclude that no estimator
       can be both equivariant under all smooth one-to-one
       reparameterizations and unbiased for all of them.

1. <a id="ex_mdl-maximum-likelihood-relu-symmetries" name="ex_mdl-maximum-likelihood-relu-symmetries"></a>**Symmetries of a ReLU network.** ● Consider the network
   $f\_{\boldsymbol{\theta}}(x)=\sum\_{j=1}^h a\_j\\,\mathrm{ReLU}(w\_jx)$ with a
   scalar input $x$ and parameters
   $\boldsymbol{\theta}=(a\_1,w\_1,\ldots,a\_h,w\_h)$, and the regression model
   $y\sim\mathcal N(f\_{\boldsymbol{\theta}}(x),\sigma^2)$ with fixed
   $\sigma^2$. Identifiability is defined
   in [Accuracy of the Maximum Likelihood Estimate](#subsec_mdl-mle-estimator-theory).
    1. Show that replacing $(a\_j,w\_j)$ by $(c\\,a\_j,\\,w\_j/c)$ for any $c\gt 0$
       leaves $f\_{\boldsymbol{\theta}}$ unchanged. How many distinct
       parameter vectors with the same function does permuting the hidden
       units produce when no two units coincide?
    1. Show from [Eq. 36.6.5](#eq_mdl-fisher) that the Fisher information of this
       model is
       $I(\boldsymbol{\theta})=\mathbb{E}\_x\big[\nabla\_{\boldsymbol{\theta}}f\_{\boldsymbol{\theta}}(x)\\,\nabla\_{\boldsymbol{\theta}}f\_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$.
       Differentiate the rescaling of (a) with respect to $c$ at $c=1$ to
       find a nonzero vector $\mathbf v$ with
       $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. Which hypothesis behind
       [Eq. 36.6.7](#eq_mdl-asymptotic-normality) fails?
    1. The Hessian entry of the mean squared error
       $\tfrac1n\sum\_i(y\_i-f\_{\boldsymbol{\theta}}(x\_i))^2$ with respect to
       $a\_j$ is $\tfrac2n\sum\_i\mathrm{ReLU}(w\_jx\_i)^2$. How does this entry
       change under the rescaling of (a)? Compute the entry for $w\_j$, and
       explain why for a ReLU unit it contains no residual term (away from
       the kinks $w\_jx\_i=0$). How does it change under the rescaling? What
       does this imply for measures of the flatness of a minimum that are
       based on Hessian eigenvalues (Dinh et al., 2017)?

1. <a id="ex_mdl-maximum-likelihood-moving-support" name="ex_mdl-maximum-likelihood-moving-support"></a>**A support that moves.** ● Let $x\_1,\ldots,x\_n$ be independent and
   uniform on $[0,\theta]$ with unknown $\theta\gt 0$. This model violates one
   of the regularity conditions of [Accuracy of the Maximum Likelihood Estimate](#subsec_mdl-mle-estimator-theory).
    1. Write the likelihood as a function of $\theta$ and show that the MLE
       is $\hat\theta=\max\_i x\_i$. Why does setting a derivative to zero not
       find it?
    1. Show that
       $P\big(n(\theta-\hat\theta)\gt t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$
       for $0\le t\le n\theta$, and find the limit as $n\to\infty$. At which
       rate in $n$ does the error shrink, and is the limit Gaussian?
    1. On the support, the score is $s(x;\theta)=-1/\theta$. Compute
       $\mathbb{E}\_\theta[s]$. Which step in the derivation of the mean-zero
       score fails (compare exercise
       [A moving support](31_chapter_mdl-calculus-04-integral-calculus.md#ex_mdl-integral-calculus-moving-support)
       of [Section 34.7](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-expectation-gradients))?
    1. The unbiased estimator $\tfrac{n+1}{n}\hat\theta$ has variance
       $\theta^2/(n(n+2))$. Compare it with the value
       $1/(n\\,\mathbb{E}\_\theta[s^2])$ that [Eq. 36.6.8](#eq_mdl-cramer-rao) would
       give as a floor. Which step of the proof of the bound fails here?

1. <a id="ex_mdl-maximum-likelihood-sandwich" name="ex_mdl-maximum-likelihood-sandwich"></a>[extended] **Misspecification and the sandwich.** ●● This problem carries
   out the heuristic derivation of asymptotic normality when the two forms of
   the Fisher information differ. When no member of the model family is the
   data-generating law, the MLE converges to the pseudo-true parameter
   $\boldsymbol{\theta}^\dagger$ that minimizes the population KL divergence
   ([Limits of the Theory](#subsec_mdl-mle-limits)), and its spread is no longer $I^{-1}/n$
   (White, 1982). Write
   $\mathbf A=-\mathbb{E}\big[\nabla^2\_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   and
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$,
   with expectations under the data-generating law.
    1. Expand the first-order condition
       $\sum\_i s(x\_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ to first order
       around $\boldsymbol{\theta}^\dagger$, and apply the central limit
       theorem to $\tfrac{1}{\sqrt n}\sum\_i s(x\_i;\boldsymbol{\theta}^\dagger)$
       to argue that

       $\displaystyle \sqrt n\\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$

       Why does $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$
       hold although the model is wrong? Show that the covariance reduces to
       the one in [Eq. 36.6.7](#eq_mdl-asymptotic-normality) when the model is
       correct.
    1. Fit a Poisson model with rate $\lambda$ to counts from a negative
       binomial distribution with mean $m$ and shape $\alpha$, whose variance
       is $m+m^2/\alpha$. Find $\hat\lambda$, $\lambda^\dagger$, $\mathbf A$,
       and $\mathbf B$. By which factor does the inverse Fisher information
       understate the variance of $\hat\lambda$?
    1. Fit the Poisson regression $\log\lambda(x)=w\_0+w\_1x$ with one feature
       by Newton's method, which for this model reads
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\mathrm{diag}(\lambda\_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$,
       with rows $(1, x\_i)$ in $\mathbf Z$ and $\lambda\_i=\lambda(x\_i)$. An
       observation is now a pair $(x\_i,y\_i)$, and
       $\log p(y\_i\mid x\_i,\mathbf w)$ takes the place of
       $\log p(x\mid\boldsymbol{\theta})$ in $\mathbf A$ and $\mathbf B$;
       estimate both by sample averages at the fitted $\hat{\mathbf w}$.
       Generate $2{,}000$ data sets of $n=500$ pairs with
       $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$,
       and negative-binomial counts with $\alpha=2$: draw a rate from the
       Gamma distribution with shape $\alpha$ and mean $\lambda(x)$, then a
       Poisson count with that rate. Compare three standard errors of
       $\hat w\_1$: from the inverse Fisher information, from the sandwich,
       and from the spread of $\hat w\_1$ across data sets. Which fraction of
       the nominal $95\\%$ intervals of the first two covers $w\_1=0.5$?
       Repeat with $\alpha=10^6$.
    1. Exercise [Poisson regression](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#ex_mdl-distributions-poisson-regression)c of
       [Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family) shows that the Poisson fit still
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
p(x, z\mid\boldsymbol{\theta}) = p(z\mid\boldsymbol{\theta})\\, p(x \mid z, \boldsymbol{\theta}),
$$

of which we observe only $x$. To compute the likelihood of what we actually
saw, we must sum out all possible values of the hidden variable (or integrate
them out when $z$ is continuous), giving the *marginal* likelihood:

$$
p(x\mid\boldsymbol{\theta}) = \sum\_{z} p(z\mid\boldsymbol{\theta})\\, p(x\mid z, \boldsymbol{\theta}).
$$

<p align="right">(36.7.1)</p>

<a id="eq_mdl-marginal-lik" name="eq_mdl-marginal-lik"></a>

In words, the model's probability for $x$ adds up every way the model could
have generated $x$, one term for each value of the hidden variable.

The canonical example is the **Gaussian mixture model** (GMM). Here the latent
variable $z \in \\{1,\ldots,K\\}$ selects component $k$ with mixing probability
$\pi\_k$, and the observation is then drawn from that component's Gaussian,
$x \mid z{=}k \sim \mathcal{N}(\mu\_k, \sigma\_k^2)$. Putting the $n$
observations together, the negative log-likelihood (NLL) is

$$
\ell(\boldsymbol{\theta})
  = -\sum\_{i=1}^n \log\Big(\sum\_{k=1}^K \pi\_k\\, \mathcal{N}(x\_i;\\, \mu\_k, \sigma\_k^2)\Big),
\qquad \boldsymbol{\theta} = (\pi\_k, \mu\_k, \sigma\_k)\_{k=1}^K.
$$

All the trouble comes from the sum sitting *inside* the logarithm. The
logarithm stops at the mixture and never reaches the individual Gaussian
densities, where it would otherwise cancel the exponential and leave a simple
quadratic. Compare this with the *complete-data* problem: if an oracle handed
us every label $z\_i$, the likelihood would separate cleanly by component, and
maximum likelihood would reduce to estimators we already know. Each mixing
weight $\pi\_k$ would simply be the fraction of points belonging to component
$k$, just like the coin-bias estimator $\hat\theta = n\_H/n$ in
[Section 36.6](#sec_mdl-maximum_likelihood), while $\mu\_k$ and $\sigma\_k^2$ would be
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

Rather than forcing a hard choice, Bayes' rule splits the point $27\\%$ to
$73\\%$ between the two components. Move the observation far to the right, say
to $x = 3$, and the posterior becomes $99.8\\%$ certain it belongs to the right
component; place it at the midpoint $x = 0$, and the split is an even
$50\\%$-- $50\\%$. The soft guess is confident where the data are clear and
appropriately undecided where the components overlap
(Figure: Soft assignment as a ratio of density heights, for two equally…).

![Soft assignment as a ratio of density heights, for two equally weighted components $\mathcal{N}(-1,1)$ and $\mathcal{N}(1,1)$. (a) At $x=0.5$ the densities have heights $h\_1$ and $h\_2$, and the left component receives the share $r\_1=h\_1/(h\_1+h\_2)=0.27$. (b) The two posterior probabilities $r\_1(x)$ and $r\_2(x)$: an even split at $x=0$, $0.27$ to $0.73$ at $x=0.5$, and $0.998$ for the right component at $x=3$.](img/mdl-prob-soft-resp.svg)

<a id="fig_mdl-prob-soft-resp" name="fig_mdl-prob-soft-resp"></a>

### The Evidence Lower Bound <a id="the-evidence-lower-bound" name="the-evidence-lower-bound"></a>

To turn this intuitive strategy into an algorithm with a mathematical
guarantee, we construct a lower bound on the log-likelihood in which the
logarithm moves back inside the sum. Let $q(z)$ be *any* probability
distribution over the latent variable, representing our soft guess. We
multiply and divide inside the marginal likelihood by $q(z)$ and apply
Jensen's inequality: because the logarithm is concave,
$\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$
([Jensen's Inequality](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-jensen)). This yields

$$
\log p(x\mid\boldsymbol{\theta})
  = \log \sum\_z q(z)\\, \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \\;\ge\\; \sum\_z q(z) \log \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \\;=:\\; \mathcal{L}(q, \boldsymbol{\theta}).
$$

<p align="right">(36.7.2)</p>

<a id="eq_mdl-elbo" name="eq_mdl-elbo"></a>

Here the sums run over all $z$ with $q(z) \gt  0$. If $q$ happens to put zero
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
  = \mathbb{E}\_{q}\big[\log p(x,z\mid\boldsymbol{\theta})\big] + H(q).
$$

The first term is the expected *complete-data* log-likelihood, our easy
objective averaged over the soft guess $q$. The second term is the entropy of
the guess, which does not depend on $\boldsymbol{\theta}$ at all. Even better,
we can measure the exact gap between the ELBO and the true log-likelihood: it
is a KL divergence, and both EM and variational inference rest on this single
identity.

**Proposition (the ELBO gap is a KL divergence).** For every
$\boldsymbol{\theta}$ and every distribution $q$ that puts no mass outside the
support of the posterior $p(z\mid x,\boldsymbol{\theta})$,

$$
\log p(x\mid\boldsymbol{\theta})
  = \mathcal{L}(q,\boldsymbol{\theta})
  {} + D\_{\textrm{KL}}\big(q(z)\\,\\|\\,p(z\mid x,\boldsymbol{\theta})\big).
$$

<p align="right">(36.7.3)</p>

<a id="eq_mdl-elbo-gap" name="eq_mdl-elbo-gap"></a>

Hence $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$,
with equality if and only if $q$ equals the posterior
$p(z\mid x,\boldsymbol{\theta})$.

**Proof.** Substitute Bayes' rule,
$p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$,
directly into the definition of the KL divergence:

$$
D\_{\textrm{KL}}\big(q \\,\\|\\, p(z\mid x,\boldsymbol{\theta})\big)
  = \mathbb{E}\_q\\!\left[\log \frac{q(z)\\, p(x\mid\boldsymbol{\theta})}{p(x,z\mid\boldsymbol{\theta})}\right]
  = \log p(x\mid\boldsymbol{\theta}) - \mathcal{L}(q,\boldsymbol{\theta}),
$$

where $\log p(x\mid\boldsymbol{\theta})$ pulls straight out of the expectation
because it does not depend on $z$. Rearranging gives
[Eq. 36.7.3](#eq_mdl-elbo-gap). By Gibbs' inequality
([Maximum Entropy](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-max-entropy-derivation)), the KL divergence is always nonnegative and
vanishes if and only if its two arguments match. $\blacksquare$

Let us check this identity on our concrete example $x = 0.5$ from the previous
subsection. There the true log-evidence is $\log p(x) = -1.42$. If we use the
undecided guess $q = (\tfrac{1}{2}, \tfrac{1}{2})$, the ELBO evaluates to
$-1.54$, and the missing $0.12$ nats are the exact KL divergence from
$(\tfrac{1}{2}, \tfrac{1}{2})$ to the posterior $(0.27, 0.73)$. In other
words, the bound falls short of the log-evidence by the mismatch between our
guess and the true posterior, and by nothing else. Figure: The evidence and its lower bound
illustrates how this lower bound behaves as $\boldsymbol{\theta}$ varies.

![The evidence and its lower bound. For a fixed guess $q$, the ELBO $\mathcal{L}(q,\theta)$ lies below the evidence $\log p(x\mid\theta)$ at every $\theta$, and the vertical gap between the curves is the KL divergence from $q$ to the posterior $p(z\mid x,\theta)$. In EM, the E-step sets $q$ to the posterior at the current iterate $\theta^{(t)}$, closing the gap so the bound touches the evidence there; the M-step then climbs the bound to its peak $\theta^{(t+1)}$. Because the bound touches the evidence at $\theta^{(t)}$ and never rises above it, the evidence at $\theta^{(t+1)}$ is guaranteed to be at least as high as at $\theta^{(t)}$.](img/mdl-prob-elbo.svg)

<a id="fig_mdl-prob-elbo" name="fig_mdl-prob-elbo"></a>

### Expectation--Maximization <a id="expectation-maximization" name="expectation-maximization"></a>

The ELBO identity turns our difficult optimization problem into **coordinate
ascent** on $\mathcal{L}(q, \boldsymbol{\theta})$: maximize with respect to
one argument while holding the other fixed, swap roles, and repeat. Given a
dataset $X = \\{x\_1,\ldots,x\_n\\}$ of independent observations, the bound
applies to each observation separately and sums across the dataset, with one
guess $q\_i$ per data point. The **expectation--maximization** (EM) algorithm
alternates between these two coordinates (Dempster et al., 1977):

* **E-step.** Hold $\boldsymbol{\theta}^{(t)}$ fixed and maximize over the
  guesses $q\_i$. By the equality condition in [Eq. 36.7.3](#eq_mdl-elbo-gap), the
  optimal choice for every point is its exact posterior,
  $q\_i^{(t)}(z) = p(z \mid x\_i, \boldsymbol{\theta}^{(t)})$. This drives every
  KL gap to zero and makes the bound *tight* at the current parameters:
  $\sum\_i \mathcal{L}(q\_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.
* **M-step.** Hold the guesses $q\_i^{(t)}$ fixed and maximize over the
  parameters $\boldsymbol{\theta}$:

  $\displaystyle \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}\_{\boldsymbol{\theta}} \sum\_i \mathbb{E}\_{q\_i^{(t)}}\big[\log p(x\_i, z\mid\boldsymbol{\theta})\big],$

  where the entropy terms $H(q\_i^{(t)})$ drop out because they do not depend
  on $\boldsymbol{\theta}$. We are back to the easy complete-data objective,
  with soft probabilities standing in for the missing oracle labels.

Why can we trust this alternating procedure? Because the geometry in
Figure: The evidence and its lower bound guarantees that every single step improves (or at
worst preserves) the true log-likelihood.

**Proposition (EM never decreases the likelihood).** Every EM iteration
satisfies $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.

**Proof.** Chain together three one-line facts:

$$
\log P(X\mid\boldsymbol{\theta}^{(t+1)})
  \\;\ge\\; \sum\_i \mathcal{L}\big(q\_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\big)
  \\;\ge\\; \sum\_i \mathcal{L}\big(q\_i^{(t)}, \boldsymbol{\theta}^{(t)}\big)
  \\;=\\; \log P(X\mid\boldsymbol{\theta}^{(t)}).
$$

The first inequality is the ELBO bound [Eq. 36.7.2](#eq_mdl-elbo) evaluated at the
new parameters, the second holds because the M-step maximizes the bound over
$\boldsymbol{\theta}$, and the final equality is the tightness secured by the
E-step. $\blacksquare$

For our Gaussian mixture model, both steps come out in closed form. The E-step
computes the **responsibilities**, the posterior probabilities that point $i$
was generated by component $k$, just as we did by hand for $x = 0.5$:

$$
r\_{ik} = \frac{\pi\_k\\, \mathcal{N}(x\_i;\\, \mu\_k, \sigma\_k^2)}
              {\sum\_{j} \pi\_j\\, \mathcal{N}(x\_i;\\, \mu\_j, \sigma\_j^2)}.
$$

The M-step then refits each component using responsibility-weighted counting
and averaging. Writing $n\_k = \sum\_i r\_{ik}$ for the effective number of
points assigned to component $k$, we obtain

$$
\pi\_k = \frac{n\_k}{n}, \qquad
\mu\_k = \frac{1}{n\_k}\sum\_{i} r\_{ik}\\, x\_i, \qquad
\sigma\_k^2 = \frac{1}{n\_k}\sum\_{i} r\_{ik}\\,(x\_i - \mu\_k)^2.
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
([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)): units that start equal receive equal
gradients and remain equal forever.

The third limitation is a quirk of continuous mixtures: the likelihood itself
is unbounded. Place the second component directly on top of the first data
point, $\mu\_2 = x\_1$, with weight $\pi\_2 = 1/n$ and standard deviation
$\epsilon$. Its density at $x\_1$ is $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$,
while the first component continues to cover the remaining $n - 1$ points,
giving

$$
\ell(\boldsymbol{\theta}) \le \log\big(n\sqrt{2\pi}\big) + \log\epsilon + \textrm{const},
$$

where the constant gathers the contribution of the other $n - 1$ points. As
$\epsilon \to 0$, the negative log-likelihood plunges to $-\infty$: the global
maximum-likelihood "solution" is simply an infinitely sharp spike perched on a
single data point (Figure: The degenerate maximum of a Gaussian mixture likelihood). Imposing a lower floor on the variances, or placing a prior
over them, eliminates these degenerate spikes. Once the set of parameters at
least as good as the starting point is compact, every limit point of EM is
guaranteed to be a stationary point of the regularized problem
(Wu, 1983).

![The degenerate maximum of a Gaussian mixture likelihood. The first component (blue) covers $n-1$ of the data points (dots). The second (orange) sits on the remaining point, $\mu\_2=x\_1$, with standard deviation $\sigma\_2=\epsilon$. As $\epsilon$ shrinks from $0.3$ to $0.1$ to $0.03$, its density at $x\_1$ grows like $1/\epsilon$, and the likelihood grows with it without bound.](img/mdl-prob-gmm-spikes.svg)

<a id="fig_mdl-prob-gmm-spikes" name="fig_mdl-prob-gmm-spikes"></a>

The fourth limitation is what leads beyond EM altogether. Our monotonicity
proof depended on plugging the *exact* posterior into the E-step; whenever we
must settle for an approximate E-step, that guarantee disappears. A
*variational autoencoder* (Kingma & Welling, 2014), for example, keeps the
very same ELBO objective but replaces the exact per-point posterior with an
encoder neural network $q\_{\boldsymbol{\phi}}(z\mid x)$ trained jointly with
the decoder, because a deep nonlinear generator has no closed-form posterior.
Instead of exact EM steps, it climbs the ELBO using stochastic gradients.

Here the bound outgrows the algorithm that introduced it. Nothing in the ELBO
requires the hidden variable $z$ to be a cluster label: if we put the model
parameters themselves in place of $z$, the posterior that the E-step asks for
is the posterior over parameters, the very object we were left wanting at the
end of [Section 36.6](#sec_mdl-maximum_likelihood). That posterior is rarely
available in closed form either, so [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation)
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
   $p(x\mid\pi)=\pi f\_0(x)+(1-\pi)f\_1(x)$ with known components
   $f\_0=\mathcal N(\cdot\\,;0,1)$ and $f\_1=\mathcal N(\cdot\\,;\Delta,1)$, in
   which only the mixing weight $\pi$ is unknown.
    1. Show that EM updates the weight by $\pi^{(t+1)}=M(\pi^{(t)})$ with
       $M(\pi)=\tfrac1n\sum\_i r\_i(\pi)$ and responsibilities
       $r\_i(\pi)=\pi f\_0(x\_i)/p(x\_i\mid\pi)$.
    1. Near a fixed point $\hat\pi=M(\hat\pi)$, each iteration multiplies the
       error by approximately $M'(\hat\pi)$. Define the observed information
       $I\_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum\_i\log p(x\_i\mid\pi)$ at
       $\hat\pi$, and the complete-data information
       $I\_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ that the labels would carry
       if they were observed (compare [Section 36.6](#sec_mdl-maximum_likelihood)). Show
       that

       $\displaystyle M'(\hat\pi)=1-\frac{I\_{\textrm{obs}}}{I\_{\textrm{com}}}.$

       Express both sides in terms of the responsibilities and use
       $\sum\_i r\_i(\hat\pi)=n\hat\pi$. Dempster et al. (1977)
       prove the general form of this result: the convergence rate of EM is
       governed by the fraction of information hidden by the latent variables.
    1. Draw $n=10{,}000$ points with $\pi=0.3$ for each
       $\Delta\in\\{0.5,1,2,4\\}$, run EM from $\pi^{(0)}=0.5$, and compare the
       measured ratio of successive errors against the prediction from (b).
       Taking $\hat\pi$ from a long run, how many iterations does each
       $\Delta$ need to bring the error below $10^{-6}$?
    1. What does the ratio $I\_{\textrm{obs}}/I\_{\textrm{com}}$ imply about the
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
    1. Write the responsibilities $r\_{ik}$ as a softmax of
       $-(x\_i-\mu\_k)^2/(2\sigma^2)$ over $k$. What quantity plays the role of
       the temperature? Show that as $\sigma^2\to0$, the responsibility of the
       nearest mean tends to $1$ whenever that nearest mean is unique.
    1. Show that the M-step [Eq. 36.7.4](#eq_mdl-gmm-mstep) then sets each mean to
       the average of the points assigned to it, and that the two steps
       together never increase $\sum\_i (x\_i-\mu\_{z\_i})^2$, where $z\_i$ is the
       component assigned to point $i$.
    1. In the symmetric start from the text, both means begin at the same
       point. What does K-means do from such a start, and what does this imply
       about how an implementation should break ties?

[Discussions](https://d2l.discourse.group/t/36881)

