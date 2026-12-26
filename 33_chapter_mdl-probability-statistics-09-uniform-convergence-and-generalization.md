# Probability and Statistical Learning — Part 9 of 9

Part 9 of 9 of [Probability and Statistical Learning](33_chapter_mdl-probability-statistics.md).

## Uniform Convergence and Generalization <a id="sec_mdl-generalization-bounds" name="sec_mdl-generalization-bounds"></a>

The previous section showed how to put an error bar on an average computed
from data. A classifier evaluated on 10,000 held-out images has a true error
within about 1.4 percentage points of its test error, with 95% confidence.
That guarantee rests on a condition that is easy to overlook: the classifier
must be fixed *before* the test images are drawn. In practice, we rarely work
that way. We train many configurations, inspect their validation scores, and
keep the best one. The score we report belongs to the winner of a contest,
and the winner is partly the configuration that got luckiest on the sample.

[Section 3.5](08_chapter_linear-classification-01-softmax-regression.md#chap_classification_generalization) introduced this problem together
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
revisit the double-descent experiment of [Double Descent](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_double_descent) in a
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
$S=\\{(\mathbf x\_1,y\_1),\ldots,(\mathbf x\_n,y\_n)\\}$ consists of $n$
independent draws from an unknown distribution, and a loss $\ell$ taking
values in $[0,1]$ scores each prediction, for instance the 0-1 loss, which is
$1$ for a mistake and $0$ otherwise.

The *empirical risk* of a function $f$ is its average loss on the sample,
$\hat R(f)=\frac1n\sum\_{i=1}^n\ell(f(\mathbf x\_i),y\_i)$, while its *risk* is
its expected loss on a fresh draw, $R(f)=\mathbb{E}[\ell(f(\mathbf x),y)]$.
(For the 0-1 loss, these are the empirical error $\epsilon\_\mathcal{S}(f)$
and population error $\epsilon(f)$ of the main text.) When $f$ is fixed
before $S$ is drawn, $\hat R(f)$ is an average of $n$ independent terms in
$[0,1]$ with mean $R(f)$. Hoeffding's inequality
([Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization)) therefore bounds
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

Figure: Expected histogram of the fraction of heads for 1,000 fair coins… makes the reason visible. Any individual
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
\sup\_{f\in\mathcal F}\ \bigl|\hat R(f) - R(f)\bigr|,
$$

is at most $t$. Then every function's empirical risk lies within $t$ of its
true risk, and in particular so does the function the learner picked. Bounds
on this supremum are called *uniform convergence* bounds
(Vapnik & Chervonenkis, 1971). Choosing after seeing the data becomes
safe once the guarantee holds for all candidates before the data arrive,
because whichever candidate we pick is already covered
(Figure: Uniform convergence).

![Uniform convergence. The empirical risk $\hat R(f)$ (orange) stays within $t$ of the true risk $R(f)$ (blue) for every function in the class at once. The learner picks the minimizer $\hat f$ of the empirical risk, which sits in a downward dip below the true risk. The band covers that function as well, so $R(\hat f)\le\hat R(\hat f)+t$.](img/mdl-prob-gen-uniform-sup.svg)

<a id="fig_mdl-gen-uniform-sup" name="fig_mdl-gen-uniform-sup"></a>

#### Finite Classes and the Union Bound <a id="subsec_mdl-finite-class" name="subsec_mdl-finite-class"></a>

The simplest setting is a finite list of candidates fixed in advance, such
as a pre-specified grid of hyperparameter configurations. For this case the
main text already stated the result in
[Section 3.5](08_chapter_linear-classification-01-softmax-regression.md#chap_classification_generalization), and its proof takes only
two lines. Hoeffding's inequality bounds the probability that a single fixed
$f$ deviates by $t$ or more by $2e^{-2nt^2}$. Applying the union bound
([Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization)) across all $|\mathcal F|$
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
[Section 3.5](08_chapter_linear-classification-01-softmax-regression.md#chap_classification_generalization)). Here we take a more direct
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
$\varepsilon\_1,\ldots,\varepsilon\_n$ be independent fair random signs, each
taking the value $+1$ or $-1$ with probability $\tfrac12$; these are called
*Rademacher variables*. For a given sign vector $\boldsymbol\varepsilon$, the
average $\frac1n\sum\_i\varepsilon\_if(\mathbf x\_i)$ measures how well $f$
correlates with those signs on the sample, and the supremum over $f\in\mathcal F$
measures the best correlation the class can achieve.

**Definition.** The *empirical Rademacher complexity* of a class
$\mathcal F$ of real-valued functions on the sample points
$S=(\mathbf x\_1,\ldots,\mathbf x\_n)$ is the expected best correlation the
class achieves with random signs,

$$
\widehat{\mathfrak R}\_S(\mathcal F)
 = \mathbb{E}\_{\boldsymbol\varepsilon}\\!\left[\\,
   \sup\_{f\in\mathcal F}\ \frac1n \sum\_{i=1}^n \varepsilon\_i\\, f(\mathbf x\_i)
 \right],
$$

<p align="right">(36.10.2)</p>

<a id="eq_mdl-rademacher" name="eq_mdl-rademacher"></a>

and its *Rademacher complexity*
$\mathfrak R\_n(\mathcal F)=\mathbb{E}\_S[\widehat{\mathfrak R}\_S(\mathcal F)]$
is the average of this quantity over random samples of size $n$.

A class that can match any sign pattern scores high, whereas a class with
little freedom scores near zero. The exact ceiling depends on the range of
the functions. If every $f\in\mathcal F$ takes values in $[-1,1]$, then
every correlation is at most $1$, and the class of *all* functions into
$[-1,1]$ achieves $1$ on distinct points by setting
$f(\mathbf x\_i)=\varepsilon\_i$ for every sign pattern. For a class taking
values in $[0,1]$, the maximum possible complexity is $\tfrac12$: the best
choice sets $f(\mathbf x\_i)=1$ wherever $\varepsilon\_i=+1$ and $0$
elsewhere, scoring the fraction of plus signs, which averages to $\tfrac12$.
An unbounded class, such as the linear functions we study shortly, has no
such ceiling: if it can interpolate every sign pattern on the sample, its
complexity is at least $1$, and can be larger still.

To get a feel for the numbers, consider the simplest nontrivial class: the
two constant functions $\\{+1,-1\\}$. Its best correlation with a sign vector
is $\max(\bar\varepsilon,-\bar\varepsilon)=|\bar\varepsilon|$, where
$\bar\varepsilon$ is the sample average of the signs. For $n=2$, the four
equally likely patterns $(+,+),(+,-),(-,+),(-,-)$ give
$|\bar\varepsilon|=1,0,0,1$, so $\widehat{\mathfrak R}\_S=\tfrac12$. For
$n=4$, the sum of the signs is $\pm4$ with probability $\tfrac2{16}$, $\pm2$
with probability $\tfrac8{16}$, and $0$ otherwise, giving
$\widehat{\mathfrak R}\_S=\tfrac38$. For large $n$, $\bar\varepsilon$ is
approximately normal with mean $0$ and variance $1/n$, so
$\widehat{\mathfrak R}\_S\approx\sqrt{2/(\pi n)}$; at $n=100$, the exact
value is $0.0796$ compared with $0.0798$ from the normal approximation. Even
a class with just two functions correlates with noise at rate $1/\sqrt n$,
simply because the average of $n$ random signs fluctuates at that scale. By
contrast, a singleton class $\\{f\\}$ has complexity $0$: with nothing to
choose from, $\mathbb{E}[\frac1n\sum\_i\varepsilon\_if(\mathbf x\_i)]=0$.

For a linear class, the best correlation has a clean geometric
interpretation, previewed in Figure: Rademacher complexity of a linear class for eight unit vectors in the…: it is the
length of a signed sum of the input vectors, divided by $n$. We prove this
shortly in [The Linear Class](#subsec_mdl-linear-class).

![Rademacher complexity of a linear class for eight unit vectors in the plane and the class of unit-norm linear functions. (a) For a single sign pattern, filled dots denote $+1$ and hollow dots $-1$. The best correlation is achieved by the unit weight vector $\mathbf w^\ast$ aligned with the signed sum $\mathbf s=\sum\_i\varepsilon\_i\mathbf x\_i$, and equals $\\|\mathbf s\\|/n=0.27$. (b) The exact distribution of the best correlation across all 256 sign patterns. Its mean, the empirical Rademacher complexity, is 0.316, compared with the bound $Br/\sqrt n=0.354$ proved in the text.](img/mdl-prob-gen-rademacher.svg)

<a id="fig_mdl-gen-rademacher" name="fig_mdl-gen-rademacher"></a>

A finite class taking values in $[-1,1]$ satisfies *Massart's lemma*,
$\widehat{\mathfrak R}\_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$ (exercise
[Massart's lemma and $\ell\_1$ balls](#ex_mdl-concentration-generalization-massart-l1)), so its complexity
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
\mathcal G=\bigl\lbrace (\mathbf x,y)\mapsto\ell(f(\mathbf x),y):f\in\mathcal F\bigr\rbrace ,
$$

whose functions take values in $[0,1]$. Writing $z=(\mathbf x,y)$ for a
labeled example, let $R(g)=\mathbb{E}[g(z)]$ and
$\hat R\_S(g)=\frac1n\sum\_ig(z\_i)$ for $g\in\mathcal G$. The risk of a
predictor is simply the risk of its corresponding loss function.

**Proposition (uniform convergence via Rademacher complexity)**
(Bartlett & Mendelson, 2002). *Let $S=(z\_1,\ldots,z\_n)$ be an i.i.d.
sample and let $\mathcal G$ be a class of functions taking values in
$[0,1]$. Then with probability at least $1-\delta$,*

$$
R(g) \le \hat R\_S(g) + 2\\,\mathfrak R\_n(\mathcal G)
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
$\mathbb{E}\_S\bigl[\sup\_g(R(g)-\hat R\_S(g))\bigr]\le2\mathfrak R\_n(\mathcal G)$,
in three steps; the high-probability statement follows from concentration.

I. *Ghost sample.* Introduce an independent copy
$S'=(z'\_1,\ldots,z'\_n)$ of the sample $S$, which serves purely as an
analytical device inside the proof. Because
$R(g)=\mathbb{E}\_{S'}[\hat R\_{S'}(g)]$, and because the supremum of an
expectation is always at most the expectation of the supremum, we obtain

$$
\mathbb{E}\_S\Bigl[\sup\_{g\in\mathcal G}\bigl(R(g)-\hat R\_S(g)\bigr)\Bigr]
 \le \mathbb{E}\_{S,S'}\Bigl[\sup\_{g\in\mathcal G}\ \frac1n\sum\_{i=1}^n
 \bigl(g(z'\_i)-g(z\_i)\bigr)\Bigr].
$$

<p align="right">(36.10.4)</p>

<a id="eq_mdl-symmetrization" name="eq_mdl-symmetrization"></a>

The unknown population risk has been replaced by the empirical risk on a
fresh sample.

II. *Sign swap.* Swapping $z\_i$ with $z'\_i$ leaves the joint distribution of
$(S,S')$ completely unchanged, since both points are independent draws from
the same distribution. Yet that swap negates the $i$-th difference
$g(z'\_i)-g(z\_i)$ for every $g\in\mathcal G$ simultaneously. Consequently,
for any fixed choice of signs $\varepsilon\_1,\ldots,\varepsilon\_n\in\\{-1,+1\\}$,
multiplying the $i$-th difference by $\varepsilon\_i$ does not change the
right-hand side of [Eq. 36.10.4](#eq_mdl-symmetrization). Averaging over random
signs leaves it unchanged as well:

$$
\mathbb{E}\_{S,S'}\Bigl[\sup\_{g}\ \frac1n\sum\_i\bigl(g(z'\_i)-g(z\_i)\bigr)\Bigr]
 = \mathbb{E}\_{S,S',\boldsymbol\varepsilon}\Bigl[\sup\_{g}\ \frac1n\sum\_i
 \varepsilon\_i\bigl(g(z'\_i)-g(z\_i)\bigr)\Bigr].
$$

III. *Split.* Since the supremum of a sum is at most the sum of the suprema,
the right-hand side is bounded above by

$$
\mathbb{E}\_{S',\boldsymbol\varepsilon}\Bigl[\sup\_{g}\ \frac1n\sum\_i
 \varepsilon\_i\\,g(z'\_i)\Bigr]
 + \mathbb{E}\_{S,\boldsymbol\varepsilon}\Bigl[\sup\_{g}\ \frac1n\sum\_i
 (-\varepsilon\_i)\\,g(z\_i)\Bigr]
 = 2\\,\mathfrak R\_n(\mathcal G),
$$

because $-\boldsymbol\varepsilon$ has the same distribution as
$\boldsymbol\varepsilon$, making both expectations equal to
$\mathfrak R\_n(\mathcal G)$. This split is where the factor of $2$ comes
from.

To pass from the expectation to a high-probability bound, define
$\Phi(S)=\sup\_g(R(g)-\hat R\_S(g))$. Replacing a single sample point $z\_i$
changes each empirical risk $\hat R\_S(g)$ by at most $1/n$ (since $g$ takes
values in $[0,1]$), and therefore changes the supremum $\Phi(S)$ by at most
$1/n$. *McDiarmid's inequality* (McDiarmid, 1989), which generalizes
Hoeffding's inequality from sums to any function that no single input can
shift by much, then gives $P(\Phi-\mathbb{E}\Phi\ge t)\le e^{-2nt^2}$
(exercise [McDiarmid's inequality](#ex_mdl-concentration-generalization-mcdiarmid-s-inequality)).
Setting the right-hand side to $\delta$ and combining with
$\mathbb{E}\Phi\le2\mathfrak R\_n(\mathcal G)$ yields
[Eq. 36.10.3](#eq_mdl-rademacher-bound). $\blacksquare$

The intuition behind this *symmetrization* argument is remarkably clean. The
ghost sample stands in for the population. Because real and ghost points are
exchangeable, swapping any pair changes nothing in distribution, and once
those swaps are randomized, only coin flips remain: the worst-case gap
between training and population risk is governed by how well the class can
chase random signs.

One practical detail remains. The theorem states the bound in terms of the
expected complexity $\mathfrak R\_n(\mathcal G)$, whereas on a real dataset
we can only evaluate the empirical complexity $\widehat{\mathfrak R}\_S(\mathcal G)$
on the sample at hand. Because changing one sample point also moves
$\widehat{\mathfrak R}\_S(\mathcal G)$ by at most $1/n$, a second application
of McDiarmid's inequality lets us substitute
$\widehat{\mathfrak R}\_S(\mathcal G)$ for $\mathfrak R\_n(\mathcal G)$ in
[Eq. 36.10.3](#eq_mdl-rademacher-bound) at the cost of widening the confidence term
to $3\sqrt{\log(2/\delta)/(2n)}$. Our numerical checks below use this
empirical form.

It is always worth checking a theorem at its extremes. For a singleton
class, $\mathfrak R\_n=0$ and [Eq. 36.10.3](#eq_mdl-rademacher-bound) reduces
directly to one-sided Hoeffding. For a finite class, Massart's lemma
recovers the shape of [Eq. 36.10.1](#eq_mdl-finite-class), though with looser
constants: for 2,000 configurations on 10,000 examples, the complexity term
alone is $2\sqrt{2\log 2000/n}=0.078$, compared with the union bound's
entire half-width of $0.024$. Rademacher complexity pays a constant-factor
penalty on finite classes, in exchange for handling infinite classes
effortlessly. For binary classifiers, counting the labelings realizable on
$n$ points bounds $\mathfrak R\_n$ by a constant times
$\sqrt{d\_{\mathrm{VC}}\log n/n}$ (Boucheron, 2005), where
$d\_{\mathrm{VC}}$ is the VC dimension from the main text, the largest number
of points on which the class can realize every possible labeling.

At the opposite extreme, any loss class taking values in $[0,1]$ satisfies
$\mathfrak R\_n(\mathcal G)\le\tfrac12$. When equality holds, the complexity
term $2\mathfrak R\_n(\mathcal G)$ equals $1$, and the bound becomes vacuous,
allowing any risk up to 100%. For binary classifiers taking values in
$\\{-1,+1\\}$ under the 0-1 loss $g(\mathbf x,y)=(1-yf(\mathbf x))/2$, the
loss complexity and predictor complexity stand in an exact factor-of-two
ratio. Expanding the correlation gives
$\sum\_i\varepsilon\_ig(z\_i)=\tfrac12\sum\_i\varepsilon\_i+\tfrac12\sum\_i(-\varepsilon\_iy\_i)f(\mathbf x\_i)$.
The first sum has mean zero and does not depend on $f$, while for fixed
labels $y\_i\in\\{-1,+1\\}$, the products $-\varepsilon\_iy\_i$ are again
independent fair random signs. Taking the supremum and expectation yields

$$
\widehat{\mathfrak R}\_S(\mathcal G)=\tfrac12\\,\widehat{\mathfrak R}\_S(\mathcal F).
$$

Therefore, if a binary predictor class can fit every sign pattern on the
sample, we have $\widehat{\mathfrak R}\_S(\mathcal F)=1$, twice the loss
complexity is $1$, and the uniform convergence theorem promises nothing
better than an error rate below 100%.

#### The Linear Class <a id="subsec_mdl-linear-class" name="subsec_mdl-linear-class"></a>

A generalization theorem is only as useful as our ability to evaluate its
complexity term on classes we actually care about. For linear predictors
with a bounded weight norm, the calculation takes just four lines, and its
answer is surprisingly independent of the input dimension.

**Proposition (Rademacher complexity of a norm-bounded linear class).** *Let
$\mathcal F=\\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle :
\\|\mathbf w\\|\_2\le B\\}$ and suppose every sample input satisfies
$\\|\mathbf x\_i\\|\_2\le r$. Then*

$$
\widehat{\mathfrak R}\_S(\mathcal F)
 = \frac Bn\\,\mathbb{E}\_{\boldsymbol\varepsilon}\Bigl\\|\sum\_{i=1}^n\varepsilon\_i\mathbf x\_i\Bigr\\|
 \le \frac{B\\,r}{\sqrt n}.
$$

<p align="right">(36.10.5)</p>

<a id="eq_mdl-linear-rademacher" name="eq_mdl-linear-rademacher"></a>

**Proof.** The inner supremum has a closed form. By linearity of the inner
product and the Cauchy--Schwarz inequality, the maximum is attained by the
weight vector $\mathbf w$ of length $B$ pointing in the direction of the
signed sum:

$$
\sup\_{\\|\mathbf w\\|\le B}\ \frac1n\sum\_{i=1}^n
 \varepsilon\_i \langle\mathbf w,\mathbf x\_i\rangle
 = \sup\_{\\|\mathbf w\\|\le B}\ \frac1n
   \Bigl\langle\mathbf w,\ \sum\_i \varepsilon\_i\mathbf x\_i\Bigr\rangle
 = \frac Bn\\,\Bigl\\|\sum\_{i=1}^n \varepsilon\_i\mathbf x\_i\Bigr\\| .
$$

Taking the expectation over $\boldsymbol\varepsilon$ yields the equality in
the proposition. To obtain the upper bound, invoke the concavity of the
square root ($\mathbb{E}\\|\cdot\\|\le\sqrt{\mathbb{E}\\|\cdot\\|^2}$) and
expand the squared norm:

$$
\mathbb{E}\_{\boldsymbol\varepsilon}\Bigl\\|\sum\_i\varepsilon\_i\mathbf x\_i\Bigr\\|
 \le \sqrt{\sum\_{i,j} \mathbb{E}[\varepsilon\_i\varepsilon\_j]\\,
   \langle\mathbf x\_i,\mathbf x\_j\rangle}
 = \sqrt{\sum\_i \\|\mathbf x\_i\\|^2}
 \le r\sqrt n .
$$

All cross terms vanish because independent fair signs satisfy
$\mathbb{E}[\varepsilon\_i\varepsilon\_j]=0$ for $i\ne j$. Multiplying by
$B/n$ gives $Br/\sqrt n$. $\blacksquare$

Panel (a) of Figure: Rademacher complexity of a linear class for eight unit vectors in the… illustrates the first step of
this proof: for any sign pattern, the optimal weight vector simply aligns
with the signed sum of the inputs.

Remarkably, only one step in this proof introduces any slack. Because the
identity $\mathbb{E}\\|\sum\_i\varepsilon\_i\mathbf x\_i\\|^2=\sum\_i\\|\mathbf x\_i\\|^2$
is exact, the entire gap comes from replacing the mean length of the signed
sum by its root-mean-square length. That inequality is tight whenever the
length varies little across sign patterns. For the eight points in the
figure, the slack is 11% ($0.316$ versus $0.354$). In two dimensions, a
signed sum of many well-spread unit vectors behaves like a two-dimensional
Gaussian vector, whose mean length is $\sqrt\pi/2\approx0.89$ times its
root-mean-square length, so the slack stays near 11% regardless of $n$. In
twenty dimensions, however, the length of the signed sum concentrates
tightly around its root-mean-square by the thin-shell phenomenon of
[The Thin Shell](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#subsec_mdl-thin-shell), and the slack drops to about 1%.

Notice what is missing from [Eq. 36.10.5](#eq_mdl-linear-rademacher): the input
dimension $d$ does not appear at all. It enters only indirectly through $B$
and $r$. In this bound, the capacity of a linear model is governed by the
product of its weight norm and its input radius, whether it operates on ten
features or on a million. This gives a clean theoretical motivation for
weight decay ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)): keeping $\\|\mathbf w\\|$ small
shrinks the function class that contains the trained model. Nor is this
dimension-free behavior restricted to linear models: a two-layer ReLU
network whose output weights have $\ell\_1$ norm at most $B\_1$ and whose
hidden weight vectors have $\ell\_2$ norm at most $B\_2$ has Rademacher
complexity at most $2B\_1B\_2r/\sqrt n$, regardless of its width (exercise
[Norms, not widths: a two-layer network](#ex_mdl-generalization-bounds-two-layer-norm-bound)).

A careful reader may raise a natural objection: the proposition requires
fixing the radius $B$ *before* seeing the data, whereas the norm of a
trained weight vector is known only *after* training. That objection is
valid, and a union bound over a ladder of radii resolves it. Apply the
theorem to each radius $B\_j=2^j$ with failure probability
$\delta\_j=\delta/(j(j+1))$ (which sum to $\delta$), and evaluate the bound
at the smallest $B\_j$ containing the fitted weight vector. For
$\\|\mathbf w\\|\gt 1$, this costs at most a factor of $2$ in the complexity
term and adds a mild $\sqrt{\log\log\\|\mathbf w\\|/n}$ penalty (exercise
[Margin bound](#ex_mdl-concentration-generalization-margin-bound)).

One link remains before we can turn [Eq. 36.10.5](#eq_mdl-linear-rademacher) into a
generalization bound for linear classifiers. The uniform convergence theorem
requires the complexity of the *loss* class $\mathcal G$, whereas our
proposition bounded the *predictor* class $\mathcal F$. A Lipschitz loss
bridges the two.

**Lemma (contraction)** (Boucheron et al., 2013). *Let
$\phi\_1,\ldots,\phi\_n:\mathbb{R}\to\mathbb{R}$ each be $L$-Lipschitz. Then
for any function class $\mathcal F$ and points $\mathbf x\_1,\ldots,\mathbf x\_n$,*

$$
\mathbb{E}\_{\boldsymbol\varepsilon}\Bigl[\sup\_{f\in\mathcal F}\sum\_{i=1}^n
 \varepsilon\_i\\,\phi\_i\bigl(f(\mathbf x\_i)\bigr)\Bigr]
 \le L\\,\mathbb{E}\_{\boldsymbol\varepsilon}\Bigl[\sup\_{f\in\mathcal F}
 \sum\_{i=1}^n\varepsilon\_i\\,f(\mathbf x\_i)\Bigr].
$$

<p align="right">(36.10.6)</p>

<a id="eq_mdl-contraction" name="eq_mdl-contraction"></a>

In plain terms, composing a function class with transformations that stretch
distances by at most $L$ can multiply its Rademacher complexity by at most
$L$. Allowing each $\phi\_i$ to be different is precisely what a supervised
loss requires: at example $i$, $\phi\_i$ is the map $u\mapsto\ell(u,y\_i)$
with the label $y\_i$ held fixed. No centering condition is needed, because
adding a constant $c$ to $\phi\_i$ shifts the sum by $c\\,\varepsilon\_i$,
which has expectation zero. We state the contraction lemma without proof.

The uniform convergence theorem also requires losses bounded in $[0,1]$.
Common training losses such as hinge and logistic loss are unbounded: on our
norm-bounded linear class they can reach roughly $1+Br$, so applying the
theorem directly would require dividing by that maximum and bounding a
rescaled loss. A cleaner choice for analysis is a loss that is bounded from
the outset: the *ramp loss* applied to the classification margin
$u=yf(\mathbf x)$,

$$
\phi\_\gamma(u)=\min\bigl\lbrace 1,\max\\{0,\\,1-u/\gamma\\}\bigr\rbrace .
$$

The ramp loss equals $1$ on a mistake ($u\le0$), drops to $0$ once a
prediction is correct by at least the margin $\gamma$ ($u\ge\gamma$), and
interpolates linearly in between. It upper-bounds the 0-1 loss everywhere
and is $(1/\gamma)$-Lipschitz, as Figure: The ramp loss $\phi\_\gamma$ (blue) as a function of the margin… shows.

![The ramp loss $\phi\_\gamma$ (blue) as a function of the margin $u=yf(\mathbf{x})$, together with the 0-1 loss $\mathbf{1}\\{u\le0\\}$ (dashed). The two agree except for $0\lt u\lt \gamma$ (shaded), where a prediction is correct by less than the margin and the ramp descends with slope $-1/\gamma$.](img/mdl-prob-gen-ramp-margin.svg)

<a id="fig_mdl-gen-ramp-margin" name="fig_mdl-gen-ramp-margin"></a>

Write $\hat R\_\gamma(\mathbf w)=\frac1n\sum\_i\phi\_\gamma(y\_i\langle\mathbf w,\mathbf x\_i\rangle)$
for the empirical ramp loss on the sample. When every input satisfies
$\\|\mathbf x\\|\le r$, combining the contraction lemma with our linear-class
proposition bounds the loss-class complexity by $Br/(\gamma\sqrt n)$.
Plugging this into [Eq. 36.10.3](#eq_mdl-rademacher-bound) yields a *margin bound*:
with probability at least $1-\delta$, simultaneously for every $\mathbf w$
with $\\|\mathbf w\\|\le B$,

$$
P\bigl(y\langle\mathbf w,\mathbf x\rangle\le0\bigr)
 \le \hat R\_\gamma(\mathbf w) + \frac{2Br}{\gamma\sqrt n}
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
have a true error rate below $9.5\\%$. By contrast, forcing a linear model to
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
from [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pseudoinverse), the solution
$\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ returns the minimum-norm
interpolant for every sign vector $\boldsymbol\varepsilon$, achieving a
correlation of $1$ on every pattern by construction. Our proposition tells
us how large a weight ball is needed to hold all of these fits: any class
that interpolates every sign pattern must have $\widehat{\mathfrak R}\_S\ge1$,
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
$\\|\mathbf w\\|r/\sqrt n\approx1.4$. Across 2,000 sign patterns, the largest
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
[Random Labels](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_random_labels), an MLP fit random labels on its training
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

In [Double Descent](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_double_descent), we swept the width $h$ of a network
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
$\boldsymbol\Phi=\sum\_{i=1}^q\sigma\_i\mathbf u\_i\mathbf v\_i^\top$, with
$\sigma\_1\ge\cdots\ge\sigma\_q\gt 0$. Then the pseudoinverse solution is

$$
\mathbf w=\boldsymbol\Phi^+\mathbf y=\sum\_{i=1}^{q}
 \frac{\langle\mathbf u\_i,\mathbf y\rangle}{\sigma\_i}\\,\mathbf v\_i .
$$

<p align="right">(36.10.8)</p>

<a id="eq_mdl-svd-interpolant" name="eq_mdl-svd-interpolant"></a>

Each component of $\mathbf y$ along a left singular vector $\mathbf u\_i$ is
divided by its singular value $\sigma\_i$, so the smallest singular value
$\sigma\_{\min}=\sigma\_q$ acts as the strongest amplifier. Whatever component
of $\mathbf y$ falls along $\mathbf u\_q$ enters $\mathbf w$ magnified by
$1/\sigma\_{\min}$, and this amplification hits both label noise and the
part of the true target that the features approximate poorly.

When $p\lt n$, the fitted predictions $\boldsymbol\Phi\mathbf w$ simply project
$\mathbf y$ onto the $p$-dimensional span of the $\mathbf u\_i$, leaving the
remainder as training residual. At $p=n$, however, those $n$ directions
span all of $\mathbb{R}^n$: the fit becomes exact, and no residual is left
to absorb the poorly represented component. A square random ReLU-feature
matrix is almost surely invertible, yet rarely *well* conditioned: its
smallest singular value is typically tiny, and by the condition-number
analysis of [The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number), the solution shoots far
out along $\mathbf v\_q$. Adding features beyond $p=n$ gives the matrix
extra room to span $\mathbb{R}^n$, and $\sigma\_{\min}$ climbs back up.

Past the threshold, the solution norm can only decrease as we add features,
provided the feature sets are nested (the $(p+1)$-feature model keeps all
$p$ previous features and appends one more). This follows from the padding
argument of [Double Descent](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_double_descent): assigning weight zero to the
new feature turns the minimum-norm $p$-feature interpolant into a valid
$(p+1)$-feature interpolant of identical norm, so the new minimum norm can
be no larger. Notice that this monotonicity relies on exact interpolation.
Below $p=n$, the least-squares fit does not interpolate, and its norm
actually *grows* with $p$: in the sweep below, it climbs from roughly $0.5$
at $p=2$ to nearly $2$ at $p=15$.

Our linear-class bound suggests a natural quantity to monitor along the
sweep: the *capacity product*
$\\|\mathbf w\\|\cdot\max\_i\\|\boldsymbol\phi(\mathbf x\_i)\\|/\sqrt n$, which
corresponds to $Br/\sqrt n$ for the smallest ball containing the fitted
weights. We borrow it purely as a diagnostic, not as a formal bound, because
this sweep uses squared loss on unbounded regression targets rather than a
bounded classification loss. Past the threshold, the feature radius grows
like $\sqrt p$ while $\\|\mathbf w\\|$ shrinks, so the product's net behavior
is not obvious in advance.

#### A Double-Descent Sweep <a id="subsec_mdl-double-descent-example" name="subsec_mdl-double-descent-example"></a>

Let us watch these quantities move together on a concrete problem. We draw
$n=40$ training points from a linear teacher
$y=\langle\boldsymbol\beta,\mathbf x\rangle$ in $d=15$ dimensions, with
$\\|\boldsymbol\beta\\|=1$ and Gaussian label noise of standard deviation
$0.1$. We construct nested ReLU random features and fit the linear head via
`pinv`, giving least squares below $p=40$ and the minimum-norm interpolant
above it. We sweep $p$ from $2$ to $400$, including $p=39$, $40$, and $41$
so the threshold peak is sharply resolved. At each $p$, we log the test
MSE, training MSE, $\\|\mathbf w\\|$, $\sigma\_{\min}$, and the capacity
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
$\sigma\_{\min}$, the solution explodes: $\\|\mathbf w\\|$ jumps to between
$10$ and $30$, and test MSE spikes to between $10$ and $70$, one to two
orders of magnitude above the U-curve minimum. Those ranges are wide because
the peak is heavy-tailed, just as for a square Gaussian matrix where
$\mathbb{E}[1/\sigma\_{\min}^2]=\infty$; even a median over 20 trials
fluctuates noticeably from run to run.

*Beyond the threshold*, everything that spiked comes back down. The smallest
singular value recovers to roughly $2.8$ at $p=400$. As the padding argument
guarantees, $\\|\mathbf w\\|$ declines monotonically in every trial (not just
in the medians), reaching roughly $0.4$. Test MSE follows it downward, to
about $0.2$ at $p=80$ and $0.04$–$0.07$ at $p=400$. Meanwhile, one column
goes completely silent: training error sits at zero (up to floating point)
everywhere past $p=40$, so no criterion based on training loss can tell
$p=42$ apart from $p=400$, even though their test errors differ by more than
an order of magnitude. The solution norm, $\sigma\_{\min}$, and the capacity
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
approximation error along $\mathbf u\_q$ is what $\sigma\_{\min}$ divides. If
we replace the teacher with an exact linear combination of the first ten
features and remove the noise, the peak disappears altogether (exercise
[The square case](#ex_mdl-generalization-bounds-square-case)).

#### Benign Overfitting <a id="subsec_mdl-benign-overfitting" name="subsec_mdl-benign-overfitting"></a>

One puzzle remains. At $p=400$, the model interpolates every noisy training
label with zero residual, yet it achieves the lowest test error in the
sweep. Why does fitting the noise do so little damage there?

We can answer this by splitting the test error into two computable parts.
Write the noisy training labels as $\mathbf y=\mathbf y\_0+\boldsymbol\xi$,
where $\mathbf y\_0$ are the noise-free labels and $\boldsymbol\xi$ is
independent noise with variance $\sigma\_\xi^2=0.01$ per example. By
linearity of the pseudoinverse,
$\mathbf w=\boldsymbol\Phi^+\mathbf y\_0+\boldsymbol\Phi^+\boldsymbol\xi$,
so the test predictions split into
$\boldsymbol\Phi\_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y\_0+\boldsymbol\Phi\_{\mathrm{te}}\boldsymbol\Phi^+\boldsymbol\xi$.
Because $\boldsymbol\xi$ has mean zero, the cross term vanishes in
expectation, leaving an exact decomposition of the expected test MSE over
$n\_{\mathrm{te}}$ test points:

$$
\begin{aligned}
\mathbb{E}\_{\boldsymbol\xi}\bigl[\textrm{test error}\bigr]
 &= \underbrace{\frac{1}{n\_{\mathrm{te}}}\bigl\\|\boldsymbol\Phi\_{\mathrm{te}}\boldsymbol\Phi^+\mathbf y\_0-\mathbf y\_{\mathrm{te}}\bigr\\|^2}\_{\textrm{clean part}} \\
 &\quad + \underbrace{\frac{\sigma\_\xi^2}{n\_{\mathrm{te}}}\bigl\\|\boldsymbol\Phi\_{\mathrm{te}}\boldsymbol\Phi^+\bigr\\|\_F^2}\_{\textrm{noise part}} .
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
[Eq. 36.10.8](#eq_mdl-svd-interpolant), a noise component along $\mathbf u\_i$
enters the weights scaled by $1/\sigma\_i$ along $\mathbf v\_i$, and shifts a
test prediction in proportion to the test feature's component along
$\mathbf v\_i$. Using
$\\|\boldsymbol\Phi\_{\mathrm{te}}\boldsymbol\Phi^+\\|\_F^2=\sum\_i\\|\boldsymbol\Phi\_{\mathrm{te}}\mathbf v\_i\\|^2/\sigma\_i^2$
together with $\sigma\_i^2=\\|\boldsymbol\Phi\mathbf v\_i\\|^2$, the noise part
for $p\ge n$ takes the illuminating form

$$
\sigma\_\xi^2\cdot\frac1n\sum\_{i=1}^{n}
 \frac{\\|\boldsymbol\Phi\_{\mathrm{te}}\mathbf v\_i\\|^2/n\_{\mathrm{te}}}
      {\\|\boldsymbol\Phi\mathbf v\_i\\|^2/n} ,
$$

the noise variance multiplied by the average ratio of mean-squared test
feature energy to mean-squared training feature energy along each right
singular direction $\mathbf v\_i$. A tiny singular value $\sigma\_i$ only
causes trouble when test inputs carry substantial energy in that same
direction. At $p=n$, a tiny $\sigma\_{\min}$ is an accident of the forty
training points: along $\mathbf v\_q$, the test features are typically
thousands of times larger in mean square than the training features. At
$p=400$, by contrast, a small $\sigma\_i$ marks a direction where the
features are small for training and test points alike. The final
two columns of the table confirm this: `ratio_q` (along $\mathbf v\_q$) is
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
models ($\\|\mathbf w\\|\_2\le B$, $\\|\mathbf x\_i\\|\_2\le r$), this complexity
is at most $Br/\sqrt n$, independent of dimension. Uniform convergence
reaches its boundary on classes flexible enough to interpolate arbitrary
sign patterns, such as deep networks that fit random labels, where the bound
becomes vacuous. Our random-features sweep illustrates why generalization
can still succeed in that regime: test error spikes where $\sigma\_{\min}$
collapses and falls as the minimum-norm interpolant shrinks, properties of
the learned solution rather than of the whole function class.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. <a id="ex_mdl-concentration-generalization-mcdiarmid-s-inequality" name="ex_mdl-concentration-generalization-mcdiarmid-s-inequality"></a>**McDiarmid's inequality.** ● The inequality of McDiarmid (1989)
   extends Hoeffding's from sums to functions with *bounded differences*.
   Suppose that changing only the $i$-th argument of $g(x\_1,\ldots,x\_n)$
   moves its value by at most $c\_i$, and that $X\_1,\ldots,X\_n$ are
   independent. Then

   $$P\bigl(g(X\_1,\ldots,X\_n)-\mathbb{E}[g(X\_1,\ldots,X\_n)]\ge t\bigr)\le\exp\left(-\frac{2t^2}{\sum\_{i=1}^n c\_i^2}\right),$$

   and the same bound holds for the lower tail. Take this statement on
   faith; its proof uses martingales.
    1. Recover Hoeffding's inequality for an average of independent terms
       $X\_i\in[a\_i,b\_i]$ from it.
    1. Let $\Phi(S)=\sup\_{g\in\mathcal G}\bigl(R(g)-\hat R\_S(g)\bigr)$ for a
       loss class $\mathcal G$ with values in $[0,1]$. Show that $\Phi$ has
       bounded differences $c\_i=1/n$. Combine McDiarmid's inequality with the
       symmetrization bound $\mathbb{E}\_S[\Phi(S)]\le 2\mathfrak R\_n(\mathcal G)$
       of the text and derive [Eq. 36.10.3](#eq_mdl-rademacher-bound).
    1. For data in $[0,1]$, the sample mean has bounded differences $1/n$.
       Construct a sample of odd size $n$ in $[0,1]$ in which changing one
       point moves the sample median by $1$. What does this imply for using
       McDiarmid's inequality to put an error bar on the bootstrap estimate
       of the median in [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)?

1. <a id="ex_mdl-concentration-generalization-massart-l1" name="ex_mdl-concentration-generalization-massart-l1"></a>**Massart's lemma and $\ell\_1$ balls.** ● Massart's lemma for finite
   classes and the Rademacher complexity of $\ell\_1$-bounded linear classes
   rest on one bound for the expected maximum of sub-Gaussian variables.
    1. Let $Z\_1,\ldots,Z\_N$ be centered and sub-Gaussian with variance proxy
       $\sigma^2$, that is,
       $\mathbb{E}[e^{\lambda Z\_j}]\le e^{\lambda^2\sigma^2/2}$ for all
       $\lambda$, but not necessarily independent. Show that
       $\mathbb{E}[\max\_j Z\_j]\le\sigma\sqrt{2\log N}$ by bounding
       $e^{\lambda \mathbb{E}[\max\_j Z\_j]}$ by $\sum\_j \mathbb{E}[e^{\lambda Z\_j}]$ and
       optimizing over $\lambda\gt 0$. Deduce Massart's lemma,
       $\widehat{\mathfrak R}\_S(\mathcal F)\le\sqrt{2\log|\mathcal F|/n}$,
       for a finite class with values in $[-1,1]$.
    1. Let $\mathcal F=\\{\mathbf x\mapsto\langle\mathbf w,\mathbf x\rangle:
       \\|\mathbf w\\|\_1\le B\\}$ and $\\|\mathbf x\_i\\|\_\infty\le r$ for all $i$.
       Follow the proof of [Eq. 36.10.5](#eq_mdl-linear-rademacher), with the
       duality $\sup\_{\\|\mathbf w\\|\_1\le B}\langle\mathbf w,\mathbf
       v\rangle=B\\|\mathbf v\\|\_\infty$ in place of Cauchy--Schwarz, and show
       that $\widehat{\mathfrak R}\_S(\mathcal F)\le Br\sqrt{2\log(2d)/n}$.
       Why does the dimension $d$ now enter, and why only logarithmically?
    1. Let the inputs lie in $\\{-1,+1\\}^d$ and let the target weight vector
       have $k$ nonzero entries, each equal to $\pm1$. Compare the bound
       of (b) with [Eq. 36.10.5](#eq_mdl-linear-rademacher), each with the smallest
       radius $B$ that contains the target. For which $k$ is the $\ell\_1$
       bound smaller when $d=10^4$?

1. <a id="ex_mdl-concentration-generalization-margin-bound" name="ex_mdl-concentration-generalization-margin-bound"></a>**Margin bound.** ● Let $\mathcal F=\\{\mathbf x\mapsto\langle\mathbf
   w,\mathbf x\rangle:\\|\mathbf w\\|\_2\le B\\}$ with $\\|\mathbf x\\|\_2\le r$,
   let the labels be $y\in\\{-1,+1\\}$, and let the ramp loss
   $\phi\_\gamma(u)=\min\\{1,\max\\{0,1-u/\gamma\\}\\}$ with a fixed $\gamma\gt 0$
   act on the margin $u=yf(\mathbf x)$.
    1. Show that $\phi\_\gamma(yf(\mathbf x))$ is at least the 0-1 loss
       $\mathbf 1\\{yf(\mathbf x)\le 0\\}$ and that $\phi\_\gamma$ is
       $(1/\gamma)$-Lipschitz. Show that multiplying each prediction
       $f(\mathbf x\_i)$ by a fixed label $y\_i$ leaves
       $\widehat{\mathfrak R}\_S(\mathcal F)$ unchanged.
    1. Combine (a), the contraction lemma [Eq. 36.10.6](#eq_mdl-contraction),
       [Eq. 36.10.3](#eq_mdl-rademacher-bound), and
       [Eq. 36.10.5](#eq_mdl-linear-rademacher) into [Eq. 36.10.7](#eq_mdl-margin-bound).
       For $n=50{,}000$ and $\delta=0.05$, find the largest ratio $Br/\gamma$
       for which the complexity and confidence terms together stay below
       $0.1$.
    1. The bound holds for a radius $B$ fixed before the data are drawn,
       whereas the norm of a trained weight vector is known only afterwards.
       Apply the bound with radius $B\_j=2^j$ and confidence
       $\delta\_j=\delta/(j(j+1))$ for every $j\ge1$, and take a union bound
       over $j$. State the bound that holds for a weight vector with
       $\\|\mathbf w\\|\gt 1$ chosen after seeing the data. Show that the freedom
       to choose the radius costs at most a factor $2$ in the complexity term
       and an additional term of order $\sqrt{\log\log\\|\mathbf w\\|/n}$.

1. <a id="ex_mdl-concentration-generalization-fitting-random-signs" name="ex_mdl-concentration-generalization-fitting-random-signs"></a>[code] **Fitting random signs.** ● The second cell of
   [Rademacher Complexity in Numbers](#subsec_mdl-coin-flips-code) fits $2{,}000$ sign vectors
   $\boldsymbol\varepsilon\in\\{-1,+1\\}^n$ with
   $\mathbf w=\boldsymbol\Phi^+\boldsymbol\varepsilon$ on $p=2n$ standard
   Gaussian features and measures the norms of the fits.
    1. Let $p\lt n$ and let $\boldsymbol\Phi$ have full column rank. Show that
       the correlation $\frac1n\sum\_i\varepsilon\_i(\boldsymbol\Phi\mathbf w)\_i$
       has expectation $p/n$ over the signs. The matrix
       $\boldsymbol\Phi\boldsymbol\Phi^+$ is a projection.
    1. Let $p\gt n$, let $r$ be the largest row norm of $\boldsymbol\Phi$, and
       let $B$ be large enough that the class $\\{\\|\mathbf w\\|\le B\\}$
       contains an interpolant of every sign vector. Explain why
       $Br/\sqrt n$ cannot then be smaller than $1$. For a standard Gaussian
       $\boldsymbol\Phi$ with $p\gt n+1$,
       $\mathbb{E}[(\boldsymbol\Phi\boldsymbol\Phi^\top)^{-1}]=\mathbf I\_n/(p-n-1)$.
       Use this identity to predict the typical $\\|\mathbf w\\|$, and the
       typical value of $\\|\mathbf w\\|$ times a typical row norm of
       $\boldsymbol\Phi$ divided by $\sqrt n$, as functions of $p$ and
       $n$.
    1. Rerun the cell with $n=50$ for $p\in\\{10,25,45,55,100,400,1000\\}$
       (for $p\lt n$ print the correlation instead of the norm) and compare
       with (a) and (b). What happens to the capacity value of (b) as
       $p\to\infty$, and why does the version with the largest row norm stay
       above $1$?

1. <a id="ex_mdl-concentration-generalization-leaderboard-attack" name="ex_mdl-concentration-generalization-leaderboard-attack"></a>[code] **Leaderboard attack.** ●● A leaderboard reports the 0-1 loss of
   each submitted label vector on a holdout set of $n=4{,}000$ examples with
   labels $\mathbf y\in\\{0,1\\}^n$. The *boosting attack* of
   Blum & Hardt (2015) uses no knowledge of the task: submit $k$
   uniformly random label vectors, keep those with reported loss at most
   $\tfrac12$, and submit their coordinatewise majority vote. On fresh data,
   the majority vote has loss $\tfrac12$.
    1. Implement the attack for uniformly random $\mathbf y$ and
       $k\in\\{10,30,100,300,1000,3000\\}$, and record the reported loss of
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
       $\eta\in\\{0.005,0.01\\}$ and $k\in\\{100,1000,3000\\}$. How far below
       $\tfrac12$ does the majority vote now get, and how does this compare
       with the deviation of (a)?

1. <a id="ex_mdl-generalization-bounds-square-case" name="ex_mdl-generalization-bounds-square-case"></a>[code] **The square case.** ● Use the sweep of the double-descent
   experiment in [A Double-Descent Sweep](#subsec_mdl-double-descent-example).
    1. Show from the stored norms that the nesting monotonicity fails below
       the threshold, and explain why the padding argument does not apply
       there.
    1. At $p=n$, decompose $\mathbf w$ along [Eq. 36.10.8](#eq_mdl-svd-interpolant).
       Report, as a median over trials, the coefficient
       $|\langle\mathbf u\_n,\mathbf y\rangle|/\sigma\_{\min}$ of the smallest
       singular direction next to $\\|\mathbf w\\|$. Which share of the norm
       does this one direction carry?
    1. Rerun the sweep with `noise = 0`. Then replace the teacher by a target
       $y=\langle\mathbf c,\boldsymbol\phi\_{1:10}(\mathbf x)\rangle$ that is an
       exact combination of the first ten features, with $\\|\mathbf c\\|=1$
       and no noise. Describe the two curves. In each case, what does
       $\sigma\_{\min}$ divide? Why does the minimum-norm interpolant become
       *worse* as features are added when the target uses only ten of them?
    1. Add label noise of standard deviation $0.1$ to the target of (c).
       Where is the test error now highest, how does the peak compare with
       the noise variance, and where is the error lowest?

1. <a id="ex_mdl-concentration-generalization-benign-spectra" name="ex_mdl-concentration-generalization-benign-spectra"></a>[extended] **Benign spectra.** ●●
   Bartlett et al. (2020) characterize when the minimum-norm interpolant in linear regression has
   small excess risk, the mechanism that
   [Benign Overfitting](#subsec_mdl-benign-overfitting) describes in words. Let
   $\mathbf x\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ with
   $\boldsymbol\Sigma=\mathrm{diag}(\lambda\_1,\ldots,\lambda\_p)$ and
   $\lambda\_1\ge\lambda\_2\ge\cdots$, let
   $y=\langle\boldsymbol\theta^\ast,\mathbf x\rangle+\xi$ with
   $\xi\sim\mathcal N(0,\sigma^2)$, stack $n\lt p$ training inputs into
   $\mathbf X\in\mathbb R^{n\times p}$, and let
   $\hat{\boldsymbol\theta}=\mathbf X^+\mathbf y$. The excess risk is
   $(\hat{\boldsymbol\theta}-\boldsymbol\theta^\ast)^\top\boldsymbol\Sigma
   (\hat{\boldsymbol\theta}-\boldsymbol\theta^\ast)$.
    1. Show that its expectation over the noise is the sum of a bias term
       $\boldsymbol\theta^{\ast\top}(\mathbf I-\mathbf P)\boldsymbol\Sigma
       (\mathbf I-\mathbf P)\boldsymbol\theta^\ast$, where
       $\mathbf P=\mathbf X^+\mathbf X$, and a variance term
       $\sigma^2\mathrm{tr}\bigl((\mathbf X^+)^\top\boldsymbol\Sigma
       \mathbf X^+\bigr)$. Implement both terms; no test set is needed.
    1. The paper's effective ranks are
       $\rho\_k=\sum\_{i\gt k}\lambda\_i/\lambda\_{k+1}$ and
       $\varrho\_k=\bigl(\sum\_{i\gt k}\lambda\_i\bigr)^2/\sum\_{i\gt k}\lambda\_i^2$. With
       $k^\ast$ the smallest $k$ such that $\rho\_k\ge bn$, the variance term is of
       order $\sigma^2(k^\ast/n+n/\varrho\_{k^\ast})$ up to constants; take $b=1$. Use
       $n=100$, $\sigma=1$, five strong directions with $\lambda\_i=1$ that
       contain a unit-norm $\boldsymbol\theta^\ast$, and $q$ weak directions
       with $\lambda\_i=1/q$ each, for $q\in\\{100,300,10^3,3\cdot10^3,10^4\\}$.
       Compare the measured variance with $\sigma^2(k^\ast/n+n/\varrho\_{k^\ast})$. What
       happens at $q=100$, and why?
    1. Repeat with power-law spectra $\lambda\_i=i^{-\alpha}$ truncated at
       $p=40n$, for $\alpha\in\\{0.5,1,2\\}$, $\boldsymbol\theta^\ast=\mathbf e\_1$,
       and $n\in\\{50,100,200,400\\}$. For which spectra does the excess risk
       decrease with $n$? For the others, does the bias or the variance
       fail, and how do $\rho\_0/n$, $k^\ast/n$, and $n/\varrho\_{k^\ast}$ show it?

1. <a id="ex_mdl-generalization-bounds-two-layer-norm-bound" name="ex_mdl-generalization-bounds-two-layer-norm-bound"></a>**Norms, not widths: a two-layer network.** ●● Let
   $\mathcal F\_1=\\{\mathbf x\mapsto\mathrm{ReLU}(\langle\mathbf v,\mathbf x\rangle):\\|\mathbf v\\|\_2\le B\_2\\}$
   and
   $\mathcal F\_2=\\{\mathbf x\mapsto\sum\_{j=1}^hw\_j\\,\mathrm{ReLU}(\langle\mathbf v\_j,\mathbf x\rangle):\\|\mathbf w\\|\_1\le B\_1,\ \\|\mathbf v\_j\\|\_2\le B\_2\\}$,
   on points with $\\|\mathbf x\_i\\|\le r$.
    1. Show that $\widehat{\mathfrak R}\_S(\mathcal F\_1)\le B\_2r/\sqrt n$.
    1. Show that $\mathcal F\_2$ is contained in $B\_1$ times the convex hull of
       $\mathcal F\_1\cup(-\mathcal F\_1)$, and that taking the convex hull of a
       class does not change its empirical Rademacher complexity. Hint:
       $\sum\_jw\_jf\_j=\\|\mathbf w\\|\_1\sum\_j\frac{|w\_j|}{\\|\mathbf w\\|\_1}(\pm f\_j)$.
    1. Using $0\in\mathcal F\_1$, show that
       $\mathbb{E}\_{\boldsymbol\varepsilon}\sup\_{f\in\mathcal F\_1}|\sum\_i\varepsilon\_if(\mathbf x\_i)|\le2n\\,\widehat{\mathfrak R}\_S(\mathcal F\_1)$,
       and conclude that $\widehat{\mathfrak R}\_S(\mathcal F\_2)\le2B\_1B\_2r/\sqrt n$.
    1. The width $h$ does not appear in the bound. What does the bound say
       about weight decay on both layers? Why does it not explain the
       random-label experiment of [Random Labels](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_random_labels)?

[Discussions](https://d2l.discourse.group/t/36863)

## Naive Bayes <a id="sec_mdl-naive_bayes" name="sec_mdl-naive_bayes"></a>

In [Concise Implementation](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_concise), we trained softmax regression on
Fashion-MNIST by running gradient descent directly on the probability of the
label given the image. That fit produced 7,850 parameters (one weight for
each pixel and class, plus ten offsets), achieved about 83% accuracy, and
passed the calibration check of [Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification). Yet gradient descent is not the only way to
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

A classifier assigns a label $y\in\\{1,\ldots,K\\}$ to an input $\mathbf x$.
If we knew the true posterior $p(y\mid\mathbf x)$ (the probability of each
label given the input), then the decision rule that is right most often
simply picks the most probable label,

$$\hat y=\mathop{\mathrm{argmax}}\_y\\,p(y\mid\mathbf x).$$

For Fashion-MNIST, $K=10$. If each of the 784 pixels is recorded as inked or
blank, then $\mathbf x$ is one of $2^{784}$ binary patterns. Because
$784\log\_{10}2=236.0$, that amounts to roughly $10^{236}$ distinct images. A
lookup table of $p(y\mid\mathbf x)$ would need a row for every pattern, and
60,000 training images leave virtually all of them empty.

Bayes' rule ([Section 36.2](33_chapter_mdl-probability-statistics-02-joint-distributions-and-transformations.md#sec_mdl-joint-distributions)) rewrites the posterior as
$p(y\mid\mathbf x)=p(\mathbf x\mid y)\\,p(y)/p(\mathbf x)$. Since the
denominator $p(\mathbf x)$ does not depend on $y$, it cannot change which
class achieves the maximum:

$$\hat y=\mathop{\mathrm{argmax}}\_y\\,p(\mathbf x\mid y)\\,p(y).$$

For each class, the classifier multiplies how probable the image is under
that class by how common the class is overall. We call this product
$p(\mathbf x\mid y)\\,p(y)$ the *Bayes numerator*. Dividing the $K$
numerators by their sum restores $p(\mathbf x)$ and recovers the full
posterior.

This splits classification into two broad families. A *generative
classifier* models how the inputs of each class arise, combining the class-conditional
distribution $p(\mathbf x\mid y)$ with the prior $p(y)$, and then
applies Bayes' rule. A *discriminative classifier* models $p(y\mid\mathbf x)$
directly and never describes how the inputs themselves are generated;
softmax regression ([Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax)) is the prototypical example.

You might reasonably object that Bayes' rule has not solved the scaling
problem: $p(\mathbf x\mid y)$ is still a distribution over $2^{784}$
patterns. That objection is right, and the chain rule of probability pinpoints
where the combinatorial explosion lives. Expanding one feature at a time,

$$p(\mathbf x\mid y)=p(x\_1\mid y)\\,p(x\_2\mid x\_1,y)\cdots p(x\_d\mid x\_1,\ldots,x\_{d-1},y).$$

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

$$p(\mathbf x\mid y) = \prod\_{i=1}^d p(x\_i\mid y).$$

<p align="right">(36.11.1)</p>

<a id="eq_mdl-naive_assumption" name="eq_mdl-naive_assumption"></a>

For binary pixels, each factor is determined by a single number: the
probability that pixel $i$ is inked in class $y$. An unrestricted
$p(\mathbf x\mid y)$ requires $2^{784}-1$ free probabilities per class,
whereas the factorized model requires only $784$. Each of those 784 numbers
is an ordinary frequency, which 6,000 training images per class estimate
with a standard error of at most $0.5/\sqrt{6000}\approx0.0065$
([Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)). Both models also need $K-1=9$ numbers for
the class prior.

Notice that this assumption is a joint condition on all $d$ features at once;
checking pairs of features is not enough to verify it. Within a single
class, suppose $x\_1$ and $x\_2$ are independent fair bits and
$x\_3=x\_1\oplus x\_2$ equals $1$ when exactly one of them is $1$. Every pair
of features is independent, yet the third feature is completely determined
by the other two. As a result, the pattern $(1,1,1)$ has true probability
$0$, while the product of the three marginals assigns it $\tfrac18$
(exercise [XOR and the naive assumption](#ex_mdl-naive-bayes-xor)).

Drawn as a directed graph with an arrow from each variable to those it
directly influences, the factorization forms a star: the label $y$ is the
parent of every feature, and no edges connect the features to one another
(Figure: Conditional-independence structures, left). A richer model that preserves
conditional dependencies among features adds edges between them (right).

![Conditional-independence structures. Left: in naive Bayes, the label $y$ is a parent of every feature and no edges connect the features, representing $p(\mathbf x\mid y)=\prod\_i p(x\_i\mid y)$. Right: a model that retains conditional dependence among features adds edges between them.](img/mdl-prob-naive-independence.svg)

<a id="fig_mdl-naive-independence" name="fig_mdl-naive-independence"></a>

Substituting the factorization [Eq. 36.11.1](#eq_mdl-naive_assumption) into Bayes'
rule yields the *naive Bayes rule* (Maron, 1961):

$$\hat{y} = \mathop{\mathrm{argmax}}\_y \\; p(y) \prod\_{i=1}^d p(x\_i\mid y).$$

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
&=\underbrace{\frac{0.4}{0.6}}\_{\text{prior}}\cdot
\underbrace{\frac{3/4}{1/6}}\_{\text{"free"}}\cdot
\underbrace{\frac{1}{2/6}}\_{\text{no "meeting"}} \\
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
Write $\theta\_{iy}=p(x\_i=1\mid y)$ for the probability that feature $i$ is
active in class $y$. Suppose class $y$ appears $n\_y$ times among $n$
training examples, and feature $i$ is active in $n\_{iy}$ of those examples.
Under the naive Bayes factorization, the log-likelihood of the entire
training set decomposes into one term for the class prior and one
independent term for each class and feature:

$$\sum\_y n\_y\log p(y)+\sum\_{y}\sum\_{i=1}^d\Bigl[n\_{iy}\log\theta\_{iy}+(n\_y-n\_{iy})\log(1-\theta\_{iy})\Bigr].$$

Each bracketed term is simply the log-likelihood of seeing $n\_{iy}$ heads
in $n\_y$ flips of a coin with bias $\theta\_{iy}$, so every parameter can be
fitted on its own. Since the maximum-likelihood estimate of a coin's bias is
its observed frequency ([Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood)), we obtain
$\hat\theta\_{iy}=n\_{iy}/n\_y$ and $\hat p(y)=n\_y/n$.

Raw frequencies, however, carry a serious hazard. If feature $i$ never
appears in the training examples of class $y$, then $\hat\theta\_{iy}=0$, and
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

$$\hat\theta\_{iy}=\frac{n\_{iy}+1}{n\_y+2}.$$

This nudges every estimate slightly toward $\tfrac12$ and guarantees that no
estimated probability is ever $0$ or $1$.

Laplace smoothing also has a clean Bayesian interpretation. Under a uniform
prior on $\theta$, observing $n\_{iy}$ successes in $n\_y$ trials yields the
posterior $\mathrm{Beta}(n\_{iy}+1,\\,n\_y-n\_{iy}+1)$, whose mean is precisely
$(n\_{iy}+1)/(n\_y+2)$ ([Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family)); Laplace called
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
([Section 35.8](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-numerical-stability-conditioning) discusses this technique
in general). Defining the *class score* $s\_y(\mathbf x)$ as the logarithm of
the Bayes numerator, the decision rule becomes

$$\hat{y} = \mathop{\mathrm{argmax}}\_y \\; s\_y(\mathbf x),\qquad s\_y(\mathbf x)=\log p(y) + \sum\_{i=1}^d \log p(x\_i\mid y).$$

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
binary feature contributes $\log\theta\_{iy}$ when it is active and
$\log(1-\theta\_{iy})$ when it is inactive, so
$\log p(x\_i\mid y)=x\_i\log\theta\_{iy}+(1-x\_i)\log(1-\theta\_{iy})$. Grouping
the terms that multiply $x\_i$ and the terms that do not gives

$$
s\_y(\mathbf x)=\mathbf w\_y^\top\mathbf x+b\_y,\qquad
w\_{iy}=\log\frac{\theta\_{iy}}{1-\theta\_{iy}},\qquad
b\_y=\log p(y)+\sum\_{i=1}^d\log(1-\theta\_{iy}).
$$

<p align="right">(36.11.4)</p>

<a id="eq_mdl-naive_bayes_affine" name="eq_mdl-naive_bayes_affine"></a>

Each inked pixel adds $w\_{iy}$, the log-odds that pixel $i$ is inked in
class $y$, and the offset $b\_y$ is the score of a completely blank image.
Because every class score is affine in $\mathbf x$, the decision boundary
between any two classes, where their scores tie, is a hyperplane
(Bishop, 2006). This is the first of two results in this section worth
remembering: Bernoulli naive Bayes is a linear classifier in the very same
family as softmax regression, with parameter arrays of the exact same
shapes ($784\times10$ weights and $10$ offsets). The two methods differ only
in how they choose those numbers, by counting frequencies or by running
gradient descent on $p(y\mid\mathbf x)$. For two classes, the posterior
reduces to a sigmoid of the score difference,
$p(y=1\mid\mathbf x)=\mathrm{sigmoid}\bigl((\mathbf w\_1-\mathbf w\_0)^\top\mathbf x+b\_1-b\_0\bigr)$,
which is identical in form to logistic regression
(exercise [Naive Bayes as logistic regression](#ex_mdl-naive-bayes-discussion-after-eqref-eq)).

Whether the boundary stays linear depends on the feature distribution.
Gaussian naive Bayes models each continuous feature $x\_i$ in class $y$ as a
Gaussian with mean $\mu\_{iy}$ and variance $\sigma\_{iy}^2$, contributing
$-(x\_i-\mu\_{iy})^2/(2\sigma\_{iy}^2)$ to the class score. If every feature
shares the same variance across all classes, the $x\_i^2$ terms are identical
in every score, cancel in every pairwise comparison, and leave a linear
boundary. With class-specific variances, the $x\_i^2$ terms survive and the
boundary becomes quadratic in each $x\_i$, though still without cross terms
$x\_ix\_j$ (exercise [Gaussian class-conditionals](#ex_mdl-naive-bayes-gaussian-boundaries)).

The Gaussian case lets us visualize how much the fitting method matters. In
Figure: Two routes to a linear classifier on the same data, where the two…, the two features are strongly correlated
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
grayscale grid ([Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist)). Because background pixels are
strictly $0$, we can turn each image into a binary vector by setting $x\_i=1$
wherever pixel $i$ is positive (part of the garment) and $x\_i=0$ on the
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
$n\_y$, and the number of those images in which each pixel is inked,
$n\_{iy}$. The cell below stores the Laplace-smoothed estimates
$\hat\theta\_{iy}$ in `P_xy`, one row per class. At the same time, it answers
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
probability $\hat\theta\_{iy}$ for every pixel.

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
both should be inked together in $0.55\times0.55\approx30\\%$ of them. In the
actual data, both are inked in 54% of pullovers—nearly as often as either
pixel alone. A pullover's hem either reaches row 26 or stops short of it, so
these two neighboring pixels act almost like a single feature recorded
twice. The model's samples, by construction, match the product.

#### Test Accuracy <a id="test-accuracy" name="test-accuracy"></a>

To classify the test set, we use the affine form
[Eq. 36.11.4](#eq_mdl-naive_bayes_affine). We compute the weights $w\_{iy}$ and
offsets $b\_y$ from `P_xy` and `P_y`, score every test image against all ten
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
[Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics), the error is dominated by bias rather than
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
error $\sqrt{\hat p(1-\hat p)/n}$ ([Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)). For
$\hat p=0.706$ and $n=10{,}000$,

$$\sqrt{\frac{0.706\cdot0.294}{10^4}}\approx0.0046,\qquad 1.96\times0.0046\approx0.009,$$

giving a 95% confidence interval extending about $0.9$ percentage points in
either direction. The bootstrap ([Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)) provides a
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
$71\\%\pm0.9$ points; the digits after the decimal point in "70.59%" are
sampling noise. Note that when comparing two classifiers on the exact same
test set, their errors are correlated, so a paired analysis of per-image
differences is much sharper than comparing two separate confidence intervals
(exercise [Paired comparison](#ex_mdl-naive-bayes-paired-comparison)).

#### Confusions and Weights <a id="confusions-and-weights" name="confusions-and-weights"></a>

Overall accuracy tells us how often the classifier errs; the confusion
matrix of [Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification) tells us *how* it errs. Following the
convention of [Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch), rows correspond to predicted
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
[Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch)—the four upper-body garments and the three
types of footwear—but the counted model fares far worse on the upper-body
group: softmax regression recognized shirts 40% to 60% of the time, while
naive Bayes manages only about one in six.

Is 71% simply the ceiling for a linear classifier on binary pixels? Softmax
regression defines hyperplanes of the exact same form, but chooses its
weights by minimizing the cross-entropy of $p(y\mid\mathbf x)$. Let us train
softmax regression on these same binary pixels with minibatch stochastic
gradient descent so that only the fitting procedure differs. The update uses
the result from [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax) that the gradient of the cross-entropy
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
$\mathbf w\_{\text{pullover}}-\mathbf w\_{\text{coat}}$: whenever pixel $i$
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
because marginalizing $p(x\_i\mid y)$ over both values of an unobserved $x\_i$
sums to $1$. Softmax regression has no corresponding marginalization rule
and must impute values for the missing pixels
(exercise [Missing pixels](#ex_mdl-naive-bayes-missing-pixels)).

#### Calibration <a id="calibration" name="calibration"></a>

The class scores do more than rank the ten classes. Exponentiating them
recovers the Bayes numerators, and normalizing recovers the denominator
$p(\mathbf x)$ we dropped earlier, so the model's posterior probabilities
are simply the softmax of its scores:

$$p(y\mid\mathbf x)=\frac{\exp s\_y(\mathbf x)}{\sum\_{y'}\exp s\_{y'}(\mathbf x)}.$$

Every prediction therefore comes with a stated confidence, namely the
largest of these posterior probabilities. As in [Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification),
a classifier is *calibrated* when its stated confidences match empirical
frequencies: among all predictions made with confidence $c$, a fraction $c$
should actually be correct. To test calibration, we group the test images
into confidence bins and compare the average claimed confidence with the
actual accuracy in each bin.

The *expected calibration error* (ECE) condenses this table into a single
number: the weighted average of the gap between claimed confidence and
achieved accuracy across bins, weighted by the fraction of test images in
each bin. Below we compute the softmax in its numerically stable form by
subtracting the largest score first ([Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-stable-softmax)),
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
with under 0.03 for softmax regression in [Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification). The
ranking of confidences still carries useful signal, since accuracy rises
from bin to bin, but the stated probabilities cannot be taken at face value.

The culprit is the same phenomenon we saw at the pullover hem: correlated
pixels are counted as independent pieces of evidence. The simplest version
of this failure is a single feature duplicated several times, and the
arithmetic takes three lines. Consider two classes with priors $\pi\_0$ and
$\pi\_1$ and a feature $x$ with likelihood ratio
$r(x)=p(x\mid y=1)/p(x\mid y=0)$. Suppose our dataset contains $k$ identical
copies of $x$. Because all $k$ copies always agree, they carry no more
information than a single copy, so the true log posterior odds are
$\log(\pi\_1/\pi\_0)+\log r(x)$. Naive Bayes, however, treats the copies as
conditionally independent, multiplies $k$ identical factors $p(x\mid y)$,
and reports

$$\log\frac{\pi\_1}{\pi\_0}+k\log r(x).$$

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
$\pi\_1/\pi\_0=1/5$ and $r=4$, a single copy gives posterior odds of $4/5$ and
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
here. Temperature scaling ([Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification)) divides every class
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

On Fashion-MNIST, this counted classifier reaches about $71\\%\pm0.9$
percentage points, twelve points below softmax regression fitted directly on
the same binary pixels. It reports an average confidence of 99%, because
correlated pixels are treated as independent evidence and duplicated
evidence multiplies the log-odds. That extreme overconfidence shows why
calibration should be checked whenever a classifier's probabilities are used
in practice.

### Exercises <a id="exercises-11" name="exercises-11"></a>

1. <a id="ex_mdl-naive-bayes-xor" name="ex_mdl-naive-bayes-xor"></a>**XOR and the naive assumption.** The four points $(0,0)$, $(0,1)$,
   $(1,0)$ and $(1,1)$ carry the labels $y=x\_1\oplus x\_2$, that is $0$, $1$,
   $1$ and $0$. Each point occurs once in the training set.
    1. Compute the maximum-likelihood estimates of $p(y)$ and
       $\theta\_{iy}=p(x\_i=1\mid y)$, and the class scores of all four
       points. Which predictions does the naive Bayes rule
       [Eq. 36.11.2](#eq_mdl-naive_bayes) make?
    1. Show that no choice of Bernoulli naive Bayes parameters classifies all
       four points correctly, using the affine form
       [Eq. 36.11.4](#eq_mdl-naive_bayes_affine) of the scores. Why can degenerate parameters
       $\theta\_{iy}\in\\{0,1\\}$ not help? (Each class must give positive
       probability to its own two points.)
    1. Replace the two factors $p(x\_1\mid y)\\,p(x\_2\mid y)$ by a joint table
       $p(x\_1,x\_2\mid y)$. In the language of Bayesian networks
       (Koller & Friedman, 2009), this adds the edge between $x\_1$ and
       $x\_2$ that the right panel of Figure: Conditional-independence structures
       shows. Estimate this model from the four points and show that it
       classifies them correctly. Why is its class score no longer affine in
       $\mathbf x$?
    1. Within one class, let $x\_1$ and $x\_2$ be independent fair bits and let
       $x\_3=x\_1\oplus x\_2$. Show that every pair of the three features is
       independent. Compare the probability of each of the eight patterns
       with the product of the three marginals. Why can a check of all
       pairwise correlations within a class not confirm the assumption
       [Eq. 36.11.1](#eq_mdl-naive_assumption)?

1. <a id="ex_mdl-naive-bayes-discussion-after-eqref-eq" name="ex_mdl-naive-bayes-discussion-after-eqref-eq"></a>**Naive Bayes as logistic regression.** Consider two classes
   $y\in\\{0,1\\}$ with the prior $\pi\_1=p(y=1)$ and the Bernoulli parameters
   $\theta\_{iy}=p(x\_i=1\mid y)$.
    1. Show that the naive Bayes posterior is
       $p(y=1\mid\mathbf x)=\mathrm{sigmoid}(\mathbf w^\top\mathbf x+b)$
       with $\mathrm{sigmoid}(z)=1/(1+e^{-z})$ and
       $w\_i=\log\frac{\theta\_{i1}(1-\theta\_{i0})}{\theta\_{i0}(1-\theta\_{i1})}$.
       Express $b$ through the $\theta\_{iy}$ and $\pi\_1$. Which sign does $w\_i$
       have for a pixel that is inked more often in class $1$ than in class
       $0$?
    1. Show that, conversely, every pair $(\mathbf w,b)$ arises from some
       choice of $\theta\_{iy}\in(0,1)$ and $\pi\_1\in(0,1)$. Naive Bayes and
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
       $$\log p(y)-\sum\_{i=1}^d\left[\frac{(x\_i-\mu\_{iy})^2}{2\sigma\_{iy}^2}+\frac12\log\left(2\pi\sigma\_{iy}^2\right)\right].$$
       Show that the boundary between two classes is a quadratic surface
       without cross terms $x\_ix\_j$.
    1. Two classes in two dimensions have equal priors and the
       class-conditionals $\mathcal N(\mathbf 0,\boldsymbol\Sigma\_+)$ and
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma\_-)$ with
       $\boldsymbol\Sigma\_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\\\\pm\rho&1\end{smallmatrix}\right)$
       for some $0\lt \rho\lt 1$. Show that the difference of the two class scores
       is $2\rho x\_1x\_2/(1-\rho^2)$, so that the Bayes classifier assigns
       class $+$ exactly when $x\_1x\_2\gt 0$, and that each single score also
       depends on $x\_1^2+x\_2^2$. The two classes have the same marginals, so
       Gaussian naive Bayes is at chance even with unlimited data. Under
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma\_+)$,
       $P(x\_1x\_2\gt 0)=\frac12+\frac1\pi\arcsin\rho$ (Sheppard's formula). Find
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
       word occurs by $(n\_{iy}+1)/(n\_y+2)$, where $n\_{iy}$ counts the
       class-$y$ documents that contain word $i$.
    1. Classify the document "goal match poll poll" with both models. Which
       words drive each decision?
    1. Concatenate a document with itself $k$ times. How do the log posterior
       odds of the two models change? In real text, a word that has occurred
       once in a document tends to occur again (Church & Gale, 1995), a
       finding that exercise [Burstiness of word counts](33_chapter_mdl-probability-statistics-03-distributions.md#ex_mdl-distributions-word-burstiness)
       of [Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions) reproduces. Which assumption of the
       multinomial model does this violate?

1. <a id="ex_mdl-naive-bayes-paired-comparison" name="ex_mdl-naive-bayes-paired-comparison"></a>[code] **Paired comparison.** The text compared naive Bayes with softmax
   regression by their accuracies, `pred` against `pred_sr`.
    1. Bootstrap the per-image difference in correctness, using the same
       resampled indices for both models, and report a 95% interval for the
       difference of the accuracies.
    1. Compare the width of this interval with that of the two marginal
       intervals and with the unpaired standard error
       $\sqrt{p\_1(1-p\_1)/n+p\_2(1-p\_2)/n}$. Compute the correlation of the two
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
       for $q\in\\{1,0.75,0.5,0.25,0\\}$. How does the over-count depend on the
       correlation of the copies?
    1. Show that dividing every class score by $T=k$ before the softmax
       restores the correct posterior in (a). Why are equal priors needed
       for this? (The prior term is divided by $k$ too.)

1. <a id="ex_mdl-naive-bayes-label-shift" name="ex_mdl-naive-bayes-label-shift"></a>[code] **Label shift.** Under label shift
   ([Section 3.6](08_chapter_linear-classification-02-environment-and-distribution-shift.md#sec_environment-and-distribution-shift)), the target prior
   $p\_T(y)$ differs from the source prior $p\_S(y)$, while
   $p(\mathbf x\mid y)$ stays the same.
    1. Show that the posterior under the target prior is
       $p\_T(y\mid\mathbf x)\propto p\_S(y\mid\mathbf x)\\,p\_T(y)/p\_S(y)$. Why
       does naive Bayes need no retraining to use it?
    1. Build a test set in which pullovers make up 90% of the images: all
       1,000 test pullovers and 111 images drawn at random from the other
       classes. Compare the accuracy of `pred` on it with that of the
       corrected rule of (a), with $p\_T(\text{pullover})=0.9$ and
       $p\_T(y)=1/90$ for every other class.
    1. The correction adds $\log 9\approx2.2$ nats to the pullover score and
       subtracts $2.2$ from the others. Compare this with the score gaps of
       the `#mdl-naive-bayes-calibration-3` cell and explain the size of the
       change you measured in (b).

1. <a id="ex_mdl-naive-bayes-temperature-scaling" name="ex_mdl-naive-bayes-temperature-scaling"></a>[code] **Temperature scaling.** ● Exercise
   [Duplicated and correlated evidence](#ex_mdl-naive-bayes-duplicated-features) shows that dividing the
   class scores by $T=k$ undoes a $k$-fold duplication of features. For
   Fashion-MNIST the effective duplication is unknown, and temperature
   scaling (Guo et al., 2017) fits $T$ on held-out data
   instead: the posterior becomes the softmax of $s\_y(\mathbf x)/T$.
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
       visible pixels is $\log p(y)+\sum\_{i\text{ visible}}\log p(x\_i\mid y)$.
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
       inequality ([Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization)) and a union bound to show that
       all $2d$ unsmoothed estimates $\hat\theta\_{iy}$ of a two-class model
       lie within $\varepsilon$ of their population values with probability
       at least $1-\delta$ when
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Evaluate the bound for $d=784$, $\varepsilon=0.05$ and $\delta=0.05$.
    1. A uniform bound on $|\hat\theta\_{iy}-\theta\_{iy}|$ does not by itself
       bound the change of the class scores. Why not, for the pixels with
       $\theta\_{iy}$ close to $0$ or $1$, such as the corner pixel that
       carries the largest pullover-coat weight in the text? What must be
       assumed about the $\theta\_{iy}$ for the scores to converge at the rate
       of the parameters?
    1. Restrict the data to pullovers and coats. For the total training-set
       sizes $n\in\\{10,20,50,100,200,500,1000,2000,5000\\}$ and for all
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
       $\mathrm{Bernoulli}(\theta\_{iy})$, with the $\theta\_{iy}$ estimated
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
tests of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) under the messy conditions of real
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

In [Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables), we noted that a random variable with a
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

As [Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables) notes, the average of independent
Cauchy draws has the exact same Cauchy distribution, and exercise
[Averages of heavy tails](33_chapter_mdl-probability-statistics-01-random-variables.md#ex_mdl-random-variables-heavy-tail-averages) shows that averages of
variables with power-law tails settle down far more slowly than the familiar
$1/\sqrt{n}$ rate. If they do not approach a Gaussian, what
do they converge to? When the tail $P(|X| \gt  x)$ decays like $x^{-\alpha}$ with
$0 \lt  \alpha \lt  2$, the variance is infinite, and properly centered sums scaled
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

In [Origins of the Softmax](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#subsec_mdl-softmax-origins), we derived the softmax by adding
independent Gumbel noise to each option's score. A consequence of that
independence is that the odds ratio between any two choices,
$p\_i / p\_j = e^{z\_i - z\_j}$, ignores every other option on the menu. That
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

The confidence intervals and hypothesis tests of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics)
leaned on three conveniences: a Gaussian approximation, a known model for the
errors, or a sample size fixed before seeing the data. The three topics below
each show what happens when we give up one of those crutches.

#### Better Bootstrap Intervals <a id="better-bootstrap-intervals" name="better-bootstrap-intervals"></a>

The simple percentile bootstrap of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) inherits any
bias or skewness in the resampled estimates, so on small samples or skewed
statistics its actual coverage can fall noticeably short of its nominal level.
Two refinements fix most of the gap. The *studentized* bootstrap resamples the
self-normalized pivot $(\hat\theta^\ast - \hat\theta)/\widehat{\textrm{se}}^\ast$
rather than $\hat\theta^\ast$ itself, while the *BCa* (bias-corrected and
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

The $z$-test of [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) assumes that you chose the sample
size $n$ before looking at a single outcome. If instead you peek at a running
experiment after every batch and stop the moment $p \lt  0.05$, a false alarm
becomes virtually certain if you watch long enough. Exercise
[Peeking at a running test](33_chapter_mdl-probability-statistics-05-statistics.md#ex_mdl-statistics-peeking) builds a Gaussian mixture martingale test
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

In [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation), we worked with a single Markov
chain, the random-walk Metropolis algorithm, on a two-parameter posterior. Real
Bayesian models have thousands or millions of parameters, which calls for
sharper samplers and scalable approximations.

#### Gibbs Sampling and Hamiltonian Monte Carlo <a id="gibbs-sampling-and-hamiltonian-monte-carlo" name="gibbs-sampling-and-hamiltonian-monte-carlo"></a>

Random-walk Metropolis ([Markov Chain Monte Carlo](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayes-mcmc)) requires tuning a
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

Every algorithm in [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation) evaluates the full
log-joint across the entire dataset at every step, and the Laplace
approximation requires storing and inverting a $d \times d$ Hessian. Neither
is feasible for a neural network with millions of parameters and millions of
training examples. *Stochastic-gradient Langevin dynamics* adapts the
unadjusted Langevin update of exercise
[Langevin proposals](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#ex_mdl-bayesian-computation-mala) by plugging in minibatch gradients
and a shrinking step size, trading away the Metropolis acceptance check for a
per-step cost identical to ordinary SGD (Welling & Teh, 2011). Laplace
approximations scale up in a different way, by keeping only the most
informative slice of the curvature: a Kronecker-factored block per layer, or
the Hessian of the last layer alone. Daxberger et al. (2021)
show that these lightweight approximations often match far costlier Bayesian
methods at a tiny fraction of the compute.

### Concentration and Learning Theory <a id="concentration-and-learning-theory" name="concentration-and-learning-theory"></a>

The first two topics below generalize the tools of
[Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization) and
[Section 36.10](#sec_mdl-generalization-bounds) beyond simple averages and Rademacher
complexity. The last two take up the puzzle on which our theory sections
closed: how to prove guarantees for the specific solution an algorithm
actually finds, rather than for the worst function lurking in its hypothesis
class.

#### Bounded Differences and Lipschitz Functions <a id="bounded-differences-and-lipschitz-functions" name="bounded-differences-and-lipschitz-functions"></a>

The Chernoff method in [Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization) relies
on having a sum of independent terms. Many quantities we care about, such as
the largest gap between true risk and empirical risk across a whole model
class, depend on independent inputs without being simple sums. *McDiarmid's
inequality* generalizes Hoeffding's bound to such functions: replace "each
term lies in an interval of length $c\_i$" with "changing input $i$ alone moves
the function by at most $c\_i$," and the very same tail bound
$e^{-2t^2/\sum\_i c\_i^2}$ still holds, proved by replacing the product of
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
$D\_{\textrm{KL}}(Q\\|P)/n$ under a square root (McAllester, 1999). Even
if the full hypothesis class is enormous, a posterior that stays close to the
prior pays only a small complexity penalty. Building on this idea,
Dziugaite & Roy (2017) optimized a Gaussian posterior around the weights
found by SGD and produced nonvacuous generalization bounds on a binary MNIST
task for stochastic networks with far more parameters than training examples.

#### Algorithmic Stability <a id="algorithmic-stability" name="algorithmic-stability"></a>

The random-label experiment ([Random Labels](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#subsec_random_labels)) makes clear that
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
[Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo) then alternates between computing class
posteriors for the unlabeled examples and updating the word or pixel counts
using those posteriors as fractional labels.
Nigam et al. (2000) demonstrated substantial accuracy gains
in text classification when only a handful of documents were labeled, while
also warning that unlabeled data can hurt when the generative model fits the
data poorly.

### General Probability and Statistics Resources <a id="general-probability-and-statistics-resources" name="general-probability-and-statistics-resources"></a>

**Books**

- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/): an inviting introduction to random variables, expectation, conditioning, and the named distributions of [Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables) and [Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions); a free PDF accompanies Harvard's Stat 110.
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): Chapter 6 offers a self-contained review of probability and distributions, including the exponential family of [Section 36.4](33_chapter_mdl-probability-statistics-04-the-exponential-family.md#sec_mdl-exponential-family).
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): a crisp, computer-scientist-friendly treatment of estimation, testing, confidence intervals, and the bootstrap, covering [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics) and [Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood); the companion page includes errata, code, and datasets.
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/): explores the bootstrap, large-scale testing, and the relationship between frequentist and Bayesian inference, complementing [Section 36.5](33_chapter_mdl-probability-statistics-05-statistics.md#sec_mdl-statistics).
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): covers the exponential family, mixture models and EM ([Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)), and the Laplace and variational approximations of [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation); Microsoft Research provides a free PDF.
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html): develops machine learning through probability and decision theory, including MAP estimation ([Section 36.6](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-maximum_likelihood)) and generative classifiers ([Section 36.11](#sec_mdl-naive_bayes)), with a free draft and runnable notebooks.
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html): weaves inference together with information theory; its chapters on Laplace's method, Monte Carlo methods, and variational inference accompany [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation).
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): covers priors, posteriors, Markov chain Monte Carlo with its diagnostics, and practical Bayesian workflow for [Section 36.8](33_chapter_mdl-probability-statistics-07-bayesian-computation.md#sec_mdl-bayesian-computation); the third edition is available as a free PDF.
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): develops concentration inequalities, sub-Gaussian variables, and high-dimensional geometry, extending [Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization).
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): derives uniform convergence, Rademacher complexity, and margin bounds as in [Section 36.10](#sec_mdl-generalization-bounds); the authors provide a free PDF.

**Courses and video lectures**

- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): provides lecture videos, problem sets, and more than 250 practice problems with solutions for [Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables) and [Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions).
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube): contains the complete lecture series on probability, distributions, and conditioning.

**Tutorials and notes**

- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): reviews random variables, expectation, variance, Gaussian distributions, and multivariate probability for machine learning, serving as a concise companion to [Section 36.1](33_chapter_mdl-probability-statistics-01-random-variables.md#sec_mdl-random_variables).

[Discussions](https://d2l.discourse.group/t/36864)
