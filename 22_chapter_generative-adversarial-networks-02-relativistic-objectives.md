# Generative Adversarial Networks — Part 2 of 3

Part 2 of 3 of [Generative Adversarial Networks](22_chapter_generative-adversarial-networks.md).

## Relativistic Objectives <a id="sec_gan_relativistic" name="sec_gan_relativistic"></a>

A standard classifier critic scores each sample against a fixed zero threshold ($D(x') \gt  0$). In many settings, however, pairwise comparisons are more natural than absolute scores—much like Bradley–Terry preference models ([Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized)), which turn the score difference between two candidates into a win probability. Jolicoeur-Martineau (2019) introduced *relativistic* GAN critics that take a real sample $x \sim p$ and a generated sample $x' \sim q$ and predict which one is real from their score difference $D(x) - D(x')$.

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
\Phi(D) \\;=\\; \mathbb{E}\_{x \sim p,\\; x' \sim q}\big[\log \sigma\big(D(x) - D(x')\big)\big].
$$

<p align="right">(16.3.1)</p>

<a id="eq_gan_rp" name="eq_gan_rp"></a>

The critic maximizes $\Phi(D)$ (minimizes $-\Phi(D)$). On a minibatch, `rpgan_loss_D` averages $-\log \sigma(D(x\_i) - D(x'\_i)) = \mathrm{softplus}(D(x'\_i) - D(x\_i))$ over aligned pairs $(x\_i, x'\_i)$, while `rpgan_loss_G` implements the non-saturating generator loss by swapping the arguments:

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

Unlike a single-sample classifier whose zero threshold is fixed by the log loss, a pairwise ranking objective depends only on differences $D(x) - D(x')$ (Figure: Single-sample thresholding (left) versus pairwise difference scoring…). Adding any constant $b$ to $D$ leaves $\Phi(D + b) = \Phi(D)$ unchanged. Consequently, the sign of an individual score $D(x')$ is arbitrary; the natural accuracy metric is instead the pairwise ranking accuracy $P(D(x) \gt  D(x'))$.

![Single-sample thresholding (left) versus pairwise difference scoring (right). Shifting all critic scores by a constant $b$ alters single-sample classification against zero, but leaves pairwise differences $D(x) - D(x')$ invariant.](img/mdl-gan-pairing.svg)

<a id="fig_gan_pairing" name="fig_gan_pairing"></a>

In the single-sample log-loss objective, maximizing $V(D)$ decoupled pointwise across $x$. In [Eq. 16.3.1](#eq_gan_rp), all points are coupled through the differences $D(x) - D(x')$, but concavity still yields a closed-form optimum.

**Proposition.** *$\Phi(D)$ is concave in $D$, and when $p$ and $q$ share the same support, it is maximized by $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, uniquely up to an additive constant.*

**Proof.** Because $D \mapsto D(x) - D(x')$ is linear and $\log \sigma$ is strictly concave, $\Phi(D)$ is concave in $D$ and strictly concave in the score differences. Taking the functional derivative of $\Phi(D)$ with respect to $D(t)$ (where $t$ appears both as the real sample $x$ and as the generated sample $x'$) and using $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ gives:

$$
\begin{aligned}
\frac{\delta \Phi}{\delta D(t)}
&= p(t)\\, \mathbb{E}\_{x' \sim q}\big[\sigma(D(x') - D(t))\big] \\
&\quad - q(t)\\, \mathbb{E}\_{x \sim p}\big[\sigma(D(t) - D(x))\big].
\end{aligned}
$$

<p align="right">(16.3.2)</p>

<a id="eq_gan_rp_stationarity" name="eq_gan_rp_stationarity"></a>

Evaluating at $D = \lambda = \log \rho$ (where $\rho = p/q$) gives $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. Using $q\rho = p$, both terms in [Eq. 16.3.2](#eq_gan_rp_stationarity) equal $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\\,dx$, so $\frac{\delta \Phi}{\delta D(t)} = 0$ everywhere. By strict concavity of $\log \sigma$ in the score differences, $D^\star = \lambda + c$ is the unique maximizer up to a constant shift $c$. $\blacksquare$

### The Pairing Divergence <a id="the-pairing-divergence" name="the-pairing-divergence"></a>

#### A Two-State Example <a id="a-two-state-example" name="a-two-state-example"></a>

To see how the optimal value of $\Phi(D)$ relates to the Jensen–Shannon divergence, consider a two-state space $\\{0, 1\\}$ with $p = (0.8, 0.2)$ and $q = (0.2, 0.8)$. An ordered pair $(a\_1, a\_2)$ drawn with the real sample first follows the product distribution $P(a\_1, a\_2) = p(a\_1)q(a\_2)$, whereas a pair with the real sample second follows $Q(a\_1, a\_2) = q(a\_1)p(a\_2)$:

| pair $(a\_1, a\_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |
|:--|:--|:--|:--|:--|
| $P = p \otimes q$ (real first) | 0.16 | 0.16 | 0.64 | 0.04 |
| $Q = q \otimes p$ (real second) | 0.16 | 0.16 | 0.04 | 0.64 |

Tied pairs $(0, 0)$ and $(1, 1)$ carry no information about which element is real, while mixed pairs $(0, 1)$ and $(1, 0)$ identify the real element with posterior probability $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (compared to $0.80$ from observing a single sample). At the optimal score difference $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, the gain over random guessing ($\Phi(0) = -\log 2$) is $\sup\_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H\_b(\tfrac{1}{17})\big) \approx 0.319$ nats—which is $1.66\times$ larger than $\mathrm{JS}(p, q) = \log 2 - H\_b(0.8) \approx 0.193$ nats, and exactly equal to $\mathrm{JS}(P, Q)$ between the two pair distributions $P$ and $Q$:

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

We can prove this equivalence in general by viewing the ordered pair $(a\_1, a\_2) \in \mathcal{X} \times \mathcal{X}$ as a single observation drawn either from $P = p \otimes q$ (real first) or from $Q = q \otimes p$ (real second), and considering the standard log-loss objective of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan) on $\mathcal{X} \times \mathcal{X}$ with a pair critic $\mathcal{D}(a\_1, a\_2)$:

$$
\begin{aligned}
V\_{P,Q}(\mathcal{D})
&= \mathbb{E}\_{(a\_1, a\_2) \sim P}\big[\log \sigma(\mathcal{D}(a\_1, a\_2))\big] \\
&\quad + \mathbb{E}\_{(a\_1, a\_2) \sim Q}\big[\log \sigma(-\mathcal{D}(a\_1, a\_2))\big].
\end{aligned}
$$

**Lemma (Lifting to Product Space).** *Let $P = p \otimes q$ and $Q = q \otimes p$. Then:*

1. *The log density ratio on the product space separates additively: $\log \frac{dP}{dQ}(a\_1, a\_2) = \lambda(a\_1) - \lambda(a\_2)$.*
2. *Every antisymmetric difference critic $\mathcal{D}(a\_1, a\_2) = D(a\_1) - D(a\_2)$ satisfies $V\_{P,Q}(\mathcal{D}) = 2\\,\Phi(D)$.*
3. *Restricting $\mathcal{D}$ to difference critics $D(a\_1) - D(a\_2)$ does not reduce the supremum: $\sup\_{\mathcal{D}} V\_{P,Q}(\mathcal{D}) = \sup\_{D} V\_{P,Q}\big(D(a\_1) - D(a\_2)\big)$.*

**Proof.** (1) follows immediately from $\frac{dP}{dQ}(a\_1, a\_2) = \frac{p(a\_1)q(a\_2)}{q(a\_1)p(a\_2)} = \frac{\rho(a\_1)}{\rho(a\_2)}$. For (2), under $Q$ we have $(a\_1, a\_2) \sim q \otimes p$ and $-\mathcal{D}(a\_1, a\_2) = D(a\_2) - D(a\_1)$, so both expectations in $V\_{P,Q}(\mathcal{D})$ equal $\Phi(D)$. For (3), the unconstrained maximizer of $V\_{P,Q}(\mathcal{D})$ is $\mathcal{D}^\star(a\_1, a\_2) = \log \frac{dP}{dQ}(a\_1, a\_2)$, which by (1) already has the difference form $\lambda(a\_1) - \lambda(a\_2)$. $\blacksquare$

(Note that Property 3 relies specifically on the logarithmic link of the logistic payoff; for other payoffs such as least squares, the optimal pair critic is a nonlinear function of $\lambda(a\_1) - \lambda(a\_2)$ that is not additively separable; see Exercise [Separability of the pair critic](#ex_relativistic-separability-choice-loss-replace).)

**Theorem.** *The calibrated pairing divergence $d\_{\mathrm{Rp}}(p, q) := \sup\_D \Phi(D) + \log 2$ satisfies*

$$
\begin{aligned}
d\_{\mathrm{Rp}}(p, q)
&= \mathrm{JS}\big(p \otimes q,\\; q \otimes p\big) \\
&= H\Big(\tfrac{1}{2}\big(p \otimes q + q \otimes p\big)\Big) - H(p) - H(q).
\end{aligned}
$$

<p align="right">(16.3.3)</p>

<a id="eq_gan_rp_value" name="eq_gan_rp_value"></a>

**Proof.** Combining Parts 2 and 3 of the Lifting Lemma with the Jensen–Shannon minimax identity $\sup\_{\mathcal{D}} V\_{P,Q}(\mathcal{D}) = 2\\,\mathrm{JS}(P, Q) - 2\log 2$ ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) gives $2\sup\_D \Phi(D) = \sup\_{\mathcal{D}} V\_{P,Q}(\mathcal{D}) = 2\\,\mathrm{JS}(P, Q) - 2\log 2$, proving the first equality. Applying the entropy-gap identity $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) and using $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ yields the second equality. $\blacksquare$

Substituting $D^\star = \lambda$ directly into [Eq. 16.3.1](#eq_gan_rp) also yields the explicit expectation form:

$$
\begin{aligned}
d\_{\mathrm{Rp}}(p, q)
&= \log 2 - \mathbb{E}\_{x \sim p,\\; x' \sim q}\Big[\log\Big(1 + \frac{q(x)\\, p(x')}{p(x)\\, q(x')}\Big)\Big],
\end{aligned}
$$

<p align="right">(16.3.4)</p>

<a id="eq_gan_rp_explicit" name="eq_gan_rp_explicit"></a>

and the mutual-information identity $\mathrm{JS}(P, Q) = I((a\_1, a\_2); y)$ ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) on the pair space shows that for a randomly ordered pair $(a\_1, a\_2)$ with ordering label $y \in \\{0, 1\\}$,

$$
\begin{aligned}
d\_{\mathrm{Rp}}(p, q) &= I\big((a\_1, a\_2);\\, y\big) = \log 2 - H\big(y \mid a\_1, a\_2\big).
\end{aligned}
$$

<p align="right">(16.3.5)</p>

<a id="eq_gan_rp_mi" name="eq_gan_rp_mi"></a>

#### Information Bounds <a id="subsec_gan_rp_bounds" name="subsec_gan_rp_bounds"></a>

Using [Eq. 16.3.5](#eq_gan_rp_mi), we can relate $d\_{\mathrm{Rp}}(p, q)$ directly to $\mathrm{JS}(p, q)$. Each marginal element $a\_k$ of the randomly ordered pair has distribution $m = (p+q)/2$ and carries $I(a\_k; y) = \mathrm{JS}(p, q)$ nats about the ordering label $y$, while $a\_1$ and $a\_2$ are conditionally independent given $y$ ($H(a\_2 \mid a\_1, y) = H(a\_2 \mid y)$). By the chain rule of mutual information:

$$
\begin{aligned}
d\_{\mathrm{Rp}}(p, q) &= I(a\_1; y) + I(a\_2; y \mid a\_1) \\
&= I(a\_1; y) + I(a\_2; y) - I(a\_1; a\_2) \\
&= 2\\, \mathrm{JS}(p, q) - I(a\_1; a\_2).
\end{aligned}
$$

Because $I(a\_2; y \mid a\_1) \geq 0$, $I(a\_1; a\_2) \geq 0$, and $d\_{\mathrm{Rp}}(p, q) \leq \log 2$, we obtain the tight sandwich bounds:

$$
\begin{aligned}
\mathrm{JS}(p, q) &\leq d\_{\mathrm{Rp}}(p, q) \leq \min\big(2\\,\mathrm{JS}(p, q),\\, \log 2\big).
\end{aligned}
$$

Near equilibrium ($q \to p$), $I(a\_1; a\_2)$ is fourth-order in $p - q$ while $\mathrm{JS}(p, q)$ is second-order, so $d\_{\mathrm{Rp}}(p, q) \approx 2\\,\mathrm{JS}(p, q)$ (Exercise [Gap between $d\_{\mathrm{Rp}}$ and $2\\,\mathrm{JS}(p, q)$](#ex_relativistic-gap-twice-js)). When $p$ and $q$ have disjoint supports, both $\mathrm{JS}(p, q)$ and $d\_{\mathrm{Rp}}(p, q)$ saturate at $\log 2$.

### Ranking and Mode Coverage <a id="ranking-and-mode-coverage" name="ranking-and-mode-coverage"></a>

#### The Relativistic Rank Weight <a id="the-relativistic-rank-weight" name="the-relativistic-rank-weight"></a>

Differentiating $\Phi(D)$ with respect to the generator parameters $\theta$ through $x' = G(z)$ yields:

$$
\begin{aligned}
\nabla\_\theta \Phi &= -\\,\mathbb{E}\_{z}\big[w\_{\textrm{Rp}}(G(z))\\, \nabla\_\theta D(G(z))\big], \\
w\_{\textrm{Rp}}(x') &= \mathbb{E}\_{x \sim p}\big[\sigma\big(D(x') - D(x)\big)\big].
\end{aligned}
$$

<p align="right">(16.3.6)</p>

<a id="eq_gan_rp_weights" name="eq_gan_rp_weights"></a>

In the saturating zero-sum formulation (minimizing $\Phi$), each generated sample is pushed along $\nabla\_\theta D(G(z))$ with weight $w\_{\textrm{Rp}}(x')$—the softened probability that $x'$ outranks a randomly drawn real sample $x \sim p$. In the non-saturating formulation (`rpgan_loss_G`, minimizing $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), the weight becomes $1 - w\_{\textrm{Rp}}(x') = \mathbb{E}\_{x \sim p}[\sigma(D(x) - D(x'))]$. Unlike the single-sample weights $\sigma(\pm D(x'))$, which compare $D(x')$ only against zero, the relativistic weight compares $D(x')$ against the distribution of real scores $D(x)$ and is invariant to constant shifts of $D$.

#### Fixed-Pairing versus All-Pairs Landscapes <a id="subsec_gan_rp_landscapes" name="subsec_gan_rp_landscapes"></a>

Does pairwise ranking eliminate mode-dropping local minima? Sun et al. (2020) analyzed the discrete setting of $n$ distinct real points $x\_1, \ldots, x\_n$ and $n$ freely movable generated points $x'\_1, \ldots, x'\_n$ evaluated at the exact best-response critic $D$:

$$
\begin{aligned}
\mathcal{E}\_{\mathrm{GAN}} &= \sup\_D \tfrac{1}{2n} \textstyle\sum\_{i} \big[\log \sigma(D(x\_i)) + \log \sigma(-D(x'\_i))\big],\\
\mathcal{E}\_{\mathrm{diag}} &= \sup\_D \tfrac{1}{n} \textstyle\sum\_{i} \log \sigma\big(D(x\_i) - D(x'\_i)\big),\\
\mathcal{E}\_{\mathrm{all}} &= \sup\_D \tfrac{1}{n^2} \textstyle\sum\_{i, j} \log \sigma\big(D(x\_i) - D(x'\_j)\big).
\end{aligned}
$$

<p align="right">(16.3.7)</p>

<a id="eq_gan_rp_landscape" name="eq_gan_rp_landscape"></a>

Here $\mathcal{E}\_{\mathrm{GAN}}$ is the classic single-sample objective, $\mathcal{E}\_{\mathrm{diag}}$ is the *fixed-pairing* objective (where real point $x\_i$ is permanently paired with generated point $x'\_i$), and $\mathcal{E}\_{\mathrm{all}}$ averages over all $n^2$ real–generated pairs. A configuration where all $x'\_i$ land on real points but at least two coincide (leaving some real point uncovered) is called a *collision*. Sun et al. (2020) proved that every collision ($n^n - n!$ of them) is a strict local minimum of $\mathcal{E}\_{\mathrm{GAN}}$, whereas $\mathcal{E}\_{\mathrm{diag}}$ has a non-increasing escape path from every collision to the global minimum $-\log 2$.

We can verify this directly for $n = 2$ and $n = 3$. With empirical distributions $\hat p$ and $\hat q$, $\mathcal{E}\_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ and $\mathcal{E}\_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, while $\mathcal{E}\_{\mathrm{diag}}$ equals $-\log 2$ times the fraction of directed edges $i \to \text{gen}[i]$ that lie on a cycle (Exercise [Fixed coupling versus random re-pairing](#ex_relativistic-random-repairing)).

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

Moving $x'\_2$ from $0$ to $0.1$ raises the classical and all-pairs losses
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

Running `count_bad_minima` for $n \in \\{2, 3\\}$ compares the number of
suboptimal strict local minima under each objective against the theoretical
collision count $n^n - n!$:

<a id="relativistic-paired-landscapes-3" name="relativistic-paired-landscapes-3"></a>

```python
for n in (2, 3):
    c = count_bad_minima(n)
    print(f'n = {n}: classical {c[0]}, all pairs {c[1]}, paired {c[2]};  '
          f'n^n - n! = {n**n - math.factorial(n)}')
```

Crucially, the enumeration shows that while the fixed-coupling loss $\mathcal{E}\_{\mathrm{diag}}$ has zero collision minima, the all-pairs loss $\mathcal{E}\_{\mathrm{all}}$ has all $n^n - n!$ collision minima—just like $\mathcal{E}\_{\mathrm{GAN}}$. Because standard minibatch training resamples independent real and generated minibatches at every step, its expected objective over random pairings is $\mathcal{E}\_{\mathrm{all}}$, not $\mathcal{E}\_{\mathrm{diag}}$ (Exercise [Fixed coupling versus random re-pairing](#ex_relativistic-random-repairing)). Thus, the landscape theorem of Sun et al. (2020) applies only to a fixed one-to-one coupling, and any mode-coverage benefit of minibatch RpGAN must be tested empirically ([Section 16.4](#sec_gan_convergence)).

#### Saturating versus Non-Saturating Pairing in Training <a id="subsec_gan_rp_trained" name="subsec_gan_rp_trained"></a>

Both the saturating generator loss ($\Phi$) and the non-saturating generator loss (`rpgan_loss_G`) share the global minimum $q = p$. When $p$ and $q$ already overlap, as on the 3-mode Gaussian mixture benchmark of [Comparing Five Objectives on a 2D Gaussian Mixture](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_objectives_testbed), both variants converge to within a few thousandths of a nat:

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

Both arms fit, to a few thousandths of a nat or less. The non-saturating runs cross 0.01 nats between steps 2,200 and 2,600, as the logistic loss of [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives) did, so pairing loses nothing in fit, and the saturating ones, whose weight is not small near the data, cross first, at step 1,800 in every run.

However, when the generator starts far from the data ($\theta\_0 = 6$ in `d2l.train_shift` from [Trained Critics from a Separated Start](22_chapter_generative-adversarial-networks-01-notation.md#subsec_gan_objectives_separated_start)), every generated sample is ranked far below every real sample ($D(x') \ll D(x)$), driving the saturating rank weight $w\_{\textrm{Rp}}(x')$ to zero:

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

From $\theta\_0 = 6$, the saturating pairing generator has a median gradient below $5 \times 10^{-4}$ and remains stuck at $\theta \approx 6.00$ after 1,500 steps, whereas the non-saturating pairing generator (`rpgan_loss_G`) receives gradients of $\sim 3$ and reaches $|\theta| \lt  0.5$ around step 330 across all seeds. We therefore use the non-saturating pairing loss throughout the rest of the chapter.

### Summary <a id="summary-3" name="summary-3"></a>

The relativistic pairing objective (RpGAN) maximizes the Bradley–Terry log-likelihood $\Phi(D) = \mathbb{E}\_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ of ranking a real sample above a generated sample, recovering the log density ratio $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ up to an additive constant. Lifting $(a\_1, a\_2)$ to the product space $\mathcal{X} \times \mathcal{X}$ shows that the calibrated optimal value $d\_{\mathrm{Rp}}(p, q) = \sup\_D \Phi(D) + \log 2$ equals $\mathrm{JS}(p \otimes q, q \otimes p) = 2\\,\mathrm{JS}(p, q) - I(a\_1; a\_2)$, which satisfies $\mathrm{JS}(p, q) \leq d\_{\mathrm{Rp}}(p, q) \leq \min(2\\,\mathrm{JS}(p, q), \log 2)$. Although a permanent one-to-one coupling $\mathcal{E}\_{\mathrm{diag}}$ eliminates discrete mode-dropping collision minima at the best-response critic, independent minibatch resampling averages back to the all-pairs objective $\mathcal{E}\_{\mathrm{all}}$ and retains those minima. Finally, when generated samples lie far from the data, the saturating rank weight $w\_{\textrm{Rp}}(x') = \mathbb{E}\_{x \sim p}[\sigma(D(x') - D(x))]$ vanishes, whereas the non-saturating weight $1 - w\_{\textrm{Rp}}(x')$ stays near $1$ and preserves the generator gradient.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_relativistic-zero-sum-weights" name="ex_relativistic-zero-sum-weights"></a>[code] **Saturating and non-saturating rank weights.** Consider a 5-state discrete space with data distribution $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ and generator distribution $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. Using `js` from the two-state cell, compute $\mathrm{JS}(p, q)$ and $d\_{\mathrm{Rp}}(p, q)$, verifying that $\mathrm{JS}(P, Q)$ on the 25 pair states matches $\sup\_D \Phi(D) + \log 2$ at $D = \lambda$ ($\approx 0.234$ and $0.377$).
    1. Evaluate the saturating weight $w\_{\mathrm{Rp}}$ ([Eq. 16.3.6](#eq_gan_rp_weights)) and non-saturating weight $1 - w\_{\mathrm{Rp}}$ at each state under $D = \lambda$, and compare their $q$-expectations.
    1. At $D = \lambda$, show that $\mathbb{E}\_{x' \sim q}[w\_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\\, da\_1\\, da\_2 \leq \tfrac12$, with equality if and only if $q = p$, and that it vanishes as the supports of $p$ and $q$ separate.
    1. Run `d2l.train_shift` with the pairing critic and both generator losses from initial offsets `theta0` $\in \\{1, 2, 3, 4\\}$ (three seeds each) to find the separation at which the saturating generator stalls.

1. <a id="ex_relativistic-gap-twice-js" name="ex_relativistic-gap-twice-js"></a>**Gap between $d\_{\mathrm{Rp}}$ and $2\\,\mathrm{JS}(p, q)$.** ● Consider the randomly ordered pair $(a\_1, a\_2)$ and its ordering label $y$ from [Eq. 16.3.5](#eq_gan_rp_mi).
    1. Show that $a\_1$ and $a\_2$ are conditionally independent given $y$ and that $I(a\_k; y) = \mathrm{JS}(p, q)$ for $k \in \\{1, 2\\}$.
    1. When $p$ and $q$ have disjoint supports, compute $I(a\_1; a\_2)$ directly from the pair mixture $\tfrac12(P + Q)$ and verify that $I(a\_1; a\_2) = \mathrm{JS}(p, q) = \log 2$.
    1. For a local perturbation $q = p\\,(1 + \epsilon v)$ with $\mathbb{E}\_p[v] = 0$, show that $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ whereas $I(a\_1; a\_2) = \Theta(\epsilon^4)$, so $d\_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ as $\epsilon \to 0$.
    1. Verify $d\_{\mathrm{Rp}}(p, q) = 2\\,\mathrm{JS}(p, q) - I(a\_1; a\_2)$ numerically on the 5-state distribution of Exercise [Saturating and non-saturating rank weights](#ex_relativistic-zero-sum-weights).

1. <a id="ex_relativistic-two-gaussians" name="ex_relativistic-two-gaussians"></a>**Two Gaussians.** Let $p = \mathcal{N}(0, I\_d)$ and $q = \mathcal{N}(\mu, I\_d)$ on $\mathbb{R}^d$.
    1. Show that $\lambda(x)$ is affine in $x$ and that $u = \lambda(x') - \lambda(x)$ in [Eq. 16.3.4](#eq_gan_rp_explicit) is Gaussian; find its mean and variance.
    1. Express $\mathrm{JS}(p, q)$ in the same form and find the scaling constant $c$ for which $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I\_d)\big) = d\_{\mathrm{Rp}}(p, q)$ for all $\mu$.
    1. Evaluate $d\_{\mathrm{Rp}}(p, q)$ and $\mathrm{JS}(p, q)$ by 1D quadrature for $\\|\mu\\| \in \\{0.1, 1, 2, 4\\}$ and compare their ratio against the local and large-separation limits.

1. <a id="ex_relativistic-separability-choice-loss-replace" name="ex_relativistic-separability-choice-loss-replace"></a>**Separability of the pair critic.** ● Replace $\log \sigma$ in [Eq. 16.3.1](#eq_gan_rp) with a general concave payoff $\ell$, giving $\Phi\_\ell(D) = \mathbb{E}\_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. For the least-squares payoff $\ell(t) = -(1 - t)^2$, show that the unconstrained optimal pair critic on $\mathcal{X} \times \mathcal{X}$ is $2\eta - 1 = \tanh\big(\tfrac{\lambda(a\_1) - \lambda(a\_2)}{2}\big)$ with $\eta = P/(P + Q)$, which is not additively separable as $D(a\_1) - D(a\_2)$.
    1. On the 5-state example of Exercise [Saturating and non-saturating rank weights](#ex_relativistic-zero-sum-weights), compute the gap between the unconstrained pair optimum and $\sup\_{D \in \mathbb{R}^5} 2\\,\Phi\_\ell(D)$.
    1. Under the logistic payoff with unbalanced ordering prior $\alpha \neq \tfrac12$, derive the Bayes-optimal pair critic and show how the difference class $D(a\_1) - D(a\_2)$ must be augmented to attain it.

1. <a id="ex_relativistic-random-repairing" name="ex_relativistic-random-repairing"></a>[code] **Fixed coupling versus random re-pairing.** ●●
    1. Prove the cycle rule used in `losses` for $\mathcal{E}\_{\mathrm{diag}}$: on any directed acyclic edge, the critic can make $D(x\_i) - D(x'\_i) \to +\infty$ so its loss vanishes, whereas around a $k$-cycle the differences sum to zero and concavity of $\log \sigma$ gives a maximum of $-k\log 2$ at equal scores.
    1. Extend `count_bad_minima` to $n = 4$ (256 configurations) and verify the counts for $\mathcal{E}\_{\mathrm{GAN}}$, $\mathcal{E}\_{\mathrm{all}}$, and $\mathcal{E}\_{\mathrm{diag}}$.
    1. Define the permutation-averaged best-response objective $\frac{1}{n!} \sum\_\pi \sup\_D \frac{1}{n} \sum\_i \log \sigma(D(x\_i) - D(x'\_{\pi(i)}))$ and count its strict suboptimal local minima for $n = 3$. Compare this regime with a critic that adapts slowly across many random-pairing minibatches (which faces $\mathcal{E}\_{\mathrm{all}}$).

[Discussions](https://d2l.discourse.group/t/36810)

## Gradient Penalties and Convergence <a id="sec_gan_convergence" name="sec_gan_convergence"></a>

In the Fashion-MNIST experiment of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan), neither the discriminator loss nor the generator loss settled to its theoretical equilibrium value. Does alternating gradient descent converge slowly, or can it orbit an equilibrium indefinitely without reaching it? The population divergence analyses of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)–[Section 16.3](#sec_gan_relativistic) characterize the minimax objective when the critic is at its exact optimum $D^\star$, but in practice both networks take small simultaneous or alternating gradient steps, with each update shifting the other network's objective.

To analyze the dynamics of gradient training directly, Mescheder et al. (2018) introduced the *Dirac-GAN*—a minimal two-parameter problem consisting of a point-mass data distribution, a point-mass generator, and a linear critic. Even on this two-parameter system, unregularized gradient descent fails to converge, whereas penalizing the squared norm of the critic's input gradient ($R\_1$ and $R\_2$) makes the equilibrium locally asymptotically stable. Combining these zero-centered gradient penalties with the relativistic pairing objective of [Section 16.3](#sec_gan_relativistic) yields the R3GAN recipe (Huang et al., 2024) used across the remainder of this chapter.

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

Let the data distribution be a point mass at the origin, $p = \delta\_0$, let the generator place a point mass at $\theta \in \mathbb{R}$, $q\_\theta = \delta\_\theta$ (so $q\_\theta = p$ if and only if $\theta = 0$), and let the critic be linear without bias, $D\_\psi(x) = \psi x$. Under the symmetric margin objective $V\_\ell(D) = \mathbb{E}\_{x \sim p}[\ell(D(x))] + \mathbb{E}\_{x' \sim q}[\ell(-D(x'))]$ ([Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)), both expectations reduce to single evaluations:

$$
\begin{aligned}
V(\theta, \psi) &= \ell\big(D\_\psi(0)\big) + \ell\big({-D\_\psi(\theta)}\big) \\
&= \ell(0) + \ell(-\psi\theta).
\end{aligned}
$$

<p align="right">(16.4.1)</p>

<a id="eq_gan_dirac_value" name="eq_gan_dirac_value"></a>

We take the logistic payoff $\ell(t) = \log \sigma(t)$, which satisfies $\ell'(t) = \sigma(-t) \gt  0$ and $\ell''(t) = -\sigma(t)\sigma(-t) \lt  0$, with $\ell'(0) = \tfrac12$ and $\ell''(0) = -\tfrac14$.

For any $\theta \neq 0$, the supports of $p$ and $q\_\theta$ are disjoint: maximizing $V(\theta, \psi)$ over $\psi$ sends $\psi\theta \to -\infty$, yielding the constant $\sup\_\psi V(\theta, \psi) = \ell(0)$ for all $\theta \neq 0$, which provides zero gradient with respect to $\theta$.

#### Undamped Oscillations in Continuous Time <a id="undamped-oscillations-in-continuous-time" name="undamped-oscillations-in-continuous-time"></a>

Instead of solving for $\sup\_\psi V(\theta, \psi)$, gradient training updates $\theta$ and $\psi$ incrementally from their current values. The unique stationary point of [Eq. 16.4.1](#eq_gan_dirac_value) is the equilibrium $(\theta, \psi) = (0, 0)$. Under simultaneous continuous-time gradient flow ($\dot\theta = -\partial\_\theta V$, $\dot\psi = +\partial\_\psi V$),

$$
\begin{aligned}
\dot\theta &= -\partial\_\theta V = \psi\\, \ell'(-\psi\theta), \\
\dot\psi &= +\partial\_\psi V = -\theta\\, \ell'(-\psi\theta).
\end{aligned}
$$

<p align="right">(16.4.2)</p>

<a id="eq_gan_dirac_flow" name="eq_gan_dirac_flow"></a>

Because the velocity vector $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\\,(\psi, -\theta)$ is everywhere orthogonal to the state vector $(\theta, \psi)$, the squared distance to the origin is conserved:

$$
\begin{aligned}
\frac{d}{dt}\big(\theta^2 + \psi^2\big)
&= 2\theta\psi\\,\ell'(-\psi\theta) - 2\psi\theta\\,\ell'(-\psi\theta) = 0 .
\end{aligned}
$$

Every trajectory is a closed circle of constant radius around $(0, 0)$ for any strictly increasing payoff $\ell$: the generator parameter $\theta$ oscillates back and forth across $0$ without ever converging.

Linearizing [Eq. 16.4.2](#eq_gan_dirac_flow) around $(\theta, \psi) = (0, 0)$ ([Linearization at Fixed Points](35_chapter_mdl-dynamics-01-notation.md#subsec_mdl-ode-linearization)) yields the Jacobian matrix and eigenvalues:

$$
J = \begin{pmatrix} 0 & \ell'(0) \\\\ -\ell'(0) & 0 \end{pmatrix},
\qquad
\nu\_{1,2} = \pm\\, i\\, \ell'(0).
$$

<p align="right">(16.4.3)</p>

<a id="eq_gan_dirac_eigs" name="eq_gan_dirac_eigs"></a>

Purely imaginary eigenvalues correspond to a linear *center* (the bilinear saddle problem $\min\_\theta \max\_\psi \theta\psi$, Daskalakis et al. (2018)). Notice that the scalar factor $\ell'(-\psi\theta) = \sigma(D\_\psi(\theta)) = w\_{\textrm{sat}}$ multiplies both components simultaneously and therefore only rescales angular velocity along the circle.

#### Outward Spirals and Limit Cycles in Discrete Time <a id="outward-spirals-and-limit-cycles-in-discrete-time" name="outward-spirals-and-limit-cycles-in-discrete-time"></a>

In discrete time, simultaneous gradient descent with step size $h \gt  0$ updates $(\theta, \psi) \mapsto (\theta, \psi) + h\\,\mathbf{u}(\theta, \psi)$. Because $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, the Pythagorean theorem gives:

$$
\begin{aligned}
\big\\| (\theta, \psi) + h\\, \mathbf{u} \big\\|^2
&= \big\\| (\theta, \psi) \big\\|^2 + h^2 \big\\| \mathbf{u} \big\\|^2 .
\end{aligned}
$$

Thus, every simultaneous discrete step strictly *increases* the distance from the equilibrium for any $h \gt  0$, causing the iterates to spiral outward (Exercise [Discrete-time stability of the Dirac-GAN](#ex_convergence-discrete-simultaneous-update-dirac)).

Alternating gradient updates (updating $\psi$ first, then $\theta$ using the updated $\psi$) fare slightly better: near $(0, 0)$, each half-step is an area-preserving linear shear, so the composite Jacobian has determinant $1$. For $h\\,\ell'(0) \leq 2$, both eigenvalues lie on the unit circle (Mescheder et al., 2018), so alternating iterates orbit within a bounded band around the origin without converging (Exercise [Alternating updates on the Dirac-GAN](#ex_convergence-alternating-updates)). Neither the non-saturating generator loss (which shares the same linearization $J$ at the origin) nor the relativistic pairing loss ($\ell(D\_\psi(0) - D\_\psi(\theta)) = \ell(-\psi\theta)$, which has the identical gradient field) alters these local eigenvalues.

### Zero-Centered Gradient Penalties <a id="zero-centered-gradient-penalties" name="zero-centered-gradient-penalties"></a>

To make the equilibrium $(\theta, \psi) = (0, 0)$ locally asymptotically stable, we must shift the eigenvalues of the Jacobian from the imaginary axis into the open left half-plane $\mathrm{Re}(\nu) \lt  0$. Because the equilibrium critic must be flat ($\nabla\_x D^\star(x) = 0$ when $q = p$), penalizing the squared norm of the critic's input gradient adds damping to the critic without shifting the equilibrium $q = p$.

Mescheder et al. (2018) define the two *zero-centered gradient penalties* $R\_1$ (evaluated on real data $x \sim p$) and $R\_2$ (evaluated on generated samples $x' \sim q$):

$$
\begin{aligned}
R\_1 &= \frac{\gamma}{2}\\, \mathbb{E}\_{x \sim p}\Big[ \big\\| \nabla\_x D(x) \big\\|^2 \Big], \\
R\_2 &= \frac{\gamma}{2}\\, \mathbb{E}\_{x' \sim q}\Big[ \big\\| \nabla\_{x'} D(x') \big\\|^2 \Big],
\end{aligned}
$$

<p align="right">(16.4.4)</p>

<a id="eq_gan_r1r2" name="eq_gan_r1r2"></a>

with penalty weight $\gamma \gt  0$. The critic maximizes $V\_\ell(D) - R\_1 - R\_2$, while the generator objective is unchanged. Writing $m = (p + q)/2$, their sum is the expected squared gradient norm under the mixture distribution:

$$
\begin{aligned}
R\_1 + R\_2 &= \gamma\\, \mathbb{E}\_{x \sim m}\Big[ \big\\| \nabla\_x D(x) \big\\|^2 \Big],
\qquad m = \frac{p + q}{2}.
\end{aligned}
$$

<p align="right">(16.4.5)</p>

<a id="eq_gan_r1r2_sum" name="eq_gan_r1r2_sum"></a>

#### Damping the Dirac-GAN <a id="damping-the-dirac-gan" name="damping-the-dirac-gan"></a>

For the linear critic $D\_\psi(x) = \psi x$, we have $\nabla\_x D\_\psi(x) = \psi$ everywhere, so $R\_1 = R\_2 = \tfrac{\gamma}{2}\psi^2$. Subtracting $\tfrac{\gamma}{2}\psi^2$ from the critic objective adds a linear damping term $-\gamma\psi$ to $\dot\psi$ (or $-2\gamma\psi$ if both $R\_1$ and $R\_2$ are included):

$$
\dot\theta = \psi\\,\ell'(-\psi\theta),
\qquad
\dot\psi = -\theta\\,\ell'(-\psi\theta) - \gamma\psi .
$$

The Jacobian at $(0, 0)$ and its eigenvalues become:

$$
J\_\gamma = \begin{pmatrix} 0 & \ell'(0) \\\\ -\ell'(0) & -\gamma \end{pmatrix},
\qquad
\nu\_{1,2} \\;=\\; -\frac{\gamma}{2} \pm \sqrt{ \frac{\gamma^2}{4} - \ell'(0)^2 } .
$$

<p align="right">(16.4.6)</p>

<a id="eq_gan_dirac_pen" name="eq_gan_dirac_pen"></a>

For every $\gamma \gt  0$, both eigenvalues have strictly negative real part ($\mathrm{Re}(\nu\_{1,2}) \lt  0$), so the equilibrium $(0, 0)$ is locally exponentially stable. The characteristic polynomial $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ is identical to that of a damped harmonic oscillator ([Linearization at Fixed Points](35_chapter_mdl-dynamics-01-notation.md#subsec_mdl-ode-linearization)) with three regimes:

1. *Underdamped* ($\gamma \lt  2\ell'(0)$): complex-conjugate eigenvalues with real part $-\gamma/2$; trajectories spiral inward (converging under simultaneous Euler steps when $h \lt  \gamma / \ell'(0)^2$, Exercise [Discrete-time stability of the Dirac-GAN](#ex_convergence-discrete-simultaneous-update-dirac)).
2. *Critically damped* ($\gamma = 2\ell'(0)$, i.e., $\gamma = 1$ for the logistic loss): repeated real eigenvalue $\nu = -\ell'(0)$, yielding the fastest non-oscillatory decay.
3. *Overdamped* ($\gamma \gt  2\ell'(0)$): two negative real eigenvalues, where the slow mode $\nu \approx -\ell'(0)^2/\gamma$ decays more slowly as $\gamma$ increases.

#### Phase Portraits <a id="phase-portraits" name="phase-portraits"></a>

We verify these four regimes by integrating [Eq. 16.4.2](#eq_gan_dirac_flow) from $(\theta\_0, \psi\_0) = (1, 1)$ (initial radius $\sqrt{2} \approx 1.41$) using fourth-order Runge–Kutta (`rk4_step`), simultaneous forward Euler (`euler_step`), and alternating gradient updates (`alt_step`).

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

Mescheder et al. (2018) extended this local stability analysis from the two-parameter Dirac-GAN to general neural networks: near an equilibrium where the generator represents the data distribution $p$ and the critic is flat on $\mathrm{supp}(p)$, simultaneous and alternating gradient updates with $R\_1$ or $R\_2$ (and a strictly concave loss satisfying $\ell'(0) \neq 0, \ell''(0) \lt  0$) converge exponentially to the equilibrium manifold, provided the critic has sufficient local capacity to detect first-order generator perturbations (Huang et al. (2024) establish an analogous local theorem for the relativistic pairing objective).

This analysis also explains two practical design choices:

- **Zero-centered ($R\_1, R\_2$) vs. one-centered (WGAN-GP) penalties:** WGAN-GP penalizes $(\\|\nabla\_x D\\| - 1)^2$, forcing the critic to maintain unit slope even when $q = p$. On the Dirac-GAN with linear payoff $\ell(t) = t$, the one-centered penalty prevents convergence to $\theta = 0$. For $\gamma \geq 2$ it parks the generator at $|\theta| = \gamma$, where the Wasserstein gradient balances the penalty; for smaller $\gamma$ the generator overshoots this point and keeps cycling (Exercise [One-centered penalty dynamics on the Dirac-GAN](#ex_convergence-one-centered-dynamics)).
- **Using both $R\_1$ and $R\_2$ vs. $R\_1$ alone:** Near $q = p$, $R\_1$ and $R\_2$ are equivalent. Far from equilibrium, however, $R\_1$ penalizes the critic's slope only at real data points $x \sim p$, leaving its slope at generated points $x' \sim q$ unconstrained (for example, $D\_c(x) = -cx^2$ has zero slope at $p = \delta\_0$ so $R\_1 = 0$, allowing $c \to \infty$ and exploding generator gradients at $x' = 1$; Exercise [Penalizing $R\_1$ alone versus $R\_1 + R\_2$](#ex_convergence-one-sided-penalty)). Adding $R\_2$ bounds the critic's gradient at generated samples as well.

### Effect of Gradient Penalties on the Value Function <a id="effect-of-gradient-penalties-on-the-value-function" name="effect-of-gradient-penalties-on-the-value-function"></a>

How do the zero-centered penalties $R\_1 + R\_2 = \gamma\\,\mathbb{E}\_m[\\|\nabla\_x D\\|^2]$ modify the divergence that the generator minimizes near equilibrium?

#### Local Quadratic Approximation and Gaussian Shift <a id="local-quadratic-approximation-and-gaussian-shift" name="local-quadratic-approximation-and-gaussian-shift"></a>

Near $q = p$, the optimal critic $D$ is small. Expanding $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ to second order in $D$ inside $V\_\ell(D)$ gives:

$$
\begin{aligned}
V\_\ell(D) &\approx 2\ell(0) + \ell'(0)\\, \langle p - q,\\, D \rangle - |\ell''(0)| \int m\\, D^2 ,
\end{aligned}
$$

where $\langle p - q, D \rangle = \mathbb{E}\_p[D] - \mathbb{E}\_q[D]$. Consider two unit-variance Gaussians $p = \mathcal{N}(0, 1)$ and $q = \mathcal{N}(\mu, 1)$ separated by a small shift $\mu$, and a linear critic $D(x) = cx$. To leading order in $\mu$, $\langle p - q, D \rangle = -c\mu$, $\int m\\,D^2 \approx c^2$, and the penalty is $\gamma\int m\\,\\|\nabla\_x D\\|^2 = \gamma c^2$. Maximizing the concave quadratic $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ over $c$ yields the optimal slope $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ and value:

$$
\begin{aligned}
\frac{\ell'(0)^2 \mu^2}{4\\,(|\ell''(0)| + \gamma)} &= \frac{\mu^2}{4 + 16\gamma} \\
&\text{for the logistic loss, at slope } c^\star = -\frac{\mu}{1 + 4\gamma} .
\end{aligned}
$$

Thus, the penalty shrinks both the critic's slope and the local value by the factor $1 + 4\gamma$. At $\gamma = 0$, we recover $\mu^2/4 \approx 2\\,\mathrm{JS}(p, q)$; for large $\gamma$, the value scales as $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W\_2(p, q)^2$. Below, we verify this closed-form approximation against the exact penalized optimum computed via Newton's method on a 1D grid.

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

For general distributions $p$ and $q$ near equilibrium, integrating by parts writes the gradient penalty as $\int m\\,\\|\nabla\_x D\\|^2 = \langle D, \mathcal{L}\_m D \rangle$, where $\mathcal{L}\_m D = -\nabla \cdot (m \nabla D)$ is the $m$-weighted Laplacian. Maximizing the local quadratic approximation over all functions $D$ yields (Exercise [Local quadratic value and low-pass filtering](#ex_convergence-prove-eqref-eq-gan)):

$$
\begin{aligned}
&\sup\_{D} \Bigl\lbrace  \ell'(0)\\, \langle p - q,\\, D \rangle - |\ell''(0)| \int m\\, D^2 - \gamma \int m\\, \\| \nabla\_x D \\|^2 \Bigr\rbrace  \\
&\qquad = \frac{\ell'(0)^2}{4}\\, \big\langle p - q,\\, \big(|\ell''(0)|\\, m + \gamma \mathcal{L}\_m\big)^{-1} (p - q) \big\rangle .
\end{aligned}
$$

<p align="right">(16.4.7)</p>

<a id="eq_gan_local_value" name="eq_gan_local_value"></a>

As $\gamma \to 0$, this reduces to $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\\,\mathrm{JS}(p, q)$. As $\gamma \to \infty$, it approaches a multiple of the squared *dual Sobolev norm* $\dot H^{-1}(m)$:

$$
\begin{aligned}
&\frac{\ell'(0)^2}{4\gamma}\\, \big\\| p - q \big\\|^2\_{\dot H^{-1}(m)}, \\
&\\|v\\|\_{\dot H^{-1}(m)} = \sup\Bigl\lbrace  \langle v, D\rangle : \int m \\|\nabla\_x D\\|^2 \leq 1 \Bigr\rbrace .
\end{aligned}
$$

<p align="right">(16.4.8)</p>

<a id="eq_gan_sobolev" name="eq_gan_sobolev"></a>

In regions where $m$ is approximately uniform, $\mathcal{L}\_m$ multiplies a Fourier mode of wavenumber $\omega$ by $m\omega^2$, weighting that mode by $(|\ell''(0)| + \gamma\omega^2)^{-1}$ instead of $|\ell''(0)|^{-1}$. Thus, $R\_1 + R\_2$ acts as a spatial *low-pass filter* on $p - q$ with cutoff length scale $\sqrt{\gamma / |\ell''(0)|}$ ($2\sqrt{\gamma}$ for the logistic loss). Because $\nabla\_x D$ has units of inverse length, $\gamma$ has units of squared length and scales with data resolution and norm. Note also that $R\_1 + R\_2$ penalizes $\nabla\_x D$ only on the support of $m = (p+q)/2$; across empty space between disjoint supports, the gradient still relies on the smoothness of the neural network critic (Exercise [Penalized best response on the Dirac-GAN](#ex_convergence-penalized-best-response)).

### The R3GAN Recipe <a id="the-r3gan-recipe" name="the-r3gan-recipe"></a>

R3GAN (Huang et al., 2024) combines the relativistic pairing loss (`d2l.rpgan_loss_D` and `d2l.rpgan_loss_G` from [Section 16.3](#sec_gan_relativistic)) with both zero-centered gradient penalties $R\_1$ and $R\_2$.

#### Implementation of the Losses and Penalties <a id="implementation-of-the-losses-and-penalties" name="implementation-of-the-losses-and-penalties"></a>

For comparison, we also save `gan_loss_D` and `gan_loss_G` implementing the classic logistic discriminator loss and non-saturating generator loss of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan) with the same `(critic, real, fake)` signature.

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

A training loop alternates one step of each player. `critic_step` takes one optimizer step on the critic loss plus $\gamma/2$ times both penalties, with the generated batch held fixed, and returns the loss and the batch means of the squared input gradients at real and generated samples ($R\_1$ and $R\_2$ before the factor $\gamma/2$), so that a loop can log the critic's steepness. `generator_step` then takes one step on the generator loss against the updated critic. The optional labels `y` serve the conditional critic of [Section 16.6](#sec_gan_conditional).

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

To test how $R\_1 + R\_2$ and pairwise ranking affect mode coverage in neural networks, we train a 3-layer MLP generator (64D latent, two hidden layers of 256 ReLU units) and a 3-layer leaky-ReLU MLP critic on a $5 \times 5$ grid of 2D Gaussians (spacing $2.0$, standard deviation $\sigma = 0.05$). We evaluate 10,000 generated samples by four metrics:

1. *Covered modes*: number of modes receiving at least $1/5$ of an equal share ($1/25$) of on-mode samples.
2. *On-mode fraction*: fraction of samples within $3\sigma = 0.15$ of the nearest mode center ($98.9\\%$ for the true distribution).
3. *Mean distance* to the nearest center ($\approx 0.06$ for the true distribution).
4. *Critic steepness* $\mathbb{E}\_q[\\|\nabla\_x D(x')\\|^2]$ at generated samples.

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

`train_grid` alternates `critic_step` and `generator_step` for 10,000 steps (batch size 1,024) using Adam with $\beta\_1 = 0$ (following R3GAN, since positive first-moment momentum in a rotating vector field can reduce the stability region) and cosine learning-rate decay from $2 \times 10^{-3}$ to $2 \times 10^{-4}$.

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

We run a $2 \times 2$ factorial experiment crossing the two objectives (classic non-saturating `NS` vs. `pairing`) with $\gamma = 0$ (unpenalized) and $\gamma = 1$ ($R\_1 + R\_2$), over three seeds each, plus an overdamped run at $\gamma = 10$.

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
$\mathbb{E}\_q[\\|\nabla\_x D(x')\\|^2]$:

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

- **Gradient penalties drive mode coverage:** Without penalties ($\gamma = 0$), critic gradients remain steep ($\mathbb{E}\_q\\|\nabla\_x D\\|^2 \in [0.7, 17]$) and mode coverage is unreliable (dropping to 12–25 modes depending on the seed). With $R\_1 + R\_2$ at $\gamma = 1$, critic gradients are damped by three orders of magnitude ($\sim 10^{-3}$) and every run covers all 25 modes under both `NS` and `pairing`.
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

On the two-parameter Dirac-GAN ($p = \delta\_0, q\_\theta = \delta\_\theta, D\_\psi(x) = \psi x$), continuous-time gradient flow orbits on circles of constant radius, simultaneous discrete steps spiral outward, and alternating discrete steps remain trapped in a bounded band. Subtracting the zero-centered gradient penalties $R\_1 = \frac{\gamma}{2}\mathbb{E}\_p[\\|\nabla\_x D(x)\\|^2]$ and $R\_2 = \frac{\gamma}{2}\mathbb{E}\_q[\\|\nabla\_{x'} D(x')\\|^2]$ shifts the Jacobian eigenvalues into the open left half-plane ($\mathrm{Re}(\nu\_{1,2}) \lt  0$) for every $\gamma \gt  0$, rendering the equilibrium locally exponentially stable. Near equilibrium, $R\_1 + R\_2$ acts as a spatial low-pass filter on $p - q$ with cutoff length scale $2\sqrt{\gamma}$ under the logistic loss, interpolating between $2\\,\mathrm{JS}(p, q)$ at large scales and the squared dual Sobolev norm $\\|p - q\\|\_{\dot H^{-1}(m)}^2$ at fine scales. Empirically, on the 25-Gaussian grid, $R\_1 + R\_2$ at $\gamma = 1$ damps critic steepness by three orders of magnitude and yields full mode coverage under both classic logistic and relativistic pairing objectives.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_convergence-discrete-simultaneous-update-dirac" name="ex_convergence-discrete-simultaneous-update-dirac"></a>[code] **Discrete-time stability of the Dirac-GAN.** Simultaneous gradient descent with step size $h$ maps $(\theta, \psi) \mapsto (\theta, \psi) + h\\,\mathbf{u}(\theta, \psi)$.
    1. Show that at $\gamma = 0$, the Jacobian of the discrete update at $(0, 0)$ has eigenvalues $1 \pm i\\,h\\,\ell'(0)$, which have modulus $\sqrt{1 + h^2\ell'(0)^2} \gt  1$ for every $h \gt  0$.
    1. For $\gamma \gt  0$, the eigenvalues are $1 + h\nu\_{1,2}$ with $\nu\_{1,2}$ from [Eq. 16.4.6](#eq_gan_dirac_pen). Show that in the underdamped regime $\gamma \lt  2\ell'(0)$, the discrete update is locally stable ($|1 + h\nu\_{1,2}| \lt  1$) if and only if $h \lt  \gamma / \ell'(0)^2$.
    1. Verify this threshold at $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, threshold $h = 1.2$) by running `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` at $h = 1.1$ and $h = 1.3$.

1. <a id="ex_convergence-penalized-best-response" name="ex_convergence-penalized-best-response"></a>**Penalized best response on the Dirac-GAN.** Consider $V\_\gamma(\theta) = \sup\_\psi \\{V(\theta, \psi) - \gamma\psi^2\\}$ on the Dirac-GAN with $\ell = \log \sigma$.
    1. Show that for small $\theta$, the maximizing slope is $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ and $V\_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, matching [Eq. 16.4.8](#eq_gan_sobolev) with $W\_2(\delta\_0, \delta\_\theta) = |\theta|$.
    1. Now let $D$ range over all differentiable functions penalized by $\gamma\int m\\,\\|\nabla\_x D\\|^2$. Show that for point masses $p = \delta\_0$ and $q\_\theta = \delta\_\theta$ ($\theta \neq 0$), $\sup\_D \\{V\_\ell(D) - R\_1 - R\_2\\} = 2\sup\_t \ell(t)$ is independent of $\theta$. Why does a finite neural network critic still provide a nonzero gradient across the gap?

1. <a id="ex_convergence-one-sided-penalty" name="ex_convergence-one-sided-penalty"></a>**Penalizing $R\_1$ alone versus $R\_1 + R\_2$.** Let $p = \delta\_0$, $q = \delta\_1$, $\ell = \log \sigma$, and consider the quadratic critics $D\_c(x) = -cx^2$ ($c \geq 0$).
    1. Evaluate $R\_1$ and $R\_2$ for $D\_c$, and show that $V\_\ell(D\_c) - R\_1$ is strictly increasing in $c$, so it has no finite maximizer.
    1. Show that under the non-saturating generator loss $-\log \sigma(D\_c(x'))$, the generator gradient magnitude at $x' = 1$ grows unboundedly with $c$, whereas subtracting $R\_1 + R\_2$ yields a finite maximizer $c^\star \lt  1/(8\gamma)$.

1. <a id="ex_convergence-alternating-updates" name="ex_convergence-alternating-updates"></a>[code] **Alternating updates on the Dirac-GAN.** ● Alternating updates apply $\psi\_{k+1} = \psi\_k + h\\,u\_\psi(\theta\_k, \psi\_k)$ followed by $\theta\_{k+1} = \theta\_k + h\\,u\_\theta(\theta\_k, \psi\_{k+1})$.
    1. Linearize the combined update at $(0, 0)$ for $\gamma = 0$ and show that its Jacobian has determinant $1$, with eigenvalues on the unit circle if and only if $h\\,\ell'(0) \leq 2$.
    1. Run `trajectory(alt_step, (0.1, 0.1), h, 10**5)` at $\gamma = 0$ for $h \in \\{0.2, 1, 3, 5\\}$, record the minimum and maximum radius over the final $10^4$ steps, and compare with $\gamma = 0.3$ at $h = 0.2$.

1. <a id="ex_convergence-prove-eqref-eq-gan" name="ex_convergence-prove-eqref-eq-gan"></a>[code] **Local quadratic value and low-pass filtering.** ● Write $\mathcal{A} = |\ell''(0)|\\,m + \gamma\mathcal{L}\_m$ with $\mathcal{L}\_m D = -\nabla \cdot (m \nabla D)$.
    1. Using integration by parts, show that

       $$|\ell''(0)|\int m\\,D^2 + \gamma\int m\\,\\|\nabla\_x D\\|^2 = \langle D, \mathcal{A}D \rangle$$

       and derive [Eq. 16.4.7](#eq_gan_local_value) by maximizing along rays $t D\_0$ and applying Cauchy–Schwarz.
    1. Let $p = \mathcal{N}(0, 1)$ and $q(x) = p(x)(1 + 0.1\sin(\omega x))$. Using `penalized_value`, compute the ratio of the penalized value at $\gamma \in \\{0.01, 0.1, 1\\}$ to the unpenalized value at $\gamma = 0$ for $\omega \in \\{0.5, 2, 8\\}$, and compare against the uniform-$m$ Fourier attenuation factor $(1 + 4\gamma\omega^2)^{-1}$.

1. <a id="ex_convergence-one-centered-dynamics" name="ex_convergence-one-centered-dynamics"></a>[code] **One-centered penalty dynamics on the Dirac-GAN.** ● Consider the WGAN linear payoff $\ell(t) = t$ ($\ell'(0) = 1$) with the one-centered penalty $\frac{\gamma}{2}(|\psi| - 1)^2$ subtracted from the critic objective.
    1. Show that the simultaneous gradient field never vanishes for $\psi \neq 0$, and find the generator positions $\theta$ where its one-sided limits as $\psi \to 0^\pm$ vanish.
    1. Modify `dirac_field` to use the one-centered penalty and run `trajectory` from $(1, 1)$ with $h = 0.01$ for 40,000 steps at $\gamma = 1$ and $\gamma = 3$, verifying that at $\gamma = 3$ the generator stalls at $\theta = 3$.

[Discussions](https://d2l.discourse.group/t/36811)

## Adversarial Image Generation <a id="sec_dcgan" name="sec_dcgan"></a>

The multilayer perceptron in [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan) generated recognizable $28 \times 28$ Fashion-MNIST silhouettes, but its textures were grainy because fully connected layers ignore spatial locality. Generating a $64 \times 64$ RGB image requires producing $12{,}288$ pixel values from a 100-dimensional latent vector. Two questions arise:

1. What convolutional architectures train stably for adversarial image generation?
2. How can we evaluate and compare image generators quantitatively when no likelihood is available?

Convolutional generators and discriminators first scaled GANs to natural images with the Deep Convolutional GAN (DCGAN) of Radford et al. (2015). While diffusion models ([Chapter 17](23_chapter_diffusion-models.md#chap_diffusion)) have since become the primary method for general-purpose image synthesis, convolutional discriminators and feature-space evaluation metrics remain central to modern image tokenizers and one-step distilled generators ([Section 16.7](22_chapter_generative-adversarial-networks-03-adversarial-losses-beyond-gans.md#sec_gan_beyond)).

In this section, we train on a dataset of 40,597 $64 \times 64$ Pokémon sprites. We first implement the classic 2015 DCGAN architecture, and then construct a minimalist normalization-free convolutional backbone inspired by R3GAN (Huang et al., 2024). By training this normalization-free backbone under three objectives (unpenalized classic logistic loss, classic logistic loss with $R\_1 + R\_2$ penalties, and relativistic pairing loss with $R\_1 + R\_2$ penalties), we test whether zero-centered gradient penalties ([Section 16.4](#sec_gan_convergence)) replace batch normalization and other architectural heuristics. We then implement the standard feature-space evaluation metrics, namely Fréchet Distance (FID), Kernel Inception Distance (KID), and $k$-NN precision and recall, and examine latent space interpolation and discriminator overfitting.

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

DCGAN (Radford et al., 2015) retains the classic non-saturating logistic objective of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan) and stabilizes convolutional training through a set of architectural conventions:

- Spatial upsampling in the generator uses *transposed convolutions* (fractional-strided convolutions), while downsampling in the discriminator uses strided convolutions instead of pooling layers.
- *Batch normalization* is applied after every convolution except the generator output layer and the discriminator input layer.
- The generator uses ReLU hidden activations and a $\tanh$ output activation (matching pixel values in $[-1, 1]$), whereas the discriminator uses leaky ReLU ($\text{slope} = 0.2$) throughout to prevent zero-gradient dead zones.
- Weights are initialized from $\mathcal{N}(0, 0.02^2)$, and Adam uses reduced momentum $\beta\_1 = 0.5$.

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

As shown in Figure: The DCGAN architecture (Radford et al., 2015) (at base channel width…, the DCGAN generator chains five transposed convolutions across resolutions $1 \to 4 \to 8 \to 16 \to 32 \to 64$, halving the channel width at each stage before outputting 3 RGB channels. The discriminator mirrors this hierarchy with strided convolutions down to a single $1 \times 1$ logit.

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

The loop `d2l.train_gan` of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan), which alternates a logistic-regression step of the critic with a non-saturating step of the generator, applies to images unchanged. We use the DCGAN settings with a larger minibatch, 256 images instead of the paper's 128: learning rate $2 \cdot 10^{-4}$, $\beta\_1 = 0.5$, and convolution kernels drawn from $\mathcal{N}(0, 0.02^2)$. Batch-normalization scales start from $\mathcal{N}(1, 0.02^2)$ and offsets at zero, as in the authors' released code.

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

$$\bar\theta \leftarrow \beta\\, \bar\theta + (1 - \beta)\\, \theta, \qquad \beta = 2^{-1/n\_{1/2}},$$

so that the weight of a past step halves every $n\_{1/2}$ steps, the *half-life*. The iterates of the game rotate around the equilibrium ([Section 16.4](#sec_gan_convergence)), so their average sits closer to it than they do. Batch-normalization statistics are not parameters, and the average copies them from the live network. The copies belong to the live weights, not to the averaged ones, so after training we re-estimate them.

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

The printed critic loss is the sum of the two batch means of [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan), which equals $2 \log 2 \approx 1.39$ at the equilibrium; the generator's loss would equal $\log 2 \approx 0.69$ there.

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

Over the years following DCGAN, large-scale image GANs accumulated numerous architectural stabilizers (StyleGAN2 (Karras et al., 2020) combined ten distinct techniques). R3GAN (Huang et al., 2024) demonstrated that once the objective is regularized with $R\_1 + R\_2$ gradient penalties and the relativistic pairing loss, those ad-hoc architectural devices can be removed. In particular, omitting batch normalization from the discriminator is essential when using $R\_1$ and $R\_2$, because batch normalization couples samples across a minibatch and invalidates per-sample input-gradient computation.

#### Architecture and Fan-In Initialization <a id="architecture-and-fan-in-initialization" name="architecture-and-fan-in-initialization"></a>

We build a minimalist convolutional backbone (Figure: The normalization-free convolutional backbone) without normalization layers or output $\tanh$:

- The generator concatenates a learned $4 \times 4 \times 128$ constant tensor with a linear projection of $z$ ($4 \times 4 \times 100$, plus optional extra channels used for class conditioning in [Section 16.6](#sec_gan_conditional)) and upsamples four times ($4 \to 8 \to 16 \to 32 \to 64$) via bilinear interpolation followed by a $3 \times 3$ convolution and leaky ReLU ($\text{slope} = 0.2$). Bilinear upsampling followed by a $3 \times 3$ convolution avoids the checkerboard artifacts caused by uneven transposed-convolution overlap (Figure: Overlap counts of a transposed convolution with stride 2) (Odena et al., 2016).
- The critic mirrors this structure with $3 \times 3$ convolutions, leaky ReLU, and bilinear downsampling down to a $4 \times 4$ feature map $\phi(x)$ followed by a linear head.
- To preserve activation variance across layers without batch normalization, all weights use He fan-in initialization (He et al., 2015) scaled for leaky ReLU of slope $0.2$: variance $2 / ((1 + 0.2^2)\\,n\_{\mathrm{in}})$.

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

We train the normalization-free backbone three times from identical initial weights using Adam ($\beta\_1 = 0, \beta\_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), batch size 64, random horizontal flips, and EMA ($\text{half-life} = 500$ steps), varying only the training objective:

$$L(D) + \frac{\gamma}{2}\Big(\mathbb{E}\_x\big[\\|\nabla\_x D(x)\\|^2\big] + \mathbb{E}\_{x'}\big[\\|\nabla\_{x'} D(x')\\|^2\big]\Big),$$

where $L(D)$ is either the classic logistic loss (`d2l.gan_loss_D`) or the relativistic pairing loss (`d2l.rpgan_loss_D`), and the generator uses the corresponding non-saturating loss:

| arm | critic loss | gradient penalty | steps |
|:--|:--|:--|--:|
| `NS` | classic logistic | $\gamma = 0$ (none) | 6,000 |
| `NS + R1 + R2` | classic logistic | $\gamma = 10$ | 12,000 |
| `RpGAN + R1 + R2` | relativistic pairing | $\gamma = 10$ | 12,000 |

Comparing the first two arms isolates the effect of the $R\_1 + R\_2$ gradient penalty (the unpenalized arm is stopped at 6,000 steps because it collapses well before then); comparing the second and third arms isolates the effect of pairwise ranking (Exercise [Gradient penalty weight and image resolution](#ex_dcgan-penalty-weight-resolution) analyzes how $\gamma$ scales with image resolution). Two saved helpers support the training loop: `sample_real` draws random minibatches with horizontal flips, and `pair_stats` computes pairwise ranking accuracy $\hat P(D(x) \gt  D(x'))$ and the mean relativistic rank weight $w\_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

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

The saved loop `train_r3gan` alternates `d2l.critic_step` and `d2l.generator_step` of [Section 16.4](#sec_gan_convergence) on flipped real batches and updates the EMA generator after every step. The critic step returns the batch means of $R\_1$ and $R\_2$, so the critic's steepness on real images, $\mathbb{E}\_x\\|\nabla\_x D(x)\\|^2$, is logged in every arm (with weight $\gamma = 0$ in the first). Every 250 steps the loop also applies `pair_stats` to 256 fresh pairs:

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

Plotting the critic's squared input gradient $\mathbb{E}\_x[\\|\nabla\_x D(x)\\|^2]$, the pairwise ranking accuracy $\hat P(D(x) \gt  D(x'))$, and the relativistic rank weight $w\_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ every 250 steps shows how the gradient penalty stabilizes training:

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

Without $R\_1 + R\_2$, the critic's squared gradient norm climbs by two orders of magnitude (reaching $1\text{--}8$ vs. $\sim 0.01$ for the penalized critics). While all three critics order $\gt  90\\%$ of pairs correctly, the penalized critics maintain a small score margin ($w\_{\mathrm{Rp}} \in [0.25, 0.40]$, corresponding to a median logit difference around $0.7$), whereas the unpenalized critic drives $w\_{\mathrm{Rp}}$ below $0.15$.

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

Without batch normalization or gradient penalties, the `NS` arm suffers complete mode collapse (producing a uniform gray texture across all 64 latent codes; see Exercise [Weight initialization and mode collapse](#ex_dcgan-rerun-arm-classic-loss)). Adding $R\_1 + R\_2$ (`NS + R1 + R2` and `RpGAN + R1 + R2`) prevents collapse and produces diverse, centered sprite silhouettes on clean white backgrounds.

### Quantitative Evaluation Metrics <a id="quantitative-evaluation-metrics" name="quantitative-evaluation-metrics"></a>

Visual inspection easily spots catastrophic collapse, but comparing two working generators requires quantitative metrics. Standard GAN evaluation embeds $n$ real images and $n$ generated images through a pretrained feature extractor $\phi(x) \in \mathbb{R}^d$ and measures the discrepancy between the two empirical feature distributions using closed-form distances from [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives).

#### FID and KID <a id="fid-and-kid" name="fid-and-kid"></a>

1. **Fréchet Inception Distance (FID)** (Heusel et al., 2017) fits multivariate Gaussians $\mathcal{N}(\mu\_p, \Sigma\_p)$ and $\mathcal{N}(\mu\_q, \Sigma\_q)$ to the real and generated feature clouds and computes the squared Wasserstein-2 distance between them (Dowson & Landau, 1982; Givens & Shortt, 1984):

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\\| \mu\_p - \mu\_q \big\\|^2 \\
   &\quad + \mathrm{tr}\\!\Big( \Sigma\_p + \Sigma\_q
   - 2 \big( \Sigma\_p^{1/2}\\, \Sigma\_q\\, \Sigma\_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$

   <p align="right">(16.5.1)</p>

<a id="eq_gan_fid" name="eq_gan_fid"></a>

   FID depends only on the first two moments of the feature distribution, and its plug-in sample covariance estimator has a positive $O(1/n)$ bias at finite sample sizes (Exercise [Finite-sample bias of FID versus KID](#ex_dcgan-measure-finite-sample-bias)).

2. **Kernel Inception Distance (KID)** (Binkowski et al., 2018) computes the unbiased squared Maximum Mean Discrepancy (`d2l.mmd2_unbiased`, [Section 16.2](22_chapter_generative-adversarial-networks-01-notation.md#sec_gan_objectives)) using the cubic polynomial kernel $k(u, v) = (u^\top v / d + 1)^3$, which compares feature moments up to order three (Exercise [Moments captured by FID and KID](#ex_dcgan-moments-fid-kid)):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n\_p(n\_p-1)} \sum\_{i \neq i'} k\big(\phi(x\_i), \phi(x\_{i'})\big) \\
   &\quad + \frac{1}{n\_q(n\_q-1)} \sum\_{j \neq j'} k\big(\phi(x'\_j), \phi(x'\_{j'})\big) \\
   &\quad - \frac{2}{n\_p n\_q} \sum\_{i,j} k\big(\phi(x\_i), \phi(x'\_j)\big).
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

A single distance like FID or KID conflates two distinct failure modes: *poor fidelity* (generating unrealistic images outside the support of $p$) and *poor coverage* (mode dropping, failing to cover parts of $p$). Kynkaanniemi et al. (2019) separate them using $K$-nearest-neighbor balls in feature space. Around each real feature $\phi(x\_i)$, let $B(\phi(x\_i), r\_i)$ be the Euclidean ball reaching its $K$-th nearest real neighbor; define $B(\phi(x'\_j), r'\_j)$ analogously among the generated features (we use $K = 3$). Then:

$$
\begin{aligned}
\mathrm{precision} &= \frac{1}{n\_q} \sum\_{j=1}^{n\_q} \mathbb{1}\Big[\phi(x'\_j) \in \textstyle\bigcup\_i B\big(\phi(x\_i), r\_i\big)\Big], \\
\mathrm{recall} &= \frac{1}{n\_p} \sum\_{i=1}^{n\_p} \mathbb{1}\Big[\phi(x\_i) \in \textstyle\bigcup\_j B\big(\phi(x'\_j), r'\_j\big)\Big].
\end{aligned}
$$

*Precision* is the fraction of generated samples that fall within the estimated real feature support, while *recall* is the fraction of real samples covered by the estimated generated feature support. When a generator collapses to a single output, its $K$-NN radii $r'\_j$ shrink to zero, driving recall to $0$.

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
2. **Collapse vs. penalized training:** The collapsed unpenalized `NS` arm scores $\text{FD} \approx 64\text{--}72$ with $\text{recall} = 0.00$ and $\text{precision} \leq 0.07$. Adding $R\_1 + R\_2$ reduces FD by an order of magnitude ($\sim 3.5\text{--}5.5$) and raises precision to $\sim 0.35\text{--}0.4$ and recall to $\sim 0.4$.
3. **Feature-space sensitivity (DCGAN vs. penalized backbone):** Even though the penalized backbone produces cleaner visual outlines and white backgrounds at $64 \times 64$, the 2015 DCGAN achieves a lower FD ($\sim 2$) and $\widehat{\mathrm{MMD}}^2$ in our $32 \times 32$ CIFAR-10 classifier features, where $2 \times 2$ downsampling smooths out DCGAN's high-frequency blotches. Feature-space metrics always reflect the invariance and resolution of their underlying feature network.

### Latent Interpolation and Critic Overfitting <a id="latent-interpolation-and-critic-overfitting" name="latent-interpolation-and-critic-overfitting"></a>

#### Latent Space Interpolation <a id="latent-space-interpolation" name="latent-space-interpolation"></a>

To check that the generator has learned a smooth mapping from latent codes to images rather than memorizing discrete templates, we linearly interpolate between 64 pairs of latent vectors, $z\_t = (1 - t)z\_0 + t z\_1$ for $t \in [0, 1]$, and compare the generated images $G(z\_t)$ against pixelwise cross-fades $(1 - t)G(z\_0) + t G(z\_1)$.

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

DCGAN stabilizes convolutional adversarial training under the classic logistic loss through transposed and strided convolutions, batch normalization, small weight initialization ($\sigma = 0.02$), and Adam with $\beta\_1 = 0.5$. Removing batch normalization and architectural stabilizers causes the unpenalized logistic loss to collapse completely, whereas adding zero-centered gradient penalties ($R\_1 + R\_2$) damps critic gradients by two orders of magnitude and allows a minimalist bilinear-resampling backbone to train reliably. Exponential moving averaging of the generator weights damps minimax oscillations further, provided batch-normalization running statistics are recalibrated when present. Finally, quantitative image evaluation compares real and generated feature clouds via Fréchet Distance ([Eq. 16.5.1](#eq_gan_fid)), Kernel Inception Distance ([Eq. 16.5.2](#eq_gan_kid)), and $K$-NN precision and recall, always calibrated against a real-versus-real finite-sample floor.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_dcgan-penalty-weight-resolution" name="ex_dcgan-penalty-weight-resolution"></a>**Gradient penalty weight and image resolution.** Because $\nabla\_x D(x)$ has units of inverse length, the penalty weight $\gamma$ depends on image resolution and pixel scaling.
    1. Let $U$ upsample a $64 \times 64$ image $x$ to $128 \times 128$ by replicating each pixel into a $2 \times 2$ block, and let $A$ average each $2 \times 2$ block so that $D' = D \circ A$ satisfies $D'(Ux) = D(x)$. Express $\\|\nabla D'(Ux)\\|^2$ in terms of $\\|\nabla D(x)\\|^2$, and find the penalty weight $\gamma'$ that makes the $128 \times 128$ penalty equal to the $64 \times 64$ penalty.
    1. How must $\gamma$ be rescaled if pixel values are normalized to $[0, 1]$ instead of $[-1, 1]$?
    1. Relate your result in (a) to the heuristic $\gamma \propto r^2 / B$ (for resolution $r$ and batch size $B$) used in StyleGAN2-ADA (Karras et al., 2020).

1. <a id="ex_dcgan-scale-free-overfitting-statistic" name="ex_dcgan-scale-free-overfitting-statistic"></a>[code] **Scale-free critic overfitting statistics.** To compare critic memorization across objectives with different score scales, Karras et al. (2020) define

   $$
   \begin{aligned}
   r\_v &= \frac{\mathbb{E}[D\_{\textrm{train}}] - \mathbb{E}[D\_{\textrm{holdout}}]}{\mathbb{E}[D\_{\textrm{train}}] - \mathbb{E}[D\_{\textrm{generated}}]}, \\
   r\_t &= \mathbb{E}\big[\mathrm{sign}(D\_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Show that $r\_v$ is invariant to positive affine transformations $D \mapsto aD + c$ ($a \gt  0$), whereas the raw gap $\mathbb{E}[D\_{\textrm{train}}] - \mathbb{E}[D\_{\textrm{holdout}}]$ scales with $a$ and $r\_t$ depends on the shift $c$.
    1. For a shift-invariant pairing critic, under what transformations of $D$ is $\mathbb{E}[\mathrm{sign}(D\_{\textrm{train}} - D\_{\textrm{holdout}})]$ invariant, and what value does it take when training and held-out scores have identical distributions?
    1. Modify `train_arm` to return `net_D` and compute $r\_v$ and $\mathbb{E}[\mathrm{sign}(D\_{\textrm{train}} - D\_{\textrm{holdout}})]$ across 1,024 images for each of the three arms.

1. <a id="ex_dcgan-measure-finite-sample-bias" name="ex_dcgan-measure-finite-sample-bias"></a>[code] **Finite-sample bias of FID versus KID.**
    1. Compute the real-versus-real FD and $\widehat{\mathrm{MMD}}^2$ between two disjoint sets of $n$ training sprites for $n \in \\{250, 500, 1000, 2000, 4059\\}$ across five random splits each.
    1. Fit a linear regression of FD against $1/n$ and extrapolate to $1/n \to 0$ (Chong & Forsyth (2020)). How large is the finite-sample bias at $n = 500$ and $n = 4{,}059$?
    1. Repeat the $1/n$ linear fit for the `RpGAN + R1 + R2` generator against held-out sprites. Because the $1/n$ slope depends on the generator's feature covariance, explain how finite-sample bias at small $n$ can reverse the ranking of two generators.

1. <a id="ex_dcgan-rerun-arm-classic-loss" name="ex_dcgan-rerun-arm-classic-loss"></a>[code] **Weight initialization and mode collapse.** ● Define sample diversity as the mean pairwise feature distance of generated images on `z_show` divided by the mean pairwise feature distance of 64 held-out sprites.
    1. Log sample diversity and $\mathbb{E}\_x[\\|\nabla\_x D(x)\\|^2]$ every 500 steps over 5,000 steps for the unpenalized `NS` arm under He fan-in initialization and under $\mathcal{N}(0, \sigma^2)$ initialization with $\sigma \in \\{0.01, 0.02, 0.05\\}$. Does the spike in critic gradient norm precede the drop in diversity?
    1. Repeat the fan-in run across three seeds and measure how much the collapse step varies from seed to seed.

1. <a id="ex_dcgan-moments-fid-kid" name="ex_dcgan-moments-fid-kid"></a>**Moments captured by FID and KID.** ●
    1. Expand the cubic KID kernel $k(u, v) = (u^\top v / d + 1)^3$ via the binomial theorem to show that the population $\mathrm{MMD}^2(p, q)$ equals

       $$\sum\_{j=1}^{3} \binom{3}{j} d^{-j}\\, \big\\| \mathbb{E}\_p[u^{\otimes j}] - \mathbb{E}\_q[u^{\otimes j}] \big\\|\_F^2,$$

       and thus compares the first three moments of the feature distribution.
    1. In 1D ($d = 1$), compute the population FID and cubic-kernel $\mathrm{MMD}^2$ between $p = \mathcal{N}(0, 1)$ and (i) a shifted exponential distribution $X - 1$ with $X \sim \textrm{Exp}(1)$ (mean $0$, variance $1$, skewness $2$), and (ii) the symmetric mixture $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 \lt  a \lt  1$).

1. <a id="ex_dcgan-augmentation-leaks" name="ex_dcgan-augmentation-leaks"></a>**Non-leaking data augmentations.** ● Let $F$ be the horizontal flip operator and $T\_\rho r = (1 - \rho)r + \rho\\,F\_\\# r$ be the distribution obtained by flipping samples from $r$ with probability $\rho$.
    1. When only real images are flipped with $\rho = \tfrac12$ (as in `sample_real`), the generator is trained toward $T\_{1/2} p$. If a fraction $\alpha$ of true sprites face left without a right-facing counterpart, what fraction of samples from an optimal generator will face right?
    1. When $T\_\rho$ is applied to both real and generated images inside the critic, use $F^2 = I$ to show that $T\_\rho q = T\_\rho p \implies q = p$ whenever $\rho \neq \tfrac12$ (*non-leaking*, Karras et al. (2020)), whereas at $\rho = \tfrac12$ any distribution sharing the flip-symmetrized density of $p$ is indistinguishable from $p$.

[Discussions](https://d2l.discourse.group/t/36812)

## Conditional Generation <a id="sec_gan_conditional" name="sec_gan_conditional"></a>

The generators in [Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan) and [Section 16.5](#sec_dcgan) are *unconditional*: they draw random samples from the marginal data distribution $p(x)$ without any way to specify a desired class, text prompt, or input image. Shortly after the original GAN paper, Mirza & Osindero (2014) introduced *conditional GANs* (cGANs) by feeding a conditioning variable $c$ to both the generator $G(z, c)$ and the discriminator $D(x, c)$.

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

Let data–condition pairs $(x, c) \sim p(x, c)$ be drawn from the joint data distribution, where $c$ may be a discrete class label, a text embedding, or an image. To match the condition marginal $p(c)$, we sample $c \sim p(c)$ from the real data and generate $x' = G(z, c) \sim q(\cdot \mid c)$, inducing the generated joint distribution $q(x, c) = p(c)\\,q(x \mid c)$. The conditional log-loss objective applies the classic binary log-loss formulation ([Section 16.1](22_chapter_generative-adversarial-networks-01-notation.md#sec_basic_gan)) to the pairs $(x, c)$:

$$
\begin{aligned}
V(D) &= \mathbb{E}\_{(x, c) \sim p}\big[\log \sigma(D(x, c))\big] \\
&\quad + \mathbb{E}\_{c \sim p(c),\\; x' \sim q(\cdot \mid c)}\big[\log \sigma(-D(x', c))\big].
\end{aligned}
$$

<p align="right">(16.6.1)</p>

<a id="eq_gan_cond_V" name="eq_gan_cond_V"></a>

Because the pointwise optimization over $D(x, c)$ is identical to the unconditional derivation on the product space $\mathcal{X} \times \mathcal{C}$, the optimal conditional critic is the log ratio of the joint densities, from which the shared marginal $p(c)$ cancels:

$$
\begin{aligned}
D^\star(x, c)
&= \log \frac{p(x, c)}{q(x, c)}
= \log \frac{p(c)\\, p(x \mid c)}{p(c)\\, q(x \mid c)}
= \log \frac{p(x \mid c)}{q(x \mid c)} .
\end{aligned}
$$

<p align="right">(16.6.2)</p>

<a id="eq_gan_cond_dstar" name="eq_gan_cond_dstar"></a>

Thus, for each condition $c$, the optimal critic computes the log density ratio between the conditional distributions $p(\cdot \mid c)$ and $q(\cdot \mid c)$. Substituting $D^\star(x, c)$ back into [Eq. 16.6.1](#eq_gan_cond_V) yields the expected conditional Jensen–Shannon divergence:

$$
\begin{aligned}
\max\_D V(D)
&= \mathbb{E}\_{c \sim p(c)}\Big[\\, 2\\, \mathrm{JS}\big(p(\cdot \mid c),\\, q(\cdot \mid c)\big) \Big] - 2 \log 2 .
\end{aligned}
$$

<p align="right">(16.6.3)</p>

<a id="eq_gan_cond_value" name="eq_gan_cond_value"></a>

This attains its global minimum $-2\log 2$ if and only if $q(\cdot \mid c) = p(\cdot \mid c)$ for every condition $c$ with $p(c) \gt  0$.

#### Conditional versus Marginal Matching <a id="conditional-versus-marginal-matching" name="conditional-versus-marginal-matching"></a>

Matching every conditional slice $q(\cdot \mid c) = p(\cdot \mid c)$ is strictly stronger than matching the marginal image distribution $q(x) = p(x)$. For example, suppose a CIFAR-10 generator produces realistic images but shifts all class labels cyclically ($q(\cdot \mid c) = p(\cdot \mid c + 1)$). Because all 10 classes have equal prior probability $p(c) = 1/10$, its marginal image distribution $q(x)$ matches $p(x)$ exactly, achieving the minimum unconditional divergence $\mathrm{JS}(p(x), q(x)) = 0$. In the conditional objective [Eq. 16.6.3](#eq_gan_cond_value), however, every slice is compared against a mismatched class ($\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$), yielding a near-maximal conditional divergence (Exercise [Two Gaussian slices with known densities](#ex_conditional-verify-decomposition-eqref-eq)).

Conversely, note that each condition $c$ is weighted by its prior frequency $p(c)$ in [Eq. 16.6.3](#eq_gan_cond_value): a rare condition with probability $p(c) = \epsilon$ contributes at most $2\epsilon \log 2$ to the objective, so imbalanced datasets often require class-balanced sampling to prevent the generator from ignoring rare classes.

### Conditioning Architectures <a id="conditioning-architectures" name="conditioning-architectures"></a>

#### Three Conditioning Mechanisms <a id="three-conditioning-mechanisms" name="three-conditioning-mechanisms"></a>

Figure: Three conditioning mechanisms for GANs illustrates the three primary ways to feed a condition $c$ into a generator or discriminator:

1. *Concatenation* (Mirza & Osindero, 2014) embeds $c$ into a vector $e\_c$ and concatenates it with the latent vector $z$ (or broadcasts and concatenates it with spatial feature maps).
2. *Feature modulation* scales and shifts each channel of an intermediate feature map $h$ via learned functions of $c$: $a(c) \odot h + b(c)$. When $h$ is normalized first, this is *conditional batch normalization* (De-Vries et al., 2017; Brock et al., 2019) (or AdaIN / FiLM), injecting the condition at every resolution of the generator.
3. *Projection discriminator head* (Miyato & Koyama, 2018) takes the inner product of a class embedding $e\_c$ with the discriminator's pooled feature vector $\phi(x)$ and adds an unconditional score $\psi\_0(x)$.

![Three conditioning mechanisms for GANs. Left: concatenation appends an embedding $e\_c$ to the input or feature map. Middle: feature modulation applies a condition-dependent channelwise scale and shift $a(c) \odot h + b(c)$. Right: the projection discriminator head computes $e\_c^\top \phi(x) + \psi\_0(x)$.](img/mdl-gan-conditioning.svg)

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
\\;=\\; \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} .
$$

<p align="right">(16.6.4)</p>

<a id="eq_gan_cond_bayes" name="eq_gan_cond_bayes"></a>

The first term measures *class alignment* (the log ratio of the real and generated class posteriors at $x$), while the second measures *unconditional sample realism*. If we model both class posteriors as softmax classifiers over a shared feature representation $\phi(x)$, namely $p(c \mid x) \propto \exp(u\_c^\top \phi(x))$ and $q(c \mid x) \propto \exp(w\_c^\top \phi(x))$, their log ratio is $(u\_c - w\_c)^\top \phi(x)$ plus a $c$-independent log-partition difference. Absorbing the log-partition difference and $\log(p(x)/q(x))$ into a single scalar head $\psi\_0(x)$ and setting $e\_c = u\_c - w\_c$ yields the *projection discriminator* of Miyato & Koyama (2018) (Exercise [Expressiveness of the projection discriminator head](#ex_conditional-projection-derivation-modeled-both); compare with the auxiliary classifier GAN in Exercise [Auxiliary Classifier GAN (AC-GAN) bias](#ex_conditional-auxiliary-classifier-bias)):

$$
D(x, c) \\;=\\; e\_c^\top \phi(x) + \psi\_0(x).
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
- `ProjectionCritic` sums the $4 \times 4$ feature map `self.phi(x)` spatially to obtain $\phi(x)$ and evaluates $e\_c^\top \phi(x) + \psi\_0(\phi(x))$ ([Eq. 16.6.5](#eq_gan_cond_projection)), initializing $e\_c = 0$ so the critic starts as an unconditional discriminator.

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

`ProjectionCritic` implements [Eq. 16.6.5](#eq_gan_cond_projection). The base class's `phi` returns the $4 \times 4$ feature map after the mixing convolution; summing it over positions gives $\phi(x)$. A linear head on $\phi(x)$ gives $\psi\_0(x)$ and replaces the base head, which reads the flattened map, and a table holds one embedding $e\_c$ per class. The table starts at zero, so the critic begins as an unconditional critic and learns the label term from the data.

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

We train with `d2l.train_r3gan` ([Section 16.5](#sec_dcgan)) for 15,000 steps using batch size 128 and gradient penalty weight $\gamma = 0.5$. In each minibatch, the generated images are conditioned on the exact class labels $y$ of the real minibatch, so the relativistic pairing loss $\log \sigma(D(x, c) - D(x', c))$ always compares a real image and a generated image of the *same* class $c$. Note that because comparisons are purely within-class, $D(x, c)$ is shift-invariant up to an independent additive constant $\zeta\_c$ per class (Exercise [Using the projection critic as a classifier](#ex_conditional-critic-classifier)); the logged held-out pairwise ranking accuracy $\hat P(D(x, c) \gt  D(x', c))$ on 512 test pairs is invariant to these per-class shifts.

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

We train the 3-block CIFAR-10 classifier `d2l.FeatureCNN` ([Section 16.5](#sec_dcgan)) for 15 epochs as our independent referee (achieving $\sim 78\\%$ test accuracy) and use both its class predictions and its 128D penultimate feature layer.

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

Conditioning both the generator $G(z, c)$ and critic $D(x, c)$ on $c \sim p(c)$ yields the optimal slice-wise critic $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ and minimizes the expected conditional divergence $\mathbb{E}\_{c \sim p(c)}[2\\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$. Applying Bayes' rule decomposes $D^\star(x, c)$ into a class-alignment term $\log(p(c \mid x)/q(c \mid x))$ and an unconditional realism term $\log(p(x)/q(x))$, motivating the projection discriminator head $D(x, c) = e\_c^\top \phi(x) + \psi\_0(x)$ (Miyato & Koyama, 2018). Evaluating a conditional generator requires separating condition alignment (via an independent referee classifier), sample fidelity (per-class precision), and within-class diversity (per-class recall and feature distances). Without a recall metric, a generator that emits only canonical class prototypes can achieve high classifier alignment and high precision while collapsing intra-class diversity.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_conditional-verify-decomposition-eqref-eq" name="ex_conditional-verify-decomposition-eqref-eq"></a>[code] **Two Gaussian slices with known densities.** Let $c \in \\{1, 2\\}$ be equiprobable with $p(\cdot \mid 1) = \mathcal{N}(-2, 1)$ and $p(\cdot \mid 2) = \mathcal{N}(2, 1)$, and suppose $q(\cdot \mid 1) = \mathcal{N}(0, 1)$ while $q(\cdot \mid 2) = \mathcal{N}(2, 1)$.
    1. Compute the theoretical value [Eq. 16.6.3](#eq_gan_cond_value) by 1D numerical quadrature.
    1. Train a small MLP critic on $(x, \text{one\\_hot}(c))$ to maximize [Eq. 16.6.1](#eq_gan_cond_V), verify that its converged objective matches (a), and plot $D(x, c)$ against the exact log density ratio [Eq. 16.6.2](#eq_gan_cond_dstar) for both slices.
    1. Now suppose the generator swaps the two classes: $q(\cdot \mid 1) = \mathcal{N}(2, 1)$ and $q(\cdot \mid 2) = \mathcal{N}(-2, 1)$. Compute both the conditional value [Eq. 16.6.3](#eq_gan_cond_value) and the marginal unconditional value (ignoring $c$), and verify by training.

1. <a id="ex_conditional-projection-derivation-modeled-both" name="ex_conditional-projection-derivation-modeled-both"></a>**Expressiveness of the projection discriminator head.** The derivation of [Eq. 16.6.5](#eq_gan_cond_projection) assumed a shared feature map $\phi(x)$ for both $p(c \mid x)$ and $q(c \mid x)$.
    1. If $p(c \mid x) \propto \exp(u\_c^\top \phi\_p(x))$ and $q(c \mid x) \propto \exp(w\_c^\top \phi\_q(x))$ use distinct feature maps, show that the resulting optimal critic still has the projection form [Eq. 16.6.5](#eq_gan_cond_projection) over the concatenated feature vector $(\phi\_p(x), \phi\_q(x))$.
    1. For $K$ discrete classes, show that *any* function $D(x, c)$ can be written in the form $e\_c^\top \phi(x) + \psi\_0(x)$ whenever $\dim(\phi(x)) \geq K$.

1. <a id="ex_conditional-critic-classifier" name="ex_conditional-critic-classifier"></a>[short-code] **Using the projection critic as a classifier.** The trained projection critic `net_D` assigns ten scores $S\_{ic} = D(x\_i, c)$ to each image $x\_i$.
    1. Use [Eq. 16.6.4](#eq_gan_cond_bayes) to express $D^\star(x, c) - D^\star(x, c')$ in terms of $p(c \mid x)$ and $q(c \mid x)$. Why does $\arg\max\_c D^\star(x, c)$ differ from the Bayes classifier $\arg\max\_c p(c \mid x)$?
    1. Because same-class pairing leaves an arbitrary per-class shift $\zeta\_c$ in $D(x, c)$, estimate $\hat\zeta\_c$ as the mean critic score on generated images of class $c$, and compare the classification accuracy on `test_X` of raw $\arg\max\_c S\_{ic}$ versus shift-corrected $\arg\max\_c (S\_{ic} - \hat\zeta\_c)$.
    1. Why must the shift-corrected critic accuracy approach random guessing ($1/10$) as $q(\cdot \mid c) \to p(\cdot \mid c)$?

1. <a id="ex_conditional-modulated-generator" name="ex_conditional-modulated-generator"></a>[code] **Modulated generator versus input concatenation.** ● Build a conditional generator in which class information enters via a `Modulate` layer after every convolution block rather than input concatenation.
    1. At initialization ($a(c) = 1, b(c) = 0$), the modulated generator's output is independent of $c$. Trace how nonzero gradients with respect to $a(c)$ and $b(c)$ arise on the first generator step from the projection critic.
    1. Train both the modulated generator and `CondGenerator` for 4,000 steps across two seeds each, and compare their mean class alignment and per-class recall.

1. <a id="ex_conditional-biggan-s-truncation-trick" name="ex_conditional-biggan-s-truncation-trick"></a>[code] **The truncation trick and the precision–recall trade-off.** The truncation trick (Brock et al., 2019) samples each latent coordinate from a standard normal distribution truncated to $[-\tau, \tau]$.
    1. For a 100D latent vector and $\tau \in \\{0.5, 1, 2\\}$, compute the expected squared norm $\mathbb{E}[\\|z\\|^2]$ under truncated sampling and compare it with $\mathbb{E}[\\|z\\|^2] = 100$ during training.
    1. Evaluate `ema_G` under truncated sampling for $\tau \in \\{0.5, 1, 2, \infty\\}$ and report class alignment, per-class precision and recall, and FD against `f_real`. Verify that decreasing $\tau$ trades recall for higher alignment and precision, moving the generator toward the centroid-prototype regime.

   *Adapted from Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), Problem 15.6.*

1. <a id="ex_conditional-auxiliary-classifier-bias" name="ex_conditional-auxiliary-classifier-bias"></a>**Auxiliary Classifier GAN (AC-GAN) bias.** ● An AC-GAN (Odena et al., 2017) trains an auxiliary classifier $C(c \mid x)$ and adds the cross-entropy $-\mathbb{E}\_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ to the generator loss.
    1. Show that this auxiliary generator loss equals

       $$\mathbb{E}\_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D\_{\textrm{KL}}\big(q(\cdot \mid x) \\,\\|\\, C(\cdot \mid x)\big)\Big].$$

    1. When $C(c \mid x) = p(c \mid x)$ and classes overlap ($H(p(\cdot \mid x)) \gt  0$), explain why minimizing this term encourages the generator to avoid overlapping regions of the data distribution, reducing within-class diversity compared to the projection discriminator ([Eq. 16.6.4](#eq_gan_cond_bayes)).

[Discussions](https://d2l.discourse.group/t/36813)

