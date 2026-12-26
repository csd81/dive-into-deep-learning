# Reinforcement Learning — Part 4 of 4

Part 4 of 4 of [Reinforcement Learning](20_chapter_reinforcement-learning.md).

## Baselines and Variance Reduction <a id="sec_baselines" name="sec_baselines"></a>

In the previous section we trained a policy by raising the log-probability of every sampled action in proportion to the return of its trajectory,

$$\hat{u} = \frac{1}{n} \sum\_{i=1}^n R(\tau\_i) \sum\_{t=0}^{T-1} \nabla\_\theta \log \pi\_\theta(a\_t^i \mid s\_t^i).$$

On average this estimate is the gradient of the expected return $J(\theta)$. In a single draw it is not: with four episodes per update, a single estimate at a partly trained policy was typically off by more than three times the gradient's length, and a batch without a success gave no update at all. The weights explain much of this. On the calm lake every return is either zero or $\gamma^{T-1}$, so an action is either ignored or rewarded. A detour on a successful episode is pushed up, and the step into a hole on a failed one is never pushed down.

Williams saw the problem in the 1992 paper that introduced REINFORCE and proposed a remedy there: subtract a reference level, a *baseline*, from the return before weighting (Williams, 1992). Statisticians call this a control variate. Subtract something whose mean you know, and the estimate keeps its mean while its variance can fall. Starting from one fact, that the score of the policy's own action averages to zero, this section works out which quantities may be subtracted and how much variance each removes, measured against exact gradients. The actor-critic methods of the next chapter and the group-based updates used to post-train language models are this estimator with other baselines.

<a id="baselines-baselines-advantages-and-variance-reduction-1" name="baselines-baselines-advantages-and-variance-reduction-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="baselines-baselines-and-variance-reduction-1" name="baselines-baselines-and-variance-reduction-1"></a>

```python
import gymnasium as gym
```

We keep the calm lake, $\gamma = 0.95$ and the softmax table of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient). On the calm lake every action visibly affects the return; on slippery ice success is mostly luck, the return says little about any one action (at the uniform start, [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) found, a batch must be about nine times larger there for the same precision). Each update uses four episodes, few enough for differences in variance to show, and each training comparison runs twenty seeds, a hundred at the largest step size. Episodes are cut after 200 steps. Only a policy stuck in a loop walks that long, and its value is near zero, so the cut changes no weight measurably; without it, the large step sizes used below produce episodes thousands of steps long.

<a id="baselines-baselines-advantages-and-variance-reduction-2" name="baselines-baselines-advantages-and-variance-reduction-2"></a>

```python
gamma, eta_v = 0.95, 0.1               # discount; value-table step size
num_updates, batch_episodes = 150, 4   # small batches, to expose variance
num_seeds = 20                         # twenty seeds per arm
num_seeds_large = 100                  # at the large step size, eta = 16
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=200)
```

### The Zero-Mean Identity <a id="the-zero-mean-identity" name="the-zero-mean-identity"></a>

Every method in this section changes the weight of a score and must leave the mean in place. One identity, already used in the proof of the policy gradient theorem ([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)), guarantees this; we state it here for every differentiable policy.

#### The Zero-Mean Lemma <a id="the-zero-mean-lemma" name="the-zero-mean-lemma"></a>

For the softmax table, the score of action $a$ at state $s$ has one nonzero block, at the preferences of state $s$:

$$\frac{\partial \log \pi\_\theta(a \mid s)}{\partial \theta\_{s,a'}} = \mathbf{1}(a' = a) - \pi\_\theta(a' \mid s).$$

Averaged over the policy's own action at $s$, the indicator averages to $\pi\_\theta(a' \mid s)$ and cancels the second term. The cancellation holds for every differentiable policy.

**Lemma.** For every state $s$, $\ \sum\_{a \in \mathcal{A}} \pi\_\theta(a \mid s)\ \nabla\_\theta \log \pi\_\theta(a \mid s) = 0$.

**Proof.** $\sum\_a \pi\_\theta(a \mid s) \nabla\_\theta \log \pi\_\theta(a \mid s) = \sum\_a \nabla\_\theta\\, \pi\_\theta(a \mid s) = \nabla\_\theta \sum\_a \pi\_\theta(a \mid s) = \nabla\_\theta 1 = 0.$ $\blacksquare$

In words: at any state, the score of the sampled action has mean zero. Probability mass that one action gains, the others lose.

#### The Conditional Identity <a id="the-conditional-identity" name="the-conditional-identity"></a>

The useful consequence is slightly stronger. Suppose $c$ is any quantity that is already determined by the time the agent stands at state $s\_t$: a reward collected earlier in the trajectory, a constant, or a function of $s\_t$ itself. Conditioned on the trajectory prefix $(s\_0, a\_0, r\_0, \ldots, s\_t)$, the value $c$ is fixed while the action $a\_t$ is still random, and since the policy consults only $s\_t$, the inner expectation is the one the lemma covers:

$$
\begin{aligned}
\mathbb{E}\big[ c\ \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t) \big] &= \mathbb{E}\Big[ c\ \underbrace{\mathbb{E}\big[ \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t) \mid s\_0, a\_0, \ldots, s\_t \big]}\_{=\\,0 \textrm{ by the lemma}} \Big] \\
&= 0.
\end{aligned}
$$

We can therefore multiply any score in the REINFORCE estimator by such a quantity, or subtract such a quantity from its weight, without moving the average. The condition is about the prefix: a quantity that depends on $a\_t$ or on anything that happens after it is not covered.

### Reward-to-Go, Baselines, and Control Variates <a id="reward-to-go-baselines-and-control-variates" name="reward-to-go-baselines-and-control-variates"></a>

The identity licenses two operations on the weight at step $t$: dropping terms fixed before $a\_t$, and subtracting a quantity fixed before $a\_t$. Neither moves the mean. Whether either reduces the variance is a separate question.

#### Reward-to-Go and Causality <a id="reward-to-go-and-causality" name="reward-to-go-and-causality"></a>

In the REINFORCE estimator, the score at step $t$ is multiplied by the return $R(\tau\_i)$ of the whole trajectory, including rewards collected before action $a\_t^i$ was drawn. Those rewards are fixed by the prefix, so by the conditional identity their product with the score at step $t$ has mean zero. Removing them leaves

$$\nabla\_\theta J(\theta) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \Big[ \sum\_{t=0}^{T-1} \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)\ \sum\_{t'=t}^{T-1} \gamma^{t'} r\_{t'} \Big].$$

This is *causality*: an action can affect the future, not the past. The inner sum equals $\gamma^t \hat{G}\_t$, where

$$\hat{G}\_t = \sum\_{t'=t}^{T-1} \gamma^{t'-t}\\, r\_{t'}$$

is the *reward-to-go* from step $t$, the discounted return of the rest of the episode. The plain estimator multiplies a sum of $T$ scores by a return that is itself a sum over $T$ steps, so its variance grows quickly with the length of the episode when rewards arrive at every step; removing the earlier rewards shortens the sum that multiplies each score. Removing a term of mean zero does not by itself lower the variance, though, because the removed term may be correlated with what remains; the measurements below show both outcomes.

Implementations, ours included, also drop the factor $\gamma^t$ and weight the score at step $t$ by $\hat{G}\_t$ alone:

$$\hat{u} = \frac{1}{n} \sum\_{i=1}^n \sum\_{t=0}^{T-1} \hat{G}\_t^i\ \nabla\_\theta \log \pi\_\theta(a\_t^i \mid s\_t^i).$$

<p align="right">(14.8.1)</p>

<a id="eq_rtg" name="eq_rtg"></a>

Dropping $\gamma^t$ is not licensed by the identity. It counts a late visit to a state as heavily as an early one, so for $\gamma \lt  1$ the mean of [Eq. 14.8.1](#eq_rtg) tilts away from $\nabla\_\theta J$. Thomas (2014) identified this bias in actor-critic algorithms, and Nota & Thomas (2020) showed that the update is the gradient of no objective at all. At the policy studied below the tilt is about eight degrees (a cosine of $0.991$) and the mean is about $1.4$ times longer (exercise [Reward-to-go, taken apart](#ex_baselines-reward-to-go-taken-apart)). We keep the convention, which the methods built on this estimator share, and measure both versions.

The reward-to-go of every step follows from one backward pass per episode, $\hat{G}\_t = r\_t + \gamma \hat{G}\_{t+1}$, starting from zero after the last step. `backward_scan` runs this recursion for any vector and factor (later sections scan other quantities with other factors) over each episode that `Batch.episodes` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) reports, and `reward_to_go` applies it to the rewards with factor $\gamma$:

<a id="baselines-reward-to-go-and-causality" name="baselines-reward-to-go-and-causality"></a>

```python
@d2l.add_to_class(d2l.Batch)  #@save
def backward_scan(self, x, factor):
    """y_t = x_t + factor * y_{t+1}, restarted at every episode boundary."""
    y = np.zeros_like(x)
    for ep in self.episodes():
        running = 0.0
        for t in reversed(range(ep.start, ep.stop)):
            running = x[t] + factor * running
            y[t] = running
    return y

@d2l.add_to_class(d2l.Batch)  #@save
def reward_to_go(self, gamma):
    """G_t: the discounted return of the rest of its episode, by one scan."""
    return self.backward_scan(self.rew, gamma)
```

#### Baselines <a id="baselines" name="baselines"></a>

The second operation is subtraction. Any quantity $b$ that is determined by the trajectory prefix up to $s\_t$, whether a constant or a function $b(s\_t)$ of the current state, can be subtracted from the reward-to-go:

$$\hat{u} = \frac{1}{n} \sum\_{i=1}^n \sum\_{t=0}^{T-1} \big( \hat{G}\_t^i - b(s\_t^i) \big)\ \nabla\_\theta \log \pi\_\theta(a\_t^i \mid s\_t^i).$$

<p align="right">(14.8.2)</p>

<a id="eq_pg_baseline" name="eq_pg_baseline"></a>

Such a $b$ is called a *baseline*. The extra term is $b(s\_t)$ times the score, which has mean zero by the conditional identity, so [Eq. 14.8.2](#eq_pg_baseline) and [Eq. 14.8.1](#eq_rtg) have the same mean.

On the lake no reward-to-go is negative, so without a baseline no sampled action is ever pushed down. Subtracting a value near the typical reward-to-go gives positive weights to continuations that did better than typical and negative weights to those that did worse. If the mean is unchanged, how can learning change? Through the variance, which the next subsection computes. And why not subtract an estimate of $Q(s\_t, a\_t)$, the best predictor of the weight? It depends on $a\_t$, so the identity no longer applies and the mean moves (exercise [Admissible baselines](#ex_baselines-admissible)).

#### Control Variates <a id="control-variates" name="control-variates"></a>

Baseline subtraction is an instance of a general method for Monte Carlo estimation. Suppose we want $\mathbb{E}[X]$, and each sample also contains a correlated quantity $Y$ whose expectation is known. For any scalar $c$, define

$$X\_c = X - c\\, \big( Y - \mathbb{E}[Y] \big).$$

<p align="right">(14.8.3)</p>

<a id="eq_control_variate" name="eq_control_variate"></a>

Since $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, the estimator $X\_c$ has the same expectation as $X$ for every $c$. Its variance is

$$\textrm{Var}(X\_c) = \textrm{Var}(X) - 2c\\, \textrm{Cov}(X, Y) + c^2\\, \textrm{Var}(Y),$$

a quadratic in $c$, minimized at

$$c^\ast = \frac{\textrm{Cov}(X, Y)}{\textrm{Var}(Y)}.$$

Substituting $c^\ast$ back in leaves the variance at $(1 - \mathrm{corr}^2)\\, \textrm{Var}(X)$, where $\mathrm{corr}$ is the correlation between $X$ and $Y$. Strong correlation permits a large reduction: at $\mathrm{corr}=0.9$ the variance falls by a factor of about five, whereas at $\mathrm{corr}=0$ it is unchanged. The quantity $Y$ is called a *control variate* for $X$.

For a policy gradient, take $X = \hat{G}\_t\\, \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)$ and $Y = \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)$. By the lemma $\mathbb{E}[Y\mid s\_t]=0$, and $c=b(s\_t)$ recovers [Eq. 14.8.2](#eq_pg_baseline): a baseline is a control variate built from the score. The best coefficient is $c^\ast$, computed separately for each state; for a vector-valued score, inner products replace the products and give the optimal baseline $b^\ast$ of exercise [Optimal constant baseline](#ex_baselines-optimal-constant-baseline). Greensmith et al. (2004) develop this analysis for policy gradients.

The smallest case shows the size of the effect. Take the one-step problem of Figure: One REINFORCE step on a one-step problem: one action $a$ drawn from the normal distribution $\mathcal{N}(a; \mu, 1)$ at $\mu = 0$, and the reward $R(a)=0.4+2e^{-(a-2)^2/2}$. The expected reward is $J = \mathbb{E}[R] = 0.92$, the score with respect to $\mu$ is $a - \mu = a$, and the exact gradient is $\mathrm{d}J/\mathrm{d}\mu = 0.52$. A single-sample estimate $R(a)\\,a$ has this mean and a standard deviation of $1.34$, more than two and a half times the quantity it estimates. Subtracting the mean reward, $(R(a) - 0.92)\\,a$, cuts the standard deviation to $0.69$. The best constant is $b^\ast = \mathbb{E}[R(a)\\,a^2] / \mathbb{E}[a^2] = 1.18$, above the mean reward because actions far from zero have large scores and, here, large rewards; it leaves $1-\mathrm{corr}^2 = 0.23$ of the variance without a baseline (Figure: Two ways to quiet the score-function estimator).

![Two ways to quiet the score-function estimator. (a) In a multi-step episode, rewards collected before an action have zero expected product with its score, so only the reward-to-go $\hat G\_3$ remains. (b) On the one-step problem of Figure: One REINFORCE step on a one-step problem, subtracting the mean reward cuts the standard deviation of a single-sample estimate from $1.34$ to $0.69$; both histograms are clipped at their 1st and 95th percentiles. (c) The variance as a function of a constant baseline $b$ is a parabola, smallest at $b^\ast = 1.18$, where $0.23$ of the variance at $b = 0$ remains.](img/mdl-rl-variance-reduction.svg)

<a id="fig_rl_variance_reduction" name="fig_rl_variance_reduction"></a>

#### The Advantage and the Learned Baseline <a id="the-advantage-and-the-learned-baseline" name="the-advantage-and-the-learned-baseline"></a>

On the lake one constant cannot fit every state: a cell next to the goal has a much higher expected reward-to-go than the start. The natural state-dependent baseline is the value of the state. By [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), $V^\pi(s) = \sum\_a \pi(a \mid s)\\, Q^\pi(s, a)$, the policy's average over the values of its actions. The *advantage* of an action measures how much better it is than that average,

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}\_{a \sim \pi(\cdot \mid s)} \big[ A^\pi(s, a) \big] = 0.
$$

<p align="right">(14.8.4)</p>

<a id="eq_advantage" name="eq_advantage"></a>

The mean is zero by the relation just stated. A positive advantage marks an action that beats the policy's average at $s$. Since $\mathbb{E}[\hat{G}\_t \mid s\_t, a\_t] = Q^{\pi\_\theta}(s\_t, a\_t)$, the weight $\hat G\_t - V^{\pi\_\theta}(s\_t)$ is a sample of the advantage of the action taken, so the update raises the actions that beat the state's average and lowers the rest.

We do not know $V^{\pi\_\theta}$, but we can estimate it from the same batches. Keep a table $\hat{V}(s)$, and after each batch move the entry of every visited state toward the reward-to-go observed there,

$$\hat{V}(s\_t) \leftarrow \hat{V}(s\_t) + \eta\_V \big( \hat{G}\_t - \hat{V}(s\_t) \big),$$

<p align="right">(14.8.5)</p>

<a id="eq_value_baseline" name="eq_value_baseline"></a>

with a step size $\eta\_V$. This is REINFORCE with a baseline (Williams, 1992). The table is fitted by regression on Monte Carlo returns, the reward-to-go values of complete episodes. Targets built from $\hat{V}$'s own predictions one step later give the actor-critic methods of [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl), whose advantage estimate reduces to $\hat{G}\_t - \hat{V}(s\_t)$ when it does not bootstrap at all.

### Centering, Scaling, and Normalization <a id="centering-scaling-and-normalization" name="centering-scaling-and-normalization"></a>

Practitioners often standardize the weights of each batch or compare the samples of a group with one another, and every implementation must decide what to divide a summed loss by. Each choice changes either the estimator or only its scale, and the two are easy to confuse. Telling them apart needs a fixed policy whose exact gradient we know.

We rebuild `probe` exactly as in [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), with `d2l.train_reinforce_tabular` and the same sixteen updates of sixteen episodes. Its value $J(\theta)=V^{\pi\_\theta}(s\_0)$ is the first entry of the solution of the linear system $V = r\_\pi + \gamma P\_\pi V$ of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), with $P\_\pi(s' \mid s) = \sum\_a \pi\_\theta(a \mid s)\\, P(s' \mid s, a)$ and $r\_\pi(s) = \sum\_a \pi\_\theta(a \mid s)\\, r(s, a)$. `probe.probs` reads $\pi\_\theta$ off the probe, and `mdp.policy_value(pi_np)` solves this system in NumPy and returns $V^{\pi\_\theta}$ at every state, the exact state baseline:

<a id="baselines-centering-scaling-and-normalization-1" name="baselines-centering-scaling-and-normalization-1"></a>

```python
mdp = d2l.TabularMDP.from_gym(env, gamma)
probe = d2l.Policy.tabular(16, 4)        # the probe of sec_policygradient
list(d2l.train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))
pi_np = probe.probs(16, 4)
V_pi = mdp.policy_value(pi_np)           # the exact state baseline
```

`exact_gradient` differentiates `d2l.policy_objective` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), the same system written with the framework's arrays, at the probe's preference table. It takes the reward table `r` as an argument, so it also serves a modified reward later:

<a id="baselines-estimator-hygiene" name="baselines-estimator-hygiene"></a>

```python
theta_probe, P = probe.policy.weight.detach(), torch.as_tensor(mdp.P).float()

def exact_gradient(r):
    """grad J at the probe for the rewards r[s, a], flattened."""
    return torch.func.grad(d2l.policy_objective)(
        theta_probe, P, torch.as_tensor(r).float(), gamma).numpy().ravel()

g_exact = exact_gradient(mdp.r)
print(f'J(theta) = {V_pi[0]:.3f}, |grad J| = {np.linalg.norm(g_exact):.3f}')
```

The printed $J(\theta) = 0.313$, against a best possible $\gamma^5 \approx 0.77$, is the probe's value in [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient). Its exact gradient is the reference for every measurement below.

#### Batch Centering versus Variance Scaling <a id="batch-centering-versus-variance-scaling" name="batch-centering-versus-variance-scaling"></a>

A common variant standardizes the reward-to-go values within each batch. Collect every $\hat{G}\_t^i$ in the current batch, compute their mean $\bar{R}$ and standard deviation $\sigma$, and use

$$\tilde{G}\_t^i = \frac{\hat{G}\_t^i - \bar{R}}{\sigma + 10^{-8}}$$

<p align="right">(14.8.6)</p>

<a id="eq_pg_normalized" name="eq_pg_normalized"></a>

in place of $\hat{G}\_t^i$, where the constant $10^{-8}$ avoids dividing by zero. Subtracting $\bar{R}$ is a baseline: it changes the relative weights of the samples and can change the direction of the estimate. Because $\bar{R}$ comes from the same batch, it depends weakly on the sampled actions; the next subsection computes the resulting bias for per-trajectory weights, and exercise [Bias of batch centering](#ex_baselines-batch-centering) for the step-level weights used here.

Dividing by $\sigma + 10^{-8}$ multiplies the whole batch estimate by one positive number, so within a batch it acts as a step size that adapts to the spread of the rewards, not as a baseline. Across batches the factor is random and correlated with the batch, so the expected update tilts as well; exercise [The $\sigma$-normalized objective](#ex_baselines-sigma-objective) works out the related effect of a $\sigma$ that differs across prompts. On the lake $0\leq\hat{G}\_t\leq1$ implies $\sigma\leq1/2$, so at a fixed step size normalization takes steps at least twice as long as centering; below we measure about three times. `standardize` implements [Eq. 14.8.6](#eq_pg_normalized):

<a id="baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling" name="baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling"></a>

```python
def standardize(x, eps=1e-8):  #@save
    """Center a NumPy batch of weights and divide by its standard deviation
    (NumPy's std, which divides by the batch size)."""
    return (x - x.mean()) / (x.std() + eps)
```

#### The Leave-One-Out Baseline <a id="subsec_leave_one_out" name="subsec_leave_one_out"></a>

The batch mean includes the sample it is subtracted from. Leave-one-out centering removes this self-dependence by giving each trajectory the mean of the *other* trajectories as its baseline,

$$b\_i = \frac{1}{n-1} \sum\_{j \neq i} R(\tau\_j).$$

Trajectories are drawn independently, so $b\_i$ is independent of trajectory $i$, and the conditional zero-mean identity applies with no correction: the estimator is unbiased at every batch size. Its weights are those of centering by $\bar{R}$, scaled,

$$R\_i-b\_i=\frac{n}{n-1}(R\_i-\bar{R}),$$

so plain centering with per-trajectory weights multiplies the mean of the estimator by $(n-1)/n$, one half at $n = 2$. We verify both statements on a problem small enough to enumerate: two states visited in order, two actions at each, rewards from a table. `leave_one_out` computes the weights $R\_i - b\_i$ of one batch:

<a id="baselines-leave-one-out" name="baselines-leave-one-out"></a>

```python
def leave_one_out(R):
    """R_i - b_i, with b_i the mean of the other n - 1 returns: n/(n-1)
    times the centered returns."""
    return (R - R.mean()) * len(R) / (len(R) - 1)
```

The next cell computes the exact gradient `g` from the four possible trajectories and the exact mean of both estimators over all sixteen ordered batches of two:

<a id="baselines-the-leave-one-out-baseline-2" name="baselines-the-leave-one-out-baseline-2"></a>

```python
rng = np.random.default_rng(0)
th = rng.standard_normal((2, 2))               # a generic two-state table
pi2 = np.exp(th) / np.exp(th).sum(1, keepdims=True)
r2 = np.array([[0.3, 1.0], [0.6, 0.1]])        # r[s, a]; s0 -> s1 -> done
trajs = [(a0, a1) for a0 in range(2) for a1 in range(2)]
p = np.array([pi2[0, a0] * pi2[1, a1] for a0, a1 in trajs])
R = np.array([r2[0, a0] + r2[1, a1] for a0, a1 in trajs])
S = np.zeros((4, 2, 2))                        # the score of each trajectory
for i, (a0, a1) in enumerate(trajs):
    S[i] = -pi2
    S[i, 0, a0] += 1
    S[i, 1, a1] += 1
g = (p[:, None, None] * R[:, None, None] * S).sum(0)    # exact gradient
u_loo = u_cen = 0.0
for i in range(4):
    for j in range(4):                         # every batch of n = 2
        w, wc = leave_one_out(R[[i, j]]), R[[i, j]] - R[[i, j]].mean()
        u_loo += p[i] * p[j] * (w[0] * S[i] + w[1] * S[j]) / 2
        u_cen += p[i] * p[j] * (wc[0] * S[i] + wc[1] * S[j]) / 2
print(f'E[leave-one-out] equals the exact gradient: {np.allclose(u_loo, g)}')
print(f'E[centered] equals (n-1)/n of it:           {np.allclose(u_cen, g / 2)}')
```

Both identities hold to machine precision. Kool et al. (2019) proposed the leave-one-out baseline for REINFORCE with several samples per input, and under the name RLOO it is used to post-train language models (Ahmadian et al., 2024): sample $n$ responses to a prompt and weight each by its reward minus the mean reward of the other $n-1$.

#### The Group as the Batch <a id="subsec_baselines_group" name="subsec_baselines_group"></a>

On the lake every episode starts in the same cell, so one batch mean serves all of them. The verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) is different: four arithmetic prompts, nine shared candidate responses, and a verifier that pays one for the correct answer; the reference policy succeeds with probability $0.062$, and no policy can exceed $0.5$ because two prompts have no correct candidate. Each prompt is its own start state with its own success rate, so the baseline must be per prompt. `verifier_step` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) samples $K$ responses to each prompt and weights the score $\mathbf{e}\_y - \pi(\cdot \mid x)$ of each response $y$ by a function of the $K$ rewards. The $K$ responses to one prompt, the *group*, supply the baseline.

With rewards of zero and one, centering by the group mean has a simple form. If $k$ of the $K$ responses are correct, the group mean is $k/K$, so a correct response receives the weight $1 - k/K$ and an incorrect one $-k/K$. Without the baseline an incorrect response had weight zero; now it is pushed down, and harder the more often the policy already succeeds on that prompt. Dividing by the group's standard deviation $\sqrt{\hat p(1 - \hat p)}$, with $\hat p = k/K$, turns the two weights into

$$+\sqrt{\frac{1-\hat p}{\hat p}} \quad \textrm{and} \quad -\sqrt{\frac{\hat p}{1-\hat p}}.$$

With $K = 16$ and two correct answers, each correct response gets about $+2.65$ and each incorrect one about $-0.38$: a rare success on a hard prompt receives a large push. A group in which every response scores the same, all wrong or all right, has nothing to compare and gives every response the weight zero; [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) counted how often that happens.

The standardized weight of response $j$ in its group is

$$\hat{A}\_j = \frac{r\_j - \bar{R}}{\sigma + 10^{-8}},$$

where $\bar{R}$ and $\sigma$ are the mean and standard deviation of the $K$ rewards of the group. It is the per-trajectory form of [Eq. 14.8.6](#eq_pg_normalized), with the prompt as the start state and the group as the batch: one reward per response is standardized, not one reward-to-go per step. It is the weight of Group Relative Policy Optimization (GRPO) (Shao et al., 2024), and `group_step` is `verifier_step` with `standardize` as the weighting:

<a id="baselines-the-leave-one-out-baseline-1" name="baselines-the-leave-one-out-baseline-1"></a>

```python
def group_step(task, theta, K, reward, rng, lr=2.0):  #@save
    """verifier_step with the group-normalized weight (GRPO): the rewards
    of each prompt's K responses, standardized within the group."""
    return d2l.verifier_step(task, theta, K, reward, rng, standardize, lr)
```

The group mean includes the response's own reward, so by the leave-one-out calculation the expected group-centered update is $(K-1)/K$ times the gradient. We check this exactly for groups of two, without the division by $\sigma$. The cell computes the score of every response (`Sv`), the exact gradient of each prompt's success as the nine-term sum $\sum\_y \pi(y \mid x)\\, r(x, y)\\, (\mathbf{e}\_y - \pi(\cdot \mid x))$ (`gv`), and the exact mean of the centered update over all ordered pairs of responses (`u`):

<a id="rl-sequences-the-group-is-the-baseline-3" name="rl-sequences-the-group-is-the-baseline-3"></a>

```python
task = d2l.VerifierTask()                  # the instance of sec_mdp
K, pi, Rv = 2, task.policy(task.theta_ref), task.R
Sv = np.eye(len(task.resp))[None, :, :] - pi[:, None, :]  # eq_softmax_score
gv = np.einsum('xy,xy,xyv->xv', pi, Rv, Sv)          # the exact gradient
u = np.zeros_like(gv)
for y1, y2 in np.ndindex(len(task.resp), len(task.resp)):  # groups of K = 2
    w = (Rv[:, y1] - Rv[:, y2]) / 2                  # reward minus group mean
    u += (pi[:, y1] * pi[:, y2] * w)[:, None] * (Sv[:, y1] - Sv[:, y2]) / K
print(f'E of the group-centered update is (K-1)/K of the gradient: '
      f'{np.allclose(u, gv * (K - 1) / K)}')
print(f'rescaled by K/(K-1), leave-one-out, it is exact: '
      f'{np.allclose(u * K / (K - 1), gv)}')
```

How much does the bias matter? At $K=1$ the factor is zero: the group mean equals the response's own reward, every weight is zero, and the policy never moves, although its gradient is not zero. For $K \geq 2$ the factor only shrinks the step. The sweep fixes the budget at $6{,}400$ scored responses per prompt, so smaller groups take more steps ($3{,}200$ at $K = 2$, $200$ at $K = 32$):

<a id="rl-sequences-the-group-is-the-baseline-2" name="rl-sequences-the-group-is-the-baseline-2"></a>

```python
budget = 6400                    # scored responses per prompt, matched
for K in (1, 2, 4, 8, 32):
    rng, theta = np.random.default_rng(1), task.theta_ref.copy()
    for _ in range(budget // K):
        theta = group_step(task, theta, K, task.verify, rng)
    print(f'K = {K:2d}: success of a sampled response '
          f'{task.success(task.policy(theta)):.3f}')
```

At $K=1$ the policy keeps the reference score $0.062$, as predicted, and every $K\geq2$ reaches the ceiling of $0.5$ within the same budget, for each of the ten seeds we tried. The group supplies the per-prompt comparison that a learned value table would otherwise supply. Dividing by $\sigma$ per prompt has a further effect that this instance does not show: it changes which prompts the update favors (exercise [The $\sigma$-normalized objective](#ex_baselines-sigma-objective)).

#### The Loss Divisor <a id="subsec_pg_loss_divisor" name="subsec_pg_loss_divisor"></a>

The double sum in [Eq. 14.8.1](#eq_rtg) runs over episodes and steps, and an implementation must divide it by something. Dividing by the number of episodes $n$ gives that equation. Dividing by the total number of steps rescales each batch by the reciprocal of its mean episode length, which changes as the policy improves. Dividing each episode by its own length reweights the episodes and can change the direction. A fixed constant changes only the scale. We compute all four on one batch of four episodes of different lengths; `agg` sums the scores of batch `b` under the policy `pi` with `d2l.tabular_score` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), each weighted by its reward-to-go times a per-step factor `scale`:

<a id="baselines-summing-over-episodes-of-different-lengths" name="baselines-summing-over-episodes-of-different-lengths"></a>

```python
b = d2l.rollout(env, probe.act, 4, np.random.default_rng(6))
G, T = b.reward_to_go(gamma), np.diff(b.ep_ends, prepend=0)
print(f'episode lengths {T}, successes {int(b.rew.sum())}')

def agg(b, G, pi, scale):  # sum_t scale_t G_t score_t
    return d2l.tabular_score(b.obs, b.act, G * scale, pi).ravel()

grads = {'episodes': agg(b, G, pi_np, np.full(len(b), 1 / len(T))),
         'own length': agg(b, G, pi_np, np.repeat(1 / T, T) / len(T)),
         'total steps': agg(b, G, pi_np, np.full(len(b), 1 / len(b))),
         'a constant': agg(b, G, pi_np, np.full(len(b), 1 / 32))}
for k, u in grads.items():
    cos = u @ grads['episodes'] / (np.linalg.norm(u)
                                   * np.linalg.norm(grads['episodes']))
    print(f'{k:>12}: |grad| = {np.linalg.norm(u):.3f}, '
          f'cos to episodes = {cos:.3f}')
```

Three of the four gradients are parallel, at sizes an order of magnitude apart; the per-length version tilts away from the rest. The `policy_step` of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) divides by the total number of steps, the third choice, so the training loop below rescales its weights to recover the first. Language-model training faces the same choice with responses as episodes and tokens as steps: GRPO divides each response by its own length, DAPO divides by the total number of tokens (Yu et al., 2025), and Dr. GRPO divides by a constant, the one choice that rescales every batch by the same factor (Liu et al., 2025).

### Five Estimators Compared <a id="five-estimators-compared" name="five-estimators-compared"></a>

We now have five weightings for the score at step $t$. Which of them reduce the variance, and by how much? We answer first at a fixed policy, where the exact gradient is known, and then in training.

#### Estimators at a Frozen Policy <a id="subsec_five_estimators" name="subsec_five_estimators"></a>

The five weightings are:

1. **Trajectory return** $R(\tau)$, the unbiased REINFORCE estimator displayed at the start of this section.
2. **Reward-to-go** $\hat{G}\_t$ as in [Eq. 14.8.1](#eq_rtg), with the factor $\gamma^t$ dropped.
3. **Centered** reward-to-go $\hat{G}\_t - \bar{R}$, with $\bar{R}$ the mean over the steps of the batch.
4. **Normalized** reward-to-go [Eq. 14.8.6](#eq_pg_normalized).
5. **Value baseline** $\hat{G}\_t - V(s\_t)$: at the fixed policy the exact $V^{\pi\_\theta}$ from the linear solve, which we can afford here; in training the learned table $\hat{V}$ of [Eq. 14.8.5](#eq_value_baseline).

A sixth row, **causal**, weights the score at step $t$ by $\gamma^t \hat{G}\_t$, the unbiased estimator of the causality argument; it separates dropping past rewards from dropping $\gamma^t$.

Holding the probe fixed, we draw $2{,}000$ batches of four episodes and compute every estimator on each. `estimate` sums the weighted scores of a batch with `d2l.tabular_score` and divides by the number of episodes, as in [Eq. 14.8.1](#eq_rtg); `discounted` multiplies each reward-to-go by $\gamma^t$, counting $t$ from the start of its episode; `weightings` maps each name to a function of the batch, its reward-to-go and a value table (`per_step` repeats each episode's return over its steps). `stats` computes the three printed columns. `|mean|/|grad J|` and `cos` give the scale and direction of the estimator's mean: the length of the mean of the draws relative to $\nabla\_\theta J$, and the cosine between them. The column `noise` is the relative variance, the trace of the covariance of the draws divided by the squared length of their own mean. It is measured against each estimator's own mean because normalized weights are centered weights divided by $\sigma$, and a rescaled estimator should not be charged for its scale.

<a id="baselines-estimators-at-a-frozen-policy-1" name="baselines-estimators-at-a-frozen-policy-1"></a>

```python
def estimate(b, w, pi):
    """One draw of the estimator: weighted scores, averaged over episodes."""
    return d2l.tabular_score(b.obs, b.act, w, pi).ravel() / len(b.ep_ends)

def discounted(b, G, gamma):
    """gamma^t G_t: reward-to-go with the factor gamma^t of the gradient kept."""
    t = np.concatenate([np.arange(ep.stop - ep.start) for ep in b.episodes()])
    return gamma ** t * G

weightings = {                   # V: exact V^pi here, the learned table later
    'return': lambda b, G, V: b.per_step(b.episode_returns(gamma)),
    'causal': lambda b, G, V: discounted(b, G, gamma),
    'reward-to-go': lambda b, G, V: G,
    'centered': lambda b, G, V: G - G.mean(),
    'normalized': lambda b, G, V: standardize(G),
    'value baseline': lambda b, G, V: G - V[b.obs]}

def stats(u, g):
    """The scale and direction of the mean of the draws u against g, and
    the variance of the draws relative to their own mean."""
    m = u.mean(axis=0)
    size_m, size_g = np.linalg.norm(m), np.linalg.norm(g)
    return (size_m / size_g, m @ g / (size_m * size_g),
            ((u - m) ** 2).sum(axis=1).mean() / (m @ m))
```

The lake has a single reward, at the goal, so there are no past rewards to drop. To see causality at work, the cell repeats the measurement with a charge of $0.1$ for every move from a live cell. Every recorded step is such a move, so subtracting $0.1$ from every reward of a batch gives the same episodes under the new reward; `costly` is the MDP with the same kernel and the charged reward, which supplies the exact gradient and $V^\pi$:

<a id="baselines-five-estimators-1" name="baselines-five-estimators-1"></a>

```python
step_cost = 0.1                  # charged for every move from a live cell
live = ~np.isin(env.unwrapped.desc.ravel(), [b'H', b'G'])
costly = d2l.TabularMDP(mdp.P, mdp.r - step_cost * live[:, None], gamma)
cases = {'lake': (0.0, g_exact, V_pi),
         'step cost': (step_cost, exact_gradient(costly.r),
                       costly.policy_value(pi_np))}
rng = np.random.default_rng(4)
batches = [d2l.rollout(env, probe.act, 4, rng) for _ in range(2000)]
for case, (c, g, V) in cases.items():
    bs = [d2l.Batch(b.obs, b.act, b.rew - c, b.next_obs, b.term, b.ep_ends)
          for b in batches]
    for k, fn in weightings.items():
        u = np.stack([estimate(b, fn(b, b.reward_to_go(gamma), V), pi_np)
                      for b in bs])
        scale, cos, noise = stats(u, g)
        print(f'{case:>9} {k:>14}: |mean|/|grad J| = {scale:.2f}, '
              f'cos = {cos:.3f}, noise = {noise:5.1f}')
```

On the lake the return and causal rows agree draw for draw: with one reward at the end of a successful episode, $\gamma^t \hat{G}\_t = \gamma^{T-1}$ is the return itself at every step. Reward-to-go differs from them only by the dropped $\gamma^t$, with a mean about $1.4$ times longer and a slightly lower cosine. An unbiased estimator averaged over $2{,}000$ draws has a cosine near $0.997$, so that column shows this tilt and little else. The noise column gives the ordering that holds when the draws are repeated with other seeds: the value baseline is quietest, centered and normalized come next and agree with each other, and return and reward-to-go are noisiest. Centering removes about 40 percent of the noise of reward-to-go, and the value baseline about half. Centering also shortens the mean to about 0.8 of that of reward-to-go, near the factor $(n-1)/n = 3/4$ of per-trajectory centering. Dividing by $\sigma$ lengthens the mean about threefold and leaves the noise where centering put it, as a step size should.

With the charge per move, dropping past rewards cuts the noise of the return about threefold here. It need not. The dropped terms have mean zero but are correlated with the rest, and $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\\,\textrm{Cov}(X, Y)$ can be smaller than $\textrm{Var}(X)$: at a charge of $0.01$ per move, dropping them raises the noise by about a sixth (exercise [Reward-to-go, taken apart](#ex_baselines-reward-to-go-taken-apart)). The ordering of the other rows also belongs to this policy; at the uniform policy centering does not help (exercise [Variance ordering across policies](#ex_baselines-variance-ordering)).

#### Step Size and Variance in Training <a id="step-size-and-variance-in-training" name="step-size-and-variance-in-training"></a>

Training compounds many steps, and the step size enters. The arms below use the same seeds and differ only in the weight passed to `policy_step`. They update by plain SGD with step size $\eta$, because Adam rescales each coordinate and would partly undo the differences in scale under study. Every run updates $\hat{V}$ by [Eq. 14.8.5](#eq_value_baseline), though only the value-baseline arm uses it. `entropy` averages the entropy $-\sum\_a \pi(a \mid s) \log \pi(a \mid s)$, in nats, over the states of a batch, so each state counts as often as the agent visits it:

<a id="baselines-step-size-and-variance-in-training-1" name="baselines-step-size-and-variance-in-training-1"></a>

```python
def entropy(theta, obs):
    """Entropy of pi(.|s) in nats, averaged over the states the batch visited."""
    logp = theta - np.logaddexp.reduce(theta, axis=1, keepdims=True)
    return float(-(np.exp(logp) * logp).sum(axis=1)[obs].mean())
```

`train` is REINFORCE by plain SGD with one of the `weightings` and a step size `eta`. Its other arguments are the environment and the settings fixed at the start of the section. `policy_step` averages over the $N$ steps of a batch, while the frozen table averaged over its $n$ episodes; multiplying every weight by $N/n$ turns the first average into the second, so each arm runs the estimator the table measured. Without the factor the effective step would be $\eta\\, n/N$, which grows as episodes shorten. Given the MDP as `exact`, `train` replaces the learned table by the exact $V^{\pi\_\theta}$ of the policy about to be updated, solved afresh before every update as at the frozen policy; we call this arm the *exact baseline*. Each update records the batch's success rate, the length of the parameter step and the entropy along the batch.

`table` copies the preference table out of the policy, `d2l.plain_sgd` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) replaces the policy's Adam optimizer by plain SGD, and `d2l.run_seeds` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) calls `train` once per seed and stacks the results:

<a id="baselines-five-estimators-2" name="baselines-five-estimators-2"></a>

```python
def table(ac):
    """The policy's preference table, copied out to numpy."""
    return ac.policy.weight.detach().numpy().copy()
```

With those helpers in place, `train` runs the plain-SGD REINFORCE loop for
`num_updates` batches, scaling each per-step weight from
`weighting(batch, G, V)` by `len(batch) / batch_episodes`, updating the value
table `V` via [Eq. 14.8.5](#eq_value_baseline) (or solving $V^\pi$ exactly when
`exact` is provided), and recording the mean return, parameter step norm, and
policy entropy:

<a id="baselines-five-estimators-3" name="baselines-five-estimators-3"></a>

```python
def train(seed, weighting, eta, env, gamma, num_updates, batch_episodes,
          eta_v, exact=None):
    """REINFORCE by plain SGD; the arms differ in one line, the weight. With
    an MDP as `exact`, V is the exact V^pi of the current policy."""
    S, A = env.observation_space.n, env.action_space.n
    rng, V = np.random.default_rng(seed), np.zeros(S, np.float32)
    ac = d2l.Policy.tabular(S, A, seed=seed)
    ac.opt_pi = d2l.plain_sgd(ac.policy, eta)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G, before = batch.reward_to_go(gamma), table(ac)
        if exact is not None:              # V^pi of the policy that acted
            V = exact.policy_value(ac.probs(S, A))
        w = weighting(batch, G, V) * len(batch) / batch_episodes
        d2l.policy_step(ac, batch.obs, batch.act, w)  # sum over steps / n
        for s, g in zip(batch.obs, G):     # eq_value_baseline, every arm
            V[s] += eta_v * (g - V[s])
        yield (float(batch.episode_returns().mean()),
               float(np.linalg.norm(table(ac) - before)),
               entropy(before, batch.obs))
```

The weightings have different scales, so a shared $\eta$ gives them steps of different lengths, and step length alone changes how fast a run learns. Matching the average step length does not remove this. A step's length includes its noise, and the steps of an arm with a baseline shrink once its policy succeeds, while an arm without one keeps pushing up the actions it already takes; arms matched on average therefore still take steps of different lengths while they learn. The clean test holds the expected update fixed instead. The exact $V^{\pi\_\theta}$ is fixed before the batch is drawn, and so is the learned $\hat{V}$, which was fitted on earlier batches only. By the conditional identity, reward-to-go, the value baseline and the exact baseline therefore have the same expected update at every $\theta$, and at one $\eta$ they differ only in their noise. We run all six arms at $\eta = 2$ (`shared`) and these three again at $\eta = 16$ on `num_seeds_large` seeds (`large`). `setup` collects the settings every run shares, and each arm's runs are stacked into an array of shape (seeds, updates, 3):

<a id="baselines-five-estimators-4" name="baselines-five-estimators-4"></a>

```python
variants = ['return', 'reward-to-go', 'centered', 'normalized',
            'value baseline']
arms = {v: dict(weighting=weightings[v]) for v in variants}
arms['exact baseline'] = dict(weighting=weightings['value baseline'],
                              exact=mdp)
setup = dict(env=env, gamma=gamma, num_updates=num_updates,
             batch_episodes=batch_episodes, eta_v=eta_v)
shared = {v: d2l.run_seeds(train, num_seeds, eta=2.0, **kw, **setup)
          for v, kw in arms.items()}
large = {v: d2l.run_seeds(train, num_seeds_large, eta=16.0, **arms[v],
                          **setup)
         for v in ('reward-to-go', 'value baseline', 'exact baseline')}
```

The success rate of the three arms with a common mean at $\eta = 16$, smoothed over a ten-update window, with each band spanning the interquartile range of the seeds around their median:

<a id="baselines-five-estimators-5" name="baselines-five-estimators-5"></a>

```python
d2l.plot_curves({v: r[:, :, 0] for v, r in large.items()}, xlabel='update',
                ylabel='batch success rate', smooth=10, band='iqr')
```

`to90` finds the first update at which the success rate over the last ten updates reaches 90 percent; the tolerance absorbs the rounding of nine in ten. The cell prints, for both step sizes, the median over seeds with the fastest and slowest seed, the number of runs that never reach 90 percent within the 150 updates, and the mean step length over the updates before a run reaches 90 percent:

<a id="baselines-five-estimators-6" name="baselines-five-estimators-6"></a>

```python
def to90(curve):
    """Last update of the first 10-update window whose mean success is 0.9."""
    hit = np.convolve(curve, np.ones(10) / 10, 'valid') >= 0.9 - 1e-9
    return hit.argmax() + 9 if hit.any() else len(curve)

for name, runs in (('eta = 2', shared), ('eta = 16', large)):
    print(name)
    for v, r in runs.items():
        reach = np.array([to90(c) for c in r[:, :, 0]])
        climb = np.mean([c[:t, 1].mean() for c, t in zip(r, reach)])
        print(f'{v:>14}: to 90%: median {np.median(reach):5.1f} '
              f'[{reach.min():3d}, {reach.max():3d}], never '
              f'{(reach == num_updates).sum():2d}, |step| {climb:.2f}')
```

At the shared step size the ordering is a step-size effect. Normalization needs the fewest updates, about 30 against 50 to 70, but before reaching 90 percent its steps are about three times as long as those of centering and more than one and a half times those of reward-to-go. Centering is about as fast as the plain return and slower than reward-to-go, the weight it centers, because it shrinks the step. The three arms with a common mean cannot be told apart at this step size: each needs about 50 updates.

At $\eta = 16$ they separate. All three learn faster than at $\eta = 2$, but the exact baseline gains most: its median falls from 50 to about 20 updates, and that of reward-to-go from 51 to about 35. The larger difference is in the failures. About one reward-to-go run in seven never reaches 90 percent, against none of the exact-baseline runs. Nearly every such run has stalled: long steps along noisy directions made the policy nearly deterministic on a path that loops until the time limit or ends in a hole, every later episode returns zero, every weight is zero, and the policy never moves again. The learned table falls between the two (a median of 26 updates, and one run in twenty never reaches 90 percent), because at this step size the policy changes faster than $\hat{V}$ can follow. The step column shows that the gain is not a longer step: before reaching 90 percent the exact baseline moves at most about a sixth farther per update than reward-to-go. Lower variance does not make a small step better, since many small steps average the noise away; it makes a longer step usable (exercise [The step-size confound](#ex_baselines-step-size-confound-quantified)).

At $\eta = 2$ the slowest seed of every arm needs two to six times the updates of the fastest, and at $\eta = 16$ the runs without the exact baseline spread wider still. Twenty seeds can therefore reorder medians that lie close together. In a separate experiment with 200 seeds per arm, drawing twenty of them at random, the medians of reward-to-go and the exact baseline at $\eta = 2$ differ by more than six updates about one time in seven, while at $\eta = 16$ the exact baseline has the lower median in about 49 draws of 50, but a single reward-to-go seed that changes course can move the median of twenty by more than fifteen updates. The arms at $\eta = 16$ therefore run 100 seeds. We report medians and ranges, and check a claim on more seeds before relying on it (Henderson et al., 2018; Agarwal et al., 2021).

How deterministic does the policy become along the states the agent visits?

<a id="baselines-five-estimators-7" name="baselines-five-estimators-7"></a>

```python
d2l.plot_curves({v: large[v][:, :, 2] for v in ('reward-to-go',
                                                 'exact baseline')},
                xlabel='update', ylabel='entropy along the batch (nats)',
                reference=np.log(4), smooth=10, band='iqr')
```

At $\eta = 16$ the median of both arms falls from the uniform policy's $\ln 4 \approx 1.39$ nats to below $0.1$ nats along the batch within the first 20 to 40 updates, that of reward-to-go usually sooner. A stalled run is as deterministic as a successful one, near zero nats on the path it repeats. An average over all sixteen states would stay above $0.4$ nats, because the four holes and the goal are never acted in and keep $\ln 4$.

We can now say which weights may be used, how much variance each removes, and how to tell a better estimator from a longer step. Every estimator here indexed a table, sixteen rows of preferences and sixteen entries of $\hat{V}$. A cart on a track is described by four real numbers and never visits the same state twice; [Section 14.9](#sec_deeprl) replaces both tables by networks.

### Summary <a id="summary-8" name="summary-8"></a>

The score of a policy's own action has zero mean, and so does its product with anything fixed before the action. This lets us drop earlier rewards and subtract a baseline without changing the expected gradient. A baseline is a control variate; the state value $V^\pi$, which turns the weight into a sampled advantage, removed about half the noise at the policy we measured. Centering each trajectory's return by the batch or group mean multiplies the expected gradient by $(n-1)/n$, which leave-one-out removes; centering step by step shrinks it by a different factor. Dividing by the spread changes the step size, and with binary rewards the group-normalized weight of GRPO pushes failures down; a group of one cannot learn. A shared step size favors whichever weighting takes the longest steps. Compared at one step size and with the same mean, the exact value baseline and reward-to-go learn equally fast at a small step, while at a large step the baseline learns faster and does not stall.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_baselines-admissible" name="ex_baselines-admissible"></a>**Admissible baselines.** The conditional zero-mean identity allows any
   quantity that is already determined when the agent stands at $s\_t$ to be
   subtracted from $\hat{G}\_t$. For each candidate below, decide whether
   subtracting it in [Eq. 14.8.2](#eq_pg_baseline) leaves the expected gradient
   unchanged, and justify the answer with that condition:
    1. the time index $t$;
    1. the sum $r\_0 + \cdots + r\_{t-1}$ of the rewards collected before
       step $t$;
    1. the number $T - t$ of steps that remain in the episode;
    1. a function of the next state $s\_{t+1}$;
    1. an action-value estimate $\hat{Q}(s\_t, a\_t)$.

   For the last candidate with $\hat{Q} = Q^{\pi\_\theta}$, compute the
   expected contribution of step $t$ after the subtraction. What does the
   result say about baselines that depend on the action?
1. <a id="ex_baselines-optimal-constant-baseline" name="ex_baselines-optimal-constant-baseline"></a>**Optimal constant baseline.** Fix a state $s$, write
   $\boldsymbol{\psi} = \nabla\_\theta \log \pi\_\theta(a \mid s)$ for the
   score of the sampled action, and consider the single-step estimator
   $(\hat{G} - b)\\, \boldsymbol{\psi}$ with a constant $b$. Its mean does not
   depend on $b$, so we measure its noise by the trace of its covariance,

   $$\mathbb{E}\big[\\|(\hat{G} - b)\\, \boldsymbol{\psi}\\|^2\big] - \big\\|\mathbb{E}[\hat{G}\\, \boldsymbol{\psi}]\big\\|^2.$$

    1. Minimize the trace over $b$ and show that the minimizer is

       $$b^\ast = \frac{\mathbb{E}\big[\\|\boldsymbol{\psi}\\|^2\\, \hat{G}\big]}{\mathbb{E}\big[\\|\boldsymbol{\psi}\\|^2\big]}.$$

       Show that any other $b$ adds exactly
       $\mathbb{E}\big[\\|\boldsymbol{\psi}\\|^2\big]\\, (b - b^\ast)^2$ to the trace, and
       that $b^\ast$ is the coefficient $c^\ast$ of [Eq. 14.8.3](#eq_control_variate)
       for $X = \hat{G}\\, \boldsymbol{\psi}$ and $Y = \boldsymbol{\psi}$,
       with inner products in place of products.
    1. In the one-step problem of Figure: Two ways to quiet the score-function estimator, the
       action is $a \sim \mathcal{N}(\mu, 1)$ at $\mu = 0$, so the
       score with respect to $\mu$ is $a$. Compute $b^\ast$ for
       $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ and confirm the value $b^\ast = 1.18$. The product of the standard normal density with
       $e^{-(a-2)^2/2}$ is proportional to another normal density. Why does
       $b^\ast$ exceed $\mathbb{E}[R] = 0.92$?
1. <a id="ex_baselines-batch-centering" name="ex_baselines-batch-centering"></a>[code] **Bias of batch centering.** ● [The Leave-One-Out Baseline](#subsec_leave_one_out)
   obtains the factor $(n-1)/n$ by which per-trajectory batch centering
   shrinks the expected gradient from the leave-one-out identity
   $R\_i - b\_i = \frac{n}{n-1}(R\_i - \bar{R})$. That argument applies only to
   per-trajectory weights.
    1. Derive the factor directly, without the leave-one-out baseline. Write
       the centered estimate as
       $\frac{1}{n}\sum\_{i=1}^n \big(R(\tau\_i) - \bar{R}\big)\\, \mathbf{S}\_i$,
       where $\mathbf{S}\_i$ is the summed score of trajectory $i$ and $\bar{R}$
       the mean return of the batch, expand $\mathbb{E}[\bar{R}\\, \mathbf{S}\_i]$ into its
       $n$ terms, and use the independence of the trajectories. Which of the
       terms have a nonzero expectation?
    1. The centered arm of `train` instead subtracts the mean of all
       reward-to-go values in the batch, step by step. Extend the
       enumeration to this weighting. Each trajectory of the two-state
       problem has $\hat{G}\_0 = r\_0 + r\_1$ and $\hat{G}\_1 = r\_1$, since the
       enumeration uses no discount, and row $s$ of `S[i]` is the score of
       the step taken at state $s$. Compute the expected estimate for
       $n \in \\{2, 4, 8\\}$ and compare it with `g` through the ratio of the
       norms and the cosine.
    1. Explain the comparison. For each of the two steps, which
       reward-to-go values inside the batch mean have a nonzero expected
       product with the score of that step?
1. <a id="ex_baselines-sigma-objective" name="ex_baselines-sigma-objective"></a>**The $\sigma$-normalized objective.** ● GRPO divides the centered
   rewards of each group by their standard deviation $\sigma$, a choice
   that Liu et al. (2025) analyze. Consider a
   prompt $x$ with binary reward, $r = 1$ for a correct response and $r = 0$
   otherwise, on which the current policy succeeds with probability $p\_x$.
   Take the group so large that $\bar{R}$ and $\sigma$ equal their
   population values $p\_x$ and $\sqrt{p\_x (1 - p\_x)}$.
    1. Compute $\sigma$ for $p\_x = 0.5$ and for $p\_x = 0.9$. By what factor
       does the division amplify the update of the second prompt relative to
       the first?
    1. Let $y$ denote the sampled response. Show that

       $$\mathbb{E}\big[(r - p\_x)\\, \nabla\_\theta \log \pi\_\theta(y \mid x)\big] = \nabla\_\theta\\, p\_x.$$

       Conclude that the $\sigma$-normalized update ascends
       $\sum\_x h(p\_x)$ for a function $h$ with $h'(p) = 1/\sqrt{p(1-p)}$,
       and find $h$.
    1. Compare $h$ with the objective $\sum\_x p\_x$ of the unnormalized
       update. Which prompts gain weight relative to it? Is that the
       weighting a practitioner wants when most prompts of a training set
       are either nearly always or nearly never solved?
    1. With a finite group of $K$ responses, a prompt contributes no
       gradient when all $K$ rewards agree. Compute the probability of this
       event for $p\_x = 0.9$ and $K = 8$, and explain how it limits the
       amplification of prompts with small $\sigma$.
1. <a id="ex_baselines-variance-ordering" name="ex_baselines-variance-ordering"></a>[code] **Variance ordering across policies.** ● The frozen-policy
   comparison of [Estimators at a Frozen Policy](#subsec_five_estimators) probes one policy,
   `probe` after sixteen updates, at which $J(\theta) = 0.313$. Repeat it
   at the policies reached after $k \in \\{0, 8, 32, 64\\}$ probe updates:
   change the number of iterations of the loop that trains `probe`, and
   recompute `theta_probe`, `pi_np`, `g_exact` and `V_pi` before drawing the
   $2{,}000$ batches.
    1. Tabulate the noise of the five estimators against $k$. Does the
       ordering found at sixteen updates hold at every policy? At which
       policy does centering stop helping, and why?
    1. How do the two estimators without a baseline behave as $J(\theta)$
       approaches its maximum $\gamma^5 \approx 0.77$, and why?
    1. At $k = 0$, count how many of the batches contain no success, and
       explain what such a batch contributes to each of the five estimators.
1. <a id="ex_baselines-step-size-confound-quantified" name="ex_baselines-step-size-confound-quantified"></a>[code] **The step-size confound.** ● At the shared step size the
   normalized arm of `train` reached 90% success in the fewest updates, but
   it also took the longest steps. On a batch with $\sigma \gt  0$, the
   normalized weights [Eq. 14.8.6](#eq_pg_normalized) produce the SGD update of
   the centered weights at the step size $\eta / (\sigma + 10^{-8})$.
    1. Log $\sigma$ per batch in the normalized arm and plot the median over
       seeds of $1/(\sigma + 10^{-8})$ against the update index, skipping
       batches without a success. How does this multiplier of the step size
       change as the policy improves? What does that imply for an attempt to
       equalize the two arms by running the normalized arm at $\eta$ divided
       by the run average of $1/(\sigma + 10^{-8})$?
    1. Repeat the comparison of reward-to-go, the value baseline and the
       exact baseline at $\eta \in \\{4, 8, 32\\}$, and plot for each arm,
       against $\eta$, the median number of updates to 90% and the fraction
       of runs that never get there. Which step size is best for each arm?
       Explain why the best step size grows as the noise of the estimator
       falls.
    1. Matching step lengths instead gives a noisier arm a smaller $\eta$.
       Choose for each of the five arms of `shared` a step size at which its
       mean step length over the first 40 updates is about $0.6$, and log
       the mean step length separately before and after each run reaches
       90%. Which arms take longer steps while they learn, and why does a
       comparison at matched average step lengths still mix variance with
       step size?
1. <a id="ex_baselines-optimal-state-baseline" name="ex_baselines-optimal-state-baseline"></a>[code] **Optimal state baseline.** ●● Exercise
   [Optimal constant baseline](#ex_baselines-optimal-constant-baseline) derived the
   variance-optimal constant baseline at one state. Applied state by state,
   it gives the optimal baseline function of
   Greensmith et al. (2004), which minimizes the variance of
   a single step's term. This problem works it out for the tabular softmax
   policy and asks when it is also optimal for the episodic estimate
   `estimate`.
    1. Show from the softmax score that

       $$\\|\nabla\_\theta \log \pi\_\theta(a \mid s)\\|^2 = 1 - 2\pi\_\theta(a \mid s) + \sum\_{a'} \pi\_\theta(a' \mid s)^2.$$

       Use $\mathbb{E}[\hat{G}\_t \mid s\_t = s, a\_t = a] = Q^{\pi\_\theta}(s, a)$ to
       write the optimal baseline $b^\ast(s)$ in terms of
       $\pi\_\theta(\cdot \mid s)$ and $Q^{\pi\_\theta}(s, \cdot)$.
    1. The estimate of one episode sums the weighted scores of all its
       steps. Show that in the tabular parameterization the scores of two
       steps at different states are orthogonal, so that the squared norm of
       the estimate splits into one term per step plus cross terms between
       visits to the same state. Under which condition on the episodes does
       $b^\ast(s)$ minimize the trace of the covariance of `estimate` exactly?
       Does FrozenLake meet it?
    1. Compute $b^\ast(s)$ at `probe`, with $Q^{\pi\_\theta}$ given by
       `mdp.backup(V_pi)`, and add the weighting `G - b_star[b.obs]` to
       `weightings` in [Estimators at a Frozen Policy](#subsec_five_estimators) as
       `lambda b, G, V: G - b_star[b.obs]`. Compare its noise with that of
       the exact baseline, at `probe` and at
       the policy after 64 probe updates.
    1. At which states does $b^\ast(s)$ differ most from $V^{\pi\_\theta}(s)$?
       Explain with the weights
       $\\|\nabla\_\theta \log \pi\_\theta(a \mid s)\\|^2$ why a nearly
       deterministic state pulls $b^\ast(s)$ toward the action values of its
       rarely chosen actions, and relate the gap between the two baselines
       to the excess variance found in
       problem [Optimal constant baseline](#ex_baselines-optimal-constant-baseline)a.
1. <a id="ex_baselines-reward-to-go-taken-apart" name="ex_baselines-reward-to-go-taken-apart"></a>[code] **Reward-to-go, taken apart.** ● The reward-to-go weight of
   [Eq. 14.8.1](#eq_rtg) makes two changes to the trajectory return: it drops the
   rewards collected before each action, which the conditional identity
   allows, and it drops the factor $\gamma^t$, which it does not.
    1. Let $\rho(s) = \mathbb{E}\big[\sum\_t \mathbf{1}(s\_t = s)\big]$ be the
       expected number of visits to $s$ in one episode. As in problem
       [The dropped discount](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#ex_policy-gradient-discount-that-implementations-drop)a, the
       mean of [Eq. 14.8.1](#eq_rtg) is
       $\sum\_s \rho(s) \sum\_a \nabla\_\theta \pi\_\theta(a \mid s)\\,
       Q^{\pi\_\theta}(s, a)$, while the policy gradient weights the states by
       $\sum\_t \gamma^t \Pr(s\_t = s)$ instead. For which $\gamma$ do the two
       agree?
    1. At `probe`, compute $\rho$ by solving
       $\rho = \mathbf{e}\_{s\_0} + P\_\pi^\top \rho$ over the eleven cells that
       are neither holes nor the goal, take $Q^{\pi\_\theta}$ from
       `mdp.backup(V_pi)`, and evaluate the mean of [Eq. 14.8.1](#eq_rtg) exactly.
       Compare its cosine with `g_exact` and its length relative to
       `g_exact` with the reward-to-go row of the frozen-policy table.
    1. Dropping the earlier rewards removes a term $Y$ of mean zero from an
       estimate $X + Y$. Show that $\textrm{Var}(X) \lt  \textrm{Var}(X + Y)$
       exactly when $\textrm{Var}(Y) + 2\\,\textrm{Cov}(X, Y) \gt  0$. Repeat the
       comparison of the return and causal rows with a charge of $0.01$ per
       move instead of $0.1$, and at the policy reached after 64 probe
       updates. Does causality always reduce the noise? Explain each case by
       the sign of the covariance between the past rewards and the
       reward-to-go.

[Discussions](https://d2l.discourse.group/t/36799)

## Function Approximation in Reinforcement Learning <a id="sec_deeprl" name="sec_deeprl"></a>

Apart from the planners of [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control), which worked from known equations of motion, every quantity we have learned so far lived in a table: sixteen rows for the cells of the lake, one row for each prompt of the verifier task. Now picture a cart that balances a pole hinged on top of it. Its state is four real numbers, the cart's position and velocity and the pole's angle and angular velocity, and in a thousand episodes the agent will never see the same four numbers twice. A table over such states would need a new row for every visit, and what it learned at one visit would say nothing about the next. We want a function that gives similar values to similar states, so that what the agent learns while the pole leans left at one speed carries over to the moment it leans left at a slightly different speed.

The problem is as old as the field. Bellman named the growth of tables with the number of state variables the *curse of dimensionality* (BellmanDPBook), and in 1959 Arthur Samuel's checkers program already scored board positions by a weighted sum of features instead of looking them up (Samuel, 1959). Replacing a table by a parameterized function is called *function approximation*. With neural networks as the functions, it carried reinforcement learning to backgammon (Tesauro, 1995), to Atari games (Mnih, 2015) and to Go (Silver et al., 2016).

For policy gradients the step is short, because nothing in the derivations of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) and [Section 14.8](#sec_baselines) used the table. REINFORCE needs only the score $\nabla\_\theta \log \pi\_\theta(a \mid s)$, and a network supplies it as readily as a table row. What changes is that one update now moves the estimate at every state. This sharing makes learning on continuous states possible, and it is also a new way for learning to go wrong. We make the step on two small control tasks, a cart with a pole and a pendulum driven by a continuous torque, measure how far one update spreads, and end with what the resulting agent still cannot do.

<a id="deep-rl-from-tables-to-networks" name="deep-rl-from-tables-to-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="deep-rl-function-approximation-in-reinforcement-learning-1" name="deep-rl-function-approximation-in-reinforcement-learning-1"></a>

```python
import gymnasium as gym
```

### Networks in Place of Tables <a id="networks-in-place-of-tables" name="networks-in-place-of-tables"></a>

The tables of the earlier sections become networks in two places: the policy, and the value estimate that served as a baseline. Before writing either network we look at a table in a form that a network extends.

#### Tables as Linear Networks on One-Hot States <a id="tables-as-linear-networks-on-one-hot-states" name="tables-as-linear-networks-on-one-hot-states"></a>

`Policy.tabular` of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) stores its preferences in a $16 \times 4$ embedding table $\theta$, and the preferences at state $s$ are row $s$ of that table. Row $s$ equals $\theta^\top \mathbf{e}\_s$, where $\mathbf{e}\_s$ is the one-hot vector of state $s$. A table is therefore a linear network whose input features are fixed one-hot vectors. The classic remedy for continuous states has the same form: it cuts the state space into boxes and lets $\mathbf{e}\_s$ be the one-hot vector of the box that contains $s$. An early learning controller for the cart and pole below used 162 such boxes, a partition designed by hand (Barto et al., 1983). A network with one hidden layer keeps this form and replaces the fixed features by learned ones: the preferences become $\mathbf{W}\_2 \tanh(\mathbf{W}\_1 \mathbf{s} + \mathbf{b}\_1) + \mathbf{b}\_2$, where $\mathbf{s}$ is now the vector of real-valued observations itself.

The two forms differ in what one update does. Take a value estimate $\hat{V}\_w$ with parameters $w$ and one gradient step of size $\eta\_V$ on $\frac{1}{2}\big(y - \hat{V}\_w(s\_0)\big)^2$, which moves the estimate at a single state $s\_0$ toward a target $y$. To first order in $\eta\_V$, the estimate at any state $s$ changes by

$$\Delta \hat{V}(s) = \eta\_V \big(y - \hat{V}(s\_0)\big)\\, k(s, s\_0), \qquad k(s, s\_0) = \nabla\_w \hat{V}(s)^\top \nabla\_w \hat{V}(s\_0).$$

<p align="right">(14.9.1)</p>

<a id="eq_deeprl_kernel" name="eq_deeprl_kernel"></a>

Thus the change at $s$ is the change requested at $s\_0$, scaled by how much the gradients at the two states overlap. For a table, $\nabla\_w \hat{V}(s) = \mathbf{e}\_s$, so $k(s, s\_0)$ is $1$ when $s = s\_0$ and $0$ otherwise: a gradient step at one state leaves every other entry where it was. (Adam, the default optimizer of `Policy`, can still move an entry whose gradient is zero in the current batch, through its stored momentum, so the statement holds for gradients rather than for every optimizer step.) For a network, $k$ is a smooth function of the two states, which is the *tangent kernel* of the network (Jacot et al., 2018). A step at $s\_0$ then moves the estimates at similar states along with it. Exercise [Tangent kernel](#ex_deep-rl-tangent-kernel) derives [Eq. 14.9.1](#eq_deeprl_kernel), and [A Probe of State Coupling](#subsec_deeprl_coupling) measures the shape of $k$ for the network we train.

#### The Policy and Value Networks <a id="the-policy-and-value-networks" name="the-policy-and-value-networks"></a>

The `Policy` container of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) holds a policy network and its optimizer. In [Section 14.8](#sec_baselines) the learned baseline was a separate NumPy table: after each batch it moved $\hat{V}(s\_t)$ a step $\eta\_V$ toward the reward-to-go $\hat{G}\_t$ observed at every visited state. Here the baseline becomes a network too, and it moves into the container. `ActorCritic` subclasses `Policy` and adds a value module `value` with its own Adam optimizer `opt_v`. `V` returns the values as a framework array, the form a loss differentiates, and `value_np` takes and returns NumPy arrays, like the boundary methods of `Policy`. The name refers to the two parts: the policy is often called the *actor* and the value estimate the *critic*. Its `tabular` constructor builds both as zero-initialized tables, so that a table can stand in for either network, as in the measurement at the end of this section:

<a id="deep-rl-replacing-the-table-with-a-network-1" name="deep-rl-replacing-the-table-with-a-network-1"></a>

```python
class ActorCritic(d2l.Policy):  #@save
    """A policy and a value function, each with its own optimizer."""
    def __init__(self, policy, value, lr=1e-2):
        super().__init__(policy, lr)
        self.value = value
        self.opt_v = torch.optim.Adam(value.parameters(), lr=lr)

    def V(self, obs):
        """V(s) for a batch of states, as a tensor."""
        return self.value(obs).squeeze(-1)

    def value_np(self, obs):
        """V(s) for a numpy batch of states, as numpy."""
        with torch.inference_mode():
            return self.V(torch.as_tensor(obs)).numpy()

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """Preference and value tables: two zero-initialized embeddings."""
        with d2l.seeded(seed):
            policy, value = (nn.Embedding(num_states, num_actions),
                             nn.Embedding(num_states, 1))
        nn.init.zeros_(policy.weight), nn.init.zeros_(value.weight)
        return cls(policy, value, lr)
```

The constructor `mlp` supplies networks instead of tables, each built by `tanh_mlp`: a policy network with `obs_dim` inputs and one preference per action, and a value network of the same shape with one output. Each has one hidden layer of 64 units, a common width for tasks this small, with tanh, the activation that a large study of on-policy methods found to work best for policy networks (Andrychowicz et al., 2021). The softmax of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), $\pi\_\theta(a \mid s) \propto \exp(\textrm{preference}\_a)$, acts on the network outputs as it did on a table row. The score now includes the hidden layer, and automatic differentiation applies the extra chain rule:

<a id="deep-rl-the-swap-as-a-three-line-diff-1" name="deep-rl-the-swap-as-a-three-line-diff-1"></a>

```python
def tanh_mlp(in_dim, hidden, out_dim):  #@save
    """A network with one tanh hidden layer."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, out_dim))

@d2l.add_to_class(ActorCritic)  #@save
@classmethod
def mlp(cls, obs_dim, num_actions, hidden=64, lr=1e-2, seed=None):
    """The same container with the tables replaced by one-hidden-layer nets."""
    with d2l.seeded(seed):
        policy, value = (tanh_mlp(obs_dim, hidden, num_actions),
                         tanh_mlp(obs_dim, hidden, 1))
    return cls(policy, value, lr)
```

#### Value Regression <a id="value-regression" name="value-regression"></a>

For a table, the update of the learned baseline moved one entry toward one observed target. For a network, the counterpart is regression: optimizer steps on the mean squared error between $\hat{V}(s\_t)$ and the targets of the whole batch. `fit_value` takes `num_steps` such steps toward a fixed target vector, on the value network `ac.value` of the `ActorCritic` above.

How many steps does the baseline need per batch? The targets are discounted returns of order $100$ in size on both tasks below, while an Adam step moves each parameter by roughly its learning rate, $0.01$. With one step per batch, the baseline lags behind its targets. On the pendulum task below, the fraction of the targets' variance that the baseline accounts for, $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$, then climbs only to between $0.4$ and $0.8$ by the end of a run on most seeds, and stays lower on some. The rest of the weight $\hat{G}\_t - \hat{V}(s\_t)$ is noise that a good baseline would remove. Forty steps per batch raise this fraction to about $0.99$, and forty is what the training loop below uses.

<a id="deep-rl-the-swap-as-a-three-line-diff-2" name="deep-rl-the-swap-as-a-three-line-diff-2"></a>

```python
def fit_value(ac, obs, target, num_steps=1):  #@save
    """Regress the value head on a fixed target: eq_value_baseline for nets."""
    obs, target = torch.as_tensor(obs), torch.as_tensor(target)
    for _ in range(num_steps):
        loss = ((ac.V(obs) - target) ** 2).mean()
        ac.opt_v.zero_grad()
        loss.backward()
        ac.opt_v.step()
    return loss.item()
```

#### Time Limits <a id="time-limits" name="time-limits"></a>

Both tasks of this section stop episodes by a clock: CartPole after 500 steps, Pendulum after 200. [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) drew the consequence: the sum of rewards of an episode cut by a time limit is not its return, because the process would have gone on. Reward-to-go treats the cut as the end. Consider a CartPole episode that balances the pole until the limit. Near the cut its reward-to-go shrinks toward $1$, while the value network sees a balanced pole like any other and predicts about what it predicts at upright states early in an episode. The weights $\hat{G}\_t - \hat{V}(s\_t)$ of the last steps are then strongly negative, and the update pushes down the very actions that kept the pole up. Take $\gamma = 0.99$, $T = 500$ and a value network that predicts $1/(1-\gamma) = 100$, the value of balancing forever. At $t = 490$ the reward-to-go is $\hat{G}\_t = (1 - 0.99^{10})/0.01 \approx 9.6$, a weight near $-90$. Exercise [Discounting at the time limit](#ex_deep-rl-time-limit) computes these weights along the whole episode.

The correction adds back the value of the future that the cut hid (Pardo et al., 2018). This treats the limit as a convenience of training, not as part of the task; if the limit were part of the task, the remaining time would belong in the state ([Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp)). Let an episode have steps $t = 0, \ldots, T-1$, let $s\_T$ be the state its last action reached, and let $\mathrm{term} \in \\{0, 1\\}$ record whether that state is terminal. The target of step $t$ becomes

$$y\_t = \hat{G}\_t + (1 - \mathrm{term})\\, \gamma^{T-t}\\, \hat{V}(s\_T).$$

For an episode that terminated nothing is added. For a truncated one, every step receives the discounted value of the state where recording stopped, as if the episode had continued from there. At $t = 490$ above the correction adds $0.99^{10} \cdot 100 \approx 90.4$, so $y\_t \approx 100$ and the weight returns to about $0$. The `Batch` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) already records what this needs: `next_obs` holds $s\_{t+1}$ for every step, and `term` records termination and never truncation, the rule of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp). `truncation_bootstrap` builds a vector that is zero except at the last step of each episode, where it holds $\gamma (1 - \mathrm{term}) \hat{V}(s\_T)$, and runs the backward scan $x\_t + \gamma x\_{t+1} + \gamma^2 x\_{t+2} + \cdots$ of [Section 14.8](#sec_baselines) over it, which carries that value back to every earlier step with the factor $\gamma^{T-t}$:

<a id="deep-rl-replacing-the-table-with-a-network-2" name="deep-rl-replacing-the-table-with-a-network-2"></a>

```python
@d2l.add_to_class(d2l.Batch)  #@save
def truncation_bootstrap(self, gamma, V):
    """gamma^(T-t) (1 - term_T) V(s_T) for every step t of each episode:
    the discounted value of the future that a time-limit cut did not see.
    V maps a batch of numpy states to numpy values."""
    tail = np.zeros_like(self.rew)
    last = self.ep_ends - 1
    tail[last] = gamma * (1 - self.term[last]) * V(self.next_obs[last])
    return self.backward_scan(tail, gamma)
```

### REINFORCE on CartPole <a id="reinforce-on-cartpole" name="reinforce-on-cartpole"></a>

With the policy network, the value network and the targets in place, we assemble the training loop and run it on the cart with the pole.

#### The Training Loop <a id="the-training-loop" name="the-training-loop"></a>

`train_reinforce` is REINFORCE with a learned baseline for any policy object: `make_agent(seed)` builds the agent and `env_name` names the environment. Each update collects eight episodes with `rollout`, computes the targets $y\_t$, takes one policy step with weights computed from $y\_t - \hat{V}(s\_t)$, and then fits $\hat{V}$ to the targets with forty regression steps. Apart from the networks, four things differ from the learned-baseline runs of [Section 14.8](#sec_baselines). The optimizer is Adam, the one each `Policy` owns, instead of plain SGD. The weights pass through `d2l.standardize`, which subtracts their batch mean and divides by their batch standard deviation. The baseline is fitted by regression instead of entry by entry. Truncated episodes are bootstrapped.

Under Adam, dividing every weight by one positive number barely changes the step, because Adam divides each coordinate by a running estimate of its own scale (exercise [Normalization under Adam](#ex_deep-rl-normalization-adam) makes this precise). Normalization still does two things. Its centering acts as a second baseline, computed from the batch itself. Its division keeps the scale of the weights steady while the returns grow over a run, a drift that Adam's slowly decaying average follows only with a lag.

The update that results is not the gradient of the objective $J(\theta)$. With $N$ steps in the batch and normalized weights $\tilde{w}\_t$, the policy step follows

$$\hat{g} = \frac{1}{N} \sum\_{t} \tilde{w}\_t\\, \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t), \qquad \tilde{w} = \mathrm{standardize}\big(y - \hat{V}(s)\big).$$

Four things separate $\hat{g}$ from $\nabla\_\theta J$. The factor $\gamma^t$ is dropped, so the score at a late step counts as much as at an early one; this is the reward-to-go estimator of [Section 14.8](#sec_baselines), which in general is not the gradient of any objective (Nota & Thomas, 2020). The targets $y\_t$ of a truncated episode contain $\hat{V}(s\_T)$, so the critic's error at the cut enters the weights as bias. The centering uses the batch's own mean, which depends weakly on the sampled actions. Dividing by $N$ and by the batch's standard deviation rescales each batch by its own data, after which Adam takes a step of roughly fixed size. No stochastic-approximation theorem applies to this combination directly, so the evidence that the loop works comes from runs, not from a convergence proof.

<a id="deep-rl-the-swap-as-a-three-line-diff-3" name="deep-rl-the-swap-as-a-three-line-diff-3"></a>

```python
def train_reinforce(seed, make_agent, env_name, gamma=0.99, num_updates=60,
                    batch_episodes=8, value_steps=40):
    """REINFORCE with a learned baseline for the agent `make_agent` builds."""
    rng, env = np.random.default_rng(seed), gym.make(env_name)
    ac = make_agent(seed)
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = d2l.rollout(env, ac.act, batch_episodes, rng)
        G = (batch.reward_to_go(gamma)
             + batch.truncation_bootstrap(gamma, ac.value_np))   # time limits
        w = d2l.standardize(G - ac.value_np(batch.obs))
        L = d2l.policy_step(ac, batch.obs, batch.act, w)
        fit_value(ac, batch.obs, G, num_steps=value_steps)  # fit V-hat well
        yield float(batch.episode_returns().mean()), L
```

#### CartPole <a id="cartpole" name="cartpole"></a>

CartPole is the classic pole-balancing problem (Barto et al., 1983). Its state is the four numbers of the opening, and its two actions push the cart left or right. Every step with the pole up earns reward $1$. The episode terminates when the pole tips too far or the cart leaves the track, and it is truncated after 500 steps, so the best possible return is 500. Compared with the runs on the lake, three settings change: the constructor is `ActorCritic.mlp(4, 2)` instead of `Policy.tabular(16, 4)`, the environment is `'CartPole-v1'`, and the discount is $0.99$, which raises the effective horizon $1/(1-\gamma)$ of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) from 20 to 100 steps. `d2l.run_seeds` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) runs the training generator once per seed and stacks what it yields. We train three seeds for 60 updates:

<a id="deep-rl-the-swap-as-a-three-line-diff-4" name="deep-rl-the-swap-as-a-three-line-diff-4"></a>

```python
def cartpole_agent(seed):
    return ActorCritic.mlp(4, 2, seed=seed)

runs = d2l.run_seeds(train_reinforce, 3, make_agent=cartpole_agent,
                     env_name='CartPole-v1')
d2l.plot_curves({'REINFORCE + learned baseline': runs[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

The untrained policy balances the pole for about 20 steps. Every seed's batch mean reaches the 500-step ceiling by about update 50 and mostly stays there, although single batches still dip below it. On this task the time-limit correction barely changed the average return in our runs, because only the successful episodes are truncated, but without it the policy left the ceiling more often late in the run.

#### The Surrogate Loss <a id="the-surrogate-loss" name="the-surrogate-loss"></a>

`train_reinforce` yields a second number at every update, the value `L` of the surrogate loss that `policy_step` minimizes ([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)). Deep learning frameworks express updates through scalar losses, so instead of assembling $\hat{g}$ explicitly, `policy_step` minimizes

$$L(\theta) = -\frac{1}{N} \sum\_{t} \tilde{w}\_t\\, \log \pi\_\theta(a\_t \mid s\_t),$$

<p align="right">(14.9.2)</p>

<a id="eq_pg_surrogate_loss" name="eq_pg_surrogate_loss"></a>

with the weights $\tilde{w}\_t$ held fixed. They arrive as a NumPy array and carry no gradient graph. The gradient of $L$ is $-\hat{g}$, so a descent step on $L$ is a step along $\hat{g}$. The value of $L$, however, does not estimate how well the policy performs. $L$ is built to have the right derivative at the current parameters, and nothing more, so a decrease in $L$ need not mean an increase in return. The CartPole runs recorded both:

<a id="deep-rl-the-estimator-written-as-a-loss" name="deep-rl-the-estimator-written-as-a-loss"></a>

```python
d2l.plot_curves({'CartPole': runs[:, :, 1]}, xlabel='update',
                ylabel='policy loss L')
```

While the return rises from 20 to 500, $L$ stays small, below $0.1$ in size, and negative on almost every update after the first. Because the normalized weights have mean zero and unit spread, $L$ is minus the standard deviation of the log-probabilities in the batch times their correlation with the weights (exercise [Surrogate loss value](#ex_deep-rl-surrogate-value)). It is negative when the actions with positive weight already have above-average probability, and its size says nothing about the return. To follow training, watch the return, and quantities that describe the update itself, such as how far the policy moved.

### Continuous Actions <a id="continuous-actions" name="continuous-actions"></a>

A softmax needs a finite list of actions. Many control problems have a real-valued action instead, a torque or a steering angle. The score-function derivation of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) never used the finiteness of the action set; it needs only that $\log \pi\_\theta(a \mid s)$ can be differentiated in $\theta$. So a policy whose density over real actions has that property can be trained by the same loop.

#### The Gaussian Policy <a id="the-gaussian-policy" name="the-gaussian-policy"></a>

We return to the pendulum of [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) (`Pendulum-v1`). A pendulum hangs from a motorized pivot, and the action is a torque $u \in [-2, 2]$. We write $\vartheta$ for the angle of the pendulum from upright, keeping $\theta$ for the policy parameters. The planners of [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) knew the equations of motion and differentiated them. The policy-gradient agent knows nothing of them: it sees only the observation $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ and, at each step, the reward $-(\vartheta^2 + 0.1\\,\dot{\vartheta}^2 + 0.001\\,u^2)$ with $\vartheta$ wrapped to $[-\pi, \pi]$, so the cost is lowest when the pendulum stands still at the top. Every episode starts at a random angle and is truncated after 200 steps. An uncontrolled pendulum collects a return near $-1200$, and a controller that swings it up and balances it collects about $-200$ or better.

We use a Gaussian policy $\pi\_\theta(a \mid s) = \mathcal{N}\big(a; \mu\_\theta(s), \sigma^2\big)$, whose network produces the mean action. `GaussianHead` is that network. A *trunk* computes hidden features, one tanh layer by default; the `trunk` argument replaces it by any module with `hidden` outputs. A linear layer maps the features to the mean $\mu\_\theta(s)$; with `zero_mean=True` its weights and bias start at zero, which the Pendulum runs below use. The log standard deviation $\log \sigma$ is one learned vector by default, so $\sigma$ is the same at every state. With `state_std=True` it becomes a second linear layer on the features, clamped to $[-5, 2]$, so that $\sigma$ depends on the state; exercise [Gaussian score](#ex_deep-rl-gaussian-score) uses this option. Because $\log \sigma$ belongs to the policy module, the policy step updates it along with the mean:

<a id="deep-rl-the-gaussian-policy-1" name="deep-rl-the-gaussian-policy-1"></a>

```python
class GaussianHead(nn.Module):  #@save
    """A Gaussian over actions: a trunk of hidden features, a linear mean,
    and a log standard deviation that is one learned vector or, with
    `state_std=True`, a second linear head clamped to [-5, 2]. The default
    trunk is one tanh layer; any module with `hidden` outputs will do.
    `zero_mean=True` sets the mean layer to zero, so that mu = 0 at first."""
    def __init__(self, obs_dim, act_dim, hidden, state_std=False, trunk=None,
                 zero_mean=False):
        super().__init__()
        self.trunk = trunk if trunk is not None else nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh())
        self.mean = nn.Linear(hidden, act_dim)
        if zero_mean:
            nn.init.zeros_(self.mean.weight), nn.init.zeros_(self.mean.bias)
        self.state_std = state_std
        self.log_std = (nn.Linear(hidden, act_dim) if state_std
                        else nn.Parameter(torch.zeros(act_dim)))

    def forward(self, obs):
        h = self.trunk(obs)
        if self.state_std:
            return self.mean(h), self.log_std(h).clamp(-5, 2).exp()
        return self.mean(h), self.log_std.exp()
```

`GaussianPolicy` subclasses `ActorCritic`, builds a `GaussianHead` and a value network with `tanh_mlp`, like that of `mlp`, and overrides the three methods that depend on the distribution, `log_prob`, `act` and `act_greedy`. `rollout`, `policy_step`, `fit_value` and `train_reinforce` use only this interface and need no change:

<a id="deep-rl-the-gaussian-policy-3" name="deep-rl-the-gaussian-policy-3"></a>

```python
class GaussianPolicy(ActorCritic):  #@save
    """The same interface over a Normal instead of a softmax; nothing that
    consumes the interface changes. `head_args` go to GaussianHead."""
    def __init__(self, obs_dim, act_dim, hidden=64, lr=1e-2, seed=None,
                 **head_args):
        with d2l.seeded(seed):
            policy = GaussianHead(obs_dim, act_dim, hidden, **head_args)
            value = tanh_mlp(obs_dim, hidden, 1)
        super().__init__(policy, value, lr)

    def log_prob(self, obs, act):
        """log pi(a|s): the Normal density, summed over action dimensions."""
        mean, std = self.policy(obs)
        return torch.distributions.Normal(mean, std).log_prob(act).sum(-1)

    def act(self, obs, rng):
        """Sample mu(s) + sigma(s) z, z ~ N(0, I) from the numpy rng."""
        with torch.inference_mode():
            mean, std = self.policy(torch.as_tensor(obs))
        return mean.numpy() + std.numpy() * rng.standard_normal(
            mean.shape, dtype=np.float32)

    def act_greedy(self, obs, rng=None):
        """The mean action mu(s)."""
        with torch.inference_mode():
            return self.policy(torch.as_tensor(obs))[0].numpy()
```

The environment clips each sampled torque to $[-2, 2]$, so `act` can return the unbounded Gaussian draw; `log_prob` scores the unclipped sample, and exercise [Gaussian score](#ex_deep-rl-gaussian-score) shows why the estimate stays unbiased. The update uses `log_prob` only through its gradient, the score. With $z = (a - \mu)/\sigma$, the score of a Gaussian is

$$\frac{\partial \log \pi}{\partial \mu} = \frac{z}{\sigma}, \qquad \frac{\partial \log \pi}{\partial \log \sigma} = z^2 - 1.$$

With a positive weight, a sample above the mean pulls $\mu$ up, a sample far from the mean in either direction pulls $\sigma$ up, and a sample close to the mean pulls $\sigma$ down. We check `log_prob` against the formula for the Gaussian density, and its gradients against these two formulas, at $\sigma = 0.5$ and five random states and actions. The mean layer's bias enters $\mu$ with derivative $1$, so its gradient is the score in $\mu$ summed over the five samples:

<a id="deep-rl-the-gaussian-policy-2" name="deep-rl-the-gaussian-policy-2"></a>

```python
sigma = 0.5
gp = GaussianPolicy(3, 1, seed=1)
gp.policy.log_std.data.fill_(np.log(sigma))
rng = np.random.default_rng(1)
obs = rng.standard_normal((5, 3)).astype(np.float32)
act = rng.standard_normal((5, 1)).astype(np.float32)
z = (act - np.stack([gp.act_greedy(o) for o in obs])) / sigma
hand = -0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
print('density:', np.allclose(gp.log_prob_np(obs, act), hand.sum(-1), atol=1e-5))
gp.log_prob(torch.as_tensor(obs), torch.as_tensor(act)).sum().backward()
g_mu, g_ls = gp.policy.mean.bias.grad.numpy(), gp.policy.log_std.grad.numpy()
print('score in mu:', np.allclose(g_mu, (z / sigma).sum(0), atol=1e-4),
      '| score in log sigma:', np.allclose(g_ls, (z ** 2 - 1).sum(0), atol=1e-4))
```

All three checks print `True`: `log_prob` is the Gaussian density, and its gradients are the score that the update uses.

#### Pendulum <a id="pendulum" name="pendulum"></a>

The curves report the undiscounted 200-step return, while the update discounts at $\gamma = 0.95$, an effective horizon of 20 steps. The discount is our choice here, not part of the task. A torque matters for the next few dozen steps far more than for the cost a hundred steps later, and the shorter horizon gives targets with lower variance but some bias with respect to the reported objective; $\gamma = 0.9$ trained about as well in our runs.

`pendulum_agent` sets the weights and the bias of the mean layer to zero (`zero_mean=True`), so that every seed starts at $\mu = 0$ with $\sigma = 1$, whatever the random draw of the other layers. A mean outside $[-2, 2]$ would stall learning. The environment would clip nearly every sample to the same bound, the reward would no longer depend on which sample was drawn, and the score would be multiplied by weights that carry no information about the action. The initialization of our layers keeps the initial mean well inside the bounds, but initializations with larger weights put it outside on some seeds, and those seeds stall. A last policy layer with very small or zero weights is a standard recommendation for on-policy methods (Andrychowicz et al., 2021). The policy must first learn to swing the pendulum up before it can balance it, so we train for 300 updates of eight episodes:

<a id="deep-rl-the-score-does-not-care-that-the-action-is-real" name="deep-rl-the-score-does-not-care-that-the-action-is-real"></a>

```python
def pendulum_agent(seed):   # every seed starts at mu = 0
    return GaussianPolicy(3, 1, seed=seed, zero_mean=True)

runs_p = d2l.run_seeds(train_reinforce, 3, make_agent=pendulum_agent,
                       env_name='Pendulum-v1', gamma=0.95, num_updates=300)
d2l.plot_curves({'REINFORCE + learned baseline': runs_p[:, :, 0]},
                xlabel='update', ylabel='mean return of the batch',
                reference=-200, smooth=10)
```

Returns start near $-1200$. Every run learns to swing the pendulum up and balance it. Its ten-update average crosses $-200$ after roughly 150 to 300 updates, that is, after a few hundred thousand environment steps, and its best stays between about $-150$ and $-200$. Later updates mostly stay near that level, although a run can fall back by several hundred for a few updates. Over the run $\sigma$ falls to about half its initial value, the direction that exercise [Gaussian score](#ex_deep-rl-gaussian-score) predicts near a good action. Here the time-limit correction matters: every Pendulum episode is truncated, and without the correction only about half of the seeds in our runs reached $-200$ within the same budget.

A few hundred thousand steps is a great deal of experience for a task this small. Each batch of 1,600 steps drives one update and is then discarded, and the weights come from whole returns rather than from a learned estimate of each action's value. Soft actor-critic ([Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac)) reaches $-200$ on the same task within about 5,000 to 11,000 steps. How a method can learn that much more from each sample is the question that [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) takes up.

#### Score-Function and Pathwise Gradients <a id="score-function-and-pathwise-gradients" name="score-function-and-pathwise-gradients"></a>

A continuous action also allows a second way to differentiate an expected reward. Consider a single state, a Gaussian policy $a \sim \mathcal{N}(\mu, \sigma^2)$, and a known differentiable reward $Q(a)$. The gradient of $\mathbb{E}[Q(a)]$ with respect to $\mu$ has two equivalent forms:

$$
\begin{aligned}
\nabla\_\mu\\, \mathbb{E}\big[ Q(a) \big] &= \mathbb{E}\Big[ Q(a)\\, \frac{a - \mu}{\sigma^2} \Big] = \mathbb{E}\big[ Q'(\mu + \sigma z) \big], \\
z &\sim \mathcal{N}(0, 1).
\end{aligned}
$$

<p align="right">(14.9.3)</p>

<a id="eq_score_vs_pathwise" name="eq_score_vs_pathwise"></a>

The first equality is the score-function identity used throughout this chapter. The second substitutes $a = \mu + \sigma z$, which moves $\mu$ from the distribution into $Q$, and differentiates through the sample. This is the *pathwise* or reparameterization gradient (Kingma & Welling, 2014), and Figure: Two estimators of the same gradient shows where each estimator's gradient flows. With a known $Q$ both are unbiased. We compare their noise on $Q(a) = -(a - 1)^2$ at $\mu = 0$ and $\sigma = 0.5$, where the exact gradient is $2$:

<a id="deep-rl-score-function-versus-pathwise-gradients" name="deep-rl-score-function-versus-pathwise-gradients"></a>

```python
def Q(a):                     # a stand-in critic, differentiable in the action
    return -(a - 1.0) ** 2

sigma, N = 0.5, 100000
a = sigma * np.random.default_rng(2).standard_normal(N, dtype=np.float32)
g_score = Q(a) * a / sigma ** 2               # score-function samples, mu = 0
at = torch.as_tensor(a).requires_grad_(True)  # pathwise: grad through a
Q(at).sum().backward()
g_path = at.grad.numpy()                      # per-sample dQ/da (da/dmu = 1)
print(f'score:    mean {g_score.mean():.2f}, variance {g_score.var():.1f}')
print(f'pathwise: mean {g_path.mean():.2f}, variance {g_path.var():.2f}')
print(f'score variance if Q gains a constant +10: '
      f'{((Q(a) + 10) * a / sigma ** 2).var():.0f}; pathwise is unchanged')
```

Both sample means are close to $2$. The exact single-sample variances are $21.75$ for the score function and $1.0$ for the pathwise estimator, a ratio of about twenty, and adding the constant $10$ to $Q$ raises the score-function variance to $281.75$, because $Q$ multiplies the score. The pathwise estimator depends only on $Q'$, so a constant does not change it. Exercise [Score versus pathwise variance](#ex_deep-rl-score-pathwise-variance) derives these variances; the ratio depends on $Q$, on $\sigma$ and on the offset. The price of the lower variance is access to $Q$ as a differentiable function of the action. In practice $Q$ is a learned critic $Q\_w$, and then the error of its action gradient $\partial Q\_w / \partial a$ becomes bias in the policy gradient.

![Two estimators of the same gradient. (a) The score-function estimator uses the environment only through the returned reward, so the environment need not be differentiable. (b) The pathwise estimator writes the sample as $a = \mu\_\theta(s) + \sigma\_\theta z$, here with a single learned $\sigma\_\theta$, and differentiates through $\partial Q\_w / \partial a$ and $\partial a / \partial \theta$. The critic $Q\_w$ must be differentiable in the action. It can be trained by regression on replayed data, and its error in $\partial Q\_w / \partial a$ becomes bias in the gradient.](img/mdl-rl-score-vs-pathwise.svg)

<a id="fig_rl_score_vs_pathwise" name="fig_rl_score_vs_pathwise"></a>

The pathwise form is also how continuous control avoids a maximization over actions. A value-based method acts by computing $\max\_a Q(s, a)$, a lookup among four actions on the lake but an optimization problem for $a \in \mathbb{R}^d$ at every step. The deterministic policy gradient instead trains an actor network to output a high-value action, following $\partial Q\_w / \partial a$ through a learned critic (Silver et al., 2014).

### Generalization across States <a id="generalization-across-states" name="generalization-across-states"></a>

The opening asked for a function that gives similar values to similar states. [Eq. 14.9.1](#eq_deeprl_kernel) says that one gradient step spreads across states according to the kernel $k$. We now measure that spread for a freshly built value network of the shape that trained CartPole.

#### A Probe of State Coupling <a id="subsec_deeprl_coupling" name="subsec_deeprl_coupling"></a>

The probe raises $\hat{V}$ at one of 256 random states in $[-1, 1]^4$ by one gradient step toward a target one unit above its current estimate, and records the change at all 256 states. It then does the same for a table of sixteen entries. Each probe replaces the Adam optimizer `opt_v` by plain SGD (`d2l.plain_sgd`, [Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)), so that the one step follows [Eq. 14.9.1](#eq_deeprl_kernel); Adam would rescale every parameter by its own running scale. `fit_value` minimizes the mean squared error, whose gradient is twice that of the half squared error, so the table's step of $0.25$ moves its entry by $0.5$. The cell sorts the other 255 probes by their distance from the nudged state:

<a id="deep-rl-generalization-couples-states-measured" name="deep-rl-generalization-couples-states-measured"></a>

```python
net_probe = ActorCritic.mlp(4, 2, seed=0)
tab_probe = ActorCritic.tabular(16, 4, seed=0)
for ac, lr in ((net_probe, 0.02), (tab_probe, 0.25)):  # one plain step
    ac.opt_v = d2l.plain_sgd(ac.value, lr)
S = np.random.default_rng(0).uniform(-1, 1, (256, 4)).astype(np.float32)
before = net_probe.value_np(S)
fit_value(net_probe, S[:1], before[:1] + 1.0)      # raise ONE state
dV = net_probe.value_np(S) - before
order = 1 + np.argsort(np.linalg.norm(S[1:] - S[0], axis=1))  # nearest first
before_t = tab_probe.value_np(np.arange(16))
fit_value(tab_probe, np.arange(1), before_t[:1] + 1.0)
dV_t = tab_probe.value_np(np.arange(16)) - before_t
print(f'network: nudged state {dV[0]:+.2f}; 10 nearest probes '
      f'{dV[order[:10]].mean():+.2f}, 10 farthest {dV[order[-10:]].mean():+.2f}; '
      f'{(dV[1:] < 0).sum()} of 255 moved down')
print(f'table:   nudged entry {dV_t[0]:+.2f}; '
      f'largest move among the other fifteen: {np.abs(dV_t[1:]).max():.6f}')
```

The nudged state rises, and the ten probes nearest to it rise almost as much, by more than 80 percent of its change. The change falls off with distance, and at the farthest probes it is near zero or slightly negative: some probes move the other way. The table moves the nudged entry by $+0.50$ and no other entry at all. How far down the farthest probes move, and how many probes move down, depends on the random initialization of the network; the shape does not. Figure: What one value update touches draws the same contrast on a one-dimensional state.

![What one value update touches. A value estimate over a one-dimensional state is fitted as a sixteen-entry table and as a network with 64 tanh units, and each takes one gradient step toward a target one unit above its estimate at the marked state $x\_0$, with the step size $\eta\_V$ of each chosen so that $x\_0$ moves by $+0.50$. (a) The table moves one entry and nothing else. (b) The network moves its whole curve, because every state's estimate shares parameters with $x\_0$'s. (c) The two changes side by side. To first order the network's change is $\eta\_V\\,\big(y - \hat{V}(x\_0)\big)\\,k(x, x\_0)$ for the target $y$, where $k$ is the inner product of the parameter gradients at $x$ and $x\_0$: a bump around $x\_0$ that turns negative beyond $x \approx 0.7$ and reaches $-0.20$ at the far end.](img/mdl-rl-table-vs-network.svg)

<a id="fig_rl_table_vs_network" name="fig_rl_table_vs_network"></a>

The positive bump is generalization: experience at one state informs the estimates at states like it, which is why a network learns CartPole without a hand-made partition of its state space. The negative far field is interference: fitting one region of the state space changes the estimates in regions the batch does not contain. A CartPole policy that balances well collects batches of nearly upright states, and fitting them moves the estimates at large pole angles that the batch never visits (exercise [Tangent kernel](#ex_deep-rl-tangent-kernel) follows this through). Such changes can make a training curve dip even when every update fits its own batch well.

#### Limits of the Monte Carlo Agent <a id="limits-of-the-monte-carlo-agent" name="limits-of-the-monte-carlo-agent"></a>

The value network of this section is fitted to observed returns, except at a time-limit cut, where the target contains its own estimate $\hat{V}(s\_T)$. Away from the cut, fitting it is ordinary regression. Methods that *bootstrap* at every step, putting the estimate at the next state into every target, lose this property. Their target moves with every update, the update is no longer the gradient of a fixed objective, and with nonlinear approximators or data from another policy the iteration can diverge (Tsitsiklis & VanRoy, 1997).

We can now train a policy network on continuous states and continuous actions with the REINFORCE estimator, a fitted baseline and the time-limit correction. The agent still has three limits. It waits for every episode to end, because its targets are whole returns; [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) bootstraps to learn sooner. It uses each batch for one step and discards it; [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) reuses a batch for a few controlled steps, and [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn) replays old transitions. It does not limit how far one update moves the policy, although a large move can spoil both the current return and the data collected next. [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) takes up all three, and with them the gap between a few hundred thousand steps here and ten thousand for soft actor-critic.

### A Map of the Methods <a id="a-map-of-the-methods" name="a-map-of-the-methods"></a>

This chapter and the next present many methods. Two questions locate each of them: what does it learn, and which data may drive its update? Figure: The methods of this chapter and of Chapter 15, arranged by what they… arranges the methods along these two questions.

![The methods of this chapter and of Chapter 15, arranged by what they learn and which data may drive their updates. Solid boxes hold this chapter's methods; dashed boxes and gray names belong to Chapter 15. Behavior cloning learns from a fixed set of demonstrations, while DAgger learns from the learner's own states relabeled by an expert, which places it in the on-policy column. Value iteration sits in the off-policy column because its update uses the known kernel rather than data from any one policy. The arrow from the on-policy policy box marks the reuse of recent batches, which needs a correction because the policy has changed since they were collected. The learned model in the off-policy column is fitted to the agent's own stored experience, and the agent plans in it (Section 15.6).](img/mdl-rl-roadmap.svg)

<a id="fig_rl_roadmap" name="fig_rl_roadmap"></a>

[Table: The algorithm map of these two chapters. "Named in" marks methods…](#tab_rl_map) lists the algorithms of both chapters with what each estimates, which data it can use, and where it is introduced.

The algorithm map of these two chapters. "Named in" marks methods this book describes but does not implement.

<a id="tab_rl_map" name="tab_rl_map"></a>

| algorithm | what it estimates | which data may drive the update | where |
|:--|:--|:--|:--|
| value iteration, policy iteration | $V^\ast$ exactly, by sweeping the Bellman operator; $V^\pi$ by policy evaluation | none: it consumes the kernel $P$ and reward $r$ | [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) |
| behavior cloning | $\pi(a \mid s)$ by cross-entropy on demonstrations | a fixed expert dataset | [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) |
| DAgger | the same fit | the learner's own states, relabeled by an expert on call | [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) |
| LQR, iLQR, receding-horizon MPC | exact quadratic cost-to-go $V\_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}\_t\mathbf{x}$ and linear feedback $\mathbf{u}\_t^\ast = -\mathbf{K}\_t\mathbf{x}\_t$ via the Riccati recursion | none: it differentiates the known dynamics $f(\mathbf{x}, \mathbf{u})$ and quadratic cost | [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) |
| Q-learning (tabular) | $Q^\ast$ from sampled backups | any behavior's transitions (off-policy) | [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) |
| SARSA | the behavior's own $Q$, exploration included | its own transitions (on-policy) | [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) |
| certainty-equivalent planning | $Q^\ast$ of the model counted from samples | any behavior's transitions, counted | [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) |
| UCB, Thompson sampling | arm means plus their uncertainty | its own pulls (the bandit) | [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) |
| REINFORCE | $\nabla\_\theta J$ by the score function | fresh trajectories from the current policy only | [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) |
| REINFORCE with baselines, RLOO | the same gradient at lower variance | fresh trajectories from the current policy | [Section 14.8](#sec_baselines) |
| GRPO | group-normalized advantages, no value network | fresh groups per prompt, each reused for a few clipped steps | weights in [Section 14.8](#sec_baselines); machinery in [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) |
| REINFORCE with a learned baseline, on networks | $\pi\_\theta$ and $\hat{V}$ as networks | fresh trajectories from the current policy | [Section 14.9](#sec_deeprl) |
| actor-critic (A2C) | $\pi\_\theta$ plus a bootstrapped critic | fresh, near-current trajectories | [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) |
| PPO | $\pi\_\theta$ under a clipped probability ratio | one batch, reused for a few steps | [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) |
| KL-regularized policy optimization (the objective behind RLHF) | a policy tilted from a reference by reward | rollouts scored by a learned reward | [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized); RLHF at scale is left to the Language Models part, which takes it up in more depth |
| DQN, Double DQN | $Q$ as a network | a replay buffer of stale experience | [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn) |
| Rainbow | DQN plus its measured components | a replay buffer | named in [Further Reading](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_deep_rl-further-reading) |
| DDPG, TD3 | a critic, and a deterministic actor trained to maximize it | a replay buffer (off-policy) | named in [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) |
| SAC | twin soft critics, and a stochastic squashed actor maximizing reward plus entropy | a replay buffer (off-policy) | [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) |
| model-predictive control in a learned model; search distilled into the policy | a model of the dynamics and reward fitted by regression, and plans searched in it | the agent's own stored experience, refit into the model | [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) |
| Dyna, MBPO | the same model, used to imagine extra transitions for an off-policy learner | a replay buffer plus model rollouts | named in [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) |
| offline Q-learning with pessimism, CQL | $Q$ penalized where the data is thin | a fixed logged dataset, no interaction at all | [Section 15.7](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline) |
| Decision Transformer | a return-conditioned sequence model | a fixed logged dataset | named in [Section 15.7](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline) |
| MuZero, Dreamer | a learned model of the environment, to plan or imagine in | its own interaction, replayed through the model | named in [Further Reading](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_deep_rl-further-reading) |
| DPO | the regularized optimum directly from preferences | a fixed preference dataset | [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences); preference optimization at scale is left to the Language Models part, which takes it up in more depth |

### Summary <a id="summary-9" name="summary-9"></a>

A table over continuous states would need a row for every visit, so the policy and the value estimate become networks; a table is the special case of a linear network on one-hot states. The policy-gradient derivation needs only the score, so REINFORCE with a learned baseline carries over to networks with three practical additions: the baseline is fitted by enough regression steps to track its targets, the weights are normalized, and episodes cut by a time limit are bootstrapped with the value of their last state. The update this loop runs is the per-step surrogate rather than an unbiased gradient of $J$, and its loss value says nothing about performance. A Gaussian policy extends the loop to a continuous torque, and with it every Pendulum run swings up and balances, after a few hundred thousand steps. One update moves the estimate at every state, raising similar states and lowering distant ones. The agent waits for whole episodes, uses each batch once and does not limit its steps, which is where [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) begins.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_deep-rl-time-limit" name="ex_deep-rl-time-limit"></a>**Discounting at the time limit.** `train_reinforce` yields the
   undiscounted mean return of the episodes in each batch, while its update
   weights each step by the reward-to-go at $\gamma = 0.99$. Every CartPole
   step earns reward $1$, and the environment truncates any episode that
   reaches 500 steps.
    1. Show that the discounted return of an episode of length $T$ is
       $(1 - \gamma^T)/(1 - \gamma)$, and evaluate it for
       $T \in \\{20, 100, 200, 500\\}$. Conclude that the undiscounted
       return and the discounted return rank episodes identically. By what
       factor does each grow when an episode lengthens from 200 to 500 steps?
    1. Without the time-limit correction, compute the reward-to-go
       $\hat{G}\_t$ at $t \in \\{0, 400, 450, 490\\}$ of an episode that reaches
       the limit. The value network sees only the state, and the states late
       in a successful episode resemble those early in it. Which sign do the
       weights of the last steps of a successful episode tend to have, and
       what does the policy update do to the actions taken at those steps?
    1. `train_reinforce` adds `batch.truncation_bootstrap(gamma, ac.value_np)`
       to these targets. Suppose that $\hat{V}$ predicts $1/(1 - \gamma)$ at
       every state with the pole up. Show that the target $y\_t$ of every step
       of a truncated episode is then $1/(1 - \gamma)$, whatever its distance
       from the limit. Why does the target of an episode that ends with the
       pole falling still shrink toward its end, and why is that correct?
    1. Every Pendulum episode is truncated, while on CartPole only the
       successful episodes are. Use this to explain why removing the
       correction slows Pendulum down much more than CartPole.

1. <a id="ex_deep-rl-gaussian-score" name="ex_deep-rl-gaussian-score"></a>[code] **Gaussian score.** `GaussianHead` parameterizes a one-dimensional action
   by the mean $\mu$ and the log standard deviation $\ell = \log \sigma$,
   which is `log_std`. Write $z = (a - \mu)/\sigma$ for a sampled action $a$.
    1. Show that $\partial \log \pi / \partial \mu = z / \sigma$ and
       $\partial \log \pi / \partial \ell = z^2 - 1$, and that both have mean
       zero under the policy.
    1. Let $Q$ be a quadratic function of the action with second derivative
       $Q''$. Show that $\mathbb{E}\big[Q(a)\\,(z^2 - 1)\big] = \sigma^2 Q''$, using
       $\mathbb{E}[z^4] = 3$. In which direction does the expected policy-gradient
       step move $\sigma$ near a maximum of $Q$? What does this imply for the
       exploration of a policy whose mean approaches the best action?
    1. Pendulum clips each sampled torque to $[-2, 2]$, while `log_prob`
       scores the unclipped sample. Explain why the score-function estimate
       remains unbiased for the return of the clipped environment.
    1. Build the agent of `pendulum_agent` with
       `GaussianPolicy(3, 1, state_std=True)`, so that $\sigma$ depends on the
       state, and train three seeds with `train_reinforce` as in the Pendulum
       run. Every 25 updates, record $\sigma$ at the hanging state
       $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ and at
       the upright state $(1, 0, 0)$. Where does $\sigma$ shrink first, and how
       does this agree with part b? Compare the return curve with `runs_p`.

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercise 13.4.*

1. [code] **Discontinuous rewards.** The second equality of
   [Eq. 14.9.3](#eq_score_vs_pathwise) differentiates through $Q$. Take $\mu = 0$
   and $\sigma = 0.5$, as in the computation of `g_score` and `g_path`, and
   the threshold reward $Q(a) = 1$ for $a \gt  1$ and $Q(a) = 0$ otherwise.
    1. Compute the exact gradient $\nabla\_\mu \mathbb{E}[Q(a)]$. What does the
       pathwise estimator return for every sample? Which step of the
       derivation of the second equality fails?
    1. Replace `Q` in that computation by the smooth step
       $Q\_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ for
       $k \in \\{1, 10, 100, 1000\\}$, and record the mean and the variance of
       `g_score` and of `g_path`. The samples are single precision, so for
       $k \geq 100$ the factor $e^{-k(a - 1)}$ overflows at the smallest
       samples and the derivative of the formula as written is NaN there;
       implement $Q\_k$ with a numerically stable sigmoid. Plot both variances
       against $k$. Which estimator has the lower variance at large $k$?
       Explain how the variance of `g_path` depends on $k$ through the
       height and the width of $Q\_k'$, and how the variance of `g_score`
       depends on $k$ through $Q\_k$.
    1. Pendulum clips each sampled torque to $[-2, 2]$. What does a pathwise
       estimate through the clipped torque return at samples outside this
       interval? Why does the score-function estimate of problem
       [Gaussian score](#ex_deep-rl-gaussian-score)c not lose these samples?

1. <a id="ex_deep-rl-surrogate-value" name="ex_deep-rl-surrogate-value"></a>**Surrogate loss value.** `policy_step` evaluates the surrogate
   [Eq. 14.9.2](#eq_pg_surrogate_loss) on the batch that the current policy has
   just collected. The weights from `d2l.standardize` have mean $0$ and
   standard deviation $1$ over the $N$ steps of the batch.
    1. Show that $L(\theta) = -s\\, c$, where $s$ is the standard deviation
       of $\log \pi\_\theta(a\_t \mid s\_t)$ over the batch and $c$ is the
       correlation coefficient between the weights and these
       log-probabilities. Conclude that $|L(\theta)| \leq s$.
    1. For `GaussianPolicy` with one action dimension, show that
       $s \approx 1/\sqrt{2}$ for every mean network and every $\sigma$. What
       does this imply for the policy loss of the Pendulum runs?
    1. How does $s$ behave on CartPole as the policy becomes nearly
       deterministic? What does this imply for the value of $L$ late in
       training?

1. <a id="ex_deep-rl-normalization-adam" name="ex_deep-rl-normalization-adam"></a>[code] **Normalization under Adam.** ● Under plain SGD, dividing the
   weights by their standard deviation changes the effective learning rate
   (exercise [The step-size confound](#ex_baselines-step-size-confound-quantified)
   of [Section 14.8](#sec_baselines)). `train_reinforce` updates with Adam instead.
   Its step for each coordinate is
   $-\eta\\, \hat{m}\_t / (\sqrt{\hat{v}\_t} + \epsilon\_0)$, where $\hat{m}\_t$ and
   $\hat{v}\_t$ are bias-corrected moving averages of the gradient $g\_t$ and
   of $g\_t^2$ with decay rates $\beta\_1 = 0.9$ and $\beta\_2 = 0.999$.
    1. Show that for $\epsilon\_0 = 0$, multiplying every gradient by the same
       constant $c \gt  0$ leaves every Adam step unchanged.
    1. Show that

       $$\hat{v}\_t = \frac{1 - \beta\_2}{1 - \beta\_2^t} \sum\_{i=1}^{t} \beta\_2^{t-i} g\_i^2.$$

       By what factor do the weights of the oldest and the newest squared
       gradient differ at $t = 300$, the length of the Pendulum runs?
       Suppose that the gradient of a coordinate keeps a fixed sign and
       drops tenfold in scale halfway through a run of 300 updates. By what
       factor is the step at the end of the run smaller than the step at
       the start?
    1. Keep the centering of `d2l.standardize` in `train_reinforce` but drop
       its division, so that the weights are `A - A.mean()` with
       `A = G - ac.value_np(batch.obs)` and the two variants differ only in
       scale. Log the standard deviation of the weights of every batch, and
       train three seeds of both variants on CartPole and on Pendulum. How
       does the scale of the weights evolve on each task? On which task does
       part b predict that dropping
       the division changes the return curves more?

1. <a id="ex_deep-rl-score-pathwise-variance" name="ex_deep-rl-score-pathwise-variance"></a>**Score versus pathwise variance.** ● The samples `g_score` and
   `g_path` estimate the two forms of [Eq. 14.9.3](#eq_score_vs_pathwise) for
   $Q(a) = -(a - 1)^2$ at $\mu = 0$. Use $\mathbb{E}[z^4] = 3$ and $\mathbb{E}[z^6] = 15$ for
   $z \sim \mathcal{N}(0, 1)$.
    1. Show that the single-sample variance of the score-function estimate
       is $15\sigma^2 + 14 + 1/\sigma^2$ and that of the pathwise estimate is
       $4\sigma^2$. Evaluate both at $\sigma = 0.5$, and compare them with the
       printed variances.
    1. Adding a constant $c$ to $Q$ is the same as subtracting the baseline
       $b = -c$. With the score $a/\sigma^2$ in the formula for $b^\ast$ of
       exercise [Optimal constant baseline](#ex_baselines-optimal-constant-baseline) of
       [Section 14.8](#sec_baselines), show that $b^\ast = -(1 + 3\sigma^2)$ and that
       the smallest score-function variance is $6\sigma^2 + 8$. Check the
       printed variance for $c = 10$ against your formula.
    1. Let $\sigma \to 0$. How do the two variances behave, with and without
       the optimal baseline? Explain the limit $8$ of the score-function
       variance through the Taylor expansion of $Q$ around $\mu$. Which of
       the two estimators remains usable for a deterministic actor?

1. <a id="ex_deep-rl-tangent-kernel" name="ex_deep-rl-tangent-kernel"></a>[code] **Tangent kernel.** ● The measurement of `dV` raises $\hat{V}$
   at one probe state with one plain SGD step of `fit_value`. Write $w$ for
   the parameters of the value network and

   $$k(s, s') = \nabla\_w \hat{V}(s)^\top \nabla\_w \hat{V}(s')$$

   for its tangent kernel, as in [Eq. 14.9.1](#eq_deeprl_kernel).
    1. Show that one gradient step of size $\eta$ on
       $\frac{1}{2}\big(y - \hat{V}(s\_0)\big)^2$ changes the estimate at $s$
       by $\eta\\, \big(y - \hat{V}(s\_0)\big)\\, k(s\_0, s) + O(\eta^2)$.
       `fit_value` minimizes $\big(y - \hat{V}(s\_0)\big)^2$ instead; how does
       the prediction change?
    1. For a freshly constructed `net_probe`, compute the gradients
       $\nabla\_w \hat{V}$ at the 256 probe states `S`
       and the kernel values $k(s\_0, s)$ for $s\_0$ = `S[0]`. Take one plain
       gradient step with $\eta = 10^{-3}$ toward $y = \hat{V}(s\_0) + 1$,
       without Adam, and compare the measured change at every probe with the
       prediction.
    1. Plot $k(s\_0, s) / k(s\_0, s\_0)$ against the distance
       $\\|s - s\_0\\|$. How many probes have a negative kernel value, and how
       does that count compare with the number of probes that the cell
       reported moving down?
    1. A CartPole policy that balances well collects batches of mostly
       near-vertical states. Use the kernel to explain how fitting such a
       batch changes the value estimate and the policy at large pole angles
       that the batch never contains. Why can that change make the policy
       worse at those angles?

[Discussions](https://d2l.discourse.group/t/36800)
