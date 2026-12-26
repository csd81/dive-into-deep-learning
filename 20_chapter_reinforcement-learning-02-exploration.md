# Reinforcement Learning — Part 2 of 4

Part 2 of 4 of [Reinforcement Learning](20_chapter_reinforcement-learning.md).

## Exploration <a id="sec_exploration" name="sec_exploration"></a>

Returning to a favorite restaurant gives a good meal; a new one may give a
better meal or a worse one, and staying with the favorite forever means never
finding out. The same question arises whenever we choose repeatedly among
options whose value we learn only by choosing them: how often should we try
something new, and when may we stop?

William Thompson posed the problem in 1933 for medicine: which of two
treatments should the next patient receive, given how the earlier patients
fared (Thompson, 1933)? Herbert Robbins restated it in 1952 as a
problem of sampling repeatedly from two populations, choosing each time
which one to sample (Robbins, 1952). It soon took the name *two-armed
bandit*, after the slot machine, the one-armed bandit; with more than two
options it is the *multi-armed bandit*. In 1985 Tze Leung Lai and Robbins
showed that the cost of learning must grow with the number of trials, but
that it can be kept as small as the logarithm of that number
(Lai & Robbins, 1985).

Q-learning in [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) faced the same question and answered
it crudely. It learned only the entries of its table that it tried, and to
keep trying commands that its table rated poorly, it acted at random with
probability $\epsilon$. The rule has a visible cost: forced to act at random
one step in twenty, the optimal policy on the slippery lake succeeds about
54% of the time instead of 73%. Is that the right amount of trying? Could a
different rule learn as much while losing less?

The question matters again for language models trained with a verifier. The
model samples several answers to a prompt, a checker scores them, and the
model moves toward the answers that scored better. If every answer scores the
same, there is nothing to move toward, and the model's own randomness is the
only way it can find a better answer.

We first study the trade-off in a problem with a single state, the bandit,
where its cost can be measured exactly. We then return to MDPs, where trying
an untried pair can require a long sequence of actions, and end with the
verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp).

<a id="exploration" name="exploration"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="exploration-1" name="exploration-1"></a>

```python
import gymnasium as gym
```

### The Multi-Armed Bandit <a id="the-multi-armed-bandit" name="the-multi-armed-bandit"></a>

A bandit is an MDP with a single state. Each round the agent pulls one of
several arms and receives a random reward. Nothing it does changes what comes
next, and no reward is delayed, so only one question remains: which arm is
best? The agent can answer it only by pulling arms, and every pull of a worse
arm is a pull not spent on the best one.

#### Arms and Regret <a id="arms-and-regret" name="arms-and-regret"></a>

We use ten arms with Bernoulli rewards: arm $a$ returns $1$ with probability
$\mu\_a$ and $0$ otherwise. The best arm, the third, has
$\mu^\ast = \max\_a \mu\_a = 0.90$; the second best has $0.60$. The agent does not
know the $\mu\_a$. After $n(a)$ pulls of arm $a$ it knows the empirical mean
$\hat\mu(a)$, the fraction of those pulls that returned $1$. A *bandit rule*
maps these tallies to the next arm. The function `bandit_run` plays one rule
for `num_pulls` rounds, drawing all randomness from the generator `rng`; it
keeps the tallies `wins` and `count` for every arm and passes them to the
rule:

<a id="qlearning-a-bandit-is-an-mdp-with-one-state" name="qlearning-a-bandit-is-an-mdp-with-one-state"></a>

```python
arms = np.array([0.50, 0.42, 0.90, 0.25, 0.55, 0.38, 0.60, 0.32, 0.50, 0.45])

def bandit_run(arms, rule, num_pulls, rng):
    """One state, one step: pull an arm, log the shortfall, update tallies.
    Returns the cumulative regret after each pull."""
    wins, count = np.zeros(len(arms)), np.zeros(len(arms))
    gap = np.empty(num_pulls)
    for t in range(num_pulls):
        a = rule(wins, count, t, rng)
        count[a] += 1
        wins[a] += float(rng.random() < arms[a])
        gap[t] = arms.max() - arms[a]
    return np.cumsum(gap)
```

The function records the shortfall of each pull rather than its reward. A
success rate says how good a policy is; for a learner we want to know how much
the learning cost. The pull of arm $a\_u$ in round $u$ falls short of the best
arm by $\mu^\ast - \mu\_{a\_u}$ in expectation, and the *regret* after $t$ pulls
adds up these gaps:

$$
\textrm{Regret}(t) = \sum\_{u=1}^{t} \big(\mu^\ast - \mu\_{a\_u}\big)
= \sum\_a \Delta\_a\\, n\_t(a), \qquad \Delta\_a = \mu^\ast - \mu\_a.
$$

<p align="right">(14.4.1)</p>

<a id="eq_regret" name="eq_regret"></a>

The second form groups the pulls by arm: each arm's gap $\Delta\_a$ times the
number $n\_t(a)$ of its pulls. Regret is what the agent loses against one that
knew the best arm from the start. A rule that pulls one arm with mean $0.50$
for good loses $0.40$ per pull, $800$ after $2000$ pulls, and its regret grows
linearly in $t$. If a rule's regret grows more slowly than $t$, the rule
pulls worse arms ever more rarely, and its average regret per pull tends to
zero.

#### Greedy and Epsilon-Greedy Rules <a id="greedy-and-epsilon-greedy-rules" name="greedy-and-epsilon-greedy-rules"></a>

The rule of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) works here unchanged.
`d2l.epsilon_greedy(q, epsilon, rng)` takes a row of value estimates, here the
ten empirical means. With probability $\epsilon$ it picks an arm uniformly at
random; otherwise it picks the arm with the largest estimate, breaking ties at
random. An arm that was never pulled has empirical mean $0$. With
$\epsilon = 0$ the rule is *greedy*. A fixed $\epsilon$ keeps exploring at the
same rate forever, while an *annealed* rule lowers $\epsilon$ over time. We
use $\epsilon\_t = \min(1, 20/t)$ in round $t$, which pulls at random for the
first twenty rounds and then ever more rarely. The schedule depends only on
the round, not on anything the agent has learned.

Each of these rules turns a row of value estimates into a distribution over
actions, as Figure: Three exploration rules applied to one row of action values… shows for a row of four action
values, one per move of the lake.
Greedy puts all probability on the largest estimate, and $\epsilon$-greedy
spreads a fraction $\epsilon$ of it uniformly over all actions. A third rule,
*Boltzmann exploration*, makes the probability of each action proportional to
$\exp(\hat Q(s, a)/\beta)$. This is the softmax of [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax) with
temperature $\beta$: a large $\beta$ approaches the uniform distribution, a
small one the greedy rule. Unlike $\epsilon$-greedy, it tries an action that
is nearly the best more often than one that is clearly bad.

![Three exploration rules applied to one row of action values, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ for the four moves of the lake. Greedy puts all probability on the largest value. $\epsilon$-greedy with $\epsilon = 0.3$ gives each action $0.075$ and the rest to the largest value. The softmax with temperature $0.3$ ranks the actions by their values.](img/mdl-rl-exploration.svg)

<a id="fig_rl_exploration" name="fig_rl_exploration"></a>

The function `eps_rule` turns a schedule $t \mapsto \epsilon\_t$ into a bandit
rule that applies `d2l.epsilon_greedy` to the empirical means. The function
`regret_runs` plays a rule in twenty independent runs and returns their regret
curves; each run seeds its own generator from the stream number and the run
index, so that different rules get independent runs. The function `report`
prints the median and the quartiles of the final regret over the runs. We
report medians because a few runs can dominate a mean:

<a id="qlearning-regret-and-the-linear-tax" name="qlearning-regret-and-the-linear-tax"></a>

```python
def eps_rule(schedule):
    """Epsilon-greedy on the empirical means, with epsilon = schedule(t)."""
    return lambda wins, count, t, rng: d2l.epsilon_greedy(
        wins / np.maximum(count, 1), schedule(t), rng)

def regret_runs(arms, rule, stream, num_runs=20, num_pulls=2000):
    """Regret curves of `num_runs` independent runs, shape [run, pull]."""
    return np.array([bandit_run(arms, rule, num_pulls,
                                np.random.default_rng([2026, stream, s]))
                     for s in range(num_runs)])

def report(name, r):
    q25, q50, q75 = np.percentile(r[:, -1], [25, 50, 75])
    print(f'{name:>16}: regret after {r.shape[1]} pulls: median {q50:3.0f}'
          f' (quartiles {q25:.0f} to {q75:.0f})')

rules = {'greedy': eps_rule(lambda t: 0.0),
         'epsilon = 0.1': eps_rule(lambda t: 0.1),
         'epsilon = 20/t': eps_rule(lambda t: min(1.0, 20 / (t + 1)))}
regret = {name: regret_runs(arms, rule, i)
          for i, (name, rule) in enumerate(rules.items())}
for name, r in regret.items():
    report(name, r)
```

The greedy rule does worst, and the reason can be worked out exactly. All
empirical means start at $0$, so the first pull goes to a random arm. If it
returns $0$, that arm's mean stays $0$ and all ten arms are still tied. If it
returns $1$, its mean becomes positive and stays positive forever: one success
keeps the fraction of wins above zero, while every other arm still reads $0$.
Greedy therefore pulls random arms until one returns a reward and then never
pulls anything else. In each of those random pulls, arm $a$ is chosen with
probability $1/10$ and returns $1$ with probability $\mu\_a$, so the arm it
settles on is $a$ with probability $\mu\_a / \sum\_b \mu\_b$. The best arm wins
this lottery with probability $0.90/4.87$, in about one run in five. A run
that settles on arm $a$ loses $\Delta\_a$ on almost every pull, about
$2000\\,\Delta\_a$ in all, so the expected regret is

$$\mathbb{E}\big[\textrm{Regret}(2000)\big] \approx 2000 \sum\_a \frac{\mu\_a}{\sum\_b \mu\_b}\\, \Delta\_a \approx 707.$$

A single run loses one of the values $2000\\,\Delta\_a$, from $0$ (about one
run in five) to $1300$; the median, around $800$, belongs to the runs that
settle on an arm with mean $0.50$.

The fixed rule with $\epsilon = 0.1$ finds the best arm in almost every run
but never stops exploring. A random pull falls short of the best arm by the
average gap, $0.90 - 0.487 = 0.41$, where $0.487$ is the mean of the ten
$\mu\_a$. Exploration alone therefore costs $0.1 \times 0.41 \approx 0.04$ per
pull, about $83$ of its median regret of $106$, and this cost does not
shrink: the regret of a fixed $\epsilon$ grows linearly in $t$.

The annealed rule makes about $112$ random pulls in $2000$ rounds: twenty at
the start and about $20 \ln(2000/20) \approx 92$ afterwards. At $0.41$ each,
they cost $46$, matching its median regret of $46$. Nearly all of its
regret is spent on exploration, and the greedy pulls in between go to the best
arm. Since the number of random pulls up to round $t$ grows like $20 \ln t$,
so does the regret: an $\epsilon\_t$ proportional to $1/t$ gives logarithmic
regret. The constant matters. If it is too small, the rule stops exploring
before it has told the best arm from the second best. The analysis of
Auer et al. (2002) guarantees logarithmic regret on every
bandit with $m$ arms whose smallest gap is $\Delta\_{\min}$, with
$\epsilon\_t = \min(1, c\\,m/(\Delta\_{\min}^2 t))$ and any $c \gt  5$. For these
arms, with $\Delta\_{\min} = 0.30$, that is nearly
thirty times our $20/t$. Our constant was chosen for these arms, and the
guarantee does not cover it.

### Optimism and Posterior Sampling <a id="optimism-and-posterior-sampling" name="optimism-and-posterior-sampling"></a>

The $\epsilon$-greedy rules explore blindly. A random pull is as likely to go
to the worst arm as to the second best, and an arm pulled a hundred times is
as likely to be tried again as one pulled twice. A better rule directs
exploration to the arms whose means are still uncertain and might be the
best, because only those pulls can change the decision.

#### Upper Confidence Bounds <a id="upper-confidence-bounds" name="upper-confidence-bounds"></a>

One way to do this is optimism: treat each arm as if it were as good as the
data still allow. An untried arm could be anything, so it gets tried. An arm
pulled often has a precise estimate and is pulled again only if that estimate
is high. The *upper confidence bound* (UCB) rule adds to each empirical mean a
bonus that measures its uncertainty, and pulls the arm with the largest sum
(Auer et al., 2002):

$$a\_t = \underset{a}{\mathrm{argmax}} \Big[ \hat{\mu}(a) + \kappa \sqrt{\log t \\,/\\, n(a)} \Big].$$

<p align="right">(14.4.2)</p>

<a id="eq_ucb" name="eq_ucb"></a>

The bonus shrinks like $1/\sqrt{n(a)}$, the rate at which the error of an
average of $n(a)$ rewards shrinks, and it grows slowly with $t$ while arm $a$
is not pulled, so no arm is given up for good. An arm is pulled either because
its mean is high or because its mean is uncertain. Every arm is pulled once
before the rule starts, since the bonus is undefined at $n(a) = 0$.
Figure: Optimism under uncertainty, with $\kappa = 0.5$ shows the bonus and the indices of one run.

![Optimism under uncertainty, with $\kappa = 0.5$. (a) The bonus $\kappa\sqrt{\log t/n(a)}$ shrinks with an arm's count $n(a)$ and grows slowly with time $t$. (b) One run of the UCB rule on the ten arms after 2,000 pulls: each bar is an arm's estimate $\hat\mu(a)$ with its bonus on top, labeled by the arm's pull count, and the black marks are the true means. Nearly all pulls went to the best arm, whose index is the largest; the rarely tried arms keep indices close to it, so each will be tried again as $\log t$ grows.](img/mdl-rl-ucb.svg)

<a id="fig_rl_ucb" name="fig_rl_ucb"></a>

The size of the bonus comes from Hoeffding's inequality
(Hoeffding, 1963): the mean $\hat\mu\_n$ of $n$ independent rewards in
$[0, 1]$ exceeds the true mean $\mu$ by more than $h$ with probability at
most $e^{-2 n h^2}$, and likewise falls below it. With
$h = \kappa \sqrt{\log t / n}$, the true mean lies above the index
with probability at most $t^{-2\kappa^2}$, for a fixed count $n$. A larger $\kappa$ makes such
failures rarer and spends more pulls on bad arms. With
$\kappa = \sqrt{2}$ the rule is UCB1 of
Auer et al. (2002), whose regret grows logarithmically in
$t$ on every bandit with rewards in $[0, 1]$; the same holds for every
$\kappa \gt  1$ (Bubeck & CesaBianchi, 2012), and exercise
[Logarithmic regret of UCB](#ex_qlearning-ucb-logarithmic-regret) derives the bound.

#### Thompson Sampling <a id="thompson-sampling" name="thompson-sampling"></a>

Thompson's rule of 1933 replaces the bonus by a belief. It keeps, for each
arm, a posterior distribution over the arm's mean, draws one sample from each
posterior, and pulls the arm with the largest draw. For rewards in $\\{0, 1\\}$
and a uniform prior on $[0, 1]$, the posterior after $w$ wins in $n$ pulls is
the Beta distribution $\mathrm{Beta}(1 + w, 1 + n - w)$. An arm with $3$ wins
in $4$ pulls has the posterior $\mathrm{Beta}(4, 2)$, with mean $2/3$ but
wide. An untried arm has the uniform $\mathrm{Beta}(1, 1)$, and its draw beats
a draw from $\mathrm{Beta}(4, 2)$ with probability $1/3$.
Figure: One round of Thompson sampling with three arms: an untried arm, the… shows one such round, in which the untried arm even
beats an arm that has won $18$ of $20$ pulls. As pulls
accumulate, the posteriors narrow, and each arm is pulled with the posterior
probability that it is the best one. Thompson sampling also has logarithmic
regret (Agrawal & Goyal, 2012), and it has no constant to choose.

![One round of Thompson sampling with three arms: an untried arm, the arm with $3$ wins in $4$ pulls, and an arm with $18$ wins in $20$. The curves are the Beta posteriors of the arms' means, narrower the more often an arm was pulled. The rule draws one value from each posterior (triangles) and pulls the arm with the largest draw, which in this round is the untried arm.](img/mdl-rl-thompson.svg)

<a id="fig_rl_thompson" name="fig_rl_thompson"></a>

#### UCB and Thompson Sampling Compared <a id="ucb-and-thompson-sampling-compared" name="ucb-and-thompson-sampling-compared"></a>

The function `ucb(kappa)` returns the UCB rule with coefficient $\kappa$, and
`thompson` draws from the Beta posteriors. We run UCB with $\kappa = 0.5$, a
value chosen for these arms that we examine below, and Thompson sampling, and
then plot all five rules. `d2l.plot_curves` draws the median over the runs
with the band between the quartiles, here at 100 pulls spaced evenly on
logarithmic axes:

<a id="qlearning-optimism-ucb-and-thompson-sampling" name="qlearning-optimism-ucb-and-thompson-sampling"></a>

```python
def ucb(kappa):
    """The UCB rule with coefficient kappa: each arm once, then the largest
    index mean + kappa * sqrt(log t / n)."""
    def rule(wins, count, t, rng):
        if (count == 0).any():          # play each arm once before pricing any
            return int(np.argmax(count == 0))
        bonus = kappa * np.sqrt(np.log(t + 1) / count)  # t + 1: round number
        return int(np.argmax(wins / count + bonus))
    return rule

def thompson(wins, count, t, rng):
    """Draw each arm's mean from its Beta posterior; play the largest draw."""
    return int(rng.beta(1 + wins, 1 + count - wins).argmax())

for i, (name, rule) in enumerate([('UCB, kappa = 0.5', ucb(0.5)),
                                  ('Thompson', thompson)], 3):
    regret[name] = regret_runs(arms, rule, i)
    report(name, regret[name])
pulls = np.unique(np.geomspace(1, 2000, 100).astype(int))  # even on a log axis
d2l.plot_curves({name: r[:, pulls - 1] for name, r in regret.items()},
                xlabel='pulls', ylabel='cumulative regret', x=pulls,
                xscale='log', yscale='log', band='iqr')
```

Both rules end with a median regret of roughly $30$ to $40$, about a third of
the fixed $\epsilon$ and below the annealed rule. They are close to each
other: the difference between them is smaller than the spread over runs. On
logarithmic axes a regret that grows linearly is a line of slope one. Greedy
and fixed $\epsilon$ approach that slope, while UCB, Thompson sampling and the
annealed rule bend away from it. $2000$ pulls cannot establish an asymptotic rate, but the bend
is what logarithmic growth looks like.

#### The UCB Coefficient <a id="the-ucb-coefficient" name="the-ucb-coefficient"></a>

The value $\kappa = 0.5$ lies below the range $\kappa \gt  1$ that the theory
covers. How much does the coefficient matter? The cell plays forty runs for
each of three coefficients and prints the median and extremes of the regret:

<a id="exploration-optimism-ucb-and-thompson-sampling-1" name="exploration-optimism-ucb-and-thompson-sampling-1"></a>

```python
for j, kappa in enumerate([0.15, 0.5, np.sqrt(2)]):
    r = regret_runs(arms, ucb(kappa), 10 + j, num_runs=40)[:, -1]
    print(f'kappa = {kappa:.2f}: regret after 2000 pulls over 40 runs: median '
          f'{np.median(r):3.0f}, min {r.min():3.0f}, max {r.max():3.0f}')
```

At $2000$ pulls the coefficient decides the result. UCB1, $\kappa = \sqrt{2}$,
ends near $200$, five to six times the regret of $\kappa = 0.5$. With
$\kappa = 0.15$ the median is the smallest, about ten,
but the maximum is large. With so small a bonus, a run in which the best arm
starts with a few unlucky pulls can settle on a worse arm and keep losing
$0.3$ or more per pull. This happens in roughly one run in ten; the median
hides these runs, and the mean does not.

One might expect the theory's $\kappa$ to win once the horizon is long
enough. On these arms it does not: in runs of $10^5$ pulls and more, which
exercise [Long horizons](#ex_exploration-long-horizons) reproduces, $\kappa = \sqrt{2}$
keeps six to eight times the regret of $\kappa = 0.5$, and both grow like
$\log t$. The bonus accounts for the factor. UCB keeps pulling a worse arm
$a$ until its bonus $\kappa\sqrt{\log t / n(a)}$ has shrunk to about
$\Delta\_a$, that is for about $\kappa^2 \log t / \Delta\_a^2$ pulls, so in
long runs the ratio of the two regrets approaches
$(\sqrt{2}/0.5)^2 = 8$. What the theory guarantees is something else: $\kappa = \sqrt{2}$
has logarithmic regret on every bandit with rewards in $[0, 1]$, and
$\kappa = 0.5$ has no such guarantee. Hoeffding's inequality must hold for the
worst case, an arm with variance $1/4$. The best arm here has variance
$0.9 \times 0.1 = 0.09$, so its empirical mean is more accurate than the
inequality assumes, and a smaller bonus is enough on this problem. Thompson
sampling matches the tuned UCB rule without a constant to tune.

#### A Lower Bound on Regret <a id="a-lower-bound-on-regret" name="a-lower-bound-on-regret"></a>

How low can regret go? Lai and Robbins proved that any rule that does well on
every bandit of a family must, in $t$ pulls, pull each worse arm $a$ at least
about $\ln t / D(\mu\_a \\,\\|\\, \mu^\ast)$ times (Lai & Robbins, 1985). Here

$$D(p \\,\\|\\, q) = p \ln \frac{p}{q} + (1 - p) \ln \frac{1 - p}{1 - q}$$

is the relative entropy between Bernoulli distributions with means $p$ and
$q$. It is small when the two means are close, so an arm that is nearly as
good as the best is hard to tell apart and must be pulled more often. For the
arm with mean $0.60$, $D(0.60 \\,\\|\\, 0.90) = 0.31$, and it must be pulled
about $\ln 2000 / 0.31 \approx 24$ times by round $2000$. With
[Eq. 14.4.1](#eq_regret), the regret of every such rule grows at least like
$\ln t$. UCB and Thompson sampling grow at this rate, so in long runs no rule
does better by more than a constant factor; fixed $\epsilon$, whose regret
grows linearly, does not reach this rate.

### Exploration in MDPs <a id="exploration-in-mdps" name="exploration-in-mdps"></a>

In a bandit every arm can be pulled in every round. In an MDP, a
state-action pair can be tried only from its state, and reaching that state
may take a particular sequence of actions. Random actions produce a given
sequence with a probability that falls geometrically in its length: with two
actions, a particular sequence of $k$ actions comes up with probability
$2^{-k}$.

#### A Chain of States <a id="a-chain-of-states" name="a-chain-of-states"></a>

A chain makes this exact. It has $N$ states in a row and starts in state $0$.
Action $1$ moves one state on, action $0$ returns to the start, and entering
the last state gives reward $1$ and ends the episode, which is cut after $2N$
steps. To succeed, the agent must choose action $1$ in $N - 1$ consecutive
steps, since a single action $0$ sends it back to the start
(Figure: The chain with $N$ states).

![The chain with $N$ states. Action $1$ (blue) moves one state on, action $0$ (orange) returns to state $0$ from anywhere, and the only reward is the $1$ for entering the last state, which ends the episode.](img/mdl-rl-chain.svg)

<a id="fig_rl_chain" name="fig_rl_chain"></a>

The function `chain` builds this MDP as a
`d2l.TabularMDP(P, r, gamma)`, the arrays of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp): `P[s, a]` is
the distribution of the next state and `r[s, a]` the expected reward. The
function `success_random` computes the exact probability that uniformly random
actions reach the end within `horizon` steps. It averages the kernel over the
two actions, $P\_\pi(s' \mid s) = \frac12 \sum\_a P(s' \mid s, a)$, and
propagates the state distribution from state $0$ through $P\_\pi$ one step at a
time. The last state is absorbing, so its probability after `horizon` steps is
the probability of having arrived:

<a id="exploration-exploration-in-mdps-1" name="exploration-exploration-in-mdps-1"></a>

```python
def chain(N, gamma):
    """N states in a row: action 1 moves one state on, action 0 returns to
    the start; entering the last state pays 1 and ends the episode."""
    P, r = np.zeros((N, 2, N)), np.zeros((N, 2))
    P[:, 0, 0] = 1
    P[np.arange(N - 1), 1, np.arange(1, N)] = 1
    P[N - 1] = 0
    P[N - 1, :, N - 1] = 1              # the last state is absorbing
    r[N - 2, 1] = 1
    return d2l.TabularMDP(P, r, gamma)

def success_random(mdp, horizon):
    """Exact probability that uniformly random actions, started in state 0,
    reach the last state within `horizon` steps."""
    P_pi, d = mdp.P.mean(axis=1), np.eye(mdp.num_states)[0]
    for _ in range(horizon):
        d = d @ P_pi
    return d[-1]
```

`d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)`
of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) updates the table `Q` in place from transitions it
collects with $\epsilon$-greedy actions, counts visits in `visits`, and yields
the return of each episode. It touches the environment only through
`env.reset` and `env.step`, and the class `ModelEnv` gives a `TabularMDP`
these two methods: `reset` puts the agent in state $0$, and `step` draws the
next state from `P[s, a]`, reporting termination in a terminal state and
truncation after `max_steps` steps.

<a id="exploration-exploration-in-mdps-2" name="exploration-exploration-in-mdps-2"></a>

```python
class ModelEnv:
    """Gymnasium's reset/step on a TabularMDP: start in state 0, draw s'
    from P[s, a], end in a terminal state or after max_steps steps."""
    def __init__(self, mdp, terminal, max_steps):
        self.mdp, self.terminal, self.max_steps = mdp, terminal, max_steps
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = 0, 0
        return self.s, {}

    def step(self, a):
        s, self.t = self.s, self.t + 1
        self.s = int(self.rng.choice(self.mdp.num_states, p=self.mdp.P[s, a]))
        return (self.s, self.mdp.r[s, a], self.s in self.terminal,
                self.t >= self.max_steps, {})
```

The learner is the Q-learning of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) with one change:
every entry of the table starts at $1$, an upper bound on every return, and
the agent acts greedily, $\epsilon = 0$. This is *optimistic initialization*,
the idea behind UCB applied to a table: an untried pair looks as good as
anything can be. For comparison, the cell prints the expected number of
episodes until random actions first succeed, the inverse of the probability
from `success_random`. Q-learning from a zero table acts exactly like this
until its first success, whatever its $\epsilon$, because every row is a tie
broken at random (exercise [The exploration schedule](#ex_qlearning-exploration-schedule)):

<a id="exploration-a-chain-of-states-1" name="exploration-a-chain-of-states-1"></a>

```python
def first_success(env, gamma, seed, max_episodes=100):
    """Episodes until greedy Q-learning from an optimistic table first
    reaches the goal (inf if it never does within max_episodes)."""
    # Optimistic: every entry starts at 1, an upper bound on every return
    Q = np.ones((env.mdp.num_states, env.mdp.num_actions))
    returns = d2l.q_learning(seed, Q, np.zeros_like(Q), env, max_episodes,
                             gamma, epsilon=lambda episode: 0.0)
    return next((k + 1 for k, ret in enumerate(returns) if ret > 0), np.inf)

for N in (4, 8, 12, 16, 20):
    mdp = chain(N, gamma=0.95)
    env = ModelEnv(mdp, terminal={N - 1}, max_steps=2 * N)
    first = [first_success(env, mdp.gamma, seed) for seed in range(20)]
    print(f'N = {N:2d}: episodes to the first success: random '
          f'{1 / success_random(mdp, 2 * N):5.0f} (mean), optimistic '
          f'{np.median(first):2.0f} (median, max {max(first):.0f})')
```

Random actions need about twice as many episodes for every state added:
$23$ at $N = 8$, about $3{,}400$ at $N = 16$, about $46{,}000$ at $N = 20$. The
optimistic learner needs a handful, about eight at $N = 20$, a number that
grows roughly in proportion to $N$. Optimism works because a tried pair is
marked as tried. After one try of a pair that pays nothing, its entry moves
toward a target $r + \gamma \max\_{a'} Q(s', a')$ of at most $\gamma \lt  1$, so it
falls below every untried entry, which still reads $1$. The greedy rule
therefore prefers a pair it has not tried, and the learner works through the
chain systematically instead of by chance. The number of episodes grows
polynomially in $N$ instead of exponentially.

#### Count-Based Bonuses <a id="count-based-bonuses" name="count-based-bonuses"></a>

Optimistic initialization explores a pair until its first try lowers its
value. In a stochastic MDP one try says little, and a pair needs repeated
visits before its value is known. *Count-based bonuses* carry the UCB rule
over to MDPs. They add to the reward of each pair a bonus that shrinks like
$1/\sqrt{n(s, a)}$ with its visit count, and let the value backups carry the
bonus back to the states that lead there, so the agent plans its way toward
pairs it knows little about. Model-based interval estimation does this with a
learned model (Strehl & Littman, 2008), and Q-learning with such bonuses
has a regret that grows like the square root of the number of steps, up to
factors polynomial in the size of the MDP (Jin et al., 2018).
With a network in place of a table, states are rarely visited twice, and
practical agents replace the count by a learned measure of novelty, such as
the error of a network trained to predict a fixed random function of the
state (Burda et al., 2019).

#### Coverage on the Lake <a id="coverage-on-the-lake" name="coverage-on-the-lake"></a>

Does the lake need any of this? In [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), Q-learning on the
calm lake, where every move goes where it is commanded, used the step size
$\alpha = 0.9$ for $512$ episodes, and its greedy table solved the lake. We
repeat that run with $256$ episodes under three schedules: greedy, $\epsilon = 0$; always random,
$\epsilon = 1$; and the default of `q_learning`,
`d2l.linear_schedule(1.0, 0.05, 128)`, which lowers $\epsilon$ linearly from
$1$ to $0.05$ over the first half of training. In each of twenty runs the cell
records, after every episode, the fraction of the $44$ pairs tried at least
once ($11$ cells to act from, four actions each). It also records the
fraction of training episodes that reach the goal, and whether the greedy
policy of the final table does, which `d2l.evaluate` of
[Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) checks in one episode on this deterministic lake:

<a id="exploration-exploration-in-mdps-3" name="exploration-exploration-in-mdps-3"></a>

```python
def coverage_run(env, live, epsilon, seed, num_episodes=256, gamma=0.95):
    """One run of Q-learning with step size 0.9: the fraction of live pairs
    tried after each episode, the fraction of episodes won, and whether the
    final greedy policy reaches the goal."""
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    visits, tried, returns = np.zeros_like(Q), [], []
    for ret in d2l.q_learning(seed, Q, visits, env, num_episodes, gamma,
                              alpha=lambda n: 0.9, epsilon=epsilon):
        tried.append((visits[live] > 0).mean())  # visits is updated in place
        returns.append(ret)
    solved = d2l.evaluate(env, lambda s, rng: int(Q[s].argmax()), 1)
    return tried, np.mean(returns), solved

calm = gym.make('FrozenLake-v1', is_slippery=False)
live = np.array([c not in b'HG' for c in calm.unwrapped.desc.flatten()])
schedules = {'greedy': lambda k: 0.0,
             'epsilon = 1': lambda k: 1.0,
             'linear, 1 to 0.05': d2l.linear_schedule(1.0, 0.05, 128)}
num_seeds, coverage = 20, {}
for name, epsilon in schedules.items():
    tried, won, solved = zip(*[coverage_run(calm, live, epsilon, seed)
                               for seed in range(num_seeds)])
    coverage[name] = np.array(tried)                  # (seed, episode)
    print(f'{name:>17}: pairs tried {np.median(coverage[name][:, -1]):.0%}, '
          f'episodes won {np.median(won):.0%} (medians); greedy policy '
          f'solves {np.sum(solved):.0f}/{num_seeds}')
d2l.plot_curves(coverage, xlabel='episode', ylabel='fraction of pairs tried',
                band='iqr')
```

On the calm lake, random tie-breaking alone makes the greedy rule explore: it
tries about nine pairs in ten, and its final greedy table solves the lake in
nearly every run, as do the tables of the other two schedules. With
$\epsilon = 1$ the agent tries every pair but reaches the goal in almost none
of its training episodes. Learning a good table and collecting reward while
learning are different goals, and $\epsilon$ trades one for the other. What
limits all three schedules is the first success. Until then every entry is
zero and every schedule acts at random, so for a given seed the first success
arrives in the same episode under every schedule. The goal is six moves from
the start, and random walks find it within a few dozen episodes. The lake is
too small to show the difficulty of the chain. On slippery ice, the lake of
this section's opening, a single visit to a pair says little about it, and
trying every pair once is not enough (exercise
[The exploration schedule](#ex_qlearning-exploration-schedule)).

### Exploration on the Verifier Task <a id="exploration-on-the-verifier-task" name="exploration-on-the-verifier-task"></a>

The verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) has four arithmetic prompts $x$, nine
candidate responses $y$ shared by all of them, and a verifier with
$r(x, y) = 1$ if $y$ is the prompt's answer and $0$ otherwise. The reference
policy $\pi\_{\textrm{ref}}$, a softmax over one row of preferences per prompt,
spreads its probability evenly over the eight ordinary candidates. It gives
almost none to the ninth, a hedge that lists every answer and that the
exact-match verifier never accepts. Two prompts, $2+2$ and $3 \times 4$, have
their answer among the candidates; for $8 \times 8$ and $9 \times 9$ no
candidate matches. A sampled response is correct with probability $0.062$ on
average over the prompts.

Each round a prompt arrives, one response is scored, and the episode ends.
The prompt is a context that the agent observes but cannot influence, and the
response is the arm. A bandit whose best arm depends on an observed context
is a *contextual bandit*: the agent faces one bandit per prompt and, with a
model, can share what it learns across prompts.

A language model explores such a task differently from the rules above. A
common way to train it, derived in [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), samples a group of
$K$ responses to a prompt from the current policy, scores them, and raises
the probability of the responses that scored above the group's average while
lowering those below it. A group in which every response scores the same has
nothing above or below its average and changes nothing. If the policy answers
a prompt correctly with probability $p = \pi(\textrm{correct} \mid x)$, a
group of $K$ independent responses is identical with probability

$$(1 - p)^K + p^K,$$

the chance that all $K$ are wrong plus the chance that all are right. The
cell samples $1{,}000$ groups per prompt and compares the fraction of
identical groups with this formula. It does so at the reference policy and at
a policy that has nearly solved the two answerable prompts, built by hand by
raising the preference of each correct answer by $5$; it is not a trained
policy. The array `R[x, y]` holds the verifier's score of every pair:

<a id="exploration-exploration-on-the-verifier-task" name="exploration-exploration-on-the-verifier-task"></a>

```python
task = d2l.VerifierTask()
R, rng = task.R, np.random.default_rng(0)     # R[x, y] = r(x, y)
for name, pi in [('reference', task.pi_ref),
                 ('solved', task.policy(task.theta_ref + 5 * R))]:
    p = (pi * R).sum(axis=1)            # chance that one response is right
    for K in (2, 8, 32):
        same = []                       # per prompt: all K rewards equal
        for x in range(len(task.prompts)):
            ys = rng.choice(len(task.resp), (1000, K), p=pi[x])
            same.append((R[x, ys] == R[x, ys[:, :1]]).all(axis=1).mean())
        print(f'{name:>9}, K = {K:2d}: identical {np.round(same, 2)}, '
              f'mean {np.mean(same):.2f}, '
              f'exact {np.mean((1 - p) ** K + p ** K):.2f}')
```

The sampled fractions agree with the formula. Half of all groups are
identical at every $K$: on the two prompts without a correct candidate every
response fails, and no amount of sampling finds an answer that the policy
cannot produce. On the two answerable prompts the reference is right with
probability $p \approx 0.125$, and larger groups are more often mixed: about
$78\\%$ of the groups of two are identical, a third of the groups of eight,
and almost none of the groups of $32$. Once a prompt is nearly solved, groups
become identical again, about two thirds of them at $K = 8$, now because
almost every response is right, and learning on that prompt slows.

The learner explores only through its own sampling. The probability that a
group contains at least one correct response, $1 - (1 - p)^K$, is the
pass@ $K$ score used to evaluate models for code and reasoning
(Chen et al., 2021). On a prompt that the policy usually fails, it
is nearly the probability that a group can teach anything. Sampling at a
higher temperature spreads probability over more responses and mixes more
groups on a prompt the policy has nearly solved, at the cost of more wrong
answers. It cannot help where no candidate is right.

Every rule in this section learns which actions are good by trying them, and
the trying costs pulls of worse arms, episodes of random walking, or groups
that teach nothing. On the chain an untried pair is hard to reach, and on the
verifier task a correct answer that the policy never produces is never found.
An expert who shows good actions would spare the agent all of this, and
[Section 14.5](#sec_imitation) learns from such demonstrations.

### Summary <a id="summary-4" name="summary-4"></a>

An agent that learns from its own actions must try actions that look worse to
find out whether they are, and regret measures what this costs against an
agent that knew the best action from the start. On a ten-armed bandit, the
greedy rule settles on the first arm that pays out, and a fixed $\epsilon$
loses the same amount per pull forever. An $\epsilon$ that decays like $1/t$,
UCB and Thompson sampling make regret grow only like the logarithm of the
number of pulls, which Lai and Robbins showed is the best possible rate. UCB's
coefficient decides its regret on a given problem: the coefficient of the
theory is safe on every bandit and slower on this one. In an MDP, random
actions find a required sequence of actions with a probability that falls
geometrically in its length, while optimistic values make the agent seek out
untried pairs. When a verifier scores groups of sampled responses, groups
that score alike carry no signal, and the policy's own sampling is its only
exploration.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_qlearning-exploration-schedule" name="ex_qlearning-exploration-schedule"></a>[code] **The exploration schedule.** ●● On a zero-initialized table,
   `epsilon_greedy` breaks every tie uniformly at random, and every reward
   of FrozenLake is nonnegative.
    1. Show that every entry of the table stays exactly zero until the
       first successful episode, and that until then every $\epsilon$
       produces the same behavior. What does this imply for the episode of
       the first success as a criterion for choosing $\epsilon$?
    1. After the first success, which entries are positive? Show that an
       entry, once positive, stays positive, and that the greedy rule,
       $\epsilon = 0$, never again tries the zero entries of a row that
       contains a positive entry. The coverage experiment of this section
       shows this rule trying about nine pairs in ten on the calm lake and
       learning to succeed there. Predict whether it also learns a good
       policy on slippery ice.
    1. The optional argument `epsilon` of `q_learning` is a function from
       the episode index to the exploration rate, such as those returned by
       `linear_schedule`. On the slippery lake, with the $4000$ episodes
       of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), run five seeds each with
       $\epsilon$ held at $0$, $0.1$, $0.5$ and $1$, and with the schedule
       `linear_schedule(1.0, 0.05, num_episodes // 2)` that `q_learning`
       uses in [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning). For each setting, report the mean
       training return, the success rate of the final greedy policy under
       `d2l.evaluate` over $1000$ episodes, the fraction of pairs tried, and
       $\max\_s |\max\_a \hat{Q}(s, a) - V^\ast(s)|$. Was your prediction right?
    1. Rank the settings by training return and by greedy success rate.
       Where do the two rankings disagree, and what explains the
       disagreement?

1. <a id="ex_qlearning-ucb-logarithmic-regret" name="ex_qlearning-ucb-logarithmic-regret"></a>**Logarithmic regret of UCB.** ●● With $\kappa = \sqrt{2}$, the rule
   [Eq. 14.4.2](#eq_ucb) is UCB1 of Auer et al. (2002),
   whose Theorem 1 bounds the expected regret after $t$ pulls of arms with
   rewards in $[0, 1]$ by
   $\displaystyle \sum\_{a:\\, \Delta\_a \gt  0} \frac{8 \ln t}{\Delta\_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum\_a \Delta\_a, \qquad \Delta\_a = \mu^\ast - \mu\_a.$
   Derive this bound. The tool is Hoeffding's inequality: the mean
   $\hat{\mu}\_n$ of $n$ independent rewards in $[0, 1]$ with mean $\mu$
   satisfies
   $\displaystyle P(\hat{\mu}\_n \geq \mu + h) \leq e^{-2 n h^2},$
   and likewise for the lower tail.
    1. Fix a suboptimal arm $a$ and let
       $n\_0 = \lceil 8 \ln t / \Delta\_a^2 \rceil$. Show that if arm $a$ is
       pulled at a step $u \leq t$ while $n(a) \geq n\_0$, then either the
       index of the best arm lies at or below $\mu^\ast$, or the empirical
       mean of arm $a$ exceeds $\mu\_a$ by more than its bonus.
    1. For fixed pull counts of both arms, bound the probability of each
       of the two events at step $u$ by $u^{-4}$. Take a union bound over
       the counts and sum over $u$ to show
       $\mathbb{E}[n(a)] \leq n\_0 + \pi^2/3$ after $t$ pulls.
    1. Combine part (b) with the regret decomposition [Eq. 14.4.1](#eq_regret)
       to obtain the theorem. Evaluate the bound for `arms` at $t = 2000$
       and compare it with the median regret near $200$ that the
       coefficient sweep of this section prints for $\kappa = \sqrt{2}$.
       Which step of the proof loses the most?
    1. Repeat the argument for a general coefficient $\kappa$. For which
       $\kappa$ does the sum over steps in part (b) still converge, and
       what does the answer say about the section's choice
       $\kappa = 0.5$? (The union bound over counts is loose; a peeling
       argument of (Bubeck & CesaBianchi, 2012) reaches every
       $\kappa \gt  1$.)

1. <a id="ex_exploration-thompson-posterior" name="ex_exploration-thompson-posterior"></a>**Thompson's posterior.** ● Thompson sampling draws each arm's mean
   from $\mathrm{Beta}(1 + w, 1 + n - w)$ after $w$ wins in $n$ pulls.
    1. Show that this is the posterior of a Bernoulli mean under the
       uniform prior on $[0, 1]$.
    1. Arm A has $3$ wins in $4$ pulls and arm B is untried. Show that
       Thompson sampling pulls B with probability $1/3$. More generally,
       show that against an untried arm it pulls the untried one with
       probability one minus the posterior mean of the other.
    1. Show that, given the data, Thompson sampling pulls each arm with
       the posterior probability that this arm has the largest mean.
    1. [code] Replace the uniform prior by $\mathrm{Beta}(1, 9)$, which
       expects arms to be bad, and by $\mathrm{Beta}(9, 1)$, which expects
       them to be good. How does the median regret after $2000$ pulls
       change? Which of the two priors acts like optimistic initialization,
       and why?

1. <a id="ex_exploration-long-horizons" name="ex_exploration-long-horizons"></a>[code] **Long horizons.** ●● `bandit_run` plays one run at a time.
    1. Write a version that plays many runs at once: keep `wins` and
       `count` as arrays of shape (runs, arms) and choose the arms of all
       runs in one step, for UCB and for Thompson sampling. Check that its
       medians at $2000$ pulls agree with those of this section up to the
       spread over runs.
    1. Run $200$ runs of UCB with $\kappa \in \\{0.15, 0.3, 0.5, \sqrt{2}\\}$
       and of Thompson sampling to $10^5$ pulls, and plot the median regret
       on logarithmic axes. Does $\kappa = \sqrt{2}$ catch up with
       $\kappa = 0.5$?
    1. For $\kappa = 0.15$, plot the mean regret as well as the median. Why
       do they grow at different rates, and which of the two describes the
       risk to a user who runs the rule once?

1. <a id="ex_exploration-deep-exploration" name="ex_exploration-deep-exploration"></a>[extended] **Deep exploration.** ●● Take the chain of this section:
   states $0, \ldots, N-1$, start in state $0$, action $0$ returns to state
   $0$, action $1$ advances one state, reaching state $N-1$ gives reward
   $1$ and terminates, and episodes are truncated after $2N$ steps.
    1. Show that the uniformly random policy succeeds in one episode with
       probability at most $2N \cdot 2^{-(N-1)}$, so that the expected
       number of episodes up to the first success is at least
       $2^{N-2}/N$, and compare the bound with the exact values that the
       chain cell prints. By part (a) of exercise
       [The exploration schedule](#ex_qlearning-exploration-schedule), $\epsilon$-greedy
       Q-learning from a zero table acts uniformly at random until its
       first success, so the bound holds for it whatever the value of
       $\epsilon$.
    1. Trace the first episodes of the optimistic greedy learner on the
       chain with $N = 4$: which entries does each episode lower? Use the
       pattern to argue that the number of episodes it needs grows at most
       polynomially in $N$.
    1. Move both learners to
       `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`, which
       truncates at $100$ steps. Compare the optimistic greedy learner
       with the zero-initialized learner under the schedule
       `linear_schedule(1.0, 0.05, num_episodes // 2)` at $4000$ and
       $20000$ episodes, five seeds each. Report the success rate of the
       greedy policy under `d2l.evaluate`, the environment steps used,
       and, as a reference, the success rate of the optimal policy
       computed by value iteration. Does optimism keep its advantage on a
       stochastic map, and what does it cost?

   The project takes a few minutes of CPU time.

1. <a id="ex_exploration-identical-groups" name="ex_exploration-identical-groups"></a>**Groups that teach nothing.** ● On a prompt that the policy answers
   correctly with probability $p$, a group of $K$ independent responses is
   identical with probability $(1 - p)^K + p^K$.
    1. For a fixed $K \geq 2$, which $p$ makes a mixed group most likely,
       and how likely is it then?
    1. For small $p$, show that the smallest $K$ for which a group is mixed
       with probability at least $1/2$ is about $\ln 2 / p$. Evaluate it
       for the reference policy of the verifier task, $p \approx 0.125$,
       and for $p = 0.01$.
    1. The prompts of a training set have success probabilities $p$
       spread uniformly over $[0, 1]$. What fraction of the groups of size
       $K = 8$ is identical, and which prompts produce them?
    1. On the two prompts of `VerifierTask` without a correct candidate,
       every group is identical for every $K$ and every sampling
       temperature. Name two changes, to the task or to the learner, that
       would let it learn on these prompts, and say what each needs that
       the verifier alone does not provide.

[Discussions](https://d2l.discourse.group/t/36871)

## Learning from Demonstrations <a id="sec_imitation" name="sec_imitation"></a>

Every model in the Basics part learned from labeled examples: an image and its class, a sentence and its next word. The previous section showed how much an agent loses when nobody supplies labels and it must find good actions by trying bad ones. Often someone can show us instead. Suppose we record what a skilled driver sees and does, the camera image at each moment and the steering angle chosen in response. Could we train a driving policy from these pairs the way we trained a classifier on Fashion-MNIST, with the image as the input and the steering angle as the label?

Dean Pomerleau built such a network at Carnegie Mellon in the late 1980s. His network ALVINN, with a single hidden layer, mapped road images to a steering direction and drove a van along a road (Pomerleau, 1989); a later version learned to drive in a few minutes by watching a person do it (Pomerleau, 1991). The method is now called *behavior cloning*. It needs neither a model of the environment nor a reward, only an expert whose choices can be recorded, and it is the most common way to learn from an expert today: fine-tuning a language model on curated responses is behavior cloning, with the text so far as the state and the next token as the action.

Pomerleau also saw its weakness. The driver kept the van in the middle of the lane, so the recordings contained no view of the roadside and no example of steering back. Once the network drifted, it saw images it had never been shown, and he had to synthesize shifted views of the road, labeled with the steering that would bring the van back. A classifier is tested on inputs like those it was trained on, but a policy chooses the inputs it sees next. This section measures what that costs on the lake, shows how the cost can grow with the length of the task, and changes the data so that the expert labels the states the learner reaches on its own.

<a id="imitation-learning-from-demonstrations" name="imitation-learning-from-demonstrations"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="imitation-learning-from-demonstrations-1" name="imitation-learning-from-demonstrations-1"></a>

```python
import gymnasium as gym
```

### Behavior Cloning <a id="behavior-cloning" name="behavior-cloning"></a>

A *demonstration* is a trajectory recorded from an expert. Behavior cloning keeps only the states the expert visited and the actions it took there; it uses no rewards and no transition model. On the lake, the expert is the optimal policy $\pi^\ast$ that value iteration computes in [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), so in this section $\pi^\ast$ names both the optimal policy and the expert. We use calm ice, where every command moves the agent in the intended direction. The expert then walks the same six-move path from the start to the goal in every episode, and its states form a narrow tube through the lake, like the middle of the lane in Pomerleau's recordings. Because the model of the lake is known, we can compute every success rate exactly and compare the learner with the expert without sampling noise.

#### The Reduction to Classification <a id="the-reduction-to-classification" name="the-reduction-to-classification"></a>

The cell below builds the calm lake as a `TabularMDP`, the arrays $P$ and $r$ with the discount $\gamma$ of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp), solves it with `d2l.value_iteration`, and reads the expert off `mdp.backup`, the Bellman operator applied to $V^\ast$, by taking the best action in each state. `demonstrations` rolls the expert in the environment and records only what it saw and what it did:

<a id="imitation-the-reduction-to-classification-1" name="imitation-the-reduction-to-classification-1"></a>

```python
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
pi_star = mdp.backup(V_star).argmax(axis=1)

def demonstrations(env, expert, num_episodes):
    """Roll the expert; record only what it saw and what it did."""
    states, actions = [], []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            states.append(s)
            actions.append(int(expert[s]))
            s, _, terminated, truncated, _ = env.step(actions[-1])
            done = terminated or truncated
    return np.array(states), np.array(actions)

demo_s, demo_a = demonstrations(env, pi_star, 3)
print(f'{demo_s.size} state-action pairs from 3 expert episodes, '
      f'covering states {np.unique(demo_s)}')
```

Three episodes give 18 labeled pairs, the same six pairs three times, because on calm ice every expert episode is the same: *down*, *down*, *right*, *down*, *right*, *right*. At states 0 and 9, *down* and *right* are equally short, and the tie goes to *down*. The expert never visits the frozen cells 1, 2, 3, 6 and 10.

Behavior cloning treats these pairs as [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax) treated images and labels: the state is the input, the expert's action is the class, and we fit a conditional distribution $\pi\_\theta(a \mid s)$ with parameters $\theta$ by maximizing the log-likelihood $\sum\_i \log \pi\_\theta(a\_i \mid s\_i)$, that is, by minimizing the cross-entropy. All we need is a policy with parameters and a way to take gradient steps on it.

#### The Policy Container <a id="the-policy-container" name="the-policy-container"></a>

`Policy` holds a network `policy` that maps a state to one score per action, so that $\pi\_\theta(\cdot \mid s)$ is the softmax of the scores at $s$, together with an Adam optimizer `opt_pi` for its parameters. `log_prob` returns $\log \pi\_\theta(a \mid s)$ for a batch of states and the actions taken there, the quantity that behavior cloning maximizes:

<a id="imitation-the-reduction-to-classification-2" name="imitation-the-reduction-to-classification-2"></a>

```python
class seeded:  #@save
    """In a `with seeded(seed):` block, PyTorch's CPU generator starts from
    seed; on exit it resumes its previous state, so the seed affects only
    the draws inside the block. seed=None draws from the global stream."""
    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        if self.seed is not None:
            self.state = torch.get_rng_state()
            torch.default_generator.manual_seed(self.seed)

    def __exit__(self, *exc):
        if self.seed is not None:
            torch.set_rng_state(self.state)

class Policy(nn.Module):  #@save
    """A policy network and its optimizer; pi(.|s) is the softmax of the
    network's outputs at s."""
    def __init__(self, policy, lr=1e-2):
        super().__init__()
        self.policy = policy
        self.opt_pi = torch.optim.Adam(policy.parameters(), lr=lr)

    def log_prob(self, obs, act):
        """log pi(a|s) for a batch of states and the actions taken there."""
        return torch.log_softmax(self.policy(obs), dim=-1) \
                    .gather(-1, act[:, None]).squeeze(-1)

    @classmethod
    def tabular(cls, num_states, num_actions, lr=0.1, seed=None):
        """One preference theta_{s,a} per state-action pair: an embedding."""
        with seeded(seed):
            policy = nn.Embedding(num_states, num_actions)
        nn.init.zeros_(policy.weight)
        return cls(policy, lr)
```

The `tabular` constructor is a softmax-regression model: an embedding table holds one preference $\theta\_{s,a}$ per state--action pair, an integer state indexes its row, and a softmax produces $\pi\_\theta(\cdot\mid s)$. Zero initialization makes the initial policy uniform.

The argument `seed` fixes the random initialization of the networks that
this and later constructors build. `seeded` starts PyTorch's CPU generator
from `seed` inside a `with` block and restores the generator's state
afterwards, so the seed affects no random draw outside the constructor.

The environment exchanges NumPy integers and arrays, so three methods convert at the boundary. `act` samples an action from $\pi\_\theta(\cdot \mid s)$ with a NumPy generator that the caller passes in, so all randomness that reaches the environment comes from one visible source. It follows the acting protocol of `d2l.evaluate` from [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), which averages the returns of sampled episodes. `act_greedy` returns the most probable action, and `log_prob_np` returns log-probabilities as a NumPy array:

<a id="imitation-the-reduction-to-classification-3" name="imitation-the-reduction-to-classification-3"></a>

```python
@d2l.add_to_class(Policy)  #@save
def act(self, obs, rng):
    """Sample an action; numpy in, int out, the acting protocol of evaluate."""
    with torch.inference_mode():
        probs = torch.softmax(self.policy(torch.as_tensor(obs)), -1).numpy()
    return int(rng.choice(len(probs), p=probs))

@d2l.add_to_class(Policy)  #@save
def act_greedy(self, obs, rng=None):
    """The most probable action; the same protocol as act."""
    with torch.inference_mode():
        return int(self.policy(torch.as_tensor(obs)).argmax())

@d2l.add_to_class(Policy)  #@save
def log_prob_np(self, obs, act):
    """log pi(a|s) for numpy batches of states and actions, as numpy."""
    with torch.inference_mode():
        return self.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act)).numpy()
```

The three methods run under `torch.inference_mode`, because nothing they compute is differentiated.

For a policy over a small set of states, `probs` reads the whole table $\pi\_\theta(a \mid s)$ off the learner as an array, for the exact computations of this chapter:

<a id="imitation-the-policy-container-1" name="imitation-the-policy-container-1"></a>

```python
@d2l.add_to_class(Policy)  #@save
def probs(self, num_states, num_actions):
    """pi(a|s) for every pair, as a (num_states, num_actions) numpy array."""
    s, a = np.divmod(np.arange(num_states * num_actions), num_actions)
    return np.exp(self.log_prob_np(s, a)).reshape(num_states, num_actions)
```

#### Fitting the Clone <a id="fitting-the-clone" name="fitting-the-clone"></a>

Fitting the clone is gradient ascent on $\frac{1}{n}\sum\_i w\_i \log \pi\_\theta(a\_i \mid s\_i)$ with every weight $w\_i$ equal to one. `policy_step` takes one optimizer step on this objective for a batch of states, actions and weights:

<a id="imitation-the-reduction-to-classification-5" name="imitation-the-reduction-to-classification-5"></a>

```python
def policy_step(ac, obs, act, weight):  #@save
    """One ascent step on (1/n) sum_t w_t log pi(a_t|s_t) over a batch of
    n states and actions; the weights w arrive as numpy, that is, as data."""
    w = torch.as_tensor(weight)
    loss = -(w * ac.log_prob(torch.as_tensor(obs),
                             torch.as_tensor(act))).mean()
    ac.opt_pi.zero_grad()
    loss.backward()
    ac.opt_pi.step()
    return loss.item()
```

The weights arrive as a NumPy array, that is, as data, and no gradient flows into them. For behavior cloning they are all one.

How long should the fit run? Trained to convergence, a table with one row per state would copy the six demonstrated actions exactly, and on calm ice the clone would then walk the expert's path every time. Real classifiers are not exact: inputs that look alike, limited capacity and noisy labels leave some error on the training distribution. To give the clone such an error, `clone` calls `policy_step` with unit weights until $\pi\_\theta$ disagrees with the demonstrated actions with probability at most $\varepsilon = 0.2$, averaged over the pairs. The stopping rule fixes $\varepsilon$, so every comparison in this section holds the fit error constant:

<a id="imitation-the-reduction-to-classification-4" name="imitation-the-reduction-to-classification-4"></a>

```python
def clone(mdp, states, actions, eps=0.2):
    """Behavior cloning: cross-entropy fit of pi(a|s) to the expert's
    choices (policy_step with every weight equal to one), stopped once pi
    disagrees with the demonstrated actions with probability at most eps."""
    learner = Policy.tabular(mdp.num_states, mdp.num_actions)
    weight = np.ones(len(states), np.float32)
    while 1 - np.exp(learner.log_prob_np(states, actions)).mean() > eps:
        policy_step(learner, states, actions, weight)
    return learner

bc = clone(mdp, demo_s, demo_a)
pi_bc = bc.probs(mdp.num_states, mdp.num_actions)
for s in (9, 10):
    print(f'clone pi(.|s={s}): {np.round(pi_bc[s], 3)}')
```

Fourteen Adam steps bring the disagreement to 0.182. Every demonstrated state appears equally often and receives the same gradient, so each of the six rows ends with probability 0.818 on the expert's action and 0.061 on each of the three others, as the row of state 9 shows. State 10 was never demonstrated. Its row receives no gradient and stays uniform, so there the clone disagrees with the expert three times in four. Repeating the data does not change the fit: the mean loss over three copies of six pairs is the mean over one copy, so a clone of one expert episode and a clone of a hundred are the same table.

### Distribution Shift <a id="subsec_il_distribution_shift" name="subsec_il_distribution_shift"></a>

#### Training and Deployment <a id="training-and-deployment" name="training-and-deployment"></a>

A classifier's guarantee refers to the distribution its training data came from. Behavior cloning trains on the states the expert visits and is deployed on the states its own actions produce. We deploy the clone in two ways: greedily, taking the most probable action, and by sampling from $\pi\_\theta$ with `act`, as a language model samples its next token.

Because the lake is known, the state distribution of a policy can be computed instead of sampled. Let $d^\pi\_t(s)$ be the probability that policy $\pi$ is in state $s$ after $t$ steps. It starts with all mass on the start state, and one step moves the mass through the policy and the kernel:

$$d^\pi\_{t+1}(s') = \sum\_{s} d^\pi\_t(s) \sum\_a \pi(a \mid s)\\, P(s' \mid s, a).$$

The mass in $s'$ at the next step is the mass that each state sends there under the actions the policy chooses. `visitation` carries out this recursion for the lake's 100-step time limit; the goal and the holes end an episode and keep their mass, so the mass at the goal after 100 steps is the probability of success. A Monte Carlo run of `d2l.evaluate` checks the exact number for the sampling clone:

<a id="imitation-what-the-reduction-quietly-assumes-1" name="imitation-what-the-reduction-quietly-assumes-1"></a>

```python
def visitation(mdp, pi, absorbing=None, T=100):
    """d_0, ..., d_T: the state distributions of the policy pi[s, a] from the
    start state, propagated exactly through P for FrozenLake's 100-step
    limit. Mass that enters an `absorbing` state stays there."""
    P_pi = np.einsum('sa,sat->st', pi, mdp.P)
    if absorbing is not None:
        P_pi[absorbing] = np.eye(mdp.num_states)[absorbing]
    d = [np.eye(mdp.num_states)[0]]
    for _ in range(T):
        d.append(d[-1] @ P_pi)
    return np.array(d)

desc = env.unwrapped.desc.ravel()
goal, holes = desc == b'G', desc == b'H'
expert = np.eye(mdp.num_actions)[pi_star]                # one-hot rows
greedy = np.eye(mdp.num_actions)[pi_bc.argmax(axis=1)]
for name, pi in [('expert', expert), ('greedy clone', greedy),
                 ('sampling clone', pi_bc)]:
    d_T = visitation(mdp, pi)[-1]
    print(f'{name:>14}: reaches the goal {d_T[goal].sum():.3f}, '
          f'falls into a hole {d_T[holes].sum():.3f}')
rate = d2l.evaluate(env, bc.act, num_episodes=1000,
                    rng=np.random.default_rng(0))
print(f'sampling clone, 1000 episodes of bc.act: reaches the goal {rate:.3f}')
```

The expert reaches the goal every time, and so does the greedy clone: the most probable action of each demonstrated row is the expert's, so the greedy clone walks the expert's path. The sampling clone reaches the goal in 66% of its episodes and falls into a hole in the rest; the 1,000 sampled episodes agree within their noise. Nothing on calm ice is random except the clone's own choices, so every step it takes off the path is one of its own wrong actions.

Is the classifier to blame? The next cell measures how often the clone disagrees with the expert on three sets of states: its training pairs, the states of 100 fresh expert episodes, and the states the clone visits itself, weighted by how often it visits them. It then clones 1, 10 and 100 expert episodes:

<a id="imitation-what-the-reduction-quietly-assumes-2" name="imitation-what-the-reduction-quietly-assumes-2"></a>

```python
disagree = 1 - pi_bc[np.arange(mdp.num_states), pi_star]   # per state
fresh_s, _ = demonstrations(env, pi_star, 100)
occupancy = (visitation(mdp, pi_bc)[:-1] * ~(goal | holes)).sum(axis=0)
print('disagreement with the expert')
print(f'  on the training pairs:        {disagree[demo_s].mean():.3f}')
print(f'  on 100 fresh expert episodes: {disagree[fresh_s].mean():.3f}')
print(f"  on the clone's own states:    "
      f'{occupancy @ disagree / occupancy.sum():.3f}')
for n in [1, 10, 100]:
    pi_n = clone(mdp, *demonstrations(env, pi_star, n)).probs(
        mdp.num_states, mdp.num_actions)
    print(f'clone of {n:>3} expert episodes: reaches the goal '
          f'{visitation(mdp, pi_n)[-1][goal].sum():.3f}')
```

On fresh expert episodes the clone errs as often as on its training pairs, 18% of the time, so there is no generalization gap: the demonstrations cover the expert's distribution. Here more expert data cannot help: it adds no new state, and every clone of the repeated six pairs is the same table, succeeding 66% of the time. On its own states the clone errs more often, 22% of the time, because some of them are cells where it has no data and disagrees with probability $3/4$. The states the policy is tested on have moved, and its own actions moved them. This is *distribution shift*. On a six-step task the shift is small, and [Decomposition of the Clone's Loss](#subsec_il_state_divergence) measures how much of the loss it causes.

#### Missing Coverage <a id="missing-coverage" name="missing-coverage"></a>

Missing coverage is a different failure. On slippery ice the expert itself slides, so the set of states it visits is random, and a few episodes can miss a state where the right action matters. The next cell builds the slippery lake and its optimal policy, draws 200 datasets of $n$ expert episodes for each $n$, and evaluates the greedy clone of each dataset exactly. That clone takes the expert's action at every demonstrated state; at every other state its row is uniform and the tie goes to action 0. The cell writes this table down directly instead of fitting 600 clones:

<a id="imitation-distribution-shift-between-training-and-deployment-1" name="imitation-distribution-shift-between-training-and-deployment-1"></a>

```python
ice = gym.make('FrozenLake-v1', is_slippery=True)
mdp_ice = d2l.TabularMDP.from_gym(ice, gamma)
V_ice = d2l.value_iteration(mdp_ice, num_iters=1000)[-1]
pi_ice = mdp_ice.backup(V_ice).argmax(axis=1)
one_hot = np.eye(mdp_ice.num_actions)
expert_ice = visitation(mdp_ice, one_hot[pi_ice])[-1][goal].sum()
ice.reset(seed=5)
print(f'share of 200 datasets whose greedy clone is below half the expert '
      f'({expert_ice:.3f}):')
for n in [1, 3, 10]:
    rates = []
    for _ in range(200):
        seen = np.isin(np.arange(mdp_ice.num_states),
                       demonstrations(ice, pi_ice, n)[0])
        # the greedy clone: the expert's action where it has data; elsewhere
        # its row is untouched and uniform, and the tie goes to action 0
        tab = np.where(seen, pi_ice, 0)
        rates.append(visitation(mdp_ice, one_hot[tab])[-1][goal].sum())
    failed = np.mean(np.array(rates) < expert_ice / 2)
    print(f'  expert episodes per dataset {n:>2}: {failed:.1%}')
```

With one episode, about one dataset in three gives a clone below half the expert's success rate; with three episodes, one or two in a hundred; with ten, none of the 200. Missing coverage disappears as expert data accumulate. Distribution shift does not, because the states the clone reaches through its own mistakes are states the expert never visits.

### Compounding Error <a id="compounding-error" name="compounding-error"></a>

#### Quadratic and Linear Error Growth <a id="subsec_il_error_bounds" name="subsec_il_error_bounds"></a>

The expert's path on the lake is six moves long. How does the cost of a per-step error grow when the task is longer? Supervised learning bounds the probability of an error at one decision. In a sequential task an early error changes all later states and can cost all later rewards. Demonstrations sample states from the expert's distributions $d^{\pi^\ast}\_t$, so behavior cloning controls the clone's error rate there and nowhere else.

**Proposition (compounding error).** Consider an episodic task of $T$ steps with rewards in $[0, 1]$ at every step, and a policy $\hat\pi$ that at every step $t$ disagrees with the expert with probability at most $\varepsilon$ when the state is drawn from the expert's distribution $d^{\pi^\ast}\_t$. (i) The expected return of $\hat\pi$ falls short of the expert's by at most $\varepsilon T(T+1)/2 \leq \varepsilon T^2$, and there are tasks in which the shortfall is of this order whenever $\varepsilon T \leq 1$. (ii) If instead $\hat\pi$ disagrees with probability at most $\varepsilon$ when the state is drawn from its own distribution $d^{\hat\pi}\_t$, and one wrong action followed by the expert's behavior costs at most $u$, the shortfall is at most $u \varepsilon T$ (Ross & Bagnell, 2010).

**Proof.** (i) Run $\hat\pi$ and the expert from the same start with the same environment randomness, so that their trajectories coincide until $\hat\pi$ first takes an action the expert would not take. The expert's state at step $t$ is drawn from $d^{\pi^\ast}\_t$, and the first disagreement can fall at step $t$ only if $\hat\pi$ disagrees at that state, which has probability at most $\varepsilon$. From then on $\hat\pi$ can lose at most the rewards of steps $t, \ldots, T$, which number $T-t+1$. Summing over $t$, the shortfall is at most $\sum\_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Let $\pi\_k$ follow $\hat\pi$ for the first $k$ steps and the expert afterwards, so that $\pi\_0$ is the expert and $\pi\_T$ is $\hat\pi$. Two consecutive hybrids $\pi\_{k-1}$ and $\pi\_k$ differ only in the action at step $k$, taken at a state drawn from $d^{\hat\pi}\_k$. That action disagrees with the expert with probability at most $\varepsilon$, and a disagreement followed by the expert's behavior costs at most $u$. The expert's return minus that of $\hat\pi$ is the sum of the $T$ differences between consecutive hybrids, hence at most $u \varepsilon T$. $\blacksquare$

The second part is the telescoping argument of Kakade & Langford (2002). If $\varepsilon$ is the average of the per-step error rates over the $T$ steps rather than their maximum, the sum in part (i) is still at most $\varepsilon T^2$. Part (i) charges a first mistake with everything that follows, because afterwards the policy is in states where nothing controls its error. Part (ii) moves the measurement of $\varepsilon$ to the policy's own states, and it is useful only when $u$ is small, that is, when the task allows recovery from a single wrong action. If one mistake is fatal, $u$ is as large as the remaining horizon and part (ii) gives order $\varepsilon T^2$ again.

The horizon of the lake is fixed, so we watch the growth with $T$ on a chain of $T$ steps instead. The expert moves right at every step and earns one per step. Two imitators disagree with it independently with probability $\varepsilon$ at every step. For the *cloned* imitator a mistake is permanent: it leaves the chain for states it was never shown and earns nothing afterwards, so it earns the reward of step $t$ with probability $(1-\varepsilon)^t$. The *recovering* imitator returns to the chain after one step, so a mistake costs exactly one reward, part (ii) with $u = 1$, and it earns the reward of step $t$ with probability $1-\varepsilon$. The cell computes the lost return exactly for $\varepsilon = 0.01$ and $T$ up to 64:

<a id="imitation-the-proposition" name="imitation-the-proposition"></a>

```python
eps, T_max = 0.01, 64
T = np.arange(1, T_max + 1)
# probability of earning the reward of step t: the cloned imitator only if
# it has agreed at every step up to t, the recovering one if it agrees at t
earn_bc = np.cumprod(np.full(T_max, 1 - eps))
earn_rec = np.full(T_max, 1 - eps)
gap_bc, gap_rec = T - earn_bc.cumsum(), T - earn_rec.cumsum()
d2l.plot([T] * 3, [gap_bc, eps * T * (T + 1) / 2, gap_rec],
         xlabel='horizon T', ylabel='return lost to the expert',
         legend=['cloned', '$\\varepsilon T(T+1)/2$',
                 'recovering ($=\\varepsilon T$)'],
         xscale='log', yscale='log', figsize=(5, 3.5))
print(f'lost return at T={T_max}: cloned {gap_bc[-1]:.2f} '
      f'(eps T(T+1)/2 = {eps * T_max * (T_max + 1) / 2:.2f}), '
      f'recovering {gap_rec[-1]:.2f} (eps T = {eps * T_max:.2f})')
```

On logarithmic axes the cloned imitator stays close to the quadratic reference $\varepsilon T(T+1)/2$, within 3% at $T = 10$ and 10% at $T = 30$, and falls gradually below it as $\varepsilon T$ grows, because a first mistake can happen only once: the first disagreement falls at step $t$ with probability $\varepsilon(1-\varepsilon)^{t-1}$, less than the $\varepsilon$ the bound charges. It never rises above the reference, as part (i) requires. The recovering imitator loses exactly $\varepsilon T$. At $T = 64$ the cloned imitator loses about 17 rewards and the recovering one 0.64, about 27 times less. Exercise [The chain in closed form](#ex_imitation-chain-closed-form) derives both curves in closed form.

#### Decomposition of the Clone's Loss <a id="subsec_il_state_divergence" name="subsec_il_state_divergence"></a>

Back on the lake, how much of the clone's 34-point loss comes from distribution shift? The clone can fail in two ways. It can fall into a hole straight from the expert's path, through a wrong action at one of the six states it was trained on; that is the error $\varepsilon$ on the expert's distribution, which only a better fit removes. Or it can leave the path for a cell where it has no data and fail from there; that is the shift. The next cell makes the cells off the path absorbing, so that `visitation` measures how often the clone leaves the path, and compares how often the episodes that stay on it and those that leave it reach the goal. Its last line evaluates a learner with the clone's 18% error at every cell, on the path and off it:

<a id="imitation-why-this-is-not-a-defect-of-the-fit" name="imitation-why-this-is-not-a-defect-of-the-fit"></a>

```python
path = np.isin(np.arange(mdp.num_states), demo_s)    # the expert's cells
off_path = ~path & ~(goal | holes)
d_T = visitation(mdp, pi_bc, absorbing=off_path)[-1]
left = d_T[off_path].sum()
stay_goal = d_T[goal].sum()
clone_goal = visitation(mdp, pi_bc)[-1][goal].sum()
print(f'the clone leaves the expert path in {left:.3f} of its episodes, '
      f'entering cells {np.flatnonzero(d_T * off_path)}')
print(f'it reaches the goal in {stay_goal / (1 - left):.3f} of the episodes '
      f'that stay on the path, {(clone_goal - stay_goal) / left:.3f} of '
      f'those that leave it')
# the clone's demonstrated rows, with their error, at every cell
p_agree = pi_bc[demo_s[0], demo_a[0]]
labeled = np.where(expert == 1, p_agree, (1 - p_agree) / 3)
print(f'a learner with the same error at every cell reaches the goal '
      f'{visitation(mdp, labeled)[-1][goal].sum():.3f}')
```

The clone leaves the path in 17% of its episodes, always through a wrong action at state 0 into cell 1, or at state 9 or 14 into cell 10 (Figure: Where this section's clone goes on the calm lake). Episodes that stay on the path reach the goal 72% of the time, and episodes that leave it 39% of the time. The loss splits accordingly. Of the 34 points, 24 are falls from the path itself ($0.828 \times 0.285$) and 10 are failures after leaving it ($0.172 \times 0.606$). A learner with the clone's error at every cell would reach the goal 73.5% of the time, so labels off the path can recover about 7.5 of the 34 points, less than the 10, because a labeled cell still errs 18% of the time. On this lake distribution shift accounts for about a fifth of the clone's loss. The rest is the 18% error itself, on the path and off it, which no change of data removes. On a longer path the clone leaves it far more often; exercise [DAgger on a longer path](#ex_imitation-dagger-s-budget) finds what that does to the two parts of the loss on the $8 \times 8$ lake.

![Where this section's clone goes on the calm lake. Blue arrows mark the expert's six-move path. Each cell shows the probability that the deployed clone, which samples its actions and disagrees with the expert with probability $\varepsilon = 0.18$ on the expert's states, enters the cell within the 100-step limit; darker cells are entered more often. The dashed arrows are the clone's exits from the path into cells where it has no data and acts uniformly: from 0 into 1, and from 9 or 14 into 10. The clone reaches the goal with probability $0.66$; the holes beside the path, 5 and 12, take most of the rest.](img/mdl-rl-compounding-error.svg)

<a id="fig_rl_compounding_error" name="fig_rl_compounding_error"></a>

### Interactive Data Collection <a id="interactive-data-collection" name="interactive-data-collection"></a>

#### Dataset Aggregation <a id="subsec_il_dagger" name="subsec_il_dagger"></a>

More demonstrations cannot fix the shift, because the expert never visits the cells where the clone goes wrong. The learner has to visit them, and the expert has to label them. *DAgger*, short for dataset aggregation, does this (Ross et al., 2011): it runs the current learner, asks the expert which action it would have taken at each state the learner visited, adds these pairs to the dataset, and refits (Figure: One round of DAgger). The model, the loss, the optimizer and the stopping rule stay as they are; only the data change.

![One round of DAgger. The learner chooses the states and the expert supplies the labels: the learner is run, the expert names the action it would take in each state the learner visited, and these pairs join the dataset on which the learner is refit. The first dataset is the expert's own demonstrations.](img/mdl-rl-dagger-loop.svg)

<a id="fig_rl_dagger_loop" name="fig_rl_dagger_loop"></a>

`relabel` rolls the learner with `act`, sampling as it does when deployed, and labels its states with the expert's actions:

<a id="imitation-dagger-collect-from-the-learner-relabel-with-the-expert" name="imitation-dagger-collect-from-the-learner-relabel-with-the-expert"></a>

```python
def relabel(env, expert, learner, num_episodes, rng):
    """Roll the learner, sampling its actions; label its states with the
    expert's actions."""
    visited = []
    for _ in range(num_episodes):
        s, done = env.reset()[0], False
        while not done:
            visited.append(s)
            s, _, terminated, truncated, _ = env.step(learner.act(s, rng))
            done = terminated or truncated
    visited = np.array(visited)
    return visited, expert[visited]
```

`dagger` starts from the three demonstrations, runs four rounds of ten learner episodes each, refits with `clone` after every round, and evaluates each learner exactly. `d2l.run_seeds` from [Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils) runs it for ten seeds and stacks the results:

<a id="imitation-dataset-aggregation-1" name="imitation-dataset-aggregation-1"></a>

```python
def dagger(seed, env, mdp, expert, demo_s, demo_a, num_rounds=4,
           num_episodes=10):
    """Yield (labels, distinct states, success) for behavior cloning and
    each DAgger round after it."""
    rng = np.random.default_rng(seed)
    goal = env.unwrapped.desc.ravel() == b'G'
    S, A = demo_s, demo_a                      # the aggregated dataset
    for k in range(num_rounds + 1):
        learner = clone(mdp, S, A)
        pi = learner.probs(mdp.num_states, mdp.num_actions)
        yield S.size, np.unique(S).size, visitation(mdp, pi)[-1][goal].sum()
        if k < num_rounds:            # the learner visits, the expert labels
            new_s, new_a = relabel(env, expert, learner, num_episodes, rng)
            S, A = np.concatenate([S, new_s]), np.concatenate([A, new_a])

runs = d2l.run_seeds(dagger, num_seeds=10, env=env, mdp=mdp, expert=pi_star,
                     demo_s=demo_s, demo_a=demo_a)   # (seed, round, quantity)
for k, (n, m, rate) in enumerate(np.median(runs, axis=0)):
    print(f'round {k}: {n:>3.0f} labels at {m:>2.0f} states, success '
          f'{rate:.3f} (seeds: {runs[:, k, 2].min():.3f} to '
          f'{runs[:, k, 2].max():.3f}; medians over 10 seeds)')
```

Round 0 is behavior cloning at 0.66. Each round adds about 65 labels, most of them at the six states of the path, and now and then a cell off it. Within four rounds, a few hundred labels, the median over ten seeds reaches 0.70 to 0.735, depending on which ten, at or near the 0.735 of a learner with the clone's error at every cell; on every seed the learner of the fourth round is above behavior cloning. Behavior cloning with any number of expert labels stays at 0.66. DAgger recovers the part of the loss that came from states off the path. The remaining gap to the expert is the 18% error of the fit itself, which DAgger does not touch. A learner lands on the 0.735 exactly, not approximately: Adam divides each parameter's step by the size of that parameter's own gradients, and the gradient of a labeled row is its label count times a factor common to all labeled rows, so every labeled row ends at the same 0.818 however often it was labeled. The learner is therefore fixed by which cells carry labels, and once every cell it reaches has one, it is the 0.735 learner.

The rounds need not improve monotonically. On some seeds a round lowers success slightly, to 0.649 at worst, and exercise [DAgger's guarantee](#ex_imitation-dagger-guarantee) finds the cause. The guarantee of Ross et al. (2011) concerns the best learner of the sequence, or one drawn from it at random, not the last one. It assumes many rounds of data collection, a no-regret learner trained on the accumulated dataset and, in the original analysis, a mixture of expert and learner actions during collection. It also needs the expert on call to label whatever states the learner reaches. Keeping the data of all earlier rounds prevents the fitted policy from depending only on its most recent trajectories.

#### Supervised Fine-Tuning as Behavior Cloning <a id="subsec_il_sft" name="subsec_il_sft"></a>

The token MDP of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) makes supervised fine-tuning of a language model an instance of behavior cloning. The state is the context, the prompt with the tokens written so far; the action is the next token; the transition appends it with probability one; and the curated responses are the expert's demonstrations. The cross-entropy of fine-tuning is the negative log-likelihood of behavior cloning, summed over the tokens of each response. The horizon $T$ is the length of the response, and $u$ is the cost of one wrong token if the model continues well afterwards: little for an unusual but harmless word, a lot for a wrong digit early in a calculation that every later step builds on. At deployment the model samples its own tokens and conditions on them, so its contexts drift from those of the curated responses as a response grows.

DAgger for a language model needs an expert who labels the model's own prefixes: for each context the student generated, which token should come next. People cannot do this for millions of prefixes, but a larger model can. On-policy distillation trains a student on its own samples, with the next-token distributions of a teacher model as the labels (Agarwal et al., 2024); it is DAgger with the teacher as the expert on call. Behavior cloning is also the standard first baseline in offline reinforcement learning, where only a fixed dataset is available, and [Section 15.7](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_offline) compares offline methods against it.

Behavior cloning turns an expert's recorded choices into a policy with nothing more than a classifier, and DAgger removes the part of its loss that comes from the learner's own states by changing the data alone. Both need an expert: one who demonstrates, and for DAgger one on call to label whatever the learner does. When no expert is available, two paths remain. If the rules of the environment are known and can be differentiated, good actions can be computed from them, and [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) does so for continuous states and actions. If the rules are unknown as well, the cloning update still applies once the weight $w\_i = 1$ is replaced by a number that says how well the action turned out. [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) derives that weight from the reward.

### Summary <a id="summary-5" name="summary-5"></a>

Behavior cloning fits a policy $\pi\_\theta(a \mid s)$ to an expert's state--action pairs by cross-entropy, as softmax regression, and needs neither a transition model nor a reward; each fitting step is a gradient step on log-probabilities with unit weights. The fit controls the policy's error on the expert's state distribution, but the deployed policy visits the states its own actions produce. A per-step error $\varepsilon$ on the expert's states can cost up to $\varepsilon T(T+1)/2$ of return over $T$ steps, while the same error on the policy's own states costs at most $u \varepsilon T$ when one mistake costs at most $u$. On the six-move path of the calm lake, more expert data cannot change the clone, and the shift to states the expert never visits accounts for about a fifth of its loss. DAgger labels the learner's own states with the expert's actions and recovers that part by changing only the data.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_imitation-chain-closed-form" name="ex_imitation-chain-closed-form"></a>**The chain in closed form.** In the chain experiment of
   [Quadratic and Linear Error Growth](#subsec_il_error_bounds), an imitator disagrees with the expert
   independently with probability $\varepsilon$ at each step
   $t = 1, \ldots, T$. The cloned imitator earns the reward of step $t$ only
   if it has agreed at every step up to $t$. The recovering imitator earns it
   whenever it agrees at step $t$.
    1. Derive in closed form the expected return $G(T)$ that the cloned
       imitator loses to the expert, and show that the recovering imitator
       loses $\varepsilon T$. Compare both with the values printed for
       $\varepsilon = 0.01$ and $T = 64$.
    1. Expand $G(T)$ to second order in $\varepsilon$. Show that the
       first-order term is the bound $\varepsilon T(T+1)/2$ of the
       proposition, and find the second-order term. What does its sign say
       about where the cloned curve lies relative to the reference? For
       $\varepsilon = 0.01$, up to which horizon is the first-order term
       within 10% of $G(T)$?
    1. How does $G(T)$ grow once $\varepsilon T \gg 1$, and which condition
       on $\varepsilon T$ does the quadratic regime therefore require?
       Compute the ratio of the two losses at $\varepsilon = 0.01$ and
       $T = 64$, the right end of the plot, and compare it with the ratio
       $(T+1)/2$ of the two references.

1. **Fine-tuning as behavior cloning.** [Supervised Fine-Tuning as Behavior Cloning](#subsec_il_sft) identifies
   supervised fine-tuning of a language model with behavior cloning: the
   context is the state, the next token is the action, and the curated
   responses are the demonstrations.
    1. The proposition of [Quadratic and Linear Error Growth](#subsec_il_error_bounds) assumes the same
       error rate $\varepsilon$ at every step. A fine-tuned model may err at
       a small constant rate along curated responses, yet at a rate that
       grows with the position along its own responses. Explain why, and say
       which part of the proposition then describes the model.
    1. Apart from their number, why are people a poor source of DAgger's
       labels for a language model? On-policy distillation labels each of the student's
       prefixes with the teacher's whole next-token distribution rather than
       with one token. Write down the resulting loss, and show that it
       reduces to the behavior-cloning loss when the teacher puts all its
       probability on one token.

1. <a id="ex_imitation-demonstrations-coverage" name="ex_imitation-demonstrations-coverage"></a>[code] **Demonstrations needed for coverage.** ● The coverage cell of
   [Distribution Shift](#subsec_il_distribution_shift) builds the slippery lake
   `mdp_ice` and its optimal policy `pi_ice`. The probability that a
   deterministic policy `pi` reaches the goal is the mass at the goal after
   `visitation(mdp_ice, one_hot[pi])`.
    1. For each nonterminal state $s$, compute the success probability of the
       policy that follows `pi_ice` except at $s$, where it takes action 0.
       Call $s$ critical if this deviation lowers the success probability to
       less than half that of `pi_ice`. Which states are critical?
    1. Let $q\_s$ be the probability that one expert episode visits $s$.
       Compute $q\_s$ exactly with the `absorbing` argument of `visitation`:
       make $s$ absorbing and read off the mass at $s$ after 100 steps. Which
       nonterminal state has $q\_s = 0$, and what does that imply for any
       amount of expert data? How probable is a dataset of three episodes
       that never visits state 13?
    1. Treating the critical states as independent, predict from their $q\_s$
       the probability that $n \in \\{1, 3, 10\\}$ expert episodes leave some
       critical state undemonstrated, and compare the prediction with the
       rates that the cell prints. Is the prediction too high or too low,
       and what does that say about visits to different critical states?

1. <a id="ex_imitation-dagger-s-budget" name="ex_imitation-dagger-s-budget"></a>[code] **DAgger on a longer path.** ● On the $4 \times 4$ calm lake,
   distribution shift accounts for about a fifth of the clone's loss. Repeat
   the experiment on the $8 \times 8$ calm lake,
   `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`, whose
   optimal path takes 14 moves: rebuild `env`, `mdp`, `pi_star`, `demo_s`
   and `demo_a`, and rerun the cells of this section.
    1. Compute the sampling clone's success probability, the probability
       that it leaves the expert's path, and the success probability of a
       learner with the clone's error at every cell. Which share of the
       clone's loss is incurred after it leaves the path, and which share
       can labels off the path recover? Why does the first grow with the
       length of the path while the second does not?
    1. Run DAgger for ten seeds and plot the success rate against the number
       of expert queries, next to behavior cloning on at least as many
       expert labels.
    1. A tabular policy needs at most one label per state. Count the distinct
       states that DAgger has labeled after each round, and estimate how many
       queries it would need if it asked the expert only at states without a
       label.

1. <a id="ex_imitation-dagger-guarantee" name="ex_imitation-dagger-guarantee"></a>**DAgger's guarantee.** ● In the analysis of
   Ross et al. (2011), the data-collecting policy $\pi\_i$ of
   iteration $i$ takes the expert's action with probability $\beta\_i$ at
   each step and the action of the current learner $\hat\pi\_i$ otherwise.
   The next learner $\hat\pi\_{i+1}$ minimizes the loss on the aggregated data
   of iterations $1, \ldots, i$, as refitting with `clone` does. Write
   $d\_\pi = \frac{1}{T}\sum\_{t=1}^T d^\pi\_t$ for the average state
   distribution of $\pi$, let $c(s, \pi) \in [0, c\_{\max}]$ be a
   classification loss of $\pi$ at $s$, such as
   $\mathbf{1}(\pi(s) \neq \pi^\ast(s))$, and set
   $c\_i(\pi) = \mathbb{E}\_{s \sim d\_{\pi\_i}}[c(s, \pi)]$.
    1. Show that $\\|d\_{\pi\_i} - d\_{\hat\pi\_i}\\|\_1 \leq 2\min(1, T\beta\_i)$.
    1. Let $\varepsilon\_N = \min\_\pi \frac{1}{N}\sum\_{i=1}^N c\_i(\pi)$ be
       the loss of the best policy in hindsight, and suppose that the
       learners have average regret at most $\delta\_N$:
       $\displaystyle \frac{1}{N}\sum\_{i=1}^N c\_i(\hat\pi\_i) - \varepsilon\_N \leq \delta\_N.$
       Show that some learner $\hat\pi\_j$ of the sequence satisfies
       $\displaystyle \mathbb{E}\_{s \sim d\_{\hat\pi\_j}}[c(s, \hat\pi\_j)] \leq \varepsilon\_N + \delta\_N + \frac{2c\_{\max}}{N}\sum\_{i=1}^N \min(1, T\beta\_i).$
       The proof of Theorem 4.1 of the paper derives this bound before it
       simplifies the last sum.
    1. The loop of [Dataset Aggregation](#subsec_il_dagger) uses $\beta\_1 = 1$ and
       $\beta\_i = 0$ for $i \geq 2$. Specialize the bound to this schedule
       and to the 0-1 loss, and combine it with part (ii) of the proposition
       in [Quadratic and Linear Error Growth](#subsec_il_error_bounds). How must $N$ grow with $T$ for the
       term that does not involve $\varepsilon\_N$ or $\delta\_N$ to stay
       bounded?
    1. On some seeds of the printed run, the learner of the first round is
       worse than behavior cloning. Show that labeling only state 1 lowers
       the exact success rate of the calm-lake clone, and explain the drop
       from the expert's action at state 1 and the learner's rows at states
       1 and 2 before and after the label. What would identifying the best
       learner of a sequence require?

1. **Rewards behind demonstrations.** ● The text learned from the expert's
   actions. *Inverse reinforcement learning* instead infers a reward under
   which the demonstrations are optimal and then plans with that reward.
    1. By the telescoping argument of [Reward Shaping and the Optimal Policy](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#subsec_vi_shaping), every
       potential-based shaping $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ of $r$ with $\Phi = 0$ at terminal states keeps
       the expert optimal. Show that the zero reward makes the expert optimal
       as well. What do the two facts imply about recovering $r$ from
       demonstrations?
    1. Maximum-entropy inverse reinforcement learning
       (Ziebart et al., 2008) models the trajectories of a
       deterministic episodic task with a fixed start state as
       $P\_\theta(\tau) \propto \exp\big(\sum\_t r\_\theta(s\_t, a\_t)\big)$ over
       the feasible trajectories, and fits $\theta$ by maximizing the
       likelihood of the demonstrations. Why does this criterion reject the
       zero reward for an expert that reaches the goal? Suppose every
       feasible trajectory ends at a terminal state. Why can the criterion
       then not distinguish $r$ from its shaping with $\gamma = 1$, and
       which step of your argument fails for trajectories cut by a time
       limit?

[Discussions](https://d2l.discourse.group/t/36796)

