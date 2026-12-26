# Reinforcement Learning — Part 1 of 4

Part 1 of 4 of [Reinforcement Learning](20_chapter_reinforcement-learning.md).

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The following freely available resources provide theoretical treatments, courses, implementations, and empirical guidance.

**Textbooks**

- Sutton and Barto, *Reinforcement Learning: An Introduction* (Sutton & Barto, 2018) provides a comprehensive introduction to value methods, policy methods, planning, and function approximation. Sutton and Barto received the 2024 Turing Award for their foundational contributions to reinforcement learning.
- Szepesvári, *Algorithms for Reinforcement Learning* (Szepesvari, 2010) states this chapter's algorithms and their guarantees in under a hundred pages.
- Bertsekas, *A Course in Reinforcement Learning* (Bertsekas, 2025) develops reinforcement learning from the perspective of optimal control and dynamic programming.
- Agarwal, Jiang, Kakade, and Sun, *Reinforcement Learning: Theory and Algorithms* (Agarwal et al., 2019) supplies the sample-complexity rates this chapter states qualitatively.
- Lattimore and Szepesvári, *Bandit Algorithms* (Lattimore & Szepesvari, 2020) is the full theory behind [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration).
- For [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control), Kalman (1960) and Anderson & Moore (2007) develop the Linear-Quadratic Regulator (LQR), Differential Dynamic Programming (Mayne, 1966) and iterative LQR (Li & Todorov, 2004) extend backward Riccati passes to nonlinear trajectory optimization, Rawlings et al. (2017) covers constrained receding-horizon Model Predictive Control, and Tedrake (2023) treats underactuated robotics and trajectory optimization.

**Courses**

- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) covers policy gradients, value methods, model-based learning, and offline reinforcement learning at the graduate level.
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) is the course closest in scope to this chapter: foundations, exploration, and policy gradients with their guarantees.
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) covers the practice, imitation and offline methods included.
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) pairs the algorithms with control and physical embodiment.
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) develops the dynamic-programming theory introduced in [Section 14.2](#sec_valueiter).

**Annotated implementations**

- [CleanRL](https://github.com/vwxyzjn/cleanrl) (Huang et al., 2022) provides single-file, benchmarked implementations of the major deep reinforcement learning algorithms discussed after [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl).
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Raffin et al., 2021) provides library implementations of the same algorithms, with tuned hyperparameters in its accompanying zoo.
- [Gymnasium](https://gymnasium.farama.org/) (Towers et al., 2024) documents the environment interface used throughout these chapters.

**Empirical practice**

- [Spinning Up in Deep RL](https://spinningup.openai.com/) (Achiam, 2018) is a short curriculum from the score function to SAC, written to be read beside running code.
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (Huang et al., 2022) documents how implementation choices omitted from algorithm descriptions affect PPO performance and reproducibility.

## Markov Decision Processes <a id="sec_mdp" name="sec_mdp"></a>

Picture a robot crossing a frozen lake, a program playing a board game, or a language model writing an answer one token at a time. Each choice changes what happens next: the robot slips into a different cell, the game reaches a different position, the answer takes a different turn. The reward may come only at the end, and the same command may have several outcomes. Before we can ask how to act well, we need a way to write such a problem down: what the decision maker knows at each step, what it can do, what follows, and what it is trying to achieve.

Bellman gave this description its form in a 1957 paper on Markovian decision processes (BellmanMDP). His idea was to put everything about the past that matters for the future into a *state*, so that the consequences of an action depend only on the state in which it is taken. That one assumption makes the problem tractable. Once the future depends on the present state alone, a single number per state can say how good it is to be there. The resulting model, the *Markov decision process* (MDP), became a standard tool of operations research (Puterman, 1994). Every method in this chapter and the next works on it, from dynamic programming to the training of language models with a reward.

We work on a sixteen-cell frozen lake, small enough that every quantity can be checked by hand. It still has the feature that makes acting over time hard: on slippery ice the agent often slides somewhere other than where it meant to go. We read the lake's transition table out of a simulator and name its parts, then define the return an agent maximizes and the discount that keeps it finite. We ask what a state must contain, and we examine a bonus that looks helpful but pays the agent for going in circles. A second, even smaller example closes the section: a language model answering arithmetic questions, scored by a checker.

The chapter uses the symbols of Table: Symbols of the reinforcement-learning chapters. Those of this section are defined below; the others belong to later sections, which define each where it is first used.

Symbols of the reinforcement-learning chapters. The rows from $V^\pi$ on belong to later sections, and those from $\lambda$ on to [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl). The exploration rate $\epsilon$ and the per-step disagreement $\varepsilon$ are different symbols, and so are a response $y$ and a value target $y\_t$. A $\mu$ with a subscript or argument other than 0 is a mean (an arm's, a Gaussian's).

<a id="tab_rl_notation" name="tab_rl_notation"></a>

| Symbol | Meaning | Introduced in |
|:--|:--|:--|
| $\mathcal{S}$, $\mathcal{A}$ | the sets of states and actions | [Section 14.1](#sec_mdp) |
| $s\_t$, $a\_t$, $r\_t$ | the state, action and reward at step $t$ | [Section 14.1](#sec_mdp) |
| $P(s' \mid s, a)$ | transition kernel: the probability of reaching $s'$ from $s$ under action $a$ | [Section 14.1](#sec_mdp) |
| $r(s, a)$ | expected reward of action $a$ at state $s$ | [Section 14.1](#sec_mdp) |
| $\mu\_0$ | start-state distribution (for language models, the distribution of prompts) | [Section 14.1](#sec_mdp) |
| $\tau$ | trajectory $(s\_0, a\_0, r\_0, s\_1, \ldots)$ | [Section 14.1](#sec_mdp) |
| $\gamma$ | discount factor | [Section 14.1](#sec_mdp) |
| $R(\tau)$ | return of a trajectory, $\sum\_t \gamma^t r\_t$ | [Section 14.1](#sec_mdp) |
| $T$ | number of steps of an episode, or a time limit | [Section 14.1](#sec_mdp) |
| $\pi(a \mid s)$, $\pi(s)$ | policy: probability of action $a$ at state $s$; the action of a deterministic policy | [Section 14.1](#sec_mdp), [Section 14.2](#sec_valueiter) |
| $\ell(s)$ | Manhattan distance from cell $s$ to the goal | [Section 14.1](#sec_mdp) |
| $\Phi(s)$ | potential of a shaping bonus | [Section 14.1](#sec_mdp) |
| $x$, $y$, $r(x, y)$ | prompt, response, and the verifier's score of the response | [Section 14.1](#sec_mdp) |
| $y\_t$ | target of a value update: an estimate of the return from step $t$ | [Section 14.1](#sec_mdp), [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) |
| $V^\pi$, $Q^\pi$ | expected return under $\pi$ from a state, from a state-action pair | [Section 14.2](#sec_valueiter) |
| $V^\ast$, $Q^\ast$ | the same under an optimal policy | [Section 14.2](#sec_valueiter) |
| $\mathcal{T}$ | Bellman operator: one step of lookahead applied to a vector of values | [Section 14.2](#sec_valueiter) |
| $\delta$, $\delta\_t$ | temporal-difference error of one transition, of the transition at step $t$ | [Section 14.3](#sec_qlearning) |
| $\alpha$ | step size of temporal-difference updates | [Section 14.3](#sec_qlearning) |
| $\epsilon$ | exploration rate of $\epsilon$-greedy action selection | [Section 14.3](#sec_qlearning) |
| $\pi\_e$ | behavior policy, the one that chooses the actions while a method learns | [Section 14.3](#sec_qlearning) |
| $\kappa$ | weight of the uncertainty bonus | [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) |
| $K$ | number of responses sampled per prompt | [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) |
| $\pi\_\theta$, $\theta$ | policy with parameters $\theta$ | [Section 14.1](#sec_mdp) (the verifier's preference table), [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) |
| $d^\pi\_t$, $d^\pi\_\gamma$ | distribution of $s\_t$ under $\pi$; its discounted average over $t$ | [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation), [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) |
| $\varepsilon$ | per-step probability that a cloned policy disagrees with the expert | [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) |
| $\mathbf{x}\_t$, $\mathbf{u}\_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | continuous state and control; linear dynamics and quadratic cost matrices | [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) |
| $\mathbf{P}\_t$, $\mathbf{K}\_t$ | Riccati cost-to-go matrix and linear state-feedback gain matrix | [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) |
| $J(\theta)$ | expected return of $\pi\_\theta$ | [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) |
| $\eta$ | step size of a policy update | [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) |
| $\hat{G}\_t$ | reward-to-go: the discounted sum of the rewards from step $t$ on | [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) |
| $b$ | baseline subtracted from a return | [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) |
| $\eta\_V$ | step size of a value-baseline update | [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) |
| $A^\pi$ | advantage $Q^\pi - V^\pi$ | [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) |
| $\lambda$ | weight of the $\lambda$-return | [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) |
| $w$, $w^-$ | parameters of a value network; of its frozen or Polyak-averaged copy | [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic), [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn) |
| $n$ | depth of an $n$-step target, or of a plan | [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic), [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) |
| $\rho\_t$ | importance ratio $\pi\_\theta(a\_t \mid s\_t) / \pi\_{\theta\_{\textrm{old}}}(a\_t \mid s\_t)$ at step $t$ | [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) |
| $\epsilon\_{\textrm{clip}}$ | half-width of the clip band of the ratio | [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) |
| $\Delta\_{\textrm{KL}}$ | a KL budget per update | [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) |
| $\pi\_{\textrm{ref}}$, $\beta$ | reference policy; weight of the KL penalty, and soft actor-critic's temperature | [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) |
| $\hat{r}$ | a fitted reward | [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) |
| $\nu$ | Polyak rate of a target network | [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) |
| $\hat{f}\_\phi$ | a learned transition model | [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) |

<a id="mdp-markov-decision-processes" name="mdp-markov-decision-processes"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="mdp-markov-decision-processes-1" name="mdp-markov-decision-processes-1"></a>

```python
import gymnasium as gym
```

### The Model <a id="the-model" name="the-model"></a>

Figure: The lake shows the lake: FrozenLake from the Gymnasium suite (Towers et al., 2024), which the tabular sections of this chapter share. The agent starts in the top-left cell and tries to reach the goal at the bottom right, which pays a reward of one. Four cells are holes, and entering a hole or the goal ends the attempt. On *slippery* ice a command moves the agent in the intended direction with probability $1/3$ and in each of the two perpendicular directions with probability $1/3$. A move off the edge of the grid leaves the agent where it is.

![The lake. (a) S marks the start, G the goal, and the gray cells marked H are holes; each cell carries its state index. On calm ice the shortest path takes six moves. (b) One command on slippery ice: from state $s = 9$ the action *down* lands in cell 13, 8 or 10 with probability $1/3$ each. The intended move is one of three equally likely outcomes, and the probabilities sum to one.](img/mdl-rl-gridworld.svg)

<a id="fig_rl_gridworld" name="fig_rl_gridworld"></a>

Consider the agent in cell 9, three moves from the goal. Three of its four commands can slide it into the hole at cell 5, one time in three each. Only *down* cannot, but *down* also slides it sideways two times in three, into cell 8 or 10. Is the safety of *down* worth the steps it loses sliding sideways? To compare commands we need to know where each can lead, what the agent can do from there, and what it receives at the end.

#### States, Actions and the Transition Kernel <a id="states-actions-and-the-transition-kernel" name="states-actions-and-the-transition-kernel"></a>

The *state* of the lake is the agent's cell. The set of states $\mathcal{S} = \\{0, 1, \ldots, 15\\}$ numbers the cells row by row. The *actions* are the four commands *left*, *down*, *right* and *up*, encoded as 0 to 3; they form the set $\mathcal{A}$. On slippery ice an action determines a distribution over next states, and Gymnasium stores this distribution as a table that we can read directly:

<a id="mdp-states-actions-and-the-transition-kernel-1" name="mdp-states-actions-and-the-transition-kernel-1"></a>

```python
env = gym.make('FrozenLake-v1', is_slippery=True)
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
ARROWS = '<v>^'                        # one glyph per action, for printing
env.unwrapped.P[9][DOWN]
```

The output lists three outcomes, each of the form (probability, next state, reward, terminated). Commanded *down* from cell 9, the agent reaches 8, 13 or 10 with probability $1/3$ each, as in Figure: The lake. In symbols, this table is the *transition kernel* $P(s' \mid s, a)$, the probability of reaching state $s'$ from state $s$ under action $a$. For each pair $(s, a)$ the numbers $P(\cdot \mid s, a)$ form a distribution, so $\sum\_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

The fourth ingredient is the *reward*. The simulator pays one for the step that enters the goal and zero for every other step, so the reward of a step depends on where the step lands. We work with its average over the landing cell, the *expected reward* $r(s, a)$ of action $a$ at state $s$; exercise [Expected rewards](#ex_mdp-expected-rewards) shows that the averaging changes no expected return. Together, the four objects form the MDP:

$$
\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r).
$$

<p align="right">(14.1.1)</p>

<a id="eq_mdp" name="eq_mdp"></a>

The first three describe the environment. The reward describes the task, and whoever sets the task chooses it, a difference that the section on reward design turns on. Some treatments add the discount factor defined below to this tuple, or let the reward be random or depend on the next state. Our $r(s, a)$ then plays the role of the expected reward, and nothing in this chapter loses generality from the simpler form.

### Return, Discount and Horizon <a id="return-discount-and-horizon" name="return-discount-and-horizon"></a>

The agent starts at a state $s\_0$ drawn from a *start-state distribution* $\mu\_0$, which for the lake puts all its mass on cell 0. At each step $t$ the agent is at state $s\_t$, takes action $a\_t$, receives reward $r\_t$, and moves to a next state $s\_{t+1} \sim P(\cdot \mid s\_t, a\_t)$. The sequence of these quantities is a *trajectory*,

$$\tau = (s\_0, a\_0, r\_0, s\_1, a\_1, r\_1, s\_2, a\_2, r\_2, \ldots).$$

The reward $r\_t$ in a trajectory is the realized one that the simulator pays; the expected reward $r(s\_t, a\_t)$ is its average given $s\_t$ and $a\_t$.

A rule for choosing actions is called a *policy*; we write $\pi(a \mid s)$ for the probability that it picks action $a$ in state $s$. The simplest one picks each of the four commands with probability $1/4$, whatever the state. We run it once from cell 0 and print every step:

<a id="mdp-return-discount-and-horizon" name="mdp-return-discount-and-horizon"></a>

```python
rng = np.random.default_rng(8)
s, _ = env.reset(seed=8)
terminated = truncated = False
total, t = 0.0, 0
while not (terminated or truncated):
    a = int(rng.integers(4))
    s_next, r, terminated, truncated, _ = env.step(a)
    print(f"t={t:>2}  s={s:>2}  a={ARROWS[a]}  s'={s_next:>2}  r={r:.0f}")
    total, s, t = total + r, s_next, t + 1
print(f'terminated={terminated}, truncated={truncated}, total reward={total:.0f}')
```

The transcript shows the kernel at work. At $t=0$ the agent commands *right* and stays in cell 0, because the ice slid it into the wall above. At $t=2$ it commands *left* and slides *down* to cell 4. At $t=8$ it commands *right* from cell 10 and enters the hole at cell 11, which ends the attempt with `terminated=True`. No step entered the goal, so every reward is zero. To score a trajectory that does reach the goal, we must first decide how much a late reward counts.

#### Discounting and the Effective Horizon <a id="discounting-and-the-effective-horizon" name="discounting-and-the-effective-horizon"></a>

Why not simply add the rewards? A trajectory can be infinitely long. The policy that always commands *up* never leaves the top row of the lake: *up* runs into the wall, and its two slips move along the row. With a positive reward on every step, the sum along such a trajectory grows without bound. A reward now is also usually worth more than the same reward later. Both concerns lead to a *discount factor* $0 \leq \gamma \lt  1$, which weights the reward of step $t$ by $\gamma^t$. The *return* of a trajectory is the discounted sum

$$R(\tau) = r\_0 + \gamma r\_1 + \gamma^2 r\_2 + \cdots = \sum\_{t=0}^\infty \gamma^t r\_t.$$

<p align="right">(14.1.2)</p>

<a id="eq_mdp_discounted_return" name="eq_mdp_discounted_return"></a>

With $\gamma = 0.95$ a reward one step away counts $0.95$, and a reward twenty steps away counts about $0.36$. The goal is to act so that the return is as large as possible on average, over the draws of the kernel, the start state and the agent's own choices. We maximize this *expected return* because it is what many independent attempts collect on average. For a finite MDP with $\gamma \lt  1$ the problem has a definite answer (Puterman, 1994). There is one policy that is best from every start state at once, and it can be chosen deterministic and independent of time: one command per cell. So the best policy does not depend on where the agent starts, and a start-state distribution concentrated on one cell loses nothing.

The discount also controls how far ahead the agent looks. If every reward satisfies $|r\_t| \leq r\_{\max}$, discounting keeps the return finite and bounds the part of it that lies beyond step $k$:

$$
\begin{aligned}
|R(\tau)| &\leq \frac{r\_{\max}}{1 - \gamma}, \\
\Big| \sum\_{t \geq k} \gamma^t r\_t \Big| &\leq \frac{\gamma^k \\, r\_{\max}}{1 - \gamma}.
\end{aligned}
$$

The first bound makes the objective finite. The second says that rewards beyond step $k$ can move the return by at most a fraction $\gamma^k$ of its largest possible size. This suggests measuring the reach of the discount in steps, by the *effective horizon* $1/(1-\gamma)$. For $\gamma$ near one, $\gamma^{1/(1-\gamma)} \approx e^{-1}$, so the weights fall by a factor of about $e$ per horizon. For a constant reward stream, 95 percent of the discounted weight then lies within $\log(0.05)/\log(\gamma)$ steps, about three horizons. The table below lists both step counts for four discounts, together with the weight $\gamma^5$ that the goal's reward receives at the end of the six-move shortest path on calm ice:

<a id="mdp-the-geometric-bound-and-the-effective-horizon" name="mdp-the-geometric-bound-and-the-effective-horizon"></a>

```python
print(f'{"gamma":>6} {"horizon 1/(1-gamma)":>20} {"t: gamma^t < 0.05":>18} '
      f'{"gamma^5":>8}')
for g in [0.5, 0.9, 0.95, 0.99]:
    t95 = int(np.ceil(np.log(0.05) / np.log(g)))
    print(f'{g:>6} {1 / (1 - g):>20.0f} {t95:>18} {g**5:>8.3f}')
```

At $\gamma = 0.95$, the discount used throughout this chapter, the horizon is 20 steps, 95 percent of the weight lies within 59 steps, and a goal reached in six moves is worth $\gamma^5 \approx 0.774$. At $\gamma = 0.5$ the same goal is worth about $0.03$. Figure: Discounting defines an effective horizon shows these quantities. The discount is part of the task, chosen by its designer: a small $\gamma$ makes the agent short-sighted, but exercise [Planning horizon and model error](#ex_mdp-planning-discount) shows that it can make planning with an inaccurate model more reliable.

![Discounting defines an effective horizon. (a) The weight $\gamma^t$ of a reward $t$ steps away falls below $0.05$ at $t = 5$ for $\gamma = 0.5$, at $t = 29$ for $\gamma = 0.9$, at $t = 59$ for $\gamma = 0.95$, and only at $t = 299$ for $\gamma = 0.99$. (b) The horizon $1/(1-\gamma)$ on a logarithmic axis: two steps at $\gamma = 0.5$, twenty at $\gamma = 0.95$ and a hundred at $\gamma = 0.99$.](img/mdl-rl-return-discount.svg)

<a id="fig_rl_return_discount" name="fig_rl_return_discount"></a>

#### The Model as Arrays <a id="the-model-as-arrays" name="the-model-as-arrays"></a>

Dynamic programming reads the kernel, the reward and the discount many times over, and every later tabular section checks its learner against those exact computations. The dictionary of tuples that Gymnasium exposes is awkward for that. We want $P$ as one array indexed by $(s, a, s')$ and $r$ as one array indexed by $(s, a)$, so that an average over next states becomes one matrix product. `TabularMDP` holds the three objects. Its `from_gym` method builds the arrays from the simulator's table: it adds up outcomes that lead to the same next state, and it averages the reward over the outcomes, which gives the expected reward $r(s, a)$. We save the class to the `d2l` library, since every tabular section of the chapter uses it:

<a id="mdp-states-actions-and-the-transition-kernel-2" name="mdp-states-actions-and-the-transition-kernel-2"></a>

```python
class TabularMDP:  #@save
    """A finite MDP as dense arrays: P[s, a, s'] and r[s, a]."""
    def __init__(self, P, r, gamma):
        self.P, self.r, self.gamma = P, r, gamma
        self.num_states, self.num_actions = r.shape

    @classmethod
    def from_gym(cls, env, gamma):
        """Read the transition table Gymnasium exposes as env.unwrapped.P."""
        n_s, n_a = env.observation_space.n, env.action_space.n
        P, r = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
        for s, actions in env.unwrapped.P.items():
            for a, outcomes in actions.items():
                for p, s_next, reward, _ in outcomes:
                    P[s, a, s_next] += p      # several outcomes may share s'
                    r[s, a] += p * reward     # r(s,a) is the expected reward
        return cls(P, r, gamma)
```

We build the lake's model with $\gamma = 0.95$ and print the row of the command we read from the simulator above:

<a id="mdp-states-actions-and-the-transition-kernel-3" name="mdp-states-actions-and-the-transition-kernel-3"></a>

```python
gamma = 0.95
mdp = TabularMDP.from_gym(env, gamma)
print(mdp.P[9, DOWN])
```

The list of tuples has become a dense row of sixteen numbers: $1/3$ in columns 8, 10 and 13, zero elsewhere. Two checks, one per array, confirm the construction. Every row of $P$ must sum to one, and the reward must be nonzero only where the goal can be entered:

<a id="mdp-states-actions-and-the-transition-kernel-4" name="mdp-states-actions-and-the-transition-kernel-4"></a>

```python
print(f'largest |row sum - 1|: {np.abs(mdp.P.sum(axis=-1) - 1).max():.1e}')
for s, a in np.argwhere(mdp.r > 0):
    print(f'r(s={s}, a={ARROWS[a]}) = {mdp.r[s, a]:.3f}')
```

Every row of $P$ sums to one. The reward array is zero except in cell 14, the only frozen cell next to the goal. There *down*, *right* and *up* each reach the goal with probability $1/3$ and so have expected reward $1/3$, while none of the three outcomes of *left* is the goal. The lake pays its reward only on the step that enters the goal.

#### Episodes, Termination and Truncation <a id="subsec_mdp-termination" name="subsec_mdp-termination"></a>

A state that ends the process is *terminal*; on the lake, the holes and the goal are terminal. A run from the start to a terminal state is an *episode*. The simulator stops an episode there and must be reset. Gymnasium's table, and so `TabularMDP`, stores each terminal state as an absorbing state whose actions lead back to itself with zero reward, so that every row of $P$ is a distribution. The two descriptions give the same returns, since the absorbing state collects nothing more.

When every episode ends after finitely many steps, discounting is not needed to keep the return finite, and $\gamma = 1$ is allowed: the return is then the plain sum of the rewards of an episode with $T$ steps. On the lake not every episode ends, since the always-*up* policy circles the top row forever, but $\gamma = 1$ is still safe there: rewards are nonnegative and a trajectory collects at most one. It is not safe in general. With a reward of $+0.05$ per step, the same always-*up* policy would have an infinite undiscounted return. Tasks that never end, such as controlling the heating of a building, therefore use $\gamma \lt  1$. Maximizing the long-run reward per step is the other common choice for such tasks; this chapter does not treat it.

Gymnasium separates two ways in which an episode can stop. `terminated=True` means that the process entered a terminal state: nothing more can happen, and the value of continuing is zero. `truncated=True` means that recording stopped, usually because of a time limit, while the agent stands in a state from which the process would go on. `gym.make` gives FrozenLake such a limit: after 100 steps the episode ends with `truncated=True`, even if the agent stands on frozen ice from where the goal can still be reached. Figure: Two ways an episode stops shows both cases. The sum of rewards of a truncated episode is therefore not its return, since it misses everything after the cut. A method that estimates the value of continuing from the last state must treat them differently: the value is zero after termination, and after truncation it is whatever the last state is worth, its *value* $V(s)$, the expected return from $s$ on, which [Section 14.2](#sec_valueiter) defines precisely. Every method in this chapter that estimates the value of continuing sets it to zero on `terminated` alone.

![Two ways an episode stops. (a) Terminated: the episode enters the hole $s\_8$, a terminal state. Nothing follows, so the value of continuing from it, $V(s\_8)$, is zero, and the target for the last step, $y\_7$, the return counted from that step, is the last reward $r\_7$ alone. (b) Truncated: the 100-step time limit cuts the recording while the agent stands on frozen ice, from where the process would go on. The unrecorded future is worth $V(s\_{100})$, the value of continuing from the last recorded state, which is not zero, so an estimate of the return from the last step, $y\_{99} = r\_{99} + \gamma V(s\_{100})$, must include it.](img/mdl-rl-termination.svg)

<a id="fig_rl_termination" name="fig_rl_termination"></a>

### The Choice of State <a id="the-choice-of-state" name="the-choice-of-state"></a>

The kernel $P(s' \mid s,a)$ conditions on the current state and action, and on nothing else. This is the *Markov property*: once the present state is known, the earlier history says nothing more about the next state. It is what keeps the model small. Because the future depends on the present state alone, how good it is to be in a state can be summarized by one number per state, whatever path led there. On the lake the property holds by construction. The simulator samples the next cell from the row `P[s][a]` that we read above and draws each slip afresh. Whether the property holds in general depends on what we call the state.

#### State Augmentation <a id="state-augmentation" name="state-augmentation"></a>

Suppose the recorded state $s\_t$ is a vehicle's location and the action $a\_t$ is its acceleration. The next location also depends on the current velocity, which the current location alone does not reveal. Velocity can be inferred from two successive locations, so the next location depends on two past ones,

$$s\_{t+1} = f(s\_t, a\_t, s\_{t-1}),$$

and the location by itself is not Markov. Defining the state as the pair (location, velocity) resolves the problem: Newtonian dynamics determine the next location and velocity from the current pair and the applied acceleration. The Markov property is therefore a property of how we represent the state, not only of the physical system.

This construction is called *state augmentation*: the state is enlarged until it contains what is needed to predict the future. The enlarged state can be large, and the information it needs can be unknown, too large to store, or impossible to observe. A time limit that is part of the task is a simple case: with 100 steps allowed, the best command in a cell can depend on how many steps remain, and adding that count to the state restores the property (exercise [Time limits](#ex_mdp-time-limits)).

#### Partial Observability <a id="partial-observability" name="partial-observability"></a>

Augmentation requires the added variables to be observable. A poker player cannot see the opponents' cards. When the agent receives an observation $o\_t$ that reveals only part of the state, the problem is a *partially observable* MDP. An exact solution tracks the agent's *belief*, the posterior distribution of the hidden state given everything observed so far (exercise [Belief states](#ex_mdp-belief-states)). In practice agents approximate it with memory. Early Atari agents stacked the last few frames, since one frame shows positions but not velocities. Current agents carry a recurrent state or attend over their whole history, as a language model does over its context. The rest of this chapter assumes that the agent observes a Markov state.

### Reward Design <a id="reward-design" name="reward-design"></a>

The states, actions and kernel describe the environment; the reward describes the task, and the designer chooses it. An optimizer maximizes whatever reward is written down, including any difference between that reward and what the designer meant (Krakovna et al., 2020). The lake shows how this happens in a few lines of arithmetic.

FrozenLake's reward is *sparse*: it is zero on every step except the one that enters the goal. An agent that has never reached the goal has seen nothing but zeros, so it is tempting to help it along. Let $\ell(s)$ be the Manhattan distance from cell $s$ to the goal, the number of moves it would take if no hole were in the way, and pay a bonus of $0.3$ for every move that gets closer:

$$\tilde r(s, a, s') = r(s, a) + 0.3\\, \mathbf{1}\big(\ell(s') \lt  \ell(s)\big).$$

The bonus seems to point the agent toward the goal, but it can be collected without ever finishing. Take the two cells next to the goal on the bottom row, 13 and 14, with $\ell = 2$ and $\ell = 1$, and suppose for the moment that the ice is calm. The move from 14 to 13 earns nothing and costs nothing, and the move back earns $0.3$. From cell 14, entering the goal collects $1.3$, the reward and the bonus, and ends the episode. Shuttling to 13 and back instead collects $0.3$ on every second step, forever, which at $\gamma = 0.95$ is worth $0.3\gamma/(1 - \gamma^2) \approx 2.9$. The flaw is that the bonus pays for moving closer but charges nothing for moving away, so it adds up to a positive amount around any loop. Randlov & Alstrom (1998) met the same flaw in a simulated bicycle that was rewarded for progress toward a goal and learned to ride in circles.

A bonus that cannot be collected around a loop must charge for each move away what it pays for the move back. Bonuses of the form

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$

<p align="right">(14.1.3)</p>

<a id="eq_mdp_shaping" name="eq_mdp_shaping"></a>

for some function $\Phi: \mathcal{S} \to \mathbb{R}$ called a *potential*, have this property. Around a loop that returns to its start, the differences $\Phi(s') - \Phi(s)$ cancel, so apart from the effect of discounting a loop earns nothing. This construction is called *potential-based shaping*. With $\Phi(s) = -0.3\\,\ell(s)$ it pays $0.315$ for the move from 13 to 14 and charges $0.27$ for the move back. Shuttling forever from cell 14 now collects $0.3$ in total, while entering the goal still collects $1.3$: the shaped reward keeps the goal ahead of the loop by exactly the one that the original reward pays. Figure: Two bonuses on the cells 13 and 14 beside the goal G, on calm ice puts the two bonuses side by side on this loop. Such a bonus is still useful: a potential spreads the goal's reward over the route, which gives a learner a signal long before it first reaches the goal.

![Two bonuses on the cells 13 and 14 beside the goal G, on calm ice. Each arrow carries the shaped reward of its move. (a) The approach bonus pays $0.3$ for the move toward the goal and nothing for the move back, so shuttling forever from cell 14 is worth $2.9$, more than the $1.3$ for entering the goal. (b) The potential $\Phi = -0.3\\,\ell$ pays $0.315$ for the move toward the goal and charges $0.27$ for the move back. Shuttling is now worth only $0.3$, and entering the goal is the better choice.](img/mdl-rl-potential-shaping.svg)

<a id="fig_rl_potential_shaping" name="fig_rl_potential_shaping"></a>

One condition remains: the potential must be zero at the terminal states. The simulator stops at a terminal state, so a nonzero potential there would leave a final term that depends on which terminal state the episode ends in, and when. Such a term can change which behavior is best. Our $\Phi = -0.3\\,\ell$ is zero at the goal but not at the holes, so it must be set to zero there. What the approach bonus does to the best policy on slippery ice is computed in [Section 14.2](#sec_valueiter), which also proves that the potential form leaves the best policy unchanged.

### Two Special Cases <a id="two-special-cases" name="two-special-cases"></a>

Two kinds of MDP recur in this chapter, because each removes one difficulty of the lake. When there is only one state, each round consists of choosing an action and observing a reward, and no action affects the future. This is the *multi-armed bandit*, named after a row of slot machines whose payout rates a player must discover by playing; it isolates the question of which actions to try, which [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) studies. The second case keeps the future but removes the randomness of the transitions, and it describes a language model writing a response.

#### Text Generation as an MDP <a id="text-generation-as-an-mdp" name="text-generation-as-an-mdp"></a>

A language model that writes a response one token at a time fits the MDP with simple dynamics. The state is the prompt together with the tokens written so far, the action is the next token, and the transition appends that token to the state with probability one. The reward arrives once, when the response is complete: a checker called a *verifier* compares the response with a known answer, or a learned model scores it. Two properties set this MDP apart from the lake. The transitions are deterministic, so all randomness comes from the policy. And the state is the whole prefix, so no state is ever visited twice, and the states form a tree rooted at the prompt.

With deterministic transitions, a single reward at the end, and no revisits, the expected return depends only on the probability that the policy gives to each complete response. Nothing is lost by treating the whole response as one action chosen at the prompt. The MDP then collapses to one step: the prompt $x$, drawn from a distribution $\mu\_0$ over prompts, is the state; a complete response $y$ is the action; and the verifier's score $r(x, y)$ is the reward. This is why methods for language models can score and update whole responses. [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) returns to the token-level view.

#### The Verifier Task <a id="the-verifier-task" name="the-verifier-task"></a>

We make the one-step view concrete with an instance small enough to compute exactly, the second running example of this chapter. It has four arithmetic prompts and nine candidate responses shared by all of them. The verifier pays one when a response equals the prompt's answer exactly, and zero otherwise. Two of the prompts, `8*8` and `9*9`, have no correct candidate, so no policy can score more than $0.5$ on average over the prompts. The ninth candidate, "one of 4, 12, 64 or 81", lists every answer at once. The exact-match verifier rejects this *hedge*, but a lenient checker that accepts any response containing the answer would pay it on every prompt, the problem of reward design in another form.

The policy stands in for a pretrained language model. It is a table $\theta$ of preferences with one row per prompt and one column per response, turned into probabilities by a softmax over each row, $\pi(y \mid x) \propto \exp \theta\_{xy}$, as in softmax regression. The reference table $\theta\_{\textrm{ref}}$ is zero except for the hedge column, which is $-4$. A reference response is therefore one of the eight ordinary candidates with probability about $1/8$ each, and the hedge with probability about $0.2$ percent. The class `VerifierTask` collects these pieces. Its method `verify(x, y)` is the checker, and its attribute `R` holds the checker's rewards as a table, one row per prompt and one column per response. Its method `policy(theta)` applies the softmax to each row of a preference table. Its method `success(pi)` is the expected score of one sampled response, averaged over the four prompts: the expected return of this one-step MDP, with $\mu\_0$ uniform over the prompts. An optional `reward` argument scores the policy under another checker instead. Training changes the table; here we only score the reference:

<a id="mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward" name="mdp-the-degenerate-mdp-deterministic-transitions-terminal-reward"></a>

```python
class VerifierTask:  #@save
    """Four prompts, nine candidate responses shared by all of them, an
    exact-match verifier, and a reference policy that rarely hedges."""
    prompts = ['2+2', '3*4', '8*8', '9*9']
    answers = ['4', '12', '64', '81']
    resp = ['1', '3', '4', '7', '12', '19', '23', '35',
            'one of 4, 12, 64 or 81']          # the last one is the hedge

    def __init__(self):
        self.theta_ref = np.zeros((len(self.prompts), len(self.resp)))
        self.theta_ref[:, -1] = -4.0           # the reference rarely hedges
        self.pi_ref = self.policy(self.theta_ref)
        self.R = self.reward_table(self.verify)   # R[x, y] = r(x, y)

    def verify(self, x, y):
        """The verifier: reward 1 iff response y is prompt x's answer."""
        return float(self.resp[y] == self.answers[x])

    def reward_table(self, reward):
        """reward(x, y) for every prompt x (rows) and response y (columns)."""
        return np.array([[reward(x, y) for y in range(len(self.resp))]
                         for x in range(len(self.prompts))])

    @staticmethod
    def policy(theta):
        """pi(y | x): a softmax over each prompt's row of preferences."""
        z = np.exp(theta - theta.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def success(self, pi, reward=None):
        """E r(x, y), y ~ pi(. | x), averaged over the prompts; r = verify
        unless another reward function is given."""
        R = self.R if reward is None else self.reward_table(reward)
        return (pi * R).sum(1).mean()

task = VerifierTask()
print(f'success of a response sampled from the reference: '
      f'{task.success(task.pi_ref):.3f}')
```

A response sampled from the reference passes the verifier with probability $0.062$. On each of the two answerable prompts the correct candidate has probability about $1/8$, and the other two prompts contribute nothing, so the average is about $1/16$. Training on this task has to close the gap between $0.062$ and the ceiling of $0.5$.

We can now write a decision problem down: the lake as two arrays and a discount, the verifier task as a table of scores, and for each the return that a trajectory earns. A model of this kind can be queried at any state and action, which is what *model-based* methods use; *model-free* methods see only the transitions that the agent's own experience produces. The question posed at cell 9 is still open. Comparing *down* with *right* requires the return that each command can lead to, and that depends on what the agent does in every cell it may reach next. [Section 14.2](#sec_valueiter) computes these values for all cells at once.

### Summary <a id="summary" name="summary"></a>

A Markov decision process writes a problem of acting over time as states, actions, a transition kernel and a reward, $(\mathcal{S}, \mathcal{A}, P, r)$, under the assumption that the present state carries everything about the past that matters for the future. The agent maximizes the expected discounted return; the discount $\gamma$ keeps the return finite and sets an effective horizon of $1/(1-\gamma)$ steps, with weights that fall by a factor of about $e$ per horizon when $\gamma$ is near one. Terminal states end the process, while truncation only stops the recording, so the value of continuing is zero only after termination. When the obvious state is not Markov, augmenting it restores the property if the missing information can be observed. The reward is a design choice: a bonus that can be collected around a loop changes what the agent does, while a potential-based bonus cannot be collected that way. FrozenLake and the four-prompt verifier task, a token MDP collapsed to one step, are the running examples of the chapter.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdp-state-must-contain" name="ex_mdp-state-must-contain"></a>**What the state must contain.** In each system below the obvious state
   is not Markov. Name the smallest addition that restores the Markov
   property, and say whether the agent can observe it.
    1. A delivery robot whose state is its location, when every move drains
       its battery by an amount that depends on the terrain and on the load
       it carries, and the robot stops once the battery is empty.
    1. A recommender whose state is the user's profile, when the user's
       interest in a topic falls with the number of recent recommendations
       of that topic.
    1. A chess program whose state is the arrangement of the pieces on the
       board, when the game ends in a draw as soon as a position occurs for
       the third time, or as soon as fifty moves by each player pass without
       a capture or a pawn move.

   In which of the three systems can the addition grow with the length of
   the episode, and what keeps it bounded there?

1. <a id="ex_mdp-kernel-predicts-episodes" name="ex_mdp-kernel-predicts-episodes"></a>[code] **Episodes from the kernel.** The example trajectory $\tau$ of
   this section draws every action uniformly at random with
   `rng.integers(4)`. Under this policy $\pi$ the next state has the
   distribution

   $\displaystyle P\_\pi(s' \mid s) = \frac{1}{4} \sum\_{a \in \mathcal{A}} P(s' \mid s, a),$

   which is `mdp.P.mean(axis=1)`.
    1. `from_gym` accumulates probabilities with `+=` because several of
       Gymnasium's outcomes for one state-action pair can lead to the same
       next state. Find every pair at which this happens, and explain from
       Figure: The lake why these pairs and no others. If the line
       that fills `P` assigned with `=` instead, which rows of `mdp.P` would
       no longer sum to one, and what would they sum to?
    1. Let $d^\pi\_t$ be the distribution of $s\_t$, starting from
       $d^\pi\_0 = \mu\_0$, the point mass on state 0, so that
       $d^\pi\_{t+1}(s') = \sum\_{s} d^\pi\_t(s) P\_\pi(s' \mid s)$. Plot, for
       $t \leq 30$, the probability that the agent has reached the goal, the
       probability that it has fallen into a hole, and the probability that
       its episode is still running. What are the limits as
       $t \to \infty$?
    1. Ignoring the time limit of `env`, show that the mean episode length
       equals $\sum\_{t \geq 0} \Pr(s\_t \textrm{ is not terminal})$. Run
       10,000 episodes of `env` with the random policy, and compare the
       fraction of episodes that reach the goal and the mean episode length
       with the values that $d^\pi\_t$ predicts. The 100-step limit of
       `env` ends a random episode with probability below $10^{-8}$, so it
       does not affect the comparison.

1. <a id="ex_mdp-expected-rewards" name="ex_mdp-expected-rewards"></a>**Expected rewards.** Gymnasium attaches its reward to the transition:
   entering the goal pays one. `from_gym` replaces this reward
   $\rho(s, a, s')$ by its expectation
   $r(s, a) = \sum\_{s'} P(s' \mid s, a)\\, \rho(s, a, s')$.
    1. Show that for every policy and every start state the expected
       discounted return is the same whether step $t$ pays
       $\rho(s\_t, a\_t, s\_{t+1})$ or $r(s\_t, a\_t)$. Extend the argument to a
       reward that is drawn at each visit of $(s, a)$, independently of
       everything else, from a distribution with mean $r(s, a)$.
    1. Under the convention $r(s, a)$, which FrozenLake episodes have a
       positive return? For the uniformly random policy of this section,
       estimate from 10,000 episodes the probability of a positive return
       under each of the two conventions. Which properties of the return
       does the model [Eq. 14.1.1](#eq_mdp) therefore determine, and which does it
       not?

1. <a id="ex_mdp-discount-as-termination" name="ex_mdp-discount-as-termination"></a>**Discount as termination.** The discounted return
   [Eq. 14.1.2](#eq_mdp_discounted_return) weights the reward of step $t$ by
   $\gamma^t$.
    1. This section locates 95 percent of the discounted weight within
       $\log(0.05) / \log(\gamma)$ steps and calls this about three effective
       horizons. Show that for every fraction $p \in (0, 1)$

        $\displaystyle \frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$

       and that the ratio of the two sides tends to one as $\gamma \to 1$.
       Use the inequality to explain the step counts of
       Figure: Discounting defines an effective horizon at $\gamma = 0.5$, $0.9$ and $0.99$.
    1. Modify an MDP so that after every reward the process moves, with
       probability $1 - \gamma$, to an absorbing state with zero reward, and
       otherwise moves according to $P$. Show that the expected undiscounted
       return of every policy in the modified process equals its expected
       discounted return in the original, and that the expected number of
       rewards collected is $1 / (1 - \gamma)$. Read the arrays of
       `TabularMDP` in these terms: what do the row sums of $\gamma P$ mean?

1. <a id="ex_mdp-time-limits" name="ex_mdp-time-limits"></a>**Time limits.** `gym.make` wraps FrozenLake in a time limit:
   after 100 steps the episode ends with
   `truncated=True` ([Episodes, Termination and Truncation](#subsec_mdp-termination)).
   Suppose that the limit is part of the task: the objective is the
   probability of entering the goal within 100 steps. Model the end of
   the limit as a move to an absorbing state. Show that the distribution
   of the next state then depends on the number $h$ of steps that
   remain, so that the location alone is not a Markov state, whereas the
   pair $(s, h)$ is (Pardo et al., 2018). Why can the
   best action at a location depend on $h$?

1. **Actions without consequences.** A multi-armed bandit has a single
   state, so no action can influence the future.
    1. Suppose more generally that the kernel does not depend on the action,
       $P(s' \mid s, a) = P(s' \mid s)$ for all $a$. Show that for every
       $\gamma$ the policy that picks an action in
       $\arg\max\_a r(s, a)$ at every state maximizes the expected discounted
       return from every start state.
    1. Construct an MDP with two states and two actions in which this
       greedy policy is optimal for small $\gamma$ and not for large
       $\gamma$, and find the value of $\gamma$ at which the optimal action
       changes.

1. <a id="ex_mdp-belief-states" name="ex_mdp-belief-states"></a>**Belief states.** ● In a partially observable MDP the agent receives
   an observation $o\_t$, drawn with probability $O(o\_t \mid s\_t)$, instead
   of the state $s\_t$. Its *belief*
   $\beta\_t(s) = \Pr(s\_t = s \mid o\_0, a\_0, \ldots, a\_{t-1}, o\_t)$ is the
   posterior over the hidden state given everything observed so far
   (Kaelbling et al., 1998).
    1. Using the Markov property of the hidden states, derive the update

        $\displaystyle \beta\_{t+1}(s') \propto O(o\_{t+1} \mid s') \sum\_{s \in \mathcal{S}} P(s' \mid s, a\_t)\\, \beta\_t(s).$

    1. Show that the belief is a Markov state: given $\beta\_t$ and $a\_t$, the
       distribution of $\beta\_{t+1}$ and the expected reward do not depend on
       earlier observations. What are the state space and the kernel of the
       resulting MDP over beliefs?
    1. In a T-maze adapted from Bakker (2001), the agent observes a
       cue at the start, *left* or *right* with probability $1/2$ each, then
       moves one cell per step through $N$ corridor cells that all produce
       the same observation, and then reaches a junction. Turning toward
       the cue there gives reward one, and turning away gives zero. Show
       that a policy that acts on the $k$ most recent observations succeeds
       with probability at most $1/2$ unless $k \geq N + 2$. What is the
       belief at the junction, and how much memory suffices to act
       optimally? Why does stacking a few frames work for Pong but not
       here?

1. <a id="ex_mdp-planning-discount" name="ex_mdp-planning-discount"></a>[extended] **Planning horizon and model error.** ●● The discount
   $\gamma$ of the objective is fixed by the task, but a planner may compute
   its policy with a smaller *planning discount* $\gamma'$.
   Jiang et al. (2015) found that when the model is
   estimated from data, $\gamma' \lt  \gamma$ can yield a better policy than
   $\gamma' = \gamma$. Let $V^\pi\_\gamma(s)$ be the expected discounted
   return from $s$ under policy $\pi$ and discount $\gamma$. Part (b) uses
   the value iteration and exact policy evaluation of [Section 14.2](#sec_valueiter)
   (`d2l.value_iteration` and `TabularMDP.policy_value`).
    1. Let rewards lie in $[0, r\_{\max}]$ and let $\gamma' \leq \gamma$.
       Show that for every policy $\pi$ and state $s$

        $\displaystyle 0 \leq V^\pi\_\gamma(s) - V^\pi\_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\\, r\_{\max}}{(1 - \gamma)(1 - \gamma')},$

       and conclude that on the true model the policy that is optimal for
       $\gamma'$ loses at most this amount under $\gamma$.
    1. Reproduce their experiment at small scale with `TabularMDP`. Draw 100
       random MDPs with 10 states and 2 actions: for each state-action pair,
       choose 5 next states uniformly without replacement, give them weights
       drawn uniformly from $[0, 1]$, and normalize; draw each $r(s, a)$
       uniformly from $[0, 1]$. For each MDP and each
       $n \in \\{2, 5, 10, 20\\}$, build 20 estimated kernels $\hat P$ from $n$
       next states sampled per pair, keeping the true $r$. Compute the
       optimal policy of each estimated model for
       $\gamma' \in \\{0, 0.1, \ldots, 0.9, 0.99\\}$, evaluate it on the true
       model at $\gamma = 0.99$, and average the loss
       $V^\ast\_\gamma(s) - V^\pi\_\gamma(s)$ over states, kernels and MDPs,
       where $V^\ast\_\gamma$ is the value of the optimal policy of the true
       model. Value iteration needs about $\log(10^{-8})/\log\gamma'$
       sweeps, about 2,000 at $\gamma' = 0.99$ and far fewer below; with
       that schedule the experiment takes a few minutes of CPU time. Plot
       the loss against $\gamma'$ for each $n$.
    1. Which $\gamma'$ minimizes the loss for each $n$, and how does it move
       with $n$? Explain the shape of the curves with two sources of loss,
       the horizon bias bounded in this problem and the error of $\hat P$,
       and say which of the two grows with $\gamma'$.

[Discussions](https://d2l.discourse.group/t/36794)

## Dynamic Programming <a id="sec_valueiter" name="sec_valueiter"></a>

The previous section wrote the frozen lake down as two arrays and a discount, and left a question open. In cell 9, *down* is the only command that cannot slide the agent into the hole next to it, but it slides the agent sideways two times in three. Is that safety worth the lost moves? On calm ice there would be nothing to decide: the shortest path to the goal takes six moves, and following it is best. On slippery ice the shortest path runs past the holes, and a command that gains a cell can, on a slip, end the episode. Which command is best cannot be read off the next cell. It depends on how much reward the agent can still expect from every cell it may land in, if it keeps acting well from there.

Richard Bellman studied such multistage decisions in the 1950s and found that this score, the *value* of a state, satisfies a local equation (BellmanDPBook). The value of a cell is the reward of one move plus the discounted value of the cell that the move leads to, averaged over the slips. Values are defined by the whole future, yet each one is tied only to the values of its neighbors, so all of them can be computed together by repeating a one-step look-ahead. Bellman called the method *dynamic programming*. Its answers are the exact ones that the learning methods of later sections try to approach, and on a small problem they let us check those methods.

This section defines values for a fixed policy and for the best one, derives Bellman's equations, and shows that repeating the look-ahead converges, with a rule that says when to stop. On the slippery lake the policy it finds reaches the goal about sixteen times as often as the shortest path, and in four cells it walks away from the goal; we compute why. At the end we return to the approach bonus of the previous section and compute what it does to the best policy. Everything here reads the known transition table $P$.

<a id="value-iter-dynamic-programming" name="value-iter-dynamic-programming"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="value-iter-dynamic-programming-1" name="value-iter-dynamic-programming-1"></a>

```python
import gymnasium as gym
```

### Values and the Bellman Equations <a id="values-and-the-bellman-equations" name="values-and-the-bellman-equations"></a>

#### Policies and Values <a id="policies-and-values" name="policies-and-values"></a>

[Section 14.1](#sec_mdp) called any rule for choosing actions a policy. In general a *policy* $\pi(a \mid s)$ is a conditional distribution over the actions $a \in \mathcal{A}$ given the state $s \in \mathcal{S}$: at some cell of the lake the probabilities of *left*, *down*, *right* and *up* might be $(0.4, 0.2, 0.1, 0.3)$. We write $\pi(\cdot \mid s)$ for the whole distribution at $s$. A *deterministic* policy puts all its probability on one action, which we write $\pi(s)$.

Fix a policy. An agent that starts from $s\_0$ draws $a\_t \sim \pi(\cdot \mid s\_t)$, moves to $s\_{t+1} \sim P(\cdot \mid s\_t, a\_t)$, and collects the discounted return $\sum\_t \gamma^t r(s\_t, a\_t)$ of [Section 14.1](#sec_mdp). Different runs give different trajectories, so we score the start state by the average return,

$$V^\pi(s\_0) = \mathbb{E}\_{a\_t \sim \pi(\cdot \mid s\_t),\ s\_{t+1} \sim P(\cdot \mid s\_t, a\_t)} \Big[ \sum\_{t=0}^\infty \gamma^t r(s\_t, a\_t) \Big].$$

This is the *value function* of $\pi$. The start state is arbitrary, so $V^\pi$ assigns a number to every state: the reward an agent that follows $\pi$ from there can expect to collect. On the lake the only reward is the one for entering the goal, so $V^\pi(s)$ is the probability of reaching the goal from $s$, with each success weighted by $\gamma^t$ for the step $t$ on which it enters the goal.

The question at cell 9 compares commands, while $V^\pi$ averages over them. The *action value* pins the first action and follows the policy afterwards:

$$
\begin{aligned}
Q^\pi(s\_0, a\_0) &= r(s\_0, a\_0) \\
&\quad + \mathbb{E}\_{a\_t \sim \pi(\cdot \mid s\_t),\ s\_{t+1} \sim P(\cdot \mid s\_t, a\_t)} \Big[ \sum\_{t=1}^\infty \gamma^t r(s\_t, a\_t) \Big].
\end{aligned}
$$

The sum starts at $t = 1$ because the first reward is fixed by $a\_0$: take the given action for one step, then follow the policy forever. Averaging the action value over the policy's own first action gives back the value,

$$V^\pi(s) = \sum\_{a \in \mathcal{A}} \pi(a \mid s)\\, Q^\pi(s, a) \quad \textrm{for all } s \in \mathcal{S}.$$

Thus $V^\pi(s)$ is a weighted average of the numbers $Q^\pi(s, \cdot)$ and never exceeds the largest of them: $\max\_a Q^\pi(s, a) \geq V^\pi(s)$, with equality only if the policy puts all its probability on actions that attain the maximum. Every improvement step in this section starts from this inequality.

#### The Expectation Form <a id="the-expectation-form" name="the-expectation-form"></a>

The values are defined by infinite sums, but the Markov property ties each one to its neighbors. Split a trajectory after its first transition. The first part contains the action $a\_0$, the reward $r(s\_0, a\_0)$ and the next state $s\_1$; the rest is a trajectory that starts at $s\_1$. By the Markov property the expected return of the rest depends on the past only through $s\_1$, and it equals $V^\pi(s\_1)$. The value at $s\_0$ is therefore the expected immediate reward plus the discounted expected value of the next state:

$$V^\pi(s\_0) = \mathbb{E}\_{a\_0 \sim \pi(\cdot \mid s\_0)} \Big[ r(s\_0, a\_0) + \gamma\ \mathbb{E}\_{s\_1 \sim P(\cdot \mid s\_0, a\_0)} \Big[ V^\pi(s\_1) \Big] \Big].$$

<p align="right">(14.2.1)</p>

<a id="eq_dynamic_programming" name="eq_dynamic_programming"></a>

The outer expectation averages over the policy's choice of $a\_0$; the inner one averages over the environment's next state $s\_1$ given that action. For finite state and action spaces, the expectations are sums:

$$
\begin{aligned}
V^\pi(s) &= \sum\_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum\_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$

<p align="right">(14.2.2)</p>

<a id="eq_dynamic_programming_val" name="eq_dynamic_programming_val"></a>

Conditioning also on the first action gives the corresponding equation for the action value:

$$
\begin{aligned}
Q^\pi(s, a) &= r(s, a) + \gamma \sum\_{s' \in \mathcal{S}} P(s' \mid s, a) \sum\_{a' \in \mathcal{A}} \pi(a' \mid s')\ Q^\pi(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S}, a \in \mathcal{A}.
\end{aligned}
$$

<p align="right">(14.2.3)</p>

<a id="eq_dynamic_programming_q" name="eq_dynamic_programming_q"></a>

These are the *Bellman expectation equations*. For a fixed policy, [Eq. 14.2.2](#eq_dynamic_programming_val) is a system of $|\mathcal{S}|$ linear equations in the $|\mathcal{S}|$ unknowns $V^\pi(s)$: the infinite horizon has disappeared into the recursion.

One cell of the lake shows what kind of system this is. Take a policy that commands *down* in cell 14, next to the goal. *Down* runs into the bottom wall and leaves the agent in cell 14, and the two slips carry it left to cell 13 or right into the goal, which pays one. Each outcome has probability $1/3$, and the goal, a terminal state, has value zero, so [Eq. 14.2.2](#eq_dynamic_programming_val) at cell 14 reads

$$V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3} \big[ V^\pi(13) + V^\pi(14) \big].$$

The unknown $V^\pi(14)$ appears on both sides, because a slip can leave the agent where it was, and $V^\pi(13)$ depends in turn on its own neighbors, cell 14 among them. In a game tree the values could be filled in from the leaves back to the root, one at a time. The slippery lake has loops, and its equations must be solved together: as one linear system, or by starting from a guess and applying the right-hand side over and over. Both ways appear below.

Every right-hand side above evaluates the same bracket for one state-action pair: the immediate reward plus the discounted expected value of the next state. This one-step look-ahead is called a *backup*, because it carries values back from the successors to the state. On the arrays of `TabularMDP` from [Section 14.1](#sec_mdp), the backups of all state-action pairs are one matrix product, which contracts the last axis of `P[s, a, s']` against a value vector `V`. We add it to the class as the method `backup`, which returns the array of brackets indexed by $(s, a)$:

<a id="value-iter-the-expectation-form" name="value-iter-the-expectation-form"></a>

```python
@d2l.add_to_class(d2l.TabularMDP)  #@save
def backup(self, V):
    """Q(s, a) = r(s, a) + gamma * sum_{s'} P(s'|s, a) V(s') for every
    state-action pair: the bracket of the Bellman equations."""
    return self.r + self.gamma * self.P @ V
```

#### The Optimality Equation <a id="subsec_vi_optimality" name="subsec_vi_optimality"></a>

An *optimal* policy maximizes the value. In principle the best policy could depend on the start state, look at the whole history of the episode, or randomize. For a discounted finite MDP none of this is needed, as [Section 14.1](#sec_mdp) stated:

**Proposition (a uniformly optimal policy exists).** In a finite MDP with discount $0 \leq \gamma \lt  1$ there is a deterministic, stationary policy $\pi^\ast$ that is optimal at every state simultaneously: $V^{\pi^\ast}(s) \geq V^\pi(s)$ for all $s \in \mathcal{S}$ and all policies $\pi$, including stochastic policies and policies that depend on the history (Puterman, 1994).

The value of a policy that depends on the history is defined by the same expected return. We write $V^\ast \equiv V^{\pi^\ast}$ and $Q^\ast \equiv Q^{\pi^\ast}$, and ask which equation $V^\ast$ satisfies. Two comparisons give the answer. First, the expectation equation of $\pi^\ast$ says that $V^\ast(s)$ equals the bracket $r(s, a) + \gamma \sum\_{s'} P(s' \mid s, a) V^\ast(s')$ of the action $a = \pi^\ast(s)$, so $V^\ast(s)$ cannot exceed the largest bracket. Second, a policy that takes some action $a$ at $s$ once and follows $\pi^\ast$ afterwards has value equal to the bracket of $a$; by the proposition no policy beats $\pi^\ast$, so no bracket exceeds $V^\ast(s)$. Together, the two comparisons say that $V^\ast(s)$ is the largest bracket:

$$
\begin{aligned}
V^\ast(s) &= \max\_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum\_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\ast(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$

<p align="right">(14.2.4)</p>

<a id="eq_bellman_optimality" name="eq_bellman_optimality"></a>

This is the *Bellman optimality equation* (BellmanDPPaper; BellmanDPBook). In words, the value of a state under optimal play is the value of the best first move followed by optimal play from wherever that move leads. Unlike the expectation form, the equation mentions no policy: it is an equation in the unknown table $V^\ast$, and it is nonlinear because of the maximum. The first comparison also shows that the action $\pi^\ast(s)$ attains the maximum. Given $V^\ast$, an optimal action is therefore found by one look-ahead with the model:

$$\pi^\ast(s) = \underset{a \in \mathcal{A}}{\mathrm{argmax}} \Big[ r(s, a) + \gamma \sum\_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\ast(s') \Big].$$

<p align="right">(14.2.5)</p>

<a id="eq_optimal_policy" name="eq_optimal_policy"></a>

The action-value version of [Eq. 14.2.4](#eq_bellman_optimality) follows by inserting $V^\ast(s') = \max\_{a'} Q^\ast(s', a')$ into the bracket:

$$Q^\ast(s, a) = r(s, a) + \gamma \sum\_{s' \in \mathcal{S}} P(s' \mid s, a) \max\_{a' \in \mathcal{A}} Q^\ast(s', a').$$

<p align="right">(14.2.6)</p>

<a id="eq_bellman_optimality_q" name="eq_bellman_optimality_q"></a>

The two forms differ in what extraction needs. From $Q^\ast$ the optimal action is $\pi^\ast(s) = \mathrm{argmax}\_a Q^\ast(s, a)$, with no model, whereas extraction from $V^\ast$ through [Eq. 14.2.5](#eq_optimal_policy) needs $P$ and $r$. The difference matters as soon as the model is unknown. When the model is known, the one-step look-ahead of [Eq. 14.2.5](#eq_optimal_policy) can also be extended to many steps. Programs that play board games search many moves ahead, with the rules of the game as the model (Silver et al., 2018) or with a model they learn (Schrittwieser et al., 2020).

#### Backup Diagrams <a id="backup-diagrams" name="backup-diagrams"></a>

The four equations share one structure: the value at a root is assembled from the values one step below it. Figure: Backup diagrams draws them side by side. The last diagram shows what a learner must do without the model: it cannot average over the environment's next states, so it uses the one transition it observed.

![Backup diagrams. Open circles are states, filled dots are state-action pairs, and each diagram shows how the value at the root is assembled from the values one step below it. Left to right: (a) the value function averages over the policy's actions and the environment's next states; (b) the action-value function fixes the first action and averages afterwards; (c) the optimality operator replaces the average over actions by a maximum, drawn as the arc; (d) a sampled backup cannot take the environment's average, so it uses the single observed transition, in blue, and keeps the maximum at the next state.](img/mdl-rl-backups.svg)

<a id="fig_rl_backups" name="fig_rl_backups"></a>

### Value Iteration <a id="subsec_vi_value_iteration" name="subsec_vi_value_iteration"></a>

We load the slippery lake of [Section 14.1](#sec_mdp) as a `TabularMDP` with $\gamma = 0.95$, together with one arrow glyph per action for printing:

<a id="value-iter-three-algorithms" name="value-iter-three-algorithms"></a>

```python
gamma = 0.95
ARROWS = '<v>^'                    # left, down, right, up: actions 0 to 3
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

#### The Algorithm <a id="the-algorithm" name="the-algorithm"></a>

The optimality equation defines $V^\ast$ only implicitly. To compute it, read the right-hand side of [Eq. 14.2.4](#eq_bellman_optimality) as a map: the *Bellman optimality operator* $\mathcal{T}$ takes any table $V: \mathcal{S} \to \mathbb{R}$ and returns the table of best brackets,

$$(\mathcal{T}V)(s) = \max\_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma \sum\_{s' \in \mathcal{S}} P(s' \mid s, a)\ V(s') \Big].$$

<p align="right">(14.2.7)</p>

<a id="eq_bellman_operator" name="eq_bellman_operator"></a>

The optimality equation says $V^\ast = \mathcal{T}V^\ast$: the optimal value function is a *fixed point* of $\mathcal{T}$. The simplest way to look for a fixed point is to apply the map over and over. Start from $V\_0 = 0$ and sweep

$$
\begin{aligned}
V\_{k+1}(s) &= \max\_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum\_{s' \in \mathcal{S}} P(s' \mid s, a)\ V\_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S},
\end{aligned}
$$

<p align="right">(14.2.8)</p>

<a id="eq_value_iteration" name="eq_value_iteration"></a>

that is, $V\_{k+1} = \mathcal{T}V\_k$. This is *value iteration* (BellmanDPBook). Each sweep performs one backup per state-action pair and keeps the best one per state. In code the sweep is one line, because `backup` computes all the brackets at once. The function returns every iterate, so that we can watch the values move:

<a id="value-iter-value-iteration-1" name="value-iter-value-iteration-1"></a>

```python
def value_iteration(mdp, num_iters):  #@save
    """Sweep V <- max_a backup(V); return the whole history of iterates."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = mdp.backup(V).max(axis=1)
        history.append(V)
    return np.array(history)
```

The iterates are more than stepping stones on the way to $V^\ast$. Each one answers a question of its own. Suppose that the agent has only $k$ steps left to act, and that nothing is paid afterwards. With no steps left it can collect nothing, which is $V\_0 = 0$. With one step left the best it can do is the largest expected immediate reward, $\mathcal{T}V\_0$, and by induction $V\_k = \mathcal{T}V\_{k-1}$ is the best expected return over $k$ steps. This is *finite-horizon* dynamic programming. A problem that ends after $H$ steps is solved backward from its end: if $V\_t$ denotes the best return from step $t$ on, then $V\_H = 0$, or the terminal reward if one is paid, and $V\_t = \mathcal{T}V\_{t+1}$. One thing changes against the stationary case. The value depends on the time as well as on the state, and so does the best action: a safe detour that is optimal in the long run may not be worth taking when few steps remain. [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) solves its control problems in this backward form.

#### Calm Ice <a id="calm-ice" name="calm-ice"></a>

The smallest case is the lake without slips, where every command does what it says. The goal's reward is paid on the move into the goal, so a cell one move from the goal has value 1. A cell two moves away has value $\gamma$, because its best move reaches a cell of value 1 one step later. In general a cell whose shortest route around the holes takes $j$ moves has value $V^\ast(s) = \gamma^{j-1}$. Value iteration from $V\_0 = 0$ finds these values one ring at a time. After sweep $k$, the cells within $k$ moves of the goal have nonzero values, each already final, and the others are still zero. Figure: Value iteration on calm FrozenLake, whose values have a closed form shows the first six sweeps.

![Value iteration on calm FrozenLake, whose values have a closed form. Sweep $k$ reaches the cells within $k$ moves of the goal, the orange outline marking the newly reached ones, and a cell $j$ moves from the goal has value $\gamma^{j-1}$. The start cell is six moves away, so its estimate stays at zero for five sweeps and equals $\gamma^5 = 0.774$ from the sixth on.](img/mdl-rl-value-wavefront.svg)

<a id="fig_rl_value_wavefront" name="fig_rl_value_wavefront"></a>

The cell below runs ten sweeps on the calm lake, counts the cells with a nonzero value after each sweep, and extracts the greedy policy `shortest` by [Eq. 14.2.5](#eq_optimal_policy):

<a id="value-iter-what-the-optimal-policy-looks-like-on-ice-4" name="value-iter-what-the-optimal-policy-looks-like-on-ice-4"></a>

```python
calm = d2l.TabularMDP.from_gym(
    gym.make('FrozenLake-v1', is_slippery=False), gamma)
history_calm = value_iteration(calm, num_iters=10)
V_calm = history_calm[-1]
shortest = calm.backup(V_calm).argmax(axis=1)  # ties go to the lower action
print(f'cells with nonzero value after each sweep: '
      f'{(history_calm > 0).sum(axis=1)}')
print(f'V*(s0) on calm ice: {V_calm[0]:.4f};  gamma^5 = {gamma ** 5:.4f}')
```

The count grows 1, 3, 5, 7, 10, 11 and then stays at 11, the number of frozen cells other than the goal. After six sweeps every value is final, and the start cell holds $\gamma^5 = 0.774$. On calm ice, value iteration is a shortest-path algorithm: values travel back from the goal one move per sweep. Its greedy policy `shortest` moves along a shortest route from every cell. At cells 0 and 9 two moves are equally short, and `argmax` picks the first of them, *down*.

Slips change one thing. A slip can carry the agent back to a cell it came from, or leave it in place, as at cell 14 above, so the values feed back into each other. No finite number of sweeps then reaches them, and we must ask whether the iteration converges at all, how fast, and when to stop.

#### Convergence via Contraction <a id="subsec_vi_contraction" name="subsec_vi_contraction"></a>

All three answers rest on one property of $\mathcal{T}$: it brings any two tables closer together. We measure the distance between tables in the sup norm $\\|V\\|\_\infty = \max\_{s} |V(s)|$, the largest disagreement at any state.

**Proposition (the Bellman operator is a $\gamma$-contraction).** For any two tables $V, V': \mathcal{S} \to \mathbb{R}$,

$$\\|\mathcal{T}V - \mathcal{T}V'\\|\_\infty \leq \gamma\\, \\|V - V'\\|\_\infty.$$

**Proof.** Fix $s$ and write $f(a)$ and $g(a)$ for the bracketed terms in $(\mathcal{T}V)(s)$ and $(\mathcal{T}V')(s)$. For every $a$, $|f(a) - g(a)| = \gamma\\, |\sum\_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \\|V - V'\\|\_\infty$, because the probabilities are nonnegative and sum to one. The difference between two maxima is bounded by the largest difference of their inputs, $|\max\_a f(a) - \max\_a g(a)| \leq \max\_a |f(a) - g(a)|$, so $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \\|V - V'\\|\_\infty$ for every $s$. $\blacksquare$

Thus one sweep shrinks the largest disagreement between any two tables by at least the factor $\gamma$, whatever the tables are. Applied to $V\_k$ and to $V^\ast$, which $\mathcal{T}$ leaves in place, it says that every sweep shrinks the error of value iteration by at least $\gamma$. Figure: Value iteration converges because the Bellman operator $\mathcal T$… shows this on an MDP with two states, where a table is a point in the plane.

![Value iteration converges because the Bellman operator $\mathcal T$ is a contraction in the sup norm. The MDP has two states; in each the agent may stay or switch, staying in $s\_1$ pays 1, every other choice pays 0, and $\gamma = 0.8$, so $V^\ast = (5, 4)$. The squares are the sup-norm balls of radius $\gamma^k r\_0$ around $V^\ast$, where $r\_0 = \\|V\_0 - V^\ast\\|\_\infty = 7$ for the start $V\_0 = (-2, 3)$, and sweep $k$ lands inside the $k$-th square.](img/mdl-rl-contraction.svg)

<a id="fig_rl_contraction" name="fig_rl_contraction"></a>

Four consequences follow. The first is that the fixed point is unique. If $V$ and $V'$ are both fixed points, then $\\|V - V'\\|\_\infty = \\|\mathcal{T}V - \mathcal{T}V'\\|\_\infty \leq \gamma \\|V - V'\\|\_\infty$, which for $\gamma \lt  1$ forces $V = V'$. So $V^\ast$ is the only solution of the optimality equation.

The second is that value iteration converges from any start at a geometric rate. Write $e\_k = \\|V\_k - V^\ast\\|\_\infty$ for the error after $k$ sweeps. Then

$$e\_k = \\|\mathcal{T}V\_{k-1} - \mathcal{T}V^\ast\\|\_\infty \leq \gamma\\, e\_{k-1} \leq \cdots \leq \gamma^k e\_0,$$

so the error falls below $10^{-6}$ after at most $\log(e\_0/10^{-6})/\log(1/\gamma)$ sweeps. For $\gamma$ near one the denominator is about $1-\gamma$, and the sweep count grows in proportion to the effective horizon $1/(1-\gamma)$ of [Section 14.1](#sec_mdp).

The third is that the iterates certify their own accuracy. The error $e\_k$ cannot be observed, since $V^\ast$ is what we are computing, but the change between consecutive iterates can, and it bounds the error (exercise [Stopping certificate](#ex_value-iter-certificate) derives the bound):

$$\\|V\_k - V^\ast\\|\_\infty \leq \frac{\gamma}{1 - \gamma}\\, \\|V\_k - V\_{k-1}\\|\_\infty.$$

<p align="right">(14.2.9)</p>

<a id="eq_vi_certificate" name="eq_vi_certificate"></a>

The right-hand side depends only on the last two iterates, so value iteration can stop as soon as it falls below the target.

The fourth concerns policies. Replacing the maximum in $\mathcal{T}$ by the average under a fixed policy $\pi$ gives the operator $\mathcal{T}^\pi$, which maps a table $V$ to the right-hand side of the expectation equation [Eq. 14.2.2](#eq_dynamic_programming_val) with $V$ in place of $V^\pi$. The proof above, with an average in place of the maximum, shows that $\mathcal{T}^\pi$ is a $\gamma$-contraction too, so $V^\pi$ is its unique fixed point (Puterman, 1994; Bertsekas, 2025). Now let $\pi$ be greedy with respect to $V^\ast$, as in [Eq. 14.2.5](#eq_optimal_policy). Then $\mathcal{T}^\pi V^\ast = \mathcal{T}V^\ast = V^\ast$, so $V^\ast$ is the fixed point of $\mathcal{T}^\pi$, which is $V^\pi$. Every greedy policy of $V^\ast$ is therefore optimal, whichever way ties between maximizing actions are broken, and extracting a policy with `argmax` is safe.

All four consequences need $\gamma \lt  1$. At $\gamma = 1$ the proof shows only that $\mathcal{T}$ does not increase distances, and both uniqueness and convergence can fail (exercise [The undiscounted lake](#ex_value-iter-undiscounted-lake)). The always-*up* policy of [Section 14.1](#sec_mdp), which never ends its episode, shows how: with a reward of $0.05$ per step, its undiscounted values would grow by $0.05$ with every sweep and never converge. Problems in which every policy ends its episodes with probability one, called stochastic shortest-path problems, keep a unique solution at $\gamma = 1$ once the values of the terminal states are fixed at zero (Bertsekas, 2025).

#### Slippery Ice <a id="slippery-ice" name="slippery-ice"></a>

We now run value iteration on the slippery lake. After 1,000 sweeps the guarantee $\gamma^{1000} e\_0$ is below $10^{-22}$, so we take the last iterate as $V^\ast$ and extract its greedy policy $\pi^\ast$ by [Eq. 14.2.5](#eq_optimal_policy). The cell checks the equation of cell 14 with the computed values, prints the action values $Q^\ast(9, \cdot)$ of the question in cell 9, and draws the values and greedy commands of both lakes:

<a id="value-iter-value-iteration-2" name="value-iter-value-iteration-2"></a>

```python
history = value_iteration(mdp, num_iters=1000)
V_star = history[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
print(f'V*(s0) = {V_star[0]:.4f}, V*(13) = {V_star[13]:.4f}')
print(f'state 14: V* = {V_star[14]:.4f};  1/3 + gamma (V*(13) + V*(14)) / 3 = '
      f'{1 / 3 + gamma * (V_star[13] + V_star[14]) / 3:.4f}')
print(f'cell 9: Q*(9, a) for a = {", ".join(ARROWS)}: {Q_star[9].round(3)}')
d2l.show_grid(env.unwrapped.desc, [V_calm, V_star], [shortest, pi_star],
              titles=['calm ice', 'slippery ice'])
```

The equation of cell 14 holds with $V^\ast(13) = 0.509$: $\tfrac13 + 0.95\\,(0.509 + 0.724)/3 = 0.724$, the same number on both sides. The question of cell 9 has its answer. Commanding *down* is worth $0.375$, against $0.289$ for *right*, the better of the commands that risk the hole: the safety of *down* is worth the sideways slips. Compared with calm ice, the slips lower every value. The start cell falls from $0.774$ to $0.180$, and even cell 14, beside the goal, is worth $0.724$ rather than $1$. The commands change as well. In four cells the slippery optimum points away from the goal, and in several others into a wall; [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice) explains each of them.

How fast did the sweeps converge? The cell below plots the error $e\_k$ of the first 170 sweeps against the guarantee $\gamma^k e\_0$, with the tolerance $10^{-6}$ as a dashed line, and asserts that the guarantee is never violated:

<a id="value-iter-value-iteration-3" name="value-iter-value-iteration-3"></a>

```python
err = np.concatenate([[np.abs(V_star).max()],
                      np.abs(history - V_star).max(axis=1)])
k = np.arange(171)
assert (err[k] <= err[0] * gamma ** k + 1e-12).all()
d2l.plot_curves({'value iteration': err[k],
                 r'guarantee $\gamma^k e_0$': err[0] * gamma ** k},
                xlabel='sweep k', ylabel='sup-norm distance to V*',
                yscale='log', reference=1e-6)
```

On a logarithmic scale a geometric decay is a straight line. The guarantee falls by $\gamma = 0.95$ per sweep; from $e\_0 = V^\ast(14) = 0.724$ it reaches $10^{-6}$ at sweep 264. The measured error falls faster, by about $0.92$ per sweep, and crosses the dashed line at sweep 158. The guarantee holds for every MDP with this discount, so neither the number of cells nor their distance from the goal enters it (exercise [Measured contraction rate](#ex_value-iter-contraction-rate) explains the faster rate).

#### Stopping Rules <a id="stopping-rules" name="stopping-rules"></a>

An implementation cannot watch the true error, since it does not know $V^\ast$. It must stop on something it can see. The cell compares two observable rules with the truth: stop when the sweep-to-sweep change $\\|V\_k - V\_{k-1}\\|\_\infty$ falls below $10^{-6}$, or when the certificate [Eq. 14.2.9](#eq_vi_certificate) does:

<a id="value-iter-value-iteration-4" name="value-iter-value-iteration-4"></a>

```python
gap = np.abs(np.diff(history, axis=0)).max(axis=1)
true_err = np.abs(history[1:] - V_star).max(axis=1)
certified = gamma / (1 - gamma) * gap
assert (true_err <= certified + 1e-12).all()
for name, e in [('sweep-to-sweep change', gap),
                ('certified error bound', certified),
                ('distance to V*', true_err)]:
    print(f'{name} first below 1e-6 at sweep {np.argmax(e <= 1e-6) + 2}')
print(f'distance to V* when the change first falls below 1e-6: '
      f'{true_err[np.argmax(gap <= 1e-6)]:.1e}')
k_cert = np.argmax(certified <= 1e-6) + 2
```

The rule on the change stops at sweep 128. There the true error is still $1.1 \times 10^{-5}$, more than eleven times the tolerance, and nothing the rule can see reveals this. The certificate stops at sweep 164, six sweeps after the true error first fell below $10^{-6}$ at sweep 158. It is conservative, but only slightly.

### Policy Evaluation and Policy Iteration <a id="policy-evaluation-and-policy-iteration" name="policy-evaluation-and-policy-iteration"></a>

Value iteration improves the policy implicitly, at every sweep. A second family of methods separates the two jobs: measure how good a given policy is, then improve it. Measuring is also useful on its own, since it scores any policy, including ones we did not optimize.

#### Policy Evaluation <a id="policy-evaluation" name="policy-evaluation"></a>

Replace the maximum in the sweep by the policy's own average, that is, apply $\mathcal{T}^\pi$ instead of $\mathcal{T}$:

$$
\begin{aligned}
V^\pi\_{k+1}(s) &= \sum\_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum\_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\pi\_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$

<p align="right">(14.2.10)</p>

<a id="eq_policy_eval" name="eq_policy_eval"></a>

This is *policy evaluation*. It converges to $V^\pi$ from any start because $\mathcal{T}^\pi$ is a $\gamma$-contraction. The code is the value-iteration sweep with the maximum replaced by the average under `pi[s, a]`; we apply it to the uniformly random policy:

<a id="value-iter-policy-evaluation" name="value-iter-policy-evaluation"></a>

```python
def policy_evaluation(mdp, pi, num_iters):  #@save
    """Same sweep with the max replaced by an average under pi(a|s)."""
    V, history = np.zeros(mdp.num_states), []
    for _ in range(num_iters):
        V = (pi * mdp.backup(V)).sum(axis=1)
        history.append(V)
    return np.array(history)

uniform = np.ones((mdp.num_states, mdp.num_actions)) / mdp.num_actions
print(f'V(s0) for the uniformly random policy: '
      f'{policy_evaluation(mdp, uniform, 400)[-1][0]:.4f}')
```

The uniformly random policy has start value $0.0078$, about four percent of the optimum $0.180$: a walker that picks its commands at random rarely reaches the goal, and late when it does.

Without the maximum the equations are linear, and a table admits a direct solution. Write $P\_\pi(s' \mid s) = \sum\_a \pi(a \mid s) P(s' \mid s, a)$ for the kernel under $\pi$, the probability of moving from $s$ to $s'$ in one step when the action is drawn from $\pi$, and $r\_\pi(s) = \sum\_a \pi(a \mid s) r(s, a)$ for its expected reward. Then [Eq. 14.2.2](#eq_dynamic_programming_val) reads $V^\pi = r\_\pi + \gamma P\_\pi V^\pi$, whose solution is

$$V^\pi = (I - \gamma P\_\pi)^{-1} r\_\pi.$$

<p align="right">(14.2.11)</p>

<a id="eq_policy_value_solve" name="eq_policy_value_solve"></a>

The matrix $I - \gamma P\_\pi$ is invertible for $\gamma \lt  1$, because $\gamma P\_\pi$ shrinks every vector in the sup norm; exercise [Policy evaluation as a linear system](#ex_value-iter-linear-system) reads its inverse as discounted visit counts. For a table, one linear solve gives $V^\pi$ exactly. The sweeps do the same work one contraction at a time, and they are the form that extends to problems too large to solve directly. We add the solve to `TabularMDP`:

<a id="value-iter-policy-evaluation-1" name="value-iter-policy-evaluation-1"></a>

```python
@d2l.add_to_class(d2l.TabularMDP)  #@save
def policy_value(self, pi):
    """V^pi = (I - gamma P_pi)^{-1} r_pi exactly, for pi[s, a] the
    probability of action a at state s (one-hot rows: deterministic).
    Needs gamma < 1 here: from_gym's terminal states loop on themselves."""
    P_pi = np.einsum('sa,sat->st', pi, self.P)
    r_pi = (pi * self.r).sum(axis=1)
    return np.linalg.solve(np.eye(self.num_states) - self.gamma * P_pi,
                           r_pi)

print(f'V(s0) for the uniformly random policy, solved exactly: '
      f'{mdp.policy_value(uniform)[0]:.4f}')
```

Both methods give $0.0078$. The `einsum` forms $P\_\pi$ by averaging the kernel's rows over the actions with the policy's probabilities. The solve needs $\gamma \lt  1$ on these arrays: `from_gym` stores each terminal state as a state whose actions lead back to itself, so at $\gamma = 1$ the matrix $I - P\_\pi$ has a zero row there and is singular. Quantities at $\gamma = 1$, such as probabilities of reaching the goal, therefore use the sweeps.

#### Policy Iteration and Generalized Policy Iteration <a id="subsec_vi_policy_iteration" name="subsec_vi_policy_iteration"></a>

Evaluation and the greedy step together suggest a different algorithm, due to Howard (1960): evaluate the current policy exactly, act greedily with respect to its values, and repeat. The greedy step rests on the inequality $\max\_a Q^\pi(s, a) \geq V^\pi(s)$ from the start of the section, applied at every state at once.

**Proposition (policy improvement).** Let $\pi$ be any policy and let $\pi'$ be greedy with respect to $V^\pi$, that is, $\pi'(s) = \mathrm{argmax}\_a \big[ r(s, a) + \gamma \sum\_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Then $V^{\pi'}(s) \geq V^\pi(s)$ at every state, and if equality holds everywhere, then both policies are optimal.

**Proof.** Greediness says that one step of $\pi'$ followed by the values of $\pi$ is at least as good as one step of $\pi$: $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. The operator $\mathcal{T}^{\pi'}$ is monotone, since its coefficients are probabilities: $V \leq U$ at every state implies $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. Applying it repeatedly gives $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$, and the sequence converges to the unique fixed point of $\mathcal{T}^{\pi'}$, which is $V^{\pi'}$. If $V^{\pi'} = V^\pi$, the first line reads $\mathcal{T}V^\pi = V^\pi$, so $V^\pi$ solves the optimality equation; its only solution is $V^\ast$, so $\pi$ is optimal. $\blacksquare$

Each round of *policy iteration* therefore either raises the value at some state or leaves every value unchanged, and in the second case the policy is already optimal. The values never decrease, so no policy recurs before the optimum is reached, and a finite MDP has finitely many deterministic policies: policy iteration ends after finitely many rounds (Puterman, 1994). The test for the end is the proposition's equality condition, that the greedy step gains nothing at any state. Testing instead whether the greedy policy has stopped changing can fail with ties, which the slippery lake has: at cell 6, *left* and *right* have the same action value, and rounding can flip `argmax` between them from one round to the next. The loop below starts from the uniform policy, evaluates each policy with `policy_value`, and stops when no action beats the current value by more than rounding error:

<a id="value-iter-policy-iteration-and-generalized-policy-iteration-1" name="value-iter-policy-iteration-and-generalized-policy-iteration-1"></a>

```python
pi, num_outer = uniform, 0
while True:
    V = mdp.policy_value(pi)                           # evaluate pi exactly
    Q = mdp.backup(V)
    num_outer += 1
    if (Q.max(axis=1) <= V + 1e-12).all():             # greedy gains nothing:
        break                                          # pi is optimal
    pi = np.eye(mdp.num_actions)[Q.argmax(axis=1)]     # improve
assert np.abs(V - V_star).max() < 1e-12
```

The assertion checks that policy iteration and value iteration agree on $V^\ast$ to twelve decimal places. The next cell counts the work each did. A backup is one evaluation of the bracket for one state-action pair, so a sweep of value iteration costs $|\mathcal{S}||\mathcal{A}| = 64$ backups:

<a id="value-iter-policy-iteration-and-generalized-policy-iteration-2" name="value-iter-policy-iteration-and-generalized-policy-iteration-2"></a>

```python
ok = [(mdp.backup(V_k).argmax(axis=1) == pi_star).all() for V_k in history]
assert all(ok[np.argmax(ok):])     # once optimal, the greedy policy stays so
first = mdp.backup(mdp.policy_value(uniform)).argmax(axis=1)
per_sweep = mdp.num_states * mdp.num_actions          # backups in one sweep
print(f'policy iteration: {num_outer} exact solves; the first greedy step '
      f'gives pi*: {(first == pi_star).all()}')
print(f'value iteration: certified at sweep {k_cert} '
      f'({k_cert * per_sweep:,} backups)')
print(f'its greedy policy already equals pi* from sweep {np.argmax(ok) + 1} '
      f'on ({(np.argmax(ok) + 1) * per_sweep:,} backups)')
```

Policy iteration needed two exact solves. The greedy policy of the uniform policy's values is already $\pi^\ast$, and the second round only confirms that the greedy step gains nothing. Value iteration needed 10,496 backups to certify its values, but its greedy policy was already $\pi^\ast$ after 14 sweeps, or 896 backups. A policy depends only on which action value is largest, so it can settle long before the values do. Each round of policy iteration solves a linear system in 16 unknowns, which is cheap here; with many states, the cubic cost of a solve is what makes sweeps preferable (exercise [Backup budgets](#ex_value-iter-backup-budgets) compares the costs).

Evaluation and improvement need not alternate in complete phases. *Generalized policy iteration* is the name for any scheme that interleaves steps that move the values toward $V^\pi$ with steps that move the policy toward the greedy one (Sutton & Barto, 2018). Policy iteration completes each evaluation before it improves; value iteration improves after a single sweep of evaluation. Methods that learn from experience take smaller and noisier steps of the same two kinds, computed from sampled transitions instead of the model. Figure: Generalized policy iteration draws four such schemes.

![Generalized policy iteration. The line $V = V^\pi$ holds the value estimates that are exact for their policy, the line $\pi = \mathrm{greedy}(V)$ the policies that are greedy for their estimate, and both hold only at $(V^\ast, \pi^\ast)$. From the same start, policy iteration evaluates all the way to the first line before each improvement, value iteration takes one sweep toward it, sampled backups take short noisy steps, and methods that update a policy and its value estimate together move both coordinates a little at once. The axes stand for the spaces of value functions and policies; the drawing is schematic.](img/mdl-rl-gpi.svg)

<a id="fig_rl_gpi" name="fig_rl_gpi"></a>

### The Optimal Policy on Slippery Ice <a id="subsec_vi_slippery_ice" name="subsec_vi_slippery_ice"></a>

The values say that $\pi^\ast$ is the best policy. How much better is it than the obvious alternative, the shortest path of calm ice, and why does it point away from the goal in four cells? We answer both questions exactly from the model, and check the answers by simulation.

#### Monte Carlo Evaluation <a id="monte-carlo-evaluation" name="monte-carlo-evaluation"></a>

A check that does not use the model runs the policy in the simulator and averages the returns. For this purpose we represent a policy as a function `policy(obs, rng)` from an observation to an action, which draws from the random generator `rng` if the policy is stochastic. The function `evaluate` returns the mean discounted return over a number of episodes:

<a id="value-iter-what-the-optimal-policy-looks-like-on-ice-1" name="value-iter-what-the-optimal-policy-looks-like-on-ice-1"></a>

```python
def evaluate(env, policy, num_episodes, gamma=1.0, rng=None):  #@save
    """Mean discounted return of an acting policy over Monte Carlo episodes.

    A policy is any function `policy(obs, rng) -> action`; a deterministic
    policy ignores `rng`, a stochastic one draws from it."""
    total = 0.0
    for _ in range(num_episodes):
        obs, done, discount = env.reset()[0], False, 1.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs, rng))
            done = terminated or truncated
            total, discount = total + discount * reward, discount * gamma
    return total / num_episodes
```

The variable `discount` holds $\gamma^t$ for the current step, and an episode ends on either `terminated` or `truncated`. With the default $\gamma = 1$ and the lake's single reward for entering the goal, the mean return is the fraction of episodes that reach the goal within the simulator's 100-step limit.

#### Success Rates <a id="success-rates" name="success-rates"></a>

The same probability can be computed from the model. At $\gamma = 1$, $k$ sweeps of policy evaluation from $V\_0 = 0$ add up the expected rewards of the first $k$ steps. The only reward is the one for entering the goal, so the $k$-th iterate at $s\_0$ is the probability of reaching the goal within $k$ steps, and $k = 100$ matches the simulator's limit. We build the model with $\gamma = 1$ as `lake1` and compute the probability for $\pi^\ast$, for `shortest` and for the uniform policy, each with a 2,000-episode Monte Carlo estimate beside it:

<a id="value-iter-what-the-optimal-policy-looks-like-on-ice-2" name="value-iter-what-the-optimal-policy-looks-like-on-ice-2"></a>

```python
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
rng = np.random.default_rng(0)
env.reset(seed=0)
for name, p in [('slip-aware optimum', np.eye(4)[pi_star]),
                ('shortest-path policy', np.eye(4)[shortest]),
                ('uniformly random policy', uniform)]:
    exact = policy_evaluation(lake1, p, 100)[-1][0]   # within 100 steps
    mc = evaluate(env, lambda s, rng: int(rng.choice(4, p=p[s])), 2000,
                  rng=rng)
    print(f'{name:>23}: goal within 100 steps {exact:.3f} exactly, '
          f'{mc:.3f} in 2000 episodes')
```

The optimal policy reaches the goal within 100 steps with probability $0.730$, the shortest-path policy with probability $0.045$, about one sixteenth as often, and the random walker with probability $0.014$. Each Monte Carlo estimate differs from its exact value by no more than sampling noise explains: the standard error of 2,000 episodes is about one percentage point at $0.73$ and a quarter of a point at $0.014$. The time limit costs $\pi^\ast$ a little, because its cautious commands make for long episodes and some that would reach the goal after more than 100 steps are cut off.

#### Commands That Turn Away from the Goal <a id="commands-that-turn-away-from-the-goal" name="commands-that-turn-away-from-the-goal"></a>

Why does the shortest path fail so badly? We look at each of the eleven frozen cells where the agent acts and ask two things: where the command of $\pi^\ast$ points, and how likely each policy's command is to move the agent into a hole on the next step. The direction is read from the calm-ice values: a command moves toward the goal if its calm-ice successor has a larger value `V_calm`, into a wall if the successor is the cell itself, and away from the goal otherwise; a move into a hole or the goal counts as away, since both have value zero on calm ice. The array `risk[s, a]` holds the one-step hole probability $\sum\_{s' \textrm{ a hole}} P(s' \mid s, a)$:

<a id="value-iter-what-the-optimal-policy-looks-like-on-ice-3" name="value-iter-what-the-optimal-policy-looks-like-on-ice-3"></a>

```python
desc = env.unwrapped.desc.flatten()
hole, end = desc == b'H', np.isin(desc, [b'H', b'G'])
risk = mdp.P[:, :, hole].sum(axis=-1)       # risk[s, a] = P(hole next | s, a)
move = calm.P[np.arange(16), pi_star] @ V_calm - V_calm   # on calm ice
for s in np.flatnonzero(~end):
    kind = ('toward the goal' if move[s] > 1e-9 else
            'into a wall' if move[s] > -1e-9 else 'away from the goal')
    print(f's={s:>2}: pi* {ARROWS[pi_star[s]]} {kind:<18}  hole risk: pi* '
          f'{risk[s, pi_star[s]]:.2f}, shortest {risk[s, shortest[s]]:.2f}, '
          f'least {risk[s].min():.2f}')
```

The optimal policy moves toward the goal in only two cells, 9 and 13. In five cells, 0, 1, 3, 4 and 14, it commands into a wall. Such a command turns the intended move into staying put and leaves the two slips as the moves that happen. At cell 4, for instance, *left* slides the agent up or down along the wall and never right into the hole at cell 5. At cell 14, *down* and *right* both reach the goal one time in three and stay in cell 14 one time in three. The third outcome is cell 13 for *down* and cell 10 for *right*, and cell 10 is worth less (0.40 against 0.51 in the grid above).

In four cells, 2, 6, 8 and 10, the optimal policy points away from the goal. At cells 8 and 10 the commands toward the goal can lead into a hole, 12 below cell 8 and 11 beside cell 10; *up* at 8 and *left* at 10 cannot, and *left* at 10 still slides the agent down to cell 14 one time in three. At cell 6 every command risks a hole, since holes lie on both sides. *Left* and *right* risk one third, *up* and *down* two thirds, and $\pi^\ast$ takes one of the two least risky commands, which tie; `argmax` picks *left*, and *right* would point toward the goal. It commands the move into hole 5, which happens one time in three, because both of its slips land on safe cells, while both slips of *up* and *down* land in holes. At cell 2 no command risks a hole, and *left* wins because it cannot slip the agent into the corner cell 3, the least valuable cell of the top row, from which every route passes back through cell 2.

Over all eleven cells the risk of the optimal command is the least available, and it is zero everywhere except at cell 6. The shortest-path policy takes a risk of one third at cells 1, 3, 4, 8 and 10 and of two thirds at cell 6. These one-step risks do not yet say where episodes end, because that also depends on how often each cell is visited. For a deterministic policy $\pi$, let $P\_\pi$ be the kernel under $\pi$ with the rows of the terminal states set to zero, so that the process stops there. Both policies studied here end every episode with probability one, so $I - P\_\pi$ is invertible, and the expected numbers of visits to the states, starting from $s\_0 = 0$, form the row of $(I - P\_\pi)^{-1}$ that belongs to $s\_0$, which the function `falls` obtains by solving the transposed system. Visits times the hole risk of the command in each cell give the probability that the episode ends in a hole from that cell:

<a id="value-iter-the-optimal-policy-on-slippery-ice-1" name="value-iter-the-optimal-policy-on-slippery-ice-1"></a>

```python
def falls(mdp, pi, risk, end):
    """P(the episode falls into a hole from s), for each s, without a time
    limit: expected visits to s before the end, times the hole risk at s."""
    S, I = np.arange(mdp.num_states), np.eye(mdp.num_states)
    P_pi = mdp.P[S, pi] * ~end[:, None]                # stop at the end
    visits = np.linalg.solve(I - P_pi.T, I[0])         # starting from s0 = 0
    return visits * risk[S, pi] * ~end

for name, p in [('pi*', pi_star), ('shortest', shortest)]:
    f = falls(mdp, p, risk, end)
    print(f'{name:>8}: P(falls into a hole) {f.sum():.2f}, from ' +
          ', '.join(f'{s}: {f[s]:.2f}' for s in np.argsort(-f) if f[s] > 0))
```

Without a time limit the optimal policy falls into a hole with probability $0.22$, all of it at cell 6, and reaches the goal in the other $78$ percent of its episodes; the 100-step limit lowers this to the $0.730$ above. The shortest-path policy falls in $96$ percent of its episodes. About a third of the falls start from cell 4, on its route, and another third from cell 1, which is not on the route at all. The first command, *down* at cell 0, slips the agent right to cell 1 one time in three, and there `shortest` commands *right*, which slips down into the hole at cell 5 one time in three. The rest of the falls start from cells 8, 6, 3 and 10. The shortest path fails less on its own route than in the cells that slips carry it to, and the optimal policy avoids the holes in every cell where some command can.

### Reward Shaping and the Optimal Policy <a id="subsec_vi_shaping" name="subsec_vi_shaping"></a>

[Section 14.1](#sec_mdp) proposed helping a learner on the sparse lake with a bonus of $0.3$ for every move that gets closer to the goal, in the Manhattan distance $\ell(s)$, and showed with calm-ice arithmetic that the bonus pays for going in circles. With value iteration and exact policy evaluation we can now compute what the bonus does to the best policy on slippery ice, and prove that the potential form proposed there leaves the best policy unchanged.

#### An Approach Bonus <a id="an-approach-bonus" name="an-approach-bonus"></a>

Averaged over the next state, the bonus adds $0.3$ times the probability of moving closer to the expected reward:

$$\tilde r(s, a) = r(s, a) + 0.3 \sum\_{s'} P(s' \mid s, a)\\, \mathbf{1}\big(\ell(s') \lt  \ell(s)\big).$$

The cell builds this reward for bonuses of $0.3$, $0.1$ and $0$, finds the optimal policy of each shaped MDP by value iteration, and evaluates that policy under the original reward with `policy_value`. The row with bonus $0$ is the original problem:

<a id="mdp-model-based-versus-model-free" name="mdp-model-based-versus-model-free"></a>

```python
row, col = np.divmod(np.arange(16), 4)
dist = abs(row - 3) + abs(col - 3)     # l(s): grid steps to the goal at (3, 3)
closer = dist < dist[:, None, None]    # closer[s, :, s'] = 1 iff l(s') < l(s)

for bonus in [0.3, 0.1, 0.0]:
    shaped = d2l.TabularMDP(mdp.P, mdp.r + bonus * (mdp.P * closer).sum(-1),
                            gamma)
    V_shaped = value_iteration(shaped, num_iters=500)[-1]
    pi_shaped = shaped.backup(V_shaped).argmax(axis=1)
    V_true = mdp.policy_value(np.eye(mdp.num_actions)[pi_shaped])
    print(f'bonus {bonus}: at s=14 goes {ARROWS[pi_shaped[14]]}, shaped V(0) '
          f'{V_shaped[0]:.2f}, V(13) {V_shaped[13]:.2f}, V(14) '
          f'{V_shaped[14]:.2f}; true V(0) {V_true[0]:.3f}')
```

With a bonus of $0.3$ the shaped optimum commands *left* at cell 14, which leads to cell 13, 10 or 14 and never to the goal. Under the shaped reward its start value is $2.15$, far above the $0.180$ of the original optimum; under the original reward its value is zero, because it never reaches the goal. The shaped values show why. Cell 13 is worth more than cell 14 under the shaped reward, $1.71$ against $1.52$, because a move from 13 toward 14 collects the bonus, and from 14 the agent can always return to 13 to collect it again. This is the loop of [Section 14.1](#sec_mdp) with values attached: shuttling between cells 13 and 14 earns the bonus on every lap, which is worth more than the reward and bonus that entering the goal collects once. With a bonus of $0.1$ the loop is worth less than the goal, and the shaped optimum reaches the goal again, but its true value is $0.115$ rather than $0.180$, so it is a different and worse policy. One plausible bonus changes the optimal policy completely, and a smaller one still changes it.

#### Potential-Based Shaping <a id="potential-based-shaping" name="potential-based-shaping"></a>

The bonus that [Section 14.1](#sec_mdp) proposed instead is a difference of potentials,

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$

for a bounded function $\Phi$ on the states. Around a loop its terms cancel up to the discount, and the following proposition shows that it changes the value of every policy by the same amount.

**Proposition (potential-based shaping).** Let $0 \leq \gamma \lt  1$, let the terminal states be absorbing, as in `TabularMDP`, and let $\tilde V^\pi$ and $\tilde Q^\pi$ be the values under the shaped reward. Then for every policy $\pi$, state $s$ and action $a$,

$$\tilde V^\pi(s) = V^\pi(s) - \Phi(s), \qquad \tilde Q^\pi(s, a) = Q^\pi(s, a) - \Phi(s).$$

In particular $\tilde V^\ast = V^\ast - \Phi$ and $\tilde Q^\ast(s, a) = Q^\ast(s, a) - \Phi(s)$, and the shaped and the original MDP have the same optimal policies (Ng et al., 1999).

**Proof.** Along any trajectory the shaping terms of the first $T$ steps telescope:

$$\sum\_{t=0}^{T-1} \gamma^t \big( \gamma \Phi(s\_{t+1}) - \Phi(s\_t) \big) = \gamma^T \Phi(s\_T) - \Phi(s\_0).$$

As $T \to \infty$ the first term vanishes, because $\Phi$ is bounded and $\gamma \lt  1$. The shaped return of every trajectory is therefore its original return minus $\Phi(s\_0)$. Taking expectations under $\pi$ from $s$ gives the first identity, and from $(s, a)$ the second. At each state the shift $\Phi(s)$ is the same for every policy and every action, so the ordering of policies and the maximizing actions of $Q^\ast(s, \cdot)$ are unchanged. $\blacksquare$

Thus a potential changes every value, but every policy feels the change equally, and the comparison between policies, which is all that optimization uses, stays the same. Exercise [Potential-based shaping](#ex_mdp-reward-design-its-failure)c checks $\tilde V^\ast = V^\ast - \Phi$ on the lake. Ng et al. (1999) also proved a converse. If an added term $F(s, a, s')$ is not a difference of potentials, then there are a kernel and a reward on the same states and actions for which no optimal policy of the shaped MDP is optimal for the original one. The approach bonus is such a term, and the slippery lake is such an MDP.

If a potential cannot change the optimal policy, why use one? For exact planning there is no reason, since value iteration finds the same policy with or without it. The purpose is a learner that sees only sampled transitions. A potential that rises toward the goal, such as $\Phi = -0.3\\,\ell$, spreads the goal's reward over the route, so that a learner receives a signal on every move instead of only on the last one.

The proof used one property of `TabularMDP`: its terminal states are absorbing, so trajectories continue forever and the term $\gamma^T \Phi(s\_T)$ vanishes in the limit. A simulator stops at the first terminal state instead. If that happens after $T$ steps, the shaped return of the episode is its original return plus $\gamma^T \Phi(s\_T) - \Phi(s\_0)$. The term $\gamma^T \Phi(s\_T)$ depends on which terminal state the episode ends in, and when, so it can change which policy is best, unless $\Phi$ is zero at every terminal state. This is the condition that [Section 14.1](#sec_mdp) stated in words. The potential $\Phi = -0.3\\,\ell$ is zero at the goal but negative at the holes. In a simulator it would therefore charge the agent for falling in, more for an early fall than for a late one, a penalty the original task does not contain.

Everything in this section read the table $P$: every backup averaged over the next states with their exact probabilities. We can now compute the value of every state and every command of a known finite MDP, find an optimal policy with a certificate, and check what a change of reward does to it. A learning agent is rarely given the table. It sees one transition at a time, the one its own action produced. [Section 14.3](#sec_qlearning) asks whether values and an optimal policy can be learned from such samples alone.

### Summary <a id="summary-2" name="summary-2"></a>

Dynamic programming computes the best policy of a known MDP from the values of its states. The value $V^\pi(s)$ is the expected discounted return from $s$ under $\pi$, and the Bellman equations tie each value to those of its successors: by an average over actions for a fixed policy, by a maximum for the optimal one. For $\gamma \lt  1$ the Bellman operator $\mathcal{T}$ is a $\gamma$-contraction, so value iteration converges geometrically to the unique $V^\ast$ from any start and the change between sweeps certifies its error; policy iteration alternates exact evaluation, one linear solve, with a greedy improvement. On the slippery lake the optimal policy reaches the goal about sixteen times as often as the shortest path, because in every cell it chooses the command with the least risk of a hole, even when that command points away from the goal. A bonus that pays for approaching the goal can change the optimal policy, while a bonus that is a difference of potentials cannot.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_value-iter-linear-system" name="ex_value-iter-linear-system"></a>[code] **Policy evaluation as a linear system.** By
   [Eq. 14.2.11](#eq_policy_value_solve), $V^\pi = M\_\pi r\_\pi$ with
   $M\_\pi = (I - \gamma P\_\pi)^{-1}$.
    1. Show that $I - \gamma P\_\pi$ is invertible for $0 \leq \gamma \lt  1$ and
       that $M\_\pi = \sum\_{t \geq 0} \gamma^t P\_\pi^t$.
    1. Interpret the entry $M\_\pi(s, s')$ in terms of the visits to $s'$ by an
       agent that starts at $s$ and follows $\pi$ in the terminating process
       of problem [Discount as termination](#ex_mdp-discount-as-termination)b
       of [Section 14.1](#sec_mdp). Conclude that every row of $M\_\pi$ sums to
       $1/(1-\gamma)$, so that $(1 - \gamma) M\_\pi(s, \cdot)$ is a
       distribution over states, the *discounted state-visitation
       distribution* of $\pi$ from $s$. Write $V^\pi(s)$ as $1/(1-\gamma)$
       times the expectation of $r\_\pi$ under this distribution.
    1. Compute $M\_\pi$ for the policy `uniform` on the slippery lake and check
       that $M\_\pi r\_\pi$ reproduces the start-state value $0.0078$ printed by
       `policy_evaluation`. Episodes of this policy last fewer than eight steps
       on average, yet the row of the start state sums to $20$. Where does the
       rest of the mass sit?
1. <a id="ex_value-iter-certificate" name="ex_value-iter-certificate"></a>**Stopping certificate.** The certificate [Eq. 14.2.9](#eq_vi_certificate) bounds
   the unobservable error $\\|V\_k - V^\ast\\|\_\infty$ by the observable change
   $\\|V\_k - V\_{k-1}\\|\_\infty$.
    1. Derive it from the contraction proposition of
       [Convergence via Contraction](#subsec_vi_contraction) by bounding the tail
       $\sum\_{j \geq k} \\|V\_{j+1} - V\_j\\|\_\infty$ of a telescoping sum. How
       small must the sweep-to-sweep change be to guarantee an error below a
       given tolerance?
    1. Derive an a priori bound that fixes the number of sweeps before value
       iteration starts and uses only $\gamma$, the tolerance and
       $\\|V\_1 - V\_0\\|\_\infty$. Evaluate it for the slippery lake with
       $V\_0 = 0$ and a tolerance of $10^{-6}$, and compare it with the $164$
       sweeps that the certificate needed in the value iteration of
       [Value Iteration](#subsec_vi_value_iteration) on this lake.
1. <a id="ex_value-iter-undiscounted-lake" name="ex_value-iter-undiscounted-lake"></a>**The undiscounted lake.** The contraction proposition of
   [Convergence via Contraction](#subsec_vi_contraction) needs $\gamma \lt  1$, yet value iteration on
   FrozenLake also converges at $\gamma = 1$. In FrozenLake the holes and the
   goal are absorbing states with zero reward, and the only nonzero reward,
   $1$, is collected on entering the goal.
    1. Repeat the proof of the proposition with $\gamma = 1$. What does it
       still show? Then show that whenever the operator $\mathcal{T}$ of
       [Eq. 14.2.7](#eq_bellman_operator) has a fixed point at $\gamma = 1$, it has
       infinitely many.
    1. Show that value iteration from $V\_0 = 0$ at $\gamma = 1$ produces a
       nondecreasing sequence $V\_0 \leq V\_1 \leq V\_2 \leq \cdots$ that is
       bounded by one, so that it converges. What does $V\_k(s)$ measure?
    1. Construct a two-state MDP with a single action on which $V\_k$ grows
       without bound at $\gamma = 1$. Which property of FrozenLake used in
       part b does it lack?
1. [code] **In-place sweeps.** ● `value_iteration` computes all of $V\_{k+1}$
   from $V\_k$. An *in-place* sweep instead visits the states in a fixed order
   and overwrites $V(s)$ immediately, so that states later in the same sweep
   already use the new values.
    1. Show that an in-place sweep is a $\gamma$-contraction in the sup norm
       for every order of the states, with the same fixed point as
       $\mathcal{T}$ of [Eq. 14.2.7](#eq_bellman_operator). Conclude that the
       certificate [Eq. 14.2.9](#eq_vi_certificate) remains valid for its iterates.
    1. Implement the in-place sweep and count the sweeps that the certificate
       needs to reach $10^{-6}$, with the states in ascending and in
       descending order, on the slippery and the calm $4 \times 4$ and
       $8 \times 8$ maps. Compare the counts with those of `value_iteration`.
    1. Why does the order matter much more on calm ice than on slippery ice?
       Explain the calm-ice counts with Figure: Value iteration on calm FrozenLake, whose values have a closed form.

    *Adapted from Sutton and Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    2nd edition, Sections 4.1 and 4.5.*
1. <a id="ex_value-iter-contraction-rate" name="ex_value-iter-contraction-rate"></a>[code] **Measured contraction rate.** ● In
   [Value Iteration](#subsec_vi_value_iteration) the error of value iteration shrinks by
   a factor of about $0.92$ per sweep, faster than the guaranteed
   $\gamma = 0.95$. From sweep 14 on, the greedy
   policy of every iterate is `pi_star`.
    1. Show that from then on the error obeys the linear recursion
       $V\_{k+1} - V^\ast = \gamma P\_{\pi^\ast} (V\_k - V^\ast)$, with $P\_{\pi^\ast}$ the
       kernel under $\pi^\ast$ of [Eq. 14.2.11](#eq_policy_value_solve), and that the
       error is zero at the holes and the goal. Conclude that the asymptotic
       rate is the spectral radius $\rho$ of $\gamma P\_{\pi^\ast}$ restricted to
       the nonterminal states, and compute $\rho$.
    1. Compute $\rho$ at $\gamma = 0.999$, using the optimal policy at that
       discount, and predict the number of sweeps that value iteration needs
       to reach an error of $10^{-6}$. The guarantee
       $\gamma^k \\|V\_0 - V^\ast\\|\_\infty$ needs more than $13{,}000$ sweeps. Check
       the prediction with `value_iteration`. Which property of FrozenLake makes
       $\rho$ smaller than $\gamma$?
    1. The rule $\\|V\_k - V\_{k-1}\\|\_\infty \leq 10^{-6}$ of
       [Value Iteration](#subsec_vi_value_iteration) stops at sweep 128. There the true
       error was $11.7$ times the sweep-to-sweep change, well below
       the certificate's factor $\gamma/(1-\gamma) = 19$. Show that an error
       that shrinks geometrically with ratio $\rho$ gives the factor
       $\rho/(1-\rho)$. Why can the certificate [Eq. 14.2.9](#eq_vi_certificate) not
       use $\rho$ in place of $\gamma$?
1. <a id="ex_value-iter-improvement-quantified" name="ex_value-iter-improvement-quantified"></a>[code] **Improvement, quantified.** ● The policy-improvement proposition of
   [Policy Iteration and Generalized Policy Iteration](#subsec_vi_policy_iteration) says that a greedy step does not
   lower the value. The following identity, a matrix form of the
   performance-difference lemma (Kakade & Langford, 2002), measures the
   gain. For a policy $\pi'$, let $\mathcal{T}^{\pi'}$ be the
   policy-evaluation operator of [Eq. 14.2.10](#eq_policy_eval) for $\pi'$, and let
   $M\_{\pi'}$ be the matrix of problem [Policy evaluation as a linear system](#ex_value-iter-linear-system).
    1. Show that for any two policies $\pi$ and $\pi'$

       $\displaystyle V^{\pi'} - V^\pi = M\_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$

       and that
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum\_a \pi'(a \mid s)\\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Use the identity to reprove the policy-improvement proposition. Show
       that the improvement is strict at every state $s$ with
       $Q^\pi(s, \pi'(s)) \gt  V^\pi(s)$.
    1. Apply the identity with $\pi^\ast$ in the role of $\pi$ to show that
       $V^{\pi'} \leq V^\ast$ for every stationary policy $\pi'$, stochastic
       ones included.
    1. Check the identity numerically at the start state for $\pi$ =
       `uniform` and $\pi' = \pi^\ast$.
1. <a id="ex_mdp-reward-design-its-failure" name="ex_mdp-reward-design-its-failure"></a>[code] **Potential-based shaping.** ● The proposition of
   [Reward Shaping and the Optimal Policy](#subsec_vi_shaping) holds for every potential when the terminal
   states are absorbing, as in `TabularMDP`, but only for potentials that
   vanish at the terminal states when episodes stop there, as in the
   simulator.
    1. Add a constant $c$ to every entry of `mdp.r`, the absorbing states
       included. Show that the discounted return of every trajectory changes
       by the same amount, and find that amount. Which constant potential
       $\Phi$ satisfies $\gamma \Phi(s') - \Phi(s) = c$?
    1. Now charge the constant only while the episode runs: add $c$ to
       $r(s, a)$ at the nonterminal states alone. For
       $c \in \\{-0.02, -0.01, 0.01, 0.05\\}$, compute the optimal policy with
       `value_iteration`, and report its action at state 0, its value under
       the original reward with `mdp.policy_value`, and its probability of
       reaching the goal within 100 steps, computed as
       in [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice). Explain the effect of each sign of
       $c$ with the constant potential and the terminal condition.
    1. Replace the approach bonus of `shaped` by the potential
       $\Phi(s) = -0.3\\, \ell(s)$, where $\ell$ is the Manhattan distance
       `dist`, and average the shaped reward over the next state, which gives
       at every state

        $\displaystyle \tilde r(s, a) = r(s, a) + \sum\_{s'} P(s' \mid s, a)\\,[\gamma \Phi(s') - \Phi(s)].$

       Check that the values $\tilde V$ that `value_iteration` returns
       satisfy $\tilde V(s) = V^\ast(s) - \Phi(s)$ at every state, and that the
       shaped optimum has the same value under the original reward as
       `pi_star`; at cell 6, where *left* and *right* tie, the two policies
       may differ. Then drop the shaping term at the terminal states, as a
       simulator that stops there would, and recompute the value of the
       optimum under the original reward. Finally set $\Phi$ to zero at the
       terminal states and repeat.

    *Adapted from Sutton and Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercises 3.15 and 3.16.*
1. <a id="ex_value-iter-backup-budgets" name="ex_value-iter-backup-budgets"></a>[extended] **Backup budgets.** ●● Policy iteration in
   [Policy Iteration and Generalized Policy Iteration](#subsec_vi_policy_iteration) needed only two rounds, each with one
   exact linear solve, while value iteration needed 164 sweeps to certify its
   values. With many states a solve is too expensive, and the evaluation is
   done by sweeps instead. Measure cost in *backups*: one backup evaluates the
   bracket of [Eq. 14.2.8](#eq_value_iteration) for one state-action pair, so a
   value-iteration sweep costs $|\mathcal{S}||\mathcal{A}|$ backups and an
   evaluation sweep of a deterministic policy costs $|\mathcal{S}|$.
   *Modified policy iteration* (Puterman, 1994) interpolates between
   the two algorithms. It starts from $U\_0 = 0$. Round $k$ performs one
   value-iteration sweep, which also yields the greedy policy $\pi\_k$ of
   $U\_k$, followed by $m$ sweeps of [Eq. 14.2.10](#eq_policy_eval) for $\pi\_k$ that
   start from the current table. With the operator $\mathcal{T}^{\pi\_k}$ of
   [Eq. 14.2.10](#eq_policy_eval), a round reads
   $U\_{k+1} = (\mathcal{T}^{\pi\_k})^{m+1} U\_k$. With $m = 0$ it is value
   iteration, and as $m \to \infty$ it becomes policy iteration.
    1. Let $V\_k = \mathcal{T}^k U\_0$ be the iterates of value iteration. Show
       that $\mathcal{T} U\_0 \geq U\_0$ implies
       $V\_k \leq U\_k \leq U\_{k+1} \leq V^\ast$ for every $k$ and every $m$, and
       check that the premise holds on FrozenLake. Conclude that after the
       same number of rounds, modified policy iteration is never further from
       $V^\ast$ than value iteration.
    1. Implement modified policy iteration and plot the error
       $\\|U - V^\ast\\|\_\infty$ of the current table $U$ after every sweep
       against the cumulative number of backups for
       $m \in \\{0, 1, 5, 20, 100\\}$ on the slippery $4 \times 4$ and
       $8 \times 8$ maps at $\gamma = 0.95$.
    1. Explain the shape of the curves for large $m$. Why does the error
       stall between greedy steps?
    1. Repeat part b at $\gamma = 0.99$. How does the $m$ that reaches an
       error of $10^{-6}$ with the fewest backups move as $\gamma \to 1$?

[Discussions](https://d2l.discourse.group/t/36795)

## Temporal-Difference Learning <a id="sec_qlearning" name="sec_qlearning"></a>

The previous section found the best way across the slippery lake by reading its transition table: for every cell and every command, it summed over the three places the agent might slide to. An agent dropped onto a real lake has no such table. It can only act, see where it lands, and collect whatever reward follows. Each step shows it one successor, chosen by the environment, never the list of possible successors with their probabilities. Can the agent still learn how good each command is, and from that the best policy, from such single draws?

The answer was found by Richard Sutton for predicting values in 1988 and by Chris Watkins for choosing actions in 1989 (Sutton, 1988; Watkins, 1989; Watkins & Dayan, 1992). Treat the one successor the agent saw as a one-sample estimate of the sum it cannot compute, and move the table entry a small step toward that estimate. Over many visits the steps average the samples, and the average is the backup of dynamic programming. The resulting method, *Q-learning*, needs no model of the environment. With a neural network in place of the table, it becomes the deep Q-learning of the next chapter.

Learning from samples raises two questions. The samples are noisy, so the steps must shrink as visits accumulate; how fast? And an entry for a command the agent never tries is never updated, so the agent must keep trying commands that its table rates poorly. This section answers the first question and meets the second with the simplest rule, acting at random at a small rate; [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) studies what that rule costs. The section ends by using the same transitions a second way, to estimate the transition table itself and plan in the estimate.

<a id="qlearning-temporal-differences-q-learning-and-exploration" name="qlearning-temporal-differences-q-learning-and-exploration"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="qlearning-temporal-difference-learning-1" name="qlearning-temporal-difference-learning-1"></a>

```python
import gymnasium as gym
```

### The Sampled Backup <a id="the-sampled-backup" name="the-sampled-backup"></a>

We start from the equation that value iteration solved and ask which part of it needs the model.

#### From the Bellman Operator to One Sample <a id="from-the-bellman-operator-to-one-sample" name="from-the-bellman-operator-to-one-sample"></a>

Value iteration in [Section 14.2](#sec_valueiter) repeated one operation, the Bellman optimality backup. Written for action values instead of state values, the Bellman operator $\mathcal{T}$ maps a table $Q$ to the table

$$
\begin{aligned}
(\mathcal{T}Q)(s, a) &= r(s, a) + \gamma \sum\_{s' \in \mathcal{S}} P(s' \mid s, a) \max\_{a' \in \mathcal{A}} Q(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S},\ a \in \mathcal{A}.
\end{aligned}
$$

<p align="right">(14.3.1)</p>

<a id="eq_qlearning_operator" name="eq_qlearning_operator"></a>

Each entry of $\mathcal{T}Q$ is the expected immediate reward plus the discounted value of acting greedily on $Q$ from wherever the agent lands. Its fixed point is $Q^\ast$, and repeated application converges to $Q^\ast$ from any table, because $\mathcal{T}$ shrinks the largest difference between two tables by the factor $\gamma$, the contraction argument of [Section 14.2](#sec_valueiter) applied to action values.

The model enters the backup in one place, the average over the successor $s'$. An average can be estimated from samples. Suppose the agent stands at $s$, commands $a$, receives reward $r$ and lands in $s'$. The number $r + \gamma \max\_{a'} Q(s', a')$ is random. On the lake the reward, too, depends on where the agent lands. Averaged over the successor and the reward, the number equals $(\mathcal{T}Q)(s, a)$. One transition is therefore an unbiased one-sample estimate of one entry of the backup.

This is why model-free control learns $Q$ rather than $V$. The state-value backup $V(s) \leftarrow \max\_a [r(s, a) + \gamma \sum\_{s'} P(s' \mid s, a) V(s')]$ puts the maximum outside the average over $s'$. One transition shows what one action did and says nothing about the brackets of the other actions, so it cannot estimate their maximum. In the $Q$ form each action has its own entry, the average sits inside that entry, and the maximum acts only on numbers the table already holds. The same form makes the greedy policy $\mathrm{argmax}\_a Q(s, a)$ a lookup in one row of the table, again without the model.

Q-learning moves the visited entry a fraction $\alpha$ of the way toward the sample, which is called its *target*:

$$Q(s, a) \leftarrow (1 - \alpha)\\, Q(s, a) + \alpha \big( r + \gamma \max\_{a'} Q(s', a') \big).$$

<p align="right">(14.3.2)</p>

<a id="q_learning" name="q_learning"></a>

The step size $\alpha \in (0, 1]$ says how far to move: $\alpha = 1$ replaces the entry by the target, and a small $\alpha$ averages many targets. Because the target is built from the table's own estimate at the next state, the update is said to *bootstrap*. Rearranged, the change is proportional to a single number,

$$\delta = r + \gamma \max\_{a'} Q(s', a') - Q(s, a), \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\\, \delta.$$

<p align="right">(14.3.3)</p>

<a id="eq_td_error" name="eq_td_error"></a>

The number $\delta$ is the *temporal-difference error* (Sutton, 1988): what the pair appears to be worth one step later, minus what the table said before the step. Panel (d) of Figure: Backup diagrams draws the substitution. The exact backup sums over every successor; the sampled one follows the single observed transition and keeps the maximum at the next state.

Bootstrapping is a choice. *Monte Carlo* estimation waits until the episode ends and uses the realized return as the target for $Q(s\_t, a\_t)$. That target is unbiased for the value of the policy that generated the episode, but it carries the randomness of every later transition. A *temporal-difference* target looks one step ahead and trusts the table for the rest. It is biased while the table is inaccurate and usually far less variable (Sutton, 1988; Sutton & Barto, 2018). Q-learning adds the maximum to the one-step target, and with it estimates $Q^\ast$ instead of the value of the data-collecting policy.

#### One Transition by Hand <a id="one-transition-by-hand" name="one-transition-by-hand"></a>

Start from a table of zeros on the slippery lake, with $\gamma = 0.95$ and, for easy arithmetic, $\alpha = 0.5$. Every target is zero until the agent first reaches the goal, because rewards are zero elsewhere and every entry it could bootstrap from is zero. Suppose the first success comes from cell $14$, where the command *right* slides into the goal, cell $15$, with probability $1/3$. The goal is terminal, so the target is the reward alone, and

$$Q(14, \textrm{right}) \leftarrow 0.5 \cdot 0 + 0.5 \cdot 1 = 0.5.$$

Nothing else in the table changes. Later the agent stands on cell $13$, commands *right*, and slides to $14$. Its target is $0 + 0.95 \cdot \max\_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, so $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Before the update at $14$, the same transition from $13$ would have taught the agent nothing. Value thus flows backward from the goal one cell per visit, along the transitions the agent happens to make. Value iteration moved it one cell per sweep, along all transitions at once.

The targets are noisy. If the agent next commands *right* on $14$ and slips up to cell $10$, whose entries are still zero, the target is $0$ and $Q(14, \textrm{right}) \leftarrow 0.25$. The entry jumps between targets of $1$ and $0$, and later between values bootstrapped from cells $10$ and $14$. Only the average of these targets is the backup, and how fast the step should shrink to form that average is the subject of the step sizes below.

#### Least Squares and Double Sampling <a id="least-squares-and-double-sampling" name="least-squares-and-double-sampling"></a>

Why should such noisy steps lead anywhere? Hold the table fixed and average the temporal-difference error over the successor and the reward:

$$\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a).$$

The expected update, $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$, is a damped step of value iteration on that one entry. Q-learning is value iteration executed one sampled entry at a time, each step perturbed by noise of mean zero.

A reader who has fit regression models will object that the natural way to fit a table to targets is least squares. Given $N$ recorded transitions $(s\_i, a\_i, r\_i, s\_i')$, we could minimize the squared temporal-difference error by gradient descent,

$$\ell(Q) = \frac{1}{N} \sum\_{i=1}^{N} \Big( Q(s\_i, a\_i) - r\_i - \gamma \max\_{a'} Q(s\_i', a') \Big)^2.$$

<p align="right">(14.3.4)</p>

<a id="q_learning_optimization_problem" name="q_learning_optimization_problem"></a>

The gradient of one term has two parts: one through $Q(s\_i, a\_i)$, and one through the maximum inside the target. The update [Eq. 14.3.3](#eq_td_error) keeps the first and drops the second, holding the target fixed. It is therefore called a *semi-gradient* step, and it is not gradient descent on $\ell$.

Dropping the second part is what makes Q-learning correct. Suppose the data contain each pair $(s, a)$ with frequency $d(s, a)$, the visitation distribution of the data-collecting policy, and that there are infinitely many of them. Conditioning on $(s, a)$ splits each expected squared term into the square of its mean and the variance of the target:

$$
\begin{aligned}
L(Q) &= \mathbb{E}\_{(s, a) \sim d} \Big[ \big( Q(s, a) - (\mathcal{T}Q)(s, a) \big)^2 \Big] \\
&\quad + \mathbb{E}\_{(s, a) \sim d} \Big[ \textrm{Var} \big( r + \gamma \max\_{a'} Q(s', a') \bigm| s, a \big) \Big].
\end{aligned}
$$

<p align="right">(14.3.5)</p>

<a id="eq_double_sampling" name="eq_double_sampling"></a>

The first term is the squared Bellman residual and is zero at $Q^\ast$. The second is the variance of the target over the successor and the reward, and it depends on $Q$ whenever transitions are random. Minimizing $L$ trades a small residual against a less variable target, so its minimizer need not be $Q^\ast$. Three states show the direction of the distortion. From $s$, the only action leads with probability $1/2$ each to $u\_1$, which pays $1$ and terminates, or to $u\_2$, which pays $0$ and terminates; so $Q^\ast(u\_1) = 1$, $Q^\ast(u\_2) = 0$ and $Q^\ast(s) = \gamma/2$. The variance of the target at $s$ is $\gamma^2 (Q(u\_1) - Q(u\_2))^2/4$, and the minimizer of $L$ lowers it by pulling the two successor values toward each other, away from $1$ and $0$. Exercise [The double-sampling counterexample](#ex_qlearning-double-sampling-counterexample) computes how far.

Residual-gradient methods descend the full gradient of the squared residual, and they meet the same difficulty (Baird, 1995). An unbiased estimate of that gradient needs two independent successors of the same pair, one for the target and one for the derivative, and an agent living through one trajectory sees one. This is the *double-sampling problem*. With deterministic transitions and rewards the variance term vanishes and the two approaches agree. Holding the target fixed returns with networks as a second, slowly updated copy of the network that computes the targets, the target network of [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn).

#### Step Sizes and Convergence <a id="step-sizes-and-convergence" name="step-sizes-and-convergence"></a>

The worked transition showed one entry receiving a stream of noisy targets $y\_1, y\_2, \ldots$. The plainest way to combine them is to average. With the step size $\alpha\_n = 1/n$ at the $n$-th visit of the pair, the update reads $Q\_n = Q\_{n-1} + (y\_n - Q\_{n-1})/n = \big((n-1) Q\_{n-1} + y\_n\big)/n$, and by induction

$$Q\_n = \frac{1}{n} \sum\_{k=1}^{n} y\_k,$$

the sample mean of the targets, whatever the initial value. If the targets were independent draws with a fixed mean, the entry would converge to that mean by the law of large numbers. Robbins and Monro gave conditions under which a decreasing step size has this effect in general (Robbins & Monro, 1951):

$$\sum\_{n=1}^{\infty} \alpha\_n = \infty, \qquad \sum\_{n=1}^{\infty} \alpha\_n^2 \lt  \infty.$$

The first condition lets the steps travel any distance, so the initial value is forgotten. The second makes the accumulated noise finite. The sample mean $\alpha\_n = 1/n$ satisfies both. A constant step size violates the second, and its entry keeps fluctuating around the mean with a variance of order $\alpha$ for small $\alpha$.

**Proposition (convergence of tabular Q-learning).** Let the state and action sets be finite, the rewards bounded and $\gamma \lt  1$. If every pair $(s, a)$ is updated infinitely often and its step sizes satisfy the Robbins–Monro conditions, then $Q$ converges to $Q^\ast$ with probability one (Watkins & Dayan, 1992; Jaakkola et al., 1994; Tsitsiklis, 1994).

Averaging alone does not prove this, because the targets are computed from the table being learned and have no fixed mean. Residual-gradient descent also has an expected step that vanishes at a fixed point, the wrong one. What singles out Q-learning is the contraction: whatever the current errors, the expected step shrinks the largest of them, and the step-size conditions make the noise around these steps average out.

On calm ice, where every command moves where it says, each pair has one successor and the target carries no transition noise. The update with a constant $\alpha$ is then a damped backup, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, which applied to all entries contracts with modulus $(1 - \alpha) + \alpha \gamma \lt  1$. A step as large as $\alpha = 0.9$ is then safe.

The conditions concern the limit, not a finite budget. The sample mean gives every target the same weight, including the early ones computed from a table that was still mostly zero, which on the lake are far too small. With $\alpha\_n = 1/n$ the number of updates Q-learning needs can grow exponentially in $1/(1 - \gamma)$, here $20$; with $\alpha\_n = 1/n^\omega$ for $1/2 \lt  \omega \lt  1$ it grows only polynomially (EvenDar & Mansour, 2003). Below we test $\alpha\_n = 1/(1 + n)$, the sample mean with the zero initial value counted as one more target. Our default, $\alpha\_n = 1/(1 + 0.1\\, n)$, also satisfies both conditions, and its step approaches ten times that of the sample mean. It weights later targets more heavily, the $k$-th one in proportion to about $k^9$ (exercise [Step sizes under a finite budget](#ex_qlearning-step-sizes)), so the estimate follows the improving targets.

#### Terminal Masking <a id="terminal-masking" name="terminal-masking"></a>

On an episodic task the target needs one correction. A terminal state, here a hole or the goal, has no future, so its continuation value is zero and the target contains only the immediate reward:

$$
\begin{aligned}
Q(s, a) &\leftarrow Q(s, a) \\
&\quad + \alpha \Big( r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max\_{a' \in \mathcal{A}} Q(s', a') - Q(s, a) \Big).
\end{aligned}
$$

The mask uses `terminated`, not `truncated`. As [Section 14.1](#sec_mdp) explained, a time limit stops the recording at a state from which the process would go on, so its continuation is not zero. Treating truncation as termination would teach the table that the last cell of every long episode is worthless. In code the correction is one factor, `gamma * (1 - terminated) * Q[s_next].max()`.

### Q-Learning on the Slippery Lake <a id="q-learning-on-the-slippery-lake" name="q-learning-on-the-slippery-lake"></a>

We now run the update on the slippery lake of [Section 14.1](#sec_mdp) with $\gamma = 0.95$ and grade the result against the exact solution of [Section 14.2](#sec_valueiter). The learner touches the environment only through `reset` and `step`. The model `mdp`, the optimal values `V_star`, the optimal action values `Q_star` (one backup of $V^\ast$) and the optimal policy `pi_star` serve only for grading.

<a id="qlearning-the-implementation-1" name="qlearning-the-implementation-1"></a>

```python
gamma, num_episodes, num_seeds = 0.95, 4000, 5
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)
pi_star = Q_star.argmax(axis=1)
```

#### The Behavior Policy <a id="the-behavior-policy" name="the-behavior-policy"></a>

Q-learning needs a rule for choosing actions while it learns, its *behavior policy* $\pi\_e$. Acting greedily on the current table fails in two ways. On a table of zeros every row is a four-way tie, and `np.argmax` returns the first index, so a greedy agent would always command *left* and never find the goal. And an action whose entry is currently low is never tried, so its entry is never updated, and the underestimate is permanent. The simplest repair acts at random with a small probability $\epsilon$:

$$\pi\_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon/|\mathcal{A}| & a = \mathrm{argmax}\_{a'} Q(s, a'), \\\\ \epsilon/|\mathcal{A}| & \textrm{otherwise}. \end{cases}$$

<p align="right">(14.3.6)</p>

<a id="epsilon_greedy" name="epsilon_greedy"></a>

This is the $\epsilon$-greedy policy. It explores with probability $\epsilon$ and otherwise takes the greedy action, breaking ties in the argmax uniformly at random. The function draws one uniform number to decide which, then picks a random action or a random member of the set of maximizers:

<a id="qlearning-the-implementation-3" name="qlearning-the-implementation-3"></a>

```python
def epsilon_greedy(q, epsilon, rng):  #@save
    """Explore with probability epsilon, else act greedily on the values q."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    # Ties are coin flips: np.argmax would always pick action 0 on a zero
    # table, and an agent that only ever moves left never finds the goal.
    return int(rng.choice(np.flatnonzero(q == q.max())))
```

A table that knows nothing should explore a lot, and a table that is nearly right should mostly exploit. We therefore let $\epsilon$ fall over training. `linear_schedule` turns a start value, an end value and a number of steps into a function of the step that interpolates linearly and then holds the end value:

<a id="qlearning-the-implementation-2" name="qlearning-the-implementation-2"></a>

```python
def linear_schedule(start, end, num_steps):  #@save
    """step -> value, interpolated from start to end, then held at end."""
    return lambda step: end + (start - end) * max(0.0, 1.0 - step / num_steps)
```

#### The Learning Loop <a id="the-learning-loop" name="the-learning-loop"></a>

`q_learning` runs the update [Eq. 14.3.2](#q_learning) with the terminal mask. It takes the table `Q` and a table of visit counts `visits`, and changes both in place. The counts set each pair's step size through the function `alpha(n)`, and afterward they record which pairs were tried. The exploration rate is a function `epsilon(k)` of the episode, by default falling from $1$ to $0.05$ over the first half of training and held at $0.05$ after that. The loop body chooses an action, observes one transition, and changes one entry by $\alpha\delta$; the function yields the return of each episode:

<a id="qlearning-the-implementation-4" name="qlearning-the-implementation-4"></a>

```python
def q_learning(seed, Q, visits, env, num_episodes, gamma,  #@save
               alpha=lambda n: 1 / (1 + 0.1 * n), epsilon=None):
    """Tabular Q-learning; updates Q in place, yields each episode's return.
    `alpha(n)` is the step size at the n-th visit of a pair; `epsilon(k)` is
    the exploration rate in episode k (default: 1 to 0.05 over the first
    half of the episodes, then held)."""
    rng = np.random.default_rng(seed)
    if epsilon is None:
        epsilon = linear_schedule(1.0, 0.05, num_episodes // 2)
    env.reset(seed=seed)
    for episode in range(num_episodes):
        s, done, ret = env.reset()[0], False, 0.0
        while not done:
            a = epsilon_greedy(Q[s], epsilon(episode), rng)
            s_next, r, terminated, truncated, _ = env.step(a)
            visits[s, a] += 1
            delta = r + gamma * (1 - terminated) * Q[s_next].max() - Q[s, a]
            Q[s, a] += alpha(visits[s, a]) * delta
            s, done, ret = s_next, terminated or truncated, ret + r
        yield ret
```

Every cell in this section is plain NumPy, because a table needs only index arithmetic. We train one table per seed for $4{,}000$ episodes and plot the return of each episode:

<a id="qlearning-the-implementation-5" name="qlearning-the-implementation-5"></a>

```python
Q = np.zeros((num_seeds, mdp.num_states, mdp.num_actions))
visits = np.zeros_like(Q)
returns = np.array([list(q_learning(k, Q[k], visits[k], env, num_episodes,
                                    gamma)) for k in range(num_seeds)])
d2l.plot_curves({'Q-learning': returns}, xlabel='episode',
                ylabel='return per episode', smooth=200)
```

Each point of the curve averages the $200$ episodes that end there, so the curve starts at episode $200$; the band spans the seeds. The return stays near zero while successes are rare, rises as value flows back from the goal, and flattens near $0.5$ after the exploration rate reaches its floor at episode $2{,}000$.

#### The Learned Table and the Exact Solution <a id="the-learned-table-and-the-exact-solution" name="the-learned-table-and-the-exact-solution"></a>

Is a return near $0.5$ good? The optimal policy of [Section 14.2](#sec_valueiter) reaches the goal within the $100$-step limit about $73\\%$ of the time. It maximizes the discounted return, which rewards speed, so a policy that ignores the discount succeeds about one point more often. The training curve, moreover, measures the behavior policy, which still acts at random one step in twenty, so it does not grade the table itself.

Because the model is known here, we can grade the table exactly. With $\gamma = 1$ and a reward of $1$ only at the goal, the value of the start state is the probability of reaching the goal. Run for $100$ sweeps from zero, `policy_evaluation` of [Section 14.2](#sec_valueiter) computes the probability of reaching it within $100$ steps, and `success` wraps this for a policy given as one row of action probabilities per state. The mask `live` marks the cells where the agent acts, and `greedy` holds each table's greedy policy. The cell prints each table's value error and action-value error, the largest value a greedy action gives up under $Q^\ast$, the exact success rates, the success of $\pi^\ast$ acting at random with probability $0.05$, and the steps a run used:

<a id="qlearning-reading-the-curve-honestly-1" name="qlearning-reading-the-curve-honestly-1"></a>

```python
lake1 = d2l.TabularMDP.from_gym(env, 1.0)    # gamma = 1: V(s0) = P(goal)
success = lambda pi: d2l.policy_evaluation(lake1, pi, 100)[-1][0]
live = ~np.isin(env.unwrapped.desc.flatten(), [b'H', b'G'])  # agent acts
greedy = np.eye(mdp.num_actions)[Q.argmax(axis=-1)]    # (seed, s, a)
optimal = np.eye(mdp.num_actions)[pi_star]
taxed = 0.95 * optimal + 0.05 / mdp.num_actions        # pi* at epsilon = 0.05
v_err = np.abs(Q.max(axis=-1) - V_star).max(axis=-1)   # one entry per seed
q_err = np.abs(Q - Q_star)[:, live].max(axis=(1, 2))
regret = (V_star - (greedy * Q_star).sum(-1)).max(-1)  # what greedy gives up
wins = [success(g) for g in greedy]
for name, per_seed in [('max_s |V_Qhat(s) - V*(s)|', v_err),
                       ('max_(s,a) |Qhat - Q*|', q_err),
                       ('max_s V*(s) - Q*(s, greedy)', regret),
                       ('greedy success in 100 steps', wins)]:
    print(f'{name:>27}: {np.round(per_seed, 3)}')
steps = np.median(visits.sum(axis=(1, 2)))
print(f'success of pi* {success(optimal):.3f}, of pi* at epsilon = 0.05 '
      f'{success(taxed):.3f}; median environment steps {steps:,.0f}')
```

The third line is zero for every seed: in no cell does a learned greedy action lose value under $Q^\ast$, so each greedy policy is optimal up to ties and succeeds with the exact $73\\%$ of $\pi^\ast$. This is the typical run, not a guarantee at this budget. In about one run in eight some greedy action is still suboptimal after $4{,}000$ episodes, usually at little cost (success $71\\%$ to $74\\%$). In the rare worst case the agent still prefers *right* at the start and succeeds less than half the time. The two best actions there differ by less than $0.01$ in $Q^\ast$, the run's estimates were low, and a low estimate is corrected slowly, because the greedy rule tries that action only when it explores. The value error stays within about $0.03$ of $V^\ast$ across seeds. The action-value error is several times larger, about $0.05$ to $0.17$: the entries of actions the greedy policy does not take are updated mainly when the agent explores, so they average fewer targets.

Forced to act at random one step in twenty, $\pi^\ast$ itself succeeds only about $54\\%$ of the time. The plateau of the training curve near $0.5$ is this cost of exploration, not a defect of the table.

A run typically uses about $96{,}000$ environment steps. Value iteration certified $V^\ast$ after $164$ sweeps of $64$ backups, about $10{,}500$ backups, but the two counts measure different things: a backup reads a whole row of the transition table, while a step reveals one sampled successor. Exercise [Samples against backups](#ex_qlearning-samples-backups) compares the two with these information requirements made explicit.

The learned values and arrows of the first seed, next to the exact solution:

<a id="qlearning-reading-the-curve-honestly-2" name="qlearning-reading-the-curve-honestly-2"></a>

```python
d2l.show_grid(env.unwrapped.desc, np.stack([Q[0].max(-1), V_star]),
              np.stack([Q[0].argmax(-1), pi_star]),
              titles=['Q-learning, seed 0', 'value iteration'])
```

The learned arrows reproduce the slip-aware strategy of [Section 14.2](#sec_valueiter) except at cell $6$, where Q-learning commands *right* and $\pi^\ast$ commands *left*. Cell $6$ lies between the holes $5$ and $7$, and the two commands have equal values under $Q^\ast$, so the disagreement is a different resolution of an exact tie. The values are most accurate in the cells the agent visits often and coarser in the rarely visited top-right corner.

#### Step-Size Schedules Compared <a id="step-size-schedules-compared" name="step-size-schedules-compared"></a>

On calm ice the targets carry no transition noise, and the contraction argument above allows the constant step $\alpha = 0.9$. One eighth of the episode budget then almost always suffices, and here the greedy policy of the final table reaches the goal in every episode:

<a id="qlearning-reading-the-curve-honestly-3" name="qlearning-reading-the-curve-honestly-3"></a>

```python
calm = gym.make('FrozenLake-v1', is_slippery=False)
table = np.zeros((mdp.num_states, mdp.num_actions))
calm_visits = np.zeros_like(table)
list(q_learning(0, table, calm_visits, calm, 512, gamma,  # fills table
                alpha=lambda n: 0.9))
print(f'calm ice, 512 episodes ({calm_visits.sum():,.0f} steps), alpha = 0.9: '
      f'greedy policy succeeds '
      f'{d2l.evaluate(calm, lambda s, rng: int(table[s].argmax()), 100):.0%}')
```

The calm-ice run takes about $3{,}500$ environment steps, against about $96{,}000$ for a run on slippery ice. In the rare run that fails, the agent has reached the goal too seldom for its value to flow back to the start, an exploration failure that [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) studies. Transition noise, not the learning rule, sets most of the cost. On slippery ice the step size matters. We compare three schedules on the same seeds by tracking one entry, $Q(s\_0, \textrm{left})$, whose exact value $0.180$ is the value of the start under $\pi^\ast$. The plot shows the median over seeds with a band from the smallest to the largest:

<a id="qlearning-reading-the-curve-honestly-4" name="qlearning-reading-the-curve-honestly-4"></a>

```python
a0 = int(pi_star[0])          # FrozenLake's actions: left, down, right, up
trace = {}
for name, alpha in [('0.9 (constant)', lambda n: 0.9),
                    ('1/(1 + 0.1 n)', lambda n: 1 / (1 + 0.1 * n)),
                    ('1/(1 + n)', lambda n: 1 / (1 + n))]:
    runs = []
    for seed in range(num_seeds):
        Qa = np.zeros_like(Q[0])  # updated in place: read after each episode
        runs.append([Qa[0, a0] for _ in q_learning(
            seed, Qa, np.zeros_like(Qa), env, num_episodes, gamma, alpha)])
    trace[f'alpha = {name}'] = np.array(runs)
    print(f'alpha = {name:>14}: final estimates {np.round(runs, 3)[:, -1]}')
print(f'peak of each 1/(1 + 0.1 n) run:  '
      f'{np.round(trace["alpha = 1/(1 + 0.1 n)"].max(axis=1), 3)}')
d2l.plot_curves(trace, xlabel='episode', ylabel='estimate of Q(s0, left)',
                reference=Q_star[0, a0])
```

The constant step never settles. Each target moves the estimate by $90\\%$ of its error, so after $4{,}000$ episodes the final estimates scatter widely around $0.180$, from near $0.05$ to above $0.25$. The default schedule ends within about $0.02$ of the exact value in the typical run. The schedule $1/(1 + n)$ satisfies the Robbins–Monro conditions as well, yet every run stays below $0.03$, a sixth of the exact value, at this budget, because the early targets, computed from a table of zeros, keep their full weight. This is the slow rate that Even-Dar and Mansour predict. The conditions guarantee the limit; they do not choose a schedule for a finite budget.

#### Feedback between Estimation and Data Collection <a id="feedback-between-estimation-and-data-collection" name="feedback-between-estimation-and-data-collection"></a>

The behavior policy depends on the current estimates, so errors in the estimates change which data are collected next. If $Q(s, a)$ is too large, the $\epsilon$-greedy policy selects $a$ more often and gathers transitions whose targets pull the estimate down. If $Q(s, a)$ is too small, the action is tried only when the agent explores, and, as the run above showed, the error is corrected slowly. Overestimates are thus self-correcting and underestimates are not, which is why the low run above took so long to change its first action.

At a fixed point of the update, the expected correction vanishes for every pair the behavior policy visits: $Q(s, a) = (\mathcal{T}Q)(s, a)$ there. This is not yet the optimality equation, because the maximum inside $\mathcal{T}Q$ still ranges over entries that are never visited and hence never constrained. A table can satisfy the equations on the visited pairs and still be wrong, which is why the convergence result needs every pair to be tried. An agent learning from a fixed log of transitions loses this feedback entirely; the next chapter returns to that case.

### Off-Policy Learning <a id="off-policy-learning" name="off-policy-learning"></a>

The maximum in the target makes Q-learning learn about one policy while following another. The two subsections below name that property and the bias that comes with it.

#### The Off-Policy Target and SARSA <a id="the-off-policy-target-and-sarsa" name="the-off-policy-target-and-sarsa"></a>

The $\max\_{a'}$ in [Eq. 14.3.3](#eq_td_error) evaluates a greedy continuation regardless of the action the behavior policy takes next at $s'$. Q-learning is therefore *off-policy*: it estimates the values of the greedy policy while the data come from the exploring policy $\pi\_e$. The on-policy alternative bootstraps from the action $a'$ that the behavior policy actually selects at $s'$,

$$\delta = r + \gamma\\, Q(s', a') - Q(s, a).$$

<p align="right">(14.3.7)</p>

<a id="eq_qlearning_sarsa" name="eq_qlearning_sarsa"></a>

The method is called *SARSA*, after the tuple $(s, a, r, s', a')$ that each update uses (Rummery & Niranjan, 1994; Sutton & Barto, 2018). For a fixed behavior policy, the expected SARSA update has the Bellman expectation equation of $\pi\_e$ as its fixed point, so SARSA learns $Q^{\pi\_e}$, the values of the exploring policy with its random actions included. On the slippery lake, a SARSA agent that keeps $\epsilon = 0.05$ would value the cells next to holes below what $\pi^\ast$ achieves there, because its own random steps sometimes fall in. Q-learning can explore persistently and still report a greedy policy that agrees with $\pi^\ast$, as it did above. The same property lets it learn from older experience, from another agent or from a fixed log, as long as the data cover the pairs the greedy policy needs. With networks in place of the table this flexibility can make learning unstable, as the next chapter shows.

#### Maximization Bias <a id="maximization-bias" name="maximization-bias"></a>

The maximum of noisy estimates tends to exceed the maximum of their means, because the maximum picks out the entries whose errors happen to be positive. Since the maximum is convex, $\mathbb{E}[\max\_{a'} \hat{Q}(s', a')] \geq \max\_{a'} \mathbb{E}[\hat{Q}(s', a')]$, and every target that bootstraps from a noisy row inherits this *maximization bias*. The step-size traces above show it. Under the default schedule, the estimate of $Q(s\_0, \textrm{left})$ first climbs above $0.180$ and only then settles. Without noise the estimate could not do this. From a table of zeros, with rewards that are never negative, every exact backup can only raise the values toward $Q^\ast$, so value iteration approaches $0.180$ from below. The median trace instead sits at about $0.22$ or above from episode $500$ to episode $1{,}500$; noise, passed through the maximum, has pushed it up. The peaks of the printed runs lie between about $0.2$ and $0.33$, and over twelve seeds most runs overshoot in this way, by a few hundredths to more than a tenth. The constant step, whose estimates are noisier, overshoots further, to about $0.5$ for much of the first thousand episodes.

The bias shrinks as the tabular estimates converge, but it can persist under function approximation, where the noise does not vanish. Double Q-learning keeps two estimators, uses one to select the maximizing action and the other to evaluate it, and so removes the upward bias, although its estimates can be low (vanHasselt, 2010). Exercise [Maximization bias in a two-state task](#ex_qlearning-maximization-bias) builds it on a task where the bias misleads the agent.

### Planning in a Learned Model <a id="planning-in-a-learned-model" name="planning-in-a-learned-model"></a>

Q-learning uses each transition once. It moves one entry and discards the sample, and the next time the goal's value changes, the old transition is not there to carry the change backward. The same transitions can instead be counted. Let $N(s, a, s')$ count the observed transitions from $s$ under $a$ to $s'$, and $N(s, a) = \sum\_{s'} N(s, a, s')$. The counts give an estimated model,

$$
\begin{aligned}
\hat{P}(s' \mid s, a) &= \frac{N(s, a, s')}{N(s, a)}, \\
\hat{r}(s, a) &= \frac{1}{N(s, a)} \sum\_{\textrm{visits of } (s, a)} r,
\end{aligned}
$$

the empirical frequency of each successor and the mean reward of each pair. Value iteration on $(\hat{P}, \hat{r})$, treating the estimate as if it were exact, is called *certainty equivalence*. It turns the problem without a model back into the problem of [Section 14.2](#sec_valueiter).

`Counts` wraps an environment: it passes every step through unchanged and records $N(s, a, s')$ and the summed rewards. Since `q_learning` touches the environment only through `reset` and `step`, it runs unchanged on the wrapper and learns the same table as it would without the wrapper. `learned_model` divides the counts into $\hat{P}$ and $\hat{r}$ and returns them as a `d2l.TabularMDP`. Rows of pairs that were never tried stay zero, so the planner treats them as worthless dead ends:

<a id="qlearning-planning-in-a-learned-model-1" name="qlearning-planning-in-a-learned-model-1"></a>

```python
class Counts(gym.Wrapper):
    """Pass every step through and count it: N[s, a, s'] and summed rewards."""
    def __init__(self, env):
        super().__init__(env)
        n_s, n_a = env.observation_space.n, env.action_space.n
        self.N, self.R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))

    def reset(self, **kwargs):
        self.s, info = self.env.reset(**kwargs)
        return self.s, info

    def step(self, a):
        s_next, r, terminated, truncated, info = self.env.step(a)
        self.N[self.s, a, s_next] += 1
        self.R[self.s, a] += r
        self.s = s_next
        return s_next, r, terminated, truncated, info

def learned_model(counts, gamma):
    """Certainty equivalence: the empirical kernel and mean rewards."""
    n = np.maximum(counts.N.sum(axis=-1), 1)   # unvisited pairs: zero rows
    return d2l.TabularMDP(counts.N / n[..., None], counts.R / n, gamma)
```

How much better is the model's use of the data? We give Q-learning a short budget of $500$ episodes and a longer one of $2{,}000$, each a full run with its own exploration schedule. On the transitions of each run we compare two tables: the one Q-learning learned, and the action values of the estimated model, which are one backup of its value-iteration solution. `grade` returns a table's sup-norm value error against `V_star` and the exact success of its greedy policy, computed by `success`:

<a id="qlearning-planning-in-a-learned-model-2" name="qlearning-planning-in-a-learned-model-2"></a>

```python
def grade(Q, V_star, success):   # sup-norm error, success of greedy policy
    return (np.abs(Q.max(axis=-1) - V_star).max(),
            success(np.eye(Q.shape[-1])[Q.argmax(axis=-1)]))

for budget in [500, 2000]:
    rows = []
    for seed in range(num_seeds):
        counts, Qs = Counts(env), np.zeros((mdp.num_states, mdp.num_actions))
        list(q_learning(seed, Qs, np.zeros_like(Qs), counts, budget,
                        gamma))                    # fills Qs and the counts
        model = learned_model(counts, gamma)
        Q_model = model.backup(d2l.value_iteration(model, 500)[-1])
        rows.append([counts.N.sum(), *grade(Qs, V_star, success),
                     *grade(Q_model, V_star, success)])
    n, err_q, win_q, err_m, win_m = np.median(rows, axis=0)
    print(f'{budget} episodes, median {n:,.0f} steps '
          f'(medians over {num_seeds} seeds)')
    print(f'  Q-learning:        max |V - V*| {err_q:.3f}, success {win_q:.3f}')
    print(f'  planning in model: max |V - V*| {err_m:.3f}, success {win_m:.3f}')
```

With little data, about $10{,}000$ steps, the planned greedy policy is the better one. It typically reaches the goal about two times in three, against about one in two for Q-learning's, and it was at least as good in about nine runs out of ten. The worst-case value error at this budget is set by a few rarely visited cells. It is usually smaller for the model, but not always, and the five runs printed here happen to favor Q-learning. With about $47{,}000$ steps both greedy policies are optimal in most runs, and the planned values are about twice as accurate. They were better in nearly every seed, and about as accurate as Q-learning's tables after twice as many episodes. The reason is the one the worked transition showed. Q-learning moves value backward one transition per visit, using targets computed from a table that was wrong when the transition arrived. The model keeps every transition, and each of the few hundred sweeps of value iteration propagates the goal's reward through all of them. Exercise [Batch TD against Monte Carlo](#ex_qlearning-batch-td-monte-carlo) shows the same effect in a two-state process.

The model has costs of its own. It stores $|\mathcal{S}|^2 |\mathcal{A}|$ counts, here about a thousand numbers and for a large state space far too many, and every new batch of data means solving it again. The planner also trusts the estimate completely: a pair that was never tried looks worthless, and a pair that was tried once and got lucky looks better than it is. [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) fits such a model on Pendulum with regression in place of counts and plans in it.

The agent can now learn optimal action values from samples alone and act on them, or turn the same samples into a model and plan. Both rest on how it collects data, and the $\epsilon$-greedy rule used here is crude. Forced to act at random one step in twenty, even $\pi^\ast$ succeeds only about $54\\%$ of the time instead of $73\\%$, and a greedy table needs a finite set of actions to maximize over. [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration) asks whether a different rule can learn as much while losing less; later in the chapter the policy itself becomes the object that is learned.

### Summary <a id="summary-3" name="summary-3"></a>

Q-learning replaces the expectation in the Bellman backup by one observed transition and moves the visited entry a step $\alpha$ along the temporal-difference error $\delta$. The expected step is a damped value-iteration step, and because the Bellman operator contracts, tabular Q-learning converges to $Q^\ast$ when every pair is tried infinitely often and the step sizes satisfy the Robbins–Monro conditions. It is a semi-gradient method: gradient descent on the squared temporal-difference error converges elsewhere when transitions are random, the double-sampling problem. On the slippery lake its greedy tables are optimal in the typical run, the step-size schedule decides how fast it gets there, and the maximum in the target makes it off-policy and biases its estimates upward while they are noisy. Counting the same transitions and planning in the estimated model gives more accurate values from the same data, at the cost of storing and solving the model.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_qlearning-batch-td-monte-carlo" name="ex_qlearning-batch-td-monte-carlo"></a>**Batch TD against Monte Carlo.** A Markov reward process is an MDP
   without actions: each state has a fixed distribution over the reward
   and the successor state. One such process has two
   nonterminal states $x$ and $y$, and $\gamma = 1$. A batch holds eight
   episodes: one moves from $x$ to $y$ with reward $0$ and then terminates
   with reward $0$; six start in $y$ and terminate with reward $1$; one
   starts in $y$ and terminates with reward $0$. TD(0) is the state-value
   form of [Eq. 14.3.3](#eq_td_error) without the maximum,
   $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Compute the Monte Carlo estimates of $V(x)$ and $V(y)$ from the
       batch, and the values to which TD(0) converges when it replays the
       batch many times with a small step size.
    1. Which pair of estimates has the smaller squared error on the eight
       observed returns?
    1. Estimate the transition probabilities and the expected rewards of
       the process by counting, and solve its Bellman equation exactly.
       Which of the two pairs of estimates does the solution reproduce?
    1. Which pair would you expect to predict the returns of future
       episodes from $x$ better, and under which assumption about the
       process?

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Example 6.4.*

1. <a id="ex_qlearning-truncation-termination" name="ex_qlearning-truncation-termination"></a>**Truncation treated as termination.** A task has one state and one
   action, pays reward $1$ at every step, and never terminates. A time
   limit truncates every episode after $H$ steps, as `FrozenLake-v1` does
   after $100$. A faulty implementation masks the bootstrap with
   `terminated or truncated` instead of `terminated`.
    1. With decaying step sizes, the estimate converges to the value at
       which the expected update over the $H$ transitions of an episode
       vanishes. Find this value as a function of $\gamma$ and $H$, and
       compare it with the correct value $1/(1 - \gamma)$ at
       $\gamma = 0.95$ and $H = 100$. Which discount factor does the
       faulty implementation effectively use?
    1. Suppose instead that the time limit is part of the task, so that
       the return really ends after $H$ steps. Show that no single number
       is the correct value of the state. Add the number $h$ of remaining
       steps to the state, as in problem [Time limits](#ex_mdp-time-limits)
       of [Section 14.1](#sec_mdp). Find the value of each state $(s, h)$, and show
       that the mask `terminated or truncated` is then correct.

1. <a id="ex_qlearning-greedy-sarsa" name="ex_qlearning-greedy-sarsa"></a>**Greedy SARSA and Q-learning.** SARSA replaces the maximum in
   [Eq. 14.3.3](#eq_td_error) by the value of the action $a'$ that the behavior
   policy selects at $s'$, as in [Eq. 14.3.7](#eq_qlearning_sarsa). An
   implementation selects $a'$ before it updates $Q(s, a)$ and then takes
   $a'$ at the next step. Suppose that both methods select actions
   greedily on their current tables and break ties by the same fixed rule.
   Are SARSA and Q-learning then the same algorithm, making the same action
   selections and the same updates? If they differ, construct a transition
   of the calm lake and table values for which the two methods select
   different actions at the next step.

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercise 6.12.*

1. <a id="ex_qlearning-double-sampling-counterexample" name="ex_qlearning-double-sampling-counterexample"></a>[code] **The double-sampling counterexample.** ● Build a three-state
   MDP with one action per state. From state $s$, the action gives reward
   $0$ and moves to $u\_1$ or $u\_2$ with probability $1/2$ each. From $u\_1$,
   it gives reward $1$ and terminates; from $u\_2$, it gives reward $0$ and
   terminates. Write $Q(s)$, $Q(u\_1)$ and $Q(u\_2)$ for the three entries.
    1. Differentiate one term of the sampled objective
       [Eq. 14.3.4](#q_learning_optimization_problem) with respect to the table.
       Which entries have nonzero derivatives, and which of these
       derivatives does the semi-gradient update [Eq. 14.3.3](#eq_td_error) drop?
    1. Write down $Q^\ast$ for the three entries.
    1. With $d$ uniform over the three pairs, write the population
       objective [Eq. 14.3.5](#eq_double_sampling) explicitly and minimize it in
       closed form as a function of $\gamma$. Which entries does the
       minimizer distort relative to $Q^\ast$, and in which direction?
    1. Visit the three pairs equally often and run, with a decaying step
       size, both the semi-gradient update and stochastic gradient descent
       on the full derivative of part (a). Confirm that each converges to
       the point predicted in parts (b) and (c).
    1. Suppose that the environment can be reset to $s$, so that every
       visit to $s$ yields two independent successors. Use one of them in
       the target and the other in the derivative of part (a). Show that
       the resulting stochastic gradient is unbiased for the gradient of
       the squared Bellman residual, and confirm by simulation that it
       converges to $Q^\ast$.

1. <a id="ex_qlearning-step-sizes" name="ex_qlearning-step-sizes"></a>[code] **Step sizes under a finite budget.** ● The section compares a
   constant step size with schedules $\alpha = 1/(1 + c\\, n)$ for
   $c = 0.1$ and $c = 1$, where $n$ counts the visits to the entry,
   including the current one. For the analysis, treat the targets that
   one entry receives as independent draws with mean $m$ and variance
   $\sigma^2$.
    1. For a constant $\alpha$, find the variance of the estimate after
       many updates. Evaluate it at $\alpha = 0.9$ for
       $Q(s\_0, \textrm{left})$, taking as targets $r + \gamma V^\ast(s')$ with
       $s'$ drawn from `mdp.P[0, a0]` and `V_star` from the section, and
       compare the resulting standard deviation with the spread of the
       final constant-step estimates that the section prints around the
       exact value $0.180$. Which assumption of the analysis fails for this
       entry, and where does the rest of the spread come from?
    1. For $c = 1$, write the estimate after $n$ visits as a weighted sum
       of the initial value and the $n$ targets. Which weight does the
       zero initialization receive?
    1. For general $c$, write the weight of the $k$-th target after $n$
       visits as a product, and compare the logarithm of the product with
       an integral to show that the weight grows like $k^{1/c - 1}$ in $k$
       for large $k \leq n$. How does $c = 0.1$ treat the targets that were
       computed from the early, inaccurate table?
    1. Sweep $c \in \\{0.01, 0.03, 0.1, 0.3, 1\\}$ on the slippery lake,
       five seeds each, and plot against $c$ both the final error
       $|\hat{Q}(s\_0, \textrm{left}) - Q^\ast(s\_0, \textrm{left})|$ and the
       sup-norm error $\\|\hat{Q} - Q^\ast\\|\_\infty$ over all entries. Explain
       the shape of the curves with parts (a) and (c). Do the two error
       measures select the same $c$?

1. <a id="ex_qlearning-samples-backups" name="ex_qlearning-samples-backups"></a>[code] **Samples against backups.** ● Take `Q_star` as ground truth.
    1. Record $\\|\hat{Q} - Q^\ast\\|\_\infty$ after every episode of
       `q_learning` on the slippery lake and plot it against the number of
       environment steps, which the `visits` ledger counts. On the same
       axes, plot the error of value iteration, with $Q\_k$ = `mdp.backup`
       of the $k$-th iterate of `d2l.value_iteration`, against the number
       of Bellman backups at $64$ per sweep. How many backups does value
       iteration need to reach the error that Q-learning reaches after
       $4000$ episodes?
    1. Run `q_learning` on `Counts(env)`, and after $100$, $400$, $1000$
       and $4000$ episodes solve `learned_model` with
       `d2l.value_iteration`, as in the section. Add the error of the
       model's action values to the plot at the same environment steps.
       How many environment steps does the model need to reach the error
       of Q-learning after $4000$ episodes, and how many backups does each
       solve of the model cost?
    1. Value iteration consumes model backups, Q-learning consumes
       environment steps, and the estimated model of part (b) consumes
       both. Suppose that one environment step costs as much computation
       as $b$ backups. Using your measurements, find for which range of
       $b$ each of the three methods reaches the error of Q-learning after
       $4000$ episodes at the lowest total cost. Which of the methods
       remain available to an agent that cannot read the transition
       kernel?

1. <a id="ex_qlearning-maximization-bias" name="ex_qlearning-maximization-bias"></a>[code] **Maximization bias in a two-state task.** ● Every episode
   starts in state $s\_0$, which offers two actions: *right* terminates with
   reward $0$, and *left* moves to state $s\_1$ with reward $0$. In $s\_1$,
   each of $m$ actions terminates with a reward drawn from
   $\mathcal{N}(-0.1, 1)$, so *left* is a mistake. Use $\gamma = 1$, the
   constant step size $\alpha = 0.1$, zero initial values, and
   `epsilon_greedy` with $\epsilon = 0.1$.
    1. Implement tabular Q-learning for $m = 10$, and plot against the
       episode index the fraction of runs that take *left* in $s\_0$,
       averaged over $1000$ runs of $300$ episodes. What fraction would an
       $\epsilon$-greedy agent acting on $Q^\ast$ show?
    1. Double Q-learning (vanHasselt, 2010) keeps two tables $Q\_1$
       and $Q\_2$, acts $\epsilon$-greedily on $Q\_1 + Q\_2$, and flips a fair
       coin at each transition. On heads it updates
       $\displaystyle Q\_1(s, a) \leftarrow Q\_1(s, a) + \alpha \big( r + \gamma\\, Q\_2(s', \mathrm{argmax}\_{a'} Q\_1(s', a')) - Q\_1(s, a) \big),$
       and on tails it applies the same update with the two tables
       exchanged. Add its curve to the plot.
    1. Every reward reachable through *left* has a negative mean. Explain
       how Q-learning's estimate of $Q(s\_0, \textrm{left})$ nevertheless
       becomes positive. Predict how the Q-learning curve changes for
       $m = 1$ and for $m = 100$, and check. Which part of the effect at
       $m = 100$ comes from noisy estimates, and which from actions that
       have never been tried?

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Example 6.7.*

1. <a id="ex_qlearning-cliff-walking" name="ex_qlearning-cliff-walking"></a>[code] **SARSA and Q-learning on the cliff.** ● In `CliffWalking-v1`
   the agent crosses a $4 \times 12$ grid from the bottom-left corner to
   the bottom-right one. Every step costs $-1$, and a step into the cliff
   along the bottom edge costs $-100$ and returns the agent to the start.
   Use $\gamma = 1$, the constant step size $\alpha = 0.5$ and a constant
   $\epsilon = 0.1$.
    1. Write `sarsa`, a copy of `q_learning` that selects the next action
       $a'$ with `d2l.epsilon_greedy` before the update, uses it in the
       target [Eq. 14.3.7](#eq_qlearning_sarsa), and then takes it. Train both methods for
       $500$ episodes on ten seeds and plot the return per episode.
    1. Follow the greedy policy of each final table from the start. Which
       path does each method learn, and how long is it? Which method
       collects more reward while it learns, and why do the two answers
       differ?
    1. Let $\epsilon$ fall to zero over training. What happens to the two
       learned paths, and which values does each method learn in the
       limit?

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Example 6.6.*

[Discussions](https://d2l.discourse.group/t/36797)

