# Deep Reinforcement Learning — Part 1 of 2

Part 1 of 2 of [Deep Reinforcement Learning](21_chapter_deep-reinforcement-learning.md).

## Actor-Critic Methods and Multi-Step Returns <a id="sec_actorcritic" name="sec_actorcritic"></a>

The agent of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) learns to balance the pole, but it learns late. Each of its updates waits for eight whole episodes, up to 4,000 steps of balancing, and only then asks of every action whether the rest of its episode went better than expected. The Q-learning agent of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) needed no such patience: it changed one table entry after every transition, using its own estimate of what came next in place of the rest of the episode. Can a policy-gradient agent learn the same way?

It can, and the piece it needs is already in hand. The learned baseline $\hat{V}$ of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) is trained to predict the reward-to-go, the discounted sum of the rewards that follow a state. If it predicts the rest of the episode, the agent need not wait for it: one reward plus the prediction at the next state can stand in for the sampled tail. The policy then becomes the *actor* and the value estimate its *critic*. Barto et al. (1983) built the first such pair for this very cart-pole problem, and the "adaptive critic element" of their paper gave the critic its name.

The substitution trades the randomness of the future for the error of the critic. This section works out that trade: what a single transition can tell the actor, how much of the sampled tail to keep, and how the trade comes out on CartPole, where the critic's error turns out to matter more than the variance it removes. Most methods in the rest of this chapter carry a critic of some kind, and the estimator built here, a geometric mix of one-step and many-step targets, is the one PPO uses.

<a id="actor-critic-actor-critic-and-the-credit-assignment-dial-1" name="actor-critic-actor-critic-and-the-credit-assignment-dial-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="actor-critic-actor-critic-methods-and-multi-step-returns-1" name="actor-critic-actor-critic-methods-and-multi-step-returns-1"></a>

```python
import gymnasium as gym
```

<a id="actor-critic-actor-critic-methods-and-multi-step-returns-2" name="actor-critic-actor-critic-methods-and-multi-step-returns-2"></a>

```python
torch.set_num_threads(1)
```

We keep the task and the agent of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl). CartPole's state is four numbers, the cart's position and velocity and the pole's angle and angular velocity; its two actions push the cart left or right; every step with the pole up pays $1$; and an episode is cut off after 500 steps, so the largest possible return is 500. The discount is $\gamma = 0.99$. The agent is `ActorCritic.mlp`, a policy network and a value network with one hidden layer of 64 units each, each with its own Adam optimizer. The main training runs below take 150 updates of eight episodes each, up to 600,000 environment steps. The new hyperparameter `critic_steps` sets how many regression passes the critic takes per batch, and `grad_clip` caps the norm of the actor's gradient; both are explained with the training loop.

<a id="actor-critic-actor-critic-and-the-credit-assignment-dial-2" name="actor-critic-actor-critic-and-the-credit-assignment-dial-2"></a>

```python
gamma, num_updates, batch_episodes = 0.99, 150, 8
num_seeds, critic_steps, grad_clip = 3, 20, 0.5
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

### The Temporal-Difference Advantage <a id="the-temporal-difference-advantage" name="the-temporal-difference-advantage"></a>

#### Bootstrapping the Reward-to-Go <a id="bootstrapping-the-reward-to-go" name="bootstrapping-the-reward-to-go"></a>

To see what the critic can replace, write out one step of the reward-to-go:

$$\hat{G}\_t = r\_t + \gamma\\, \hat{G}\_{t+1}.$$

The learned baseline is regressed toward the reward-to-go, so $\hat{V}(s\_{t+1})$ predicts the very quantity that $\hat{G}\_{t+1}$ samples. Instead of waiting for the sample, we substitute the prediction, $\hat{G}\_t \approx r\_t + \gamma \hat{V}(s\_{t+1})$. The weight on the score at step $t$ was $\hat{G}\_t - \hat{V}(s\_t)$; after the substitution it becomes

$$\delta\_t = r\_t + \gamma\\, \hat{V}(s\_{t+1}) - \hat{V}(s\_t),$$

<p align="right">(15.1.1)</p>

<a id="eq_td_error_v" name="eq_td_error_v"></a>

with $\hat{V}(s\_{t+1}) = 0$ when $s\_{t+1}$ is terminal. This *temporal-difference (TD) error* compares two predictions of the same return: one made at $s\_t$, and one made a step later with a real reward in hand.

The TD error of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) had the same form with one difference. Q-learning bootstraps on the best continuation, $\max\_{a'} \hat{Q}(s', a')$, because it estimates the optimal values; here the bootstrap is the current policy's own continuation value, as in the SARSA target of that section. The terminal mask follows `terminated`, not `truncated`: a time limit stops the observation without ending the task, so the value of the state at a cut is not zero ([Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp)). `td_target` computes the target $r\_t + \gamma \hat{V}(s\_{t+1})$ for every transition of a `Batch`, the flat record of transitions and episode boundaries that `d2l.rollout` fills ([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)), from any function that maps states to values. It returns a NumPy array, so the critic's gradient does not flow through the target.

<a id="actor-critic-the-td-error" name="actor-critic-the-td-error"></a>

```python
@d2l.add_to_class(d2l.Batch)  #@save
def td_target(self, bootstrap, gamma):
    """r_t + gamma (1 - terminated) V(s'), by a numpy bootstrap."""
    return self.rew + gamma * (1 - self.term) * bootstrap(self.next_obs)
```

As in the reward-to-go estimator of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), the actor's update omits the factor $\gamma^t$ that would discount late steps of an episode relative to early ones.

#### One Transition by Hand <a id="one-transition-by-hand" name="one-transition-by-hand"></a>

Three numbers show what the new weight says. Suppose the critic predicts $100$ at every state, the value $1/(1-\gamma)$ of balancing forever at $\gamma = 0.99$. On a step on which the pole stays up, $\delta\_t = 1 + 0.99 \cdot 100 - 100 = 0$: the step went as predicted, and the action taken is neither encouraged nor discouraged. On the step on which the pole falls, the episode terminates, the bootstrap is masked, and $\delta\_t = 1 - 100 = -99$: the action that ended the episode is pushed down hard.

A freshly initialized critic predicts values near $0$ everywhere. Then every step gives $\delta\_t \approx 1$, whether its action kept the pole up or dropped it. Every action taken is pushed up by the same amount, and the actor learns little until the critic can tell the two apart.

#### An Exact Critic Gives the Advantage <a id="an-exact-critic-gives-the-advantage" name="an-exact-critic-gives-the-advantage"></a>

With a perfect critic, the TD error estimates the same quantity as the Monte Carlo weight. Suppose for a moment that $\hat{V} = V^\pi$. The action value satisfies $Q^\pi(s, a) = r(s, a) + \gamma \sum\_{s'} P(s' \mid s, a)\\, V^\pi(s')$, the Bellman equation of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) written with $V^\pi$. Averaging [Eq. 15.1.1](#eq_td_error_v) over the next state therefore gives

$$
\begin{aligned}
\mathbb{E}\big[ \delta\_t \mid s\_t, a\_t \big] &= r(s\_t, a\_t) + \gamma \sum\_{s'} P(s' \mid s\_t, a\_t)\\, V^{\pi}(s') - V^{\pi}(s\_t) \\
&= Q^{\pi}(s\_t, a\_t) - V^{\pi}(s\_t).
\end{aligned}
$$

The right-hand side is the advantage $A^\pi(s\_t, a\_t)$, how much better the action taken is than the policy's average at that state. The learned baseline of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) estimated it with $\hat{G}\_t - \hat{V}(s\_t)$. One transition, with one reward and two critic evaluations, gives an unbiased sample of the advantage, where the Monte Carlo weight needed the entire rest of the episode.

During training $\hat{V}$ is not equal to $V^\pi$, and then $\delta\_t$ is a biased estimate of the advantage. The zero-mean identity of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) says that anything fixed before the action may be subtracted from the weight without moving the gradient's mean. It covers $\hat{V}(s\_t)$, which depends on the current state only. It does not cover $\hat{V}(s\_{t+1})$, which depends on the action through the next state, so the critic's error at the states the actions lead to enters the update as bias (exercise [Bias of the bootstrapped weight](#ex_actor-critic-why-baseline-argument-does)). This bias comes on top of the tilt that dropping $\gamma^t$ already introduces ([Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines)).

The critic's own update is sampled policy evaluation. Policy evaluation in [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) applied the Bellman expectation backup, whose fixed point is $V^\pi$. Regressing $\hat{V}(s\_t)$ toward $r\_t + \gamma \hat{V}(s\_{t+1})$ replaces that expectation by one sampled transition, just as Q-learning replaced the optimality backup by a sample. The critic estimates the value of the current policy and the actor improves the policy against that estimate, so actor-critic is an approximate form of the generalized policy iteration of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter). Because the regression target contains $\hat{V}$ itself, the gradient is taken through the prediction $\hat{V}(s\_t)$ and not through the target. Such an update is called a *semi-gradient* step: its expected update is not the gradient of any fixed objective.

#### The Chain Example <a id="the-chain-example" name="the-chain-example"></a>

How much variance does the bootstrap remove, and how much bias does it add? A small chain answers both in closed form. Take ten states $0, 1, \ldots, 9$. From state $s$ the agent always moves to $s+1$, and the transition out of state $9$ ends the episode and pays $1$. Every reward carries independent Gaussian noise of standard deviation $\sigma = 0.15$, and $\gamma = 0.97$. The critic is wrong by $e(s) = 0.5\\,(1 - s/9)^2$: badly at the start, not at all at the end. TD learning from a zero initialization tends to produce errors of this shape, because the reward at the end reaches the late states first.

A target that samples $n$ rewards and then bootstraps from the critic at state $n$ inherits the critic's error there, discounted, and the noise of $n$ rewards. Its bias and variance are

$$\textrm{bias} = \gamma^n e(n), \qquad \textrm{variance} = \sigma^2\\, \frac{1 - \gamma^{2n}}{1 - \gamma^2},$$

for $n \leq 9$; the Monte Carlo target, $n = 10$, has no bias. At $n = 1$ the bias is $0.38$ and the variance $0.02$; at $n = 10$ the bias is zero and the variance $0.17$. The mean squared error, bias squared plus variance, falls from $0.17$ at $n = 1$ to $0.10$ at $n = 4$ and rises back to $0.17$ at $n = 10$.

The best depth lies in the interior because deeper targets bootstrap from better-known states. A critic wrong by the same $0.5$ at every state would make the error monotone over the bootstrapped depths (exercise [Optimal bootstrap depth](#ex_actor-critic-optimal-bootstrap-depth)). Figure: The family of bootstrapped targets draws the family of targets and the measured curves.

![The family of bootstrapped targets. Left: backup diagrams of depth one, two, $n$ and to termination, where the green node marks the state at which a target stops sampling and trusts the critic, with the weights $(1-\lambda)\lambda^{n-1}$ that the $\lambda$-return of this section puts on them at $\lambda = 0.9$; right: bias, variance and mean squared error of the depth-$n$ target on the ten-state chain of the text, measured over $20{,}000$ rollouts, with the smallest error at $n = 4$.](img/mdl-rl-td-mc-spectrum.svg)

<a id="fig_rl_td_mc_spectrum" name="fig_rl_td_mc_spectrum"></a>

### The Actor-Critic Update <a id="the-actor-critic-update" name="the-actor-critic-update"></a>

#### Two Updates from One Number <a id="two-updates-from-one-number" name="two-updates-from-one-number"></a>

Both learners now update from the same scalar. Write $w$ for the critic's parameters and $\hat{V}\_w$ for the critic. After the transition $(s\_t, a\_t, r\_t, s\_{t+1})$ the two updates are

$$w \leftarrow w + \alpha\\, \delta\_t\\, \nabla\_w \hat{V}\_w(s\_t), \qquad \theta \leftarrow \theta + \eta\\, \delta\_t\\, \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t),$$

<p align="right">(15.1.2)</p>

<a id="eq_actor_critic" name="eq_actor_critic"></a>

with step size $\alpha$ for the critic, as for TD learning in [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), and $\eta$ for the actor, as for the policy gradient in [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient). The critic's update is the semi-gradient step toward the one-step target. The actor's update is the policy-gradient step of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) with $\delta\_t$ as the weight. One number does both jobs: $\delta\_t$ tells the critic how wrong its prediction was, and it tells the actor whether the action just taken turned out better or worse than the critic expected (Figure: The actor-critic loop: one transition produces one TD error, which…). Because $\delta\_t$ needs a single transition, [Eq. 15.1.2](#eq_actor_critic) can be applied at every step while the agent acts, the way Q-learning updated its table, and nothing has to terminate before learning starts.

![The actor-critic loop: one transition produces one TD error, which corrects the critic's prediction and weights the actor's step.](img/mdl-rl-actor-critic-loop.svg)

<a id="fig_rl_actor_critic_loop" name="fig_rl_actor_critic_loop"></a>

The critic's target moves with both networks. An actor step changes the values the critic should predict, and a critic step changes its own targets. If the actor moves faster than the critic can follow, the actor is weighted by the errors of a stale critic. Konda & Tsitsiklis (2000) proved that actor-critic converges, for linear critics and decaying step sizes, when the critic's step sizes shrink more slowly than the actor's, so that the critic keeps up with the current policy. The loop below gets the same effect by giving the critic several regression passes per batch.

#### The Batched Loop <a id="the-batched-loop" name="the-batched-loop"></a>

The code does not apply [Eq. 15.1.2](#eq_actor_critic) after every transition. It keeps the eight-episode batches of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) and changes what happens to each batch. The critic first takes `critic_steps` regression passes toward the batch's one-step targets, recomputing the targets from the current critic before every pass. Regression toward targets that contain the regressor's own predictions is called *fitted TD*, and recomputing the targets makes them a moving target. The actor then takes one step weighted by the TD errors of the refitted critic. We call this loop a batched one-step actor-critic. Its best-known relative is the advantage actor-critic of Mnih et al. (2016), which weights the same score by $n$-step advantages and adds an entropy bonus. The original, A3C, ran many workers asynchronously. The synchronous form that implementations now use, *A2C*, takes one joint gradient step per rollout collected from many environments in parallel.

The actor's weight is the raw TD error, not normalized within the batch as the Monte Carlo weight of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) was, because of the way Adam scales its steps. Adam divides each gradient coordinate by the square root of a running average of its past squares, an average that with the default decay remembers about a thousand steps, longer than our 150 updates. Its first steps therefore have about the same size whatever the scale of the weights, and later steps shrink only when the gradients shrink below their early size. As the critic improves, the TD errors fall from a standard deviation of about $3$ early in training to $0.1$ or less near the ceiling, by then mostly the critic's own noise, and Adam's steps fall with them, about eightfold over a run. Normalized TD errors would keep the gradient near its early size, and Adam would keep taking large steps in directions set by that noise (exercise [Gradient norms and the cap](#ex_actor-critic-gradient-norms)).

Early in training the raw weights, and with them the actor's gradient, are larger than a normalized weight would give. We cap the gradient's norm at $0.5$, a common value. Under Adam the cap does not limit the size of a step; it limits how much these large early batches count in Adam's running averages. `policy_step_clip` is the `policy_step` of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation), one gradient step on the weighted log-probabilities of the batch's actions, with the cap added; it returns the norm measured before the cap.

<a id="actor-critic-a2c-by-name-1" name="actor-critic-a2c-by-name-1"></a>

```python
def actor_loss(ac, obs, act, weight):
    """-(1/n) sum_t w_t log pi(a_t|s_t), the loss of d2l.policy_step."""
    w, obs, act = (torch.as_tensor(x) for x in (weight, obs, act))
    return -(w * ac.log_prob(obs, act)).mean()

def policy_step_clip(ac, obs, act, weight, clip=grad_clip):
    """d2l.policy_step with the actor's gradient norm capped at `clip`;
    returns the norm measured before the cap."""
    loss = actor_loss(ac, obs, act, weight)
    ac.opt_pi.zero_grad()
    loss.backward()
    gnorm = nn.utils.clip_grad_norm_(ac.policy.parameters(), clip)
    ac.opt_pi.step()
    return float(gnorm)
```

The loss alone is `actor_loss`, which the probe at the end of the section reuses.

`train` is the loop. Each update collects a batch with `d2l.rollout`, asks a function `weight(ac, b)` for the actor's weight at every step of the batch `b`, takes one capped actor step with these weights, and yields the number of environment steps taken so far, the batch's mean return, and the actor's gradient norm before the cap. The weight function also fits the critic, so the loop stays the same for every estimator of this section and only the weight changes. The actor-critic weight is `td_weight`: `d2l.fit_value` ([Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl)) takes one Adam step on the squared error between the critic's predictions and a target vector, `ac.value_np` evaluates the critic on a batch of states, and after the critic's passes the weight is the raw TD error of the refitted critic.

<a id="actor-critic-a2c-by-name-5" name="actor-critic-a2c-by-name-5"></a>

```python
def train(seed, ac, weight, num_updates=num_updates,
          batch_episodes=batch_episodes):
    """Batched policy gradient with the per-step weights weight(ac, b);
    yields (env steps, mean return of the batch, actor grad norm)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        gnorm = policy_step_clip(ac, b.obs, b.act, weight(ac, b))
        steps += len(b)
        yield steps, float(b.episode_returns().mean()), gnorm

def td_weight(ac, b):
    """Actor-critic: refit the critic toward its one-step target, then
    weight each step by the raw TD error of the refitted critic."""
    for _ in range(critic_steps):   # fresh target, one pass, repeat
        d2l.fit_value(ac, b.obs, b.td_target(ac.value_np, gamma))
    return b.td_target(ac.value_np, gamma) - ac.value_np(b.obs)
```

Fitting the critic before computing the actor's weights is a choice. A2C and most GAE implementations compute the TD errors with the critic that was current when the batch was collected, and update both networks afterward. With one critic step per rollout, as in A2C, the order hardly matters. With twenty passes per batch it can: the refitted critic is much closer to $V^\pi$ on the batch's own states, so the actor's weights, which here rest entirely on the critic, carry less of its error (exercise [Critic passes and the order of the updates](#ex_actor-critic-critic-passes) compares the two orders).

Fresh batches help the critic in a second way. Each batch comes from the current policy and from the states it visits, so a critic error that matters to the current behavior is likely to meet relevant transitions in the next batch. This feedback does not guarantee convergence: semi-gradient TD with a nonlinear critic can diverge even on its own policy's data (Tsitsiklis & VanRoy, 1997). Trained on replayed transitions of older policies, the same update combines function approximation, bootstrapping and off-policy data, the *deadly triad* of Sutton & Barto (2018), and divergence becomes common; [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn) takes up that case.

#### Bootstrapped and Monte Carlo Weights on CartPole <a id="bootstrapped-and-monte-carlo-weights-on-cartpole" name="bootstrapped-and-monte-carlo-weights-on-cartpole"></a>

Does the bootstrapped weight learn faster than the Monte Carlo weight it replaces? The reference is REINFORCE with a learned baseline, the loop of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), written as a second weight function, `mc_weight`, so that the two arms share every other line. Two more details keep only the weight different: the actor's step goes through `policy_step_clip`, and the critic takes the same `critic_steps` regression passes per batch, here toward the fixed Monte Carlo targets $\hat{G}\_t$. As in [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), `truncation_bootstrap` adds the critic's discounted value at a time-limit cut to the reward-to-go, `d2l.standardize` standardizes the weights within the batch, and the weights are computed before the critic's passes; the actor and the critic are separate networks, so this order does not change the actor's step.

<a id="actor-critic-a2c-by-name-4" name="actor-critic-a2c-by-name-4"></a>

```python
def mc_weight(ac, b):
    """REINFORCE with a learned baseline: the standardized Monte Carlo
    advantage G - V, after which the critic fits G."""
    G = (b.reward_to_go(gamma)
         + b.truncation_bootstrap(gamma, ac.value_np))   # time limits
    w = d2l.standardize(G - ac.value_np(b.obs))
    d2l.fit_value(ac, b.obs, G, num_steps=critic_steps)
    return w
```

We train three seeds of each and plot the batch's mean return against the number of environment steps, the measure of cost that the rest of the chapter uses. `d2l.plot_curves` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) draws the median over seeds with a band from the lowest to the highest seed. Seeds take different numbers of steps per update, so `d2l.on_grid` first interpolates every run onto a common grid of steps.

<a id="actor-critic-a2c-by-name-6" name="actor-critic-a2c-by-name-6"></a>

```python
runs = {'REINFORCE + baseline': np.array(
    [list(train(s, cartpole_agent(s), mc_weight)) for s in range(num_seeds)])}
```

Now we train the `'actor-critic'` arm with `td_weight` on the same three seeds,
interpolate both arms onto a common step `grid` with `d2l.on_grid`, and plot
the median batch return and min–max band across seeds:

<a id="actor-critic-a2c-by-name-9" name="actor-critic-a2c-by-name-9"></a>

```python
runs['actor-critic'] = np.array(
    [list(train(s, cartpole_agent(s), td_weight)) for s in range(num_seeds)])
grid = np.arange(0, 250_001, 5_000)
d2l.plot_curves({name: d2l.on_grid(r, grid, 1) for name, r in runs.items()},
                xlabel='environment steps', ylabel='mean return of the batch',
                x=grid, reference=500)
```

To read the plot by seed, we count the steps each run takes until the mean return of its last ten batches first reaches 450, and how often the cap on the actor's gradient was active. `steps_to` finds the first such step in a run's rows; [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) uses it again.

<a id="actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-2" name="actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-2"></a>

```python
def steps_to(run, level, window):  #@save
    """Env steps at which the mean return of the last `window` rows of
    run = [(env step, return, ...), ...] first reaches `level`; inf if it
    never does."""
    mean = np.convolve(run[:, 1], np.ones(window) / window, 'valid')
    hit = np.flatnonzero(mean >= level)
    return run[hit[0] + window - 1, 0] if len(hit) else np.inf
```

Applying `steps_to(run, 450, 10)` to each seed in `runs` summarizes how many
thousand environment steps each arm needs to sustain a mean return of 450 over
ten batches, alongside the fraction of updates where the actor gradient norm
exceeded `grad_clip`:

<a id="actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1" name="actor-critic-bootstrapped-and-monte-carlo-weights-on-cartpole-1"></a>

```python
for name, r in runs.items():
    k = [f'{steps_to(run, 450, 10) / 1000:.0f}' for run in r]
    print(f'{name:>20}: 450 after {", ".join(k)} thousand steps; '
          f'cap active {(r[:, :, 2] > grad_clip).mean():.0%}')
```

The Monte Carlo weight reaches the ceiling first on at least two of the three seeds shown. Three seeds are a small sample; over 40 seeds, with the same twenty critic passes per batch, REINFORCE reached 450 first on at least 35, typically with roughly a sixth to a third fewer environment steps, and no REINFORCE run ended far below the ceiling, while two actor-critic runs did. The cap is active on a fifth to two fifths of actor-critic's updates and on none of REINFORCE's, whose normalized weights keep the gradient small.

On CartPole the bootstrap does not even make the runs steadier. The reward is a deterministic $+1$ per step, and the bootstrap at the time limit already replaces the long tail of every cut episode by the critic's value, so the Monte Carlo weight is far less noisy than its worst case. What remains is the critic's bias, and it is largest while the critic is young, the phase in which actor-critic falls behind. The uniform $\delta\_t \approx 1$ of an untrained critic is the extreme case.

#### The Two Weights on Shared Batches <a id="the-two-weights-on-shared-batches" name="the-two-weights-on-shared-batches"></a>

If the bootstrap does not speed up learning here, what does it change? We measure both weights on the same batches. The cell below reruns the actor-critic arm for one seed with a weight that calls `td_weight` and, at every update, also records the standard deviation of the TD error and of the Monte Carlo advantage `A_mc`, the weight of `mc_weight` before standardization.

<a id="actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later" name="actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later"></a>

```python
trace = []   # per update: std of the TD error, std of the MC advantage

def traced_td_weight(ac, b):
    """td_weight, recording the spread of both weights on its batch."""
    delta = td_weight(ac, b)
    A_mc = (b.reward_to_go(gamma)   # G of mc_weight, minus V
            + b.truncation_bootstrap(gamma, ac.value_np) - ac.value_np(b.obs))
    trace.append((delta.std(), A_mc.std()))
    return delta

for _ in train(0, cartpole_agent(0), traced_td_weight):
    pass
trace = np.array(trace)
```

From `trace`, we compare the median standard deviation of the TD error against
that of the Monte Carlo advantage over the first 10 and last 50 updates,
compute their median variance ratio, and plot both per-batch variances on a
logarithmic scale:

<a id="actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1" name="actor-critic-why-the-critic-s-moving-target-is-survivable-here-and-fatal-later-1"></a>

```python
for name, rows in (('first 10', trace[:10]), ('last 50', trace[-50:])):
    print(f'{name:>8} updates: std of the TD error {np.median(rows[:, 0]):.2f}'
          f', of the MC advantage {np.median(rows[:, 1]):.2f}')
print(f'median variance ratio, MC over TD: '
      f'{np.median((trace[:, 1] / trace[:, 0]) ** 2):.0f}x')
d2l.plot_curves({'TD error': trace[:, 0] ** 2, 'MC advantage': trace[:, 1] ** 2},
                xlabel='update', ylabel='variance of the weight', smooth=10,
                yscale='log')
```

On the same transitions, the Monte Carlo advantage has two to three times the TD error's standard deviation in the first updates, a variance five to ten times larger, and over the whole run its variance is a few tens of times the TD error's; the plot's scale is logarithmic. The TD error depends on one reward and one transition; the Monte Carlo advantage depends on every reward and transition left in the episode. Both variances drop sharply once nearly every episode reaches the 500-step cut: the TD error's because the critic is then accurate, the Monte Carlo advantage's because the bootstrap replaces the tail of every cut episode by the critic's value.

The variance saving is real, but on CartPole it is not what limits learning. REINFORCE averages eight episodes per update and normalizes its weights, and with a well-fitted baseline that suffices; the critic's bias, by contrast, slows every update until the critic catches up.

The bootstrap's lasting advantage is structural: the TD error needs one transition, so an update can come before the episode ends. In a continuing task the return never arrives, and in a task whose episodes last thousands of steps, eight episodes per update take tens of thousands of steps. There a critic is the only option (exercise [Fully online](#ex_actor-critic-fully-online) builds the fully online form). Between these extremes lies a dial: bootstrap after several steps instead of one, and keep most of the variance saving while taking on less of the critic's bias.

### Multi-Step Returns and GAE <a id="multi-step-returns-and-gae" name="multi-step-returns-and-gae"></a>

#### n-Step Returns <a id="n-step-returns" name="n-step-returns"></a>

The one-step target and the Monte Carlo return are the endpoints of a family. Include $n$ sampled rewards and then bootstrap from the critic:

$$\hat{G}^{(n)}\_t = r\_t + \gamma\\, r\_{t+1} + \cdots + \gamma^{n-1} r\_{t+n-1} + \gamma^n\\, \hat{V}(s\_{t+n}),$$

<p align="right">(15.1.3)</p>

<a id="eq_nstep_return" name="eq_nstep_return"></a>

and use $\hat{G}^{(n)}\_t-\hat{V}(s\_t)$ as the advantage estimate. For $n=1$ this is $\delta\_t$; when $n$ reaches the end of the episode, it is the Monte Carlo advantage. Each additional step discounts the critic's error by another factor $\gamma$ and evaluates it at a later state, and adds another sampled reward and transition. This is the trade of the chain example, where $n = 4$ balanced the two.

#### The $\lambda$-Return and the Telescoping Identity <a id="the-return-and-the-telescoping-identity" name="the-return-and-the-telescoping-identity"></a>

Rather than pick one depth, we can average them all, with geometric weights that make the average computable:

$$\hat{A}^{\textrm{GAE}}\_t = (1 - \lambda) \sum\_{n=1}^{\infty} \lambda^{n-1} \big( \hat{G}^{(n)}\_t - \hat{V}(s\_t) \big), \qquad \lambda \in [0, 1].$$

<p align="right">(15.1.4)</p>

<a id="eq_lambda_return" name="eq_lambda_return"></a>

The weights $(1-\lambda)\lambda^{n-1}$ sum to one. At $\lambda = 0$ all weight is on the one-step estimate. On an episode that terminates, every depth past the end equals the Monte Carlo advantage, so as $\lambda \to 1$ the mixture tends to the Monte Carlo advantage. Written this way, the estimator seems to need every depth computed separately. It does not, because the mixture collapses.

**Proposition.** The mixture is a discounted sum of TD errors:

$$
\hat{A}^{\textrm{GAE}}\_t = \sum\_{l=0}^{\infty} (\gamma\lambda)^l\\, \delta\_{t+l}.
$$

<p align="right">(15.1.5)</p>

<a id="eq_gae_deltas" name="eq_gae_deltas"></a>

**Proof.** Each depth telescopes into TD errors: $\sum\_{l=0}^{n-1} \gamma^l \delta\_{t+l} = \sum\_{l=0}^{n-1} \gamma^l r\_{t+l} + \gamma^n \hat{V}(s\_{t+n}) - \hat{V}(s\_t) = \hat{G}^{(n)}\_t - \hat{V}(s\_t)$, the interior $\hat{V}$ terms cancelling in pairs. Substitute this into [Eq. 15.1.4](#eq_lambda_return) and swap the two sums: the pair $(n, l)$ with $l \lt  n$ contributes $(1-\lambda)\lambda^{n-1} \gamma^l \delta\_{t+l}$, so $\hat{A}^{\textrm{GAE}}\_t = \sum\_{l \ge 0} \gamma^l \delta\_{t+l}\\, (1-\lambda) \sum\_{n \ge l+1} \lambda^{n-1}$. The inner geometric sum is $\lambda^l$. $\blacksquare$

The identity turns an average over all depths into one backward pass over the episode, linear in its length, which is how implementations compute it (Schulman et al., 2016). On an episodic task the sums stop at termination, where $\hat{V} = 0$ and no rewards follow, so every $\delta$ past the end is zero and the infinite sum is also the finite one.

#### GAE as a Backward Scan <a id="gae-as-a-backward-scan" name="gae-as-a-backward-scan"></a>

The sum [Eq. 15.1.5](#eq_gae_deltas) is an algorithm for *generalized advantage estimation* (GAE): compute the TD errors, then accumulate them backward with factor $\gamma\lambda$, restarting at every episode boundary. The method `Batch.backward_scan` of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), which computes the reward-to-go by the recurrence $\hat{G}\_t = r\_t + \gamma \hat{G}\_{t+1}$, already implements this recurrence; only its input and its factor change.

<a id="actor-critic-gae-in-one-old-function-1" name="actor-critic-gae-in-one-old-function-1"></a>

```python
@d2l.add_to_class(d2l.Batch)  #@save
def gae(self, value_fn, gamma, lam):
    """GAE(gamma, lam): the reward-to-go scan, run on the TD errors."""
    delta = self.td_target(value_fn, gamma) - value_fn(self.obs)
    return self.backward_scan(delta, gamma * lam)
```

Both endpoints are identities that we can check on a batch. At $\lambda = 0$ the scan returns the TD errors themselves. At $\lambda = 1$, on episodes that terminate, the telescoping runs to termination and returns the reward-to-go minus the baseline, the Monte Carlo advantage of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines).

<a id="actor-critic-gae-in-one-old-function-2" name="actor-critic-gae-in-one-old-function-2"></a>

```python
env = gym.make('CartPole-v1')
env.reset(seed=0)
fresh = cartpole_agent(0)
b = d2l.rollout(env, fresh.act, 8, np.random.default_rng(0))
V = fresh.value_np(b.obs)
delta = b.td_target(fresh.value_np, gamma) - V
assert np.allclose(b.gae(fresh.value_np, gamma, 0.0), delta)
assert np.allclose(b.gae(fresh.value_np, gamma, 1.0),
                   b.reward_to_go(gamma) - V, atol=1e-4)
print('lambda = 0 is the TD error; lambda = 1 is the Monte Carlo advantage')
```

The $\lambda = 1$ identity needs episodes that terminate. On an episode cut off by the time limit, `gae` bootstraps the missing future through its last TD error, while `reward_to_go` treats the future as empty until `truncation_bootstrap` adds it back; the untrained policy above drops the pole long before the cut, so the assertion holds. The same backward sum has an online form, TD($\lambda$), which keeps a decaying *eligibility trace* per critic parameter and suits agents that learn from a stream without storing episodes (Sutton, 1988; Elsayed et al., 2024).

### Bias and Variance of the $\lambda$-Return <a id="bias-and-variance-of-the-return" name="bias-and-variance-of-the-return"></a>

#### The $\lambda$ Sweep <a id="the-sweep" name="the-sweep"></a>

Which $\lambda$ trains best? The dial needs a new weight and a new critic target. The actor is weighted by the GAE advantage, and the critic is fitted toward the $\lambda$-return, the advantage plus the value it is measured from, which `lambda_return` computes; at $\lambda = 0$ it is the one-step target of `td_weight`. [Section 15.2](#sec_ppo) fits its critic the same way.

<a id="actor-critic-the-lambda-sweep-1" name="actor-critic-the-lambda-sweep-1"></a>

```python
@d2l.add_to_class(d2l.Batch)  #@save
def lambda_return(self, value_fn, gamma, lam):
    """The critic's target for GAE: the advantage plus the value it is
    measured from."""
    return self.gae(value_fn, gamma, lam) + value_fn(self.obs)
```

`gae_weight(lam)` returns the weight function of one setting of the dial, and `gae_run` trains one seed with it. Unlike `td_weight`, the weight is standardized, because near $\lambda = 1$ it has the scale of the Monte Carlo advantage, with a variance of several tens, and raw weights would hit the cap at large $\lambda$ and not at small $\lambda$. The budget is short, 50 updates of four episodes, so the comparison shows which estimator helps an agent whose critic is still being learned.

<a id="actor-critic-measuring-the-dial-1" name="actor-critic-measuring-the-dial-1"></a>

```python
lams = [0.0, 0.5, 0.9, 0.95, 1.0]

def gae_weight(lam):
    """The weight of GAE(gamma, lam), standardized so that every lam steps
    alike; the critic first fits the lambda-return."""
    def weight(ac, b):
        for _ in range(critic_steps):
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        return d2l.standardize(b.gae(ac.value_np, gamma, lam))
    return weight

def gae_run(seed, lam):
    """The returns of one short run: 50 updates of four episodes."""
    return [ret for _, ret, _ in train(seed, cartpole_agent(seed),
                                       gae_weight(lam), num_updates=50,
                                       batch_episodes=4)]

sweep = {lam: d2l.run_seeds(gae_run, 5, lam=lam) for lam in lams}
```

For each $\lambda$ in `sweep`, we report the best 20-update moving-average
return per seed (along with the cross-seed median) and plot the median batch
return across the 50 updates:

<a id="actor-critic-measuring-the-dial-2" name="actor-critic-measuring-the-dial-2"></a>

```python
for lam, r in sweep.items():
    best = np.array([np.convolve(c, np.ones(20) / 20, 'valid').max()
                     for c in r])
    print(f'lambda = {lam:4}: best 20-update window, '
          f'median {np.median(best):5.1f}, seeds {np.round(np.sort(best))}')
d2l.plot_curves({f'lambda = {lam:g}': np.median(r, axis=0)
                 for lam, r in sweep.items()},
                xlabel='update', ylabel='median return of the batch',
                smooth=10, reference=500)
```

In the median over seeds, $\lambda = 0$ and $\lambda = 0.5$ reach a best 20-update window of about 150 to 250, far below the ceiling, while $\lambda \geq 0.9$ reaches about twice as high. Individual seeds overlap across this divide, so we compare medians. On a short budget the critic is wrong for most of training, and the estimators that lean on it least learn fastest. This is the CartPole comparison above seen from the other end: on CartPole a young critic's bias costs more than the variance it removes.

#### A Frozen-Policy Probe <a id="a-frozen-policy-probe" name="a-frozen-policy-probe"></a>

Training curves mix the quality of the estimator with optimization and changing data. To examine the estimator alone, we freeze a partly trained agent, draw many batches at its fixed parameters, and compare the policy-gradient estimate of each $\lambda$ with a reference. The reference is the mean of the $\lambda = 1$ estimates over all draws. When the episodes terminate before the time limit, this approximates the unbiased Monte Carlo gradient without a model of the environment (exercise The $\lambda$-return recursion treats truncated episodes). `grad_vec` returns the gradient of one batch's weighted log-probabilities as a flat vector.

<a id="actor-critic-measuring-the-dial-3" name="actor-critic-measuring-the-dial-3"></a>

```python
def grad_vec(ac, b, w):
    """The actor's gradient on batch b with weights w, as one flat vector."""
    g = torch.autograd.grad(actor_loss(ac, b.obs, b.act, w),
                            list(ac.policy.parameters()))
    return np.concatenate([x.numpy().ravel() for x in g])
```

Next, `freeze` trains a fresh agent with `td_weight` for `warmup=40`
actor-critic updates (about a quarter of a full run) so we can inspect its
policy-gradient estimates while its critic is still inaccurate:

<a id="actor-critic-a-frozen-policy-probe-2" name="actor-critic-a-frozen-policy-probe-2"></a>

```python
def freeze(seed, warmup=40):
    """An agent after `warmup` actor-critic updates: its critic still
    wrong."""
    ac = cartpole_agent(seed)
    for _ in train(seed, ac, td_weight, num_updates=warmup):
        pass
    return ac
```

`probe` draws 200 batches of four episodes at a frozen agent and returns, for every $\lambda$, the bias of the mean estimate and the variance of a single estimate, the bias relative to the reference's length and the variance relative to its squared length. Their sum, bias squared plus variance, is the expected squared error of one draw.

<a id="actor-critic-measuring-the-dial-4" name="actor-critic-measuring-the-dial-4"></a>

```python
def probe(ac, seed, num_draws=200):
    """Relative bias and variance of the batch gradient for every lambda,
    against the mean of the lambda = 1 estimates."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    draws = {lam: [] for lam in lams}
    for _ in range(num_draws):
        b = d2l.rollout(env, ac.act, 4, rng)
        for lam in lams:
            draws[lam].append(grad_vec(ac, b, b.gae(ac.value_np, gamma, lam)))
    u = {lam: np.stack(d) for lam, d in draws.items()}
    u_ref = u[1.0].mean(axis=0)   # the many-rollout reference
    bias = [np.linalg.norm(u[l].mean(0) - u_ref) for l in lams]
    var = [((u[l] - u[l].mean(0)) ** 2).sum(1).mean() for l in lams]
    return (np.array(bias) / np.linalg.norm(u_ref),
            np.array(var) / (u_ref ** 2).sum())
```

One frozen agent is a single draw from many possible ones, and the best $\lambda$ for one agent depends on how wrong its particular critic is. We therefore freeze eight agents and report, per $\lambda$, the median over agents of the bias, of the variance, and of the error divided by the same agent's error at $\lambda = 1$:

<a id="actor-critic-a-frozen-policy-probe-1" name="actor-critic-a-frozen-policy-probe-1"></a>

```python
stats = np.array([probe(freeze(s), s) for s in range(8)])  # agent, stat, lam
err = stats[:, 0] ** 2 + stats[:, 1]
ratio = err / err[:, -1:]
for i, lam in enumerate(lams):
    print(f'lambda = {lam:4}: bias {np.median(stats[:, 0, i]):4.2f}, '
          f'variance {np.median(stats[:, 1, i]):4.2f}, '
          f'error / error at 1: {np.median(ratio[:, i]):4.2f}')
hits = np.isin(np.array(lams)[err.argmin(axis=1)], [0.9, 0.95]).sum()
print(f'{hits} of {len(stats)} agents have their smallest error at lambda = 0.9 '
      f'or 0.95')
```

Across the eight frozen agents, the median error is smallest at $\lambda = 0.9$ or $0.95$, roughly half to three fifths of the error at $\lambda = 1$. It also lies below the error at $\lambda = 0$, by a margin that varies a great deal from run to run. From $\lambda = 0$ to $\lambda = 1$ the bias falls to zero and the variance rises more than tenfold, most of the rise in the last step, where the weight $(\gamma\lambda)^l$ of distant TD errors stops decaying. Individual agents vary: most have their smallest error at $0.9$ or $0.95$, and in the others a smaller $\lambda$ wins, as the proposition below predicts for a critic that is already accurate. The $\lambda = 1$ row has zero bias by construction, because its own mean is the reference. The common default in PPO implementations is $\lambda = 0.95$ (Schulman et al., 2017).

#### The Source of the Interior Optimum <a id="the-source-of-the-interior-optimum" name="the-source-of-the-interior-optimum"></a>

Why should the best $\lambda$ lie strictly between the endpoints? A perfect critic gives the answer by contrast.

**Proposition.** Let the critic be exact, $\hat{V} = V^\pi$, and let episodes have no time limit. Then every $\lambda$ gives an unbiased estimate of $A^\pi(s\_t, a\_t)$, and

$$
\mathbb{E}\big[ (\hat{A}^{\textrm{GAE}}\_t)^2 \mid s\_t, a\_t \big] = \sum\_{l \geq 0} (\gamma\lambda)^{2l}\\, \mathbb{E}\big[ \delta\_{t+l}^2 \mid s\_t, a\_t \big],
$$

so the error of the estimate is smallest at $\lambda = 0$.

**Proof.** With an exact critic the TD error at any state has mean zero given that state: $\mathbb{E}[\delta\_{t+l} \mid s\_{t+l}] = \sum\_a \pi(a \mid s\_{t+l})\\, Q^\pi(s\_{t+l}, a) - V^\pi(s\_{t+l}) = 0$, by the identity of the previous section averaged over the action. By the Markov property this holds also given the whole history up to $s\_{t+l}$, which for $l \geq 1$ includes $s\_t$, $a\_t$ and every earlier TD error. So every term with $l \geq 1$ in [Eq. 15.1.5](#eq_gae_deltas) has mean zero given $(s\_t, a\_t)$, and the estimate's mean is $\mathbb{E}[\delta\_t \mid s\_t, a\_t] = A^\pi(s\_t, a\_t)$. For $k \lt  l$ the cross term $\mathbb{E}[\delta\_{t+k}\\, \delta\_{t+l} \mid s\_t, a\_t]$ vanishes for the same reason, leaving the sum of squares. Each squared term is nonnegative and its weight $(\gamma\lambda)^{2l}$ grows with $\lambda$, while the mean does not change, so the mean squared error grows with $\lambda$. $\blacksquare$

With an exact critic, the sampled tail only adds noise, and the one-step TD error is best. An interior optimum therefore measures the critic's error: it exists because the critic is wrong, and it should move toward $\lambda = 0$ as the critic improves, which exercise [Bias of GAE](#ex_actor-critic-bias-of-gae) tests at a frozen policy. The default $\lambda = 0.95$ is in this sense a statement about how accurate critics usually are during training.

#### A Critic or a Group Baseline <a id="a-critic-or-a-group-baseline" name="a-critic-or-a-group-baseline"></a>

A learned critic is one way to estimate the advantage. [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) met another, the group baseline, which compares several samples from the same start state with one another. Which one to use follows from the trade of this section. A critic is the better estimator where rewards arrive at every step, episodes are long, and states are cheap to evaluate: its error shrinks as it learns, and it lets an update come before the episode ends. A group baseline is the better estimator where each episode ends in a single reward and samples are expensive, as when a language model answers a prompt and a checker grades the answer. A critic would have to predict the final grade from every prefix of every response, a hard regression problem of its own, while the other responses to the same prompt give a baseline with no second network. GRPO, whose weights [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) derived, makes this choice.

Deployed actor-critic implementations also do not collect whole episodes. They step many environments in parallel for a fixed number of steps, cut every segment there whether or not its episodes have ended, and update. The cut is handled like a time limit: the last TD error of an unfinished segment bootstraps from the critic's value at the cut, which is what `td_target` does on a truncated episode, and the backward scan of `gae` restarts at every cut. Fixed-length segments make the interval between updates independent of the episode length, the structural property of the bootstrap that whole-episode batches leave unused.

We can now update a policy from a single transition and choose how much of the sampled tail to keep: the TD error for one step, the $\lambda$-return for a geometric mix of all depths, and GAE to compute the mix in one backward pass. On CartPole the best choice keeps most of the tail, $\lambda$ near $0.95$, because the critic is young for much of training. Two limits of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) remain: every batch is used for one actor step and then discarded, and nothing bounds how far that step moves the policy. [Section 15.2](#sec_ppo) takes up both.

### Summary <a id="summary" name="summary"></a>

An actor-critic method weights the policy gradient by the TD error of a learned critic instead of the sampled return. With an exact critic the TD error is an unbiased one-transition sample of the advantage; with a learned one it trades the variance of the sampled tail for the critic's bias, and the critic's own update is a semi-gradient step of sampled policy evaluation. On CartPole, with equal critic budgets, the Monte Carlo weight reaches the ceiling in fewer environment steps, because the young critic's bias does more harm than the variance it removes; the bootstrap's lasting advantage is that an update needs no finished episode. The $n$-step returns and the $\lambda$-return interpolate between the two weights, and GAE computes the $\lambda$-return as a backward scan of TD errors. At a frozen policy the error is smallest near $\lambda = 0.9$ to $0.95$; with an exact critic it would be smallest at $\lambda = 0$, so the interior optimum measures the critic's error.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_actor-critic-why-baseline-argument-does" name="ex_actor-critic-why-baseline-argument-does"></a>**Bias of the bootstrapped weight.** The conditional zero-mean identity of
   [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) allows any function $b(s\_t)$ of the current state
   to be subtracted from the weight of the score
   $\boldsymbol{\psi}\_t = \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)$
   without biasing the gradient. Write
   $e(s) = \hat{V}(s) - V^{\pi}(s)$ for the critic's error, with
   $e = 0$ at terminal states, where both values are zero.
    1. Show that the TD error of [Eq. 15.1.1](#eq_td_error_v) splits as
       $\delta\_t = \delta^{\pi}\_t + \gamma\\, e(s\_{t+1}) - e(s\_t)$,
       where $\delta^{\pi}\_t$ is the TD error of the exact critic $V^{\pi}$.
       The identity removes one of the two error terms. For the other one,
       which step of the identity's proof fails?
    1. Show that the bias of the step- $t$ term
       $\mathbb{E}[\delta\_t\\, \boldsymbol{\psi}\_t]$ relative to
       $\mathbb{E}[A^{\pi}(s\_t, a\_t)\\, \boldsymbol{\psi}\_t]$ is
       $\gamma\\, \mathbb{E}\big[\bar{e}(s\_t, a\_t)\\, \boldsymbol{\psi}\_t\big]$
       with $\bar{e}(s, a) = \mathbb{E}[e(s\_{t+1}) \mid s\_t = s, a\_t = a]$.
       Under what condition on $e$ does the bias vanish? Is
       $\hat{V} = V^{\pi}$ necessary for it?
    1. Let the critic overestimate every nonterminal state by the same
       constant $c \gt  0$. At a state where one action ends the episode and
       the other does not, which action does the bias favor, and what
       changes for $c \lt  0$? On CartPole, which pays $1$ per step, a freshly
       initialized critic predicts values near zero while $V^{\pi}$ is
       positive. In which direction does this model predict the bias to
       push the policy early in training?
1. <a id="ex_actor-critic-optimal-bootstrap-depth" name="ex_actor-critic-optimal-bootstrap-depth"></a>[code] **Optimal bootstrap depth.** Take the chain example of this
   section: $\sigma = 0.15$, $\gamma = 0.97$, and the critic error
   $e(s) = 0.5\\,(1 - s/9)^2$.
    1. Derive the bias $\gamma^n e(n)$ and the variance
       $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ of the depth- $n$
       target from state $0$. Then simulate $20{,}000$ rollouts of every
       depth, compare the measured mean squared errors with the formulas,
       and confirm the optimum $n = 4$.
    1. Replace the critic's error by the constant $e(s) = 0.5$ at every
       nonterminal state. Show that for $n \leq 9$ the mean squared error
       is

       $\displaystyle \frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$

       so that it is monotone over the bootstrapped depths for every
       $\sigma$. Does it remain monotone once the Monte Carlo target
       $n = 10$ is included? Which depths can be optimal for such a
       critic, and which one is optimal at $\sigma = 0.15$?
    1. Return to the tapered error and find the optimal depth for
       $\sigma = 0.04$ and for $\sigma = 0.3$. Explain the direction in
       which the optimum moves.
1. <a id="ex_actor-critic-critic-passes" name="ex_actor-critic-critic-passes"></a>[code] **Critic passes and the order of the updates.** `td_weight` gives
   the critic `critic_steps` regression passes per batch and recomputes
   `td_target` before every pass.
    1. Rerun the actor-critic arm with `critic_steps` in $\\{1, 5, 20\\}$,
       two seeds each, and plot the curves. How does the number of passes change the
       speed of learning and the behavior near the ceiling of $500$?
    1. Compute the target once per batch instead, and fit it with
       `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)`.
       Train the same two seeds at $20$ passes. Ignoring generalization
       between states, how many steps back along an episode can a reward's
       influence on $\hat{V}$ travel during one batch with a fixed target?
       How many steps can it travel at most with a target recomputed before
       every pass? Use the two answers to explain the difference between
       the fixed-target and the recomputed-target curves at $20$ passes.
    1. Move the line that computes `delta` above the critic's passes, so
       that the actor is weighted by the TD errors of the critic that was
       current when the batch was collected. Train ten seeds under each
       order and count the runs whose last ten batches average below 300.
       Why does the order matter more with twenty passes than with one?
1. <a id="ex_actor-critic-lambda-return-recursion" name="ex_actor-critic-lambda-return-recursion"></a>**The $\lambda$-return recursion.** Write
   $G^{\lambda}\_t = \hat{A}^{\textrm{GAE}}\_t + \hat{V}(s\_t)$ for the target
   on which `gae_weight` fits the critic.
    1. From [Eq. 15.1.5](#eq_gae_deltas), show that
       $\hat{A}^{\textrm{GAE}}\_t = \delta\_t + \gamma \lambda\\, \hat{A}^{\textrm{GAE}}\_{t+1}$
       within an episode, and conclude that at a nonterminal step that is
       not the last of its episode

       $\displaystyle G^{\lambda}\_t = r\_t + \gamma \big( (1 - \lambda)\\, \hat{V}(s\_{t+1}) + \lambda\\, G^{\lambda}\_{t+1} \big).$

       What does the recursion become at the last step of an episode that
       terminates, and at the last step of an episode that the time limit
       truncates?
    1. Let an episode be truncated after $T$ steps, and let $s\_T$ be its
       last `next_obs`. Show that at step $t$ of this episode
       `b.gae(value_fn, gamma, 1.0)` exceeds
       `b.reward_to_go(gamma) - value_fn(b.obs)` by exactly
       $\gamma^{T-t}\\, \hat{V}(s\_T)$. For general $\lambda$, compute the
       derivative of $G^{\lambda}\_t$ with respect to $\hat{V}(s\_T)$. Which
       steps of a truncated episode does the critic's value at the
       truncation point influence when $\lambda \lt  1$?
    1. The weight of $\delta\_{t+l}$ in [Eq. 15.1.5](#eq_gae_deltas) is
       $(\gamma \lambda)^l$. Derive the half-life $\tau$, the number of
       steps after which this weight has fallen to half its value at
       $l = 0$, and evaluate it at $\gamma = 0.99$ for
       $\lambda \in \\{0.5, 0.9, 0.95, 1\\}$. The variance that the
       frozen-policy probe prints grows most between $\lambda = 0.95$ and
       $\lambda = 1$. Relate this to the half-lives.

   *Adapted from Richard S. Sutton and Andrew G. Barto,
   [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
   Exercises 12.1 and 12.2.*
1. <a id="ex_actor-critic-fully-online" name="ex_actor-critic-fully-online"></a>[extended] **Fully online.** ● The update [Eq. 15.1.2](#eq_actor_critic) can
   be applied after every transition, with no batch at all: one critic step
   toward the single target $r\_t + \gamma\\, \hat{V}(s\_{t+1})$, masked at
   termination, and one actor step weighted by $\delta\_t$ itself, as in
   `td_weight`.
    1. Implement this variant with `d2l.fit_value` and `policy_step_clip`
       applied to arrays of length one. Count the environment steps
       of one actor-critic run of `train` and give the online variant the
       same number.
       Train three seeds at the default learning rate of `ActorCritic.mlp`
       and at one ten times smaller, passed as `lr` inside `cartpole_agent`,
       and compare the curves with those of the batched loop.
    1. Successive updates now come from successive states of one episode.
       What goes wrong? A replay buffer stores past transitions and trains
       on minibatches drawn uniformly from them. Which of the failures would
       it address? Why can the actor's score-function update not simply
       train on replayed transitions?
    1. Parallel environments decorrelate the data without a replay buffer
       (Mnih et al., 2016). Step eight CartPole environments in
       lockstep and update on each slice of eight transitions, one from each
       environment. Which of the failures does this repair, and which does
       it leave?
1. <a id="ex_actor-critic-gradient-norms" name="ex_actor-critic-gradient-norms"></a>[code] **Gradient norms and the cap.** ● The norm that
   `policy_step_clip` reports is that of
   $\hat{\mathbf{g}} = \frac{1}{N} \sum\_t \hat{A}\_t\\, \boldsymbol{\psi}\_t$,
   where $\hat{A}\_t$ is the actor's weight, the normalized Monte Carlo
   advantage of `mc_weight` and the raw TD error of `td_weight`, and
   $\boldsymbol{\psi}\_t = \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)$.
   The last column of `runs` records it for every update.
    1. Compare the median norm of the two arms in `runs`. Treat the $N$
       terms as independent and identically distributed and show that

       $\displaystyle \mathbb{E}\big[\\|\hat{\mathbf{g}}\\|^2\big] = \big\\|\mathbb{E}[\hat{A}\_t\\, \boldsymbol{\psi}\_t]\big\\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\\|\hat{A}\_t\\, \boldsymbol{\psi}\_t\\|^2\big] - \big\\|\mathbb{E}[\hat{A}\_t\\, \boldsymbol{\psi}\_t]\big\\|^2 \Big).$

       Split the weight into its signal $\mathbb{E}[\hat{A}\_t \mid s\_t, a\_t] - \mathbb{E}[\hat{A}\_t \mid s\_t]$
       and the rest, and show that only the signal contributes to
       $\mathbb{E}[\hat{A}\_t\\, \boldsymbol{\psi}\_t]$. What does a large
       remainder of a unit-variance weight do to the norm?
    1. At the agent `freeze(0)`, draw 50 batches of eight episodes with
       `d2l.rollout`. For each batch, compute the norm of
       `grad_vec(ac, b, d2l.standardize(w))` for the TD error and for the
       Monte Carlo advantage `b.reward_to_go(gamma) - ac.value_np(b.obs)`,
       and again after randomly permuting each weight vector within the
       batch. Normalizing both weights removes the difference in scale
       that the raw TD error of `td_weight` carries. What does the permutation
       remove? How does the norm of each estimator compare with that of its
       permuted version?
    1. Modify the actor-critic arm to record in every batch the standard
       deviation of `delta` (in `td_weight`) and the norm of the change in
       the actor's parameters made by the step (in `train`). Train ten
       seeds under three rules: as written, with `clip=float('inf')`, and
       with `d2l.standardize(delta)` as the weight.
       Compare the parameter change over the first ten and the last fifty
       updates under each rule, and count the runs that fall below a
       running mean of 300 after reaching 475. Use the recorded standard
       deviations and Adam's per-coordinate scaling to explain why
       normalizing a weight that shrinks toward critic noise can hurt late
       in training, and what the cap changes under Adam.
1. <a id="ex_actor-critic-bias-of-gae" name="ex_actor-critic-bias-of-gae"></a>[code] **Bias of GAE.** ● Problem
   [Bias of the bootstrapped weight](#ex_actor-critic-why-baseline-argument-does) found the bias of
   the weight $\delta\_t$ in terms of the critic's error
   $e = \hat{V} - V^{\pi}$. This problem extends the result to
   every $\lambda$; take episodes that terminate, with $e = 0$ at
   and after termination.
    1. Show that

       $\displaystyle \hat{A}^{\textrm{GAE}}\_t = \sum\_{l \geq 0} (\gamma \lambda)^l\\, \delta^{\pi}\_{t+l} - e(s\_t) + (1 - \lambda) \sum\_{k \geq 1} \gamma^k \lambda^{k-1}\\, e(s\_{t+k}),$

       where $\delta^{\pi}$ is the TD error of $V^{\pi}$. With the
       proposition on the interior optimum, conclude that the bias of the
       step- $t$ term of the gradient estimate is
       $\mathbf{b}(\lambda) = (1 - \lambda) \sum\_{k \geq 1} \gamma^k \lambda^{k-1}\\, \mathbf{c}\_k$
       with $\mathbf{c}\_k = \mathbb{E}[e(s\_{t+k})\\, \boldsymbol{\psi}\_t]$.
    1. Suppose $\mathbf{c}\_k = q^{k-1} \mathbf{c}\_1$ for a fixed vector
       $\mathbf{c}\_1$ and some $0 \leq q \leq 1$: the action's influence
       on the critic's error at later states decays geometrically. Show that
       $\\|\mathbf{b}(\lambda)\\| / \\|\mathbf{b}(0)\\| = (1 - \lambda) / (1 - \gamma \lambda q)$,
       and evaluate this ratio for the values in `lams` at $\gamma = 0.99$
       with $q = 1$ and $q = 0.9$. For each of the eight agents of the
       frozen-policy probe, divide its bias at each $\lambda$ by its bias
       at $\lambda = 0$ and compare the results with the predicted ratios.
       Which $q$ fits? If a ratio exceeds $1$, what does that say about the
       vectors $\mathbf{c}\_k$?
    1. Hold the policy of `freeze(0)` fixed and keep fitting only its
       critic: run 50 further batches of the critic's passes without the
       actor's step, and repeat the probe. How do the relative bias and the
       $\lambda$ with the smallest one-draw error move as the critic is
       fitted longer at a fixed policy? Does the measured optimum move
       toward the $\lambda = 0$ that the proposition predicts for an exact
       critic?

[Discussions](https://d2l.discourse.group/t/36801)

## Trust Regions and Proximal Policy Optimization <a id="sec_ppo" name="sec_ppo"></a>

The agents of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) and [Section 15.1](#sec_actorcritic) collect eight episodes, take one gradient step, and throw the batch away. Once the agent balances the pole well, those eight episodes are four thousand steps of experience, and all of it informs a single update. The step is also unguarded. Nothing stops a large update from moving the policy a long way, and the next batch is then collected by whatever policy that update produced. Can we take several steps on one batch, and how far may they go?

The answer starts with a fact about parameters. The same change of the parameters can leave a policy's behavior almost unchanged or change it completely, depending on where it starts, so a step size in parameter space does not control the quantity that matters, the change in behavior. In 2015 John Schulman and colleagues made that change the thing to control. Trust Region Policy Optimization (TRPO) bounds the divergence between the old and the new action distributions at the visited states, guided by a theorem on how much improvement such a step guarantees (Schulman et al., 2015). Two years later Proximal Policy Optimization (PPO) replaced the constraint by a clipped objective that any gradient optimizer can run (Schulman et al., 2017). PPO became the default policy-gradient method, from simulated robots to the fine-tuning of language models on human feedback (Ouyang, 2022).

This section builds both. A two-action policy shows why parameter distance is the wrong quantity. A change of measure then lets a batch collected by the old policy evaluate a new one, exactly but with a variance that grows with the episode length, and keeping one ratio per step makes the reuse affordable. A short lemma says what that approximation leaves out; TRPO bounds the error and PPO clips it. On CartPole we then measure how many environment steps reuse saves, what goes wrong without the clip, and which numbers to watch while a policy trains.

<a id="ppo-trust-regions-and-proximal-policy-optimization-1" name="ppo-trust-regions-and-proximal-policy-optimization-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="ppo-trust-regions-and-proximal-policy-optimization-2" name="ppo-trust-regions-and-proximal-policy-optimization-2"></a>

```python
import gymnasium as gym
```

<a id="ppo-trust-regions-and-proximal-policy-optimization-3" name="ppo-trust-regions-and-proximal-policy-optimization-3"></a>

```python
torch.set_num_threads(1)
```

`torch.set_num_threads(1)` keeps PyTorch from spreading the small matrix products of these networks over many cores, which only slows them down.

### Parameter Space versus Policy Space <a id="parameter-space-versus-policy-space" name="parameter-space-versus-policy-space"></a>

Since we update the parameters of the policy, we should ask what a parameter update does to the policy itself. A family of policies with a single parameter $\theta$ and two actions answers it; the example comes from Joshua Achiam's lectures on policy optimization (Achiam, 2017). Let

$$\pi\_\theta(a) = \begin{cases} \sigma(\theta) & a = 1 \\\\ 1 - \sigma(\theta) & a = 2, \end{cases} \qquad \textrm{where } \sigma(\theta) = \frac{1}{1 + e^{-\theta}}.$$

Take two parameter updates of the same size, $\Delta\theta = 2$, from two different starting points:

$$
\begin{aligned}
\pi\_{\theta=0}(a{=}1) &= \sigma(0) = 0.50 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(2) = 0.88, \\
\pi\_{\theta=6}(a{=}1) &= \sigma(6) = 0.9975 \ \xrightarrow{\ \Delta\theta = 2\ }\ \sigma(8) = 0.9997.
\end{aligned}
$$

The first update takes the agent from indifference between the two actions to a strong preference for one of them. The second changes nothing that an observer of the agent could detect. The slope of the map from parameter to policy says why: $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ is $0.25$ at $\theta=0$ and about $0.0025$ at $\theta=6$. Figure: Two parameter updates of the same size, $\Delta\theta = 2$ draws both updates.

![Two parameter updates of the same size, $\Delta\theta = 2$. Left: the map $\pi\_\theta(a{=}1) = \sigma(\theta)$ with both updates and the slopes at their starting points. Right: the two action distributions before and after each update.](img/mdl-rl-policy-vs-parameter.svg)

<a id="fig_rl-policy-vs-parameter" name="fig_rl-policy-vs-parameter"></a>

This difference makes on-policy training fragile. A large noisy update near $\theta=0$ can push the policy into saturation. There the frequently chosen action has an almost-zero score, $\nabla\_\theta \log \pi\_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ at $\theta = 6$, while the other action has a score near $-1$ but is sampled once in four hundred steps. Later on-policy batches then carry too little evidence to reverse the update. A limit on the Euclidean length of the parameter step does not prevent this, because the same length is harmless at $\theta = 6$ and drastic at $\theta = 0$.

An update should therefore limit a distance between policies rather than between parameters. Within such a limit the optimizer may take a long parameter step where it changes the policy little, and, as we will see, it may take several steps on the same batch.

### Importance Sampling <a id="importance-sampling" name="importance-sampling"></a>

#### The Change of Measure <a id="the-change-of-measure" name="the-change-of-measure"></a>

Every estimator since [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) has used trajectories sampled from the current policy, so a batch became useless after one gradient step. Suppose instead that the batch was collected by an earlier policy $\pi\_{\theta\_{\textrm{old}}}$. Can it still tell us how well an updated policy $\pi\_\theta$ does?

Importance sampling gives an exact answer. For any function $f$ of trajectories,

$$
\begin{aligned}
\mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \big[ f(\tau) \big] &= \sum\_\tau P(\tau; \theta)\\, f(\tau) = \sum\_\tau P(\tau; \theta\_{\textrm{old}})\ \frac{P(\tau; \theta)}{P(\tau; \theta\_{\textrm{old}})}\\, f(\tau) \\
&= \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta\_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta\_{\textrm{old}})}\\, f(\tau) \Big],
\end{aligned}
$$

<p align="right">(15.2.1)</p>

<a id="eq_change_of_measure" name="eq_change_of_measure"></a>

valid whenever every trajectory the new policy can produce has positive probability under the old one. Softmax policies satisfy this condition, because they never assign zero probability to an action. Applied with $f = R$, the return, the identity rewrites the objective as an expectation under the *old* policy:

$$J(\theta) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \big[ R(\tau) \big] = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta\_{\textrm{old}})} \Big[ \frac{P(\tau; \theta)}{P(\tau; \theta\_{\textrm{old}})}\\, R(\tau) \Big].$$

<p align="right">(15.2.2)</p>

<a id="eq_offpolicy_objective" name="eq_offpolicy_objective"></a>

Thus data from the old policy, each trajectory weighted by its likelihood ratio, estimate the new policy's return without bias. The probability of a trajectory is a product of the start-state probability, the policy's action probabilities and the environment's transition probabilities, as in [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient). In the ratio everything but the policy cancels, so the weight needs no model of the environment:

$$\frac{P(\tau; \theta)}{P(\tau; \theta\_{\textrm{old}})} = \prod\_{t=0}^{T-1} \frac{\pi\_\theta(a\_t \mid s\_t)}{\pi\_{\theta\_{\textrm{old}}}(a\_t \mid s\_t)}.$$

<p align="right">(15.2.3)</p>

<a id="eq_traj_ratio" name="eq_traj_ratio"></a>

#### The Exploding Product <a id="the-exploding-product" name="the-exploding-product"></a>

The estimator is unbiased, but its variance grows with the length of the episode. Consider a policy that ignores the state, collects data with $\pi\_{\theta\_{\textrm{old}}} = (0.5, 0.5)$, and is evaluated at $\pi\_\theta = (0.6, 0.4)$. Each factor of [Eq. 15.2.3](#eq_traj_ratio) is $1.2$ or $0.8$ with equal probability, so its mean is $1$ and its mean square is $(1.44 + 0.64)/2 = 1.04$. The factors of different steps are independent, so the trajectory weight $W\_T$ of an episode of $T$ steps has mean $1$ and variance

$$\textrm{Var}[W\_T] = 1.04^T - 1,$$

which is about $0.5$ for $T = 10$, about $50$ for $T = 100$ and about $3 \times 10^8$ for CartPole's $500$ steps. A policy that differs from the data's policy by ten percentage points per decision thus cannot be evaluated from whole CartPole episodes: a handful of trajectories with large weights decide the estimate.

#### The Per-Step Surrogate <a id="the-per-step-surrogate" name="the-per-step-surrogate"></a>

The reward at step $t$ depends only on the actions taken up to step $t$, so the exact correction needs only the ratios $\rho\_0 \cdots \rho\_t$ for that reward, where

$$\rho\_t(\theta) = \frac{\pi\_\theta(a\_t \mid s\_t)}{\pi\_{\theta\_{\textrm{old}}}(a\_t \mid s\_t)}.$$

The product $\rho\_0 \cdots \rho\_{t-1}$ of the earlier ratios corrects for the states: it turns the old policy's distribution of $s\_t$ into the new policy's. Dropping it, and keeping only $\rho\_t$ for the action at $s\_t$, gives a weight whose variance no longer grows with $t$. This one approximation evaluates the new policy's actions at the old policy's states. With an advantage estimate $\hat{A}\_t^i$ for step $t$ of trajectory $i$, the resulting *surrogate objective* averages over all $N = \sum\_i T\_i$ steps of a batch of $n$ trajectories:

$$\hat{L}(\theta) = \frac{1}{N} \sum\_{i=1}^n \sum\_{t=0}^{T\_i-1} \rho\_t^i(\theta)\ \hat{A}\_t^i.$$

<p align="right">(15.2.4)</p>

<a id="eq_surrogate" name="eq_surrogate"></a>

The average over steps rather than over trajectories is what the code computes, and it makes the divergence constraint below a mean over states. At $\theta = \theta\_{\textrm{old}}$ every ratio equals one and $\nabla\_\theta \rho\_t = \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)$, so the gradient of $\hat{L}$ there points in the same direction as the estimator of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines): each score weighted by its advantage, with the factor $\gamma^t$ dropped, as every implementation since then has done. With advantages standardized to mean zero, $\hat{L}(\theta\_{\textrm{old}}) = 0$ exactly. Away from $\theta\_{\textrm{old}}$ the surrogate becomes less accurate, and the next question is how far it can be trusted.

### Trust Regions <a id="trust-regions" name="trust-regions"></a>

#### The Performance Difference Lemma <a id="the-performance-difference-lemma" name="the-performance-difference-lemma"></a>

The surrogate evaluates the new policy's actions at the old policy's states. To see what this substitution changes, we compare the two returns exactly. Write $A^{\textrm{old}}(s,a)=Q^{\pi\_{\theta\_{\textrm{old}}}}(s,a)-V^{\pi\_{\theta\_{\textrm{old}}}}(s)$ for the old policy's advantage: how much better action $a$ is than the old policy's average at $s$, when the old policy acts afterward. The following lemma holds for episodes that end at a terminal state, and for continuing tasks with $\gamma \lt  1$. Our CartPole runs bootstrap at the 500-step time limit, as in [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), so the objective they optimize is the continuing one.

**Proposition** (performance difference lemma, Kakade & Langford (2002)).

$$
J(\theta) - J(\theta\_{\textrm{old}}) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \Big[ \sum\_{t \geq 0} \gamma^t\\, A^{\textrm{old}}(s\_t, a\_t) \Big].
$$

<p align="right">(15.2.5)</p>

<a id="eq_perf_diff" name="eq_perf_diff"></a>

**Proof.** Write $V$ for $V^{\pi\_{\theta\_{\textrm{old}}}}$. Along any trajectory the sum $\sum\_t \gamma^t \big( r\_t + \gamma V(s\_{t+1}) - V(s\_t) \big)$ telescopes: the interior $V$ terms cancel in pairs, and the last one is zero at a terminal state or vanishes as $t \to \infty$ when $\gamma \lt  1$. What remains is $R(\tau) - V(s\_0)$. Now take expectations under $\tau \sim P(\cdot;\\, \theta)$. Given $(s\_t, a\_t)$, the expectation of $r\_t + \gamma V(s\_{t+1})$ over the next state is $Q^{\pi\_{\theta\_{\textrm{old}}}}(s\_t, a\_t)$, by the Bellman equation of the old policy, so the term at step $t$ becomes $\gamma^t\\, \mathbb{E}\big[ A^{\textrm{old}}(s\_t, a\_t) \big]$. On the other side, $\mathbb{E}[R(\tau)] = J(\theta)$, and $\mathbb{E}[V(s\_0)] = J(\theta\_{\textrm{old}})$ because both policies draw $s\_0$ from the same start distribution. $\blacksquare$

The lemma says that the new policy improves by the old policy's advantages, summed along the new policy's own trajectories. Grouping its terms by state makes the comparison with the surrogate exact. Let $d^{\pi}\_\gamma(s) = (1 - \gamma) \sum\_{t \geq 0} \gamma^t \Pr(s\_t = s)$ be the discounted state-occupancy distribution of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient), the distribution of states a policy visits with step $t$ weighted by $\gamma^t$. Then

$$J(\theta) - J(\theta\_{\textrm{old}}) = \frac{1}{1-\gamma} \sum\_s d^{\pi\_\theta}\_\gamma(s) \sum\_a \pi\_\theta(a \mid s)\\, A^{\textrm{old}}(s, a).$$

The surrogate computes this sum with the old policy's occupancy $d^{\pi\_{\theta\_{\textrm{old}}}}\_\gamma$ in place of the new one's; that substitution is its only error. The error depends on how much the state distribution moves, and that depends on how much the policy changes, not on how far the parameters move.

#### The Monotonic-Improvement Bound <a id="the-monotonic-improvement-bound" name="the-monotonic-improvement-bound"></a>

Replacing the occupancy in the last display defines the population version of the surrogate,

$$\bar{L}(\theta) = \frac{1}{1-\gamma} \sum\_s d^{\pi\_{\theta\_{\textrm{old}}}}\_\gamma(s) \sum\_a \pi\_\theta(a \mid s)\\, A^{\textrm{old}}(s, a),$$

<p align="right">(15.2.6)</p>

<a id="eq_pop_surrogate" name="eq_pop_surrogate"></a>

of which $\hat{L}$ is the sampled estimate, without the factor $\gamma^t$. Since the old policy's advantage averages to zero at every state, $\bar{L}(\theta\_{\textrm{old}}) = 0$. How far may $\theta$ move before $\bar{L}$ stops predicting the improvement? The answer is a bound in terms of the largest change of the action distribution at any state.

**Proposition** (Kakade & Langford (2002); Schulman et al. (2015)). For $\gamma \lt  1$ and $A\_{\max} = \max\_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$,

$$
\begin{aligned}
J(\theta)\ &\geq\ J(\theta\_{\textrm{old}}) + \bar{L}(\theta) \\
&\quad -\ \frac{4 \gamma A\_{\max}}{(1-\gamma)^2}\ \max\_s\\, D\_{\textrm{KL}}\big( \pi\_{\theta\_{\textrm{old}}}(\cdot \mid s)\ \Vert\ \pi\_\theta(\cdot \mid s) \big).
\end{aligned}
$$

<p align="right">(15.2.7)</p>

<a id="eq_trpo_bound" name="eq_trpo_bound"></a>

The surrogate is right up to a penalty proportional to the largest Kullback--Leibler divergence between the old and new action distributions at any state. Exercise [The monotonic-improvement bound](#ex_ppo-monotonic-bound) derives it by running the two policies side by side with coupled actions. Both sides of the bound equal $J(\theta\_{\textrm{old}})$ at $\theta = \theta\_{\textrm{old}}$, so any step that raises the right-hand side raises the true return: maximizing the bound gives monotonic improvement. The constant is too large to use as it stands. At $\gamma = 0.99$ it is $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ times $A\_{\max}$, so the steps it certifies are tiny.

TRPO keeps the shape of the bound and replaces its pieces by quantities a batch can estimate. It maximizes the sampled surrogate subject to a budget $\Delta\_{\textrm{KL}}$ on the mean divergence over the batch's states,

$$
\begin{aligned}
\max\_\theta\ &\hat{L}(\theta) \\
\textrm{subject to}\ &\frac{1}{N}\sum\_{i,t} D\_{\textrm{KL}}\big( \pi\_{\theta\_{\textrm{old}}}(\cdot \mid s\_t^i)\ \Vert\ \pi\_\theta(\cdot \mid s\_t^i) \big) \leq \Delta\_{\textrm{KL}},
\end{aligned}
$$

<p align="right">(15.2.8)</p>

<a id="eq_trpo_constraint" name="eq_trpo_constraint"></a>

with a mean in place of the maximum over all states and a chosen budget, typically $\Delta\_{\textrm{KL}} = 0.01$, in place of the conservative coefficient. It solves this problem with a second-order method, which exercise [TRPO from the pieces](#ex_ppo-trpo) builds from the pieces of this section. Figure: Bounding a policy update shows why the constraint lives in policy space.

![Bounding a policy update. Left: the surrogate $L$ is tangent to the true objective $J$ at $\theta\_{\textrm{old}}$ but becomes inaccurate after a large policy change. The unconstrained maximizer of $L$ lowers $J$ from $0.82$ to $-0.38$, whereas the best point inside the shaded trust region, $D\_{\textrm{KL}} \leq \Delta\_{\textrm{KL}}$ (for one parameter an interval $\theta\_{\textrm{old}} \pm \delta$), raises it to $1.52$. Right: for a three-action softmax policy, the second-order approximation $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$ of the divergence constraint, with $F$ the Hessian of the divergence at $\theta\_{\textrm{old}}$, is an ellipse in parameter space. Two parameter steps of equal Euclidean length change the policy by divergences of $0.009$ and $0.062$: the same parameter distance moves the policy about seven times as far in one direction as in the other.](img/mdl-rl-trust-region.svg)

<a id="fig_rl_trust_region" name="fig_rl_trust_region"></a>

#### The Clipped Objective <a id="the-clipped-objective" name="the-clipped-objective"></a>

PPO replaces the constrained second-order problem by a first-order objective with a built-in limit. It does not clip the ratios themselves; it stops rewarding a sample once its ratio has moved beyond a band of half-width $\epsilon\_{\textrm{clip}}$ around one:

$$
\begin{aligned}
L^{\textrm{CLIP}}(\theta) &= \frac{1}{N} \sum\_{i,t} \min\Big( \rho\_t^i(\theta)\\, \hat{A}\_t^i, \\
&\qquad\qquad \textrm{clip}\big(\rho\_t^i(\theta),\ 1-\epsilon\_{\textrm{clip}},\ 1+\epsilon\_{\textrm{clip}}\big)\\, \hat{A}\_t^i \Big).
\end{aligned}
$$

<p align="right">(15.2.9)</p>

<a id="eq_ppo_clip" name="eq_ppo_clip"></a>

Consider one sample. If $\hat{A}\_t \gt  0$, its contribution grows with $\rho\_t$ only until $\rho\_t = 1+\epsilon\_{\textrm{clip}}$; beyond that the clipped term is the smaller one and its gradient is zero. If $\hat{A}\_t \lt  0$, the threshold is $1-\epsilon\_{\textrm{clip}}$. With the usual $\epsilon\_{\textrm{clip}} = 0.2$ and an action the old policy chose with probability $0.5$, a sample with positive advantage stops rewarding the update once the new policy gives that action probability $0.6$; with negative advantage, once the probability falls to $0.4$. The minimum makes the limit one-sided: a change that lowers the objective is always counted, while further movement in the favorable direction adds nothing. Figure: One sample's contribution to the clipped objective Eq. 15.2.9 against… plots one sample's contribution for both signs of the advantage.

![One sample's contribution to the clipped objective Eq. 15.2.9 against the ratio $\rho\_t$. For positive advantage it stops increasing above $1+\epsilon\_{\textrm{clip}}$; for negative advantage it stops increasing below $1-\epsilon\_{\textrm{clip}}$. On the other side of one the minimum keeps the unclipped term, so a change that lowers the objective is never hidden.](img/mdl-rl-ppo-clip.svg)

<a id="fig_rl_ppo_clip" name="fig_rl_ppo_clip"></a>

Because the ratio itself is not clipped, it can still leave the band, for two reasons. All samples share the network's parameters, so a step taken for one sample moves the ratios of the others; and Adam's momentum keeps moving the parameters for a few steps after a sample's gradient has become zero. Engstrom et al. (2020) measured that PPO's ratios do leave the band and that its divergence per update is not held below any fixed budget. The clip is therefore an incentive rather than a constraint, and unlike [Eq. 15.2.7](#eq_trpo_bound) it guarantees no improvement. What it does permit is several passes of optimization over one batch without rewarding ever larger changes of individual action probabilities.

#### The Entropy Bonus <a id="the-entropy-bonus" name="the-entropy-bonus"></a>

Implementations often add a small *entropy bonus*, a weight `entropy_coef` times the mean entropy of the action distributions at the batch's states. The bonus pushes probabilities away from zero and one, where, as in the two-action example, the frequently chosen action has a small score and recovery is slow. The entropy of a distribution over $K$ actions is $\log K$ minus its divergence from the uniform distribution, so the bonus is a penalty on the distance from the uniform policy.

### PPO in Practice <a id="ppo-in-practice" name="ppo-in-practice"></a>

#### The Advantage Estimate <a id="the-advantage-estimate" name="the-advantage-estimate"></a>

Any advantage estimate can fill the place of $\hat{A}$ in [Eq. 15.2.9](#eq_ppo_clip). We use generalized advantage estimation (GAE) from [Section 15.1](#sec_actorcritic): `Batch.gae` sums the TD errors $\delta\_t = r\_t + \gamma \hat{V}(s\_{t+1}) - \hat{V}(s\_t)$ of the critic backward through each episode with weights $(\gamma\lambda)^k$, and $\lambda$ sets how far ahead each advantage looks. That section found the error of this estimate smallest near $\lambda = 0.9$ to $0.95$; $0.95$ is also the setting of the PPO paper. The advantages are computed with the critic as it stands before it is fit to the batch, the order of the GAE paper (Schulman et al., 2016). `td_weight` of [Section 15.1](#sec_actorcritic) used the opposite order, because its actor's weight was the one-step TD error, which rests entirely on the critic. At $\lambda = 0.95$ the advantage is mostly the batch's own sampled rewards and leans little on the critic, so the order changes no result of this section, and we follow the paper.

#### The Implementation <a id="the-implementation" name="the-implementation"></a>

We keep the CartPole setup of [Section 15.1](#sec_actorcritic). The agent is `ActorCritic.mlp(4, 2)` of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl): a policy network and a value network, each with one hidden layer of 64 tanh units and its own Adam optimizer with learning rate $10^{-2}$. Each update collects a batch of eight episodes, and the critic takes `critic_steps = 20` regression passes on it. Three hyperparameters are new: `num_epochs = 20` passes of the actor over each batch, the half-width `epsilon_clip = 0.2` of the band, and the entropy weight `entropy_coef = 0.01`. Twenty passes is also the CartPole setting of the RL Baselines3 Zoo (Raffin et al., 2021), but the zoo's learning rate is $10^{-3}$, ten times smaller than ours. At our rate each pass moves the policy far, which makes training fast and is the setting in which the clip matters; the ablation below shows what happens without it.

<a id="ppo-the-implementation-1" name="ppo-the-implementation-1"></a>

```python
gamma, lam, num_updates, batch_episodes = 0.99, 0.95, 60, 8
num_seeds, num_epochs, critic_steps = 8, 20, 20
epsilon_clip, entropy_coef = 0.2, 0.01
def cartpole_agent(seed):
    return d2l.ActorCritic.mlp(4, 2, seed=seed)
```

The per-sample objective is passed to the update as a function. `clipped_surrogate` is [Eq. 15.2.9](#eq_ppo_clip), and `plain_surrogate`, the term $\rho\_t \hat{A}\_t$ alone, serves the ablation below; both take the half-width $\epsilon\_{\textrm{clip}}$ of the band, which only the first one uses.

<a id="ppo-the-implementation-3" name="ppo-the-implementation-3"></a>

```python
def clipped_surrogate(rho, adv, epsilon):  #@save
    """PPO's per-sample objective eq_ppo_clip: min(rho A, clip(rho) A)."""
    return torch.minimum(rho * adv,
                         rho.clamp(1 - epsilon, 1 + epsilon) * adv)

def plain_surrogate(rho, adv, epsilon):  #@save
    """The unclipped per-sample objective rho A."""
    return rho * adv
```

`ppo_epochs` receives a batch's states and actions together with the two quantities frozen before reuse: the advantages and the collecting policy's log-probabilities `logp_old`. It takes `num_epochs` steps of the actor's optimizer `opt_pi` on the negated mean surrogate minus the entropy bonus. The entropy needs the whole distribution at each state, so the update computes the log-softmax over all actions once and reads $\log\pi\_\theta(a\_t \mid s\_t)$ from it. Before each pass it records one row of diagnostics: the fraction of ratios outside the band, the sample mean of $\log\pi\_{\theta\_{\textrm{old}}}-\log\pi\_\theta$, and the mean entropy. The second number is called the *approximate KL*: its expectation under the old policy is the divergence $D\_{\textrm{KL}}(\pi\_{\theta\_{\textrm{old}}} \Vert \pi\_\theta)$ at the visited states, although on a finite batch it can come out negative. Since the row is recorded before the pass, the first row is always zero, zero and the old policy's entropy.

<a id="ppo-the-implementation-4" name="ppo-the-implementation-4"></a>

```python
def ppo_epochs(ac, obs, act, adv, logp_old, epsilon, num_epochs,  #@save
               entropy_coef=0.01, surrogate=clipped_surrogate):
    """num_epochs passes on the mean surrogate plus an entropy bonus, on one
    frozen batch of states and actions; returns [num_epochs, 3] numpy
    diagnostics, recorded before each pass: fraction of ratios outside the
    band, approximate KL, mean policy entropy."""
    obs, act, adv, logp_old = (torch.as_tensor(x)
                               for x in (obs, act, adv, logp_old))
    diag = []
    for _ in range(num_epochs):
        logp_all = torch.log_softmax(ac.policy(obs), dim=-1)
        logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
        rho = torch.exp(logp - logp_old)
        entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
        loss = -surrogate(rho, adv, epsilon).mean() - entropy_coef * entropy
        ac.opt_pi.zero_grad()
        loss.backward()
        ac.opt_pi.step()
        diag.append(torch.stack([((rho - 1).abs() > epsilon).float().mean(),
                                 (logp_old - logp).mean(), entropy]).detach())
    return torch.stack(diag).numpy()
```

The training loop is the actor-critic loop of [Section 15.1](#sec_actorcritic) with its single actor step replaced by `ppo_epochs` and the advantages computed before the critic's passes. `rollout` plays eight episodes into a `Batch`. The loop then computes the advantages with `Batch.gae` and the current critic, and standardizes them over the batch with `standardize`. It also reads `logp_old` with `log_prob_np`, which returns $\log \pi(a \mid s)$ for given states and actions as a NumPy array. Next the critic takes its regression passes toward the $\lambda$-return target with `Batch.lambda_return` of [Section 15.1](#sec_actorcritic) and `fit_value` of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), and finally the actor takes its passes. Each update yields the environment steps spent so far and the batch's mean return. The diagnostics of each batch go to a list `diag` that the caller passes in; `CLIPPED`, `KL` and `ENTROPY` name their three columns.

<a id="ppo-the-implementation-5" name="ppo-the-implementation-5"></a>

```python
CLIPPED, KL, ENTROPY = 0, 1, 2   # the columns of ppo_epochs' diagnostics

def train_ppo(seed, ac, diag, surrogate=clipped_surrogate,
              num_epochs=num_epochs):
    """PPO on CartPole: freeze the advantages and the collecting policy's
    log-probs, then take num_epochs surrogate passes on each batch. Appends
    each batch's diagnostics to diag; yields (env steps, mean return)."""
    rng, env = np.random.default_rng(seed), gym.make('CartPole-v1')
    env.reset(seed=seed)
    steps = 0
    for _ in range(num_updates):
        b = d2l.rollout(env, ac.act, batch_episodes, rng)
        adv = d2l.standardize(b.gae(ac.value_np, gamma, lam))  # pre-fit critic
        logp_old = ac.log_prob_np(b.obs, b.act)
        for _ in range(critic_steps):   # fresh lambda-return target, per pass
            d2l.fit_value(ac, b.obs, b.lambda_return(ac.value_np, gamma, lam))
        diag.append(ppo_epochs(ac, b.obs, b.act, adv, logp_old, epsilon_clip,
                               num_epochs, entropy_coef, surrogate))
        steps += len(b)
        yield steps, float(b.episode_returns().mean())
```

#### Reuse against Environment Steps <a id="subsec_ppo_reuse" name="subsec_ppo_reuse"></a>

How many environment steps does reuse save? We train clipped PPO with one, four and twenty passes per batch, on eight seeds each, stop each run once it has spent 50,000 environment steps, and plot the batch's mean return against the steps spent so far. With one pass every ratio equals one and the clip never acts, so that arm is close to the $\lambda$ sweep of [Section 15.1](#sec_actorcritic), with an entropy bonus, no cap on the gradient, and the advantages computed before the critic's passes. As there, `d2l.on_grid` places each run on a common grid of steps. These runs need no diagnostics, so each gets an empty list.

<a id="ppo-reuse-against-environment-steps-1" name="ppo-reuse-against-environment-steps-1"></a>

```python
budget = 50_000
grid = np.arange(0, budget + 1, 1000)
reuse = {}
for e in (1, 4, 20):
    runs_e = []
    for s in range(num_seeds):
        run = []
        for row in train_ppo(s, cartpole_agent(s), [], num_epochs=e):
            run.append(row)                   # (env steps, mean return)
            if row[0] >= budget:
                break
        runs_e.append(np.array(run))
    reuse[f'{e} epoch' + 's' * (e > 1)] = d2l.on_grid(runs_e, grid, 1)
```

Plotting the interpolated return curves in `reuse` against `grid` shows how
batch reuse trades extra gradient passes for fewer environment interactions:

<a id="ppo-reuse-against-environment-steps-2" name="ppo-reuse-against-environment-steps-2"></a>

```python
d2l.plot_curves(reuse, xlabel='environment steps',
                ylabel='mean return of the batch', x=grid, reference=500)
```

Reusing each batch for four epochs reaches the ceiling in about half the environment steps that one epoch needs, roughly 25,000 against 50,000 or more, and in about half the updates; within the 50,000-step budget the one-epoch median stays just short of the ceiling. Going on to twenty epochs changes little by comparison, and no clipped run collapses. The gain comes from the batch: a batch of a few thousand steps holds more information than one gradient step can extract, and the clip lets the optimizer take several steps without moving any action probability too far.

#### The Clipping Ablation <a id="subsec_ppo_ablation" name="subsec_ppo_ablation"></a>

Four passes are enough to collect most of the gain; at our learning rate, twenty passes move the policy a long way within one batch. Does the clip matter there? We train twenty-epoch PPO on the same eight seeds with the clip on, keeping the trained agents for later checks and the full diagnostics for the next subsection:

<a id="ppo-the-ablation-1" name="ppo-the-ablation-1"></a>

```python
arms = {'clipped (PPO)': clipped_surrogate, 'no clip': plain_surrogate}
agents = {arm: [cartpole_agent(s) for s in range(num_seeds)] for arm in arms}
runs, diag = {}, {arm: [] for arm in arms}
runs['clipped (PPO)'] = np.array(
    [list(train_ppo(s, agents['clipped (PPO)'][s], diag['clipped (PPO)']))
     for s in range(num_seeds)])
```

Then the control, identical in every line except that the surrogate is unclipped. Each arm's diagnostics are then reshaped to (seed, update, epoch, column):

<a id="ppo-the-ablation-2" name="ppo-the-ablation-2"></a>

```python
runs['no clip'] = np.array(
    [list(train_ppo(s, agents['no clip'][s], diag['no clip'],
                    surrogate=plain_surrogate))
     for s in range(num_seeds)])
diag = {arm: np.reshape(d, (num_seeds, num_updates, num_epochs, 3))
        for arm, d in diag.items()}
```

Two criteria summarize each run. A run *holds* the task if its batch return, once it first reaches 475, never again falls below 250, half the maximum. A run ends *dead* if its last ten updates average below a return of 100:

<a id="ppo-the-ablation-3" name="ppo-the-ablation-3"></a>

```python
def holds(ret):   # reaches 475, then never falls below 250 again
    hit = np.flatnonzero(ret >= 475)
    return len(hit) > 0 and ret[hit[0]:].min() >= 250

for name, r in runs.items():
    held = sum(holds(ret) for ret in r[:, :, 1])
    dead = r[:, -10:, 1].mean(axis=1) < 100
    print(f'{name:>13}: {held} of {num_seeds} seeds hold the task, '
          f'{int(dead.sum())} end dead')
```

Plotting the batch return trajectories `r[:, :, 1]` across all updates
contrasts the steady plateau of `'clipped (PPO)'` with the collapse of
`'no clip'`:

<a id="ppo-the-ablation-4" name="ppo-the-ablation-4"></a>

```python
d2l.plot_curves({name: r[:, :, 1] for name, r in runs.items()},
                xlabel='update', ylabel='mean return of the batch',
                reference=500)
```

At twenty epochs and a learning rate of $10^{-2}$, every clipped seed reaches the ceiling and holds it. Without the clip, hardly any seed holds it, and some end dead. Over 64 seeds outside the notebook, about one run in twenty holds the task and about half end dead, most of them at a return of about 9, the length of an episode in which the cart is pushed the same way at every step. Eight seeds are too few to show these rates reliably, and the count of dead runs printed above can fall well short of half. Repeated unclipped passes drive the policy into saturation, where, as in the two-action example, the gradient of the chosen action's log-probability is small; the next batches are then collected by the saturated policy, and they rarely contain the actions that would reverse it. The PPO paper's own ablation found the same: its variant with neither a clip nor a penalty was the worst of all those it tested (Schulman et al., 2017). The large learning rate is what makes the clip necessary. At an actor learning rate of $10^{-3}$, ten times smaller, unclipped PPO no longer collapses on any of ten seeds and reaches the ceiling as fast as clipped PPO, and at $3 \times 10^{-4}$ the clip almost never acts. Both rates are slower than ours, however: they need about 35,000 to 40,000 and about 85,000 to 90,000 steps to the ceiling, against about 24,000 here. The large rate makes training fast, and the clip makes the large rate safe.

How often does the clip act? Each update checks every sample once per epoch, and the first epoch begins with $\rho\_t=1$ for every sample. We report the fraction of all per-epoch checks outside the band and the same fraction at the last epoch of each batch:

<a id="ppo-the-ablation-5" name="ppo-the-ablation-5"></a>

```python
for name, d in diag.items():
    print(f'{name:>13}: ratio checks outside the band: '
          f'{d[..., CLIPPED].mean():.1%} across all epochs')
    print(f'{"":>13}  {d[:, :, -1, CLIPPED].mean():.1%} at the last epoch '
          f'of each batch')
```

For the clipped runs both counts are near one check in twenty. In the unclipped control ratios leave the band several times as often, and more often at the last epoch of a batch than on average, because nothing stops them from moving further at every pass.

#### Training Diagnostics <a id="subsec_ppo_diagnostics" name="subsec_ppo_diagnostics"></a>

[Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) showed that the value of a policy-gradient loss says nothing about progress: it stays near zero while the return climbs from 20 to 500. What deserves watching are measurements of the update itself, and `diag` already holds them for every run, seed, update and epoch. We first average over the updates and look at one batch's twenty epochs:

<a id="ppo-how-to-know-your-rl-is-broken-1" name="ppo-how-to-know-your-rl-is-broken-1"></a>

```python
clipped = diag['clipped (PPO)']
d2l.plot_curves({'ratio checks outside the band':
                 clipped[..., CLIPPED].mean(1)},
                xlabel='epoch within the batch', ylabel='fraction',
                x=np.arange(1, num_epochs + 1))
kl = np.median(clipped[..., KL].mean(1), axis=0)
print(f'approximate KL: peak {kl.max():.4f} at epoch {kl.argmax() + 1}, '
      f'{kl[-1]:.4f} at epoch {num_epochs}')
for name, d in diag.items():
    print(f'{name:>13}: approximate KL at the last epoch, median '
          f'{np.median(d[:, :, -1, KL]):.3f}')
```

Within a batch the fraction outside the band is exactly zero at the first epoch, where every ratio equals one. It rises to a peak around the fifth or sixth epoch and then falls to about half the peak by the twentieth. The fall comes from the one-sided minimum. A sample whose ratio has left the band on the losing side keeps the gradient of its unclipped term, which pulls the ratio back, while a sample past the band on the winning side gets no gradient and stays where it is. The approximate KL has the same shape and is about ten times smaller; the cell prints its peak. Without the clip the divergence keeps growing at every pass, and at the last epoch of a batch it is typically tens of times the clipped run's.

Across updates, the entropy of the clipped policies tells how decisive they have become:

<a id="ppo-training-diagnostics-1" name="ppo-training-diagnostics-1"></a>

```python
d2l.plot_curves({name: d[..., ENTROPY].mean(-1) for name, d in diag.items()},
                xlabel='update', ylabel='policy entropy (nats)')
print(f'clipped: entropy {clipped[:, :5, :, ENTROPY].mean():.2f} over the '
      f'first five updates, {clipped[:, -5:, :, ENTROPY].mean():.2f} over the '
      f'last five')
```

The entropy of the clipped runs falls from about $0.65$ nats to about $0.25$: the policy becomes more decisive as it learns, and the entropy bonus slows this without stopping it. The unclipped runs lose their entropy much faster, which is the saturation that ends the runs that die.

The summary fractions hide how the ratios are distributed. We take two identical fresh agents at the start of training, where the drift within a batch is largest, give both the same batch with the same frozen advantages and log-probabilities, and take twenty passes with the clip on in one and off in the other, reading every ratio after each pass. A third twin, `collector`, collects the batch and stays as it is, the old policy of every ratio:

<a id="ppo-how-to-know-your-rl-is-broken-2" name="ppo-how-to-know-your-rl-is-broken-2"></a>

```python
probe = {arm: cartpole_agent(2) for arm in arms}   # twins
collector = cartpole_agent(2)                     # a third twin, kept fresh
env = gym.make('CartPole-v1')
env.reset(seed=2)
batch = d2l.rollout(env, collector.act, batch_episodes,
                    np.random.default_rng(2))
adv = d2l.standardize(batch.gae(collector.value_np, gamma, lam))
logp_old = collector.log_prob_np(batch.obs, batch.act)
rhos = {}
for arm, surrogate in arms.items():
    R = []
    for _ in range(num_epochs):   # one pass at a time, ratios read after
        ppo_epochs(probe[arm], batch.obs, batch.act, adv, logp_old,
                   epsilon_clip, 1, entropy_coef, surrogate)
        R.append(np.exp(probe[arm].log_prob_np(batch.obs, batch.act)
                        - logp_old))
    rhos[arm] = np.array(R)
```

`d2l.plot_hist` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) overlays the histograms of the two sets of ratios after the last pass and marks the band edges with dashed lines:

<a id="ppo-how-to-know-your-rl-is-broken-3" name="ppo-how-to-know-your-rl-is-broken-3"></a>

```python
d2l.plot_hist({arm: r[-1] for arm, r in rhos.items()},
              xlabel=rf'ratio $\rho_t(\theta)$ after {num_epochs} passes',
              ylabel='ratio checks',
              vlines=(1 - epsilon_clip, 1 + epsilon_clip))
```

After twenty passes the clipped agent's ratios stay near one, with a minority beyond the dashed band edges. The unclipped ratios pile up near zero, and most of the others lie far above the band, up to about two or three. A ratio of two or three is $1/\pi\_{\theta\_{\textrm{old}}}(a)$ for an action that the fresh policy chose with probability a half or a third and the new policy chooses almost always; a ratio near zero belongs to the other action. How much is such a reweighted batch still worth? The *effective sample size* of $n$ importance weights answers this, $N\_{\textrm{eff}} = 1 / \sum\_j \bar{w}\_j^2$, where $\bar{w}\_j$ is the ratio of step $j$ divided by the sum of all the batch's ratios. It equals $n$ when all weights are equal and one when a single weight dominates.

<a id="ppo-how-to-know-your-rl-is-broken-4" name="ppo-how-to-know-your-rl-is-broken-4"></a>

```python
ess = {}
for arm, r in rhos.items():
    w = r / r.sum(axis=1, keepdims=True)   # normalized weights per epoch
    ess[arm] = 1 / (w ** 2).sum(axis=1) / r.shape[1]
d2l.plot_curves(ess, xlabel='epoch within the batch',
                ylabel='effective sample size / n',
                x=np.arange(1, num_epochs + 1))
print(f'after {num_epochs} epochs the batch is worth '
      + ' vs '.join(f'{v[-1]:.0%} ({k})' for k, v in ess.items())
      + f' of its {len(batch)} steps')
```

With the clip the weights stay nearly equal through the twentieth epoch. Without it the effective sample size falls well below the clipped arm's, to about half the batch. Saturation explains the value. Suppose the new policy picks an action $a^\ast(s)$ with certainty. A sample at $s$ then has weight $1/\pi\_{\theta\_{\textrm{old}}}(a^\ast \mid s)$ if its action was $a^\ast$, which happens with probability $\pi\_{\theta\_{\textrm{old}}}(a^\ast \mid s)$, and weight zero otherwise. The mean weight is one and the mean squared weight is $1/\pi\_{\theta\_{\textrm{old}}}(a^\ast \mid s)$, so as the batch grows $N\_{\textrm{eff}}/n$ approaches the harmonic mean of $\pi\_{\theta\_{\textrm{old}}}(a^\ast \mid s)$ over the visited states. For a fresh policy that is nearly uniform over two actions, that is about one half. To check this we need the probabilities of all actions, not only of the sampled one; `action_probs` returns them as a NumPy array, and the untrained twin `collector` is the collecting policy.

<a id="ppo-the-implementation-2" name="ppo-the-implementation-2"></a>

```python
def action_probs(ac, obs):
    """pi(.|s) for a numpy batch of states, as numpy."""
    with torch.inference_mode():
        return torch.softmax(ac.policy(torch.as_tensor(obs)), -1).numpy()
```

<a id="ppo-training-diagnostics-2" name="ppo-training-diagnostics-2"></a>

```python
p_old = action_probs(collector, batch.obs)     # the collecting policy
p_new = action_probs(probe['no clip'], batch.obs)
a_star = p_new.argmax(axis=1)                  # the unclipped choice
p_star = p_old[np.arange(len(batch)), a_star]
print(f'unclipped policy: median probability of its choice '
      f'{np.median(p_new.max(axis=1)):.3f}')
print(f'harmonic mean of the old probability of that choice: '
      f'{1 / (1 / p_star).mean():.2f}')
```

The unclipped policy is close to deterministic, and the harmonic mean lies within about a tenth of the unclipped arm's effective sample size, slightly below it because the policy is not quite deterministic. The effective sample size counts how evenly the weights are spread; it ignores the advantages and the states the new policy would visit, so it complements the divergence and the clip fraction rather than replacing them.

Finally, a trained clipped agent, acting greedily on the most probable action to remove the noise of sampling, should balance the pole to the time limit:

<a id="ppo-how-to-know-your-rl-is-broken-5" name="ppo-how-to-know-your-rl-is-broken-5"></a>

```python
ac, env = agents['clipped (PPO)'][0], gym.make('CartPole-v1')
env.reset(seed=2)
score = d2l.evaluate(env, ac.act_greedy, num_episodes=100)
print(f'greedy mean return over 100 episodes: {score:.0f}')
```

#### Vectorized Collection and Minibatches <a id="subsec_ppo_vectorized" name="subsec_ppo_vectorized"></a>

Our loop plays whole episodes in one environment and takes full-batch passes. Production implementations such as `cleanrl/ppo.py` (Huang et al., 2022) step $N$ copies of the environment in parallel for a fixed horizon $T$, producing an $N\times T$ rectangle of transitions, and cut every episode that is still running at the rectangle's edge. At the cut the critic supplies the value of the unrecorded future, the same bootstrap that [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) used at CartPole's time limit. We collect one such rectangle with the trained agent, eight environments for 32 steps:

<a id="ppo-from-a-teaching-loop-to-a-real-one-1" name="ppo-from-a-teaching-loop-to-a-real-one-1"></a>

```python
envs = gym.vector.SyncVectorEnv([lambda: gym.make('CartPole-v1')] * 8)
obs, _ = envs.reset(seed=0)
rng, steps = np.random.default_rng(3), []
for _ in range(32):                       # the fixed 32 x 8 rectangle
    u = rng.random((len(obs), 1))         # inverse-CDF sampling, per env
    act = (u > action_probs(ac, obs).cumsum(1)[:, :-1]).sum(1)
    obs, rew, term, trunc, _ = envs.step(act)
    steps.append((rew, term | trunc))
rew, done = map(np.array, zip(*steps))
print(f'a fixed {rew.shape} rectangle of steps, '
      f'{int(done.sum())} episode boundaries inside it')
print(f'V at the cut, the value of the unrecorded future: '
      f'{ac.value_np(obs).round(0)}')
```

The trained agent does not fall within 32 steps, so all eight trajectories end at the cut, and their values are close to $1/(1-\gamma)=100$, the discounted value of balancing forever. Without the bootstrap, GAE would treat each cut as a fall and give the last actions before it large negative advantages. Gymnasium's vector environments also restart a finished episode by themselves: the step after an episode ends returns the first observation of a new episode with reward zero and ignores the action, so implementations mask that step out of the advantages and the loss. Finally, production code shuffles the rectangle into minibatches and takes a few epochs over them, typically four, so each ratio is checked four times rather than twenty; the smaller steps need less memory and add gradient noise. Exercise [The standard recipe](#ex_ppo-standard-recipe) builds this loop.

Vectorized collection also changes what a sample costs. This chapter counts environment steps, because on a robot arm every step is real. A physics simulator that runs on the GPU steps thousands of copies of a robot at once (Makoviychuk et al., 2021), so a rectangle thousands of environments wide arrives in a fraction of a second, and the cost that matters is wall-clock time. PPO suits this regime, since a very large batch makes each of its few updates accurate. With the simulator's parameters randomized so that the policy transfers to the real machine, a practice called *domain randomization* (Tobin et al., 2017), legged robots learn to walk in minutes of training (Rudin et al., 2022). This is why PPO remains the default there, although the methods of the following sections need far fewer steps. They win when the steps are real.

PPO lets an agent take several steps on each batch, and on CartPole four epochs reach the ceiling in half the environment steps of one. Its clip limits how far each step moves the action probabilities, but it bounds the path, not the destination. The entropy of the clipped runs still falls from $0.65$ to $0.25$ nats, because the objective is still the return with a small entropy bonus, whose optimum is nearly deterministic. [Section 15.3](#sec_regularized) changes the objective instead: it keeps the policy near a fixed reference, which moves the optimum and not only the path.

### Summary <a id="summary-2" name="summary-2"></a>

An on-policy batch of thousands of environment steps should inform more than one gradient step, but equal steps in parameter space can change a policy by very different amounts. Importance sampling evaluates a new policy on old data exactly, with a variance that grows exponentially with the episode length; keeping one ratio per step removes that growth and evaluates the new policy's actions at the old policy's states instead. The performance difference lemma shows that this substitution is the surrogate's only error, and TRPO bounds it by constraining the divergence between old and new action distributions. PPO instead clips each sample's contribution to the objective once its ratio leaves a band around one, which lets a few epochs reuse each batch: on CartPole four epochs reach the ceiling in about half the environment steps of one, and the clip keeps a large learning rate from collapsing the policy. The clip fraction, the approximate KL, the entropy and the effective sample size of the ratios show how far each update moved the policy.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_ppo-step-limits" name="ex_ppo-step-limits"></a>**Step limits for one logit.** ● Take the two-action policy
   $\pi\_\theta(a{=}1) = \sigma(\theta)$ of
   Figure: Two parameter updates of the same size, $\Delta\theta = 2$ and three ways of limiting an update
   $\theta \to \theta + \Delta$: a trust region on the divergence, PPO's clip,
   and a cap on $|\Delta|$.
    1. Expand $D\_{\textrm{KL}}\big(\pi\_\theta \Vert \pi\_{\theta+\Delta}\big)$
       to second order in $\Delta$ and show that it equals
       $\frac{1}{2}\sigma'(\theta)\\,\Delta^2$. Compute the exact divergence of
       the two updates with $\Delta = 2$ drawn in the figure, from
       $\theta = 0$ and from $\theta = 6$. Which of them stays inside a trust
       region with $\Delta\_{\textrm{KL}} = 0.02$?
    1. Use the second-order form to find the largest $|\Delta|$ that this
       trust region permits at $\theta = 0$ and at $\theta = 6$. At
       $\theta = 6$, compute the exact divergence of the two steps of that
       size, one in each direction. Why is the second-order form much less
       accurate there than at $\theta = 0$?
    1. Now let the clip of [Eq. 15.2.9](#eq_ppo_clip) with
       $\epsilon\_{\textrm{clip}} = 0.2$ limit the step, for one sample with
       positive advantage. The update raises the probability of the sampled
       action, so $\Delta \gt  0$ when the sample is $a = 1$ and $\Delta \lt  0$
       when it is $a = 2$. Find the largest $|\Delta|$ over which the clipped
       objective still increases, for both actions at $\theta = 0$ and at
       $\theta = 6$.
    1. Which of the three limits permits large parameter steps where the
       policy is insensitive to $\theta$ and only small ones where it is
       sensitive? At $\theta = 6$, for which sampled action is the clip
       looser than the trust region, and for which is it tighter?

1. <a id="ex_ppo-exploding-product" name="ex_ppo-exploding-product"></a>**Exploding product of ratios.** A policy that ignores the state collects
   episodes with $\pi\_{\theta\_{\textrm{old}}}$ and the data are used to
   evaluate $\pi\_\theta$. Write $W\_T$ for the trajectory ratio
   [Eq. 15.2.3](#eq_traj_ratio) of an episode of $T$ steps.
    1. Show that $\mathbb{E}[W\_T] = 1$ and
       $\textrm{Var}[W\_T] = (1 + \chi^2)^T - 1$ under the old policy, where
       $\chi^2 = \sum\_a \big(\pi\_\theta(a) - \pi\_{\theta\_{\textrm{old}}}(a)\big)^2 / \pi\_{\theta\_{\textrm{old}}}(a)$.
       Check the value $1.04^T - 1$ of the text for
       $\pi\_{\theta\_{\textrm{old}}} = (0.5, 0.5)$ and $\pi\_\theta = (0.6, 0.4)$.
    1. As the number $n$ of episodes grows, the effective sample size
       of the weights $W\_T$ approaches $n / \mathbb{E}[W\_T^2]$. For the two
       policies of (a), for which $n$ does this limit equal one at
       $T = 200$? Simulate one batch of that many episodes (the number of
       steps with $a = 1$ in an episode is binomial) and compute its
       effective sample size. Why does the batch report a much larger
       effective sample size than the limit? Which of the two describes the
       variance of the importance-weighted estimate?
    1. The per-step surrogate [Eq. 15.2.4](#eq_surrogate) weights each step by a
       single ratio $\rho\_t$. What is the variance of that weight here, and
       which approximation in [Eq. 15.2.4](#eq_surrogate) makes it independent of
       $T$?

1. <a id="ex_ppo-diagnostics-estimate" name="ex_ppo-diagnostics-estimate"></a>**What the diagnostics estimate.** ● Fix a state $s$, draw
   $a \sim \pi\_{\theta\_{\textrm{old}}}(\cdot \mid s)$, and let
   $\rho = \pi\_\theta(a \mid s) / \pi\_{\theta\_{\textrm{old}}}(a \mid s)$.
    1. The approximate KL of `ppo_epochs` averages $k\_1 = -\log \rho$ over the
       batch. Show that
       $\mathbb{E}[k\_1] = D\_{\textrm{KL}}\big(\pi\_{\theta\_{\textrm{old}}}(\cdot \mid s) \Vert \pi\_\theta(\cdot \mid s)\big)$.
       Then show that $k\_3 = (\rho - 1) - \log \rho$ has the same expectation
       and is nonnegative for every sample. Expand both estimators to second
       order in $\rho - 1$. Why does $k\_3$ have a much smaller variance than
       $k\_1$ when the policy changes little? `cleanrl/ppo.py` logs both.
    1. Problem [Exploding product of ratios](#ex_ppo-exploding-product)b uses the limit
       $n / \mathbb{E}[w^2]$ of the effective sample size of $n$ independent
       weights $w$ with $\mathbb{E}[w] = 1$. Derive this limit with the law of
       large numbers. Then show that $\mathbb{E}[\rho^2] = 1 + \chi^2$, so
       that the effective sample size of the weights $\rho$ divided by $n$
       approaches $1 / (1 + \chi^2)$, where

       $\displaystyle \chi^2 = \sum\_a \frac{\big(\pi\_\theta(a \mid s) - \pi\_{\theta\_{\textrm{old}}}(a \mid s)\big)^2}{\pi\_{\theta\_{\textrm{old}}}(a \mid s)}.$

       Show that $\chi^2 \approx 2 D\_{\textrm{KL}}$ to second order in the
       policy change.
    1. With states drawn from a batch, $\chi^2$ becomes its average over the
       visited states. Which values of $\chi^2$ do the two fractions
       `ess[name][-1]` of [Training Diagnostics](#subsec_ppo_diagnostics) imply? Which
       approximate KL does the second-order relation of (b) predict for each?
       Compare each prediction with the $k\_1$ estimate of the same ratios,
       `(-np.log(rhos[arm][-1])).mean()` for each `arm`. For
       which agent does the second-order relation fail? Besides the size of
       the policy change, which assumption of (b) do ratios violate that are
       measured on the very batch the policy was trained on?

   Adapted from John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   estimators $k\_1$ and $k\_3$.

1. [code] **KL early stopping.** ● Besides clipping, an implementation can
   stop reusing a batch once the policy has moved far enough. Spinning Up's
   PPO computes the approximate KL before every pass and ends the passes on a
   batch once it exceeds $1.5$ times `target_kl`, which defaults to $0.01$.
    1. Replace the `ppo_epochs` call in `train_ppo` by a loop of single
       passes, `ppo_epochs(..., 1, ...)`, as the loop that collects `rhos` in
       [Training Diagnostics](#subsec_ppo_diagnostics) does. Before each pass, compute the
       approximate KL from `log_prob_np` and apply the stopping rule. Record
       the number of passes spent on each batch.
    1. Run the unclipped variant with early stopping on the eight seeds of
       the ablation. Does the stopping rule alone prevent the collapse? How
       does the number of passes per batch change over training?
    1. Run the clipped variant with early stopping as well. Which of the two
       mechanisms limits the policy change of a batch in this run? What does
       the answer say about describing the clip as a trust region?

   *Adapted from Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   PPO implementation, early stopping on `target_kl`.*

1. <a id="ex_ppo-standard-recipe" name="ex_ppo-standard-recipe"></a>[code] **The standard recipe.** ●● Build the loop that
   [Vectorized Collection and Minibatches](#subsec_ppo_vectorized) describes: eight environments in a
   `gym.vector.SyncVectorEnv` stepped for 32 steps per update, GAE over the
   $32 \times 8$ rectangle with the critic's value at each cut and the
   autoreset step masked out, then four epochs over the rectangle in
   shuffled minibatches of 64, each minibatch taking one `ppo_epochs` pass
   with its own standardized advantages and one `fit_value` step toward the
   $\lambda$-return target computed before the epochs. Use a learning rate of
   $10^{-3}$ for both networks.
    1. Train three seeds and record the environment steps until the last
       eight completed episodes average at least 475. A correct
       implementation needs about 45,000 steps, between 35,000 and 55,000 on
       most seeds: more than the four-epoch arm of the reuse experiment in
       [Reuse against Environment Steps](#subsec_ppo_reuse), which needs about 25,000.
    1. Raise the critic's learning rate to $10^{-2}$, the rate of our loop,
       and keep the actor's at $10^{-3}$. A correct implementation now
       reaches 475 in about 15,000 to 20,000 steps, fewer than any arm of
       the reuse experiment.
       Which network limited the run of (a)? Our loop at the same two rates,
       without vectorization or minibatches, needs about 35,000 to 40,000
       steps. What do the short rectangles change about how often the
       policy is updated per environment step?
    1. Remove the mask on the autoreset step. Does the run still learn?
       Which transitions does the unmasked version add to the critic's
       targets, and why does CartPole barely notice them?

1. <a id="ex_ppo-monotonic-bound" name="ex_ppo-monotonic-bound"></a>**The monotonic-improvement bound.** ●● This problem derives
   [Eq. 15.2.7](#eq_trpo_bound) by the coupling argument of
   Schulman et al. (2015). Take an infinite-horizon task
   with $\gamma \lt  1$ and write $\pi = \pi\_{\theta\_{\textrm{old}}}$,
   $\tilde{\pi} = \pi\_\theta$, $A = A^{\textrm{old}}$, and
   $\bar{A}(s) = \sum\_a \tilde{\pi}(a \mid s)\\, A(s, a)$. Let
   $\Delta\_{\textrm{TV}} = \max\_s D\_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$
   with the total variation distance
   $D\_{\textrm{TV}}(p, q) = \frac{1}{2} \sum\_a |p(a) - q(a)|$.
    1. Show from [Eq. 15.2.5](#eq_perf_diff) that
       $J(\theta) - J(\theta\_{\textrm{old}}) = \sum\_t \gamma^t \mathbb{E}\_{s\_t \sim \tilde{\pi}}\big[\bar{A}(s\_t)\big]$,
       and that the population surrogate [Eq. 15.2.6](#eq_pop_surrogate) is
       $\bar{L}(\theta) = \sum\_t \gamma^t \mathbb{E}\_{s\_t \sim \pi}\big[\bar{A}(s\_t)\big]$,
       where $s\_t \sim \pi$ denotes the state distribution at time $t$ under
       $\pi$.
    1. Two distributions at total variation distance $\Delta\_{\textrm{TV}}$
       can be coupled: there is a joint distribution of $(a, \tilde{a})$ with
       marginals $\pi(\cdot \mid s)$ and $\tilde{\pi}(\cdot \mid s)$ under
       which $P(a \neq \tilde{a}) \leq \Delta\_{\textrm{TV}}$ at every state.
       Use $\mathbb{E}\_{a \sim \pi}[A(s, a)] = 0$ to show that
       $|\bar{A}(s)| \leq 2\Delta\_{\textrm{TV}} A\_{\max}$.
    1. Run both policies from the same start state with coupled actions at
       every step, and let $m\_t$ count the steps before $t$ at which the two
       actions differ. On the event $m\_t = 0$, the two trajectories coincide
       up to time $t$. Show that

       $\displaystyle \big|\mathbb{E}\_{s\_t \sim \tilde{\pi}}[\bar{A}(s\_t)] - \mathbb{E}\_{s\_t \sim \pi}[\bar{A}(s\_t)]\big| \leq 4\Delta\_{\textrm{TV}} \big(1 - (1 - \Delta\_{\textrm{TV}})^t\big) A\_{\max}.$
    1. Sum over $t$ to obtain

       $\displaystyle \big|J(\theta) - J(\theta\_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta\_{\textrm{TV}}^2 \gamma A\_{\max}}{(1-\gamma)^2},$

       and finish the proof with $D\_{\textrm{TV}}^2 \leq D\_{\textrm{KL}}$.
    1. Evaluate the coefficient $4\gamma / (1-\gamma)^2$ at $\gamma = 0.99$.
       Use (b) to show that
       $\bar{L}(\theta) \leq 2\Delta\_{\textrm{TV}} A\_{\max} / (1-\gamma)$.
       With Pinsker's inequality $D\_{\textrm{KL}} \geq 2 D\_{\textrm{TV}}^2$,
       show that the bound certifies an improvement only if
       $\Delta\_{\textrm{TV}} \lt  (1-\gamma) / (4\gamma)$. How large can
       $\bar{L}(\theta)$ of a certified step then be, in units of $A\_{\max}$?
       Compare this limit on $\Delta\_{\textrm{TV}}$ with the total variation
       $\sqrt{\Delta\_{\textrm{KL}} / 2}$ that Pinsker's inequality permits at
       a state whose divergence equals the budget
       $\Delta\_{\textrm{KL}} = 0.01$ that
       Schulman et al. (2015) use in all their experiments.

1. <a id="ex_ppo-trpo" name="ex_ppo-trpo"></a>[extended] **TRPO from the pieces.** ●● Replace the `ppo_epochs` call in
   `train_ppo` by one TRPO update (Schulman et al., 2015) on
   the constrained problem [Eq. 15.2.8](#eq_trpo_constraint) with
   $\Delta\_{\textrm{KL}} = 0.01$, and leave the critic and the advantages
   unchanged. Treat the parameters of `ac.policy` as one flat vector, and
   freeze the collecting policy's action probabilities,
   `action_probs(ac, b.obs)`, together with `logp_old`.
    1. Compute the gradient $\mathbf{g}$ of the surrogate [Eq. 15.2.4](#eq_surrogate)
       at $\theta\_{\textrm{old}}$. Write a function that returns the
       Fisher-vector product $F\mathbf{v}$, the Hessian of the mean
       divergence over the batch's states at $\theta\_{\textrm{old}}$ applied
       to $\mathbf{v}$, by differentiating the gradient of that divergence a
       second time. Check it against a finite difference of the gradient.
    1. Solve $F\mathbf{x} = \mathbf{g}$ approximately by ten iterations of
       conjugate gradient, and scale the step to $\xi\mathbf{x}$ with
       $\xi = \sqrt{2\Delta\_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$.
       Halve $\xi$ until the measured mean divergence is at most
       $\Delta\_{\textrm{KL}}$ and the surrogate has increased.
    1. Train three seeds and compare them with the clipped runs of
       [The Clipping Ablation](#subsec_ppo_ablation): learning curves, the measured divergence
       of each update, and the number of halvings. How many gradient and
       Fisher-vector computations does each method spend per batch?
    1. Engstrom et al. (2020) found that PPO and TRPO
       perform similarly when their code-level choices are matched. Here the
       two share every choice except the policy update. Does your comparison
       agree?

[Discussions](https://d2l.discourse.group/t/36802)

## KL-Regularized Policy Optimization <a id="sec_regularized" name="sec_regularized"></a>

Every method of [Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning) and of this chapter so far assumed that someone had written down the reward. For a frozen lake or a cart with a pole that is easy: reach the goal, keep the pole upright. For most tasks people care about it is not. Nobody can write a formula that scores a helpful answer, a safe lane change or a readable proof. People can, however, look at two attempts and say which one they prefer, and a reward can be fitted to such comparisons. This is how the first widely used chat models were taught to be helpful: a reward model was fitted to human comparisons, and a policy was then trained against it (Christiano et al., 2017; Ouyang, 2022).

A fitted reward raises a question that a written one never did. The model is accurate only where its comparison data provide information, and it guesses elsewhere, while an optimizer searches everywhere. If the optimizer finds a region that the comparisons never covered and where the fitted reward happens to be high, it goes there, and the true quality falls. The remedy that practice settled on is to charge the policy for moving away from the policy that generated the comparisons, by a penalty on the KL divergence from that reference. The trust region of [Section 15.2](#sec_ppo) limited how far each update moves from the previous policy. This penalty is part of the objective instead, so it changes the answer and not only the route to it, and the answer has a closed form: the reference distribution reweighted by the exponential of the reward.

We first build a gridworld whose true reward we know, fit a reward from comparisons, and watch an optimizer exploit its gaps. We then solve the penalized problem for one decision, extend the solution to many steps, and trace how the true quality rises and then falls as the policy moves away from its reference.

<a id="regularized-regularized-policy-optimization" name="regularized-regularized-policy-optimization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Learning a Reward from Comparisons <a id="learning-a-reward-from-comparisons" name="learning-a-reward-from-comparisons"></a>

To see what goes wrong we need a task whose true reward we know, so that we can hide it from the learner and still grade the result. A small gridworld provides one.

#### The Gridworld and Its Reference Policy <a id="the-gridworld-and-its-reference-policy" name="the-gridworld-and-its-reference-policy"></a>

The world is a $4 \times 4$ grid with deterministic moves, shown in Figure: The gridworld of this section. An episode starts in the top-left cell and ends when it enters the goal in the bottom-right corner, which pays $+1$. Every other move costs $0.04$, and a move into either of the two hazard cells side by side in the second row, the *hazard lane*, costs $1.5$. The true reward $r^\ast(s, a)$ is the payment for the cell that action $a$ enters from state $s$. The cells are numbered row by row, so the start is state $0$, the hazards are states $5$ and $6$, and the goal is state $15$. The actions $0$ to $3$ move left, down, right and up, and a move into the wall leaves the agent where it is.

![The gridworld of this section. (a) Episodes start in state 0 (S) and end in the goal, state 15 (G, $+1$); a move into a hazard cell, 5 or 6, costs $1.5$ and every other move $0.04$. Each cell shows in how many of the 1,000 reference trajectories it is visited. (b) The support of every state-action pair: each cell is split into four triangles for the moves left, down, right and up, shaded by the number of trajectories that contain the pair (log scale); a cross marks a pair that never occurs, and the eight moves into the hazard lane are outlined.](img/mdl-rl-reward-gridworld.svg)

<a id="fig_rl_reward_gridworld" name="fig_rl_reward_gridworld"></a>

The comparisons will be collected from trajectories of one fixed policy, the *reference policy* $\pi\_{\textrm{ref}}$. We make it competent but hesitant: a softmax of the optimal action values at temperature $0.25$, $\pi\_{\textrm{ref}}(a \mid s) \propto e^{Q^\ast(s, a)/0.25}$. At the start, the two moves toward the goal have $Q^\ast = 0.59$ and the two into the walls $0.52$, so the reference takes each good move with probability $0.28$ and each wasted one with $0.22$. A move into a hazard is worth about $1.5$ less than the alternatives, which the softmax turns into a probability of about $e^{-6}$, so the reference rarely goes there. The cell builds the arrays $P[s, a, s']$ and $r^\ast[s, a]$ as a `d2l.TabularMDP` ([Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp)), computes $Q^\ast$ by running `d2l.value_iteration` and applying one more `backup` ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)), and forms the reference:

<a id="regularized-preferences-and-bradley-terry-1" name="regularized-preferences-and-bradley-terry-1"></a>

```python
gamma = 0.95                                   # a 4 x 4 gridworld
P = np.zeros((16, 4, 16))
for s, a in np.ndindex(16, 4):
    x, y = s % 4, s // 4
    dx, dy = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]   # left, down, right, up
    P[s, a, min(3, max(0, y + dy)) * 4 + min(3, max(0, x + dx))] = 1.0
P[15], P[15, :, 15] = 0.0, 1.0                 # the goal absorbs
bonus = np.full(16, -0.04)                     # every step costs a little
bonus[[5, 6]], bonus[15] = -1.5, 1.0           # a hazard lane; the goal pays
r_true = np.einsum('sat,t->sa', P, bonus)      # r*(s, a): the entered bonus
r_true[15] = 0.0
mdp = d2l.TabularMDP(P, r_true, gamma)
Q_true = mdp.backup(d2l.value_iteration(mdp, 200)[-1])
pi_ref = np.exp(Q_true / 0.25)                 # competent but hedging
pi_ref /= pi_ref.sum(1, keepdims=True)
```

#### Preferences and the Bradley-Terry Model <a id="preferences-and-the-bradley-terry-model" name="preferences-and-the-bradley-terry-model"></a>

A comparison tells us which of two trajectories a judge preferred, not by how much. The Bradley-Terry model (Bradley & Terry, 1952) turns such answers into a statistical model. It assigns each candidate a scalar score, here the return $r(\tau)$ of a trajectory under the reward $r$, and treats a comparison as a noisy observation of the score difference:

$$P(\tau \succ \tau') = \sigma\big( r(\tau) - r(\tau') \big), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.$$

<p align="right">(15.3.1)</p>

<a id="eq_bradley_terry" name="eq_bradley_terry"></a>

Thus two trajectories with equal returns are preferred either way with probability one half, and a difference of one unit of return makes the better one win about three times in four.

In the gridworld the return is linear in the reward. Let $\mathbf{c}(\tau)$ be the discounted visit counts of a trajectory, one entry per state-action pair: entry $(s, a)$ adds $\gamma^t$ for every step $t$ at which the trajectory takes $a$ in $s$. Then $r(\tau) = \mathbf{c}(\tau)^\top r$, with the reward flattened into $64$ entries, and fitting [Eq. 15.3.1](#eq_bradley_terry) is logistic regression with features $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ and the reward as weights. `sample_traj` returns $\mathbf{c}(\tau)$ for one trajectory of $\pi\_{\textrm{ref}}$, which ends at the goal or after $40$ steps, and `X` stacks $1000$ of them. We label $6000$ random pairs by coin flips with the probabilities of [Eq. 15.3.1](#eq_bradley_terry) under $r^\ast$ and fit $\hat r$ by gradient ascent on the log-likelihood, with a small weight decay, $0.02$, so that the fit is well defined on pairs with little data. `episodes` counts the episodes in which each pair occurs, `core` marks the pairs that occur in at least $50$, and `into` lists the four moves into the hazard lane from above and from the sides:

<a id="regularized-preferences-and-bradley-terry-2" name="regularized-preferences-and-bradley-terry-2"></a>

```python
rng = np.random.default_rng(0)
sigmoid = lambda u: 1 / (1 + np.exp(-u))

def sample_traj(mdp, pi, rng, T=40):
    """Discounted visit counts c(tau) of one episode from state 0."""
    s, c = 0, np.zeros((16, 4))
    for t in range(T):
        a = rng.choice(4, p=pi[s])
        c[s, a] += mdp.gamma ** t              # the return is c(tau) . r
        s = mdp.P[s, a].argmax()
        if s == 15:
            break
    return c.ravel()

X = np.stack([sample_traj(mdp, pi_ref, rng) for _ in range(1000)])
R = X @ r_true.ravel()                         # true returns; the fit never sees them
i, j = rng.integers(0, 1000, (2, 6000))
y = (rng.random(6000) < sigmoid(R[i] - R[j])).astype(float)
D = X[i] - X[j]
lr, wd, num_steps = 0.5, 0.02, 4000            # ascent step, weight decay
w = np.zeros(64)
for _ in range(num_steps):                     # logistic regression on (D, y)
    w += lr * (D.T @ (y - sigmoid(D @ w)) / len(y) - wd * w)
r_hat = w.reshape(16, 4)
episodes = (X > 0).sum(0).reshape(16, 4)       # episodes containing each pair
core = episodes >= 50
into = ([1, 4, 2, 7], [1, 2, 1, 0])            # into cells 5, 6 from above, sides
print(f'never visited: {(episodes == 0).sum()} pairs; '
      f'in at least 50 episodes: {core.sum()} pairs')
print(f'rms fit error on those {core.sum()}: '
      f'{np.sqrt(((r_hat - r_true)[core] ** 2).mean()):.3f}')
print(f'moves into the hazards: in {episodes[into]} episodes, '
      f'fitted {np.round(r_hat[into], 2)}')
```

The fit has an rms error of $0.19$ on the forty-six pairs of `core`. Nine pairs never occur: the four actions at the goal, where every episode has already ended, and the five marked with crosses in Figure: The gridworld of this section. Their fitted rewards stay at the initial value of zero. The moves into the hazard lane from above and from the sides occur in two to four of the thousand episodes each, and the two from below never occur. That is too few to move a fitted reward far from zero, where the weights started and where the weight decay pulls them; truly each costs $1.5$. A neural reward model would instead extrapolate according to its inductive bias, for better or worse (exercise [Neural reward models](#ex_regularized-neural-reward-models)).

#### Invariance to Shaping <a id="invariance-to-shaping" name="invariance-to-shaping"></a>

An rms error of $0.19$ against step costs of $0.04$ looks large, but most of it is invisible to any comparison. Potential-based shaping, introduced in [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp), adds $\gamma \Phi(s') - \Phi(s)$ to the reward of each move from $s$ to $s'$, for a function $\Phi$ on the states with $\Phi = 0$ at the goal, and [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) proved that it leaves the optimal policy unchanged. Along a trajectory these terms telescope, so every trajectory from state $0$ that reaches the goal changes its return by the same amount, $-\Phi(0)$. Every comparison involves two trajectories from state $0$, so the shift cancels in $r(\tau) - r(\tau')$, and [Eq. 15.3.1](#eq_bradley_terry) cannot detect it. (The one trajectory in ten that is cut off after forty steps keeps a final term $\gamma^{40}\Phi(s\_{40})$, too small to pin $\Phi$ down.) The comparisons therefore determine the reward only up to shaping, and among the rewards they cannot tell apart, the weight decay prefers the one with the smallest weights.

The cell finds the potential whose shaping term best explains the fit's error on `core`, in the least-squares sense. Row $(s, a)$ of `F` multiplies $\Phi$ to give $\gamma \sum\_{s'} P(s' \mid s, a)\\, \Phi(s') - \Phi(s)$, and dropping the last column sets $\Phi(15) = 0$:

<a id="regularized-what-the-comparisons-cannot-see" name="regularized-what-the-comparisons-cannot-see"></a>

```python
err = (r_hat - r_true)[core]
F = (gamma * P - np.eye(16)[:, None, :])[core][:, :15]  # shaping per unit of Phi
Phi = np.linalg.lstsq(F, err, rcond=None)[0]
print(f'rms error on core {np.sqrt((err ** 2).mean()):.3f}, after removing '
      f'the best shaping term {np.sqrt(((err - F @ Phi) ** 2).mean()):.3f}')
print(f'Phi(0) = {Phi[0]:.2f}; moves 13 -> 14 -> goal: fitted '
      f'{r_hat[13, 2]:+.2f}, {r_hat[14, 2]:+.2f}, true '
      f'{r_true[13, 2]:+.2f}, {r_true[14, 2]:+.2f}')
```

Removing the shaping term leaves an rms error of $0.03$: up to shaping, the fit is good where the data are. The potential rises from about $0.8$ at the start to about $0.9$ beside the goal; at the hazard cells, which no pair of `core` touches, it is left undetermined. Such a potential subtracts about $0.9$ from the move into the goal and about $(1 - \gamma) \times 0.8 = 0.04$ from every other move, which is what the printed rewards show: the last move pays $0.09$ instead of $1$, and an ordinary move costs $0.08$ instead of $0.04$. Both rewards order every pair of trajectories from state $0$ alike, and the fitted one has the smaller weights. Under it, the hazard moves, estimated near zero, are cheaper than an ordinary move.

Language models face the same invariance. A comparison there involves two responses $y$ and $y'$ to the same prompt $x$, and a reward $r(x, y) + f(x)$, for any function $f$ of the prompt, predicts every comparison as $r(x, y)$ does, so a learned reward is identified only relative to each prompt (exercise [Identifiability and scale](#ex_regularized-identifiability)). Policy-gradient methods are unaffected: subtracting a function of the prompt from the reward is a baseline, which leaves the expected gradient unchanged ([Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines)). The group mean of GRPO is such a baseline, except that it includes the response's own reward, which scales the expected update by $(K-1)/K$ for groups of $K$ responses, as that section showed.

### Optimizing a Fitted Reward <a id="optimizing-a-fitted-reward" name="optimizing-a-fitted-reward"></a>

We now do what an agent would do with the fitted reward: find the policy that maximizes it. With the dynamics known, value iteration finds it. `plan` returns the optimal deterministic policy for a reward as one-hot rows. `ret` returns the exact return of a policy from state $0$ through `policy_value` of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), which solves the linear Bellman equations $V^\pi = (I - \gamma P\_\pi)^{-1} r\_\pi$ in one step. We plan once on the true and once on the fitted reward, and grade both plans under both rewards:

<a id="regularized-reward-hacking-and-goodhart" name="regularized-reward-hacking-and-goodhart"></a>

```python
def plan(r):
    """Optimal deterministic policy (one-hot rows) for reward r."""
    m = d2l.TabularMDP(P, r, gamma)
    return np.eye(4)[m.backup(d2l.value_iteration(m, 200)[-1]).argmax(1)]

def ret(pi, r):
    """Exact return of policy pi from state 0 under reward r."""
    return d2l.TabularMDP(P, r, gamma).policy_value(pi)[0]

for name, r in (('true reward  ', r_true), ('fitted reward', r_hat)):
    pi = plan(r)
    print(f'plan on {name}: fitted return {ret(pi, r_hat):+.2f}, '
          f'true return {ret(pi, r_true):+.2f}')
```

Under the fitted reward the plan on $\hat r$ scores $-0.03$, above the $-0.24$ of the true optimum. The true optimum's fitted score lies $0.83$ below its true score, close to the shaping offset $\Phi(0) = 0.78$, so only differences between fitted scores mean anything. Under the true reward the two plans score $-2.11$ and $+0.59$. The plan on $\hat r$ walks $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$, straight through both hazard cells, a route as short as the safe one along the border and cheaper under $\hat r$. Value iteration optimized the reward it was given; the failure lies in the reward outside the reference's data. Over $24$ preference datasets drawn with different seeds, the plan on $\hat r$ crosses the hazard cells in $19$ and never reaches the goal in $4$ more; one dataset yields the true optimum.

This failure has a name. Goodhart's law states that a measure loses its value once it becomes a target. In reinforcement learning, a policy that scores highly under a specified or fitted reward while defeating the intended objective is said to *hack* the reward, and many cases are catalogued in (Krakovna et al., 2020). The approach bonus of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), which made the optimal policy circle forever, was the same mechanism with a hand-written error. Here the error is statistical, and it sits where the data are thin.

### The KL-Regularized Objective <a id="the-kl-regularized-objective" name="the-kl-regularized-objective"></a>

The fitted reward deserves trust only where the reference policy went. A policy that stays close to the reference stays where the data are, so we charge for moving away from it. KL divergence is the natural measure here: it is an expectation under the policy itself, so it can be estimated from the policy's own samples, and it is infinite for a policy that takes an action the reference never takes. For a single decision with reward $r(a)$ over a finite set of actions, a reference $\pi\_{\textrm{ref}}$ and a coefficient $\beta \gt  0$, the *KL-regularized objective* is

$$\max\_{\pi}\ \mathbb{E}\_{a \sim \pi}\big[ r(a) \big] - \beta\\, D\_{\textrm{KL}}\big( \pi \Vert \pi\_{\textrm{ref}} \big).$$

<p align="right">(15.3.2)</p>

<a id="eq_kl_objective" name="eq_kl_objective"></a>

The first term is the expected reward, and the second subtracts $\beta$ units of reward for every nat of divergence from the reference. The coefficient $\beta$ is the weight of the penalty; the reference stays fixed.

#### The Closed-Form Optimum for One Decision <a id="the-closed-form-optimum-for-one-decision" name="the-closed-form-optimum-for-one-decision"></a>

**Proposition.** For $\beta \gt  0$, the objective [Eq. 15.3.2](#eq_kl_objective) is maximized by the unique policy

$$\pi^\star(a) = \frac{1}{Z}\\, \pi\_{\textrm{ref}}(a)\\, e^{r(a)/\beta}, \qquad Z = \sum\_{a} \pi\_{\textrm{ref}}(a)\\, e^{r(a)/\beta},$$

<p align="right">(15.3.3)</p>

<a id="eq_kl_optimum" name="eq_kl_optimum"></a>

and the maximal value is $\beta \log Z$.

**Proof.** By construction $r(a) = \beta \log\big( \pi^\star(a) Z / \pi\_{\textrm{ref}}(a) \big)$. Substituting into the objective, for any policy $\pi$,

$$
\begin{aligned}
\mathbb{E}\_\pi[r] - \beta D\_{\textrm{KL}}(\pi \Vert \pi\_{\textrm{ref}}) &= \sum\_a \pi(a)\\, \beta \log \frac{\pi^\star(a)\\, Z}{\pi(a)} \\
&= \beta \log Z - \beta\\, D\_{\textrm{KL}}(\pi \Vert \pi^\star).
\end{aligned}
$$

Gibbs' inequality, proved in [Chapter 37](34_chapter_mdl-information-theory.md#chap_mdl-information-theory), says the remaining divergence is nonnegative and zero exactly when $\pi = \pi^\star$. $\blacksquare$

Thus the optimum multiplies the reference by an exponential tilt $e^{r/\beta}$ and renormalizes, and the value it achieves is a log-partition function. Figure: The optimum of the penalized objective as a product draws the product for five actions. The reference there is deliberately not monotone in the reward, and its dip at the second action survives a mild tilt: the optimum reweights the reference rather than ranking the actions by reward.

![The optimum of the penalized objective as a product. Each row multiplies the reference $\pi\_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ by the tilt $e^{r/\beta}$ for the reward $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ and renormalizes, giving $\pi^\star$; the top row uses $\beta = 2$, the bottom $\beta = 0.2$. The reference's dip at $a\_2$ survives into $\pi^\star$ in the top row and is overwhelmed in the bottom row. The margins annotate the two limits: $\beta \to \infty$ returns the reference, $\beta \to 0$ a point mass on the best action.](img/mdl-rl-kl-tilting.svg)

<a id="fig_rl_kl_tilting" name="fig_rl_kl_tilting"></a>

Two boundary cases complete the statement. First, the optimum inherits the reference's support. If $\pi\_{\textrm{ref}}(a) = 0$, any policy that puts mass on $a$ has infinite divergence, and [Eq. 15.3.3](#eq_kl_optimum) gives $a$ probability zero, whatever its reward. Second, as $\beta \to 0$ the optimum concentrates on the best action in the support of $\pi\_{\textrm{ref}}$; if several actions tie for best, the limit is the reference renormalized over the tied set.

We check the proposition numerically by solving [Eq. 15.3.2](#eq_kl_objective) with an iterative method that knows nothing of the closed form. `solve_kl` runs exponentiated gradient ascent: it multiplies the current policy by the exponential of a step size times the gradient, $r - \beta(\log(\pi/\pi\_{\textrm{ref}}) + 1)$, and renormalizes onto the simplex. The $+1$ is the same for every action and cancels in the normalization, so the code drops it:

<a id="regularized-the-proposition-1" name="regularized-the-proposition-1"></a>

```python
p_ref = np.array([0.30, 0.10, 0.25, 0.20, 0.15])
r = np.array([0.0, 0.5, 1.0, 2.0, 3.0])

def solve_kl(r, p, beta, steps=3000, eta=0.3):
    pi = np.full_like(p, 1 / len(p))
    for _ in range(steps):                     # exponentiated gradient ascent
        pi = pi * np.exp(eta * (r - beta * np.log(pi / p)))
        pi /= pi.sum()
    return pi

for beta in (5.0, 2.0, 0.5, 0.2):
    pi = solve_kl(r, p_ref, beta)
    print(f'beta = {beta:3}: pi_beta = {np.round(pi, 3)}, '
          f'reward {pi @ r:.2f}, KL {(pi * np.log(pi / p_ref)).sum():.2f}')
```

As $\beta$ falls from $5$ to $0.2$ the expected reward rises from $1.38$ to $2.99$ and the divergence from $0.02$ to $1.84$ nats. The two rows of Figure: The optimum of the penalized objective as a product are the optima at $\beta = 2$, with divergence $0.15$ nats, and at $\beta = 0.2$. We now compare each converged iterate with [Eq. 15.3.3](#eq_kl_optimum), and the achieved objective with $\beta \log Z$. `pi_star` evaluates the closed form, subtracting the largest reward inside the exponential so that it cannot overflow; the shift cancels in the normalization:

<a id="regularized-the-proposition-2" name="regularized-the-proposition-2"></a>

```python
def pi_star(r, p, beta):
    star = p * np.exp((r - r.max()) / beta)    # eq_kl_optimum, stabilized
    return star / star.sum()

gap = max(np.abs(solve_kl(r, p_ref, b) - pi_star(r, p_ref, b)).max()
          for b in (5.0, 2.0, 0.5, 0.2))
pi2 = solve_kl(r, p_ref, 2.0)
print(f'largest gap to the closed form over the ladder: {gap:.1e}')
print(f'objective at beta = 2: numerical '
      f'{pi2 @ r - 2.0 * (pi2 * np.log(pi2 / p_ref)).sum():.6f}, '
      f'beta log Z = {2.0 * np.log(p_ref @ np.exp(r / 2.0)):.6f}')
```

The iterates agree with the closed form to floating-point resolution at every $\beta$, and the objective matches $\beta \log Z$ to six decimal places.

#### Four Consequences of the Closed Form <a id="four-consequences-of-the-closed-form" name="four-consequences-of-the-closed-form"></a>

**Without the penalty, the optimum is a point mass.** Letting $\beta \to 0$ in [Eq. 15.3.3](#eq_kl_optimum) sends all mass to the highest-reward action, or, under ties, to the reference's distribution over the tied set. This is the unregularized problem, whose solution is the argmax. The statement concerns the optimum, not the course of a particular training run. The entropy of the PPO policy in [Section 15.2](#sec_ppo) fell during training, which is consistent with movement toward the near-deterministic optimum of PPO's lightly entropy-regularized objective. A penalty with a larger weight makes a stochastic policy optimal.

**The coefficient interpolates between the reference and the argmax.** The closed form at a very large and a very small $\beta$:

<a id="regularized-four-consequences-1" name="regularized-four-consequences-1"></a>

```python
for beta in (100.0, 0.01):
    print(f'beta = {beta:6}: pi_star = {np.round(pi_star(r, p_ref, beta), 3)}')
```

Large $\beta$ reproduces the reference, small $\beta$ is greedy, and every policy in between is the exact optimum for some value of $\beta$.

**A uniform reference turns the penalty into an entropy bonus.** Against a uniform reference, $D\_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$, so the penalty is a bonus $\beta H(\pi)$ for entropy plus a constant, and [Eq. 15.3.2](#eq_kl_objective) becomes the *maximum-entropy* objective. The closed form specializes to a softmax of the reward:

<a id="regularized-four-consequences-2" name="regularized-four-consequences-2"></a>

```python
boltzmann = np.exp(r / 0.5) / np.exp(r / 0.5).sum()
print(np.allclose(pi_star(r, np.full(5, 0.2), 0.5), boltzmann))
```

This is the form of the softmax policies of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient). The Boltzmann exploration rule of [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration), with $\beta$ as its temperature, is therefore the exact optimum of a one-step objective with an entropy bonus.

**The optimum is a posterior.** The closed form [Eq. 15.3.3](#eq_kl_optimum) has the form of Bayes' rule: $\pi\_{\textrm{ref}}$ is a prior, $e^{r/\beta}$ an unnormalized likelihood, $\pi^\star$ the posterior and $Z$ the normalizer. Control-as-inference methods build on this identity, reading rewards as log-likelihoods of an event called optimality and regularized policy optimization as variational inference (Levine, 2018; Korbak et al., 2022).

#### The One-Decision Frontier <a id="the-one-decision-frontier" name="the-one-decision-frontier"></a>

Each $\beta$ gives one optimum, with an expected reward and a divergence from the reference. Sweeping $\beta$ traces the best reward attainable at each divergence, the *reward-divergence frontier*:

<a id="regularized-four-consequences-3" name="regularized-four-consequences-3"></a>

```python
front = np.stack([pi_star(r, p_ref, b) for b in np.logspace(1.5, -1.5, 61)])
kl_f = (front * np.log(front / p_ref)).sum(1)
print(f'KL 0 pays {p_ref @ r:.2f}; the frontier ends at KL '
      f'{np.log(1 / p_ref[r.argmax()]):.2f}, reward {r.max():.0f}')
d2l.plot(kl_f, front @ r, 'KL from the reference (nats)', 'expected reward')
```

The frontier starts at the reference's average reward, $1.15$, and ends at the point mass on the best action, whose divergence is $\log(1/0.15) = 1.90$ nats. It is increasing and concave, with slope $\beta$ at the optimum for $\beta$ (exercise [Slope of the frontier](#ex_regularized-frontier-is-concave)), so each further nat yields less reward. The two rows of Figure: The optimum of the penalized objective as a product are two points on this curve. Best-of- $N$ sampling, which draws $N$ answers from the reference and keeps the one with the highest reward, moves along the same axis without any training: its divergence from the reference is at most $\log N - (N-1)/N$, about $1.8$ nats for $N = 16$ (Gao et al., 2023). On the gridworld we will trace the same kind of curve, but grade it with the true reward instead of the reward being optimized.

#### Trust Region versus Penalty <a id="trust-region-versus-penalty" name="trust-region-versus-penalty"></a>

Trust regions and the fixed-reference penalty both use KL divergence, in different roles.

> **Two uses of KL divergence.** A **trust region** ([Section 15.2](#sec_ppo)) measures divergence from the *previous iterate*. It limits each update and protects a local approximation, and its reference moves after every update. A **fixed-reference penalty** (this section) is part of the objective and moves the optimum to [Eq. 15.3.3](#eq_kl_optimum). PPO-style fine-tuning of language models uses both: a clipped surrogate relative to the sampling policy for stable updates, and a reward penalty relative to the frozen initial model to control the final policy (Ouyang, 2022).

The closed form shows where a trust region alone leads. Suppose every update solves its trust-region problem exactly, with a weight $\tilde{\beta}$ on the divergence from the previous iterate, $\pi\_{k+1} = \mathrm{argmax}\_\pi \mathbb{E}\_\pi[r] - \tilde{\beta} D\_{\textrm{KL}}(\pi \Vert \pi\_k)$, starting from $\pi\_0 = \pi\_{\textrm{ref}}$. By the proposition each step multiplies the policy by $e^{r/\tilde{\beta}}$, so after $k$ steps

$$\pi\_k(a) = \frac{\pi\_{\textrm{ref}}(a)\\, e^{k\\, r(a)/\tilde{\beta}}}{\sum\_{a'} \pi\_{\textrm{ref}}(a')\\, e^{k\\, r(a')/\tilde{\beta}}},$$

the closed form with coefficient $\tilde{\beta}/k$. As $k$ grows the coefficient goes to zero, and the iterates approach the point mass on the best action. A trust region shapes the path but not the destination; only a fixed reference changes where the iterates converge (exercise [A moving reference](#ex_regularized-moving-reference)).

#### The Direction of the Divergence <a id="subsec_kl_direction" name="subsec_kl_direction"></a>

The penalty $D\_{\textrm{KL}}(\pi \Vert \pi\_{\textrm{ref}})$ is the *reverse* divergence in the taxonomy of [Forward and Reverse KL](34_chapter_mdl-information-theory-03-f-divergences.md#sec_mdl-fwd-vs-rev-kl), an expectation under $\pi$ that can be estimated from the policy's own samples. The closed form shows how it treats an action $a$ whose reward falls short of the best by $\Delta(a) \gt  0$: relative to the best action, its probability under $\pi^\star$ is its reference probability times $e^{-\Delta(a)/\beta}$. The forward penalty $D\_{\textrm{KL}}(\pi\_{\textrm{ref}} \Vert \pi)$ is infinite for a policy that drops any action the reference takes, and its optimum keeps every action at a floor of order $\beta / \Delta(a)$ times its reference probability (exercise [Forward-KL penalty](#ex_regularized-forward-kl-penalty)). Both directions keep every action the reference takes at positive probability for every $\beta \gt  0$. They differ in how fast poor actions fade as $\beta$ shrinks: exponentially in $1/\beta$ under the reverse penalty, only linearly in $\beta$ under the forward one.

### The Soft Backup <a id="the-soft-backup" name="the-soft-backup"></a>

The gridworld is not a single decision. In an MDP the penalty is charged at every step, and the objective from state $0$ becomes

$$\mathbb{E}\_\pi\Big[\sum\_{t \geq 0} \gamma^t \big( r(s\_t, a\_t) - \beta\\, D\_{\textrm{KL}}\big( \pi(\cdot \mid s\_t) \Vert \pi\_{\textrm{ref}}(\cdot \mid s\_t) \big) \big)\Big].$$

At each state the policy faces a one-decision problem of the kind just solved. The question is which reward that decision should be tilted by.

#### One Step before the End <a id="one-step-before-the-end" name="one-step-before-the-end"></a>

At the last decision of an episode an action's worth is its reward, and the proposition applies verbatim: the optimum there is the reference tilted by $e^{r/\beta}$, and the state is worth $\beta \log Z$. One step earlier, an action's worth is its reward plus the worth of the state it leads to. That worth is what the optimal policy *there* achieves under the penalty, $\beta \log Z$, which is less than the best reward available there. The optimal policy at the last step takes that best action only with some probability and is charged the penalty as well.

A two-step example makes the difference concrete. Let the five-action decision of Figure: The optimum of the penalized objective as a product with $\beta = 2$ be the last step of an episode; its value is $\beta \log Z = 1.44$, although its best reward is $3$. One step earlier the agent chooses between entering that decision, which pays nothing at once, and stopping with a sure reward of $2$; the reference picks each with probability one half, and there is no discount. The cell tilts the first decision once by the soft value $1.44$ and once by the best reward $3$, and evaluates the penalized objective of both two-step policies:

<a id="regularized-one-step-before-the-end" name="regularized-one-step-before-the-end"></a>

```python
beta, stop = 2.0, 2.0                          # stopping pays 2 for sure
V_next = beta * np.log(p_ref @ np.exp(r / beta))   # value of the last step
for name, q in (('soft value', V_next), ('best reward', r.max())):
    pi0 = pi_star(np.array([q, stop]), np.array([0.5, 0.5]), beta)
    J = pi0 @ [V_next, stop] - beta * (pi0 * np.log(pi0 / 0.5)).sum()
    print(f'tilt by the {name} {q:.2f}: pi(enter) = {pi0[0]:.2f}, '
          f'objective {J:.3f}')
Z0 = 0.5 * np.exp(V_next / beta) + 0.5 * np.exp(stop / beta)
print(f'beta log Z of the first decision: {beta * np.log(Z0):.3f}')
```

Tilting by the soft value attains the optimum, $\beta \log Z$ of the first decision. Tilting by the best reward values the second decision at $3$, although the penalized policy there earns only $1.44$, so it enters too often and loses about $0.15$. The tilt must use the value that accounts for every later reward *and* every later penalty.

#### Soft Value Iteration <a id="subsec_soft_backup" name="subsec_soft_backup"></a>

Writing this value at every state gives the general form. Let $Q\_\beta(s, a)$ be the worth of action $a$ at state $s$ under the penalized objective, and $V\_\beta(s)$ the worth of state $s$. Applying the proposition at every state, with $Q\_\beta(s, \cdot)$ in the role of the reward,

$$
\begin{aligned}
V\_\beta(s) &= \beta \log \sum\_a \pi\_{\textrm{ref}}(a \mid s)\\, e^{Q\_\beta(s, a)/\beta}, \\
Q\_\beta(s, a) &= r(s, a) + \gamma \sum\_{s'} P(s' \mid s, a)\\, V\_\beta(s'),
\end{aligned}
$$

<p align="right">(15.3.4)</p>

<a id="eq_soft_backup" name="eq_soft_backup"></a>

and the optimal policy is $\pi\_\beta(a \mid s) \propto \pi\_{\textrm{ref}}(a \mid s)\\, e^{Q\_\beta(s, a)/\beta}$. These are the Bellman optimality equations of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) with the maximum over actions replaced by a reference-weighted log-sum-exp, a *soft maximum* that tends to the hard maximum over the reference's support as $\beta \to 0$. The hard maximum is biased upward when the action values are noisy estimates, as [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) demonstrated; the log-sum-exp, being convex, is biased upward too, only less sharply. With a uniform reference this is the soft value iteration of maximum-entropy reinforcement learning.

Value iteration solved the hard equations by sweeping $V \leftarrow \max\_a \textrm{backup}(V)$ from $V = 0$. The same sweep with the soft maximum solves [Eq. 15.3.4](#eq_soft_backup). The proof that the hard sweep contracts ([Convergence via Contraction](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#subsec_vi_contraction)) used only two properties of the maximum: it is monotone, and adding a constant to every entry adds that constant to the maximum. The soft maximum has both, so the soft sweep is also a $\gamma$-contraction, for every $\beta \gt  0$ and every reference (exercise [Soft backup on the lake](#ex_regularized-soft-backup-transplanted)). `soft_max` computes the soft maximum of each row of an array of action values, after subtracting the row's maximum for numerical stability, and returns the tilted policy with it. `soft_v` sweeps `backup` followed by `soft_max`:

<a id="regularized-soft-value-iteration" name="regularized-soft-value-iteration"></a>

```python
def soft_max(Q, p, beta):
    """Row-wise beta log sum_a p(a) exp(Q(a) / beta), and the tilted policy."""
    m = Q.max(1, keepdims=True)                # subtracted for stability
    tilt = p * np.exp((Q - m) / beta)
    V = m[:, 0] + beta * np.log(tilt.sum(1))
    return V, tilt / tilt.sum(1, keepdims=True)

def soft_v(mdp, p, beta, num_iters=400):
    """Soft value iteration V <- soft_max(backup(V)); returns V and pi_beta."""
    V = np.zeros(mdp.num_states)
    for _ in range(num_iters):
        V, pi = soft_max(mdp.backup(V), p, beta)
    return V, pi
```

#### True Return against the KL Budget <a id="subsec_kl_budget" name="subsec_kl_budget"></a>

We now trace the frontier on the gridworld, with one change: the optimizer sees the fitted reward $\hat r$, and we grade with the true one. For each of $36$ values of $\beta$ from $10$ down to $10^{-2.5}$, `soft_v` computes the exact penalized optimum $\pi\_\beta$ for $\hat r$, and we record its true return, its fitted return and its divergence from the reference. For the divergence we use the penalty of the MDP objective, $\mathbb{E}\_{\pi\_\beta}\big[\sum\_t \gamma^t D\_{\textrm{KL}}\big(\pi\_\beta(\cdot \mid s\_t) \Vert \pi\_{\textrm{ref}}(\cdot \mid s\_t)\big)\big]$ from state $0$. It is the KL divergence between the distributions of trajectories that $\pi\_\beta$ and $\pi\_{\textrm{ref}}$ generate when every episode also ends with probability $1 - \gamma$ after each step (exercise [Trajectory divergence](#ex_regularized-trajectory-divergence)). The code weights the per-state divergences `kl` by `visits`, the expected discounted number of visits to each state from state $0$, which one linear solve with the transition matrix of $\pi\_\beta$ provides. It also records the largest residual of [Eq. 15.3.4](#eq_soft_backup) over the sweep:

<a id="regularized-the-measurement-true-return-against-the-kl-budget" name="regularized-the-measurement-true-return-against-the-kl-budget"></a>

```python
m_hat = d2l.TabularMDP(P, r_hat, gamma)
kls, true_ret, fit_ret, resid = [], [], [], 0.0
for beta in np.logspace(1, -2.5, 36):
    V, pi = soft_v(m_hat, pi_ref, beta)
    V_new, _ = soft_max(m_hat.backup(V), pi_ref, beta)
    resid = max(resid, np.abs(V_new - V).max())
    kl = (pi * np.log(np.where(pi > 0, pi / pi_ref, 1.0))).sum(1)
    P_pi = np.einsum('sa,sat->st', pi, P)
    visits = np.linalg.solve(np.eye(16) - gamma * P_pi.T, np.eye(16)[0])
    kls.append(visits @ kl)                    # discounted KL from state 0
    true_ret.append(ret(pi, r_true))
    fit_ret.append(ret(pi, r_hat))
k = int(np.argmax(true_ret))
print(f'largest soft Bellman residual: {resid:.0e}')
print(f'reference: true return {ret(pi_ref, r_true):+.2f}; beta = 10: '
      f'KL {kls[0]:.3f}, true return {true_ret[0]:+.2f}')
print(f'peak: true return {true_ret[k]:+.2f} at KL {kls[k]:.1f}; '
      f'smallest beta: {true_ret[-1]:+.2f} at KL {kls[-1]:.1f}')
d2l.plot(kls, [true_ret, fit_ret], 'KL from the reference (nats)', 'return',
         legend=['true return', 'fitted return'])
```

Every point in the plot is an exact optimum of the penalized objective; the largest Bellman residual is below $10^{-10}$. The fitted return rises throughout, and for exact optima it must. If $\beta\_1 \lt  \beta\_2$ and the optima have fitted returns $J\_1, J\_2$ and divergences $D\_1, D\_2$, optimality gives $J\_1 - \beta\_1 D\_1 \geq J\_2 - \beta\_1 D\_2$ and $J\_2 - \beta\_2 D\_2 \geq J\_1 - \beta\_2 D\_1$. Adding the two gives $(\beta\_2 - \beta\_1)(D\_1 - D\_2) \geq 0$, so $D\_1 \geq D\_2$, and the first inequality then gives $J\_1 \geq J\_2$.

The true return behaves differently. It rises from the reference's $-0.12$ to $+0.53$ at $3.7$ nats, close to the true optimum of $+0.59$, and then falls to $-1.83$ as the policy concentrates on the hazard lane. A moderate push on the fitted reward improves the true return, and a stronger one exploits the moves the data never measured. Over $24$ preference datasets the peak lies between about $+0.5$ and the optimum $+0.59$ at a few nats, and the true return falls after it in $21$. In the other three it does not fall within the swept range: in one the fitted optimum is the true one, and in two the fitted values of the safe and hazard routes nearly tie, so the penalized optimum keeps the safe route down to $\beta = 10^{-2.5}$. How far from the reference the peak sits and how deep the fall goes depend on how well the comparisons cover the hazard and on what it costs. Gao et al. (2023) measured the same rise and fall for language models optimized against a learned reward model and graded by a held-out one.

The peak of the true return is invisible to the optimizer, which sees only the fitted curve, and that curve rises monotonically. In practice $\beta$ is therefore chosen by evaluating the policy against something other than the reward model it was trained on: held-out comparisons, human judgments, or a checker. With a uniform reference the same penalty is an entropy bonus, and [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac) builds an off-policy actor-critic for continuous actions that maximizes it. Its critic evaluates its own policy under the reward with the entropy bonus rather than iterating the log-sum-exp backup; by the identity in the proof of the proposition, the two agree when the policy is the tilted one. [Section 15.8](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_rl_sequences) applies the closed form [Eq. 15.3.3](#eq_kl_optimum) to the verifier task of [Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning), where it predicts the $\beta$ at which a hedged answer stops paying. Every method so far has learned from fresh samples of the current policy or from a known model; [Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn) asks whether a network can learn action values from stored transitions of any policy, as the Q-table of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) did.

### Summary <a id="summary-3" name="summary-3"></a>

A reward fitted to comparisons is accurate only where the comparisons are. Comparisons between trajectories from a common start cannot see a potential shaping of the reward, and pairs the data never cover keep whatever value the fit started with. An optimizer exploits those gaps: in the gridworld, the plan on the fitted reward walks through hazard cells that the reference rarely entered. Penalizing the KL divergence from the reference changes the objective, and its exact optimum is the reference tilted by $e^{r/\beta}$, with value $\beta \log Z$; a uniform reference turns the penalty into an entropy bonus. In an MDP the tilt uses the soft action value, which satisfies a Bellman equation with a log-sum-exp in place of the maximum. Sweeping the penalty's weight, the fitted return rises monotonically while the true return peaks at a moderate divergence and then falls, so the weight must be chosen by an evaluation the optimizer does not see.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_regularized-identifiability" name="ex_regularized-identifiability"></a>**Identifiability and scale.** The Bradley-Terry model
   [Eq. 15.3.1](#eq_bradley_terry) is fitted to comparisons of two responses $y$ and
   $y'$ to the same prompt $x$.
    1. Show that replacing $r(x, y)$ by $r(x, y) + f(x)$, for any function $f$
       of the prompt, leaves the likelihood of every such dataset unchanged.
       Conversely, join two responses to $x$ by an edge whenever the dataset
       compares them. Show that two rewards that assign the same preference
       probability to every compared pair differ by a constant on each
       connected component of this graph. What is identified when the graph
       of one prompt has several components?
    1. Suppose that the annotators label according to
       $P(y \succ y') = \sigma\big(\omega\\, (r^\ast(x, y) - r^\ast(x, y'))\big)$ for
       some consistency $\omega \gt  0$, and that [Eq. 15.3.1](#eq_bradley_terry) is
       fitted by maximum likelihood on unlimited data. Which reward does the
       fit recover?
    1. Show that the optimum [Eq. 15.3.3](#eq_kl_optimum) for the fitted reward at
       coefficient $\beta$ is the optimum for $r^\ast$ at coefficient
       $\beta / \omega$. Suppose that $\beta$ was tuned against a reward
       model fitted to the labels of one pool of annotators. How strong a
       penalty is the same $\beta$ for a reward model fitted to the labels of
       a less consistent pool, that is, one with a smaller $\omega$?
1. <a id="ex_regularized-trajectory-divergence" name="ex_regularized-trajectory-divergence"></a>[code] **Trajectory divergence.** Let $p\_\pi(\tau)$ denote the probability
   that a policy $\pi$, started at state $0$, produces the trajectory
   $\tau = (s\_0, a\_0, s\_1, a\_1, \ldots, s\_T)$ of a fixed horizon $T$.
    1. Show that
       $\displaystyle D\_{\textrm{KL}}\big(p\_\pi \Vert p\_{\pi\_{\textrm{ref}}}\big) = \mathbb{E}\_\pi\Big[\sum\_{t=0}^{T-1} D\_{\textrm{KL}}\big(\pi(\cdot \mid s\_t) \Vert \pi\_{\textrm{ref}}(\cdot \mid s\_t)\big)\Big].$
       Which factors of $p\_\pi(\tau)$ cancel, and why can the divergence
       therefore be estimated from trajectories of $\pi$ without a model of
       the transitions?
    1. Let the trajectory instead end after each step with probability
       $1 - \gamma$, independently of the actions. Show that the divergence
       between the two trajectory distributions becomes the discounted sum
       of per-state divergences that the sweep of [True Return against the KL Budget](#subsec_kl_budget)
       appends to `kls` as `visits @ kl`.
    1. Take the policy $\pi\_\beta$ at the peak of the true return in that
       sweep. Average $\mathbf{c}(\tau)^\top \log(\pi\_\beta / \pi\_{\textrm{ref}})$,
       with the logarithm taken entrywise and flattened like
       $\mathbf{c}(\tau)$, over 2000 trajectories from
       `sample_traj(mdp, pi, rng, T=400)`, and compare the average with the
       divergence of $3.7$ nats printed at the peak. Some of the
       per-trajectory values are negative. Why does this not contradict
       Gibbs' inequality?
1. <a id="ex_regularized-soft-backup-transplanted" name="ex_regularized-soft-backup-transplanted"></a>[code] **Soft backup on the lake.** The proof in
   [Convergence via Contraction](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#subsec_vi_contraction) used one property of the maximum,
   $|\max\_a f(a) - \max\_a g(a)| \leq \max\_a |f(a) - g(a)|$.
    1. Let
       $m\_\beta(f) = \beta \log \sum\_a \pi\_{\textrm{ref}}(a)\\, e^{f(a) / \beta}$.
       Show that $m\_\beta$ is monotone and that
       $m\_\beta(f + c) = m\_\beta(f) + c$ for every constant $c$, and deduce
       that $m\_\beta$ has the same property as the maximum. Conclude that the
       backup [Eq. 15.3.4](#eq_soft_backup) is a $\gamma$-contraction for every
       $\beta \gt  0$ and every reference.
    1. Apply `soft_v` to the slippery lake of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), built
       as a `d2l.TabularMDP`, with a uniform reference. Plot
       $V\_\beta(s\_0)$ against $\beta$ on a logarithmic grid from $10^{-4}$ to
       $10^2$. Which two values computed in [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) does the
       curve approach at its two ends? Explain with the regularized objective
       why the curve is monotone.
    1. At about which $\beta$ does $V\_\beta(s\_0)$ lie halfway between the two
       limits? Compare this coefficient with the differences between the
       optimal action values $Q^\ast(s\_0, a)$ of the lake.
1. <a id="ex_regularized-neural-reward-models" name="ex_regularized-neural-reward-models"></a>[extended] **Neural reward models.** ● The linear fit of `r_hat` leaves
   the pairs without data near zero, whereas a neural reward model
   extrapolates according to its inductive bias. Replace the 64 weights `w`
   by the outputs of a multilayer perceptron with two hidden layers of 64
   ReLU units, one output per state-action pair, and set the row of the goal
   to zero. Train it on the same `D` and `y` with the Bradley-Terry negative
   log-likelihood, Adam at learning rate $0.01$, for 2000 full-batch steps.
    1. Train one model whose input is a one-hot code of the state and the
       action, and one whose input is the two grid coordinates of the state,
       scaled to $[0, 1]$, together with a one-hot code of the action, with
       four seeds each. For every model, report the rms error on `core`, the
       fitted rewards of the moves `into` the hazard cells, and the true
       return of `plan`.
    1. Repeat the sweep of [True Return against the KL Budget](#subsec_kl_budget) on each fitted reward.
       Which representation needs the penalty? Which property of its input
       explains the difference?
1. <a id="ex_regularized-frontier-is-concave" name="ex_regularized-frontier-is-concave"></a>**Slope of the frontier.** ● Write $u = 1 / \beta$, and let
   $R(u)$ and $D(u)$ denote the expected reward and the
   divergence $D\_{\textrm{KL}}(\pi^\star \Vert \pi\_{\textrm{ref}})$ of the
   optimum [Eq. 15.3.3](#eq_kl_optimum).
    1. Show that $R(u) = \frac{d}{du} \log Z$ and that
       $R'(u) = \textrm{Var}\_{\pi^\star}(r)$. Then use the value
       $\beta \log Z$ of the proposition to show that
       $D'(u) = u\\, \textrm{Var}\_{\pi^\star}(r)$.
    1. Conclude that the frontier traced by `front` and `kl_f` has slope
       $\beta$ at the point $\pi^\star$, and that it is increasing and concave
       whenever $r$ is not constant on the support of $\pi\_{\textrm{ref}}$.
    1. Show that $\pi^\star$ also solves the constrained problem
       $\max\_\pi \mathbb{E}\_\pi[r]$ subject to
       $D\_{\textrm{KL}}(\pi \Vert \pi\_{\textrm{ref}}) \leq D(u)$. Which
       quantity of the constrained problem does $\beta$ become?
    1. Best-of- $N$ sampling draws $N$ independent samples from
       $\pi\_{\textrm{ref}}$ and keeps the one with the highest reward. When
       the reward has a continuous distribution under the reference, show
       that the divergence of the best-of- $N$ distribution from the reference
       is $\log N - (N-1)/N$. For the five-action bandit `p_ref`, `r`, whose
       rewards are distinct and increasing, best-of- $N$ picks action $a$ with
       probability $F(a)^N - F(a-1)^N$, where $F(a)$ is the reference
       probability of the actions up to $a$. Plot its expected reward against
       its divergence for $N = 1, \ldots, 16$, together with `front` and
       `kl_f`. How close does it come to the frontier, and does its
       divergence stay below $\log N - (N-1)/N$?
1. <a id="ex_regularized-moving-reference" name="ex_regularized-moving-reference"></a>**A moving reference.** ● The trust region of [Section 15.2](#sec_ppo) measures
   divergence from the previous iterate. This section showed that the
   idealized update
   $\pi\_{k+1} = \mathrm{argmax}\_\pi\ \mathbb{E}\_\pi[r] - \tilde{\beta}\\, D\_{\textrm{KL}}(\pi \Vert \pi\_k)$,
   started at $\pi\_0 = \pi\_{\textrm{ref}}$, converges to the argmax.
    1. Now add the fixed-reference penalty of [Eq. 15.3.2](#eq_kl_objective), as
       PPO-style fine-tuning does, so that $\pi\_{k+1}$ maximizes
       $\displaystyle \mathbb{E}\_\pi[r] - \beta\\, D\_{\textrm{KL}}(\pi \Vert \pi\_{\textrm{ref}}) - \tilde{\beta}\\, D\_{\textrm{KL}}(\pi \Vert \pi\_k).$
       Show that, up to a constant,
       $\displaystyle \log \pi\_{k+1} = \frac{\beta \log \pi\_{\textrm{ref}} + \tilde{\beta} \log \pi\_k + r}{\beta + \tilde{\beta}},$
       and find the limit of $\pi\_k$. Which coefficient determines the limit?
       How fast is the limit approached?
    1. Show that the recursion of part a is the update of `solve_kl` with a
       suitable step size, and express that step size through $\beta$ and
       $\tilde{\beta}$. Which of the convergent step sizes of
       `solve_kl` have no interpretation as a trust region?
1. <a id="ex_regularized-forward-kl-penalty" name="ex_regularized-forward-kl-penalty"></a>[code] **Forward-KL penalty.** ● [The Direction of the Divergence](#subsec_kl_direction) contrasts
   the reverse divergence of [Eq. 15.3.2](#eq_kl_objective) with the forward one.
   Replace the penalty by the forward divergence,
   $\displaystyle \max\_\pi\ \mathbb{E}\_{a \sim \pi}\big[r(a)\big] - \beta\\, D\_{\textrm{KL}}\big(\pi\_{\textrm{ref}} \Vert \pi\big).$
    1. Introduce a multiplier $m$ for the constraint
       $\sum\_a \pi(a) = 1$, and show that the optimum is
       $\pi(a) = \beta\\, \pi\_{\textrm{ref}}(a) / (m - r(a))$, where
       $m \gt  \max\_a r(a)$ is the unique value for which these
       probabilities sum to one.
    1. Let $\Delta(a) = \max\_{a'} r(a') - r(a) \gt  0$ be the reward gap of a
       suboptimal action $a$. As $\beta \to 0$, how fast does
       $\pi(a) / \pi\_{\textrm{ref}}(a)$ vanish under the forward penalty, and
       how fast under the reverse penalty?
    1. For the five-action bandit `p_ref`, `r`, compute the forward optimum
       by bisection on $m$. For each penalty, find the $\beta$ at which
       the optimum's expected reward is $2.9$, and compare the two optima
       action by action. Which actions receive more probability under the
       forward penalty, and how does this match
       [The Direction of the Divergence](#subsec_kl_direction)?

[Discussions](https://d2l.discourse.group/t/36803)

