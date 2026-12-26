# Deep Reinforcement Learning — Part 2 of 2

Part 2 of 2 of [Deep Reinforcement Learning](21_chapter_deep-reinforcement-learning.md).

## Deep Q-Networks <a id="sec_dqn" name="sec_dqn"></a>

In [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) an agent learned a table of action values one transition at a time, from transitions that any behavior could have produced. In [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) we replaced a policy table by a network and trained it on CartPole. Doing the same for Q-learning looks like a one-line change: let a network output the two action values and keep the update. For the policy gradient the swap cost nothing, because nothing in its derivation used the table. For Q-learning the table sits inside the target, $r + \gamma \max_{a'} Q(s', a')$. Once the table is a network, every update moves the target together with the prediction, one update changes the values of states it never visited, and the contraction argument that made the tabular method converge no longer applies. Can a network keep the table's licence to learn from any transition?

In 2013 a group at DeepMind made the swap work: a network learned to play seven Atari games from the screen pixels, training on a store of past transitions (Mnih, 2013). They called it a Deep Q-Network (DQN). By 2015 the same network and hyperparameters, now with a frozen copy of the network to compute targets from, played 49 games, more than half of them about as well as a human tester (Mnih, 2015). The two devices that kept it stable, the store of transitions and the frozen copy, have been part of almost every off-policy deep method since. They also give the agent what the preceding sections could not: actor-critic used each batch once and PPO for a few epochs, while DQN trains on every transition it has stored, many times over.

We first show why the naive swap can fail, on a seven-state example whose weights grow without bound although there is no sampling noise. We then build DQN on CartPole, remove the frozen copy to see what it prevents, and end with the bias that the maximum in the target creates and a small change that reduces it. [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) replaced that maximum by a soft one; here it stays hard.

<a id="dqn-deep-q-networks-1" name="dqn-deep-q-networks-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="dqn-deep-q-networks-4" name="dqn-deep-q-networks-4"></a>

```python
import copy
import gymnasium as gym
```

<a id="dqn-deep-q-networks-5" name="dqn-deep-q-networks-5"></a>

```python
torch.set_num_threads(1)
```

We again use CartPole with discount $0.99$, but specify the training budget as $50{,}000$ environment steps because episode length changes as the policy improves. The agent takes one gradient step after every two environment steps, on a minibatch of 128 stored transitions. Its Q-network maps a state through two hidden layers of 128 units to one value per action, and the greedy action is the argmax. Exploration is $\epsilon$-greedy, with $\epsilon$ falling linearly from 1 to 0.05 over the first 10,000 steps, the `linear_schedule` of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning). `make_env` builds the environment, whose optional argument `copies` offers each action several times (it serves the last experiment of the section and is 1 until then).

<a id="dqn-deep-q-networks-2" name="dqn-deep-q-networks-2"></a>

```python
gamma, num_env_steps, num_seeds = 0.99, 50_000, 3
buffer_size, batch_size, lr = 200_000, 128, 1e-3
train_freq, sync_every, warmup, grad_clip = 2, 250, 1_000, 10.0
epsilon = d2l.linear_schedule(1.0, 0.05, 10_000)

def make_env(copies=1):
    """CartPole; with copies > 1 each of its two actions is offered `copies`
    times (action a moves the cart as action a % 2), which leaves Q* as is."""
    env = gym.make('CartPole-v1')
    return env if copies == 1 else gym.wrappers.TransformAction(
        env, lambda a: a % 2, gym.spaces.Discrete(2 * copies))
```

Next, `make_qnet(seed, copies=1)` constructs a seeded two-hidden-layer MLP that
maps the 4-dimensional CartPole state to $2 \times \text{copies}$ action
values:

<a id="dqn-deep-q-networks-3" name="dqn-deep-q-networks-3"></a>

```python
def make_qnet(seed, copies=1):
    """A seeded Q-network with one output per action."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 2 * copies))
```

### Sources of Instability <a id="sources-of-instability" name="sources-of-instability"></a>

#### The Semi-Gradient Update <a id="the-semi-gradient-update" name="the-semi-gradient-update"></a>

Replace the table of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) by a network $Q_w$ with parameters $w$, and the update stays what it was, a semi-gradient step toward the bootstrapped target. Sample a transition $(s, a, r, s')$, form the target

$$y = r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_w(s', a'),$$

hold $y$ fixed, and take one optimizer step that moves $Q_w(s, a)$ toward $y$. The indicator removes the bootstrap when $s'$ ends the episode. Each step is a step of ordinary regression toward a fixed number. The sequence of steps is not descent on any fixed objective, though, because the number moves with $w$, which [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) observed for every bootstrapped target. A falling loss therefore shows that the network fits its current targets, not that the targets are right.

For a table, the expected update is a damped step of value iteration, and the Bellman backup is a contraction ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)): it shrinks the largest error over all states by the factor $\gamma$. A network cannot represent every backed-up function, so each regression returns the function in its class closest to the targets. "Closest" is measured by least squares over the training data, in which the error at a state counts in proportion to how often the data visit it; for linear features this fit is a projection. The backup shrinks the largest error, while the fit shrinks a visitation-weighted average error. The two measures disagree, and a fit that reduces the weighted error can enlarge the error at a rarely visited state, which the next backup carries into the targets of the states that lead there. When the data come from the policy being evaluated, the two measures agree well enough for linear features to converge (Tsitsiklis & VanRoy, 1997). With data from another policy, even linear features can diverge.

#### Correlated Data and Moving Targets <a id="correlated-data-and-moving-targets" name="correlated-data-and-moving-targets"></a>

Two couplings make the network case harder in practice than the table case. The first is in the data. Consecutive transitions of one episode are nearly identical, since the cart and pole move only slightly from one step to the next, so training on the stream as it arrives updates a narrow region of the state space many times in a row. A table changes only the visited entry, so correlation only slows it down. A network changes its predictions at many states with every step ([Figure: What one value update touches](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#fig_rl_table_vs_network)), so a run of similar updates can overwrite what it learned elsewhere.

The second coupling is in the targets. The target $y$ contains $Q_w$, so every optimizer step changes both the prediction and the number it is regressed toward. The critic of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) had the same coupling, but it was refitted on fresh transitions of the current policy after every update, so an error at the states the policy visits was soon exposed and corrected.

#### The Deadly Triad and Baird's Counterexample <a id="subsec_dqn-deadly-triad" name="subsec_dqn-deadly-triad"></a>

Three ingredients meet in the network version of Q-learning: *function approximation*, *bootstrapping*, and *off-policy data*, that is, data collected by a policy other than the one whose values are learned. [Figure: The deadly triad](#fig_rl_deadly_triad) places the algorithms of this chapter and the last by the ingredients they use. Each region with two ingredients holds a method that converges under its own conditions. Tabular Q-learning bootstraps from off-policy data and converges under the step-size conditions of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning). Linear temporal-difference learning, the critic of actor-critic in its simplest form, bootstraps with function approximation and converges for linear features when the data come from the evaluated policy. Behavior cloning fits a network to off-policy data without bootstrapping, which is supervised regression to fixed labels. These are sufficient conditions, not a theorem about pairs: nonlinear temporal-difference learning can diverge even on-policy (Tsitsiklis & VanRoy, 1997). The name *deadly triad* refers to all three ingredients at once (Sutton & Barto, 2018; vanHasselt et al., 2018).

Baird's counterexample isolates the triad in a seven-state linear problem (Baird, 1995). Every reward is zero, so the true value function is zero and is represented exactly by $w = 0$. The computation uses expected temporal-difference updates, so there is no sampling noise. It weights the seven states uniformly, an off-policy distribution, while it evaluates a policy that always moves to state 7:

<a id="dqn-the-deadly-triad" name="dqn-the-deadly-triad"></a>

```python
w = np.ones(8)                             # eight weights for seven states
w[6] = 10.0                                # the classic starting point
Phi = np.zeros((7, 8))                     # linear values v = Phi w
Phi[:6, :6], Phi[:6, 7] = 2 * np.eye(6), 1.0   # v(i) = 2 w_i + w_8
Phi[6, 6], Phi[6, 7] = 1.0, 2.0                # v(7) = w_7 + 2 w_8
sup = []
for _ in range(1000):
    v = Phi @ w                            # every reward is 0
    delta = gamma * v[6] - v               # the next state is always state 7
    w += 0.01 * (delta[:, None] * Phi).mean(0)   # uniform state weighting
    sup.append(np.abs(w).max())
print(f'sup norm of w after 0, 500, 1000 sweeps: 10, {sup[499]:.0f}, '
      f'{sup[-1]:.0f}')
print(f'the value the weights claim for state 7: {(Phi @ w)[6]:.0f}, '
      f'true value 0')
d2l.plot(np.arange(1, 1001), sup, 'sweeps over all seven states',
         'sup norm of w', yscale='log')
```

After a transient, the weights grow by a factor per sweep that settles to a constant: after a thousand sweeps their sup norm has grown from $10$ to $335$, and the value that the weights claim for state 7 is $677$, although its true value is zero. No sampling error is involved, and a smaller step size slows the divergence but does not remove it. Since the true value function is representable, the cause is not an approximation error either. Under the off-policy weighting, the expected update has a direction along which the weights grow (Sutton & Barto, 2018). Weighting the states by the evaluated policy's own visits instead stops the divergence, although the values it reaches are wrong at the states that this weighting never visits (exercise [Baird under on-policy weighting](#ex_dqn-baird-on-policy)).

Replay and target networks do not remove an ingredient of the triad. They reduce temporal correlation and slow the changes of the targets, which makes training much more stable in practice but does not restore a general convergence guarantee.

![The deadly triad. Each circle is one ingredient, and every region is occupied by an algorithm these two chapters have taught; the center, all three ingredients at once, is where DQN and offline Q-learning live, and where Baird's counterexample shows that divergence is possible. Drop any one ingredient and a convergence argument becomes available, each under its own step-size, coverage and representation conditions: the triad is a warning pattern, not an if-and-only-if theorem.](img/mdl-rl-deadly-triad.svg)

<a id="fig_rl_deadly_triad" name="fig_rl_deadly_triad"></a>

### Replay and Target Networks <a id="replay-and-target-networks" name="replay-and-target-networks"></a>

DQN answers the two couplings with two devices, one for each. [Figure: Deep Q-learning as a data flow](#fig_rl_dqn_dataflow) shows how they fit together.

![Deep Q-learning as a data flow. The behavior policy acts with the online network; transitions enter the replay buffer, and uniformly sampled minibatches scramble time, which makes the data nearly independent and reusable. The regression target is computed by a frozen copy of the network, refreshed every $C$ steps, so the targets stand still between syncs. The gradient flows along exactly one path, into the online network; the marked edge from the frozen copy carries no gradient. Each stored transition carries the flag $\mathrm{term}$, and the mask $1 - \mathrm{term}$ in the target stops the bootstrap only at a true termination. The drawn buffer is full and evicting its oldest entries, the steady state of a long run; in this section's runs the 50,000-step budget never fills the 200,000-slot ring, so nothing is evicted.](img/mdl-rl-dqn-dataflow.svg)

<a id="fig_rl_dqn_dataflow" name="fig_rl_dqn_dataflow"></a>

#### Experience Replay <a id="experience-replay" name="experience-replay"></a>

The remedy for correlated data is an *experience replay buffer* (Lin, 1992). Every transition is stored in a large array, and each training minibatch is drawn uniformly from the array. A minibatch then combines transitions collected at different times, and each transition is used in many updates. Q-learning permits this because the target for $(s, a, r, s')$ does not depend on the policy that chose $a$. Replay has a drawback: most stored transitions were collected by older policies, so an error in the targets can persist over many updates until the current behavior revisits the states where it lives.

`ReplayBuffer` keeps the five fields of a transition in preallocated arrays: the state, the action, the reward, the next state, and the flag `term` that records termination. `add` writes a transition at the next free slot, overwriting the oldest one once the array is full, and `sample` draws `batch_size` slots uniformly and returns them as the `Batch` of [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient):

<a id="dqn-replay-and-the-off-policy-licence" name="dqn-replay-and-the-off-policy-licence"></a>

```python
class ReplayBuffer:  #@save
    """A ring of transitions in preallocated numpy; sample() returns a Batch."""
    def __init__(self, capacity, obs_dim):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.term = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, obs, act, rew, next_obs, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.term[i] = next_obs, term
        self.ptr, self.size = (i + 1) % self.capacity, min(self.size + 1,
                                                           self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size, rng):
        """batch_size transitions drawn uniformly, each a one-step
        fragment: ep_ends marks every transition as its own episode."""
        i = rng.integers(self.size, size=batch_size)
        return d2l.Batch(self.obs[i], self.act[i], self.rew[i],
                         self.next_obs[i], self.term[i],
                         np.arange(1, batch_size + 1))
```

The capacity in this section is $200{,}000$ transitions, larger than the $50{,}000$-step budget, so no transition is evicted; exercise [Replay reuse and buffer capacity](#ex_dqn-shrink-buffer) studies a smaller buffer. `sample` declares every transition an episode fragment of length one, because a uniform draw has no episode order. On such a batch `reward_to_go` is the reward itself, and the `truncation_bootstrap` of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) adds $\gamma (1 - \mathrm{term})\\, \hat{V}(s')$ for a given value estimate $\hat V$, so their sum is the one-step target that `td_target` from [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) computes. Replay leaves only the one-step target, which is why it pairs with one-step bootstrapping. An $n$-step target needs consecutive transitions, so the buffer would have to keep their order (exercise [n-step targets from replay](#ex_dqn-nstep-replay)).

#### The Target Network <a id="the-target-network" name="the-target-network"></a>

The remedy for moving targets is the *target network* (Mnih, 2015). A frozen copy $Q_{w^-}$ of the online network computes every bootstrap,

$$y = r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a'} Q_{w^-}(s', a'),$$

<p align="right">(15.4.1)</p>

<a id="eq_dqn_target" name="eq_dqn_target"></a>

and the copy is synchronized with the online weights, $w^- \leftarrow w$, every $C$ environment steps, here 250. Between synchronizations the targets stand still, and the online network solves an ordinary regression problem. Predictions feed back into targets once per synchronization instead of once per gradient step. The critic of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) bootstrapped from its newest weights, because each batch was fresh; replay removes that freshness, and DQN accepts targets a few hundred steps old in exchange for a regression problem that changes slowly.

Two further controls bound the size of a step. The Huber loss is quadratic for residuals below 1 and linear above, so its derivative with respect to the prediction never exceeds 1. The full gradient also contains $\nabla_w Q_w(s, a)$, which the Huber loss does not bound, so the update clips the norm of the parameter gradient at 10, the default of Stable-Baselines3 rather than of the original paper (Raffin et al., 2021). In code, `q_values` runs the network on a NumPy state without recording gradients, `fit_q` takes one clipped Huber step of $Q_w(s, a)$ toward fixed targets $y$, and `q_step` is the DQN update: the targets are `batch.td_target` with the bootstrap $\max_{a'} Q_{w^-}(s', a')$ of the frozen copy.

<a id="dqn-the-target-network-1" name="dqn-the-target-network-1"></a>

```python
def q_values(qnet, obs):
    """The acting forward: numpy in, numpy out, no gradient recorded."""
    with torch.inference_mode():
        return qnet(torch.as_tensor(obs)).numpy()

def fit_q(qnet, opt, batch, y):
    """One clipped Huber regression step of Q_w(s, a) toward the fixed y."""
    pred = qnet(torch.as_tensor(batch.obs)).gather(
        -1, torch.as_tensor(batch.act)[:, None]).squeeze(-1)
    loss = nn.functional.huber_loss(pred, torch.as_tensor(y))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(qnet.parameters(), grad_clip)
    opt.step()

def q_step(qnet, target, opt, batch):
    """The DQN update: the critic's own td_target, bootstrapped by the copy."""
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s).max(-1), gamma))
```

#### The Training Loop <a id="the-training-loop" name="the-training-loop"></a>

The parts of the learner that differ between frameworks come from `make_learner`: the frozen copy, the optimizer, `update`, which takes one step of the update rule `step` on a sampled batch, and `sync`, which copies the online weights into the frozen copy.

<a id="dqn-the-target-network-3" name="dqn-the-target-network-3"></a>

```python
def make_learner(qnet, step):
    """DQN's moving parts: the frozen copy, Adam, the update and the sync."""
    target = copy.deepcopy(qnet)
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    update = lambda b: step(qnet, target, opt, b)
    sync = lambda: target.load_state_dict(qnet.state_dict())
    return update, sync
```

The loop acts $\epsilon$-greedily with `epsilon_greedy` of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), which takes a random action with probability $\epsilon$ and the argmax otherwise, stores every transition, and after the warm-up of 1,000 steps calls `update` on a sampled minibatch every second step. One switch sets up the experiment of this section. With `use_target=True` the copy is refreshed every `sync_every` steps. With `use_target=False` it is refreshed after every step, so the target is computed by the online network itself, the naive recipe without a target network. The argument `step` selects the update rule, and `copies` the number of copies of each action. At the end of every episode the generator yields the step count, the episode's return, and the network's estimate $\max_a Q_w(s_0, a)$ at the centered start state $s_0 = \mathbf{0}$.

<a id="dqn-the-training-loop-1" name="dqn-the-training-loop-1"></a>

```python
def train_dqn(seed, qnet, use_target=True, step=q_step, copies=1):
    """DQN on CartPole; yields (env step, episode return, max_a Q(s0, a))."""
    rng, env = np.random.default_rng(seed), make_env(copies)
    update, sync = make_learner(qnet, step)
    buffer, s0 = ReplayBuffer(buffer_size, 4), np.zeros(4, np.float32)
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    for t in range(1, num_env_steps + 1):
        a = d2l.epsilon_greedy(q_values(qnet, obs), epsilon(t), rng)
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        if terminated or truncated:
            yield t, ep_return, q_values(qnet, s0).max()
            obs, ep_return = env.reset()[0], 0.0
        if len(buffer) >= warmup and t % train_freq == 0:
            update(buffer.sample(batch_size, rng))
        if t % (sync_every if use_target else 1) == 0:
            sync()
```

The buffer stores `terminated`, never `truncated`. A CartPole episode cut off at 500 steps ends in a state that has a future, and [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) showed that masking the bootstrap there teaches the network that surviving is worthless; exercise [Terminated, not done](#ex_dqn-terminated-not-done) traces what would go wrong.

#### The Target-Network Ablation <a id="subsec_dqn-ablation" name="subsec_dqn-ablation"></a>

Is the frozen copy needed? We train three seeds of each arm, identical except for the switch. Statements below about how often something happens across seeds were checked over twenty seeds per arm. The networks are built outside the training loop so that later cells can evaluate the trained agents. `train_checked` wraps `train_dqn`. It collects the per-episode records and, at the first episode end past every multiple of 5,000 environment steps, runs the *greedy policy*, which always takes $\mathrm{argmax}_a Q_w(s, a)$, for ten episodes on a separate copy of the environment, and once more at the end of the budget; `d2l.evaluate` is the Monte Carlo evaluation of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), which averages the returns of a policy over a number of episodes, and `greedy` turns a Q-network into such a policy. These checks do not change training; we read them once the value estimates are understood.

<a id="dqn-the-ablation-1" name="dqn-the-ablation-1"></a>

```python
def greedy(qnet):
    """The greedy policy of a Q-network, (obs, rng) -> argmax_a Q(obs, a)."""
    return lambda s, rng: int(q_values(qnet, s).argmax())

def train_checked(seed, qnet, every=5_000, episodes=10, **kwargs):
    """train_dqn, plus a greedy evaluation over a few episodes at the first
    episode end past every multiple of `every` steps, and one at the end."""
    env, run, checks = make_env(kwargs.get('copies', 1)), [], []
    env.reset(seed=10_000 + seed)
    for t, ret, v0 in train_dqn(seed, qnet, **kwargs):
        run.append((t, ret, v0))
        if t >= every * (len(checks) + 1):
            checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    checks.append(d2l.evaluate(env, greedy(qnet), episodes))
    return run, checks
```

Using `train_checked`, we now train three seeds for each arm in
`arms = ('DQN', 'no target network')`, storing the per-episode training records
in `runs` and the periodic greedy-evaluation scores in `checks`:

<a id="dqn-the-target-network-ablation-1" name="dqn-the-target-network-ablation-1"></a>

```python
arms = ('DQN', 'no target network')
qnets = {arm: [make_qnet(seed) for seed in range(num_seeds)] for arm in arms}
runs, checks = {}, {}
for arm in arms:
    out = [train_checked(seed, qnets[arm][seed], use_target=arm == 'DQN')
           for seed in range(num_seeds)]
    runs[arm], checks[arm] = [r for r, _ in out], [c for _, c in out]
```

Seeds finish different numbers of episodes, so we plot against environment steps, the unit the budget is written in. `d2l.on_grid` resamples each run's per-episode records onto a common grid of environment steps, and `d2l.plot_curves` draws the median over seeds with a band from the lowest to the highest seed:

<a id="dqn-the-ablation-2" name="dqn-the-ablation-2"></a>

```python
grid = np.arange(1, num_env_steps // 1000 + 1) * 1000
d2l.plot_curves({arm: d2l.on_grid(runs[arm], grid, 1) for arm in runs},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='return of the behavior policy', smooth=5,
                reference=500)
```

With a target network every seed improves from the random policy's return of about 20 to returns in the hundreds, although the curves stay ragged. The behavior return understates the policy, because the final exploration rate $\epsilon = 0.05$ still forces a random action on one step in twenty. Without a target network the return never rises above the random policy's and soon falls to about 9, the length of an episode in which the cart is pushed the same way at every step.

The value estimates show what went wrong. The training loop records $\max_a Q_w(s_0, a)$ at the centered start state, and we can say in advance where it should end. The buffer masks the bootstrap only on `terminated`, so the update keeps bootstrapping across the 500-step limit, and the state contains no clock. The network therefore learns the value of a continuing task, in which the time limit stops data collection but not the process. A policy that balances the pole forever earns $\sum_t \gamma^t = 1/(1-\gamma) = 100$ from the start, and no policy earns more, because every step pays 1. The dashed line marks this ceiling:

<a id="dqn-the-ablation-5" name="dqn-the-ablation-5"></a>

```python
ceiling = 1 / (1 - gamma)
d2l.plot_curves({'DQN': d2l.on_grid(runs['DQN'], grid, 2)},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
print(f'continuing-task ceiling: {ceiling:.0f}; the no-target arm ends at ' +
      ', '.join(f'{np.asarray(r)[-1, 2]:.0e}' for r in
                runs['no target network']))
```

DQN's estimate climbs toward the ceiling, while the estimate without a target network passes $10^8$. The runaway goes up rather than in an arbitrary direction because CartPole pays 1 at every step. Every target of a transition that does not end the episode is $1 + \gamma \max_{a'} Q_w(s', a')$, one more than a discounted output of the network itself, and the shared parameters that lift $Q_w(s, a)$ toward it also lift $Q_w(s', \cdot)$, because $s'$ is close to $s$. The target stays ahead of the prediction at every step, and nothing stops the climb. [Figure: Q-learning without a target network, on CartPole](#fig_rl_target_feedback) draws the cycle, and the one edge of it that a frozen copy cuts.

![Q-learning without a target network, on CartPole. A gradient step lifts $Q_w(s, a)$ toward its target $y$; the shared weights lift $Q_w(s', \cdot)$ as well; the next target is computed from $Q_w(s', \cdot)$ and rises with it, and the next step follows the higher target. A frozen copy $Q_{w^-}$ computes the target instead and so cuts the marked edge until the next synchronization.](img/mdl-rl-target-feedback.svg)

<a id="fig_rl_target_feedback" name="fig_rl_target_feedback"></a>

A frozen copy holds the target still for 125 gradient steps, so values can climb only one synchronization at a time. Suppose every value starts at zero and the online network fits its targets exactly between two synchronizations. Then after $n$ synchronizations no value exceeds

$$\sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma},$$

the discounted return of $n$ steps of reward 1. The budget holds about 196 synchronizations after the first gradient step, which bounds the start-state value by about 86. The plotted estimate follows this bound closely, a few points above it from about 10,000 steps on, and ends above 86 on every seed, because a network generalizes: a step that lifts the value of one state lifts its neighbors too, so value spreads faster than one backup per synchronization (exercise [The sync period](#ex_dqn-sync-period)).

A target network is one repair for this feedback, not the only one. PQN (Gallici et al., 2025) drops both the frozen copy and the replay buffer, normalizes the activations of every hidden layer, and collects data from many environments in parallel; exercise [LayerNorm instead of a target network](#ex_dqn-layernorm) tries the normalization on CartPole.

#### Evaluation of the Greedy Policy <a id="evaluation-of-the-greedy-policy" name="evaluation-of-the-greedy-policy"></a>

The return curve is a poor summary of a run. It includes the exploratory actions, its final value depends on when the run happens to stop, and its best value is chosen after looking at the whole curve, which flatters every method. We therefore evaluate the greedy policy at budgets fixed in advance. These are the checks that `train_checked` recorded, a ten-episode greedy return after every 5,000 environment steps and one at the end of the budget:

<a id="dqn-the-ablation-3" name="dqn-the-ablation-3"></a>

```python
print('greedy return (10 episodes) every 5,000 environment steps')
for arm in arms:
    for seed, c in enumerate(checks[arm]):
        print(f'{arm:>17}, seed {seed}: ' + ' '.join(f'{x:3.0f}' for x in c))
```

Checked this way, DQN's greedy policy sits mostly at a return of about 50 to 250 for the first 30,000 steps, with an occasional early check at 500, and then reaches 500 on most seeds between 35,000 and 45,000 steps. A good check is not final: some seeds later fall back by hundreds of points, as one seed of the printout does, and about half of the twenty did. Without a target network the greedy policy never lasts more than about 10 steps at any check, so training longer does not rescue it. Although DQN trains on each stored transition many times, it needs more environment steps to balance the pole for the full episode than PPO with four epochs per batch needed in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo).

A greedy return says how good the policy is, not whether the network knows how good it is. Hasselt et al. (2016) test a value estimate against the discounted return that the greedy policy actually earns, which is the quantity the estimate claims to predict. `audit` computes three numbers for a trained network: the greedy return over 100 episodes, the greedy policy's discounted return over 20 episodes (`d2l.evaluate` with `gamma`), and the estimate $\max_a Q_w(s_0, a)$. Episodes start close to the centered state, so the discounted return measures the value of $s_0$. Under the 500-step limit even a perfect policy earns only $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$, slightly less than the ceiling of the continuing task.

<a id="dqn-the-ablation-4" name="dqn-the-ablation-4"></a>

```python
def audit(qnet, seed, copies=1):
    """Greedy return over 100 episodes, its discounted return over 20, and
    the network's own estimate max_a Q(s0, a) of the latter."""
    env = make_env(copies)
    env.reset(seed=100 + seed)
    score = d2l.evaluate(env, greedy(qnet), 100)
    env.reset(seed=100 + seed)
    disc = d2l.evaluate(env, greedy(qnet), 20, gamma=gamma)
    return score, disc, q_values(qnet, np.zeros(4, np.float32)).max()

audits = {arm: [audit(qnets[arm][seed], seed) for seed in range(num_seeds)]
          for arm in arms}
for arm in arms:
    for seed, (score, disc, v0) in enumerate(audits[arm]):
        print(f'{arm:>17}, seed {seed}: return {score:3.0f}, discounted '
              f'{disc:5.1f}, max_a Q(s0) {v0:8.3g}')
```

Where the greedy policy balances the pole, the estimate sits within about eight points of the discounted return that the policy earns, usually below it, because the values are still climbing at the end of the budget: the plot of the start-state value above has not leveled off. Where the greedy policy fails, which happened on about two seeds in five, the estimate is above what the policy earns, by more than 20 points on about half of such runs. With two actions, these failing runs are the only sign of the network promising more than its policy delivers, too few and too mixed with other errors to measure the effect. A cleaner test needs a maximum over more actions.

### Overestimation <a id="overestimation" name="overestimation"></a>

#### The Maximization Bias in Numbers <a id="subsec_dqn-max-bias" name="subsec_dqn-max-bias"></a>

The target [Eq. 15.4.1](#eq_dqn_target) maximizes estimated action values. For noisy estimates, $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$, with strict inequality when the noise can change which action is largest. [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) demonstrated this bias in a table, and [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) showed that the hard maximum is the $\beta\to0$ limit of the soft backup with a uniform reference. With function approximation, the bias at one state feeds into the targets of the states that lead to it (Thrun & Schwartz, 1993).

The following simulation gives four actions the same true value of zero and adds independent unit noise to each estimate. The single estimator selects and evaluates an action with the same noisy values. The double estimator selects with one set of noisy values and evaluates with an independent second set (vanHasselt, 2010):

<a id="dqn-the-max-bias-measured" name="dqn-the-max-bias-measured"></a>

```python
rng = np.random.default_rng(0)
est = rng.standard_normal((100_000, 4))     # four values, all truly zero
second = rng.standard_normal((100_000, 4))  # an independent second estimate
sel = est.argmax(1)
print(f'single estimator, E[max of the estimates]: {est.max(1).mean():.3f}')
print(f'select with one, evaluate with the other: '
      f'{second[np.arange(100_000), sel].mean():+.3f}')
```

The maximum of four unit-noise estimates has an upward bias of about one unit. With independent estimates for selection and evaluation, the evaluator's noise has mean zero whichever action was selected, and the measured bias is near zero. [Figure: A maximum over noisy estimates is biased upward](#fig_rl_max_bias) shows that the single estimator's bias grows with the number of actions, while the independent double estimator stays at zero. A language model choosing its next token among $10^5$ actions would face a far larger bias from a maximum over noisy estimates, one of several reasons why language-model post-training uses policy gradients rather than a Q-network. A fixed dataset makes the bias worse still, because no new interaction corrects an overrated action ([Section 15.7](#sec_offline)).

![A maximum over noisy estimates is biased upward. Left: the distribution of the largest of four independent estimates of the same true value of zero, against the distribution of a single estimate; the maximum carries a measured bias of $1.03$. Right: the bias of the single estimator grows with the number of actions, while the bias of the independent double estimator, one set of estimates selecting the action and an independent set scoring it, is indistinguishable from zero throughout.](img/mdl-rl-max-bias.svg)

<a id="fig_rl_max_bias" name="fig_rl_max_bias"></a>

#### Double DQN <a id="subsec_dqn-double-dqn" name="subsec_dqn-double-dqn"></a>

The double estimator needs two value estimates, and DQN already has two networks. Double DQN (Hasselt et al., 2016) selects the action with the online network and evaluates it with the target network:

$$y = r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big)\ Q_{w^-}\big(s',\ \underset{a'}{\mathrm{argmax}}\ Q_w(s', a')\big).$$

<p align="right">(15.4.2)</p>

<a id="eq_double_dqn" name="eq_double_dqn"></a>

An action that the online network overrates by chance is then scored by a different network. The change needs no new network, only one more forward pass of the online network on $s'$. The two networks are not independent, since the copy is the online network of at most 125 gradient steps earlier, so Double DQN removes only part of the bias. If the evaluating estimate is correlated with the selecting one with coefficient $\rho$, the bias that remains is $\rho$ times that of the single estimator (exercise [Maximization bias in closed form](#ex_dqn-max-bias-closed-form)). The change to `q_step` is three lines:

<a id="dqn-double-dqn-in-three-lines-1" name="dqn-double-dqn-in-three-lines-1"></a>

```python
def q_step_double(qnet, target, opt, batch):
    """q_step with selection split from evaluation, eq_double_dqn."""
    sel = q_values(qnet, batch.next_obs).argmax(-1)
    fit_q(qnet, opt, batch, batch.td_target(
        lambda s: q_values(target, s)[np.arange(len(s)), sel], gamma))
```

#### Duplicated Actions <a id="duplicated-actions" name="duplicated-actions"></a>

CartPole gives the maximum little to choose from. The bias of the larger of two independent unit-noise estimates is $1/\sqrt{\pi} \approx 0.56$, about half the four-action value, and the two-action estimates of the ablation are pulled the other way by the lag of the synchronizations. To see the bias on a trained network without changing the task, we offer each of CartPole's actions nine times. `make_env(copies=9)` exposes 18 actions, the size of the full Atari action set, and action $a$ pushes the cart the way action $a \bmod 2$ does; `make_qnet(seed, copies=9)` has 18 outputs. The duplicates change neither the optimal values nor the ceiling of 100. The 18 outputs are nine noisy estimates of each of two values, and the maximum in the target picks the luckiest of nine, the right panel of [Figure: A maximum over noisy estimates is biased upward](#fig_rl_max_bias) on a real network. The next cell trains DQN and Double DQN with 18 actions, and Double DQN with two, and audits every trained network; DQN with two actions is the arm of the ablation:

<a id="dqn-double-dqn-in-three-lines-2" name="dqn-double-dqn-in-three-lines-2"></a>

```python
arms2 = {'Double DQN, 2 actions': (q_step_double, 1),   # (update, copies)
         'DQN, 18 actions': (q_step, 9),
         'Double DQN, 18 actions': (q_step_double, 9)}
names = ('DQN, 2 actions', *arms2)
qnets[names[0]], runs[names[0]] = qnets['DQN'], runs['DQN']
audits[names[0]] = audits['DQN']
for name, (step, copies) in arms2.items():
    qnets[name] = [make_qnet(seed, copies) for seed in range(num_seeds)]
    runs[name] = [list(train_dqn(seed, qnets[name][seed], step=step,
                                 copies=copies)) for seed in range(num_seeds)]
    audits[name] = [audit(qnets[name][seed], seed, copies)
                    for seed in range(num_seeds)]
```

For each arm we print, per seed, the greedy return, the greedy policy's discounted return and the start-state estimate:

<a id="dqn-double-dqn-in-three-lines-3" name="dqn-double-dqn-in-three-lines-3"></a>

```python
print(f'{"per seed:":>22} {"greedy return":>17}   {"discounted":>17}'
      f'   {"max_a Q(s0)":>17}')
for name in names:
    res = np.array(audits[name]).T
    print(f'{name:>22} ' + '   '.join(' '.join(f'{x:5.1f}' for x in row)
                                     for row in res))
```

The start-state estimates of the 18-action pair, against the ceiling, over training:

<a id="dqn-duplicated-actions-1" name="dqn-duplicated-actions-1"></a>

```python
d2l.plot_curves({name: d2l.on_grid(runs[name], grid, 2) for name in names[2:]},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='value estimate at the start state',
                reference=ceiling)
```

With each action offered nine times, DQN's start-state estimate ends above the ceiling on every seed, typically 10 to 30 points above it. Where its greedy policy balances the pole and earns about 99, the estimate exceeds that return by about as much. No value the task allows lies above the ceiling, so the overestimation is certain without any further evaluation. In the plot, DQN's estimate crosses the ceiling before 40,000 steps and keeps rising, while Double DQN's stays near or below it. Double DQN's estimate ends 10 to 25 points lower on almost every seed, near the ceiling, although a seed whose policy fails can still overshoot. A few of the twenty 18-action DQN runs are still climbing at 50,000 steps, the bias feeding back through the bootstrap. With two actions the two targets agree within a few points, and at this budget neither arm's greedy return differs beyond the variation across seeds. On CartPole the double estimator makes the values more accurate without changing how well the greedy policy balances the pole.

We can now train a value network on transitions from any policy, replayed many times, with a frozen copy that keeps the targets still and a second estimate that keeps the maximum from inflating them. Both repairs assume that the maximum over actions can be computed: CartPole's two pushes and Atari's 18 joystick actions form a list. The torque of a motor is a number in an interval, and an argmax over it is an optimization problem of its own at every step. The next section keeps replay and the frozen copy, and replaces the maximum by a second network trained to propose the best action, which completes the off-policy column of [Figure: The methods of this chapter and of Chapter 15, arranged by what they…](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#fig_rl_roadmap).

### Summary <a id="summary-4" name="summary-4"></a>

A network in place of the Q-table combines function approximation, bootstrapping and off-policy data, and Baird's seven states show that this combination can diverge even when the true values are representable and no sampling noise is present. DQN keeps all three ingredients and repairs two couplings: a replay buffer breaks the correlation of consecutive transitions and reuses each of them many times, and a frozen target network holds the regression targets still between synchronizations. On CartPole, removing the frozen copy sends the start-state value past $10^8$; with it, the value climbs one synchronization at a time toward the ceiling of 100, and the greedy policy balances the pole for the full 500 steps on most seeds after 35,000 to 45,000 environment steps. The maximum in the target biases the values upward, more so the more actions it chooses among, and with each action offered nine times DQN's estimate ends above the ceiling on every seed. Double DQN selects the action with the online network and evaluates it with the frozen copy, which removes most of that bias at the cost of one extra forward pass.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_dqn-baird-on-policy" name="ex_dqn-baird-on-policy"></a>[code] **Baird under on-policy weighting.** The computation of Baird's
   counterexample in [The Deadly Triad and Baird's Counterexample](#subsec_dqn-deadly-triad) weights the seven
   states equally through `.mean(0)`. In matrix form, one sweep is
   $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ with $\alpha = 0.01$ and

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   where $D$ is the diagonal matrix of the state weights and $P$ is the
   transition matrix of the evaluated policy, every row of which puts all
   probability on state 7.
    1. Compute the eigenvalues of $A$ for $D = I/7$. Compare $1 + \alpha\lambda$,
       for the eigenvalue $\lambda$ with the largest real part, with the
       per-sweep growth factor of the sup norm of $\mathbf{w}$ late in a run
       of $20{,}000$ sweeps.
    1. The evaluated policy moves to state 7 and stays there, so its
       visitation distribution puts all weight on state 7. Rerun the
       iteration with this weighting. To which weights and which state values
       does it converge, and how do these values compare with the true
       values?
    1. Mix the two weightings, $\mathbf{d} = (1 - p)\\,\mathbf{1}/7 + p\\,\mathbf{e}_7$,
       and find by bisection the smallest $p$ for which no eigenvalue of $A$
       has a positive real part, for $\gamma \in \\{0.9, 0.95, 0.99\\}$.
       How does the amount of off-policy weight that the iteration tolerates depend on the
       discount?

1. <a id="ex_dqn-terminated-not-done" name="ex_dqn-terminated-not-done"></a>**Terminated, not done.** `train_dqn` stores `float(terminated)`, so a
   transition into CartPole's 500-step time limit still bootstraps. Consider
   an implementation that stores `float(terminated or truncated)` instead.
    1. Which stored transitions does the change affect while the greedy
       policy still fails within a few hundred steps, and which once every
       episode reaches the limit?
    1. The observation contains no clock, so the network cannot tell a state
       at step 499 from a similar balanced state at step 50. Model its
       estimate on balanced states by a single number $q$, the value of a
       one-state task that pays reward 1 at every step and is cut off after
       $H$ steps. With the faulty mask, $H - 1$ of the $H$ transitions of an
       episode have the target $1 + \gamma q$ and the last one has the
       target $1$. Show that the fixed point of the averaged update is
       $q = H / \big(H - \gamma (H - 1)\big)$, and evaluate it at $H = 500$
       and $\gamma = 0.99$. The start-state value plot of
       [The Target-Network Ablation](#subsec_dqn-ablation) marks $1/(1 - \gamma)$ as the ceiling.
       Compare $q$ with the value of the start state of a 500-step episode
       when the remaining time is known, $(1 - \gamma^{H})/(1 - \gamma)$.
       Which of the two is the ceiling of the faulty implementation for a
       network without a clock? What would a final estimate of $94$
       indicate?

1. <a id="ex_dqn-max-bias-closed-form" name="ex_dqn-max-bias-closed-form"></a>[code] **Maximization bias in closed form.** Let the estimates
   $X_1, \ldots, X_m$ of $m$ actions with the same true value $0$ be jointly
   normal with variance $\sigma^2$ each.
    1. For $m = 2$ and independent estimates, show that
       $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$, using
       $\max(x, y) = (x + y)/2 + |x - y|/2$.
    1. The outputs of one network share its hidden layers, so their errors
       are correlated. For $m = 2$ and correlation $c$ between $X_1$ and
       $X_2$, show that the bias becomes $\sigma \sqrt{(1 - c)/\pi}$.
    1. In Double DQN, the target network evaluates the action that the online
       network selects, and the errors of the two networks are correlated.
       Model the evaluating estimate of action $a$ as
       $Y_a = \rho X_a + \sqrt{1 - \rho^2}\\, Z_a$, where $Z_1, \ldots, Z_m$
       have mean zero and variance $\sigma^2$ each and are independent of
       $X_1, \ldots, X_m$, so that $Y_a$ has variance $\sigma^2$ and
       correlation $\rho$ with $X_a$. Show that the bias of
       $Y_{\mathrm{argmax}_a X_a}$ is $\rho\\, \mathbb{E}[\max_a X_a]$.
    1. Check parts (a) and (c) by modifying the simulation of
       [The Maximization Bias in Numbers](#subsec_dqn-max-bias): use two actions, and draw the second
       estimate as `rho * est + np.sqrt(1 - rho**2) * noise` with fresh
       standard normal `noise`, for $\rho \in \\{0, 0.5, 0.9\\}$.

1. <a id="ex_dqn-shrink-buffer" name="ex_dqn-shrink-buffer"></a>[code] **Replay reuse and buffer capacity.** ● Once the buffer holds
   `warmup` transitions, `train_dqn` takes one gradient step on
   `batch_size` $= 128$ uniformly sampled transitions every `train_freq`
   $= 2$ environment steps. With the default capacity, no transition is
   evicted.
    1. Show that a transition stored at step $t_0 \geq 1000$ is sampled about
       $64 \ln(50{,}000/t_0)$ times in expectation over the run, and evaluate
       this for $t_0 \in \\{1000, 25{,}000, 49{,}000\\}$. Data from which phase
       of training dominate the updates?
    1. With a capacity of 500 transitions, how often is a transition sampled
       in expectation while it stays in the full buffer? Compare this with
       part (a).
    1. Set `buffer_size` to $500$ and to $5000$, and lower `warmup` to 500
       for the smaller capacity, because `train_dqn` waits until the buffer
       holds `warmup` transitions. Train one seed for each capacity and
       compare the return curve and the start-state value trace with the
       default run. At which stage of training does the damage appear?
    1. A small buffer both correlates the transitions of a minibatch and
       discards old states. To separate the two effects, keep the default
       capacity and change `ReplayBuffer.sample` to return `batch_size`
       consecutive transitions from a uniformly drawn start index. Compare
       this run with the run at capacity 500. Which of the two effects
       accounts for the damage of part (c)?

1. <a id="ex_dqn-sync-period" name="ex_dqn-sync-period"></a>[code] **The sync period.** ● `train_dqn` copies the online weights into
   the target network every `sync_every` $= 250$ environment steps, which is
   every 125 gradient steps.
    1. [The Target-Network Ablation](#subsec_dqn-ablation) bounds every value after $n$
       synchronizations by $(1 - \gamma^n)/(1 - \gamma)$. Evaluate this bound
       at the end of the budget for `sync_every`
       $\in \\{10, 50, 250, 1000, 5000\\}$, counting the synchronizations that
       follow the first gradient step.
    1. Rerun the DQN arm with these five values, two seeds each, and record
       the greedy evaluation after the budget and the start-state value
       trace. Which end of the sweep behaves like the run without a target
       network? At which end does the bound of part (a) limit what the run
       can reach?
    1. The bound assumes that every value starts at zero and that the online
       network fits its targets exactly between synchronizations. With
       `sync_every` $= 250$, record $\max_a Q_w(s_0, a)$ just before each of
       the first 40 synchronizations of one seed and plot it against the
       bound. Where does the run first cross the bound, and which of the two
       assumptions does the crossing violate?

1. <a id="ex_dqn-nstep-replay" name="ex_dqn-nstep-replay"></a>**n-step targets from replay.** ● Several successors of DQN replace the
   one-step target [Eq. 15.4.1](#eq_dqn_target) by an $n$-step target, the
   $n$-step return of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) with a maximum at its end,

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   written here for an episode that continues past step $t + n$.
    1. `ReplayBuffer.sample` returns isolated transitions. What must the
       buffer store, and how must `sample` choose its indices, so that
       $y^{(n)}_t$ can be formed?
    1. Write $y^{(n)}_t$ for an episode that terminates at step $t + j$ with
       $j \lt  n$. How does it change when the episode is truncated at step
       $t + j$ instead?
    1. The actions $a_{t+1}, \ldots, a_{t+n-1}$ were chosen by the
       $\epsilon$-greedy behavior policy of an older network. For $n = 2$ and
       $Q_{w^-} = Q^\ast$, write $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ and show that it
       equals the one-step target of $Q^\ast$ only if $a_{t+1}$ is greedy for
       $Q^\ast$ with probability one. Which policy's value does the $n$-step
       target estimate?
    1. The $n$-step returns of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) did not raise the
       question of part (c). Why not?

1. <a id="ex_dqn-baird-target-network" name="ex_dqn-baird-target-network"></a>[code] **Baird with a target network.** ●● DQN computes its bootstrap
   from a frozen copy of the weights. In the computation of Baird's
   counterexample in [The Deadly Triad and Baird's Counterexample](#subsec_dqn-deadly-triad), compute `delta` from
   a copy `w_target` as `gamma * (Phi @ w_target)[6] - Phi @ w`, and set
   `w_target = w.copy()` every $k$ sweeps.
    1. Run $100{,}000$ sweeps for $k \in \\{1, 10, 30, 100, 300, 1000\\}$ and
       plot both the sup norm of $\mathbf{w}$ and the largest value error
       $\max_i |(\Phi \mathbf{w})_i|$. For which $k$ does the iteration
       converge, and how does its speed depend on $k$? Why does the sup norm
       of $\mathbf{w}$ not approach zero where the values do?
    1. Show that the seven rows of `Phi` are linearly independent, so that
       every vector of target values is represented exactly by some
       $\mathbf{w}$. Deduce that if the regression between two
       synchronizations were solved exactly, each synchronization would map
       the values $\mathbf{v}$ to $\gamma P \mathbf{v}$ under every positive
       state weighting. Use this to explain both ends of part (a).
    1. In the counterexample of Tsitsiklis and Van Roy, two nonterminal
       states have values $w$ and $2w$ for one weight $w$, and every reward is
       zero. The first state moves to the second, and the second stays where
       it is with probability $1 - \xi$ and terminates otherwise. Weight both
       states equally. Show that exact least-squares regression to the targets
       of a frozen weight $w_k$ gives
       $w_{k+1} = \gamma (6 - 4\xi)\\, w_k / 5$, and that the semi-gradient
       iteration without a target network diverges under the same condition
       on $\gamma$ and $\xi$.
    1. Both examples contain all three ingredients of the triad. Which
       property of the function class separates the example that a target
       network repairs from the one that it cannot repair?

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Example 11.1.*

1. <a id="ex_dqn-layernorm" name="ex_dqn-layernorm"></a>[extended] **LayerNorm instead of a target network.** ●●
   Gallici et al. (2025) prove that a sufficiently wide
   Q-network with LayerNorm, trained with an $\ell_2$ penalty on its
   final-layer weights, satisfies a stability condition for
   temporal-difference learning without a target network, even on off-policy
   data. In their experiments, LayerNorm alone sufficed in every environment
   except Baird's counterexample.
    1. Insert a LayerNorm after each hidden linear layer of `make_qnet`,
       before the ReLU, and rerun the arm without a target network on three
       seeds. Compare the start-state value traces and the greedy evaluations
       with both arms of [The Target-Network Ablation](#subsec_dqn-ablation).
    1. Add the same layers to the DQN arm, which keeps its target network.
       What does LayerNorm change there?
    1. If a seed of part (a) still diverges, add an $\ell_2$ penalty on the
       weights of the last linear layer and find the smallest coefficient
       that prevents divergence. What does a large coefficient do to the
       learned values?
    1. The theorem concerns sufficiently wide networks and a regularized
       update. Which of its assumptions does your experiment satisfy? Which
       outcomes of parts (a) to (c) would contradict the paper's claim, and
       which would only fall outside its scope?

[Discussions](https://d2l.discourse.group/t/36804)

## Soft Actor-Critic <a id="sec_sac" name="sec_sac"></a>

At the end of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) a policy network learned to swing a pendulum up and balance it, but only after a few hundred thousand environment steps. Each batch of 1,600 steps drove one update and was then thrown away. A simulator makes such steps cheap. A robot arm does not: every step takes real time, wears the hardware and risks breaking something. This section asks how an agent can learn the same controller from a few thousand steps.

Two ideas we have already met carry most of the gain. Replay, the buffer of past transitions that [Section 15.4](#sec_dqn) trained from, lets every transition drive many updates instead of one, provided a critic can learn from actions that an older policy chose. The pathwise gradient of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) then moves the actor by differentiating that critic through the action itself. DDPG (Lillicrap et al., 2016) combined the two with a deterministic actor and proved brittle, because an actor that climbs its critic also climbs the critic's errors. TD3 (Fujimoto et al., 2018) traced much of this to the maximization bias of [The Maximization Bias in Numbers](#subsec_dqn-max-bias) and trained two critics, trusting the lower one. Soft Actor-Critic (SAC) (Haarnoja et al., 2018; Haarnoja et al., 2018) keeps both repairs and adds a third idea, the entropy reward of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized). The policy is paid for staying random, so an actor trained against its own critic keeps exploring instead of collapsing onto whichever action the critic currently prefers.

In one sentence, SAC adds the policy's entropy to the reward, learns the resulting value off-policy from replayed transitions, and moves the actor by differentiating the critic through its own sampled action. Two details need care. A torque confined to $[-2, 2]$ needs a bounded policy with a correct density, because the gradient now flows through the action. And the weight on entropy must suit the scale of the reward, so SAC learns it instead of fixing it. We derive the evaluation and improvement steps of the entropy-regularized objective, build and check the bounded policy, assemble the update, and then measure how many steps the pendulum needs and how far the critic's predictions can be trusted.

<a id="sac-soft-actor-critic-1" name="sac-soft-actor-critic-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sac-soft-actor-critic-3" name="sac-soft-actor-critic-3"></a>

```python
import copy
import gymnasium as gym
```

<a id="sac-soft-actor-critic-4" name="sac-soft-actor-critic-4"></a>

```python
torch.set_num_threads(1)
```

The running example is Pendulum from [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl). A pendulum hangs from a motorized pivot. The agent observes $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$, with $\vartheta$ the angle from upright, and applies a torque $u \in [-2, 2]$. Each step costs $\vartheta^2 + 0.1\\,\dot\vartheta^2 + 0.001\\,u^2$, so a pendulum hanging still at the bottom, $\vartheta = \pi$, costs $\pi^2 \approx 9.9$ per step, more than in any other resting position. An episode lasts 200 steps. Uniformly random torques return about $-1{,}200$, and a controller that swings up and balances returns about $-200$ or better. Every run below takes at most 20,000 environment steps, and every configuration is trained with three seeds; $c = 2$ is the action scale. Ranges of steps and statements about how often something happens across runs were checked over twenty runs per configuration.

<a id="sac-soft-actor-critic-2" name="sac-soft-actor-critic-2"></a>

```python
num_env_steps, num_seeds, c = 20_000, 3, 2.0
```

### The Maximum-Entropy Objective <a id="the-maximum-entropy-objective" name="the-maximum-entropy-objective"></a>

#### Entropy as Reward <a id="entropy-as-reward" name="entropy-as-reward"></a>

[Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) kept a policy near a fixed reference policy $\pi_{\textrm{ref}}$ by subtracting $\beta\\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ from the expected reward, where $\beta \gt  0$ weighs divergence against reward. When the reference is uniform over $|\mathcal{A}|$ actions, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$, with $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ the entropy of the policy. The penalty is then an entropy bonus plus a constant that no policy can change. The same holds for Pendulum's interval of torques: the uniform density on $[-2, 2]$ has entropy $\log 4 \approx 1.39$ nats, the largest of any density on that interval, and $\log 4$ takes the place of $\log|\mathcal{A}|$. SAC applies the bonus at every step:

$$
J(\pi) = \mathbb{E}_{\pi}\Big[ \sum_t \gamma^t \big( r_t + \beta\\, H(\pi(\cdot \mid s_t)) \big) \Big].
$$

<p align="right">(15.5.1)</p>

<a id="eq_maxent_objective" name="eq_maxent_objective"></a>

The agent collects $\beta$ units of reward for every nat of entropy at every state it visits, so the *temperature* $\beta$ has units of reward per nat. We keep the letter $\beta$ of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized). The SAC papers write $\alpha$, which in this book is the step size of temporal-difference learning.

Unlike the optional entropy bonus in the actor loss of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo), this term is part of the objective. It changes the optimum, and the best policy stays random wherever several actions are nearly as good. For continuous actions $H$ is a differential entropy, the integral of $-\pi \log \pi$ over a density, and it is negative for a density concentrated on an interval shorter than one. Maximum-entropy reinforcement learning is older than deep learning (Ziebart et al., 2008); SAC is its off-policy actor-critic.

Like the other methods of this chapter, SAC alternates two kinds of steps, as generalized policy iteration does ([Figure: Generalized policy iteration](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#fig_rl_gpi)): evaluation moves the value estimates toward those of the current policy, and improvement moves the policy toward the actions those estimates favor. The entropy changes both steps. A state with two actions shows how before any network appears.

#### Two Actions by Hand <a id="two-actions-by-hand" name="two-actions-by-hand"></a>

Take one state with two actions whose values are $Q = (1, 0)$, and let $\beta = 0.5$. [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) showed that the KL-regularized optimum multiplies the reference by $e^{Q/\beta}$ and renormalizes, and that its value is $\beta \log Z$. With a uniform reference,

$$
\begin{aligned}
\pi^\star(a) &= \frac{e^{Q(a)/\beta}}{Z}, \qquad Z = \sum_a e^{Q(a)/\beta}, \\
\max_\pi \big(\mathbb{E}_\pi[Q] + \beta H(\pi)\big) &= \beta \log Z.
\end{aligned}
$$

Here $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$. Its entropy is $0.37$ nats and $\mathbb{E}_{\pi^\star}[Q] = 0.88$, so the soft value is $0.88 + 0.5 \cdot 0.37 = 1.06$, which equals $0.5 \log(e^2 + 1)$. The soft value exceeds the hard maximum $1$: the tilted policy gives up $0.12$ of expected value and gains $0.18$ in entropy bonus. A second fact matters for what follows. The bracket $Q(a) - \beta \log \pi^\star(a)$ takes the same value for both actions, $1 + 0.5 \cdot 0.13$ and $0 + 0.5 \cdot 2.13$, both $1.06$. At the optimum, one sampled action gives the soft value without error. The following cell compares $\pi^\star$ with the uniform policy and with a nearly greedy one:

<a id="sac-soft-evaluation-one-new-term-in-the-target" name="sac-soft-evaluation-one-new-term-in-the-target"></a>

```python
Q, beta = np.array([1.0, 0.0]), 0.5
pi_star = np.exp(Q / beta) / np.exp(Q / beta).sum()   # the tilted optimum
for name, pi in (('tilted', pi_star), ('uniform', np.array([0.5, 0.5])),
                 ('nearly greedy', np.array([0.99, 0.01]))):
    bracket = Q - beta * np.log(pi)        # one sampled action's soft value
    print(f'{name:>13}: pi = {pi.round(2)}, E[Q] + beta H = '
          f'{pi @ bracket:.3f}, bracket = {bracket.round(2)}')
print(f'beta log Z = {beta * np.log(np.exp(Q / beta).sum()):.3f}')
```

The tilted policy attains $\beta \log Z = 1.063$, and both other policies fall short of it, the nearly greedy one at $1.018$ and the uniform one at $0.847$. Under them the bracket differs between the two actions, by one unit for the uniform policy, so a single sampled action gives a noisy estimate of their soft value. Only at the optimum is the estimate exact.

#### Soft Policy Evaluation <a id="subsec_sac-soft-evaluation" name="subsec_sac-soft-evaluation"></a>

The soft value of a state counts the entropy collected there along with the future reward, $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$, where $Q^\pi(s, a)$ includes the entropy bonuses of all later states but not that of $s$ itself. The critic of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) regressed onto the one-step target $r + \gamma V(s')$, cut to $r$ at a terminal state. SAC's critic learns $Q$, so it needs the value of the next state in terms of $Q$, and it gets it from the identity above with one sampled action. Let $Q_{w^-}$ be a slowly changing copy of the critic $Q_w$, the target network of [Section 15.4](#sec_dqn), which keeps the regression target from moving with every update. The target is

$$
\begin{aligned}
y &= r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( Q_{w^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big), \\
\tilde{a}' &\sim \pi_\theta(\cdot \mid s').
\end{aligned}
$$

<p align="right">(15.5.2)</p>

<a id="eq_sac_target" name="eq_sac_target"></a>

The one new term, $-\beta \log \pi_\theta(\tilde{a}' \mid s')$, is the entropy bonus at $s'$, estimated through the action just drawn. The transition $(s, a, r, s')$ comes from the replay buffer, but $\tilde{a}'$ is drawn fresh from the current policy, because $V^\pi$ is an expectation under the policy being evaluated. The buffer supplies what happened; the policy supplies what it would do next.

A single draw estimates the soft value of the current policy, so this step is soft policy evaluation. It is not the log-sum-exp backup of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), which computes the value of the tilted optimum. The two agree only when the current policy is that optimum, where the bracket is the same for every action, as in the two-action case. Soft evaluation is ordinary policy evaluation for a reward augmented by the entropy bonus, so the argument of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) applies: each application of the evaluation operator shrinks the largest error by the factor $\gamma$, and repeated application converges to $Q^\pi$. The argument needs bounded augmented rewards, so the entropies must be bounded as well as the rewards. That holds for finitely many actions, and for continuous policies whose density stays bounded, which we assume.

#### Soft Policy Improvement <a id="subsec_sac-soft-improvement" name="subsec_sac-soft-improvement"></a>

The improvement step also comes from [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), which showed that the regularized objective of any policy falls short of the optimum's value by a KL divergence:

$$
\mathbb{E}_{\pi}[r] - \beta\\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) = \beta \log Z - \beta\\, D_{\textrm{KL}}(\pi \Vert \pi^\star),
$$

<p align="right">(15.5.3)</p>

<a id="eq_sac_kl_identity" name="eq_sac_kl_identity"></a>

where $\pi^\star \propto \pi_{\textrm{ref}}\\, e^{r/\beta}$ is the tilted optimum. With $r$ replaced by $Q(s, \cdot)$ and a uniform reference, maximizing $\mathbb{E}_\pi[Q] + \beta H(\pi)$ at a state is the same as minimizing $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$, since the two differ by $\beta \log Z$, which does not depend on $\pi$. A network policy usually cannot represent the tilted distribution, so SAC moves it toward the member of its family closest in this divergence, the *reverse-KL projection*. In this direction the divergence penalizes any mass the policy puts where $e^{Q/\beta}$ is small, so when the tilted distribution has two separated peaks a Gaussian settles on one of them instead of spreading over both ([The Direction of the Divergence](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction)). Writing the action as a differentiable function of noise gives the actor loss

$$
\begin{aligned}
L_{\pi}(\theta) &= \mathbb{E}_{s \sim \mathcal{D},\\, z}\Big[ \beta \log \pi_\theta\big(\tilde{a}_\theta(s, z) \mid s\big) - Q_{w}\big(s, \tilde{a}_\theta(s, z)\big) \Big], \\
\tilde{a}_\theta(s, z) &= c \tanh\big(\mu_\theta(s) + \sigma_\theta(s)\\, z\big),
\end{aligned}
$$

<p align="right">(15.5.4)</p>

<a id="eq_sac_actor" name="eq_sac_actor"></a>

with $z \sim \mathcal{N}(0, I)$ and states drawn from the replay buffer $\mathcal{D}$. The loss is the negative soft value of a fresh action, so lowering it raises the critic's value and the entropy together; the squash $c \tanh$, which keeps the action in range, is the subject of the next part. Its gradient is the pathwise gradient of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl). For a Gaussian action $a = \mu + \sigma z$, that gradient is $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$: it differentiates through the action instead of weighting a score, and on that section's example its single-sample variance was $1.0$, against $21.75$ for the score function. It needs a critic that is differentiable in the action. With discrete actions one sums the expectation over the actions instead.

If each state's maximization were exact, the improvement step would raise the soft value everywhere.

**Proposition.** Let rewards and entropies be bounded, and let the family $\Pi$ contain $\pi_{\textrm{old}}$ and allow the policy at each state to be chosen independently, as a table does. If $\pi_{\textrm{new}}(\cdot \mid s)$ maximizes $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ over $\Pi$ at every $s$, then $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ everywhere.

**Proof.** Write $H_t$ for the entropy of $\pi_{\textrm{new}}$ at $s_t$. Because $\pi_{\textrm{old}} \in \Pi$, optimality at $s_0 = s$, followed by $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$, gives

$$
\begin{aligned}
V^{\pi_{\textrm{old}}}(s) &\leq \mathbb{E}_{a \sim \pi_{\textrm{new}}}\big[ Q^{\pi_{\textrm{old}}}(s, a) - \beta \log \pi_{\textrm{new}}(a \mid s) \big] \\
&= \mathbb{E}_{\pi_{\textrm{new}}}\big[ r_0 + \beta H_0 + \gamma\\, V^{\pi_{\textrm{old}}}(s_1) \big].
\end{aligned}
$$

Applying the same inequality to $V^{\pi_{\textrm{old}}}(s_1)$, then to $V^{\pi_{\textrm{old}}}(s_2)$, and so on $n$ times, gives $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t \lt  n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$. Values are bounded, so the last term vanishes as $n \to \infty$, and the sum tends to $V^{\pi_{\textrm{new}}}(s)$. $\blacksquare$

SAC takes one gradient step on each loss while the critic is still learning, so the proposition describes the exact algorithm, not the loop we run; Haarnoja et al. (2018) give the full argument in their Appendix B.

### The Squashed Gaussian Policy <a id="the-squashed-gaussian-policy" name="the-squashed-gaussian-policy"></a>

#### Clipping and the Pathwise Gradient <a id="clipping-and-the-pathwise-gradient" name="clipping-and-the-pathwise-gradient"></a>

The Gaussian policy of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) drew an unbounded torque and let the environment clip it to $[-2, 2]$. That did no harm to the score-function estimator, which never differentiates through the action. SAC's pathwise estimator does, and clipping causes two problems. Outside the interval the clip's derivative is zero, so a sample beyond a boundary gives the actor no gradient, even at states where the boundary torque is the best action. And clipping moves all the probability beyond each boundary onto the boundary itself, so the clipped distribution has no density there and $\log \pi$ in [Eq. 15.5.2](#eq_sac_target) and [Eq. 15.5.4](#eq_sac_actor) is undefined. A bounded distribution with a smooth, invertible map from a Gaussian removes both problems. [Figure: Clipping and squashing a Gaussian sample $u$ to $\[-2, 2\]$](#fig_rl_clip_vs_tanh) sets the clip beside the map we will use, $2 \tanh u$.

![Clipping and squashing a Gaussian sample $u$ to $[-2, 2]$. (a) The clip has slope zero beyond the bounds, so a sample there gives the actor no gradient; $2 \tanh u$ has positive slope everywhere. (b) For $u \sim \mathcal{N}(0.7, 0.8^2)$, clipping moves the probability beyond the upper bound, about $0.05$, onto the single action $a = 2$, where the clipped distribution has no density; squashing gives a density on the whole interval.](img/mdl-rl-clip-vs-tanh.svg)

<a id="fig_rl_clip_vs_tanh" name="fig_rl_clip_vs_tanh"></a>

#### The Tanh Change of Variables <a id="the-tanh-change-of-variables" name="the-tanh-change-of-variables"></a>

Draw $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ and squash it, $a = c \tanh u$. The map is smooth and increasing, so a short interval around $u$ and its image around $a$ have the same probability, and the image is shorter by the factor $da/du = c\\,(1 - \tanh^2 u)$. The density of $a$ is therefore the Gaussian density divided by this factor, coordinate by coordinate:

$$
\log \pi(a \mid s) = \sum_i \Big[ \log \mathcal{N}\big(u_i;\\, \mu_i, \sigma_i\big) - \log\big(1 - \tanh^2 u_i\big) - \log c \Big].
$$

<p align="right">(15.5.5)</p>

<a id="eq_tanh_logdet" name="eq_tanh_logdet"></a>

Each term of the sum corrects the Gaussian log-density for the compression of one coordinate. [Figure: The squashed Gaussian](#fig_rl_squashed_density) shows the effect for one mean and spread. Near $a = 2$ the squash packs the whole upper tail of $u$ into a short interval of actions, so the density rises there. Without the correction the expression misses this compression and integrates to $1.13$ instead of $1$.

![The squashed Gaussian. (a) The density of $u \sim \mathcal{N}(0.7, 0.8^2)$. (b) The density of the action $a = 2\tanh u$. With the Jacobian term of Eq. 15.5.5 the density integrates to 1 and rises near $a = 2$, where the squash compresses the upper tail of $u$ into a short interval. Without it, the expression is the Gaussian density read at $\mathrm{arctanh}(a/2)$, which integrates to 1.13 and misses that pile-up.](img/mdl-rl-squashed-density.svg)

<a id="fig_rl_squashed_density" name="fig_rl_squashed_density"></a>

The $\log c$ term does not change the actor's gradient, but it shifts every log-density, and with it the reported entropy and the term $\beta \log \pi$ of the target, by $\log 2 \approx 0.69$ nats. We keep it, so that the reported entropies are those of the actual torque distribution.

The policy network is the `GaussianHead` of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl). A *trunk* computes features, a linear layer maps them to the mean $\mu_\theta(s)$, and with `state_std=True` a second linear layer gives $\log \sigma_\theta(s)$, clamped to $[-5, 2]$. SAC needs a spread that depends on the state, because its entropy bonus is paid at every state: a pendulum balancing at the top needs a narrow policy, while one being swung up can use a wide one, and a single shared $\sigma$ cannot provide both. For the trunk we use two ReLU layers of 64 units, the shape of the critics below, in place of the single tanh layer of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl); published SAC implementations use the same shape with 256 units. The clamp never binds in our runs, where $\log \sigma$ stays above about $-3.5$, and removing it does not change their outcome. We keep it as a guard: it keeps $\sigma$ away from zero, so that $\log\pi$ in the target cannot blow up through a collapsing spread. It does not bound the entropy of the squashed action, which a mean far past the squash still drives down. Common implementations clamp to $[-20, 2]$.

`SquashedGaussianPolicy` wraps the head. `sample` draws $u = \mu + \sigma z$ and returns the squashed action with its log-probability, both differentiable, for the losses. `log_prob_u` evaluates [Eq. 15.5.5](#eq_tanh_logdet) from the pre-squash $u$ that the sampler keeps, so no inverse hyperbolic tangent appears on the differentiable path. `act` draws a NumPy action for the environment, `act_logp` returns such an action with its log-probability, for the measurements at the end of this section, and both take their sample $u$ from `_draw`; `act_greedy` returns the squashed mean $c \tanh \mu_\theta(s)$. The class is saved to the library because the next section reuses it.

<a id="sac-the-change-of-variables" name="sac-the-change-of-variables"></a>

```python
class SquashedGaussianPolicy(nn.Module):  #@save
    """d2l.GaussianHead with SAC's network (two ReLU layers and a
    state-dependent standard deviation), squashed through
    a = scale * tanh(u)."""
    def __init__(self, obs_dim, act_dim, hidden=64, scale=2.0, seed=None):
        super().__init__()
        with d2l.seeded(seed):
            trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
            self.policy = d2l.GaussianHead(obs_dim, act_dim, hidden,
                                           state_std=True, trunk=trunk)
        self.scale = scale

    def log_prob_u(self, u, mean, std):
        """log pi at a = scale tanh(u), from the pre-squash u the sampler
        keeps."""
        logdet = 2 * (np.log(2) - u - nn.functional.softplus(-2 * u))
        return (torch.distributions.Normal(mean, std).log_prob(u)
                - logdet - np.log(self.scale)).sum(-1)

    def sample(self, obs):
        """A reparameterized action and its log-probability, differentiable."""
        mean, std = self.policy(obs)
        u = mean + std * torch.randn_like(std)
        return self.scale * torch.tanh(u), self.log_prob_u(u, mean, std)

    @torch.inference_mode()
    def _draw(self, obs, rng):
        """A pre-squash sample u with the head's mean and std, from numpy
        states and the noise of rng."""
        mean, std = self.policy(torch.as_tensor(obs))
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        return mean + std * torch.as_tensor(noise), mean, std

    def act(self, obs, rng):
        """A sampled action, numpy in and out."""
        return self.scale * np.tanh(self._draw(obs, rng)[0].numpy())

    @torch.inference_mode()
    def act_logp(self, obs, rng):
        """A sampled action and its log-probability, numpy in and out."""
        u, mean, std = self._draw(obs, rng)
        return (self.scale * np.tanh(u.numpy()),
                self.log_prob_u(u, mean, std).numpy())

    @torch.inference_mode()
    def act_greedy(self, obs, rng=None):
        """The squashed mean scale * tanh(mean), numpy in and out."""
        mean = self.policy(torch.as_tensor(obs))[0].numpy()
        return self.scale * np.tanh(mean)
```

Inside `log_prob_u` the Gaussian and Jacobian terms are summed over the action coordinates before any average over the batch. Summing one and averaging the other gives the right answer for Pendulum's single coordinate and a wrong one for every larger action space.

#### A Numerically Stable Log-Determinant <a id="a-numerically-stable-log-determinant" name="a-numerically-stable-log-determinant"></a>

The direct form `log(1 - tanh(u)**2)` subtracts two nearly equal numbers once $\tanh u$ is close to $1$, and it fails when float32 rounds $\tanh u$ to exactly $1$. Since $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$, taking logarithms gives

$$
\log\big(1 - \tanh^2 u\big) = 2\\, \big( \log 2 - u - \mathrm{softplus}(-2u) \big),
$$

<p align="right">(15.5.6)</p>

<a id="eq_tanh_logdet_stable" name="eq_tanh_logdet_stable"></a>

an identity that holds for every $u$ and involves no subtraction of nearly equal numbers; `log_prob_u` uses it. The following float32 calculation compares the direct form, a common guarded version that adds $10^{-6}$, and the stable form:

<a id="sac-the-stable-form-and-what-the-epsilon-hides-1" name="sac-the-stable-form-and-what-the-epsilon-hides-1"></a>

```python
u = np.float32([0, 3, 8, 10, 20])
t = np.tanh(u)
with np.errstate(divide='ignore'):
    naive = np.log(1 - t ** 2)
guarded = np.log(1 - t ** 2 + np.float32(1e-6))
stable = 2 * (np.log(np.float32(2)) - u - np.logaddexp(np.float32(0), -2 * u))
print(f'{"u":>4} {"naive":>10} {"guarded":>10} {"stable":>10}')
for row in zip(u, naive, guarded, stable):
    print(f'{row[0]:4.0f} {row[1]:10.4f} {row[2]:10.4f} {row[3]:10.4f}')
```

The direct form is already slightly off at $u = 8$, where float32 has few digits left for $1 - \tanh^2 u$, and it is $-\infty$ from $u = 10$ on. The guard avoids the infinity, but it is more than a nat too high at $u = 8$ and stays at $\log 10^{-6} = -13.8155$ from $u = 10$ on, so it no longer registers further saturation. The reported entropy and the entropy term of [Eq. 15.5.4](#eq_sac_actor) then go wrong while the return curve looks normal.

Normalization gives a second, independent check of the change of variables. We evaluate the density on a fine grid of actions, invert the squash on that grid, and integrate [Eq. 15.5.5](#eq_tanh_logdet) by the trapezoid rule, with and without the Jacobian term:

<a id="sac-the-stable-form-and-what-the-epsilon-hides-2" name="sac-the-stable-form-and-what-the-epsilon-hides-2"></a>

```python
def squashed_logp(a, mu, sigma, logdet=True):
    up = np.arctanh(a / c)          # only here: the training path keeps u
    lp = (-0.5 * ((up - mu) / sigma) ** 2 - np.log(sigma)
          - 0.5 * np.log(2 * np.pi))
    if logdet:
        lp -= 2 * (np.log(2) - up - np.logaddexp(0, -2 * up)) + np.log(c)
    return lp

a_grid = np.linspace(-c + 1e-6, c - 1e-6, 200_001)
for m, s in ((0.0, 0.5), (0.7, 0.8)):
    w = np.trapezoid(np.exp(squashed_logp(a_grid, m, s)), a_grid)
    wo = np.trapezoid(np.exp(squashed_logp(a_grid, m, s, False)), a_grid)
    print(f'mu = {m}, sigma = {s}: integrates to {w:.6f} with the '
          f'log-det, {wo:.3f} without')
```

With the correction the density integrates to $1.000000$ at both settings; without it the integrals are $1.65$ and $1.13$. This error would barely change the return on Pendulum while making every reported entropy wrong, and the check finds it without any training. The grid stops $10^{-6}$ short of $\pm c$, where $\mathrm{arctanh}$ is infinite, which is why the check uses moderate $\sigma$.

### The Algorithm <a id="the-algorithm" name="the-algorithm"></a>

#### Twin Critics and Polyak Targets <a id="twin-critics-and-polyak-targets" name="twin-critics-and-polyak-targets"></a>

The maximum of noisy estimates is biased upward ([The Maximization Bias in Numbers](#subsec_dqn-max-bias)): two independent estimates of the same value, each off by zero-mean noise of standard deviation $\sigma$, have a maximum that exceeds the value by about $0.56\sigma$ on average. An actor that climbs its critic's gradient does the same thing continuously. It moves toward actions whose value the critic happens to overestimate, and the bootstrap carries the error into the next target. Following TD3, SAC trains two critics $Q_{w_1}$ and $Q_{w_2}$ from different initializations and uses their pointwise minimum in the target,

$$
y = r + \gamma\\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \Big( \min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s') \Big),
$$

<p align="right">(15.5.7)</p>

<a id="eq_sac_target_twin" name="eq_sac_target_twin"></a>

and in the actor loss [Eq. 15.5.4](#eq_sac_actor), where $\min_j Q_{w_j}$ replaces $Q_w$. Both critics regress onto the same target $y$. Where they disagree, the minimum believes the lower one, so it is a deliberately pessimistic estimate. At the end of this section we measure what this pessimism costs and what it prevents.

Each critic has a target copy $w_j^-$, as in DQN, but the copy is not overwritten every 250 environment steps as in [Section 15.4](#sec_dqn). After every update it moves a small fraction $\nu$ of the way toward the online weights:

$$w_j^- \leftarrow \nu\\, w_j + (1 - \nu)\\, w_j^-, \qquad \nu = 0.005.$$

This *Polyak averaging* is an exponential moving average with a half-life of $\ln 2/\nu \approx 139$ updates, so the regression target drifts slowly instead of standing still and then jumping. Only the critics have copies. The action $\tilde{a}'$ in the target comes from the current policy, and the target needs no extra smoothing of that action, because a stochastic policy averages its own targets over its spread. [Figure: One SAC update](#fig_rl_sac_update) shows how the pieces of one update connect.

![One SAC update. Top row: the soft target $y$, computed by the target critics at a fresh action $\tilde a'$ drawn from the current actor at $s'$ (the minimum of the two, less $\beta \log \pi_\theta(\tilde a' \mid s')$). Middle row: the critics regress $Q_{w_j}(s, a)$ onto $y$. Bottom row: the actor loss reaches the actor through the critics and the fresh action $\tilde a$ (red, the pathwise gradient), and the temperature has a loss of its own on the same log-probability; the dashed orange arrow is the Polyak update, the only edge that writes into the target critics.](img/mdl-rl-sac-update.svg)

<a id="fig_rl_sac_update" name="fig_rl_sac_update"></a>

#### Automatic Temperature <a id="subsec_sac-temperature" name="subsec_sac-temperature"></a>

A fixed $\beta$ fixes an exchange rate between reward and entropy, and the right rate depends on the units of the reward. Multiplying every reward by $10$ has the same effect on the optimal policy as dividing $\beta$ by $10$ (exercise [Quadratic critic](#ex_sac-quadratic-critic)), so a temperature tuned for one task is wrong for the same task measured in other units. The second SAC paper (Haarnoja et al., 2018) fixes the entropy instead. It asks for the best policy whose entropy at the visited states is at least a target $\bar H$,

$$\max_\pi \\; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \textrm{subject to} \quad \mathbb{E}_{s}\big[H(\pi(\cdot \mid s))\big] \geq \bar H,$$

and treats $\beta$ as the Lagrange multiplier of the constraint. The common choice is $\bar H = -\dim \mathcal{A}$, here $-1$ nat. The multiplier is learned by gradient descent on

$$J(\beta) = -\log\beta \\; \mathbb{E}_{s \sim \mathcal{D},\\, a \sim \pi_\theta}\big[\log \pi_\theta(a \mid s) + \bar H\big],$$

whose derivative with respect to $\log\beta$ is $\hat H - \bar H$, the excess of the batch's entropy estimate $\hat H = -\mathbb{E}[\log \pi_\theta]$ over the target. A step therefore lowers $\beta$ while the policy is more random than the target, which makes randomness cheaper to give up, and raises $\beta$ while it is less random. We learn $\log\beta$ so that $\beta$ stays positive, start from $\beta = 1$, the default of common implementations, and use Adam at the learning rate of the networks, $3 \times 10^{-4}$. Adam moves a parameter by about its learning rate per step while the gradient keeps its sign, so as long as the entropy stays above the target, $\log \beta$ falls by about $3 \times 10^{-4}$ per update. After 6,000 updates that predicts $\beta \approx e^{-1.8} \approx 0.17$, which we will compare with the measured trace.

The first SAC paper already trained two critics, together with a separate network for the state value. The algorithm built here has no value network and learns its temperature, as in the second paper; it is the version common implementations use.

#### The Update Step and the Loop <a id="the-update-step-and-the-loop" name="the-update-step-and-the-loop"></a>

The replay buffer of [Section 15.4](#sec_dqn), `d2l.ReplayBuffer`, keeps transitions $(s, a, r, s', \textrm{term})$ in preallocated arrays. `add` stores one transition and overwrites the oldest once the buffer is full, and `sample` draws a batch uniformly and returns it as a `d2l.Batch`. Its action column holds integers. `ReplayBufferC` widens that column to float vectors and changes nothing else. Like the policy, it is saved because the next section reuses it.

<a id="sac-nothing-here-needs-a-ratio-1" name="sac-nothing-here-needs-a-ratio-1"></a>

```python
class ReplayBufferC(d2l.ReplayBuffer):  #@save
    """d2l.ReplayBuffer with the action column widened to float vectors."""
    def __init__(self, capacity, obs_dim, act_dim):
        super().__init__(capacity, obs_dim)
        self.act = np.zeros((capacity, act_dim), np.float32)
```

SAC learns off-policy without importance ratios. The critic target [Eq. 15.5.7](#eq_sac_target_twin) does not depend on the policy that collected the transition, because the next action is drawn fresh, and the actor loss draws its own actions too. Replay still changes the distribution of states over which the losses are averaged, since buffer states were visited by older policies, and no ratio of action probabilities corrects for that.

The `ActorCritic` container of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), a policy with one state-value network and its optimizer, does not fit SAC, which has action-value critics, their target copies and a temperature. `SoftActorCritic` holds the actor, a list of critics and a list of target copies, $\log\beta$, and one Adam optimizer each for the actor, the critics and $\log\beta$. With `beta=None` the temperature is learned, starting from $\beta = 1$; a number fixes it. `beta` returns the temperature as a scalar array. `min_q` evaluates the minimum over a list of critics, the online ones by default, and `q_np` does the same on NumPy inputs for the measurements at the end.

<a id="sac-nothing-here-needs-a-ratio-2" name="sac-nothing-here-needs-a-ratio-2"></a>

```python
class SoftActorCritic:
    """One actor, a list of action-value critics, their frozen copies, and
    the temperature beta = exp(log_beta), learned if beta is None."""
    def __init__(self, actor, qs, targets, lr, beta=None):
        self.actor, self.qs, self.targets = actor, qs, targets
        self.opt_pi = torch.optim.Adam(actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(
            [p for q in qs for p in q.parameters()], lr=lr)
        start = 1.0 if beta is None else beta   # a learned beta starts at 1
        self.log_beta = torch.tensor(float(np.log(start)),
                                     requires_grad=beta is None)
        self.opt_beta = (torch.optim.Adam([self.log_beta], lr=lr)
                         if beta is None else None)

    @property
    def beta(self):
        """The temperature exp(log_beta), a scalar tensor without gradient."""
        return self.log_beta.detach().exp()

    def min_q(self, obs, act, nets=None):
        """min_j Q_j(s, a) over the online critics, or over `nets`."""
        x = torch.cat([obs, act], -1)
        return torch.min(torch.stack(
            [q(x).squeeze(-1) for q in (self.qs if nets is None else nets)]),
            0).values

    def q_np(self, obs, act):
        """min_j Q_j(s, a), numpy in and out."""
        with torch.inference_mode():
            return self.min_q(torch.as_tensor(obs),
                              torch.as_tensor(act)).numpy()
```

`make_critic` builds one critic, a network from the concatenated state and action to one number, with two ReLU layers of 64 units. `make_sac` builds an agent whose target copies start equal to their critics.

<a id="sac-the-update-step-and-the-loop-1" name="sac-the-update-step-and-the-loop-1"></a>

```python
def make_critic(in_dim):
    """Q(s, a) from the concatenated state and action."""
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(),
                         nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

def make_sac(seed, obs_dim, act_dim, num_critics=2, lr=3e-4, beta=None):
    """A seeded agent whose target critics start as copies of the critics."""
    torch.manual_seed(seed)
    actor = SquashedGaussianPolicy(obs_dim, act_dim)
    qs = [make_critic(obs_dim + act_dim) for _ in range(num_critics)]
    return SoftActorCritic(actor, qs, [copy.deepcopy(q) for q in qs], lr,
                           beta)
```

One update follows [Figure: One SAC update](#fig_rl_sac_update), and three functions hold its losses. `soft_target` computes the target [Eq. 15.5.7](#eq_sac_target_twin) at a fresh action from the live policy; it is data for the regression, so no gradient flows into it. `critic_loss` regresses every critic onto that one target, and `actor_loss` is [Eq. 15.5.4](#eq_sac_actor) with the minimum of the critics, at a fresh reparameterized action; it also returns the log-probabilities, which the temperature's loss reuses.

<a id="sac-the-update-step-and-the-loop-2" name="sac-the-update-step-and-the-loop-2"></a>

```python
def soft_target(agent, rew, next_obs, term, beta, gamma):
    """eq_sac_target_twin at a fresh action from the live policy."""
    with torch.no_grad():                     # the critic target is data
        a2, logp2 = agent.actor.sample(next_obs)
        return rew + gamma * (1 - term) * (
            agent.min_q(next_obs, a2, agent.targets) - beta * logp2)

def critic_loss(qs, obs, act, y):
    """Squared error of every critic against the one shared target y."""
    x = torch.cat([obs, act], -1)
    return sum(((q(x).squeeze(-1) - y) ** 2).mean() for q in qs)

def actor_loss(actor, min_q, obs, beta):
    """beta log pi - min_j Q_j at a fresh reparameterized action; also
    returns log pi."""
    a, logp = actor.sample(obs)
    return (beta * logp - min_q(obs, a)).mean(), logp
```

`sac_step` performs the update. The critics take one step on `critic_loss`, then the actor takes one step on `actor_loss`. If the agent learns $\beta$, the temperature takes one step on $J(\beta)$ with the actor's log-probabilities. Finally the target critics move by $\nu$, called `polyak` in the code. The step returns the batch mean of $\log\pi_\theta$, whose negative estimates the policy's entropy, and leaves it on the device, so that the training loop does not wait for every update.

<a id="sac-one-update-1" name="sac-one-update-1"></a>

```python
def descend(opt, loss):
    """One optimizer step on a loss."""
    opt.zero_grad()
    loss.backward()
    opt.step()

def sac_step(agent, obs, act, rew, next_obs, term, gamma, polyak,
             target_entropy):
    """One SAC update: soft critic regression, pathwise actor step, Polyak
    averaging, and, if the agent learns beta, one temperature step toward
    the target entropy. Returns the batch mean of log pi."""
    beta = agent.beta
    y = soft_target(agent, rew, next_obs, term, beta, gamma)
    descend(agent.opt_q, critic_loss(agent.qs, obs, act, y))
    loss_pi, logp = actor_loss(agent.actor, agent.min_q, obs, beta)
    descend(agent.opt_pi, loss_pi)
    if agent.opt_beta is not None:   # entropy above target: beta falls
        descend(agent.opt_beta, -agent.log_beta * (logp.detach().mean()
                                                   + target_entropy))
    with torch.no_grad():                     # Polyak: the drifting copy
        for q, tnet in zip(agent.qs, agent.targets):
            for pt, pq in zip(tnet.parameters(), q.parameters()):
                pt.lerp_(pq, polyak)
    return logp.detach().mean()
```

`descend` takes one optimizer step on a loss; `lerp_` moves each target weight a fraction `polyak` of the way toward its critic's.

`train_sac` runs one agent on Pendulum. The first `warmup` steps take uniformly random torques; after that the actor acts, and every environment step is followed by `utd` updates. This *update-to-data ratio* is the number of gradient steps taken per environment step. The loop stores `terminated`, not `truncated`. Pendulum never terminates and its episodes end only at the 200-step time limit, so the stored flag is always zero and the critic bootstraps across the cut, as a time limit requires ([Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl)). At the end of each episode the loop yields the step count, the episode's return, the mean of $-\log\pi_\theta$ over the episode's updates as an estimate of the entropy, and the current $\beta$. The update ratio and the buffer are arguments so that every experiment below uses this one loop, which is the off-policy loop of `train_dqn` in [Section 15.4](#sec_dqn) with continuous actions. `make_update` binds `sac_step` to the agent and turns a sampled `d2l.Batch` into arrays. It also seeds the run's sampling noise, so a run gives the same result whether it runs alone or after others.

<a id="sac-one-update-2" name="sac-one-update-2"></a>

```python
def make_update(agent, seed, **hp):
    """sac_step bound to the agent, on a d2l.Batch; seeds this run's
    sampling noise."""
    torch.manual_seed(seed)
    def update(b):
        return sac_step(agent, *map(torch.as_tensor, (
            b.obs, b.act, b.rew, b.next_obs, b.term)), **hp)
    return update
```

<a id="sac-the-update-step-and-the-loop-3" name="sac-the-update-step-and-the-loop-3"></a>

```python
def train_sac(seed, agent, buffer, num_env_steps, utd=1, warmup=1_000,
              batch_size=256, gamma=0.99, polyak=0.005, target_entropy=-1.0):
    """SAC on Pendulum: `warmup` uniformly random steps, then `utd` updates
    per environment step. Yields (env step, episode return, policy
    entropy, beta) at the end of every episode."""
    update = make_update(agent, seed, gamma=gamma, polyak=polyak,
                         target_entropy=target_entropy)
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    scale, act_dim = agent.actor.scale, buffer.act.shape[1]
    obs, ep_return = env.reset(seed=seed)[0], 0.0
    logp_sum, n_upd = 0.0, 0
    for t in range(1, num_env_steps + 1):
        a = (rng.uniform(-scale, scale, act_dim).astype(np.float32)
             if t <= warmup else agent.actor.act(obs, rng))
        next_obs, rew, terminated, truncated, _ = env.step(a)
        buffer.add(obs, a, rew, next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + rew
        for _ in range(utd if t >= warmup else 0):
            logp_sum = logp_sum + update(buffer.sample(batch_size, rng))
            n_upd += 1
        if terminated or truncated:   # read the device sum once per episode
            yield (t, ep_return, float(-logp_sum / n_upd) if n_upd else np.nan,
                   float(agent.beta))
            obs, ep_return = env.reset()[0], 0.0
            logp_sum, n_upd = 0.0, 0
```

`run_arm` trains one configuration on several seeds and keeps the agents for later measurements. Its buffer holds every transition of a run. We start with two configurations of twin critics and a learned temperature: one update per environment step for 20,000 steps, and ten updates per step for 4,000 steps.

<a id="sac-one-update-3" name="sac-one-update-3"></a>

```python
def run_arm(seeds, num_env_steps, utd=1, num_critics=2, beta=None):
    """Train one SAC configuration per seed. Returns the agents and, per
    seed, an array of per-episode rows (step, return, entropy, beta)."""
    agents = [make_sac(seed, 3, 1, num_critics, beta=beta) for seed in seeds]
    runs = [np.array(list(train_sac(seed, agent,
                                    ReplayBufferC(num_env_steps, 3, 1),
                                    num_env_steps, utd=utd)))
            for seed, agent in zip(seeds, agents)]
    return agents, runs

seeds, agents, runs = range(num_seeds), {}, {}
agents['UTD 1'], runs['UTD 1'] = run_arm(seeds, num_env_steps)
agents['UTD 10'], runs['UTD 10'] = run_arm(seeds, 4_000, utd=10)
```

### Sample Efficiency and Calibration <a id="sample-efficiency-and-calibration" name="sample-efficiency-and-calibration"></a>

#### Return against Environment Steps <a id="subsec_sac-sample-efficiency" name="subsec_sac-sample-efficiency"></a>

The plot shows each episode's return, averaged over the last five episodes, against environment steps, with $-200$ marked as the level of a controller that swings up and balances. `crossings` lists, per seed of an arm, the first step at which a run's five-episode average reaches that level, found by `d2l.steps_to` of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic); `inf` would mark a run that never does.

<a id="sac-sample-efficiency-on-the-axis-that-bills" name="sac-sample-efficiency-on-the-axis-that-bills"></a>

```python
def crossings(arm):
    """Per seed of an arm, the env step at which the five-episode average
    return first reaches -200."""
    return ', '.join(f'{d2l.steps_to(r, -200, 5):.0f}' for r in runs[arm])

grid = np.arange(1_000, num_env_steps + 1, 200)
curves = {arm: d2l.on_grid(runs[arm], grid, 1, smooth=5) for arm in runs}
curves['UTD 10'][:, grid > 4_000] = np.nan      # those runs end at 4,000
d2l.plot_curves(curves, x=grid / 1000, xlabel='thousand environment steps',
                ylabel='episode return', reference=-200)
for arm in runs:
    print(f'{arm}: steps to a five-episode average of -200, per seed '
          f'{crossings(arm)}')
```

At one update per environment step every seed crosses $-200$ after about five to eleven thousand environment steps. REINFORCE with a learned baseline crossed the same level on the same task only after a few hundred thousand steps ([Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl)), one to two orders of magnitude more. Three changes account for the difference. Replay lets every environment step drive a gradient step, where REINFORCE spent 1,600 steps on one update. The bootstrapped target lets the critic learn from single transitions instead of whole returns. And the pathwise gradient carries the critic's knowledge of how the value changes with the torque straight into the actor.

Before the curves rise, they fall. Episodes under the random warm-up torques return about $-1{,}200$; once the actor takes over, the returns drop to about $-1{,}600$ between 1,500 and 3,000 steps, worse than random, before they climb. Two behaviors could cost that much. An actor could spin the pendulum and incur the speed cost, or it could hold the pendulum at the bottom and incur the largest angle cost. To tell them apart we measure what a policy does to the pendulum: `behavior` runs ten episodes and reports the mean return, the mean of $\cos\vartheta$, which is $-1$ at the bottom and $1$ at the top, and the mean speed $|\dot\vartheta|$. Three fixed controllers serve as references: zero torque, a spinning controller that always pushes along the motion with torque $2\\,\mathrm{sign}(\dot\vartheta)$, and a damping controller $-2\tanh(2\dot\vartheta)$ that opposes every motion.

<a id="sac-return-against-environment-steps-1" name="sac-return-against-environment-steps-1"></a>

```python
def behavior(policy, num_episodes=10, seed=0):
    """Mean return, cos(theta) and |theta dot| over a policy's episodes."""
    env, rng = gym.make('Pendulum-v1'), np.random.default_rng(seed)
    env.reset(seed=seed)
    ret, states = 0.0, []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            obs, rew, terminated, truncated, _ = env.step(policy(obs, rng))
            done, ret = terminated or truncated, ret + rew
            states.append(obs)
    s = np.array(states)
    return ret / num_episodes, s[:, 0].mean(), np.abs(s[:, 2]).mean()

policies = {'zero torque': lambda obs, rng: np.zeros(1, np.float32),
            'spin': lambda obs, rng: 2 * np.sign(obs[2:]),
            'damp': lambda obs, rng: -2 * np.tanh(2 * obs[2:])}
```

We compare them with each seed's actor after 2,000 steps, in the middle of the dip, and with a trained agent. Because every run sets its own seed, training a seed again for 2,000 steps retraces the start of its run above. We measure the actor's mean action $c \tanh \mu_\theta(s)$:

<a id="sac-return-against-environment-steps-2" name="sac-return-against-environment-steps-2"></a>

```python
for seed in seeds:
    agent = make_sac(seed, 3, 1)
    for _ in train_sac(seed, agent, ReplayBufferC(2_000, 3, 1), 2_000):
        pass
    policies[f'SAC at 2k, seed {seed}'] = agent.actor.act_greedy
policies['SAC at 20k, seed 0'] = agents['UTD 1'][0].actor.act_greedy
print(f'{"policy":>18} {"return":>8} {"cos theta":>10} {"|theta dot|":>12}')
for name, policy in policies.items():
    ret, cos, speed = behavior(policy)
    print(f'{name:>18} {ret:8.0f} {cos:10.2f} {speed:12.2f}')
```

After 2,000 steps every actor keeps the pendulum near the bottom, with $\cos\vartheta$ about $-0.9$, and nearly still, with a speed of about one radian per second or less. It behaves like the damping controller, which scores the worst of the three references, while the trained agent keeps the pendulum near the top. The spinning controller earns a similar return with a very different motion, fast and with $\cos\vartheta$ near zero, which none of the actors shows. So the actor first learns to damp the swing, which leaves the pendulum hanging in its costliest position, and only later learns to pump energy into it and swing it up. On all twenty runs the actor's mean action after 2,000 steps held the pendulum at the bottom in the same way. A likely reason, which we have not tested separately: a young critic has propagated the costs only a few steps ahead, and over a few steps the speed and torque costs are what an action changes, so damping looks best.

The second curve takes ten updates per environment step. It crosses $-200$ after 2,400 to 4,000 environment steps, against 5,400 to 11,200 at one update per step, about 2.5 times fewer. Its dip comes earlier, near 1,200 steps, and is gone by 1,600. The saved environment steps cost computation: up to the crossing the higher ratio takes about three times as many gradient steps, and the whole 4,000-step run takes 30,000 of them, about 1.6 times the 19,000 of the 20,000-step run. A higher update ratio exchanges computation for interaction, the exchange a robot arm wants. Below 2,400 steps there is little left to gain this way, since the first 1,000 steps are random and a five-episode average cannot reach $-200$ before step 2,000. On harder tasks the exchange meets two limits. One is the overestimation examined below. The other is a *primacy bias*: a network updated many times on its first few transitions fits them so closely that it learns poorly from later data, and resetting the networks from time to time while the buffer is kept is a standard remedy (Nikishin et al., 2022).

#### Entropy and Temperature <a id="subsec_sac-entropy" name="subsec_sac-entropy"></a>

To see what the learned temperature does, we compare it with a fixed $\beta = 0.2$, a value many implementations use, in three more runs at one update per environment step:

<a id="sac-entropy-and-temperature-1" name="sac-entropy-and-temperature-1"></a>

```python
agents['beta = 0.2'], runs['beta = 0.2'] = run_arm(seeds, num_env_steps,
                                                    beta=0.2)
print(f'beta = 0.2: steps to -200, per seed {crossings("beta = 0.2")}')
```

The fixed temperature crosses $-200$ in the same range of steps as the learned one, and neither crossed consistently earlier. The entropy estimates of both, against the target of $-1$ nat:

<a id="sac-the-entropy-the-policy-keeps-1" name="sac-the-entropy-the-policy-keeps-1"></a>

```python
pair = {'learned beta': runs['UTD 1'], 'beta = 0.2': runs['beta = 0.2']}
grid = np.arange(2_000, num_env_steps + 1, 200)
d2l.plot_curves({arm: d2l.on_grid(r, grid, 2, smooth=5)
                 for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='policy entropy (nats)', reference=-1)
for arm, r in pair.items():
    print(f'{arm}: entropy over the last 20 episodes, per seed '
          f'{np.round([np.nanmean(x[-20:, 2]) for x in r], 2)}')
```

With the learned temperature the entropy falls steadily from above one nat onto the target and stays near it from about 15,000 steps on. At the fixed $\beta = 0.2$ it dips to a few tenths of a nat below zero while the swing-up is being learned and then rises again. Once the pendulum balances, the critic is nearly flat around the best torque, so spread costs little value: for a critic quadratic in the action with curvature $h$, the best Gaussian has variance $\beta/h$ (exercise [Quadratic critic](#ex_sac-quadratic-critic)), and a flatter critic allows a wider policy. At 20,000 steps the rise is still under way, so the final entropy at a fixed temperature depends on when the run stops. The temperature of both configurations, on a logarithmic scale:

<a id="sac-entropy-and-temperature-2" name="sac-entropy-and-temperature-2"></a>

```python
d2l.plot_curves({arm: d2l.on_grid(r, grid, 3) for arm, r in pair.items()},
                x=grid / 1000, xlabel='thousand environment steps',
                ylabel='temperature beta', yscale='log')
print('learned beta, median over seeds at 2k, 7k and 20k steps:',
      np.median(d2l.on_grid(pair['learned beta'], [2_000, 7_000, 20_000], 3),
                axis=0).round(3))
```

Until about 10,000 steps the learned $\beta$ falls from $1$ along a straight line on the logarithmic scale: Adam's step of about the learning rate per update, taken while the entropy exceeds its target. It is near $0.2$ when the runs cross $-200$, close to the prediction of $0.17$ after 6,000 updates. Once the entropy reaches the target the fall slows, and $\beta$ ends at a few hundredths. By lowering $\beta$ as the critic flattens, the learned temperature removes the dip and the rebound of the entropy; it does not change how fast the pendulum is learned.

Training returns come from the stochastic policy, because entropy is part of what that policy maximizes. We also evaluate the mean action $c\tanh\mu_\theta(s)$ of every trained agent, on twenty episodes each:

<a id="sac-the-entropy-the-policy-keeps-2" name="sac-the-entropy-the-policy-keeps-2"></a>

```python
env = gym.make('Pendulum-v1')
for arm in runs:
    greedy_return, cost = [], []
    for seed, agent in zip(seeds, agents[arm]):
        env.reset(seed=100 + seed)
        g = d2l.evaluate(env, agent.actor.act_greedy, num_episodes=20)
        env.reset(seed=100 + seed)
        s = d2l.evaluate(env, agent.actor.act, num_episodes=20,
                         rng=np.random.default_rng(1000 + seed))
        greedy_return.append(g)
        cost.append(g - s)
    print(f'{arm:>10}: mean action {np.round(greedy_return)}, '
          f'cost of sampling {np.round(cost, 1)}')
```

Every agent's mean action returns between about $-120$ and $-190$, and sampling from the policy instead changes the return by at most about ten points. The learned, state-dependent spread keeps the policy random at little cost in return.

#### Critic Calibration <a id="subsec_sac-calibration" name="subsec_sac-calibration"></a>

The actor climbs its critic, so the critic's errors become the actor's. To see whether the minimum of two critics does what it was built for, we compare the prediction at the first state of an episode with what the policy then collects. For each agent we run twenty stochastic episodes and record $\min_j Q_{w_j}(s_0, a_0)$ beside the realized discounted soft return, $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$, which is what a soft critic predicts. The realized return also counts $-\beta \log \pi_\theta(a_0 \mid s_0)$, whose mean is $\beta$ times the entropy at $s_0$, below $0.1$ in size for these agents. It stops at step 200, while the critic bootstraps across the time limit and predicts a return without end; the missing tail is $\gamma^{200} \approx 0.13$ times the value at step 200, which is near zero for a balanced pendulum.

For a critic without the minimum we train single-critic agents at ten updates per environment step, the setting in which the twin critics above learned fastest:

<a id="sac-critic-calibration-1" name="sac-critic-calibration-1"></a>

```python
agents['single'], runs['single'] = run_arm(seeds, 4_000, utd=10,
                                            num_critics=1)
print(f'single critic, UTD 10: steps to -200, per seed '
      f'{crossings("single")}')
```

The single critic reaches $-200$ in the same range of steps as the twin critics at this ratio, so the return does not tell the two apart. The calibration does:

<a id="sac-honest-promises-predicted-against-delivered" name="sac-honest-promises-predicted-against-delivered"></a>

```python
def calibration(agent, seed, gamma=0.99, num_episodes=20):
    """Mean predicted min_j Q(s0, a0) and mean realized discounted soft
    return, at the agent's temperature beta."""
    rng, env = np.random.default_rng(seed), gym.make('Pendulum-v1')
    env.reset(seed=seed)
    beta, preds, softs = float(agent.beta), [], []
    for _ in range(num_episodes):
        obs, done, disc, soft = env.reset()[0], False, 1.0, 0.0
        a, logp = agent.actor.act_logp(obs, rng)
        preds.append(float(agent.q_np(obs, a)))
        while not done:
            obs, rew, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            soft += disc * (rew - beta * logp)
            disc *= gamma
            if not done:
                a, logp = agent.actor.act_logp(obs, rng)
        softs.append(soft)
    return np.mean(preds), np.mean(softs)

for name, arm in (('twin, UTD 1', 'UTD 1'), ('twin, UTD 10', 'UTD 10'),
                  ('single, UTD 10', 'single')):
    for seed, agent in zip(seeds, agents[arm]):
        pred, soft = calibration(agent, 200 + seed)
        print(f'{name:>14}, seed {seed}: predicted {pred:7.1f}, '
              f'realized {soft:7.1f}, gap {pred - soft:+6.1f}')
```

The twin minimum sits below the realized return on almost every run, and at most a few points above it on the others. The single critic predicts more than the twin minimum on every run and more than the realized return on most. Over the twenty runs per configuration these signs held as stated, while the sizes of the gaps varied from run to run by tens of points. The minimum therefore prevents the overestimation that a single critic shows here, while the minimum itself predicts too little; on Pendulum neither changes the return. Whether a higher update ratio makes a single critic overestimate more is the subject of exercise [Update ratio](#ex_sac-update-ratio).

The pendulum is now learned from a few thousand environment steps, and a higher update ratio exchanges computation for further environment steps. Each transition still teaches the critic one number, the target of one regression, and even at ten updates per step the swing-up took a few thousand transitions. A person who has pushed a swing a few times can predict where it will go next. [Section 15.6](#sec_model_based) asks whether an agent that learns the pendulum's physics from its transitions can plan its way up from a few hundred.

### Summary <a id="summary-5" name="summary-5"></a>

SAC maximizes reward plus entropy with an off-policy actor-critic. Soft policy evaluation adds $-\beta \log \pi$ to the critic's bootstrap target, and soft policy improvement moves the actor toward the reverse-KL projection of $e^{Q/\beta}$ by a pathwise gradient through the critic. A tanh squash keeps actions bounded, and its log-density needs the change-of-variables term, computed in a stable form. Twin critics with Polyak-averaged copies keep the critic from overestimating, and a learned temperature holds the entropy at a target instead of fixing an exchange rate between reward and entropy. On Pendulum, SAC swings up within about five to eleven thousand environment steps at one update per step and within about three thousand at ten, one to two orders of magnitude fewer than REINFORCE.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_sac-entropy-in-target" name="ex_sac-entropy-in-target"></a>**Entropy in the target.** The term $-\beta \log \pi_\theta$ in
   [Eq. 15.5.2](#eq_sac_target) makes the critic value entropy collected at later
   states, whereas the entropy bonus of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) acts only in the
   actor loss. Consider a start state $s_0$ with two actions, L and R, both
   with reward $0$. Action L leads to a state $s_L$ with a single available
   action, and action R leads to a state $s_R$ with $n$ available actions.
   Every action at $s_L$ and at $s_R$ has reward $0$ and ends the episode.
    1. Under [Eq. 15.5.1](#eq_maxent_objective), compute the optimal soft values of
       $s_L$ and $s_R$ and the optimal probability of R at $s_0$. Evaluate the
       probability for $n = 10$ and $\gamma = 0.99$. How does it depend on
       $\beta$?
    1. Suppose that the critic target omits $-\beta \log \pi_\theta$ while
       the actor loss keeps $\beta \log \pi_\theta$. Which probability of R
       does the actor converge to, and which objective does this variant
       optimize?
    1. The KL penalty of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) with a reference that is
       uniform over the actions available at each state equals the entropy
       bonus up to a constant. Repeat part a with this penalty. Why does the
       constant change the optimal policy here, and why does it not change
       the optimal policy on Pendulum?

1. <a id="ex_sac-quadratic-critic" name="ex_sac-quadratic-critic"></a>[code] **Quadratic critic.** Near its best action $a^\star$, let a critic be
   quadratic in a one-dimensional action,
   $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ with
   curvature $h \gt  0$, and let the policy be the unsquashed Gaussian
   $\mathcal{N}(\mu, \sigma^2)$.
    1. Maximize $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ over $\mu$ and
       $\sigma$. Show that the maximizer is the tilted distribution
       $e^{Q(s, \cdot)/\beta}/Z$, so that the reverse-KL projection of
       [Soft Policy Improvement](#subsec_sac-soft-improvement) is exact for this family.
    1. Show that the optimal policy loses
       $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ for every
       $h$.
    1. Exercise [Identifiability and scale](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#ex_regularized-identifiability)c of
       [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) showed for a single decision that scaling
       the reward has the same effect as dividing the KL coefficient by the
       same factor. Show that, in any MDP, multiplying every reward by
       $k \gt  0$ leads to the same optimal policy under
       [Eq. 15.5.1](#eq_maxent_objective) as dividing $\beta$ by $k$. Why must
       a fixed $\beta$ be retuned when the units of the reward change?
    1. Let $\beta \to 0$. What happens to $\sigma$? At $\beta = 0$ and
       $\sigma_\theta = 0$, the loss [Eq. 15.5.4](#eq_sac_actor) becomes
       $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$, the loss of the deterministic
       actor of DDPG (Lillicrap et al., 2016). Where must the
       exploration of such an agent come from? How does this limit relate to
       problem [Gaussian score](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#ex_deep-rl-gaussian-score)b of [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl)?
    1. Multiply every reward by $10$ before it enters the buffer, keep the
       reported episode return unscaled, and train one seed with the fixed
       $\beta = 0.2$ and one with the learned temperature. Use part c to
       predict how the entropy of the first run and the final $\beta$ of the
       second compare with the runs of [Entropy and Temperature](#subsec_sac-entropy), then
       check. Haarnoja et al. (2018) show the sensitivity of
       SAC with a fixed temperature to the reward scale in their Figure 3(b).

1. <a id="ex_sac-squashed-entropy" name="ex_sac-squashed-entropy"></a>[code] **Entropy of the squashed policy.** Let
   $u \sim \mathcal{N}(\mu, \sigma^2)$ and $a = c \tanh u$ with $c = 2$, as
   in `SquashedGaussianPolicy`.
    1. Use [Eq. 15.5.5](#eq_tanh_logdet) to show that

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       At $\mu = 0$, which term grows with $\sigma$, and which one shrinks?
    1. Evaluate $H$ at $\mu = 0$ for $\sigma \in \\{0.1, 0.3, 1, 3\\}$ as an
       expectation over $u$, by Monte Carlo with `log_prob_u` or by quadrature
       in $u$. Near which $\sigma$ does $H$ peak? Compare the peak with
       $\log 2c$, the entropy of the uniform distribution on $[-c, c]$, which
       no density on this interval exceeds.
    1. Construct a freshly initialized `SquashedGaussianPolicy` for
       Pendulum. Estimate its entropy by Monte Carlo with `sample`, averaged
       over $1{,}000$ states visited under uniformly random torques, as in
       the warm-up of `train_sac`. How close does the estimate come to the
       value of part b at $\mu = 0$ and $\sigma = 1$? Which outputs of the
       fresh network on these states explain any difference? If the actor
       loss kept only its term $\beta \log \pi_\theta$, which value would
       the entropy trace of [Entropy and Temperature](#subsec_sac-entropy) approach?

    *Adapted from Berkeley CS 285,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    Section 3.3.*

1. <a id="ex_sac-off-policy-without-ratios" name="ex_sac-off-policy-without-ratios"></a>**Off-policy without ratios.** The buffer of `train_sac` keeps every
   transition of a run, including the $1{,}000$ uniformly random warm-up
   actions, whereas [Eq. 15.5.2](#eq_sac_target) and [Eq. 15.5.4](#eq_sac_actor) draw
   fresh actions from the current policy.
    1. A variant of `sac_step` replaces $\tilde{a}'$ by the action that the
       collecting policy took next, at $s'$. Which policy's value does the
       critic then estimate, and what does the term
       $-\beta \log \pi_\theta(a' \mid s')$ measure at such an action? Which
       ratio would correct the target, and why can it not be computed from
       this buffer?
    1. Both losses average over states drawn from the buffer rather than from
       the current policy. The Proposition of
       [Soft Policy Improvement](#subsec_sac-soft-improvement) improves the policy at every
       state. Why does the weighting of the states not matter for exact
       per-state maximization? Why does it matter for an actor network of
       limited capacity?

1. <a id="ex_sac-jacobian-force" name="ex_sac-jacobian-force"></a>[code] **Restoring force of the Jacobian.** ● In the actor loss
   [Eq. 15.5.4](#eq_sac_actor), the term $\beta \log \pi_\theta$ contains
   $-\beta \log(1 - \tanh^2 u)$ for each action coordinate, with
   $u = \mu_\theta(s) + \sigma_\theta(s) z$.
    1. Use [Eq. 15.5.6](#eq_tanh_logdet_stable) to show that this term contributes
       $2 \beta \tanh(u)\\, \partial u / \partial \theta$ to the gradient of
       the loss. In which direction does it move $u$, and how strong can this
       push become?
    1. With automatic differentiation in float32, evaluate the derivative
       with respect to $u$ of the stable form and of the guarded expression
       `log(1 - tanh(u)**2 + 1e-6)` at $u \in \\{3, 5, 7, 10, 20\\}$, and
       compare both with $-2 \tanh u$. Beyond which $|u|$ does an actor
       trained with the guarded expression lose the push of part a?
    1. Delete `logdet` from `log_prob_u`. Show that the remaining entropy term
       changes the loss at the rate $-\beta/\sigma$ per unit of $\sigma$ and
       does not depend on $\mu$. Why can the critic term of the loss not hold
       $\sigma$ back once $u$ saturates? Which entropy does the trace report
       if $\sigma$ reaches the clamp $e^2$, and how does that value compare
       with the bound of problem [Entropy of the squashed policy](#ex_sac-squashed-entropy)b?
    1. Retrain one seed with the deleted term. Record the return curve, the
       entropy trace, and the quadrature check of `squashed_logp` applied to
       the modified density. Which of the three readings expose the error?

1. <a id="ex_sac-update-ratio" name="ex_sac-update-ratio"></a>[code] **Update ratio.** The runs of
   [Return against Environment Steps](#subsec_sac-sample-efficiency) took one and ten updates per
   environment step.
    1. Train three seeds with `utd=20` for 3,000 environment steps, with
       twin critics and with a single critic. Does the crossing come earlier
       than at ten updates per step? Repeat with `warmup=200`.
    1. Measure the agents of part a with `calibration`. Does the single
       critic's gap grow from ten to twenty updates per step? Does the twin
       minimum stay at or below the realized return?
    1. Count the gradient steps that each run takes before it crosses
       $-200$, at one, ten and twenty updates per step. What does a higher
       ratio exchange for environment steps, and what limits how far the
       exchange can go?

1. <a id="ex_sac-discrete" name="ex_sac-discrete"></a>[extended] **Discrete soft actor-critic.** ● With a finite action set,
   the policy network outputs the probabilities $\pi_\theta(\cdot \mid s)$
   through a softmax, and each critic outputs one value per action, as the
   Q-network of [Section 15.4](#sec_dqn) does (Christodoulou, 2019).
    1. Write the critic target and the actor loss with the expectations over
       $\tilde{a}'$ and $\tilde{a}$ computed exactly by summing over actions.
       Which parts of `SquashedGaussianPolicy` are no longer needed? Why does
       the actor gradient no longer require a critic that is differentiable
       in the action?
    1. Why is the target $\bar{H} = -\dim \mathcal{A}$ of the automatic
       temperature in [Automatic Temperature](#subsec_sac-temperature) meaningless for a
       discrete policy, and in which interval must a target for
       $|\mathcal{A}|$ actions lie?
    1. Implement the method on CartPole with twin critics and Polyak targets,
       and compare its return against environment steps with `train_dqn` of
       [Section 15.4](#sec_dqn) at the same budget and seeds.

[Discussions](https://d2l.discourse.group/t/36805)

## Learned Models and Planning <a id="sec_model_based" name="sec_model_based"></a>

Soft actor-critic swung the pendulum up after a few thousand transitions, and it used every transition in the same way: as the target of one regression for its critic, a reward plus the discounted value of the next state. A transition records more than that. It shows how the pendulum moved under a particular torque, and the physics behind that motion is the same at every visit. A child who has been pushed on a swing a few times can say where the swing will be a moment later and how hard to push to send it higher. Could an agent learn the physics of the pendulum from a few hundred steps and plan its way up, with no critic and no policy?

[Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) did this on the lake. It counted the transitions it had seen into an estimated model and ran value iteration on the estimate, treating it as exact. [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) planned on Pendulum's continuous states by differentiating the known physics in iLQR and re-planning at every step with receding-horizon Model Predictive Control (MPC). When the physics are unknown, Pendulum's continuous states cannot be counted, so regression takes the place of counting: a network learns to predict the next state and the reward from the current state and the torque. Receding-horizon search takes the place of value iteration or iLQR: the agent tries many torque sequences inside the learned model and executes the first torque of the best one. Sutton's Dyna architecture combined a learned model with planning in 1990 (Sutton, 1990), and neural-network models searched in this way control simulated robots from minutes of experience (Nagabandi et al., 2018).

A model lets an agent use computation in place of experience: every real step can be followed by thousands of imagined ones. A search can also start from what a policy proposes and teach its result back to the policy. AlphaZero and MuZero learned to play board games beyond human strength in this way (Silver et al., 2018; Schrittwieser et al., 2020), and search guided by a learned policy is one way language models spend extra computation at test time. In this section we fit a model of Pendulum from one random episode, measure how its errors grow along a plan, plan with it, and turn the search into a better policy. One question stays with us throughout: how far from its data can a model be trusted?

<a id="model-based-learned-models-and-planning" name="model-based-learned-models-and-planning"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="model-based-learned-models-and-planning-1" name="model-based-learned-models-and-planning-1"></a>

```python
import gymnasium as gym
```

<a id="model-based-learned-models-and-planning-2" name="model-based-learned-models-and-planning-2"></a>

```python
torch.set_num_threads(1)
```

### A Dynamics Model from Data <a id="a-dynamics-model-from-data" name="a-dynamics-model-from-data"></a>

#### Regression in Place of Counting <a id="regression-in-place-of-counting" name="regression-in-place-of-counting"></a>

Pendulum (`Pendulum-v1`) is the continuous-control benchmark introduced with known physics in [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) and tackled model-free in [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl) and [Section 15.5](#sec_sac). A pendulum hangs from a motorized pivot; the state is $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$, where $\vartheta$ is the angle from upright, and the action is a torque $a \in [-2, 2]$. Each step gives the reward $-(\vartheta^2 + 0.1\\,\dot\vartheta^2 + 0.001\\,a^2)$ with $\vartheta$ wrapped to $[-\pi, \pi]$, and an episode lasts 200 steps. A pendulum hanging still at the bottom loses $\pi^2 \approx 9.9$ per step, about $2{,}000$ per episode; random torques lose about $900$ to $1{,}700$; a controller that swings the pendulum up and balances it crosses the $-200$ bar of [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control) and [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), losing between zero and a few hundred depending on where it starts.

A *model* of the environment predicts what the environment does. We write $\hat f_\phi$ for a network with parameters $\phi$ that maps a state and an action to a predicted next state and reward,

$$(\hat s', \hat r) = \hat f_\phi(s, a).$$

On the lake the model was a table of frequencies, and every entry was estimated only from the visits to its own state-action pair. A network shares its parameters across states, so a transition at one angle also teaches the model about nearby angles. We fit it by least squares on the stored transitions $(s_i, a_i, r_i, s'_i)$,

$$
\min_\phi \sum_i \big\\| \hat f_\phi(s_i, a_i) - (s'_i, r_i) \big\\|^2.
$$

<p align="right">(15.6.1)</p>

<a id="eq_model_least_squares" name="eq_model_least_squares"></a>

The fit asks the model to reproduce the recorded next state and reward of every stored transition. With a table in place of the network, the minimizer at each pair would be the average of the outcomes observed there: the counted model of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), reduced to its mean. Pendulum is deterministic, so the mean outcome is the outcome. A stochastic environment would need a model of the whole distribution of next states, as the counts provided on the lake.

Two choices make the regression easy. The network predicts the change of state $s' - s$ rather than $s'$ itself, because in one step of 0.05 seconds the pendulum moves only a little, and the change is the part worth learning. And every input and target coordinate is standardized to mean zero and variance one over the stored data, because the coordinates live on different scales: the cosine and sine lie in $[-1, 1]$, the angular velocity in $[-8, 8]$, and the reward in about $[-16, 0]$. Without standardization least squares would mostly fit the reward.

The settings for the whole section come first: the torque bound $c = 2$, the depth $n = 25$ of a plan, the number of candidate plans the search tries, the number of Adam steps per fit of the model, the number of seeds, and the seed that fixes the starting states of our test.

<a id="model-based-regression-in-place-of-counting-1" name="model-based-regression-in-place-of-counting-1"></a>

```python
c, horizon, num_cand = 2.0, 25, 500   # torque bound, depth n, candidates
fit_steps, num_seeds, test_seed = 1_000, 5, 1_000
```

Data come from whole episodes. `run_episode` acts in a *vector environment*, gymnasium's container that steps several copies of Pendulum in lockstep, so that one call can run a controller from ten starting states at once. A controller is any function from a batch of observations to a batch of actions, and `random_controller` returns one that draws uniformly random torques. `score` runs a controller for one episode from ten fixed starts, those of environment seeds 1000 to 1009, and returns the mean return; it is the test for every controller in this section. The transitions go into a `d2l.ReplayBufferC`, the replay buffer of [Section 15.5](#sec_sac) with a floating-point action column. Here it serves only as a store of arrays; we never sample batches from it.

<a id="model-based-regression-in-place-of-counting-2" name="model-based-regression-in-place-of-counting-2"></a>

```python
def run_episode(envs, controller, buffer=None, seed=None, num_steps=200):
    """One episode in every environment of a vector env, acting by
    controller(obs) -> actions. Returns the returns; records transitions."""
    obs, total = envs.reset(seed=seed)[0], 0.0
    for _ in range(num_steps):
        act = controller(obs)
        next_obs, rew, term, _, _ = envs.step(act)
        for i in range(envs.num_envs if buffer is not None else 0):
            buffer.add(obs[i], act[i], rew[i], next_obs[i], float(term[i]))
        obs, total = next_obs, total + rew
    return total

def random_controller(rng, scale=c):
    """Uniformly random torques: the data of the first episode."""
    return lambda obs: rng.uniform(-scale, scale, (len(obs), 1)).astype(
        np.float32)

def score(controller, num_starts=10, seed=test_seed):
    """Mean return of a controller over ten fixed Pendulum starts."""
    envs = gym.make_vec('Pendulum-v1', num_envs=num_starts,
                        vectorization_mode='sync')
    return run_episode(envs, controller, seed=seed).mean()
```

`model_data` turns the stored transitions into the inputs $(s, a)$ and targets $(s' - s, r)$ of the regression, with their means and standard deviations.

<a id="model-based-regression-in-place-of-counting-5" name="model-based-regression-in-place-of-counting-5"></a>

```python
def model_data(buffer):
    """Inputs (s, a) and targets (s' - s, r) of the stored transitions,
    with their means and standard deviations."""
    n = buffer.size
    x = np.concatenate([buffer.obs[:n], buffer.act[:n]], -1)
    y = np.concatenate([buffer.next_obs[:n] - buffer.obs[:n],
                        buffer.rew[:n, None]], -1)
    return x, y, (x.mean(0), x.std(0) + 1e-6, y.mean(0), y.std(0) + 1e-6)
```

`DynamicsModel` is a multilayer perceptron with two hidden layers of 64 units and the smooth SiLU activation ([Section 4.1](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp)). It holds the standardization statistics as part of its state, beside its parameters; its forward pass standardizes the input, undoes the standardization of the output, and adds the predicted change to the state. `fit_model` recomputes the statistics from all stored data, then takes Adam steps on minibatches of 256 transitions. Its optimizer is created once with the model, in `make_model`, so each later fit continues from the previous parameters instead of starting over.

<a id="model-based-regression-in-place-of-counting-3" name="model-based-regression-in-place-of-counting-3"></a>

```python
class DynamicsModel(nn.Module):
    """(s', r) from (s, a): an MLP that maps standardized inputs to the
    standardized change of state and reward."""
    def __init__(self, obs_dim=3, act_dim=1, hidden=64):
        super().__init__()
        d_in, d_out = obs_dim + act_dim, obs_dim + 1
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, d_out))
        self.register_buffer('mu_x', torch.zeros(d_in))   # standardization
        self.register_buffer('sd_x', torch.ones(d_in))
        self.register_buffer('mu_y', torch.zeros(d_out))
        self.register_buffer('sd_y', torch.ones(d_out))

    def forward(self, obs, act):
        x = (torch.cat([obs, act], -1) - self.mu_x) / self.sd_x
        y = self.net(x) * self.sd_y + self.mu_y   # (s' - s, r) in data units
        return obs + y[..., :-1], y[..., -1]

def make_model(seed, lr=1e-3):
    torch.manual_seed(seed)
    model = DynamicsModel()
    return model, torch.optim.Adam(model.parameters(), lr=lr)

def fit_model(model, opt, buffer, rng, num_steps=fit_steps, batch_size=256):
    """Least squares on all stored transitions, in standardized units."""
    x, y, stats = model_data(buffer)
    model.mu_x, model.sd_x, model.mu_y, model.sd_y = map(torch.as_tensor,
                                                         stats)
    mu_x, sd_x, mu_y, sd_y = stats
    x = torch.as_tensor((x - mu_x) / sd_x)
    y = torch.as_tensor((y - mu_y) / sd_y)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(x), size=batch_size))
        loss = ((model.net(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

We collect one episode of random torques from seed 0 and fit the model to its 200 transitions:

<a id="model-based-regression-in-place-of-counting-4" name="model-based-regression-in-place-of-counting-4"></a>

```python
env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
rng = np.random.default_rng(0)
buffer = d2l.ReplayBufferC(200, 3, 1)
print(f'return of the random episode: '
      f'{run_episode(env, random_controller(rng), buffer, seed=0)[0]:.0f}')
model, opt = make_model(0)
print(f'final minibatch loss (standardized units): '
      f'{fit_model(model, opt, buffer, rng):.4f}')
```

The random episode loses about a thousand, and the loss at the end of the fit is a small fraction of the targets' variance, which is one in standardized units.

#### One Step by Hand <a id="one-step-by-hand" name="one-step-by-hand"></a>

A small training loss does not tell us what the model predicts. We look at one transition of the episode in the units of the problem. `rollout_model` feeds a state and a sequence of actions through the model, each predicted state becoming the input of the next step; with a single action it is one prediction.

<a id="model-based-one-step-by-hand-1" name="model-based-one-step-by-hand-1"></a>

```python
@torch.inference_mode()
def rollout_model(model, obs, actions):
    """Open-loop rollout in the model: obs (..., 3) and actions (..., n, 1)
    give the predicted states (..., n, 3) and rewards (..., n), numpy in
    and out."""
    s, actions = torch.as_tensor(obs), torch.as_tensor(actions)
    states, rewards = [], []
    for t in range(actions.shape[-2]):
        s, r = model(s, actions[..., t, :])
        states.append(s)
        rewards.append(r)
    return torch.stack(states, -2).numpy(), torch.stack(rewards, -1).numpy()
```

<a id="model-based-one-step-by-hand-2" name="model-based-one-step-by-hand-2"></a>

```python
def angle(s):
    """Angle from upright in degrees, from states (cos, sin, velocity)."""
    return np.degrees(np.arctan2(s[..., 1], s[..., 0]))

i = 100
pred, r_hat = rollout_model(model, buffer.obs[i], buffer.act[i][None])
print('s       ', buffer.obs[i].round(4), f'a = {buffer.act[i, 0]:.4f}')
print("true s' ", buffer.next_obs[i].round(4), f'r = {buffer.rew[i]:.4f}')
print("model s'", pred[0].round(4), f'r = {r_hat[0]:.4f}')
print(f'angle error {abs(angle(pred[0]) - angle(buffer.next_obs[i])):.3f} '
      f'degrees')
```

At step 100 the pendulum is at $\vartheta = \mathrm{atan2}(-0.3394, -0.9407) = -2.795$ radians, about $160$ degrees from upright, and it swings at $5.69$ radians per second while the torque is nearly zero. The reward is $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$, as printed. In the 0.05 seconds of one step the angle moves to $\mathrm{atan2}(-0.5789, -0.8154) = -144.6$ degrees, about $5.6 \times 0.05 = 0.28$ radians or 16 degrees, and the model predicts this move to within a fraction of a degree. Its reward is off by less than three tenths. One step is easy: it is a small correction of a state the model has just been shown.

#### Compounding Error <a id="compounding-error" name="compounding-error"></a>

A plan needs more than one step. To score a sequence of torques the model must predict 25 steps ahead, and from the second step on its input is its own previous prediction. The model was trained only on true states, never on its own slightly wrong ones, so an error at one step changes the input of the next: a small error in the angle changes the torque that gravity exerts, which changes the velocity, which changes the angle further. We measure this with *open-loop* rollouts, which follow the actions recorded in an episode while the model predicts the states, and we compare the predicted angle after $k$ steps with the recorded one.

`kstep_error` starts a rollout at every step of an episode that leaves 25 steps before the end, and reports the root-mean-square error of the angle after $k = 1, 5, 10, 25$ steps, wrapped so that $+179$ and $-179$ degrees are two degrees apart.

<a id="model-based-compounding-error-1" name="model-based-compounding-error-1"></a>

```python
def kstep_error(model, buffer, first=0, ks=(1, 5, 10, 25), T=200):
    """RMS angle error (degrees) of open-loop model rollouts along the
    recorded actions, from every step of the stored T-step episodes (rows
    first onward) that leaves max(ks) steps before the episode ends."""
    n = max(ks)
    ep = lambda x: x[first:buffer.size].reshape(-1, T, *x.shape[1:])
    obs, act, nxt = ep(buffer.obs), ep(buffer.act), ep(buffer.next_obs)
    windows = lambda x: np.stack([x[:, t:t + n]
                                  for t in range(T - n + 1)], 1)
    pred = rollout_model(model, obs[:, :T - n + 1], windows(act))[0]
    d = np.radians(angle(pred) - angle(windows(nxt)))
    d = np.arctan2(np.sin(d), np.cos(d))         # wrapped to (-pi, pi]
    return [np.degrees(np.sqrt(np.mean(d[..., k - 1] ** 2))) for k in ks]
```

For each of five seeds we fit a model to one random episode and test it on a second random episode from the same seed:

<a id="model-based-compounding-error-2" name="model-based-compounding-error-2"></a>

```python
models = []
print('seed   k=1    k=5   k=10   k=25   (degrees, held-out random episode)')
for seed in range(num_seeds):
    rng = np.random.default_rng(seed)
    train, test = d2l.ReplayBufferC(200, 3, 1), d2l.ReplayBufferC(200, 3, 1)
    run_episode(env, random_controller(rng), train, seed=seed)
    run_episode(env, random_controller(rng), test)
    m, o = make_model(seed)
    fit_model(m, o, train, rng)
    models.append((m, test))
    errors = kstep_error(m, test)
    print(f'{seed:4d} ' + ' '.join(f'{e:6.2f}' for e in errors))
```

On every seed the error after ten steps is several times the error after one step, and after one step it is a fraction of a degree on most seeds. After 25 steps the error depends on the seed, but on these held-out episodes it stays below about 20 degrees: under random torques the pendulum keeps swinging near the bottom, where the training episode went too. We return to this proviso after the planner has taken the pendulum elsewhere.

The depth of a plan is a dial like the $n$ of the $n$-step returns in [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic). A deeper plan sees further consequences of a torque; a swing-up takes a few dozen steps, and a plan that ends before the pendulum rises cannot tell a good pumping sequence from a bad one. But each further step adds the model's error to the prediction. We use $n = 25$ steps, 1.25 seconds, and exercise [Depth of the plan](#ex_model-based-horizon) moves the dial.

### Planning in the Model <a id="planning-in-the-model" name="planning-in-the-model"></a>

#### Random Shooting <a id="random-shooting" name="random-shooting"></a>

Inside the model, trying a sequence of torques costs a few matrix multiplications and no real step. The simplest search uses this directly. Suppose the pendulum hangs still at the bottom. We draw five random sequences of 25 torques, roll each out in the model fitted above, and add up its predicted rewards:

<a id="model-based-random-shooting-1" name="model-based-random-shooting-1"></a>

```python
rng = np.random.default_rng(0)
s = np.array([[-1.0, 0.0, 0.0]], np.float32)      # hanging down, at rest
A = rng.uniform(-c, c, (1, 5, horizon, 1)).astype(np.float32)
_, r_hat = rollout_model(model, np.repeat(s[:, None], 5, axis=1), A)
real = gym.make('Pendulum-v1').unwrapped         # the same sequences, for real
for a, ret in zip(A[0], r_hat[0].sum(-1)):
    real.reset()
    real.state = np.array([np.pi, 0.0])          # angle, velocity
    true = sum(real.step(a_t)[1] for a_t in a)
    print(f'first actions {a[:3, 0].round(2)}  predicted {ret:7.1f}  '
          f'true {true:7.1f}')
```

Hanging still for 25 steps would lose about $25 \times 9.9 \approx 247$, and the five predictions lie well above that and within a few points of each other. The last column replays the same five sequences in the real environment from the same state. They lose between 223 and 242: rocking the pendulum a little away from the bottom saves between 5 and 24 points against hanging still, not the 60 to 80 points the model predicts. The model is too optimistic by 40 to 70 points on every sequence. The likely cause is coverage. In the random episode the pendulum swept through the bottom fast, so the model never saw it hanging nearly still there, and its rewards for that state are too high. Even so, the sequence with the highest predicted return is also the best of the five in the real environment, and choosing among candidates needs only their ranking, not their values. Of the five we would pick that sequence and apply its first torque. How far the model can be trusted is already the question in this smallest case: here its values are wrong, and its choice is right.

That is *random shooting*: draw many candidate sequences $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$, predict their returns

$$\hat G^{(j)} = \sum_{t=0}^{n-1} \hat r_t^{(j)},$$

where $\hat r_t^{(j)}$ is the model's reward for step $t$ of candidate $j$, and keep the best. The sum is undiscounted, since over 25 steps with $\gamma = 0.99$ a discount would change the weights by about a fifth at most. Only the first torque of the best sequence is executed. At the next step the agent observes the real state and plans again from there. This is the receding-horizon *model-predictive control* (MPC) of [Section 14.6](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_optimal_control), which planned with the pendulum's known equations of motion; here the search runs inside the learned model $\hat f_\phi$. Replanning at every step keeps the model's errors from accumulating along the executed trajectory, because the next real observation replaces the prediction before its errors can compound; the errors over the later steps of a plan still shape which first torque wins.

`plan` carries this out for a batch of $B$ states at once. It perturbs a given plan for each state with Gaussian noise into 500 candidates, keeps the given plan itself as one of them, clips the torques to $[-c, c]$, rolls all candidates out with `rollout_model`, and returns each state's best sequence with its predicted return. Because the given plan is one of the candidates, the returned plan never has a lower predicted return than the plan it started from. One action costs $500 \times 25 = 12{,}500$ evaluations of the model.

<a id="model-based-random-shooting-2" name="model-based-random-shooting-2"></a>

```python
def plan(model, obs, init, rng, noise=c, num_cand=num_cand, scale=c):
    """Random shooting around a plan for each of B states: obs (B, 3), init
    (B, n, 1). Each plan is perturbed into num_cand candidates (the plan
    itself is one), all are rolled out in the model, and the candidate with
    the highest predicted return is returned with that return."""
    B = len(obs)
    A = init[:, None] + noise * rng.standard_normal(
        (B, num_cand) + init.shape[1:], dtype=np.float32)
    A[:, 0] = init
    A = np.clip(A, -scale, scale)
    s = np.repeat(obs[:, None], num_cand, axis=1)          # (B, num_cand, 3)
    ret = rollout_model(model, s, A)[1].sum(-1)            # (B, num_cand)
    best = ret.argmax(1)
    return A[np.arange(B), best], ret[np.arange(B), best]
```

#### Warm Starts <a id="warm-starts" name="warm-starts"></a>

Which plan should the search start from? Without any knowledge it would draw fresh random sequences at every step. That throws away the plan found one step earlier, which was presumably good, and forces the search to find a swing-up among 500 random sequences again at every step. Consecutive torques then come from unrelated plans. A *warm start* reuses the previous plan: its first torque has just been executed, so the remaining 24 are shifted forward by one step, a zero torque is appended, and the search perturbs this shifted plan. A good plan is then found once and refined from step to step. [Figure: Planning in a learned model by random shooting with a warm start](#fig_rl_model_planning) shows one step of this search.

![Planning in a learned model by random shooting with a warm start. (a) At state $s_t$, candidate action sequences drawn around the previous plan shifted by one step (dashed) are rolled out through $\hat f_\phi$ for 25 steps and scored by the sum of predicted rewards (numbers at the right); only the first action of the best sequence (blue) is executed. (b) The real next state differs a little from the predicted one (open circle), and the planner starts again from it, around the best plan of (a) shifted by one step. (c) The model's open-loop error grows with the horizon, one reason to replan at every step. The vertical axis and the scores come from a schematic one-dimensional model, not from Pendulum; a score adds the rewards of every step, including speed and torque costs, so the sequence that ends nearest upright need not score best.](img/mdl-rl-model-planning.svg)

<a id="fig_rl_model_planning" name="fig_rl_model_planning"></a>

`mpc` builds such a controller from a model. The plans live in the controller's closure, one per environment, created at its first call; the perturbation has standard deviation equal to the torque bound, $c = 2$. In separate runs with five seeds, scored on another set of ten starts, we compared it with a planner that draws 500 fresh, uniformly random sequences at every step. After 600 real steps the warm-started planner scored between about $-115$ and $-155$ on every run, and the fresh planner between about $-165$ and $-555$; after 1,000 real steps the fresh planner was still 40 to 110 points worse on every seed.

<a id="model-based-warm-starts" name="model-based-warm-starts"></a>

```python
def mpc(model, rng, horizon=horizon, noise=c):
    """Model-predictive control: at every step plan in the model, starting
    from the previous plan shifted by one step, and execute its first
    action."""
    plans = None
    def controller(obs):
        nonlocal plans
        if plans is None:
            plans = np.zeros((len(obs), horizon, 1), np.float32)
        shifted = np.concatenate([plans[:, 1:], np.zeros_like(plans[:, :1])],
                                 1)
        plans = plan(model, obs, shifted, rng, noise)[0]
        return plans[:, 0]
    return controller
```

#### Swing-Up from a Few Episodes <a id="swing-up-from-a-few-episodes" name="swing-up-from-a-few-episodes"></a>

How many real steps does the planner need? `mpc_run` starts with one random episode. Then, three times, it refits the model on all data so far, scores the planner on the ten test starts, and runs one episode with the planner to collect more data; a last refit and score follow. The scores therefore measure the planner built from 200, 400, 600 and 800 real steps.

<a id="model-based-swing-up-from-a-few-episodes-1" name="model-based-swing-up-from-a-few-episodes-1"></a>

```python
def mpc_run(seed, num_rounds=3):
    """One random episode, then rounds of: refit the model on all data,
    score the planner on the ten test starts, collect one MPC episode."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    scores = []
    for r in range(num_rounds + 1):
        fit_model(model, opt, buffer, rng)
        scores.append(score(mpc(model, rng)))
        if r < num_rounds:
            run_episode(env, mpc(model, rng), buffer)
    return scores, buffer
```

The printout shows the returns of the four collected episodes and the four scores, for five seeds:

<a id="model-based-swing-up-from-a-few-episodes-2" name="model-based-swing-up-from-a-few-episodes-2"></a>

```python
runs = [mpc_run(seed) for seed in range(num_seeds)]
print('seed  episode returns: random, MPC x 3 |'
      '  test score at 200/400/600/800 steps')
for seed, (scores, buf) in enumerate(runs):
    rets = buf.rew[:buf.size].reshape(-1, 200).sum(1)
    print(f'{seed:4d} ' + ''.join(f'{r:7.0f}' for r in rets) + '  | '
          + ''.join(f'{s:7.0f}' for s in scores))
```

What is a good score? From the ten test starts, a controller that swings up and balances loses close to nothing from the start nearest the top and about 250 to 320 from each of the five starts near the bottom, about 170 on average. The soft actor-critic of [Section 15.5](#sec_sac), its greedy actor scored the same way after every episode, settles near $-170$ and first reaches $-200$ after about 5,000 to 7,500 steps at one update per step.

After 600 real steps, three episodes, the planner scores between about $-165$ and $-215$ on every run, close to that level, and after 800 steps between about $-170$ and $-195$. It first reaches $-200$ after 200 to 800 real steps, and by 600 on most runs. On three of the five seeds the model of the random episode alone already gives a planner that scores between about $-175$ and $-340$, far from the random policy's $-1{,}000$ and below. On the other two, seeds 3 and 4, the first planner fails, with a score near $-1{,}500$; its first one or two episodes fail as well, and after 600 real steps the same planner succeeds.

#### Coverage <a id="coverage" name="coverage"></a>

The two slow seeds are the two whose random episode lost the most, about $1{,}500$ and $1{,}700$: the random torques never lifted the pendulum above the horizontal. We take the model fitted to that one random episode for each seed, as in the error table above, and test it along the planner's own episodes instead of a second random one:

<a id="model-based-coverage" name="model-based-coverage"></a>

```python
print('seed   k=1    k=5   k=10   k=25   (degrees, the planner\'s episodes)')
for seed, ((m, _), (_, buf)) in enumerate(zip(models, runs)):
    errors = kstep_error(m, buf, first=200)      # skip the random episode
    print(f'{seed:4d} ' + ' '.join(f'{e:6.1f}' for e in errors))
```

On seeds 0 to 2 the errors along the planner's episodes start as small as on random data, a fraction of a degree after one step, and grow to tens of degrees after 25 steps. These episodes spend most of their time near the upright position, where the pendulum is unstable and a small error in the predicted angle decides on which side it falls. On seeds 3 and 4 the error is several degrees after a single step and tens of degrees after five. The model is accurate where its data went and wrong elsewhere. On the lake, a pair that had never been tried looked worthless to the counted model; here the network extrapolates into the upper half circle it has never seen, and its extrapolation is wrong. The planner's failed attempts are what repair it: an attempt to swing up, even a failed one, carries the pendulum higher than random torques did and records what happens there. On the next refit the model has data from those states, and the plan built on it works. The planner explores without any explicit exploration rule, because it goes where the model promises reward and the model is corrected wherever it was wrong.

#### The Cost of a Real Step <a id="the-cost-of-a-real-step" name="the-cost-of-a-real-step"></a>

The planner first reaches $-200$ after 200 to 800 real steps. On the same score, the mean over the ten test starts, soft actor-critic first reaches $-200$ after about 5,000 to 7,500 real steps at one gradient step per environment step, and after about 1,600 to 4,000 at ten gradient steps per environment step. These are runs of the code of [Section 15.5](#sec_sac), with its learned temperature, five seeds per setting, and the counts include its first thousand steps of random warm-up. On the axis of environment steps the planner needs about ten times fewer than the first and a few times fewer than the second.

The other axis is computation. Every action of the planner is a search: 12,500 evaluations of the model, a few milliseconds on one CPU core for this small network, and every episode adds a refit of a thousand Adam steps. Soft actor-critic takes one or ten gradient steps of three small networks per real step, and acting needs only one forward pass of its actor. A real robot must also finish the search within its control period, here 0.05 seconds. The model does not make learning free. It moves the cost from experience, which is scarce on a robot, to computation, which is scarce on the robot's controller.

### Search as Policy Improvement <a id="search-as-policy-improvement" name="search-as-policy-improvement"></a>

#### Search Seeded by the Actor <a id="search-seeded-by-the-actor" name="search-seeded-by-the-actor"></a>

The planner has no policy. Every action requires a full search, and nothing it finds is remembered except through the model and the shifted plan of the last step. A policy network would act with one forward pass and generalize across states, but it must be trained, and [Section 15.5](#sec_sac) needed thousands of steps to train one through a critic. Can the search train the policy instead?

Start the search from the policy's own plan. Let the actor be a network that maps a state to a torque, $\bar a_\theta(s)$. In the model, the actor's plan from state $s$ is the sequence of torques it chooses along its own predicted trajectory: $a_0 = \bar a_\theta(s)$, $\hat s_1$ from $\hat f_\phi(s, a_0)$, $a_1 = \bar a_\theta(\hat s_1)$, and so on for $n$ steps. `actor_plan` computes it for a batch of states. `improve` hands this plan to `plan` in place of the shifted previous plan, with the same 500 candidates and the same perturbation, and returns the first torque of the best candidate.

<a id="model-based-search-seeded-by-the-actor" name="model-based-search-seeded-by-the-actor"></a>

```python
def actor_plan(model, actor, obs, horizon=horizon):
    """The actor's own deterministic plan for each state, imagined in the
    model: (B, n, 1)."""
    acts = []
    for _ in range(horizon):
        acts.append(actor.act_greedy(obs))
        obs = rollout_model(model, obs, acts[-1][:, None])[0][:, 0]
    return np.stack(acts, 1)

def improve(model, actor, obs, rng, noise=c):
    """Search seeded by the actor: the best first action for each state."""
    return plan(model, obs, actor_plan(model, actor, obs), rng, noise)[0][:, 0]
```

Since the actor's own plan is one of the candidates, the search returns an action whose plan has a predicted return at least as high as the actor's plan. Under the model and over $n$ steps, search seeded by a policy is never worse than the policy. This is the greedy step of policy iteration in [Policy Iteration and Generalized Policy Iteration](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#subsec_vi_policy_iteration), which chose at every state an action at least as good as the current policy's, judged by the policy's own values; here the judge is the model's prediction over the next 25 steps. The guarantee holds only inside the model and only over the horizon. A wrong model can certify a worse action, and a plan that ends after 25 steps cannot value what happens later.

#### Distillation into the Actor <a id="distillation-into-the-actor" name="distillation-into-the-actor"></a>

If the search improves on the actor, we can train the actor to imitate the search. This is the behavior cloning of [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) with the search as the expert: label states with `improve` and regress the actor's torque onto the labels with a squared error, since the torque is continuous. The actor is `d2l.SquashedGaussianPolicy` from [Section 15.5](#sec_sac), a two-layer network whose Gaussian mean is squashed by $c \tanh$ into the torque range; we train only its squashed mean $\bar a_\theta(s) = c \tanh \mu_\theta(s)$, with $\mu_\theta$ the Gaussian mean as there, which is what its `act_greedy` returns. `make_actor` builds the actor with its Adam optimizer, and `distill` takes 1,000 Adam steps of this regression.

<a id="model-based-distillation-into-the-actor-1" name="model-based-distillation-into-the-actor-1"></a>

```python
def make_actor(seed, lr=1e-3):
    actor = d2l.SquashedGaussianPolicy(3, 1, scale=c, seed=seed)
    return actor, torch.optim.Adam(actor.parameters(), lr=lr)

def distill(actor, opt, obs, labels, rng, num_steps=1_000, batch_size=256):
    """Regress the actor's mean action, scale * tanh(mean), onto labels."""
    obs, labels = torch.as_tensor(obs), torch.as_tensor(labels)
    for _ in range(num_steps):
        i = torch.as_tensor(rng.integers(len(obs), size=batch_size))
        a = actor.scale * torch.tanh(actor.policy(obs[i])[0])
        loss = ((a - labels[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
```

Each round of `search_and_distill` ([Figure: One round of search and distillation](#fig_rl_search_distill)) refits the model, labels 200 stored states drawn at random with the search, distills these labels into the actor, and collects one real episode acting with search. Only the current round's labels train the actor; the labels of earlier rounds are not kept. Acting with search makes each episode as good as the current model and actor allow, so the data reach the states a good controller visits. With a network that also predicts the value of each state, a tree search over discrete moves, and a buffer that keeps the search's targets over many games, this loop of acting with search, labeling and distilling is the loop of AlphaZero.

![One round of search and distillation. The model is refit on all stored transitions; the search, seeded by the actor, labels 200 stored states; the actor is regressed onto these labels; and one real episode, collected by acting with the search, supplies new transitions for the next round.](img/mdl-rl-search-distill.svg)

<a id="fig_rl_search_distill" name="fig_rl_search_distill"></a>

The loop records per round the return of the episode collected with search and the score of the actor alone, acting with no search at all; at the end it scores acting with search on the ten starts. The two curves measure different things. The first is one training episode per round, from wherever that episode happens to start, so it moves with the start state as much as with the agent; a single hard start shows up as a dip. The second is the mean over the ten test starts, the score used everywhere else in this section.

<a id="model-based-distillation-into-the-actor-2" name="model-based-distillation-into-the-actor-2"></a>

```python
def search_and_distill(seed, num_rounds=8, num_labels=200):
    """One random episode, then rounds of: refit the model, label stored
    states with the search, regress the actor onto the labels, collect one
    episode acting with search. Returns per round the collected return and
    the actor's score alone, and the final score acting with search."""
    env = gym.make_vec('Pendulum-v1', num_envs=1, vectorization_mode='sync')
    rng, (model, opt) = np.random.default_rng(seed), make_model(seed)
    actor, actor_opt = make_actor(seed)
    buffer = d2l.ReplayBufferC(200 * (num_rounds + 1), 3, 1)
    run_episode(env, random_controller(rng), buffer, seed=seed)
    search = lambda obs: improve(model, actor, obs, rng)
    rounds = []
    for _ in range(num_rounds):
        fit_model(model, opt, buffer, rng)
        obs = buffer.obs[rng.choice(buffer.size, num_labels, replace=False)]
        distill(actor, actor_opt, obs, search(obs), rng)
        rounds.append([run_episode(env, search, buffer)[0],
                       score(actor.act_greedy)])
    return np.array(rounds), score(search)
```

Eight rounds start from one random episode, so the actor of round $r$ has seen $200 r$ real steps. We run three seeds and plot the median with the range over seeds:

<a id="model-based-distillation-into-the-actor-3" name="model-based-distillation-into-the-actor-3"></a>

```python
results = [search_and_distill(seed) for seed in range(3)]
rounds = np.array([r for r, _ in results])
d2l.plot_curves({'episode acting with search': rounds[:, :, 0],
                 'actor alone, ten starts': rounds[:, :, 1]},
                'real environment steps', 'return',
                x=200 * np.arange(1, 9), reference=-200)
print('final score on the ten starts, acting with search:',
      ' '.join(f'{s:.0f}' for _, s in results))
```

#### Rounds of Search and Distillation <a id="rounds-of-search-and-distillation" name="rounds-of-search-and-distillation"></a>

Acting with search, the agent swings the pendulum up within two or three rounds on each of the three runs shown, and after eight rounds it scores between about $-185$ and $-245$ on the ten starts, close to the warm-started planner above on most runs. The actor alone improves on every run, from between about $-900$ and $-1{,}600$ after the first round to between about $-190$ and $-1{,}100$ after the eighth, and its score can drop by hundreds from one round to the next. The network has learned part of what the search knows; acting on its own, it falls short.

These runs do not show why it falls short, and three causes are candidates. The first is the distribution shift that [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) measured on the lake. The labels are drawn from the stored states, and apart from the random episode these are states the search visited. An actor that imitates the search imperfectly drifts, when it acts alone, into states with few labels, and its errors compound there. DAgger ([Dataset Aggregation](20_chapter_reinforcement-learning-02-exploration.md#subsec_il_dagger)) repaired this on the lake by labeling the learner's own states. The second is the size of the training set: each round trains the actor on 200 fresh labels and discards the earlier ones, while DAgger aggregates its labels over all rounds and AlphaZero keeps its search targets in a buffer. The third is the labels themselves: each is the first torque of the best of 500 random candidates, a noisy target. Exercise [Labels on the actor's own states](#ex_model-based-dagger) separates the first two causes. AlphaZero also searches at test time, so its network only has to make the search's starting point good. The search and the network then improve each other: a better actor seeds a better search, and a better search teaches the actor.

#### Imagined Transitions as Data <a id="imagined-transitions-as-data" name="imagined-transitions-as-data"></a>

A model can also feed a learner that has no planner. Dyna (Sutton, 1990) interleaves real steps with updates on transitions sampled from the model, and model-based policy optimization (MBPO) (Janner et al., 2019) does this for soft actor-critic: every few hundred steps it refits the model, rolls the current actor out in the model for a few steps from states in the replay buffer, and fills most of each training batch with these imagined transitions ([Figure: Branched rollouts, drawn schematically](#fig_rl_branched_rollouts)). The imagined data are as plentiful as computation allows. The model's errors, however, enter the critic's targets, and short rollouts are how MBPO limits the compounding error measured above.

![Branched rollouts, drawn schematically. Short imagined rollouts (orange, dashed), here of three model steps each, start from real states in the replay buffer (blue), so the model's error, the shaded band, compounds over only a few steps. One long imagined rollout from the first state (gray, dotted) drifts away from the data.](img/mdl-rl-branched-rollouts.svg)

<a id="fig_rl_branched_rollouts" name="fig_rl_branched_rollouts"></a>

Does this reduce the real steps on Pendulum? We ran soft actor-critic with its temperature fixed at 0.2, ten gradient steps per environment step, and batches made of 5% real and 95% imagined transitions from three-step rollouts, refitting the model every 250 steps. Over five seeds its greedy actor first scored $-200$ or better after 1,500 to 3,000 steps; without the model, at the same ten updates per step, it took 1,500 to 2,500. These runs used another set of ten fixed starts, from which a good controller loses less than from ours, so they reach $-200$ sooner than the runs quoted above. At a matched update ratio the imagined transitions did not reduce the real steps. Much of what MBPO gains over soft actor-critic at one update per step can come from the extra updates per real step, which replay supplies without a model; a model-free learner with a high update ratio and an ensemble of critics to control the overestimation that such ratios cause matched MBPO's sample efficiency (Chen et al., 2021). Exercise [Imagined transitions for soft actor-critic](#ex_model-based-dyna) repeats the comparison. A model helps most where this section used it: to look ahead before acting and to turn the search into a policy. Ensembles of models that know where they are uncertain, models of a learned latent state, and searches that end in a learned value carry these ideas further; [Further Reading](#sec_deep_rl-further-reading) describes them.

We can now fit a model of the dynamics from a few hundred steps, plan through it, and teach a policy what the search finds. Every step trusted the model only where its own episodes had gone and only for 25 steps, and it could test that trust by acting and refitting. [Section 15.7](#sec_offline) takes away the acting: the data are a fixed log, and nothing that a model or a value function promises beyond that log can be checked.

### Summary <a id="summary-6" name="summary-6"></a>

A transition records how the environment moves, and a network fitted to transitions by least squares, $\hat f_\phi(s, a) \to (\hat s', \hat r)$, extends the counted model of the lake to continuous states. Its one-step errors are small, but they compound along a rollout, and they are large wherever the data never went. Model-predictive control searches torque sequences in the model, executes the first torque and plans again at the next step; with a warm start, a planner built from one to three episodes swings the pendulum up after a few hundred real steps, where soft actor-critic needed thousands, and each of its actions needs thousands of model evaluations. A search seeded by a policy never predicts a lower return than the policy, so it improves the policy, and regressing the actor onto the search's actions transfers part of that improvement; acting alone, the actor lags behind. Its labels lie mostly on the search's states, are few per round, and are noisy, and these runs do not say which of the three matters most. Imagined transitions as training data did not reduce the real steps of soft actor-critic at a matched number of updates per step.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_model-based-horizon" name="ex_model-based-horizon"></a>[code] **Depth of the plan.** The planner looks $n = 25$ steps ahead.
    1. Before running anything, use the two error tables of this section to
       predict what happens to the test score with $n = 10$ and with
       $n = 50$, keeping 500 candidates.
    1. Run `mpc_run` with both depths for three seeds and compare the scores
       after 600 real steps with those for $n = 25$.
    1. A swing-up from the bottom takes a few dozen steps of pumping. Explain
       the result for $n = 10$ by what its predicted returns can and cannot
       distinguish, and the result for $n = 50$ by the error tables. How does
       the cost of one action change with $n$?

1. <a id="ex_model-based-data" name="ex_model-based-data"></a>[code] **How much random data.** Seeds 3 and 4 needed the planner's own
   failed episodes before the model covered the upper half circle.
    1. For both seeds, fit the model to one, two and five random episodes.
       Report the highest point the pendulum reached in the data (the largest
       $\cos\vartheta$) and the 25-step error of each model along the planner's
       episodes, as in the coverage table.
    1. How many random episodes does a planner built from random data alone
       need to swing up from most test starts? Compare with the 600
       steps that the planner's own episodes needed, and explain the
       difference.

1. <a id="ex_model-based-cem" name="ex_model-based-cem"></a>[code] **The cross-entropy method.** The *cross-entropy method*
   (Rubinstein & Kroese, 2004) repeats random shooting several times per
   action and refits the sampling distribution to the best candidates.
    1. Change `plan` so that it runs five rounds: after each, set the mean and
       the standard deviation of every torque of the plan to those of the 50
       best of the 500 candidates, and draw the next 500 from this Gaussian.
    1. Compare the test scores after 600 real steps and the model evaluations
       per action with the warm-started random shooting of this section.
    1. Run the method without the warm start, starting every step from a mean
       of zero torque and a standard deviation of $c$. Does refining within one
       step replace refining across steps?

1. <a id="ex_model-based-ensemble" name="ex_model-based-ensemble"></a>[code] **Disagreement as a trust signal.** ● An ensemble of models can say
   where it does not know (Chua et al., 2018).
    1. For seeds 3 and 4, fit three models with different seeds to the random
       episode. Along the planner's episodes, compare the disagreement of the
       three models (the standard deviation of their predicted angles) with the
       error of their mean prediction after 1, 5 and 25 steps. Does a large
       disagreement predict a large error?
    1. Score each candidate in `plan` by the mean predicted return of the three
       models minus $\kappa$ times the disagreement summed over its steps, for
       $\kappa \in \\{0, 1, 10\\}$. How does the first MPC episode of seeds 3 and
       4 change?
    1. Repeat part b with $-\kappa$, a bonus for disagreement. Which sign suits
       an agent that can still collect data, and which an agent that cannot?

1. <a id="ex_model-based-dagger" name="ex_model-based-dagger"></a>[code] **Labels on the actor's own states.** ● The loop of this section
   collects its episodes acting with search and trains the actor each round
   only on that round's 200 labels.
    1. Keep collecting with search, but aggregate the labels: append each
       round's labeled states and torques to one growing set and distill the
       actor on the whole set. Run five seeds and compare the actor's scores
       per round with those of this section.
    1. Now collect every round's episode with the actor alone,
       `actor.act_greedy`, label states of the actor's episodes with
       `improve`, and aggregate the labels as in part (a). This is DAgger of
       [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation), with the search as the expert. Which of the
       three versions gives the steadier actor, and what does the comparison
       say about the causes named in the text?
    1. On some seeds the DAgger version may never swing the pendulum up.
       Inspect the data of such a run and explain the failure with the
       coverage table of this section. How could the two ways of collecting
       data be combined?

1. <a id="ex_model-based-dyna" name="ex_model-based-dyna"></a>[extended] **Imagined transitions for soft actor-critic.** ●● Model-based
   policy optimization (Janner et al., 2019) trains soft
   actor-critic on transitions imagined by a model.
    1. Copy `train_sac` from [Section 15.5](#sec_sac) into your notebook. After the
       warm-up, every 250 environment steps, refit a `DynamicsModel` on the
       replay buffer and roll the current actor out for three steps in the
       model from 2,000 states drawn from the buffer. Keep the imagined
       transitions of the last four refits in a second `d2l.ReplayBufferC` and
       draw 95% of every batch from it.
    1. With ten updates per environment step, run five seeds for 4,000 steps,
       and score the greedy actor on the ten test starts every 250 steps.
       Run the control arm, the same loop without the model, with the same
       seeds. Report the first step at which each run scores $-200$ or better.
    1. Why must the control arm use the same number of updates per environment
       step? Repeat both arms with one update per step and interpret the
       difference.
    1. Change the rollout length to one step and to ten steps. Which result
       does the error table of this section predict, and what do you observe?

1. <a id="ex_model-based-cartpole" name="ex_model-based-cartpole"></a>[code] **Lookahead with a value.** The planner of this section adds
   rewards over a fixed horizon and ignores what comes after it. With a value
   function the horizon can be one step.
    1. On CartPole, fit a `DynamicsModel` with a four-dimensional state to
       5,000 transitions of random actions; let the pole's angle and the cart's
       position decide termination by CartPole's known rule.
    1. Train the DQN of [Section 15.4](#sec_dqn) for 10,000 steps and act greedily in
       two ways: by $\mathrm{argmax}_a Q(s, a)$, and by the one-step
       lookahead $\mathrm{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$.
       Compare the returns over 20 episodes for five seeds.
    1. Repeat after 40,000 steps of training. When does the lookahead help,
       and when do the model's errors outweigh what it adds?

[Discussions](https://d2l.discourse.group/t/36872)

## Offline Reinforcement Learning <a id="sec_offline" name="sec_offline"></a>

Every method in this chapter so far could try things out. When Q-learning overestimated an action, the agent eventually took it, saw what happened, and corrected its table; the planner of [Section 15.6](#sec_model_based) trusted its learned model only near the states its own episodes had visited, and gathered more episodes when it needed them. Now suppose there are no more episodes. A hospital has years of treatment records but will not experiment on its patients. A company has the logs of the recommender it deployed last year. A robotics lab has hours of teleoperated demonstrations. Can a policy be learned from such a fixed record alone, and how good can it be?

The record was collected by some *behavior policy* $\pi_e$, and Q-learning's target does not depend on who chose the action, so we can run Q-learning over the logged transitions. The difficulty comes next. To do better than the behavior policy, the learned policy must prefer actions that the behavior policy took rarely, and those are the actions whose values rest on the fewest samples. The maximum in the target picks the largest estimates, the largest estimates are often the luckiest ones, and no new trial will ever test them. The remedy, called *pessimism*, distrusts an estimate in proportion to how little data it rests on. It is the mirror image of the optimism that drove exploration in [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration).

We work on the slippery lake of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), where the exact optimum is known, so that every value a learned table predicts can be checked against the truth. We first ask which update rules can use another policy's data at all. We then learn from two fixed logs, measure how far the predictions exceed what any policy can earn, and see what pessimism repairs and when it is unnecessary.

<a id="offline-rl-which-data-may-drive-which-update" name="offline-rl-which-data-may-drive-which-update"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="offline-rl-offline-reinforcement-learning-1" name="offline-rl-offline-reinforcement-learning-1"></a>

```python
import gymnasium as gym
```

### Learning from a Fixed Record <a id="learning-from-a-fixed-record" name="learning-from-a-fixed-record"></a>

#### Targets That Can Use Another Policy's Data <a id="targets-that-can-use-another-policy-s-data" name="targets-that-can-use-another-policy-s-data"></a>

The update rules of the last two chapters fall into two families. A policy gradient is an expectation over the current policy's own trajectories, so samples from another policy estimate a different quantity. REINFORCE and actor-critic are therefore *on-policy*, and PPO stretches one batch over a few epochs only by correcting each action's probability with a ratio. The Q-learning target $r + \gamma \max_{a'} \hat{Q}(s', a')$ depends on how the environment responded to $(s, a)$, but not on the policy that chose $a$. A transition collected by an earlier policy, by another agent, or by a fixed log is therefore a valid sample of the same backup, and Q-learning is *off-policy*. [Figure: Three data regimes](#fig_rl_data_rules) shows the three ways of using data side by side.

![Three data regimes. (a) On-policy: each batch comes from the current policy and is stale after the update; PPO's ratios allow a few epochs of reuse. (b) Off-policy: a buffer keeps older transitions, because the Bellman target does not depend on the policy that collected them. (c) Offline: a fixed dataset is swept repeatedly, and no new transition tests the actions the deployed policy chooses.](img/mdl-rl-data-rules.svg)

<a id="fig_rl_data_rules" name="fig_rl_data_rules"></a>

SARSA, the on-policy relative of Q-learning from [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning), bootstraps on the action $a'$ that the behavior policy actually took at $s'$ instead of the best one. We restate its temporal-difference error from [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning):

$$\delta_{\textrm{SARSA}} = r + \gamma\\, Q(s', a') - Q(s, a).$$

<p align="right">(15.7.1)</p>

<a id="eq_sarsa" name="eq_sarsa"></a>

Averaged over $a' \sim \pi_e(\cdot \mid s')$, this target is the Bellman expectation backup of $\pi_e$, so SARSA learns $Q^{\pi_e}$, the values of the policy that collected the data. A log from someone else teaches SARSA only about that someone else. Q-learning learns $Q^\ast$ from any log, and exercise [SARSA and Q-learning on the cliff](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#ex_qlearning-cliff-walking) of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) shows the two side by side on the cliff.

Off-policy does not mean that any data will do. An entry of Q-learning's table is only as good as the transitions behind it, so the pairs that the greedy policy chooses, at every state it reaches, must have been tried, and tried often enough to be estimated. This requirement is called the *coverage condition*. Online, an agent repairs poor coverage by going where its estimates are uncertain. In *offline reinforcement learning* the agent receives a fixed dataset and nothing else (Levine et al., 2020), so the coverage of the log is all there is.

#### Two Logs of the Slippery Lake <a id="two-logs-of-the-slippery-lake" name="two-logs-of-the-slippery-lake"></a>

The slippery lake has 16 cells and 4 actions. Eleven cells are neither a hole nor the goal, so the agent can act in 44 state-action pairs, and every move slides sideways two times in three. The experimenter knows the lake's transition table and reads it into a `d2l.TabularMDP`, the arrays $P(s' \mid s, a)$ and $r(s, a)$ of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp); the learners below never see it. We draw 40 logs of each kind:

<a id="offline-rl-sarsa-one-symbol-the-opposite-rule-1" name="offline-rl-sarsa-one-symbol-the-opposite-rule-1"></a>

```python
gamma, num_datasets = 0.95, 40      # discount; logs of each kind
env = gym.make('FrozenLake-v1', is_slippery=True)
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

Value iteration from [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) on the true model gives the yardstick: no policy can earn more than $V^\ast(s_0)$ from the start cell. `greedy` turns a table of action values into its greedy policy, written as a table of action probabilities, and splits ties evenly, as `d2l.epsilon_greedy` does; a rule that sent every tie to the first action would walk left from every row of zeros. `mdp.policy_value` evaluates such a table exactly, by solving the linear Bellman equations $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter). Every value below that a policy *earns* is computed this way, without rollouts.

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-3" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-3"></a>

```python
V_star = d2l.value_iteration(mdp, num_iters=1000)[-1]
Q_star = mdp.backup(V_star)

def greedy(Q):
    """The greedy policy of Q as a table of probabilities, ties split
    evenly, the rule of d2l.epsilon_greedy."""
    best = Q == Q.max(axis=1, keepdims=True)
    return best / best.sum(axis=1, keepdims=True)

print(f'V*(s0) = {V_star[0]:.3f}')
```

The first kind of log comes from an agent with no competence at all: 500 episodes of uniformly random actions. It tries every action everywhere but rarely reaches the goal. The second comes from a competent but imperfect operator: 100 episodes of $\epsilon$-greedy actions on $Q^\ast$ with $\epsilon = 0.2$, so the operator takes the best action with probability $0.8 + 0.2/4 = 0.85$ and a random one otherwise. We call it the *narrow* log, because it concentrates its samples on the operator's choices. `make_log` collects a log with `d2l.rollout`, which runs a policy for complete episodes and returns the transitions as a `d2l.Batch` with fields `obs`, `act`, `rew`, `next_obs` and `term`; the seed fixes the log. `count` tallies $n(s, a)$, how often the log tried each pair. Each entry of `logs` also carries the behavior's table of action probabilities, so that we can evaluate the behavior itself:

<a id="offline-rl-distribution-shift-measured" name="offline-rl-distribution-shift-measured"></a>

```python
def make_log(env, behavior, num_episodes, seed):
    """A fixed log: complete episodes of behavior(obs, rng), seeded."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    return d2l.rollout(env, behavior, num_episodes, rng)

def count(batch, shape=(16, 4)):
    """n(s, a): how often the log tried each state-action pair."""
    n = np.zeros(shape)
    np.add.at(n, (batch.obs, batch.act), 1)
    return n

def uniform(s, rng):
    return int(rng.integers(4))

def expert_eps(s, rng):          # the operator: epsilon-greedy on Q*, 0.2
    return d2l.epsilon_greedy(Q_star[s], 0.2, rng)

logs = {'uniform': (uniform, np.full((16, 4), 1 / 4), 500),
        'narrow': (expert_eps, 0.8 * greedy(Q_star) + 0.2 / 4, 100)}
live = np.isin(env.unwrapped.desc.flatten(), [b'S', b'F'])  # 11 cells
for name, (behavior, pi_e, num_episodes) in logs.items():
    batch = make_log(env, behavior, num_episodes, seed=0)
    n = count(batch)[live]
    print(f'{name:>7}: {len(batch):,} transitions, {(n > 0).sum()}/{n.size} '
          f'pairs tried, median support {np.median(n):.0f}; '
          f'behavior earns {mdp.policy_value(pi_e)[0]:.3f}')
```

The random agent earns $0.008$ from the start cell, about a twentieth of the optimum $0.180$, but its 500 episodes try every live pair, a typical pair about forty times. The operator earns $0.087$, about half the optimum, from a log half as long. It piles its samples onto its own choices, leaves two pairs untried, and gives a typical pair only eight samples. Coverage and competence pull in opposite directions, and the two logs sit at the two ends.

#### Distribution Shift against the Exact Optimum <a id="distribution-shift-against-the-exact-optimum" name="distribution-shift-against-the-exact-optimum"></a>

Q-learning runs over a log as it runs over an environment. `offline_q_sweeps` shuffles the logged transitions, applies the update of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) with the decaying step $1/(1 + 0.1\\, n)$ of `d2l.q_learning`, where $n$ counts the updates of the pair so far, and repeats this for 200 sweeps:

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-1" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-1"></a>

```python
def offline_q_sweeps(batch, gamma, num_sweeps=200, shape=(16, 4), seed=0):
    """The Q-learning loop of d2l.q_learning, step 1 / (1 + 0.1 n(s, a)),
    swept over the fixed log in a fresh random order each time."""
    Q, visits = np.zeros(shape), np.zeros(shape)
    rng = np.random.default_rng(seed)
    for _ in range(num_sweeps):
        for i in rng.permutation(len(batch)):
            s, a, s2 = batch.obs[i], batch.act[i], batch.next_obs[i]
            visits[s, a] += 1
            Q[s, a] += (batch.rew[i] + gamma * (1 - batch.term[i])
                        * Q[s2].max() - Q[s, a]) / (1 + 0.1 * visits[s, a])
    return Q
```

Every sweep revisits the same transitions, so the table settles at a fixed point that depends on the log alone. Count the log into an estimated model: $\hat{P}(s' \mid s, a)$ is the fraction of the tries of $(s, a)$ that landed in $s'$, and $\hat{r}(s, a)$ their mean reward. The fixed point is the table of optimal action values of this *empirical MDP*, the certainty-equivalent table of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning). `offline_q` computes it directly, by value iteration on the counted model. Its argument `kappa` is a per-pair penalty subtracted inside every backup, which stays zero until we turn to pessimism below. An untried pair has a row of zeros, so it leads nowhere and is worth nothing. The clip at zero, the smallest value any policy can have on this lake because rewards are never negative, keeps the penalty from driving values below it. With a positive `kappa` the function also charges an untried pair an infinite penalty, but the clip returns it to the same floor of zero, so pessimism leaves untried pairs where the naive table already put them:

<a id="offline-rl-distribution-shift-against-the-exact-optimum-1" name="offline-rl-distribution-shift-against-the-exact-optimum-1"></a>

```python
def offline_q(batch, gamma, kappa=0.0, num_iters=500, shape=(16, 4)):
    """Where offline Q-learning with decaying steps converges: value
    iteration on the log's empirical MDP. kappa > 0 subtracts
    kappa / sqrt(n(s, a)) inside every backup, distrusts untried pairs
    entirely, and clips at zero, the floor this environment guarantees."""
    n = count(batch, shape)
    P, r = np.zeros(shape + shape[:1]), np.zeros(shape)
    np.add.at(P, (batch.obs, batch.act, batch.next_obs), 1)
    np.add.at(r, (batch.obs, batch.act), batch.rew)
    m = np.maximum(n, 1)                         # untried: rows of zeros
    mdp_hat = d2l.TabularMDP(P / m[..., None], r / m, gamma)
    penalty = np.where(n > 0, kappa / np.sqrt(m),
                       np.inf if kappa > 0 else 0.0)
    Q = np.zeros(shape)
    for _ in range(num_iters):
        Q = np.maximum(mdp_hat.backup(Q.max(axis=1)) - penalty, 0.0)
    return Q
```

Do the loop and the direct solution agree? We run both on the first uniform log:

<a id="offline-rl-distribution-shift-against-the-exact-optimum-2" name="offline-rl-distribution-shift-against-the-exact-optimum-2"></a>

```python
batch = make_log(env, uniform, 500, seed=0)
Q_loop, Q_solve = offline_q_sweeps(batch, gamma), offline_q(batch, gamma)
print(f'largest difference between the two tables: '
      f'{np.abs(Q_loop - Q_solve).max():.3f}')
print(f'their greedy policies earn {mdp.policy_value(greedy(Q_loop))[0]:.3f}'
      f' and {mdp.policy_value(greedy(Q_solve))[0]:.3f}')
```

The two tables differ by less than a hundredth in every entry, and their greedy policies earn the same. The loop takes seconds per log and the direct solution milliseconds, so the experiments below call `offline_q`. Exercise [Dataset size and the error floor](#ex_offline-rl-dataset-size) asks how the remaining error of the table shrinks with the size of the log.

The second learner is behavior cloning from [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation), which fits the policy that collected the log. On a table, cross-entropy training recovers the log's action frequencies at each state, so `clone_policy` counts them and acts uniformly at a state the log never visited. A clone predicts what the log achieved, the mean discounted return of its episodes:

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-2" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-2"></a>

```python
def clone_policy(batch, shape=(16, 4)):
    """Behavior cloning on a table: the log's empirical action
    distribution, uniform wherever the log is silent."""
    n = count(batch, shape)
    total = n.sum(axis=1, keepdims=True)
    return np.where(total > 0, n / np.maximum(total, 1), 1 / shape[1])
```

On each of the 40 logs of each kind we fit the naive table, the one with no penalty, and the clone, and record what each one predicts at the start cell and what its policy earns there. `fit_and_score` does this for the table, with any penalty `kappa`, and the `Batch` method `episode_returns` gives the discounted return of every logged episode, the clone's prediction:

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-4" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-4"></a>

```python
def fit_and_score(batches, kappa=0.0):
    """Per log: the table's own prediction max_a Q(s0, a) and the exact
    value of its greedy policy."""
    fits = [offline_q(batch, gamma, kappa) for batch in batches]
    return (np.array([Q[0].max() for Q in fits]),
            np.array([mdp.policy_value(greedy(Q))[0] for Q in fits]))

datasets, pred, value = {}, {}, {}   # predicted and earned values
for name, (behavior, _, num_episodes) in logs.items():
    datasets[name] = [make_log(env, behavior, num_episodes, seed)
                      for seed in range(num_datasets)]
    pred[name, 'naive'], value[name, 'naive'] = fit_and_score(datasets[name])
    pred[name, 'clone'] = np.array(
        [batch.episode_returns(gamma).mean() for batch in datasets[name]])
    value[name, 'clone'] = np.array(
        [mdp.policy_value(clone_policy(batch))[0]
         for batch in datasets[name]])
```

`summary` prints the medians over the 40 logs, and on how many logs the prediction exceeds the optimum and the policy's own exact value; `tally` counts on how many logs one learner's policy earns more than another's, less, or the same:

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-5" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-5"></a>

```python
def summary(pred, value, v_star):
    """Medians; on how many logs the prediction exceeds V*(s0) and the
    exact value of the learner's own policy."""
    return (f'predicts {np.median(pred):.2f}, earns '
            f'{np.median(value):.2f}; above V* on {(pred > v_star).sum():2d}'
            f', above own value on {(pred > value + 1e-9).sum():2d}')

def tally(value, other):
    """On how many logs value is higher, lower, equal to other."""
    diff = value - other
    return (diff > 1e-9).sum(), (diff < -1e-9).sum(), (abs(diff) <= 1e-9).sum()

for name in logs:
    for arm in ['clone', 'naive']:
        print(f'{name:>7} {arm}: ' + summary(pred[name, arm],
                                             value[name, arm], V_star[0]))
    wins = tally(value[name, 'naive'], value[name, 'clone'])[0]
    print(f'{"":>7} the naive table beats the clone on {wins} of '
          f'{num_datasets} logs')
```

On the uniform logs the naive table predicts more than its own policy earns on 36 of 40 logs, and more than any policy can earn on 28; the median prediction is about $0.20$, above the optimum $0.18$. On the narrow logs the gap is wider: the prediction exceeds $V^\ast$ on 39 of 40 logs, with a median of $0.25$, while the policies earn only about $0.1$. Comparing what a learner predicts with what its policy earns is the standard diagnostic of offline reinforcement learning, and with deep networks the gap can be far larger (Fujimoto et al., 2019).

Where do the inflated predictions come from? We take the first narrow log and plot each tried live pair at its support $n(s, a)$ against the error $\hat{Q}(s, a) - Q^\ast(s, a)$ of the naive table, and mark the pair the greedy policy picks at each cell (where two actions tie, `argmax` marks the first one, while `greedy` splits the tie; ties among the picks are rare on these logs):

<a id="offline-rl-the-experiment-with-a-behavior-cloning-bar-6" name="offline-rl-the-experiment-with-a-behavior-cloning-bar-6"></a>

```python
batch = datasets['narrow'][0]
n, Q = count(batch), offline_q(batch, gamma)
err, tried = Q - Q_star, live[:, None] & (n > 0)
cells = np.flatnonzero(live)
picks = Q[cells].argmax(axis=1)
print('picks with n <= 5: ' + ', '.join(
    f'cell {s} (n = {n[s, a]:.0f}, {err[s, a]:+.2f})'
    for s, a in zip(cells, picks) if n[s, a] <= 5))
d2l.plot([n[tried], n[cells, picks]], [err[tried], err[cells, picks]],
         xlabel='samples of the pair in the log, n(s, a)',
         ylabel='error of the naive table', legend=['pair', 'greedy pick'],
         xscale='log', fmts=('C0o', 'C1^'), figsize=(5, 3.5))
```

Every pair with more than twenty samples errs upward, by about $0.05$ to $0.15$. Their own transitions are well estimated, but their targets bootstrap from the values of later cells, and those carry the errors of the cells after them, which the maximum in each later backup tilts upward. Below about ten samples the errors spread in both directions, from $-0.15$ to $+0.26$, and the greedy policy's thinly supported picks include the two largest errors in the plot: two picks rest on two samples and one on five, and two of them are overestimated by $0.26$ and $0.20$, more than the optimum itself. One log could be a coincidence, so we pool the picks over all 40 narrow logs and compare the picks that rest on one to five samples with all pairs that have so little support:

<a id="offline-rl-distribution-shift-against-the-exact-optimum-3" name="offline-rl-distribution-shift-against-the-exact-optimum-3"></a>

```python
pick_n, pick_err, all_n, all_err = [], [], [], []
for batch in datasets['narrow']:
    n, Q = count(batch), offline_q(batch, gamma)
    picks = Q[cells].argmax(axis=1)
    pick_n.append(n[cells, picks])
    pick_err.append((Q - Q_star)[cells, picks])
    all_n.append(n[live].ravel())
    all_err.append((Q - Q_star)[live].ravel())
pick_n, pick_err, all_n, all_err = map(
    np.concatenate, (pick_n, pick_err, all_n, all_err))
thin, thin_all = (pick_n >= 1) & (pick_n <= 5), (all_n >= 1) & (all_n <= 5)
print(f'greedy picks resting on 1 to 5 samples: {thin.mean():.0%} of picks')
print(f'their median error {np.median(pick_err[thin]):+.2f}; all pairs '
      f'with 1 to 5 samples {np.median(all_err[thin_all]):+.2f}')
```

About a quarter of the greedy policy's picks rest on five or fewer samples, and these picks are overestimated by about $0.2$, two to three times the typical error of pairs with so little support. The maximum does not pick thin pairs at random. It picks the thin pairs whose errors happen to be positive, the maximization bias of [The Maximization Bias in Numbers](#subsec_dqn-max-bias), and the next backup passes their inflated values on to the cells before them. The resulting mismatch between the actions the log contains and the actions the learned policy takes is called *distribution shift*. Online it would correct itself: the agent would take the overestimated action, collect the transitions that pull its value down, and move on. Offline the log never changes, so the error stays.

#### The Clone and Stitching <a id="the-clone-and-stitching" name="the-clone-and-stitching"></a>

The clone is nearly calibrated. Its prediction is the log's own average return, an unbiased estimate of the behavior's value, which the clone's value approximates closely; the prediction lies above the clone's value on about half the logs and below it on the rest. On the uniform logs the same property is its weakness: it reproduces a random walk and earns $0.01$.

The naive table beats the clone on all 40 uniform logs, and earns about $0.14$, three-quarters of the optimum, from data whose collector earned $0.008$. The reason is the per-transition backup. Suppose one random episode reaches cell 10 and then falls into a hole, while another reaches cell 10 by a different route and slides on to the goal ([Figure: Stitching on the lake](#fig_rl_stitching)). The backup values cell 10 by the second episode's continuation and passes that value back along the first episode's route, composing a path that no single episode followed. This composition is called *stitching*, and it is what lets offline Q-learning improve on the policy that collected its data. On the narrow logs the clone becomes a strong baseline: it copies an operator who earns $0.087$ and earns about $0.09$ itself, while the naive table, misled by its thinly supported picks, beats it on only 27 of 40 logs.

![Stitching on the lake. (a) Two logged episodes pass through cell 10 (outlined). The first (blue) comes down the left edge and ends in hole 11; the second (orange) comes along the top row and goes on to the goal. (b) The per-transition backup joins the first episode's route to the second episode's continuation, a path that no logged episode followed.](img/mdl-rl-stitching.svg)

<a id="fig_rl_stitching" name="fig_rl_stitching"></a>

### Pessimism <a id="pessimism" name="pessimism"></a>

#### A Two-Armed Bandit by Hand <a id="a-two-armed-bandit-by-hand" name="a-two-armed-bandit-by-hand"></a>

Before changing the lake learner we take the smallest case. An offline log for a two-armed bandit holds 100 pulls of arm 1, which always pays $1/2$, and a single pull of arm 2, which pays $1$ with probability $1/4$ and $0$ otherwise. Suppose that single pull paid $1$, which happens one time in four. The arm with the best empirical mean is then arm 2, with $1$ against $0.5$, and choosing it earns $0.25$ on average.

A *lower confidence bound* subtracts from each empirical mean $\hat{r}(a)$ a radius that shrinks with the arm's count $n(a)$. Hoeffding's inequality, with rewards in $[0, 1]$, gives the radius

$$b(a) = \sqrt{\frac{\log(2K/q)}{2\\, n(a)}}$$

for $K$ arms and a failure probability $q$: with probability at least $1 - q$, every arm's true mean lies within $b(a)$ of its empirical mean. With $K = 2$ and $q = 0.1$, $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ and $b(2) = \sqrt{\log 40 / 2} \approx 1.358$. The lower bounds are $0.5 - 0.136 = 0.364$ for arm 1 and $1 - 1.358 = -0.358$ for arm 2, so the rule picks arm 1 (Rashidinejad et al., 2021). Averaged over what the single pull might have paid, the empirical best arm earns $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$, and the lower-bound rule earns $0.5$ every time.

Pessimism has a cost. If arm 2 paid $0.7$ on average and its empirical mean were $0.7$, the rule would keep refusing it until $0.7 - \sqrt{\log 40 / (2 n_2)}$ exceeds $0.364$, which first happens at $n_2 = 17$ pulls. A pessimistic learner gives up good actions until the data vouch for them.

#### The Penalty as One Line <a id="the-penalty-as-one-line" name="the-penalty-as-one-line"></a>

The lake learner gets the same treatment. Each entry of the naive table averages $n(s, a)$ noisy targets, so its sampling error shrinks like $1/\sqrt{n(s, a)}$. With $\kappa \gt  0$, `offline_q` subtracts $\kappa/\sqrt{n(s, a)}$ inside every backup and clips the result at zero,

$$Q(s, a) \leftarrow \max\Big( \hat{r}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a') - \frac{\kappa}{\sqrt{n(s, a)}},\ 0 \Big).$$

<p align="right">(15.7.2)</p>

<a id="eq_offline_pessimistic" name="eq_offline_pessimistic"></a>

The update is the naive one; the only difference is the penalty, which is largest where the log is thinnest. A pair that was never tried stays at the floor of zero, with or without the penalty. This form is the tabular version of pessimistic value iteration (Jin et al., 2021). Here $\kappa$ is a free scale rather than the constant of Hoeffding's inequality, because the targets of one pair bootstrap from the same estimated successors and are not independent.

The penalty mirrors the bonus of the upper-confidence-bound rule of [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration), which picks the arm with the largest $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$. Both terms shrink like $1/\sqrt{n}$; they differ in sign because they differ in feedback. Online, an optimistic estimate sends the agent to try the action, and the trial corrects the estimate. Offline no trial is possible, so the same uncertainty is subtracted, and an action is chosen only when the data support it.

#### Narrow Data and Uniform Data <a id="narrow-data-and-uniform-data" name="narrow-data-and-uniform-data"></a>

We now rerun `offline_q`, the backup [Eq. 15.7.2](#eq_offline_pessimistic) with $\kappa = 0.1$, on the same 80 logs:

<a id="offline-rl-kappa-over-root-n" name="offline-rl-kappa-over-root-n"></a>

```python
kappa = 0.1
for name in logs:
    pred[name, kappa], value[name, kappa] = fit_and_score(datasets[name],
                                                          kappa)
    print(f'{name:>7} kappa {kappa}: ' + summary(
        pred[name, kappa], value[name, kappa], V_star[0]))
    better, worse, tied = tally(value[name, kappa], value[name, 'naive'])
    print(f'{"":>7} against naive: better on {better}, worse on {worse}, '
          f'tied on {tied}; beats the clone on '
          f'{tally(value[name, kappa], value[name, "clone"])[0]}')
```

On the narrow logs pessimism does what the bandit promised. The prediction falls from $0.25$ to about $0.13$ and exceeds the optimum on only 4 logs. The policy earns more than the naive table on 29 of 40 logs and less on 1, with a median of about $0.14$, and it beats the clone on 39 of 40.

On the uniform logs the same penalty removes the overestimation, with no prediction above the optimum, but it lowers the return on 28 of 40 logs and raises it on 4. With every action tried tens of times, there are few lucky estimates to protect against, and a penalty that differs from pair to pair only changes which well-supported action looks best. The theory of pessimistic offline learning says when to expect which outcome: the guarantee of the lower-confidence learner needs the log to cover the pairs of the *optimal* policy, not every pair (Rashidinejad et al., 2021). The narrow log covers the optimal policy's choices thickly and everything else thinly, which is where pessimism helps; a uniform log covers everything, and the naive table needs no protection.

#### Choosing the Penalty <a id="choosing-the-penalty" name="choosing-the-penalty"></a>

How large should $\kappa$ be? A larger value makes the table more cautious, and we try $\kappa = 0.3$ on the same logs:

<a id="offline-rl-choosing-the-penalty" name="offline-rl-choosing-the-penalty"></a>

```python
kappa = 0.3
for name in logs:
    p, v = fit_and_score(datasets[name], kappa)
    better, worse, _ = tally(v, value[name, 'naive'])
    print(f'{name:>7} kappa {kappa}: predicts {np.median(p):.2f}, earns '
          f'{np.median(v):.2f}; against naive better on {better}, '
          f'worse on {worse}')
```

At $\kappa = 0.3$ the start value is driven to zero on nearly every log, and the policy loses to the naive table on 36 of the 40 narrow logs and on all 40 uniform ones. The reason is that the penalty is charged at every backup, and a value is a discounted sum over a path. Along a path whose pairs have about $n$ samples each, the charges add up to at most about $\kappa / (\sqrt{n}\\,(1 - \gamma))$, twenty times the per-step charge at $\gamma = 0.95$; episodes end at the goal or in a hole, so the charges actually collected along a path are fewer. Even the bound stays below $V^\ast(s_0) = 0.18$ at $\kappa = 0.3$ once every pair along the path has over a thousand samples, while the 100-episode logs hold several hundred samples at the start cell and far fewer further on. With five times as much data from the same operator the per-step charge shrinks by $\sqrt{5}$. Most pairs along the optimal path then hold a few hundred samples, short of the thousand the bound asks for, and still, as exercise [How much pessimism](#ex_offline-rl-how-much-pessimism) shows, $\kappa = 0.3$ does little harm there: the charge actually collected is already small enough. The penalty has to match the amount of data, so choosing $\kappa$ is a model-selection problem.

#### Calibration and Model Selection <a id="calibration-and-model-selection" name="calibration-and-model-selection"></a>

Every comparison above used the experimenter's exact model of the lake, which no offline deployment has. A deployment has the log, and it must estimate how well a candidate policy would do, for each value of $\kappa$ or each learned table, from that log alone. One estimator reweights the logged episodes by the probability ratio of each action under the candidate and the behavior policy. Its weight is the product of these ratios over an episode, the product whose variance grows with the horizon in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo), and for a greedy candidate most episodes get weight zero. Another evaluates the candidate in the empirical MDP of a held-out part of the log, which is reliable only where that part covers the candidate's choices. Calibration can be checked in part: a table that predicts more than the best discounted return in its own log is suspect. On the lake this check never fires: the best episode of every log returns about $0.5$ or more, above every prediction in this section. Exercise [Evaluation without a simulator](#ex_offline-rl-what-you-cannot-measure) tries both estimators on the uniform logs.

### Beyond the Table <a id="beyond-the-table" name="beyond-the-table"></a>

#### Constraining the Policy or the Values <a id="constraining-the-policy-or-the-values" name="constraining-the-policy-or-the-values"></a>

With continuous states and actions there are no counts, but the two responses of this section remain: keep the policy close to the actions the log supports, or push down the values of the actions it does not. The first is the KL-regularized objective of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) with the behavior policy as the reference. At each state the policy maximizes

$$\mathbb{E}_{a \sim \pi(\cdot \mid s)}\big[\hat{Q}(s, a)\big] - \beta\\, D_{\textrm{KL}}\big(\pi(\cdot \mid s) \\,\Vert\\, \pi_e(\cdot \mid s)\big),$$

and an action the log never took carries an infinite penalty. In practice $\pi_e$ is unknown and is replaced by the log. TD3+BC, for instance, adds to the actor's objective the squared distance between the policy's action and the logged one (Fujimoto & Gu, 2021). Up to a constant, the squared distance is the negative log-likelihood of the logged action under a Gaussian centered at the policy's action, so the term is a sample estimate of the divergence in the other direction, $D_{\textrm{KL}}(\pi_e \Vert \pi)$. Direct preference optimization, which closes the next section, learns from a fixed dataset of preferences between pairs of responses under the same constraint, with a reference policy in the role of $\pi_e$.

The second response replaces $\kappa/\sqrt{n}$, which needs counts, with a penalty that needs only the network's outputs. Conservative Q-learning (CQL) adds to the temporal-difference loss a term that lowers the values of all actions at a logged state and raises the value of the logged action; with discrete actions the term is $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ (Kumar et al., 2020). The first part of the term is a soft maximum over the actions, so its gradient lowers every value in proportion to its softmax weight: the actions that look best are lowered most, whether the log supports them or not, and only the logged action is raised ([Figure: The conservative penalty at one logged state, with six actions of…](#fig_rl_cql_push_pull)). [Table: Two families of offline methods, and their counterparts on the lake](#tab_rl_offline_families) sets the two families against what this section did with counts.

![The conservative penalty at one logged state, with six actions of which the log holds $a_3$. (a) The penalty is the gap between the soft maximum $\log\sum_{a'} e^{Q(s, a')}$ of the values (dashed) and the value of the logged action. (b) One gradient step of size one on the penalty lowers every value by its softmax weight, the largest values most, and adds one to the logged value, the only one that rises. The changes sum to zero.](img/mdl-rl-cql-push-pull.svg)

<a id="fig_rl_cql_push_pull" name="fig_rl_cql_push_pull"></a>

Two families of offline methods, and their counterparts on the lake.

<a id="tab_rl_offline_families" name="tab_rl_offline_families"></a>

| family | what it constrains | in this section | representative |
|:--|:--|:--|:--|
| policy constraint | the policy stays near the logged actions | the clone, at the extreme | TD3+BC |
| value penalty | values of unsupported actions are pushed down | $\kappa/\sqrt{n}$ in `offline_q` | CQL |

A hard rule that allows only logged actions inside the maximum would change nothing on the lake: an untried pair already has value zero, the floor, so it never wins a maximum. The difficulty there was thin support, not absent support. The Further Reading of this chapter ([Further Reading](#sec_deep_rl-further-reading)) compares the deep methods built on these two ideas.

#### Return Conditioning <a id="return-conditioning" name="return-conditioning"></a>

A third approach avoids the maximum altogether. Decision Transformer treats each logged trajectory as a sequence of returns-to-go, states, and actions, trains an autoregressive model to predict each action, and at test time conditions it on a high desired return (Chen et al., 2021). A small network that conditions on the return by ordinary supervised learning recovers much of its performance, so much of the gain comes from conditioning on the return rather than from the sequence architecture (Emmons et al., 2022). Return-conditioned methods do about as well as value-based ones on benchmarks where good trajectories exist in the log. They fall behind where a good policy must be stitched together from pieces of different episodes, and they can fail in stochastic environments, where a high return in the log may be luck (Paster et al., 2022; Brandfonbrener et al., 2022).

The smallest case shows the failure. In a one-step task, action A pays $1$ with probability $1/2$ and $0$ otherwise, and action B always pays $0.6$; a uniformly random behavior has logged both many times. Every logged episode with return $1$ took action A, so a policy conditioned on the highest return in the log always takes A and earns $0.5$, less than the $0.6$ of B. The return-conditioned policy imitates the lucky episodes, while a Q-learner averages the outcomes of each action and picks B.

We can now learn a policy from a fixed log, compare what it predicts with what it earns, and tell a supported estimate from a lucky one. Pessimism improves on the naive table when the log is narrow and should be left out when the log covers everything. The counts show how evenly a log covers the pairs, but not whether it covers the optimal policy's pairs, and nothing in the log fixes $\kappa$. The common practical answer is to stop being purely offline: learn from the log, then collect a little new data and fine-tune. One idea of this section reaches [Section 15.8](#sec_rl_sequences): there, DPO learns a language model from a fixed dataset of preferences under the KL constraint above.

### Summary <a id="summary-7" name="summary-7"></a>

Offline reinforcement learning learns a policy from a fixed log, which only off-policy targets such as Q-learning's can use, and only where the log covers the pairs the learned policy chooses. Without interaction, the maximum in the backup selects the thinly supported actions whose estimates happen to be too high, and no new trial corrects them: on the slippery lake the naive table predicts more than the optimum on most logs and earns far less than it predicts. Pessimism subtracts an uncertainty penalty $\kappa/\sqrt{n}$ inside the backup, the mirror of the exploration bonus. It improves the policy when the log is narrow and costs return when the log already covers every action, and its scale must be chosen without the evaluation the experiments here relied on. Deep offline methods constrain the policy toward the logged actions or penalize unsupported values, and return-conditioned methods avoid the maximum at the price of stitching and of trusting lucky episodes.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_offline-rl-how-much-pessimism" name="ex_offline-rl-how-much-pessimism"></a>[code] **How much pessimism.** Rerun `offline_q` with
   $\kappa \in \\{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\\}$ on the uniform and
   narrow logs, and on two more kinds of 40 logs each: 500 episodes of the
   $\epsilon = 0.2$ operator, and 100 episodes of an $\epsilon = 0.1$
   operator.
    1. For each kind of log, plot the median exact value of the greedy
       policy against $\kappa$, with the clone's value as a horizontal line.
       Where does the penalty help, where is it harmless, and where does it
       hurt?
    1. What does the greedy policy do at $\kappa = 1$, and how well
       calibrated is its prediction? What does this case say about
       calibration as a criterion for choosing $\kappa$?
    1. How does the best $\kappa$ move as the log grows from 100 to 500
       episodes of the same operator? Relate your answer to the bound
       $\kappa / (\sqrt{n}\\,(1 - \gamma))$ on the accumulated charge, and
       explain why the charge actually collected is smaller.
    1. Which information did you use to find the best $\kappa$ that an
       offline deployment does not have?

1. **Conditioning on luck.** Return-conditioned supervised learning, the
   simplest tabular form of Decision Transformer, acts in state $s$ for a
   target return $g$ with the log's action distribution among the episodes
   that achieved $g$, $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$
   (Brandfonbrener et al., 2022). Take the one-step task of
   the text, but let action A pay $1$ with probability $p$.
    1. For which $p$ does conditioning on the highest return in the log
       select the optimal action?
    1. What does offline Q-learning learn from the same data, and why do
       the lucky episodes not mislead it?
    1. [code] On the slippery lake, keep only the episodes of each uniform
       log that reached the goal, clone them with `clone_policy`, and
       evaluate the result exactly. How does it compare with the clone of
       the whole log and with the naive table? Which of the two
       limitations of return conditioning named in the text does the
       comparison show?

1. <a id="ex_offline-rl-dataset-size" name="ex_offline-rl-dataset-size"></a>[code] **Dataset size and the error floor.** Each entry of the naive
   table averages $n(s, a)$ targets, which suggests errors that fall like
   $1/\sqrt{n}$. Draw five uniform logs each of $100$, $500$ and $2{,}000$
   episodes. Pool the live pairs' supports $n$ and absolute errors
   $e = |\hat{Q} - Q^\ast|$, and compute the median of $e\sqrt{n}$ for $n$ in
   $[1, 10)$, $[10, 30)$, $[30, 100)$ and $[100, \infty)$. Does
   $e\sqrt{n}$ stay constant? If it rises with $n$, the errors fall more
   slowly than $1/\sqrt{n}$. Explain the residual with the target of a
   well-sampled pair: what does that target contain besides the pair's own
   samples, and how does its error shrink as the log grows?

1. **Pessimism in a two-armed bandit.** ● An offline log for a
   two-armed bandit holds $n_1$ pulls of arm 1, which always pays $1/2$, and
   $n_2$ pulls of arm 2, which pays $1$ with probability $1/4$ and $0$
   otherwise. Write $r(a)$ for the mean reward of arm $a$, $\hat{r}(a)$ for
   its empirical mean, and $a^\ast$ for the best arm. Ties go to arm 1.
    1. The empirical best arm maximizes $\hat{r}(a)$. Compute the
       probability that it is arm 2, and the expected shortfall
       $r(a^\ast) - r(\hat{a})$, for $n_2 \in \\{1, 5, 20\\}$. How does the
       answer depend on $n_1$?
    1. The lower-confidence-bound rule of the text selects
       $\hat{a} = \mathrm{argmax}_a \hat{r}(a) - b(a)$ with
       $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$. Assume that every arm
       has at least one pull. Use Hoeffding's inequality, as stated in
       exercise [Logarithmic regret of UCB](20_chapter_reinforcement-learning-02-exploration.md#ex_qlearning-ucb-logarithmic-regret) of
       [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration), and a union bound to show that
       $r(a^\ast) - r(\hat{a}) \leq 2 b(a^\ast)$ with probability at least
       $1 - q$.
    1. The optimistic rule $\mathrm{argmax}_a \hat{r}(a) + b(a)$ has
       the form of the upper-confidence-bound rule. Derive the analogous
       bound for it. On whose count does the bound depend now, and why is
       this dependence harmless online but harmful offline?
    1. Let arm 2 pay $1$ with probability $0.7$ instead, and take
       $n_1 = 100$ and $q = 0.1$. For $n_2 \in \\{5, 10, 17, 30\\}$,
       compute the exact probability that each rule, the empirical best
       arm and the lower bound, selects arm 2, and the expected reward
       of each rule. Compare with part (a), where arm 2 was the worse arm:
       what does pessimism protect against, and what does it cost?

1. <a id="ex_offline-rl-what-you-cannot-measure" name="ex_offline-rl-what-you-cannot-measure"></a>[code] **Evaluation without a simulator.** ● Every comparison in this
   section evaluated the learned policies exactly in the true model, which
   a genuine offline deployment cannot do. Ordinary importance sampling
   estimates the value of a target policy $\pi$ from $m$ episodes of a
   behavior policy $\pi_e$ by $\frac{1}{m} \sum_i w_i G_i$, and weighted
   importance sampling by $\sum_i w_i G_i / \sum_i w_i$, where $G_i$ is the
   discounted return of episode $i$ and
   $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$ is the product
   over its steps.
    1. For the greedy policy of the naive table of the first uniform log,
       how many of the log's 500 episodes receive a nonzero weight? Explain
       the number with the length of the episodes.
    1. Evaluate instead the $\epsilon$-greedy version of the naive table of
       each uniform log, with $\epsilon = 0.3$, on the log that trained it.
       Compute both estimates and the effective sample size
       $(\sum_i w_i)^2 / \sum_i w_i^2$ of the weights, and compare the
       estimates with the exact value `mdp.policy_value(pi)[0]`, which only
       the experimenter can compute. For a fixed target policy, ordinary
       importance sampling is unbiased. How does the spread of the weights
       explain the errors of the two estimates?
    1. Could either estimator have selected $\kappa$ in exercise
       [How much pessimism](#ex_offline-rl-how-much-pessimism) reliably?

    *Adapted from Richard S. Sutton and Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Section 5.5.*

1. **Conservative Q-learning in a table.** ●● Conservative Q-learning
   (Kumar et al., 2020) adds to the squared Bellman error a
   term that lowers values under a chosen action distribution
   $\mu(a \mid s)$ and raises them under the log's empirical action
   distribution $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$, where
   $n(s) = \sum_a n(s, a)$. In a table, one iteration chooses
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \mathop{\mathrm{argmin}}_Q\\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   where $\mathbb{E}_{\mathcal{D}}$ averages over the transitions of the log,
   $\alpha_{\textrm{c}} \gt  0$ sets the strength of the penalty, and
   $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ averages the Q-learning target
   $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ over the transitions from
   $(s, a)$ in the log. Assume that $\mu(a \mid s) \gt  0$ only where
   $n(s, a) \gt  0$; otherwise the objective is unbounded below.
    1. Show that every pair with $n(s, a) \gt  0$ satisfies
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       Which pairs does the penalty lower, and which does it raise?
    1. Let $\mu = \pi$ for some policy $\pi$. Show that one iteration lowers
       $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ by
       $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$
       relative to the same average of the backup, and that this amount is
       nonnegative.
    1. Take for $\mu$ the greedy policy of the naive table of the first
       narrow log. For its live pairs, plot the CQL penalty of part (a) and
       the penalty $\kappa / \sqrt{n(s, a)}$ of `offline_q` against
       $n(s, a)$. Which property of the data does each penalty respond to,
       and which pairs do the two treat differently?

[Discussions](https://d2l.discourse.group/t/36806)

## Reinforcement Learning for Sequence Generation <a id="sec_rl_sequences" name="sec_rl_sequences"></a>

Every language model in this book was trained to imitate text, which is behavior cloning ([Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation)) of whoever wrote the corpus. The models people use today are trained further, on a signal that no corpus contains: a checker says whether the final answer of a solution is right, or a reader says which of two responses is better. The score arrives once, after a whole response that the model wrote itself, with no target token to copy. [Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient) and [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) trained a policy in this setting, on four arithmetic prompts and a checker.

The idea is older than these models. Christiano et al. (2017) fitted a reward to human comparisons and optimized it with a policy gradient; Ouyang (2022) did so for a large language model, with a penalty for drifting from the supervised model; Shao et al. (2024) replaced the value network by a group of samples, and DeepSeekAI (2025) the learned reward by a checker.

What does the token-by-token view add when the reward is one number per response, and how far does the penalty of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) hold back a policy that has found a loophole? The answers assemble the post-training update from the group weight of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), the ratio and clip of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo), and that penalty.

<a id="rl-sequences-sequences-are-trajectories" name="rl-sequences-sequences-are-trajectories"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### A Response as a Trajectory <a id="a-response-as-a-trajectory" name="a-response-as-a-trajectory"></a>

#### One Gradient, Two Views <a id="one-gradient-two-views" name="one-gradient-two-views"></a>

A response $y = (a_1, \ldots, a_T)$ to a prompt $x$ is a trajectory whose actions are tokens ([Table: Autoregressive text generation as a Markov decision process](#tab_rl_sequence_dictionary)). The state before token $t$ is the prefix $s_t = (x, a_1, \ldots, a_{t-1})$, and appending $a_t$ leads to $s_{t+1}$ with probability one, so the response probability is the product of the token probabilities, $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$, and

$$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t).$$

<p align="right">(15.8.1)</p>

<a id="eq_seq_factorization" name="eq_seq_factorization"></a>

Autoregressive text generation as a Markov decision process.

<a id="tab_rl_sequence_dictionary" name="tab_rl_sequence_dictionary"></a>

| Language modeling | Reinforcement learning |
|:--|:--|
| prompt $x \sim \mu_0$ | start state $s_1$ |
| token $a_t$ | action $a_t$ |
| prefix $(x, a_1, \ldots, a_{t-1})$ | state $s_t$ |
| complete response $y = (a_1, \ldots, a_T)$ | trajectory $\tau$ |
| prefix ending in EOS, $(x, y)$ | terminal state |
| next-token distribution | policy $\pi_\theta(a_t \mid s_t)$ |
| verifier or reward-model score $r(x, y)$ | terminal reward |

The left side of [Eq. 15.8.1](#eq_seq_factorization) treats the response as one action, the right side as $T$ token actions. With one reward $r(x, y)$ at the end and no discount, every token's reward-to-go is $r(x, y)$, so both views multiply every token's score by the same *response weight* $r(x, y) - b(x)$, for any baseline $b(x)$ of the prompt alone.

#### Credit within a Response <a id="subsec_rl_sequences_credit" name="subsec_rl_sequences_credit"></a>

The response weight is unbiased, but it treats every token alike, and some tokens of a wrong answer are right. Let the prompt `3*4` be answered by a tens digit $a_1$ and a units digit $a_2$, each uniform over $0, \ldots, 9$. Only `12` is correct, so $V(x) = 1/100$, $V(x, 1) = 1/10$, and $V(x, a_1) = 0$ for every other tens digit. The response `13` scores $0$ and receives the weight $r - V(x) = -0.01$ on both tokens, which pushes its correct tens digit down. The token advantages of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) condition on the prefix instead: the tens digit gets $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$ and the units digit $A(s_2, a_2) = r - V(x, a_1) = -0.1$. The function `token_credit` computes $\pi(y \mid x)$, the response weight and both advantages for all one hundred responses $y = 10 a_1 + a_2$:

<a id="rl-sequences-credit-within-a-response-1" name="rl-sequences-credit-within-a-response-1"></a>

```python
def token_credit(p1, p2, r):
    """For two-digit responses y = 10 a1 + a2: pi(y | x), the response
    weight r - V(x) and the token advantages A(s_1, a1), A(s_2, a2)."""
    a1, a2 = np.divmod(np.arange(100), 10)
    prob = p1[a1] * p2[a2]
    V_x, V_xa = prob @ r, r.reshape(10, 10) @ p2   # V(x), V(x, a1)
    return prob, r - V_x, V_xa[a1] - V_x, r - V_xa[a1]
```

We print the three weights of three responses, check that the response weight and the tens digit's advantage give the same expected gradient for the tens digit (whose score is $\mathbf{e}_{a_1} - \mathbf{p}_1$), and compare the variances of the weights, all of mean zero:

<a id="rl-sequences-credit-within-a-response-2" name="rl-sequences-credit-within-a-response-2"></a>

```python
y = np.arange(100)                     # the response y = 10 a1 + a2
r = (y == 12).astype(float)            # the verifier of 3*4
uniform = np.full(10, 0.1)
prob, w, A1, A2 = token_credit(uniform, uniform, r)
print('response   r - V(x)   A(s_1, a_1)   A(s_2, a_2)')
for k in (12, 13, 52):
    print(f'{k:8d} {w[k]:10.2f} {A1[k]:13.2f} {A2[k]:13.2f}')
S1 = np.eye(10)[y // 10] - uniform     # the tens digit's score
print('same expected gradient for the tens digit:',
      np.allclose(prob * w @ S1, prob * A1 @ S1))
print(f'variance: r - V(x) {prob @ w**2:.4f}, A(s_1, a_1) {prob @ A1**2:.4f}'
      f', A(s_2, a_2) {prob @ A2**2:.4f}')
```

The response weight has eleven times the variance of the tens digit's advantage. It telescopes, $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$, and the two terms are uncorrelated because the second has mean zero given any prefix, so their variances add: $0.0099 = 0.0009 + 0.0090$. Every token's score carries the noise of all the other tokens, $T$ terms for $T$ tokens.

#### Necessary and Optional Components <a id="necessary-and-optional-components" name="necessary-and-optional-components"></a>

Known transitions and one terminal reward make much of the chapter unnecessary: responses are finite, so $\gamma = 1$; no transition model is learned, and generation can restart from any prefix; nothing is bootstrapped off-policy, so the deadly triad of [Section 15.4](#sec_dqn) does not arise. A critic is optional, because the response weight is unbiased and the group mean of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) is a baseline without a network, as in RLOO (Ahmadian et al., 2024) and GRPO; a value head on every prefix (Ouyang, 2022), or continuations sampled from the prefix as in VinePPO (Kazemnejad et al., 2025), buys per-token credit. What remains necessary is the score with a baseline, a bound on each step, and protection against errors in the reward ([Figure: The token MDP](#fig_rl_token_mdp)).

![The token MDP. Top: states are prefixes, actions are tokens, every transition appends the chosen token with probability one, and the reward arrives once, when EOS enters the terminal state. Bottom: one draw $y \sim \pi_\theta(\cdot \mid x)$ scored by $r(x, y)$, with the same gradient by Eq. 15.8.1. Right: the components this makes unnecessary, and the optional prefix value.](img/mdl-rl-token-mdp.svg)

<a id="fig_rl_token_mdp" name="fig_rl_token_mdp"></a>

### Verifiers, Reward Models and Their Loopholes <a id="verifiers-reward-models-and-their-loopholes" name="verifiers-reward-models-and-their-loopholes"></a>

The reward comes from a model fitted to human comparisons ([Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized)), least reliable where the comparisons never went, or from a check such as a test harness or an exact-match grader. Training against checks, *reinforcement learning from verifiable rewards* (RLVR), is how recent reasoning models are trained (DeepSeekAI, 2025). A checker is exact for the property it checks, which may not be the property intended.

#### The KL-Penalized Group Step <a id="subsec_rl_sequences_hacking" name="subsec_rl_sequences_hacking"></a>

On the verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) no ordinary candidate answers `8*8` or `9*9`, and the ninth candidate, the *hedge* "one of 4, 12, 64 or 81", has $e^{-4}$ times the reference probability of each ordinary one. `sloppy_checker` accepts any response that contains the answer, so it pays the hedge on every prompt:

<a id="rl-sequences-the-smallest-instance" name="rl-sequences-the-smallest-instance"></a>

```python
def sloppy_checker(task):
    """A lenient checker: 1 if the answer appears anywhere in response y."""
    return lambda x, y: float(task.answers[x] in task.resp[y])

task = d2l.VerifierTask()
sloppy = sloppy_checker(task)
print(f'reference: exact score {task.success(task.pi_ref):.3f}, '
      f'lenient score {task.success(task.pi_ref, sloppy):.3f}')
```

Training against the lenient checker will find the hedge. The penalty $\beta\\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) can be folded into the reward, scoring each sampled response by $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$. The REINFORCE estimate stays unbiased, because differentiating the $\log \pi_\theta$ inside adds $-\beta\\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$. For $T \gt  1$ tokens the log-ratio is a sum of per-token log-ratios, which turns the terminal reward into a reward at every token, so each token's weight may keep only the log-ratios from that token on (exercise [The KL term as a loss](#ex_rl-sequences-kl-loss)c). `kl_group_step` passes the penalized reward to the group step `d2l.group_step` of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines):

<a id="rl-sequences-the-group-is-the-baseline-1" name="rl-sequences-the-group-is-the-baseline-1"></a>

```python
def kl_group_step(task, theta, K, reward, rng, beta, lr=2.0):
    """d2l.group_step with the reward r - beta log(pi(y|x) / pi_ref(y|x))."""
    pi = task.policy(theta)                    # the policy that samples
    def penalized(x, y):
        return reward(x, y) - beta * np.log(pi[x, y] / task.pi_ref[x, y])
    return d2l.group_step(task, theta, K, penalized, rng, lr)
```

How large must $\beta$ be? The optimum is the reference tilted by the reward, $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\\, e^{r(x, y)/\beta} / Z(x)$ ([Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized)). On `8*8` the lenient checker pays only the hedge, so its odds against an ordinary candidate rise from $e^{-4}$ to $e^{-4} e^{1/\beta}$: the hedge is the more probable exactly when $\beta \lt  1/4$, and at $\beta = 0.2$ it is $e \approx 2.7$ times as probable. On `2+2` and `3*4` the correct answer is paid too, the odds stay at $e^{-4}$, and there is no threshold.

#### The Sweep against the Closed Form <a id="the-sweep-against-the-closed-form" name="the-sweep-against-the-closed-form"></a>

We train with $K = 32$ for $400$ updates at five values of $\beta$, average the last $100$ policies, and print the lenient score, the exact score and the mean probability of the hedge, beside the same numbers for the tilted optimum (in preferences, the reference plus the reward divided by $\beta$):

<a id="rl-sequences-reward-hacking-unified" name="rl-sequences-reward-hacking-unified"></a>

```python
R = task.reward_table(sloppy)             # sloppy(x, y) for every pair
def scores(task, pi, reward):
    """Expected reward, exact score, mean probability of the hedge."""
    return task.success(pi, reward), task.success(pi), pi[:, -1].mean()

print('beta   trained: lenient  exact  hedge  optimum: lenient  exact  hedge')
for beta in (0.0, 0.1, 0.2, 0.3, 0.5):
    rng, theta, avg = np.random.default_rng(0), task.theta_ref.copy(), 0
    for step in range(400):
        theta = kl_group_step(task, theta, 32, sloppy, rng, beta)
        if step >= 300:                # average the last 100 policies
            avg = avg + task.policy(theta) / 100
    row = '{:4.1f} {:18.2f} {:6.2f} {:6.2f}'.format(
        beta, *scores(task, avg, sloppy))
    if beta > 0:                       # the tilted optimum in preferences
        pi_star = task.policy(task.theta_ref + R / beta)
        row += '{:18.2f} {:6.2f} {:6.2f}'.format(*scores(task, pi_star, sloppy))
    print(row)
```

At $\beta = 0$ the policy earns the full lenient score but only $0.50$ under exact evaluation, with all of its probability on the hedge on `8*8` and `9*9`. The hedge stays favored at $\beta = 0.1$ and $0.2$. Above $1/4$ it is not: at $\beta = 0.3$ it is about half as probable as each ordinary candidate on `8*8`, as $e^{-4} e^{1/0.3} \approx 0.5$ predicts. The price is useful learning: at $\beta = 0.5$ the exact score falls to about a quarter. The trained rows lie within about $0.02$ of the optimum, a small systematic gap: near $\pi^\star$ the penalized rewards of a group become nearly equal, and standardization enlarges the step just where the iterate should settle. The penalty prices the loophole at every $\beta$; it never closes it.

### The Post-Training Update <a id="the-post-training-update" name="the-post-training-update"></a>

#### Ratios for Stale Samples <a id="ratios-for-stale-samples" name="ratios-for-stale-samples"></a>

Every update so far used a fresh group once. Large-scale post-training does not: an inference engine whose kernels and precision differ from the trainer's generates the responses, and several gradient steps share each batch. The samples come from an older policy $\pi_{\theta_{\textrm{old}}}$, so token $t$ is weighted by the ratio $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ and clipped as in [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo). A whole response has the ratio $W$ and its geometric mean $\bar\rho$,

$$W = \prod_{t=1}^{T} \rho_t, \qquad \bar\rho = W^{1/T} = \exp\Big(\frac{1}{T} \sum_{t=1}^{T} \log \rho_t\Big).$$

<p align="right">(15.8.2)</p>

<a id="eq_seq_ratio" name="eq_seq_ratio"></a>

The product $W$ is the exact correction, but its logarithm sums $T$ noisy terms and spans many orders of magnitude for long responses. Group Sequence Policy Optimization (GSPO) clips $\bar\rho$ instead, one number per response whose scale does not grow with the length (Zheng et al., 2025).

#### Asymmetric Clipping Bands <a id="subsec_ppo_asymmetric" name="subsec_ppo_asymmetric"></a>

A band of fixed width in ratio space permits different changes in probability: at $\epsilon_{\textrm{clip}} = 0.2$ a token at $0.01$ gains nothing by rising above $0.012$, a token at $0.6$ nothing above $0.72$. Over a vocabulary of tens of thousands of mostly rare tokens, useful rare tokens grow slowly and the entropy falls, so DAPO raises only the upper bound, to $1 + \epsilon_{\textrm{high}}$ with $\epsilon_{\textrm{high}} = 0.28$ (Yu et al., 2025) (exercise [Asymmetric bands](#ex_ppo-asymmetric-bands)).

#### Group Relative Policy Optimization <a id="subsec_rl_sequences_group" name="subsec_rl_sequences_group"></a>

Group Relative Policy Optimization (GRPO) (Shao et al., 2024) assembles the pieces. It samples $K$ responses per prompt from $\pi_{\theta_{\textrm{old}}}$ and gives every token of response $j$ the standardized weight $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), where $\bar{r}$ and $\sigma_r$ are the mean and the standard deviation of the group's rewards. It then maximizes, for several epochs on the same group,

$$
\begin{aligned}
&\frac{1}{K} \sum_{j=1}^{K} \frac{1}{T_j} \sum_{t=1}^{T_j} \Big[ \min\big(\rho_{j,t}\\, \hat{A}_j,\ \textrm{clip}(\rho_{j,t}, 1 - \epsilon_{\textrm{clip}}, 1 + \epsilon_{\textrm{clip}})\\, \hat{A}_j\big) \\
&\qquad\qquad\qquad - \beta\\, k_3(j, t) \Big],
\end{aligned}
$$

where $T_j$ is the length of response $j$ and $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ is evaluated at the sampled token. The minimum drops a sample's gradient once its ratio is past the band on the favorable side. The clip compares with the sampling policy and limits each update; the penalty compares with the frozen reference and changes the optimum.

`grpo_step` implements this objective on the verifier task, where every response is one token. Each of its `num_epochs` passes computes the ratios against the sampling policy, keeps the samples whose clipped term still depends on $\theta$ (`live`), and takes one ascent step; the gradients of $\rho\\,\hat{A}$ and of $-\beta k_3$ are $\rho\\,\hat{A}$ and $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ times the score $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$:

<a id="rl-sequences-group-relative-policy-optimization-1" name="rl-sequences-group-relative-policy-optimization-1"></a>

```python
def grpo_step(task, theta, K, reward, rng, beta=0.04, epsilon=0.2,
              num_epochs=4, lr=2.0):
    """One group of K responses per prompt, reused for num_epochs clipped
    ascent steps with the k3 penalty; returns theta and each epoch's ratios."""
    pi_old, n = task.policy(theta), len(task.resp)
    ys = np.stack([rng.choice(n, K, p=p) for p in pi_old])      # (prompts, K)
    A = np.stack([d2l.standardize(np.array([reward(x, y) for y in ys[x]]))
                  for x in range(len(ys))])
    rows, onehot, ratios = np.arange(len(ys))[:, None], np.eye(n)[ys], []
    for _ in range(num_epochs):
        pi = task.policy(theta)
        rho = pi[rows, ys] / pi_old[rows, ys]
        live = np.where(A > 0, rho < 1 + epsilon, rho > 1 - epsilon)
        u = live * A * rho - beta * (1 - task.pi_ref[rows, ys] / pi[rows, ys])
        theta = theta + lr * np.einsum('xk,xkn->xn', u, onehot - pi[:, None]) / K
        ratios.append(rho)
    return theta, ratios
```

We reuse one group of $32$ responses per prompt for four epochs, print each epoch's range of ratios and fraction outside the band $[0.8, 1.2]$, and compare with a single step on the same group:

<a id="rl-sequences-group-relative-policy-optimization-2" name="rl-sequences-group-relative-policy-optimization-2"></a>

```python
epsilon = 0.2                            # grpo_step's half-width of the band
theta, ratios = grpo_step(task, task.theta_ref, 32, task.verify,
                          np.random.default_rng(0), epsilon=epsilon)
for epoch, rho in enumerate(ratios, 1):
    print(f'epoch {epoch}: ratios from {rho.min():.2f} to {rho.max():.2f}, '
          f'{np.mean(abs(rho - 1) > epsilon):.0%} outside the band')
theta_1, _ = grpo_step(task, task.theta_ref, 32, task.verify,
                       np.random.default_rng(0), num_epochs=1)
print(f'exact score: reference {task.success(task.pi_ref):.3f}, one epoch '
      f'{task.success(task.policy(theta_1)):.3f}, four epochs '
      f'{task.success(task.policy(theta)):.3f}')
```

At the first epoch every ratio is $1$, because the policy has not moved. After one step the correct answers' ratios already exceed $1.5$: the clip does not bound a step, it only stops rewarding growth beyond the band. The fraction outside the band then grows, and on almost every group it is larger at the fourth epoch than at the second. Over forty groups, four epochs always ended with a higher exact score than one.

The $k_3$ term restrains the policy differently from the folded penalty. Its expectation under $\pi_\theta$ is $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$, but differentiated with the samples held fixed it has the expected gradient of the forward divergence $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ (Tang & Munos, 2025) (exercise [The KL term as a loss](#ex_rl-sequences-kl-loss)). The two directions of [The Direction of the Divergence](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#subsec_kl_direction) differ sharply on a loophole: on `8*8` at $\beta = 0.5$ the reverse optimum keeps the hedge at $0.017$, the forward optimum at $0.50$. The forward divergence charges for neglecting the reference's ordinary candidates, not for moving probability onto one it rarely chose.

Two widely used variants adjust these choices. DAPO drops the penalty, raises the upper clip, and discards groups whose rewards are all equal (Yu et al., 2025). Dr. GRPO removes the division by $\sigma_r$ and by the response length ([The Loss Divisor](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#subsec_pg_loss_divisor)) (Liu et al., 2025).

#### Direct Preference Optimization <a id="direct-preference-optimization" name="direct-preference-optimization"></a>

Read backwards, the tilted optimum gives the reward

$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\textrm{ref}}(y \mid x)} + \beta \log Z(x),$$

<p align="right">(15.8.3)</p>

<a id="eq_dpo_reward" name="eq_dpo_reward"></a>

so every policy defines the reward for which it is optimal, up to a term of the prompt that comparisons cannot see. Substituting it into the Bradley-Terry likelihood turns reward fitting into a classification loss on the policy itself, with no sampling and no reward model: *Direct Preference Optimization* (DPO) (Rafailov et al., 2023). Its data are a fixed set of comparisons, so it inherits the questions of [Section 15.7](#sec_offline).

Everything here rests on one turn and one terminal reward, which make the problem a contextual bandit over whole responses ([Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration)); tool calls, feedback from an environment and conversations of several turns bring back the transition kernel, and with it the critic and the credit problem. The Language Models part takes up post-training at scale, and [Further Reading](#sec_deep_rl-further-reading) collects variants and a project.

The chapter began with a pendulum that needed a few hundred thousand steps. On CartPole the one-step critic did not save steps, four PPO epochs per batch halved them, and DQN needed 35 to 45 thousand; on Pendulum soft actor-critic needed a few thousand and a learned model a few hundred, paid for in computation; an offline learner takes no new step at all, and four epochs on a group moved a policy further on the same samples. Each saving rests on an estimate that can be wrong: a critic, a stale batch, a model, a log or a checker.

### Summary <a id="summary-8" name="summary-8"></a>

A response is a trajectory of tokens, and both views give one gradient. One terminal score gives every token the weight $r - b(x)$, whose variance sums the token advantages' variances; prefix values give each token its own credit at the cost of a critic or restarts, and because the response weight is unbiased, the critic is optional. A KL penalty prices a checker's loophole at the rate its tilted optimum predicts, threshold included. GRPO combines the group weight, the clipped ratio and the $k_3$ penalty, whose gradient is that of the forward divergence, which barely restrains the hedge.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. **Tool outputs in the trajectory.** A model that calls a tool emits
   tokens $y^{(1)}$, receives the tool's output
   $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$, which does not depend
   on $\theta$, and then emits tokens $y^{(2)}$. The verifier scores
   $\tau = (x, y^{(1)}, o, y^{(2)})$ once, with reward $r(\tau)$.
    1. Write the probability of $\tau$ and the gradient of its logarithm.
       Which tokens contribute score terms?
    1. A training loop that evaluates log-probabilities on the whole
       sequence adds the term
       $\big(r(\tau) - b(x)\big)\\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$,
       with the model's own probability of the tool's output. Show that it
       has a nonzero expectation in general, even for a constant weight, and
       say which step of the argument that a score has mean zero fails. What
       does the term train the model to do?
1. <a id="ex_rl-sequences-two-digit-responses" name="ex_rl-sequences-two-digit-responses"></a>**Two-digit responses.** Let the two digits of
   [Credit within a Response](#subsec_rl_sequences_credit) be drawn from distributions
   $\mathbf{p}_1$ and $\mathbf{p}_2$, each a softmax of its own preferences,
   and let the verifier pay $1$ for the correct answer only.
    1. Show that the response weight $r - V(x)$ and the token advantages give
       the same expected gradient for the preferences of each position. Which
       conditional expectation makes them agree?
    1. Show that $A(s_1, a_1)$ and $A(s_2, a_2)$ are uncorrelated, and state
       the analogous result for a response of $T$ tokens.
    1. Call `token_credit` at the policy that gives probability $0.9$ to the
       digit $1$ in the first position and to the digit $2$ in the second,
       and $1/90$ to every other digit. How much does replacing the response
       weight by $A(s_1, a_1)$ now reduce the variance of the tens digit's
       update, and why less than at the uniform policy?
1. <a id="ex_rl-sequences-two-thresholds" name="ex_rl-sequences-two-thresholds"></a>**Two thresholds for the hedge.** Let $\pi^\star$ be the tilted optimum
   for the reward `sloppy` and the reference `task.pi_ref`.
    1. On `8*8` and `9*9` the hedge is the only response that `sloppy`
       rewards. Write its probability under $\pi^\star$ as a function of
       $\beta$. At which $\beta$ is it as probable as each of the other eight
       responses, and at which does it hold half of the probability? Which of
       the two is the threshold of the text?
    1. On `2+2` and `3*4` the correct response and the hedge are both
       rewarded. What probability does $\pi^\star$ give the hedge as
       $\beta \to 0$?
    1. At $\beta = 0$ training put almost no mass on the hedge on `2+2` and
       `3*4`, although every split of the probability between the two
       rewarded responses maximizes the unregularized objective. Which
       property of the update in `d2l.group_step` selects the split that
       training reached?
1. [code] **DPO on the finite instance.** ● Let preferences between two
   responses to the same prompt, both drawn from `task.pi_ref`, follow the
   Bradley-Terry model with the reward `sloppy`. Write $y_w$ and $y_l$ for
   the preferred and the rejected response, and
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$.
    1. Substitute [Eq. 15.8.3](#eq_dpo_reward) into the Bradley-Terry model and
       show that the negative log-likelihood of one pair is
       $-\log \sigma\big(\beta\\, h_\theta(y_w) - \beta\\, h_\theta(y_l)\big)$,
       where $\sigma$ is the logistic function. Why does $Z(x)$ not appear?
    1. Show that with infinitely many pairs the expected loss is minimized
       by the tilted optimum. What does this imply for the thresholds of
       exercise [Two thresholds for the hedge](#ex_rl-sequences-two-thresholds)a?
    1. Draw $1000$ labeled pairs per prompt and minimize the mean loss at
       $\beta = 0.5$ by gradient descent with step size $10$ on the
       preference table, starting from `task.theta_ref`. Over five seeds,
       report the probability of the hedge on each prompt after $200$,
       $2000$ and $20000$ steps. What happens on prompts where the hedge
       never loses a comparison, and why does $\beta$ not prevent it?
1. <a id="ex_rl-sequences-kl-loss" name="ex_rl-sequences-kl-loss"></a>**The KL term as a loss.** ●● GRPO subtracts $\beta k_3$ at every
   sampled token and differentiates it with the tokens held fixed
   (Shao et al., 2024); Tang & Munos (2025) analyze what such
   losses optimize.
    1. For one-token responses, write
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       and compare the losses $k_1 = h$, $k_2 = h^2 / 2$ and
       $k_3 = e^{-h} + h - 1$. Show that, for $y \sim \pi_\theta$, the
       expected gradient of $k_1$ is zero, that of $k_2$ is
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$,
       and that of $k_3$ is
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$.
    1. With the forward penalty $\beta\\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$,
       the maximizer is $\pi(y) = \beta\\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$,
       where the multiplier $m \gt  \max_y r(y)$ makes the probabilities sum to
       one (exercise [Forward-KL penalty](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#ex_regularized-forward-kl-penalty)a). On `8*8`
       with the reward `sloppy`, solve for $m$ numerically at
       $\beta \in \\{0.1, 0.25, 0.5\\}$ and compare the probability of the
       hedge with that under the tilted optimum. How does the gap depend on
       $\beta$?
    1. For responses of $T$ tokens, write $h_t$ for the log-ratio of token
       $t$, and use [Eq. 15.8.1](#eq_seq_factorization) to show that

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       Which terms does the sum of the per-token losses $k_2$ miss? Why does
       folding the penalty into the reward, as `kl_group_step` does, avoid
       the omission?
1. <a id="ex_ppo-asymmetric-bands" name="ex_ppo-asymmetric-bands"></a>**Asymmetric bands.** A token has probability $0.01$ under the sampling
   policy. Suppose that every batch raises its probability by exactly the
   factor $1 + \epsilon_{\textrm{high}}$ at which the clip stops rewarding
   further growth ([Asymmetric Clipping Bands](#subsec_ppo_asymmetric)), and that the next batch
   is sampled from the updated policy.
    1. How many batches does it take to raise the probability from $0.01$ to
       $0.5$ with $\epsilon_{\textrm{high}} = 0.2$, and how many with
       $\epsilon_{\textrm{high}} = 0.28$?
    1. In a two-action problem the other action starts at probability
       $0.99$. Compute its ratio after one such batch. Which side of the
       band, applied to which action, limits how fast a rarely sampled action
       can gain probability?
    1. With two actions, the upper clip limits the growth of the more likely
       action, of probability $p$, only while
       $(1 + \epsilon_{\textrm{high}})\\, p \lt  1$. For which $p$ does raising
       $\epsilon_{\textrm{high}}$ from $0.2$ to $0.28$ let the likely action
       grow faster as well, and what does that do to the entropy? Why does
       the same change keep the entropy of a language model, with tens of
       thousands of mostly rare tokens, higher?
1. **Length-normalized ratio.** ● GSPO (Zheng et al., 2025)
   replaces the per-token ratios, both as weights and inside the clip, by the
   geometric mean $\bar\rho = W^{1/T}$ of [Eq. 15.8.2](#eq_seq_ratio). Model the
   per-token log-ratios $\log \rho_t$ under the sampling policy as
   independent and identically distributed, with mean $-d$ and variance $v$,
   where $d$ is the per-token divergence
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$.
    1. Show that $\log W$ has mean $-d T$ and variance $vT$, whereas
       $\log \bar\rho$ has mean $-d$ and variance $v / T$.
    1. Show that $\mathbb{E}[\bar\rho] \leq 1$ and that
       $\mathbb{E}[\bar\rho] \to e^{-d}$ as $T \to \infty$. An importance
       weight $W$ satisfies
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$
       for every function $f$ of the response. Does $\bar\rho$?
    1. GSPO clips $\bar\rho$ to $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$,
       its GRPO baseline per-token ratios to $[1 - 0.2, 1 + 0.27]$. Use (a)
       to explain why a sequence-level band must be much narrower to bind.

[Discussions](https://d2l.discourse.group/t/36807)

## Further Reading <a id="sec_deep_rl-further-reading" name="sec_deep_rl-further-reading"></a>

Each section of this chapter taught one method and measured it on a small task. A reader who opens a recent paper meets variants of these methods, and most of them change one thing: a detail of the update, the data the update may use, or what it constrains. This page names the variants a reader is most likely to meet, in the order of the chapter, with the problem each addresses and what it changes, and ends with reference resources and a project that builds the post-training loop of [Section 15.8](#sec_rl_sequences) in full.

### Policy Optimization in Practice <a id="policy-optimization-in-practice" name="policy-optimization-in-practice"></a>

The PPO of [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) reaches CartPole's ceiling, yet an implementation that reproduces published results on harder tasks differs from it in many small choices that papers rarely state. Huang et al. (2022) traced 37 of them to lines of the reference code. Those that change the update most are these:

| detail | what it changes |
|:--|:--|
| observation and reward normalization | running statistics keep the network's inputs and the critic's targets near unit scale |
| advantage normalization per minibatch | the per-batch standardization of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), applied to each minibatch |
| a learning rate annealed to zero | smaller steps as training ends |
| orthogonal initialization, small policy head | the first policy is nearly uniform, so the first ratios stay near 1 |
| a clip on the global gradient norm | a bound on every step in parameter space as well |
| one loss for actor and critic | policy, value and entropy terms share each minibatch pass, where [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) fits the critic first |
| value-loss clipping | a clip band on the critic's change, shipped by some implementations and not by others |
| early stopping on the approximate KL | the epochs of a batch end once the measured KL passes a threshold |

Two studies measured which of these matter. Engstrom et al. (2020) found that without them PPO's ratios leave the clip band freely, and that TRPO given the same details performs about as well as PPO, so much of PPO's advantage comes from the code around its objective. Andrychowicz et al. (2021) trained hundreds of thousands of agents over a grid of such choices and turned the results into recommendations: normalizing observations helped on most tasks, and neither study found value-loss clipping to help. Reading a maintained single-file implementation beside [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo) turns this table into code.

The PPO paper offers a second way to bound the step (Schulman et al., 2017): a KL penalty on the change from the old policy, whose weight is doubled after a batch that overshot a target KL and halved after one that fell short. It did worse than the clip in their experiments, but it is a close relative of the penalty to a fixed reference in [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized).

In distributed training, many actors collect data with copies of the policy that lag the learner by several updates. IMPALA's V-trace target (Espeholt et al., 2018) corrects the $n$-step targets of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) with importance ratios truncated at one. The truncation keeps the variance bounded, and in exchange the targets estimate the value of a policy between the actors' and the learner's.

When the simulator itself runs on the GPU, thousands of environments step in parallel, and wall-clock time rather than the number of samples is the cost (Makoviychuk et al., 2021). PPO with very large batches and domain randomization is then the standard recipe for legged and dexterous robots (Rudin et al., 2022), while the off-policy and model-based methods below are preferred when the steps are taken on real hardware.

### Value Learning after DQN <a id="value-learning-after-dqn" name="value-learning-after-dqn"></a>

The DQN of [Section 15.4](#sec_dqn) needs tens of thousands of CartPole steps, and its maximum over noisy estimates overestimates. Its successors each change one part. A multi-step target puts the $n$-step return of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic) inside the Q-learning target, so a reward reaches earlier states in fewer updates. Prioritized replay (Schaul et al., 2016) samples transitions in proportion to their TD error and reweights them to undo the bias this introduces. A dueling network (Wang et al., 2016) splits the output into a state value and per-action advantages, so the shared value learns from the transitions of every action.

Distributional methods learn the whole distribution of the return rather than its mean, with a Bellman equation for distributions (Bellemare et al., 2017). Lyle et al. (2019) showed that in tabular and linear settings the expected values they learn are those of the ordinary update, so their gains come from how the richer target trains a deep network. Rainbow (Hessel et al., 2018) combined six of these changes, the double estimator of [Section 15.4](#sec_dqn) among them. Its ablation on Atari ranked prioritized replay and multi-step targets as the most important parts, and the double estimator and the dueling head as the least. A later finding points the same way as Lyle et al.: a critic trained with a cross-entropy loss, its scalar target spread over neighboring bins of a discretized return, scales to large networks where the squared loss does not (Farebrother et al., 2024). Dreamer and TD-MPC2, which appear below, train their value functions with such a loss.

vanHasselt et al. (2018) measured how often the deadly triad of [Section 15.4](#sec_dqn) causes trouble in deep Q-networks trained under many settings. Unbounded divergence was rare, but estimates that rose for a while above any achievable return were common; multi-step targets and target networks made such episodes rarer. Two recent designs drop the repairs of [Section 15.4](#sec_dqn) altogether. PQN (Gallici et al., 2025) trains on batches from many parallel environments with layer normalization in the network, and uses neither a replay buffer nor a target network. Streaming methods (Elsayed et al., 2024) learn from each transition once, as it arrives, after normalizing observations and rewards and bounding the size of each update. Replay and a frozen copy are therefore one repair of correlated data and moving targets, not the only one.

### Continuous Control since 2018 <a id="continuous-control-since-2018" name="continuous-control-since-2018"></a>

TD3 (Fujimoto et al., 2018) made three changes to DDPG (Lillicrap et al., 2016), whose deterministic actor climbs its critic's errors: the twin critics that [Section 15.5](#sec_sac) adopted, an actor updated less often than the critics, and noise on the target's action, so that the actor cannot exploit a narrow peak of the critic.

Most progress since has come from taking more gradient steps per environment step, the update ratio of [Section 15.5](#sec_sac), without the critic's estimates running away. REDQ (Chen et al., 2021) keeps a large ensemble of critics and takes the minimum over a random pair of them, which sustains many updates per step. DroQ (Hiraoka et al., 2022) replaces the ensemble by dropout and layer normalization in two critics. CrossQ (Bhatt et al., 2024) is the exception: it matches REDQ at one update per step and has no target networks; its critic uses batch normalization and passes the current and the next state-action pairs through the network in one batch, so that both see the same statistics. BRO (Nauman et al., 2024) scales the critic up to a wide residual network with layer normalization and adds optimistic exploration. The common thread with PQN is normalization inside the critic.

Overestimation is not the only limit on the update ratio. Nikishin et al. (2022) found that agents trained at high ratios overfit their earliest data and then learn poorly from what follows, a primacy bias, and that periodically resetting the networks while keeping the replay buffer restores the ability to learn. With such resets the ratio can be raised much further before the returns stop improving (DOro et al., 2023).

### Models, Imagination and Search <a id="models-imagination-and-search" name="models-imagination-and-search"></a>

The planner of [Section 15.6](#sec_model_based) spends thousands of model evaluations per real step and trusts its model only near the data; the methods below use a learned model differently. Dyna (Sutton, 1990) uses it to imagine extra transitions for a model-free learner, the counted model of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning) driving Q-learning updates between real steps. MBPO (Janner et al., 2019) keeps the imagined rollouts short, a few steps branching from states in the replay buffer, and mixes them into soft actor-critic's batches, so the model's compounding error stays small. REDQ, from the previous topic, matched MBPO's sample efficiency without a model, which suggests that much of MBPO's gain came from more updates per real step.

PETS (Chua et al., 2018) fits an ensemble of probabilistic networks and plans through samples from it with the cross-entropy method. The members agree where the data is dense and disagree elsewhere, so their disagreement marks where a plan should not be trusted. Dreamer (Hafner et al., 2025) learns a recurrent model of the dynamics in a learned latent space, from images, and trains its actor and critic entirely on imagined latent trajectories, with one setting of its hyperparameters across many domains.

Search with a learned value closes the loop of [Section 15.6](#sec_model_based). AlphaZero (Silver et al., 2017; Silver et al., 2018) searches with the rules of the game as its model and a value network at the leaves, and distills the search's choices into the policy. MuZero (Schrittwieser et al., 2020) learns a model that predicts only rewards, values and policies, not observations, and searches in it. TD-MPC2 (Hansen et al., 2024) plans over short horizons in a latent model and closes each plan with a learned value.

A learned model also helps when no new data may be collected, provided the offline learner distrusts it where the data is thin. MOPO (Yu et al., 2020) and MOReL (Kidambi et al., 2020) penalize imagined rewards where an ensemble of models disagrees: the pessimism of [Section 15.7](#sec_offline), applied to a model.

### Offline Methods at Scale <a id="offline-methods-at-scale" name="offline-methods-at-scale"></a>

The penalty of [Section 15.7](#sec_offline) shrinks with the square root of the count of a state-action pair in the log. With continuous actions almost every action a learned policy proposes has a count of zero, so the deep offline methods replace the count by something a network can estimate. They differ in what they constrain:

| method | what it constrains | how |
|:--|:--|:--|
| BCQ (Fujimoto et al., 2019) | the actions the policy may take | a generative model of the logged actions proposes candidates, and the policy picks among them |
| CQL (Kumar et al., 2020) | the values | a loss term lowers $Q$ on the policy's actions and raises it on the logged ones |
| IQL (Kostrikov et al., 2022) | which actions the backup queries | $V$ is fitted to an upper expectile of $Q$ over logged actions only, and the policy is extracted by advantage-weighted regression |
| TD3+BC (Fujimoto & Gu, 2021) | the policy's distance from the data | a cloning term is added to TD3's actor loss |

Return-conditioned sequence models, the other family, are discussed in [Section 15.7](#sec_offline) together with their limits.

Most of these methods fit a Gaussian or deterministic policy, and demonstrations often do not have that shape: human operators solve the same task in several ways, and one Gaussian fitted to two ways averages them into an action that nobody took. Diffusion policies (Chi et al., 2023) clone the demonstrations with the generative models of [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion), which represent several modes at once, and have become the usual form of behavior cloning in robotics. Offline methods then take such a model as the policy and constrain it toward the log as above (Wang et al., 2023), often followed by the online fine-tuning described next.

Many applications have a log and can also collect a little new data. Cal-QL (Nakamoto et al., 2023) calibrates the pessimistic values so that they never fall below those of a reference policy such as the logging policy, which removes the drop in return that overly low values otherwise cause when online fine-tuning begins. RLPD (Ball et al., 2023) skips offline training and runs an off-policy learner online from the start, with half of every batch drawn from the log and with the normalized critics of the previous topics.

### Post-Training Variants <a id="post-training-variants" name="post-training-variants"></a>

[Section 15.8](#sec_rl_sequences) assembles the post-training update from the group weight of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines), PPO's clipped ratio and the KL penalty of [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized), and names DAPO, Dr. GRPO and GSPO. Trained at the scale of reasoning models (Shao et al., 2024; DeepSeekAI, 2025), the update met problems that the one-token task cannot show, and the variants answer them. DAPO (Yu et al., 2025) also averages the loss over all tokens of a batch rather than first within each response, so that a long response counts in proportion to its length, and it shapes the reward of responses cut off at the length limit. Dr. GRPO (Liu et al., 2025) traces two biases to the divisions it removes: dividing by the response length shrinks the per-token penalty of long wrong answers, so training lengthens them, and dividing by the group's standard deviation gives the most weight to prompts whose groups are nearly all right or all wrong. GSPO (Zheng et al., 2025) was introduced for the stability of large mixture-of-experts models, whose per-token ratios are especially noisy.

Process rewards change where the reward comes from. Lightman et al. (2024) trained a reward model on human labels of individual reasoning steps, and it judged solutions better than a model trained on final answers alone. A learned process reward gives each step its own credit, as the prefix values of [Section 15.8](#sec_rl_sequences) do, and brings with it the exploitable errors of a learned reward that [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) measured.

### Beyond the Chapter <a id="beyond-the-chapter" name="beyond-the-chapter"></a>

Four assumptions of these two chapters can fail. When several agents learn at once, each one's environment contains the others, and nothing is stationary; self-play combined with search reached superhuman play in heads-up no-limit poker (Brown & Sandholm, 2017). When the agent sees observations rather than the state, the Markov property of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) fails, and the policy needs memory, a recurrent network or a belief over states (Kaelbling et al., 1998). When tasks change, an agent can learn to adapt to a new task from a few episodes (meta-learning), or learn sub-policies that act over many steps together with a policy that chooses among them (hierarchical learning). When rewards are so sparse that random actions almost never reach one, $\epsilon$-greedy and an entropy bonus explore too slowly, and the agent must seek out what it has not seen. A network keeps no visit counts to turn into the bonus of [Section 14.4](20_chapter_reinforcement-learning-02-exploration.md#sec_exploration), so deep methods substitute a quantity that a network can supply: the pseudo-count of a density model (Bellemare et al., 2016), or the error of a network that predicts the next state (Pathak et al., 2017) or the output of a fixed random network (Burda et al., 2019), each added to the reward where the agent's experience is thin. Alternatively the agent follows one randomly drawn member of an ensemble of value functions for a whole episode, and the members disagree where the data is thin (Osband et al., 2016). Murphy's overview (Murphy, 2025) surveys all four.

### Reference Texts, Benchmarks and Codebases <a id="reference-texts-benchmarks-and-codebases" name="reference-texts-benchmarks-and-codebases"></a>

Alongside the foundational resources of [Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning) (including CleanRL's single-file implementations (Huang et al., 2022) and the catalog of PPO's implementation details (Huang et al., 2022)), the following accompany specific sections of this chapter:

- Chapters 11 to 13 of Sutton and Barto (Sutton & Barto, 2018) treat the $\lambda$-return and eligibility traces of [Section 15.1](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_actorcritic), the actor-critic methods built on them, and the deadly triad of [Section 15.4](#sec_dqn) with what can be proved once one of its three ingredients is dropped; chapter 8 develops Dyna and planning with a learned model ([Section 15.6](#sec_model_based)).
- The controlled study of Engstrom et al. (2020) accompanies [Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo): at matched code-level choices PPO and TRPO perform nearly alike, so much of PPO's practical edge comes from details its objective does not mention.
- The [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) (Raffin et al., 2021) ships tuned hyperparameters per environment for PPO ([Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo)), DQN ([Section 15.4](#sec_dqn)), and SAC ([Section 15.5](#sec_sac)).
- [rliable](https://github.com/google-research/rliable) (Agarwal et al., 2021) provides stratified bootstrap confidence intervals and performance profiles for comparing deep RL runs across a small number of seeds.
- The survey of Levine et al. (2020) continues [Section 15.7](#sec_offline) from the tabular diagnosis to deep offline methods.
- [The RLHF Book](https://rlhfbook.com/) (Lambert, 2026) develops the post-training methods whose update [Section 15.3](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_regularized) and [Section 15.8](#sec_rl_sequences) assemble, at the scale of full language models.

### A Project <a id="a-project" name="a-project"></a>

[Section 15.8](#sec_rl_sequences) assembles the post-training update and applies it to a single group. This project builds the training loop around it and checks it against what the chapter can compute exactly.

1. **The task.** Use the four prompts of the verifier task, answered with two digit tokens as in [Section 15.8](#sec_rl_sequences), so that `04`, `12`, `64` and `81` are the correct responses. The policy is a table of preferences for the tens digit per prompt and for the units digit per prompt and tens digit; the reference is uniform.
2. **The update.** Extend `grpo_step` to two-token responses. For each prompt, sample a group of 16 responses, store their token log-probabilities, and standardize the rewards within the group. Then run $E$ epochs of gradient ascent with step size 1 on the clipped per-token surrogate with $\epsilon_{\textrm{clip}} = 0.2$, averaged over the tokens of the group, minus $\beta$ times the $k_3$ term of [Section 15.8](#sec_rl_sequences); record the clip fraction of each epoch.
3. **The checks.** In the first epoch every ratio equals 1 and the clip fraction is zero, so with $E = 1$ the update is the REINFORCE step with group-standardized weights.
4. **The bar for reuse.** With $\beta = 0$ and the same step size, four epochs per group should reach a success rate of 0.9 with about half the sampled responses that one epoch needs, on every seed you try, while the clip fraction rises from the first epoch to the fourth.
5. **The bar for the penalty.** On the one-token verifier task with the lenient checker of [Section 15.8](#sec_rl_sequences), use the leave-one-out weight of [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) and $\beta = 1/2$, and train until the policy settles. Under the $k_3$ loss the hedge should keep about half of the probability on `8*8`, the maximizer of the objective with the KL in the other direction (exercise [The KL term as a loss](#ex_rl-sequences-kl-loss)); with the penalty folded into the reward it should stay under two percent, the tilted optimum. Explain why the leave-one-out weight is needed for these two numbers, and what group standardization would change.

[Discussions](https://d2l.discourse.group/t/36873)
