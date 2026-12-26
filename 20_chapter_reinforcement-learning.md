# Reinforcement Learning <a id="chap_reinforcement_learning" name="chap_reinforcement_learning"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Markov Decision Processes](#sec_mdp)
  - [The Model](#the-model)
    - [States, Actions and the Transition Kernel](#states-actions-and-the-transition-kernel)
  - [Return, Discount and Horizon](#return-discount-and-horizon)
    - [Discounting and the Effective Horizon](#discounting-and-the-effective-horizon)
    - [The Model as Arrays](#the-model-as-arrays)
    - [Episodes, Termination and Truncation](#subsec_mdp-termination)
  - [The Choice of State](#the-choice-of-state)
    - [State Augmentation](#state-augmentation)
    - [Partial Observability](#partial-observability)
  - [Reward Design](#reward-design)
  - [Two Special Cases](#two-special-cases)
    - [Text Generation as an MDP](#text-generation-as-an-mdp)
    - [The Verifier Task](#the-verifier-task)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Dynamic Programming](#sec_valueiter)
  - [Values and the Bellman Equations](#values-and-the-bellman-equations)
    - [Policies and Values](#policies-and-values)
    - [The Expectation Form](#the-expectation-form)
    - [The Optimality Equation](#subsec_vi_optimality)
    - [Backup Diagrams](#backup-diagrams)
  - [Value Iteration](#subsec_vi_value_iteration)
    - [The Algorithm](#the-algorithm)
    - [Calm Ice](#calm-ice)
    - [Convergence via Contraction](#subsec_vi_contraction)
    - [Slippery Ice](#slippery-ice)
    - [Stopping Rules](#stopping-rules)
  - [Policy Evaluation and Policy Iteration](#policy-evaluation-and-policy-iteration)
    - [Policy Evaluation](#policy-evaluation)
    - [Policy Iteration and Generalized Policy Iteration](#subsec_vi_policy_iteration)
  - [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice)
    - [Monte Carlo Evaluation](#monte-carlo-evaluation)
    - [Success Rates](#success-rates)
    - [Commands That Turn Away from the Goal](#commands-that-turn-away-from-the-goal)
  - [Reward Shaping and the Optimal Policy](#subsec_vi_shaping)
    - [An Approach Bonus](#an-approach-bonus)
    - [Potential-Based Shaping](#potential-based-shaping)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Temporal-Difference Learning](#sec_qlearning)
  - [The Sampled Backup](#the-sampled-backup)
    - [From the Bellman Operator to One Sample](#from-the-bellman-operator-to-one-sample)
    - [One Transition by Hand](#one-transition-by-hand)
    - [Least Squares and Double Sampling](#least-squares-and-double-sampling)
    - [Step Sizes and Convergence](#step-sizes-and-convergence)
    - [Terminal Masking](#terminal-masking)
  - [Q-Learning on the Slippery Lake](#q-learning-on-the-slippery-lake)
    - [The Behavior Policy](#the-behavior-policy)
    - [The Learning Loop](#the-learning-loop)
    - [The Learned Table and the Exact Solution](#the-learned-table-and-the-exact-solution)
    - [Step-Size Schedules Compared](#step-size-schedules-compared)
    - [Feedback between Estimation and Data Collection](#feedback-between-estimation-and-data-collection)
  - [Off-Policy Learning](#off-policy-learning)
    - [The Off-Policy Target and SARSA](#the-off-policy-target-and-sarsa)
    - [Maximization Bias](#maximization-bias)
  - [Planning in a Learned Model](#planning-in-a-learned-model)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Exploration](#sec_exploration)
  - [The Multi-Armed Bandit](#the-multi-armed-bandit)
    - [Arms and Regret](#arms-and-regret)
    - [Greedy and Epsilon-Greedy Rules](#greedy-and-epsilon-greedy-rules)
  - [Optimism and Posterior Sampling](#optimism-and-posterior-sampling)
    - [Upper Confidence Bounds](#upper-confidence-bounds)
    - [Thompson Sampling](#thompson-sampling)
    - [UCB and Thompson Sampling Compared](#ucb-and-thompson-sampling-compared)
    - [The UCB Coefficient](#the-ucb-coefficient)
    - [A Lower Bound on Regret](#a-lower-bound-on-regret)
  - [Exploration in MDPs](#exploration-in-mdps)
    - [A Chain of States](#a-chain-of-states)
    - [Count-Based Bonuses](#count-based-bonuses)
    - [Coverage on the Lake](#coverage-on-the-lake)
  - [Exploration on the Verifier Task](#exploration-on-the-verifier-task)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Learning from Demonstrations](#sec_imitation)
  - [Behavior Cloning](#behavior-cloning)
    - [The Reduction to Classification](#the-reduction-to-classification)
    - [The Policy Container](#the-policy-container)
    - [Fitting the Clone](#fitting-the-clone)
  - [Distribution Shift](#subsec_il_distribution_shift)
    - [Training and Deployment](#training-and-deployment)
    - [Missing Coverage](#missing-coverage)
  - [Compounding Error](#compounding-error)
    - [Quadratic and Linear Error Growth](#subsec_il_error_bounds)
    - [Decomposition of the Clone's Loss](#subsec_il_state_divergence)
  - [Interactive Data Collection](#interactive-data-collection)
    - [Dataset Aggregation](#subsec_il_dagger)
    - [Supervised Fine-Tuning as Behavior Cloning](#subsec_il_sft)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Optimal Control, LQR, and Model Predictive Control](#sec_optimal_control)
  - [Linear-Quadratic Regulation](#linear-quadratic-regulation)
    - [State-Space Dynamics and Quadratic Costs](#state-space-dynamics-and-quadratic-costs)
    - [Exact Continuous Dynamic Programming and the Riccati Recursion](#exact-continuous-dynamic-programming-and-the-riccati-recursion)
    - [The Double Integrator](#the-double-integrator)
  - [Linearizing a Nonlinear System Around an Equilibrium](#linearizing-a-nonlinear-system-around-an-equilibrium)
    - [Analytical Linearization of `Pendulum-v1`](#analytical-linearization-of-pendulum-v1)
    - [Torque Saturation and the Basin of Attraction](#torque-saturation-and-the-basin-of-attraction)
  - [Nonlinear Trajectory Optimization via Iterative LQR](#nonlinear-trajectory-optimization-via-iterative-lqr)
    - [Linearizing Along a Trajectory](#linearizing-along-a-trajectory)
  - [Receding-Horizon Model Predictive Control](#receding-horizon-model-predictive-control)
    - [Open-Loop Plans, Local Feedback Tubes, and Online Re-Planning](#open-loop-plans-local-feedback-tubes-and-online-re-planning)
    - [From Classical Control to Reinforcement Learning](#from-classical-control-to-reinforcement-learning)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Policy Gradient](#sec_policygradient)
  - [Parameterizing the Policy](#parameterizing-the-policy)
    - [Softmax Preferences](#softmax-preferences)
    - [The Score Function](#the-score-function)
  - [The Policy Gradient](#the-policy-gradient)
    - [The Smallest Case](#the-smallest-case)
    - [An Optimization Problem over Trajectories](#an-optimization-problem-over-trajectories)
    - [The Log-Derivative Trick](#the-log-derivative-trick)
    - [Cancellation of the Transition Probabilities](#subsec_pg-cancellation)
    - [The REINFORCE Estimator](#the-reinforce-estimator)
  - [REINFORCE on the Running Examples](#reinforce-on-the-running-examples)
    - [The Verifier Task](#the-verifier-task-2)
    - [The Lake](#the-lake)
  - [The Policy Gradient Theorem](#the-policy-gradient-theorem)
    - [Statement and Proof](#statement-and-proof)
    - [Consequences](#consequences)
  - [Costs and Limitations](#costs-and-limitations)
    - [The On-Policy Data Requirement](#the-on-policy-data-requirement)
    - [Unbiasedness and Variance](#unbiasedness-and-variance)
    - [Plateaus and Convergence](#subsec_pg-nonconcavity)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Baselines and Variance Reduction](#sec_baselines)
  - [The Zero-Mean Identity](#the-zero-mean-identity)
    - [The Zero-Mean Lemma](#the-zero-mean-lemma)
    - [The Conditional Identity](#the-conditional-identity)
  - [Reward-to-Go, Baselines, and Control Variates](#reward-to-go-baselines-and-control-variates)
    - [Reward-to-Go and Causality](#reward-to-go-and-causality)
    - [Baselines](#baselines)
    - [Control Variates](#control-variates)
    - [The Advantage and the Learned Baseline](#the-advantage-and-the-learned-baseline)
  - [Centering, Scaling, and Normalization](#centering-scaling-and-normalization)
    - [Batch Centering versus Variance Scaling](#batch-centering-versus-variance-scaling)
    - [The Leave-One-Out Baseline](#subsec_leave_one_out)
    - [The Group as the Batch](#subsec_baselines_group)
    - [The Loss Divisor](#subsec_pg_loss_divisor)
  - [Five Estimators Compared](#five-estimators-compared)
    - [Estimators at a Frozen Policy](#subsec_five_estimators)
    - [Step Size and Variance in Training](#step-size-and-variance-in-training)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Function Approximation in Reinforcement Learning](#sec_deeprl)
  - [Networks in Place of Tables](#networks-in-place-of-tables)
    - [Tables as Linear Networks on One-Hot States](#tables-as-linear-networks-on-one-hot-states)
    - [The Policy and Value Networks](#the-policy-and-value-networks)
    - [Value Regression](#value-regression)
    - [Time Limits](#time-limits)
  - [REINFORCE on CartPole](#reinforce-on-cartpole)
    - [The Training Loop](#the-training-loop)
    - [CartPole](#cartpole)
    - [The Surrogate Loss](#the-surrogate-loss)
  - [Continuous Actions](#continuous-actions)
    - [The Gaussian Policy](#the-gaussian-policy)
    - [Pendulum](#pendulum)
    - [Score-Function and Pathwise Gradients](#score-function-and-pathwise-gradients)
  - [Generalization across States](#generalization-across-states)
    - [A Probe of State Coupling](#subsec_deeprl_coupling)
    - [Limits of the Monte Carlo Agent](#limits-of-the-monte-carlo-agent)
  - [A Map of the Methods](#a-map-of-the-methods)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)

Every model in this book so far was trained on a dataset that sat still: nothing the model predicted changed which example came next. Now consider a language model working through a mathematics problem. It writes a thousand tokens of reasoning, and only at the end does a checker say whether the answer is right. No token has a label of its own, and each one changes what the model can write next. A controller balancing a pole on a moving cart is in the same position: each push changes the angle it must correct next, and the only reward is the time the pole stays up. [Figure: The loop between an agent and its environment](#fig_rl_agent_env) draws this loop between the decision maker, the *agent*, and the world it acts on, the *environment*.

![The loop between an agent and its environment. At step $t$ the agent, following its policy $\pi$, chooses an action $a_t$ (blue); the environment, governed by its transition probabilities $P$ and reward $r$, returns a reward $r_t$ and the next state $s_{t+1}$ (orange). Repeating the exchange produces the trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](img/mdl-rl-agent-env.svg)

<a id="fig_rl_agent_env" name="fig_rl_agent_env"></a>

Two questions follow: which decisions deserve credit for a reward that arrives late, and how can a learner find good decisions when nobody shows it what they are? Richard Bellman answered the first in the 1950s when the rules are known: score each state by the reward still to come, turning a long horizon into a chain of one-step lookaheads (BellmanDPBook). In the 1980s Andrew Barto, Richard Sutton, and Chris Watkins learned those scores by trial and error (Barto et al., 1983; Sutton, 1988; Watkins, 1989), and Ronald Williams showed how to improve the decision rule—the *policy*—directly from the rewards its attempts earn (Williams, 1992). Because the learner collects its own data, its mistakes change what it learns from next, which also explains why imitation alone falls short when a model never practices recovering from its own errors.

The chapter moves in three stages. First, we formalize Markov decision processes ([Section 14.1](#sec_mdp)), compute exact optimal policies when the rules are known ([Section 14.2](#sec_valueiter)), learn action values from sampled transitions ([Section 14.3](#sec_qlearning)), and quantify exploration regret ([Section 14.4](#sec_exploration)). Next, we study what expert demonstrations miss over long horizons ([Section 14.5](#sec_imitation)) and what continuous dynamic programming becomes under known physics via the Linear-Quadratic Regulator (LQR), iterative LQR (iLQR), and receding-horizon Model Predictive Control (MPC) ([Section 14.6](#sec_optimal_control)). Finally, we optimize policies directly via score-function gradients ([Section 14.7](#sec_policygradient)), cut their variance with baselines and group-relative weights ([Section 14.8](#sec_baselines)), and replace lookup tables with neural networks before mapping out the methods of this chapter and the next ([Section 14.9](#sec_deeprl)).

All examples run in PyTorch and JAX, and most are small enough to check every estimate against an exact solution. [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) continues with bootstrapped critics, experience replay, learned dynamics models, and fixed offline datasets, while the Language Models part treats preference-based post-training in greater depth.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The following freely available resources provide theoretical treatments, courses, implementations, and empirical guidance.

**Textbooks**

- Sutton and Barto, *Reinforcement Learning: An Introduction* (Sutton & Barto, 2018) provides a comprehensive introduction to value methods, policy methods, planning, and function approximation. Sutton and Barto received the 2024 Turing Award for their foundational contributions to reinforcement learning.
- Szepesvári, *Algorithms for Reinforcement Learning* (Szepesvari, 2010) states this chapter's algorithms and their guarantees in under a hundred pages.
- Bertsekas, *A Course in Reinforcement Learning* (Bertsekas, 2025) develops reinforcement learning from the perspective of optimal control and dynamic programming.
- Agarwal, Jiang, Kakade, and Sun, *Reinforcement Learning: Theory and Algorithms* (Agarwal et al., 2019) supplies the sample-complexity rates this chapter states qualitatively.
- Lattimore and Szepesvári, *Bandit Algorithms* (Lattimore & Szepesvari, 2020) is the full theory behind [Section 14.4](#sec_exploration).
- For [Section 14.6](#sec_optimal_control), Kalman (1960) and Anderson & Moore (2007) develop the Linear-Quadratic Regulator (LQR), Differential Dynamic Programming (Mayne, 1966) and iterative LQR (Li & Todorov, 2004) extend backward Riccati passes to nonlinear trajectory optimization, Rawlings et al. (2017) covers constrained receding-horizon Model Predictive Control, and Tedrake (2023) treats underactuated robotics and trajectory optimization.

**Courses**

- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) covers policy gradients, value methods, model-based learning, and offline reinforcement learning at the graduate level.
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) is the course closest in scope to this chapter: foundations, exploration, and policy gradients with their guarantees.
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) covers the practice, imitation and offline methods included.
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) pairs the algorithms with control and physical embodiment.
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) develops the dynamic-programming theory introduced in [Section 14.2](#sec_valueiter).

**Annotated implementations**

- [CleanRL](https://github.com/vwxyzjn/cleanrl) (Huang et al., 2022) provides single-file, benchmarked implementations of the major deep reinforcement learning algorithms discussed after [Section 14.9](#sec_deeprl).
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Raffin et al., 2021) provides library implementations of the same algorithms, with tuned hyperparameters in its accompanying zoo.
- [Gymnasium](https://gymnasium.farama.org/) (Towers et al., 2024) documents the environment interface used throughout these chapters.

**Empirical practice**

- [Spinning Up in Deep RL](https://spinningup.openai.com/) (Achiam, 2018) is a short curriculum from the score function to SAC, written to be read beside running code.
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (Huang et al., 2022) documents how implementation choices omitted from algorithm descriptions affect PPO performance and reproducibility.

## Markov Decision Processes <a id="sec_mdp" name="sec_mdp"></a>

Picture a robot crossing a frozen lake, a program playing a board game, or a language model writing an answer one token at a time. Each choice changes what happens next: the robot slips into a different cell, the game reaches a different position, the answer takes a different turn. The reward may come only at the end, and the same command may have several outcomes. Before we can ask how to act well, we need a way to write such a problem down: what the decision maker knows at each step, what it can do, what follows, and what it is trying to achieve.

Bellman gave this description its form in a 1957 paper on Markovian decision processes (BellmanMDP). His idea was to put everything about the past that matters for the future into a *state*, so that the consequences of an action depend only on the state in which it is taken. That one assumption makes the problem tractable. Once the future depends on the present state alone, a single number per state can say how good it is to be there. The resulting model, the *Markov decision process* (MDP), became a standard tool of operations research (Puterman, 1994). Every method in this chapter and the next works on it, from dynamic programming to the training of language models with a reward.

We work on a sixteen-cell frozen lake, small enough that every quantity can be checked by hand. It still has the feature that makes acting over time hard: on slippery ice the agent often slides somewhere other than where it meant to go. We read the lake's transition table out of a simulator and name its parts, then define the return an agent maximizes and the discount that keeps it finite. We ask what a state must contain, and we examine a bonus that looks helpful but pays the agent for going in circles. A second, even smaller example closes the section: a language model answering arithmetic questions, scored by a checker.

The chapter uses the symbols of [Table: Symbols of the reinforcement-learning chapters](#tab_rl_notation). Those of this section are defined below; the others belong to later sections, which define each where it is first used.

Symbols of the reinforcement-learning chapters. The rows from $V^\pi$ on belong to later sections, and those from $\lambda$ on to [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl). The exploration rate $\epsilon$ and the per-step disagreement $\varepsilon$ are different symbols, and so are a response $y$ and a value target $y_t$. A $\mu$ with a subscript or argument other than 0 is a mean (an arm's, a Gaussian's).

<a id="tab_rl_notation" name="tab_rl_notation"></a>

| Symbol | Meaning | Introduced in |
|:--|:--|:--|
| $\mathcal{S}$, $\mathcal{A}$ | the sets of states and actions | [Section 14.1](#sec_mdp) |
| $s_t$, $a_t$, $r_t$ | the state, action and reward at step $t$ | [Section 14.1](#sec_mdp) |
| $P(s' \mid s, a)$ | transition kernel: the probability of reaching $s'$ from $s$ under action $a$ | [Section 14.1](#sec_mdp) |
| $r(s, a)$ | expected reward of action $a$ at state $s$ | [Section 14.1](#sec_mdp) |
| $\mu_0$ | start-state distribution (for language models, the distribution of prompts) | [Section 14.1](#sec_mdp) |
| $\tau$ | trajectory $(s_0, a_0, r_0, s_1, \ldots)$ | [Section 14.1](#sec_mdp) |
| $\gamma$ | discount factor | [Section 14.1](#sec_mdp) |
| $R(\tau)$ | return of a trajectory, $\sum_t \gamma^t r_t$ | [Section 14.1](#sec_mdp) |
| $T$ | number of steps of an episode, or a time limit | [Section 14.1](#sec_mdp) |
| $\pi(a \mid s)$, $\pi(s)$ | policy: probability of action $a$ at state $s$; the action of a deterministic policy | [Section 14.1](#sec_mdp), [Section 14.2](#sec_valueiter) |
| $\ell(s)$ | Manhattan distance from cell $s$ to the goal | [Section 14.1](#sec_mdp) |
| $\Phi(s)$ | potential of a shaping bonus | [Section 14.1](#sec_mdp) |
| $x$, $y$, $r(x, y)$ | prompt, response, and the verifier's score of the response | [Section 14.1](#sec_mdp) |
| $y_t$ | target of a value update: an estimate of the return from step $t$ | [Section 14.1](#sec_mdp), [Section 14.9](#sec_deeprl) |
| $V^\pi$, $Q^\pi$ | expected return under $\pi$ from a state, from a state-action pair | [Section 14.2](#sec_valueiter) |
| $V^*$, $Q^*$ | the same under an optimal policy | [Section 14.2](#sec_valueiter) |
| $\mathcal{T}$ | Bellman operator: one step of lookahead applied to a vector of values | [Section 14.2](#sec_valueiter) |
| $\delta$, $\delta_t$ | temporal-difference error of one transition, of the transition at step $t$ | [Section 14.3](#sec_qlearning) |
| $\alpha$ | step size of temporal-difference updates | [Section 14.3](#sec_qlearning) |
| $\epsilon$ | exploration rate of $\epsilon$-greedy action selection | [Section 14.3](#sec_qlearning) |
| $\pi_e$ | behavior policy, the one that chooses the actions while a method learns | [Section 14.3](#sec_qlearning) |
| $\kappa$ | weight of the uncertainty bonus | [Section 14.4](#sec_exploration) |
| $K$ | number of responses sampled per prompt | [Section 14.4](#sec_exploration) |
| $\pi_\theta$, $\theta$ | policy with parameters $\theta$ | [Section 14.1](#sec_mdp) (the verifier's preference table), [Section 14.5](#sec_imitation) |
| $d^\pi_t$, $d^\pi_\gamma$ | distribution of $s_t$ under $\pi$; its discounted average over $t$ | [Section 14.5](#sec_imitation), [Section 14.7](#sec_policygradient) |
| $\varepsilon$ | per-step probability that a cloned policy disagrees with the expert | [Section 14.5](#sec_imitation) |
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | continuous state and control; linear dynamics and quadratic cost matrices | [Section 14.6](#sec_optimal_control) |
| $\mathbf{P}_t$, $\mathbf{K}_t$ | Riccati cost-to-go matrix and linear state-feedback gain matrix | [Section 14.6](#sec_optimal_control) |
| $J(\theta)$ | expected return of $\pi_\theta$ | [Section 14.7](#sec_policygradient) |
| $\eta$ | step size of a policy update | [Section 14.7](#sec_policygradient) |
| $\hat{G}_t$ | reward-to-go: the discounted sum of the rewards from step $t$ on | [Section 14.8](#sec_baselines) |
| $b$ | baseline subtracted from a return | [Section 14.8](#sec_baselines) |
| $\eta_V$ | step size of a value-baseline update | [Section 14.8](#sec_baselines) |
| $A^\pi$ | advantage $Q^\pi - V^\pi$ | [Section 14.8](#sec_baselines) |
| $\lambda$ | weight of the $\lambda$-return | [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic) |
| $w$, $w^-$ | parameters of a value network; of its frozen or Polyak-averaged copy | [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic), [Section 15.4](21_chapter_deep-reinforcement-learning.md#sec_dqn) |
| $n$ | depth of an $n$-step target, or of a plan | [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic), [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) |
| $\rho_t$ | importance ratio $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ at step $t$ | [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) |
| $\epsilon_{\textrm{clip}}$ | half-width of the clip band of the ratio | [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) |
| $\Delta_{\textrm{KL}}$ | a KL budget per update | [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) |
| $\pi_{\textrm{ref}}$, $\beta$ | reference policy; weight of the KL penalty, and soft actor-critic's temperature | [Section 15.3](21_chapter_deep-reinforcement-learning.md#sec_regularized), [Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac) |
| $\hat{r}$ | a fitted reward | [Section 15.3](21_chapter_deep-reinforcement-learning.md#sec_regularized), [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) |
| $\nu$ | Polyak rate of a target network | [Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac) |
| $\hat{f}_\phi$ | a learned transition model | [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) |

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

[Figure: The lake](#fig_rl_gridworld) shows the lake: FrozenLake from the Gymnasium suite (Towers et al., 2024), which the tabular sections of this chapter share. The agent starts in the top-left cell and tries to reach the goal at the bottom right, which pays a reward of one. Four cells are holes, and entering a hole or the goal ends the attempt. On *slippery* ice a command moves the agent in the intended direction with probability $1/3$ and in each of the two perpendicular directions with probability $1/3$. A move off the edge of the grid leaves the agent where it is.

![The lake. (a) S marks the start, G the goal, and the gray cells marked H are holes; each cell carries its state index. On calm ice the shortest path takes six moves. (b) One command on slippery ice: from state $s = 9$ the action *down* lands in cell 13, 8 or 10 with probability $1/3$ each. The intended move is one of three equally likely outcomes, and the probabilities sum to one.](img/mdl-rl-gridworld.svg)

<a id="fig_rl_gridworld" name="fig_rl_gridworld"></a>

Consider the agent in cell 9, three moves from the goal. Three of its four commands can slide it into the hole at cell 5, one time in three each. Only *down* cannot, but *down* also slides it sideways two times in three, into cell 8 or 10. Is the safety of *down* worth the steps it loses sliding sideways? To compare commands we need to know where each can lead, what the agent can do from there, and what it receives at the end.

#### States, Actions and the Transition Kernel <a id="states-actions-and-the-transition-kernel" name="states-actions-and-the-transition-kernel"></a>

The *state* of the lake is the agent's cell. The set of states $\mathcal{S} = \{0, 1, \ldots, 15\}$ numbers the cells row by row. The *actions* are the four commands *left*, *down*, *right* and *up*, encoded as 0 to 3; they form the set $\mathcal{A}$. On slippery ice an action determines a distribution over next states, and Gymnasium stores this distribution as a table that we can read directly:

<a id="mdp-states-actions-and-the-transition-kernel-1" name="mdp-states-actions-and-the-transition-kernel-1"></a>

```python
env = gym.make('FrozenLake-v1', is_slippery=True)
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
ARROWS = '<v>^'                        # one glyph per action, for printing
env.unwrapped.P[9][DOWN]
```

The output lists three outcomes, each of the form (probability, next state, reward, terminated). Commanded *down* from cell 9, the agent reaches 8, 13 or 10 with probability $1/3$ each, as in [Figure: The lake](#fig_rl_gridworld). In symbols, this table is the *transition kernel* $P(s' \mid s, a)$, the probability of reaching state $s'$ from state $s$ under action $a$. For each pair $(s, a)$ the numbers $P(\cdot \mid s, a)$ form a distribution, so $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

The fourth ingredient is the *reward*. The simulator pays one for the step that enters the goal and zero for every other step, so the reward of a step depends on where the step lands. We work with its average over the landing cell, the *expected reward* $r(s, a)$ of action $a$ at state $s$; exercise [Expected rewards](#ex_mdp-expected-rewards) shows that the averaging changes no expected return. Together, the four objects form the MDP:

$$
\textrm{MDP}: \quad (\mathcal{S}, \mathcal{A}, P, r).
$$

<p align="right">(14.1.1)</p>

<a id="eq_mdp" name="eq_mdp"></a>

The first three describe the environment. The reward describes the task, and whoever sets the task chooses it, a difference that the section on reward design turns on. Some treatments add the discount factor defined below to this tuple, or let the reward be random or depend on the next state. Our $r(s, a)$ then plays the role of the expected reward, and nothing in this chapter loses generality from the simpler form.

### Return, Discount and Horizon <a id="return-discount-and-horizon" name="return-discount-and-horizon"></a>

The agent starts at a state $s_0$ drawn from a *start-state distribution* $\mu_0$, which for the lake puts all its mass on cell 0. At each step $t$ the agent is at state $s_t$, takes action $a_t$, receives reward $r_t$, and moves to a next state $s_{t+1} \sim P(\cdot \mid s_t, a_t)$. The sequence of these quantities is a *trajectory*,

$$\tau = (s_0, a_0, r_0, s_1, a_1, r_1, s_2, a_2, r_2, \ldots).$$

The reward $r_t$ in a trajectory is the realized one that the simulator pays; the expected reward $r(s_t, a_t)$ is its average given $s_t$ and $a_t$.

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

Why not simply add the rewards? A trajectory can be infinitely long. The policy that always commands *up* never leaves the top row of the lake: *up* runs into the wall, and its two slips move along the row. With a positive reward on every step, the sum along such a trajectory grows without bound. A reward now is also usually worth more than the same reward later. Both concerns lead to a *discount factor* $0 \leq \gamma < 1$, which weights the reward of step $t$ by $\gamma^t$. The *return* of a trajectory is the discounted sum

$$R(\tau) = r_0 + \gamma r_1 + \gamma^2 r_2 + \cdots = \sum_{t=0}^\infty \gamma^t r_t.$$

<p align="right">(14.1.2)</p>

<a id="eq_mdp_discounted_return" name="eq_mdp_discounted_return"></a>

With $\gamma = 0.95$ a reward one step away counts $0.95$, and a reward twenty steps away counts about $0.36$. The goal is to act so that the return is as large as possible on average, over the draws of the kernel, the start state and the agent's own choices. We maximize this *expected return* because it is what many independent attempts collect on average. For a finite MDP with $\gamma < 1$ the problem has a definite answer (Puterman, 1994). There is one policy that is best from every start state at once, and it can be chosen deterministic and independent of time: one command per cell. So the best policy does not depend on where the agent starts, and a start-state distribution concentrated on one cell loses nothing.

The discount also controls how far ahead the agent looks. If every reward satisfies $|r_t| \leq r_{\max}$, discounting keeps the return finite and bounds the part of it that lies beyond step $k$:

$$
\begin{aligned}
|R(\tau)| &\leq \frac{r_{\max}}{1 - \gamma}, \\
\Big| \sum_{t \geq k} \gamma^t r_t \Big| &\leq \frac{\gamma^k \, r_{\max}}{1 - \gamma}.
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

At $\gamma = 0.95$, the discount used throughout this chapter, the horizon is 20 steps, 95 percent of the weight lies within 59 steps, and a goal reached in six moves is worth $\gamma^5 \approx 0.774$. At $\gamma = 0.5$ the same goal is worth about $0.03$. [Figure: Discounting defines an effective horizon](#fig_rl_return_discount) shows these quantities. The discount is part of the task, chosen by its designer: a small $\gamma$ makes the agent short-sighted, but exercise [Planning horizon and model error](#ex_mdp-planning-discount) shows that it can make planning with an inaccurate model more reliable.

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

When every episode ends after finitely many steps, discounting is not needed to keep the return finite, and $\gamma = 1$ is allowed: the return is then the plain sum of the rewards of an episode with $T$ steps. On the lake not every episode ends, since the always-*up* policy circles the top row forever, but $\gamma = 1$ is still safe there: rewards are nonnegative and a trajectory collects at most one. It is not safe in general. With a reward of $+0.05$ per step, the same always-*up* policy would have an infinite undiscounted return. Tasks that never end, such as controlling the heating of a building, therefore use $\gamma < 1$. Maximizing the long-run reward per step is the other common choice for such tasks; this chapter does not treat it.

Gymnasium separates two ways in which an episode can stop. `terminated=True` means that the process entered a terminal state: nothing more can happen, and the value of continuing is zero. `truncated=True` means that recording stopped, usually because of a time limit, while the agent stands in a state from which the process would go on. `gym.make` gives FrozenLake such a limit: after 100 steps the episode ends with `truncated=True`, even if the agent stands on frozen ice from where the goal can still be reached. [Figure: Two ways an episode stops](#fig_rl_termination) shows both cases. The sum of rewards of a truncated episode is therefore not its return, since it misses everything after the cut. A method that estimates the value of continuing from the last state must treat them differently: the value is zero after termination, and after truncation it is whatever the last state is worth, its *value* $V(s)$, the expected return from $s$ on, which [Section 14.2](#sec_valueiter) defines precisely. Every method in this chapter that estimates the value of continuing sets it to zero on `terminated` alone.

![Two ways an episode stops. (a) Terminated: the episode enters the hole $s_8$, a terminal state. Nothing follows, so the value of continuing from it, $V(s_8)$, is zero, and the target for the last step, $y_7$, the return counted from that step, is the last reward $r_7$ alone. (b) Truncated: the 100-step time limit cuts the recording while the agent stands on frozen ice, from where the process would go on. The unrecorded future is worth $V(s_{100})$, the value of continuing from the last recorded state, which is not zero, so an estimate of the return from the last step, $y_{99} = r_{99} + \gamma V(s_{100})$, must include it.](img/mdl-rl-termination.svg)

<a id="fig_rl_termination" name="fig_rl_termination"></a>

### The Choice of State <a id="the-choice-of-state" name="the-choice-of-state"></a>

The kernel $P(s' \mid s,a)$ conditions on the current state and action, and on nothing else. This is the *Markov property*: once the present state is known, the earlier history says nothing more about the next state. It is what keeps the model small. Because the future depends on the present state alone, how good it is to be in a state can be summarized by one number per state, whatever path led there. On the lake the property holds by construction. The simulator samples the next cell from the row `P[s][a]` that we read above and draws each slip afresh. Whether the property holds in general depends on what we call the state.

#### State Augmentation <a id="state-augmentation" name="state-augmentation"></a>

Suppose the recorded state $s_t$ is a vehicle's location and the action $a_t$ is its acceleration. The next location also depends on the current velocity, which the current location alone does not reveal. Velocity can be inferred from two successive locations, so the next location depends on two past ones,

$$s_{t+1} = f(s_t, a_t, s_{t-1}),$$

and the location by itself is not Markov. Defining the state as the pair (location, velocity) resolves the problem: Newtonian dynamics determine the next location and velocity from the current pair and the applied acceleration. The Markov property is therefore a property of how we represent the state, not only of the physical system.

This construction is called *state augmentation*: the state is enlarged until it contains what is needed to predict the future. The enlarged state can be large, and the information it needs can be unknown, too large to store, or impossible to observe. A time limit that is part of the task is a simple case: with 100 steps allowed, the best command in a cell can depend on how many steps remain, and adding that count to the state restores the property (exercise [Time limits](#ex_mdp-time-limits)).

#### Partial Observability <a id="partial-observability" name="partial-observability"></a>

Augmentation requires the added variables to be observable. A poker player cannot see the opponents' cards. When the agent receives an observation $o_t$ that reveals only part of the state, the problem is a *partially observable* MDP. An exact solution tracks the agent's *belief*, the posterior distribution of the hidden state given everything observed so far (exercise [Belief states](#ex_mdp-belief-states)). In practice agents approximate it with memory. Early Atari agents stacked the last few frames, since one frame shows positions but not velocities. Current agents carry a recurrent state or attend over their whole history, as a language model does over its context. The rest of this chapter assumes that the agent observes a Markov state.

### Reward Design <a id="reward-design" name="reward-design"></a>

The states, actions and kernel describe the environment; the reward describes the task, and the designer chooses it. An optimizer maximizes whatever reward is written down, including any difference between that reward and what the designer meant (Krakovna et al., 2020). The lake shows how this happens in a few lines of arithmetic.

FrozenLake's reward is *sparse*: it is zero on every step except the one that enters the goal. An agent that has never reached the goal has seen nothing but zeros, so it is tempting to help it along. Let $\ell(s)$ be the Manhattan distance from cell $s$ to the goal, the number of moves it would take if no hole were in the way, and pay a bonus of $0.3$ for every move that gets closer:

$$\tilde r(s, a, s') = r(s, a) + 0.3\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

The bonus seems to point the agent toward the goal, but it can be collected without ever finishing. Take the two cells next to the goal on the bottom row, 13 and 14, with $\ell = 2$ and $\ell = 1$, and suppose for the moment that the ice is calm. The move from 14 to 13 earns nothing and costs nothing, and the move back earns $0.3$. From cell 14, entering the goal collects $1.3$, the reward and the bonus, and ends the episode. Shuttling to 13 and back instead collects $0.3$ on every second step, forever, which at $\gamma = 0.95$ is worth $0.3\gamma/(1 - \gamma^2) \approx 2.9$. The flaw is that the bonus pays for moving closer but charges nothing for moving away, so it adds up to a positive amount around any loop. Randlov & Alstrom (1998) met the same flaw in a simulated bicycle that was rewarded for progress toward a goal and learned to ride in circles.

A bonus that cannot be collected around a loop must charge for each move away what it pays for the move back. Bonuses of the form

$$\tilde r(s, a, s') = r(s, a) + \gamma \Phi(s') - \Phi(s),$$

<p align="right">(14.1.3)</p>

<a id="eq_mdp_shaping" name="eq_mdp_shaping"></a>

for some function $\Phi: \mathcal{S} \to \mathbb{R}$ called a *potential*, have this property. Around a loop that returns to its start, the differences $\Phi(s') - \Phi(s)$ cancel, so apart from the effect of discounting a loop earns nothing. This construction is called *potential-based shaping*. With $\Phi(s) = -0.3\,\ell(s)$ it pays $0.315$ for the move from 13 to 14 and charges $0.27$ for the move back. Shuttling forever from cell 14 now collects $0.3$ in total, while entering the goal still collects $1.3$: the shaped reward keeps the goal ahead of the loop by exactly the one that the original reward pays. [Figure: Two bonuses on the cells 13 and 14 beside the goal G, on calm ice](#fig_rl_potential_shaping) puts the two bonuses side by side on this loop. Such a bonus is still useful: a potential spreads the goal's reward over the route, which gives a learner a signal long before it first reaches the goal.

![Two bonuses on the cells 13 and 14 beside the goal G, on calm ice. Each arrow carries the shaped reward of its move. (a) The approach bonus pays $0.3$ for the move toward the goal and nothing for the move back, so shuttling forever from cell 14 is worth $2.9$, more than the $1.3$ for entering the goal. (b) The potential $\Phi = -0.3\,\ell$ pays $0.315$ for the move toward the goal and charges $0.27$ for the move back. Shuttling is now worth only $0.3$, and entering the goal is the better choice.](img/mdl-rl-potential-shaping.svg)

<a id="fig_rl_potential_shaping" name="fig_rl_potential_shaping"></a>

One condition remains: the potential must be zero at the terminal states. The simulator stops at a terminal state, so a nonzero potential there would leave a final term that depends on which terminal state the episode ends in, and when. Such a term can change which behavior is best. Our $\Phi = -0.3\,\ell$ is zero at the goal but not at the holes, so it must be set to zero there. What the approach bonus does to the best policy on slippery ice is computed in [Section 14.2](#sec_valueiter), which also proves that the potential form leaves the best policy unchanged.

### Two Special Cases <a id="two-special-cases" name="two-special-cases"></a>

Two kinds of MDP recur in this chapter, because each removes one difficulty of the lake. When there is only one state, each round consists of choosing an action and observing a reward, and no action affects the future. This is the *multi-armed bandit*, named after a row of slot machines whose payout rates a player must discover by playing; it isolates the question of which actions to try, which [Section 14.4](#sec_exploration) studies. The second case keeps the future but removes the randomness of the transitions, and it describes a language model writing a response.

#### Text Generation as an MDP <a id="text-generation-as-an-mdp" name="text-generation-as-an-mdp"></a>

A language model that writes a response one token at a time fits the MDP with simple dynamics. The state is the prompt together with the tokens written so far, the action is the next token, and the transition appends that token to the state with probability one. The reward arrives once, when the response is complete: a checker called a *verifier* compares the response with a known answer, or a learned model scores it. Two properties set this MDP apart from the lake. The transitions are deterministic, so all randomness comes from the policy. And the state is the whole prefix, so no state is ever visited twice, and the states form a tree rooted at the prompt.

With deterministic transitions, a single reward at the end, and no revisits, the expected return depends only on the probability that the policy gives to each complete response. Nothing is lost by treating the whole response as one action chosen at the prompt. The MDP then collapses to one step: the prompt $x$, drawn from a distribution $\mu_0$ over prompts, is the state; a complete response $y$ is the action; and the verifier's score $r(x, y)$ is the reward. This is why methods for language models can score and update whole responses. [Section 15.8](21_chapter_deep-reinforcement-learning.md#sec_rl_sequences) returns to the token-level view.

#### The Verifier Task <a id="the-verifier-task" name="the-verifier-task"></a>

We make the one-step view concrete with an instance small enough to compute exactly, the second running example of this chapter. It has four arithmetic prompts and nine candidate responses shared by all of them. The verifier pays one when a response equals the prompt's answer exactly, and zero otherwise. Two of the prompts, `8*8` and `9*9`, have no correct candidate, so no policy can score more than $0.5$ on average over the prompts. The ninth candidate, "one of 4, 12, 64 or 81", lists every answer at once. The exact-match verifier rejects this *hedge*, but a lenient checker that accepts any response containing the answer would pay it on every prompt, the problem of reward design in another form.

The policy stands in for a pretrained language model. It is a table $\theta$ of preferences with one row per prompt and one column per response, turned into probabilities by a softmax over each row, $\pi(y \mid x) \propto \exp \theta_{xy}$, as in softmax regression. The reference table $\theta_{\textrm{ref}}$ is zero except for the hedge column, which is $-4$. A reference response is therefore one of the eight ordinary candidates with probability about $1/8$ each, and the hedge with probability about $0.2$ percent. The class `VerifierTask` collects these pieces. Its method `verify(x, y)` is the checker, and its attribute `R` holds the checker's rewards as a table, one row per prompt and one column per response. Its method `policy(theta)` applies the softmax to each row of a preference table. Its method `success(pi)` is the expected score of one sampled response, averaged over the four prompts: the expected return of this one-step MDP, with $\mu_0$ uniform over the prompts. An optional `reward` argument scores the policy under another checker instead. Training changes the table; here we only score the reference:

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

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   which is `mdp.P.mean(axis=1)`.
    1. `from_gym` accumulates probabilities with `+=` because several of
       Gymnasium's outcomes for one state-action pair can lead to the same
       next state. Find every pair at which this happens, and explain from
       [Figure: The lake](#fig_rl_gridworld) why these pairs and no others. If the line
       that fills `P` assigned with `=` instead, which rows of `mdp.P` would
       no longer sum to one, and what would they sum to?
    1. Let $d^\pi_t$ be the distribution of $s_t$, starting from
       $d^\pi_0 = \mu_0$, the point mass on state 0, so that
       $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$. Plot, for
       $t \leq 30$, the probability that the agent has reached the goal, the
       probability that it has fallen into a hole, and the probability that
       its episode is still running. What are the limits as
       $t \to \infty$?
    1. Ignoring the time limit of `env`, show that the mean episode length
       equals $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$. Run
       10,000 episodes of `env` with the random policy, and compare the
       fraction of episodes that reach the goal and the mean episode length
       with the values that $d^\pi_t$ predicts. The 100-step limit of
       `env` ends a random episode with probability below $10^{-8}$, so it
       does not affect the comparison.

1. <a id="ex_mdp-expected-rewards" name="ex_mdp-expected-rewards"></a>**Expected rewards.** Gymnasium attaches its reward to the transition:
   entering the goal pays one. `from_gym` replaces this reward
   $\rho(s, a, s')$ by its expectation
   $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$.
    1. Show that for every policy and every start state the expected
       discounted return is the same whether step $t$ pays
       $\rho(s_t, a_t, s_{t+1})$ or $r(s_t, a_t)$. Extend the argument to a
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

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       and that the ratio of the two sides tends to one as $\gamma \to 1$.
       Use the inequality to explain the step counts of
       [Figure: Discounting defines an effective horizon](#fig_rl_return_discount) at $\gamma = 0.5$, $0.9$ and $0.99$.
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
       $\arg\max_a r(s, a)$ at every state maximizes the expected discounted
       return from every start state.
    1. Construct an MDP with two states and two actions in which this
       greedy policy is optimal for small $\gamma$ and not for large
       $\gamma$, and find the value of $\gamma$ at which the optimal action
       changes.

1. <a id="ex_mdp-belief-states" name="ex_mdp-belief-states"></a>**Belief states.** ● In a partially observable MDP the agent receives
   an observation $o_t$, drawn with probability $O(o_t \mid s_t)$, instead
   of the state $s_t$. Its *belief*
   $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ is the
   posterior over the hidden state given everything observed so far
   (Kaelbling et al., 1998).
    1. Using the Markov property of the hidden states, derive the update

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. Show that the belief is a Markov state: given $\beta_t$ and $a_t$, the
       distribution of $\beta_{t+1}$ and the expected reward do not depend on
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
   estimated from data, $\gamma' < \gamma$ can yield a better policy than
   $\gamma' = \gamma$. Let $V^\pi_\gamma(s)$ be the expected discounted
   return from $s$ under policy $\pi$ and discount $\gamma$. Part (b) uses
   the value iteration and exact policy evaluation of [Section 14.2](#sec_valueiter)
   (`d2l.value_iteration` and `TabularMDP.policy_value`).
    1. Let rewards lie in $[0, r_{\max}]$ and let $\gamma' \leq \gamma$.
       Show that for every policy $\pi$ and state $s$

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       and conclude that on the true model the policy that is optimal for
       $\gamma'$ loses at most this amount under $\gamma$.
    1. Reproduce their experiment at small scale with `TabularMDP`. Draw 100
       random MDPs with 10 states and 2 actions: for each state-action pair,
       choose 5 next states uniformly without replacement, give them weights
       drawn uniformly from $[0, 1]$, and normalize; draw each $r(s, a)$
       uniformly from $[0, 1]$. For each MDP and each
       $n \in \{2, 5, 10, 20\}$, build 20 estimated kernels $\hat P$ from $n$
       next states sampled per pair, keeping the true $r$. Compute the
       optimal policy of each estimated model for
       $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$, evaluate it on the true
       model at $\gamma = 0.99$, and average the loss
       $V^*_\gamma(s) - V^\pi_\gamma(s)$ over states, kernels and MDPs,
       where $V^*_\gamma$ is the value of the optimal policy of the true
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

Fix a policy. An agent that starts from $s_0$ draws $a_t \sim \pi(\cdot \mid s_t)$, moves to $s_{t+1} \sim P(\cdot \mid s_t, a_t)$, and collects the discounted return $\sum_t \gamma^t r(s_t, a_t)$ of [Section 14.1](#sec_mdp). Different runs give different trajectories, so we score the start state by the average return,

$$V^\pi(s_0) = \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=0}^\infty \gamma^t r(s_t, a_t) \Big].$$

This is the *value function* of $\pi$. The start state is arbitrary, so $V^\pi$ assigns a number to every state: the reward an agent that follows $\pi$ from there can expect to collect. On the lake the only reward is the one for entering the goal, so $V^\pi(s)$ is the probability of reaching the goal from $s$, with each success weighted by $\gamma^t$ for the step $t$ on which it enters the goal.

The question at cell 9 compares commands, while $V^\pi$ averages over them. The *action value* pins the first action and follows the policy afterwards:

$$
\begin{aligned}
Q^\pi(s_0, a_0) &= r(s_0, a_0) \\
&\quad + \mathbb{E}_{a_t \sim \pi(\cdot \mid s_t),\ s_{t+1} \sim P(\cdot \mid s_t, a_t)} \Big[ \sum_{t=1}^\infty \gamma^t r(s_t, a_t) \Big].
\end{aligned}
$$

The sum starts at $t = 1$ because the first reward is fixed by $a_0$: take the given action for one step, then follow the policy forever. Averaging the action value over the policy's own first action gives back the value,

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, Q^\pi(s, a) \quad \textrm{for all } s \in \mathcal{S}.$$

Thus $V^\pi(s)$ is a weighted average of the numbers $Q^\pi(s, \cdot)$ and never exceeds the largest of them: $\max_a Q^\pi(s, a) \geq V^\pi(s)$, with equality only if the policy puts all its probability on actions that attain the maximum. Every improvement step in this section starts from this inequality.

#### The Expectation Form <a id="the-expectation-form" name="the-expectation-form"></a>

The values are defined by infinite sums, but the Markov property ties each one to its neighbors. Split a trajectory after its first transition. The first part contains the action $a_0$, the reward $r(s_0, a_0)$ and the next state $s_1$; the rest is a trajectory that starts at $s_1$. By the Markov property the expected return of the rest depends on the past only through $s_1$, and it equals $V^\pi(s_1)$. The value at $s_0$ is therefore the expected immediate reward plus the discounted expected value of the next state:

$$V^\pi(s_0) = \mathbb{E}_{a_0 \sim \pi(\cdot \mid s_0)} \Big[ r(s_0, a_0) + \gamma\ \mathbb{E}_{s_1 \sim P(\cdot \mid s_0, a_0)} \Big[ V^\pi(s_1) \Big] \Big].$$

<p align="right">(14.2.1)</p>

<a id="eq_dynamic_programming" name="eq_dynamic_programming"></a>

The outer expectation averages over the policy's choice of $a_0$; the inner one averages over the environment's next state $s_1$ given that action. For finite state and action spaces, the expectations are sums:

$$
\begin{aligned}
V^\pi(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$

<p align="right">(14.2.2)</p>

<a id="eq_dynamic_programming_val" name="eq_dynamic_programming_val"></a>

Conditioning also on the first action gives the corresponding equation for the action value:

$$
\begin{aligned}
Q^\pi(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s')\ Q^\pi(s', a'), \\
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

**Proposition (a uniformly optimal policy exists).** *In a finite MDP with discount $0 \leq \gamma < 1$ there is a deterministic, stationary policy $\pi^*$ that is optimal at every state simultaneously: $V^{\pi^*}(s) \geq V^\pi(s)$ for all $s \in \mathcal{S}$ and all policies $\pi$, including stochastic policies and policies that depend on the history* (Puterman, 1994).

The value of a policy that depends on the history is defined by the same expected return. We write $V^* \equiv V^{\pi^*}$ and $Q^* \equiv Q^{\pi^*}$, and ask which equation $V^*$ satisfies. Two comparisons give the answer. First, the expectation equation of $\pi^*$ says that $V^*(s)$ equals the bracket $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ of the action $a = \pi^*(s)$, so $V^*(s)$ cannot exceed the largest bracket. Second, a policy that takes some action $a$ at $s$ once and follows $\pi^*$ afterwards has value equal to the bracket of $a$; by the proposition no policy beats $\pi^*$, so no bracket exceeds $V^*(s)$. Together, the two comparisons say that $V^*(s)$ is the largest bracket:

$$
\begin{aligned}
V^*(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S}.
\end{aligned}
$$

<p align="right">(14.2.4)</p>

<a id="eq_bellman_optimality" name="eq_bellman_optimality"></a>

This is the *Bellman optimality equation* (BellmanDPPaper; BellmanDPBook). In words, the value of a state under optimal play is the value of the best first move followed by optimal play from wherever that move leads. Unlike the expectation form, the equation mentions no policy: it is an equation in the unknown table $V^*$, and it is nonlinear because of the maximum. The first comparison also shows that the action $\pi^*(s)$ attains the maximum. Given $V^*$, an optimal action is therefore found by one look-ahead with the model:

$$\pi^*(s) = \underset{a \in \mathcal{A}}{\mathrm{argmax}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^*(s') \Big].$$

<p align="right">(14.2.5)</p>

<a id="eq_optimal_policy" name="eq_optimal_policy"></a>

The action-value version of [Eq. 14.2.4](#eq_bellman_optimality) follows by inserting $V^*(s') = \max_{a'} Q^*(s', a')$ into the bracket:

$$Q^*(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q^*(s', a').$$

<p align="right">(14.2.6)</p>

<a id="eq_bellman_optimality_q" name="eq_bellman_optimality_q"></a>

The two forms differ in what extraction needs. From $Q^*$ the optimal action is $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$, with no model, whereas extraction from $V^*$ through [Eq. 14.2.5](#eq_optimal_policy) needs $P$ and $r$. The difference matters as soon as the model is unknown. When the model is known, the one-step look-ahead of [Eq. 14.2.5](#eq_optimal_policy) can also be extended to many steps. Programs that play board games search many moves ahead, with the rules of the game as the model (Silver et al., 2018) or with a model they learn (Schrittwieser et al., 2020).

#### Backup Diagrams <a id="backup-diagrams" name="backup-diagrams"></a>

The four equations share one structure: the value at a root is assembled from the values one step below it. [Figure: Backup diagrams](#fig_rl_backups) draws them side by side. The last diagram shows what a learner must do without the model: it cannot average over the environment's next states, so it uses the one transition it observed.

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

The optimality equation defines $V^*$ only implicitly. To compute it, read the right-hand side of [Eq. 14.2.4](#eq_bellman_optimality) as a map: the *Bellman optimality operator* $\mathcal{T}$ takes any table $V: \mathcal{S} \to \mathbb{R}$ and returns the table of best brackets,

$$(\mathcal{T}V)(s) = \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V(s') \Big].$$

<p align="right">(14.2.7)</p>

<a id="eq_bellman_operator" name="eq_bellman_operator"></a>

The optimality equation says $V^* = \mathcal{T}V^*$: the optimal value function is a *fixed point* of $\mathcal{T}$. The simplest way to look for a fixed point is to apply the map over and over. Start from $V_0 = 0$ and sweep

$$
\begin{aligned}
V_{k+1}(s) &= \max_{a \in \mathcal{A}} \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V_k(s') \Big], \\
&\quad \textrm{for all } s \in \mathcal{S},
\end{aligned}
$$

<p align="right">(14.2.8)</p>

<a id="eq_value_iteration" name="eq_value_iteration"></a>

that is, $V_{k+1} = \mathcal{T}V_k$. This is *value iteration* (BellmanDPBook). Each sweep performs one backup per state-action pair and keeps the best one per state. In code the sweep is one line, because `backup` computes all the brackets at once. The function returns every iterate, so that we can watch the values move:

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

The iterates are more than stepping stones on the way to $V^*$. Each one answers a question of its own. Suppose that the agent has only $k$ steps left to act, and that nothing is paid afterwards. With no steps left it can collect nothing, which is $V_0 = 0$. With one step left the best it can do is the largest expected immediate reward, $\mathcal{T}V_0$, and by induction $V_k = \mathcal{T}V_{k-1}$ is the best expected return over $k$ steps. This is *finite-horizon* dynamic programming. A problem that ends after $H$ steps is solved backward from its end: if $V_t$ denotes the best return from step $t$ on, then $V_H = 0$, or the terminal reward if one is paid, and $V_t = \mathcal{T}V_{t+1}$. One thing changes against the stationary case. The value depends on the time as well as on the state, and so does the best action: a safe detour that is optimal in the long run may not be worth taking when few steps remain. [Section 14.6](#sec_optimal_control) solves its control problems in this backward form.

#### Calm Ice <a id="calm-ice" name="calm-ice"></a>

The smallest case is the lake without slips, where every command does what it says. The goal's reward is paid on the move into the goal, so a cell one move from the goal has value 1. A cell two moves away has value $\gamma$, because its best move reaches a cell of value 1 one step later. In general a cell whose shortest route around the holes takes $j$ moves has value $V^*(s) = \gamma^{j-1}$. Value iteration from $V_0 = 0$ finds these values one ring at a time. After sweep $k$, the cells within $k$ moves of the goal have nonzero values, each already final, and the others are still zero. [Figure: Value iteration on calm FrozenLake, whose values have a closed form](#fig_rl_value_wavefront) shows the first six sweeps.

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

All three answers rest on one property of $\mathcal{T}$: it brings any two tables closer together. We measure the distance between tables in the sup norm $\|V\|_\infty = \max_{s} |V(s)|$, the largest disagreement at any state.

**Proposition (the Bellman operator is a $\gamma$-contraction).** *For any two tables $V, V': \mathcal{S} \to \mathbb{R}$,*

$$\|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma\, \|V - V'\|_\infty.$$

**Proof.** Fix $s$ and write $f(a)$ and $g(a)$ for the bracketed terms in $(\mathcal{T}V)(s)$ and $(\mathcal{T}V')(s)$. For every $a$, $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$, because the probabilities are nonnegative and sum to one. The difference between two maxima is bounded by the largest difference of their inputs, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$, so $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ for every $s$. $\blacksquare$

Thus one sweep shrinks the largest disagreement between any two tables by at least the factor $\gamma$, whatever the tables are. Applied to $V_k$ and to $V^*$, which $\mathcal{T}$ leaves in place, it says that every sweep shrinks the error of value iteration by at least $\gamma$. [Figure: Value iteration converges because the Bellman operator $\mathcal T$…](#fig_rl_contraction) shows this on an MDP with two states, where a table is a point in the plane.

![Value iteration converges because the Bellman operator $\mathcal T$ is a contraction in the sup norm. The MDP has two states; in each the agent may stay or switch, staying in $s_1$ pays 1, every other choice pays 0, and $\gamma = 0.8$, so $V^* = (5, 4)$. The squares are the sup-norm balls of radius $\gamma^k r_0$ around $V^*$, where $r_0 = \|V_0 - V^*\|_\infty = 7$ for the start $V_0 = (-2, 3)$, and sweep $k$ lands inside the $k$-th square.](img/mdl-rl-contraction.svg)

<a id="fig_rl_contraction" name="fig_rl_contraction"></a>

Four consequences follow. The first is that the fixed point is unique. If $V$ and $V'$ are both fixed points, then $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$, which for $\gamma < 1$ forces $V = V'$. So $V^*$ is the only solution of the optimality equation.

The second is that value iteration converges from any start at a geometric rate. Write $e_k = \|V_k - V^*\|_\infty$ for the error after $k$ sweeps. Then

$$e_k = \|\mathcal{T}V_{k-1} - \mathcal{T}V^*\|_\infty \leq \gamma\, e_{k-1} \leq \cdots \leq \gamma^k e_0,$$

so the error falls below $10^{-6}$ after at most $\log(e_0/10^{-6})/\log(1/\gamma)$ sweeps. For $\gamma$ near one the denominator is about $1-\gamma$, and the sweep count grows in proportion to the effective horizon $1/(1-\gamma)$ of [Section 14.1](#sec_mdp).

The third is that the iterates certify their own accuracy. The error $e_k$ cannot be observed, since $V^*$ is what we are computing, but the change between consecutive iterates can, and it bounds the error (exercise [Stopping certificate](#ex_value-iter-certificate) derives the bound):

$$\|V_k - V^*\|_\infty \leq \frac{\gamma}{1 - \gamma}\, \|V_k - V_{k-1}\|_\infty.$$

<p align="right">(14.2.9)</p>

<a id="eq_vi_certificate" name="eq_vi_certificate"></a>

The right-hand side depends only on the last two iterates, so value iteration can stop as soon as it falls below the target.

The fourth concerns policies. Replacing the maximum in $\mathcal{T}$ by the average under a fixed policy $\pi$ gives the operator $\mathcal{T}^\pi$, which maps a table $V$ to the right-hand side of the expectation equation [Eq. 14.2.2](#eq_dynamic_programming_val) with $V$ in place of $V^\pi$. The proof above, with an average in place of the maximum, shows that $\mathcal{T}^\pi$ is a $\gamma$-contraction too, so $V^\pi$ is its unique fixed point (Puterman, 1994; Bertsekas, 2025). Now let $\pi$ be greedy with respect to $V^*$, as in [Eq. 14.2.5](#eq_optimal_policy). Then $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$, so $V^*$ is the fixed point of $\mathcal{T}^\pi$, which is $V^\pi$. Every greedy policy of $V^*$ is therefore optimal, whichever way ties between maximizing actions are broken, and extracting a policy with `argmax` is safe.

All four consequences need $\gamma < 1$. At $\gamma = 1$ the proof shows only that $\mathcal{T}$ does not increase distances, and both uniqueness and convergence can fail (exercise [The undiscounted lake](#ex_value-iter-undiscounted-lake)). The always-*up* policy of [Section 14.1](#sec_mdp), which never ends its episode, shows how: with a reward of $0.05$ per step, its undiscounted values would grow by $0.05$ with every sweep and never converge. Problems in which every policy ends its episodes with probability one, called stochastic shortest-path problems, keep a unique solution at $\gamma = 1$ once the values of the terminal states are fixed at zero (Bertsekas, 2025).

#### Slippery Ice <a id="slippery-ice" name="slippery-ice"></a>

We now run value iteration on the slippery lake. After 1,000 sweeps the guarantee $\gamma^{1000} e_0$ is below $10^{-22}$, so we take the last iterate as $V^*$ and extract its greedy policy $\pi^*$ by [Eq. 14.2.5](#eq_optimal_policy). The cell checks the equation of cell 14 with the computed values, prints the action values $Q^*(9, \cdot)$ of the question in cell 9, and draws the values and greedy commands of both lakes:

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

The equation of cell 14 holds with $V^*(13) = 0.509$: $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, the same number on both sides. The question of cell 9 has its answer. Commanding *down* is worth $0.375$, against $0.289$ for *right*, the better of the commands that risk the hole: the safety of *down* is worth the sideways slips. Compared with calm ice, the slips lower every value. The start cell falls from $0.774$ to $0.180$, and even cell 14, beside the goal, is worth $0.724$ rather than $1$. The commands change as well. In four cells the slippery optimum points away from the goal, and in several others into a wall; [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice) explains each of them.

How fast did the sweeps converge? The cell below plots the error $e_k$ of the first 170 sweeps against the guarantee $\gamma^k e_0$, with the tolerance $10^{-6}$ as a dashed line, and asserts that the guarantee is never violated:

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

On a logarithmic scale a geometric decay is a straight line. The guarantee falls by $\gamma = 0.95$ per sweep; from $e_0 = V^*(14) = 0.724$ it reaches $10^{-6}$ at sweep 264. The measured error falls faster, by about $0.92$ per sweep, and crosses the dashed line at sweep 158. The guarantee holds for every MDP with this discount, so neither the number of cells nor their distance from the goal enters it (exercise [Measured contraction rate](#ex_value-iter-contraction-rate) explains the faster rate).

#### Stopping Rules <a id="stopping-rules" name="stopping-rules"></a>

An implementation cannot watch the true error, since it does not know $V^*$. It must stop on something it can see. The cell compares two observable rules with the truth: stop when the sweep-to-sweep change $\|V_k - V_{k-1}\|_\infty$ falls below $10^{-6}$, or when the certificate [Eq. 14.2.9](#eq_vi_certificate) does:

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
V^\pi_{k+1}(s) &= \sum_{a \in \mathcal{A}} \pi(a \mid s) \Big[ r(s, a) + \gamma\ \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\ V^\pi_k(s') \Big], \\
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

Without the maximum the equations are linear, and a table admits a direct solution. Write $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ for the kernel under $\pi$, the probability of moving from $s$ to $s'$ in one step when the action is drawn from $\pi$, and $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ for its expected reward. Then [Eq. 14.2.2](#eq_dynamic_programming_val) reads $V^\pi = r_\pi + \gamma P_\pi V^\pi$, whose solution is

$$V^\pi = (I - \gamma P_\pi)^{-1} r_\pi.$$

<p align="right">(14.2.11)</p>

<a id="eq_policy_value_solve" name="eq_policy_value_solve"></a>

The matrix $I - \gamma P_\pi$ is invertible for $\gamma < 1$, because $\gamma P_\pi$ shrinks every vector in the sup norm; exercise [Policy evaluation as a linear system](#ex_value-iter-linear-system) reads its inverse as discounted visit counts. For a table, one linear solve gives $V^\pi$ exactly. The sweeps do the same work one contraction at a time, and they are the form that extends to problems too large to solve directly. We add the solve to `TabularMDP`:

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

Both methods give $0.0078$. The `einsum` forms $P_\pi$ by averaging the kernel's rows over the actions with the policy's probabilities. The solve needs $\gamma < 1$ on these arrays: `from_gym` stores each terminal state as a state whose actions lead back to itself, so at $\gamma = 1$ the matrix $I - P_\pi$ has a zero row there and is singular. Quantities at $\gamma = 1$, such as probabilities of reaching the goal, therefore use the sweeps.

#### Policy Iteration and Generalized Policy Iteration <a id="subsec_vi_policy_iteration" name="subsec_vi_policy_iteration"></a>

Evaluation and the greedy step together suggest a different algorithm, due to Howard (1960): evaluate the current policy exactly, act greedily with respect to its values, and repeat. The greedy step rests on the inequality $\max_a Q^\pi(s, a) \geq V^\pi(s)$ from the start of the section, applied at every state at once.

**Proposition (policy improvement).** *Let $\pi$ be any policy and let $\pi'$ be greedy with respect to $V^\pi$, that is, $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Then $V^{\pi'}(s) \geq V^\pi(s)$ at every state, and if equality holds everywhere, then both policies are optimal.*

**Proof.** Greediness says that one step of $\pi'$ followed by the values of $\pi$ is at least as good as one step of $\pi$: $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. The operator $\mathcal{T}^{\pi'}$ is monotone, since its coefficients are probabilities: $V \leq U$ at every state implies $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. Applying it repeatedly gives $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$, and the sequence converges to the unique fixed point of $\mathcal{T}^{\pi'}$, which is $V^{\pi'}$. If $V^{\pi'} = V^\pi$, the first line reads $\mathcal{T}V^\pi = V^\pi$, so $V^\pi$ solves the optimality equation; its only solution is $V^*$, so $\pi$ is optimal. $\blacksquare$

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

The assertion checks that policy iteration and value iteration agree on $V^*$ to twelve decimal places. The next cell counts the work each did. A backup is one evaluation of the bracket for one state-action pair, so a sweep of value iteration costs $|\mathcal{S}||\mathcal{A}| = 64$ backups:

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

Policy iteration needed two exact solves. The greedy policy of the uniform policy's values is already $\pi^*$, and the second round only confirms that the greedy step gains nothing. Value iteration needed 10,496 backups to certify its values, but its greedy policy was already $\pi^*$ after 14 sweeps, or 896 backups. A policy depends only on which action value is largest, so it can settle long before the values do. Each round of policy iteration solves a linear system in 16 unknowns, which is cheap here; with many states, the cubic cost of a solve is what makes sweeps preferable (exercise [Backup budgets](#ex_value-iter-backup-budgets) compares the costs).

Evaluation and improvement need not alternate in complete phases. *Generalized policy iteration* is the name for any scheme that interleaves steps that move the values toward $V^\pi$ with steps that move the policy toward the greedy one (Sutton & Barto, 2018). Policy iteration completes each evaluation before it improves; value iteration improves after a single sweep of evaluation. Methods that learn from experience take smaller and noisier steps of the same two kinds, computed from sampled transitions instead of the model. [Figure: Generalized policy iteration](#fig_rl_gpi) draws four such schemes.

![Generalized policy iteration. The line $V = V^\pi$ holds the value estimates that are exact for their policy, the line $\pi = \mathrm{greedy}(V)$ the policies that are greedy for their estimate, and both hold only at $(V^*, \pi^*)$. From the same start, policy iteration evaluates all the way to the first line before each improvement, value iteration takes one sweep toward it, sampled backups take short noisy steps, and methods that update a policy and its value estimate together move both coordinates a little at once. The axes stand for the spaces of value functions and policies; the drawing is schematic.](img/mdl-rl-gpi.svg)

<a id="fig_rl_gpi" name="fig_rl_gpi"></a>

### The Optimal Policy on Slippery Ice <a id="subsec_vi_slippery_ice" name="subsec_vi_slippery_ice"></a>

The values say that $\pi^*$ is the best policy. How much better is it than the obvious alternative, the shortest path of calm ice, and why does it point away from the goal in four cells? We answer both questions exactly from the model, and check the answers by simulation.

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

The same probability can be computed from the model. At $\gamma = 1$, $k$ sweeps of policy evaluation from $V_0 = 0$ add up the expected rewards of the first $k$ steps. The only reward is the one for entering the goal, so the $k$-th iterate at $s_0$ is the probability of reaching the goal within $k$ steps, and $k = 100$ matches the simulator's limit. We build the model with $\gamma = 1$ as `lake1` and compute the probability for $\pi^*$, for `shortest` and for the uniform policy, each with a 2,000-episode Monte Carlo estimate beside it:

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

The optimal policy reaches the goal within 100 steps with probability $0.730$, the shortest-path policy with probability $0.045$, about one sixteenth as often, and the random walker with probability $0.014$. Each Monte Carlo estimate differs from its exact value by no more than sampling noise explains: the standard error of 2,000 episodes is about one percentage point at $0.73$ and a quarter of a point at $0.014$. The time limit costs $\pi^*$ a little, because its cautious commands make for long episodes and some that would reach the goal after more than 100 steps are cut off.

#### Commands That Turn Away from the Goal <a id="commands-that-turn-away-from-the-goal" name="commands-that-turn-away-from-the-goal"></a>

Why does the shortest path fail so badly? We look at each of the eleven frozen cells where the agent acts and ask two things: where the command of $\pi^*$ points, and how likely each policy's command is to move the agent into a hole on the next step. The direction is read from the calm-ice values: a command moves toward the goal if its calm-ice successor has a larger value `V_calm`, into a wall if the successor is the cell itself, and away from the goal otherwise; a move into a hole or the goal counts as away, since both have value zero on calm ice. The array `risk[s, a]` holds the one-step hole probability $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$:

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

In four cells, 2, 6, 8 and 10, the optimal policy points away from the goal. At cells 8 and 10 the commands toward the goal can lead into a hole, 12 below cell 8 and 11 beside cell 10; *up* at 8 and *left* at 10 cannot, and *left* at 10 still slides the agent down to cell 14 one time in three. At cell 6 every command risks a hole, since holes lie on both sides. *Left* and *right* risk one third, *up* and *down* two thirds, and $\pi^*$ takes one of the two least risky commands, which tie; `argmax` picks *left*, and *right* would point toward the goal. It commands the move into hole 5, which happens one time in three, because both of its slips land on safe cells, while both slips of *up* and *down* land in holes. At cell 2 no command risks a hole, and *left* wins because it cannot slip the agent into the corner cell 3, the least valuable cell of the top row, from which every route passes back through cell 2.

Over all eleven cells the risk of the optimal command is the least available, and it is zero everywhere except at cell 6. The shortest-path policy takes a risk of one third at cells 1, 3, 4, 8 and 10 and of two thirds at cell 6. These one-step risks do not yet say where episodes end, because that also depends on how often each cell is visited. For a deterministic policy $\pi$, let $P_\pi$ be the kernel under $\pi$ with the rows of the terminal states set to zero, so that the process stops there. Both policies studied here end every episode with probability one, so $I - P_\pi$ is invertible, and the expected numbers of visits to the states, starting from $s_0 = 0$, form the row of $(I - P_\pi)^{-1}$ that belongs to $s_0$, which the function `falls` obtains by solving the transposed system. Visits times the hole risk of the command in each cell give the probability that the episode ends in a hole from that cell:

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

$$\tilde r(s, a) = r(s, a) + 0.3 \sum_{s'} P(s' \mid s, a)\, \mathbf{1}\big(\ell(s') < \ell(s)\big).$$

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

**Proposition (potential-based shaping).** *Let $0 \leq \gamma < 1$, let the terminal states be absorbing, as in `TabularMDP`, and let $\tilde V^\pi$ and $\tilde Q^\pi$ be the values under the shaped reward. Then for every policy $\pi$, state $s$ and action $a$,*

$$\tilde V^\pi(s) = V^\pi(s) - \Phi(s), \qquad \tilde Q^\pi(s, a) = Q^\pi(s, a) - \Phi(s).$$

*In particular $\tilde V^* = V^* - \Phi$ and $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$, and the shaped and the original MDP have the same optimal policies* (Ng et al., 1999).

**Proof.** Along any trajectory the shaping terms of the first $T$ steps telescope:

$$\sum_{t=0}^{T-1} \gamma^t \big( \gamma \Phi(s_{t+1}) - \Phi(s_t) \big) = \gamma^T \Phi(s_T) - \Phi(s_0).$$

As $T \to \infty$ the first term vanishes, because $\Phi$ is bounded and $\gamma < 1$. The shaped return of every trajectory is therefore its original return minus $\Phi(s_0)$. Taking expectations under $\pi$ from $s$ gives the first identity, and from $(s, a)$ the second. At each state the shift $\Phi(s)$ is the same for every policy and every action, so the ordering of policies and the maximizing actions of $Q^*(s, \cdot)$ are unchanged. $\blacksquare$

Thus a potential changes every value, but every policy feels the change equally, and the comparison between policies, which is all that optimization uses, stays the same. Exercise [Potential-based shaping](#ex_mdp-reward-design-its-failure)c checks $\tilde V^* = V^* - \Phi$ on the lake. Ng et al. (1999) also proved a converse. If an added term $F(s, a, s')$ is not a difference of potentials, then there are a kernel and a reward on the same states and actions for which no optimal policy of the shaped MDP is optimal for the original one. The approach bonus is such a term, and the slippery lake is such an MDP.

If a potential cannot change the optimal policy, why use one? For exact planning there is no reason, since value iteration finds the same policy with or without it. The purpose is a learner that sees only sampled transitions. A potential that rises toward the goal, such as $\Phi = -0.3\,\ell$, spreads the goal's reward over the route, so that a learner receives a signal on every move instead of only on the last one.

The proof used one property of `TabularMDP`: its terminal states are absorbing, so trajectories continue forever and the term $\gamma^T \Phi(s_T)$ vanishes in the limit. A simulator stops at the first terminal state instead. If that happens after $T$ steps, the shaped return of the episode is its original return plus $\gamma^T \Phi(s_T) - \Phi(s_0)$. The term $\gamma^T \Phi(s_T)$ depends on which terminal state the episode ends in, and when, so it can change which policy is best, unless $\Phi$ is zero at every terminal state. This is the condition that [Section 14.1](#sec_mdp) stated in words. The potential $\Phi = -0.3\,\ell$ is zero at the goal but negative at the holes. In a simulator it would therefore charge the agent for falling in, more for an early fall than for a late one, a penalty the original task does not contain.

Everything in this section read the table $P$: every backup averaged over the next states with their exact probabilities. We can now compute the value of every state and every command of a known finite MDP, find an optimal policy with a certificate, and check what a change of reward does to it. A learning agent is rarely given the table. It sees one transition at a time, the one its own action produced. [Section 14.3](#sec_qlearning) asks whether values and an optimal policy can be learned from such samples alone.

### Summary <a id="summary-2" name="summary-2"></a>

Dynamic programming computes the best policy of a known MDP from the values of its states. The value $V^\pi(s)$ is the expected discounted return from $s$ under $\pi$, and the Bellman equations tie each value to those of its successors: by an average over actions for a fixed policy, by a maximum for the optimal one. For $\gamma < 1$ the Bellman operator $\mathcal{T}$ is a $\gamma$-contraction, so value iteration converges geometrically to the unique $V^*$ from any start and the change between sweeps certifies its error; policy iteration alternates exact evaluation, one linear solve, with a greedy improvement. On the slippery lake the optimal policy reaches the goal about sixteen times as often as the shortest path, because in every cell it chooses the command with the least risk of a hole, even when that command points away from the goal. A bonus that pays for approaching the goal can change the optimal policy, while a bonus that is a difference of potentials cannot.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_value-iter-linear-system" name="ex_value-iter-linear-system"></a>[code] **Policy evaluation as a linear system.** By
   [Eq. 14.2.11](#eq_policy_value_solve), $V^\pi = M_\pi r_\pi$ with
   $M_\pi = (I - \gamma P_\pi)^{-1}$.
    1. Show that $I - \gamma P_\pi$ is invertible for $0 \leq \gamma < 1$ and
       that $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$.
    1. Interpret the entry $M_\pi(s, s')$ in terms of the visits to $s'$ by an
       agent that starts at $s$ and follows $\pi$ in the terminating process
       of problem [Discount as termination](#ex_mdp-discount-as-termination)b
       of [Section 14.1](#sec_mdp). Conclude that every row of $M_\pi$ sums to
       $1/(1-\gamma)$, so that $(1 - \gamma) M_\pi(s, \cdot)$ is a
       distribution over states, the *discounted state-visitation
       distribution* of $\pi$ from $s$. Write $V^\pi(s)$ as $1/(1-\gamma)$
       times the expectation of $r_\pi$ under this distribution.
    1. Compute $M_\pi$ for the policy `uniform` on the slippery lake and check
       that $M_\pi r_\pi$ reproduces the start-state value $0.0078$ printed by
       `policy_evaluation`. Episodes of this policy last fewer than eight steps
       on average, yet the row of the start state sums to $20$. Where does the
       rest of the mass sit?
1. <a id="ex_value-iter-certificate" name="ex_value-iter-certificate"></a>**Stopping certificate.** The certificate [Eq. 14.2.9](#eq_vi_certificate) bounds
   the unobservable error $\|V_k - V^*\|_\infty$ by the observable change
   $\|V_k - V_{k-1}\|_\infty$.
    1. Derive it from the contraction proposition of
       [Convergence via Contraction](#subsec_vi_contraction) by bounding the tail
       $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ of a telescoping sum. How
       small must the sweep-to-sweep change be to guarantee an error below a
       given tolerance?
    1. Derive an a priori bound that fixes the number of sweeps before value
       iteration starts and uses only $\gamma$, the tolerance and
       $\|V_1 - V_0\|_\infty$. Evaluate it for the slippery lake with
       $V_0 = 0$ and a tolerance of $10^{-6}$, and compare it with the $164$
       sweeps that the certificate needed in the value iteration of
       [Value Iteration](#subsec_vi_value_iteration) on this lake.
1. <a id="ex_value-iter-undiscounted-lake" name="ex_value-iter-undiscounted-lake"></a>**The undiscounted lake.** The contraction proposition of
   [Convergence via Contraction](#subsec_vi_contraction) needs $\gamma < 1$, yet value iteration on
   FrozenLake also converges at $\gamma = 1$. In FrozenLake the holes and the
   goal are absorbing states with zero reward, and the only nonzero reward,
   $1$, is collected on entering the goal.
    1. Repeat the proof of the proposition with $\gamma = 1$. What does it
       still show? Then show that whenever the operator $\mathcal{T}$ of
       [Eq. 14.2.7](#eq_bellman_operator) has a fixed point at $\gamma = 1$, it has
       infinitely many.
    1. Show that value iteration from $V_0 = 0$ at $\gamma = 1$ produces a
       nondecreasing sequence $V_0 \leq V_1 \leq V_2 \leq \cdots$ that is
       bounded by one, so that it converges. What does $V_k(s)$ measure?
    1. Construct a two-state MDP with a single action on which $V_k$ grows
       without bound at $\gamma = 1$. Which property of FrozenLake used in
       part b does it lack?
1. [code] **In-place sweeps.** ● `value_iteration` computes all of $V_{k+1}$
   from $V_k$. An *in-place* sweep instead visits the states in a fixed order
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
       Explain the calm-ice counts with [Figure: Value iteration on calm FrozenLake, whose values have a closed form](#fig_rl_value_wavefront).

    *Adapted from Sutton and Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    2nd edition, Sections 4.1 and 4.5.*
1. <a id="ex_value-iter-contraction-rate" name="ex_value-iter-contraction-rate"></a>[code] **Measured contraction rate.** ● In
   [Value Iteration](#subsec_vi_value_iteration) the error of value iteration shrinks by
   a factor of about $0.92$ per sweep, faster than the guaranteed
   $\gamma = 0.95$. From sweep 14 on, the greedy
   policy of every iterate is `pi_star`.
    1. Show that from then on the error obeys the linear recursion
       $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$, with $P_{\pi^*}$ the
       kernel under $\pi^*$ of [Eq. 14.2.11](#eq_policy_value_solve), and that the
       error is zero at the holes and the goal. Conclude that the asymptotic
       rate is the spectral radius $\rho$ of $\gamma P_{\pi^*}$ restricted to
       the nonterminal states, and compute $\rho$.
    1. Compute $\rho$ at $\gamma = 0.999$, using the optimal policy at that
       discount, and predict the number of sweeps that value iteration needs
       to reach an error of $10^{-6}$. The guarantee
       $\gamma^k \|V_0 - V^*\|_\infty$ needs more than $13{,}000$ sweeps. Check
       the prediction with `value_iteration`. Which property of FrozenLake makes
       $\rho$ smaller than $\gamma$?
    1. The rule $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ of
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
   $M_{\pi'}$ be the matrix of problem [Policy evaluation as a linear system](#ex_value-iter-linear-system).
    1. Show that for any two policies $\pi$ and $\pi'$

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       and that
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Use the identity to reprove the policy-improvement proposition. Show
       that the improvement is strict at every state $s$ with
       $Q^\pi(s, \pi'(s)) > V^\pi(s)$.
    1. Apply the identity with $\pi^*$ in the role of $\pi$ to show that
       $V^{\pi'} \leq V^*$ for every stationary policy $\pi'$, stochastic
       ones included.
    1. Check the identity numerically at the start state for $\pi$ =
       `uniform` and $\pi' = \pi^*$.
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
       $c \in \{-0.02, -0.01, 0.01, 0.05\}$, compute the optimal policy with
       `value_iteration`, and report its action at state 0, its value under
       the original reward with `mdp.policy_value`, and its probability of
       reaching the goal within 100 steps, computed as
       in [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice). Explain the effect of each sign of
       $c$ with the constant potential and the terminal condition.
    1. Replace the approach bonus of `shaped` by the potential
       $\Phi(s) = -0.3\, \ell(s)$, where $\ell$ is the Manhattan distance
       `dist`, and average the shaped reward over the next state, which gives
       at every state

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       Check that the values $\tilde V$ that `value_iteration` returns
       satisfy $\tilde V(s) = V^*(s) - \Phi(s)$ at every state, and that the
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
   the two algorithms. It starts from $U_0 = 0$. Round $k$ performs one
   value-iteration sweep, which also yields the greedy policy $\pi_k$ of
   $U_k$, followed by $m$ sweeps of [Eq. 14.2.10](#eq_policy_eval) for $\pi_k$ that
   start from the current table. With the operator $\mathcal{T}^{\pi_k}$ of
   [Eq. 14.2.10](#eq_policy_eval), a round reads
   $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$. With $m = 0$ it is value
   iteration, and as $m \to \infty$ it becomes policy iteration.
    1. Let $V_k = \mathcal{T}^k U_0$ be the iterates of value iteration. Show
       that $\mathcal{T} U_0 \geq U_0$ implies
       $V_k \leq U_k \leq U_{k+1} \leq V^*$ for every $k$ and every $m$, and
       check that the premise holds on FrozenLake. Conclude that after the
       same number of rounds, modified policy iteration is never further from
       $V^*$ than value iteration.
    1. Implement modified policy iteration and plot the error
       $\|U - V^*\|_\infty$ of the current table $U$ after every sweep
       against the cumulative number of backups for
       $m \in \{0, 1, 5, 20, 100\}$ on the slippery $4 \times 4$ and
       $8 \times 8$ maps at $\gamma = 0.95$.
    1. Explain the shape of the curves for large $m$. Why does the error
       stall between greedy steps?
    1. Repeat part b at $\gamma = 0.99$. How does the $m$ that reaches an
       error of $10^{-6}$ with the fewest backups move as $\gamma \to 1$?

[Discussions](https://d2l.discourse.group/t/36795)

## Temporal-Difference Learning <a id="sec_qlearning" name="sec_qlearning"></a>

The previous section found the best way across the slippery lake by reading its transition table: for every cell and every command, it summed over the three places the agent might slide to. An agent dropped onto a real lake has no such table. It can only act, see where it lands, and collect whatever reward follows. Each step shows it one successor, chosen by the environment, never the list of possible successors with their probabilities. Can the agent still learn how good each command is, and from that the best policy, from such single draws?

The answer was found by Richard Sutton for predicting values in 1988 and by Chris Watkins for choosing actions in 1989 (Sutton, 1988; Watkins, 1989; Watkins & Dayan, 1992). Treat the one successor the agent saw as a one-sample estimate of the sum it cannot compute, and move the table entry a small step toward that estimate. Over many visits the steps average the samples, and the average is the backup of dynamic programming. The resulting method, *Q-learning*, needs no model of the environment. With a neural network in place of the table, it becomes the deep Q-learning of the next chapter.

Learning from samples raises two questions. The samples are noisy, so the steps must shrink as visits accumulate; how fast? And an entry for a command the agent never tries is never updated, so the agent must keep trying commands that its table rates poorly. This section answers the first question and meets the second with the simplest rule, acting at random at a small rate; [Section 14.4](#sec_exploration) studies what that rule costs. The section ends by using the same transitions a second way, to estimate the transition table itself and plan in the estimate.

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
(\mathcal{T}Q)(s, a) &= r(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \max_{a' \in \mathcal{A}} Q(s', a'), \\
&\quad \textrm{for all } s \in \mathcal{S},\ a \in \mathcal{A}.
\end{aligned}
$$

<p align="right">(14.3.1)</p>

<a id="eq_qlearning_operator" name="eq_qlearning_operator"></a>

Each entry of $\mathcal{T}Q$ is the expected immediate reward plus the discounted value of acting greedily on $Q$ from wherever the agent lands. Its fixed point is $Q^*$, and repeated application converges to $Q^*$ from any table, because $\mathcal{T}$ shrinks the largest difference between two tables by the factor $\gamma$, the contraction argument of [Section 14.2](#sec_valueiter) applied to action values.

The model enters the backup in one place, the average over the successor $s'$. An average can be estimated from samples. Suppose the agent stands at $s$, commands $a$, receives reward $r$ and lands in $s'$. The number $r + \gamma \max_{a'} Q(s', a')$ is random. On the lake the reward, too, depends on where the agent lands. Averaged over the successor and the reward, the number equals $(\mathcal{T}Q)(s, a)$. One transition is therefore an unbiased one-sample estimate of one entry of the backup.

This is why model-free control learns $Q$ rather than $V$. The state-value backup $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ puts the maximum outside the average over $s'$. One transition shows what one action did and says nothing about the brackets of the other actions, so it cannot estimate their maximum. In the $Q$ form each action has its own entry, the average sits inside that entry, and the maximum acts only on numbers the table already holds. The same form makes the greedy policy $\mathrm{argmax}_a Q(s, a)$ a lookup in one row of the table, again without the model.

Q-learning moves the visited entry a fraction $\alpha$ of the way toward the sample, which is called its *target*:

$$Q(s, a) \leftarrow (1 - \alpha)\, Q(s, a) + \alpha \big( r + \gamma \max_{a'} Q(s', a') \big).$$

<p align="right">(14.3.2)</p>

<a id="q_learning" name="q_learning"></a>

The step size $\alpha \in (0, 1]$ says how far to move: $\alpha = 1$ replaces the entry by the target, and a small $\alpha$ averages many targets. Because the target is built from the table's own estimate at the next state, the update is said to *bootstrap*. Rearranged, the change is proportional to a single number,

$$\delta = r + \gamma \max_{a'} Q(s', a') - Q(s, a), \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\, \delta.$$

<p align="right">(14.3.3)</p>

<a id="eq_td_error" name="eq_td_error"></a>

The number $\delta$ is the *temporal-difference error* (Sutton, 1988): what the pair appears to be worth one step later, minus what the table said before the step. Panel (d) of [Figure: Backup diagrams](#fig_rl_backups) draws the substitution. The exact backup sums over every successor; the sampled one follows the single observed transition and keeps the maximum at the next state.

Bootstrapping is a choice. *Monte Carlo* estimation waits until the episode ends and uses the realized return as the target for $Q(s_t, a_t)$. That target is unbiased for the value of the policy that generated the episode, but it carries the randomness of every later transition. A *temporal-difference* target looks one step ahead and trusts the table for the rest. It is biased while the table is inaccurate and usually far less variable (Sutton, 1988; Sutton & Barto, 2018). Q-learning adds the maximum to the one-step target, and with it estimates $Q^*$ instead of the value of the data-collecting policy.

#### One Transition by Hand <a id="one-transition-by-hand" name="one-transition-by-hand"></a>

Start from a table of zeros on the slippery lake, with $\gamma = 0.95$ and, for easy arithmetic, $\alpha = 0.5$. Every target is zero until the agent first reaches the goal, because rewards are zero elsewhere and every entry it could bootstrap from is zero. Suppose the first success comes from cell $14$, where the command *right* slides into the goal, cell $15$, with probability $1/3$. The goal is terminal, so the target is the reward alone, and

$$Q(14, \textrm{right}) \leftarrow 0.5 \cdot 0 + 0.5 \cdot 1 = 0.5.$$

Nothing else in the table changes. Later the agent stands on cell $13$, commands *right*, and slides to $14$. Its target is $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, so $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Before the update at $14$, the same transition from $13$ would have taught the agent nothing. Value thus flows backward from the goal one cell per visit, along the transitions the agent happens to make. Value iteration moved it one cell per sweep, along all transitions at once.

The targets are noisy. If the agent next commands *right* on $14$ and slips up to cell $10$, whose entries are still zero, the target is $0$ and $Q(14, \textrm{right}) \leftarrow 0.25$. The entry jumps between targets of $1$ and $0$, and later between values bootstrapped from cells $10$ and $14$. Only the average of these targets is the backup, and how fast the step should shrink to form that average is the subject of the step sizes below.

#### Least Squares and Double Sampling <a id="least-squares-and-double-sampling" name="least-squares-and-double-sampling"></a>

Why should such noisy steps lead anywhere? Hold the table fixed and average the temporal-difference error over the successor and the reward:

$$\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a).$$

The expected update, $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$, is a damped step of value iteration on that one entry. Q-learning is value iteration executed one sampled entry at a time, each step perturbed by noise of mean zero.

A reader who has fit regression models will object that the natural way to fit a table to targets is least squares. Given $N$ recorded transitions $(s_i, a_i, r_i, s_i')$, we could minimize the squared temporal-difference error by gradient descent,

$$\ell(Q) = \frac{1}{N} \sum_{i=1}^{N} \Big( Q(s_i, a_i) - r_i - \gamma \max_{a'} Q(s_i', a') \Big)^2.$$

<p align="right">(14.3.4)</p>

<a id="q_learning_optimization_problem" name="q_learning_optimization_problem"></a>

The gradient of one term has two parts: one through $Q(s_i, a_i)$, and one through the maximum inside the target. The update [Eq. 14.3.3](#eq_td_error) keeps the first and drops the second, holding the target fixed. It is therefore called a *semi-gradient* step, and it is not gradient descent on $\ell$.

Dropping the second part is what makes Q-learning correct. Suppose the data contain each pair $(s, a)$ with frequency $d(s, a)$, the visitation distribution of the data-collecting policy, and that there are infinitely many of them. Conditioning on $(s, a)$ splits each expected squared term into the square of its mean and the variance of the target:

$$
\begin{aligned}
L(Q) &= \mathbb{E}_{(s, a) \sim d} \Big[ \big( Q(s, a) - (\mathcal{T}Q)(s, a) \big)^2 \Big] \\
&\quad + \mathbb{E}_{(s, a) \sim d} \Big[ \textrm{Var} \big( r + \gamma \max_{a'} Q(s', a') \bigm| s, a \big) \Big].
\end{aligned}
$$

<p align="right">(14.3.5)</p>

<a id="eq_double_sampling" name="eq_double_sampling"></a>

The first term is the squared Bellman residual and is zero at $Q^*$. The second is the variance of the target over the successor and the reward, and it depends on $Q$ whenever transitions are random. Minimizing $L$ trades a small residual against a less variable target, so its minimizer need not be $Q^*$. Three states show the direction of the distortion. From $s$, the only action leads with probability $1/2$ each to $u_1$, which pays $1$ and terminates, or to $u_2$, which pays $0$ and terminates; so $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ and $Q^*(s) = \gamma/2$. The variance of the target at $s$ is $\gamma^2 (Q(u_1) - Q(u_2))^2/4$, and the minimizer of $L$ lowers it by pulling the two successor values toward each other, away from $1$ and $0$. Exercise [The double-sampling counterexample](#ex_qlearning-double-sampling-counterexample) computes how far.

Residual-gradient methods descend the full gradient of the squared residual, and they meet the same difficulty (Baird, 1995). An unbiased estimate of that gradient needs two independent successors of the same pair, one for the target and one for the derivative, and an agent living through one trajectory sees one. This is the *double-sampling problem*. With deterministic transitions and rewards the variance term vanishes and the two approaches agree. Holding the target fixed returns with networks as a second, slowly updated copy of the network that computes the targets, the target network of [Section 15.4](21_chapter_deep-reinforcement-learning.md#sec_dqn).

#### Step Sizes and Convergence <a id="step-sizes-and-convergence" name="step-sizes-and-convergence"></a>

The worked transition showed one entry receiving a stream of noisy targets $y_1, y_2, \ldots$. The plainest way to combine them is to average. With the step size $\alpha_n = 1/n$ at the $n$-th visit of the pair, the update reads $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$, and by induction

$$Q_n = \frac{1}{n} \sum_{k=1}^{n} y_k,$$

the sample mean of the targets, whatever the initial value. If the targets were independent draws with a fixed mean, the entry would converge to that mean by the law of large numbers. Robbins and Monro gave conditions under which a decreasing step size has this effect in general (Robbins & Monro, 1951):

$$\sum_{n=1}^{\infty} \alpha_n = \infty, \qquad \sum_{n=1}^{\infty} \alpha_n^2 < \infty.$$

The first condition lets the steps travel any distance, so the initial value is forgotten. The second makes the accumulated noise finite. The sample mean $\alpha_n = 1/n$ satisfies both. A constant step size violates the second, and its entry keeps fluctuating around the mean with a variance of order $\alpha$ for small $\alpha$.

**Proposition (convergence of tabular Q-learning).** *Let the state and action sets be finite, the rewards bounded and $\gamma < 1$. If every pair $(s, a)$ is updated infinitely often and its step sizes satisfy the Robbins–Monro conditions, then $Q$ converges to $Q^*$ with probability one* (Watkins & Dayan, 1992; Jaakkola et al., 1994; Tsitsiklis, 1994).

Averaging alone does not prove this, because the targets are computed from the table being learned and have no fixed mean. Residual-gradient descent also has an expected step that vanishes at a fixed point, the wrong one. What singles out Q-learning is the contraction: whatever the current errors, the expected step shrinks the largest of them, and the step-size conditions make the noise around these steps average out.

On calm ice, where every command moves where it says, each pair has one successor and the target carries no transition noise. The update with a constant $\alpha$ is then a damped backup, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, which applied to all entries contracts with modulus $(1 - \alpha) + \alpha \gamma < 1$. A step as large as $\alpha = 0.9$ is then safe.

The conditions concern the limit, not a finite budget. The sample mean gives every target the same weight, including the early ones computed from a table that was still mostly zero, which on the lake are far too small. With $\alpha_n = 1/n$ the number of updates Q-learning needs can grow exponentially in $1/(1 - \gamma)$, here $20$; with $\alpha_n = 1/n^\omega$ for $1/2 < \omega < 1$ it grows only polynomially (EvenDar & Mansour, 2003). Below we test $\alpha_n = 1/(1 + n)$, the sample mean with the zero initial value counted as one more target. Our default, $\alpha_n = 1/(1 + 0.1\, n)$, also satisfies both conditions, and its step approaches ten times that of the sample mean. It weights later targets more heavily, the $k$-th one in proportion to about $k^9$ (exercise [Step sizes under a finite budget](#ex_qlearning-step-sizes)), so the estimate follows the improving targets.

#### Terminal Masking <a id="terminal-masking" name="terminal-masking"></a>

On an episodic task the target needs one correction. A terminal state, here a hole or the goal, has no future, so its continuation value is zero and the target contains only the immediate reward:

$$
\begin{aligned}
Q(s, a) &\leftarrow Q(s, a) \\
&\quad + \alpha \Big( r + \gamma\, \big(1 - \mathbf{1}(s' \textrm{ terminal})\big) \max_{a' \in \mathcal{A}} Q(s', a') - Q(s, a) \Big).
\end{aligned}
$$

The mask uses `terminated`, not `truncated`. As [Section 14.1](#sec_mdp) explained, a time limit stops the recording at a state from which the process would go on, so its continuation is not zero. Treating truncation as termination would teach the table that the last cell of every long episode is worthless. In code the correction is one factor, `gamma * (1 - terminated) * Q[s_next].max()`.

### Q-Learning on the Slippery Lake <a id="q-learning-on-the-slippery-lake" name="q-learning-on-the-slippery-lake"></a>

We now run the update on the slippery lake of [Section 14.1](#sec_mdp) with $\gamma = 0.95$ and grade the result against the exact solution of [Section 14.2](#sec_valueiter). The learner touches the environment only through `reset` and `step`. The model `mdp`, the optimal values `V_star`, the optimal action values `Q_star` (one backup of $V^*$) and the optimal policy `pi_star` serve only for grading.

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

Q-learning needs a rule for choosing actions while it learns, its *behavior policy* $\pi_e$. Acting greedily on the current table fails in two ways. On a table of zeros every row is a four-way tie, and `np.argmax` returns the first index, so a greedy agent would always command *left* and never find the goal. And an action whose entry is currently low is never tried, so its entry is never updated, and the underestimate is permanent. The simplest repair acts at random with a small probability $\epsilon$:

$$\pi_e(a \mid s) = \begin{cases} 1 - \epsilon + \epsilon/|\mathcal{A}| & a = \mathrm{argmax}_{a'} Q(s, a'), \\ \epsilon/|\mathcal{A}| & \textrm{otherwise}. \end{cases}$$

<p align="right">(14.3.6)</p>

<a id="epsilon_greedy" name="epsilon_greedy"></a>

This is the *$\epsilon$-greedy* policy. It explores with probability $\epsilon$ and otherwise takes the greedy action, breaking ties in the argmax uniformly at random. The function draws one uniform number to decide which, then picks a random action or a random member of the set of maximizers:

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

Is a return near $0.5$ good? The optimal policy of [Section 14.2](#sec_valueiter) reaches the goal within the $100$-step limit about $73\%$ of the time. It maximizes the discounted return, which rewards speed, so a policy that ignores the discount succeeds about one point more often. The training curve, moreover, measures the behavior policy, which still acts at random one step in twenty, so it does not grade the table itself.

Because the model is known here, we can grade the table exactly. With $\gamma = 1$ and a reward of $1$ only at the goal, the value of the start state is the probability of reaching the goal. Run for $100$ sweeps from zero, `policy_evaluation` of [Section 14.2](#sec_valueiter) computes the probability of reaching it within $100$ steps, and `success` wraps this for a policy given as one row of action probabilities per state. The mask `live` marks the cells where the agent acts, and `greedy` holds each table's greedy policy. The cell prints each table's value error and action-value error, the largest value a greedy action gives up under $Q^*$, the exact success rates, the success of $\pi^*$ acting at random with probability $0.05$, and the steps a run used:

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

The third line is zero for every seed: in no cell does a learned greedy action lose value under $Q^*$, so each greedy policy is optimal up to ties and succeeds with the exact $73\%$ of $\pi^*$. This is the typical run, not a guarantee at this budget. In about one run in eight some greedy action is still suboptimal after $4{,}000$ episodes, usually at little cost (success $71\%$ to $74\%$). In the rare worst case the agent still prefers *right* at the start and succeeds less than half the time. The two best actions there differ by less than $0.01$ in $Q^*$, the run's estimates were low, and a low estimate is corrected slowly, because the greedy rule tries that action only when it explores. The value error stays within about $0.03$ of $V^*$ across seeds. The action-value error is several times larger, about $0.05$ to $0.17$: the entries of actions the greedy policy does not take are updated mainly when the agent explores, so they average fewer targets.

Forced to act at random one step in twenty, $\pi^*$ itself succeeds only about $54\%$ of the time. The plateau of the training curve near $0.5$ is this cost of exploration, not a defect of the table.

A run typically uses about $96{,}000$ environment steps. Value iteration certified $V^*$ after $164$ sweeps of $64$ backups, about $10{,}500$ backups, but the two counts measure different things: a backup reads a whole row of the transition table, while a step reveals one sampled successor. Exercise [Samples against backups](#ex_qlearning-samples-backups) compares the two with these information requirements made explicit.

The learned values and arrows of the first seed, next to the exact solution:

<a id="qlearning-reading-the-curve-honestly-2" name="qlearning-reading-the-curve-honestly-2"></a>

```python
d2l.show_grid(env.unwrapped.desc, np.stack([Q[0].max(-1), V_star]),
              np.stack([Q[0].argmax(-1), pi_star]),
              titles=['Q-learning, seed 0', 'value iteration'])
```

The learned arrows reproduce the slip-aware strategy of [Section 14.2](#sec_valueiter) except at cell $6$, where Q-learning commands *right* and $\pi^*$ commands *left*. Cell $6$ lies between the holes $5$ and $7$, and the two commands have equal values under $Q^*$, so the disagreement is a different resolution of an exact tie. The values are most accurate in the cells the agent visits often and coarser in the rarely visited top-right corner.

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

The calm-ice run takes about $3{,}500$ environment steps, against about $96{,}000$ for a run on slippery ice. In the rare run that fails, the agent has reached the goal too seldom for its value to flow back to the start, an exploration failure that [Section 14.4](#sec_exploration) studies. Transition noise, not the learning rule, sets most of the cost. On slippery ice the step size matters. We compare three schedules on the same seeds by tracking one entry, $Q(s_0, \textrm{left})$, whose exact value $0.180$ is the value of the start under $\pi^*$. The plot shows the median over seeds with a band from the smallest to the largest:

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

The constant step never settles. Each target moves the estimate by $90\%$ of its error, so after $4{,}000$ episodes the final estimates scatter widely around $0.180$, from near $0.05$ to above $0.25$. The default schedule ends within about $0.02$ of the exact value in the typical run. The schedule $1/(1 + n)$ satisfies the Robbins–Monro conditions as well, yet every run stays below $0.03$, a sixth of the exact value, at this budget, because the early targets, computed from a table of zeros, keep their full weight. This is the slow rate that Even-Dar and Mansour predict. The conditions guarantee the limit; they do not choose a schedule for a finite budget.

#### Feedback between Estimation and Data Collection <a id="feedback-between-estimation-and-data-collection" name="feedback-between-estimation-and-data-collection"></a>

The behavior policy depends on the current estimates, so errors in the estimates change which data are collected next. If $Q(s, a)$ is too large, the $\epsilon$-greedy policy selects $a$ more often and gathers transitions whose targets pull the estimate down. If $Q(s, a)$ is too small, the action is tried only when the agent explores, and, as the run above showed, the error is corrected slowly. Overestimates are thus self-correcting and underestimates are not, which is why the low run above took so long to change its first action.

At a fixed point of the update, the expected correction vanishes for every pair the behavior policy visits: $Q(s, a) = (\mathcal{T}Q)(s, a)$ there. This is not yet the optimality equation, because the maximum inside $\mathcal{T}Q$ still ranges over entries that are never visited and hence never constrained. A table can satisfy the equations on the visited pairs and still be wrong, which is why the convergence result needs every pair to be tried. An agent learning from a fixed log of transitions loses this feedback entirely; the next chapter returns to that case.

### Off-Policy Learning <a id="off-policy-learning" name="off-policy-learning"></a>

The maximum in the target makes Q-learning learn about one policy while following another. The two subsections below name that property and the bias that comes with it.

#### The Off-Policy Target and SARSA <a id="the-off-policy-target-and-sarsa" name="the-off-policy-target-and-sarsa"></a>

The $\max_{a'}$ in [Eq. 14.3.3](#eq_td_error) evaluates a greedy continuation regardless of the action the behavior policy takes next at $s'$. Q-learning is therefore *off-policy*: it estimates the values of the greedy policy while the data come from the exploring policy $\pi_e$. The on-policy alternative bootstraps from the action $a'$ that the behavior policy actually selects at $s'$,

$$\delta = r + \gamma\, Q(s', a') - Q(s, a).$$

<p align="right">(14.3.7)</p>

<a id="eq_qlearning_sarsa" name="eq_qlearning_sarsa"></a>

The method is called *SARSA*, after the tuple $(s, a, r, s', a')$ that each update uses (Rummery & Niranjan, 1994; Sutton & Barto, 2018). For a fixed behavior policy, the expected SARSA update has the Bellman expectation equation of $\pi_e$ as its fixed point, so SARSA learns $Q^{\pi_e}$, the values of the exploring policy with its random actions included. On the slippery lake, a SARSA agent that keeps $\epsilon = 0.05$ would value the cells next to holes below what $\pi^*$ achieves there, because its own random steps sometimes fall in. Q-learning can explore persistently and still report a greedy policy that agrees with $\pi^*$, as it did above. The same property lets it learn from older experience, from another agent or from a fixed log, as long as the data cover the pairs the greedy policy needs. With networks in place of the table this flexibility can make learning unstable, as the next chapter shows.

#### Maximization Bias <a id="maximization-bias" name="maximization-bias"></a>

The maximum of noisy estimates tends to exceed the maximum of their means, because the maximum picks out the entries whose errors happen to be positive. Since the maximum is convex, $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$, and every target that bootstraps from a noisy row inherits this *maximization bias*. The step-size traces above show it. Under the default schedule, the estimate of $Q(s_0, \textrm{left})$ first climbs above $0.180$ and only then settles. Without noise the estimate could not do this. From a table of zeros, with rewards that are never negative, every exact backup can only raise the values toward $Q^*$, so value iteration approaches $0.180$ from below. The median trace instead sits at about $0.22$ or above from episode $500$ to episode $1{,}500$; noise, passed through the maximum, has pushed it up. The peaks of the printed runs lie between about $0.2$ and $0.33$, and over twelve seeds most runs overshoot in this way, by a few hundredths to more than a tenth. The constant step, whose estimates are noisier, overshoots further, to about $0.5$ for much of the first thousand episodes.

The bias shrinks as the tabular estimates converge, but it can persist under function approximation, where the noise does not vanish. Double Q-learning keeps two estimators, uses one to select the maximizing action and the other to evaluate it, and so removes the upward bias, although its estimates can be low (vanHasselt, 2010). Exercise [Maximization bias in a two-state task](#ex_qlearning-maximization-bias) builds it on a task where the bias misleads the agent.

### Planning in a Learned Model <a id="planning-in-a-learned-model" name="planning-in-a-learned-model"></a>

Q-learning uses each transition once. It moves one entry and discards the sample, and the next time the goal's value changes, the old transition is not there to carry the change backward. The same transitions can instead be counted. Let $N(s, a, s')$ count the observed transitions from $s$ under $a$ to $s'$, and $N(s, a) = \sum_{s'} N(s, a, s')$. The counts give an estimated model,

$$
\begin{aligned}
\hat{P}(s' \mid s, a) &= \frac{N(s, a, s')}{N(s, a)}, \\
\hat{r}(s, a) &= \frac{1}{N(s, a)} \sum_{\textrm{visits of } (s, a)} r,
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

The model has costs of its own. It stores $|\mathcal{S}|^2 |\mathcal{A}|$ counts, here about a thousand numbers and for a large state space far too many, and every new batch of data means solving it again. The planner also trusts the estimate completely: a pair that was never tried looks worthless, and a pair that was tried once and got lucky looks better than it is. [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) fits such a model on Pendulum with regression in place of counts and plans in it.

The agent can now learn optimal action values from samples alone and act on them, or turn the same samples into a model and plan. Both rest on how it collects data, and the $\epsilon$-greedy rule used here is crude. Forced to act at random one step in twenty, even $\pi^*$ succeeds only about $54\%$ of the time instead of $73\%$, and a greedy table needs a finite set of actions to maximize over. [Section 14.4](#sec_exploration) asks whether a different rule can learn as much while losing less; later in the chapter the policy itself becomes the object that is learned.

### Summary <a id="summary-3" name="summary-3"></a>

Q-learning replaces the expectation in the Bellman backup by one observed transition and moves the visited entry a step $\alpha$ along the temporal-difference error $\delta$. The expected step is a damped value-iteration step, and because the Bellman operator contracts, tabular Q-learning converges to $Q^*$ when every pair is tried infinitely often and the step sizes satisfy the Robbins–Monro conditions. It is a semi-gradient method: gradient descent on the squared temporal-difference error converges elsewhere when transitions are random, the double-sampling problem. On the slippery lake its greedy tables are optimal in the typical run, the step-size schedule decides how fast it gets there, and the maximum in the target makes it off-policy and biases its estimates upward while they are noisy. Counting the same transitions and planning in the estimated model gives more accurate values from the same data, at the cost of storing and solving the model.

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
   $0$ and moves to $u_1$ or $u_2$ with probability $1/2$ each. From $u_1$,
   it gives reward $1$ and terminates; from $u_2$, it gives reward $0$ and
   terminates. Write $Q(s)$, $Q(u_1)$ and $Q(u_2)$ for the three entries.
    1. Differentiate one term of the sampled objective
       [Eq. 14.3.4](#q_learning_optimization_problem) with respect to the table.
       Which entries have nonzero derivatives, and which of these
       derivatives does the semi-gradient update [Eq. 14.3.3](#eq_td_error) drop?
    1. Write down $Q^*$ for the three entries.
    1. With $d$ uniform over the three pairs, write the population
       objective [Eq. 14.3.5](#eq_double_sampling) explicitly and minimize it in
       closed form as a function of $\gamma$. Which entries does the
       minimizer distort relative to $Q^*$, and in which direction?
    1. Visit the three pairs equally often and run, with a decaying step
       size, both the semi-gradient update and stochastic gradient descent
       on the full derivative of part (a). Confirm that each converges to
       the point predicted in parts (b) and (c).
    1. Suppose that the environment can be reset to $s$, so that every
       visit to $s$ yields two independent successors. Use one of them in
       the target and the other in the derivative of part (a). Show that
       the resulting stochastic gradient is unbiased for the gradient of
       the squared Bellman residual, and confirm by simulation that it
       converges to $Q^*$.

1. <a id="ex_qlearning-step-sizes" name="ex_qlearning-step-sizes"></a>[code] **Step sizes under a finite budget.** ● The section compares a
   constant step size with schedules $\alpha = 1/(1 + c\, n)$ for
   $c = 0.1$ and $c = 1$, where $n$ counts the visits to the entry,
   including the current one. For the analysis, treat the targets that
   one entry receives as independent draws with mean $m$ and variance
   $\sigma^2$.
    1. For a constant $\alpha$, find the variance of the estimate after
       many updates. Evaluate it at $\alpha = 0.9$ for
       $Q(s_0, \textrm{left})$, taking as targets $r + \gamma V^*(s')$ with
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
    1. Sweep $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ on the slippery lake,
       five seeds each, and plot against $c$ both the final error
       $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ and the
       sup-norm error $\|\hat{Q} - Q^*\|_\infty$ over all entries. Explain
       the shape of the curves with parts (a) and (c). Do the two error
       measures select the same $c$?

1. <a id="ex_qlearning-samples-backups" name="ex_qlearning-samples-backups"></a>[code] **Samples against backups.** ● Take `Q_star` as ground truth.
    1. Record $\|\hat{Q} - Q^*\|_\infty$ after every episode of
       `q_learning` on the slippery lake and plot it against the number of
       environment steps, which the `visits` ledger counts. On the same
       axes, plot the error of value iteration, with $Q_k$ = `mdp.backup`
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
   starts in state $s_0$, which offers two actions: *right* terminates with
   reward $0$, and *left* moves to state $s_1$ with reward $0$. In $s_1$,
   each of $m$ actions terminates with a reward drawn from
   $\mathcal{N}(-0.1, 1)$, so *left* is a mistake. Use $\gamma = 1$, the
   constant step size $\alpha = 0.1$, zero initial values, and
   `epsilon_greedy` with $\epsilon = 0.1$.
    1. Implement tabular Q-learning for $m = 10$, and plot against the
       episode index the fraction of runs that take *left* in $s_0$,
       averaged over $1000$ runs of $300$ episodes. What fraction would an
       $\epsilon$-greedy agent acting on $Q^*$ show?
    1. Double Q-learning (vanHasselt, 2010) keeps two tables $Q_1$
       and $Q_2$, acts $\epsilon$-greedily on $Q_1 + Q_2$, and flips a fair
       coin at each transition. On heads it updates
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       and on tails it applies the same update with the two tables
       exchanged. Add its curve to the plot.
    1. Every reward reachable through *left* has a negative mean. Explain
       how Q-learning's estimate of $Q(s_0, \textrm{left})$ nevertheless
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

Q-learning in [Section 14.3](#sec_qlearning) faced the same question and answered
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
verifier task of [Section 14.1](#sec_mdp).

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
$\mu_a$ and $0$ otherwise. The best arm, the third, has
$\mu^* = \max_a \mu_a = 0.90$; the second best has $0.60$. The agent does not
know the $\mu_a$. After $n(a)$ pulls of arm $a$ it knows the empirical mean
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
the learning cost. The pull of arm $a_u$ in round $u$ falls short of the best
arm by $\mu^* - \mu_{a_u}$ in expectation, and the *regret* after $t$ pulls
adds up these gaps:

$$
\textrm{Regret}(t) = \sum_{u=1}^{t} \big(\mu^* - \mu_{a_u}\big)
= \sum_a \Delta_a\, n_t(a), \qquad \Delta_a = \mu^* - \mu_a.
$$

<p align="right">(14.4.1)</p>

<a id="eq_regret" name="eq_regret"></a>

The second form groups the pulls by arm: each arm's gap $\Delta_a$ times the
number $n_t(a)$ of its pulls. Regret is what the agent loses against one that
knew the best arm from the start. A rule that pulls one arm with mean $0.50$
for good loses $0.40$ per pull, $800$ after $2000$ pulls, and its regret grows
linearly in $t$. If a rule's regret grows more slowly than $t$, the rule
pulls worse arms ever more rarely, and its average regret per pull tends to
zero.

#### Greedy and Epsilon-Greedy Rules <a id="greedy-and-epsilon-greedy-rules" name="greedy-and-epsilon-greedy-rules"></a>

The rule of [Section 14.3](#sec_qlearning) works here unchanged.
`d2l.epsilon_greedy(q, epsilon, rng)` takes a row of value estimates, here the
ten empirical means. With probability $\epsilon$ it picks an arm uniformly at
random; otherwise it picks the arm with the largest estimate, breaking ties at
random. An arm that was never pulled has empirical mean $0$. With
$\epsilon = 0$ the rule is *greedy*. A fixed $\epsilon$ keeps exploring at the
same rate forever, while an *annealed* rule lowers $\epsilon$ over time. We
use $\epsilon_t = \min(1, 20/t)$ in round $t$, which pulls at random for the
first twenty rounds and then ever more rarely. The schedule depends only on
the round, not on anything the agent has learned.

Each of these rules turns a row of value estimates into a distribution over
actions, as [Figure: Three exploration rules applied to one row of action values…](#fig_rl_exploration) shows for a row of four action
values, one per move of the lake.
Greedy puts all probability on the largest estimate, and $\epsilon$-greedy
spreads a fraction $\epsilon$ of it uniformly over all actions. A third rule,
*Boltzmann exploration*, makes the probability of each action proportional to
$\exp(\hat Q(s, a)/\beta)$. This is the softmax of [Section 3.1](08_chapter_linear-classification.md#sec_softmax) with
temperature $\beta$: a large $\beta$ approaches the uniform distribution, a
small one the greedy rule. Unlike $\epsilon$-greedy, it tries an action that
is nearly the best more often than one that is clearly bad.

![Three exploration rules applied to one row of action values, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ for the four moves of the lake. Greedy puts all probability on the largest value. $\epsilon$-greedy with $\epsilon = 0.3$ gives each action $0.075$ and the rest to the largest value. The softmax with temperature $0.3$ ranks the actions by their values.](img/mdl-rl-exploration.svg)

<a id="fig_rl_exploration" name="fig_rl_exploration"></a>

The function `eps_rule` turns a schedule $t \mapsto \epsilon_t$ into a bandit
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
probability $1/10$ and returns $1$ with probability $\mu_a$, so the arm it
settles on is $a$ with probability $\mu_a / \sum_b \mu_b$. The best arm wins
this lottery with probability $0.90/4.87$, in about one run in five. A run
that settles on arm $a$ loses $\Delta_a$ on almost every pull, about
$2000\,\Delta_a$ in all, so the expected regret is

$$\mathbb{E}\big[\textrm{Regret}(2000)\big] \approx 2000 \sum_a \frac{\mu_a}{\sum_b \mu_b}\, \Delta_a \approx 707.$$

A single run loses one of the values $2000\,\Delta_a$, from $0$ (about one
run in five) to $1300$; the median, around $800$, belongs to the runs that
settle on an arm with mean $0.50$.

The fixed rule with $\epsilon = 0.1$ finds the best arm in almost every run
but never stops exploring. A random pull falls short of the best arm by the
average gap, $0.90 - 0.487 = 0.41$, where $0.487$ is the mean of the ten
$\mu_a$. Exploration alone therefore costs $0.1 \times 0.41 \approx 0.04$ per
pull, about $83$ of its median regret of $106$, and this cost does not
shrink: the regret of a fixed $\epsilon$ grows linearly in $t$.

The annealed rule makes about $112$ random pulls in $2000$ rounds: twenty at
the start and about $20 \ln(2000/20) \approx 92$ afterwards. At $0.41$ each,
they cost $46$, matching its median regret of $46$. Nearly all of its
regret is spent on exploration, and the greedy pulls in between go to the best
arm. Since the number of random pulls up to round $t$ grows like $20 \ln t$,
so does the regret: an $\epsilon_t$ proportional to $1/t$ gives logarithmic
regret. The constant matters. If it is too small, the rule stops exploring
before it has told the best arm from the second best. The analysis of
Auer et al. (2002) guarantees logarithmic regret on every
bandit with $m$ arms whose smallest gap is $\Delta_{\min}$, with
$\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ and any $c > 5$. For these
arms, with $\Delta_{\min} = 0.30$, that is nearly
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

$$a_t = \underset{a}{\mathrm{argmax}} \Big[ \hat{\mu}(a) + \kappa \sqrt{\log t \,/\, n(a)} \Big].$$

<p align="right">(14.4.2)</p>

<a id="eq_ucb" name="eq_ucb"></a>

The bonus shrinks like $1/\sqrt{n(a)}$, the rate at which the error of an
average of $n(a)$ rewards shrinks, and it grows slowly with $t$ while arm $a$
is not pulled, so no arm is given up for good. An arm is pulled either because
its mean is high or because its mean is uncertain. Every arm is pulled once
before the rule starts, since the bonus is undefined at $n(a) = 0$.
[Figure: Optimism under uncertainty, with $\kappa = 0.5$](#fig_rl_ucb) shows the bonus and the indices of one run.

![Optimism under uncertainty, with $\kappa = 0.5$. (a) The bonus $\kappa\sqrt{\log t/n(a)}$ shrinks with an arm's count $n(a)$ and grows slowly with time $t$. (b) One run of the UCB rule on the ten arms after 2,000 pulls: each bar is an arm's estimate $\hat\mu(a)$ with its bonus on top, labeled by the arm's pull count, and the black marks are the true means. Nearly all pulls went to the best arm, whose index is the largest; the rarely tried arms keep indices close to it, so each will be tried again as $\log t$ grows.](img/mdl-rl-ucb.svg)

<a id="fig_rl_ucb" name="fig_rl_ucb"></a>

The size of the bonus comes from Hoeffding's inequality
(Hoeffding, 1963): the mean $\hat\mu_n$ of $n$ independent rewards in
$[0, 1]$ exceeds the true mean $\mu$ by more than $h$ with probability at
most $e^{-2 n h^2}$, and likewise falls below it. With
$h = \kappa \sqrt{\log t / n}$, the true mean lies above the index
with probability at most $t^{-2\kappa^2}$, for a fixed count $n$. A larger $\kappa$ makes such
failures rarer and spends more pulls on bad arms. With
$\kappa = \sqrt{2}$ the rule is UCB1 of
Auer et al. (2002), whose regret grows logarithmically in
$t$ on every bandit with rewards in $[0, 1]$; the same holds for every
$\kappa > 1$ (Bubeck & CesaBianchi, 2012), and exercise
[Logarithmic regret of UCB](#ex_qlearning-ucb-logarithmic-regret) derives the bound.

#### Thompson Sampling <a id="thompson-sampling" name="thompson-sampling"></a>

Thompson's rule of 1933 replaces the bonus by a belief. It keeps, for each
arm, a posterior distribution over the arm's mean, draws one sample from each
posterior, and pulls the arm with the largest draw. For rewards in $\{0, 1\}$
and a uniform prior on $[0, 1]$, the posterior after $w$ wins in $n$ pulls is
the Beta distribution $\mathrm{Beta}(1 + w, 1 + n - w)$. An arm with $3$ wins
in $4$ pulls has the posterior $\mathrm{Beta}(4, 2)$, with mean $2/3$ but
wide. An untried arm has the uniform $\mathrm{Beta}(1, 1)$, and its draw beats
a draw from $\mathrm{Beta}(4, 2)$ with probability $1/3$.
[Figure: One round of Thompson sampling with three arms: an untried arm, the…](#fig_rl_thompson) shows one such round, in which the untried arm even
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

The value $\kappa = 0.5$ lies below the range $\kappa > 1$ that the theory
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
$\Delta_a$, that is for about $\kappa^2 \log t / \Delta_a^2$ pulls, so in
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
about $\ln t / D(\mu_a \,\|\, \mu^*)$ times (Lai & Robbins, 1985). Here

$$D(p \,\|\, q) = p \ln \frac{p}{q} + (1 - p) \ln \frac{1 - p}{1 - q}$$

is the relative entropy between Bernoulli distributions with means $p$ and
$q$. It is small when the two means are close, so an arm that is nearly as
good as the best is hard to tell apart and must be pulled more often. For the
arm with mean $0.60$, $D(0.60 \,\|\, 0.90) = 0.31$, and it must be pulled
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
([Figure: The chain with $N$ states](#fig_rl_chain)).

![The chain with $N$ states. Action $1$ (blue) moves one state on, action $0$ (orange) returns to state $0$ from anywhere, and the only reward is the $1$ for entering the last state, which ends the episode.](img/mdl-rl-chain.svg)

<a id="fig_rl_chain" name="fig_rl_chain"></a>

The function `chain` builds this MDP as a
`d2l.TabularMDP(P, r, gamma)`, the arrays of [Section 14.1](#sec_mdp): `P[s, a]` is
the distribution of the next state and `r[s, a]` the expected reward. The
function `success_random` computes the exact probability that uniformly random
actions reach the end within `horizon` steps. It averages the kernel over the
two actions, $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$, and
propagates the state distribution from state $0$ through $P_\pi$ one step at a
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
of [Section 14.3](#sec_qlearning) updates the table `Q` in place from transitions it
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

The learner is the Q-learning of [Section 14.3](#sec_qlearning) with one change:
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
toward a target $r + \gamma \max_{a'} Q(s', a')$ of at most $\gamma < 1$, so it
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

Does the lake need any of this? In [Section 14.3](#sec_qlearning), Q-learning on the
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
[Section 14.2](#sec_valueiter) checks in one episode on this deterministic lake:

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

The verifier task of [Section 14.1](#sec_mdp) has four arithmetic prompts $x$, nine
candidate responses $y$ shared by all of them, and a verifier with
$r(x, y) = 1$ if $y$ is the prompt's answer and $0$ otherwise. The reference
policy $\pi_{\textrm{ref}}$, a softmax over one row of preferences per prompt,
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
common way to train it, derived in [Section 14.8](#sec_baselines), samples a group of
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
$78\%$ of the groups of two are identical, a third of the groups of eight,
and almost none of the groups of $32$. Once a prompt is nearly solved, groups
become identical again, about two thirds of them at $K = 8$, now because
almost every response is right, and learning on that prompt slows.

The learner explores only through its own sampling. The probability that a
group contains at least one correct response, $1 - (1 - p)^K$, is the
*pass@$K$* score used to evaluate models for code and reasoning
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
       of [Section 14.3](#sec_qlearning), run five seeds each with
       $\epsilon$ held at $0$, $0.1$, $0.5$ and $1$, and with the schedule
       `linear_schedule(1.0, 0.05, num_episodes // 2)` that `q_learning`
       uses in [Section 14.3](#sec_qlearning). For each setting, report the mean
       training return, the success rate of the final greedy policy under
       `d2l.evaluate` over $1000$ episodes, the fraction of pairs tried, and
       $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$. Was your prediction right?
    1. Rank the settings by training return and by greedy success rate.
       Where do the two rankings disagree, and what explains the
       disagreement?

1. <a id="ex_qlearning-ucb-logarithmic-regret" name="ex_qlearning-ucb-logarithmic-regret"></a>**Logarithmic regret of UCB.** ●● With $\kappa = \sqrt{2}$, the rule
   [Eq. 14.4.2](#eq_ucb) is UCB1 of Auer et al. (2002),
   whose Theorem 1 bounds the expected regret after $t$ pulls of arms with
   rewards in $[0, 1]$ by
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   Derive this bound. The tool is Hoeffding's inequality: the mean
   $\hat{\mu}_n$ of $n$ independent rewards in $[0, 1]$ with mean $\mu$
   satisfies
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   and likewise for the lower tail.
    1. Fix a suboptimal arm $a$ and let
       $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$. Show that if arm $a$ is
       pulled at a step $u \leq t$ while $n(a) \geq n_0$, then either the
       index of the best arm lies at or below $\mu^*$, or the empirical
       mean of arm $a$ exceeds $\mu_a$ by more than its bonus.
    1. For fixed pull counts of both arms, bound the probability of each
       of the two events at step $u$ by $u^{-4}$. Take a union bound over
       the counts and sum over $u$ to show
       $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ after $t$ pulls.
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
       $\kappa > 1$.)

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
    1. Run $200$ runs of UCB with $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$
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

A *demonstration* is a trajectory recorded from an expert. Behavior cloning keeps only the states the expert visited and the actions it took there; it uses no rewards and no transition model. On the lake, the expert is the optimal policy $\pi^*$ that value iteration computes in [Section 14.2](#sec_valueiter), so in this section $\pi^*$ names both the optimal policy and the expert. We use calm ice, where every command moves the agent in the intended direction. The expert then walks the same six-move path from the start to the goal in every episode, and its states form a narrow tube through the lake, like the middle of the lane in Pomerleau's recordings. Because the model of the lake is known, we can compute every success rate exactly and compare the learner with the expert without sampling noise.

#### The Reduction to Classification <a id="the-reduction-to-classification" name="the-reduction-to-classification"></a>

The cell below builds the calm lake as a `TabularMDP`, the arrays $P$ and $r$ with the discount $\gamma$ of [Section 14.1](#sec_mdp), solves it with `d2l.value_iteration`, and reads the expert off `mdp.backup`, the Bellman operator applied to $V^*$, by taking the best action in each state. `demonstrations` rolls the expert in the environment and records only what it saw and what it did:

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

Behavior cloning treats these pairs as [Section 3.1](08_chapter_linear-classification.md#sec_softmax) treated images and labels: the state is the input, the expert's action is the class, and we fit a conditional distribution $\pi_\theta(a \mid s)$ with parameters $\theta$ by maximizing the log-likelihood $\sum_i \log \pi_\theta(a_i \mid s_i)$, that is, by minimizing the cross-entropy. All we need is a policy with parameters and a way to take gradient steps on it.

#### The Policy Container <a id="the-policy-container" name="the-policy-container"></a>

`Policy` holds a network `policy` that maps a state to one score per action, so that $\pi_\theta(\cdot \mid s)$ is the softmax of the scores at $s$, together with an Adam optimizer `opt_pi` for its parameters. `log_prob` returns $\log \pi_\theta(a \mid s)$ for a batch of states and the actions taken there, the quantity that behavior cloning maximizes:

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

The `tabular` constructor is a softmax-regression model: an embedding table holds one preference $\theta_{s,a}$ per state--action pair, an integer state indexes its row, and a softmax produces $\pi_\theta(\cdot\mid s)$. Zero initialization makes the initial policy uniform.

The argument `seed` fixes the random initialization of the networks that
this and later constructors build. `seeded` starts PyTorch's CPU generator
from `seed` inside a `with` block and restores the generator's state
afterwards, so the seed affects no random draw outside the constructor.

The environment exchanges NumPy integers and arrays, so three methods convert at the boundary. `act` samples an action from $\pi_\theta(\cdot \mid s)$ with a NumPy generator that the caller passes in, so all randomness that reaches the environment comes from one visible source. It follows the acting protocol of `d2l.evaluate` from [Section 14.2](#sec_valueiter), which averages the returns of sampled episodes. `act_greedy` returns the most probable action, and `log_prob_np` returns log-probabilities as a NumPy array:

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

For a policy over a small set of states, `probs` reads the whole table $\pi_\theta(a \mid s)$ off the learner as an array, for the exact computations of this chapter:

<a id="imitation-the-policy-container-1" name="imitation-the-policy-container-1"></a>

```python
@d2l.add_to_class(Policy)  #@save
def probs(self, num_states, num_actions):
    """pi(a|s) for every pair, as a (num_states, num_actions) numpy array."""
    s, a = np.divmod(np.arange(num_states * num_actions), num_actions)
    return np.exp(self.log_prob_np(s, a)).reshape(num_states, num_actions)
```

#### Fitting the Clone <a id="fitting-the-clone" name="fitting-the-clone"></a>

Fitting the clone is gradient ascent on $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ with every weight $w_i$ equal to one. `policy_step` takes one optimizer step on this objective for a batch of states, actions and weights:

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

How long should the fit run? Trained to convergence, a table with one row per state would copy the six demonstrated actions exactly, and on calm ice the clone would then walk the expert's path every time. Real classifiers are not exact: inputs that look alike, limited capacity and noisy labels leave some error on the training distribution. To give the clone such an error, `clone` calls `policy_step` with unit weights until $\pi_\theta$ disagrees with the demonstrated actions with probability at most $\varepsilon = 0.2$, averaged over the pairs. The stopping rule fixes $\varepsilon$, so every comparison in this section holds the fit error constant:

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

A classifier's guarantee refers to the distribution its training data came from. Behavior cloning trains on the states the expert visits and is deployed on the states its own actions produce. We deploy the clone in two ways: greedily, taking the most probable action, and by sampling from $\pi_\theta$ with `act`, as a language model samples its next token.

Because the lake is known, the state distribution of a policy can be computed instead of sampled. Let $d^\pi_t(s)$ be the probability that policy $\pi$ is in state $s$ after $t$ steps. It starts with all mass on the start state, and one step moves the mass through the policy and the kernel:

$$d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) \sum_a \pi(a \mid s)\, P(s' \mid s, a).$$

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

The expert's path on the lake is six moves long. How does the cost of a per-step error grow when the task is longer? Supervised learning bounds the probability of an error at one decision. In a sequential task an early error changes all later states and can cost all later rewards. Demonstrations sample states from the expert's distributions $d^{\pi^*}_t$, so behavior cloning controls the clone's error rate there and nowhere else.

**Proposition (compounding error).** *Consider an episodic task of $T$ steps with rewards in $[0, 1]$ at every step, and a policy $\hat\pi$ that at every step $t$ disagrees with the expert with probability at most $\varepsilon$ when the state is drawn from the expert's distribution $d^{\pi^*}_t$. (i) The expected return of $\hat\pi$ falls short of the expert's by at most $\varepsilon T(T+1)/2 \leq \varepsilon T^2$, and there are tasks in which the shortfall is of this order whenever $\varepsilon T \leq 1$. (ii) If instead $\hat\pi$ disagrees with probability at most $\varepsilon$ when the state is drawn from its own distribution $d^{\hat\pi}_t$, and one wrong action followed by the expert's behavior costs at most $u$, the shortfall is at most $u \varepsilon T$* (Ross & Bagnell, 2010).

**Proof.** (i) Run $\hat\pi$ and the expert from the same start with the same environment randomness, so that their trajectories coincide until $\hat\pi$ first takes an action the expert would not take. The expert's state at step $t$ is drawn from $d^{\pi^*}_t$, and the first disagreement can fall at step $t$ only if $\hat\pi$ disagrees at that state, which has probability at most $\varepsilon$. From then on $\hat\pi$ can lose at most the rewards of steps $t, \ldots, T$, which number $T-t+1$. Summing over $t$, the shortfall is at most $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Let $\pi_k$ follow $\hat\pi$ for the first $k$ steps and the expert afterwards, so that $\pi_0$ is the expert and $\pi_T$ is $\hat\pi$. Two consecutive hybrids $\pi_{k-1}$ and $\pi_k$ differ only in the action at step $k$, taken at a state drawn from $d^{\hat\pi}_k$. That action disagrees with the expert with probability at most $\varepsilon$, and a disagreement followed by the expert's behavior costs at most $u$. The expert's return minus that of $\hat\pi$ is the sum of the $T$ differences between consecutive hybrids, hence at most $u \varepsilon T$. $\blacksquare$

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

The clone leaves the path in 17% of its episodes, always through a wrong action at state 0 into cell 1, or at state 9 or 14 into cell 10 ([Figure: Where this section's clone goes on the calm lake](#fig_rl_compounding_error)). Episodes that stay on the path reach the goal 72% of the time, and episodes that leave it 39% of the time. The loss splits accordingly. Of the 34 points, 24 are falls from the path itself ($0.828 \times 0.285$) and 10 are failures after leaving it ($0.172 \times 0.606$). A learner with the clone's error at every cell would reach the goal 73.5% of the time, so labels off the path can recover about 7.5 of the 34 points, less than the 10, because a labeled cell still errs 18% of the time. On this lake distribution shift accounts for about a fifth of the clone's loss. The rest is the 18% error itself, on the path and off it, which no change of data removes. On a longer path the clone leaves it far more often; exercise [DAgger on a longer path](#ex_imitation-dagger-s-budget) finds what that does to the two parts of the loss on the $8 \times 8$ lake.

![Where this section's clone goes on the calm lake. Blue arrows mark the expert's six-move path. Each cell shows the probability that the deployed clone, which samples its actions and disagrees with the expert with probability $\varepsilon = 0.18$ on the expert's states, enters the cell within the 100-step limit; darker cells are entered more often. The dashed arrows are the clone's exits from the path into cells where it has no data and acts uniformly: from 0 into 1, and from 9 or 14 into 10. The clone reaches the goal with probability $0.66$; the holes beside the path, 5 and 12, take most of the rest.](img/mdl-rl-compounding-error.svg)

<a id="fig_rl_compounding_error" name="fig_rl_compounding_error"></a>

### Interactive Data Collection <a id="interactive-data-collection" name="interactive-data-collection"></a>

#### Dataset Aggregation <a id="subsec_il_dagger" name="subsec_il_dagger"></a>

More demonstrations cannot fix the shift, because the expert never visits the cells where the clone goes wrong. The learner has to visit them, and the expert has to label them. *DAgger*, short for dataset aggregation, does this (Ross et al., 2011): it runs the current learner, asks the expert which action it would have taken at each state the learner visited, adds these pairs to the dataset, and refits ([Figure: One round of DAgger](#fig_rl_dagger_loop)). The model, the loss, the optimizer and the stopping rule stay as they are; only the data change.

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

The token MDP of [Section 14.1](#sec_mdp) makes supervised fine-tuning of a language model an instance of behavior cloning. The state is the context, the prompt with the tokens written so far; the action is the next token; the transition appends it with probability one; and the curated responses are the expert's demonstrations. The cross-entropy of fine-tuning is the negative log-likelihood of behavior cloning, summed over the tokens of each response. The horizon $T$ is the length of the response, and $u$ is the cost of one wrong token if the model continues well afterwards: little for an unusual but harmless word, a lot for a wrong digit early in a calculation that every later step builds on. At deployment the model samples its own tokens and conditions on them, so its contexts drift from those of the curated responses as a response grows.

DAgger for a language model needs an expert who labels the model's own prefixes: for each context the student generated, which token should come next. People cannot do this for millions of prefixes, but a larger model can. On-policy distillation trains a student on its own samples, with the next-token distributions of a teacher model as the labels (Agarwal et al., 2024); it is DAgger with the teacher as the expert on call. Behavior cloning is also the standard first baseline in offline reinforcement learning, where only a fixed dataset is available, and [Section 15.7](21_chapter_deep-reinforcement-learning.md#sec_offline) compares offline methods against it.

Behavior cloning turns an expert's recorded choices into a policy with nothing more than a classifier, and DAgger removes the part of its loss that comes from the learner's own states by changing the data alone. Both need an expert: one who demonstrates, and for DAgger one on call to label whatever the learner does. When no expert is available, two paths remain. If the rules of the environment are known and can be differentiated, good actions can be computed from them, and [Section 14.6](#sec_optimal_control) does so for continuous states and actions. If the rules are unknown as well, the cloning update still applies once the weight $w_i = 1$ is replaced by a number that says how well the action turned out. [Section 14.7](#sec_policygradient) derives that weight from the reward.

### Summary <a id="summary-5" name="summary-5"></a>

Behavior cloning fits a policy $\pi_\theta(a \mid s)$ to an expert's state--action pairs by cross-entropy, as softmax regression, and needs neither a transition model nor a reward; each fitting step is a gradient step on log-probabilities with unit weights. The fit controls the policy's error on the expert's state distribution, but the deployed policy visits the states its own actions produce. A per-step error $\varepsilon$ on the expert's states can cost up to $\varepsilon T(T+1)/2$ of return over $T$ steps, while the same error on the policy's own states costs at most $u \varepsilon T$ when one mistake costs at most $u$. On the six-move path of the calm lake, more expert data cannot change the clone, and the shift to states the expert never visits accounts for about a fifth of its loss. DAgger labels the learner's own states with the expert's actions and recovers that part by changing only the data.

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
    1. Let $q_s$ be the probability that one expert episode visits $s$.
       Compute $q_s$ exactly with the `absorbing` argument of `visitation`:
       make $s$ absorbing and read off the mass at $s$ after 100 steps. Which
       nonterminal state has $q_s = 0$, and what does that imply for any
       amount of expert data? How probable is a dataset of three episodes
       that never visits state 13?
    1. Treating the critical states as independent, predict from their $q_s$
       the probability that $n \in \{1, 3, 10\}$ expert episodes leave some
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
   Ross et al. (2011), the data-collecting policy $\pi_i$ of
   iteration $i$ takes the expert's action with probability $\beta_i$ at
   each step and the action of the current learner $\hat\pi_i$ otherwise.
   The next learner $\hat\pi_{i+1}$ minimizes the loss on the aggregated data
   of iterations $1, \ldots, i$, as refitting with `clone` does. Write
   $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ for the average state
   distribution of $\pi$, let $c(s, \pi) \in [0, c_{\max}]$ be a
   classification loss of $\pi$ at $s$, such as
   $\mathbf{1}(\pi(s) \neq \pi^*(s))$, and set
   $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$.
    1. Show that $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$.
    1. Let $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ be
       the loss of the best policy in hindsight, and suppose that the
       learners have average regret at most $\delta_N$:
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Show that some learner $\hat\pi_j$ of the sequence satisfies
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       The proof of Theorem 4.1 of the paper derives this bound before it
       simplifies the last sum.
    1. The loop of [Dataset Aggregation](#subsec_il_dagger) uses $\beta_1 = 1$ and
       $\beta_i = 0$ for $i \geq 2$. Specialize the bound to this schedule
       and to the 0-1 loss, and combine it with part (ii) of the proposition
       in [Quadratic and Linear Error Growth](#subsec_il_error_bounds). How must $N$ grow with $T$ for the
       term that does not involve $\varepsilon_N$ or $\delta_N$ to stay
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
    1. By the telescoping argument of [Reward Shaping and the Optimal Policy](#subsec_vi_shaping), every
       potential-based shaping $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ of $r$ with $\Phi = 0$ at terminal states keeps
       the expert optimal. Show that the zero reward makes the expert optimal
       as well. What do the two facts imply about recovering $r$ from
       demonstrations?
    1. Maximum-entropy inverse reinforcement learning
       (Ziebart et al., 2008) models the trajectories of a
       deterministic episodic task with a fixed start state as
       $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ over
       the feasible trajectories, and fits $\theta$ by maximizing the
       likelihood of the demonstrations. Why does this criterion reject the
       zero reward for an expert that reaches the goal? Suppose every
       feasible trajectory ends at a terminal state. Why can the criterion
       then not distinguish $r$ from its shaping with $\gamma = 1$, and
       which step of your argument fails for trajectories cut by a time
       limit?

[Discussions](https://d2l.discourse.group/t/36796)

## Optimal Control, LQR, and Model Predictive Control <a id="sec_optimal_control" name="sec_optimal_control"></a>

Dynamic programming ([Section 14.2](#sec_valueiter)) solved the slippery lake by sweeping a table of sixteen state values until Bellman's optimality equation held at every cell, and every method since, from Q-learning to behavior cloning, has kept one table row per state. What happens when the state is a continuous vector $\mathbf{x}_t \in \mathbb{R}^d$ of positions, angles, and velocities, as in the vehicle of [Section 14.1](#sec_mdp), and the action is a continuous control $\mathbf{u}_t \in \mathbb{R}^m$ that acts through known dynamics $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$? Grids do not scale: partitioning each of $d$ coordinates into $100$ bins produces $100^d$ cells, Bellman's *curse of dimensionality* (BellmanDPBook).

Control theory solved this problem in continuous state and action spaces long before deep reinforcement learning, starting from an algebraic observation due to Kalman (1960). When the transition dynamics are linear in the state and control, and the one-step cost is quadratic in both, Bellman's backward dynamic programming preserves the quadratic form of the value function at every step. Instead of a table of $100^d$ entries, the exact value function $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ is parameterized by a symmetric $d \times d$ matrix $\mathbf{P}_t$ with $d(d+1)/2$ independent numbers. The Bellman backup reduces to the *Riccati recursion*, and the optimal policy is a linear state-feedback law $\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t$: the *Linear-Quadratic Regulator* (LQR) (Kalman, 1960; Anderson & Moore, 2007).

Most physical systems are nonlinear, and actuators saturate. Two ideas extend LQR to nonlinear continuous control and form the backbone of modern trajectory optimization and robotics (Tedrake, 2023; Bertsekas, 2025). First, *iterative LQR* (iLQR) (Li & Todorov, 2004) repeatedly linearizes the nonlinear dynamics and quadratizes the cost around a candidate trajectory, solving a time-varying LQR problem in the backward pass to improve the trajectory in the forward pass. Second, *Model Predictive Control* (MPC) (Rawlings et al., 2017) turns finite-horizon trajectory optimization into a closed-loop policy: at every step $t$, it re-solves the control problem over a receding lookahead horizon from the current measured state $\mathbf{x}_t$, applies only the first control $\mathbf{u}_{t|t}^*$, and re-plans at step $t+1$. This section develops LQR, iLQR, and receding-horizon MPC, showing where local linear feedback suffices, where nonlinear energy pumping is required, and how MPC sets the stage for planning with learned neural dynamics in [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based).

<a id="optimal-control-imports" name="optimal-control-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Linear-Quadratic Regulation <a id="linear-quadratic-regulation" name="linear-quadratic-regulation"></a>

#### State-Space Dynamics and Quadratic Costs <a id="state-space-dynamics-and-quadratic-costs" name="state-space-dynamics-and-quadratic-costs"></a>

In control notation, a continuous state is written $\mathbf{x}_t \in \mathbb{R}^d$ and an action (or control input) is written $\mathbf{u}_t \in \mathbb{R}^m$. Whereas reinforcement learning maximizes a reward $r(\mathbf{x}_t, \mathbf{u}_t)$, optimal control minimizes a stage cost $c(\mathbf{x}_t, \mathbf{u}_t) = -r(\mathbf{x}_t, \mathbf{u}_t)$. A discrete-time linear system evolves as

$$\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t,$$

<p align="right">(14.6.1)</p>

<a id="eq_lqr_dynamics" name="eq_lqr_dynamics"></a>

where $\mathbf{A} \in \mathbb{R}^{d \times d}$ is the state-transition matrix and $\mathbf{B} \in \mathbb{R}^{d \times m}$ is the control-input matrix (the discrete-time counterpart of the linear ODEs in [Section 38.1](35_chapter_mdl-dynamics.md#sec_mdl-odes-solvers)). The target state is the origin $\mathbf{x} = \mathbf{0}$. Over a finite horizon of $H$ steps, we minimize the total quadratic cost

$$J(\mathbf{x}_0, \mathbf{u}_{0:H-1}) = \sum_{t=0}^{H-1} \big(\mathbf{x}_t^\top \mathbf{Q}\mathbf{x}_t + \mathbf{u}_t^\top \mathbf{R}\mathbf{u}_t\big) + \mathbf{x}_H^\top \mathbf{Q}_H \mathbf{x}_H,$$

<p align="right">(14.6.2)</p>

<a id="eq_lqr_cost" name="eq_lqr_cost"></a>

where $\mathbf{Q} \succeq \mathbf{0}$ and $\mathbf{Q}_H \succeq \mathbf{0}$ are symmetric positive-semidefinite $d \times d$ state-cost matrices, and $\mathbf{R} \succ \mathbf{0}$ is a symmetric positive-definite $m \times m$ control-cost matrix. Requiring $\mathbf{R} \succ \mathbf{0}$ ensures that large control efforts always carry a positive penalty, so the one-step minimization over $\mathbf{u}_t$ has a unique finite solution.

#### Exact Continuous Dynamic Programming and the Riccati Recursion <a id="exact-continuous-dynamic-programming-and-the-riccati-recursion" name="exact-continuous-dynamic-programming-and-the-riccati-recursion"></a>

Let $V_t(\mathbf{x})$ be the optimal cost-to-go from state $\mathbf{x}$ at step $t \in \{0, \ldots, H\}$. At the terminal step $t = H$, no control remains and $V_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_H \mathbf{x}$ with $\mathbf{P}_H = \mathbf{Q}_H$. Moving backward from $t+1$ to $t$, the finite-horizon form of Bellman's optimality equation ([Section 14.2](#sec_valueiter)) states that

$$V_t(\mathbf{x}) = \min_{\mathbf{u} \in \mathbb{R}^m} \Big\{ \mathbf{x}^\top \mathbf{Q}\mathbf{x} + \mathbf{u}^\top \mathbf{R}\mathbf{u} + V_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \Big\}.$$

<p align="right">(14.6.3)</p>

<a id="eq_lqr_bellman" name="eq_lqr_bellman"></a>

Suppose by backward induction that $V_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}_{t+1} \mathbf{x}'$ for a symmetric positive-semidefinite matrix $\mathbf{P}_{t+1} \succeq \mathbf{0}$. Substituting $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ expands the bracketed action-value function $Q_t(\mathbf{x}, \mathbf{u})$ into a strictly convex quadratic in $\mathbf{u}$:

$$
\begin{aligned}
Q_t(\mathbf{x}, \mathbf{u}) &= \mathbf{x}^\top(\mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A})\mathbf{x} + 2\mathbf{u}^\top \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} \\
&\quad + \mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u}.
\end{aligned}
$$

Setting the gradient with respect to $\mathbf{u}$ to zero,

$$\nabla_{\mathbf{u}} Q_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0},$$

yields the unique optimal control in closed form:

$$\mathbf{u}_t^* = -\mathbf{K}_t \mathbf{x}_t, \qquad \mathbf{K}_t = (\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1} \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.$$

<p align="right">(14.6.4)</p>

<a id="eq_lqr_gain" name="eq_lqr_gain"></a>

Substituting $\mathbf{u} = -\mathbf{K}_t \mathbf{x}$ back into $Q_t(\mathbf{x}, \mathbf{u})$ confirms that $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ remains purely quadratic, where $\mathbf{P}_t$ obeys the backward *discrete-time Riccati recursion*:

$$
\begin{aligned}
\mathbf{P}_t &= \mathbf{Q} + \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{A} \\
&\quad - \mathbf{A}^\top \mathbf{P}_{t+1}\mathbf{B}(\mathbf{R} + \mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top \mathbf{P}_{t+1}\mathbf{A}.
\end{aligned}
$$

<p align="right">(14.6.5)</p>

<a id="eq_riccati_recursion" name="eq_riccati_recursion"></a>

The recursion runs backward once, from $\mathbf{P}_H = \mathbf{Q}_H$, and needs no state to do so. Running the system is then cheap: at each step the controller measures $\mathbf{x}_t$ and multiplies it by a stored gain, as [Figure: LQR in closed loop](#fig_rl_lqr_loop) shows.

![LQR in closed loop. The controller multiplies the measured state $\mathbf{x}_t$ by the gain $-\mathbf{K}_t$, the system (the *plant*, in control terms) responds with the next state, and that state is measured in turn. All gains are computed by the backward Riccati recursion before the loop starts.](img/mdl-rl-lqr-loop.svg)

<a id="fig_rl_lqr_loop" name="fig_rl_lqr_loop"></a>

Three properties of [Eq. 14.6.4](#eq_lqr_gain) and [Eq. 14.6.5](#eq_riccati_recursion) deserve emphasis:

1. **No curse of dimensionality:** Each Bellman backup replaces a minimization over an infinite action space $\mathbb{R}^m$ and all states $\mathbb{R}^d$ by $O(d^3 + m^3)$ matrix operations on $\mathbf{P}_{t+1}$.
2. **Linear feedback gain:** The optimal policy $\pi_t^*(\mathbf{x}) = -\mathbf{K}_t \mathbf{x}$ is linear in the state, and the gain matrix $\mathbf{K}_t \in \mathbb{R}^{m \times d}$ depends only on $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$, not on the initial state $\mathbf{x}_0$.
3. **Certainty equivalence:** Even if zero-mean independent noise $\mathbf{w}_t$ with covariance $\boldsymbol{\Sigma}$ is added to the transition ($\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$), the cross term $\mathbb{E}[\mathbf{w}_t^\top \mathbf{P}_{t+1}(\mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t)]$ vanishes, adding only the constant $\textrm{tr}(\mathbf{P}_{t+1}\boldsymbol{\Sigma})$ to the value function while leaving the optimal feedback matrix $\mathbf{K}_t$ unchanged (exercise [Certainty equivalence under additive Gaussian noise](#ex_optimal-control-certainty-equivalence)).

As the horizon $H \to \infty$ (under standard controllability and observability conditions), $\mathbf{P}_t$ converges to a stationary solution $\mathbf{P}_\infty$ of the *Discrete Algebraic Riccati Equation* (DARE), and the time-invariant controller $\mathbf{u}_t = -\mathbf{K}_\infty \mathbf{x}_t$ stabilizes the closed-loop dynamics $\mathbf{x}_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}_\infty)\mathbf{x}_t$ so that every eigenvalue of $\mathbf{A} - \mathbf{B}\mathbf{K}_\infty$ lies strictly inside the unit circle, $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) < 1$.

#### The Double Integrator <a id="the-double-integrator" name="the-double-integrator"></a>

We test `riccati_lqr` on the vehicle from the state-augmentation example of [Section 14.1](#sec_mdp): a unit mass moving along a line with state $\mathbf{x}_t = (p_t, v_t)^\top$ (position and velocity), control $u_t$ (acceleration), and time step $\Delta t = 0.1$. By Newton's laws, $p_{t+1} = p_t + v_t \Delta t + \frac{1}{2} u_t \Delta t^2$ and $v_{t+1} = v_t + u_t \Delta t$. We penalize position and velocity deviations with $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ and sweep the control-effort weight $r_u \in \{0.01, 0.10, 1.00\}$ in $\mathbf{R} = [r_u]$:

<a id="optimal-control-riccati-lqr" name="optimal-control-riccati-lqr"></a>

```python
def riccati_lqr(A, B, Q, R, H=100):
    """Backward Riccati recursion for horizon H; returns (Ps, Ks) from t=0..H."""
    P = Q.copy()
    Ps, Ks = [P], []
    for _ in range(H):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P = Q + A.T @ P @ (A - B @ K)
        Ks.append(K)
        Ps.append(P)
    return Ps[::-1], Ks[::-1]

dt = 0.1
A_di = np.array([[1.0, dt], [0.0, 1.0]])
B_di = np.array([[0.5 * dt**2], [dt]])
Q_di = np.diag([1.0, 0.1])

for ru in (0.01, 0.10, 1.00):
    Ps, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    K_inf, P_inf = Ks[0][0], Ps[0]
    rho = np.abs(np.linalg.eigvals(A_di - B_di @ Ks[0])).max()
    print(f'R={ru:4.2f}  K_inf=[{K_inf[0]:5.3f}, {K_inf[1]:5.3f}]  '
          f'P_00={P_inf[0, 0]:5.2f}  rho(A - B K)={rho:.3f}')
```

We can also plot the closed-loop position trajectories $p_t$ starting from $\mathbf{x}_0 = (1, 0)^\top$ under the three control-effort penalties:

<a id="optimal-control-riccati-plot" name="optimal-control-riccati-plot"></a>

```python
trajs, steps_di = [], np.arange(51) * dt
for ru in (0.01, 0.10, 1.00):
    _, Ks = riccati_lqr(A_di, B_di, Q_di, np.array([[ru]]), H=100)
    x, xs_di = np.array([1.0, 0.0]), [1.0]
    for _ in range(50):
        x = (A_di - B_di @ Ks[0]) @ x
        xs_di.append(x[0])
    trajs.append(xs_di)
d2l.plot(steps_di, trajs, 'time (s)', 'position $p_t$',
         legend=['R = 0.01', 'R = 0.10', 'R = 1.00'], figsize=(5, 3))
```

Look at the two components of the stationary feedback law $u_t^* = -k_p p_t - k_v v_t$: dynamic programming has automatically derived a *proportional-derivative* (PD) controller, pushing back against the position error $p_t$ with gain $k_p$ and damping the velocity $v_t$ with gain $k_v$. When control effort is cheap ($R = 0.01$), LQR chooses aggressive gains $\mathbf{K}_\infty = [7.613, 4.585]$ that contract the state norm at rate $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}_\infty) = 0.761$ per step; when control effort is expensive ($R = 1.00$), it uses gentle accelerations $\mathbf{K}_\infty = [0.930, 1.395]$ with contraction rate $\rho = 0.930$ and a higher cumulative cost $V_0(\mathbf{x}_0) = \mathbf{x}_0^\top \mathbf{P}_\infty \mathbf{x}_0$ ($P_{00} = 15.00$ vs. $6.02$).

### Linearizing a Nonlinear System Around an Equilibrium <a id="linearizing-a-nonlinear-system-around-an-equilibrium" name="linearizing-a-nonlinear-system-around-an-equilibrium"></a>

#### Analytical Linearization of `Pendulum-v1` <a id="analytical-linearization-of-pendulum-v1" name="analytical-linearization-of-pendulum-v1"></a>

Now consider a physical benchmark that will accompany us through the rest of this chapter and [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl): the inverted pendulum (`Pendulum-v1`). A rigid rod of mass $m = 1$ and length $l = 1$ is pivoted at one end under gravity $g = 10$ and driven by a bounded motor torque $u_t \in [-2, 2]$. Its continuous state is $\mathbf{x}_t = (\vartheta_t, \dot\vartheta_t)^\top$, where $\vartheta_t$ is the angle measured from the upright vertical ($\vartheta = 0$ upright, $\vartheta = \pi$ hanging straight down) and $\dot\vartheta_t \in [-8, 8]$ is the angular velocity. Because the peak gravitational torque at the horizontal ($\vartheta = \pi/2$) is $mgl/2 = 5 > 2$, the motor is *underactuated*: it cannot lift the rod directly from the bottom to the top in a single push. Over one simulator step of $\Delta t = 0.05\text{ s}$, the semi-implicit Euler transition $\mathbf{x}_{t+1} = f(\mathbf{x}_t, u_t)$ is

$$
\begin{aligned}
\dot\vartheta_{t+1} &= \dot\vartheta_t + \Big(\frac{3g}{2l}\sin\vartheta_t + \frac{3}{ml^2}u_t\Big)\Delta t, \\
\vartheta_{t+1} &= \vartheta_t + \dot\vartheta_{t+1}\Delta t,
\end{aligned}
$$

<p align="right">(14.6.6)</p>

<a id="eq_pendulum_discrete" name="eq_pendulum_discrete"></a>

with angular velocity clipped to $[-8, 8]$. Each step incurs the quadratic stage cost $c(\vartheta_t, \dot\vartheta_t, u_t) = \vartheta_t^2 + 0.1\,\dot\vartheta_t^2 + 0.001\,u_t^2$ (with $\vartheta_t$ wrapped to $[-\pi, \pi]$, corresponding to $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ and $\mathbf{R} = [[0.001]]$), or equivalently emits the reward $r_t = -c(\vartheta_t, \dot\vartheta_t, u_t)$. Standard benchmark episodes run for $200$ steps ($10\text{ s}$): an uncontrolled pendulum scores around $-1{,}200$ to $-1{,}500$, whereas a controller that swings the rod up and balances it upright averages about $-200$ or better over the benchmark's random starting states. Here we plan directly with the known equations of motion [Eq. 14.6.6](#eq_pendulum_discrete); [Section 14.9](#sec_deeprl), [Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac), and [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) will return to this exact pendulum benchmark when the agent must act or learn a dynamics model without knowing the physics.

The upright posture $\mathbf{x}^* = (0, 0)^\top$ with zero torque $u^* = 0$ is a fixed point, $f(\mathbf{x}^*, u^*) = \mathbf{x}^*$. Near any reference pair $(\bar{\mathbf{x}}, \bar{u})$, a first-order Taylor expansion approximates the nonlinear transition by a local linear model in the deviations $\delta\mathbf{x}_t = \mathbf{x}_t - \bar{\mathbf{x}}$ and $\delta u_t = u_t - \bar{u}$:

$$
\begin{aligned}
f(\mathbf{x}_t, u_t) - f(\bar{\mathbf{x}}, \bar{u}) &\approx \mathbf{A}(\bar{\mathbf{x}}, \bar{u})\,\delta\mathbf{x}_t + \mathbf{B}(\bar{\mathbf{x}}, \bar{u})\,\delta u_t, \\
\mathbf{A} &= \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}, \bar{u}), \qquad \mathbf{B} = \frac{\partial f}{\partial u}(\bar{\mathbf{x}}, \bar{u}).
\end{aligned}
$$

<p align="right">(14.6.7)</p>

<a id="eq_local_linearization" name="eq_local_linearization"></a>

Differentiating [Eq. 14.6.6](#eq_pendulum_discrete) with respect to $(\vartheta_t, \dot\vartheta_t)$ and $u_t$ yields $\partial\dot\vartheta_{t+1}/\partial\vartheta_t = \frac{3g}{2l}\cos(\vartheta_t)\Delta t$ and $\partial\dot\vartheta_{t+1}/\partial u_t = \frac{3}{ml^2}\Delta t$:

<a id="optimal-control-upright-lqr" name="optimal-control-upright-lqr"></a>

```python
def pendulum_jacobians(th, dt=0.05, g=10.0):
    """Exact Jacobians (A, B) of Pendulum-v1 at angle th."""
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_du = 3.0 * dt
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_du * dt], [dthdot_du]])
    return A, B

A_p, B_p = pendulum_jacobians(0.0)
Q_p, R_p = np.diag([1.0, 0.1]), np.array([[0.001]])
Ps_p, Ks_p = riccati_lqr(A_p, B_p, Q_p, R_p, H=200)
K_lqr = Ks_p[0][0]
eigs_open = np.linalg.eigvals(A_p).real
eigs_closed = np.linalg.eigvals(A_p - B_p @ Ks_p[0]).real
print(f'A at upright:\n{A_p}')
print(f'open-loop eigenvalues:   {eigs_open[0]:.4f}, {eigs_open[1]:.4f}')
print(f'LQR gain K_inf:          [{K_lqr[0]:.3f}, {K_lqr[1]:.3f}]')
print(f'closed-loop eigenvalues: {eigs_closed[0]:.4f}, {eigs_closed[1]:.4f}')
```

At the upright fixed point, the open-loop Jacobian $\mathbf{A}$ has an unstable eigenvalue $\lambda_1 = 1.2133 > 1$: any small tilt grows exponentially at over $21\%$ per step, as seen in the phase portrait of [Section 38.1](35_chapter_mdl-dynamics.md#sec_mdl-odes-solvers). Solving the Riccati recursion with `Pendulum-v1`'s cost matrices $\mathbf{Q} = \textrm{diag}(1, 0.1)$ and $\mathbf{R} = [[0.001]]$ produces the feedback gain $\mathbf{K}_\infty = [19.693, 5.263]$, which pulls both closed-loop eigenvalues inside the unit circle ($\lambda_1 = 0.8537, \lambda_2 = 0.2467$).

#### Torque Saturation and the Basin of Attraction <a id="torque-saturation-and-the-basin-of-attraction" name="torque-saturation-and-the-basin-of-attraction"></a>

How far from the top can this linear controller catch the pendulum when the motor torque is clipped to $[-2, 2]$? The gravitational torque pulling the pendulum down is $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, whereas the motor supplies at most $|u| = 2$. Once $|\vartheta| > \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), gravity exceeds the peak holding torque of the motor. We test the clipped LQR policy $u_t = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}_t, -2, 2)$ on the full nonlinear pendulum from five starting angles $\vartheta_0$ at rest:

<a id="optimal-control-lqr-basin" name="optimal-control-lqr-basin"></a>

```python
def wrap(th):
    return ((th + np.pi) % (2 * np.pi)) - np.pi

def pendulum_step(x, u, dt=0.05, g=10.0):
    """One step of nonlinear Pendulum-v1 dynamics in (theta, thetadot)."""
    th, thdot = x
    u_c = float(np.clip(u, -2.0, 2.0))
    newthdot = float(np.clip(thdot + (1.5 * g * np.sin(th) + 3.0 * u_c) * dt,
                             -8.0, 8.0))
    newth = th + newthdot * dt
    cost = wrap(th)**2 + 0.1 * thdot**2 + 0.001 * u_c**2
    return np.array([newth, newthdot]), cost

for th0 in (0.20, 0.40, 0.50, 0.60, np.pi):
    x, total_cost = np.array([th0, 0.0]), 0.0
    for _ in range(200):
        u = -(K_lqr[0] * wrap(x[0]) + K_lqr[1] * x[1])
        x, c = pendulum_step(x, u)
        total_cost += c
    print(f'th0={th0:4.2f} rad: 200-step return={-total_cost:8.2f}, '
          f'final theta={wrap(x[0]):+6.3f} rad')
```

Inside the static holding threshold ($\vartheta_0 = 0.20$ and $0.40\text{ rad}$), linear LQR drives the pendulum straight to upright ($\vartheta_{200} = 0.000$) with near-zero cost (returns $-0.32$ and $-2.97$). Just outside that threshold ($\vartheta_0 = 0.50\text{ rad}$), full negative torque $u = -2$ cannot arrest the fall, and the rod is still swinging through the bottom after 200 steps (return $-770.94$). Beyond the threshold the outcome is no longer monotone in $\vartheta_0$. From $0.60\text{ rad}$ the rod falls just the same, but after a few more swings it happens to come up slowly enough for the clipped controller to catch it (return $-546.37$). This is luck, not control. From the bottom ($\vartheta_0 = \pi$) the linear controller earns $-1471.86$ and never reaches the top. Because the motor is underactuated ($u_{\max} = 2 < 5$), swinging up from $\vartheta_0 = \pi$ requires *energy pumping*: pushing in one direction, reversing torque as the pendulum swings back through the bottom to build kinetic and potential energy, and only switching to upright stabilization once the rod climbs into the top catch basin.

### Nonlinear Trajectory Optimization via Iterative LQR <a id="nonlinear-trajectory-optimization-via-iterative-lqr" name="nonlinear-trajectory-optimization-via-iterative-lqr"></a>

#### Linearizing Along a Trajectory <a id="linearizing-along-a-trajectory" name="linearizing-along-a-trajectory"></a>

A single linearization at $(\mathbf{0}, 0)$ knows nothing about the nonlinear sin$(\vartheta)$ curvature along a swing from $\vartheta_0 = \pi$. *Iterative Linear-Quadratic Regulation* (iLQR) (Li & Todorov, 2004), a Gauss–Newton variant of Differential Dynamic Programming (Mayne, 1966), instead linearizes around an entire nominal trajectory.

To enforce the torque bound $u_t \in [-2, 2]$ smoothly without hard-clipping kinks, we parameterize $u_t = 2\tanh(v_t)$ via an unconstrained control variable $v_t \in \mathbb{R}$. Given any nominal control sequence $\bar{v}_{0:H-1}$ and its forward rollout $\bar{\mathbf{x}}_{0:H}$ under the true nonlinear dynamics $\mathbf{x}_{t+1} = f(\mathbf{x}_t, v_t)$ (without the velocity clip, which the swing-up below never reaches), each iteration of iLQR performs two passes:

1. **Backward Riccati pass along $(\bar{\mathbf{x}}_{0:H}, \bar{v}_{0:H-1})$:** At each step $t = H-1, \ldots, 0$, compute the local Jacobians $\mathbf{A}_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}_t, \bar{v}_t)$ and $\mathbf{B}_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}_t, \bar{v}_t)$, and form a second-order Taylor approximation of the action-value perturbation $\delta Q_t(\delta\mathbf{x}_t, \delta v_t)$ from the stage cost gradients $(\boldsymbol{\ell}_{\mathbf{x},t}, \ell_{v,t})$, Hessians $(\mathbf{L}_{\mathbf{x}\mathbf{x},t}, \ell_{vv,t})$, and the next step's value gradient $\mathbf{v}_{\mathbf{x},t+1}$ and Hessian $\mathbf{V}_{\mathbf{x}\mathbf{x},t+1}$:

   $$
   \begin{aligned}
   \mathbf{q}_{\mathbf{x},t} &= \boldsymbol{\ell}_{\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \qquad q_{v,t} = \ell_{v,t} + \mathbf{B}_t^\top \mathbf{v}_{\mathbf{x},t+1}, \\
   \mathbf{Q}_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}_{\mathbf{x}\mathbf{x},t} + \mathbf{A}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \qquad \mathbf{q}_{v\mathbf{x},t} = \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}_t, \\
   q_{vv,t} &= \ell_{vv,t} + \mu + \mathbf{B}_t^\top \mathbf{V}_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}_t,
   \end{aligned}
   $$

   where $\mu > 0$ is a Levenberg–Marquardt damping term. Minimizing over $\delta v_t$ gives an open-loop feedforward step $k_t = -q_{v,t}/q_{vv,t}$ and a local linear feedback gain $\mathbf{K}_t = -\mathbf{q}_{v\mathbf{x},t}/q_{vv,t}$.
2. **Forward rollout with backtracking line search:** Because the linear model is only accurate near $(\bar{\mathbf{x}}_t, \bar{v}_t)$, we roll out the *true nonlinear dynamics* with step size $\alpha \in \{1, 1/2, 1/4, \ldots\}$,

   $$
   \begin{aligned}
   v_t^{\textrm{new}} &= \bar{v}_t + \alpha\, k_t + \mathbf{K}_t(\mathbf{x}_t^{\textrm{new}} - \bar{\mathbf{x}}_t), \\
   \mathbf{x}_{t+1}^{\textrm{new}} &= f(\mathbf{x}_t^{\textrm{new}}, v_t^{\textrm{new}}),
   \end{aligned}
   $$

   <p align="right">(14.6.8)</p>

<a id="eq_ilqr_forward" name="eq_ilqr_forward"></a>

   and accept the first $\alpha$ that decreases the true nonlinear trajectory cost.

One design detail of the trajectory cost is instructive. To pump energy from $\vartheta_0 = \pi$, the pendulum must first swing to $\vartheta > \pi$ on the opposite side before whipping back toward $\vartheta = 0$. If we place a heavy quadratic penalty $\vartheta_t^2$ on every early step $t$, a local gradient method refuses to swing away from $0$ because $\vartheta_t^2$ increases during the back-swing. Weighting the state cost lightly during the swing phase ($q_{\textrm{run}} = 0.02$ for $t < H - 20$) and heavily during the final capture window ($q_T = 100$ for $t \geq H - 20$) lets iLQR use the early steps to pump energy and the final steps to lock the rod at $(\vartheta, \dot\vartheta) = (0, 0)$:

<a id="optimal-control-ilqr-swingup" name="optimal-control-ilqr-swingup"></a>

```python
def step_tanh(x, v, dt=0.05, g=10.0):
    """Nonlinear step and analytical Jacobians (A_t, B_t) for u = 2 tanh(v)."""
    th, thdot = x[0], x[1]
    th_v = np.tanh(v)
    u = 2.0 * th_v
    du_dv = 2.0 * (1.0 - th_v**2)
    newthdot = thdot + (1.5 * g * np.sin(th) + 3.0 * u) * dt
    newth = th + newthdot * dt
    dthdot_dth = 1.5 * g * np.cos(th) * dt
    dthdot_dv = 3.0 * dt * du_dv
    A = np.array([[1.0 + dthdot_dth * dt, dt], [dthdot_dth, 1.0]])
    B = np.array([[dthdot_dv * dt], [dthdot_dv]])
    return np.array([newth, newthdot]), A, B, u

def ilqr_swingup(x0, H=80, iters=35, q_run=0.02, r_v=0.02, q_T=100.0,
                 vs_init=None):
    """iLQR trajectory optimization from x0 over horizon H."""
    vs = (np.array(vs_init, dtype=float) if vs_init is not None
          else np.array([0.2 if t < 15 else 0.0 for t in range(H)]))
    Q_base = np.diag([1.0, 0.1])
    for _ in range(iters):
        xs, As, Bs, us, cost = [np.array(x0, dtype=float)], [], [], [], 0.0
        for t in range(H):
            x_next, A, B, u = step_tanh(xs[-1], vs[t])
            As.append(A); Bs.append(B); us.append(u)
            w = q_T if t >= H - 20 else q_run
            cost += w * (xs[-1] @ Q_base @ xs[-1]) + r_v * vs[t]**2
            xs.append(x_next)
        cost += q_T * (xs[-1] @ Q_base @ xs[-1])

        Vx = 2.0 * q_T * (Q_base @ xs[-1])
        Vxx = 2.0 * q_T * Q_base
        ks, Ks = np.zeros(H), np.zeros((H, 2))
        for t in range(H - 1, -1, -1):
            w = q_T if t >= H - 20 else q_run
            A, B = As[t], Bs[t]
            Qx = 2.0 * w * (Q_base @ xs[t]) + A.T @ Vx
            Qv = 2.0 * r_v * vs[t] + (B.T @ Vx).item()
            Qxx = 2.0 * w * Q_base + A.T @ Vxx @ A
            Qvv = 2.0 * r_v + 1e-2 + (B.T @ Vxx @ B).item()
            Qvx = (B.T @ Vxx @ A).ravel()
            ks[t], Ks[t] = -Qv / Qvv, -Qvx / Qvv
            Vx = Qx + Qvx * ks[t]
            Vxx = Qxx + np.outer(Qvx, Ks[t])

        for alpha in (1.0, 0.5, 0.25, 0.1, 0.03):
            x_new, vs_new, c_new = np.array(x0, dtype=float), np.zeros(H), 0.0
            for t in range(H):
                v_t = vs[t] + alpha * ks[t] + Ks[t] @ (x_new - xs[t])
                vs_new[t] = v_t
                w = q_T if t >= H - 20 else q_run
                c_new += w * (x_new @ Q_base @ x_new) + r_v * v_t**2
                x_new, _, _, _ = step_tanh(x_new, v_t)
            c_new += q_T * (x_new @ Q_base @ x_new)
            if c_new < cost:
                vs = vs_new
                break
    return np.array(xs), np.array(us), vs, Ks, cost

xs_nom, us_nom, vs_nom, Ks_nom, _ = ilqr_swingup([np.pi, 0.0], H=80, iters=35)
for t in range(0, 81, 10):
    u_t = us_nom[t] if t < 80 else 0.0
    print(f't={t:2d}  theta={xs_nom[t, 0]:7.4f}  '
          f'thetadot={xs_nom[t, 1]:7.4f}  u={u_t:+6.3f}')
d2l.plot(np.arange(80) * 0.05, [xs_nom[:-1, 0], xs_nom[:-1, 1], us_nom],
         'time (s)', 'angle / velocity / torque',
         legend=[r'angle $\vartheta_t$', r'velocity $\dot{\vartheta}_t$',
                 r'torque $u_t$'], figsize=(5.5, 3.2))
```

Look at the trajectory that iLQR discovers in 35 iterations from the bottom $(\pi, 0)$:

- **Steps 0 to 10 (initial back-swing):** It pushes left ($u_0 = -1.782$) to $\vartheta_{10} = 2.652\text{ rad}$.
- **Steps 10 to 30 (energy pump):** It reverses torque ($u_{10} = +0.965 \to u_{20} = +1.681$), driving the pendulum through the bottom to $\vartheta_{30} = 4.038\text{ rad}$ on the other side to store gravitational potential energy.
- **Steps 30 to 60 (whip and catch):** It reverses torque again ($u_{30} = -1.807 \to u_{40} = -1.832$), passing the bottom at up to $5.7\text{ rad/s}$ and still moving at $\dot\vartheta_{40} = -4.440\text{ rad/s}$ as it climbs past the horizontal ($\vartheta_{40} = 1.567\text{ rad}$) into the upright catch basin ($\vartheta_{50} = 0.375\text{ rad}$) and brakes smoothly to rest at the top ($\vartheta_{60} = 0.0009\text{ rad}$, $\vartheta_{80} = 0.0001\text{ rad}$, $u_{80} = 0.000$).

This plan is a local optimum, and we should not mistake it for the best swing-up. Each iLQR iteration improves the trajectory it was given, so the result depends on the initial control sequence. `ilqr_swingup` starts from a small push over the first 15 steps ($\bar{v}_t = 0.2$) and nothing after, and with a fixed damping $\mu$. The push matters: started from $\bar{v} = 0$, the same 35 iterations do not bring the rod to rest at the top. The dependence on the initial guess returns below, where it decides whether a controller recovers from a knock.

### Receding-Horizon Model Predictive Control <a id="receding-horizon-model-predictive-control" name="receding-horizon-model-predictive-control"></a>

#### Open-Loop Plans, Local Feedback Tubes, and Online Re-Planning <a id="open-loop-plans-local-feedback-tubes-and-online-re-planning" name="open-loop-plans-local-feedback-tubes-and-online-re-planning"></a>

An optimal trajectory $(\bar{\mathbf{x}}_{0:H}, \bar{u}_{0:H-1})$ is not yet a robust controller. We can execute the plan in three ways:

1. **Open-loop execution:** Apply the precomputed sequence $\bar{u}_t$ blind to the actual state $\mathbf{x}_t$. Because the upright posture is an unstable saddle, even a small disturbance or numerical drift pushes the trajectory off course.
2. **Time-varying LQR (TV-LQR) tracking:** Use the local feedback matrices $\mathbf{K}_t$ computed during the final backward pass of iLQR, applying $v_t = \bar{v}_t + \mathbf{K}_t(\mathbf{x}_t - \bar{\mathbf{x}}_t)$. This surrounds the nominal trajectory with a local linear feedback tube at zero online planning cost, but fails if a strong knock pushes $\mathbf{x}_t$ out of the tube into a region where a fresh swing-up pump is needed.
3. **Receding-horizon Model Predictive Control (MPC):** At every time step $t$, observe the true state $\mathbf{x}_t$, re-solve the finite-horizon control problem over a lookahead window starting from $\mathbf{x}_t$ (warm-started by shifting the previous step's plan by one step), apply *only the first control* $u_{t|t}^*$, and repeat at $t+1$ (Rawlings et al., 2017).

Our `mpc_action` settles two details of the third scheme. The first is the length of the window. The shifted plan is one step shorter than the plan before it, so the window starts at the 80 steps of the nominal plan and shrinks with it. Once `H_min` $= 25$ steps are left, the plan is padded with zeros and the window recedes at that length. The second detail is what to do when the warm start fails. Because iLQR is a local method, a warm-started plan stays near the old trajectory even when that trajectory no longer leads to the top. If the re-optimized plan ends more than $0.2\text{ rad}$ from upright, `mpc_action` discards it and plans a fresh swing-up over `H_mpc` $= 60$ steps ($3\text{ s}$), from the initial push that `ilqr_swingup` uses by default.

We compare all three controllers over $T = 120$ steps from $\mathbf{x}_0 = (\pi, 0)$ when an external angular-velocity impulse $\Delta\dot\vartheta \in \{0.0, +0.5, +2.2\}\text{ rad/s}$ strikes the pendulum at step $t = 45$, just as it climbs past the horizontal toward the upright catch basin:

<a id="optimal-control-mpc-comparison" name="optimal-control-mpc-comparison"></a>

```python
T = 120
xs_pad = np.vstack([xs_nom, np.zeros((T - 80, 2))])
vs_pad = np.concatenate([vs_nom, np.zeros(T - 80)])
us_pad = np.concatenate([us_nom, np.zeros(T - 80)])
Ks_pad = np.vstack([Ks_nom, np.tile(Ks_nom[-1], (T - 80, 1))])

def mpc_action(x, vs_warm, H_mpc=60, H_min=25):
    """One MPC step: re-optimize the shifted plan (at least H_min steps) from x;
    if it no longer ends at the top, plan afresh over H_mpc steps."""
    H = max(H_min, len(vs_warm))
    warm = np.concatenate([vs_warm, np.zeros(H)])[:H]
    xs_w, us_w, vs_w, _, _ = ilqr_swingup(x, H=H, iters=18, vs_init=warm)
    if abs(xs_w[-1, 0]) > 0.2:   # warm plan missed the top: re-seed
        _, us_s, vs_s, _, _ = ilqr_swingup(x, H=H_mpc, iters=25)
        return us_s[0], vs_s[0], vs_s[1:]
    return us_w[0], vs_w[0], vs_w[1:]

for impulse in (0.0, 0.5, 2.2):
    x_ol, x_tv, x_mpc = [np.array([np.pi, 0.0]) for _ in range(3)]
    ret_ol = ret_tv = ret_mpc = 0.0
    th_ol, th_tv, th_mpc = [], [], []
    vs_warm = vs_nom.copy()
    for t in range(T):
        if t == 45:
            for x in (x_ol, x_tv, x_mpc):
                x[1] += impulse
        th_ol.append(wrap(x_ol[0]))
        th_tv.append(wrap(x_tv[0]))
        th_mpc.append(wrap(x_mpc[0]))
        # 1. Open-loop
        ret_ol -= wrap(x_ol[0])**2 + 0.1 * x_ol[1]**2 + 0.001 * us_pad[t]**2
        x_ol, _, _, _ = step_tanh(x_ol, vs_pad[t])
        # 2. Time-varying LQR tracking
        v_tv = vs_pad[t] + Ks_pad[t] @ (x_tv - xs_pad[t])
        u_tv = 2.0 * np.tanh(v_tv)
        ret_tv -= wrap(x_tv[0])**2 + 0.1 * x_tv[1]**2 + 0.001 * u_tv**2
        x_tv, _, _, _ = step_tanh(x_tv, v_tv)
        # 3. Receding-horizon MPC
        u_m, v_m, vs_warm = mpc_action(x_mpc, vs_warm)
        ret_mpc -= wrap(x_mpc[0])**2 + 0.1 * x_mpc[1]**2 + 0.001 * u_m**2
        x_mpc, _, _, _ = step_tanh(x_mpc, v_m)
    print(f'impulse={impulse:+.1f} rad/s at t=45:')
    print(f'  Open-loop:  final theta={wrap(x_ol[0]):+6.3f}, return={ret_ol:6.1f}')
    print(f'  TV-LQR:     final theta={wrap(x_tv[0]):+6.3f}, return={ret_tv:6.1f}')
    print(f'  MPC (iLQR): final theta={wrap(x_mpc[0]):+6.3f}, return={ret_mpc:6.1f}')
d2l.plot(np.arange(T) * 0.05, [th_ol, th_tv, th_mpc],
         'time (s)', r'wrapped angle $\vartheta_t$ (rad)',
         legend=['Open-loop', 'TV-LQR', 'MPC (iLQR)'], figsize=(5.5, 3.2))
```

[Figure: Optimal control from local LQR to receding-horizon MPC](#fig_rl_optimal_control) places the three stages of this section side by side: the local LQR value contours and torque-saturation boundary around the upright equilibrium, the iLQR energy-pumping trajectory in the $(\vartheta, \dot\vartheta)$ phase plane, and the disturbance-rejection trajectories under the strong impulse $\Delta\dot\vartheta = +2.2\text{ rad/s}$ at $t = 45$.

![Optimal control from local LQR to receding-horizon MPC. (a) Upright LQR cost-to-go contours $V_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_\infty\mathbf{x}$ and the static holding boundary $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (dotted): starting from $\vartheta_0 = 0.40\text{ rad}$ converges to the origin (blue), whereas $\vartheta_0 = 0.50\text{ rad}$ saturates the motor torque $|u| \leq 2$ and falls away (orange dashed). (b) The 80-step iLQR swing-up trajectory in the $(\vartheta, \dot\vartheta)$ phase plane, pumping from $(\pi, 0)$ to $\vartheta_{30} = 4.04\text{ rad}$ before whipping through the bottom to the upright equilibrium $(0, 0)$. (c) Wrapped angle $\vartheta_t$ when an impulse $\Delta\dot\vartheta = +2.2\text{ rad/s}$ strikes at $t = 45$ ($2.25\text{ s}$, vertical dotted line): open-loop and TV-LQR fail, while receding-horizon MPC plans a new swing-up and returns to $\vartheta = 0$.](img/mdl-rl-optimal-control.svg)

<a id="fig_rl_optimal_control" name="fig_rl_optimal_control"></a>

The three disturbance levels on our pendulum benchmark separate the three controllers cleanly:

- **No disturbance ($\Delta\dot\vartheta = 0.0$):** All three swing the pendulum up, earning returns between $-332$ and $-334$ over the 120 steps. These lie below the $-200$ quoted for the benchmark, for two reasons. We start from the bottom, the worst state, whereas the benchmark averages over random starts. And iLQR minimizes its own trajectory cost, with a light state weight during the swing, not the pendulum reward that scores the return. Over the final 40 steps after $t=80$, open-loop begins to drift to $\vartheta_{120} = +0.075\text{ rad}$ at the unstable saddle, while TV-LQR and MPC hold $\vartheta_{120} = 0.000\text{ rad}$.
- **Moderate disturbance ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** Open-loop execution is knocked off its precomputed schedule, falls back down, and ends at $\vartheta_{120} = -2.939\text{ rad}$ (return $-502.3$). Both TV-LQR ($\vartheta_{120} = -0.001\text{ rad}$, return $-333.9$) and MPC ($\vartheta_{120} = +0.000\text{ rad}$, return $-331.7$) absorb the push and lock the rod upright.
- **Strong disturbance ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** The knock arrests the upward climb and sends the pendulum falling back toward the bottom. TV-LQR's linear feedback around the old nominal trajectory saturates its torque and fails ($\vartheta_{120} = +1.959\text{ rad}$, return $-797.9$), because recovering requires a new swing-up pump that does not exist in a linear neighborhood of the old trajectory. MPC restores the pendulum to the upright equilibrium ($\vartheta_{120} = 0.000\text{ rad}$, return $-558.2$), and it owes this to the re-seed rule. At the step of the knock the warm-started plan misses the top, so `mpc_action` plans a fresh swing-up from the post-disturbance state and follows it from there. Re-planning from the warm start alone would not recover, because the warm-started plan stays near the old trajectory.

#### From Classical Control to Reinforcement Learning <a id="from-classical-control-to-reinforcement-learning" name="from-classical-control-to-reinforcement-learning"></a>

[Table: The bridge between classical optimal control and reinforcement…](#tab_control_vs_rl) summarizes the dictionary between classical optimal control and reinforcement learning, and shows how the upcoming sections of this chapter and [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) relax each assumption of LQR and iLQR:

The bridge between classical optimal control and reinforcement learning.

<a id="tab_control_vs_rl" name="tab_control_vs_rl"></a>

| Concept | Classical Optimal Control | Reinforcement Learning |
|:--|:---|:---|
| Variables | state $\mathbf{x}_t \in \mathbb{R}^d$, control $\mathbf{u}_t \in \mathbb{R}^m$ | state $s_t \in \mathcal{S}$, action $a_t \in \mathcal{A}$ |
| Objective | minimize cumulative cost $\sum_t c(\mathbf{x}_t, \mathbf{u}_t)$ | maximize expected discounted return $\mathbb{E}[\sum_t \gamma^t r(s_t, a_t)]$ |
| Value function | cost-to-go $V_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}_t \mathbf{x}$ (LQR) | state value $V^\pi(s)$ or action value $Q^\pi(s, a)$ |
| Bellman backup | Riccati recursion [Eq. 14.6.5](#eq_riccati_recursion) | Bellman expectation / optimality operator ([Section 14.2](#sec_valueiter)) |
| Known nonlinear physics $f$ | gradient-based trajectory optimization (iLQR / DDP) + MPC | tree search or sampling-based MPC ([Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based)) |
| Unknown dynamics, learned $\hat{f}_\phi$ | system identification + certainty-equivalent MPC | model-based RL with random shooting / CEM ([Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based)) |
| Unknown dynamics, no model | model-free adaptive control | policy gradient ([Section 14.7](#sec_policygradient), [Section 14.9](#sec_deeprl)), PPO ([Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo)), DQN ([Section 15.4](21_chapter_deep-reinforcement-learning.md#sec_dqn)), SAC ([Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac)) |

When the dynamics $f$ are unknown and must be acted on without fitting a transition model, we cannot compute the Jacobians $\mathbf{A}_t = \partial f/\partial \mathbf{x}$ and $\mathbf{B}_t = \partial f/\partial \mathbf{u}$ required by the backward Riccati pass. [Section 14.7](#sec_policygradient) shows how a stochastic policy $\pi_\theta(a \mid s)$ bypasses these unknown derivatives by differentiating the log-probability of its own sampled actions instead.

### Summary <a id="summary-6" name="summary-6"></a>

For linear dynamics $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t$ and quadratic costs $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, Bellman's backward dynamic programming has an exact closed-form solution in continuous space: the cost-to-go is quadratic, $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$, where $\mathbf{P}_t$ obeys the backward Riccati recursion, and the optimal policy is the linear feedback controller $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ (LQR). Linearizing a nonlinear system around an unstable fixed point via its analytical Jacobians stabilizes states inside the actuator-limited catch basin, but fails outside it when underactuated swing-up pumping is needed. Iterative LQR (iLQR) repeatedly linearizes the dynamics and quadratizes the cost around a nominal trajectory, discovering multi-phase energy-pumping trajectories via backward Riccati passes and forward nonlinear rollouts. Executing an open-loop plan fails under disturbances, and time-varying LQR feedback around a fixed trajectory handles only small perturbations; receding-horizon Model Predictive Control (MPC) re-solves the finite-horizon problem from the current state at each step and recovers even when large disturbances force a completely new trajectory.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Completing the square in the Riccati backup.** Write $\mathbf{S}_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{B}$ and $\mathbf{K}_t = \mathbf{S}_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}_{t+1}\mathbf{A}$.
    1. Show by expanding the product that for every $\mathbf{x} \in \mathbb{R}^d$ and $\mathbf{u} \in \mathbb{R}^m$,

       $$Q_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + (\mathbf{u} + \mathbf{K}_t\mathbf{x})^\top \mathbf{S}_{t+1}(\mathbf{u} + \mathbf{K}_t\mathbf{x}),$$

       where $\mathbf{P}_t$ is given by [Eq. 14.6.5](#eq_riccati_recursion).
    1. Use $\mathbf{R} \succ \mathbf{0}$ and $\mathbf{P}_{t+1} \succeq \mathbf{0}$ to conclude that $\mathbf{S}_{t+1} \succ \mathbf{0}$, that $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}$ is the unique global minimizer of $Q_t(\mathbf{x}, \mathbf{u})$, and that $\mathbf{P}_t \succeq \mathbf{0}$.
    1. Verify the Joseph stabilized form

       $$\mathbf{P}_t = \mathbf{Q} + \mathbf{K}_t^\top\mathbf{R}\mathbf{K}_t + (\mathbf{A} - \mathbf{B}\mathbf{K}_t)^\top\mathbf{P}_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}_t),$$

       and explain why every term on the right-hand side is manifestly positive semidefinite even when $\mathbf{K}_t$ is replaced by an arbitrary feedback matrix $\mathbf{K}$.

1. <a id="ex_optimal-control-certainty-equivalence" name="ex_optimal-control-certainty-equivalence"></a>**Certainty equivalence under additive Gaussian noise.** Suppose the linear dynamics [Eq. 14.6.1](#eq_lqr_dynamics) are perturbed by independent zero-mean noise vectors $\mathbf{w}_0, \ldots, \mathbf{w}_{H-1}$ with covariance $\mathbb{E}[\mathbf{w}_t\mathbf{w}_t^\top] = \boldsymbol{\Sigma}$, so that $\mathbf{x}_{t+1} = \mathbf{A}\mathbf{x}_t + \mathbf{B}\mathbf{u}_t + \mathbf{w}_t$.
    1. Prove by backward induction that the optimal cost-to-go is $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x} + c_t$, where $\mathbf{P}_t$ obeys the exact same deterministic Riccati recursion [Eq. 14.6.5](#eq_riccati_recursion) and $c_t = \sum_{k=t+1}^{H} \textrm{tr}(\mathbf{P}_k \boldsymbol{\Sigma})$.
    1. Conclude that the optimal feedback policy $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ does not depend on the noise covariance $\boldsymbol{\Sigma}$. Where does this certainty-equivalence property break down if the noise is multiplicative, $\mathbf{x}_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}_t)\mathbf{x}_t + (\mathbf{B} + \tilde{\mathbf{B}}_t)\mathbf{u}_t$?

1. [code] **Controllability and the infinite-horizon limit.** A linear system $(\mathbf{A}, \mathbf{B})$ with $d$ states is *controllable* if the controllability matrix $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ has full row rank $d$.
    1. Show that starting from $\mathbf{x}_0 = \mathbf{0}$, the state reached after $d$ steps equals $\mathbf{x}_d = \mathcal{C}\,[\mathbf{u}_{d-1}^\top, \mathbf{u}_{d-2}^\top, \ldots, \mathbf{u}_0^\top]^\top$, so full row rank of $\mathcal{C}$ is necessary and sufficient to reach every target state in $\mathbb{R}^d$ in $d$ steps.
    1. Compute $\textrm{rank}(\mathcal{C})$ and $\det(\mathcal{C})$ for the double integrator $(\mathbf{A}_{\textrm{di}}, \mathbf{B}_{\textrm{di}})$ and for the linearized upright pendulum $(\mathbf{A}_p, \mathbf{B}_p)$.
    1. Set $\mathbf{B}_{\textrm{un}} = [0, 0]^\top$ on the first coordinate of a decoupled unstable system $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$, and run `riccati_lqr` for $H \in \{10, 50, 100\}$. Which entry of $\mathbf{P}_0$ diverges as $H \to \infty$, and why?

1. [code] **Energy shaping vs. trajectory optimization.** Classical nonlinear control often swings a pendulum up by controlling its total mechanical energy $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$, which equals $E^* = \frac{1}{2}mgl = 5$ at the upright rest equilibrium $(\vartheta=0, \dot\vartheta=0)$ and $-5$ at the bottom $(\vartheta=\pi, \dot\vartheta=0)$ (Tedrake, 2023).
    1. Show that along continuous-time frictionless trajectories ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), the time rate of change of energy is $\dot E = u\dot\vartheta$, so applying torque $u = -k_E (E - E^*)\dot\vartheta$ with $k_E > 0$ drives $(E - E^*)^2$ monotonically downward whenever $\dot\vartheta \neq 0$.
    1. Implement a hybrid controller on `pendulum_step` that applies clipped energy pumping $u = \textrm{clip}(-k_E (E - E^*)\dot\vartheta, -2, 2)$ (with a tiny initial kick $u_0 = 2$) when $|\textrm{wrap}(\vartheta)| > 0.35$, and switches to the upright LQR controller $u = \textrm{clip}(-\mathbf{K}_\infty \mathbf{x}, -2, 2)$ once $|\textrm{wrap}(\vartheta)| \leq 0.35$. Compare its 200-step return from $(\pi, 0)$ with iLQR's return.

1. [code] **Horizon length and terminal cost in MPC.** `mpc_action` re-optimizes the shifted plan over at least `H_min` $= 25$ steps and, when that plan misses the top, plans a fresh swing-up over `H_mpc` $= 60$ steps ($3\text{ s}$).
    1. Repeat the $\Delta\dot\vartheta = +2.2$ experiment of this section with `H_mpc` $\in \{15, 25, 40, 60\}$. For which horizons does MPC bring the pendulum back to the top? Compare them with the number of steps the nominal swing-up needs to reach the top, and explain why a short horizon traps the planner near the bottom.
    1. Replace the terminal cost matrix $q_T \mathbf{Q}_{\textrm{base}}$ in `ilqr_swingup` by the infinite-horizon DARE matrix $\mathbf{P}_\infty$ computed by `riccati_lqr` at the upright equilibrium. Show that for initial states already within the upright basin ($|\vartheta_0| \leq 0.35$), a receding-horizon LQR controller with terminal cost $\mathbf{x}_H^\top \mathbf{P}_\infty \mathbf{x}_H$ produces the *exact* infinite-horizon optimal control $\mathbf{u}_t^* = -\mathbf{K}_\infty \mathbf{x}_t$ even when the lookahead is a single step, $H = 1$.

1. **Pontryagin costates and value gradients.** Let $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ be a smooth deterministic system and $J = \sum_{t=0}^{H-1} c(\mathbf{x}_t, \mathbf{u}_t) + c_H(\mathbf{x}_H)$. Introduce Lagrange multipliers (called *costates* or *adjoints*) $\boldsymbol{\lambda}_1, \ldots, \boldsymbol{\lambda}_H \in \mathbb{R}^d$ for the constraints $\mathbf{x}_{t+1} - f(\mathbf{x}_t, \mathbf{u}_t) = \mathbf{0}$.
    1. Differentiate the Lagrangian $\mathcal{L} = J + \sum_{t=0}^{H-1} \boldsymbol{\lambda}_{t+1}^\top (f(\mathbf{x}_t, \mathbf{u}_t) - \mathbf{x}_{t+1})$ with respect to $\mathbf{x}_t$ and $\mathbf{u}_t$ to derive the backward adjoint equation

       $$\boldsymbol{\lambda}_H = \nabla_{\mathbf{x}} c_H(\mathbf{x}_H), \qquad \boldsymbol{\lambda}_t = \nabla_{\mathbf{x}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{A}_t^\top \boldsymbol{\lambda}_{t+1},$$

       and the gradient $\nabla_{\mathbf{u}_t} J = \nabla_{\mathbf{u}} c(\mathbf{x}_t, \mathbf{u}_t) + \mathbf{B}_t^\top \boldsymbol{\lambda}_{t+1}$ (Pontryagin et al., 1962).
    1. Compare the backward adjoint recursion with the first-order vectors $\mathbf{v}_{\mathbf{x},t}$ and $q_{v,t}$ in the backward pass of `ilqr_swingup` (and with backpropagation through time in [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)). What does iLQR's second-order Hessian recursion $\mathbf{V}_{\mathbf{x}\mathbf{x},t}$ add beyond first-order backpropagation through time?

[Discussions](https://d2l.discourse.group/t/36887)

## Policy Gradient <a id="sec_policygradient" name="sec_policygradient"></a>

In [Section 14.5](#sec_imitation) a policy learned from an expert, taking one ascent step on the log-probability of each demonstrated action with every action weighted by one. In [Section 14.6](#sec_optimal_control) a planner differentiated known transition equations $f(\mathbf{x}_t, \mathbf{u}_t)$ to compute backward Riccati gains. Now suppose there is neither an expert nor a known differentiable model of the environment—only the agent's own attempts and the reward each attempt earned. An obvious guess keeps the cloning update and changes the weights: push up the log-probability of every action the agent took, weighted by the return of the episode it belongs to, so that actions from episodes that paid off become more likely. Is this guess principled? How does the expected return change when the parameters $\theta$ of the policy move?

Ronald Williams answered this question in 1992 (Williams, 1992). The average of the guessed update is the gradient of the expected return, so the guess is stochastic gradient ascent, and he called the algorithm REINFORCE. The return of an episode depends on the environment's transition probabilities, which the agent does not know, yet the estimate needs only sampled episodes and the policy's own log-probabilities. Writing the policy down as a function $\pi_\theta(a \mid s)$ also lifts a limit of the value tables of [Section 14.3](#sec_qlearning). Acting greedily on a table needs a maximum over a finite list of actions, whereas a parameterized policy can output a torque, or a distribution over a vocabulary of tokens. The same identity, applied to the next-token distribution of a language model, trains reasoning models from a single reward given to the finished answer.

We derive the estimator from the smallest problem with a policy gradient and run it on the verifier task of [Section 14.1](#sec_mdp), where every gradient can be computed exactly, and on the lake. It is right on average, but it needs fresh episodes after every update, and a small batch leaves much noise.

<a id="policy-gradient-policy-gradient" name="policy-gradient-policy-gradient"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="policy-gradient-1" name="policy-gradient-1"></a>

```python
import gymnasium as gym
```

### Parameterizing the Policy <a id="parameterizing-the-policy" name="parameterizing-the-policy"></a>

Gradient ascent needs a policy that changes smoothly with its parameters. A deterministic policy is an argmax, which is piecewise constant: a small change of the parameters either changes nothing or switches the action. The probabilities of a stochastic policy can move by any small amount.

#### Softmax Preferences <a id="softmax-preferences" name="softmax-preferences"></a>

`Policy.tabular` from [Section 14.5](#sec_imitation) stores one parameter $\theta_{s,a}$, called a *preference*, for each state-action pair. A softmax over the actions turns the preferences at state $s$ into probabilities:

$$\pi_\theta(a \mid s) = \frac{e^{\theta_{s,a}}}{\sum_{a'} e^{\theta_{s,a'}}}.$$

<p align="right">(14.7.1)</p>

<a id="eq_softmax_policy" name="eq_softmax_policy"></a>

This is the softmax regression of [Section 3.1](08_chapter_linear-classification.md#sec_softmax) with a state index as its input, the same policy that behavior cloning fitted. The zero table gives the uniform policy. Unlike $Q(s,a)$, a preference is not an estimate of return; adding the same constant to every preference at a state leaves the policy unchanged.

#### The Score Function <a id="the-score-function" name="the-score-function"></a>

The softmax is easy to differentiate. Since $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$, the derivative with respect to the preference $\theta_{s,a'}$ of any action $a'$ at the same state is

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s),$$

<p align="right">(14.7.2)</p>

<a id="eq_softmax_score" name="eq_softmax_score"></a>

and the derivative with respect to the preferences at every other state is zero. The vector $\nabla_\theta\log\pi_\theta(a\mid s)$ is called the *score function*. In words, increasing the log-probability of $a$ means raising its own preference and lowering every preference at $s$ in proportion to its probability. Writing $e_a$ for the indicator vector of action $a$, the row of the score at $s$ is $e_a - \pi_\theta(\cdot \mid s)$. Its components sum to zero, so the score has no component along the one direction that leaves the policy unchanged, adding a constant to every preference at $s$. We check the formula against automatic differentiation of `Policy.log_prob` at a random table:

<a id="policy-gradient-the-score-function" name="policy-gradient-the-score-function"></a>

```python
rng = np.random.default_rng(0)
check = d2l.Policy.tabular(16, 4)
with torch.no_grad():   # move to a generic table, off the uniform start
    check.policy.weight.copy_(torch.as_tensor(rng.standard_normal((16, 4))))
check.log_prob(torch.tensor([6]), torch.tensor([2])).backward()
probs = np.exp(check.log_prob_np(np.repeat(6, 4), np.arange(4)))
hand = np.zeros((16, 4), dtype=np.float32)
hand[6], hand[6, 2] = -probs, 1 - probs[2]
print(bool(torch.allclose(check.policy.weight.grad, torch.as_tensor(hand),
                          atol=1e-6)))
```

The gradient of the library's `log_prob` at state 6 and action 2 matches [Eq. 14.7.2](#eq_softmax_score), and it is zero in every other row of the table.

### The Policy Gradient <a id="the-policy-gradient" name="the-policy-gradient"></a>

What is the gradient of the expected return, and can it be estimated from the agent's own episodes? The answer is cleanest with one state, and it keeps its form for trajectories.

#### The Smallest Case <a id="the-smallest-case" name="the-smallest-case"></a>

Take one state and two actions with preferences $\theta_1$ and $\theta_2$. Action 1 earns reward $1$ and action 2 earns $0$. Write $p = \pi_\theta(1)$. The expected reward is $J(\theta) = p$, and by [Eq. 14.7.2](#eq_softmax_score) its derivative with respect to $\theta_1$ is $p(1 - p)$. Suppose that we could not compute $p$ but could only try actions. The derivative can still be written as an average over the policy's own actions. Multiply and divide each term by $\pi_\theta(a)$:

$$
\begin{aligned}
\frac{\partial J}{\partial \theta_1} &= \sum_a r(a)\, \frac{\partial \pi_\theta(a)}{\partial \theta_1} = \sum_a \pi_\theta(a)\, r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \\
&= \mathbb{E}_{a \sim \pi_\theta}\Big[ r(a)\, \frac{\partial \log \pi_\theta(a)}{\partial \theta_1} \Big].
\end{aligned}
$$

So one sampled action, its reward multiplied by its score, is an estimate of the derivative. With probability $p$ the sample is action 1, whose reward is $1$ and whose score is $1 - p$; with probability $1 - p$ the reward is zero and so is the estimate. The mean is $p(1 - p)$, the derivative itself. The second moment is $p(1-p)^2$, so the standard deviation is $(1-p)\sqrt{p(1-p)}$, which is

$$\sqrt{\frac{1 - p}{p}}$$

times the mean. When the paying action is rare, the estimate is right on average and useless in almost every single draw: it is usually zero, and occasionally about $1/p$ times too large. Averaging $n$ independent draws divides the ratio by $\sqrt n$.

The lake has the same structure at the start of learning. The uniform policy reaches the goal in about $1.4\%$ of episodes ([Section 14.2](#sec_valueiter)), on calm and slippery ice alike, because a uniformly random command is a uniformly random move. An episode that misses earns nothing. At $p = 0.014$ the ratio is $8.4$, and a batch of 16 episodes contains no success at all with probability $(1 - 0.014)^{16} \approx 0.80$. Four batches in five then give an estimate of zero. The rest of this section carries out the same computation with trajectories in place of the two actions.

#### An Optimization Problem over Trajectories <a id="an-optimization-problem-over-trajectories" name="an-optimization-problem-over-trajectories"></a>

On the lake an episode is a trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ that ends at the first terminal state $s_T$, so its length $T$ is random. The agent chooses each action and the environment chooses each next state, so the probability of a trajectory is a product of the policy's factors, the transition kernel's factors, and the start distribution $\mu_0$ of [Section 14.1](#sec_mdp):

$$P(\tau; \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\ P(s_{t+1} \mid s_t, a_t).$$

<p align="right">(14.7.3)</p>

<a id="eq_traj_prob" name="eq_traj_prob"></a>

Only the policy's factors depend on $\theta$. The objective is the expected return over these trajectories, with $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$:

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \big[ R(\tau) \big] = \sum_{\tau} R(\tau)\ P(\tau; \theta).$$

<p align="right">(14.7.4)</p>

<a id="eq_pg_objective" name="eq_pg_objective"></a>

The lake has a fixed start state, so $J(\theta) = V^{\pi_\theta}(s_0)$ in the notation of [Section 14.2](#sec_valueiter). On the verifier task $\mu_0$ is the uniform distribution over the four prompts.

#### The Log-Derivative Trick <a id="the-log-derivative-trick" name="the-log-derivative-trick"></a>

The step of the smallest case applies unchanged. The return $R(\tau)$ of a fixed trajectory does not depend on $\theta$; only its probability does. Moving the gradient inside the sum and multiplying and dividing by $P(\tau;\theta)$ gives

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \sum_\tau R(\tau)\ \nabla_\theta P(\tau; \theta) = \sum_\tau P(\tau; \theta)\ R(\tau)\ \frac{\nabla_\theta P(\tau; \theta)}{P(\tau; \theta)} \\
&= \sum_\tau P(\tau; \theta)\ R(\tau)\ \nabla_\theta \log P(\tau; \theta),
\end{aligned}
$$

that is,

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ R(\tau)\ \nabla_\theta \log P(\tau; \theta) \Big].$$

<p align="right">(14.7.5)</p>

<a id="eq_pg_gradient" name="eq_pg_gradient"></a>

The identity $\nabla \log P = \nabla P / P$ is called the *log-derivative trick*. It turns the gradient back into an average over the trajectories that the current policy produces, which we can sample. The sum over trajectories is infinite, because an episode can last any number of steps. Moving the gradient inside is still allowed: under a softmax policy every state has a positive probability of reaching a terminal state within a few steps, so long episodes are exponentially rare, and each step adds a score of bounded length.

#### Cancellation of the Transition Probabilities <a id="subsec_pg-cancellation" name="subsec_pg-cancellation"></a>

The gradient still contains $\log P(\tau;\theta)$, and $P(\tau;\theta)$ contains the transition kernel, which the agent does not know. The logarithm of the product [Eq. 14.7.3](#eq_traj_prob) is a sum, and only the policy's terms survive differentiation:

$$
\begin{aligned}
\nabla_\theta \log P(\tau; \theta) &= \nabla_\theta \Big[ \log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t) \Big] \\
&= \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t).
\end{aligned}
$$

[Figure: The probability of a trajectory as a chain of factors…](#fig_rl_trajectory_chain) shows the chain of factors. The start distribution and the kernel do not depend on $\theta$, so their logarithms have zero gradient. The kernel still decides which trajectories we sample, but the estimator never evaluates it. This is what makes the method *model-free*, and it names the assumption the derivation needs: the dynamics must not depend on the policy's parameters (exercise [Parameter-dependent dynamics](#ex_policy-gradient-parameter-dependent-dynamics) drops it).

![The probability of a trajectory as a chain of factors, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Only the policy factors (blue, above the chain) depend on $\theta$. The start distribution and the transition kernel (gray, below) do not, so their logarithms have zero gradient, and the score of a trajectory is the sum of the policy's scores, which can be computed without knowing $P$.](img/mdl-rl-trajectory-chain.svg)

<a id="fig_rl_trajectory_chain" name="fig_rl_trajectory_chain"></a>

#### The REINFORCE Estimator <a id="the-reinforce-estimator" name="the-reinforce-estimator"></a>

Substituting the sum of scores into [Eq. 14.7.5](#eq_pg_gradient) and replacing the expectation by an average over $n$ trajectories $\tau_1, \ldots, \tau_n$ sampled from the current policy gives

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

<p align="right">(14.7.6)</p>

<a id="eq_reinforce" name="eq_reinforce"></a>

Each trajectory pushes up the log-probability of every action it took, by an amount proportional to its return. This is the guess of the opening, and each term has expectation $\nabla_\theta J(\theta)$, so $\hat u$ is an unbiased estimate of the gradient. REINFORCE (Williams, 1992) takes the ascent step $\theta \leftarrow \theta + \eta\, \hat u$ with a step size $\eta$, then samples a new batch from the updated policy. On the lake every return is nonnegative, so every sampled action is pushed up. Actions that were not sampled lose probability through the $-\pi_\theta(\cdot\mid s)$ part of the score, and an episode with return zero changes nothing.

[Figure: One REINFORCE step on a one-step problem](#fig_rl_score_ascent) draws one step for a one-step problem with a continuous action, which a softmax over four actions cannot show as a curve. The policy is a Gaussian $\mathcal{N}(a; \mu, 1)$, whose score with respect to the mean is $a - \mu$. An episode is a single action $a$, so its return $R(a)$ is that action's reward, and the step reads $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$: the mean moves toward the sampled actions that paid most. Twelve samples move it to $0.32$, where the exact gradient would give $0.52$.

![One REINFORCE step on a one-step problem. The policy is $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ with $\mu = 0$, and the reward is $R(a) = 0.4 + 2e^{-(a-2)^2/2}$, so the expected reward is $J = 0.92$ and the exact gradient is $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Twelve sampled actions each push up their own log-probability, weighted by their rewards; all rewards are positive, so every arrow points up. (b) The step $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ with $\eta = 1$ moves the mean from $0$ to $0.32$, toward the actions with higher reward; the exact gradient would have moved it to $0.52$.](img/mdl-rl-score-ascent.svg)

<a id="fig_rl_score_ascent" name="fig_rl_score_ascent"></a>

### REINFORCE on the Running Examples <a id="reinforce-on-the-running-examples" name="reinforce-on-the-running-examples"></a>

The verifier task has one step per episode and no transitions, so every quantity can be computed exactly. The lake has episodes of several steps and a transition kernel that the update never reads.

#### The Verifier Task <a id="the-verifier-task-2" name="the-verifier-task-2"></a>

The verifier task of [Section 14.1](#sec_mdp) has four arithmetic prompts $x$ and nine candidate responses $y$ shared by all of them. The policy is a table $\theta$ with one row of preferences per prompt, $\pi_\theta(y \mid x)$ is the softmax of row $x$, and the verifier pays $r(x, y) = 1$ for the correct answer and $0$ otherwise. A trajectory is a single response to a prompt, with probability $\mu_0(x)\,\pi_\theta(y \mid x)$ and no kernel at all. Row $x$ of $\theta$ affects only the expected score of prompt $x$, $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$, and by [Eq. 14.7.2](#eq_softmax_score) with the prompt in place of the state, its exact gradient is a sum of nine terms:

$$\nabla_{\theta_x} J_x(\theta) = \sum_{y} \pi_\theta(y \mid x)\, r(x, y)\, \big( e_y - \pi_\theta(\cdot \mid x) \big).$$

REINFORCE replaces this sum by an average over $K$ sampled responses. `verifier_step` samples $K$ responses for every prompt, turns their rewards into weights with the function `weighting`, and moves the row of $\theta$ by `lr` $= \eta$ times the weighted average of the $K$ scores. With `weighting = lambda r: r` the weights are the rewards and the step is [Eq. 14.7.6](#eq_reinforce); [Section 14.8](#sec_baselines) passes other weightings. The checker is the argument `reward`, so the same step can train against a different verifier.

<a id="policy-gradient-the-reinforce-estimator-4" name="policy-gradient-the-reinforce-estimator-4"></a>

```python
def verifier_step(task, theta, K, reward, rng, weighting, lr=2.0):  #@save
    """One REINFORCE step on a VerifierTask: K responses per prompt, each
    score e_y - pi(.|x) (eq_softmax_score) weighted by weighting(rewards of
    the prompt's K responses), averaged over the K, one ascent step."""
    pi, g = task.policy(theta), np.zeros_like(theta)
    eye = np.eye(len(task.resp))
    for x in range(len(task.prompts)):         # one group of K per prompt
        ys = rng.choice(len(task.resp), K, p=pi[x])
        w = weighting(np.array([reward(x, y) for y in ys]))
        g[x] = (eye[ys] - pi[x]).T @ w / K
    return theta + lr * g
```

The exact-match verifier pays only the correct response $y^*$, so the estimate for prompt $x$ is $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$, where $c$ counts the correct responses among the $K$. The count $c$ is binomial with success probability $p = \pi_\theta(y^* \mid x)$, so the estimate has mean $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$, the exact gradient, and relative standard deviation $\sqrt{(1-p)/(Kp)}$: the ratio of the smallest case divided by $\sqrt K$. At the reference table $p \approx 1/8$ on the two answerable prompts, so a group of $K = 16$ should be off by about $0.66$ of the gradient's length.

The next cell checks this prediction. It draws 10,000 estimates at the reference table (with `lr=1.0` the step minus $\theta$ is the estimate) and takes one step with $\eta = 2$:

<a id="policy-gradient-the-reinforce-estimator-5" name="policy-gradient-the-reinforce-estimator-5"></a>

```python
task = d2l.VerifierTask()
theta0, pi0, R = task.theta_ref, task.policy(task.theta_ref), task.R
exact = pi0 * R - pi0 * (pi0 * R).sum(axis=1, keepdims=True)  # nine terms
rng = np.random.default_rng(0)
U = np.stack([verifier_step(task, theta0, 16, task.verify, rng, lambda r: r,
                            lr=1.0) - theta0 for _ in range(10_000)])
err = lambda u: np.linalg.norm(u - exact) / np.linalg.norm(exact)
print(f'one K=16 estimate is off by '
      f'{np.sqrt(np.mean([err(u) ** 2 for u in U])):.2f} of the gradient (RMS)')
print('the mean of M of them: ' + ', '.join(
    f'M={M}: {err(U[:M].mean(axis=0)):.3f}' for M in (10, 100, 1000, 10_000)))
print(f'groups without a success, per prompt: '
      f'{np.round((U == 0).all(axis=-1).mean(axis=0), 2)}')
after = [task.success(task.policy(theta0 + 2.0 * u)) for u in U]
print(f'success {task.success(pi0):.3f}; one step with lr = 2 gives '
      f'{task.success(task.policy(theta0 + 2.0 * exact)):.3f} (exact gradient),'
      f' median {np.median(after):.3f} (sampled)')
```

One estimate is off by $0.66$ of the gradient's length, as predicted. The error of the mean of $M$ estimates keeps falling as $M$ grows, on average like $0.66/\sqrt M$, and shows no floor: the estimator is unbiased. Each estimate amounts to one binomial count per answerable prompt, so a single average can land well below that rate or up to about twice above it. On each answerable prompt about $12\%$ of the groups contain no correct response, $(7/8)^{16} \approx 0.12$, and contribute nothing. On `8*8` and `9*9`, where no candidate passes the verifier, every group is empty: no amount of sampling produces a gradient for a prompt that no response solves. One exact step with $\eta = 2$ raises the success from $0.062$ to $0.077$, and a sampled step does about as well in the median. A sampled step never lowers the success on this task, because the only weighted score is that of the correct response.

#### The Lake <a id="the-lake" name="the-lake"></a>

On the lake an episode has several steps and the kernel enters. We use the calm lake, where every command moves the agent as intended, rather than the slippery ice of the earlier sections. The reason is how much one episode says about one action. At the uniform start both maps give the same walk and the same success probability of about $1.4\%$. But on slippery ice a command moves the agent in its own direction or in either perpendicular direction with probability $1/3$ each, so the one thing it controls is that the agent does not move the opposite way. At the uniform start this makes the exact gradient on slippery ice one third as long as on calm ice, while the noise of a one-episode estimate is about the same, so a batch must be nine times larger for the same precision (exercise [The theorem in a table](#ex_policy-gradient-theorem-table) derives the factor).

As the policy improves the gap widens: successful episodes on slippery ice last tens of steps instead of six, so each success is shared among many more actions and discounted by $\gamma^{T-1}$. REINFORCE still learns on slippery ice, slowly (exercise [Softmax plateaus](#ex_policy-gradient-softmax-plateaus)).

We remove Gymnasium's default limit of 100 steps for this map. The objective [Eq. 14.7.4](#eq_pg_objective) is defined over complete episodes, and the sum of rewards of a cut episode is not its return ([Section 14.1](#sec_mdp)). A softmax policy gives every action positive probability, so on this map every episode ends with probability one, and the cap of 10,000 steps is only a safeguard far above any episode these runs produce:

<a id="policy-gradient-parameterizing-the-policy" name="policy-gradient-parameterizing-the-policy"></a>

```python
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=10_000)
```

`Batch` stores the transitions of several episodes in flat arrays, with the index one past the last step of each episode. `episode_returns` computes $R(\tau)$ for each episode, and `per_step` repeats one value per episode over that episode's steps, which turns a return into the weight of each of its actions. The container also records the next state and a flag `term` that marks *terminated*, never *truncated*: by the rule of [Section 14.1](#sec_mdp), a cut episode has not reached a terminal state. Every lake episode here terminates, so the flag matters only once episodes are cut.

<a id="policy-gradient-an-optimization-problem-over-trajectories-1" name="policy-gradient-an-optimization-problem-over-trajectories-1"></a>

```python
class Batch:  #@save
    """A flat batch of transitions, plus the episode boundaries."""
    def __init__(self, obs, act, rew, next_obs, term, ep_ends):
        self.obs, self.act, self.rew = obs, act, rew
        self.next_obs, self.term = next_obs, term
        self.ep_ends = ep_ends    # one past the last step of each episode

    def __len__(self):
        return len(self.rew)

    def episodes(self):
        """Yield one slice per episode."""
        start = 0
        for end in self.ep_ends:
            yield slice(start, end)
            start = end

    def episode_returns(self, gamma=1.0):
        """R(tau), the discounted return, one number per episode."""
        return np.array([(gamma ** np.arange(ep.stop - ep.start)
                          * self.rew[ep]).sum() for ep in self.episodes()])

    def per_step(self, values):
        """Repeat one value per episode over that episode's steps."""
        return np.repeat(values, np.diff(self.ep_ends, prepend=0))
```

`rollout` fills a batch. It plays complete episodes with any policy written as a function `policy(obs, rng) -> action`, the acting protocol of `evaluate` in [Section 14.2](#sec_valueiter), and appends each step's state, action, reward, next state and termination flag. All randomness of the agent comes from the NumPy generator `rng`, so the seed fixes every sampled episode.

<a id="policy-gradient-an-optimization-problem-over-trajectories-2" name="policy-gradient-an-optimization-problem-over-trajectories-2"></a>

```python
def rollout(env, policy, num_episodes, rng):  #@save
    """Collect complete episodes from `policy(obs, rng) -> action` as a
    Batch. `term` records `terminated`, never `truncated`: a time-limit cut
    is not a terminal state. All sampling runs through the numpy `rng`."""
    cols, ep_ends = [[] for _ in range(5)], []
    for _ in range(num_episodes):
        obs, done = env.reset()[0], False
        while not done:
            act = policy(obs, rng)
            next_obs, reward, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            for col, val in zip(cols, (obs, act, reward, next_obs,
                                       float(terminated))):
                col.append(val)
            obs = next_obs
        ep_ends.append(len(cols[0]))
    obs, act, rew, next_obs, term = (np.asarray(c) for c in cols)
    return Batch(obs, act, rew.astype(np.float32), next_obs,
                 term.astype(np.float32), np.asarray(ep_ends))
```

The training loop reuses `policy_step` from [Section 14.5](#sec_imitation), which takes one optimizer step on $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ over the $N$ steps of a batch. Behavior cloning passed $w_t = 1$; REINFORCE passes the return of the episode that contains step $t$. Internally `policy_step` minimizes the negative of this sum, a *surrogate loss*, whose value says nothing about how well the policy performs; only its gradient at the current $\theta$, the estimate, matters.

Two details differ from [Eq. 14.7.6](#eq_reinforce). First, `policy_step` divides by the number of steps $N$ rather than the number of episodes $n$, which divides the estimate by the mean episode length of the batch, a factor that varies from batch to batch. Second, the optimizer is Adam with the learning rate $0.1$ of `Policy.tabular`, not the plain step $\theta \leftarrow \theta + \eta\hat u$. Plain ascent crawls wherever an action has small probability, because by [Eq. 14.7.2](#eq_softmax_score) the gradient of its preference carries that probability as a factor, while Adam moves each coordinate by about its learning rate (exercise [Softmax plateaus](#ex_policy-gradient-softmax-plateaus) compares the two). The loop collects a fresh batch, weights each step by its episode's return, takes one step, and yields the batch's mean return and its number of steps:

<a id="policy-gradient-the-reinforce-estimator-1" name="policy-gradient-the-reinforce-estimator-1"></a>

```python
def train_reinforce_tabular(ac, env, gamma, seed, num_updates=256,  #@save
                            batch_episodes=16):
    """REINFORCE: a fresh batch from the current policy, every step of a
    trajectory weighted by that trajectory's return, one ascent step.
    Yields the batch's mean return and its number of steps."""
    rng = np.random.default_rng(seed)      # one stream for all sampling
    env.reset(seed=seed)
    for _ in range(num_updates):
        batch = rollout(env, ac.act, batch_episodes, rng)
        R = batch.episode_returns(gamma)
        d2l.policy_step(ac, batch.obs, batch.act, batch.per_step(R))
        yield float(R.mean()), len(batch)
```

We train twelve agents from the uniform policy, each with its own seed, and plot the mean return of each training batch, an estimate of $J(\theta)$, against the ceiling $\gamma^5 \approx 0.774$ of a six-step path:

<a id="policy-gradient-the-reinforce-estimator-2" name="policy-gradient-the-reinforce-estimator-2"></a>

```python
agents = [d2l.Policy.tabular(16, 4) for _ in range(12)]  # uniform policies
runs = np.array([list(train_reinforce_tabular(ac, env, gamma, seed))
                 for seed, ac in enumerate(agents)])     # (seed, update, 2)
curves, steps = runs[..., 0], runs[..., 1].astype(int)
d2l.plot_curves({'REINFORCE': curves}, xlabel='update',
                ylabel='mean return of the batch', reference=gamma ** 5)
```

The plot shows the median of the twelve runs, with a band from the slowest to the fastest. The median starts flat because, as the smallest case predicted, most early batches contain no success and give a zero estimate. Once a batch succeeds, its actions become more likely, successes become more frequent, and the mean return rises quickly. Every run approaches the dashed ceiling within a few dozen updates and stays a little below it, because the policy is still stochastic and sometimes leaves the shortest path. The next cell shows the learned policy of the first agent, with the most probable action and its probability at each cell:

<a id="policy-gradient-the-reinforce-estimator-3" name="policy-gradient-the-reinforce-estimator-3"></a>

```python
probs = agents[0].probs(16, 4)
d2l.show_grid(env.unwrapped.desc, probs.max(axis=1), probs.argmax(axis=1))
```

The policy concentrates on one of the three shortest paths to the goal, chosen by the episodes that happened to succeed first. The holes and the goal stay uniform, because no action is ever taken there. Cells off the chosen path keep most of the preferences they picked up from early successful episodes that passed through them. They change only when an episode strays through them, which becomes rare as the path firms up; between visits Adam's momentum carries the last change on for a few dozen updates, then they stay put. Nothing in this loop evaluated the transition kernel: `rollout` recorded the next states that the simulator sampled, and the update read only states, actions and returns. This is the cancellation of [Cancellation of the Transition Probabilities](#subsec_pg-cancellation) at work, which the verifier task, having no kernel, could not show.

### The Policy Gradient Theorem <a id="the-policy-gradient-theorem" name="the-policy-gradient-theorem"></a>

REINFORCE weights the score of every action by the return of the whole trajectory, including rewards that arrived before the action was taken. An action cannot affect rewards that are already collected, so those rewards should contribute nothing on average. The policy gradient theorem (Sutton et al., 2000) makes this precise, and it rewrites the gradient as an average over the states the policy visits rather than over whole trajectories. To state it, let the chain stay in its terminal state after the episode ends, with zero reward, so that $s_t$ is defined for every $t$. Write $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ for the distribution of $s_t$ under $\pi_\theta$, and

$$d^{\pi_\theta}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t\, d^{\pi_\theta}_t(s)$$

for its discounted average over time, the *discounted state-occupancy distribution*. The factor $1-\gamma$ makes the weights $\gamma^t$ sum to one, so $d^{\pi_\theta}_\gamma$ is a probability distribution over states.

#### Statement and Proof <a id="statement-and-proof" name="statement-and-proof"></a>

**Proposition (policy gradient theorem).** *For the objective $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$,*

$$
\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \gamma^t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big] \\
&= \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\pi_\theta}_\gamma,\ a \sim \pi_\theta(\cdot \mid s)} \Big[ \nabla_\theta \log \pi_\theta(a \mid s)\ Q^{\pi_\theta}(s, a) \Big]
\end{aligned}
$$

<p align="right">(14.7.7)</p>

<a id="eq_pg_theorem" name="eq_pg_theorem"></a>

**Proof.** By [Eq. 14.7.5](#eq_pg_gradient) and the cancellation, $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$. At each $t$, split the return into the rewards before $t$ and those from $t$ on. The rewards before $t$ are fixed once the agent stands at $s_t$, while $a_t$ is still to be drawn, and the score of $a_t$ has mean zero given $s_t$: $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. So the earlier rewards contribute zero. For the rewards from $t$ on, condition on $(s_t, a_t)$: by the Markov property their expected discounted sum is $\gamma^t Q^{\pi_\theta}(s_t, a_t)$. This gives the first form. For the second, group the sum over $t$ by the state visited: for any function $f$, $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$, and substitute the definition of $d^{\pi_\theta}_\gamma$. At terminal states $Q^{\pi_\theta} = 0$, so the steps after the end of an episode contribute nothing. $\blacksquare$

#### Consequences <a id="consequences" name="consequences"></a>

The theorem has three consequences. First, the score at time $t$ needs only the rewards from $t$ on, because the proof removed the earlier ones as zero-mean noise, so an estimator that drops them has the same mean and usually less noise. Second, the gradient is an average over the states the policy visits, weighted by how often and how early it visits them, so a state the policy rarely reaches receives little gradient, and a batch that never visits it gives its row an estimate of exactly zero; this is why the cells off the learned path above barely change. Third, many implementations drop the factor $\gamma^t$ from the first form. This replaces $d^{\pi_\theta}_\gamma$ by the undiscounted visitation of states, changes the relative weight of states visited late, and in general yields an update that is not the gradient of any objective (Nota & Thomas, 2020). Exercise [The dropped discount](#ex_policy-gradient-discount-that-implementations-drop) examines the difference.

### Costs and Limitations <a id="costs-and-limitations" name="costs-and-limitations"></a>

#### The On-Policy Data Requirement <a id="the-on-policy-data-requirement" name="the-on-policy-data-requirement"></a>

The estimator [Eq. 14.7.6](#eq_reinforce) averages trajectories drawn from the *current* policy. After one update the parameters have changed, and the trajectories already collected no longer follow $P(\tau;\theta)$. Methods with this requirement are called *on-policy*, and they collect a new batch for every update. Q-learning is *off-policy*: its update learns about the greedy policy from transitions that any behavior policy generated ([Section 14.3](#sec_qlearning)). We count the data that REINFORCE uses in environment steps:

<a id="policy-gradient-on-policy-fresh-data-after-every-update" name="policy-gradient-on-policy-fresh-data-after-every-update"></a>

```python
hit = (curves >= 0.7).argmax(axis=1) + 1   # batches until the mean is 0.7
to_hit = np.array([s[:k].sum() for s, k in zip(steps, hit)])
for name, x in [('batches until a batch mean reaches 0.7', hit),
                ('environment steps until then', to_hit),
                ('environment steps of the full run', steps.sum(axis=1))]:
    print(f'{name:>38}: median {np.median(x):>6,.0f}, '
          f'range {x.min():,} to {x.max():,}')
```

A batch mean first reaches $0.7$, about $90\%$ of the ceiling, after 25 to 50 updates, which is 3,000 to 7,000 environment steps. The full run of 256 updates uses about 27,000 steps, because each update keeps collecting a new batch long after the policy has stopped improving. On the same map, tabular Q-learning with $\alpha = 0.9$ found, in almost every run, a greedy table that reaches the goal, and the whole run took about 3,500 steps ([Section 14.3](#sec_qlearning)). Reusing a batch for several updates is the obvious remedy, and it is unsound without a correction (exercise [Reusing a batch](#ex_policy-gradient-breaking-policy-rule-purpose)).

#### Unbiasedness and Variance <a id="unbiasedness-and-variance" name="unbiasedness-and-variance"></a>

The lake, like the verifier task, permits a check against the exact gradient, because its model is known. In [Section 14.2](#sec_valueiter) the value of a policy solved the linear system $V^\pi = r_\pi + \gamma P_\pi V^\pi$, where $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ and $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$. The objective is therefore

$$J(\theta) = V^{\pi_\theta}(s_0) = \Big[ \big(I - \gamma P_{\pi_\theta}\big)^{-1} r_{\pi_\theta} \Big]_{s_0}.$$

<p align="right">(14.7.8)</p>

<a id="eq_pg_exact_objective" name="eq_pg_exact_objective"></a>

Every entry of $P_{\pi_\theta}$ and $r_{\pi_\theta}$ is a smooth function of $\theta$, so automatic differentiation through the linear solve gives the exact $\nabla_\theta J$. Holes and the goal are absorbing states with zero reward in `TabularMDP.from_gym`, so the solve accounts for termination. We freeze a policy `probe` after 16 updates of the run with seed 3, which has started to climb by then:

<a id="policy-gradient-unbiasedness-and-variance-1" name="policy-gradient-unbiasedness-and-variance-1"></a>

```python
probe = d2l.Policy.tabular(16, 4)
list(train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))  # train
mdp = d2l.TabularMDP.from_gym(env, gamma)
```

`policy_objective` computes $J(\theta)$ by [Eq. 14.7.8](#eq_pg_exact_objective) from a preference table, a kernel `P[s, a, s']` and rewards `r[s, a]`, and the framework's `grad` differentiates it through the solve. We compute $J$ and its exact gradient at the probe:

<a id="policy-gradient-unbiased-and-how-noisy-1" name="policy-gradient-unbiased-and-how-noisy-1"></a>

```python
def policy_objective(theta, P, r, gamma):  #@save
    """J(theta) = V(s0) of the softmax policy, a differentiable linear solve."""
    pi = torch.softmax(theta, -1)
    P_pi = torch.einsum('sa,sat->st', pi, P)
    return torch.linalg.solve(torch.eye(len(P)) - gamma * P_pi,
                              (pi * r).sum(-1))[0]

P, r = torch.as_tensor(mdp.P).float(), torch.as_tensor(mdp.r).float()
theta = probe.policy.weight.detach()
g_exact = torch.func.grad(policy_objective)(theta, P, r, gamma).numpy()
print(f'J(theta) after 16 updates = '
      f'{float(policy_objective(theta, P, r, gamma)):.3f}, '
      f'against the ceiling gamma^5 = {gamma ** 5:.3f}')
```

The probe lies partway between the uniform policy and the ceiling. Now hold $\theta$ fixed and draw the estimator many times. `tabular_score` sums the weighted scores $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ of a batch, each into the row of its state, by [Eq. 14.7.2](#eq_softmax_score). `reinforce_estimate` computes one draw of [Eq. 14.7.6](#eq_reinforce) with it, as `verifier_step` does: each step is weighted by its episode's return, and the sum is divided by $n$. For each batch size $n$ we draw fifty estimates and print three numbers relative to $\|\nabla_\theta J\|$: the root-mean-square error of one draw, the error of the mean of the fifty, and the error that an unbiased estimator would leave in that mean, the first number divided by $\sqrt{50}$:

<a id="policy-gradient-unbiased-and-how-noisy-2" name="policy-gradient-unbiased-and-how-noisy-2"></a>

```python
def tabular_score(obs, act, w, pi):  #@save
    """sum_t w_t (e_{a_t} - pi(.|s_t)), each term added into row s_t: the
    weighted softmax score (eq_softmax_score) of a batch, the shape of pi."""
    u = np.zeros(pi.shape)
    np.add.at(u, obs, w[:, None] * (np.eye(pi.shape[1])[act] - pi[obs]))
    return u

def reinforce_estimate(env, probe, gamma, n, rng):
    """One draw of eq_reinforce at the frozen tabular policy `probe`: each
    step adds its trajectory's return times its score to row s; the sum is
    divided by n."""
    pi = probe.probs(env.observation_space.n, env.action_space.n)
    batch = rollout(env, probe.act, n, rng)
    w = batch.per_step(batch.episode_returns(gamma))
    return tabular_score(batch.obs, batch.act, w, pi).ravel() / n

rng, g = np.random.default_rng(4), g_exact.ravel()
for n in [4, 16, 64]:
    U = np.stack([reinforce_estimate(env, probe, gamma, n, rng)
                  for _ in range(50)])
    zero = int((U == 0).all(axis=1).sum())
    one = np.sqrt(((U - g) ** 2).sum(axis=1).mean()) / np.linalg.norm(g)
    mean = np.linalg.norm(U.mean(axis=0) - g) / np.linalg.norm(g)
    print(f'n={n:>2}: {zero:>2}/50 zero; one draw off by {one:.2f}, the mean '
          f'of 50 by {mean:.2f} (if unbiased: {one / np.sqrt(50):.2f})')
```

At $n = 4$ a single draw is off by more than three times the length of the gradient it estimates, and some draws can be zero because no episode in the batch reached the goal. The error halves each time $n$ quadruples, the $1/\sqrt n$ law of the smallest case. At every $n$ the mean of fifty draws is off by about as much as an unbiased estimator would be, so the test finds no bias; exercise [Testing unbiasedness](#ex_policy-gradient-testing-unbiasedness) pushes it to many more draws, where a small bias would show.

#### Plateaus and Convergence <a id="subsec_pg-nonconcavity" name="subsec_pg-nonconcavity"></a>

The objective is not concave in $\theta$. Already in the smallest case $J = p$ is a logistic function of $\theta_1 - \theta_2$, flat on both sides. Gradient ascent on a nonconcave function can in general stop at a poor stationary point. For the tabular softmax policy it cannot: there is no suboptimal stationary point, and exact gradient ascent with a small enough step converges to an optimal policy when the start distribution gives every state positive probability (Agarwal et al., 2021; Mei et al., 2020). Convergence can still be slow. Where the better action at a state has small probability, the gradient of its preference carries that probability as a factor, so ascent creeps across a plateau, and there are MDPs in which exact softmax ascent needs a number of steps exponential in the number of states (Li et al., 2021).

Sampled updates with a fixed step size add a second risk. A few lucky batches can make the policy at some state nearly deterministic on a worse action, after which the gradient that would undo the choice is tiny, and the run stays committed for a long time (Mei et al., 2021). On the calm lake all twelve runs ended within a few hundredths of the ceiling; on slippery ice the same recipe settles at different levels from seed to seed, some well below the optimum, and exercise [Softmax plateaus](#ex_policy-gradient-softmax-plateaus) finds out why.

We can now improve a policy from its own episodes and their rewards alone, without a model, an expert, or a table of values, and on the verifier task the same update already has the shape of post-training a language model: a response is a trajectory, and its reward arrives at the end. The estimate is right on average, but at the probe policy, with four episodes per batch, a single draw is off by more than three times the gradient's length, and every failed episode contributes nothing. [Section 14.8](#sec_baselines) asks how much of that noise can be removed without moving the mean.

### Summary <a id="summary-7" name="summary-7"></a>

Policy gradient methods improve a parameterized policy $\pi_\theta$ directly by gradient ascent on its expected return $J(\theta)$. The log-derivative trick writes $\nabla_\theta J$ as an average over the policy's own trajectories of the return times the trajectory's score, and the transition kernel drops out of the score, so the gradient can be estimated from sampled episodes without a model. REINFORCE weights the score of every action by the return of its episode, which is behavior cloning's update with returns in place of unit weights. On the verifier task and the calm lake the estimate matches the exact gradient on average, but on the lake a small batch is off by several times the gradient's length, and the error shrinks only as $1/\sqrt n$. The policy gradient theorem shows that rewards collected before an action contribute only noise; every update needs a fresh batch from the current policy.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_policy-gradient-parameter-dependent-dynamics" name="ex_policy-gradient-parameter-dependent-dynamics"></a>**Parameter-dependent dynamics.** The derivation of
   [Cancellation of the Transition Probabilities](#subsec_pg-cancellation) assumes that the transition
   probabilities do not depend on $\theta$. A recommender violates this
   assumption when users who see an item more often click it less.
    1. Suppose the dynamics are $P_\theta(s_{t+1} \mid s_t, a_t)$. Repeat
       the derivation of $\nabla_\theta \log P(\tau; \theta)$ and state the
       term that no longer vanishes. What would the agent need to know to
       compute it?
    1. In a one-step model, the recommender shows item 1 with probability
       $\pi_\theta(1) = \sigma(\theta)$ and item 0 otherwise, where $\sigma$
       is the logistic function. A shown item 1 is clicked with probability
       $1 - \sigma(\theta)$, item 0 is never clicked, and a click earns
       reward $1$. Compute $J(\theta)$ and $\mathrm{d}J/\mathrm{d}\theta$.
       Compare the derivative with the expectation of the REINFORCE estimate
       [Eq. 14.7.6](#eq_reinforce), which drops that term. Where does plain
       gradient ascent converge with each of the two?
1. <a id="ex_policy-gradient-sparse-rewards" name="ex_policy-gradient-sparse-rewards"></a>[code] **Sparse rewards.** The smallest case of the text has one state,
   two actions, reward $1$ for action 1 and $0$ for action 2, and
   $p = \pi_\theta(1)$; a single-sample estimate has standard deviation
   $\sqrt{(1-p)/p}$ times its mean. On the lake the analogous quantity is the
   probability $p_0 \approx 0.014$ that an episode of the uniform policy
   reaches the goal, which [The Optimal Policy on Slippery Ice](#subsec_vi_slippery_ice) computes by
   policy evaluation at $\gamma = 1$.
    1. A batch with no success gives the estimate zero, and `policy_step`
       then leaves the zero table unchanged, so the policy stays uniform
       until the first success. What distribution does the number of
       updates up to and including the first nonzero estimate follow, and
       what is its mean for batches of 16 episodes? Record that number for
       each of the twelve training runs and compare it with the prediction
       and with the flat start of the training curve.
    1. Show that the mean of $n$ independent single-sample estimates has
       standard deviation $\sqrt{(1-p)/(np)}$ times its mean. How many
       episodes per batch would make the standard deviation equal to the
       mean at $p = p_0$? How does the answer change as training raises the
       success probability?
1. <a id="ex_policy-gradient-theorem-table" name="ex_policy-gradient-theorem-table"></a>[code] **The theorem in a table.** ● For the tabular softmax policy,
   write $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$
   for the discounted number of visits to $s$, so that
   $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ in [Eq. 14.7.7](#eq_pg_theorem).
    1. Combine the occupancy form of [Eq. 14.7.7](#eq_pg_theorem) with
       [Eq. 14.7.2](#eq_softmax_score) to show that
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. By problem [Policy evaluation as a linear system](#ex_value-iter-linear-system)b of
       [Section 14.2](#sec_valueiter), $\rho_\gamma^\top$ is the row of
       $(I - \gamma P_{\pi_\theta})^{-1}$ that belongs to $s_0$. Compute
       $\rho_\gamma$, $V^{\pi_\theta}$ and $Q^{\pi_\theta}$ at the parameters
       of `probe` by linear solves with `mdp.P` and `mdp.r`, assemble the
       formula, and compare the result with `g_exact`.
    1. On slippery ice a command $a$ moves the agent in direction $a$ or in
       either perpendicular direction with probability $1/3$ each. Show
       that at the uniform policy both maps induce the same chain, hence
       the same $\rho_\gamma$ and $V$, and that the slippery $Q(s, a)$
       satisfies $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$, where
       $\bar a$ is the command opposite to $a$. Conclude that the exact
       gradient at $\theta = 0$ is one third as long on slippery ice, and
       check it with `policy_objective` on both transition tables.
1. <a id="ex_policy-gradient-breaking-policy-rule-purpose" name="ex_policy-gradient-breaking-policy-rule-purpose"></a>[code] **Reusing a batch.** ● Modify `train_reinforce_tabular` to call
   `policy_step` $k$ times on each batch without any correction, for
   $k \in \{1, 2, 5, 20\}$. Write $\theta_\textrm{old}$ for the parameters
   that collected the batch.
    1. On the calm lake, log the batch mean return and, after the
       $k$-th step, the mean and the maximum over the batch of the ratio
       $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$;
       `log_prob_np` evaluates both policies. How many environment steps
       does each $k$ need before the batch mean return reaches $0.7$, and
       how large does the ratio grow?
    1. As $k$ grows, the steps approach a maximizer of the surrogate
       $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ on the fixed batch, where
       $w_t$ is the return of the episode that contains step $t$. Find the
       maximizing tabular policy in closed form, and use it to explain the
       result of part a.
    1. Compare $k = 1$ with $k = 20$ on the slippery map
       (`is_slippery=True`) by the final $J(\theta)$, computed with
       [Eq. 14.7.8](#eq_pg_exact_objective) from the slippery transition table.
       Each run takes seconds. Explain the difference from the
       calm lake with the closed form of part b.
1. <a id="ex_policy-gradient-testing-unbiasedness" name="ex_policy-gradient-testing-unbiasedness"></a>[code] **Testing unbiasedness.** ● The fifty-draw test of the text
   cannot reveal a bias smaller than the noise of fifty draws. A sharper
   test averages $M$ estimates: for an unbiased estimator, the error of the
   average keeps shrinking as $M$ grows, whereas for a biased one it levels
   off at the bias.
    1. At the parameters of `probe`, draw $M = 25{,}600$ estimates with
       `reinforce_estimate` at $n = 1$. Plot the error of the running
       average relative to $\|$`g_exact`$\|$ against $M$ on logarithmic
       axes. Explain the slope of the curve.
    1. Repeat the measurement with an environment rebuilt with
       `max_episode_steps` lowered to $20$ and to $10$, passed to
       `reinforce_estimate`, so that `rollout` ends some episodes by
       truncation. At what level does each curve settle? Of which objective
       are the truncated estimates unbiased estimates of the gradient?
1. <a id="ex_policy-gradient-softmax-plateaus" name="ex_policy-gradient-softmax-plateaus"></a>**Softmax plateaus.** ● Consider a single state with two actions,
   rewards $1$ and $0$, and initial preferences $\theta = (0, L)$ with
   $L > 0$, so that the better action starts with probability
   $1/(1 + e^L)$. This is the plateau of [Plateaus and Convergence](#subsec_pg-nonconcavity)
   in its smallest form.
    1. Show that $J$ depends on $\theta$ only through
       $x = \theta_1 - \theta_2$, as $J = \sigma(x)$ with the logistic
       function $\sigma$. Conclude that $J$ is not concave.
    1. Show that one step of plain gradient ascent with step size $\eta$
       increases $x$ by $2\eta\, \sigma(x)(1 - \sigma(x))$. Treat this as
       a differential equation, and show that reaching
       $\pi_\theta(1) = 1/2$ from $x = -L$ takes about $e^L / (2\eta)$
       steps when $L$ is large.
    1. Adam, fed the same exact gradients, moves each coordinate by about
       its learning rate $\eta$ per step while the sign of the gradient
       stays fixed. Estimate the number of steps it needs, and compare it
       with the answer of part b at $L = 10$ and $\eta = 0.1$. What does
       the comparison suggest about the use of Adam in `Policy.tabular`?
    1. [code] Run `train_reinforce_tabular` for 1,024 updates on the
       slippery map with several seeds and compute the final $J(\theta)$
       with [Eq. 14.7.8](#eq_pg_exact_objective). At which states is the final
       policy of a run that ends well below $V^*(s_0)$ nearly
       deterministic, and on which actions? Compute $\|\nabla_\theta J\|$
       there and at the uniform start. Is the final $\theta$ a stationary
       point? Run exact gradient ascent from it and from $\theta = 0$, and
       relate what you see to parts b and c.
1. <a id="ex_policy-gradient-discount-that-implementations-drop" name="ex_policy-gradient-discount-that-implementations-drop"></a>[code] **The dropped discount.** ●● Many implementations omit the
   factor $\gamma^t$ from the trajectory form of [Eq. 14.7.7](#eq_pg_theorem),
   which gives the update field

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   Nota & Thomas (2020) prove that $F$ need not be the gradient of any
   function, and they construct an MDP in which exact updates along $F$
   drive the policy toward the worst possible policy. The parts below check
   the first finding on FrozenLake and then construct a small MDP in which
   a step along $F$ lowers $J$, the starting point of the second.
    1. Following problem [The theorem in a table](#ex_policy-gradient-theorem-table)a, show
       that

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       where $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ is the
       expected number of visits to $s$ before the episode ends. Compute
       $\rho_1$ by a linear solve in which the rows of the policy's
       transition matrix that belong to terminal states are set to zero.
    1. The Jacobian of a continuously differentiable gradient field is a
       Hessian and therefore symmetric. Compute the Jacobian $DF$ at the
       zero table and at the parameters of `probe` by automatic
       differentiation, and report $\|DF - DF^\top\| / \|DF\|$ in the
       Frobenius norm. Run the same check on $\nabla_\theta J$ as a control.
    1. Measure the cosine between $F$ and $\nabla_\theta J$ at the same two
       points. Give a practical reason why implementations accept $F$
       anyway.
    1. Show that $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ for the
       tabular softmax policy at every $\theta$, so that a small step along
       $F$ never lowers $J$ on FrozenLake. Then construct a small episodic
       MDP in which a single parameter controls the policy at two states
       visited in sequence, together with a $\theta$ at which
       $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$.

[Discussions](https://d2l.discourse.group/t/36798)

## Baselines and Variance Reduction <a id="sec_baselines" name="sec_baselines"></a>

In the previous section we trained a policy by raising the log-probability of every sampled action in proportion to the return of its trajectory,

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n R(\tau_i) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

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

We keep the calm lake, $\gamma = 0.95$ and the softmax table of [Section 14.7](#sec_policygradient). On the calm lake every action visibly affects the return; on slippery ice success is mostly luck, the return says little about any one action (at the uniform start, [Section 14.7](#sec_policygradient) found, a batch must be about nine times larger there for the same precision). Each update uses four episodes, few enough for differences in variance to show, and each training comparison runs twenty seeds, a hundred at the largest step size. Episodes are cut after 200 steps. Only a policy stuck in a loop walks that long, and its value is near zero, so the cut changes no weight measurably; without it, the large step sizes used below produce episodes thousands of steps long.

<a id="baselines-baselines-advantages-and-variance-reduction-2" name="baselines-baselines-advantages-and-variance-reduction-2"></a>

```python
gamma, eta_v = 0.95, 0.1               # discount; value-table step size
num_updates, batch_episodes = 150, 4   # small batches, to expose variance
num_seeds = 20                         # twenty seeds per arm
num_seeds_large = 100                  # at the large step size, eta = 16
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=200)
```

### The Zero-Mean Identity <a id="the-zero-mean-identity" name="the-zero-mean-identity"></a>

Every method in this section changes the weight of a score and must leave the mean in place. One identity, already used in the proof of the policy gradient theorem ([Section 14.7](#sec_policygradient)), guarantees this; we state it here for every differentiable policy.

#### The Zero-Mean Lemma <a id="the-zero-mean-lemma" name="the-zero-mean-lemma"></a>

For the softmax table, the score of action $a$ at state $s$ has one nonzero block, at the preferences of state $s$:

$$\frac{\partial \log \pi_\theta(a \mid s)}{\partial \theta_{s,a'}} = \mathbf{1}(a' = a) - \pi_\theta(a' \mid s).$$

Averaged over the policy's own action at $s$, the indicator averages to $\pi_\theta(a' \mid s)$ and cancels the second term. The cancellation holds for every differentiable policy.

**Lemma.** For every state $s$, $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

**Proof.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

In words: at any state, the score of the sampled action has mean zero. Probability mass that one action gains, the others lose.

#### The Conditional Identity <a id="the-conditional-identity" name="the-conditional-identity"></a>

The useful consequence is slightly stronger. Suppose $c$ is any quantity that is already determined by the time the agent stands at state $s_t$: a reward collected earlier in the trajectory, a constant, or a function of $s_t$ itself. Conditioned on the trajectory prefix $(s_0, a_0, r_0, \ldots, s_t)$, the value $c$ is fixed while the action $a_t$ is still random, and since the policy consults only $s_t$, the inner expectation is the one the lemma covers:

$$
\begin{aligned}
\mathbb{E}\big[ c\ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \big] &= \mathbb{E}\Big[ c\ \underbrace{\mathbb{E}\big[ \nabla_\theta \log \pi_\theta(a_t \mid s_t) \mid s_0, a_0, \ldots, s_t \big]}_{=\,0 \textrm{ by the lemma}} \Big] \\
&= 0.
\end{aligned}
$$

We can therefore multiply any score in the REINFORCE estimator by such a quantity, or subtract such a quantity from its weight, without moving the average. The condition is about the prefix: a quantity that depends on $a_t$ or on anything that happens after it is not covered.

### Reward-to-Go, Baselines, and Control Variates <a id="reward-to-go-baselines-and-control-variates" name="reward-to-go-baselines-and-control-variates"></a>

The identity licenses two operations on the weight at step $t$: dropping terms fixed before $a_t$, and subtracting a quantity fixed before $a_t$. Neither moves the mean. Whether either reduces the variance is a separate question.

#### Reward-to-Go and Causality <a id="reward-to-go-and-causality" name="reward-to-go-and-causality"></a>

In the REINFORCE estimator, the score at step $t$ is multiplied by the return $R(\tau_i)$ of the whole trajectory, including rewards collected before action $a_t^i$ was drawn. Those rewards are fixed by the prefix, so by the conditional identity their product with the score at step $t$ has mean zero. Removing them leaves

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ \sum_{t'=t}^{T-1} \gamma^{t'} r_{t'} \Big].$$

This is *causality*: an action can affect the future, not the past. The inner sum equals $\gamma^t \hat{G}_t$, where

$$\hat{G}_t = \sum_{t'=t}^{T-1} \gamma^{t'-t}\, r_{t'}$$

is the *reward-to-go* from step $t$, the discounted return of the rest of the episode. The plain estimator multiplies a sum of $T$ scores by a return that is itself a sum over $T$ steps, so its variance grows quickly with the length of the episode when rewards arrive at every step; removing the earlier rewards shortens the sum that multiplies each score. Removing a term of mean zero does not by itself lower the variance, though, because the removed term may be correlated with what remains; the measurements below show both outcomes.

Implementations, ours included, also drop the factor $\gamma^t$ and weight the score at step $t$ by $\hat{G}_t$ alone:

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \hat{G}_t^i\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

<p align="right">(14.8.1)</p>

<a id="eq_rtg" name="eq_rtg"></a>

Dropping $\gamma^t$ is not licensed by the identity. It counts a late visit to a state as heavily as an early one, so for $\gamma < 1$ the mean of [Eq. 14.8.1](#eq_rtg) tilts away from $\nabla_\theta J$. Thomas (2014) identified this bias in actor-critic algorithms, and Nota & Thomas (2020) showed that the update is the gradient of no objective at all. At the policy studied below the tilt is about eight degrees (a cosine of $0.991$) and the mean is about $1.4$ times longer (exercise [Reward-to-go, taken apart](#ex_baselines-reward-to-go-taken-apart)). We keep the convention, which the methods built on this estimator share, and measure both versions.

The reward-to-go of every step follows from one backward pass per episode, $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, starting from zero after the last step. `backward_scan` runs this recursion for any vector and factor (later sections scan other quantities with other factors) over each episode that `Batch.episodes` of [Section 14.7](#sec_policygradient) reports, and `reward_to_go` applies it to the rewards with factor $\gamma$:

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

The second operation is subtraction. Any quantity $b$ that is determined by the trajectory prefix up to $s_t$, whether a constant or a function $b(s_t)$ of the current state, can be subtracted from the reward-to-go:

$$\hat{u} = \frac{1}{n} \sum_{i=1}^n \sum_{t=0}^{T-1} \big( \hat{G}_t^i - b(s_t^i) \big)\ \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i).$$

<p align="right">(14.8.2)</p>

<a id="eq_pg_baseline" name="eq_pg_baseline"></a>

Such a $b$ is called a *baseline*. The extra term is $b(s_t)$ times the score, which has mean zero by the conditional identity, so [Eq. 14.8.2](#eq_pg_baseline) and [Eq. 14.8.1](#eq_rtg) have the same mean.

On the lake no reward-to-go is negative, so without a baseline no sampled action is ever pushed down. Subtracting a value near the typical reward-to-go gives positive weights to continuations that did better than typical and negative weights to those that did worse. If the mean is unchanged, how can learning change? Through the variance, which the next subsection computes. And why not subtract an estimate of $Q(s_t, a_t)$, the best predictor of the weight? It depends on $a_t$, so the identity no longer applies and the mean moves (exercise [Admissible baselines](#ex_baselines-admissible)).

#### Control Variates <a id="control-variates" name="control-variates"></a>

Baseline subtraction is an instance of a general method for Monte Carlo estimation. Suppose we want $\mathbb{E}[X]$, and each sample also contains a correlated quantity $Y$ whose expectation is known. For any scalar $c$, define

$$X_c = X - c\, \big( Y - \mathbb{E}[Y] \big).$$

<p align="right">(14.8.3)</p>

<a id="eq_control_variate" name="eq_control_variate"></a>

Since $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, the estimator $X_c$ has the same expectation as $X$ for every $c$. Its variance is

$$\textrm{Var}(X_c) = \textrm{Var}(X) - 2c\, \textrm{Cov}(X, Y) + c^2\, \textrm{Var}(Y),$$

a quadratic in $c$, minimized at

$$c^* = \frac{\textrm{Cov}(X, Y)}{\textrm{Var}(Y)}.$$

Substituting $c^*$ back in leaves the variance at $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$, where $\mathrm{corr}$ is the correlation between $X$ and $Y$. Strong correlation permits a large reduction: at $\mathrm{corr}=0.9$ the variance falls by a factor of about five, whereas at $\mathrm{corr}=0$ it is unchanged. The quantity $Y$ is called a *control variate* for $X$.

For a policy gradient, take $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ and $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. By the lemma $\mathbb{E}[Y\mid s_t]=0$, and $c=b(s_t)$ recovers [Eq. 14.8.2](#eq_pg_baseline): a baseline is a control variate built from the score. The best coefficient is $c^*$, computed separately for each state; for a vector-valued score, inner products replace the products and give the optimal baseline $b^*$ of exercise [Optimal constant baseline](#ex_baselines-optimal-constant-baseline). Greensmith et al. (2004) develop this analysis for policy gradients.

The smallest case shows the size of the effect. Take the one-step problem of [Figure: One REINFORCE step on a one-step problem](#fig_rl_score_ascent): one action $a$ drawn from the normal distribution $\mathcal{N}(a; \mu, 1)$ at $\mu = 0$, and the reward $R(a)=0.4+2e^{-(a-2)^2/2}$. The expected reward is $J = \mathbb{E}[R] = 0.92$, the score with respect to $\mu$ is $a - \mu = a$, and the exact gradient is $\mathrm{d}J/\mathrm{d}\mu = 0.52$. A single-sample estimate $R(a)\,a$ has this mean and a standard deviation of $1.34$, more than two and a half times the quantity it estimates. Subtracting the mean reward, $(R(a) - 0.92)\,a$, cuts the standard deviation to $0.69$. The best constant is $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$, above the mean reward because actions far from zero have large scores and, here, large rewards; it leaves $1-\mathrm{corr}^2 = 0.23$ of the variance without a baseline ([Figure: Two ways to quiet the score-function estimator](#fig_rl_variance_reduction)).

![Two ways to quiet the score-function estimator. (a) In a multi-step episode, rewards collected before an action have zero expected product with its score, so only the reward-to-go $\hat G_3$ remains. (b) On the one-step problem of Figure: One REINFORCE step on a one-step problem, subtracting the mean reward cuts the standard deviation of a single-sample estimate from $1.34$ to $0.69$; both histograms are clipped at their 1st and 95th percentiles. (c) The variance as a function of a constant baseline $b$ is a parabola, smallest at $b^* = 1.18$, where $0.23$ of the variance at $b = 0$ remains.](img/mdl-rl-variance-reduction.svg)

<a id="fig_rl_variance_reduction" name="fig_rl_variance_reduction"></a>

#### The Advantage and the Learned Baseline <a id="the-advantage-and-the-learned-baseline" name="the-advantage-and-the-learned-baseline"></a>

On the lake one constant cannot fit every state: a cell next to the goal has a much higher expected reward-to-go than the start. The natural state-dependent baseline is the value of the state. By [Section 14.2](#sec_valueiter), $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$, the policy's average over the values of its actions. The *advantage* of an action measures how much better it is than that average,

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s), \qquad \mathbb{E}_{a \sim \pi(\cdot \mid s)} \big[ A^\pi(s, a) \big] = 0.
$$

<p align="right">(14.8.4)</p>

<a id="eq_advantage" name="eq_advantage"></a>

The mean is zero by the relation just stated. A positive advantage marks an action that beats the policy's average at $s$. Since $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, the weight $\hat G_t - V^{\pi_\theta}(s_t)$ is a sample of the advantage of the action taken, so the update raises the actions that beat the state's average and lowers the rest.

We do not know $V^{\pi_\theta}$, but we can estimate it from the same batches. Keep a table $\hat{V}(s)$, and after each batch move the entry of every visited state toward the reward-to-go observed there,

$$\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V \big( \hat{G}_t - \hat{V}(s_t) \big),$$

<p align="right">(14.8.5)</p>

<a id="eq_value_baseline" name="eq_value_baseline"></a>

with a step size $\eta_V$. This is REINFORCE with a baseline (Williams, 1992). The table is fitted by regression on Monte Carlo returns, the reward-to-go values of complete episodes. Targets built from $\hat{V}$'s own predictions one step later give the actor-critic methods of [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl), whose advantage estimate reduces to $\hat{G}_t - \hat{V}(s_t)$ when it does not bootstrap at all.

### Centering, Scaling, and Normalization <a id="centering-scaling-and-normalization" name="centering-scaling-and-normalization"></a>

Practitioners often standardize the weights of each batch or compare the samples of a group with one another, and every implementation must decide what to divide a summed loss by. Each choice changes either the estimator or only its scale, and the two are easy to confuse. Telling them apart needs a fixed policy whose exact gradient we know.

We rebuild `probe` exactly as in [Section 14.7](#sec_policygradient), with `d2l.train_reinforce_tabular` and the same sixteen updates of sixteen episodes. Its value $J(\theta)=V^{\pi_\theta}(s_0)$ is the first entry of the solution of the linear system $V = r_\pi + \gamma P_\pi V$ of [Section 14.2](#sec_valueiter), with $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ and $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$. `probe.probs` reads $\pi_\theta$ off the probe, and `mdp.policy_value(pi_np)` solves this system in NumPy and returns $V^{\pi_\theta}$ at every state, the exact state baseline:

<a id="baselines-centering-scaling-and-normalization-1" name="baselines-centering-scaling-and-normalization-1"></a>

```python
mdp = d2l.TabularMDP.from_gym(env, gamma)
probe = d2l.Policy.tabular(16, 4)        # the probe of sec_policygradient
list(d2l.train_reinforce_tabular(probe, env, gamma, 3, num_updates=16))
pi_np = probe.probs(16, 4)
V_pi = mdp.policy_value(pi_np)           # the exact state baseline
```

`exact_gradient` differentiates `d2l.policy_objective` of [Section 14.7](#sec_policygradient), the same system written with the framework's arrays, at the probe's preference table. It takes the reward table `r` as an argument, so it also serves a modified reward later:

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

The printed $J(\theta) = 0.313$, against a best possible $\gamma^5 \approx 0.77$, is the probe's value in [Section 14.7](#sec_policygradient). Its exact gradient is the reference for every measurement below.

#### Batch Centering versus Variance Scaling <a id="batch-centering-versus-variance-scaling" name="batch-centering-versus-variance-scaling"></a>

A common variant standardizes the reward-to-go values within each batch. Collect every $\hat{G}_t^i$ in the current batch, compute their mean $\bar{R}$ and standard deviation $\sigma$, and use

$$\tilde{G}_t^i = \frac{\hat{G}_t^i - \bar{R}}{\sigma + 10^{-8}}$$

<p align="right">(14.8.6)</p>

<a id="eq_pg_normalized" name="eq_pg_normalized"></a>

in place of $\hat{G}_t^i$, where the constant $10^{-8}$ avoids dividing by zero. Subtracting $\bar{R}$ is a baseline: it changes the relative weights of the samples and can change the direction of the estimate. Because $\bar{R}$ comes from the same batch, it depends weakly on the sampled actions; the next subsection computes the resulting bias for per-trajectory weights, and exercise [Bias of batch centering](#ex_baselines-batch-centering) for the step-level weights used here.

Dividing by $\sigma + 10^{-8}$ multiplies the whole batch estimate by one positive number, so within a batch it acts as a step size that adapts to the spread of the rewards, not as a baseline. Across batches the factor is random and correlated with the batch, so the expected update tilts as well; exercise [The $\sigma$-normalized objective](#ex_baselines-sigma-objective) works out the related effect of a $\sigma$ that differs across prompts. On the lake $0\leq\hat{G}_t\leq1$ implies $\sigma\leq1/2$, so at a fixed step size normalization takes steps at least twice as long as centering; below we measure about three times. `standardize` implements [Eq. 14.8.6](#eq_pg_normalized):

<a id="baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling" name="baselines-centering-is-a-baseline-dividing-by-sigma-is-a-step-size-rescaling"></a>

```python
def standardize(x, eps=1e-8):  #@save
    """Center a NumPy batch of weights and divide by its standard deviation
    (NumPy's std, which divides by the batch size)."""
    return (x - x.mean()) / (x.std() + eps)
```

#### The Leave-One-Out Baseline <a id="subsec_leave_one_out" name="subsec_leave_one_out"></a>

The batch mean includes the sample it is subtracted from. Leave-one-out centering removes this self-dependence by giving each trajectory the mean of the *other* trajectories as its baseline,

$$b_i = \frac{1}{n-1} \sum_{j \neq i} R(\tau_j).$$

Trajectories are drawn independently, so $b_i$ is independent of trajectory $i$, and the conditional zero-mean identity applies with no correction: the estimator is unbiased at every batch size. Its weights are those of centering by $\bar{R}$, scaled,

$$R_i-b_i=\frac{n}{n-1}(R_i-\bar{R}),$$

so plain centering with per-trajectory weights multiplies the mean of the estimator by $(n-1)/n$, one half at $n = 2$. We verify both statements on a problem small enough to enumerate: two states visited in order, two actions at each, rewards from a table. `leave_one_out` computes the weights $R_i - b_i$ of one batch:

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

On the lake every episode starts in the same cell, so one batch mean serves all of them. The verifier task of [Section 14.1](#sec_mdp) is different: four arithmetic prompts, nine shared candidate responses, and a verifier that pays one for the correct answer; the reference policy succeeds with probability $0.062$, and no policy can exceed $0.5$ because two prompts have no correct candidate. Each prompt is its own start state with its own success rate, so the baseline must be per prompt. `verifier_step` of [Section 14.7](#sec_policygradient) samples $K$ responses to each prompt and weights the score $\mathbf{e}_y - \pi(\cdot \mid x)$ of each response $y$ by a function of the $K$ rewards. The $K$ responses to one prompt, the *group*, supply the baseline.

With rewards of zero and one, centering by the group mean has a simple form. If $k$ of the $K$ responses are correct, the group mean is $k/K$, so a correct response receives the weight $1 - k/K$ and an incorrect one $-k/K$. Without the baseline an incorrect response had weight zero; now it is pushed down, and harder the more often the policy already succeeds on that prompt. Dividing by the group's standard deviation $\sqrt{\hat p(1 - \hat p)}$, with $\hat p = k/K$, turns the two weights into

$$+\sqrt{\frac{1-\hat p}{\hat p}} \quad \textrm{and} \quad -\sqrt{\frac{\hat p}{1-\hat p}}.$$

With $K = 16$ and two correct answers, each correct response gets about $+2.65$ and each incorrect one about $-0.38$: a rare success on a hard prompt receives a large push. A group in which every response scores the same, all wrong or all right, has nothing to compare and gives every response the weight zero; [Section 14.4](#sec_exploration) counted how often that happens.

The standardized weight of response $j$ in its group is

$$\hat{A}_j = \frac{r_j - \bar{R}}{\sigma + 10^{-8}},$$

where $\bar{R}$ and $\sigma$ are the mean and standard deviation of the $K$ rewards of the group. It is the per-trajectory form of [Eq. 14.8.6](#eq_pg_normalized), with the prompt as the start state and the group as the batch: one reward per response is standardized, not one reward-to-go per step. It is the weight of Group Relative Policy Optimization (GRPO) (Shao et al., 2024), and `group_step` is `verifier_step` with `standardize` as the weighting:

<a id="baselines-the-leave-one-out-baseline-1" name="baselines-the-leave-one-out-baseline-1"></a>

```python
def group_step(task, theta, K, reward, rng, lr=2.0):  #@save
    """verifier_step with the group-normalized weight (GRPO): the rewards
    of each prompt's K responses, standardized within the group."""
    return d2l.verifier_step(task, theta, K, reward, rng, standardize, lr)
```

The group mean includes the response's own reward, so by the leave-one-out calculation the expected group-centered update is $(K-1)/K$ times the gradient. We check this exactly for groups of two, without the division by $\sigma$. The cell computes the score of every response (`Sv`), the exact gradient of each prompt's success as the nine-term sum $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ (`gv`), and the exact mean of the centered update over all ordered pairs of responses (`u`):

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

The double sum in [Eq. 14.8.1](#eq_rtg) runs over episodes and steps, and an implementation must divide it by something. Dividing by the number of episodes $n$ gives that equation. Dividing by the total number of steps rescales each batch by the reciprocal of its mean episode length, which changes as the policy improves. Dividing each episode by its own length reweights the episodes and can change the direction. A fixed constant changes only the scale. We compute all four on one batch of four episodes of different lengths; `agg` sums the scores of batch `b` under the policy `pi` with `d2l.tabular_score` of [Section 14.7](#sec_policygradient), each weighted by its reward-to-go times a per-step factor `scale`:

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

Three of the four gradients are parallel, at sizes an order of magnitude apart; the per-length version tilts away from the rest. The `policy_step` of [Section 14.5](#sec_imitation) divides by the total number of steps, the third choice, so the training loop below rescales its weights to recover the first. Language-model training faces the same choice with responses as episodes and tokens as steps: GRPO divides each response by its own length, DAPO divides by the total number of tokens (Yu et al., 2025), and Dr. GRPO divides by a constant, the one choice that rescales every batch by the same factor (Liu et al., 2025).

### Five Estimators Compared <a id="five-estimators-compared" name="five-estimators-compared"></a>

We now have five weightings for the score at step $t$. Which of them reduce the variance, and by how much? We answer first at a fixed policy, where the exact gradient is known, and then in training.

#### Estimators at a Frozen Policy <a id="subsec_five_estimators" name="subsec_five_estimators"></a>

The five weightings are:

1. **Trajectory return** $R(\tau)$, the unbiased REINFORCE estimator displayed at the start of this section.
2. **Reward-to-go** $\hat{G}_t$ as in [Eq. 14.8.1](#eq_rtg), with the factor $\gamma^t$ dropped.
3. **Centered** reward-to-go $\hat{G}_t - \bar{R}$, with $\bar{R}$ the mean over the steps of the batch.
4. **Normalized** reward-to-go [Eq. 14.8.6](#eq_pg_normalized).
5. **Value baseline** $\hat{G}_t - V(s_t)$: at the fixed policy the exact $V^{\pi_\theta}$ from the linear solve, which we can afford here; in training the learned table $\hat{V}$ of [Eq. 14.8.5](#eq_value_baseline).

A sixth row, **causal**, weights the score at step $t$ by $\gamma^t \hat{G}_t$, the unbiased estimator of the causality argument; it separates dropping past rewards from dropping $\gamma^t$.

Holding the probe fixed, we draw $2{,}000$ batches of four episodes and compute every estimator on each. `estimate` sums the weighted scores of a batch with `d2l.tabular_score` and divides by the number of episodes, as in [Eq. 14.8.1](#eq_rtg); `discounted` multiplies each reward-to-go by $\gamma^t$, counting $t$ from the start of its episode; `weightings` maps each name to a function of the batch, its reward-to-go and a value table (`per_step` repeats each episode's return over its steps). `stats` computes the three printed columns. `|mean|/|grad J|` and `cos` give the scale and direction of the estimator's mean: the length of the mean of the draws relative to $\nabla_\theta J$, and the cosine between them. The column `noise` is the relative variance, the trace of the covariance of the draws divided by the squared length of their own mean. It is measured against each estimator's own mean because normalized weights are centered weights divided by $\sigma$, and a rescaled estimator should not be charged for its scale.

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

On the lake the return and causal rows agree draw for draw: with one reward at the end of a successful episode, $\gamma^t \hat{G}_t = \gamma^{T-1}$ is the return itself at every step. Reward-to-go differs from them only by the dropped $\gamma^t$, with a mean about $1.4$ times longer and a slightly lower cosine. An unbiased estimator averaged over $2{,}000$ draws has a cosine near $0.997$, so that column shows this tilt and little else. The noise column gives the ordering that holds when the draws are repeated with other seeds: the value baseline is quietest, centered and normalized come next and agree with each other, and return and reward-to-go are noisiest. Centering removes about 40 percent of the noise of reward-to-go, and the value baseline about half. Centering also shortens the mean to about 0.8 of that of reward-to-go, near the factor $(n-1)/n = 3/4$ of per-trajectory centering. Dividing by $\sigma$ lengthens the mean about threefold and leaves the noise where centering put it, as a step size should.

With the charge per move, dropping past rewards cuts the noise of the return about threefold here. It need not. The dropped terms have mean zero but are correlated with the rest, and $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ can be smaller than $\textrm{Var}(X)$: at a charge of $0.01$ per move, dropping them raises the noise by about a sixth (exercise [Reward-to-go, taken apart](#ex_baselines-reward-to-go-taken-apart)). The ordering of the other rows also belongs to this policy; at the uniform policy centering does not help (exercise [Variance ordering across policies](#ex_baselines-variance-ordering)).

#### Step Size and Variance in Training <a id="step-size-and-variance-in-training" name="step-size-and-variance-in-training"></a>

Training compounds many steps, and the step size enters. The arms below use the same seeds and differ only in the weight passed to `policy_step`. They update by plain SGD with step size $\eta$, because Adam rescales each coordinate and would partly undo the differences in scale under study. Every run updates $\hat{V}$ by [Eq. 14.8.5](#eq_value_baseline), though only the value-baseline arm uses it. `entropy` averages the entropy $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$, in nats, over the states of a batch, so each state counts as often as the agent visits it:

<a id="baselines-step-size-and-variance-in-training-1" name="baselines-step-size-and-variance-in-training-1"></a>

```python
def entropy(theta, obs):
    """Entropy of pi(.|s) in nats, averaged over the states the batch visited."""
    logp = theta - np.logaddexp.reduce(theta, axis=1, keepdims=True)
    return float(-(np.exp(logp) * logp).sum(axis=1)[obs].mean())
```

`train` is REINFORCE by plain SGD with one of the `weightings` and a step size `eta`. Its other arguments are the environment and the settings fixed at the start of the section. `policy_step` averages over the $N$ steps of a batch, while the frozen table averaged over its $n$ episodes; multiplying every weight by $N/n$ turns the first average into the second, so each arm runs the estimator the table measured. Without the factor the effective step would be $\eta\, n/N$, which grows as episodes shorten. Given the MDP as `exact`, `train` replaces the learned table by the exact $V^{\pi_\theta}$ of the policy about to be updated, solved afresh before every update as at the frozen policy; we call this arm the *exact baseline*. Each update records the batch's success rate, the length of the parameter step and the entropy along the batch.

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

The weightings have different scales, so a shared $\eta$ gives them steps of different lengths, and step length alone changes how fast a run learns. Matching the average step length does not remove this. A step's length includes its noise, and the steps of an arm with a baseline shrink once its policy succeeds, while an arm without one keeps pushing up the actions it already takes; arms matched on average therefore still take steps of different lengths while they learn. The clean test holds the expected update fixed instead. The exact $V^{\pi_\theta}$ is fixed before the batch is drawn, and so is the learned $\hat{V}$, which was fitted on earlier batches only. By the conditional identity, reward-to-go, the value baseline and the exact baseline therefore have the same expected update at every $\theta$, and at one $\eta$ they differ only in their noise. We run all six arms at $\eta = 2$ (`shared`) and these three again at $\eta = 16$ on `num_seeds_large` seeds (`large`). `setup` collects the settings every run shares, and each arm's runs are stacked into an array of shape (seeds, updates, 3):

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
   quantity that is already determined when the agent stands at $s_t$ to be
   subtracted from $\hat{G}_t$. For each candidate below, decide whether
   subtracting it in [Eq. 14.8.2](#eq_pg_baseline) leaves the expected gradient
   unchanged, and justify the answer with that condition:
    1. the time index $t$;
    1. the sum $r_0 + \cdots + r_{t-1}$ of the rewards collected before
       step $t$;
    1. the number $T - t$ of steps that remain in the episode;
    1. a function of the next state $s_{t+1}$;
    1. an action-value estimate $\hat{Q}(s_t, a_t)$.

   For the last candidate with $\hat{Q} = Q^{\pi_\theta}$, compute the
   expected contribution of step $t$ after the subtraction. What does the
   result say about baselines that depend on the action?
1. <a id="ex_baselines-optimal-constant-baseline" name="ex_baselines-optimal-constant-baseline"></a>**Optimal constant baseline.** Fix a state $s$, write
   $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ for the
   score of the sampled action, and consider the single-step estimator
   $(\hat{G} - b)\, \boldsymbol{\psi}$ with a constant $b$. Its mean does not
   depend on $b$, so we measure its noise by the trace of its covariance,

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. Minimize the trace over $b$ and show that the minimizer is

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       Show that any other $b$ adds exactly
       $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ to the trace, and
       that $b^*$ is the coefficient $c^*$ of [Eq. 14.8.3](#eq_control_variate)
       for $X = \hat{G}\, \boldsymbol{\psi}$ and $Y = \boldsymbol{\psi}$,
       with inner products in place of products.
    1. In the one-step problem of [Figure: Two ways to quiet the score-function estimator](#fig_rl_variance_reduction), the
       action is $a \sim \mathcal{N}(\mu, 1)$ at $\mu = 0$, so the
       score with respect to $\mu$ is $a$. Compute $b^*$ for
       $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ and confirm the value $b^* = 1.18$. The product of the standard normal density with
       $e^{-(a-2)^2/2}$ is proportional to another normal density. Why does
       $b^*$ exceed $\mathbb{E}[R] = 0.92$?
1. <a id="ex_baselines-batch-centering" name="ex_baselines-batch-centering"></a>[code] **Bias of batch centering.** ● [The Leave-One-Out Baseline](#subsec_leave_one_out)
   obtains the factor $(n-1)/n$ by which per-trajectory batch centering
   shrinks the expected gradient from the leave-one-out identity
   $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$. That argument applies only to
   per-trajectory weights.
    1. Derive the factor directly, without the leave-one-out baseline. Write
       the centered estimate as
       $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$,
       where $\mathbf{S}_i$ is the summed score of trajectory $i$ and $\bar{R}$
       the mean return of the batch, expand $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ into its
       $n$ terms, and use the independence of the trajectories. Which of the
       terms have a nonzero expectation?
    1. The centered arm of `train` instead subtracts the mean of all
       reward-to-go values in the batch, step by step. Extend the
       enumeration to this weighting. Each trajectory of the two-state
       problem has $\hat{G}_0 = r_0 + r_1$ and $\hat{G}_1 = r_1$, since the
       enumeration uses no discount, and row $s$ of `S[i]` is the score of
       the step taken at state $s$. Compute the expected estimate for
       $n \in \{2, 4, 8\}$ and compare it with `g` through the ratio of the
       norms and the cosine.
    1. Explain the comparison. For each of the two steps, which
       reward-to-go values inside the batch mean have a nonzero expected
       product with the score of that step?
1. <a id="ex_baselines-sigma-objective" name="ex_baselines-sigma-objective"></a>**The $\sigma$-normalized objective.** ● GRPO divides the centered
   rewards of each group by their standard deviation $\sigma$, a choice
   that Liu et al. (2025) analyze. Consider a
   prompt $x$ with binary reward, $r = 1$ for a correct response and $r = 0$
   otherwise, on which the current policy succeeds with probability $p_x$.
   Take the group so large that $\bar{R}$ and $\sigma$ equal their
   population values $p_x$ and $\sqrt{p_x (1 - p_x)}$.
    1. Compute $\sigma$ for $p_x = 0.5$ and for $p_x = 0.9$. By what factor
       does the division amplify the update of the second prompt relative to
       the first?
    1. Let $y$ denote the sampled response. Show that

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Conclude that the $\sigma$-normalized update ascends
       $\sum_x h(p_x)$ for a function $h$ with $h'(p) = 1/\sqrt{p(1-p)}$,
       and find $h$.
    1. Compare $h$ with the objective $\sum_x p_x$ of the unnormalized
       update. Which prompts gain weight relative to it? Is that the
       weighting a practitioner wants when most prompts of a training set
       are either nearly always or nearly never solved?
    1. With a finite group of $K$ responses, a prompt contributes no
       gradient when all $K$ rewards agree. Compute the probability of this
       event for $p_x = 0.9$ and $K = 8$, and explain how it limits the
       amplification of prompts with small $\sigma$.
1. <a id="ex_baselines-variance-ordering" name="ex_baselines-variance-ordering"></a>[code] **Variance ordering across policies.** ● The frozen-policy
   comparison of [Estimators at a Frozen Policy](#subsec_five_estimators) probes one policy,
   `probe` after sixteen updates, at which $J(\theta) = 0.313$. Repeat it
   at the policies reached after $k \in \{0, 8, 32, 64\}$ probe updates:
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
   it also took the longest steps. On a batch with $\sigma > 0$, the
   normalized weights [Eq. 14.8.6](#eq_pg_normalized) produce the SGD update of
   the centered weights at the step size $\eta / (\sigma + 10^{-8})$.
    1. Log $\sigma$ per batch in the normalized arm and plot the median over
       seeds of $1/(\sigma + 10^{-8})$ against the update index, skipping
       batches without a success. How does this multiplier of the step size
       change as the policy improves? What does that imply for an attempt to
       equalize the two arms by running the normalized arm at $\eta$ divided
       by the run average of $1/(\sigma + 10^{-8})$?
    1. Repeat the comparison of reward-to-go, the value baseline and the
       exact baseline at $\eta \in \{4, 8, 32\}$, and plot for each arm,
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

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       Use $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ to
       write the optimal baseline $b^*(s)$ in terms of
       $\pi_\theta(\cdot \mid s)$ and $Q^{\pi_\theta}(s, \cdot)$.
    1. The estimate of one episode sums the weighted scores of all its
       steps. Show that in the tabular parameterization the scores of two
       steps at different states are orthogonal, so that the squared norm of
       the estimate splits into one term per step plus cross terms between
       visits to the same state. Under which condition on the episodes does
       $b^*(s)$ minimize the trace of the covariance of `estimate` exactly?
       Does FrozenLake meet it?
    1. Compute $b^*(s)$ at `probe`, with $Q^{\pi_\theta}$ given by
       `mdp.backup(V_pi)`, and add the weighting `G - b_star[b.obs]` to
       `weightings` in [Estimators at a Frozen Policy](#subsec_five_estimators) as
       `lambda b, G, V: G - b_star[b.obs]`. Compare its noise with that of
       the exact baseline, at `probe` and at
       the policy after 64 probe updates.
    1. At which states does $b^*(s)$ differ most from $V^{\pi_\theta}(s)$?
       Explain with the weights
       $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ why a nearly
       deterministic state pulls $b^*(s)$ toward the action values of its
       rarely chosen actions, and relate the gap between the two baselines
       to the excess variance found in
       problem [Optimal constant baseline](#ex_baselines-optimal-constant-baseline)a.
1. <a id="ex_baselines-reward-to-go-taken-apart" name="ex_baselines-reward-to-go-taken-apart"></a>[code] **Reward-to-go, taken apart.** ● The reward-to-go weight of
   [Eq. 14.8.1](#eq_rtg) makes two changes to the trajectory return: it drops the
   rewards collected before each action, which the conditional identity
   allows, and it drops the factor $\gamma^t$, which it does not.
    1. Let $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ be the
       expected number of visits to $s$ in one episode. As in problem
       [The dropped discount](#ex_policy-gradient-discount-that-implementations-drop)a, the
       mean of [Eq. 14.8.1](#eq_rtg) is
       $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$, while the policy gradient weights the states by
       $\sum_t \gamma^t \Pr(s_t = s)$ instead. For which $\gamma$ do the two
       agree?
    1. At `probe`, compute $\rho$ by solving
       $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ over the eleven cells that
       are neither holes nor the goal, take $Q^{\pi_\theta}$ from
       `mdp.backup(V_pi)`, and evaluate the mean of [Eq. 14.8.1](#eq_rtg) exactly.
       Compare its cosine with `g_exact` and its length relative to
       `g_exact` with the reward-to-go row of the frozen-policy table.
    1. Dropping the earlier rewards removes a term $Y$ of mean zero from an
       estimate $X + Y$. Show that $\textrm{Var}(X) < \textrm{Var}(X + Y)$
       exactly when $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$. Repeat the
       comparison of the return and causal rows with a charge of $0.01$ per
       move instead of $0.1$, and at the policy reached after 64 probe
       updates. Does causality always reduce the noise? Explain each case by
       the sign of the covariance between the past rewards and the
       reward-to-go.

[Discussions](https://d2l.discourse.group/t/36799)

## Function Approximation in Reinforcement Learning <a id="sec_deeprl" name="sec_deeprl"></a>

Apart from the planners of [Section 14.6](#sec_optimal_control), which worked from known equations of motion, every quantity we have learned so far lived in a table: sixteen rows for the cells of the lake, one row for each prompt of the verifier task. Now picture a cart that balances a pole hinged on top of it. Its state is four real numbers, the cart's position and velocity and the pole's angle and angular velocity, and in a thousand episodes the agent will never see the same four numbers twice. A table over such states would need a new row for every visit, and what it learned at one visit would say nothing about the next. We want a function that gives similar values to similar states, so that what the agent learns while the pole leans left at one speed carries over to the moment it leans left at a slightly different speed.

The problem is as old as the field. Bellman named the growth of tables with the number of state variables the *curse of dimensionality* (BellmanDPBook), and in 1959 Arthur Samuel's checkers program already scored board positions by a weighted sum of features instead of looking them up (Samuel, 1959). Replacing a table by a parameterized function is called *function approximation*. With neural networks as the functions, it carried reinforcement learning to backgammon (Tesauro, 1995), to Atari games (Mnih, 2015) and to Go (Silver et al., 2016).

For policy gradients the step is short, because nothing in the derivations of [Section 14.7](#sec_policygradient) and [Section 14.8](#sec_baselines) used the table. REINFORCE needs only the score $\nabla_\theta \log \pi_\theta(a \mid s)$, and a network supplies it as readily as a table row. What changes is that one update now moves the estimate at every state. This sharing makes learning on continuous states possible, and it is also a new way for learning to go wrong. We make the step on two small control tasks, a cart with a pole and a pendulum driven by a continuous torque, measure how far one update spreads, and end with what the resulting agent still cannot do.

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

`Policy.tabular` of [Section 14.5](#sec_imitation) stores its preferences in a $16 \times 4$ embedding table $\theta$, and the preferences at state $s$ are row $s$ of that table. Row $s$ equals $\theta^\top \mathbf{e}_s$, where $\mathbf{e}_s$ is the one-hot vector of state $s$. A table is therefore a linear network whose input features are fixed one-hot vectors. The classic remedy for continuous states has the same form: it cuts the state space into boxes and lets $\mathbf{e}_s$ be the one-hot vector of the box that contains $s$. An early learning controller for the cart and pole below used 162 such boxes, a partition designed by hand (Barto et al., 1983). A network with one hidden layer keeps this form and replaces the fixed features by learned ones: the preferences become $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$, where $\mathbf{s}$ is now the vector of real-valued observations itself.

The two forms differ in what one update does. Take a value estimate $\hat{V}_w$ with parameters $w$ and one gradient step of size $\eta_V$ on $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$, which moves the estimate at a single state $s_0$ toward a target $y$. To first order in $\eta_V$, the estimate at any state $s$ changes by

$$\Delta \hat{V}(s) = \eta_V \big(y - \hat{V}(s_0)\big)\, k(s, s_0), \qquad k(s, s_0) = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s_0).$$

<p align="right">(14.9.1)</p>

<a id="eq_deeprl_kernel" name="eq_deeprl_kernel"></a>

Thus the change at $s$ is the change requested at $s_0$, scaled by how much the gradients at the two states overlap. For a table, $\nabla_w \hat{V}(s) = \mathbf{e}_s$, so $k(s, s_0)$ is $1$ when $s = s_0$ and $0$ otherwise: a gradient step at one state leaves every other entry where it was. (Adam, the default optimizer of `Policy`, can still move an entry whose gradient is zero in the current batch, through its stored momentum, so the statement holds for gradients rather than for every optimizer step.) For a network, $k$ is a smooth function of the two states, which is the *tangent kernel* of the network (Jacot et al., 2018). A step at $s_0$ then moves the estimates at similar states along with it. Exercise [Tangent kernel](#ex_deep-rl-tangent-kernel) derives [Eq. 14.9.1](#eq_deeprl_kernel), and [A Probe of State Coupling](#subsec_deeprl_coupling) measures the shape of $k$ for the network we train.

#### The Policy and Value Networks <a id="the-policy-and-value-networks" name="the-policy-and-value-networks"></a>

The `Policy` container of [Section 14.5](#sec_imitation) holds a policy network and its optimizer. In [Section 14.8](#sec_baselines) the learned baseline was a separate NumPy table: after each batch it moved $\hat{V}(s_t)$ a step $\eta_V$ toward the reward-to-go $\hat{G}_t$ observed at every visited state. Here the baseline becomes a network too, and it moves into the container. `ActorCritic` subclasses `Policy` and adds a value module `value` with its own Adam optimizer `opt_v`. `V` returns the values as a framework array, the form a loss differentiates, and `value_np` takes and returns NumPy arrays, like the boundary methods of `Policy`. The name refers to the two parts: the policy is often called the *actor* and the value estimate the *critic*. Its `tabular` constructor builds both as zero-initialized tables, so that a table can stand in for either network, as in the measurement at the end of this section:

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

The constructor `mlp` supplies networks instead of tables, each built by `tanh_mlp`: a policy network with `obs_dim` inputs and one preference per action, and a value network of the same shape with one output. Each has one hidden layer of 64 units, a common width for tasks this small, with tanh, the activation that a large study of on-policy methods found to work best for policy networks (Andrychowicz et al., 2021). The softmax of [Section 14.7](#sec_policygradient), $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$, acts on the network outputs as it did on a table row. The score now includes the hidden layer, and automatic differentiation applies the extra chain rule:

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

For a table, the update of the learned baseline moved one entry toward one observed target. For a network, the counterpart is regression: optimizer steps on the mean squared error between $\hat{V}(s_t)$ and the targets of the whole batch. `fit_value` takes `num_steps` such steps toward a fixed target vector, on the value network `ac.value` of the `ActorCritic` above.

How many steps does the baseline need per batch? The targets are discounted returns of order $100$ in size on both tasks below, while an Adam step moves each parameter by roughly its learning rate, $0.01$. With one step per batch, the baseline lags behind its targets. On the pendulum task below, the fraction of the targets' variance that the baseline accounts for, $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$, then climbs only to between $0.4$ and $0.8$ by the end of a run on most seeds, and stays lower on some. The rest of the weight $\hat{G}_t - \hat{V}(s_t)$ is noise that a good baseline would remove. Forty steps per batch raise this fraction to about $0.99$, and forty is what the training loop below uses.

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

Both tasks of this section stop episodes by a clock: CartPole after 500 steps, Pendulum after 200. [Section 14.1](#sec_mdp) drew the consequence: the sum of rewards of an episode cut by a time limit is not its return, because the process would have gone on. Reward-to-go treats the cut as the end. Consider a CartPole episode that balances the pole until the limit. Near the cut its reward-to-go shrinks toward $1$, while the value network sees a balanced pole like any other and predicts about what it predicts at upright states early in an episode. The weights $\hat{G}_t - \hat{V}(s_t)$ of the last steps are then strongly negative, and the update pushes down the very actions that kept the pole up. Take $\gamma = 0.99$, $T = 500$ and a value network that predicts $1/(1-\gamma) = 100$, the value of balancing forever. At $t = 490$ the reward-to-go is $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$, a weight near $-90$. Exercise [Discounting at the time limit](#ex_deep-rl-time-limit) computes these weights along the whole episode.

The correction adds back the value of the future that the cut hid (Pardo et al., 2018). This treats the limit as a convenience of training, not as part of the task; if the limit were part of the task, the remaining time would belong in the state ([Section 14.1](#sec_mdp)). Let an episode have steps $t = 0, \ldots, T-1$, let $s_T$ be the state its last action reached, and let $\mathrm{term} \in \{0, 1\}$ record whether that state is terminal. The target of step $t$ becomes

$$y_t = \hat{G}_t + (1 - \mathrm{term})\, \gamma^{T-t}\, \hat{V}(s_T).$$

For an episode that terminated nothing is added. For a truncated one, every step receives the discounted value of the state where recording stopped, as if the episode had continued from there. At $t = 490$ above the correction adds $0.99^{10} \cdot 100 \approx 90.4$, so $y_t \approx 100$ and the weight returns to about $0$. The `Batch` of [Section 14.7](#sec_policygradient) already records what this needs: `next_obs` holds $s_{t+1}$ for every step, and `term` records termination and never truncation, the rule of [Section 14.1](#sec_mdp). `truncation_bootstrap` builds a vector that is zero except at the last step of each episode, where it holds $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$, and runs the backward scan $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ of [Section 14.8](#sec_baselines) over it, which carries that value back to every earlier step with the factor $\gamma^{T-t}$:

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

`train_reinforce` is REINFORCE with a learned baseline for any policy object: `make_agent(seed)` builds the agent and `env_name` names the environment. Each update collects eight episodes with `rollout`, computes the targets $y_t$, takes one policy step with weights computed from $y_t - \hat{V}(s_t)$, and then fits $\hat{V}$ to the targets with forty regression steps. Apart from the networks, four things differ from the learned-baseline runs of [Section 14.8](#sec_baselines). The optimizer is Adam, the one each `Policy` owns, instead of plain SGD. The weights pass through `d2l.standardize`, which subtracts their batch mean and divides by their batch standard deviation. The baseline is fitted by regression instead of entry by entry. Truncated episodes are bootstrapped.

Under Adam, dividing every weight by one positive number barely changes the step, because Adam divides each coordinate by a running estimate of its own scale (exercise [Normalization under Adam](#ex_deep-rl-normalization-adam) makes this precise). Normalization still does two things. Its centering acts as a second baseline, computed from the batch itself. Its division keeps the scale of the weights steady while the returns grow over a run, a drift that Adam's slowly decaying average follows only with a lag.

The update that results is not the gradient of the objective $J(\theta)$. With $N$ steps in the batch and normalized weights $\tilde{w}_t$, the policy step follows

$$\hat{g} = \frac{1}{N} \sum_{t} \tilde{w}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t), \qquad \tilde{w} = \mathrm{standardize}\big(y - \hat{V}(s)\big).$$

Four things separate $\hat{g}$ from $\nabla_\theta J$. The factor $\gamma^t$ is dropped, so the score at a late step counts as much as at an early one; this is the reward-to-go estimator of [Section 14.8](#sec_baselines), which in general is not the gradient of any objective (Nota & Thomas, 2020). The targets $y_t$ of a truncated episode contain $\hat{V}(s_T)$, so the critic's error at the cut enters the weights as bias. The centering uses the batch's own mean, which depends weakly on the sampled actions. Dividing by $N$ and by the batch's standard deviation rescales each batch by its own data, after which Adam takes a step of roughly fixed size. No stochastic-approximation theorem applies to this combination directly, so the evidence that the loop works comes from runs, not from a convergence proof.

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

CartPole is the classic pole-balancing problem (Barto et al., 1983). Its state is the four numbers of the opening, and its two actions push the cart left or right. Every step with the pole up earns reward $1$. The episode terminates when the pole tips too far or the cart leaves the track, and it is truncated after 500 steps, so the best possible return is 500. Compared with the runs on the lake, three settings change: the constructor is `ActorCritic.mlp(4, 2)` instead of `Policy.tabular(16, 4)`, the environment is `'CartPole-v1'`, and the discount is $0.99$, which raises the effective horizon $1/(1-\gamma)$ of [Section 14.1](#sec_mdp) from 20 to 100 steps. `d2l.run_seeds` ([Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils)) runs the training generator once per seed and stacks what it yields. We train three seeds for 60 updates:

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

`train_reinforce` yields a second number at every update, the value `L` of the surrogate loss that `policy_step` minimizes ([Section 14.7](#sec_policygradient)). Deep learning frameworks express updates through scalar losses, so instead of assembling $\hat{g}$ explicitly, `policy_step` minimizes

$$L(\theta) = -\frac{1}{N} \sum_{t} \tilde{w}_t\, \log \pi_\theta(a_t \mid s_t),$$

<p align="right">(14.9.2)</p>

<a id="eq_pg_surrogate_loss" name="eq_pg_surrogate_loss"></a>

with the weights $\tilde{w}_t$ held fixed. They arrive as a NumPy array and carry no gradient graph. The gradient of $L$ is $-\hat{g}$, so a descent step on $L$ is a step along $\hat{g}$. The value of $L$, however, does not estimate how well the policy performs. $L$ is built to have the right derivative at the current parameters, and nothing more, so a decrease in $L$ need not mean an increase in return. The CartPole runs recorded both:

<a id="deep-rl-the-estimator-written-as-a-loss" name="deep-rl-the-estimator-written-as-a-loss"></a>

```python
d2l.plot_curves({'CartPole': runs[:, :, 1]}, xlabel='update',
                ylabel='policy loss L')
```

While the return rises from 20 to 500, $L$ stays small, below $0.1$ in size, and negative on almost every update after the first. Because the normalized weights have mean zero and unit spread, $L$ is minus the standard deviation of the log-probabilities in the batch times their correlation with the weights (exercise [Surrogate loss value](#ex_deep-rl-surrogate-value)). It is negative when the actions with positive weight already have above-average probability, and its size says nothing about the return. To follow training, watch the return, and quantities that describe the update itself, such as how far the policy moved.

### Continuous Actions <a id="continuous-actions" name="continuous-actions"></a>

A softmax needs a finite list of actions. Many control problems have a real-valued action instead, a torque or a steering angle. The score-function derivation of [Section 14.7](#sec_policygradient) never used the finiteness of the action set; it needs only that $\log \pi_\theta(a \mid s)$ can be differentiated in $\theta$. So a policy whose density over real actions has that property can be trained by the same loop.

#### The Gaussian Policy <a id="the-gaussian-policy" name="the-gaussian-policy"></a>

We return to the pendulum of [Section 14.6](#sec_optimal_control) (`Pendulum-v1`). A pendulum hangs from a motorized pivot, and the action is a torque $u \in [-2, 2]$. We write $\vartheta$ for the angle of the pendulum from upright, keeping $\theta$ for the policy parameters. The planners of [Section 14.6](#sec_optimal_control) knew the equations of motion and differentiated them. The policy-gradient agent knows nothing of them: it sees only the observation $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ and, at each step, the reward $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$ with $\vartheta$ wrapped to $[-\pi, \pi]$, so the cost is lowest when the pendulum stands still at the top. Every episode starts at a random angle and is truncated after 200 steps. An uncontrolled pendulum collects a return near $-1200$, and a controller that swings it up and balances it collects about $-200$ or better.

We use a Gaussian policy $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$, whose network produces the mean action. `GaussianHead` is that network. A *trunk* computes hidden features, one tanh layer by default; the `trunk` argument replaces it by any module with `hidden` outputs. A linear layer maps the features to the mean $\mu_\theta(s)$; with `zero_mean=True` its weights and bias start at zero, which the Pendulum runs below use. The log standard deviation $\log \sigma$ is one learned vector by default, so $\sigma$ is the same at every state. With `state_std=True` it becomes a second linear layer on the features, clamped to $[-5, 2]$, so that $\sigma$ depends on the state; exercise [Gaussian score](#ex_deep-rl-gaussian-score) uses this option. Because $\log \sigma$ belongs to the policy module, the policy step updates it along with the mean:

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

A few hundred thousand steps is a great deal of experience for a task this small. Each batch of 1,600 steps drives one update and is then discarded, and the weights come from whole returns rather than from a learned estimate of each action's value. Soft actor-critic ([Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac)) reaches $-200$ on the same task within about 5,000 to 11,000 steps. How a method can learn that much more from each sample is the question that [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) takes up.

#### Score-Function and Pathwise Gradients <a id="score-function-and-pathwise-gradients" name="score-function-and-pathwise-gradients"></a>

A continuous action also allows a second way to differentiate an expected reward. Consider a single state, a Gaussian policy $a \sim \mathcal{N}(\mu, \sigma^2)$, and a known differentiable reward $Q(a)$. The gradient of $\mathbb{E}[Q(a)]$ with respect to $\mu$ has two equivalent forms:

$$
\begin{aligned}
\nabla_\mu\, \mathbb{E}\big[ Q(a) \big] &= \mathbb{E}\Big[ Q(a)\, \frac{a - \mu}{\sigma^2} \Big] = \mathbb{E}\big[ Q'(\mu + \sigma z) \big], \\
z &\sim \mathcal{N}(0, 1).
\end{aligned}
$$

<p align="right">(14.9.3)</p>

<a id="eq_score_vs_pathwise" name="eq_score_vs_pathwise"></a>

The first equality is the score-function identity used throughout this chapter. The second substitutes $a = \mu + \sigma z$, which moves $\mu$ from the distribution into $Q$, and differentiates through the sample. This is the *pathwise* or reparameterization gradient (Kingma & Welling, 2014), and [Figure: Two estimators of the same gradient](#fig_rl_score_vs_pathwise) shows where each estimator's gradient flows. With a known $Q$ both are unbiased. We compare their noise on $Q(a) = -(a - 1)^2$ at $\mu = 0$ and $\sigma = 0.5$, where the exact gradient is $2$:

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

Both sample means are close to $2$. The exact single-sample variances are $21.75$ for the score function and $1.0$ for the pathwise estimator, a ratio of about twenty, and adding the constant $10$ to $Q$ raises the score-function variance to $281.75$, because $Q$ multiplies the score. The pathwise estimator depends only on $Q'$, so a constant does not change it. Exercise [Score versus pathwise variance](#ex_deep-rl-score-pathwise-variance) derives these variances; the ratio depends on $Q$, on $\sigma$ and on the offset. The price of the lower variance is access to $Q$ as a differentiable function of the action. In practice $Q$ is a learned critic $Q_w$, and then the error of its action gradient $\partial Q_w / \partial a$ becomes bias in the policy gradient.

![Two estimators of the same gradient. (a) The score-function estimator uses the environment only through the returned reward, so the environment need not be differentiable. (b) The pathwise estimator writes the sample as $a = \mu_\theta(s) + \sigma_\theta z$, here with a single learned $\sigma_\theta$, and differentiates through $\partial Q_w / \partial a$ and $\partial a / \partial \theta$. The critic $Q_w$ must be differentiable in the action. It can be trained by regression on replayed data, and its error in $\partial Q_w / \partial a$ becomes bias in the gradient.](img/mdl-rl-score-vs-pathwise.svg)

<a id="fig_rl_score_vs_pathwise" name="fig_rl_score_vs_pathwise"></a>

The pathwise form is also how continuous control avoids a maximization over actions. A value-based method acts by computing $\max_a Q(s, a)$, a lookup among four actions on the lake but an optimization problem for $a \in \mathbb{R}^d$ at every step. The deterministic policy gradient instead trains an actor network to output a high-value action, following $\partial Q_w / \partial a$ through a learned critic (Silver et al., 2014).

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

The nudged state rises, and the ten probes nearest to it rise almost as much, by more than 80 percent of its change. The change falls off with distance, and at the farthest probes it is near zero or slightly negative: some probes move the other way. The table moves the nudged entry by $+0.50$ and no other entry at all. How far down the farthest probes move, and how many probes move down, depends on the random initialization of the network; the shape does not. [Figure: What one value update touches](#fig_rl_table_vs_network) draws the same contrast on a one-dimensional state.

![What one value update touches. A value estimate over a one-dimensional state is fitted as a sixteen-entry table and as a network with 64 tanh units, and each takes one gradient step toward a target one unit above its estimate at the marked state $x_0$, with the step size $\eta_V$ of each chosen so that $x_0$ moves by $+0.50$. (a) The table moves one entry and nothing else. (b) The network moves its whole curve, because every state's estimate shares parameters with $x_0$'s. (c) The two changes side by side. To first order the network's change is $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$ for the target $y$, where $k$ is the inner product of the parameter gradients at $x$ and $x_0$: a bump around $x_0$ that turns negative beyond $x \approx 0.7$ and reaches $-0.20$ at the far end.](img/mdl-rl-table-vs-network.svg)

<a id="fig_rl_table_vs_network" name="fig_rl_table_vs_network"></a>

The positive bump is generalization: experience at one state informs the estimates at states like it, which is why a network learns CartPole without a hand-made partition of its state space. The negative far field is interference: fitting one region of the state space changes the estimates in regions the batch does not contain. A CartPole policy that balances well collects batches of nearly upright states, and fitting them moves the estimates at large pole angles that the batch never visits (exercise [Tangent kernel](#ex_deep-rl-tangent-kernel) follows this through). Such changes can make a training curve dip even when every update fits its own batch well.

#### Limits of the Monte Carlo Agent <a id="limits-of-the-monte-carlo-agent" name="limits-of-the-monte-carlo-agent"></a>

The value network of this section is fitted to observed returns, except at a time-limit cut, where the target contains its own estimate $\hat{V}(s_T)$. Away from the cut, fitting it is ordinary regression. Methods that *bootstrap* at every step, putting the estimate at the next state into every target, lose this property. Their target moves with every update, the update is no longer the gradient of a fixed objective, and with nonlinear approximators or data from another policy the iteration can diverge (Tsitsiklis & VanRoy, 1997).

We can now train a policy network on continuous states and continuous actions with the REINFORCE estimator, a fitted baseline and the time-limit correction. The agent still has three limits. It waits for every episode to end, because its targets are whole returns; [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic) bootstraps to learn sooner. It uses each batch for one step and discards it; [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) reuses a batch for a few controlled steps, and [Section 15.4](21_chapter_deep-reinforcement-learning.md#sec_dqn) replays old transitions. It does not limit how far one update moves the policy, although a large move can spoil both the current return and the data collected next. [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) takes up all three, and with them the gap between a few hundred thousand steps here and ten thousand for soft actor-critic.

### A Map of the Methods <a id="a-map-of-the-methods" name="a-map-of-the-methods"></a>

This chapter and the next present many methods. Two questions locate each of them: what does it learn, and which data may drive its update? [Figure: The methods of this chapter and of Chapter 15, arranged by what they…](#fig_rl_roadmap) arranges the methods along these two questions.

![The methods of this chapter and of Chapter 15, arranged by what they learn and which data may drive their updates. Solid boxes hold this chapter's methods; dashed boxes and gray names belong to Chapter 15. Behavior cloning learns from a fixed set of demonstrations, while DAgger learns from the learner's own states relabeled by an expert, which places it in the on-policy column. Value iteration sits in the off-policy column because its update uses the known kernel rather than data from any one policy. The arrow from the on-policy policy box marks the reuse of recent batches, which needs a correction because the policy has changed since they were collected. The learned model in the off-policy column is fitted to the agent's own stored experience, and the agent plans in it (Section 15.6).](img/mdl-rl-roadmap.svg)

<a id="fig_rl_roadmap" name="fig_rl_roadmap"></a>

[Table: The algorithm map of these two chapters. "Named in" marks methods…](#tab_rl_map) lists the algorithms of both chapters with what each estimates, which data it can use, and where it is introduced.

The algorithm map of these two chapters. "Named in" marks methods this book describes but does not implement.

<a id="tab_rl_map" name="tab_rl_map"></a>

| algorithm | what it estimates | which data may drive the update | where |
|:--|:--|:--|:--|
| value iteration, policy iteration | $V^*$ exactly, by sweeping the Bellman operator; $V^\pi$ by policy evaluation | none: it consumes the kernel $P$ and reward $r$ | [Section 14.2](#sec_valueiter) |
| behavior cloning | $\pi(a \mid s)$ by cross-entropy on demonstrations | a fixed expert dataset | [Section 14.5](#sec_imitation) |
| DAgger | the same fit | the learner's own states, relabeled by an expert on call | [Section 14.5](#sec_imitation) |
| LQR, iLQR, receding-horizon MPC | exact quadratic cost-to-go $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ and linear feedback $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ via the Riccati recursion | none: it differentiates the known dynamics $f(\mathbf{x}, \mathbf{u})$ and quadratic cost | [Section 14.6](#sec_optimal_control) |
| Q-learning (tabular) | $Q^*$ from sampled backups | any behavior's transitions (off-policy) | [Section 14.3](#sec_qlearning) |
| SARSA | the behavior's own $Q$, exploration included | its own transitions (on-policy) | [Section 14.3](#sec_qlearning) |
| certainty-equivalent planning | $Q^*$ of the model counted from samples | any behavior's transitions, counted | [Section 14.3](#sec_qlearning) |
| UCB, Thompson sampling | arm means plus their uncertainty | its own pulls (the bandit) | [Section 14.4](#sec_exploration) |
| REINFORCE | $\nabla_\theta J$ by the score function | fresh trajectories from the current policy only | [Section 14.7](#sec_policygradient) |
| REINFORCE with baselines, RLOO | the same gradient at lower variance | fresh trajectories from the current policy | [Section 14.8](#sec_baselines) |
| GRPO | group-normalized advantages, no value network | fresh groups per prompt, each reused for a few clipped steps | weights in [Section 14.8](#sec_baselines); machinery in [Section 15.8](21_chapter_deep-reinforcement-learning.md#sec_rl_sequences) |
| REINFORCE with a learned baseline, on networks | $\pi_\theta$ and $\hat{V}$ as networks | fresh trajectories from the current policy | [Section 14.9](#sec_deeprl) |
| actor-critic (A2C) | $\pi_\theta$ plus a bootstrapped critic | fresh, near-current trajectories | [Section 15.1](21_chapter_deep-reinforcement-learning.md#sec_actorcritic) |
| PPO | $\pi_\theta$ under a clipped probability ratio | one batch, reused for a few steps | [Section 15.2](21_chapter_deep-reinforcement-learning.md#sec_ppo) |
| KL-regularized policy optimization (the objective behind RLHF) | a policy tilted from a reference by reward | rollouts scored by a learned reward | [Section 15.3](21_chapter_deep-reinforcement-learning.md#sec_regularized); RLHF at scale is left to the Language Models part, which takes it up in more depth |
| DQN, Double DQN | $Q$ as a network | a replay buffer of stale experience | [Section 15.4](21_chapter_deep-reinforcement-learning.md#sec_dqn) |
| Rainbow | DQN plus its measured components | a replay buffer | named in [Further Reading](21_chapter_deep-reinforcement-learning.md#sec_deep_rl-further-reading) |
| DDPG, TD3 | a critic, and a deterministic actor trained to maximize it | a replay buffer (off-policy) | named in [Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac) |
| SAC | twin soft critics, and a stochastic squashed actor maximizing reward plus entropy | a replay buffer (off-policy) | [Section 15.5](21_chapter_deep-reinforcement-learning.md#sec_sac) |
| model-predictive control in a learned model; search distilled into the policy | a model of the dynamics and reward fitted by regression, and plans searched in it | the agent's own stored experience, refit into the model | [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) |
| Dyna, MBPO | the same model, used to imagine extra transitions for an off-policy learner | a replay buffer plus model rollouts | named in [Section 15.6](21_chapter_deep-reinforcement-learning.md#sec_model_based) |
| offline Q-learning with pessimism, CQL | $Q$ penalized where the data is thin | a fixed logged dataset, no interaction at all | [Section 15.7](21_chapter_deep-reinforcement-learning.md#sec_offline) |
| Decision Transformer | a return-conditioned sequence model | a fixed logged dataset | named in [Section 15.7](21_chapter_deep-reinforcement-learning.md#sec_offline) |
| MuZero, Dreamer | a learned model of the environment, to plan or imagine in | its own interaction, replayed through the model | named in [Further Reading](21_chapter_deep-reinforcement-learning.md#sec_deep_rl-further-reading) |
| DPO | the regularized optimum directly from preferences | a fixed preference dataset | [Section 15.8](21_chapter_deep-reinforcement-learning.md#sec_rl_sequences); preference optimization at scale is left to the Language Models part, which takes it up in more depth |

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
       $T \in \{20, 100, 200, 500\}$. Conclude that the undiscounted
       return and the discounted return rank episodes identically. By what
       factor does each grow when an episode lengthens from 200 to 500 steps?
    1. Without the time-limit correction, compute the reward-to-go
       $\hat{G}_t$ at $t \in \{0, 400, 450, 490\}$ of an episode that reaches
       the limit. The value network sees only the state, and the states late
       in a successful episode resemble those early in it. Which sign do the
       weights of the last steps of a successful episode tend to have, and
       what does the policy update do to the actions taken at those steps?
    1. `train_reinforce` adds `batch.truncation_bootstrap(gamma, ac.value_np)`
       to these targets. Suppose that $\hat{V}$ predicts $1/(1 - \gamma)$ at
       every state with the pole up. Show that the target $y_t$ of every step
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
       $Q''$. Show that $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$, using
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
   the threshold reward $Q(a) = 1$ for $a > 1$ and $Q(a) = 0$ otherwise.
    1. Compute the exact gradient $\nabla_\mu \mathbb{E}[Q(a)]$. What does the
       pathwise estimator return for every sample? Which step of the
       derivation of the second equality fails?
    1. Replace `Q` in that computation by the smooth step
       $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ for
       $k \in \{1, 10, 100, 1000\}$, and record the mean and the variance of
       `g_score` and of `g_path`. The samples are single precision, so for
       $k \geq 100$ the factor $e^{-k(a - 1)}$ overflows at the smallest
       samples and the derivative of the formula as written is NaN there;
       implement $Q_k$ with a numerically stable sigmoid. Plot both variances
       against $k$. Which estimator has the lower variance at large $k$?
       Explain how the variance of `g_path` depends on $k$ through the
       height and the width of $Q_k'$, and how the variance of `g_score`
       depends on $k$ through $Q_k$.
    1. Pendulum clips each sampled torque to $[-2, 2]$. What does a pathwise
       estimate through the clipped torque return at samples outside this
       interval? Why does the score-function estimate of problem
       [Gaussian score](#ex_deep-rl-gaussian-score)c not lose these samples?

1. <a id="ex_deep-rl-surrogate-value" name="ex_deep-rl-surrogate-value"></a>**Surrogate loss value.** `policy_step` evaluates the surrogate
   [Eq. 14.9.2](#eq_pg_surrogate_loss) on the batch that the current policy has
   just collected. The weights from `d2l.standardize` have mean $0$ and
   standard deviation $1$ over the $N$ steps of the batch.
    1. Show that $L(\theta) = -s\, c$, where $s$ is the standard deviation
       of $\log \pi_\theta(a_t \mid s_t)$ over the batch and $c$ is the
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
   $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$, where $\hat{m}_t$ and
   $\hat{v}_t$ are bias-corrected moving averages of the gradient $g_t$ and
   of $g_t^2$ with decay rates $\beta_1 = 0.9$ and $\beta_2 = 0.999$.
    1. Show that for $\epsilon_0 = 0$, multiplying every gradient by the same
       constant $c > 0$ leaves every Adam step unchanged.
    1. Show that

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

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
       $b = -c$. With the score $a/\sigma^2$ in the formula for $b^*$ of
       exercise [Optimal constant baseline](#ex_baselines-optimal-constant-baseline) of
       [Section 14.8](#sec_baselines), show that $b^* = -(1 + 3\sigma^2)$ and that
       the smallest score-function variance is $6\sigma^2 + 8$. Check the
       printed variance for $c = 10$ against your formula.
    1. Let $\sigma \to 0$. How do the two variances behave, with and without
       the optimal baseline? Explain the limit $8$ of the score-function
       variance through the Taylor expansion of $Q$ around $\mu$. Which of
       the two estimators remains usable for a deterministic actor?

1. <a id="ex_deep-rl-tangent-kernel" name="ex_deep-rl-tangent-kernel"></a>[code] **Tangent kernel.** ● The measurement of `dV` raises $\hat{V}$
   at one probe state with one plain SGD step of `fit_value`. Write $w$ for
   the parameters of the value network and

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   for its tangent kernel, as in [Eq. 14.9.1](#eq_deeprl_kernel).
    1. Show that one gradient step of size $\eta$ on
       $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ changes the estimate at $s$
       by $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$.
       `fit_value` minimizes $\big(y - \hat{V}(s_0)\big)^2$ instead; how does
       the prediction change?
    1. For a freshly constructed `net_probe`, compute the gradients
       $\nabla_w \hat{V}$ at the 256 probe states `S`
       and the kernel values $k(s_0, s)$ for $s_0$ = `S[0]`. Take one plain
       gradient step with $\eta = 10^{-3}$ toward $y = \hat{V}(s_0) + 1$,
       without Adam, and compare the measured change at every probe with the
       prediction.
    1. Plot $k(s_0, s) / k(s_0, s_0)$ against the distance
       $\|s - s_0\|$. How many probes have a negative kernel value, and how
       does that count compare with the number of probes that the cell
       reported moving down?
    1. A CartPole policy that balances well collects batches of mostly
       near-vertical states. Use the kernel to explain how fitting such a
       batch changes the value estimate and the policy at large pole angles
       that the batch never contains. Why can that change make the policy
       worse at those angles?

[Discussions](https://d2l.discourse.group/t/36800)
