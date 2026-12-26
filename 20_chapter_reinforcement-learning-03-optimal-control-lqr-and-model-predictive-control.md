# Reinforcement Learning — Part 3 of 4

Part 3 of 4 of [Reinforcement Learning](20_chapter_reinforcement-learning.md).

## Optimal Control, LQR, and Model Predictive Control <a id="sec_optimal_control" name="sec_optimal_control"></a>

Dynamic programming ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)) solved the slippery lake by sweeping a table of sixteen state values until Bellman's optimality equation held at every cell, and every method since, from Q-learning to behavior cloning, has kept one table row per state. What happens when the state is a continuous vector $\mathbf{x}\_t \in \mathbb{R}^d$ of positions, angles, and velocities, as in the vehicle of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp), and the action is a continuous control $\mathbf{u}\_t \in \mathbb{R}^m$ that acts through known dynamics $\mathbf{x}\_{t+1} = f(\mathbf{x}\_t, \mathbf{u}\_t)$? Grids do not scale: partitioning each of $d$ coordinates into $100$ bins produces $100^d$ cells, Bellman's *curse of dimensionality* (BellmanDPBook).

Control theory solved this problem in continuous state and action spaces long before deep reinforcement learning, starting from an algebraic observation due to Kalman (1960). When the transition dynamics are linear in the state and control, and the one-step cost is quadratic in both, Bellman's backward dynamic programming preserves the quadratic form of the value function at every step. Instead of a table of $100^d$ entries, the exact value function $V\_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}\_t \mathbf{x}$ is parameterized by a symmetric $d \times d$ matrix $\mathbf{P}\_t$ with $d(d+1)/2$ independent numbers. The Bellman backup reduces to the *Riccati recursion*, and the optimal policy is a linear state-feedback law $\mathbf{u}\_t^\ast = -\mathbf{K}\_t \mathbf{x}\_t$: the *Linear-Quadratic Regulator* (LQR) (Kalman, 1960; Anderson & Moore, 2007).

Most physical systems are nonlinear, and actuators saturate. Two ideas extend LQR to nonlinear continuous control and form the backbone of modern trajectory optimization and robotics (Tedrake, 2023; Bertsekas, 2025). First, *iterative LQR* (iLQR) (Li & Todorov, 2004) repeatedly linearizes the nonlinear dynamics and quadratizes the cost around a candidate trajectory, solving a time-varying LQR problem in the backward pass to improve the trajectory in the forward pass. Second, *Model Predictive Control* (MPC) (Rawlings et al., 2017) turns finite-horizon trajectory optimization into a closed-loop policy: at every step $t$, it re-solves the control problem over a receding lookahead horizon from the current measured state $\mathbf{x}\_t$, applies only the first control $\mathbf{u}\_{t|t}^\ast$, and re-plans at step $t+1$. This section develops LQR, iLQR, and receding-horizon MPC, showing where local linear feedback suffices, where nonlinear energy pumping is required, and how MPC sets the stage for planning with learned neural dynamics in [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based).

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

In control notation, a continuous state is written $\mathbf{x}\_t \in \mathbb{R}^d$ and an action (or control input) is written $\mathbf{u}\_t \in \mathbb{R}^m$. Whereas reinforcement learning maximizes a reward $r(\mathbf{x}\_t, \mathbf{u}\_t)$, optimal control minimizes a stage cost $c(\mathbf{x}\_t, \mathbf{u}\_t) = -r(\mathbf{x}\_t, \mathbf{u}\_t)$. A discrete-time linear system evolves as

$$\mathbf{x}\_{t+1} = \mathbf{A}\mathbf{x}\_t + \mathbf{B}\mathbf{u}\_t,$$

<p align="right">(14.6.1)</p>

<a id="eq_lqr_dynamics" name="eq_lqr_dynamics"></a>

where $\mathbf{A} \in \mathbb{R}^{d \times d}$ is the state-transition matrix and $\mathbf{B} \in \mathbb{R}^{d \times m}$ is the control-input matrix (the discrete-time counterpart of the linear ODEs in [Section 38.1](35_chapter_mdl-dynamics-01-notation.md#sec_mdl-odes-solvers)). The target state is the origin $\mathbf{x} = \mathbf{0}$. Over a finite horizon of $H$ steps, we minimize the total quadratic cost

$$J(\mathbf{x}\_0, \mathbf{u}\_{0:H-1}) = \sum\_{t=0}^{H-1} \big(\mathbf{x}\_t^\top \mathbf{Q}\mathbf{x}\_t + \mathbf{u}\_t^\top \mathbf{R}\mathbf{u}\_t\big) + \mathbf{x}\_H^\top \mathbf{Q}\_H \mathbf{x}\_H,$$

<p align="right">(14.6.2)</p>

<a id="eq_lqr_cost" name="eq_lqr_cost"></a>

where $\mathbf{Q} \succeq \mathbf{0}$ and $\mathbf{Q}\_H \succeq \mathbf{0}$ are symmetric positive-semidefinite $d \times d$ state-cost matrices, and $\mathbf{R} \succ \mathbf{0}$ is a symmetric positive-definite $m \times m$ control-cost matrix. Requiring $\mathbf{R} \succ \mathbf{0}$ ensures that large control efforts always carry a positive penalty, so the one-step minimization over $\mathbf{u}\_t$ has a unique finite solution.

#### Exact Continuous Dynamic Programming and the Riccati Recursion <a id="exact-continuous-dynamic-programming-and-the-riccati-recursion" name="exact-continuous-dynamic-programming-and-the-riccati-recursion"></a>

Let $V\_t(\mathbf{x})$ be the optimal cost-to-go from state $\mathbf{x}$ at step $t \in \\{0, \ldots, H\\}$. At the terminal step $t = H$, no control remains and $V\_H(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}\_H \mathbf{x}$ with $\mathbf{P}\_H = \mathbf{Q}\_H$. Moving backward from $t+1$ to $t$, the finite-horizon form of Bellman's optimality equation ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)) states that

$$V\_t(\mathbf{x}) = \min\_{\mathbf{u} \in \mathbb{R}^m} \Bigl\lbrace  \mathbf{x}^\top \mathbf{Q}\mathbf{x} + \mathbf{u}^\top \mathbf{R}\mathbf{u} + V\_{t+1}(\mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}) \Bigr\rbrace .$$

<p align="right">(14.6.3)</p>

<a id="eq_lqr_bellman" name="eq_lqr_bellman"></a>

Suppose by backward induction that $V\_{t+1}(\mathbf{x}') = {\mathbf{x}'}^\top \mathbf{P}\_{t+1} \mathbf{x}'$ for a symmetric positive-semidefinite matrix $\mathbf{P}\_{t+1} \succeq \mathbf{0}$. Substituting $\mathbf{x}' = \mathbf{A}\mathbf{x} + \mathbf{B}\mathbf{u}$ expands the bracketed action-value function $Q\_t(\mathbf{x}, \mathbf{u})$ into a strictly convex quadratic in $\mathbf{u}$:

$$
\begin{aligned}
Q\_t(\mathbf{x}, \mathbf{u}) &= \mathbf{x}^\top(\mathbf{Q} + \mathbf{A}^\top \mathbf{P}\_{t+1}\mathbf{A})\mathbf{x} + 2\mathbf{u}^\top \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{A}\mathbf{x} \\
&\quad + \mathbf{u}^\top(\mathbf{R} + \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{B})\mathbf{u}.
\end{aligned}
$$

Setting the gradient with respect to $\mathbf{u}$ to zero,

$$\nabla\_{\mathbf{u}} Q\_t(\mathbf{x}, \mathbf{u}) = 2(\mathbf{R} + \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{B})\mathbf{u} + 2\mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{A}\mathbf{x} = \mathbf{0},$$

yields the unique optimal control in closed form:

$$\mathbf{u}\_t^\ast = -\mathbf{K}\_t \mathbf{x}\_t, \qquad \mathbf{K}\_t = (\mathbf{R} + \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{B})^{-1} \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{A}.$$

<p align="right">(14.6.4)</p>

<a id="eq_lqr_gain" name="eq_lqr_gain"></a>

Substituting $\mathbf{u} = -\mathbf{K}\_t \mathbf{x}$ back into $Q\_t(\mathbf{x}, \mathbf{u})$ confirms that $V\_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}\_t \mathbf{x}$ remains purely quadratic, where $\mathbf{P}\_t$ obeys the backward *discrete-time Riccati recursion*:

$$
\begin{aligned}
\mathbf{P}\_t &= \mathbf{Q} + \mathbf{A}^\top \mathbf{P}\_{t+1}\mathbf{A} \\
&\quad - \mathbf{A}^\top \mathbf{P}\_{t+1}\mathbf{B}(\mathbf{R} + \mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{B})^{-1}\mathbf{B}^\top \mathbf{P}\_{t+1}\mathbf{A}.
\end{aligned}
$$

<p align="right">(14.6.5)</p>

<a id="eq_riccati_recursion" name="eq_riccati_recursion"></a>

The recursion runs backward once, from $\mathbf{P}\_H = \mathbf{Q}\_H$, and needs no state to do so. Running the system is then cheap: at each step the controller measures $\mathbf{x}\_t$ and multiplies it by a stored gain, as Figure: LQR in closed loop shows.

![LQR in closed loop. The controller multiplies the measured state $\mathbf{x}\_t$ by the gain $-\mathbf{K}\_t$, the system (the *plant*, in control terms) responds with the next state, and that state is measured in turn. All gains are computed by the backward Riccati recursion before the loop starts.](img/mdl-rl-lqr-loop.svg)

<a id="fig_rl_lqr_loop" name="fig_rl_lqr_loop"></a>

Three properties of [Eq. 14.6.4](#eq_lqr_gain) and [Eq. 14.6.5](#eq_riccati_recursion) deserve emphasis:

1. **No curse of dimensionality:** Each Bellman backup replaces a minimization over an infinite action space $\mathbb{R}^m$ and all states $\mathbb{R}^d$ by $O(d^3 + m^3)$ matrix operations on $\mathbf{P}\_{t+1}$.
2. **Linear feedback gain:** The optimal policy $\pi\_t^\ast(\mathbf{x}) = -\mathbf{K}\_t \mathbf{x}$ is linear in the state, and the gain matrix $\mathbf{K}\_t \in \mathbb{R}^{m \times d}$ depends only on $(\mathbf{A}, \mathbf{B}, \mathbf{Q}, \mathbf{R})$, not on the initial state $\mathbf{x}\_0$.
3. **Certainty equivalence:** Even if zero-mean independent noise $\mathbf{w}\_t$ with covariance $\boldsymbol{\Sigma}$ is added to the transition ($\mathbf{x}\_{t+1} = \mathbf{A}\mathbf{x}\_t + \mathbf{B}\mathbf{u}\_t + \mathbf{w}\_t$), the cross term $\mathbb{E}[\mathbf{w}\_t^\top \mathbf{P}\_{t+1}(\mathbf{A}\mathbf{x}\_t + \mathbf{B}\mathbf{u}\_t)]$ vanishes, adding only the constant $\textrm{tr}(\mathbf{P}\_{t+1}\boldsymbol{\Sigma})$ to the value function while leaving the optimal feedback matrix $\mathbf{K}\_t$ unchanged (exercise [Certainty equivalence under additive Gaussian noise](#ex_optimal-control-certainty-equivalence)).

As the horizon $H \to \infty$ (under standard controllability and observability conditions), $\mathbf{P}\_t$ converges to a stationary solution $\mathbf{P}\_\infty$ of the *Discrete Algebraic Riccati Equation* (DARE), and the time-invariant controller $\mathbf{u}\_t = -\mathbf{K}\_\infty \mathbf{x}\_t$ stabilizes the closed-loop dynamics $\mathbf{x}\_{t+1} = (\mathbf{A} - \mathbf{B}\mathbf{K}\_\infty)\mathbf{x}\_t$ so that every eigenvalue of $\mathbf{A} - \mathbf{B}\mathbf{K}\_\infty$ lies strictly inside the unit circle, $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}\_\infty) \lt  1$.

#### The Double Integrator <a id="the-double-integrator" name="the-double-integrator"></a>

We test `riccati_lqr` on the vehicle from the state-augmentation example of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp): a unit mass moving along a line with state $\mathbf{x}\_t = (p\_t, v\_t)^\top$ (position and velocity), control $u\_t$ (acceleration), and time step $\Delta t = 0.1$. By Newton's laws, $p\_{t+1} = p\_t + v\_t \Delta t + \frac{1}{2} u\_t \Delta t^2$ and $v\_{t+1} = v\_t + u\_t \Delta t$. We penalize position and velocity deviations with $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ and sweep the control-effort weight $r\_u \in \\{0.01, 0.10, 1.00\\}$ in $\mathbf{R} = [r\_u]$:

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

We can also plot the closed-loop position trajectories $p\_t$ starting from $\mathbf{x}\_0 = (1, 0)^\top$ under the three control-effort penalties:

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

Look at the two components of the stationary feedback law $u\_t^\ast = -k\_p p\_t - k\_v v\_t$: dynamic programming has automatically derived a *proportional-derivative* (PD) controller, pushing back against the position error $p\_t$ with gain $k\_p$ and damping the velocity $v\_t$ with gain $k\_v$. When control effort is cheap ($R = 0.01$), LQR chooses aggressive gains $\mathbf{K}\_\infty = [7.613, 4.585]$ that contract the state norm at rate $\rho(\mathbf{A} - \mathbf{B}\mathbf{K}\_\infty) = 0.761$ per step; when control effort is expensive ($R = 1.00$), it uses gentle accelerations $\mathbf{K}\_\infty = [0.930, 1.395]$ with contraction rate $\rho = 0.930$ and a higher cumulative cost $V\_0(\mathbf{x}\_0) = \mathbf{x}\_0^\top \mathbf{P}\_\infty \mathbf{x}\_0$ ($P\_{00} = 15.00$ vs. $6.02$).

### Linearizing a Nonlinear System Around an Equilibrium <a id="linearizing-a-nonlinear-system-around-an-equilibrium" name="linearizing-a-nonlinear-system-around-an-equilibrium"></a>

#### Analytical Linearization of `Pendulum-v1` <a id="analytical-linearization-of-pendulum-v1" name="analytical-linearization-of-pendulum-v1"></a>

Now consider a physical benchmark that will accompany us through the rest of this chapter and [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl): the inverted pendulum (`Pendulum-v1`). A rigid rod of mass $m = 1$ and length $l = 1$ is pivoted at one end under gravity $g = 10$ and driven by a bounded motor torque $u\_t \in [-2, 2]$. Its continuous state is $\mathbf{x}\_t = (\vartheta\_t, \dot\vartheta\_t)^\top$, where $\vartheta\_t$ is the angle measured from the upright vertical ($\vartheta = 0$ upright, $\vartheta = \pi$ hanging straight down) and $\dot\vartheta\_t \in [-8, 8]$ is the angular velocity. Because the peak gravitational torque at the horizontal ($\vartheta = \pi/2$) is $mgl/2 = 5 \gt  2$, the motor is *underactuated*: it cannot lift the rod directly from the bottom to the top in a single push. Over one simulator step of $\Delta t = 0.05\text{ s}$, the semi-implicit Euler transition $\mathbf{x}\_{t+1} = f(\mathbf{x}\_t, u\_t)$ is

$$
\begin{aligned}
\dot\vartheta\_{t+1} &= \dot\vartheta\_t + \Big(\frac{3g}{2l}\sin\vartheta\_t + \frac{3}{ml^2}u\_t\Big)\Delta t, \\
\vartheta\_{t+1} &= \vartheta\_t + \dot\vartheta\_{t+1}\Delta t,
\end{aligned}
$$

<p align="right">(14.6.6)</p>

<a id="eq_pendulum_discrete" name="eq_pendulum_discrete"></a>

with angular velocity clipped to $[-8, 8]$. Each step incurs the quadratic stage cost $c(\vartheta\_t, \dot\vartheta\_t, u\_t) = \vartheta\_t^2 + 0.1\\,\dot\vartheta\_t^2 + 0.001\\,u\_t^2$ (with $\vartheta\_t$ wrapped to $[-\pi, \pi]$, corresponding to $\mathbf{Q} = \textrm{diag}(1.0, 0.1)$ and $\mathbf{R} = [[0.001]]$), or equivalently emits the reward $r\_t = -c(\vartheta\_t, \dot\vartheta\_t, u\_t)$. Standard benchmark episodes run for $200$ steps ($10\text{ s}$): an uncontrolled pendulum scores around $-1{,}200$ to $-1{,}500$, whereas a controller that swings the rod up and balances it upright averages about $-200$ or better over the benchmark's random starting states. Here we plan directly with the known equations of motion [Eq. 14.6.6](#eq_pendulum_discrete); [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl), [Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac), and [Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based) will return to this exact pendulum benchmark when the agent must act or learn a dynamics model without knowing the physics.

The upright posture $\mathbf{x}^\ast = (0, 0)^\top$ with zero torque $u^\ast = 0$ is a fixed point, $f(\mathbf{x}^\ast, u^\ast) = \mathbf{x}^\ast$. Near any reference pair $(\bar{\mathbf{x}}, \bar{u})$, a first-order Taylor expansion approximates the nonlinear transition by a local linear model in the deviations $\delta\mathbf{x}\_t = \mathbf{x}\_t - \bar{\mathbf{x}}$ and $\delta u\_t = u\_t - \bar{u}$:

$$
\begin{aligned}
f(\mathbf{x}\_t, u\_t) - f(\bar{\mathbf{x}}, \bar{u}) &\approx \mathbf{A}(\bar{\mathbf{x}}, \bar{u})\\,\delta\mathbf{x}\_t + \mathbf{B}(\bar{\mathbf{x}}, \bar{u})\\,\delta u\_t, \\
\mathbf{A} &= \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}, \bar{u}), \qquad \mathbf{B} = \frac{\partial f}{\partial u}(\bar{\mathbf{x}}, \bar{u}).
\end{aligned}
$$

<p align="right">(14.6.7)</p>

<a id="eq_local_linearization" name="eq_local_linearization"></a>

Differentiating [Eq. 14.6.6](#eq_pendulum_discrete) with respect to $(\vartheta\_t, \dot\vartheta\_t)$ and $u\_t$ yields $\partial\dot\vartheta\_{t+1}/\partial\vartheta\_t = \frac{3g}{2l}\cos(\vartheta\_t)\Delta t$ and $\partial\dot\vartheta\_{t+1}/\partial u\_t = \frac{3}{ml^2}\Delta t$:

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

At the upright fixed point, the open-loop Jacobian $\mathbf{A}$ has an unstable eigenvalue $\lambda\_1 = 1.2133 \gt  1$: any small tilt grows exponentially at over $21\\%$ per step, as seen in the phase portrait of [Section 38.1](35_chapter_mdl-dynamics-01-notation.md#sec_mdl-odes-solvers). Solving the Riccati recursion with `Pendulum-v1`'s cost matrices $\mathbf{Q} = \textrm{diag}(1, 0.1)$ and $\mathbf{R} = [[0.001]]$ produces the feedback gain $\mathbf{K}\_\infty = [19.693, 5.263]$, which pulls both closed-loop eigenvalues inside the unit circle ($\lambda\_1 = 0.8537, \lambda\_2 = 0.2467$).

#### Torque Saturation and the Basin of Attraction <a id="torque-saturation-and-the-basin-of-attraction" name="torque-saturation-and-the-basin-of-attraction"></a>

How far from the top can this linear controller catch the pendulum when the motor torque is clipped to $[-2, 2]$? The gravitational torque pulling the pendulum down is $\frac{1}{2}mgl\sin\vartheta = 5\sin\vartheta$, whereas the motor supplies at most $|u| = 2$. Once $|\vartheta| \gt  \arcsin(2/5) \approx 0.412\text{ rad}$ ($23.6^\circ$), gravity exceeds the peak holding torque of the motor. We test the clipped LQR policy $u\_t = \textrm{clip}(-\mathbf{K}\_\infty \mathbf{x}\_t, -2, 2)$ on the full nonlinear pendulum from five starting angles $\vartheta\_0$ at rest:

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

Inside the static holding threshold ($\vartheta\_0 = 0.20$ and $0.40\text{ rad}$), linear LQR drives the pendulum straight to upright ($\vartheta\_{200} = 0.000$) with near-zero cost (returns $-0.32$ and $-2.97$). Just outside that threshold ($\vartheta\_0 = 0.50\text{ rad}$), full negative torque $u = -2$ cannot arrest the fall, and the rod is still swinging through the bottom after 200 steps (return $-770.94$). Beyond the threshold the outcome is no longer monotone in $\vartheta\_0$. From $0.60\text{ rad}$ the rod falls just the same, but after a few more swings it happens to come up slowly enough for the clipped controller to catch it (return $-546.37$). This is luck, not control. From the bottom ($\vartheta\_0 = \pi$) the linear controller earns $-1471.86$ and never reaches the top. Because the motor is underactuated ($u\_{\max} = 2 \lt  5$), swinging up from $\vartheta\_0 = \pi$ requires *energy pumping*: pushing in one direction, reversing torque as the pendulum swings back through the bottom to build kinetic and potential energy, and only switching to upright stabilization once the rod climbs into the top catch basin.

### Nonlinear Trajectory Optimization via Iterative LQR <a id="nonlinear-trajectory-optimization-via-iterative-lqr" name="nonlinear-trajectory-optimization-via-iterative-lqr"></a>

#### Linearizing Along a Trajectory <a id="linearizing-along-a-trajectory" name="linearizing-along-a-trajectory"></a>

A single linearization at $(\mathbf{0}, 0)$ knows nothing about the nonlinear sin $(\vartheta)$ curvature along a swing from $\vartheta\_0 = \pi$. *Iterative Linear-Quadratic Regulation* (iLQR) (Li & Todorov, 2004), a Gauss–Newton variant of Differential Dynamic Programming (Mayne, 1966), instead linearizes around an entire nominal trajectory.

To enforce the torque bound $u\_t \in [-2, 2]$ smoothly without hard-clipping kinks, we parameterize $u\_t = 2\tanh(v\_t)$ via an unconstrained control variable $v\_t \in \mathbb{R}$. Given any nominal control sequence $\bar{v}\_{0:H-1}$ and its forward rollout $\bar{\mathbf{x}}\_{0:H}$ under the true nonlinear dynamics $\mathbf{x}\_{t+1} = f(\mathbf{x}\_t, v\_t)$ (without the velocity clip, which the swing-up below never reaches), each iteration of iLQR performs two passes:

1. **Backward Riccati pass along $(\bar{\mathbf{x}}\_{0:H}, \bar{v}\_{0:H-1})$:** At each step $t = H-1, \ldots, 0$, compute the local Jacobians $\mathbf{A}\_t = \frac{\partial f}{\partial \mathbf{x}}(\bar{\mathbf{x}}\_t, \bar{v}\_t)$ and $\mathbf{B}\_t = \frac{\partial f}{\partial v}(\bar{\mathbf{x}}\_t, \bar{v}\_t)$, and form a second-order Taylor approximation of the action-value perturbation $\delta Q\_t(\delta\mathbf{x}\_t, \delta v\_t)$ from the stage cost gradients $(\boldsymbol{\ell}\_{\mathbf{x},t}, \ell\_{v,t})$, Hessians $(\mathbf{L}\_{\mathbf{x}\mathbf{x},t}, \ell\_{vv,t})$, and the next step's value gradient $\mathbf{v}\_{\mathbf{x},t+1}$ and Hessian $\mathbf{V}\_{\mathbf{x}\mathbf{x},t+1}$:

   $\displaystyle \matrix{ \mathbf{q}\_{\mathbf{x},t} &= \boldsymbol{\ell}\_{\mathbf{x},t} + \mathbf{A}\_t^\top \mathbf{v}\_{\mathbf{x},t+1}, \qquad q\_{v,t} = \ell\_{v,t} + \mathbf{B}\_t^\top \mathbf{v}\_{\mathbf{x},t+1}, \\\\ \mathbf{Q}\_{\mathbf{x}\mathbf{x},t} &= \mathbf{L}\_{\mathbf{x}\mathbf{x},t} + \mathbf{A}\_t^\top \mathbf{V}\_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}\_t, \qquad \mathbf{q}\_{v\mathbf{x},t} = \mathbf{B}\_t^\top \mathbf{V}\_{\mathbf{x}\mathbf{x},t+1}\mathbf{A}\_t, \\\\ q\_{vv,t} &= \ell\_{vv,t} + \mu + \mathbf{B}\_t^\top \mathbf{V}\_{\mathbf{x}\mathbf{x},t+1}\mathbf{B}\_t, }$

   where $\mu \gt  0$ is a Levenberg–Marquardt damping term. Minimizing over $\delta v\_t$ gives an open-loop feedforward step $k\_t = -q\_{v,t}/q\_{vv,t}$ and a local linear feedback gain $\mathbf{K}\_t = -\mathbf{q}\_{v\mathbf{x},t}/q\_{vv,t}$.
2. **Forward rollout with backtracking line search:** Because the linear model is only accurate near $(\bar{\mathbf{x}}\_t, \bar{v}\_t)$, we roll out the *true nonlinear dynamics* with step size $\alpha \in \\{1, 1/2, 1/4, \ldots\\}$,

   $\displaystyle \matrix{ v\_t^{\textrm{new}} &= \bar{v}\_t + \alpha\\, k\_t + \mathbf{K}\_t(\mathbf{x}\_t^{\textrm{new}} - \bar{\mathbf{x}}\_t), \\\\ \mathbf{x}\_{t+1}^{\textrm{new}} &= f(\mathbf{x}\_t^{\textrm{new}}, v\_t^{\textrm{new}}), }$

   <p align="right">(14.6.8)</p>

<a id="eq_ilqr_forward" name="eq_ilqr_forward"></a>

   and accept the first $\alpha$ that decreases the true nonlinear trajectory cost.

One design detail of the trajectory cost is instructive. To pump energy from $\vartheta\_0 = \pi$, the pendulum must first swing to $\vartheta \gt  \pi$ on the opposite side before whipping back toward $\vartheta = 0$. If we place a heavy quadratic penalty $\vartheta\_t^2$ on every early step $t$, a local gradient method refuses to swing away from $0$ because $\vartheta\_t^2$ increases during the back-swing. Weighting the state cost lightly during the swing phase ($q\_{\textrm{run}} = 0.02$ for $t \lt  H - 20$) and heavily during the final capture window ($q\_T = 100$ for $t \geq H - 20$) lets iLQR use the early steps to pump energy and the final steps to lock the rod at $(\vartheta, \dot\vartheta) = (0, 0)$:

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

- **Steps 0 to 10 (initial back-swing):** It pushes left ($u\_0 = -1.782$) to $\vartheta\_{10} = 2.652\text{ rad}$.
- **Steps 10 to 30 (energy pump):** It reverses torque ($u\_{10} = +0.965 \to u\_{20} = +1.681$), driving the pendulum through the bottom to $\vartheta\_{30} = 4.038\text{ rad}$ on the other side to store gravitational potential energy.
- **Steps 30 to 60 (whip and catch):** It reverses torque again ($u\_{30} = -1.807 \to u\_{40} = -1.832$), passing the bottom at up to $5.7\text{ rad/s}$ and still moving at $\dot\vartheta\_{40} = -4.440\text{ rad/s}$ as it climbs past the horizontal ($\vartheta\_{40} = 1.567\text{ rad}$) into the upright catch basin ($\vartheta\_{50} = 0.375\text{ rad}$) and brakes smoothly to rest at the top ($\vartheta\_{60} = 0.0009\text{ rad}$, $\vartheta\_{80} = 0.0001\text{ rad}$, $u\_{80} = 0.000$).

This plan is a local optimum, and we should not mistake it for the best swing-up. Each iLQR iteration improves the trajectory it was given, so the result depends on the initial control sequence. `ilqr_swingup` starts from a small push over the first 15 steps ($\bar{v}\_t = 0.2$) and nothing after, and with a fixed damping $\mu$. The push matters: started from $\bar{v} = 0$, the same 35 iterations do not bring the rod to rest at the top. The dependence on the initial guess returns below, where it decides whether a controller recovers from a knock.

### Receding-Horizon Model Predictive Control <a id="receding-horizon-model-predictive-control" name="receding-horizon-model-predictive-control"></a>

#### Open-Loop Plans, Local Feedback Tubes, and Online Re-Planning <a id="open-loop-plans-local-feedback-tubes-and-online-re-planning" name="open-loop-plans-local-feedback-tubes-and-online-re-planning"></a>

An optimal trajectory $(\bar{\mathbf{x}}\_{0:H}, \bar{u}\_{0:H-1})$ is not yet a robust controller. We can execute the plan in three ways:

1. **Open-loop execution:** Apply the precomputed sequence $\bar{u}\_t$ blind to the actual state $\mathbf{x}\_t$. Because the upright posture is an unstable saddle, even a small disturbance or numerical drift pushes the trajectory off course.
2. **Time-varying LQR (TV-LQR) tracking:** Use the local feedback matrices $\mathbf{K}\_t$ computed during the final backward pass of iLQR, applying $v\_t = \bar{v}\_t + \mathbf{K}\_t(\mathbf{x}\_t - \bar{\mathbf{x}}\_t)$. This surrounds the nominal trajectory with a local linear feedback tube at zero online planning cost, but fails if a strong knock pushes $\mathbf{x}\_t$ out of the tube into a region where a fresh swing-up pump is needed.
3. **Receding-horizon Model Predictive Control (MPC):** At every time step $t$, observe the true state $\mathbf{x}\_t$, re-solve the finite-horizon control problem over a lookahead window starting from $\mathbf{x}\_t$ (warm-started by shifting the previous step's plan by one step), apply *only the first control* $u\_{t|t}^\ast$, and repeat at $t+1$ (Rawlings et al., 2017).

Our `mpc_action` settles two details of the third scheme. The first is the length of the window. The shifted plan is one step shorter than the plan before it, so the window starts at the 80 steps of the nominal plan and shrinks with it. Once `H_min` $= 25$ steps are left, the plan is padded with zeros and the window recedes at that length. The second detail is what to do when the warm start fails. Because iLQR is a local method, a warm-started plan stays near the old trajectory even when that trajectory no longer leads to the top. If the re-optimized plan ends more than $0.2\text{ rad}$ from upright, `mpc_action` discards it and plans a fresh swing-up over `H_mpc` $= 60$ steps ($3\text{ s}$), from the initial push that `ilqr_swingup` uses by default.

We compare all three controllers over $T = 120$ steps from $\mathbf{x}\_0 = (\pi, 0)$ when an external angular-velocity impulse $\Delta\dot\vartheta \in \\{0.0, +0.5, +2.2\\}\text{ rad/s}$ strikes the pendulum at step $t = 45$, just as it climbs past the horizontal toward the upright catch basin:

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

Figure: Optimal control from local LQR to receding-horizon MPC places the three stages of this section side by side: the local LQR value contours and torque-saturation boundary around the upright equilibrium, the iLQR energy-pumping trajectory in the $(\vartheta, \dot\vartheta)$ phase plane, and the disturbance-rejection trajectories under the strong impulse $\Delta\dot\vartheta = +2.2\text{ rad/s}$ at $t = 45$.

![Optimal control from local LQR to receding-horizon MPC. (a) Upright LQR cost-to-go contours $V\_\infty(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}\_\infty\mathbf{x}$ and the static holding boundary $|\vartheta| \leq \arcsin(2/5) \approx 0.412\text{ rad}$ (dotted): starting from $\vartheta\_0 = 0.40\text{ rad}$ converges to the origin (blue), whereas $\vartheta\_0 = 0.50\text{ rad}$ saturates the motor torque $|u| \leq 2$ and falls away (orange dashed). (b) The 80-step iLQR swing-up trajectory in the $(\vartheta, \dot\vartheta)$ phase plane, pumping from $(\pi, 0)$ to $\vartheta\_{30} = 4.04\text{ rad}$ before whipping through the bottom to the upright equilibrium $(0, 0)$. (c) Wrapped angle $\vartheta\_t$ when an impulse $\Delta\dot\vartheta = +2.2\text{ rad/s}$ strikes at $t = 45$ ($2.25\text{ s}$, vertical dotted line): open-loop and TV-LQR fail, while receding-horizon MPC plans a new swing-up and returns to $\vartheta = 0$.](img/mdl-rl-optimal-control.svg)

<a id="fig_rl_optimal_control" name="fig_rl_optimal_control"></a>

The three disturbance levels on our pendulum benchmark separate the three controllers cleanly:

- **No disturbance ($\Delta\dot\vartheta = 0.0$):** All three swing the pendulum up, earning returns between $-332$ and $-334$ over the 120 steps. These lie below the $-200$ quoted for the benchmark, for two reasons. We start from the bottom, the worst state, whereas the benchmark averages over random starts. And iLQR minimizes its own trajectory cost, with a light state weight during the swing, not the pendulum reward that scores the return. Over the final 40 steps after $t=80$, open-loop begins to drift to $\vartheta\_{120} = +0.075\text{ rad}$ at the unstable saddle, while TV-LQR and MPC hold $\vartheta\_{120} = 0.000\text{ rad}$.
- **Moderate disturbance ($\Delta\dot\vartheta = +0.5\text{ rad/s}$):** Open-loop execution is knocked off its precomputed schedule, falls back down, and ends at $\vartheta\_{120} = -2.939\text{ rad}$ (return $-502.3$). Both TV-LQR ($\vartheta\_{120} = -0.001\text{ rad}$, return $-333.9$) and MPC ($\vartheta\_{120} = +0.000\text{ rad}$, return $-331.7$) absorb the push and lock the rod upright.
- **Strong disturbance ($\Delta\dot\vartheta = +2.2\text{ rad/s}$):** The knock arrests the upward climb and sends the pendulum falling back toward the bottom. TV-LQR's linear feedback around the old nominal trajectory saturates its torque and fails ($\vartheta\_{120} = +1.959\text{ rad}$, return $-797.9$), because recovering requires a new swing-up pump that does not exist in a linear neighborhood of the old trajectory. MPC restores the pendulum to the upright equilibrium ($\vartheta\_{120} = 0.000\text{ rad}$, return $-558.2$), and it owes this to the re-seed rule. At the step of the knock the warm-started plan misses the top, so `mpc_action` plans a fresh swing-up from the post-disturbance state and follows it from there. Re-planning from the warm start alone would not recover, because the warm-started plan stays near the old trajectory.

#### From Classical Control to Reinforcement Learning <a id="from-classical-control-to-reinforcement-learning" name="from-classical-control-to-reinforcement-learning"></a>

Table: The bridge between classical optimal control and reinforcement… summarizes the dictionary between classical optimal control and reinforcement learning, and shows how the upcoming sections of this chapter and [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl) relax each assumption of LQR and iLQR:

The bridge between classical optimal control and reinforcement learning.

<a id="tab_control_vs_rl" name="tab_control_vs_rl"></a>

| Concept | Classical Optimal Control | Reinforcement Learning |
|:--|:---|:---|
| Variables | state $\mathbf{x}\_t \in \mathbb{R}^d$, control $\mathbf{u}\_t \in \mathbb{R}^m$ | state $s\_t \in \mathcal{S}$, action $a\_t \in \mathcal{A}$ |
| Objective | minimize cumulative cost $\sum\_t c(\mathbf{x}\_t, \mathbf{u}\_t)$ | maximize expected discounted return $\mathbb{E}[\sum\_t \gamma^t r(s\_t, a\_t)]$ |
| Value function | cost-to-go $V\_t(\mathbf{x}) = \mathbf{x}^\top \mathbf{P}\_t \mathbf{x}$ (LQR) | state value $V^\pi(s)$ or action value $Q^\pi(s, a)$ |
| Bellman backup | Riccati recursion [Eq. 14.6.5](#eq_riccati_recursion) | Bellman expectation / optimality operator ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)) |
| Known nonlinear physics $f$ | gradient-based trajectory optimization (iLQR / DDP) + MPC | tree search or sampling-based MPC ([Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based)) |
| Unknown dynamics, learned $\hat{f}\_\phi$ | system identification + certainty-equivalent MPC | model-based RL with random shooting / CEM ([Section 15.6](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_model_based)) |
| Unknown dynamics, no model | model-free adaptive control | policy gradient ([Section 14.7](#sec_policygradient), [Section 14.9](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_deeprl)), PPO ([Section 15.2](21_chapter_deep-reinforcement-learning-01-actor-critic-methods-and-multi-step-returns.md#sec_ppo)), DQN ([Section 15.4](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_dqn)), SAC ([Section 15.5](21_chapter_deep-reinforcement-learning-02-deep-q-networks.md#sec_sac)) |

When the dynamics $f$ are unknown and must be acted on without fitting a transition model, we cannot compute the Jacobians $\mathbf{A}\_t = \partial f/\partial \mathbf{x}$ and $\mathbf{B}\_t = \partial f/\partial \mathbf{u}$ required by the backward Riccati pass. [Section 14.7](#sec_policygradient) shows how a stochastic policy $\pi\_\theta(a \mid s)$ bypasses these unknown derivatives by differentiating the log-probability of its own sampled actions instead.

### Summary <a id="summary-6" name="summary-6"></a>

For linear dynamics $\mathbf{x}\_{t+1} = \mathbf{A}\mathbf{x}\_t + \mathbf{B}\mathbf{u}\_t$ and quadratic costs $\mathbf{x}^\top\mathbf{Q}\mathbf{x} + \mathbf{u}^\top\mathbf{R}\mathbf{u}$, Bellman's backward dynamic programming has an exact closed-form solution in continuous space: the cost-to-go is quadratic, $V\_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}\_t\mathbf{x}$, where $\mathbf{P}\_t$ obeys the backward Riccati recursion, and the optimal policy is the linear feedback controller $\mathbf{u}\_t^\ast = -\mathbf{K}\_t\mathbf{x}\_t$ (LQR). Linearizing a nonlinear system around an unstable fixed point via its analytical Jacobians stabilizes states inside the actuator-limited catch basin, but fails outside it when underactuated swing-up pumping is needed. Iterative LQR (iLQR) repeatedly linearizes the dynamics and quadratizes the cost around a nominal trajectory, discovering multi-phase energy-pumping trajectories via backward Riccati passes and forward nonlinear rollouts. Executing an open-loop plan fails under disturbances, and time-varying LQR feedback around a fixed trajectory handles only small perturbations; receding-horizon Model Predictive Control (MPC) re-solves the finite-horizon problem from the current state at each step and recovers even when large disturbances force a completely new trajectory.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Completing the square in the Riccati backup.** Write $\mathbf{S}\_{t+1} = \mathbf{R} + \mathbf{B}^\top\mathbf{P}\_{t+1}\mathbf{B}$ and $\mathbf{K}\_t = \mathbf{S}\_{t+1}^{-1}\mathbf{B}^\top\mathbf{P}\_{t+1}\mathbf{A}$.
    1. Show by expanding the product that for every $\mathbf{x} \in \mathbb{R}^d$ and $\mathbf{u} \in \mathbb{R}^m$,

       $\displaystyle Q\_t(\mathbf{x}, \mathbf{u}) = \mathbf{x}^\top\mathbf{P}\_t\mathbf{x} + (\mathbf{u} + \mathbf{K}\_t\mathbf{x})^\top \mathbf{S}\_{t+1}(\mathbf{u} + \mathbf{K}\_t\mathbf{x}),$

       where $\mathbf{P}\_t$ is given by [Eq. 14.6.5](#eq_riccati_recursion).
    1. Use $\mathbf{R} \succ \mathbf{0}$ and $\mathbf{P}\_{t+1} \succeq \mathbf{0}$ to conclude that $\mathbf{S}\_{t+1} \succ \mathbf{0}$, that $\mathbf{u}\_t^\ast = -\mathbf{K}\_t\mathbf{x}$ is the unique global minimizer of $Q\_t(\mathbf{x}, \mathbf{u})$, and that $\mathbf{P}\_t \succeq \mathbf{0}$.
    1. Verify the Joseph stabilized form

       $\displaystyle \mathbf{P}\_t = \mathbf{Q} + \mathbf{K}\_t^\top\mathbf{R}\mathbf{K}\_t + (\mathbf{A} - \mathbf{B}\mathbf{K}\_t)^\top\mathbf{P}\_{t+1}(\mathbf{A} - \mathbf{B}\mathbf{K}\_t),$

       and explain why every term on the right-hand side is manifestly positive semidefinite even when $\mathbf{K}\_t$ is replaced by an arbitrary feedback matrix $\mathbf{K}$.

1. <a id="ex_optimal-control-certainty-equivalence" name="ex_optimal-control-certainty-equivalence"></a>**Certainty equivalence under additive Gaussian noise.** Suppose the linear dynamics [Eq. 14.6.1](#eq_lqr_dynamics) are perturbed by independent zero-mean noise vectors $\mathbf{w}\_0, \ldots, \mathbf{w}\_{H-1}$ with covariance $\mathbb{E}[\mathbf{w}\_t\mathbf{w}\_t^\top] = \boldsymbol{\Sigma}$, so that $\mathbf{x}\_{t+1} = \mathbf{A}\mathbf{x}\_t + \mathbf{B}\mathbf{u}\_t + \mathbf{w}\_t$.
    1. Prove by backward induction that the optimal cost-to-go is $V\_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}\_t\mathbf{x} + c\_t$, where $\mathbf{P}\_t$ obeys the exact same deterministic Riccati recursion [Eq. 14.6.5](#eq_riccati_recursion) and $c\_t = \sum\_{k=t+1}^{H} \textrm{tr}(\mathbf{P}\_k \boldsymbol{\Sigma})$.
    1. Conclude that the optimal feedback policy $\mathbf{u}\_t^\ast = -\mathbf{K}\_t\mathbf{x}\_t$ does not depend on the noise covariance $\boldsymbol{\Sigma}$. Where does this certainty-equivalence property break down if the noise is multiplicative, $\mathbf{x}\_{t+1} = (\mathbf{A} + \tilde{\mathbf{A}}\_t)\mathbf{x}\_t + (\mathbf{B} + \tilde{\mathbf{B}}\_t)\mathbf{u}\_t$?

1. [code] **Controllability and the infinite-horizon limit.** A linear system $(\mathbf{A}, \mathbf{B})$ with $d$ states is *controllable* if the controllability matrix $\mathcal{C} = [\mathbf{B}, \mathbf{A}\mathbf{B}, \ldots, \mathbf{A}^{d-1}\mathbf{B}]$ has full row rank $d$.
    1. Show that starting from $\mathbf{x}\_0 = \mathbf{0}$, the state reached after $d$ steps equals $\mathbf{x}\_d = \mathcal{C}\\,[\mathbf{u}\_{d-1}^\top, \mathbf{u}\_{d-2}^\top, \ldots, \mathbf{u}\_0^\top]^\top$, so full row rank of $\mathcal{C}$ is necessary and sufficient to reach every target state in $\mathbb{R}^d$ in $d$ steps.
    1. Compute $\textrm{rank}(\mathcal{C})$ and $\det(\mathcal{C})$ for the double integrator $(\mathbf{A}\_{\textrm{di}}, \mathbf{B}\_{\textrm{di}})$ and for the linearized upright pendulum $(\mathbf{A}\_p, \mathbf{B}\_p)$.
    1. Set $\mathbf{B}\_{\textrm{un}} = [0, 0]^\top$ on the first coordinate of a decoupled unstable system $\mathbf{A} = \textrm{diag}(1.2, 0.8), \mathbf{B} = [0, 1]^\top$, and run `riccati_lqr` for $H \in \\{10, 50, 100\\}$. Which entry of $\mathbf{P}\_0$ diverges as $H \to \infty$, and why?

1. [code] **Energy shaping vs. trajectory optimization.** Classical nonlinear control often swings a pendulum up by controlling its total mechanical energy $E(\vartheta, \dot\vartheta) = \frac{1}{6}ml^2\dot\vartheta^2 + \frac{1}{2}mgl\cos\vartheta$, which equals $E^\ast = \frac{1}{2}mgl = 5$ at the upright rest equilibrium $(\vartheta=0, \dot\vartheta=0)$ and $-5$ at the bottom $(\vartheta=\pi, \dot\vartheta=0)$ (Tedrake, 2023).
    1. Show that along continuous-time frictionless trajectories ($\ddot\vartheta = \frac{3g}{2l}\sin\vartheta + \frac{3}{ml^2}u$), the time rate of change of energy is $\dot E = u\dot\vartheta$, so applying torque $u = -k\_E (E - E^\ast)\dot\vartheta$ with $k\_E \gt  0$ drives $(E - E^\ast)^2$ monotonically downward whenever $\dot\vartheta \neq 0$.
    1. Implement a hybrid controller on `pendulum_step` that applies clipped energy pumping $u = \textrm{clip}(-k\_E (E - E^\ast)\dot\vartheta, -2, 2)$ (with a tiny initial kick $u\_0 = 2$) when $|\textrm{wrap}(\vartheta)| \gt  0.35$, and switches to the upright LQR controller $u = \textrm{clip}(-\mathbf{K}\_\infty \mathbf{x}, -2, 2)$ once $|\textrm{wrap}(\vartheta)| \leq 0.35$. Compare its 200-step return from $(\pi, 0)$ with iLQR's return.

1. [code] **Horizon length and terminal cost in MPC.** `mpc_action` re-optimizes the shifted plan over at least `H_min` $= 25$ steps and, when that plan misses the top, plans a fresh swing-up over `H_mpc` $= 60$ steps ($3\text{ s}$).
    1. Repeat the $\Delta\dot\vartheta = +2.2$ experiment of this section with `H_mpc` $\in \\{15, 25, 40, 60\\}$. For which horizons does MPC bring the pendulum back to the top? Compare them with the number of steps the nominal swing-up needs to reach the top, and explain why a short horizon traps the planner near the bottom.
    1. Replace the terminal cost matrix $q\_T \mathbf{Q}\_{\textrm{base}}$ in `ilqr_swingup` by the infinite-horizon DARE matrix $\mathbf{P}\_\infty$ computed by `riccati_lqr` at the upright equilibrium. Show that for initial states already within the upright basin ($|\vartheta\_0| \leq 0.35$), a receding-horizon LQR controller with terminal cost $\mathbf{x}\_H^\top \mathbf{P}\_\infty \mathbf{x}\_H$ produces the *exact* infinite-horizon optimal control $\mathbf{u}\_t^\ast = -\mathbf{K}\_\infty \mathbf{x}\_t$ even when the lookahead is a single step, $H = 1$.

1. **Pontryagin costates and value gradients.** Let $\mathbf{x}\_{t+1} = f(\mathbf{x}\_t, \mathbf{u}\_t)$ be a smooth deterministic system and $J = \sum\_{t=0}^{H-1} c(\mathbf{x}\_t, \mathbf{u}\_t) + c\_H(\mathbf{x}\_H)$. Introduce Lagrange multipliers (called *costates* or *adjoints*) $\boldsymbol{\lambda}\_1, \ldots, \boldsymbol{\lambda}\_H \in \mathbb{R}^d$ for the constraints $\mathbf{x}\_{t+1} - f(\mathbf{x}\_t, \mathbf{u}\_t) = \mathbf{0}$.
    1. Differentiate the Lagrangian $\mathcal{L} = J + \sum\_{t=0}^{H-1} \boldsymbol{\lambda}\_{t+1}^\top (f(\mathbf{x}\_t, \mathbf{u}\_t) - \mathbf{x}\_{t+1})$ with respect to $\mathbf{x}\_t$ and $\mathbf{u}\_t$ to derive the backward adjoint equation

       $\displaystyle \boldsymbol{\lambda}\_H = \nabla\_{\mathbf{x}} c\_H(\mathbf{x}\_H), \qquad \boldsymbol{\lambda}\_t = \nabla\_{\mathbf{x}} c(\mathbf{x}\_t, \mathbf{u}\_t) + \mathbf{A}\_t^\top \boldsymbol{\lambda}\_{t+1},$

       and the gradient $\nabla\_{\mathbf{u}\_t} J = \nabla\_{\mathbf{u}} c(\mathbf{x}\_t, \mathbf{u}\_t) + \mathbf{B}\_t^\top \boldsymbol{\lambda}\_{t+1}$ (Pontryagin et al., 1962).
    1. Compare the backward adjoint recursion with the first-order vectors $\mathbf{v}\_{\mathbf{x},t}$ and $q\_{v,t}$ in the backward pass of `ilqr_swingup` (and with backpropagation through time in [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)). What does iLQR's second-order Hessian recursion $\mathbf{V}\_{\mathbf{x}\mathbf{x},t}$ add beyond first-order backpropagation through time?

[Discussions](https://d2l.discourse.group/t/36887)

## Policy Gradient <a id="sec_policygradient" name="sec_policygradient"></a>

In [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) a policy learned from an expert, taking one ascent step on the log-probability of each demonstrated action with every action weighted by one. In [Section 14.6](#sec_optimal_control) a planner differentiated known transition equations $f(\mathbf{x}\_t, \mathbf{u}\_t)$ to compute backward Riccati gains. Now suppose there is neither an expert nor a known differentiable model of the environment—only the agent's own attempts and the reward each attempt earned. An obvious guess keeps the cloning update and changes the weights: push up the log-probability of every action the agent took, weighted by the return of the episode it belongs to, so that actions from episodes that paid off become more likely. Is this guess principled? How does the expected return change when the parameters $\theta$ of the policy move?

Ronald Williams answered this question in 1992 (Williams, 1992). The average of the guessed update is the gradient of the expected return, so the guess is stochastic gradient ascent, and he called the algorithm REINFORCE. The return of an episode depends on the environment's transition probabilities, which the agent does not know, yet the estimate needs only sampled episodes and the policy's own log-probabilities. Writing the policy down as a function $\pi\_\theta(a \mid s)$ also lifts a limit of the value tables of [Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning). Acting greedily on a table needs a maximum over a finite list of actions, whereas a parameterized policy can output a torque, or a distribution over a vocabulary of tokens. The same identity, applied to the next-token distribution of a language model, trains reasoning models from a single reward given to the finished answer.

We derive the estimator from the smallest problem with a policy gradient and run it on the verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp), where every gradient can be computed exactly, and on the lake. It is right on average, but it needs fresh episodes after every update, and a small batch leaves much noise.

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

`Policy.tabular` from [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation) stores one parameter $\theta\_{s,a}$, called a *preference*, for each state-action pair. A softmax over the actions turns the preferences at state $s$ into probabilities:

$$\pi\_\theta(a \mid s) = \frac{e^{\theta\_{s,a}}}{\sum\_{a'} e^{\theta\_{s,a'}}}.$$

<p align="right">(14.7.1)</p>

<a id="eq_softmax_policy" name="eq_softmax_policy"></a>

This is the softmax regression of [Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax) with a state index as its input, the same policy that behavior cloning fitted. The zero table gives the uniform policy. Unlike $Q(s,a)$, a preference is not an estimate of return; adding the same constant to every preference at a state leaves the policy unchanged.

#### The Score Function <a id="the-score-function" name="the-score-function"></a>

The softmax is easy to differentiate. Since $\log \pi\_\theta(a \mid s) = \theta\_{s,a} - \log \sum\_{a''} e^{\theta\_{s,a''}}$, the derivative with respect to the preference $\theta\_{s,a'}$ of any action $a'$ at the same state is

$$\frac{\partial \log \pi\_\theta(a \mid s)}{\partial \theta\_{s,a'}} = \mathbf{1}(a' = a) - \pi\_\theta(a' \mid s),$$

<p align="right">(14.7.2)</p>

<a id="eq_softmax_score" name="eq_softmax_score"></a>

and the derivative with respect to the preferences at every other state is zero. The vector $\nabla\_\theta\log\pi\_\theta(a\mid s)$ is called the *score function*. In words, increasing the log-probability of $a$ means raising its own preference and lowering every preference at $s$ in proportion to its probability. Writing $e\_a$ for the indicator vector of action $a$, the row of the score at $s$ is $e\_a - \pi\_\theta(\cdot \mid s)$. Its components sum to zero, so the score has no component along the one direction that leaves the policy unchanged, adding a constant to every preference at $s$. We check the formula against automatic differentiation of `Policy.log_prob` at a random table:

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

Take one state and two actions with preferences $\theta\_1$ and $\theta\_2$. Action 1 earns reward $1$ and action 2 earns $0$. Write $p = \pi\_\theta(1)$. The expected reward is $J(\theta) = p$, and by [Eq. 14.7.2](#eq_softmax_score) its derivative with respect to $\theta\_1$ is $p(1 - p)$. Suppose that we could not compute $p$ but could only try actions. The derivative can still be written as an average over the policy's own actions. Multiply and divide each term by $\pi\_\theta(a)$:

$$
\begin{aligned}
\frac{\partial J}{\partial \theta\_1} &= \sum\_a r(a)\\, \frac{\partial \pi\_\theta(a)}{\partial \theta\_1} = \sum\_a \pi\_\theta(a)\\, r(a)\\, \frac{\partial \log \pi\_\theta(a)}{\partial \theta\_1} \\
&= \mathbb{E}\_{a \sim \pi\_\theta}\Big[ r(a)\\, \frac{\partial \log \pi\_\theta(a)}{\partial \theta\_1} \Big].
\end{aligned}
$$

So one sampled action, its reward multiplied by its score, is an estimate of the derivative. With probability $p$ the sample is action 1, whose reward is $1$ and whose score is $1 - p$; with probability $1 - p$ the reward is zero and so is the estimate. The mean is $p(1 - p)$, the derivative itself. The second moment is $p(1-p)^2$, so the standard deviation is $(1-p)\sqrt{p(1-p)}$, which is

$$\sqrt{\frac{1 - p}{p}}$$

times the mean. When the paying action is rare, the estimate is right on average and useless in almost every single draw: it is usually zero, and occasionally about $1/p$ times too large. Averaging $n$ independent draws divides the ratio by $\sqrt n$.

The lake has the same structure at the start of learning. The uniform policy reaches the goal in about $1.4\\%$ of episodes ([Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter)), on calm and slippery ice alike, because a uniformly random command is a uniformly random move. An episode that misses earns nothing. At $p = 0.014$ the ratio is $8.4$, and a batch of 16 episodes contains no success at all with probability $(1 - 0.014)^{16} \approx 0.80$. Four batches in five then give an estimate of zero. The rest of this section carries out the same computation with trajectories in place of the two actions.

#### An Optimization Problem over Trajectories <a id="an-optimization-problem-over-trajectories" name="an-optimization-problem-over-trajectories"></a>

On the lake an episode is a trajectory $\tau = (s\_0, a\_0, r\_0, s\_1, a\_1, r\_1, \ldots, s\_T)$ that ends at the first terminal state $s\_T$, so its length $T$ is random. The agent chooses each action and the environment chooses each next state, so the probability of a trajectory is a product of the policy's factors, the transition kernel's factors, and the start distribution $\mu\_0$ of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp):

$$P(\tau; \theta) = \mu\_0(s\_0) \prod\_{t=0}^{T-1} \pi\_\theta(a\_t \mid s\_t)\ P(s\_{t+1} \mid s\_t, a\_t).$$

<p align="right">(14.7.3)</p>

<a id="eq_traj_prob" name="eq_traj_prob"></a>

Only the policy's factors depend on $\theta$. The objective is the expected return over these trajectories, with $R(\tau) = \sum\_{t=0}^{T-1} \gamma^t r\_t$:

$$J(\theta) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \big[ R(\tau) \big] = \sum\_{\tau} R(\tau)\ P(\tau; \theta).$$

<p align="right">(14.7.4)</p>

<a id="eq_pg_objective" name="eq_pg_objective"></a>

The lake has a fixed start state, so $J(\theta) = V^{\pi\_\theta}(s\_0)$ in the notation of [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter). On the verifier task $\mu\_0$ is the uniform distribution over the four prompts.

#### The Log-Derivative Trick <a id="the-log-derivative-trick" name="the-log-derivative-trick"></a>

The step of the smallest case applies unchanged. The return $R(\tau)$ of a fixed trajectory does not depend on $\theta$; only its probability does. Moving the gradient inside the sum and multiplying and dividing by $P(\tau;\theta)$ gives

$$
\begin{aligned}
\nabla\_\theta J(\theta) &= \sum\_\tau R(\tau)\ \nabla\_\theta P(\tau; \theta) = \sum\_\tau P(\tau; \theta)\ R(\tau)\ \frac{\nabla\_\theta P(\tau; \theta)}{P(\tau; \theta)} \\
&= \sum\_\tau P(\tau; \theta)\ R(\tau)\ \nabla\_\theta \log P(\tau; \theta),
\end{aligned}
$$

that is,

$$\nabla\_\theta J(\theta) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \Big[ R(\tau)\ \nabla\_\theta \log P(\tau; \theta) \Big].$$

<p align="right">(14.7.5)</p>

<a id="eq_pg_gradient" name="eq_pg_gradient"></a>

The identity $\nabla \log P = \nabla P / P$ is called the *log-derivative trick*. It turns the gradient back into an average over the trajectories that the current policy produces, which we can sample. The sum over trajectories is infinite, because an episode can last any number of steps. Moving the gradient inside is still allowed: under a softmax policy every state has a positive probability of reaching a terminal state within a few steps, so long episodes are exponentially rare, and each step adds a score of bounded length.

#### Cancellation of the Transition Probabilities <a id="subsec_pg-cancellation" name="subsec_pg-cancellation"></a>

The gradient still contains $\log P(\tau;\theta)$, and $P(\tau;\theta)$ contains the transition kernel, which the agent does not know. The logarithm of the product [Eq. 14.7.3](#eq_traj_prob) is a sum, and only the policy's terms survive differentiation:

$$
\begin{aligned}
\nabla\_\theta \log P(\tau; \theta) &= \nabla\_\theta \Big[ \log \mu\_0(s\_0) + \sum\_{t=0}^{T-1} \log \pi\_\theta(a\_t \mid s\_t) + \sum\_{t=0}^{T-1} \log P(s\_{t+1} \mid s\_t, a\_t) \Big] \\
&= \sum\_{t=0}^{T-1} \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t).
\end{aligned}
$$

Figure: The probability of a trajectory as a chain of factors… shows the chain of factors. The start distribution and the kernel do not depend on $\theta$, so their logarithms have zero gradient. The kernel still decides which trajectories we sample, but the estimator never evaluates it. This is what makes the method *model-free*, and it names the assumption the derivation needs: the dynamics must not depend on the policy's parameters (exercise [Parameter-dependent dynamics](#ex_policy-gradient-parameter-dependent-dynamics) drops it).

![The probability of a trajectory as a chain of factors, $P(\tau;\theta) = \mu\_0(s\_0)\prod\_t \pi\_\theta(a\_t \mid s\_t)\\,P(s\_{t+1} \mid s\_t, a\_t)$. Only the policy factors (blue, above the chain) depend on $\theta$. The start distribution and the transition kernel (gray, below) do not, so their logarithms have zero gradient, and the score of a trajectory is the sum of the policy's scores, which can be computed without knowing $P$.](img/mdl-rl-trajectory-chain.svg)

<a id="fig_rl_trajectory_chain" name="fig_rl_trajectory_chain"></a>

#### The REINFORCE Estimator <a id="the-reinforce-estimator" name="the-reinforce-estimator"></a>

Substituting the sum of scores into [Eq. 14.7.5](#eq_pg_gradient) and replacing the expectation by an average over $n$ trajectories $\tau\_1, \ldots, \tau\_n$ sampled from the current policy gives

$$\hat{u} = \frac{1}{n} \sum\_{i=1}^n R(\tau\_i) \sum\_{t=0}^{T\_i-1} \nabla\_\theta \log \pi\_\theta(a\_t^i \mid s\_t^i).$$

<p align="right">(14.7.6)</p>

<a id="eq_reinforce" name="eq_reinforce"></a>

Each trajectory pushes up the log-probability of every action it took, by an amount proportional to its return. This is the guess of the opening, and each term has expectation $\nabla\_\theta J(\theta)$, so $\hat u$ is an unbiased estimate of the gradient. REINFORCE (Williams, 1992) takes the ascent step $\theta \leftarrow \theta + \eta\\, \hat u$ with a step size $\eta$, then samples a new batch from the updated policy. On the lake every return is nonnegative, so every sampled action is pushed up. Actions that were not sampled lose probability through the $-\pi\_\theta(\cdot\mid s)$ part of the score, and an episode with return zero changes nothing.

Figure: One REINFORCE step on a one-step problem draws one step for a one-step problem with a continuous action, which a softmax over four actions cannot show as a curve. The policy is a Gaussian $\mathcal{N}(a; \mu, 1)$, whose score with respect to the mean is $a - \mu$. An episode is a single action $a$, so its return $R(a)$ is that action's reward, and the step reads $\mu \leftarrow \mu + \eta\\, \frac{1}{n}\sum\_i R(a\_i)(a\_i - \mu)$: the mean moves toward the sampled actions that paid most. Twelve samples move it to $0.32$, where the exact gradient would give $0.52$.

![One REINFORCE step on a one-step problem. The policy is $\pi\_\theta(a) = \mathcal{N}(a; \mu, 1)$ with $\mu = 0$, and the reward is $R(a) = 0.4 + 2e^{-(a-2)^2/2}$, so the expected reward is $J = 0.92$ and the exact gradient is $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Twelve sampled actions each push up their own log-probability, weighted by their rewards; all rewards are positive, so every arrow points up. (b) The step $\mu \leftarrow \mu + \eta\\,\frac{1}{12}\sum\_i R(a\_i)(a\_i - \mu)$ with $\eta = 1$ moves the mean from $0$ to $0.32$, toward the actions with higher reward; the exact gradient would have moved it to $0.52$.](img/mdl-rl-score-ascent.svg)

<a id="fig_rl_score_ascent" name="fig_rl_score_ascent"></a>

### REINFORCE on the Running Examples <a id="reinforce-on-the-running-examples" name="reinforce-on-the-running-examples"></a>

The verifier task has one step per episode and no transitions, so every quantity can be computed exactly. The lake has episodes of several steps and a transition kernel that the update never reads.

#### The Verifier Task <a id="the-verifier-task-2" name="the-verifier-task-2"></a>

The verifier task of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp) has four arithmetic prompts $x$ and nine candidate responses $y$ shared by all of them. The policy is a table $\theta$ with one row of preferences per prompt, $\pi\_\theta(y \mid x)$ is the softmax of row $x$, and the verifier pays $r(x, y) = 1$ for the correct answer and $0$ otherwise. A trajectory is a single response to a prompt, with probability $\mu\_0(x)\\,\pi\_\theta(y \mid x)$ and no kernel at all. Row $x$ of $\theta$ affects only the expected score of prompt $x$, $J\_x(\theta) = \sum\_y \pi\_\theta(y \mid x)\\, r(x, y)$, and by [Eq. 14.7.2](#eq_softmax_score) with the prompt in place of the state, its exact gradient is a sum of nine terms:

$$\nabla\_{\theta\_x} J\_x(\theta) = \sum\_{y} \pi\_\theta(y \mid x)\\, r(x, y)\\, \big( e\_y - \pi\_\theta(\cdot \mid x) \big).$$

REINFORCE replaces this sum by an average over $K$ sampled responses. `verifier_step` samples $K$ responses for every prompt, turns their rewards into weights with the function `weighting`, and moves the row of $\theta$ by `lr` $= \eta$ times the weighted average of the $K$ scores. With `weighting = lambda r: r` the weights are the rewards and the step is [Eq. 14.7.6](#eq_reinforce); [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) passes other weightings. The checker is the argument `reward`, so the same step can train against a different verifier.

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

The exact-match verifier pays only the correct response $y^\ast$, so the estimate for prompt $x$ is $\frac{c}{K}\big(e\_{y^\ast} - \pi\_\theta(\cdot \mid x)\big)$, where $c$ counts the correct responses among the $K$. The count $c$ is binomial with success probability $p = \pi\_\theta(y^\ast \mid x)$, so the estimate has mean $p\\,(e\_{y^\ast} - \pi\_\theta(\cdot\mid x))$, the exact gradient, and relative standard deviation $\sqrt{(1-p)/(Kp)}$: the ratio of the smallest case divided by $\sqrt K$. At the reference table $p \approx 1/8$ on the two answerable prompts, so a group of $K = 16$ should be off by about $0.66$ of the gradient's length.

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

One estimate is off by $0.66$ of the gradient's length, as predicted. The error of the mean of $M$ estimates keeps falling as $M$ grows, on average like $0.66/\sqrt M$, and shows no floor: the estimator is unbiased. Each estimate amounts to one binomial count per answerable prompt, so a single average can land well below that rate or up to about twice above it. On each answerable prompt about $12\\%$ of the groups contain no correct response, $(7/8)^{16} \approx 0.12$, and contribute nothing. On `8*8` and `9*9`, where no candidate passes the verifier, every group is empty: no amount of sampling produces a gradient for a prompt that no response solves. One exact step with $\eta = 2$ raises the success from $0.062$ to $0.077$, and a sampled step does about as well in the median. A sampled step never lowers the success on this task, because the only weighted score is that of the correct response.

#### The Lake <a id="the-lake" name="the-lake"></a>

On the lake an episode has several steps and the kernel enters. We use the calm lake, where every command moves the agent as intended, rather than the slippery ice of the earlier sections. The reason is how much one episode says about one action. At the uniform start both maps give the same walk and the same success probability of about $1.4\\%$. But on slippery ice a command moves the agent in its own direction or in either perpendicular direction with probability $1/3$ each, so the one thing it controls is that the agent does not move the opposite way. At the uniform start this makes the exact gradient on slippery ice one third as long as on calm ice, while the noise of a one-episode estimate is about the same, so a batch must be nine times larger for the same precision (exercise [The theorem in a table](#ex_policy-gradient-theorem-table) derives the factor).

As the policy improves the gap widens: successful episodes on slippery ice last tens of steps instead of six, so each success is shared among many more actions and discounted by $\gamma^{T-1}$. REINFORCE still learns on slippery ice, slowly (exercise [Softmax plateaus](#ex_policy-gradient-softmax-plateaus)).

We remove Gymnasium's default limit of 100 steps for this map. The objective [Eq. 14.7.4](#eq_pg_objective) is defined over complete episodes, and the sum of rewards of a cut episode is not its return ([Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp)). A softmax policy gives every action positive probability, so on this map every episode ends with probability one, and the cap of 10,000 steps is only a safeguard far above any episode these runs produce:

<a id="policy-gradient-parameterizing-the-policy" name="policy-gradient-parameterizing-the-policy"></a>

```python
gamma = 0.95
env = gym.make('FrozenLake-v1', is_slippery=False, max_episode_steps=10_000)
```

`Batch` stores the transitions of several episodes in flat arrays, with the index one past the last step of each episode. `episode_returns` computes $R(\tau)$ for each episode, and `per_step` repeats one value per episode over that episode's steps, which turns a return into the weight of each of its actions. The container also records the next state and a flag `term` that marks *terminated*, never *truncated*: by the rule of [Section 14.1](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_mdp), a cut episode has not reached a terminal state. Every lake episode here terminates, so the flag matters only once episodes are cut.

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

`rollout` fills a batch. It plays complete episodes with any policy written as a function `policy(obs, rng) -> action`, the acting protocol of `evaluate` in [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), and appends each step's state, action, reward, next state and termination flag. All randomness of the agent comes from the NumPy generator `rng`, so the seed fixes every sampled episode.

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

The training loop reuses `policy_step` from [Section 14.5](20_chapter_reinforcement-learning-02-exploration.md#sec_imitation), which takes one optimizer step on $\frac{1}{N}\sum\_t w\_t \log \pi\_\theta(a\_t \mid s\_t)$ over the $N$ steps of a batch. Behavior cloning passed $w\_t = 1$; REINFORCE passes the return of the episode that contains step $t$. Internally `policy_step` minimizes the negative of this sum, a *surrogate loss*, whose value says nothing about how well the policy performs; only its gradient at the current $\theta$, the estimate, matters.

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

REINFORCE weights the score of every action by the return of the whole trajectory, including rewards that arrived before the action was taken. An action cannot affect rewards that are already collected, so those rewards should contribute nothing on average. The policy gradient theorem (Sutton et al., 2000) makes this precise, and it rewrites the gradient as an average over the states the policy visits rather than over whole trajectories. To state it, let the chain stay in its terminal state after the episode ends, with zero reward, so that $s\_t$ is defined for every $t$. Write $d^{\pi\_\theta}\_t(s) = \Pr(s\_t = s)$ for the distribution of $s\_t$ under $\pi\_\theta$, and

$$d^{\pi\_\theta}\_\gamma(s) = (1 - \gamma) \sum\_{t \geq 0} \gamma^t\\, d^{\pi\_\theta}\_t(s)$$

for its discounted average over time, the *discounted state-occupancy distribution*. The factor $1-\gamma$ makes the weights $\gamma^t$ sum to one, so $d^{\pi\_\theta}\_\gamma$ is a probability distribution over states.

#### Statement and Proof <a id="statement-and-proof" name="statement-and-proof"></a>

**Proposition (policy gradient theorem).** For the objective $J(\theta) = \mathbb{E}\_{s\_0 \sim \mu\_0} [V^{\pi\_\theta}(s\_0)]$,

$$
\begin{aligned}
\nabla\_\theta J(\theta) &= \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \Big[ \sum\_{t \geq 0} \gamma^t\\, \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)\ Q^{\pi\_\theta}(s\_t, a\_t) \Big] \\
&= \frac{1}{1 - \gamma}\\, \mathbb{E}\_{s \sim d^{\pi\_\theta}\_\gamma,\ a \sim \pi\_\theta(\cdot \mid s)} \Big[ \nabla\_\theta \log \pi\_\theta(a \mid s)\ Q^{\pi\_\theta}(s, a) \Big]
\end{aligned}
$$

<p align="right">(14.7.7)</p>

<a id="eq_pg_theorem" name="eq_pg_theorem"></a>

**Proof.** By [Eq. 14.7.5](#eq_pg_gradient) and the cancellation, $\nabla\_\theta J = \mathbb{E}\big[\sum\_t \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)\\, R(\tau)\big]$. At each $t$, split the return into the rewards before $t$ and those from $t$ on. The rewards before $t$ are fixed once the agent stands at $s\_t$, while $a\_t$ is still to be drawn, and the score of $a\_t$ has mean zero given $s\_t$: $\sum\_a \pi\_\theta(a \mid s)\nabla\_\theta \log\pi\_\theta(a\mid s) = \sum\_a \nabla\_\theta \pi\_\theta(a\mid s) = \nabla\_\theta 1 = 0$. So the earlier rewards contribute zero. For the rewards from $t$ on, condition on $(s\_t, a\_t)$: by the Markov property their expected discounted sum is $\gamma^t Q^{\pi\_\theta}(s\_t, a\_t)$. This gives the first form. For the second, group the sum over $t$ by the state visited: for any function $f$, $\mathbb{E}\big[\sum\_t \gamma^t f(s\_t, a\_t)\big] = \sum\_s \sum\_t \gamma^t d^{\pi\_\theta}\_t(s)\ \mathbb{E}\_{a \sim \pi\_\theta(\cdot\mid s)} f(s, a)$, and substitute the definition of $d^{\pi\_\theta}\_\gamma$. At terminal states $Q^{\pi\_\theta} = 0$, so the steps after the end of an episode contribute nothing. $\blacksquare$

#### Consequences <a id="consequences" name="consequences"></a>

The theorem has three consequences. First, the score at time $t$ needs only the rewards from $t$ on, because the proof removed the earlier ones as zero-mean noise, so an estimator that drops them has the same mean and usually less noise. Second, the gradient is an average over the states the policy visits, weighted by how often and how early it visits them, so a state the policy rarely reaches receives little gradient, and a batch that never visits it gives its row an estimate of exactly zero; this is why the cells off the learned path above barely change. Third, many implementations drop the factor $\gamma^t$ from the first form. This replaces $d^{\pi\_\theta}\_\gamma$ by the undiscounted visitation of states, changes the relative weight of states visited late, and in general yields an update that is not the gradient of any objective (Nota & Thomas, 2020). Exercise [The dropped discount](#ex_policy-gradient-discount-that-implementations-drop) examines the difference.

### Costs and Limitations <a id="costs-and-limitations" name="costs-and-limitations"></a>

#### The On-Policy Data Requirement <a id="the-on-policy-data-requirement" name="the-on-policy-data-requirement"></a>

The estimator [Eq. 14.7.6](#eq_reinforce) averages trajectories drawn from the *current* policy. After one update the parameters have changed, and the trajectories already collected no longer follow $P(\tau;\theta)$. Methods with this requirement are called *on-policy*, and they collect a new batch for every update. Q-learning is *off-policy*: its update learns about the greedy policy from transitions that any behavior policy generated ([Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning)). We count the data that REINFORCE uses in environment steps:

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

A batch mean first reaches $0.7$, about $90\\%$ of the ceiling, after 25 to 50 updates, which is 3,000 to 7,000 environment steps. The full run of 256 updates uses about 27,000 steps, because each update keeps collecting a new batch long after the policy has stopped improving. On the same map, tabular Q-learning with $\alpha = 0.9$ found, in almost every run, a greedy table that reaches the goal, and the whole run took about 3,500 steps ([Section 14.3](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_qlearning)). Reusing a batch for several updates is the obvious remedy, and it is unsound without a correction (exercise [Reusing a batch](#ex_policy-gradient-breaking-policy-rule-purpose)).

#### Unbiasedness and Variance <a id="unbiasedness-and-variance" name="unbiasedness-and-variance"></a>

The lake, like the verifier task, permits a check against the exact gradient, because its model is known. In [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter) the value of a policy solved the linear system $V^\pi = r\_\pi + \gamma P\_\pi V^\pi$, where $P\_\pi(s' \mid s) = \sum\_a \pi(a \mid s) P(s' \mid s, a)$ and $r\_\pi(s) = \sum\_a \pi(a \mid s)\\, r(s, a)$. The objective is therefore

$$J(\theta) = V^{\pi\_\theta}(s\_0) = \Big[ \big(I - \gamma P\_{\pi\_\theta}\big)^{-1} r\_{\pi\_\theta} \Big]\_{s\_0}.$$

<p align="right">(14.7.8)</p>

<a id="eq_pg_exact_objective" name="eq_pg_exact_objective"></a>

Every entry of $P\_{\pi\_\theta}$ and $r\_{\pi\_\theta}$ is a smooth function of $\theta$, so automatic differentiation through the linear solve gives the exact $\nabla\_\theta J$. Holes and the goal are absorbing states with zero reward in `TabularMDP.from_gym`, so the solve accounts for termination. We freeze a policy `probe` after 16 updates of the run with seed 3, which has started to climb by then:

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

The probe lies partway between the uniform policy and the ceiling. Now hold $\theta$ fixed and draw the estimator many times. `tabular_score` sums the weighted scores $w\_t\\,(e\_{a\_t} - \pi\_\theta(\cdot \mid s\_t))$ of a batch, each into the row of its state, by [Eq. 14.7.2](#eq_softmax_score). `reinforce_estimate` computes one draw of [Eq. 14.7.6](#eq_reinforce) with it, as `verifier_step` does: each step is weighted by its episode's return, and the sum is divided by $n$. For each batch size $n$ we draw fifty estimates and print three numbers relative to $\\|\nabla\_\theta J\\|$: the root-mean-square error of one draw, the error of the mean of the fifty, and the error that an unbiased estimator would leave in that mean, the first number divided by $\sqrt{50}$:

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

The objective is not concave in $\theta$. Already in the smallest case $J = p$ is a logistic function of $\theta\_1 - \theta\_2$, flat on both sides. Gradient ascent on a nonconcave function can in general stop at a poor stationary point. For the tabular softmax policy it cannot: there is no suboptimal stationary point, and exact gradient ascent with a small enough step converges to an optimal policy when the start distribution gives every state positive probability (Agarwal et al., 2021; Mei et al., 2020). Convergence can still be slow. Where the better action at a state has small probability, the gradient of its preference carries that probability as a factor, so ascent creeps across a plateau, and there are MDPs in which exact softmax ascent needs a number of steps exponential in the number of states (Li et al., 2021).

Sampled updates with a fixed step size add a second risk. A few lucky batches can make the policy at some state nearly deterministic on a worse action, after which the gradient that would undo the choice is tiny, and the run stays committed for a long time (Mei et al., 2021). On the calm lake all twelve runs ended within a few hundredths of the ceiling; on slippery ice the same recipe settles at different levels from seed to seed, some well below the optimum, and exercise [Softmax plateaus](#ex_policy-gradient-softmax-plateaus) finds out why.

We can now improve a policy from its own episodes and their rewards alone, without a model, an expert, or a table of values, and on the verifier task the same update already has the shape of post-training a language model: a response is a trajectory, and its reward arrives at the end. The estimate is right on average, but at the probe policy, with four episodes per batch, a single draw is off by more than three times the gradient's length, and every failed episode contributes nothing. [Section 14.8](20_chapter_reinforcement-learning-04-baselines-and-variance-reduction.md#sec_baselines) asks how much of that noise can be removed without moving the mean.

### Summary <a id="summary-7" name="summary-7"></a>

Policy gradient methods improve a parameterized policy $\pi\_\theta$ directly by gradient ascent on its expected return $J(\theta)$. The log-derivative trick writes $\nabla\_\theta J$ as an average over the policy's own trajectories of the return times the trajectory's score, and the transition kernel drops out of the score, so the gradient can be estimated from sampled episodes without a model. REINFORCE weights the score of every action by the return of its episode, which is behavior cloning's update with returns in place of unit weights. On the verifier task and the calm lake the estimate matches the exact gradient on average, but on the lake a small batch is off by several times the gradient's length, and the error shrinks only as $1/\sqrt n$. The policy gradient theorem shows that rewards collected before an action contribute only noise; every update needs a fresh batch from the current policy.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_policy-gradient-parameter-dependent-dynamics" name="ex_policy-gradient-parameter-dependent-dynamics"></a>**Parameter-dependent dynamics.** The derivation of
   [Cancellation of the Transition Probabilities](#subsec_pg-cancellation) assumes that the transition
   probabilities do not depend on $\theta$. A recommender violates this
   assumption when users who see an item more often click it less.
    1. Suppose the dynamics are $P\_\theta(s\_{t+1} \mid s\_t, a\_t)$. Repeat
       the derivation of $\nabla\_\theta \log P(\tau; \theta)$ and state the
       term that no longer vanishes. What would the agent need to know to
       compute it?
    1. In a one-step model, the recommender shows item 1 with probability
       $\pi\_\theta(1) = \sigma(\theta)$ and item 0 otherwise, where $\sigma$
       is the logistic function. A shown item 1 is clicked with probability
       $1 - \sigma(\theta)$, item 0 is never clicked, and a click earns
       reward $1$. Compute $J(\theta)$ and $\mathrm{d}J/\mathrm{d}\theta$.
       Compare the derivative with the expectation of the REINFORCE estimate
       [Eq. 14.7.6](#eq_reinforce), which drops that term. Where does plain
       gradient ascent converge with each of the two?
1. <a id="ex_policy-gradient-sparse-rewards" name="ex_policy-gradient-sparse-rewards"></a>[code] **Sparse rewards.** The smallest case of the text has one state,
   two actions, reward $1$ for action 1 and $0$ for action 2, and
   $p = \pi\_\theta(1)$; a single-sample estimate has standard deviation
   $\sqrt{(1-p)/p}$ times its mean. On the lake the analogous quantity is the
   probability $p\_0 \approx 0.014$ that an episode of the uniform policy
   reaches the goal, which [The Optimal Policy on Slippery Ice](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#subsec_vi_slippery_ice) computes by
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
       mean at $p = p\_0$? How does the answer change as training raises the
       success probability?
1. <a id="ex_policy-gradient-theorem-table" name="ex_policy-gradient-theorem-table"></a>[code] **The theorem in a table.** ● For the tabular softmax policy,
   write $\rho\_\gamma(s) = \sum\_{t \geq 0} \gamma^t d^{\pi\_\theta}\_t(s)$
   for the discounted number of visits to $s$, so that
   $d^{\pi\_\theta}\_\gamma = (1 - \gamma)\rho\_\gamma$ in [Eq. 14.7.7](#eq_pg_theorem).
    1. Combine the occupancy form of [Eq. 14.7.7](#eq_pg_theorem) with
       [Eq. 14.7.2](#eq_softmax_score) to show that
       $\displaystyle \frac{\partial J}{\partial \theta\_{s,a'}} = \rho\_\gamma(s)\\, \pi\_\theta(a' \mid s) \big( Q^{\pi\_\theta}(s,a') - V^{\pi\_\theta}(s) \big).$
    1. By problem [Policy evaluation as a linear system](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#ex_value-iter-linear-system)b of
       [Section 14.2](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#sec_valueiter), $\rho\_\gamma^\top$ is the row of
       $(I - \gamma P\_{\pi\_\theta})^{-1}$ that belongs to $s\_0$. Compute
       $\rho\_\gamma$, $V^{\pi\_\theta}$ and $Q^{\pi\_\theta}$ at the parameters
       of `probe` by linear solves with `mdp.P` and `mdp.r`, assemble the
       formula, and compare the result with `g_exact`.
    1. On slippery ice a command $a$ moves the agent in direction $a$ or in
       either perpendicular direction with probability $1/3$ each. Show
       that at the uniform policy both maps induce the same chain, hence
       the same $\rho\_\gamma$ and $V$, and that the slippery $Q(s, a)$
       satisfies $Q\_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q\_\textrm{calm}(s, \bar a) - V(s)\big)$, where
       $\bar a$ is the command opposite to $a$. Conclude that the exact
       gradient at $\theta = 0$ is one third as long on slippery ice, and
       check it with `policy_objective` on both transition tables.
1. <a id="ex_policy-gradient-breaking-policy-rule-purpose" name="ex_policy-gradient-breaking-policy-rule-purpose"></a>[code] **Reusing a batch.** ● Modify `train_reinforce_tabular` to call
   `policy_step` $k$ times on each batch without any correction, for
   $k \in \\{1, 2, 5, 20\\}$. Write $\theta\_\textrm{old}$ for the parameters
   that collected the batch.
    1. On the calm lake, log the batch mean return and, after the
       $k$-th step, the mean and the maximum over the batch of the ratio
       $\pi\_\theta(a\_t \mid s\_t) / \pi\_{\theta\_\textrm{old}}(a\_t \mid s\_t)$;
       `log_prob_np` evaluates both policies. How many environment steps
       does each $k$ need before the batch mean return reaches $0.7$, and
       how large does the ratio grow?
    1. As $k$ grows, the steps approach a maximizer of the surrogate
       $\sum\_t w\_t \log \pi\_\theta(a\_t \mid s\_t)$ on the fixed batch, where
       $w\_t$ is the return of the episode that contains step $t$. Find the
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
       average relative to the norm of `g_exact` against $M$ on logarithmic
       axes. Explain the slope of the curve.
    1. Repeat the measurement with an environment rebuilt with
       `max_episode_steps` lowered to $20$ and to $10$, passed to
       `reinforce_estimate`, so that `rollout` ends some episodes by
       truncation. At what level does each curve settle? Of which objective
       are the truncated estimates unbiased estimates of the gradient?
1. <a id="ex_policy-gradient-softmax-plateaus" name="ex_policy-gradient-softmax-plateaus"></a>**Softmax plateaus.** ● Consider a single state with two actions,
   rewards $1$ and $0$, and initial preferences $\theta = (0, L)$ with
   $L \gt  0$, so that the better action starts with probability
   $1/(1 + e^L)$. This is the plateau of [Plateaus and Convergence](#subsec_pg-nonconcavity)
   in its smallest form.
    1. Show that $J$ depends on $\theta$ only through
       $x = \theta\_1 - \theta\_2$, as $J = \sigma(x)$ with the logistic
       function $\sigma$. Conclude that $J$ is not concave.
    1. Show that one step of plain gradient ascent with step size $\eta$
       increases $x$ by $2\eta\\, \sigma(x)(1 - \sigma(x))$. Treat this as
       a differential equation, and show that reaching
       $\pi\_\theta(1) = 1/2$ from $x = -L$ takes about $e^L / (2\eta)$
       steps when $L$ is large.
    1. Adam, fed the same exact gradients, moves each coordinate by about
       its learning rate $\eta$ per step while the sign of the gradient
       stays fixed. Estimate the number of steps it needs, and compare it
       with the answer of part b at $L = 10$ and $\eta = 0.1$. What does
       the comparison suggest about the use of Adam in `Policy.tabular`?
    1. [code] Run `train_reinforce_tabular` for 1,024 updates on the
       slippery map with several seeds and compute the final $J(\theta)$
       with [Eq. 14.7.8](#eq_pg_exact_objective). At which states is the final
       policy of a run that ends well below $V^\ast(s\_0)$ nearly
       deterministic, and on which actions? Compute $\\|\nabla\_\theta J\\|$
       there and at the uniform start. Is the final $\theta$ a stationary
       point? Run exact gradient ascent from it and from $\theta = 0$, and
       relate what you see to parts b and c.
1. <a id="ex_policy-gradient-discount-that-implementations-drop" name="ex_policy-gradient-discount-that-implementations-drop"></a>[code] **The dropped discount.** ●● Many implementations omit the
   factor $\gamma^t$ from the trajectory form of [Eq. 14.7.7](#eq_pg_theorem),
   which gives the update field

   $\displaystyle F(\theta) = \mathbb{E}\_{\tau \sim P(\cdot;\\, \theta)} \Big[ \sum\_{t \geq 0} \nabla\_\theta \log \pi\_\theta(a\_t \mid s\_t)\ Q^{\pi\_\theta}(s\_t, a\_t) \Big].$

   Nota & Thomas (2020) prove that $F$ need not be the gradient of any
   function, and they construct an MDP in which exact updates along $F$
   drive the policy toward the worst possible policy. The parts below check
   the first finding on FrozenLake and then construct a small MDP in which
   a step along $F$ lowers $J$, the starting point of the second.
    1. Following problem [The theorem in a table](#ex_policy-gradient-theorem-table)a, show
       that

       $\displaystyle F\_{s,a'}(\theta) = \rho\_1(s)\\, \pi\_\theta(a' \mid s) \big( Q^{\pi\_\theta}(s,a') - V^{\pi\_\theta}(s) \big),$

       where $\rho\_1(s) = \sum\_{t \geq 0} \Pr(s\_t = s,\ t \lt  T)$ is the
       expected number of visits to $s$ before the episode ends. Compute
       $\rho\_1$ by a linear solve in which the rows of the policy's
       transition matrix that belong to terminal states are set to zero.
    1. The Jacobian of a continuously differentiable gradient field is a
       Hessian and therefore symmetric. Compute the Jacobian $DF$ at the
       zero table and at the parameters of `probe` by automatic
       differentiation, and report $\\|DF - DF^\top\\| / \\|DF\\|$ in the
       Frobenius norm. Run the same check on $\nabla\_\theta J$ as a control.
    1. Measure the cosine between $F$ and $\nabla\_\theta J$ at the same two
       points. Give a practical reason why implementations accept $F$
       anyway.
    1. Show that $F(\theta)^\top \nabla\_\theta J(\theta) \geq 0$ for the
       tabular softmax policy at every $\theta$, so that a small step along
       $F$ never lowers $J$ on FrozenLake. Then construct a small episodic
       MDP in which a single parameter controls the policy at two states
       visited in sequence, together with a $\theta$ at which
       $F(\theta)\\, \mathrm{d}J/\mathrm{d}\theta \lt  0$.

[Discussions](https://d2l.discourse.group/t/36798)

