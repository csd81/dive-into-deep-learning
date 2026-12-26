# Optimization — Part 8 of 9

Part 8 of 9 of [Optimization](32_chapter_mdl-optimization.md).

### Worked Examples <a id="subsec_mdl-worked-duals" name="subsec_mdl-worked-duals"></a>

We now work through three examples that highlight what duality reveals in
practice. In the support vector machine, complementary slackness concentrates
the solution on a handful of data points, while the dual exposes the data only
through inner products. In water-filling, the Lagrange multiplier carries
tangible engineering units—communication rate per unit of power. Finally, a
one-dimensional nonconvex problem demonstrates the strict duality gap that
convexity prevents.

#### The Support Vector Machine Dual <a id="subsec_mdl-svm-dual" name="subsec_mdl-svm-dual"></a>

Given linearly separable training data $(\mathbf{x}_i, y_i)$ with labels
$y_i \in \\{\pm 1\\}$, the support vector machine
(Boser et al., 1992)
seeks the separating hyperplane $\mathbf{w}^\top\mathbf{x} + b = 0$ with the
widest possible margin. Its primal problem is

$$
\min_{\mathbf{w}, b}\\; \tfrac12 \\|\mathbf{w}\\|^2
\quad \textrm{subject to} \quad y_i\\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \\;\\; i = 1, \ldots, n.
$$

<p align="right">(35.7.10)</p>

<a id="eq_mdl-opt-svm-primal" name="eq_mdl-opt-svm-primal"></a>

Because the distance from a point $\mathbf{x}$ to the hyperplane is
$|\mathbf{w}^\top\mathbf{x} + b| / \\|\mathbf{w}\\|$
([Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops)), the two margin hyperplanes
$\mathbf{w}^\top\mathbf{x} + b = \pm 1$ sit at distance $1/\\|\mathbf{w}\\|$ on
either side of the decision boundary, or $2/\\|\mathbf{w}\\|$ apart. Minimizing
$\tfrac12\\|\mathbf{w}\\|^2$ therefore maximizes the margin. This is a convex
quadratic program with one affine inequality per training point. Since the
constraints are affine, Slater's condition requires only a feasible point—which
we obtain by rescaling any separating $(\mathbf{w}, b)$ until every point has
margin at least $1$. Strong duality is thus guaranteed.

Introduce one nonnegative multiplier $\alpha_i \ge 0$ for each constraint and
form the Lagrangian,

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha})
= \tfrac12\\|\mathbf{w}\\|^2 + \sum_i \alpha_i \left(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\right).
$$

To compute the dual function
$q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, notice first that
$\mathcal{L}$ is affine in the unpenalized offset $b$, with coefficient
$-\sum_i \alpha_i y_i$. Unless that coefficient vanishes, sending
$b \to \pm\infty$ drives $\mathcal{L}$ to $-\infty$, so
$q(\boldsymbol{\alpha}) = -\infty$ whenever $\sum_i \alpha_i y_i \neq 0$. Here
we see the effective domain of [Eq. 35.7.2](32_chapter_mdl-optimization-07-duality.md#eq_mdl-opt-dual-function) in action:
the finiteness condition $\sum_i \alpha_i y_i = 0$ becomes an explicit equality
constraint in the dual. On this domain the $b$-term disappears, leaving a
strictly convex quadratic in $\mathbf{w}$ whose unique minimum occurs where
$\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$:

$$
\mathbf{w} = \sum_i \alpha_i y_i\\, \mathbf{x}_i,
\qquad\textrm{on the domain}\qquad
\sum_i \alpha_i y_i = 0.
$$

Thus the optimal weight vector is a linear combination of the training inputs,
weighted by their multipliers. Substituting this expression back into
$\mathcal{L}$ yields the **SVM dual**:

$$
\max_{\boldsymbol{\alpha} \succeq 0,\ \sum_i \alpha_i y_i = 0}\\;\\;
\sum_i \alpha_i \\;-\\; \tfrac12 \sum_{i,j} \alpha_i \alpha_j\\, y_i y_j\\, \mathbf{x}_i^\top \mathbf{x}_j.
$$

<p align="right">(35.7.11)</p>

<a id="eq_mdl-opt-svm-dual" name="eq_mdl-opt-svm-dual"></a>

Two striking consequences follow before we even choose a solver. First,
complementary slackness, $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$,
tells us that any point with $\alpha_i \gt  0$ must satisfy
$y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$, lying right on one of the margin
hyperplanes. These points are the **support vectors**. In
[Figure: Maximum-margin separation of the eight points that the code cell…](#fig_mdl-opt-svm-margin) they can only be among the four ringed
points. Their constraints are active and their normals balance $\nabla f$, as
in [Figure: Geometry of the KKT conditions on a feasible region defined by two…](32_chapter_mdl-optimization-06-constrained-optimization.md#fig_mdl-opt-kkt-active-set), whereas every point with
$\alpha_i = 0$ drops out of $\mathbf{w}$ completely. Second, the training inputs enter
[Eq. 35.7.11](#eq_mdl-opt-svm-dual) exclusively through inner products
$\mathbf{x}_i^\top\mathbf{x}_j$. Replacing those inner products with a kernel
function $k(\mathbf{x}_i, \mathbf{x}_j)$ immediately yields a nonlinear
classifier—a structure the primal formulation hides.

![Maximum-margin separation of the eight points that the code cell below uses. The solid line is the decision boundary $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ with $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ and $b^\star = -\tfrac37$. The dashed lines are the margin hyperplanes $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, a distance $2/\\|\mathbf{w}^\star\\|$ apart. Only the four ringed points, which lie on a margin hyperplane, can carry $\alpha_i \gt  0$.](img/mdl-opt-svm-margin.svg)

<a id="fig_mdl-opt-svm-margin" name="fig_mdl-opt-svm-margin"></a>

Notice that the equality constraint $\sum_i \alpha_i y_i = 0$ arose solely
because the unpenalized offset $b$ left the Lagrangian affine in one direction.
To keep the dual feasible set as simple as the nonnegative orthant (where
projection just clips negative entries to zero), we solve a closely related
variant in code by folding the offset into the weights: augment each input with
a constant feature $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, set
$\tilde{\mathbf{w}} = (\mathbf{w}, b)$, and minimize
$\tfrac12\\|\tilde{\mathbf{w}}\\|^2$ subject to
$y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Because this variant
penalizes $b$ as well, its decision boundary can differ slightly from
[Eq. 35.7.10](#eq_mdl-opt-svm-primal); in return, its Lagrangian is strictly convex in
every primal variable, eliminating the equality constraint. Defining
$\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, the
dual becomes

$$
\max_{\boldsymbol{\alpha} \succeq 0}\\;\\; \mathbf{1}^\top \boldsymbol{\alpha} - \tfrac12 \boldsymbol{\alpha}^\top \mathbf{Q}\\, \boldsymbol{\alpha},
$$

<p align="right">(35.7.12)</p>

<a id="eq_mdl-opt-svm-dual-folded" name="eq_mdl-opt-svm-dual-folded"></a>

a concave quadratic over the nonnegative orthant. Applying projected gradient
ascent—the update of [Projections and Projected Gradient Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-projected-gd) with the step sign
flipped—iterates
$\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\\, \boldsymbol{\alpha} + \eta\\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$
using the safe step size $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Let us run this
ascent on eight points in the plane and check three predictions: does the
recovered hyperplane separate the data, do all positive multipliers sit on
points of margin $1$, and does the dual value match the primal value?

<a id="constrained-svm-dual" name="constrained-svm-dual"></a>

```python
X = np.array([[1.0, 1.5], [2.0, 0.5], [2.5, 2.0], [1.5, 3.0],
              [-1.0, -0.5], [-2.0, 1.0], [-1.5, -2.0], [0.5, -1.5]])
y = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
Xa = np.hstack([X, np.ones((len(X), 1))])     # fold the offset b into w
G = y[:, None] * Xa                           # rows y_i x~_i
Q = G @ G.T                                   # Q_ij = y_i y_j x~_i^T x~_j
alpha = np.zeros(len(X))
eta = 1.0 / np.linalg.eigvalsh(Q).max()       # 1 / lambda_max(Q)
for _ in range(5000):                         # projected gradient ascent
    alpha = np.maximum(0.0, alpha + eta * (1.0 - Q @ alpha))
w = G.T @ alpha                               # w~* = sum_i alpha_i y_i x~_i
margins = y * (Xa @ w)
dual, primal = alpha.sum() - 0.5 * alpha @ Q @ alpha, 0.5 * w @ w
print('alpha* =', alpha.round(4))
print('rank of Q =', np.linalg.matrix_rank(Q), '  multipliers > 0:', int((alpha > 1e-8).sum()))
print('w* =', w[:2].round(4), ' b* =', w[2].round(4),
      ' separates data:', bool((np.sign(Xa @ w) == y).all()))
print('margins y_i (w^T x_i + b) =', margins.round(4))
print(f'primal = {primal:.6f}, dual = {dual:.6f}, gap = {abs(primal - dual):.1e}, '
      f'comp. slack = {np.abs(alpha * (margins - 1.0)).max():.1e}')
```

All three predictions hold. Four multipliers are positive, and precisely those
four points sit at margin $1$; the other four have margins between $1.29$ and
$2.43$ with $\alpha_i = 0$. The printed digits match the exact solution
$\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$—that is,
$\mathbf{w}^\star = (\tfrac47, \tfrac47)$ and $b^\star = -\tfrac37$—with
$p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ and a duality gap near
$10^{-16}$. (The equality of the primal and dual values also follows directly
from the identity $\sum_i \alpha_i^\star = \\|\tilde{\mathbf{w}}^\star\\|^2$ at
the optimum; see
Exercise [Support vectors and the dual value](#ex_mdl-constrained-optimization-duality-offset-folded-svm-dual)a.)

The printout also highlights a subtle point about interpreting dual solutions.
Because the primal objective $\tfrac12\\|\tilde{\mathbf{w}}\\|^2$ is strictly
convex, the primal optimum $\tilde{\mathbf{w}}^\star$ is unique. The dual
optimum $\boldsymbol{\alpha}^\star$ is *not*. Here
$\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, where $\mathbf{G}$ is the
$8 \times 3$ matrix with rows $y_i\tilde{\mathbf{x}}_i^\top$, so $\mathbf{Q}$
has rank at most $3$. Because the four support vectors correspond to four
vectors in $\mathbb{R}^3$, they are linearly dependent: there exists a nonzero
vector $\mathbf{d}$ supported on those four indices with
$\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Moving $\boldsymbol{\alpha}^\star$
along $\mathbf{d}$ leaves the quadratic term unchanged (since
$\mathbf{Q}\mathbf{d} = \mathbf{0}$) and leaves the linear term unchanged as
well, because every support vector has margin $1$:
$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$.
Thus an entire line segment of multiplier vectors is optimal, all yielding the
same $\tilde{\mathbf{w}}^\star$ and the same dual value; projected ascent from
$\mathbf{0}$ simply returns one point on that segment. At each endpoint of the
segment, one of the four margin-$1$ points actually has $\alpha_i = 0$
(Exercise [Support vectors and the dual value](#ex_mdl-constrained-optimization-duality-offset-folded-svm-dual)c).
Remember that complementary slackness runs in one direction: $\alpha_i \gt  0$
guarantees margin $1$, but margin $1$ does not force $\alpha_i \gt  0$.

#### Water-Filling <a id="water-filling" name="water-filling"></a>

Our second worked example has both a closed-form solution and an unforgettable
physical picture. Suppose a transmitter must divide a total power budget $P$
across $n$ independent communication channels. Channel $i$ has background noise
power $N_i \gt  0$, and allocating power $P_i \ge 0$ to it yields a transmission
rate of $\log(1 + P_i / N_i)$ nats per use (Cover & Thomas, 1999). (Cover
and Thomas include a factor of $\tfrac12$ for a real Gaussian channel, which
rescales the Lagrange multiplier below without changing the optimal
allocation.) To maximize the total rate, we solve

$$
\max_{\mathbf{P}}\\; U(\mathbf{P}) = \sum_{i=1}^n \log\left(1 + \frac{P_i}{N_i}\right)
\quad \textrm{subject to} \quad P_i \ge 0, \\;\\; \sum_i P_i = P.
$$

<p align="right">(35.7.13)</p>

<a id="eq_mdl-opt-waterfilling" name="eq_mdl-opt-waterfilling"></a>

Maximizing the concave function $U$ is equivalent to minimizing the convex
function $-U$ under affine constraints. Because a strictly positive feasible
allocation exists, Slater's condition holds, and the KKT conditions are both
necessary and sufficient. Introducing a multiplier $\nu$ for the budget
equality $\sum_i P_i - P = 0$ and multipliers $\lambda_i \ge 0$ for the
nonnegativity constraints $-P_i \le 0$, stationarity of the Lagrangian of $-U$
reads

$$
\frac{1}{N_i + P_i} = \nu - \lambda_i .
$$

Now read off the two cases. Whenever channel $i$ receives positive power
($P_i \gt  0$), complementary slackness forces $\lambda_i = 0$, so
$N_i + P_i = 1/\nu$: every active channel ends up at the exact same total
level $1/\nu$. Whenever channel $i$ receives no power ($P_i = 0$), dual
feasibility $\lambda_i = \nu - 1/N_i \ge 0$ requires $N_i \ge 1/\nu$. Writing
$\theta = 1/\nu$ for this common threshold, the optimal allocation takes the
compact form

$$
P_i^\star = \max(\theta - N_i,\\, 0),
\qquad \textrm{with } \theta \textrm{ set by } \sum_i \max(\theta - N_i,\\, 0) = P.
$$

This is the classic **water-filling** rule. Imagine each channel as a basin
whose floor sits at height $N_i$, and pour a volume $P$ of water into the
collection of basins. As [Figure: Water-filling for the noise floors and budget in the code cell below…](#fig_mdl-opt-water-filling) illustrates, the
water settles to a uniform surface level $\theta$, pouring the most power into
the quietest channels and leaving any basin whose floor exceeds $\theta$
completely dry. Because $\sum_i \max(\theta - N_i, 0)$ is continuous, piecewise
linear, zero for $\theta \le \min_i N_i$, and strictly increasing for
$\theta \gt  \min_i N_i$, any budget $P \gt  0$ determines a unique water level
$\theta$, which bisection finds effortlessly. (The simplex projection in
[Projections and Projected Gradient Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-projected-gd) has the same threshold structure inverted:
subtract a common level from each coordinate and clip at zero.)

![Water-filling for the noise floors and budget in the code cell below: pouring $P=3$ units of power into basins with floors at $N_i$ fills the three quietest channels to the common level $\theta=1/\nu^\star\approx1.43$, allocating $P_i^\star=\theta-N_i$ to each, while the two basins with floors above $\theta$ receive nothing, as complementary slackness requires.](img/mdl-opt-water-filling.svg)

<a id="fig_mdl-opt-water-filling" name="fig_mdl-opt-water-filling"></a>

The shadow-price proposition gives $\nu^\star$ an immediate engineering
meaning. Since maximizing $U$ is minimizing $-U$, relaxing the budget from $P$
to $P + v$ changes $-U^\star$ at rate $-\nu^\star$, so
$\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$: the optimal
multiplier is the extra communication rate gained per unit of additional power.
Let us compute the water-filling allocation for five channels and check this
shadow-price prediction against finite differences at $P \pm 10^{-4}$.

<a id="constrained-water-filling" name="constrained-water-filling"></a>

```python
N = np.array([0.1, 0.4, 0.8, 1.6, 2.5])       # channel noise levels
P = 3.0                                       # total power budget

def water_fill(P, N, steps=60):
    lo, hi = N.min(), N.min() + P             # bracket for the water level
    for _ in range(steps):                    # bisection on the level theta
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.maximum(0, mid - N).sum() < P else (lo, mid)
    theta = 0.5 * (lo + hi)
    return theta, np.maximum(0.0, theta - N)

theta, power = water_fill(P, N)
print('water level theta =', f'{theta:.6f}', ' P* =', power.round(4),
      ' total =', f'{power.sum():.6f}')
print('wet channels at the common level:', (N + power)[power > 0].round(6))
print('dry channels above the level:    ', bool((N[power == 0] >= theta).all()))
rate = lambda power: np.log(1.0 + power / N).sum()
dP = 1e-4                                     # shadow price, two ways
nu = 1.0 / theta
sens = (rate(water_fill(P + dP, N)[1]) - rate(water_fill(P - dP, N)[1])) / (2 * dP)
print(f'nu = 1/theta = {nu:.6f} vs finite-difference dU*/dP = {sens:.6f}')
```

The power budget is met to machine precision, the three active channels all sit
at the common level $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$, and the
noisy channels at $1.6$ and $2.5$ stay dry, just as dual feasibility requires.
Moreover, the multiplier $\nu^\star = 1/\theta = 0.697674$ matches the
finite-difference sensitivity $\mathrm{d}U^\star / \mathrm{d}P$ to all six
printed digits.

#### An Explicit Duality Gap <a id="subsec_mdl-explicit-duality-gap" name="subsec_mdl-explicit-duality-gap"></a>

Weak duality holds for every problem, but strong duality does not. A
one-dimensional nonconvex example makes the gap concrete. Over the domain
$\mathcal{D} = [0, 1]$, consider

$$
\min_{x \in [0, 1]}\\; f(x) = -x^2
\quad \textrm{subject to} \quad g(x) = x - \tfrac12 \le 0 .
$$

Because $f(x) = -x^2$ is concave rather than convex, the problem is nonconvex.
The feasible set is $[0, \tfrac12]$, and the minimum sits at the right
endpoint, $p^\star = f(\tfrac12) = -\tfrac14$. We dualize only the constraint
$g(x) \le 0$, keeping $\mathcal{D} = [0, 1]$ as a hard domain constraint so
that the infimum in [Eq. 35.7.2](32_chapter_mdl-optimization-07-duality.md#eq_mdl-opt-dual-function) runs over $[0, 1]$ (weak
duality applies unchanged). For any $\lambda \ge 0$, the Lagrangian
$\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ is concave in $x$, so
its minimum on $[0, 1]$ must occur at one of the two endpoints:
$\mathcal{L}(0, \lambda) = -\lambda/2$ or
$\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Therefore,

$$
q(\lambda) = \min\\!\left(-\frac{\lambda}{2},\\; \frac{\lambda}{2} - 1\right),
$$

which is piecewise linear and concave, as guaranteed. The two lines intersect
at $\lambda^\star = 1$, where $d^\star = -\tfrac12 \lt  -\tfrac14 = p^\star$: a
strict duality gap of $\tfrac14$. Let us plot $q(\lambda)$ alongside $p^\star$
to compare this nonconvex dual curve with the clipping plot from the start of
the section.

<a id="constrained-duality-gap" name="constrained-duality-gap"></a>

```python
xs = np.linspace(0.0, 1.0, 4001)              # the domain D = [0, 1]
fx, gx = -xs**2, xs - 0.5                     # objective and constraint on D
p_star = fx[gx <= 0.0].min()                  # primal optimum: -1/4
lams = np.linspace(0.0, 3.0, 601)
q = np.array([(fx + lam * gx).min() for lam in lams])  # dual function on D
d_star, lam_star = q.max(), lams[q.argmax()]
print(f'p* = {p_star:.4f},  d* = {d_star:.4f} at lambda = {lam_star:.2f},'
      f'  gap = {p_star - d_star:.4f}')
d2l.plot(lams, [q, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'primal optimum p*'])
```

Unlike the clipping curve, which rose smoothly to touch $p^\star$, this tent
peaks at $-\tfrac12$, a full quarter below the primal optimum. Notice that a
strictly feasible point certainly exists—$x = \tfrac14$ lies in the interior of
$\mathcal{D}$ with $g(\tfrac14) = -\tfrac14 \lt  0$—so the gap is caused entirely
by the lack of convexity, not by a failure of Slater's condition. Returning to
panel (b) of [Figure: The supporting-line geometry of duality](32_chapter_mdl-optimization-07-duality.md#fig_mdl-opt-primal-dual-gap), the image curve
$\\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\\}$ bends downward, so
no supporting line below $\mathcal{A}$ can reach $(0, p^\star)$; the highest
one, of slope $-1$, certifies only $-\tfrac12$.

Two open challenges remain. First, for a nonconvex problem, the dual can bound
the optimum but need not reach it. Second, even when a saddle point exists,
updating $\mathbf{x}$ and $\boldsymbol{\lambda}$ simultaneously can fail to
converge, a central difficulty in minimax training. While training an entire
deep network is nonconvex, many of its building blocks (projections, clipped
updates, last-layer fits, and convex trust-region subproblems) are convex, and
everything in this section applies directly to them. So far, however, every
derivation in this chapter has assumed exact real arithmetic; in the next
section we turn to what happens when finite floating-point precision, rather
than the optimization algorithm itself, determines the answer.

### Summary <a id="summary-7" name="summary-7"></a>

For any constrained optimization problem, the Lagrange dual function
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
is concave and satisfies weak duality, $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$,
so every choice of $\boldsymbol{\lambda} \succeq 0$ certifies a lower bound on
the primal optimum. When the primal problem is convex and satisfies Slater's
condition (a strictly feasible point for all non-affine inequalities), strong
duality closes the gap ($d^\star = p^\star$) and attained primal--dual optima
form a saddle point of the Lagrangian. For linear constraints, the dual reduces
to the convex conjugate,
$q(\boldsymbol{\lambda}) = -f^\ast(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$,
which turns conjugate pairs such as log-sum-exp and negative entropy directly
into dual formulations. Under strong duality, the optimal multipliers act as
shadow prices ($\lambda_i^\star = -\partial p^\star / \partial u_i$ and
$\nu_j^\star = -\partial p^\star / \partial v_j$ wherever $p^\star$ is
differentiable), explaining why weight decay matches a norm constraint for
convex losses, why SVM multipliers vanish off the support vectors, and why the
water-filling multiplier $1/\theta$ measures communication rate per unit of
power. Without convexity, a strict duality gap can remain, as shown by
minimizing $-x^2$ on $[0, 1]$ subject to $x \le \tfrac12$.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_mdl-convexity-conjugate-pairs" name="ex_mdl-convexity-conjugate-pairs"></a>**Conjugate pairs.** Compute each conjugate
   from [Eq. 35.7.6](32_chapter_mdl-optimization-07-duality.md#eq_mdl-opt-conjugate).
    1. $f(\mathbf{x}) = \lambda\\|\mathbf{x}\\|_1$ with $\lambda \gt  0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ with
       $\mathbf{A} \succ 0$. What does the Fenchel--Young inequality
       [Eq. 35.7.7](32_chapter_mdl-optimization-07-duality.md#eq_mdl-opt-fenchel-young) state for this pair?
    1. The softplus $f(t) = \log(1 + e^t)$ on $\mathbb{R}$. The binary
       cross-entropy of a logit $t$ against a soft label $p \in [0, 1]$ is
       $\log(1 + e^t) - pt$. Use Fenchel--Young to show that it is at least
       the binary entropy $H(p) = -p\log p - (1-p)\log(1-p)$, with equality
       exactly when $p = 1/(1 + e^{-t})$, the sigmoid of $t$. Write the
       difference as a KL divergence.
    1. The double well $\phi_0(x) = (x^2 - 1)^2$ of
       [Recognizing Convexity](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-recognizing-convexity) (the function $\phi$ there
       without its tilt $x/2$) is not convex. Find its convex envelope
       $\phi_0^{\ast\ast}$ and the set on which $\phi_0^{\ast\ast} \lt  \phi_0$.

   *Adapted from Boyd and Vandenberghe,
   [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/),
   Examples 3.22 and 3.26.*

1. <a id="ex_mdl-lagrangian-duality-max-entropy" name="ex_mdl-lagrangian-duality-max-entropy"></a>**Maximum entropy and temperature.** The entropy of a probability vector
   $\mathbf{p} \in \mathbb{R}^n$ is $H(\mathbf{p}) = -\sum_i p_i \log p_i$.
   This exercise derives the softmax from the constraint side.
    1. Maximize $H$ subject to $\sum_i p_i = 1$ with one Lagrange
       multiplier, ignoring the sign constraints $p_i \ge 0$. Show that the
       only stationary point is the uniform distribution. Why does ignoring
       the sign constraints not change the answer?
    1. Fix scores $s_1, \ldots, s_n$, not all equal, and a target $\bar s$
       strictly between $\min_i s_i$ and $\max_i s_i$, and add the constraint
       $\sum_i p_i s_i = \bar s$. Show that the maximizer is
       $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ for a scalar $\beta$
       determined by the multiplier of the score constraint. Show that the
       mean score under $\mathrm{softmax}(\beta\mathbf{s})$ increases strictly
       with $\beta$, so that exactly one $\beta$ meets the target.
    1. Let $H^\star(\bar s)$ be the maximal entropy. Show that
       $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, so that the multiplier
       prices the score constraint as the multiplier of
       [The Closest Point on a Hyperplane](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-closest-point) prices the offset $b$. For which
       targets $\bar s$ is $\beta$ negative? What happens to the softmax
       temperature $1/\beta$ as $\bar s$ approaches $\max_i s_i$?

1. **A dual certificate for $\ell_1$ minimization.** Basis pursuit,

   $$\min_{\mathbf{x}}\\; \\|\mathbf{x}\\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   with $\mathbf{A} \in \mathbb{R}^{m \times n}$ and $m \lt  n$, selects a sparse
   solution of an underdetermined linear system. Its constraints are affine,
   so Slater's condition needs only a feasible point and gives
   $d^\star = p^\star$ whenever the system has a solution. The conjugate of
   $\\|\cdot\\|_1$ is the indicator of the box
   $\\{\mathbf{y} : \\|\mathbf{y}\\|_\infty \le 1\\}$.
    1. Use the equality form of [Eq. 35.7.8](32_chapter_mdl-optimization-07-duality.md#eq_mdl-opt-dual-conjugate) to show
       that, after replacing $\boldsymbol{\nu}$ by $-\boldsymbol{\nu}$, the
       dual problem is $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$
       subject to $\\|\mathbf{A}^\top \boldsymbol{\nu}\\|_\infty \le 1$.
    1. Solve both problems by hand for $\mathbf{A} = (1\\;\\; 2)$ and $b = 2$,
       and check $d^\star = p^\star$.
    1. Let $\mathbf{x}^\star$ and $\boldsymbol{\nu}^\star$ be optimal. Show
       that $x_i^\star = 0$ wherever
       $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| \lt  1$, and that
       $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$
       wherever $x_i^\star \neq 0$. A candidate $\mathbf{x}$ with
       $\mathbf{A}\mathbf{x} = \mathbf{b}$ is given. Which conditions must a
       vector $\boldsymbol{\nu}$ satisfy to certify that $\mathbf{x}$ is
       optimal without solving the problem?

1. <a id="ex_mdl-constrained-optimization-duality-offset-folded-svm-dual" name="ex_mdl-constrained-optimization-duality-offset-folded-svm-dual"></a>**Support vectors and the dual value.** For the offset-folded SVM dual
   [Eq. 35.7.12](#eq_mdl-opt-svm-dual-folded), let $\boldsymbol{\alpha}^\star$ be
   optimal and
   $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Show that $\sum_i \alpha_i^\star = \\|\tilde{\mathbf{w}}^\star\\|^2$ by
       writing the KKT conditions of the dual over the orthant. Conclude that
       the dual optimal value equals the primal value
       $\tfrac12 \\|\tilde{\mathbf{w}}^\star\\|^2$.
    1. Show that deleting a training point with $\alpha_j^\star = 0$ leaves
       the remaining multipliers optimal for the smaller problem and leaves
       $\tilde{\mathbf{w}}^\star$ unchanged. In leave-one-out validation, each
       of the $n$ points is classified by the SVM trained on the other
       $n - 1$ points. Conclude that the leave-one-out error rate is at most
       the fraction of points with $\alpha_i^\star \gt  0$, for every optimal
       $\boldsymbol{\alpha}^\star$. Which optimal $\boldsymbol{\alpha}^\star$
       gives the best bound?
    1. [code] The matrix $\mathbf{Q}$ of the SVM cell has rank $3$. Let $S$
       be the four indices with $\alpha_i^\star \gt  0$ and $\mathbf{G}_S$ the
       corresponding rows of `G`. Find a nonzero $\mathbf{d} \in \mathbb{R}^4$
       with $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (use `np.linalg.svd` of
       $\mathbf{G}_S^\top$), and move $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ in
       each direction until a coordinate reaches zero. Verify that both
       endpoints are dual feasible, have dual value $\tfrac{41}{98}$, and give
       the same $\tilde{\mathbf{w}}^\star$. Which margin-$1$ point has
       $\alpha_i = 0$ at each endpoint? What does this say about reading
       "support vector" off the multipliers? (You should find the endpoints
       $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ and
       $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$.)

1. <a id="ex_mdl-lagrangian-duality-descent-ascent" name="ex_mdl-lagrangian-duality-descent-ascent"></a>[code] **Gradient descent--ascent.** ● Primal--dual methods and GAN
   training update the minimizing variable by gradient descent and the
   maximizing variable by gradient ascent at the same time.
    1. For the bilinear game $\min_x \max_y\\, xy$, whose saddle point is the
       origin, write simultaneous descent--ascent,
       $x \leftarrow x - \eta y$ and $y \leftarrow y + \eta x$, as a linear
       map. Show that every nonzero start spirals away from the saddle for
       every $\eta \gt  0$. Show that the alternating version, in which the
       $y$-update uses the new $x$, is a linear map with determinant $1$.
       What do its iterates do for $\eta \lt  2$?
    1. Run simultaneous descent--ascent on the Lagrangian
       $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$
       of the closest-point problem of [The Closest Point on a Hyperplane](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-closest-point), here
       with $\mathbf{a} = (1, 2)$, $b = 1$, and the start
       $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Find the step sizes for which the
       iterates converge to
       $(\mathbf{x}^\star, \nu^\star)$. Derive them from the eigenvalues of
       the update acting on the pair
       $(\mathbf{a}^\top \mathbf{x} / \\|\mathbf{a}\\|, \nu)$ and on the
       components of $\mathbf{x}$ orthogonal to $\mathbf{a}$.
    1. Add $\tfrac{\epsilon}{2} x^2$ with $0 \lt  \epsilon \le 2$ to the
       objective of the bilinear game. For which step sizes does simultaneous
       descent--ascent converge now? Which term of the Lagrangian of the
       previous part plays the role of $\epsilon$?

1. <a id="ex_mdl-lagrangian-duality-penalty-nonconvex" name="ex_mdl-lagrangian-duality-penalty-nonconvex"></a>[code] **Penalty versus constraint without convexity.** ● For a convex
   loss, [Weight Decay and Norm Constraints](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-weight-decay-duality) shows that weight decay and
   a norm constraint trace the same solutions. Take instead the nonconvex
   one-dimensional loss $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, whose local
   minima lie near $w = 1.16$ and $w = 3.11$.
    1. On a fine grid of $w$, compute the penalized minimizers
       $w_\lambda = \mathrm{argmin}_w\\, \ell(w) + \tfrac\lambda2 w^2$ for
       $\lambda$ on a logarithmic grid, and the constrained optimum
       $p^\star(r) = \min \\{\ell(w) : w^2 \le r^2\\}$ for $r \in [0, 3.2]$. Plot
       the points $(w_\lambda^2, \ell(w_\lambda))$ on top of the curve
       $(r^2, p^\star(r))$. Which budgets $r$ are never the norm $|w_\lambda|$
       of a penalized minimizer?
    1. Show that $w_\lambda$ minimizes $\ell(w) + \tfrac\lambda2 w^2$ if and
       only if the line of slope $-\tfrac\lambda2$ through
       $(w_\lambda^2, \ell(w_\lambda))$ lies below every point of the set
       $\\{(w^2, \ell(w)) : w \in \mathbb{R}\\}$. Use this and the
       supporting-line picture of [Figure: The supporting-line geometry of duality](32_chapter_mdl-optimization-07-duality.md#fig_mdl-opt-primal-dual-gap) to
       explain the missing budgets.
    1. Pick a budget $r$ in the missing range at which the constraint is
       active. Compute the KKT multiplier $\lambda$ of the constrained
       solution, with the constraint written $\tfrac12 w^2 \le \tfrac12 r^2$
       as in the text, and find a point where the penalized objective with this
       $\lambda$ is lower. Compute the duality gap $p^\star(r) - d^\star(r)$
       of the constrained problem.

1. <a id="ex_mdl-lagrangian-duality-entropic-ot" name="ex_mdl-lagrangian-duality-entropic-ot"></a>[extended] **Entropic optimal transport.** ●● Given probability vectors
   $\mathbf{p} \in \mathbb{R}^n$ and $\mathbf{r} \in \mathbb{R}^m$ and a cost
   matrix $\mathbf{C} \in \mathbb{R}^{n \times m}$, optimal transport finds
   the cheapest plan $\boldsymbol{\Gamma}$ that moves the mass $\mathbf{p}$ to
   the mass $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \\;\\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   a linear program with $nm$ variables. Entropic regularization
   (Cuturi, 2013) adds $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$
   to the objective, with $\varepsilon \gt  0$; let $\boldsymbol{\Gamma}_\varepsilon$
   be the regularized optimum. Its solution by Sinkhorn iterations is used to
   compare distributions (Peyre & Cuturi, 2019).
    1. Form the Lagrangian with the terms
       $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$
       for the marginal constraints. Show that
       $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\\, \mathbf{K}\\, \mathrm{diag}(\mathbf{v})$
       with $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$,
       and $v_j = e^{\psi_j / \varepsilon}$. Why can the sign constraints
       $\Gamma_{ij} \ge 0$ be left out of the Lagrangian?
    1. Show that the dual function is

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       and that maximizing it exactly over $\boldsymbol{\phi}$ with
       $\boldsymbol{\psi}$ fixed gives the Sinkhorn update
       $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$, elementwise.
       Conclude that Sinkhorn's algorithm is block-coordinate ascent on a
       concave function and that its dual value never decreases. Why is every
       dual value a lower bound on $\mathrm{OT}$?
    1. Let $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$,
       and grant that every feasible plan satisfies
       $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$.
       Show that
       $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Let the costs lie in $[0, 1]$. In float64, $e^{-x}$ rounds to zero
       for $x$ above about $745$. For which $\varepsilon$ can entries of
       $\mathbf{K}$ vanish, and what then happens to the multiplicative
       updates $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$? Explain why
       updating $\boldsymbol{\phi}$ and $\boldsymbol{\psi}$ directly, with a
       log-sum-exp in place of the products with $\mathbf{K}$, avoids the
       problem.

1. <a id="ex_mdl-lagrangian-duality-ridge-dual" name="ex_mdl-lagrangian-duality-ridge-dual"></a>[code] **The dual of ridge regression.** Write
   $\min_{\mathbf{w}}\tfrac12\\|\mathbf{A}\mathbf{w} - \mathbf{b}\\|^2 + \tfrac\lambda2\\|\mathbf{w}\\|^2$,
   with $\mathbf{A} \in \mathbb{R}^{n \times d}$, as
   $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\\|\mathbf{z}\\|^2 + \tfrac\lambda2\\|\mathbf{w}\\|^2$
   subject to $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$,
   with multiplier $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Minimize the Lagrangian over $\mathbf{z}$ and $\mathbf{w}$ to get
       $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$,
       and the dual function
       $q(\boldsymbol{\alpha}) = -\tfrac12\\|\boldsymbol{\alpha}\\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$.
       Why does strong duality hold?
    1. Maximize $q$ to get
       $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$
       and
       $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$.
       Explain why the solution is a combination of the rows of $\mathbf{A}$,
       as the SVM weight vector is a combination of the data points, and why
       the data enter only through $\mathbf{A}\mathbf{A}^\top$.
    1. For $n = 20$ examples and $d = 50$ features, verify numerically that
       the primal solve
       $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$
       and the dual formula agree to about $10^{-14}$, and that the primal and
       dual values coincide. Which solve is cheaper when $n \ll d$? What does
       replacing $\mathbf{A}\mathbf{A}^\top$ by a kernel matrix give?

[Discussions](https://d2l.discourse.group/t/36860)

