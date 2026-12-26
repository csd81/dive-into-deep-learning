# Linear Regression — Part 2 of 2

Part 2 of 2 of [Linear Regression](07_chapter_linear-regression.md).

## Generalization <a id="sec_generalization_basics" name="sec_generalization_basics"></a>

Imagine two college students, Ellie and Irene, preparing for a statistics final exam by practicing on past exams. Ellie memorizes every past question and its exact numerical answer word for word; scored on those practice exams, she gets 100%. Irene instead works to understand the underlying concepts and formulas; she gets 92% on the practice questions because of occasional arithmetic slips, yet when the real final exam arrives with brand-new problems, Irene scores 90% while Ellie flounders.

Machine learning models face the same divide. Our ultimate goal is never simply to score well on the finite *training set* we already have; it is to make accurate predictions on unseen examples drawn from the broader population, a property called *generalization*. In our synthetic linear regression earlier, we fitted 3 parameters to 1,000 examples, so memorization was impossible and training loss tracked validation loss closely. Once a model class becomes rich enough to bend around individual data points, however, driving training error to zero can make predictions on new data *worse*. In this section, we formalize the distinction between training error and generalization error, demonstrate *underfitting* and *overfitting* through polynomial curve fitting, unpack the *bias--variance decomposition*, and introduce *validation sets* and *$K$-fold cross-validation* for principled model selection.

<a id="generalization-polynomial-curve-fitting-1" name="generalization-polynomial-curve-fitting-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Training Error and Generalization Error <a id="subsec_empirical-risk-and-risk" name="subsec_empirical-risk-and-risk"></a>

In supervised learning, we assume that both our training examples and the future test examples we will encounter at deployment are drawn independently from the same underlying probability distribution $P(\mathbf{x}, y)$—the *independent and identically distributed* (i.i.d.) assumption.

Given a finite training dataset $\mathcal{D} = \\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\\}$ of $n$ examples drawn i.i.d. from $P$, the *training error* (or *empirical risk*) of a predictor $f$ under loss $l$ is the sample average over $\mathcal{D}$:

$$R\_{\textrm{emp}}[f] = \frac{1}{n} \sum\_{i=1}^n l\left(\mathbf{x}^{(i)}, y^{(i)}, f(\mathbf{x}^{(i)})\right).$$

<p align="right">(2.6.1)</p>

<a id="eq_empirical-risk-min" name="eq_empirical-risk-min"></a>

By contrast, the *generalization error* (or *true risk* / *population risk*) is the expected loss on a fresh example $(\mathbf{x}, y)$ drawn from $P$:

$$R[f] = \mathbb{E}\_{(\mathbf{x}, y) \sim P}\Big[l\big(\mathbf{x}, y, f(\mathbf{x})\big)\Big] = \int l\big(\mathbf{x}, y, f(\mathbf{x})\big)\\, dP(\mathbf{x}, y).$$

<p align="right">(2.6.2)</p>

<a id="eq_true-risk" name="eq_true-risk"></a>

We want to find a function $f$ that minimizes the true risk $R[f]$, yet we never have direct access to the distribution $P$: we only observe the finite sample $\mathcal{D}$, so our training algorithm minimizes $R\_{\textrm{emp}}[f]$ instead (*empirical risk minimization*).

Why can $R\_{\textrm{emp}}[\hat{f}]$ underestimate $R[\hat{f}]$ so severely? If we picked a *fixed* function $f$ in advance, before looking at $\mathcal{D}$, then by the law of large numbers $R\_{\textrm{emp}}[f]$ would be an unbiased estimate of $R[f]$ with fluctuations of order $1/\sqrt{n}$. However, our trained model $\hat{f}$ is *not* fixed independent of $\mathcal{D}$: it was specifically selected from an entire model class $\mathcal{F}$ to minimize error on $\mathcal{D}$. Whenever $\mathcal{F}$ is flexible enough to latch onto accidental noise quirks in $\mathcal{D}$, the training error $R\_{\textrm{emp}}[\hat{f}]$ becomes optimistically biased downward relative to the true risk $R[\hat{f}]$ (Exercise [Optimism of the training error](#ex_generalization-optimism)). To measure $R[\hat{f}]$ honestly, we must evaluate $\hat{f}$ on an independent held-out *test set* (or *validation set*) $\mathcal{D}'$ that played no role in fitting its parameters.

### Underfitting and Overfitting <a id="underfitting-and-overfitting" name="underfitting-and-overfitting"></a>

Comparing training error against validation error diagnoses two opposite failure modes:

- **Underfitting (high bias):** The model is too rigid to capture the true underlying trend in the data, so *both* training error and validation error remain high and close together.
- **Overfitting (high variance):** The model is so flexible relative to the dataset size that it fits the random noise in the training examples in addition to the signal; training error becomes tiny while validation error climbs much higher, opening a large *generalization gap* $R[\hat{f}] - R\_{\textrm{emp}}[\hat{f}]$.

#### Polynomial Curve Fitting <a id="subsec_polynomial-curve-fitting" name="subsec_polynomial-curve-fitting"></a>

We can watch underfitting, balanced fitting, and catastrophic overfitting unfold without leaving linear regression. Suppose a scalar input $x$ is drawn uniformly from $[-1, 1]$ and the true label is generated by a smooth curve plus Gaussian noise,

$$y = f^\ast(x) + \epsilon, \qquad f^\ast(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2),$$

with $\sigma = 0.1$. Note that the irreducible population noise floor for the squared error $(\hat{y} - y)^2$ is $\sigma^2 = 0.01$: even the true function $f^\ast(x)$ incurs an expected squared error of $0.01$ because of the unpredictable noise $\epsilon$.

To fit a curved function using linear regression, we map the scalar input $x$ to a vector of monomial *polynomial features* $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. A degree-$k$ polynomial

$$\hat{y} = \sum\_{j=0}^k w\_j x^j$$

is nonlinear in $x$, yet **linear in the weights $\mathbf{w} = (w\_0, \ldots, w\_k)^\top$**. Thus we can fit any degree-$k$ polynomial on $n$ training points by constructing the Vandermonde design matrix $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ with entries $X\_{ij} = (x^{(i)})^j$ and calling `lstsq` (just as we did in [The Normal Equations](07_chapter_linear-regression-01-linear-regression.md#subsec_linear-regression-analytic-solution)). Let us generate $n = 20$ training points and $1{,}000$ test points (enough to estimate test error accurately), and then compare three degrees: $k = 1$ (a straight line), $k = 3$ (a cubic), and $k = 19$ (a degree-19 polynomial with $20$ parameters for $20$ points):

<a id="generalization-polynomial-curve-fitting-2" name="generalization-polynomial-curve-fitting-2"></a>

```python
def target(x):
    """The cubic f* that generates the labels."""
    return 5 + 1.2 * x - 3.4 * x**2 + 5.6 * x**3

def make_data(rng, n, sigma):
    """Draw n inputs uniformly from [-1, 1] and label them by the noisy cubic."""
    x = rng.uniform(-1, 1, n)
    return x, target(x) + rng.normal(0, sigma, n)

sigma = 0.1                               # standard deviation of the noise
rng = np.random.default_rng()             # a new random draw on every run
x_train, y_train = make_data(rng, 20, sigma)  # few, so high degrees overfit
x_test, y_test = make_data(rng, 1000, sigma)
```

Below, `features(x, d)` builds the design matrix $[1, x, \ldots, x^d]$,
`fit_degree` finds the exact least-squares weights, and `mse` computes the plain
mean squared error (omitting the factor of $\frac{1}{2}$ so the noise floor sits
neatly at $\sigma^2 = 0.01$):

<a id="generalization-polynomial-curve-fitting-3" name="generalization-polynomial-curve-fitting-3"></a>

```python
def features(x, d):
    """Design matrix whose columns are the powers x^0, x^1, ..., x^d."""
    return x.reshape(-1, 1) ** np.arange(d + 1)

def fit_degree(x, y, d):
    """Least-squares weights of the degree-d polynomial fitted to (x, y)."""
    return np.linalg.lstsq(features(x, d), y, rcond=None)[0]

def mse(w, x, y):
    """Mean squared error of the polynomial with weights w on (x, y)."""
    return ((features(x, len(w) - 1) @ w - y) ** 2).mean()
```

Let us plot the fits of degree $1$, $3$, and $19$ against the $20$ noisy training points and the true cubic:

<a id="generalization-polynomial-curve-fitting-6" name="generalization-polynomial-curve-fitting-6"></a>

```python
xs = np.linspace(-1, 1, 200)
_, axes = d2l.plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, d in zip(axes, (1, 3, 19)):
    w = fit_degree(x_train, y_train, d)
    d2l.plot([xs, xs, x_train], [target(xs), features(xs, d) @ w, y_train],
             xlabel='x', ylim=(-7, 11), fmts=('--', '-', 'o'),
             legend=['cubic', 'fit', 'training data'] if d == 1 else None,
             axes=ax)
    ax.set_title(f'degree {d}')
```

Those three panels tell the whole story of the two classic failure modes of
supervised learning:

- **Degree $k = 1$ (underfitting):** A straight line cannot bend to follow the S-shaped cubic; it misses training and test points alike.
- **Degree $k = 3$ (well matched):** A cubic has exactly the flexibility of $f^\ast$; its fit is nearly indistinguishable from the true curve.
- **Degree $k = 19$ (overfitting):** With $k + 1 = 20$ parameters and $n = 20$ distinct training points, the polynomial has enough degrees of freedom to interpolate every single training point (Exercise [Exact polynomial regression](#ex_generalization-exact-polynomial)). Between the data points, however, the curve oscillates wildly, sending the test error soaring by orders of magnitude.

What happens to the learned weights $w\_j$ themselves when the polynomial overfits? Let us print the training error, the test error, and the largest weight magnitude $\max\_j |\hat{w}\_j|$ for each of the three degrees:

<a id="generalization-polynomial-curve-fitting-4" name="generalization-polynomial-curve-fitting-4"></a>

```python
for d in (1, 3, 19):
    w = fit_degree(x_train, y_train, d)
    print(f'degree {d:2d}: train {mse(w, x_train, y_train):.2g}, '
          f'test {mse(w, x_test, y_test):.2g}, '
          f'largest |weight| {np.abs(w).max():.2g}')
```

Although exact numbers vary slightly with each random draw, the contrast is
dramatic. Degree $1$ suffers large errors on both splits (a test MSE around $2$,
roughly $200\times$ the $\sigma^2 = 0.01$ noise floor). Degree $3$ pushes both
training and test errors right down to the $\sigma^2 = 0.01$ floor, with its
largest weight sitting near the true leading coefficient $5.6$. Degree $19$ drives
training error far below the noise floor—essentially to zero—while its test error
explodes by many orders of magnitude. Look at its weights to see the mechanism:
degree $19$ relies on huge positive and negative coefficients that
delicately cancel at the $20$ training inputs and blow up everywhere else.

Sweeping across every degree from $1$ to $19$ maps out the full transition on a
logarithmic scale:

<a id="generalization-polynomial-curve-fitting-5" name="generalization-polynomial-curve-fitting-5"></a>

```python
degrees = list(range(1, 20))
weights = [fit_degree(x_train, y_train, d) for d in degrees]
train_err = [mse(w, x_train, y_train) for w in weights]
test_err = [mse(w, x_test, y_test) for w in weights]
d2l.plot(degrees, [train_err, test_err], xlabel='polynomial degree',
         ylabel='mean squared error', legend=['train', 'test'],
         yscale='log', ylim=(1e-4, 1e3))
```

As $k$ increases, the training error decreases monotonically (since adding $x^{k+1}$ only enlarges the subspace of functions available to least squares), plunging far below $\sigma^2$ by $k = 19$. The test error, by contrast, traces a classic **U-shaped curve**: it drops steeply to its minimum at $k = 3$ (or a nearby degree) as underfitting disappears, and then climbs by orders of magnitude as extra powers of $x$ fit the random noise in our 20 training points. Because $x^{17}$ and $x^{19}$ look almost identical on $[-1, 1]$, the high-degree fit cancels giant positive multiples of one against giant negative multiples of the other to thread the 20 noisy points, an instability that we cure directly with weight decay in [Section 2.7](#sec_weight_decay).

#### Bias and Variance <a id="bias-and-variance" name="bias-and-variance"></a>

Why does model complexity produce a U-shaped generalization curve? Let us decompose the expected squared error of a model $\hat{f}\_{\mathcal{D}}$ trained on a random dataset $\mathcal{D}$ at a test point $x$ where $y = f^\ast(x) + \epsilon$ (with $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$, and $\epsilon$ independent of $\mathcal{D}$). Write $\bar{f}(x) = \mathbb{E}\_{\mathcal{D}}[\hat{f}\_{\mathcal{D}}(x)]$ for the average predictor across all possible training sets of size $n$. Adding and subtracting $f^\ast(x)$ and $\bar{f}(x)$ inside $\mathbb{E}\_{\mathcal{D}, \epsilon}[(\hat{f}\_{\mathcal{D}}(x) - y)^2]$ and noting that the cross terms vanish yields the famous *bias--variance decomposition*:

$$
\begin{aligned}
\mathbb{E}\_{\mathcal{D}, \epsilon}\\!\left[\big(\hat{f}\_{\mathcal{D}}(x) - y\big)^2\right] &= \underbrace{\big(\bar{f}(x) - f^\ast(x)\big)^2}\_{\textrm{bias}^2(x)} \\
&\quad + \underbrace{\mathbb{E}\_{\mathcal{D}}\\!\left[\big(\hat{f}\_{\mathcal{D}}(x) - \bar{f}(x)\big)^2\right]}\_{\textrm{variance}(x)} + \underbrace{\sigma^2}\_{\textrm{noise}}.
\end{aligned}
$$

<p align="right">(2.6.3)</p>

<a id="eq_generalization-bias-variance" name="eq_generalization-bias-variance"></a>

Every model's expected test error is the sum of three nonnegative pieces:

1. **Squared bias $(\bar{f}(x) - f^\ast(x))^2$:** How far the *average* fitted model (even averaged over infinitely many training datasets) sits from the true function $f^\ast(x)$. Rigid models (like a straight line $k = 1$ on a cubic) have high bias.
2. **Variance $\mathbb{E}\_{\mathcal{D}}[(\hat{f}\_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** How sensitively the fitted model fluctuates from one random training sample $\mathcal{D}$ to the next. Overly flexible models ($k = 12$) swing wildly with every new draw of 20 points, suffering huge variance.
3. **Irreducible noise $\sigma^2$:** The variance of the label $y$ around $f^\ast(x)$ itself, which no predictor can ever beat.

In our polynomial experiment we can measure all three terms directly. Let us keep the $20$ training inputs fixed and redraw only their label noise. Because the least-squares weights depend linearly on $\mathbf{y}$ and the noise has mean zero, the average fit $\bar{f}$ is simply the fit to the noiseless labels $f^\ast(x^{(i)})$, which gives the squared bias exactly; refitting across $200$ independent draws of the training noise estimates the variance at every test point:

<a id="generalization-bias-variance-decomposition" name="generalization-bias-variance-decomposition"></a>

```python
noise = rng.normal(0, sigma, (len(x_train), 200))   # 200 draws of the noise
bias2, var = [], []
for d in degrees:
    w_avg = fit_degree(x_train, target(x_train), d)               # average fit
    W = fit_degree(x_train, target(x_train)[:, None] + noise, d)  # fit per draw
    bias2.append(mse(w_avg, x_test, target(x_test)))
    var.append((features(x_test, d) @ W).var(axis=1).mean())
d2l.plot(degrees, [bias2, var, [sigma**2] * len(degrees),
                   np.add(bias2, var) + sigma**2],
         xlabel='polynomial degree', ylabel='mean squared error',
         fmts=('-', 'C1-.', 'g:', 'm--'), yscale='log', ylim=(1e-4, 1e3))
d2l.plt.legend(['bias$^2$', 'variance', r'noise $\sigma^2$',
                'expected test error'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

Look how cleanly the curves explain the U-shape of test error: squared bias is
large at degrees $1$ and $2$, then collapses to zero at degree $3$ (the first
family rich enough to contain the cubic). Variance, meanwhile, climbs with every
added degree, starting around $\sigma^2(k+1)/n$ (the noise variance scaled by
parameters per example; see exercise [Optimism of the training error](#ex_generalization-optimism)) and
eventually rising orders of magnitude past the noise floor. Underfitting is
error dominated by *bias*; overfitting is error dominated by *variance*. The
idealized trade-off shown in Figure: Training and test error against model complexity recurs across
classical statistics and machine learning: training error drops steadily with
complexity, while test error reaches its minimum at an intermediate sweet spot
(never dropping below $\sigma^2$).

![Training and test error against model complexity. To the left of the best complexity the model underfits and both errors are high; to the right it overfits, its training error falls below the noise level, and the generalization gap widens.](img/mdl-gen-capacity-error.svg)

<a id="fig_capacity_vs_error" name="fig_capacity_vs_error"></a>

#### Model Complexity <a id="model-complexity" name="model-complexity"></a>

As Figure: Training and test error against model complexity summarizes schematically, increasing model complexity (capacity) reduces bias while increasing variance. The optimal generalization performance sits at the sweet spot where the sum of squared bias and variance reaches its minimum. In classical parametric models, complexity is governed by the number of parameters $p$ and the magnitude of the weights $\\|\mathbf{w}\\|$; in deep learning ([Section 4.5](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_generalization_deep)), we will see how regularization, architecture design, and dataset scale reshape this curve.

#### Dataset Size <a id="dataset-size" name="dataset-size"></a>

Besides restricting model complexity, the most direct way to crush variance is to collect *more training data*. For a fixed polynomial degree $k$, fitting to $n = 1{,}000$ points instead of $n = 20$ averages out the random noise and pins down even high-degree coefficients cleanly (with estimation variance decaying as $(k + 1)\sigma^2 / n$). Let us watch how degrees $1$, $3$, and $19$ respond as we grow a fresh training set from $n = 20$ to $n = 1{,}000$ examples:

<a id="generalization-dataset-size" name="generalization-dataset-size"></a>

```python
for n in (20, 50, 100, 1000):
    x, y = make_data(rng, n, sigma)          # a fresh training set of size n
    errs = [mse(fit_degree(x, y, d), x_test, y_test) for d in (1, 3, 19)]
    print(f'n = {n:4d}: test error of degrees 1, 3, 19:',
          ', '.join(f'{e:.2g}' for e in errs))
```

Look at the contrast. Growing the dataset rescues the overfitting degree-19
polynomial dramatically: its test error plunges by orders of magnitude by
$n = 100$, and by $n = 1{,}000$ it matches the true cubic. Meanwhile, the
underfitting straight line barely budges (its test error remains stuck around
$2$): collecting more data shrinks *variance*, but it can never cure
*bias*. A model is never "too complex" in isolation; it is only too complex *relative to the signal and data available to constrain it*. That scaling principle is one major reason deep learning surged once massive digital datasets became commonplace, though deep networks will add important twists to the classical curve in [Section 4.5](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_generalization_deep).

### Model Selection <a id="subsec_generalization-model-selection" name="subsec_generalization-model-selection"></a>

#### Validation Sets <a id="validation-sets" name="validation-sets"></a>

In our synthetic experiment we knew $f^\ast(x)$ and generated 1,000 test points at will. In a real problem, how should we choose hyperparameters, such as the polynomial degree $k$, the learning rate $\eta$, or the weight decay strength $\lambda$?

We can never choose hyperparameters by minimizing training error, because training error always favors the most complex, memorization-prone model ($k = 19$). Nor should we tune hyperparameters by repeatedly consulting the final *test set*, which would leak test-set noise into our design choices ([Section 3.5](08_chapter_linear-classification-01-softmax-regression.md#chap_classification_generalization)). Instead, we partition our available data into three disjoint splits:

1. **Training set:** Used to fit the model parameters $(\mathbf{w}, b)$ for each candidate hyperparameter setting.
2. **Validation set:** Used to compare candidate hyperparameter settings and select the winner (*model selection*).
3. **Test set:** Held in a vault and evaluated *once* at the very end to report an unbiased estimate of the selected model's generalization error.

#### Cross-Validation <a id="cross-validation" name="cross-validation"></a>

When a dataset is small (say, $n = 20$ or $n = 100$ clinical records), carving off a fixed 20% validation set leaves too few examples to train on and too few to validate reliably. *$K$-fold cross-validation* (Figure: In $K$-fold cross-validation ($K = 5$ shown), the dataset is…) makes every example do double duty. We partition the dataset randomly into $K$ equal-sized disjoint subsets (*folds*) $\mathcal{D}\_1, \ldots, \mathcal{D}\_K$ (typically $K = 5$ or $K = 10$). In round $i \in \\{1, \ldots, K\\}$, we train the model from scratch on the $K - 1$ folds $\mathcal{D} \setminus \mathcal{D}\_i$ and evaluate its validation loss on the held-out fold $\mathcal{D}\_i$. Averaging the $K$ held-out losses gives the $K$-fold cross-validation score, and once the winning hyperparameter is chosen, we retrain the model on all $n$ examples. (In the extreme case $K = n$, called *leave-one-out cross-validation*, each fold is a single data point; for linear least squares, a remarkable algebraic identity computes all $n$ leave-one-out residuals from a *single* fit without retraining $n$ times—see Exercise [Leave-one-out shortcut](#ex_generalization-leave-one-out-shortcut).)

![In $K$-fold cross-validation ($K = 5$ shown), the dataset is partitioned into $K$ folds; each round holds out one fold for validation (orange) and trains on the remaining $K - 1$ folds.](img/mdl-mlp-kfold.svg)

<a id="fig_kfold_cv" name="fig_kfold_cv"></a>

Folds must come from a *random* permutation, because real datasets often arrive sorted, and with folds of only four points a single split is noisy. So `kfold_splits` below draws ten independent random partitions into $K = 5$ folds (*repeated* cross-validation), and `cv_error` averages the validation error of a polynomial fit over all of their folds:

<a id="generalization-cross-validation-1" name="generalization-cross-validation-1"></a>

```python
def kfold_splits(rng, n, K=5, repeats=10):
    """Random partitions of the indices 0, ..., n-1 into K folds."""
    return [np.array_split(rng.permutation(n), K) for _ in range(repeats)]

def cv_error(x, y, d, splits):
    """Validation error of the degree-d fit, averaged over all folds."""
    return np.mean([mse(fit_degree(np.delete(x, f), np.delete(y, f), d),
                        x[f], y[f]) for folds in splits for f in folds])
```

Let us select the polynomial degree using strictly the $20$ training examples, evaluating
every degree on the same folds for a fair comparison, and check how closely
that choice matches the true test-set optimum (which cross-validation never sees):

<a id="generalization-cross-validation-2" name="generalization-cross-validation-2"></a>

```python
splits = kfold_splits(rng, len(x_train))  # the same folds for every degree
cv_err = [cv_error(x_train, y_train, d, splits) for d in degrees]
print('cross-validation picks degree:', degrees[np.argmin(cv_err)])
print('lowest test error at degree:  ', degrees[np.argmin(test_err)])
```

Let us plot the 5-fold cross-validation curve right alongside the test-error
curve across all 19 degrees:

<a id="generalization-cross-validation-3" name="generalization-cross-validation-3"></a>

```python
d2l.plot(degrees, [test_err, cv_err], xlabel='polynomial degree',
         ylabel='mean squared error', fmts=('m--', 'g-.'), yscale='log',
         ylim=(1e-4, 1e3))
d2l.plt.legend(['test', '5-fold cross-validation'], ncol=2, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1));  # above the plot
```

Without ever glancing at the test set, repeated 5-fold cross-validation reliably
locates the bottom of the test-error bowl, usually selecting degree $3$ or
occasionally a nearby degree whose test error is nearly indistinguishable.
Near the minimum, the two
curves track within a small factor, with cross-validation naturally a bit noisier
since it averages over $20$ points instead of $1{,}000$. At high degrees both
curves shoot up by orders of magnitude. Cross-validation has a reason to rise
even earlier than the test error: each fold trains on only $16$ points rather
than $20$, so degree $15$ already interpolates all $16$ training points, and any
validation point near the edges of $[-1, 1]$ falls outside the fitted range
where high-degree polynomials explode. With a single draw of $20$ points,
however, either curve may be the first to rise.

How should we pick $K$? Because every fold trains on only a fraction
$(K - 1) / K$ of the dataset, its fitted model is slightly worse than a model
trained on all $n$ examples, giving $K$-fold cross-validation a slight pessimistic
bias (exercise [$K$-fold cross-validation](#ex_generalization-fold-cross-validation) works it out
exactly). Pushing $K = n$ (*leave-one-out* cross-validation) nearly eliminates
that bias. For a general learner, however, it demands $n$ separate fits per
candidate. And for an unstable learner such as a decision tree, where removing
a single example can change the whole model, its $n$ nearly identical training
sets can make the estimate noisier than that of a coarser split. This is why
$K = 5$ or $K = 10$ is the usual default when each fit is expensive
(Kohavi, 1995). Least squares is neither expensive nor unstable: a single
fit yields all $n$ leave-one-out residuals, and the fit changes smoothly with
the data.

Let us measure the bias and the noise for our cubic. On each of 500 fresh
training sets of 20 points, we fit the cubic to all 20 points and record its
test error, together with three estimates of that error that use the 20 points
alone: leave-one-out ($K = 20$, one point per fold), 5-fold on a single random
split, and 5-fold repeated over ten splits:

<a id="generalization-cross-validation-4" name="generalization-cross-validation-4"></a>

```python
loo = kfold_splits(rng, 20, K=20, repeats=1)  # K = n: one point per fold
est = {'test error': [], 'leave-one-out': [], '5-fold, 1 split': [],
       '5-fold, 10 splits': []}
for _ in range(500):                          # 500 fresh training sets
    x, y = make_data(rng, 20, sigma)
    est['test error'].append(mse(fit_degree(x, y, 3), x_test, y_test))
    est['leave-one-out'].append(cv_error(x, y, 3, loo))
    est['5-fold, 1 split'].append(
        cv_error(x, y, 3, kfold_splits(rng, 20, repeats=1)))
    est['5-fold, 10 splits'].append(cv_error(x, y, 3, kfold_splits(rng, 20)))
for name, e in est.items():
    print(f'{name:18s} mean {np.mean(e):.4f}   std {np.std(e):.4f}')
```

On average, leave-one-out lands close to the test error, within about a tenth
of it. Both 5-fold estimates sit above the leave-one-out estimate, reflecting the
pessimistic bias of training on 16 points instead of 19. Among the three cross-validation estimates, leave-one-out also
has the smallest standard deviation across the 500 draws, so here the folklore that
it is the noisier estimate does not hold. Repeating the 5-fold split ten times
narrows its spread, but not down to that of leave-one-out: much of the spread
comes from the luck of which 20 points were drawn, not from how they were
split. For least squares, then, leave-one-out is both cheap and
the most accurate of the three; for the networks of later chapters, where a
single fit takes minutes or hours, a coarse split remains the practical choice.

Selecting a discrete polynomial degree worked here because our features came in a natural hierarchy $1, x, x^2, \ldots, x^k$. What should we do when a dataset arrives with hundreds of unordered features and no obvious way to drop columns one by one? In [Section 2.7](#sec_weight_decay), we replace discrete feature selection with a continuous penalty on the weight norm.

### Summary <a id="summary-6" name="summary-6"></a>

Supervised learning minimizes empirical risk $R\_{\textrm{emp}}[f]$ on a finite training sample while aiming for low population risk $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ on unseen data. Because optimization chooses $\hat{f}$ specifically to fit the training set, $R\_{\textrm{emp}}[\hat{f}]$ is optimistically biased downward whenever the model class is flexible enough to absorb label noise. Expected squared test error decomposes into squared bias, estimation variance, and irreducible noise $\sigma^2$: rigid models underfit with high bias, overly flexible models on small samples overfit with high variance, and collecting more training data shrinks variance as $1/n$ without reducing bias. Because training error always favors memorization and repeated queries contaminate the final test set, hyperparameters must be chosen on a held-out validation split or via $K$-fold cross-validation.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **When IID fails.** Give three examples in which dependent observations
   make treating a dataset as IID inadvisable. For each, state whether a
   random train/validation split overestimates or underestimates the
   generalization error, and describe a split that avoids the problem.

1. <a id="ex_generalization-exact-polynomial" name="ex_generalization-exact-polynomial"></a>**Exact polynomial regression.** Show that when the $n$ training inputs
   $x^{(1)}, \ldots, x^{(n)}$ are distinct, a polynomial of degree $n-1$
   fits the $n$ labels exactly, and explain where distinctness is used.
   What does least squares return when two inputs coincide but their
   labels differ?

1. <a id="ex_generalization-chebyshev-basis" name="ex_generalization-chebyshev-basis"></a>[code] **A better basis for degree 19.** The high powers $x^{17}$ and
   $x^{19}$ differ by less than 0.05 anywhere on $[-1, 1]$, so the columns
   of `features(x, 19)` are nearly parallel. The Chebyshev polynomials
   $T\_0, \ldots, T\_{19}$ span the same functions but stay between $-1$
   and $1$ on the interval.
    1. Predict first: if we fit degree 19 to the 20 training points in the
       Chebyshev basis, which of the training error, the test error, and
       the largest weight will change, and by how much?
    1. Check your prediction over several runs: replace `features(x, 19)`
       by `np.polynomial.chebyshev.chebvander(x, 19)` for both the training
       and the test inputs, and compare the two design matrices'
       condition numbers (`np.linalg.cond`), the training and test errors,
       and the largest weights.
    1. Explain why the two fits are the same polynomial in exact
       arithmetic, and which of your numbers differ in float64 and why. Does
       the better basis rescue degree 19 on 20 points? What does your answer
       say about the size of the weights as a measure of complexity?

1. <a id="ex_generalization-optimism" name="ex_generalization-optimism"></a>**Optimism of the training error.** ● Consider least squares with a
   fixed $n \times p$ design matrix $\mathbf{X}$ of full column rank and
   labels $\mathbf{y} = \mathbf{X}\mathbf{w}^\ast + \boldsymbol{\epsilon}$,
   whose noise terms are independent with mean zero and variance
   $\sigma^2$. The fitted predictions are
   $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ with
   $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Show that the expected training error is
       $\mathbb{E}[\\|\mathbf{y} - \hat{\mathbf{y}}\\|^2]/n = \sigma^2 (n - p)/n$.
       Hint: $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$,
       and the trace of $\mathbf{I} - \mathbf{H}$ is $n - p$.
    1. Draw fresh labels $\mathbf{y}' = \mathbf{X}\mathbf{w}^\ast + \boldsymbol{\epsilon}'$
       at the same inputs. Show that the expected error of
       $\hat{\mathbf{y}}$ on them is $\sigma^2 (n + p)/n$, so that the
       training error underestimates it by $2\sigma^2 p/n$. Show that
       $\sigma^2 p/n$ is the variance of the predictions, averaged over
       the $n$ inputs.
    1. Evaluate both expressions for the cubic fit of
       [Polynomial Curve Fitting](#subsec_polynomial-curve-fitting) ($n = 20$, $p = 4$,
       $\sigma = 0.1$) and compare them with the training and test errors
       of degree 3 over several runs of the experiment. Explain the
       differences: how much does the training error of a single run
       spread around its expectation, and why does the formula of (b),
       which holds at the training inputs, not apply exactly to the test
       inputs?

1. <a id="ex_generalization-fold-cross-validation" name="ex_generalization-fold-cross-validation"></a>**$K$-fold cross-validation.**
    1. Suppose that a model trained on $m$ examples has expected
       generalization error $R(m) = R\_\infty + c/m$ with $c \gt  0$. Each
       fold's model trains on $(K-1)n/K$ examples. Compute the bias of the
       $K$-fold estimate relative to $R(n)$, the error of the model trained
       on all $n$ examples. Express the bias as a fraction of
       $R(n) - R\_\infty$ and evaluate this fraction for $K = 2$, $5$, $10$,
       and $n$.
    1. After selecting a hyperparameter by cross-validation, the final
       model is retrained on all $n$ examples. Explain why a hyperparameter
       whose best value depends on the training-set size complicates this
       step, and give an example.

1. <a id="ex_generalization-leave-one-out-shortcut" name="ex_generalization-leave-one-out-shortcut"></a>**Leave-one-out shortcut.** ● Leave-one-out cross-validation requires
   $n$ model fits for a general learner. Consider least squares with the
   design matrix $\mathbf{X}$, whose rows are $\mathbf{x}^{(i)\top}$. Let
   $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ and assume that it remains
   invertible when any one row of $\mathbf{X}$ is removed. Let
   $\hat{y}^{(i)}$ be the prediction at $\mathbf{x}^{(i)}$ of the fit on
   all $n$ examples, let $\hat{y}^{(-i)}$ be the prediction at
   $\mathbf{x}^{(i)}$ of the fit that omits example $i$, and let
   $h\_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Use the
   Sherman--Morrison identity ([Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps))

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   with $\mathbf{u} = \mathbf{x}^{(i)}$ to show that

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h\_i}.$$

   State what leave-one-out cross-validation then costs for least
   squares compared with a single fit.

[Discussions](https://d2l.discourse.group/t/97)

## Weight Decay <a id="sec_weight_decay" name="sec_weight_decay"></a>

In [Section 2.6](#sec_generalization_basics), we controlled model complexity in the bluntest way possible: by changing the discrete number of polynomial features $k + 1$. Yet discrete feature selection quickly hits a wall. In high-dimensional problems with hundreds or thousands of features, there are $2^d$ possible feature subsets, and worse still, we saw that when a polynomial overfits, its weights $w\_j$ explode into the millions and beyond to cancel almost-collinear features against one another.

To see the core pathology in its simplest two-feature form, imagine predicting room temperature from two noisy thermometers placed side by side, $x\_1$ and $x\_2$, each reading the true temperature plus a tiny independent noise wiggle. Consider two linear models whose weights sum to $2$:

- **Model A** sets $\mathbf{w} = (1, 1)^\top$, averaging the two sensors and cutting the sensor noise variance in half.
- **Model B** sets $\mathbf{w} = (501, -499)^\top$. Whenever the two thermometers agree, $501 x\_1 - 499 x\_2 = 2 x\_1$ gives the same average, yet any tiny discrepancy $x\_1 - x\_2$ between the two sensors gets amplified by $500$.

On a small training sample where $x\_1 - x\_2$ happened by chance to correlate slightly with the label noise, unregularized least squares will choose $(501, -499)^\top$ to shave a sliver off the training error, only to fail badly on new readings. How can we keep all $d$ features in the model while preventing the weights from blowing up along poorly determined directions?

The classic remedy, known as *ridge regression* or *Tikhonov regularization* in statistics (Hoerl & Kennard, 1970; Tikhonov, 1977) and *weight decay* in deep learning, adds a smooth penalty on the squared Euclidean norm $\\|\mathbf{w}\\|\_2^2$ directly to the loss function. In this section, we derive weight decay from four complementary perspectives (penalized optimization, per-step multiplicative decay in SGD, Bayesian Gaussian priors, and spectral shrinkage along eigenvectors of $\mathbf{X}^\top\mathbf{X}$) and implement it both from scratch and concisely in all four frameworks.

<a id="weight-decay" name="weight-decay"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Norm Penalties <a id="norm-penalties" name="norm-penalties"></a>

#### The Penalized Loss <a id="the-penalized-loss" name="the-penalized-loss"></a>

Rather than restricting the number of features, we control a linear model's effective capacity by penalizing the squared $\ell\_2$ norm of its weight vector $\\|\mathbf{w}\\|\_2^2 = \sum\_{j=1}^d w\_j^2$. Adding this penalty to the mean squared error loss $L(\mathbf{w}, b)$ with a nonnegative *regularization constant* $\lambda \geq 0$ yields the regularized objective:

$$L(\mathbf{w}, b) + \frac{\lambda}{2} \\|\mathbf{w}\\|\_2^2.$$

<p align="right">(2.7.1)</p>

<a id="eq_wd-objective" name="eq_wd-objective"></a>

Once again, the factor of $\frac{1}{2}$ cancels the $2$ when we differentiate $\\|\mathbf{w}\\|\_2^2$. Notice three basic properties of [Eq. 2.7.1](#eq_wd-objective):

1. **Trade-off via $\lambda$:** Setting $\lambda = 0$ recovers unregularized least squares; increasing $\lambda$ places a steeper tax on large weights, pulling $\mathbf{w}$ toward $\mathbf{0}$ (and driving $\mathbf{w} \to \mathbf{0}$ as $\lambda \to \infty$).
2. **Why we leave the bias $b$ unpenalized:** The bias $b$ simply shifts the average output level to match the mean of the target $y$; shrinking $b$ toward zero would bias every prediction toward zero if $y$ were measured in, say, Kelvin instead of Celsius, without reducing the model's sensitivity to input perturbations at all.
3. **Feature scaling matters:** Because $\sum\_j w\_j^2$ sums raw squared coefficients across coordinates, re-expressing one feature in millimeters instead of meters divides its weight $w\_j$ by $1{,}000$ and cuts its penalty contribution by $10^6$. In practice, one standardizes features to comparable scales (zero mean, unit variance) before applying an isotropic $\\|\mathbf{w}\\|\_2^2$ penalty.

Why penalize the squared $\ell\_2$ norm? In our two-thermometer example, $(1, 1)^\top$ has $\\|\mathbf{w}\\|\_2^2 = 2$, whereas $(501, -499)^\top$ has $\\|\mathbf{w}\\|\_2^2 = 500{,}002$, so even a tiny $\lambda \gt  0$ strongly prefers averaging the two sensors over subtracting them.

#### Weight Decay in the Gradient Step <a id="weight-decay-in-the-gradient-step" name="weight-decay-in-the-gradient-step"></a>

How does the penalty $\frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2$ change our minibatch SGD update rule? Since $\nabla\_{\mathbf{w}}\left(\frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2\right) = \lambda \mathbf{w}$, the penalized gradient step is

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \left(\frac{\partial L}{\partial \mathbf{w}} + \lambda \mathbf{w}\right) = (1 - \eta \lambda) \mathbf{w} - \eta \frac{\partial L}{\partial \mathbf{w}}.$$

<p align="right">(2.7.2)</p>

<a id="eq_wd-update" name="eq_wd-update"></a>

Look at the first term on the right: **before taking the usual data-driven gradient step $-\eta\\,\partial L / \partial \mathbf{w}$, we multiply the weight vector by $(1 - \eta\lambda) \lt  1$, shrinking ("decaying") it slightly toward zero on every update.** That multiplicative shrinkage factor $(1 - \eta\lambda)$ is why deep learning practitioners call $\ell\_2$ regularization *weight decay*. (For plain SGD, adding $\frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2$ to the loss and decaying weights by $(1 - \eta\lambda)$ are algebraically identical; for adaptive optimizers like Adam in [Chapter 9](15_chapter_optimization.md#chap_optimization), decoupling multiplicative weight decay into *AdamW* makes an important difference.)

#### The $\ell\_1$ Penalty and Sparsity <a id="the-1-penalty-and-sparsity" name="the-1-penalty-and-sparsity"></a>

What if we replaced the squared $\ell\_2$ norm $\\|\mathbf{w}\\|\_2^2 = \sum\_j w\_j^2$ with the $\ell\_1$ norm $\\|\mathbf{w}\\|\_1 = \sum\_j |w\_j|$, a method known in statistics as the *Lasso* (Tibshirani, 1996)? Comparing the geometry of their constraint sets (Figure: Constraint geometry of $\ell\_2$ ridge regression (left) vs) reveals a striking difference. Minimizing the data loss $L(\mathbf{w})$ subject to $\\|\mathbf{w}\\|\_2^2 \leq r^2$ searches inside a smooth round disk (or sphere in $\mathbb{R}^d$), where the elliptical loss contours almost always touch the boundary at a point where *every* coordinate $w\_j$ is small but nonzero. Minimizing $L(\mathbf{w})$ subject to $\\|\mathbf{w}\\|\_1 \leq r$, by contrast, searches inside a sharp-cornered diamond (cross-polytope) whose vertices lie directly on the coordinate axes. Elliptical loss contours frequently collide with one of those sharp corners first, setting many coordinates $w\_j$ to *exact zero* and performing automatic feature selection (*sparsity*).

![Constraint geometry of $\ell\_2$ ridge regression (left) vs. $\ell\_1$ Lasso regression (right). Elliptical contours of the data loss $L(\mathbf{w})$ expanding from the unregularized minimum $\hat{\mathbf{w}}$ typically meet the smooth $\ell\_2$ circle away from the axes (keeping both weights nonzero), whereas they often hit a sharp corner of the $\ell\_1$ diamond right on an axis (setting $w\_2 = 0$).](img/mdl-linreg-ridge-geometry.svg)

<a id="fig_ridge_geometry" name="fig_ridge_geometry"></a>

#### A Gaussian Prior on the Weights <a id="a-gaussian-prior-on-the-weights" name="a-gaussian-prior-on-the-weights"></a>

Just as maximum likelihood under Gaussian observation noise gave us the squared data loss in [Squared Loss and Gaussian Noise](07_chapter_linear-regression-01-linear-regression.md#subsec_normal_distribution_and_squared_loss), Bayesian statistics gives weight decay an equally clean probabilistic interpretation. Suppose that before observing any data, we place an isotropic zero-mean Gaussian *prior distribution* on the weights, $w\_j \sim \mathcal{N}(0, \tau^2)$ independently, so $p(\mathbf{w}) \propto \exp(-\\|\mathbf{w}\\|\_2^2 / (2\tau^2))$, while the labels follow $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

By Bayes' theorem, the *posterior density* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\\,p(\mathbf{w})$ is maximized by minimizing its negative logarithm (*maximum a posteriori* or MAP estimation):

$$\frac{1}{2\sigma^2} \sum\_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2 + \frac{1}{2\tau^2} \\|\mathbf{w}\\|\_2^2.$$

Dividing through by $n / \sigma^2$ recovers our weight-decay objective [Eq. 2.7.1](#eq_wd-objective) with $\lambda = \sigma^2 / (n\tau^2)$. Notice how sensible that ratio is: stronger prior belief that weights are small (smaller $\tau^2$) or noisier observations (larger $\sigma^2$) calls for stronger regularization $\lambda$, whereas as the sample size $n \to \infty$, the penalty $\lambda = \sigma^2 / (n\tau^2) \to 0$ because abundant data eventually speak for themselves.

### Weight Decay from Scratch <a id="weight-decay-from-scratch" name="weight-decay-from-scratch"></a>

To see weight decay rescue a model with nearly as many weights as training examples, let us construct a high-dimensional synthetic regression problem where the dimension $d = 200$ comes close to the training sample size $n\_{\textrm{train}} = 300$. Specifically, we draw inputs $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}\_{200})$ and generate labels from

$$y = 0.05 + \sum\_{j=1}^{200} 0.1\\, x\_j + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),$$

with $300$ training examples (in minibatches of 20) and $1{,}000$ validation examples, using `SyntheticRegressionData` from [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design). The true weights $\mathbf{w}^\ast = (0.1, \ldots, 0.1)^\top$ have coordinate scale $\tau = 0.1$, and the noise is substantial: its standard deviation $\sigma = 1$ is comparable to that of the noise-free signal, $\\|\mathbf{w}^\ast\\| = \sqrt{2} \approx 1.4$. While 300 examples are technically enough to identify all 200 weights, we will soon see that many linear combinations of them are pinned down only weakly.

<a id="weight-decay-high-dimensional-linear-regression" name="weight-decay-high-dimensional-linear-regression"></a>

```python
tau, sigma, n = 0.1, 1.0, 300   # size of the weights, noise, examples
data = d2l.SyntheticRegressionData(w=d2l.ones(200) * tau, b=0.05,
                                   noise=sigma, num_train=n, num_val=1000,
                                   batch_size=20)
```

Before training anything, let us set two benchmarks for the validation loss.
For independent standard normal inputs $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}\_d)$ and noise $\epsilon \sim \mathcal{N}(0, \sigma^2)$, the expected loss at $(\mathbf{w}, b^\ast)$ equals $\frac{1}{2}\\|\mathbf{w} - \mathbf{w}^\ast\\|\_2^2 + \frac{1}{2}\sigma^2$ ([Section 2.3](07_chapter_linear-regression-01-linear-regression.md#sec_linear_scratch)). A trivial constant model that ignores all 200 inputs and
predicts $b^\ast$ everywhere therefore incurs an expected loss of
$\frac{1}{2}(\\|\mathbf{w}^\ast\\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$,
while the oracle parameters $(\mathbf{w}^\ast, b^\ast)$ achieve
$\sigma^2/2 = 0.5$. Any learned model must land comfortably below 1.5 to
justify its 200 weights.

#### The Penalized Model <a id="the-penalized-model" name="the-penalized-model"></a>

We define `l2_penalty(w)` to return $\frac{1}{2}\\|\mathbf{w}\\|\_2^2$:

<a id="weight-decay-defining-ell-2-norm-penalty" name="weight-decay-defining-ell-2-norm-penalty"></a>

```python
def l2_penalty(w):
    return d2l.reduce_sum(w**2) / 2
```

We subclass `LinearRegressionScratch` from [Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design) (our
object-oriented version of the scratch model in
[Section 2.3](07_chapter_linear-regression-01-linear-regression.md#sec_linear_scratch)). Only `training_step` needs to change so that
it returns the penalized objective [Eq. 2.7.1](#eq_wd-objective) for
differentiation and optimization. Crucially, `validation_step` continues to
report the unpenalized squared loss, ensuring that validation losses across
different values of $\lambda$ remain directly comparable measures of
predictive accuracy.

<a id="weight-decay-defining-the-model-1" name="weight-decay-defining-the-model-1"></a>

```python
class WeightDecayScratch(d2l.LinearRegressionScratch):
    def __init__(self, num_inputs, lambd, lr, sigma=0.01):
        super().__init__(num_inputs, lr, sigma)
        self.save_hyperparameters()

    def training_step(self, batch):
        loss = super().training_step(batch)
        return loss + self.lambd * l2_penalty(self.w)
```

#### Training with and without the Penalty <a id="training-with-and-without-the-penalty" name="training-with-and-without-the-penalty"></a>

Let us write `train_scratch(lambd, data)` to train `WeightDecayScratch` for 50 epochs at learning rate $\eta = 0.05$ (750 SGD steps) while plotting the training and validation curves, and to return the fitted model, the per-epoch validation losses, and the learned weight norm $\\|\mathbf{w}\\|\_2$ (for comparison, the true weight vector $\mathbf{w}^\ast = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ has $\\|\mathbf{w}^\ast\\|\_2 = \sqrt{200 \times 0.1^2} \approx 1.4$):

<a id="weight-decay-defining-the-model-2" name="weight-decay-defining-the-model-2"></a>

```python
def train_scratch(lambd, data):
    trainer = d2l.Trainer(max_epochs=50)
    model = WeightDecayScratch(num_inputs=200, lambd=lambd, lr=0.05)
    trainer.fit(model, data)
    norm = float(torch.linalg.vector_norm(model.w.detach()))
    return model, [float(v) for v in trainer.history['val_loss']], norm
```

We begin with `lambd = 0`, disabling regularization altogether.

<a id="weight-decay-training-without-regularization" name="weight-decay-training-without-regularization"></a>

```python
model_0, val_losses, norm = train_scratch(0, data)
```

<a id="weight-decay-training-with-and-without-the-penalty-1" name="weight-decay-training-with-and-without-the-penalty-1"></a>

```python
print(f'validation loss {val_losses[-1]:.3f} (lowest {min(val_losses):.3f}, '
      f'epoch {val_losses.index(min(val_losses)) + 1}), norm of w {norm:.2f}')
```

The training loss plunges to roughly 0.2–0.3, far below the irreducible
noise floor of 0.5 achieved by the true parameters, confirming that the model
is memorizing noise in its 300 training labels. Meanwhile, the validation
loss hits a minimum of 0.8–1.0 after just two or three epochs and then
climbs steadily, typically finishing between 1.1 and 1.9. After 50 epochs,
this 200-weight model has given back much of its early gain and often does
no better than (and sometimes worse than) the trivial constant $b^\ast$ at 1.5:
a textbook display of overfitting. Why does validation loss bottom out so early, after only 30
to 45 gradient steps? We will uncover the reason once we examine which
directions in weight space gradient descent learns first.

Next, we turn on weight decay. Rather than guessing $\lambda$ blindly, we
consult the Gaussian prior formula: for $\sigma = 1$, $n = 300$, and true
weight scale $\tau = 0.1$, MAP estimation prescribes
$\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$.

<a id="weight-decay-using-weight-decay" name="weight-decay-using-weight-decay"></a>

```python
lambd = sigma**2 / (n * tau**2)   # the value the prior suggests, 1/3
model_lambd, val_losses, norm = train_scratch(lambd, data)
```

<a id="weight-decay-training-with-and-without-the-penalty-2" name="weight-decay-training-with-and-without-the-penalty-2"></a>

```python
print(f'validation loss {val_losses[-1]:.3f}, norm of w {norm:.2f}')
```

Now the training curve tracks the penalized objective, which stays safely
above 0.5: the penalty keeps the model from chasing noise in the training
labels. Validation loss settles at roughly 0.75–1.05 and stays flat, well below the
1.5 baseline of the constant predictor, while the weight norm shrinks from
roughly 2 to about 1.2, actually *shorter* than the true norm
$\\|\mathbf{w}^\ast\\| \approx 1.4$. Even though the regularized weights are
shrunk below the true length, they generalize dramatically better than the
unregularized weights.

Let us be honest about what we gained here. Compared with the
unpenalized model trained for all 50 epochs, weight decay slashes the
validation loss by a quarter to a half. Compared with that same unpenalized
model stopped at its best epoch, however, the gain is small: both
reach roughly 0.8–1.0. The practical difference is stability. Because weight
decay changes the objective itself, its solution stays good no matter how
long we train, whereas the unpenalized run must be halted at a sweet spot
that the training loss alone gives no hint of. To understand *why* both
regularization and early stopping behave this way, let us look inside the
weight vector and ask which components the penalty actually removed.

### Shrinkage Along Eigenvectors <a id="subsec_wd-shrinkage" name="subsec_wd-shrinkage"></a>

Why does adding $\frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2$ improve validation error so dramatically instead of just scaling every weight down blindly? We can answer that question in closed form by looking at the exact minimizer of the ridge objective in the eigenbasis of the feature covariance matrix.

#### The Ridge Estimator <a id="the-ridge-estimator" name="the-ridge-estimator"></a>

Suppose the features and labels are centered so $b = 0$, and write the ridge objective [Eq. 2.7.1](#eq_wd-objective) in matrix form:

$$L\_{\lambda}(\mathbf{w}) = \frac{1}{2n}\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|\_2^2 + \frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2.$$

Setting the gradient $\nabla\_{\mathbf{w}} L\_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$ gives the regularized normal equations:

$$
\begin{aligned}
\left(\frac{1}{n}\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I}\right) \hat{\mathbf{w}}\_{\lambda} &= \frac{1}{n}\mathbf{X}^\top\mathbf{y}, \\
\hat{\mathbf{w}}\_{\lambda} &= \left(\mathbf{X}^\top\mathbf{X} + n\lambda \mathbf{I}\right)^{-1}\mathbf{X}^\top\mathbf{y}.
\end{aligned}
$$

<p align="right">(2.7.3)</p>

<a id="eq_wd-ridge-normal" name="eq_wd-ridge-normal"></a>

Notice the immediate algebraic consequence: even when $\mathbf{X}^\top\mathbf{X}$ is singular (as it is whenever there are fewer examples than features: with $n = 20$ and $d = 200$, $\mathbf{X}^\top\mathbf{X}$ has 180 zero eigenvalues, exercise [More weights than examples](#ex_weight-decay-more-weights)), adding $n\lambda\mathbf{I}$ for any $\lambda \gt  0$ shifts every eigenvalue upward by $n\lambda \gt  0$, making $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ strictly positive definite and invertible.

#### Shrinkage Factors <a id="shrinkage-factors" name="shrinkage-factors"></a>

To see how [Eq. 2.7.3](#eq_wd-ridge-normal) acts along each direction in feature space, let $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ be the $d \times d$ sample second-moment (covariance) matrix of the features. Since $\mathbf{S}$ is symmetric and positive semidefinite ([Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra)), it admits an orthonormal eigendecomposition $\mathbf{S} = \sum\_{j=1}^d \mu\_j \mathbf{v}\_j \mathbf{v}\_j^\top$ with eigenvalues $\mu\_1 \geq \mu\_2 \geq \cdots \geq \mu\_d \geq 0$ and orthonormal eigenvectors $\mathbf{v}\_1, \ldots, \mathbf{v}\_d$. Here $\mu\_j = \frac{1}{n}\\|\mathbf{X}\mathbf{v}\_j\\|\_2^2$ measures the empirical variance (spread) of the training inputs along direction $\mathbf{v}\_j$.

In this eigenbasis, $\mathbf{S}$ acts on $\mathbf{v}\_j$ by multiplying it by $\mu\_j$, while $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ acts on $\mathbf{v}\_j$ by dividing by $\mu\_j + \lambda$. Whenever $\mu\_j \gt  0$, comparing the ridge component $\mathbf{v}\_j^\top \hat{\mathbf{w}}\_{\lambda}$ against the unregularized least-squares component $\mathbf{v}\_j^\top \hat{\mathbf{w}}\_0$ yields

$$
\begin{aligned}
\mathbf{v}\_j^\top \hat{\mathbf{w}}\_{\lambda} &= \frac{\mu\_j}{\mu\_j + \lambda}\\, \left(\mathbf{v}\_j^\top \hat{\mathbf{w}}\_0\right), \\
\mathbf{v}\_j^\top \hat{\mathbf{w}}\_{\lambda} &= 0 \quad \textrm{whenever } \mu\_j = 0.
\end{aligned}
$$

Each eigendirection $\mathbf{v}\_j$ is multiplied by its own *shrinkage factor* (Figure: The ridge shrinkage factor $\mu / (\mu + \lambda)$ along an…):

$$\frac{\mu\_j}{\mu\_j + \lambda} \in [0, 1).$$

![The ridge shrinkage factor $\mu / (\mu + \lambda)$ along an eigenvector with eigenvalue $\mu$, against the regularization constant $\lambda$ (log scale). A direction well determined by the data is kept nearly untouched while $\lambda \ll \mu$ and is strongly shrunk toward zero once $\lambda \gg \mu$; the factor is $\frac{1}{2}$ at $\lambda = \mu$ (dots). Directions with $\mu = 0$ are set to zero for every $\lambda \gt  0$ (dashed).](img/mdl-linreg-ridge-shrinkage.svg)

<a id="fig_ridge_shrinkage" name="fig_ridge_shrinkage"></a>

Here lies the secret of ridge regression: **weight decay is not uniform shrinkage; it is variance-adaptive directional filtering.**

- Along **well-determined directions** where the data vary richly ($\mu\_j \gg \lambda$), the slope is tightly pinned down by observations, and the shrinkage factor $\mu\_j / (\mu\_j + \lambda) \approx 1$ leaves the least-squares estimate nearly untouched.
- Along **poorly determined directions** where the data barely vary ($\mu\_j \ll \lambda$), such as the difference $x\_1 - x\_2$ between our two almost-identical thermometers, unregularized least squares divides noise by a tiny $\mu\_j$ and blows up (with coefficient variance $\sigma^2 / (n \mu\_j)$), whereas ridge regression multiplies by $\mu\_j / (\mu\_j + \lambda) \approx \mu\_j / \lambda \ll 1$ and damps the noisy component.
- Along **unobserved null-space directions** ($\mu\_j = 0$), ridge regression sets the weight component identically to $0$.

#### The Directions Our Data Determine <a id="the-directions-our-data-determine" name="the-directions-our-data-determine"></a>

Let us verify this spectral picture on our $d = 200$ dataset `data`. First, we compute the eigenvalues $\mu\_j$ of $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ for the 300 training inputs (uncentered, which scarcely alters the spectrum) along with the shrinkage factors at $\lambda = \frac{1}{3}$. As in [Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra), `eigh` returns the eigenvalues in ascending order with the eigenvectors as the columns of its second output. We also count how many eigenvalues fall below $\lambda$, marking the poorly determined directions where ridge removes more than half of the least-squares coordinate:

<a id="weight-decay-why-shrinkage-helps-the-spectral-view" name="weight-decay-why-shrinkage-helps-the-spectral-view"></a>

```python
X = data.X[:n]                                # the 300 training inputs
mu, V = torch.linalg.eigh(X.T @ X / n)        # increasing eigenvalues
factors = mu / (mu + lambd)                   # shrinkage at lambda = 1/3
k = int((mu < lambd).sum())                   # the poorly determined ones
print(f'mu from {float(mu[0]):.2f} to {float(mu[-1]):.1f}, '
      f'{k} of {len(mu)} below lambda')
print(f'factors from {float(factors[0]):.2f} to {float(factors[-1]):.2f}, '
      f'df = {float(factors.sum()):.0f}')
```

None of the eigenvalues is zero: 300 examples are enough to span all 200
dimensions of weight space. Yet the data constrain some directions far more
tightly than others. The eigenvalues span nearly two orders of magnitude,
from a few hundredths up to about 3.2, with roughly a quarter of them (50 to
60 directions) lying below $\lambda = \frac{1}{3}$. The corresponding
shrinkage factors range from about 0.1 to 0.9. Their sum defines the
*effective number of parameters*
$\textrm{df}(\lambda) = \sum\_j \mu\_j/(\mu\_j + \lambda)$, and here
$\textrm{df}(\frac{1}{3}) \approx 127$: out of 200 raw weights, the
regularized model behaves as though it has roughly 127 effective parameters.

Just how much damage does a tiny eigenvalue inflict on least squares? Along
eigenvector $\mathbf{v}\_j$, label noise injects
$\frac{1}{n}(\mathbf{X}\mathbf{v}\_j)^\top\boldsymbol{\epsilon}$ into
$\frac{1}{n}\mathbf{v}\_j^\top\mathbf{X}^\top\mathbf{y}$, a random
perturbation with standard deviation $\sigma\sqrt{\mu\_j/n}$
(because $\\|\mathbf{X}\mathbf{v}\_j\\|^2 = n\mu\_j$). Least squares divides
by $\mu\_j$, which shifts its coordinate $\mathbf{v}\_j^\top\hat{\mathbf{w}}\_0$ by roughly
$\sigma/\sqrt{n\mu\_j}$: about 0.06 when $\mu\_j = 1$, but a whopping 0.3
when $\mu\_j = 0.04$. Since the true coordinates are only around
$\\|\mathbf{w}^\ast\\|/\sqrt{200} = 0.1$ in magnitude, least squares along the
smallest-eigenvalue directions is swamped by noise. Meanwhile, validation
inputs are isotropic standard normal, so orthogonal invariance of $\\|\mathbf{w} - \mathbf{w}^\ast\\|\_2^2 = \sum\_j c\_j^2$ means that an error $c\_j$ along
$\mathbf{v}\_j$ inflates the expected validation loss by $c\_j^2/2$,
regardless of $\mu\_j$. Let us verify this directly by projecting the
parameter error $\mathbf{w} - \mathbf{w}^\ast$ of both trained models onto the
eigenvectors (`V.T @ (w - w_star)`) and comparing the total squared error
accumulated in the $k$ poorly determined directions versus the remaining
ones:

<a id="weight-decay-the-directions-our-data-determine-1" name="weight-decay-the-directions-our-data-determine-1"></a>

```python
w_star = d2l.reshape(data.w, (-1, 1))
for name, model in (('lambda = 0', model_0), ('lambda = 1/3', model_lambd)):
    c = V.T @ (model.w.detach() - w_star)     # error along each eigenvector
    print(f'{name:>12}: squared error {float((c[:k] ** 2).sum()):.2f} in the '
          f'{k} poorly determined directions, '
          f'{float((c[k:] ** 2).sum()):.2f} in the rest')
```

The breakdown tells the whole story. Without regularization, roughly one
quarter of the eigenvectors account for more than half of the total squared
parameter error: typically between 0.8 and 2.2, versus only about 0.5 across
all the remaining directions combined. Turning on weight decay slashes that
poorly determined error by a factor of two to six while trimming the rest
modestly, leaving roughly 0.3 to 0.5 in each group. Even along the
better-determined directions, label noise is nontrivial relative to the
true coordinates, so shrinking them by 0.5–0.9 still discards more noise
than signal. As a quick sanity check, half the total squared parameter
error plus $\sigma^2/2 = 0.5$ roughly matches the validation loss we
observed for both runs. In effect, weight decay performed across some
fifty ill-conditioned directions simultaneously the same selective damping it
performs on the difference direction $x\_1 - x\_2$ of our two thermometers.

This spectral lens also solves the mystery we left hanging earlier: why did
the unpenalized run hit its lowest validation loss after just two or three
epochs? On the unpenalized loss, each gradient step contracts the gap
between the current coordinate along $\mathbf{v}\_j$ and its least-squares
solution by a factor of $1 - \eta\mu\_j$. After a single epoch of 15 steps at
$\eta = 0.05$, a large-eigenvalue direction ($\mu\_j = 3.2$) has already
closed $1 - 0.84^{15} \approx 93\\%$ of its gap, whereas a small-eigenvalue
direction ($\mu\_j = 0.04$) has closed a mere $1 - 0.998^{15} \approx 3\\%$.
After two epochs, gradient descent has essentially converged along the
well-determined directions while barely moving along the noisy ones—closely
mimicking the ridge estimator. The resemblance can be made quantitative.
Starting from weights near zero, $t$ steps build up the fraction
$1 - (1 - \eta\mu\_j)^t$ of the least-squares coordinate along $\mathbf{v}\_j$,
and this is close to the ridge factor $\mu\_j/(\mu\_j + \lambda)$ with
$\lambda \approx 1/(\eta t)$: both are nearly $1$ when $\mu\_j \gg 1/(\eta t)$
and nearly $\eta t \mu\_j$ when $\mu\_j \ll 1/(\eta t)$. Our best stopping point
of 30 to 45 steps at $\eta = 0.05$ gives $1/(\eta t)$ between $0.45$ and
$0.67$, the same order as the $\lambda = \frac{1}{3}$ that the prior
prescribed. Keep training, however, and those poorly
determined directions steadily soak up label noise, driving validation loss
back up. *Early stopping* is therefore a genuine form of regularization in
its own right, and in this experiment it matches weight decay in accuracy.
It is trickier to deploy, however, because the optimal stopping point shifts
with the learning rate and minibatch noise and must be monitored on
validation data throughout every run (exercise
[Stopping early versus decay](#ex_weight-decay-early-stopping)).

### Concise Implementation <a id="concise-implementation" name="concise-implementation"></a>

Because weight decay is ubiquitous in neural network training, every major
deep learning framework lets the optimizer apply the update
[Eq. 2.7.2](#eq_wd-update), so you need not modify the loss function.
Beyond convenience, this integration is computationally clean: the
optimizer already visits every parameter once per step, so applying the
decay factor adds virtually no overhead. Frameworks also support
per-parameter update rules, allowing us to decay weights while leaving
biases untouched.

We simply subclass `d2l.LinearRegression` into `WeightDecay` and pass the weight decay hyperparameter `wd` to the framework's SGD optimizer in `configure_optimizers` (excluding the bias parameter from decay so that only the weights $\mathbf{w}$ are penalized, matching [Eq. 2.7.1](#eq_wd-objective)).

PyTorch optimizers accept a `weight_decay` argument. By splitting the
parameters into two parameter groups, we apply `weight_decay` only to
`net.weight` while leaving `net.bias` unregularized. Just as in
[Section 2.5](07_chapter_linear-regression-01-linear-regression.md#sec_linear_concise), we initialize the weights from
$\mathcal{N}(0, 0.01^2)$ and the bias to zero by applying `weight_init`
after the first forward pass materializes the lazy layer's parameters.

<a id="weight-decay-concise-implementation-1" name="weight-decay-concise-implementation-1"></a>

```python
class WeightDecay(d2l.LinearRegression):
    def __init__(self, wd, lr):
        super().__init__(lr)
        self.save_hyperparameters()

    def configure_optimizers(self):
        return torch.optim.SGD([
            {'params': self.net.weight, 'weight_decay': self.wd},
            {'params': self.net.bias}], lr=self.lr)
```

To match `train_scratch(lambd, data)` exactly, we must rescale both
hyperparameters. Because the built-in squared-error loss omits our factor
of $\frac{1}{2}$, we halve the learning rate to 0.025 just as in
[Section 2.5](07_chapter_linear-regression-01-linear-regression.md#sec_linear_concise). However, the decay term $\lambda\mathbf{w}$
is injected inside the optimizer rather than multiplied by the loss
gradient. With the learning rate cut in half, the optimizer's weight decay
must therefore be doubled to $2\lambda = \frac{2}{3}$ so that every step
retains the exact same contraction factor
$1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$.

<a id="weight-decay-concise-implementation-2" name="weight-decay-concise-implementation-2"></a>

```python
trainer = d2l.Trainer(max_epochs=50)
model = WeightDecay(wd=2 * lambd, lr=0.025)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer.fit(model, data)
norm = float(torch.linalg.vector_norm(model.get_w_b()[0]))
```

<a id="weight-decay-concise-implementation-3" name="weight-decay-concise-implementation-3"></a>

```python
print(f'validation loss {trainer.history["val_loss"][-1]:.3f}, '
      f'norm of w {norm:.2f}')
```

The resulting weight norm (around 1.2) reproduces our from-scratch run at
$\lambda = \frac{1}{3}$, and the validation loss (about twice the
from-scratch value) agrees too once we account for the factor of 2 in the
framework's mean squared error. Note that the plotted training curve now tracks plain mean squared
error rather than the penalized loss, because the decay lives inside the
optimizer rather than the loss function.

In everyday practice, enabling weight decay is as simple as passing this
single optimizer hyperparameter. Outside synthetic benchmarks we rarely
know the noise level $\sigma$ or prior scale $\tau$ in advance, so
$\lambda$ is typically tuned on validation data across candidate runs. Keep
in mind that our norm-based story applies directly to linear models,
whose weights are the slopes of the function itself. For nonlinear
functions, measuring complexity rigorously is subtler: frameworks such
as reproducing kernel Hilbert spaces (RKHS) extend norm penalties to
nonlinear functions, though classical kernel methods scale poorly to
massive datasets. Even so, applying weight decay to the weights
of neural network layers remains one of the most reliable regularizers
in modern deep learning.

### Summary <a id="summary-7" name="summary-7"></a>

Adding a squared $\ell\_2$ penalty $\frac{\lambda}{2}\\|\mathbf{w}\\|\_2^2$ to the training objective (while leaving the bias $b$ unpenalized) keeps high-dimensional models from amplifying noise along nearly collinear feature combinations. In minibatch SGD, this penalty multiplies $\mathbf{w}$ by $(1 - \eta\lambda)$ before each gradient step—hence the name *weight decay*—and corresponds to maximum a posteriori estimation under an isotropic Gaussian prior $w\_j \sim \mathcal{N}(0, \tau^2)$ with $\lambda = \sigma^2/(n\tau^2)$. Whereas the sharp corners of an $\ell\_1$ penalty drive weights to exact zero, the smooth $\ell\_2$ penalty acts as a directional filter in the eigenbasis of $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$: multiplying each least-squares component by $\mu\_j/(\mu\_j + \lambda)$ preserves directions well determined by the data ($\mu\_j \gg \lambda$), strongly damps noisy directions ($\mu\_j \ll \lambda$), and zeroes unobserved null-space directions ($\mu\_j = 0$).

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **The $\ell\_1$ update.** Replace the penalty
   $\frac{\lambda}{2}\\|\mathbf{w}\\|^2$ by $\lambda \sum\_j |w\_j|$.
    1. Derive the minibatch SGD update for $\mathbf{w}$, using the
       subgradient $\mathrm{sign}(w\_j)$ of exercise
       [Laplace noise](07_chapter_linear-regression-01-linear-regression.md#ex_linear-regression-laplace-noise) in place of the
       derivative of $|w\_j|$.
    1. Compare the change that the penalty alone makes to $w\_j$ in one step
       of this update with the change it makes in the update
       [Eq. 2.7.2](#eq_wd-update), once for large and once for small $|w\_j|$.
    1. The update of (a) almost never sets $w\_j$ exactly to zero. Split it
       into a gradient step on $L$ followed by the penalty step, and modify
       the penalty step so that it sets $w\_j$ to zero whenever it would
       change the sign of $w\_j$. Relate the result to the feature selection
       that lasso performs. The modified step is *soft-thresholding*, the
       proximal step of the $\ell\_1$ norm
       ([Soft-Thresholding and the Proximal Operator](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-proximal-operators)).

1. <a id="ex_weight-decay-shrinkage-vs-penalty" name="ex_weight-decay-shrinkage-vs-penalty"></a>**Shrinkage versus penalty.** Weight decay can be applied by shrinking
   the weights before the gradient step or by adding
   $\frac{\lambda}{2}\\|\mathbf{w}\\|^2$ to the loss $L$.
    1. Show that the update
       $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ is
       identical to a gradient step on the penalized loss
       $L + \frac{\lambda}{2}\\|\mathbf{w}\\|^2$.
    1. Suppose that the gradient is rescaled coordinate-wise by fixed
       constants $a\_j \gt  0$ before the step. Shrinking and then stepping
       gives the first update below, and stepping on the penalized gradient
       gives the second:

       $$w\_j \leftarrow (1-\eta\lambda)\\, w\_j - \eta a\_j \\,\partial\_{w\_j} L
       \qquad \textrm{and} \qquad
       w\_j \leftarrow w\_j - \eta a\_j \left(\partial\_{w\_j} L + \lambda w\_j\right).$$

       Determine for which $a\_j$ the two coincide, and the factor by which
       the second update shrinks $w\_j$ in a step with
       $\partial\_{w\_j} L = 0$. Many optimizers used in deep learning
       rescale the gradient in this way. Which of the two updates keeps
       $\lambda$ a rate of decay that is the same for every weight?

    *Adapted from Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problem 9.5.*

1. <a id="ex_weight-decay-augmented-least-squares" name="ex_weight-decay-augmented-least-squares"></a>[code] **Ridge as augmented least squares.** Center the 300 training
   inputs and labels so that the bias drops out, and compute the ridge
   estimator for $\lambda = \frac{1}{3}$ in two ways.
    1. Solve the linear system [Eq. 2.7.3](#eq_wd-ridge-normal) directly, for
       instance with `np.linalg.solve`.
    1. Run ordinary least squares with `lstsq` on $\mathbf{X}$ stacked on
       top of $\sqrt{n\lambda}\\,\mathbf{I}$, with the labels $\mathbf{y}$
       followed by $d$ zeros.

    Confirm that the two agree up to rounding errors, and explain why. Then
    compare the norm of the result with the norm that
    `train_scratch(lambd, data)` returned, and name the differences between
    the two procedures that could account for any gap.

    *Adapted from Hastie, Tibshirani, and Friedman,
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/),
    Exercise 3.12.*

1. [code] **The $\lambda$ sweep.** Train `WeightDecayScratch` on `data`
   for $\lambda \in \\{0.01, 0.1, 0.3, 1, 3, 10, 30\\}$.
    1. Plot the final validation loss and the norm of $\mathbf{w}$ against
       $\lambda$ on a logarithmic axis, with the values of
       `train_scratch(0, data)` as horizontal lines, and report the $\lambda$ with the smallest
       validation loss.
    1. Compute $\textrm{df}(\lambda)$ for the same values from the
       eigenvalues of [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage), and plot the
       validation loss against $\textrm{df}(\lambda)$. Compare the shape
       with Figure: Training and test error against model complexity.
    1. Is the value $\lambda = \frac{1}{3}$ that the prior suggests close
       to the best value of the sweep? Generate data with noise
       $\sigma = 0.5$ and with $\sigma = 2$, recompute the prior's
       $\lambda$ for each, and check whether it follows the best value of
       a sweep.

1. <a id="ex_weight-decay-early-stopping" name="ex_weight-decay-early-stopping"></a>[code] **Stopping early versus decay.** The unpenalized run of this
   section reaches its lowest validation loss after two or three epochs,
   about as low as the run with $\lambda = \frac{1}{3}$ ends.
    1. From weights near zero, gradient descent on the unpenalized loss
       multiplies the gap between the coordinate along $\mathbf{v}\_j$ and
       its least-squares value by $1 - \eta\mu\_j$ per step, so after $t$
       steps it has built up the fraction $1 - (1 - \eta\mu\_j)^t$ of that
       coordinate. Plot this factor against $\mu\_j$ for the eigenvalues of
       [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage), with $t$ equal to one, two, and fifty
       epochs of 15 steps at $\eta = 0.05$, next to the ridge factor
       $\mu\_j/(\mu\_j + \lambda)$ at $\lambda = \frac{1}{3}$. Which $t$ comes
       closest to ridge?
    1. Train `WeightDecayScratch` with $\lambda = 0$ for two epochs and
       split its error along the eigenvectors as
       [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage) does. Compare the squared error in the
       $k$ poorly determined directions and in the rest with the values
       printed there for 50 epochs at $\lambda = 0$ and at
       $\lambda = \frac{1}{3}$.
    1. Repeat the unpenalized run at $\eta = 0.01$ and at $\eta = 0.1$ and
       read the best epoch from `trainer.history`. Explain how it moves,
       and state what early stopping requires in practice that the penalty
       does not.

1. <a id="ex_weight-decay-more-weights" name="ex_weight-decay-more-weights"></a>[code] **More weights than examples.** ● Generate data with 200
   features and only 20 training examples, true weights $0.01$, bias
   $0.05$, and noise $\sigma = 0.01$, in minibatches of 5.
    1. Compute the eigenvalues of $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$
       for the 20 training inputs. How many are zero, and why does
       gradient descent never change the weights along their
       eigenvectors?
    1. Train with $\lambda = 0$ and with $\lambda = 3$ for 30 epochs at
       learning rate 0.01, once from the random initialization of
       `WeightDecayScratch` and once from $\mathbf{w} = \mathbf{0}$ (pass
       `sigma=0`). Before you run, predict the four validation losses from
       the norm of the initial weights in the undetermined directions;
       then compare.
    1. Compare all four losses with that of a model that predicts $b^\ast$
       everywhere. What did weight decay achieve here, and what could no
       value of $\lambda$ achieve?

[Discussions](https://d2l.discourse.group/t/99)
