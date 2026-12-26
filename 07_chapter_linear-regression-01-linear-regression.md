# Linear Regression — Part 1 of 2

Part 1 of 2 of [Linear Regression](07_chapter_linear-regression.md).

## Linear Regression <a id="sec_linear_regression" name="sec_linear_regression"></a>

Suppose you want to estimate the sale price of a house from its floor area and age. Unlike classification, which assigns an input to a discrete category, *regression* predicts a continuous numerical quantity. Finding a rule that maps quantitative inputs to a numerical output has a distinguished two-century pedigree. In 1805, Adrien-Marie Legendre published the *method of least squares* to determine comet orbits from noisy astronomical sightings (Legendre, 1805); four years later, Carl Friedrich Gauss grounded least squares in probability theory by asking what distribution of measurement errors makes the least-squares fit the most probable one, arriving at the Gaussian distribution (Gauss, 1809) (having already used the method in 1801 to relocate the newly discovered dwarf planet Ceres after it vanished behind the sun's glare).

Today, regression powers everything from clinical risk scoring and demand forecasting to the bounding-box heads of object detectors. Better still, *linear regression*, where the prediction is an affine combination of the inputs, introduces nearly every core concept of deep learning in a setting simple enough to analyze completely by hand. Viewed as a computational graph, linear regression is a single artificial neuron: a *fully connected layer* with one output unit. In this section, we formulate the model and the squared loss, solve it both analytically via the normal equations and iteratively via *minibatch stochastic gradient descent* (the workhorse optimizer of deep learning), benchmark vectorized array operations against Python loops, and connect the loss function to maximum-likelihood estimation under different noise distributions.

<a id="linear-regression" name="linear-regression"></a>

```python
import time
import numpy as np
import torch
```

### The Model and the Loss <a id="the-model-and-the-loss" name="the-model-and-the-loss"></a>

#### Features and Labels <a id="features-and-labels" name="features-and-labels"></a>

To estimate a house's sale price from its area (in square meters) and age (in years), we collect a *training dataset* of historical sales. Each house in that record is an *example* (or *data point*, *sample*, or *instance*). The quantity we aim to predict, here the price, is the *label* (or *target*), while the measurable attributes on which we base the prediction (area and age) are the *features* (or *covariates*).

Suppose our dataset contains $n$ examples. We index them by $i \in \\{1, \ldots, n\\}$, writing $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ for the feature vector of the $i^{\textrm{th}}$ house and $y^{(i)} \in \mathbb{R}$ for its observed sale price. More generally, when each example is described by $d$ features, $\mathbf{x}^{(i)} \in \mathbb{R}^d$, and the full dataset is the collection of pairs $\\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\\}$.

#### The Linear Model <a id="subsec_linear_model" name="subsec_linear_model"></a>

Every supervised learning method starts with a *model class*: a parameterized family of functions mapping features to predictions. The linear assumption posits that the target can be approximated by a weighted sum of the features plus an offset:

$$\textrm{price} = w_{\textrm{area}} \cdot \textrm{area} + w_{\textrm{age}} \cdot \textrm{age} + b.$$

<p align="right">(2.1.1)</p>

<a id="eq_price-area" name="eq_price-area"></a>

Here $w_{\textrm{area}}$ and $w_{\textrm{age}}$ are the *weights*, and $b$ is the *bias* (also called the *offset* or *intercept*). Each weight sets the marginal influence of its feature—how much the predicted price changes per extra square meter of floor space, holding age fixed—while the bias $b$ anchors the prediction when all features are zero. Even if no real house has zero area, keeping $b$ is essential: without it, the fitted plane is forced to pass through the origin, severely restricting the functions our model can express. Strictly speaking, [Eq. 2.1.1](#eq_price-area) is an *affine* function of the features (a linear map plus a constant translation), though machine learning universally refers to it as a linear model.

With $d$ features, the model's prediction $\hat{y}$ (where the hat distinguishes an estimate from the observed label $y$) takes the form

$$\hat{y} = w_1 x_1 + \cdots + w_d x_d + b = \mathbf{w}^\top \mathbf{x} + b,$$

<p align="right">(2.1.2)</p>

<a id="eq_linreg-y" name="eq_linreg-y"></a>

where $\mathbf{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$ collects the weights into a single column vector. Whenever we evaluate the model across all $n$ examples at once, we stack the feature vectors $\mathbf{x}^{(i)}$ as the rows of the *design matrix* $\mathbf{X} \in \mathbb{R}^{n \times d}$ and the predictions $\hat{y}^{(i)}$ into the column vector $\hat{\mathbf{y}} \in \mathbb{R}^n$:

$$\hat{\mathbf{y}} = \mathbf{X} \mathbf{w} + b,$$

<p align="right">(2.1.3)</p>

<a id="eq_linreg-y-vec" name="eq_linreg-y-vec"></a>

where the scalar bias $b$ is added to every component of $\mathbf{X}\mathbf{w}$ via broadcasting ([Broadcasting](06_chapter_preliminaries-01-data-manipulation.md#subsec_broadcasting)). [Figure: The shapes in $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, drawn…](#fig_linreg_design_matrix) shows the shapes involved. Searching for the best linear predictor now reduces to finding the parameters $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ that make $\hat{\mathbf{y}}$ match the observed labels $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ as closely as possible. Even when the true relationship between features and labels is only approximately linear and is contaminated by unmeasured factors and measurement noise, a linear model frequently provides a fast, interpretable, and surprisingly competitive baseline.

![The shapes in $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, drawn for $n = 6$ examples and $d = 3$ features. Each row of $\mathbf{X}$ is one example and produces one entry of $\hat{\mathbf{y}}$ (shaded); $\mathbf{w}$ holds one weight per column, and the scalar $b$ is broadcast to all $n$ entries.](img/mdl-linreg-design-matrix.svg)

<a id="fig_linreg_design_matrix" name="fig_linreg_design_matrix"></a>

#### The Squared Loss <a id="subsec_linear-regression-loss-function" name="subsec_linear-regression-loss-function"></a>

Before we can search for the best parameters, we need a quantitative measure of how badly any candidate $(\mathbf{w}, b)$ misses the observed labels. A *loss function* assigns a nonnegative penalty to the gap between prediction $\hat{y}$ and truth $y$, vanishing when the two agree. For regression, the standard choice is the *squared error*:

$$l^{(i)}(\mathbf{w}, b) = \frac{1}{2} \left(\hat{y}^{(i)} - y^{(i)}\right)^2.$$

<p align="right">(2.1.4)</p>

<a id="eq_mse" name="eq_mse"></a>

The factor of $\frac{1}{2}$ is purely a cosmetic convenience: it cancels the factor of $2$ that drops down when we differentiate the square, leaving the location of the minimum unchanged. Because the difference $\hat{y}^{(i)} - y^{(i)}$ is squared, overestimates and underestimates of equal magnitude are penalized symmetrically, while large misses are penalized much more heavily than small ones: a prediction off by $3$ incurs nine times the loss of a prediction off by $1$. Geometrically ([Figure: Fitting a line to data by minimizing the sum of squared vertical…](#fig_fit_linreg)), each residual $\hat{y}^{(i)} - y^{(i)}$ is the vertical distance between the data point and the regression line, and $2\\,l^{(i)}$ is the area of the square built on that vertical segment.

![Fitting a line to data by minimizing the sum of squared vertical residuals.](img/fit-linreg.svg)

<a id="fig_fit_linreg" name="fig_fit_linreg"></a>

To score $(\mathbf{w}, b)$ across the entire training set of $n$ examples, we average the per-example losses to form the empirical *loss* (or *cost* / *objective*):

$$
\begin{aligned}
L(\mathbf{w}, b) &= \frac{1}{n} \sum_{i=1}^n l^{(i)}(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^n \frac{1}{2}\left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right)^2 \\
&= \frac{1}{2n} \\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\\|_2^2.
\end{aligned}
$$

Dividing by $n$ puts the objective on a per-example scale, so that doubling the dataset size does not double the numerical magnitude of the loss or its gradients. Training the model means solving the optimization problem

$$\mathbf{w}^\ast, b^\ast = \mathop{\mathrm{argmin}}_{\mathbf{w},\\, b}\  L(\mathbf{w}, b).$$

Because errors are squared, a prediction off by $10$ incurs a hundred times the penalty of a prediction off by $1$, so a single corrupted label can dominate the fit. To see how severely, let us place twenty points on the line $y = 2x$, corrupt a single label to $y^{(6)} = 10{,}000$ (as a data-entry typo might), and fit a line through the origin $\hat{y} = wx$ in two ways: first by the closed-form squared-loss minimizer $w = \sum_i x^{(i)} y^{(i)} / \sum_i (x^{(i)})^2$, and second by minimizing the *mean absolute error* $\frac{1}{n}\sum_i |w x^{(i)} - y^{(i)}|$ over a fine grid of candidate slopes:

<a id="linear-regression-loss-function" name="linear-regression-loss-function"></a>

```python
x = np.arange(1.0, 21.0)
y = 2 * x
y[5] = 10000                            # corrupt a single label
w_sq = (x * y).sum() / (x * x).sum()    # squared-loss minimizer
w_grid = np.linspace(0, 30, 3001)       # slopes 0, 0.01, ..., 30
mae = np.abs(w_grid[:, None] * x - y).mean(axis=1)
w_mae = w_grid[mae.argmin()]            # MAE minimizer on the grid
print(f'true w: 2.00, squared loss: {w_sq:.2f}, MAE: {w_mae:.2f}')
```

A single corrupted point out of twenty yanks the squared-loss slope from $2.00$
all the way to $22.88$, while the absolute-error slope does not budge from
$2.00$. Under squared loss, one error of nearly $10{,}000$ overwhelms
the combined pull of all nineteen clean points; under absolute error, its pull
grows only linearly, so the nineteen clean points easily outvote it. Which
behavior is desirable depends on what kind of noise we expect in our labels, a
question we answer from first principles in
[Squared Loss and Gaussian Noise](#subsec_normal_distribution_and_squared_loss).

### Minimizing the Loss <a id="minimizing-the-loss" name="minimizing-the-loss"></a>

How do we find $(\mathbf{w}^\ast, b^\ast)$ when there are $d$ features and $n$ examples? Linear regression is one of the very few models in machine learning that admits both an exact closed-form formula and a scalable iterative optimizer. Comparing the two reveals why deep learning overwhelmingly favors iterative gradient methods.

#### The Normal Equations <a id="subsec_linear-regression-analytic-solution" name="subsec_linear-regression-analytic-solution"></a>

First, we can absorb the scalar bias $b$ into the weight vector by appending a constant column of $1$s to the design matrix: each input becomes $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ and the parameter vector becomes $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ (or equivalently, we can center both $\mathbf{X}$ and $\mathbf{y}$ by their sample means; see Exercise [Intercept and centering](#ex_linear-regression-centering)). Writing $\mathbf{X}$ and $\mathbf{w}$ in this augmented notation, the loss is simply

$$L(\mathbf{w}) = \frac{1}{2n} \\|\mathbf{y} - \mathbf{X}\mathbf{w}\\|_2^2.$$

We can find its global minimum by pure algebra, completing the square without taking a derivative, whenever $\mathbf{X}^\top\mathbf{X}$ is invertible (which holds if and only if the columns of $\mathbf{X}$ are linearly independent, requiring $n \geq d$). Define $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, so that $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Adding and subtracting $\mathbf{X}\hat{\mathbf{w}}$ inside the norm and expanding the square yields

$$
\begin{aligned}
\\|\mathbf{y} - \mathbf{X}\mathbf{w}\\|_2^2
&= \\|(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) + \mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\\|_2^2 \\
&= \\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\\|_2^2 + \\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\\|_2^2 + 2(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w}).
\end{aligned}
$$

<p align="right">(2.1.5)</p>

<a id="eq_linreg-pythagoras" name="eq_linreg-pythagoras"></a>

Look at the cross term at the end:

$$(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X} = (\mathbf{X}^\top\mathbf{y} - \mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}})^\top = \mathbf{0}^\top.$$

It vanishes identically for *every* $\mathbf{w}$. What remains is a sum of two nonnegative squared norms. The first term, $\\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\\|_2^2$, does not depend on $\mathbf{w}$ at all; the second term, $\\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\\|_2^2$, is zero if and only if $\mathbf{w} = \hat{\mathbf{w}}$ (since $\mathbf{X}$ has full column rank). Thus $\hat{\mathbf{w}}$ is the unique global minimizer. We could reach the same equation via calculus by setting the gradient $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ to zero, producing the classic *normal equations*:

$$\mathbf{X}^\top \mathbf{X}\\, \mathbf{w}^\ast = \mathbf{X}^\top \mathbf{y}, \qquad \textrm{or} \qquad \mathbf{w}^\ast = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}.$$

When the columns of $\mathbf{X}$ are linearly dependent (for instance, when two features are redundant or when $d \gt  n$), $\mathbf{X}^\top\mathbf{X}$ is singular: a least-squares minimizer still exists, but infinitely many weight vectors achieve the same minimum loss (Exercise [Singular design matrix](#ex_linear-regression-singular-design-matrix)).

In code, you should almost never form $(\mathbf{X}^\top\mathbf{X})^{-1}$ explicitly; dedicated least-squares solvers (`lstsq`) use QR or SVD factorizations that are far more numerically stable at a similar cost. Let us verify the normal equations on the three-point line model from [Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus) with inputs $0, 1, 2$, labels $1, 1, 0$, and augmented rows $(1, \textrm{input})$, so that $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ holds the intercept first and the slope second. We also check that the residual vector $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ satisfies $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ up to `float32` precision:

<a id="linear-regression-the-normal-equations" name="linear-regression-the-normal-equations"></a>

```python
X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows (1, input)
y = torch.tensor([[1.0], [1.0], [0.0]])
w_hat = torch.linalg.lstsq(X, y).solution
r = X @ w_hat - y                                       # errors
print('w_hat:', tuple(round(float(v), 4) for v in w_hat[:, 0]))
print('r:', tuple(round(float(v), 4) for v in r[:, 0]))
print(f'max |X^T r|: {float((X.T @ r).abs().max()):.0e}')
```

#### Least Squares as Projection <a id="least-squares-as-projection" name="least-squares-as-projection"></a>

Why are these called the *normal* equations? The identity [Eq. 2.1.5](#eq_linreg-pythagoras) with the vanishing cross term is literally the Pythagorean theorem in $\mathbb{R}^n$ ([Figure: Least squares as orthogonal projection in $\mathbb{R}^n$](#fig_linreg_projection)). As $\mathbf{w}$ ranges over $\mathbb{R}^d$, the possible prediction vectors $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ sweep out a $d$-dimensional subspace of $\mathbb{R}^n$: the column space (or span) of $\mathbf{X}$. Usually the observed label vector $\mathbf{y} \in \mathbb{R}^n$ does not lie in that subspace, because no linear combination of the $d$ feature columns reproduces all $n$ noisy observations.

![Least squares as orthogonal projection in $\mathbb{R}^n$. The column space of $\mathbf{X}$ contains every prediction vector $\mathbf{X}\mathbf{w}$; the closest point to $\mathbf{y}$ is the orthogonal projection $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$, whose residual $\mathbf{y} - \hat{\mathbf{y}}$ is perpendicular (normal) to every column of $\mathbf{X}$.](img/mdl-linreg-projection.svg)

<a id="fig_linreg_projection" name="fig_linreg_projection"></a>

Minimizing $\\|\mathbf{y} - \mathbf{X}\mathbf{w}\\|_2^2$ means finding the point $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ in the column space of $\mathbf{X}$ that lies closest to $\mathbf{y}$ in Euclidean distance. By elementary geometry, the closest point in a flat subspace is the *orthogonal projection* of $\mathbf{y}$ onto that subspace: the unique point whose difference vector $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ is perpendicular (*normal*) to every column of $\mathbf{X}$. Requiring $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ to be orthogonal to all columns of $\mathbf{X}$ is written $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$, which is none other than the normal equations.

#### Minibatch Stochastic Gradient Descent <a id="subsec_linear-regression-minibatch-sgd" name="subsec_linear-regression-minibatch-sgd"></a>

If linear regression has a one-line analytic solution, why not stop here? Two obstacles rule out closed-form solutions across modern deep learning:

1. **Computational scaling:** Forming $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ costs $O(nd^2)$ operations and solving the $d \times d$ system costs $O(d^3)$. When a dataset has millions of examples and a model has millions or billions of parameters, storing or inverting a $d \times d$ matrix is completely out of the question.
2. **Nonlinearity:** As soon as we replace the squared loss with another objective (like cross-entropy in [Chapter 3](08_chapter_linear-classification.md#chap_classification)) or stack nonlinear hidden layers ([Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons)), no closed-form solution exists at all.

Instead, we train almost every deep learning model iteratively using *gradient descent* and its stochastic variants. Recall from [Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus) that the gradient $\nabla L(\mathbf{w}, b)$ points in the direction of steepest ascent of the loss. Stepping in the *opposite* direction reduces the loss, yet evaluating the full gradient $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ requires a pass over all $n$ training examples just to take a single parameter step. When $n = 10^7$, full-batch gradient descent is glacially slow and statistically wasteful, because the average gradient over 100 randomly chosen examples is already a usable estimate of the average over 10 million. How accurate that estimate is depends on the size of the sample, not on the size of the dataset it was drawn from.

*Minibatch stochastic gradient descent* (minibatch SGD) exploits this statistical redundancy. At each step $t$, we draw a small random *minibatch* $\mathcal{B}_t \subset \\{1, \ldots, n\\}$ of $|\mathcal{B}|$ examples, average the loss gradients over $\mathcal{B}_t$ alone, and update the parameters with a positive *learning rate* (step size) $\eta \gt  0$:

$$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \partial_{(\mathbf{w}, b)}\\, l^{(i)}(\mathbf{w}, b).$$

Because $\mathcal{B}_t$ is sampled uniformly from the training set, the minibatch gradient is an *unbiased estimator* of the true full-batch gradient, with standard error decaying as $1/\sqrt{|\mathcal{B}|}$. For linear regression under the squared loss [Eq. 2.1.4](#eq_mse), differentiating $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ explicitly gives the update rule

$$
\begin{aligned}
\mathbf{w} &\leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right),\\
b &\leftarrow b - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right).
\end{aligned}
$$

<p align="right">(2.1.6)</p>

<a id="eq_linreg_batch_update" name="eq_linreg_batch_update"></a>

Look at what each term does: the scalar $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ is the signed prediction error on example $i$. If the model overpredicts ($\hat{y}^{(i)} \gt  y^{(i)}$), the update subtracts a multiple of $\mathbf{x}^{(i)}$ from $\mathbf{w}$ and nudges $b$ downward, pulling the next prediction closer to $y^{(i)}$. Notice also the conceptual distinction: $\mathbf{w}$ and $b$ are *model parameters* learned by optimization, whereas the minibatch size $|\mathcal{B}|$ and learning rate $\eta$ are *hyperparameters* chosen before training starts (and tuned on held-out validation data, as we discuss in [Section 2.6](07_chapter_linear-regression-02-generalization.md#sec_generalization_basics)).

#### Gradient Noise and the Learning Rate <a id="gradient-noise-and-the-learning-rate" name="gradient-noise-and-the-learning-rate"></a>

How does the trajectory of minibatch SGD compare with full-batch gradient descent? Consider the contours of the empirical loss $L(\mathbf{w})$ around the least-squares solution $\hat{\mathbf{w}}$ ([Figure: Full-batch gradient descent (black) marches smoothly along the…](#fig_linreg_gd_sgd)). Full-batch gradient descent computes the gradient of $L$ over all $n$ examples at every step, marching smoothly across the elliptic contours into the minimum $\hat{\mathbf{w}}$ (provided $\eta$ is not so large that it overshoots and diverges).

Minibatch SGD follows a different path. Even at the global minimum $\hat{\mathbf{w}}$, where the average gradient across all $n$ examples is zero, individual noisy examples still have nonzero residuals $\hat{y}^{(i)} - y^{(i)} \neq 0$. A random minibatch $\mathcal{B}_t$ almost never has its per-example gradients cancel out to zero. Consequently, at constant learning rate $\eta$, minibatch SGD quickly descends into a small neighborhood of $\hat{\mathbf{w}}$ and then fluctuates perpetually inside a *noise ball* around $\hat{\mathbf{w}}$ whose squared radius scales as $\eta / |\mathcal{B}|$.

![Full-batch gradient descent (black) marches smoothly along the gradient of $L$ to the minimum $\hat{\mathbf{w}}$, taking one pass over all $n$ examples per step. Minibatch SGD (color) takes $n/|\mathcal{B}|$ inexpensive steps per pass using noisy gradient estimates, descending rapidly to a small noise ball around $\hat{\mathbf{w}}$; quartering the learning rate (right) shrinks the ball.](img/mdl-linreg-gd-sgd.svg)

<a id="fig_linreg_gd_sgd" name="fig_linreg_gd_sgd"></a>

Halving $\eta$ or doubling $|\mathcal{B}|$ shrinks that terminal noise ball, and decaying $\eta \to 0$ over the course of training lets the iterates settle onto $\hat{\mathbf{w}}$ ([Chapter 9](15_chapter_optimization.md#chap_optimization)). In practice, however, reaching the bottom of the training loss to ten decimal places is rarely desirable: our ultimate goal is low error on *unseen* data, and because $\hat{\mathbf{w}}$ itself deviates from the true population parameters by statistical estimation error of order $1/\sqrt{n}$, a small optimization jitter inside that statistical uncertainty costs nothing in generalization.

#### Vectorization for Speed <a id="vectorization-for-speed" name="vectorization-for-speed"></a>

When implementing minibatch updates [Eq. 2.1.6](#eq_linreg_batch_update), you should never loop over the examples $i \in \mathcal{B}_t$ one by one in Python. Instead, we *vectorize* the computation, expressing the entire minibatch forward pass and gradient step as array and matrix operations dispatched to C++/CUDA libraries that run in parallel across SIMD vector units or GPU cores.

To see the difference firsthand, let us benchmark predicting the labels of $n = 1{,}000$ examples with weights $\mathbf{w} = (2, -3.4)^\top$ and bias $b = 4.2$: first one example at a time in a Python `for` loop, and then for all $1{,}000$ examples at once with a single matrix product `X @ w + b`:

<a id="linear-regression-vectorization-for-speed-1" name="linear-regression-vectorization-for-speed-1"></a>

```python
n = 1000
X = torch.ones(n, 2)                # the values do not affect the timing
w = torch.tensor([[2.0], [-3.4]])
b = 4.2
# Wait until the device has finished (CUDA runs asynchronously)
wait = lambda x: torch.cuda.synchronize() if torch.cuda.is_available() else None
```

Our timing helper `seconds` runs a warm-up call first (to absorb one-time setup
and JIT compilation costs) and calls `wait` before stopping the clock, since GPU
and accelerator frameworks dispatch operations asynchronously and may return to
Python while the hardware is still computing.

<a id="linear-regression-vectorization-for-speed-2" name="linear-regression-vectorization-for-speed-2"></a>

```python
def seconds(f):
    """Time one call of f, after a warm-up call."""
    wait(f())
    start = time.perf_counter()
    wait(f())
    return time.perf_counter() - start
```

<a id="linear-regression-vectorization-for-speed-3" name="linear-regression-vectorization-for-speed-3"></a>

```python
loop = seconds(lambda: [X[i:i + 1] @ w + b for i in range(n)])
vectorized = seconds(lambda: X @ w + b)
print(f'one example at a time: {loop * 1e3:8.3f} ms')
print(f'all examples at once:  {vectorized * 1e3:8.3f} ms')
print(f'speedup: {loop / vectorized:.0f}x')
```

Even though both paths perform the same arithmetic, computing all $1{,}000$
predictions in a single vectorized call is hundreds of times faster. The loop
pays Python interpreter overhead and kernel-launch latency on every single
example, whereas the matrix multiplication pays that overhead once and hands the
entire batch to a single compiled linear-algebra routine. Throughout this book, vectorizing over minibatches—turning $n$ inner products $\mathbf{w}^\top\mathbf{x}^{(i)}$ into one matrix-vector product $\mathbf{X}\mathbf{w}$—is the single most important habit for writing fast deep learning code.

### Squared Loss and Gaussian Noise <a id="subsec_normal_distribution_and_squared_loss" name="subsec_normal_distribution_and_squared_loss"></a>

So far we motivated the squared error loss $\frac{1}{2}(\hat{y} - y)^2$ by geometric convenience and clean derivatives. Now let us ask Gauss's deeper question: *what probabilistic assumption about the data makes minimizing squared error the statistically optimal thing to do?*

#### The Normal Distribution <a id="the-normal-distribution" name="the-normal-distribution"></a>

Recall the normal (or Gaussian) distribution with mean $\mu$ and variance $\sigma^2$ (standard deviation $\sigma$), whose probability density is

$$p(x) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (x - \mu)^2\right).$$

This density forms a symmetric bell-shaped curve centered at $\mu$, whose width is set by the standard deviation $\sigma$ (about 68% of the probability lies within $\sigma$ of the mean and about 95% within $2\sigma$). Because the *squared* deviation $(x - \mu)^2$ appears inside the negative exponential, extreme
deviations are vanishingly unlikely: a value $5\sigma$ from the mean has density
$e^{-12.5} \approx 4 \times 10^{-6}$ times that at the peak. We write
$\epsilon \sim \mathcal{N}(\mu, \sigma^2)$ to denote a normally distributed random
variable. Because sums of many small independent disturbances converge toward a
normal distribution ([Gaussian](33_chapter_mdl-probability-statistics-03-distributions.md#subsec_mdl-gaussian-clt)), the Gaussian is the
natural default model for well-behaved measurement noise.

Formally, linear regression with additive Gaussian noise assumes that every
observed label is the linear signal plus an independent normal noise term:

$$y = \mathbf{w}^\top \mathbf{x} + b + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2).$$

Under this model, the conditional mean $\mathbb{E}[y \mid \mathbf{x}]$ is indeed
$\mathbf{w}^\top \mathbf{x} + b$ (matching [The Linear Model](#subsec_linear_model)), and
labels scatter symmetrically around the line with the same noise scale $\sigma$
at every input $\mathbf{x}$ ([Figure: The Gaussian noise model](#fig_linreg_gaussian_noise)).

![The Gaussian noise model. For every input $x$, the label $y$ is drawn from a normal density $p(y \mid x)$ centered on the line $wx + b$, with the same width everywhere.](img/mdl-linreg-gaussian-noise.svg)

<a id="fig_linreg_gaussian_noise" name="fig_linreg_gaussian_noise"></a>

#### Maximum Likelihood <a id="maximum-likelihood" name="maximum-likelihood"></a>

Under this additive Gaussian noise model, given features $\mathbf{x}$, the conditional distribution of the observed label $y$ is normal with mean $\mathbf{w}^\top\mathbf{x} + b$ and variance $\sigma^2$:

$$P(y \mid \mathbf{x}) = \frac{1}{\sqrt{2 \pi \sigma^2}} \exp\left(-\frac{1}{2 \sigma^2} (y - \mathbf{w}^\top \mathbf{x} - b)^2\right).$$

According to the principle of *maximum likelihood*, we should choose $(\mathbf{w}, b)$ to maximize the conditional probability density of observing the entire dataset $\\{y^{(1)}, \ldots, y^{(n)}\\}$ given $\\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\\}$. Assuming the examples are drawn independently, the dataset likelihood factors into the product $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Maximizing a positive product is equivalent to minimizing its negative logarithm, the *negative log-likelihood*:

$$-\log P(\mathbf{y} \mid \mathbf{X}) = \sum_{i=1}^n \frac{1}{2} \log(2 \pi \sigma^2) + \frac{1}{2 \sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2.$$

Look closely at the two terms on the right. The first term, $\frac{n}{2}\log(2\pi\sigma^2)$, does not depend on $\mathbf{w}$ or $b$ at all. The second term is simply $\frac{n}{\sigma^2} L(\mathbf{w}, b)$, our mean squared error loss scaled by the positive constant $n/\sigma^2$. Therefore, minimizing the squared error loss produces the *maximum-likelihood estimator* of $(\mathbf{w}, b)$ under independent homoscedastic Gaussian noise, regardless of the value of $\sigma^2$.

#### Choosing a Loss from a Noise Model <a id="subsec_linreg-loss-menu" name="subsec_linreg-loss-menu"></a>

What does the squared loss do when the noise is *not* Gaussian? The answer needs no likelihood at all. Fix an input $\mathbf{x}$ and ask which single number $c$ minimizes the expected squared error $\mathbb{E}[(y - c)^2 \mid \mathbf{x}]$. Setting the derivative $2(c - \mathbb{E}[y \mid \mathbf{x}])$ to zero gives the conditional mean $c = \mathbb{E}[y \mid \mathbf{x}]$, for any noise distribution with finite variance. The expected absolute error $\mathbb{E}[|y - c| \mid \mathbf{x}]$ is minimized by the conditional *median* instead. Tilt it, so that each unit of underestimation costs $q$ and each unit of overestimation costs $1 - q$, and the minimizer becomes the $q$-quantile; forecasters, who need a 90% demand level more often than a mean, call this the *pinball loss*. The corrupted label in [The Squared Loss](#subsec_linear-regression-loss-function) showed this difference: a mean follows one enormous value, and a median ignores it. Choosing a loss therefore means choosing which statistic of $y$ the model predicts, whatever the noise turns out to be.

The maximum-likelihood connection adds a principled recipe for designing loss functions whenever Gaussian noise is *not* the right model of reality ([Figure: Three regression loss functions (right) and the noise densities…](#fig_linreg-loss-menu)):

| Output type | Noise model | Loss (negative log-likelihood) | Statistic predicted |
|:--|:--|:--|:--|
| real-valued, well-behaved noise | Gaussian | squared error (this section) | mean of $y$ |
| real-valued, outliers or heavy tails | Laplace | absolute error (exercise [Laplace noise](#ex_linear-regression-laplace-noise)) | median of $y$ |
| positive, multiplicative fluctuations (prices) | Gaussian on $\log y$ | squared error on $\log y$ (exercise [Beyond Gaussian noise](#ex_linear-regression-beyond-gaussian-noise)) | mean of $\log y$ |
| counts (sales, arrivals) | Poisson | $\nu(\mathbf{x}) - y \log \nu(\mathbf{x})$ (exercise [Counting apples](#ex_linear-regression-counting-apples)) | mean of $y$ |

- **Heavy-tailed outliers (Laplace noise $\rightarrow$ $\ell_1$ loss):** If occasional corrupted measurements produce wild outliers, the quadratic growth of $(\hat{y} - y)^2$ lets a single bad data point yank the fitted line toward itself. Modeling the noise with heavier exponential tails via the Laplace distribution $p(\epsilon) = \frac{1}{2\tau}\exp(-|\epsilon|/\tau)$ turns the negative log-likelihood into the *absolute error* ($\ell_1$) loss $|\hat{y} - y|$ (Exercise [Laplace noise](#ex_linear-regression-laplace-noise)), whose gradient has constant magnitude $\pm 1$ no matter how far an outlier sits.
- **Combining smooth optima with outlier robustness (Huber loss):** Because $|\hat{y} - y|$ has a sharp corner at zero where its derivative jumps between $-1$ and $+1$, practitioners often use the *Huber loss*, which splices a quadratic bowl for small residuals ($|\hat{y} - y| \leq \delta$) onto linear slopes for large residuals ($|\hat{y} - y| \gt  \delta$).
- **Count data (Poisson noise):** When the target $y \in \\{0, 1, 2, \ldots\\}$ is a discrete count (such as daily customer arrivals), a Poisson likelihood leads to its own convex negative log-likelihood (Exercise [Counting apples](#ex_linear-regression-counting-apples)).

![Three regression loss functions (right) and the noise densities $p(\epsilon) \propto \exp(-l(\epsilon))$ that the first two correspond to under maximum likelihood (left): squared error (Gaussian) and absolute error (Laplace), with the Huber loss between them. The log-scale inset shows the heavier Laplace tails.](img/mdl-linreg-loss-menu.svg)

<a id="fig_linreg-loss-menu" name="fig_linreg-loss-menu"></a>

### Linear Regression as a Neural Network <a id="linear-regression-as-a-neural-network" name="linear-regression-as-a-neural-network"></a>

To connect linear regression to the deep architectures of later chapters, we can draw it as a single-layer neural network ([Figure: Linear regression is a single-layer neural network (a single…](#fig_single_neuron)). The diagram shows the input features $x_1, \ldots, x_d$ as nodes in the *input layer*, each wired with its own synaptic weight $w_1, \ldots, w_d$ into a single computing unit $o_1$ in the *output layer*, which sums the weighted inputs, adds the bias $b$, and emits $\hat{y} = o_1$.

![Linear regression is a single-layer neural network (a single artificial neuron).](img/singleneuron.svg)

<a id="fig_single_neuron" name="fig_single_neuron"></a>

By convention, we count only layers that hold tunable parameters, so linear regression is a *one-layer* network. Because every input feature connects to the output node, this layer is called a *fully connected layer* (or *dense layer*). Individual neurons in the cortex likewise integrate weighted signals from thousands of synapses on their dendrites, an analogy that inspired early pioneers like McCulloch and Pitts (McCulloch & Pitts, 1943), though our focus throughout this book is on the mathematics and engineering of composing such layers into deep networks.

### Summary <a id="summary" name="summary"></a>

Linear regression predicts a continuous target via an affine combination of the features, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, and scores misfit by the mean squared error $L(\mathbf{w}, b) = \frac{1}{2n}\\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\\|_2^2$. Geometrically, the closed-form normal equations $\mathbf{X}^\top\mathbf{X}\mathbf{w}^\ast = \mathbf{X}^\top\mathbf{y}$ project $\mathbf{y}$ orthogonally onto the column space of $\mathbf{X}$, but forming and solving that $d \times d$ system costs $O(nd^2 + d^3)$ operations and does not generalize to nonlinear networks. Minibatch stochastic gradient descent instead updates the parameters with vectorized matrix operations on small random batches $\mathcal{B}_t$, descending rapidly in $O(|\mathcal{B}|d)$ work per step to a small noise ball around the optimum. Statistically, minimizing squared error is maximum-likelihood estimation under additive Gaussian noise; replacing the Gaussian model with heavier-tailed or discrete distributions yields alternative losses such as absolute error and the Poisson negative log-likelihood.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_linear-regression-centering" name="ex_linear-regression-centering"></a>**Intercept and centering.** Appending a constant feature $1$ to every
   input turns the affine model $\mathbf{w}^\top \mathbf{x} + b$ into a
   linear model in $(\mathbf{x}, 1)$. Centering the data removes the bias
   in a different way. Let $\bar{\mathbf{x}}$ and $\bar{y}$ be the averages
   of the features and of the labels over the training set.
    1. Show that every minimizer $(\hat{\mathbf{w}}, \hat{b})$ of the
       squared loss satisfies
       $\hat{b} = \bar{y} - \hat{\mathbf{w}}^\top \bar{\mathbf{x}}$, and
       conclude that the errors $\hat{y}^{(i)} - y^{(i)}$ of a least-squares
       fit with a bias sum to zero.
    1. Show that $\hat{\mathbf{w}}$ is a least-squares fit without bias to
       the centered data
       $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\\, y^{(i)} - \bar{y})$.

1. <a id="ex_linear-regression-laplace-noise" name="ex_linear-regression-laplace-noise"></a>**Laplace noise.** Assume that the additive noise $\epsilon$ follows
   the Laplace distribution with scale $1$ (see
   [Section 36.3](33_chapter_mdl-probability-statistics-03-distributions.md#sec_mdl-distributions)), that is,
   $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Write out the negative log-likelihood of the data under the model
       $-\log p(\mathbf y \mid \mathbf X)$.
    1. Determine whether a closed-form solution exists.
    1. Write the minibatch stochastic gradient descent update for
       $(\mathbf{w}, b)$ under this loss in the form of
       [Eq. 2.1.6](#eq_linreg_batch_update), using $0$ where $|\cdot|$ has no
       derivative, at zero, and elsewhere its slope
       $\mathrm{sign}(\cdot) = \pm 1$. A substitute of this kind is
       called a *subgradient*. Compare how the size of each example's
       contribution depends on its error under this loss and under the
       squared loss.
    1. [code] Apply this update to the corrupted-label data of
       [The Squared Loss](#subsec_linear-regression-loss-function), for a line through
       the origin, using the full dataset in every step, the learning rate
       0.002, and 2,000 steps from $w = 0$. The minimizer of the absolute
       error is exactly $w = 2$. Where do the iterates end? Explain why they
       do not settle at the minimizer, and propose a fix.

1. <a id="ex_linear-regression-beyond-gaussian-noise" name="ex_linear-regression-beyond-gaussian-noise"></a>**Beyond Gaussian noise.** Suppose you use regression to estimate the
   price of houses or of stocks.
    1. Model the price directly as
       $y = \mathbf{w}^\top \mathbf{x} + b + \epsilon$ with
       $\epsilon \sim \mathcal{N}(0, \sigma^2)$, and take
       $\sigma = 100{,}000$ dollars. Compute the probability that the model
       assigns to a negative price for a house whose predicted price is
       $50{,}000$ dollars. Explain why no single $\sigma$ suits both this
       house and a house whose predicted price is $5{,}000{,}000$ dollars.
    1. Now regress on the logarithm of the price,
       $\log \textrm{price} = \mathbf{w}^\top \mathbf{x} + b + \epsilon$,
       where $\epsilon \sim \mathcal{N}(0, \sigma^2)$ now acts on the log
       scale. Compute the conditional mean and standard deviation of the
       price and show that their ratio does not depend on $\mathbf{x}$.
       Determine whether $\exp(\mathbf{w}^\top \mathbf{x} + b)$ is an
       unbiased prediction of the price. The same modeling choice underlies
       the Black--Scholes model of option pricing (Black & Scholes, 1973).

1. <a id="ex_linear-regression-counting-apples" name="ex_linear-regression-counting-apples"></a>**Counting apples.** Suppose we want to use regression to estimate the
   *number* of apples sold in a grocery store.
    1. Identify the problems with a Gaussian additive noise model for such
       a target.
    1. The [Poisson distribution](https://en.wikipedia.org/wiki/Poisson_distribution)
       models counts. It is given by
       $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, where $\nu \gt  0$
       is the rate and $k \in \\{0, 1, 2, \ldots\\}$ is the observed count.
       Prove that $\mathbb{E}[k] = \nu$.
    1. Derive the negative log-likelihood of a count $k$ under a rate
       $\nu(\mathbf{x})$ that depends on the features, dropping terms
       that do not depend on the parameters, and check it against the table
       in [Choosing a Loss from a Noise Model](#subsec_linreg-loss-menu).
    1. Compare the parameterizations
       $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ and
       $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$.
       Determine for each whether $\nu(\mathbf{x}) \gt  0$ holds for all
       inputs and parameters, and state the consequence for the loss of
       part (c). Write that loss in terms of $(\mathbf{w}, b)$ for the
       second parameterization.

1. [code] **The size of the noise ball.** Generate $n = 1{,}000$ examples with
   two features drawn from $\mathcal{N}(0, 1)$ and labels
   $y = \mathbf{x}^\top \mathbf{w}^\ast + \epsilon$, where
   $\mathbf{w}^\ast = (2, -3.4)$ and $\epsilon \sim \mathcal{N}(0, 1)$, and
   compute the least-squares solution $\hat{\mathbf{w}}$ with `lstsq`.
    1. Run minibatch SGD without a bias, starting at $\hat{\mathbf{w}}$,
       with minibatches of 10 and $\eta = 0.1$ for 20,000 steps. Estimate
       the mean squared distance $\mathbb{E}\\|\mathbf{w} - \hat{\mathbf{w}}\\|^2$ of
       the iterates from $\hat{\mathbf{w}}$.
    1. Repeat for $\eta \in \\{0.05, 0.025\\}$ and for minibatch sizes 20
       and 40. Check that the mean squared distance is roughly
       proportional to $\eta / |\mathcal{B}|$.
    1. Why does the distance not depend on how far $\hat{\mathbf{w}}$ is
       from $\mathbf{w}^\ast$? What would change if the labels had no noise
       at all?

1. <a id="ex_linear-regression-singular-design-matrix" name="ex_linear-regression-singular-design-matrix"></a>**Singular design matrix.** ● Full column rank makes the least-squares
   minimizer unique. Suppose instead that $\mathbf{X}^\top \mathbf{X}$ is
   singular.
    1. Show that a minimizer of $\\|\mathbf{y} - \mathbf{X}\mathbf{w}\\|^2$
       still exists and characterize the set of all minimizers.
    1. Write the singular value decomposition as
       $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ with
       orthogonal $\mathbf{U}$ and $\mathbf{V}$ and a rectangular diagonal
       $\boldsymbol{\Sigma}$ of nonnegative singular values. The
       Moore--Penrose pseudoinverse is

       $$\mathbf{X}^{\dagger} = \mathbf{V}\boldsymbol{\Sigma}^{\dagger}\mathbf{U}^\top,$$

       where $\boldsymbol{\Sigma}^{\dagger}$ transposes
       $\boldsymbol{\Sigma}$ and inverts its nonzero entries. Show that
       $\mathbf{X}^{\dagger}\mathbf{y}$ is the minimizer of smallest norm
       within the set of part (a).
    1. Starting from $\mathbf{w} = \mathbf{0}$, which minimizer does
       gradient descent converge to? State whether the answer changes for
       minibatch stochastic gradient descent.

[Discussions](https://d2l.discourse.group/t/258)

## Synthetic Data <a id="sec_synthetic-regression-data" name="sec_synthetic-regression-data"></a>

Real-world datasets are messy, and worse yet, they never come with an answer key: when you train a new algorithm on real housing records and get a weight vector $\hat{\mathbf{w}}$, you have no way of knowing the true data-generating parameters $\mathbf{w}^\ast$ or the irreducible noise floor. Before unleashing an implementation on real data, a seasoned researcher first tests it on *synthetic data* generated from a known ground-truth model.

On a synthetic dataset, we control the feature distribution, the true weights $\mathbf{w}^\ast$ and bias $b^\ast$, the sample size $n$, and the noise level $\sigma$. That gives us two direct checks on our code: we can test whether the learned parameters $(\hat{\mathbf{w}}, \hat{b})$ approach $(\mathbf{w}^\ast, b^\ast)$, and we can compare the final loss against the theoretical noise floor $\frac{1}{2}\sigma^2$. In this section, we build the synthetic dataset that we use throughout the next three sections, inspect its scatter plots, and compute the least-squares fit as a reference benchmark.

<a id="synthetic-regression-data" name="synthetic-regression-data"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Generating the Data <a id="generating-the-data" name="generating-the-data"></a>

To keep visualization effortless while exercising multi-feature matrix algebra, we generate $n = 1{,}000$ training examples with $d = 2$ features. We draw the design matrix $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$ with independent standard normal entries $X_{ij} \sim \mathcal{N}(0, 1)$, and generate the labels from the linear model

$$\mathbf{y} = \mathbf{X} \mathbf{w}^\ast + b^\ast + \boldsymbol{\epsilon},$$

using ground-truth parameters

$$\mathbf{w}^\ast = (2,\\, -3.4)^\top, \qquad b^\ast = 4.2,$$

and additive Gaussian noise $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ with standard deviation $\sigma = 0.01$. Notice that the signal $(\mathbf{X}\mathbf{w}^\ast + b^\ast)$ varies on a scale of several units, whereas the noise $\sigma = 0.01$ is hundreds of times smaller—so any healthy optimizer should recover $\mathbf{w}^\ast$ and $b^\ast$ to within a few thousandths.

<a id="synthetic-regression-data-generating-the-data-1" name="synthetic-regression-data-generating-the-data-1"></a>

```python
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = d2l.randn(n, len(w))
    eps = d2l.randn(n, 1) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

Let us draw $2{,}000$ examples using $\mathbf{w}^\ast = (2, -3.4)$, $b^\ast = 4.2$, and
$\sigma = 0.01$: we will reserve the first $1{,}000$ for training and the
remaining $1{,}000$ for validation. Because the validation examples come from the
exact same distribution but are never touched during fitting, evaluating our
loss on them reveals how accurately the model predicts unseen data—a distinction
we examine closely in [Section 2.6](07_chapter_linear-regression-02-generalization.md#sec_generalization_basics).

<a id="synthetic-regression-data-generating-the-dataset-2" name="synthetic-regression-data-generating-the-dataset-2"></a>

```python
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000)
```

Each row of `X` stores a two-dimensional feature vector and each row of `y`
stores its corresponding scalar label. Inspecting the first example and
backing out its noise $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{\ast\top}\mathbf{x}^{(1)} + b^\ast)$ gives
us an immediate sanity check.

<a id="synthetic-regression-data-generating-the-dataset-3" name="synthetic-regression-data-generating-the-dataset-3"></a>

```python
x, label = X[0], y[0, 0]
eps = label - (d2l.reduce_sum(w_star * x) + b_star)
print(f'features: ({float(x[0]):.4f}, {float(x[1]):.4f})')
print(f'label: {float(label):.4f}, noise: {float(eps):.4f}')
```

For our first example, verify the math by hand: $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ matches $y^{(1)}$ up to the tiny $\mathcal{N}(0, 0.01^2)$ perturbation.

### Inspecting the Data <a id="inspecting-the-data" name="inspecting-the-data"></a>

Before fitting any model, let us plot the label $y$ against each feature $x_1$ and $x_2$ individually:

<a id="synthetic-regression-data-inspecting-the-data" name="synthetic-regression-data-inspecting-the-data"></a>

```python
d2l.set_figsize((7, 2.5))
_, axes = d2l.plt.subplots(1, 2, sharey=True)
for j, ax in enumerate(axes):
    ax.scatter(d2l.numpy(X[:1000, j]), d2l.numpy(y[:1000, 0]), s=2)
    ax.set_xlabel(f'$x_{j + 1}$')
    ax.set_ylabel('$y$' if j == 0 else '')
```

Each scatter plot reveals a clear linear trend with the expected sign: $y$ climbs with $x_1$ (slope $+2$) and falls more steeply with $x_2$ (slope $-3.4$). Why does each 2D scatter plot look like a thick band rather than a razor-thin line when $\sigma = 0.01$ is so tiny? Because plotting $y$ against $x_2$ alone ignores each point's variation in $x_1$: the unplotted term $2 x_1$ has standard deviation $2$, which spreads the vertical position of the points across a band several units wide. Viewing marginal 2D projections of a multivariate relationship always folds the unplotted coordinates into apparent vertical scatter.

### Recovering the Parameters <a id="subsec_synthetic-regression-data-recovery" name="subsec_synthetic-regression-data-recovery"></a>

Since we derived the closed-form normal equations in [The Normal Equations](#subsec_linear-regression-analytic-solution), let us compute the exact least-squares solution $(\hat{\mathbf{w}}, \hat{b})$ on our 1,000 examples right now using `lstsq` on the augmented design matrix $[\mathbf{X}, \mathbf{1}]$. This gives us the gold-standard finite-sample fit that minibatch SGD in [Section 2.3](#sec_linear_scratch) will aim to match:

<a id="synthetic-regression-data-recovering-the-parameters-1" name="synthetic-regression-data-recovering-the-parameters-1"></a>

```python
n = 1000                                          # The training examples
X1 = torch.cat((X[:n], torch.ones(n, 1)), 1)      # A column of ones for b
w_hat = torch.linalg.lstsq(X1, y[:n]).solution[:, 0]
```

Now we print the actual estimation errors alongside our predicted standard error
$\sigma / \sqrt{n}$.

<a id="synthetic-regression-data-recovering-the-parameters-2" name="synthetic-regression-data-recovering-the-parameters-2"></a>

```python
e_w = d2l.numpy(w_hat[:2] - w_star)
print(f'error in w: ({e_w[0]:.1e}, {e_w[1]:.1e})')
print(f'error in b: {float(w_hat[2] - b_star):.1e}')
print(f'standard error: {noise / n ** 0.5:.1e}')
```

Even with `lstsq` solving the empirical loss to machine precision, $(\hat{\mathbf{w}}, \hat{b})$ differs from the true $(2, -3.4, 4.2)$ in the fourth decimal place. That tiny discrepancy is *statistical estimation error*, not numerical error: the 1,000 noise draws $\boldsymbol{\epsilon}$ happen to correlate slightly with the columns of $\mathbf{X}$, tilting the least-squares plane by a quantity of order $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ (Exercise [Recovery under noise](#ex_synthetic-regression-data-recovery-under-noise)). This is a limit of the data, not of the solver: no unbiased estimator computed from these 1,000 noisy points has a smaller expected squared error (the *Cramér–Rao bound*), although a single run can land closer by luck. And as Exercise [A model that does not fit](#ex_synthetic-regression-data-misspecified) explores, when the true data-generating function is nonlinear, least squares finds the best linear approximation to it over the feature distribution.

### Summary <a id="summary-2" name="summary-2"></a>

Generating synthetic data from a known linear model $\mathbf{y} = \mathbf{X}\mathbf{w}^\ast + b^\ast + \boldsymbol{\epsilon}$ with $\mathbf{w}^\ast = (2, -3.4)^\top$, $b^\ast = 4.2$, and $\sigma = 0.01$ gives us two quantitative checks that real data lack: an irreducible loss floor of $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ and known ground-truth parameters. Plotting $y$ against a single coordinate $x_j$ folds the variation of the unplotted features into the vertical spread, turning a nearly noiseless plane into a wide 2D band. Even an exact least-squares solver deviates from $(\mathbf{w}^\ast, b^\ast)$ by statistical estimation error of order $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ for $n = 1{,}000$), setting the accuracy target for iterative optimization in the next section.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_synthetic-regression-data-recovery-under-noise" name="ex_synthetic-regression-data-recovery-under-noise"></a>[code] **Recovery under noise.** ● Repeat the least-squares fit of
   [Recovering the Parameters](#subsec_synthetic-regression-data-recovery) on 1,000 independent
   datasets for each setting below, and measure the standard deviation of
   the estimation error $\hat{w}_1 - w_1^\ast$ of the first weight.
    1. Vary `noise` over $\\{0.001, 0.01, 0.1, 1\\}$ with 1,000 training
       examples, and the number $n$ of training examples over
       $\\{10, 100, 1{,}000, 10{,}000\\}$ with `noise=0.01`. Plot both measurements against the prediction
       $\sigma/\sqrt{n}$ on logarithmic axes.
    1. Find the smallest $n$ at which the measurement agrees with
       $\sigma/\sqrt{n}$ to within 10%, and say which approximation behind
       that prediction fails for fewer examples.
    1. Write $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$,
       $\tilde{\mathbf{w}}^\ast = (\mathbf{w}^\ast, b^\ast)$, and
       $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Show from the
       normal equations that
       $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^\ast = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$,
       and derive $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$
       from it. Then generate correlated features
       $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\\, z$, with $x_1$ and $z$
       independent and standard normal, for $\rho \in \\{0, 0.9, 0.99\\}$.
       Predict the standard error of $\hat{w}_1$ from this formula, check
       it numerically, and explain why the predictions
       $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$, with $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, on new examples drawn from the same
       distribution remain accurate when the weights do not.

1. <a id="ex_synthetic-regression-data-misspecified" name="ex_synthetic-regression-data-misspecified"></a>[code] **A model that does not fit.** ● Add the term $c\\,x_1^2$ with
   $c = 0.5$ to every label, so that the labels no longer follow a linear
   function of the features, and fit the linear model by least squares as
   in this section.
    1. Using $\mathbb{E}[x_1^2] = 1$ and $\mathbb{E}[x_1^3] = 0$, predict
       which of $\hat{w}_1$, $\hat{w}_2$, and $\hat{b}$ end up away from
       the true values, and by about how much.
    1. Check the prediction for $n \in \\{100, 1{,}000, 10{,}000\\}$
       training examples. Which estimation errors shrink as $n$ grows, which
       do not, and how do the shrinking ones compare with $\sigma/\sqrt{n}$?
    1. A test that flags any parameter error above $10^{-3}$, about three
       standard errors, would pass a correct implementation on the data of
       this section. Would it declare a correct implementation faulty on
       these data? Explain what passing or failing such a test can tell you
       when the model does not fit the data.

1. <a id="ex_synthetic-regression-data-loss-floor" name="ex_synthetic-regression-data-loss-floor"></a>**The loss floor and its fluctuation.** The next section judges a
   training run by its validation loss, the average of
   $\frac{1}{2}(\hat{y} - y)^2$ over the 1,000 validation examples.
    1. Show that a model with the true parameters has expected loss
       $\sigma^2/2$ on a new example, and that no other parameters have a
       smaller one. This is the floor that a correct training run levels
       off at.
    1. For $\epsilon \sim \mathcal{N}(0, \sigma^2)$ one has
       $\mathbb{E}[\epsilon^4] = 3\sigma^4$. Compute the standard deviation
       of the loss $\frac{1}{2}\epsilon^2$ of one example, and from it the
       standard error of the validation loss of the true parameters over
       $n' = 1{,}000$ examples, as a fraction of the floor.
    1. [code] Check both numbers by evaluating the true parameters on many
       independent validation sets. Then use the result of part (a) to find
       the smallest parameter error that raises the expected loss by one
       standard error of the validation loss, and compare it with the
       parameter-error threshold of $10^{-3}$ from the previous exercise.

[Discussions](https://d2l.discourse.group/t/6663)

## Linear Regression Implementation from Scratch <a id="sec_linear_scratch" name="sec_linear_scratch"></a>

Now that we have the theory of linear regression ([Section 2.1](#sec_linear_regression)) and a synthetic dataset with known ground-truth parameters ([Section 2.2](#sec_synthetic-regression-data)), we are ready to put both into code. In this section, we build every component of the training pipeline from scratch—parameter initialization, the linear forward pass, the squared loss, automatic differentiation, the minibatch iterator, and the SGD update loop—relying only on basic tensor arithmetic and automatic differentiation. Writing each step by hand strips away hidden machinery so we can see how gradients flow and how hyperparameters such as the learning rate shape convergence. Once every moving part is clear, [Section 2.4](#sec_oo-design) organizes these components into reusable classes (`Module`, `DataModule`, and `Trainer`), and [Section 2.5](#sec_linear_concise) re-expresses the same model in a handful of lines using framework layers, built-in loss functions, and optimizers.

<a id="linear-regression-scratch-linear-regression-implementation-from-scratch" name="linear-regression-scratch-linear-regression-implementation-from-scratch"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Model, Loss, and Gradient <a id="model-loss-and-gradient" name="model-loss-and-gradient"></a>

Let us start by generating $2{,}000$ synthetic examples ($1{,}000$ for training and $1{,}000$ for validation) with true parameters $\mathbf{w}^\ast = (2, -3.4)^\top$, $b^\ast = 4.2$, and noise $\sigma = 0.01$:

<a id="linear-regression-scratch-model-loss-and-gradient" name="linear-regression-scratch-model-loss-and-gradient"></a>

```python
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = d2l.synthetic_data(w_star, b_star, noise, 2000)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

#### The Parameters <a id="the-parameters" name="the-parameters"></a>

Our model has a weight vector $\mathbf{w} \in \mathbb{R}^2$ and a scalar bias $b \in \mathbb{R}$. We initialize the weights with small random draws from $\mathcal{N}(0, 0.01^2)$ and set the bias to $0$ (for linear regression, starting from all zeros works just as well—see Exercise [Initialization at the extremes](#ex_linear-regression-scratch-initialization)—though breaking symmetries with random weights becomes essential once we stack hidden layers in [Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons)).

We set `requires_grad=True` on both tensors so PyTorch's autograd engine records every operation involving them.

<a id="linear-regression-scratch-the-parameters" name="linear-regression-scratch-the-parameters"></a>

```python
def init_params(sigma=0.01):
    w = torch.normal(0, sigma, (2, 1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    return w, b
```

#### The Forward Pass <a id="the-forward-pass" name="the-forward-pass"></a>

Given a minibatch design matrix $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$, parameters $\mathbf{w} \in \mathbb{R}^{d \times 1}$, and scalar bias $b$, the linear prediction $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ is a single matrix-vector product plus a broadcasted addition:

<a id="linear-regression-scratch-the-forward-pass" name="linear-regression-scratch-the-forward-pass"></a>

```python
def linreg(X, w, b):
    """The linear regression model."""
    return d2l.matmul(X, w) + b
```

#### The Loss <a id="the-loss" name="the-loss"></a>

Next we implement the mean squared error $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. We reshape `y` into a column vector `(-1, 1)` to match `y_hat`: if one tensor had shape `(n, 1)` and the other `(n,)`, subtracting them would silently broadcast into an `(n, n)` matrix of all pairwise differences. What makes this bug treacherous is that training does not fail. The mean over all $n^2$ squared differences is smallest when every prediction equals the average label, so SGD drives $\mathbf{w}$ to $\mathbf{0}$ and $b$ to $\bar{y}$, and the loss falls smoothly to half the variance of the labels, $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$ for our data. A falling loss curve is therefore weak evidence that the code is right. Later in this section we check the loss against the value it should reach, and the parameters against the truth.

<a id="linear-regression-scratch-the-loss" name="linear-regression-scratch-the-loss"></a>

```python
def squared_loss(y_hat, y):
    """Half the squared error, averaged over the minibatch."""
    return d2l.reduce_mean((y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2)
```

#### The Gradient <a id="the-gradient" name="the-gradient"></a>

Before letting automatic differentiation take over, let us check on a single minibatch of 32 examples that automatic differentiation produces the same gradients as our hand-derived formulas from [Minibatch Stochastic Gradient Descent](#subsec_linear-regression-minibatch-sgd):

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{|\mathcal{B}|} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial L}{\partial b} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)}).$$

<p align="right">(2.3.1)</p>

<a id="eq_linreg_grad_by_hand" name="eq_linreg_grad_by_hand"></a>

Let us slice out the first 32 training examples `(Xb, yb)` and compare the analytical gradients with automatic differentiation:

<a id="linear-regression-scratch-the-gradient-1" name="linear-regression-scratch-the-gradient-1"></a>

```python
Xb, yb = X_train[:32], y_train[:32]
w, b = init_params()
```

<a id="linear-regression-scratch-the-gradient-2" name="linear-regression-scratch-the-gradient-2"></a>

```python
squared_loss(linreg(Xb, w, b), yb).backward()
with torch.no_grad():
    r = linreg(Xb, w, b) - yb                # One error per example
    by_hand = torch.cat([Xb.T @ r, r.sum(0, keepdim=True)]) / len(yb)
    by_autograd = torch.cat([w.grad, b.grad[None]])
print('gradient:', d2l.numpy(by_autograd).reshape(-1).round(4))
print(f'largest difference: {float(abs(by_hand - by_autograd).max()):.1g}')
```

The largest entrywise discrepancy is zero (or at most $\sim 10^{-7}$, `float32`
rounding precision), confirming that autograd computes the minibatch
gradient we expect. From here on, we let the framework differentiate our forward pass and loss automatically.

### Training from Scratch <a id="training-from-scratch" name="training-from-scratch"></a>

#### The Update <a id="the-update" name="the-update"></a>

At each step, we update the parameters in the direction opposite their gradients, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, taking care not to record the parameter update itself inside the computational graph.

#### Minibatches <a id="minibatches" name="minibatches"></a>

To sweep through the dataset in random minibatches of size $|\mathcal{B}|$, our generator `minibatches` draws a fresh random permutation of the indices $0, \ldots, n - 1$ at the start of each epoch and yields successive slices of size `batch_size` (Exercise [Why reshuffle](#ex_linear-regression-scratch-why-reshuffle)):

<a id="linear-regression-scratch-minibatches-1" name="linear-regression-scratch-minibatches-1"></a>

```python
def minibatches(X, y, batch_size):
    """Minibatches of (X, y), in a new random order on every call."""
    indices = np.random.permutation(len(X))
    for i in range(0, len(indices), batch_size):
        batch = indices[i : i + batch_size]
        yield X[batch], y[batch]
```

With $1{,}000$ training examples and `batch_size=32`, one epoch yields
$\lceil 1000 / 32 \rceil = 32$ minibatches: $31$ full batches of $32$ examples
plus one remainder batch of $8$. Let us inspect one pass over the generator and
see what happens if we accidentally iterate over the *same* generator a second
time.

<a id="synthetic-regression-data-reading-the-data-in-minibatches-1" name="synthetic-regression-data-reading-the-data-in-minibatches-1"></a>

```python
loader = minibatches(X_train, y_train, 32)
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
```

Each yielded pair `(Xb, yb)` has shapes `(32, 2)` and `(32, 1)`. The first pass (one *epoch*) yields all $32$ minibatches as expected, while the second pass
yields zero. A Python generator is single-use and exhausts silently once
consumed, which is why our training loop calls `minibatches(...)` fresh at the
start of every epoch.

#### The Training Loop <a id="the-training-loop" name="the-training-loop"></a>

We now assemble the complete training loop in `train(lr, num_epochs, batch_size)`. In each epoch, we iterate over `minibatches(X, y, batch_size)`, compute the minibatch loss, differentiate it with respect to `w` and `b`, and apply the SGD step:

<a id="linear-regression-scratch-the-training-loop" name="linear-regression-scratch-the-training-loop"></a>

```python
def train(lr, num_epochs=10, batch_size=32):
    w, b = init_params()
    val_losses = []
    for epoch in range(num_epochs):
        for Xb, yb in minibatches(X_train, y_train, batch_size):
            loss = squared_loss(linreg(Xb, w, b), yb)  # forward pass, loss
            loss.backward()                            # backward pass
            with torch.no_grad():                      # not recorded:
                for param in (w, b):
                    param -= lr * param.grad           # update
                    param.grad.zero_()                 # clear
        with torch.no_grad():
            val_losses.append(squared_loss(linreg(X_val, w, b), y_val).item())
    return w, b, val_losses
```

The loop ends by clearing each gradient, because PyTorch adds a new gradient to the stored one instead of replacing it ([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)).

Notice that the core training loop is only a dozen lines of code, and those same four steps (forward pass $\rightarrow$ loss $\rightarrow$ backward pass $\rightarrow$ parameter update, drawn in [Figure: One step of minibatch SGD](#fig_linreg_sgd_cycle)) train every deep network in the rest of this book.

![One step of minibatch SGD. The forward pass computes the predictions for a minibatch, the loss reduces them to a single number, the backward pass differentiates that number with respect to the parameters, and the update moves the parameters against the gradient. The cycle then repeats with the next minibatch.](img/mdl-linreg-sgd-cycle.svg)

<a id="fig_linreg_sgd_cycle" name="fig_linreg_sgd_cycle"></a>

### Checking the Implementation <a id="checking-the-implementation" name="checking-the-implementation"></a>

#### The Expected Loss <a id="the-expected-loss" name="the-expected-loss"></a>

How small should the loss become when training succeeds? Even at the true parameters $(\mathbf{w}^\ast, b^\ast)$, the residuals equal the Gaussian noise $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, so the expected loss is the *irreducible noise floor*:

$$\mathbb{E}\left[L(\mathbf{w}^\ast, b^\ast)\right] = \frac{1}{2}\\,\mathbb{E}\left[\epsilon^2\right] = \frac{1}{2}\sigma^2 = \frac{1}{2}(0.01)^2 = 0.00005.$$

At initialization ($\mathbf{w} \approx \mathbf{0}, b = 0$), by contrast, the residual is $-y = -(\mathbf{x}^\top\mathbf{w}^\ast + b^\ast + \epsilon)$, which has mean $-b^\ast = -4.2$ and variance $\\|\mathbf{w}^\ast\\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Thus the expected initial loss is

$$\mathbb{E}\left[L(\mathbf{0}, 0)\right] = \frac{1}{2}\left((b^\ast)^2 + \\|\mathbf{w}^\ast\\|_2^2 + \sigma^2\right) = \frac{1}{2}(17.64 + 15.5601) \approx 16.6.$$

Over the course of training, we therefore expect the loss to plunge by five orders of magnitude, from roughly $16.6$ down to the noise floor $0.00005$.

The same computation also predicts how *fast* the loss should fall. At arbitrary
parameters, the residual is
$r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^\ast) + (b - b^\ast) - \epsilon$. Because
the two features are independent standard normal variables and the noise is
independent of both, every cross term has expectation zero, and

$$\mathbb{E}\left[L(\mathbf{w}, b)\right] = \tfrac{1}{2}\\|\mathbf{w} - \mathbf{w}^\ast\\|_2^2 + \tfrac{1}{2}(b - b^\ast)^2 + \tfrac{1}{2}\sigma^2.$$

<p align="right">(2.3.2)</p>

<a id="eq_linreg-scratch-expected-loss" name="eq_linreg-scratch-expected-loss"></a>

The gradient of this expected loss with respect to $(\mathbf{w}, b)$ is simply
the *parameter error* $(\mathbf{w} - \mathbf{w}^\ast, b - b^\ast)$, so a gradient step
of size $\eta$ shrinks the parameter error by the factor $1 - \eta$ and the
*excess loss* above the floor by $(1 - \eta)^2$. Minibatch gradients match the
expected gradient only on average, so this gives an approximate trajectory rather
than an exact identity. At $\eta = 0.03$, one epoch of $32$ minibatch updates
should reduce the excess loss by a factor of roughly
$1 / (1 - 0.03)^{64} \approx 7$.

#### The Training Run <a id="the-training-run" name="the-training-run"></a>

Let us run `train` for 10 epochs with learning rate $\eta = 0.03$ and minibatch size $|\mathcal{B}| = 32$, plotting the validation loss after each epoch on a logarithmic scale:

<a id="linear-regression-scratch-training-3" name="linear-regression-scratch-training-3"></a>

```python
w, b, val_losses = train(lr=0.03)
d2l.plot(list(range(1, 11)), val_losses, xlabel='epoch',
         ylabel='validation loss', yscale='log')
```

Sure enough, the validation loss plunges along a straight line, dropping roughly
$7\times$ per epoch before flattening out near the predicted floor of
$5 \times 10^{-5}$ around epoch 7 or 8. Let us compare the measured excess loss
against our closed-form prediction epoch by epoch over the first seven epochs.

<a id="linear-regression-scratch-the-training-run-1" name="linear-regression-scratch-the-training-run-1"></a>

```python
floor = noise ** 2 / 2                              # sigma^2 / 2
excess = (float(d2l.reduce_sum(w_star ** 2)) + b_star ** 2) / 2  # 16.6
for epoch, loss in enumerate(val_losses[:7], start=1):
    excess *= (1 - 0.03) ** (2 * 32)                # 32 steps per epoch
    print(f'epoch {epoch}: measured {loss - floor:.1e}, '
          f'predicted {excess:.1e}')
```

Measured and predicted excess losses track each other tightly over the early
epochs and gradually drift apart, by at most a modest factor of 3 or 4 by
epoch 7. Why the slight drift? Our idealized prediction assumed the sample
covariance matrix
$\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$
(see exercise [Stability and minibatch size](#ex_linear-regression-scratch-stability)) equals the exact
identity matrix. On a finite sample of $1{,}000$ examples, its eigenvalues sit
within roughly $10\\%$ of $1$, and over several epochs these small deviations
compound, so the empirical run drifts slightly ahead of or behind the idealized
prediction. Both the decay rate and the noise floor match theory.

#### Recovered Parameters <a id="recovered-parameters" name="recovered-parameters"></a>

Because our dataset is synthetic, we can also compare the learned $(\mathbf{w}, b)$ directly against the true $\mathbf{w}^\ast = (2, -3.4)^\top$ and $b^\ast = 4.2$:

<a id="linear-regression-scratch-training-4" name="linear-regression-scratch-training-4"></a>

```python
w_error = d2l.numpy(d2l.reshape(w, w_star.shape) - w_star)
b_error = d2l.numpy(b - b_star)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

Both the weights and the bias are recovered to within a thousandth, matching the statistical estimation floor $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ we found with the least-squares solver in [Section 2.2](#sec_synthetic-regression-data).

#### The Learning Rate <a id="the-learning-rate" name="the-learning-rate"></a>

What happens if we choose the learning rate poorly? Let us run the exact same 10-epoch loop across four learning rates spanning three orders of magnitude, $\eta \in \\{0.003, 0.03, 0.3, 3\\}$, and print the final validation loss of each run (Exercise [Stability and minibatch size](#ex_linear-regression-scratch-stability)):

<a id="linear-regression-scratch-the-learning-rate" name="linear-regression-scratch-the-learning-rate"></a>

```python
for lr in [0.003, 0.03, 0.3, 3]:
    val_loss = train(lr)[2][-1]
    print(f'lr = {lr:<6} validation loss: {val_loss:.1e}')
```

The results match our theory across the board. At $\eta = 0.003$, the error
contracts by only $0.997$ per step, leaving the loss around $2$ to $3$ after ten
epochs (right near $16.6 \times 0.997^{640} \approx 2.4$). At $\eta = 0.3$, the
model rockets down to the noise floor within the very first epoch. And at
$\eta = 3$, every update roughly doubles the error with alternating sign, quickly
overflowing to `nan`. Keep in mind that the stability ceiling of $2$ is a property
of our *data scaling*, not a universal constant of SGD: it arises because our
features have unit variance. Scaling a feature by $s \gt  1$ increases the loss
curvature along that weight by $s^2$ and shrinks the maximum stable learning rate
to roughly $2 / s^2$—a major practical reason why we standardize input features
before training ([Section 1.2](06_chapter_preliminaries-01-data-manipulation.md#sec_pandas)).

Next, [Section 2.4](#sec_oo-design) packages the training
machinery we just built into reusable object-oriented classes (`Module`,
`DataModule`, and `Trainer`), and [Section 2.5](#sec_linear_concise) shows how to swap
our hand-written tensors, loss, and updater for ready-made framework components.

### Summary <a id="summary-3" name="summary-3"></a>

A complete training loop requires only four primitives: a parameterized forward pass $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, a scalar loss $\frac{1}{2|\mathcal{B}|}\\|\hat{\mathbf{y}} - \mathbf{y}\\|_2^2$, reverse-mode automatic differentiation, and a minibatch SGD update run outside gradient recording. Because a falling loss curve alone does not prove that code is bug-free (a silent shape mismatch can still lower loss toward half the label variance), we verify our implementation quantitatively on synthetic data: the validation loss decays exponentially at the predicted rate $(1 - \eta)^{64}$ per epoch to the noise floor $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, and the learned parameters match $(\mathbf{w}^\ast, b^\ast)$ within $O(\sigma/\sqrt{n})$. Across learning rates, small step sizes crawl slowly, moderate step sizes reach the noise floor quickly, and step sizes exceeding $2/\mu_{\max}$ overshoot the quadratic bowl and diverge.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_linear-regression-scratch-initialization" name="ex_linear-regression-scratch-initialization"></a>[code] **Initialization at the extremes.** `init_params`
   draws the weights with standard deviation `sigma=0.01`. Predict whether
   training reaches the noise floor when the weights are initialized to
   exactly zero, and when `sigma=1000`. Use
   [Eq. 2.3.2](#eq_linreg-scratch-expected-loss) to estimate how many more epochs
   the second case needs at learning rate 0.03, then check your estimate.

2. [code] **Second derivatives.** Compute by hand the $3 \times 3$ Hessian of the
   minibatch loss with respect to $\boldsymbol{\theta} = (\mathbf{w}, b)$, and state which
   quantities it depends on. Then compute it with automatic differentiation via
   `torch.func.hessian` ([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)) for one fixed minibatch of the
   synthetic data, once at initialization and once after training. Compare both
   results with your formula and with the curvature of [Eq. 2.3.2](#eq_linreg-scratch-expected-loss).

1. <a id="ex_linear-regression-scratch-stability" name="ex_linear-regression-scratch-stability"></a>[code] **Stability and minibatch size.** ● The expected loss predicts
   that steps along its gradient diverge for $\eta \gt  2$. Let
   $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ be an input with a $1$ appended
   for the bias.
    1. For full-batch gradient descent, show that each step multiplies the
       difference between the parameters and the least-squares solution by
       the matrix $\mathbf{I} - \eta \mathbf{H}$, where $\mathbf{H}$ is the
       average of $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ over the
       training set. Compute the eigenvalues of $\mathbf{H}$ and predict the
       largest stable learning rate.
    1. Train with minibatches of 1,000, 32, and 1 example, giving each run the
       same number of updates, say 320. For each minibatch size, find the
       largest learning rate in a grid of your choice at which the final
       training loss is below $10^{-3}$.
    1. Show that a step on a single example multiplies the component of the
       parameter error along $\tilde{\mathbf{x}}$ by
       $1 - \eta \\|\tilde{\mathbf{x}}\\|^2$, and use
       $\mathbb{E}\\|\tilde{\mathbf{x}}\\|^2 = 3$ to explain the limit you found for
       minibatches of one example.

1. <a id="ex_linear-regression-scratch-why-reshuffle" name="ex_linear-regression-scratch-why-reshuffle"></a>**Why reshuffle.** `minibatches` draws a fresh random order in every
   epoch. Explain which property of the minibatch gradient this
   preserves. Then construct a fixed ordering of the training set, such as
   sorting by label, under which minibatch SGD without reshuffling behaves
   differently, and describe the trajectory of $(\mathbf{w}, b)$ within an
   epoch and across epochs.

1. <a id="ex_linear-regression-scratch-robust-losses" name="ex_linear-regression-scratch-robust-losses"></a>[code] **Robust losses.** ● Replace `squared_loss` with the mean
   absolute error
   `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Train on the synthetic data and compare the recovered
       parameters and the loss curve with those of the squared loss.
    1. Set one training label to $y^{(5)} = 10{,}000$, the corruption used in
       [The Squared Loss](#subsec_linear-regression-loss-function), and train with
       both losses. Record $b$ after every minibatch update, plot it
       against the iteration for both runs, and explain the pattern of the
       squared-loss curve, including what determines its final value.
    1. On the corrupted data, replace the loss with the minibatch average of
       the Huber loss

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\\\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        whose quadratic part matches the squared loss of this section.
        Train for $\delta \in \\{1, 10, 10^2, 10^3, 10^4\\}$, and plot the
        distance $|\hat{b} - b^\ast|$ of the learned bias from the generating
        bias $b^\ast = 4.2$ against $\delta$ on logarithmic axes. Explain the
        shape of the curve from the derivative of $l_\delta$ with respect
        to $y'$, and relate the result to the penalty curves
        of [Figure: Three regression loss functions (right) and the noise densities…](#fig_linreg-loss-menu).

[Discussions](https://d2l.discourse.group/t/43)

## Object-Oriented Design for Implementation <a id="sec_oo-design" name="sec_oo-design"></a>

In [Section 2.3](#sec_linear_scratch), we implemented linear regression from raw tensors and trained it with a standalone twelve-line `train` function wired directly to one model and one dataset. As we move on to multilayer perceptrons, convolutional networks, recurrent networks, and Transformers, rewriting data loaders, epoch loops, metric averagers, and live plots in every section would bury the new ideas under repetitive plumbing.

To keep our focus on modeling while keeping every line of the training harness transparent and modifiable, we organize the `d2l` library around three clean object-oriented abstractions ([Figure: The three core classes of the `d2l` training harness: `DataModule`…](#fig_oo_design)), inspired by frameworks like PyTorch Lightning (Falcon, 2019):

1. **`Module` (models):** Holds trainable parameters, defines the `forward` pass, computes the `loss`, specifies `training_step` and `validation_step`, and returns its optimizer via `configure_optimizers`.
2. **`DataModule` (data):** Encapsulates dataset downloading, preprocessing, and splitting, exposing `train_dataloader()` and `val_dataloader()` iterables.
3. **`Trainer` (training loop):** Connects any `Module` to any `DataModule`, running the epoch-by-epoch minibatch training and validation passes, averaging metrics across batches, and plotting live learning curves on a `ProgressBoard`.

![The three core classes of the `d2l` training harness: `DataModule` supplies training and validation minibatches, `Module` defines the model, loss, and optimizer, and `Trainer` drives the training and validation loops.](img/mdl-linreg-oo-classes.svg)

<a id="fig_oo_design" name="fig_oo_design"></a>

<a id="oo-design-object-oriented-design-for-implementation" name="oo-design-object-oriented-design-for-implementation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="oo-design-object-oriented-design-for-implementation-1" name="oo-design-object-oriented-design-for-implementation-1"></a>

```python
import collections
```

### Utilities <a id="oo-design-utilities" name="oo-design-utilities"></a>

Before building the three core classes, we introduce two small Python utilities that keep notebook definitions readable and self-contained:

1. **`@add_to_class(Class)`:** In a textbook or notebook, presenting a 60-line class in one giant code block makes it hard to explain each method as it appears. The decorator `@add_to_class(Class)` lets us define a class's skeleton first and attach new methods to it incrementally in later code cells.
2. **`HyperParameters` (`save_hyperparameters()`):** Writing `self.a = a; self.b = b; ...` at the top of every `__init__` method is pure boilerplate. Inheriting from `HyperParameters` and calling `self.save_hyperparameters()` inspects the caller's frame and automatically binds every `__init__` argument (except any listed in `ignore`) as an attribute on `self`.

<a id="oo-design-utilities-1" name="oo-design-utilities-1"></a>

```python
def add_to_class(Class):  #@save
    """Register functions as methods in created class."""
    def wrapper(obj):
        setattr(Class, obj.__name__, obj)
        return obj
    return wrapper
```

Let us try it out on a toy class `A` and an already-instantiated object `a`:

<a id="oo-design-utilities-2" name="oo-design-utilities-2"></a>

```python
class A:
    def __init__(self):
        self.b = 1

a = A()
```

Now we attach a new method `do` in a separate cell. Because Python resolves
methods on the class at call time, our existing instance `a` immediately gains
access to `do`:

<a id="oo-design-utilities-3" name="oo-design-utilities-3"></a>

```python
@add_to_class(A)
def do(self):
    print('Instance attribute "b" is', self.b)

a.do()
```

Our second helper eliminates boilerplate in constructors, which otherwise fill up
with repetitive assignments like `self.lr = lr` and `self.batch_size = batch_size`.
Because most constructor arguments in deep learning are hyperparameters, we
inherit from `d2l.HyperParameters` and call `self.save_hyperparameters()`, which
automatically binds every constructor argument (except any listed in `ignore`) as
an attribute on `self`. Under the hood it inspects the calling stack frame using
Python's `inspect` module; its implementation lives in [Section 39.9](37_chapter_appendix-tools-for-deep-learning.md#sec_utils).

<a id="oo-design-utilities-5" name="oo-design-utilities-5"></a>

```python
class B(d2l.HyperParameters):
    def __init__(self, a, b, c):
        self.save_hyperparameters(ignore=['c'])
        print('self.a =', self.a, 'self.b =', self.b)
        print('self.c exists:', hasattr(self, 'c'))

b = B(a=1, b=2, c=3)
```

Every class we build in the remainder of this section inherits from
`HyperParameters`.

### Models <a id="subsec_oo-design-models" name="subsec_oo-design-models"></a>

The `Module` class is the base class of every model we implement. It inherits from the framework's native neural network container as well as `d2l.HyperParameters`. By default:

- Calling `model(X)` invokes `model.forward(X)`.
- `training_step(batch)` passes the features `batch[:-1]` through the model, compares the predictions against the labels `batch[-1]`, and returns the mean loss of the minibatch (later models may return a dictionary of metrics that includes `'loss'`).
- `validation_step(batch)` computes the same loss on a minibatch of validation data (and in [Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch), `Classifier` will override `validation_step` to report both `'loss'` and `'acc'`).
- The helper `as_metrics` normalizes any single scalar or dictionary return value into a metric dictionary so `Trainer` can log arbitrary named quantities uniformly.

In PyTorch the container is `nn.Module`.

<a id="oo-design-models" name="oo-design-models"></a>

```python
class Module(nn.Module, d2l.HyperParameters):  #@save
    """The base class of models."""
    def loss(self, y_hat, y):
        raise NotImplementedError

    def forward(self, X):
        assert hasattr(self, 'net'), 'Neural network is not defined'
        return self.net(X)

    def training_step(self, batch):
        """The mean loss on one minibatch, or a dict of batch-mean metrics
        with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def validation_step(self, batch):
        """The mean loss on one minibatch of validation data, or a dict of
        batch-mean metrics with key 'loss'."""
        return self.loss(self(*batch[:-1]), batch[-1])

    def configure_optimizers(self):
        raise NotImplementedError
```

By convention, every minibatch is a tuple whose final element is the label tensor
and whose preceding elements are the model inputs. Both `training_step` and
`validation_step` unpack `*batch[:-1]` into `self(...)`, compute the loss against
`batch[-1]`, and simply *return* the result—performing no printing, plotting, or
logging of their own. Keeping models completely unaware of the trainer is a
deliberate design choice: it means any custom loop can train or evaluate a
`Module` without hidden side effects.

In this chapter, each step returns a single scalar—the mean minibatch loss.
Starting in [Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch), steps may instead return a dictionary
mapping metric names to minibatch means (always including `'loss'`, alongside
quantities like `'acc'`). Our tiny helper `as_metrics` normalizes a bare scalar
loss into `{'loss': out}` so the trainer handles both uniformly.

<a id="oo-design-models-1" name="oo-design-models-1"></a>

```python
def as_metrics(out):  #@save
    """A step returns a loss or a dict of metrics; return a dict."""
    return out if isinstance(out, dict) else {'loss': out}
```

#### Linear Regression as a Module <a id="linear-regression-as-a-module" name="linear-regression-as-a-module"></a>

To see how `Module` works in practice before using built-in framework layers, let us wrap our from-scratch linear regression parameters $(\mathbf{w}, b)$, forward pass, squared loss, and from-scratch `SGD` updater into `LinearRegressionScratch(d2l.Module)`:

<a id="linear-regression-scratch-defining-the-model-1" name="linear-regression-scratch-defining-the-model-1"></a>

```python
class LinearRegressionScratch(d2l.Module):  #@save
    """The linear regression model implemented from scratch."""
    def __init__(self, num_inputs, lr, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.w = nn.Parameter(d2l.normal(0, sigma, (num_inputs, 1)))
        self.b = nn.Parameter(d2l.zeros(1))
```

Next, we attach `forward` and `loss`—identical to `linreg` and `squared_loss`
from [Section 2.3](#sec_linear_scratch), simply reading `self.w` and `self.b` off the
model instance.

<a id="linear-regression-scratch-defining-the-model-2" name="linear-regression-scratch-defining-the-model-2"></a>

```python
@d2l.add_to_class(LinearRegressionScratch)  #@save
def forward(self, X):
    return d2l.matmul(X, self.w) + self.b
```

<a id="linear-regression-scratch-defining-the-loss-function" name="linear-regression-scratch-defining-the-loss-function"></a>

```python
@d2l.add_to_class(LinearRegressionScratch)  #@save
def loss(self, y_hat, y):
    l = (y_hat - d2l.reshape(y, (-1, 1))) ** 2 / 2
    return d2l.reduce_mean(l)
```

Next, we wrap our from-scratch minibatch SGD update rule into a reusable `SGD(d2l.HyperParameters)` class and return it from `LinearRegressionScratch.configure_optimizers`:

<a id="linear-regression-scratch-defining-the-optimization-algorithm-1" name="linear-regression-scratch-defining-the-optimization-algorithm-1"></a>

```python
class SGD(d2l.HyperParameters):  #@save
    """Minibatch stochastic gradient descent."""
    def __init__(self, params, lr):
        self.save_hyperparameters()

    def step(self):
        for param in self.params:
            param -= self.lr * param.grad

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()
```

Finally, `configure_optimizers` wires the model to our `SGD` optimizer:

<a id="linear-regression-scratch-defining-the-optimization-algorithm-2" name="linear-regression-scratch-defining-the-optimization-algorithm-2"></a>

```python
@d2l.add_to_class(LinearRegressionScratch)  #@save
def configure_optimizers(self):
    return SGD([self.w, self.b], self.lr)
```

### Data <a id="oo-design-data" name="oo-design-data"></a>

The `DataModule` base class is the counterpart to `Module` for datasets. Each concrete dataset subclass implements `train_dataloader()` and `val_dataloader()` (typically delegating both to `get_dataloader(train=True/False)`):

<a id="oo-design-data-2" name="oo-design-data-2"></a>

```python
class DataModule(d2l.HyperParameters):  #@save
    """The base class of data."""
    def __init__(self, root='../data', num_workers=4):
        self.save_hyperparameters()

    def get_dataloader(self, train):
        raise NotImplementedError

    def train_dataloader(self):
        return self.get_dataloader(train=True)

    def val_dataloader(self):
        return self.get_dataloader(train=False)
```

Let us package our synthetic regression generator from [Section 2.2](#sec_synthetic-regression-data) into `SyntheticRegressionData(d2l.DataModule)`. It generates `num_train + num_val` examples up front (1,000 training and 1,000 validation examples by default) so that `Trainer` can track both training loss and held-out validation loss after every epoch:

<a id="synthetic-regression-data-generating-the-dataset-1" name="synthetic-regression-data-generating-the-dataset-1"></a>

```python
class SyntheticRegressionData(d2l.DataModule):  #@save
    """Synthetic data for linear regression."""
    def __init__(self, w, b, noise=0.01, num_train=1000, num_val=1000,
                 batch_size=32):
        super().__init__()
        self.save_hyperparameters()
        self.X, self.y = d2l.synthetic_data(w, b, noise, num_train + num_val)
```

#### A Loader for Every Epoch <a id="a-loader-for-every-epoch" name="a-loader-for-every-epoch"></a>

Inside `get_dataloader`, we want an object that can be iterated over once per epoch—reshuffling the training split at the start of every epoch while reading the validation split in deterministic order. A `get_tensorloader` method builds it from the split's tensors.

`TensorDataset` aligns tensors along their leading example axis, and `DataLoader`
slices them into minibatches, reshuffling automatically on every pass whenever
`shuffle=True`.

<a id="synthetic-regression-data-concise-implementation-of-the-data-loader-1" name="synthetic-regression-data-concise-implementation-of-the-data-loader-1"></a>

```python
@d2l.add_to_class(d2l.DataModule)  #@save
def get_tensorloader(self, tensors, train, indices=slice(0, None)):
    tensors = tuple(a[indices] for a in tensors)
    dataset = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(dataset, self.batch_size,
                                       shuffle=train)
```

Now `SyntheticRegressionData.get_dataloader` is just two lines—slicing either the
training split or the validation split and delegating to `get_tensorloader`:

<a id="synthetic-regression-data-concise-implementation-of-the-data-loader-2" name="synthetic-regression-data-concise-implementation-of-the-data-loader-2"></a>

```python
@d2l.add_to_class(SyntheticRegressionData)  #@save
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader((self.X, self.y), train, i)
```

Let us instantiate our synthetic dataset and repeat the two-pass test that
tripped up our plain generator earlier:

<a id="oo-design-a-loader-for-every-epoch-1" name="oo-design-a-loader-for-every-epoch-1"></a>

```python
data = SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
```

<a id="synthetic-regression-data-concise-implementation-of-the-data-loader-3" name="synthetic-regression-data-concise-implementation-of-the-data-loader-3"></a>

```python
loader = data.train_dataloader()
sizes = [len(y) for X, y in loader]
print(f'{len(sizes)} minibatches, the last of size {sizes[-1]}')
print(f'second pass: {len([y for X, y in loader])} minibatches')
for _ in range(2):  # Each new pass starts in a new random order
    X, y = next(iter(loader))
    print('a new pass starts with labels', d2l.numpy(y[:3, 0]).round(2))
```

This time, both passes yield all $32$ minibatches (ending with the $8$-example
remainder), and every pass begins in a fresh random order. Better yet, we can
query `len(loader)` directly without iterating through the dataset:

<a id="synthetic-regression-data-concise-implementation-of-the-data-loader-4" name="synthetic-regression-data-concise-implementation-of-the-data-loader-4"></a>

```python
len(loader)
```

### Training <a id="oo-design-training" name="oo-design-training"></a>

#### The Training Loop and the History <a id="the-training-loop-and-the-history" name="the-training-loop-and-the-history"></a>

Now we build `Trainer`, the engine that wires a `Module` and a `DataModule` together. Calling `trainer.fit(model, data)` prepares the data loaders, attaches the model and its optimizer, and runs `max_epochs` passes. In every epoch, `fit_epoch` sweeps through the training minibatches (updating parameters and averaging training metrics) and then calls `validate` over the validation minibatches, recording the epoch averages in `self.history` and updating a live `ProgressBoard` plot:

<a id="oo-design-training-2" name="oo-design-training-2"></a>

```python
class Trainer(d2l.HyperParameters):  #@save
    """Fit a Module to a DataModule, keeping a per-epoch history."""
    def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
        self.save_hyperparameters()
        self.board = ProgressBoard(xlabel='epoch', ylabel='loss')

    def prepare_data(self, data):
        self.train_dataloader = data.train_dataloader()
        self.val_dataloader = data.val_dataloader()

    def prepare_model(self, model):
        self.model = model

    def prepare_optimizer(self, model):
        self.optim = model.configure_optimizers()
```

To support learning-rate schedules in [Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler), `prepare_optimizer`
also unpacks an optional `(optimizer, scheduler)` tuple when returned by
`configure_optimizers`.

<a id="oo-design-training-3" name="oo-design-training-3"></a>

```python
@d2l.add_to_class(Trainer)  #@save
def prepare_optimizer(self, model):
    """`configure_optimizers` may also return a learning-rate scheduler."""
    # PyTorch steps a schedule with a separate object (sec_scheduler)
    optim = model.configure_optimizers()
    self.optim, self.scheduler = (optim if isinstance(optim, tuple)
                                  else (optim, None))
```

The `fit(model, data)` method implements the same outer loop as the `train`
function of [Section 2.3](#sec_linear_scratch). After running the three setup hooks, it loops over `max_epochs`
epochs: in each epoch, `fit_epoch()` sweeps through the training loader and
returns mean training metrics, `validate()` evaluates the validation loader (when
present), and `record()` logs and plots both.

<a id="oo-design-training-1" name="oo-design-training-1"></a>

```python
@d2l.add_to_class(Trainer)  #@save
def fit(self, model, data):
    self.prepare_data(data)
    self.prepare_model(model)
    self.prepare_optimizer(model)
    self.history = collections.defaultdict(list)
    self.board.clear()
    self.board.xlim = [0, self.max_epochs]
    for self.epoch in range(self.max_epochs):
        # The training mean averages over the epoch, so it sits mid-epoch
        self.record('train', self.fit_epoch(), x=self.epoch + 0.5)
        if self.val_dataloader is not None:
            self.record('val', self.validate(), x=self.epoch + 1)
        self.board.show(final=False)
    self.board.show()

@d2l.add_to_class(Trainer)  #@save
def record(self, split, metrics, x):
    for name in sorted(metrics, key=lambda name: (name != 'loss', name)):
        self.history[f'{split}_{name}'].append(metrics[name])
        self.board.draw(x, metrics[name], f'{split}_{name}')
```

Notice that `fit` exposes the current epoch number on `self.epoch` and returns
nothing directly—every logged curve lives in `trainer.history`, a dictionary of
lists keyed by split and metric name (`'train_loss'`, `'val_loss'`, and later
`'val_acc'`). Thus `trainer.history['val_loss'][-1]` immediately retrieves the
final validation loss. Sorting `'loss'` first ensures consistent curve colors on
the progress board across models.

The two curves are not drawn at the same positions, and
[Figure: One epoch on the progress board](#fig_oo_epoch_timeline) shows why. The training loss of epoch $e$ is a
mean over all minibatch steps of that epoch, each taken with different
parameters, so `fit` draws it in the middle of the epoch, at $e + \frac{1}{2}$.
The validation loss is computed once, with the parameters the epoch ends on, and
is drawn at $e + 1$.

![One epoch on the progress board. The losses of the individual minibatches (gray) fall as the parameters improve; their mean is the training loss, drawn at $e + \frac{1}{2}$. The validation loss is computed with the parameters at the end of the epoch and is drawn at $e + 1$.](img/mdl-linreg-epoch-timeline.svg)

<a id="fig_oo_epoch_timeline" name="fig_oo_epoch_timeline"></a>

#### Epoch Means <a id="epoch-means" name="epoch-means"></a>

Because the last minibatch of an epoch is often smaller than `batch_size` (for instance, $1{,}000 = 31 \times 32 + 8$), an unweighted average of per-batch mean losses would give the 8 examples in the final batch the exact same vote as the 32 examples in every earlier batch. Our `Averager` helper accumulates each batch's metric weighted by its batch size `n`, so `avg.mean()` always returns the exact per-example average across the entire split:

<a id="linear-regression-scratch-training-5" name="linear-regression-scratch-training-5"></a>

```python
class Averager:  #@save
    """Example-weighted means of batch metrics, summed on the device."""
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, metrics, n):
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0) + value * n
        self.n += n

    def mean(self):
        """One host synchronization per metric; the loss comes first."""
        names = sorted(self.sums, key=lambda name: (name != 'loss', name))
        return {name: float(self.sums[name]) / self.n for name in names}
```

#### Training and Validation Passes <a id="training-and-validation-passes" name="training-and-validation-passes"></a>

Next, `validate` and `fit_epoch` execute the per-batch validation and training loops across our four frameworks (with optional gradient clipping `gradient_clip_val` ready for recurrent networks in [Chapter 8](13_chapter_recurrent-neural-networks.md#chap_rnn)):

<a id="linear-regression-scratch-training-1" name="linear-regression-scratch-training-1"></a>

```python
@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    return batch
```

Because this exact trainer will run every model throughout the rest of the book,
it is slightly longer than bare linear regression requires—yet its algorithmic
core is still the exact four-step SGD cycle of [Figure: One step of minibatch SGD](#fig_linreg_sgd_cycle)
(forward pass, loss, backward pass, and parameter update),
with a few forward-looking hooks for later chapters that remain dormant here.

The two `if` blocks are hooks for gradient clipping and learning-rate schedulers.
Calling `.detach()` before passing metrics to `Averager` prevents the running
loss sum from retaining the computational graph of every minibatch in memory, and
`model.train()`/`model.eval()` toggle layers such as dropout and batch
normalization once we introduce them.

<a id="linear-regression-scratch-training-2" name="linear-regression-scratch-training-2"></a>

```python
@d2l.add_to_class(d2l.Trainer)  #@save
def fit_epoch(self):
    self.model.train()
    metrics = d2l.Averager()
    for batch in map(self.prepare_batch, self.train_dataloader):
        out = d2l.as_metrics(self.model.training_step(batch))
        self.optim.zero_grad()
        out['loss'].backward()
        if self.gradient_clip_val > 0:  # To be discussed later
            self.clip_gradients(self.gradient_clip_val, self.model)
        with torch.no_grad():
            self.optim.step()
        if self.scheduler is not None:
            self.scheduler.step()
        metrics.add({k: v.detach() for k, v in out.items()}, len(batch[-1]))
    return metrics.mean()

@d2l.add_to_class(d2l.Trainer)  #@save
def validate(self):
    self.model.eval()
    metrics = d2l.Averager()
    with torch.no_grad():
        for batch in map(self.prepare_batch, self.val_dataloader):
            metrics.add(d2l.as_metrics(self.model.validation_step(batch)),
                        len(batch[-1]))
    return metrics.mean()
```

#### The Progress Board <a id="the-progress-board" name="the-progress-board"></a>

Finally, `ProgressBoard` renders live epoch-by-epoch learning curves during notebook execution (and can be silenced via `trainer.board.display = False` whenever we run silent sweeps):

<a id="oo-design-utilities-6" name="oo-design-utilities-6"></a>

```python
class ProgressBoard(d2l.HyperParameters):  #@save
    """Curves that grow during training; `show` redraws them."""
    def __init__(self, xlabel=None, ylabel=None, xlim=None, ylim=None,
                 xscale='linear', yscale='linear', figsize=(3.5, 2.5),
                 display=True):
        self.save_hyperparameters()
        self.clear()

    def clear(self):
        """Forget all curves; the next `show` starts a new figure."""
        self.data, self.handle = {}, None

    def draw(self, x, y, label):
        """Append the point (x, y) to the curve called `label`."""
        xs, ys = self.data.setdefault(label, ([], []))
        xs.append(x)
        ys.append(y)

    def show(self, final=True):
        raise NotImplementedError
```

### Training Linear Regression Again <a id="training-linear-regression-again" name="training-linear-regression-again"></a>

Let us test our newly assembled `Module`, `DataModule`, and `Trainer` classes end-to-end by training `LinearRegressionScratch` on `SyntheticRegressionData` for 10 epochs and checking the recovered parameters:

<a id="oo-design-training-linear-regression-again-1" name="oo-design-training-linear-regression-again-1"></a>

```python
model = LinearRegressionScratch(2, lr=0.03)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

The validation loss traces the exact same trajectory as in
[Section 2.3](#sec_linear_scratch), plunging roughly $7\times$ per epoch until it hits
the noise floor near $5 \times 10^{-5}$, with the training curve lying right on
top of it (with only $3$ parameters and $1{,}000$ examples, the model barely
memorizes any label noise). Let us verify the final validation loss and parameter
recovery errors numerically:

<a id="oo-design-training-linear-regression-again-2" name="oo-design-training-linear-regression-again-2"></a>

```python
w_error = d2l.numpy(d2l.reshape(model.w, data.w.shape) - data.w)
b_error = d2l.numpy(model.b - data.b)
print(f"validation loss: {trainer.history['val_loss'][-1]:.1e}")
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

Both training and validation loss drop smoothly to the $0.00005$ noise floor, and the recovered parameters match $(\mathbf{w}^\ast, b^\ast)$ to within about a thousandth, confirming that our object-oriented harness reproduces our standalone scratch loop while freeing future chapters from boilerplate. In [Section 2.5](#sec_linear_concise), we take the next step and replace our hand-written tensors, squared loss, and `SGD` class with each framework's built-in layers, losses, and optimizers.

### Summary <a id="summary-4" name="summary-4"></a>

To keep later chapters focused on modeling rather than repetitive training boilerplate, the `d2l` library separates models (`Module`), datasets (`DataModule`), and optimization loops (`Trainer`), supported by `@add_to_class`, `HyperParameters`, `Averager`, and `ProgressBoard`. `DataModule` returns multi-epoch loaders that reshuffle training examples on every pass without exhausting after one epoch, while `Averager` weights each minibatch metric by its example count so partial final batches never skew epoch-level means. Because `Module` exposes a clean return-value contract (`training_step`, `validation_step`, and `configure_optimizers`), any model—whether built from raw tensors like `LinearRegressionScratch` or from framework layers—trains and validates through the same `trainer.fit(model, data)` call.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **Reading the training curves.** The trainer draws the mean training
   loss of each epoch at the middle of the epoch and the validation loss
   at its end.
    1. Early in training, the training curve often lies above the
       validation curve, although both sets of examples come from the same
       distribution. Explain why from the way the two means are computed.
    1. Suppose `fit` computed the training loss like the validation loss,
       with the parameters at the end of each epoch. What would this cost
       per epoch, and what would the gap between the two curves then
       measure?

1. [code] **Early stopping.** Training for a fixed number of epochs may
   stop too early or too late. Write a subclass of `d2l.Trainer` whose
   `fit` ends training once the validation loss has not decreased for
   `patience` consecutive epochs, deciding from `self.history` alone.
   Explain why no model or dataset class has to change. Test your trainer
   on the synthetic regression data with a large `max_epochs`.

1. [code] **Planck's law.** ● The same `Module` and `Trainer` fit any model
   whose loss can be differentiated, not only a linear one. Use
   [Planck's law](https://en.wikipedia.org/wiki/Planck%27s_law) to
   determine the temperature of a black body from measurements of its
   spectral radiance at several wavelengths. The spectral radiance is

    $$B(\lambda, T) = \frac{2 hc^2}{\lambda^5} \cdot \left(\exp \frac{h c}{\lambda k T} - 1\right)^{-1},$$

    where $\lambda$ is the wavelength, $T$ is the temperature, $c$ is the
    speed of light, $h$ is Planck's constant, and $k$ is the Boltzmann
    constant. Generate measurements at a known $T$, then write a
    `d2l.Module` subclass whose `forward` computes $B(\lambda, T)$ with $T$
    as its only parameter and fit it with `d2l.Trainer`. Choose units in
    which $B$ and $T$ are of order one before fitting.

1. **A partial last minibatch.** With 1,000 examples per split and
   `batch_size=32`, each loader ends a pass with a partial minibatch of 8
   examples. `DataLoader` discards it when given `drop_last=True`. The
   training loader reshuffles every epoch, whereas the validation loader
   reads in a fixed order. For each loader, state which examples a discarded
   partial minibatch leaves out over many epochs, and decide for which
   loader discarding is acceptable.

1. [code] **On-the-fly generation.** Write a `DataModule` subclass that
   stores no $\mathbf{X}$ or $\mathbf{y}$. Its training loader instead draws
   every minibatch fresh from the data-generating process when the
   minibatch is requested.
    1. A stream of fresh minibatches has no natural end, yet the `Trainer`
       ends an epoch only when a pass over the training loader ends. Decide
       how many minibatches one epoch yields, make every pass stop there,
       and make `len` return that number.
    1. Decide whether the validation loader should also draw fresh examples
       on every pass, and implement your choice. Justify it by what the
       validation loss is used for.

[Discussions](https://d2l.discourse.group/t/6646)

## Concise Implementation of Linear Regression <a id="sec_linear_concise" name="sec_linear_concise"></a>

In [Section 2.3](#sec_linear_scratch), we built every piece of linear regression from raw tensors: parameter allocation, the affine forward pass, the squared loss, reverse-mode differentiation, the minibatch generator, and the SGD update step. In [Section 2.4](#sec_oo-design), we organized those components into reusable base classes (`d2l.Module`, `d2l.DataModule`, and `d2l.Trainer`) and verified that `LinearRegressionScratch` trained through `trainer.fit(model, data)` reproduced our benchmark results.

Writing and testing raw parameter tensors and update rules by hand was straightforward for a 3-parameter linear model, but modern architectures like ResNet-50 ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) or GPT ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)) manage millions to billions of parameters across dozens of layers and train with stateful adaptive optimizers. Deep learning frameworks—PyTorch (Paszke et al., 2019), JAX (Frostig et al., 2018) (with Flax and Optax), TensorFlow (Abadi et al., 2016), and MXNet (Chen et al., 2015)—therefore provide hardware-tuned layers, numerically tested loss primitives, and standard optimizers out of the box. In this section, we see how concisely we can express linear regression by plugging those high-level building blocks into `d2l.Module` and `d2l.Trainer`.

<a id="linear-regression-concise-concise-implementation-of-linear-regression" name="linear-regression-concise-concise-implementation-of-linear-regression"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Fully Connected Layer <a id="the-fully-connected-layer" name="the-fully-connected-layer"></a>

In our concise implementation, a subclass `LinearRegression(d2l.Module)` wraps a single built-in fully connected layer with one output unit, initializing its weights from $\mathcal{N}(0, 0.01^2)$ and its bias to zero.

PyTorch's `nn.LazyLinear(1)` requires only the output dimension at construction time and infers the number of input features $d$ automatically on the first forward pass.

<a id="linear-regression-concise-defining-the-model-1" name="linear-regression-concise-defining-the-model-1"></a>

```python
class LinearRegression(d2l.Module):  #@save
    """Linear regression built from framework components."""
    def __init__(self, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.LazyLinear(1)

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)
```

Notice that `LinearRegression` does not even need to define `forward`: it
inherits `Module.forward` from [Section 2.4](#sec_oo-design), which delegates directly
to `self.net(X)`.

### The Loss Function <a id="the-loss-function" name="the-loss-function"></a>

Instead of writing $(\hat{y} - y)^2 / 2$ by hand, we delegate `loss` to the framework's built-in mean squared error primitive. Standard mean squared error omits the $\frac{1}{2}$ factor of our scratch loss, so it is twice our scratch value and levels off at $\sigma^2 = 10^{-4}$ rather than $\sigma^2 / 2$.

<a id="linear-regression-concise-defining-the-loss-function" name="linear-regression-concise-defining-the-loss-function"></a>

```python
@d2l.add_to_class(LinearRegression)  #@save
def loss(self, y_hat, y):
    fn = nn.MSELoss()
    return fn(y_hat, y)
```

### The Optimizer <a id="the-optimizer" name="the-optimizer"></a>

Similarly, `configure_optimizers` returns the framework's built-in minibatch SGD optimizer, wired to the module's registered parameters and learning rate `self.lr`:

<a id="linear-regression-concise-defining-the-optimization-algorithm" name="linear-regression-concise-defining-the-optimization-algorithm"></a>

```python
@d2l.add_to_class(LinearRegression)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), self.lr)
```

### Training with Framework Components <a id="training-with-framework-components" name="training-with-framework-components"></a>

With `LinearRegression` defined, training reduces to instantiating the data module, the model (with learning rate $\eta = 0.015$, halved from our scratch rate $\eta = 0.03$ to compensate for the doubled MSE gradient), and `d2l.Trainer(max_epochs=10)`, then calling `trainer.fit(model, data)`:

<a id="linear-regression-concise-training-1" name="linear-regression-concise-training-1"></a>

```python
data = d2l.SyntheticRegressionData(w=d2l.tensor([2, -3.4]), b=4.2)
model = LinearRegression(lr=0.015)
model(data.X[:1])  # Creates the parameters of the lazy layer
model.net.apply(model.weight_init)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.yscale = 'log'
trainer.fit(model, data)
```

<a id="linear-regression-concise-training-4" name="linear-regression-concise-training-4"></a>

```python
print(f"validation loss: {trainer.history['val_loss'][-1]:.2e}")
```

The final validation loss lands within roughly $3\\%$ of the theoretical noise
floor $\sigma^2 = 10^{-4}$, mirroring our from-scratch implementation. Let us add a small helper method `get_w_b` to extract the learned weight tensor and bias from the framework layer and compare them against $(\mathbf{w}^\ast, b^\ast)$:

<a id="linear-regression-concise-training-2" name="linear-regression-concise-training-2"></a>

```python
@d2l.add_to_class(LinearRegression)  #@save
def get_w_b(self):
    return self.net.weight.detach(), self.net.bias.detach()
```

<a id="linear-regression-concise-training-3" name="linear-regression-concise-training-3"></a>

```python
w, b = model.get_w_b()
w_error = d2l.numpy(d2l.reshape(w, data.w.shape) - data.w)
b_error = d2l.numpy(b - data.b)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

Once again, the errors in $\hat{\mathbf{w}}$ and $\hat{b}$ stay within about a
thousandth, matching our scratch run because the dominant error sources (label
noise across $1{,}000$ examples and the remaining distance after $10$ epochs) are
identical regardless of who wrote the layer.

Everything we checked in the past three sections leaned on knowing the
ground-truth parameters, a luxury we never have on real datasets; in
[Section 2.6](07_chapter_linear-regression-02-generalization.md#sec_generalization_basics), we tackle how to judge models strictly from
held-out data.

### Summary <a id="summary-5" name="summary-5"></a>

Using high-level framework APIs, linear regression reduces to a single dense layer inside a `d2l.Module` subclass that delegates `loss` to built-in mean squared error and `configure_optimizers` to built-in SGD. Because standard mean squared error omits the $\frac{1}{2}$ factor of our scratch objective, both the loss (plateauing at $\sigma^2 = 10^{-4}$) and its gradient double, so halving the learning rate to $\eta = 0.015$ reproduces the parameter updates of our scratch implementation. Because `LinearRegression` satisfies the `d2l.Module` contract, `d2l.Trainer` fits it without a single change to the data pipeline or training loop.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_linear-regression-concise-no-bias" name="ex_linear-regression-concise-no-bias"></a>[code] **A layer without a bias.** Build `LinearRegression` with a
   layer that has no bias (every framework's dense layer has an argument
   that turns the bias off), and train it as in this section.
    1. Before training, predict the value at which the validation loss
       levels off, using the expected squared error formula from
       [Section 2.3](#sec_linear_scratch) (accounting for the factor of $2$ in the
       mean squared error). Then check your prediction.
    1. Predict what the weights converge to and how far they end from
       $\mathbf{w}^\ast$. Since the features have mean zero, the missing bias
       acts on the weights like label noise of standard deviation
       $b^\ast = 4.2$; it enters both the estimation error of
       [Recovering the Parameters](#subsec_synthetic-regression-data-recovery) and the noise
       ball of minibatch SGD ([Section 2.1](#sec_linear_regression)). Compare
       your prediction with the errors of the trained weights.

1. [code] **Several outputs.** Change the output width of the layer in
   `LinearRegression` from 1 to 2. After constructing `data`, append to
   `data.y` a second label column
   $y_2 = \mathbf{x}^\top \mathbf{w}_2^\ast + b_2^\ast + \epsilon_2$, computed
   from `data.X` with generating parameters of your choice and noise of
   the same size.
    1. Show that the squared loss summed over the two outputs splits into
       two independent linear regressions, one per output. Conclude that
       the parameters learned for one output do not depend on the labels of
       the other.
    1. The framework losses average over every entry of the
       $|\mathcal{B}| \times 2$ matrix of errors of a minibatch
       $\mathcal{B}$, not only over its examples. State by which factor
       the gradient of each output's parameters shrinks relative to the
       single-output model, and which learning rate reproduces the
       single-output training run. Confirm this by training both models
       from the same initial parameters on the same minibatches.

1. [code] **Feature scale and step size.** Multiply the first column of
   `data.X` by 100 after constructing `data`, leaving `data.y` unchanged,
   so that the generating weight of that feature becomes $0.02$. Recall
   from exercise [Stability and minibatch size](#ex_linear-regression-scratch-stability) that
   gradient descent diverges once $\eta$ exceeds $2/\mu_{\max}$, where
   $\mu_{\max}$ is the largest eigenvalue of the Hessian $\mathbf{H}$ of
   the loss.
    1. Compute $\mathbf{H}$ for `LinearRegression.loss` and estimate its
       eigenvalues before and after the rescaling.
    1. Predict the largest learning rate for which training does not
       diverge, before and after the rescaling, and check both predictions
       by training at learning rates around them.
    1. At a learning rate just below the new limit, predict how many
       updates the second weight needs to reduce its error by a factor of
       100, and compare the prediction with a measurement. Then standardize
       the rescaled feature as in [Section 1.2](06_chapter_preliminaries-01-data-manipulation.md#sec_pandas), and show that
       `lr=0.015` works again.

1. [code] **Optimization versus estimation error.** ● Train
   `LinearRegression` with `lr=0.015` and `max_epochs=10` on
   `SyntheticRegressionData` with `num_train` set to each of
   $5, 50, 500, 5{,}000$ and `batch_size=min(32, num_train)`. For each run,
   compare the distance $\\|\hat{\mathbf{w}} - \mathbf{w}^\ast\\|_2$ of the
   trained weights from the generating weights $\mathbf{w}^\ast$, stored in
   `data.w`, with the same distance for the least-squares solution on the
   same training data, computed as in the recovery subsection
   ([Recovering the Parameters](#subsec_synthetic-regression-data-recovery)).
    1. Count the parameter updates in each run, and explain the ratio of
       the two errors at each `num_train`.
    1. Find the number of epochs after which the run with `num_train=5`
       comes within a factor of two of its least-squares error.

[Discussions](https://d2l.discourse.group/t/45)

