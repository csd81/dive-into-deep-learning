# Linear Regression <a id="chap_regression" name="chap_regression"></a>

## Table of Contents

- [Linear Regression](#sec_linear_regression)
  - [The Model and the Loss](#the-model-and-the-loss)
    - [Features and Labels](#features-and-labels)
    - [The Linear Model](#subsec_linear_model)
    - [The Squared Loss](#subsec_linear-regression-loss-function)
  - [Minimizing the Loss](#minimizing-the-loss)
    - [The Normal Equations](#subsec_linear-regression-analytic-solution)
    - [Least Squares as Projection](#least-squares-as-projection)
    - [Minibatch Stochastic Gradient Descent](#subsec_linear-regression-minibatch-sgd)
    - [Gradient Noise and the Learning Rate](#gradient-noise-and-the-learning-rate)
    - [Vectorization for Speed](#vectorization-for-speed)
  - [Squared Loss and Gaussian Noise](#subsec_normal_distribution_and_squared_loss)
    - [The Normal Distribution](#the-normal-distribution)
    - [Maximum Likelihood](#maximum-likelihood)
    - [Choosing a Loss from a Noise Model](#subsec_linreg-loss-menu)
  - [Linear Regression as a Neural Network](#linear-regression-as-a-neural-network)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Synthetic Data](#sec_synthetic-regression-data)
  - [Generating the Data](#generating-the-data)
  - [Inspecting the Data](#inspecting-the-data)
  - [Recovering the Parameters](#subsec_synthetic-regression-data-recovery)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Linear Regression Implementation from Scratch](#sec_linear_scratch)
  - [Model, Loss, and Gradient](#model-loss-and-gradient)
    - [The Parameters](#the-parameters)
    - [The Forward Pass](#the-forward-pass)
    - [The Loss](#the-loss)
    - [The Gradient](#the-gradient)
  - [Training from Scratch](#training-from-scratch)
    - [The Update](#the-update)
    - [Minibatches](#minibatches)
    - [The Training Loop](#the-training-loop)
  - [Checking the Implementation](#checking-the-implementation)
    - [The Expected Loss](#the-expected-loss)
    - [The Training Run](#the-training-run)
    - [Recovered Parameters](#recovered-parameters)
    - [The Learning Rate](#the-learning-rate)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Object-Oriented Design for Implementation](#sec_oo-design)
  - [Utilities](#oo-design-utilities)
  - [Models](#subsec_oo-design-models)
    - [Linear Regression as a Module](#linear-regression-as-a-module)
  - [Data](#oo-design-data)
    - [A Loader for Every Epoch](#a-loader-for-every-epoch)
  - [Training](#oo-design-training)
    - [The Training Loop and the History](#the-training-loop-and-the-history)
    - [Epoch Means](#epoch-means)
    - [Training and Validation Passes](#training-and-validation-passes)
    - [The Progress Board](#the-progress-board)
  - [Training Linear Regression Again](#training-linear-regression-again)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Concise Implementation of Linear Regression](#sec_linear_concise)
  - [The Fully Connected Layer](#the-fully-connected-layer)
  - [The Loss Function](#the-loss-function)
  - [The Optimizer](#the-optimizer)
  - [Training with Framework Components](#training-with-framework-components)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Generalization](#sec_generalization_basics)
  - [Training Error and Generalization Error](#subsec_empirical-risk-and-risk)
  - [Underfitting and Overfitting](#underfitting-and-overfitting)
    - [Polynomial Curve Fitting](#subsec_polynomial-curve-fitting)
    - [Bias and Variance](#bias-and-variance)
    - [Model Complexity](#model-complexity)
    - [Dataset Size](#dataset-size)
  - [Model Selection](#subsec_generalization-model-selection)
    - [Validation Sets](#validation-sets)
    - [Cross-Validation](#cross-validation)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Weight Decay](#sec_weight_decay)
  - [Norm Penalties](#norm-penalties)
    - [The Penalized Loss](#the-penalized-loss)
    - [Weight Decay in the Gradient Step](#weight-decay-in-the-gradient-step)
    - [The $\ell_1$ Penalty and Sparsity](#the-1-penalty-and-sparsity)
    - [A Gaussian Prior on the Weights](#a-gaussian-prior-on-the-weights)
  - [Weight Decay from Scratch](#weight-decay-from-scratch)
    - [The Penalized Model](#the-penalized-model)
    - [Training with and without the Penalty](#training-with-and-without-the-penalty)
  - [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage)
    - [The Ridge Estimator](#the-ridge-estimator)
    - [Shrinkage Factors](#shrinkage-factors)
    - [The Directions Our Data Determine](#the-directions-our-data-determine)
  - [Concise Implementation](#concise-implementation)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)

*Regression* is the workhorse of quantitative prediction whenever the target is a meaningful number rather than a discrete category: estimating a home's sale price from its floor area and age, forecasting a patient's hospital stay from vital signs, or predicting next quarter's electricity demand. It is also an ideal proving ground for deep learning. Nearly every ingredient of neural network training—parameterized forward passes, loss functions grounded in maximum likelihood, minibatch stochastic gradient descent, reusable training harnesses, generalization diagnostics, and weight-norm regularization—already appears in its simplest, most transparent form in *linear regression*.

We begin in [Section 2.1](#sec_linear_regression) by formulating the affine model and the squared error loss, solving the problem both in closed form via orthogonal projection and iteratively via minibatch stochastic gradient descent (SGD), and connecting squared loss to Gaussian maximum likelihood. Before touching real data, [Section 2.2](#sec_synthetic-regression-data) constructs a synthetic benchmark with known ground-truth parameters $(\mathbf{w}^*, b^*)$ and noise level $\sigma$, giving us an exact target against which to test our code. The next three sections build the training pipeline in stages: first from raw tensors and automatic differentiation ([Section 2.3](#sec_linear_scratch)), then factored into the reusable `Module`, `DataModule`, and `Trainer` classes that power the rest of the book ([Section 2.4](#sec_oo-design)), and finally expressed in a few lines with high-level framework layers and optimizers ([Section 2.5](#sec_linear_concise)).

Fitting the training data is only half the problem. Using polynomial curve fitting, [Section 2.6](#sec_generalization_basics) separates training error from generalization error, decomposes expected test error into squared bias, variance, and noise, and shows how validation splits and $K$-fold cross-validation select model complexity without peeking at test data. Finally, [Section 2.7](#sec_weight_decay) tames overfitting in high dimensions by adding a squared $\ell_2$ penalty, showing how weight decay selectively shrinks directions that the training inputs determine poorly.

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

Suppose our dataset contains $n$ examples. We index them by $i \in \{1, \ldots, n\}$, writing $\mathbf{x}^{(i)} = (x_1^{(i)}, x_2^{(i)})^\top \in \mathbb{R}^2$ for the feature vector of the $i^{\textrm{th}}$ house and $y^{(i)} \in \mathbb{R}$ for its observed sale price. More generally, when each example is described by $d$ features, $\mathbf{x}^{(i)} \in \mathbb{R}^d$, and the full dataset is the collection of pairs $\{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$.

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

where the scalar bias $b$ is added to every component of $\mathbf{X}\mathbf{w}$ via broadcasting ([Broadcasting](06_chapter_preliminaries.md#subsec_broadcasting)). [Figure: The shapes in $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, drawn…](#fig_linreg_design_matrix) shows the shapes involved. Searching for the best linear predictor now reduces to finding the parameters $(\mathbf{w}, b) \in \mathbb{R}^d \times \mathbb{R}$ that make $\hat{\mathbf{y}}$ match the observed labels $\mathbf{y} = (y^{(1)}, \ldots, y^{(n)})^\top$ as closely as possible. Even when the true relationship between features and labels is only approximately linear and is contaminated by unmeasured factors and measurement noise, a linear model frequently provides a fast, interpretable, and surprisingly competitive baseline.

![The shapes in $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, drawn for $n = 6$ examples and $d = 3$ features. Each row of $\mathbf{X}$ is one example and produces one entry of $\hat{\mathbf{y}}$ (shaded); $\mathbf{w}$ holds one weight per column, and the scalar $b$ is broadcast to all $n$ entries.](img/mdl-linreg-design-matrix.svg)

<a id="fig_linreg_design_matrix" name="fig_linreg_design_matrix"></a>

#### The Squared Loss <a id="subsec_linear-regression-loss-function" name="subsec_linear-regression-loss-function"></a>

Before we can search for the best parameters, we need a quantitative measure of how badly any candidate $(\mathbf{w}, b)$ misses the observed labels. A *loss function* assigns a nonnegative penalty to the gap between prediction $\hat{y}$ and truth $y$, vanishing when the two agree. For regression, the standard choice is the *squared error*:

$$l^{(i)}(\mathbf{w}, b) = \frac{1}{2} \left(\hat{y}^{(i)} - y^{(i)}\right)^2.$$

<p align="right">(2.1.4)</p>

<a id="eq_mse" name="eq_mse"></a>

The factor of $\frac{1}{2}$ is purely a cosmetic convenience: it cancels the factor of $2$ that drops down when we differentiate the square, leaving the location of the minimum unchanged. Because the difference $\hat{y}^{(i)} - y^{(i)}$ is squared, overestimates and underestimates of equal magnitude are penalized symmetrically, while large misses are penalized much more heavily than small ones: a prediction off by $3$ incurs nine times the loss of a prediction off by $1$. Geometrically ([Figure: Fitting a line to data by minimizing the sum of squared vertical…](#fig_fit_linreg)), each residual $\hat{y}^{(i)} - y^{(i)}$ is the vertical distance between the data point and the regression line, and $2\,l^{(i)}$ is the area of the square built on that vertical segment.

![Fitting a line to data by minimizing the sum of squared vertical residuals.](img/fit-linreg.svg)

<a id="fig_fit_linreg" name="fig_fit_linreg"></a>

To score $(\mathbf{w}, b)$ across the entire training set of $n$ examples, we average the per-example losses to form the empirical *loss* (or *cost* / *objective*):

$$
\begin{aligned}
L(\mathbf{w}, b) &= \frac{1}{n} \sum_{i=1}^n l^{(i)}(\mathbf{w}, b) = \frac{1}{n} \sum_{i=1}^n \frac{1}{2}\left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right)^2 \\
&= \frac{1}{2n} \|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2.
\end{aligned}
$$

Dividing by $n$ puts the objective on a per-example scale, so that doubling the dataset size does not double the numerical magnitude of the loss or its gradients. Training the model means solving the optimization problem

$$\mathbf{w}^*, b^* = \operatorname*{argmin}_{\mathbf{w},\, b}\  L(\mathbf{w}, b).$$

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

How do we find $(\mathbf{w}^*, b^*)$ when there are $d$ features and $n$ examples? Linear regression is one of the very few models in machine learning that admits both an exact closed-form formula and a scalable iterative optimizer. Comparing the two reveals why deep learning overwhelmingly favors iterative gradient methods.

#### The Normal Equations <a id="subsec_linear-regression-analytic-solution" name="subsec_linear-regression-analytic-solution"></a>

First, we can absorb the scalar bias $b$ into the weight vector by appending a constant column of $1$s to the design matrix: each input becomes $(\mathbf{x}^{(i)}, 1)^\top \in \mathbb{R}^{d+1}$ and the parameter vector becomes $(\mathbf{w}, b)^\top \in \mathbb{R}^{d+1}$ (or equivalently, we can center both $\mathbf{X}$ and $\mathbf{y}$ by their sample means; see Exercise [Intercept and centering](#ex_linear-regression-centering)). Writing $\mathbf{X}$ and $\mathbf{w}$ in this augmented notation, the loss is simply

$$L(\mathbf{w}) = \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2.$$

We can find its global minimum by pure algebra, completing the square without taking a derivative, whenever $\mathbf{X}^\top\mathbf{X}$ is invertible (which holds if and only if the columns of $\mathbf{X}$ are linearly independent, requiring $n \geq d$). Define $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, so that $\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}} = \mathbf{X}^\top\mathbf{y}$. Adding and subtracting $\mathbf{X}\hat{\mathbf{w}}$ inside the norm and expanding the square yields

$$
\begin{aligned}
\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2
&= \|(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) + \mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 \\
&= \|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2 + \|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2 + 2(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w}).
\end{aligned}
$$

<p align="right">(2.1.5)</p>

<a id="eq_linreg-pythagoras" name="eq_linreg-pythagoras"></a>

Look at the cross term at the end:

$$(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}})^\top\mathbf{X} = (\mathbf{X}^\top\mathbf{y} - \mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}})^\top = \mathbf{0}^\top.$$

It vanishes identically for *every* $\mathbf{w}$. What remains is a sum of two nonnegative squared norms. The first term, $\|\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}\|_2^2$, does not depend on $\mathbf{w}$ at all; the second term, $\|\mathbf{X}(\hat{\mathbf{w}} - \mathbf{w})\|_2^2$, is zero if and only if $\mathbf{w} = \hat{\mathbf{w}}$ (since $\mathbf{X}$ has full column rank). Thus $\hat{\mathbf{w}}$ is the unique global minimizer. We could reach the same equation via calculus by setting the gradient $\nabla_{\mathbf{w}} L(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w})$ to zero, producing the classic *normal equations*:

$$\mathbf{X}^\top \mathbf{X}\, \mathbf{w}^* = \mathbf{X}^\top \mathbf{y}, \qquad \textrm{or} \qquad \mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}.$$

When the columns of $\mathbf{X}$ are linearly dependent (for instance, when two features are redundant or when $d > n$), $\mathbf{X}^\top\mathbf{X}$ is singular: a least-squares minimizer still exists, but infinitely many weight vectors achieve the same minimum loss (Exercise [Singular design matrix](#ex_linear-regression-singular-design-matrix)).

In code, you should almost never form $(\mathbf{X}^\top\mathbf{X})^{-1}$ explicitly; dedicated least-squares solvers (`lstsq`) use QR or SVD factorizations that are far more numerically stable at a similar cost. Let us verify the normal equations on the three-point line model from [Section 1.4](06_chapter_preliminaries.md#sec_calculus) with inputs $0, 1, 2$, labels $1, 1, 0$, and augmented rows $(1, \textrm{input})$, so that $\hat{\mathbf{w}} = (w_1, w_2)^\top = (7/6, -1/2)^\top$ holds the intercept first and the slope second. We also check that the residual vector $\mathbf{r} = \mathbf{X}\hat{\mathbf{w}} - \mathbf{y} = (1/6, -1/3, 1/6)^\top$ satisfies $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$ up to `float32` precision:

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

Minimizing $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$ means finding the point $\hat{\mathbf{y}} = \mathbf{X}\hat{\mathbf{w}}$ in the column space of $\mathbf{X}$ that lies closest to $\mathbf{y}$ in Euclidean distance. By elementary geometry, the closest point in a flat subspace is the *orthogonal projection* of $\mathbf{y}$ onto that subspace: the unique point whose difference vector $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ is perpendicular (*normal*) to every column of $\mathbf{X}$. Requiring $\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}$ to be orthogonal to all columns of $\mathbf{X}$ is written $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$, which is none other than the normal equations.

#### Minibatch Stochastic Gradient Descent <a id="subsec_linear-regression-minibatch-sgd" name="subsec_linear-regression-minibatch-sgd"></a>

If linear regression has a one-line analytic solution, why not stop here? Two obstacles rule out closed-form solutions across modern deep learning:

1. **Computational scaling:** Forming $\mathbf{X}^\top\mathbf{X} \in \mathbb{R}^{d \times d}$ costs $O(nd^2)$ operations and solving the $d \times d$ system costs $O(d^3)$. When a dataset has millions of examples and a model has millions or billions of parameters, storing or inverting a $d \times d$ matrix is completely out of the question.
2. **Nonlinearity:** As soon as we replace the squared loss with another objective (like cross-entropy in [Chapter 3](08_chapter_linear-classification.md#chap_classification)) or stack nonlinear hidden layers ([Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons)), no closed-form solution exists at all.

Instead, we train almost every deep learning model iteratively using *gradient descent* and its stochastic variants. Recall from [Section 1.4](06_chapter_preliminaries.md#sec_calculus) that the gradient $\nabla L(\mathbf{w}, b)$ points in the direction of steepest ascent of the loss. Stepping in the *opposite* direction reduces the loss, yet evaluating the full gradient $\nabla L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^n \nabla l^{(i)}(\mathbf{w}, b)$ requires a pass over all $n$ training examples just to take a single parameter step. When $n = 10^7$, full-batch gradient descent is glacially slow and statistically wasteful, because the average gradient over 100 randomly chosen examples is already a usable estimate of the average over 10 million. How accurate that estimate is depends on the size of the sample, not on the size of the dataset it was drawn from.

*Minibatch stochastic gradient descent* (minibatch SGD) exploits this statistical redundancy. At each step $t$, we draw a small random *minibatch* $\mathcal{B}_t \subset \{1, \ldots, n\}$ of $|\mathcal{B}|$ examples, average the loss gradients over $\mathcal{B}_t$ alone, and update the parameters with a positive *learning rate* (step size) $\eta > 0$:

$$(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \partial_{(\mathbf{w}, b)}\, l^{(i)}(\mathbf{w}, b).$$

Because $\mathcal{B}_t$ is sampled uniformly from the training set, the minibatch gradient is an *unbiased estimator* of the true full-batch gradient, with standard error decaying as $1/\sqrt{|\mathcal{B}|}$. For linear regression under the squared loss [Eq. 2.1.4](#eq_mse), differentiating $l^{(i)} = \frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)})^2$ explicitly gives the update rule

$$
\begin{aligned}
\mathbf{w} &\leftarrow \mathbf{w} - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \mathbf{x}^{(i)} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right),\\
b &\leftarrow b - \frac{\eta}{|\mathcal{B}|} \sum_{i \in \mathcal{B}_t} \left(\mathbf{w}^\top \mathbf{x}^{(i)} + b - y^{(i)}\right).
\end{aligned}
$$

<p align="right">(2.1.6)</p>

<a id="eq_linreg_batch_update" name="eq_linreg_batch_update"></a>

Look at what each term does: the scalar $\mathbf{w}^\top\mathbf{x}^{(i)} + b - y^{(i)}$ is the signed prediction error on example $i$. If the model overpredicts ($\hat{y}^{(i)} > y^{(i)}$), the update subtracts a multiple of $\mathbf{x}^{(i)}$ from $\mathbf{w}$ and nudges $b$ downward, pulling the next prediction closer to $y^{(i)}$. Notice also the conceptual distinction: $\mathbf{w}$ and $b$ are *model parameters* learned by optimization, whereas the minibatch size $|\mathcal{B}|$ and learning rate $\eta$ are *hyperparameters* chosen before training starts (and tuned on held-out validation data, as we discuss in [Section 2.6](#sec_generalization_basics)).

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
normal distribution ([Gaussian](33_chapter_mdl-probability-statistics.md#subsec_mdl-gaussian-clt)), the Gaussian is the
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

According to the principle of *maximum likelihood*, we should choose $(\mathbf{w}, b)$ to maximize the conditional probability density of observing the entire dataset $\{y^{(1)}, \ldots, y^{(n)}\}$ given $\{\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}\}$. Assuming the examples are drawn independently, the dataset likelihood factors into the product $\prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)})$. Maximizing a positive product is equivalent to minimizing its negative logarithm, the *negative log-likelihood*:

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
- **Combining smooth optima with outlier robustness (Huber loss):** Because $|\hat{y} - y|$ has a sharp corner at zero where its derivative jumps between $-1$ and $+1$, practitioners often use the *Huber loss*, which splices a quadratic bowl for small residuals ($|\hat{y} - y| \leq \delta$) onto linear slopes for large residuals ($|\hat{y} - y| > \delta$).
- **Count data (Poisson noise):** When the target $y \in \{0, 1, 2, \ldots\}$ is a discrete count (such as daily customer arrivals), a Poisson likelihood leads to its own convex negative log-likelihood (Exercise [Counting apples](#ex_linear-regression-counting-apples)).

![Three regression loss functions (right) and the noise densities $p(\epsilon) \propto \exp(-l(\epsilon))$ that the first two correspond to under maximum likelihood (left): squared error (Gaussian) and absolute error (Laplace), with the Huber loss between them. The log-scale inset shows the heavier Laplace tails.](img/mdl-linreg-loss-menu.svg)

<a id="fig_linreg-loss-menu" name="fig_linreg-loss-menu"></a>

### Linear Regression as a Neural Network <a id="linear-regression-as-a-neural-network" name="linear-regression-as-a-neural-network"></a>

To connect linear regression to the deep architectures of later chapters, we can draw it as a single-layer neural network ([Figure: Linear regression is a single-layer neural network (a single…](#fig_single_neuron)). The diagram shows the input features $x_1, \ldots, x_d$ as nodes in the *input layer*, each wired with its own synaptic weight $w_1, \ldots, w_d$ into a single computing unit $o_1$ in the *output layer*, which sums the weighted inputs, adds the bias $b$, and emits $\hat{y} = o_1$.

![Linear regression is a single-layer neural network (a single artificial neuron).](img/singleneuron.svg)

<a id="fig_single_neuron" name="fig_single_neuron"></a>

By convention, we count only layers that hold tunable parameters, so linear regression is a *one-layer* network. Because every input feature connects to the output node, this layer is called a *fully connected layer* (or *dense layer*). Individual neurons in the cortex likewise integrate weighted signals from thousands of synapses on their dendrites, an analogy that inspired early pioneers like McCulloch and Pitts (McCulloch & Pitts, 1943), though our focus throughout this book is on the mathematics and engineering of composing such layers into deep networks.

### Summary <a id="summary" name="summary"></a>

Linear regression predicts a continuous target via an affine combination of the features, $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, and scores misfit by the mean squared error $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$. Geometrically, the closed-form normal equations $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ project $\mathbf{y}$ orthogonally onto the column space of $\mathbf{X}$, but forming and solving that $d \times d$ system costs $O(nd^2 + d^3)$ operations and does not generalize to nonlinear networks. Minibatch stochastic gradient descent instead updates the parameters with vectorized matrix operations on small random batches $\mathcal{B}_t$, descending rapidly in $O(|\mathcal{B}|d)$ work per step to a small noise ball around the optimum. Statistically, minimizing squared error is maximum-likelihood estimation under additive Gaussian noise; replacing the Gaussian model with heavier-tailed or discrete distributions yields alternative losses such as absolute error and the Poisson negative log-likelihood.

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
       $(\mathbf{x}^{(i)} - \bar{\mathbf{x}},\, y^{(i)} - \bar{y})$.

1. <a id="ex_linear-regression-laplace-noise" name="ex_linear-regression-laplace-noise"></a>**Laplace noise.** Assume that the additive noise $\epsilon$ follows
   the Laplace distribution with scale $1$ (see
   [Section 36.3](33_chapter_mdl-probability-statistics.md#sec_mdl-distributions)), that is,
   $p(\epsilon) = \frac{1}{2} \exp(-|\epsilon|)$.
    1. Write out the negative log-likelihood of the data under the model
       $-\log p(\mathbf y \mid \mathbf X)$.
    1. Determine whether a closed-form solution exists.
    1. Write the minibatch stochastic gradient descent update for
       $(\mathbf{w}, b)$ under this loss in the form of
       [Eq. 2.1.6](#eq_linreg_batch_update), using $0$ where $|\cdot|$ has no
       derivative, at zero, and elsewhere its slope
       $\operatorname{sign}(\cdot) = \pm 1$. A substitute of this kind is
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
       $p(k \mid \nu) = \nu^k e^{-\nu}/k!$, where $\nu > 0$
       is the rate and $k \in \{0, 1, 2, \ldots\}$ is the observed count.
       Prove that $\mathbb{E}[k] = \nu$.
    1. Derive the negative log-likelihood of a count $k$ under a rate
       $\nu(\mathbf{x})$ that depends on the features, dropping terms
       that do not depend on the parameters, and check it against the table
       in [Choosing a Loss from a Noise Model](#subsec_linreg-loss-menu).
    1. Compare the parameterizations
       $\nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ and
       $\log \nu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$.
       Determine for each whether $\nu(\mathbf{x}) > 0$ holds for all
       inputs and parameters, and state the consequence for the loss of
       part (c). Write that loss in terms of $(\mathbf{w}, b)$ for the
       second parameterization.

1. [code] **The size of the noise ball.** Generate $n = 1{,}000$ examples with
   two features drawn from $\mathcal{N}(0, 1)$ and labels
   $y = \mathbf{x}^\top \mathbf{w}^* + \epsilon$, where
   $\mathbf{w}^* = (2, -3.4)$ and $\epsilon \sim \mathcal{N}(0, 1)$, and
   compute the least-squares solution $\hat{\mathbf{w}}$ with `lstsq`.
    1. Run minibatch SGD without a bias, starting at $\hat{\mathbf{w}}$,
       with minibatches of 10 and $\eta = 0.1$ for 20,000 steps. Estimate
       the mean squared distance $\mathbb{E}\|\mathbf{w} - \hat{\mathbf{w}}\|^2$ of
       the iterates from $\hat{\mathbf{w}}$.
    1. Repeat for $\eta \in \{0.05, 0.025\}$ and for minibatch sizes 20
       and 40. Check that the mean squared distance is roughly
       proportional to $\eta / |\mathcal{B}|$.
    1. Why does the distance not depend on how far $\hat{\mathbf{w}}$ is
       from $\mathbf{w}^*$? What would change if the labels had no noise
       at all?

1. <a id="ex_linear-regression-singular-design-matrix" name="ex_linear-regression-singular-design-matrix"></a>**Singular design matrix.** ● Full column rank makes the least-squares
   minimizer unique. Suppose instead that $\mathbf{X}^\top \mathbf{X}$ is
   singular.
    1. Show that a minimizer of $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$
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

Real-world datasets are messy, and worse yet, they never come with an answer key: when you train a new algorithm on real housing records and get a weight vector $\hat{\mathbf{w}}$, you have no way of knowing the true data-generating parameters $\mathbf{w}^*$ or the irreducible noise floor. Before unleashing an implementation on real data, a seasoned researcher first tests it on *synthetic data* generated from a known ground-truth model.

On a synthetic dataset, we control the feature distribution, the true weights $\mathbf{w}^*$ and bias $b^*$, the sample size $n$, and the noise level $\sigma$. That gives us two direct checks on our code: we can test whether the learned parameters $(\hat{\mathbf{w}}, \hat{b})$ approach $(\mathbf{w}^*, b^*)$, and we can compare the final loss against the theoretical noise floor $\frac{1}{2}\sigma^2$. In this section, we build the synthetic dataset that we use throughout the next three sections, inspect its scatter plots, and compute the least-squares fit as a reference benchmark.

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

$$\mathbf{y} = \mathbf{X} \mathbf{w}^* + b^* + \boldsymbol{\epsilon},$$

using ground-truth parameters

$$\mathbf{w}^* = (2,\, -3.4)^\top, \qquad b^* = 4.2,$$

and additive Gaussian noise $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ with standard deviation $\sigma = 0.01$. Notice that the signal $(\mathbf{X}\mathbf{w}^* + b^*)$ varies on a scale of several units, whereas the noise $\sigma = 0.01$ is hundreds of times smaller—so any healthy optimizer should recover $\mathbf{w}^*$ and $b^*$ to within a few thousandths.

<a id="synthetic-regression-data-generating-the-data-1" name="synthetic-regression-data-generating-the-data-1"></a>

```python
def synthetic_data(w, b, noise, n):  #@save
    """n examples with standard normal features and labels Xw + b + noise."""
    X = d2l.randn(n, len(w))
    eps = d2l.randn(n, 1) * noise
    return X, d2l.matmul(X, d2l.reshape(w, (-1, 1))) + b + eps
```

Let us draw $2{,}000$ examples using $\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$, and
$\sigma = 0.01$: we will reserve the first $1{,}000$ for training and the
remaining $1{,}000$ for validation. Because the validation examples come from the
exact same distribution but are never touched during fitting, evaluating our
loss on them reveals how accurately the model predicts unseen data—a distinction
we examine closely in [Section 2.6](#sec_generalization_basics).

<a id="synthetic-regression-data-generating-the-dataset-2" name="synthetic-regression-data-generating-the-dataset-2"></a>

```python
w_star, b_star, noise = d2l.tensor([2, -3.4]), 4.2, 0.01
X, y = synthetic_data(w_star, b_star, noise, 2000)
```

Each row of `X` stores a two-dimensional feature vector and each row of `y`
stores its corresponding scalar label. Inspecting the first example and
backing out its noise $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$ gives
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

Generating synthetic data from a known linear model $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ with $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, and $\sigma = 0.01$ gives us two quantitative checks that real data lack: an irreducible loss floor of $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$ and known ground-truth parameters. Plotting $y$ against a single coordinate $x_j$ folds the variation of the unplotted features into the vertical spread, turning a nearly noiseless plane into a wide 2D band. Even an exact least-squares solver deviates from $(\mathbf{w}^*, b^*)$ by statistical estimation error of order $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ for $n = 1{,}000$), setting the accuracy target for iterative optimization in the next section.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_synthetic-regression-data-recovery-under-noise" name="ex_synthetic-regression-data-recovery-under-noise"></a>[code] **Recovery under noise.** ● Repeat the least-squares fit of
   [Recovering the Parameters](#subsec_synthetic-regression-data-recovery) on 1,000 independent
   datasets for each setting below, and measure the standard deviation of
   the estimation error $\hat{w}_1 - w_1^*$ of the first weight.
    1. Vary `noise` over $\{0.001, 0.01, 0.1, 1\}$ with 1,000 training
       examples, and the number $n$ of training examples over
       $\{10, 100, 1{,}000, 10{,}000\}$ with `noise=0.01`. Plot both measurements against the prediction
       $\sigma/\sqrt{n}$ on logarithmic axes.
    1. Find the smallest $n$ at which the measurement agrees with
       $\sigma/\sqrt{n}$ to within 10%, and say which approximation behind
       that prediction fails for fewer examples.
    1. Write $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$,
       $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$, and
       $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Show from the
       normal equations that
       $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$,
       and derive $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$
       from it. Then generate correlated features
       $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$, with $x_1$ and $z$
       independent and standard normal, for $\rho \in \{0, 0.9, 0.99\}$.
       Predict the standard error of $\hat{w}_1$ from this formula, check
       it numerically, and explain why the predictions
       $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$, with $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, on new examples drawn from the same
       distribution remain accurate when the weights do not.

1. <a id="ex_synthetic-regression-data-misspecified" name="ex_synthetic-regression-data-misspecified"></a>[code] **A model that does not fit.** ● Add the term $c\,x_1^2$ with
   $c = 0.5$ to every label, so that the labels no longer follow a linear
   function of the features, and fit the linear model by least squares as
   in this section.
    1. Using $\mathbb{E}[x_1^2] = 1$ and $\mathbb{E}[x_1^3] = 0$, predict
       which of $\hat{w}_1$, $\hat{w}_2$, and $\hat{b}$ end up away from
       the true values, and by about how much.
    1. Check the prediction for $n \in \{100, 1{,}000, 10{,}000\}$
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

Let us start by generating $2{,}000$ synthetic examples ($1{,}000$ for training and $1{,}000$ for validation) with true parameters $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, and noise $\sigma = 0.01$:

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

At each step, we update the parameters in the direction opposite their gradients, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$, taking care not to record the parameter update itself inside the computational graph.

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

The loop ends by clearing each gradient, because PyTorch adds a new gradient to the stored one instead of replacing it ([Section 1.5](06_chapter_preliminaries.md#sec_autograd)).

Notice that the core training loop is only a dozen lines of code, and those same four steps (forward pass $\rightarrow$ loss $\rightarrow$ backward pass $\rightarrow$ parameter update, drawn in [Figure: One step of minibatch SGD](#fig_linreg_sgd_cycle)) train every deep network in the rest of this book.

![One step of minibatch SGD. The forward pass computes the predictions for a minibatch, the loss reduces them to a single number, the backward pass differentiates that number with respect to the parameters, and the update moves the parameters against the gradient. The cycle then repeats with the next minibatch.](img/mdl-linreg-sgd-cycle.svg)

<a id="fig_linreg_sgd_cycle" name="fig_linreg_sgd_cycle"></a>

### Checking the Implementation <a id="checking-the-implementation" name="checking-the-implementation"></a>

#### The Expected Loss <a id="the-expected-loss" name="the-expected-loss"></a>

How small should the loss become when training succeeds? Even at the true parameters $(\mathbf{w}^*, b^*)$, the residuals equal the Gaussian noise $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$, so the expected loss is the *irreducible noise floor*:

$$\mathbb{E}\left[L(\mathbf{w}^*, b^*)\right] = \frac{1}{2}\,\mathbb{E}\left[\epsilon^2\right] = \frac{1}{2}\sigma^2 = \frac{1}{2}(0.01)^2 = 0.00005.$$

At initialization ($\mathbf{w} \approx \mathbf{0}, b = 0$), by contrast, the residual is $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$, which has mean $-b^* = -4.2$ and variance $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Thus the expected initial loss is

$$\mathbb{E}\left[L(\mathbf{0}, 0)\right] = \frac{1}{2}\left((b^*)^2 + \|\mathbf{w}^*\|_2^2 + \sigma^2\right) = \frac{1}{2}(17.64 + 15.5601) \approx 16.6.$$

Over the course of training, we therefore expect the loss to plunge by five orders of magnitude, from roughly $16.6$ down to the noise floor $0.00005$.

The same computation also predicts how *fast* the loss should fall. At arbitrary
parameters, the residual is
$r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Because
the two features are independent standard normal variables and the noise is
independent of both, every cross term has expectation zero, and

$$\mathbb{E}\left[L(\mathbf{w}, b)\right] = \tfrac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \tfrac{1}{2}(b - b^*)^2 + \tfrac{1}{2}\sigma^2.$$

<p align="right">(2.3.2)</p>

<a id="eq_linreg-scratch-expected-loss" name="eq_linreg-scratch-expected-loss"></a>

The gradient of this expected loss with respect to $(\mathbf{w}, b)$ is simply
the *parameter error* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$, so a gradient step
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
within roughly $10\%$ of $1$, and over several epochs these small deviations
compound, so the empirical run drifts slightly ahead of or behind the idealized
prediction. Both the decay rate and the noise floor match theory.

#### Recovered Parameters <a id="recovered-parameters" name="recovered-parameters"></a>

Because our dataset is synthetic, we can also compare the learned $(\mathbf{w}, b)$ directly against the true $\mathbf{w}^* = (2, -3.4)^\top$ and $b^* = 4.2$:

<a id="linear-regression-scratch-training-4" name="linear-regression-scratch-training-4"></a>

```python
w_error = d2l.numpy(d2l.reshape(w, w_star.shape) - w_star)
b_error = d2l.numpy(b - b_star)
print('error in w:', ', '.join(f'{e:.1e}' for e in w_error))
print('error in b:', ', '.join(f'{e:.1e}' for e in b_error))
```

Both the weights and the bias are recovered to within a thousandth, matching the statistical estimation floor $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ we found with the least-squares solver in [Section 2.2](#sec_synthetic-regression-data).

#### The Learning Rate <a id="the-learning-rate" name="the-learning-rate"></a>

What happens if we choose the learning rate poorly? Let us run the exact same 10-epoch loop across four learning rates spanning three orders of magnitude, $\eta \in \{0.003, 0.03, 0.3, 3\}$, and print the final validation loss of each run (Exercise [Stability and minibatch size](#ex_linear-regression-scratch-stability)):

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
features have unit variance. Scaling a feature by $s > 1$ increases the loss
curvature along that weight by $s^2$ and shrinks the maximum stable learning rate
to roughly $2 / s^2$—a major practical reason why we standardize input features
before training ([Section 1.2](06_chapter_preliminaries.md#sec_pandas)).

Next, [Section 2.4](#sec_oo-design) packages the training
machinery we just built into reusable object-oriented classes (`Module`,
`DataModule`, and `Trainer`), and [Section 2.5](#sec_linear_concise) shows how to swap
our hand-written tensors, loss, and updater for ready-made framework components.

### Summary <a id="summary-3" name="summary-3"></a>

A complete training loop requires only four primitives: a parameterized forward pass $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, a scalar loss $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, reverse-mode automatic differentiation, and a minibatch SGD update run outside gradient recording. Because a falling loss curve alone does not prove that code is bug-free (a silent shape mismatch can still lower loss toward half the label variance), we verify our implementation quantitatively on synthetic data: the validation loss decays exponentially at the predicted rate $(1 - \eta)^{64}$ per epoch to the noise floor $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, and the learned parameters match $(\mathbf{w}^*, b^*)$ within $O(\sigma/\sqrt{n})$. Across learning rates, small step sizes crawl slowly, moderate step sizes reach the noise floor quickly, and step sizes exceeding $2/\mu_{\max}$ overshoot the quadratic bowl and diverge.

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
   `torch.func.hessian` ([Section 1.5](06_chapter_preliminaries.md#sec_autograd)) for one fixed minibatch of the
   synthetic data, once at initialization and once after training. Compare both
   results with your formula and with the curvature of [Eq. 2.3.2](#eq_linreg-scratch-expected-loss).

1. <a id="ex_linear-regression-scratch-stability" name="ex_linear-regression-scratch-stability"></a>[code] **Stability and minibatch size.** ● The expected loss predicts
   that steps along its gradient diverge for $\eta > 2$. Let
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
       $1 - \eta \|\tilde{\mathbf{x}}\|^2$, and use
       $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ to explain the limit you found for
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

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        whose quadratic part matches the squared loss of this section.
        Train for $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$, and plot the
        distance $|\hat{b} - b^*|$ of the learned bias from the generating
        bias $b^* = 4.2$ against $\delta$ on logarithmic axes. Explain the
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
- `validation_step(batch)` computes the same loss on a minibatch of validation data (and in [Section 3.3](08_chapter_linear-classification.md#sec_softmax_scratch), `Classifier` will override `validation_step` to report both `'loss'` and `'acc'`).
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
Starting in [Section 3.3](08_chapter_linear-classification.md#sec_softmax_scratch), steps may instead return a dictionary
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

To support learning-rate schedules in [Section 9.7](15_chapter_optimization.md#sec_scheduler), `prepare_optimizer`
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

Both training and validation loss drop smoothly to the $0.00005$ noise floor, and the recovered parameters match $(\mathbf{w}^*, b^*)$ to within about a thousandth, confirming that our object-oriented harness reproduces our standalone scratch loop while freeing future chapters from boilerplate. In [Section 2.5](#sec_linear_concise), we take the next step and replace our hand-written tensors, squared loss, and `SGD` class with each framework's built-in layers, losses, and optimizers.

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

Writing and testing raw parameter tensors and update rules by hand was straightforward for a 3-parameter linear model, but modern architectures like ResNet-50 ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) or GPT ([Section 11.2](17_chapter_transformers.md#sec_gpt)) manage millions to billions of parameters across dozens of layers and train with stateful adaptive optimizers. Deep learning frameworks—PyTorch (Paszke et al., 2019), JAX (Frostig et al., 2018) (with Flax and Optax), TensorFlow (Abadi et al., 2016), and MXNet (Chen et al., 2015)—therefore provide hardware-tuned layers, numerically tested loss primitives, and standard optimizers out of the box. In this section, we see how concisely we can express linear regression by plugging those high-level building blocks into `d2l.Module` and `d2l.Trainer`.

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

The final validation loss lands within roughly $3\%$ of the theoretical noise
floor $\sigma^2 = 10^{-4}$, mirroring our from-scratch implementation. Let us add a small helper method `get_w_b` to extract the learned weight tensor and bias from the framework layer and compare them against $(\mathbf{w}^*, b^*)$:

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
[Section 2.6](#sec_generalization_basics), we tackle how to judge models strictly from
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
       $\mathbf{w}^*$. Since the features have mean zero, the missing bias
       acts on the weights like label noise of standard deviation
       $b^* = 4.2$; it enters both the estimation error of
       [Recovering the Parameters](#subsec_synthetic-regression-data-recovery) and the noise
       ball of minibatch SGD ([Section 2.1](#sec_linear_regression)). Compare
       your prediction with the errors of the trained weights.

1. [code] **Several outputs.** Change the output width of the layer in
   `LinearRegression` from 1 to 2. After constructing `data`, append to
   `data.y` a second label column
   $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$, computed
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
       the rescaled feature as in [Section 1.2](06_chapter_preliminaries.md#sec_pandas), and show that
       `lr=0.015` works again.

1. [code] **Optimization versus estimation error.** ● Train
   `LinearRegression` with `lr=0.015` and `max_epochs=10` on
   `SyntheticRegressionData` with `num_train` set to each of
   $5, 50, 500, 5{,}000$ and `batch_size=min(32, num_train)`. For each run,
   compare the distance $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ of the
   trained weights from the generating weights $\mathbf{w}^*$, stored in
   `data.w`, with the same distance for the least-squares solution on the
   same training data, computed as in the recovery subsection
   ([Recovering the Parameters](#subsec_synthetic-regression-data-recovery)).
    1. Count the parameter updates in each run, and explain the ratio of
       the two errors at each `num_train`.
    1. Find the number of epochs after which the run with `num_train=5`
       comes within a factor of two of its least-squares error.

[Discussions](https://d2l.discourse.group/t/45)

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

Given a finite training dataset $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ of $n$ examples drawn i.i.d. from $P$, the *training error* (or *empirical risk*) of a predictor $f$ under loss $l$ is the sample average over $\mathcal{D}$:

$$R_{\textrm{emp}}[f] = \frac{1}{n} \sum_{i=1}^n l\left(\mathbf{x}^{(i)}, y^{(i)}, f(\mathbf{x}^{(i)})\right).$$

<p align="right">(2.6.1)</p>

<a id="eq_empirical-risk-min" name="eq_empirical-risk-min"></a>

By contrast, the *generalization error* (or *true risk* / *population risk*) is the expected loss on a fresh example $(\mathbf{x}, y)$ drawn from $P$:

$$R[f] = \mathbb{E}_{(\mathbf{x}, y) \sim P}\Big[l\big(\mathbf{x}, y, f(\mathbf{x})\big)\Big] = \int l\big(\mathbf{x}, y, f(\mathbf{x})\big)\, dP(\mathbf{x}, y).$$

<p align="right">(2.6.2)</p>

<a id="eq_true-risk" name="eq_true-risk"></a>

We want to find a function $f$ that minimizes the true risk $R[f]$, yet we never have direct access to the distribution $P$: we only observe the finite sample $\mathcal{D}$, so our training algorithm minimizes $R_{\textrm{emp}}[f]$ instead (*empirical risk minimization*).

Why can $R_{\textrm{emp}}[\hat{f}]$ underestimate $R[\hat{f}]$ so severely? If we picked a *fixed* function $f$ in advance, before looking at $\mathcal{D}$, then by the law of large numbers $R_{\textrm{emp}}[f]$ would be an unbiased estimate of $R[f]$ with fluctuations of order $1/\sqrt{n}$. However, our trained model $\hat{f}$ is *not* fixed independent of $\mathcal{D}$: it was specifically selected from an entire model class $\mathcal{F}$ to minimize error on $\mathcal{D}$. Whenever $\mathcal{F}$ is flexible enough to latch onto accidental noise quirks in $\mathcal{D}$, the training error $R_{\textrm{emp}}[\hat{f}]$ becomes optimistically biased downward relative to the true risk $R[\hat{f}]$ (Exercise [Optimism of the training error](#ex_generalization-optimism)). To measure $R[\hat{f}]$ honestly, we must evaluate $\hat{f}$ on an independent held-out *test set* (or *validation set*) $\mathcal{D}'$ that played no role in fitting its parameters.

### Underfitting and Overfitting <a id="underfitting-and-overfitting" name="underfitting-and-overfitting"></a>

Comparing training error against validation error diagnoses two opposite failure modes:

- **Underfitting (high bias):** The model is too rigid to capture the true underlying trend in the data, so *both* training error and validation error remain high and close together.
- **Overfitting (high variance):** The model is so flexible relative to the dataset size that it fits the random noise in the training examples in addition to the signal; training error becomes tiny while validation error climbs much higher, opening a large *generalization gap* $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$.

#### Polynomial Curve Fitting <a id="subsec_polynomial-curve-fitting" name="subsec_polynomial-curve-fitting"></a>

We can watch underfitting, balanced fitting, and catastrophic overfitting unfold without leaving linear regression. Suppose a scalar input $x$ is drawn uniformly from $[-1, 1]$ and the true label is generated by a smooth curve plus Gaussian noise,

$$y = f^*(x) + \epsilon, \qquad f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3, \qquad \epsilon \sim \mathcal{N}(0, \sigma^2),$$

with $\sigma = 0.1$. Note that the irreducible population noise floor for the squared error $(\hat{y} - y)^2$ is $\sigma^2 = 0.01$: even the true function $f^*(x)$ incurs an expected squared error of $0.01$ because of the unpredictable noise $\epsilon$.

To fit a curved function using linear regression, we map the scalar input $x$ to a vector of monomial *polynomial features* $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. A degree-$k$ polynomial

$$\hat{y} = \sum_{j=0}^k w_j x^j$$

is nonlinear in $x$, yet **linear in the weights $\mathbf{w} = (w_0, \ldots, w_k)^\top$**. Thus we can fit any degree-$k$ polynomial on $n$ training points by constructing the Vandermonde design matrix $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$ with entries $X_{ij} = (x^{(i)})^j$ and calling `lstsq` (just as we did in [The Normal Equations](#subsec_linear-regression-analytic-solution)). Let us generate $n = 20$ training points and $1{,}000$ test points (enough to estimate test error accurately), and then compare three degrees: $k = 1$ (a straight line), $k = 3$ (a cubic), and $k = 19$ (a degree-19 polynomial with $20$ parameters for $20$ points):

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
- **Degree $k = 3$ (well matched):** A cubic has exactly the flexibility of $f^*$; its fit is nearly indistinguishable from the true curve.
- **Degree $k = 19$ (overfitting):** With $k + 1 = 20$ parameters and $n = 20$ distinct training points, the polynomial has enough degrees of freedom to interpolate every single training point (Exercise [Exact polynomial regression](#ex_generalization-exact-polynomial)). Between the data points, however, the curve oscillates wildly, sending the test error soaring by orders of magnitude.

What happens to the learned weights $w_j$ themselves when the polynomial overfits? Let us print the training error, the test error, and the largest weight magnitude $\max_j |\hat{w}_j|$ for each of the three degrees:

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

Why does model complexity produce a U-shaped generalization curve? Let us decompose the expected squared error of a model $\hat{f}_{\mathcal{D}}$ trained on a random dataset $\mathcal{D}$ at a test point $x$ where $y = f^*(x) + \epsilon$ (with $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$, and $\epsilon$ independent of $\mathcal{D}$). Write $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ for the average predictor across all possible training sets of size $n$. Adding and subtracting $f^*(x)$ and $\bar{f}(x)$ inside $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$ and noting that the cross terms vanish yields the famous *bias--variance decomposition*:

$$
\begin{aligned}
\mathbb{E}_{\mathcal{D}, \epsilon}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - y\big)^2\right] &= \underbrace{\big(\bar{f}(x) - f^*(x)\big)^2}_{\textrm{bias}^2(x)} \\
&\quad + \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\big(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x)\big)^2\right]}_{\textrm{variance}(x)} + \underbrace{\sigma^2}_{\textrm{noise}}.
\end{aligned}
$$

<p align="right">(2.6.3)</p>

<a id="eq_generalization-bias-variance" name="eq_generalization-bias-variance"></a>

Every model's expected test error is the sum of three nonnegative pieces:

1. **Squared bias $(\bar{f}(x) - f^*(x))^2$:** How far the *average* fitted model (even averaged over infinitely many training datasets) sits from the true function $f^*(x)$. Rigid models (like a straight line $k = 1$ on a cubic) have high bias.
2. **Variance $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** How sensitively the fitted model fluctuates from one random training sample $\mathcal{D}$ to the next. Overly flexible models ($k = 12$) swing wildly with every new draw of 20 points, suffering huge variance.
3. **Irreducible noise $\sigma^2$:** The variance of the label $y$ around $f^*(x)$ itself, which no predictor can ever beat.

In our polynomial experiment we can measure all three terms directly. Let us keep the $20$ training inputs fixed and redraw only their label noise. Because the least-squares weights depend linearly on $\mathbf{y}$ and the noise has mean zero, the average fit $\bar{f}$ is simply the fit to the noiseless labels $f^*(x^{(i)})$, which gives the squared bias exactly; refitting across $200$ independent draws of the training noise estimates the variance at every test point:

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
idealized trade-off shown in [Figure: Training and test error against model complexity](#fig_capacity_vs_error) recurs across
classical statistics and machine learning: training error drops steadily with
complexity, while test error reaches its minimum at an intermediate sweet spot
(never dropping below $\sigma^2$).

![Training and test error against model complexity. To the left of the best complexity the model underfits and both errors are high; to the right it overfits, its training error falls below the noise level, and the generalization gap widens.](img/mdl-gen-capacity-error.svg)

<a id="fig_capacity_vs_error" name="fig_capacity_vs_error"></a>

#### Model Complexity <a id="model-complexity" name="model-complexity"></a>

As [Figure: Training and test error against model complexity](#fig_capacity_vs_error) summarizes schematically, increasing model complexity (capacity) reduces bias while increasing variance. The optimal generalization performance sits at the sweet spot where the sum of squared bias and variance reaches its minimum. In classical parametric models, complexity is governed by the number of parameters $p$ and the magnitude of the weights $\|\mathbf{w}\|$; in deep learning ([Section 4.5](09_chapter_multilayer-perceptrons.md#sec_generalization_deep)), we will see how regularization, architecture design, and dataset scale reshape this curve.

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
*bias*. A model is never "too complex" in isolation; it is only too complex *relative to the signal and data available to constrain it*. That scaling principle is one major reason deep learning surged once massive digital datasets became commonplace, though deep networks will add important twists to the classical curve in [Section 4.5](09_chapter_multilayer-perceptrons.md#sec_generalization_deep).

### Model Selection <a id="subsec_generalization-model-selection" name="subsec_generalization-model-selection"></a>

#### Validation Sets <a id="validation-sets" name="validation-sets"></a>

In our synthetic experiment we knew $f^*(x)$ and generated 1,000 test points at will. In a real problem, how should we choose hyperparameters, such as the polynomial degree $k$, the learning rate $\eta$, or the weight decay strength $\lambda$?

We can never choose hyperparameters by minimizing training error, because training error always favors the most complex, memorization-prone model ($k = 19$). Nor should we tune hyperparameters by repeatedly consulting the final *test set*, which would leak test-set noise into our design choices ([Section 3.5](08_chapter_linear-classification.md#chap_classification_generalization)). Instead, we partition our available data into three disjoint splits:

1. **Training set:** Used to fit the model parameters $(\mathbf{w}, b)$ for each candidate hyperparameter setting.
2. **Validation set:** Used to compare candidate hyperparameter settings and select the winner (*model selection*).
3. **Test set:** Held in a vault and evaluated *once* at the very end to report an unbiased estimate of the selected model's generalization error.

#### Cross-Validation <a id="cross-validation" name="cross-validation"></a>

When a dataset is small (say, $n = 20$ or $n = 100$ clinical records), carving off a fixed 20% validation set leaves too few examples to train on and too few to validate reliably. *$K$-fold cross-validation* ([Figure: In $K$-fold cross-validation ($K = 5$ shown), the dataset is…](#fig_kfold_cv)) makes every example do double duty. We partition the dataset randomly into $K$ equal-sized disjoint subsets (*folds*) $\mathcal{D}_1, \ldots, \mathcal{D}_K$ (typically $K = 5$ or $K = 10$). In round $i \in \{1, \ldots, K\}$, we train the model from scratch on the $K - 1$ folds $\mathcal{D} \setminus \mathcal{D}_i$ and evaluate its validation loss on the held-out fold $\mathcal{D}_i$. Averaging the $K$ held-out losses gives the $K$-fold cross-validation score, and once the winning hyperparameter is chosen, we retrain the model on all $n$ examples. (In the extreme case $K = n$, called *leave-one-out cross-validation*, each fold is a single data point; for linear least squares, a remarkable algebraic identity computes all $n$ leave-one-out residuals from a *single* fit without retraining $n$ times—see Exercise [Leave-one-out shortcut](#ex_generalization-leave-one-out-shortcut).)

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

Supervised learning minimizes empirical risk $R_{\textrm{emp}}[f]$ on a finite training sample while aiming for low population risk $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$ on unseen data. Because optimization chooses $\hat{f}$ specifically to fit the training set, $R_{\textrm{emp}}[\hat{f}]$ is optimistically biased downward whenever the model class is flexible enough to absorb label noise. Expected squared test error decomposes into squared bias, estimation variance, and irreducible noise $\sigma^2$: rigid models underfit with high bias, overly flexible models on small samples overfit with high variance, and collecting more training data shrinks variance as $1/n$ without reducing bias. Because training error always favors memorization and repeated queries contaminate the final test set, hyperparameters must be chosen on a held-out validation split or via $K$-fold cross-validation.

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
   $T_0, \ldots, T_{19}$ span the same functions but stay between $-1$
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
   labels $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$,
   whose noise terms are independent with mean zero and variance
   $\sigma^2$. The fitted predictions are
   $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ with
   $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Show that the expected training error is
       $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$.
       Hint: $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$,
       and the trace of $\mathbf{I} - \mathbf{H}$ is $n - p$.
    1. Draw fresh labels $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$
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
       generalization error $R(m) = R_\infty + c/m$ with $c > 0$. Each
       fold's model trains on $(K-1)n/K$ examples. Compute the bias of the
       $K$-fold estimate relative to $R(n)$, the error of the model trained
       on all $n$ examples. Express the bias as a fraction of
       $R(n) - R_\infty$ and evaluate this fraction for $K = 2$, $5$, $10$,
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
   $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Use the
   Sherman--Morrison identity ([Section 33.2](30_chapter_mdl-linear-algebra.md#sec_mdl-linear-maps))

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   with $\mathbf{u} = \mathbf{x}^{(i)}$ to show that

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   State what leave-one-out cross-validation then costs for least
   squares compared with a single fit.

[Discussions](https://d2l.discourse.group/t/97)

## Weight Decay <a id="sec_weight_decay" name="sec_weight_decay"></a>

In [Section 2.6](#sec_generalization_basics), we controlled model complexity in the bluntest way possible: by changing the discrete number of polynomial features $k + 1$. Yet discrete feature selection quickly hits a wall. In high-dimensional problems with hundreds or thousands of features, there are $2^d$ possible feature subsets, and worse still, we saw that when a polynomial overfits, its weights $w_j$ explode into the millions and beyond to cancel almost-collinear features against one another.

To see the core pathology in its simplest two-feature form, imagine predicting room temperature from two noisy thermometers placed side by side, $x_1$ and $x_2$, each reading the true temperature plus a tiny independent noise wiggle. Consider two linear models whose weights sum to $2$:

- **Model A** sets $\mathbf{w} = (1, 1)^\top$, averaging the two sensors and cutting the sensor noise variance in half.
- **Model B** sets $\mathbf{w} = (501, -499)^\top$. Whenever the two thermometers agree, $501 x_1 - 499 x_2 = 2 x_1$ gives the same average, yet any tiny discrepancy $x_1 - x_2$ between the two sensors gets amplified by $500$.

On a small training sample where $x_1 - x_2$ happened by chance to correlate slightly with the label noise, unregularized least squares will choose $(501, -499)^\top$ to shave a sliver off the training error, only to fail badly on new readings. How can we keep all $d$ features in the model while preventing the weights from blowing up along poorly determined directions?

The classic remedy, known as *ridge regression* or *Tikhonov regularization* in statistics (Hoerl & Kennard, 1970; Tikhonov, 1977) and *weight decay* in deep learning, adds a smooth penalty on the squared Euclidean norm $\|\mathbf{w}\|_2^2$ directly to the loss function. In this section, we derive weight decay from four complementary perspectives (penalized optimization, per-step multiplicative decay in SGD, Bayesian Gaussian priors, and spectral shrinkage along eigenvectors of $\mathbf{X}^\top\mathbf{X}$) and implement it both from scratch and concisely in all four frameworks.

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

Rather than restricting the number of features, we control a linear model's effective capacity by penalizing the squared $\ell_2$ norm of its weight vector $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$. Adding this penalty to the mean squared error loss $L(\mathbf{w}, b)$ with a nonnegative *regularization constant* $\lambda \geq 0$ yields the regularized objective:

$$L(\mathbf{w}, b) + \frac{\lambda}{2} \|\mathbf{w}\|_2^2.$$

<p align="right">(2.7.1)</p>

<a id="eq_wd-objective" name="eq_wd-objective"></a>

Once again, the factor of $\frac{1}{2}$ cancels the $2$ when we differentiate $\|\mathbf{w}\|_2^2$. Notice three basic properties of [Eq. 2.7.1](#eq_wd-objective):

1. **Trade-off via $\lambda$:** Setting $\lambda = 0$ recovers unregularized least squares; increasing $\lambda$ places a steeper tax on large weights, pulling $\mathbf{w}$ toward $\mathbf{0}$ (and driving $\mathbf{w} \to \mathbf{0}$ as $\lambda \to \infty$).
2. **Why we leave the bias $b$ unpenalized:** The bias $b$ simply shifts the average output level to match the mean of the target $y$; shrinking $b$ toward zero would bias every prediction toward zero if $y$ were measured in, say, Kelvin instead of Celsius, without reducing the model's sensitivity to input perturbations at all.
3. **Feature scaling matters:** Because $\sum_j w_j^2$ sums raw squared coefficients across coordinates, re-expressing one feature in millimeters instead of meters divides its weight $w_j$ by $1{,}000$ and cuts its penalty contribution by $10^6$. In practice, one standardizes features to comparable scales (zero mean, unit variance) before applying an isotropic $\|\mathbf{w}\|_2^2$ penalty.

Why penalize the squared $\ell_2$ norm? In our two-thermometer example, $(1, 1)^\top$ has $\|\mathbf{w}\|_2^2 = 2$, whereas $(501, -499)^\top$ has $\|\mathbf{w}\|_2^2 = 500{,}002$, so even a tiny $\lambda > 0$ strongly prefers averaging the two sensors over subtracting them.

#### Weight Decay in the Gradient Step <a id="weight-decay-in-the-gradient-step" name="weight-decay-in-the-gradient-step"></a>

How does the penalty $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ change our minibatch SGD update rule? Since $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$, the penalized gradient step is

$$\mathbf{w} \leftarrow \mathbf{w} - \eta \left(\frac{\partial L}{\partial \mathbf{w}} + \lambda \mathbf{w}\right) = (1 - \eta \lambda) \mathbf{w} - \eta \frac{\partial L}{\partial \mathbf{w}}.$$

<p align="right">(2.7.2)</p>

<a id="eq_wd-update" name="eq_wd-update"></a>

Look at the first term on the right: **before taking the usual data-driven gradient step $-\eta\,\partial L / \partial \mathbf{w}$, we multiply the weight vector by $(1 - \eta\lambda) < 1$, shrinking ("decaying") it slightly toward zero on every update.** That multiplicative shrinkage factor $(1 - \eta\lambda)$ is why deep learning practitioners call $\ell_2$ regularization *weight decay*. (For plain SGD, adding $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ to the loss and decaying weights by $(1 - \eta\lambda)$ are algebraically identical; for adaptive optimizers like Adam in [Chapter 9](15_chapter_optimization.md#chap_optimization), decoupling multiplicative weight decay into *AdamW* makes an important difference.)

#### The $\ell_1$ Penalty and Sparsity <a id="the-1-penalty-and-sparsity" name="the-1-penalty-and-sparsity"></a>

What if we replaced the squared $\ell_2$ norm $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$ with the $\ell_1$ norm $\|\mathbf{w}\|_1 = \sum_j |w_j|$, a method known in statistics as the *Lasso* (Tibshirani, 1996)? Comparing the geometry of their constraint sets ([Figure: Constraint geometry of $\ell_2$ ridge regression (left) vs](#fig_ridge_geometry)) reveals a striking difference. Minimizing the data loss $L(\mathbf{w})$ subject to $\|\mathbf{w}\|_2^2 \leq r^2$ searches inside a smooth round disk (or sphere in $\mathbb{R}^d$), where the elliptical loss contours almost always touch the boundary at a point where *every* coordinate $w_j$ is small but nonzero. Minimizing $L(\mathbf{w})$ subject to $\|\mathbf{w}\|_1 \leq r$, by contrast, searches inside a sharp-cornered diamond (cross-polytope) whose vertices lie directly on the coordinate axes. Elliptical loss contours frequently collide with one of those sharp corners first, setting many coordinates $w_j$ to *exact zero* and performing automatic feature selection (*sparsity*).

![Constraint geometry of $\ell_2$ ridge regression (left) vs. $\ell_1$ Lasso regression (right). Elliptical contours of the data loss $L(\mathbf{w})$ expanding from the unregularized minimum $\hat{\mathbf{w}}$ typically meet the smooth $\ell_2$ circle away from the axes (keeping both weights nonzero), whereas they often hit a sharp corner of the $\ell_1$ diamond right on an axis (setting $w_2 = 0$).](img/mdl-linreg-ridge-geometry.svg)

<a id="fig_ridge_geometry" name="fig_ridge_geometry"></a>

#### A Gaussian Prior on the Weights <a id="a-gaussian-prior-on-the-weights" name="a-gaussian-prior-on-the-weights"></a>

Just as maximum likelihood under Gaussian observation noise gave us the squared data loss in [Squared Loss and Gaussian Noise](#subsec_normal_distribution_and_squared_loss), Bayesian statistics gives weight decay an equally clean probabilistic interpretation. Suppose that before observing any data, we place an isotropic zero-mean Gaussian *prior distribution* on the weights, $w_j \sim \mathcal{N}(0, \tau^2)$ independently, so $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$, while the labels follow $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

By Bayes' theorem, the *posterior density* $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$ is maximized by minimizing its negative logarithm (*maximum a posteriori* or MAP estimation):

$$\frac{1}{2\sigma^2} \sum_{i=1}^n \left(y^{(i)} - \mathbf{w}^\top \mathbf{x}^{(i)} - b\right)^2 + \frac{1}{2\tau^2} \|\mathbf{w}\|_2^2.$$

Dividing through by $n / \sigma^2$ recovers our weight-decay objective [Eq. 2.7.1](#eq_wd-objective) with $\lambda = \sigma^2 / (n\tau^2)$. Notice how sensible that ratio is: stronger prior belief that weights are small (smaller $\tau^2$) or noisier observations (larger $\sigma^2$) calls for stronger regularization $\lambda$, whereas as the sample size $n \to \infty$, the penalty $\lambda = \sigma^2 / (n\tau^2) \to 0$ because abundant data eventually speak for themselves.

### Weight Decay from Scratch <a id="weight-decay-from-scratch" name="weight-decay-from-scratch"></a>

To see weight decay rescue a model with nearly as many weights as training examples, let us construct a high-dimensional synthetic regression problem where the dimension $d = 200$ comes close to the training sample size $n_{\textrm{train}} = 300$. Specifically, we draw inputs $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ and generate labels from

$$y = 0.05 + \sum_{j=1}^{200} 0.1\, x_j + \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1),$$

with $300$ training examples (in minibatches of 20) and $1{,}000$ validation examples, using `SyntheticRegressionData` from [Section 2.4](#sec_oo-design). The true weights $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ have coordinate scale $\tau = 0.1$, and the noise is substantial: its standard deviation $\sigma = 1$ is comparable to that of the noise-free signal, $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$. While 300 examples are technically enough to identify all 200 weights, we will soon see that many linear combinations of them are pinned down only weakly.

<a id="weight-decay-high-dimensional-linear-regression" name="weight-decay-high-dimensional-linear-regression"></a>

```python
tau, sigma, n = 0.1, 1.0, 300   # size of the weights, noise, examples
data = d2l.SyntheticRegressionData(w=d2l.ones(200) * tau, b=0.05,
                                   noise=sigma, num_train=n, num_val=1000,
                                   batch_size=20)
```

Before training anything, let us set two benchmarks for the validation loss.
For independent standard normal inputs $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ and noise $\epsilon \sim \mathcal{N}(0, \sigma^2)$, the expected loss at $(\mathbf{w}, b^*)$ equals $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ ([Section 2.3](#sec_linear_scratch)). A trivial constant model that ignores all 200 inputs and
predicts $b^*$ everywhere therefore incurs an expected loss of
$\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$,
while the oracle parameters $(\mathbf{w}^*, b^*)$ achieve
$\sigma^2/2 = 0.5$. Any learned model must land comfortably below 1.5 to
justify its 200 weights.

#### The Penalized Model <a id="the-penalized-model" name="the-penalized-model"></a>

We define `l2_penalty(w)` to return $\frac{1}{2}\|\mathbf{w}\|_2^2$:

<a id="weight-decay-defining-ell-2-norm-penalty" name="weight-decay-defining-ell-2-norm-penalty"></a>

```python
def l2_penalty(w):
    return d2l.reduce_sum(w**2) / 2
```

We subclass `LinearRegressionScratch` from [Section 2.4](#sec_oo-design) (our
object-oriented version of the scratch model in
[Section 2.3](#sec_linear_scratch)). Only `training_step` needs to change so that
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

Let us write `train_scratch(lambd, data)` to train `WeightDecayScratch` for 50 epochs at learning rate $\eta = 0.05$ (750 SGD steps) while plotting the training and validation curves, and to return the fitted model, the per-epoch validation losses, and the learned weight norm $\|\mathbf{w}\|_2$ (for comparison, the true weight vector $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ has $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$):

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
no better than (and sometimes worse than) the trivial constant $b^*$ at 1.5:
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
$\|\mathbf{w}^*\| \approx 1.4$. Even though the regularized weights are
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

Why does adding $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ improve validation error so dramatically instead of just scaling every weight down blindly? We can answer that question in closed form by looking at the exact minimizer of the ridge objective in the eigenbasis of the feature covariance matrix.

#### The Ridge Estimator <a id="the-ridge-estimator" name="the-ridge-estimator"></a>

Suppose the features and labels are centered so $b = 0$, and write the ridge objective [Eq. 2.7.1](#eq_wd-objective) in matrix form:

$$L_{\lambda}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2.$$

Setting the gradient $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$ gives the regularized normal equations:

$$
\begin{aligned}
\left(\frac{1}{n}\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I}\right) \hat{\mathbf{w}}_{\lambda} &= \frac{1}{n}\mathbf{X}^\top\mathbf{y}, \\
\hat{\mathbf{w}}_{\lambda} &= \left(\mathbf{X}^\top\mathbf{X} + n\lambda \mathbf{I}\right)^{-1}\mathbf{X}^\top\mathbf{y}.
\end{aligned}
$$

<p align="right">(2.7.3)</p>

<a id="eq_wd-ridge-normal" name="eq_wd-ridge-normal"></a>

Notice the immediate algebraic consequence: even when $\mathbf{X}^\top\mathbf{X}$ is singular (as it is whenever there are fewer examples than features: with $n = 20$ and $d = 200$, $\mathbf{X}^\top\mathbf{X}$ has 180 zero eigenvalues, exercise [More weights than examples](#ex_weight-decay-more-weights)), adding $n\lambda\mathbf{I}$ for any $\lambda > 0$ shifts every eigenvalue upward by $n\lambda > 0$, making $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ strictly positive definite and invertible.

#### Shrinkage Factors <a id="shrinkage-factors" name="shrinkage-factors"></a>

To see how [Eq. 2.7.3](#eq_wd-ridge-normal) acts along each direction in feature space, let $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ be the $d \times d$ sample second-moment (covariance) matrix of the features. Since $\mathbf{S}$ is symmetric and positive semidefinite ([Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra)), it admits an orthonormal eigendecomposition $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$ with eigenvalues $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ and orthonormal eigenvectors $\mathbf{v}_1, \ldots, \mathbf{v}_d$. Here $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ measures the empirical variance (spread) of the training inputs along direction $\mathbf{v}_j$.

In this eigenbasis, $\mathbf{S}$ acts on $\mathbf{v}_j$ by multiplying it by $\mu_j$, while $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ acts on $\mathbf{v}_j$ by dividing by $\mu_j + \lambda$. Whenever $\mu_j > 0$, comparing the ridge component $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ against the unregularized least-squares component $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$ yields

$$
\begin{aligned}
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= \frac{\mu_j}{\mu_j + \lambda}\, \left(\mathbf{v}_j^\top \hat{\mathbf{w}}_0\right), \\
\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda} &= 0 \quad \textrm{whenever } \mu_j = 0.
\end{aligned}
$$

Each eigendirection $\mathbf{v}_j$ is multiplied by its own *shrinkage factor* ([Figure: The ridge shrinkage factor $\mu / (\mu + \lambda)$ along an…](#fig_ridge_shrinkage)):

$$\frac{\mu_j}{\mu_j + \lambda} \in [0, 1).$$

![The ridge shrinkage factor $\mu / (\mu + \lambda)$ along an eigenvector with eigenvalue $\mu$, against the regularization constant $\lambda$ (log scale). A direction well determined by the data is kept nearly untouched while $\lambda \ll \mu$ and is strongly shrunk toward zero once $\lambda \gg \mu$; the factor is $\frac{1}{2}$ at $\lambda = \mu$ (dots). Directions with $\mu = 0$ are set to zero for every $\lambda > 0$ (dashed).](img/mdl-linreg-ridge-shrinkage.svg)

<a id="fig_ridge_shrinkage" name="fig_ridge_shrinkage"></a>

Here lies the secret of ridge regression: **weight decay is not uniform shrinkage; it is variance-adaptive directional filtering.**

- Along **well-determined directions** where the data vary richly ($\mu_j \gg \lambda$), the slope is tightly pinned down by observations, and the shrinkage factor $\mu_j / (\mu_j + \lambda) \approx 1$ leaves the least-squares estimate nearly untouched.
- Along **poorly determined directions** where the data barely vary ($\mu_j \ll \lambda$), such as the difference $x_1 - x_2$ between our two almost-identical thermometers, unregularized least squares divides noise by a tiny $\mu_j$ and blows up (with coefficient variance $\sigma^2 / (n \mu_j)$), whereas ridge regression multiplies by $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ and damps the noisy component.
- Along **unobserved null-space directions** ($\mu_j = 0$), ridge regression sets the weight component identically to $0$.

#### The Directions Our Data Determine <a id="the-directions-our-data-determine" name="the-directions-our-data-determine"></a>

Let us verify this spectral picture on our $d = 200$ dataset `data`. First, we compute the eigenvalues $\mu_j$ of $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ for the 300 training inputs (uncentered, which scarcely alters the spectrum) along with the shrinkage factors at $\lambda = \frac{1}{3}$. As in [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra), `eigh` returns the eigenvalues in ascending order with the eigenvectors as the columns of its second output. We also count how many eigenvalues fall below $\lambda$, marking the poorly determined directions where ridge removes more than half of the least-squares coordinate:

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
$\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$, and here
$\textrm{df}(\frac{1}{3}) \approx 127$: out of 200 raw weights, the
regularized model behaves as though it has roughly 127 effective parameters.

Just how much damage does a tiny eigenvalue inflict on least squares? Along
eigenvector $\mathbf{v}_j$, label noise injects
$\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ into
$\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$, a random
perturbation with standard deviation $\sigma\sqrt{\mu_j/n}$
(because $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$). Least squares divides
by $\mu_j$, which shifts its coordinate $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ by roughly
$\sigma/\sqrt{n\mu_j}$: about 0.06 when $\mu_j = 1$, but a whopping 0.3
when $\mu_j = 0.04$. Since the true coordinates are only around
$\|\mathbf{w}^*\|/\sqrt{200} = 0.1$ in magnitude, least squares along the
smallest-eigenvalue directions is swamped by noise. Meanwhile, validation
inputs are isotropic standard normal, so orthogonal invariance of $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ means that an error $c_j$ along
$\mathbf{v}_j$ inflates the expected validation loss by $c_j^2/2$,
regardless of $\mu_j$. Let us verify this directly by projecting the
parameter error $\mathbf{w} - \mathbf{w}^*$ of both trained models onto the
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
performs on the difference direction $x_1 - x_2$ of our two thermometers.

This spectral lens also solves the mystery we left hanging earlier: why did
the unpenalized run hit its lowest validation loss after just two or three
epochs? On the unpenalized loss, each gradient step contracts the gap
between the current coordinate along $\mathbf{v}_j$ and its least-squares
solution by a factor of $1 - \eta\mu_j$. After a single epoch of 15 steps at
$\eta = 0.05$, a large-eigenvalue direction ($\mu_j = 3.2$) has already
closed $1 - 0.84^{15} \approx 93\%$ of its gap, whereas a small-eigenvalue
direction ($\mu_j = 0.04$) has closed a mere $1 - 0.998^{15} \approx 3\%$.
After two epochs, gradient descent has essentially converged along the
well-determined directions while barely moving along the noisy ones—closely
mimicking the ridge estimator. The resemblance can be made quantitative.
Starting from weights near zero, $t$ steps build up the fraction
$1 - (1 - \eta\mu_j)^t$ of the least-squares coordinate along $\mathbf{v}_j$,
and this is close to the ridge factor $\mu_j/(\mu_j + \lambda)$ with
$\lambda \approx 1/(\eta t)$: both are nearly $1$ when $\mu_j \gg 1/(\eta t)$
and nearly $\eta t \mu_j$ when $\mu_j \ll 1/(\eta t)$. Our best stopping point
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
[Section 2.5](#sec_linear_concise), we initialize the weights from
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
[Section 2.5](#sec_linear_concise). However, the decay term $\lambda\mathbf{w}$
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

Adding a squared $\ell_2$ penalty $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ to the training objective (while leaving the bias $b$ unpenalized) keeps high-dimensional models from amplifying noise along nearly collinear feature combinations. In minibatch SGD, this penalty multiplies $\mathbf{w}$ by $(1 - \eta\lambda)$ before each gradient step—hence the name *weight decay*—and corresponds to maximum a posteriori estimation under an isotropic Gaussian prior $w_j \sim \mathcal{N}(0, \tau^2)$ with $\lambda = \sigma^2/(n\tau^2)$. Whereas the sharp corners of an $\ell_1$ penalty drive weights to exact zero, the smooth $\ell_2$ penalty acts as a directional filter in the eigenbasis of $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$: multiplying each least-squares component by $\mu_j/(\mu_j + \lambda)$ preserves directions well determined by the data ($\mu_j \gg \lambda$), strongly damps noisy directions ($\mu_j \ll \lambda$), and zeroes unobserved null-space directions ($\mu_j = 0$).

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **The $\ell_1$ update.** Replace the penalty
   $\frac{\lambda}{2}\|\mathbf{w}\|^2$ by $\lambda \sum_j |w_j|$.
    1. Derive the minibatch SGD update for $\mathbf{w}$, using the
       subgradient $\operatorname{sign}(w_j)$ of exercise
       [Laplace noise](#ex_linear-regression-laplace-noise) in place of the
       derivative of $|w_j|$.
    1. Compare the change that the penalty alone makes to $w_j$ in one step
       of this update with the change it makes in the update
       [Eq. 2.7.2](#eq_wd-update), once for large and once for small $|w_j|$.
    1. The update of (a) almost never sets $w_j$ exactly to zero. Split it
       into a gradient step on $L$ followed by the penalty step, and modify
       the penalty step so that it sets $w_j$ to zero whenever it would
       change the sign of $w_j$. Relate the result to the feature selection
       that lasso performs. The modified step is *soft-thresholding*, the
       proximal step of the $\ell_1$ norm
       ([Soft-Thresholding and the Proximal Operator](32_chapter_mdl-optimization.md#subsec_mdl-proximal-operators)).

1. <a id="ex_weight-decay-shrinkage-vs-penalty" name="ex_weight-decay-shrinkage-vs-penalty"></a>**Shrinkage versus penalty.** Weight decay can be applied by shrinking
   the weights before the gradient step or by adding
   $\frac{\lambda}{2}\|\mathbf{w}\|^2$ to the loss $L$.
    1. Show that the update
       $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ is
       identical to a gradient step on the penalized loss
       $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Suppose that the gradient is rescaled coordinate-wise by fixed
       constants $a_j > 0$ before the step. Shrinking and then stepping
       gives the first update below, and stepping on the penalized gradient
       gives the second:

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       Determine for which $a_j$ the two coincide, and the factor by which
       the second update shrinks $w_j$ in a step with
       $\partial_{w_j} L = 0$. Many optimizers used in deep learning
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
       top of $\sqrt{n\lambda}\,\mathbf{I}$, with the labels $\mathbf{y}$
       followed by $d$ zeros.

    Confirm that the two agree up to rounding errors, and explain why. Then
    compare the norm of the result with the norm that
    `train_scratch(lambd, data)` returned, and name the differences between
    the two procedures that could account for any gap.

    *Adapted from Hastie, Tibshirani, and Friedman,
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/),
    Exercise 3.12.*

1. [code] **The $\lambda$ sweep.** Train `WeightDecayScratch` on `data`
   for $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$.
    1. Plot the final validation loss and the norm of $\mathbf{w}$ against
       $\lambda$ on a logarithmic axis, with the values of
       `train_scratch(0, data)` as horizontal lines, and report the $\lambda$ with the smallest
       validation loss.
    1. Compute $\textrm{df}(\lambda)$ for the same values from the
       eigenvalues of [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage), and plot the
       validation loss against $\textrm{df}(\lambda)$. Compare the shape
       with [Figure: Training and test error against model complexity](#fig_capacity_vs_error).
    1. Is the value $\lambda = \frac{1}{3}$ that the prior suggests close
       to the best value of the sweep? Generate data with noise
       $\sigma = 0.5$ and with $\sigma = 2$, recompute the prior's
       $\lambda$ for each, and check whether it follows the best value of
       a sweep.

1. <a id="ex_weight-decay-early-stopping" name="ex_weight-decay-early-stopping"></a>[code] **Stopping early versus decay.** The unpenalized run of this
   section reaches its lowest validation loss after two or three epochs,
   about as low as the run with $\lambda = \frac{1}{3}$ ends.
    1. From weights near zero, gradient descent on the unpenalized loss
       multiplies the gap between the coordinate along $\mathbf{v}_j$ and
       its least-squares value by $1 - \eta\mu_j$ per step, so after $t$
       steps it has built up the fraction $1 - (1 - \eta\mu_j)^t$ of that
       coordinate. Plot this factor against $\mu_j$ for the eigenvalues of
       [Shrinkage Along Eigenvectors](#subsec_wd-shrinkage), with $t$ equal to one, two, and fifty
       epochs of 15 steps at $\eta = 0.05$, next to the ridge factor
       $\mu_j/(\mu_j + \lambda)$ at $\lambda = \frac{1}{3}$. Which $t$ comes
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
    1. Compare all four losses with that of a model that predicts $b^*$
       everywhere. What did weight decay achieve here, and what could no
       value of $\lambda$ achieve?

[Discussions](https://d2l.discourse.group/t/99)
