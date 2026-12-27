# Linear Classification — Part 2 of 2

Part 2 of 2 of [Linear Classification](08_chapter_linear-classification.md).

## Environment and Distribution Shift <a id="sec_environment-and-distribution-shift" name="sec_environment-and-distribution-shift"></a>

Every guarantee in [Section 3.5](08_chapter_linear-classification-01-softmax-regression.md#chap_classification_generalization) rested on one quiet assumption: that deployment data are drawn from the exact same distribution as our training and test sets. In the real world, that assumption breaks constantly. Scanners and cameras get upgraded, seasonal flu waves alter disease prevalence overnight, regional slang evolves, and worse yet, deploying a model can *itself* cause the population to change its behavior. Suppose a bank discovers in historical records that loan applicants wearing Oxfords repay more often than applicants in sneakers, and deploys a classifier that approves Oxfords and rejects sneakers; within weeks, every applicant shows up in Oxfords while the underlying default rate never budges—a textbook example of *Goodhart's law* (when a statistical correlate becomes a decision target, it ceases to be a valid correlate).

In this section, we study how to detect and correct distribution shift between a *source distribution* $p\_S(\mathbf{x}, y)$ (where we have labeled training data) and a *target distribution* $p\_T(\mathbf{x}, y)$ (where we observe only unlabeled deployment inputs $\mathbf{x}$). We organize the three canonical types of passive shift by which factor of the joint distribution remains invariant, derive and implement *importance-weighted covariate shift correction* and *confusion-matrix label shift correction*, and close with concept shift and feedback loops.

<a id="environment-and-distribution-shift-a-two-dimensional-example-1" name="environment-and-distribution-shift-a-two-dimensional-example-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Types of Distribution Shift <a id="types-of-distribution-shift" name="types-of-distribution-shift"></a>

Without *some* structural assumption connecting $p\_S(\mathbf{x}, y)$ and $p\_T(\mathbf{x}, y)$, adapting to an unlabeled target domain is mathematically impossible: if $p\_T(\mathbf{x}) = p\_S(\mathbf{x})$ stays identical while the labels of cats and dogs secretly swap overnight ($p\_T(y = \textrm{cat} \mid \mathbf{x}) = p\_S(y = \textrm{dog} \mid \mathbf{x})$​), no algorithm looking only at unlabeled target images can ever detect the swap.

Every joint distribution factors in two ways:

$$p(\mathbf{x}, y) = p(\mathbf{x})\\, p(y \mid \mathbf{x}) = p(y)\\, p(\mathbf{x} \mid y).$$

Holding one conditional factor invariant while the marginal drifts defines the three classic regimes of distribution shift (Figure: Three regimes of distribution shift for a 1D input $x$ and two…):

| Shift regime | What changes | What stays fixed | Natural causal setting |
|:--|:--|:--|:--|
| **Covariate shift** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | features $\mathbf{x}$ cause label $y$ |
| **Label shift** | $p(y)$ | $p(\mathbf{x} \mid y)$ | label $y$ causes features $\mathbf{x}$ |
| **Concept shift** | $p(y \mid \mathbf{x})$ | often $p(\mathbf{x})$ | label definition drifts over time or space |

![Three regimes of distribution shift for a 1D input $x$ and two classes (top: source $p\_S$; bottom: target $p\_T$; dotted line: optimal decision boundary). Covariate shift moves $p(x)$ while leaving $p(y \mid x)$ and the true boundary fixed; label shift changes the class priors $p(y)$ while keeping $p(x \mid y)$ fixed (shifting the Bayes boundary toward the rarer class); concept shift alters $p(y \mid x)$ directly.](img/mdl-clf-shift-types.svg)

<a id="fig_mdl-clf-shift-types" name="fig_mdl-clf-shift-types"></a>

#### Covariate Shift, Label Shift, and Concept Shift <a id="covariate-shift-label-shift-and-concept-shift" name="covariate-shift-label-shift-and-concept-shift"></a>

1. **Covariate shift ($p(y \mid \mathbf{x})$ invariant):** Natural whenever $\mathbf{x}$ causes $y$. Suppose we train a cat-versus-dog classifier on real photographs (Figure: Source training images for cat vs. dog classification: photographs…) and deploy it on cartoons (Figure: Target deployment images for cat vs. dog classification: cartoons…). A cartoon cat is still a cat ($p(y \mid \mathbf{x})$ is unchanged), but the marginal input distribution $p(\mathbf{x})$ has shifted into a new region of pixel space. Even though the true Bayes boundary has not moved, a misspecified or capacity-limited model fitted to source photos will focus its accuracy where $p\_S(\mathbf{x})$ is dense and can fail badly where $p\_T(\mathbf{x})$ lives.
2. **Label shift ($p(\mathbf{x} \mid y)$ invariant):** Natural whenever $y$ causes $\mathbf{x}$: for instance, diseases cause symptoms, so during a flu epidemic the prevalence $p(y)$ of influenza surges while the symptom distribution $p(\mathbf{x} \mid y)$ of a flu patient stays unchanged. By Bayes' theorem, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\\,p(y)$, so a shift in class priors shifts the optimal decision boundary. Correcting label shift requires estimating only $q$ class-prior ratios rather than a high-dimensional density ratio over $\mathbf{x}$.
3. **Concept shift ($p(y \mid \mathbf{x})$ changes):** The meaning of the label itself changes across geography or time, whether in regional names for soft drinks across U.S. counties (Figure: Geographic concept shift: the most common word for a sweetened…), evolving diagnostic criteria, or seasonal shopping intent.

![Source training images for cat vs. dog classification: photographs (illustrations: Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images).](img/cat-dog-train.png)

<a id="fig_cat-dog-train" name="fig_cat-dog-train"></a>

![Target deployment images for cat vs. dog classification: cartoons (illustrations: SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus).](img/cat-dog-test.png)

<a id="fig_cat-dog-test" name="fig_cat-dog-test"></a>

![Geographic concept shift: the most common word for a sweetened carbonated beverage ("pop", "soda", or "coke") across U.S. counties (CC-BY: Alan McConchie, PopVsSoda.com).](img/popvssoda.png)

<a id="fig_popvssoda" name="fig_popvssoda"></a>

### Covariate Shift Correction <a id="subsec_covariate-shift-correction" name="subsec_covariate-shift-correction"></a>

#### Importance Weights <a id="importance-weights" name="importance-weights"></a>

At deployment we want to minimize the *target risk* $R\_T[f] = \mathbb{E}\_{(\mathbf{x}, y) \sim p\_T}[l(f(\mathbf{x}), y)]$. Under covariate shift ($p\_T(y \mid \mathbf{x}) = p\_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$​), whenever the source support covers the target ($p\_S(\mathbf{x}) \gt  0$ wherever $p\_T(\mathbf{x}) \gt  0$), multiplying and dividing by $p\_S(\mathbf{x})$ rewrites the target risk as an expectation over the *source* distribution (Shimodaira, 2000):

$$
\begin{aligned}
R\_T[f] &= \sum\_{y} \int l(f(\mathbf{x}), y)\\, p(y \mid \mathbf{x})\\, p\_T(\mathbf{x}) \\;d\mathbf{x} \\
&= \sum\_{y} \int l(f(\mathbf{x}), y)\\, p(y \mid \mathbf{x})\\, p\_S(\mathbf{x})\\, \frac{p\_T(\mathbf{x})}{p\_S(\mathbf{x})} \\;d\mathbf{x} \\
&= \mathbb{E}\_{(\mathbf{x}, y) \sim p\_S}\left[\beta(\mathbf{x})\\, l(f(\mathbf{x}), y)\right],
\end{aligned}
$$

<p align="right">(3.6.1)</p>

<a id="eq_covariate-shift-identity" name="eq_covariate-shift-identity"></a>

where $\beta(\mathbf{x}) = p\_T(\mathbf{x}) / p\_S(\mathbf{x})$ is the *importance weight* of input $\mathbf{x}$. Approximating [Eq. 3.6.1](#eq_covariate-shift-identity) on our $n$ labeled source examples gives *weighted empirical risk minimization*:

$$
\begin{aligned}
\mathop{\mathrm{minimize}}\_f \\; &\frac{1}{n} \sum\_{i=1}^n \beta\_i\\, l(f(\mathbf{x}^{(i)}), y^{(i)}), \\
\textrm{where } &\beta\_i = \frac{p\_T(\mathbf{x}^{(i)})}{p\_S(\mathbf{x}^{(i)})}.
\end{aligned}
$$

<p align="right">(3.6.2)</p>

<a id="eq_weighted-empirical-risk-min" name="eq_weighted-empirical-risk-min"></a>

Notice why *support overlap* ($p\_S(\mathbf{x}) \gt  0$ wherever $p\_T(\mathbf{x}) \gt  0$) is non-negotiable: if a medical startup collects diseased blood samples from elderly patients and healthy control samples exclusively from 20-year-old university students, no reweighting can ever manufacture healthy elderly controls where $p\_S(\mathbf{x}) = 0$. Even when support overlaps, extreme right-tail ratios (Figure: Source density $p\_S = \mathcal{N}(0, 1)$, shifted target density…) can cause a handful of points to dominate the sum, collapsing the *effective sample size* $n\_{\textrm{eff}} = (\sum\_i \beta\_i)^2 / \sum\_i \beta\_i^2$; clipping weights at a cap $\min(\beta\_i, c)$ trades a sliver of bias for a much larger $n\_{\textrm{eff}}$.

![Source density $p\_S = \mathcal{N}(0, 1)$, shifted target density $p\_T = \mathcal{N}(2, 1)$ (top), and the resulting importance weight $\beta(x\_1) = p\_T(x\_1)/p\_S(x\_1) = e^{2x\_1 - 2}$ on a log scale with clipping threshold $c = 5$ (bottom).](img/mdl-clf-density-ratio.svg)

<a id="fig_mdl-clf-density-ratio" name="fig_mdl-clf-density-ratio"></a>

#### Estimating Weights with a Domain Classifier <a id="estimating-weights-with-a-domain-classifier" name="estimating-weights-with-a-domain-classifier"></a>

How can we estimate $\beta(\mathbf{x}) = p\_T(\mathbf{x}) / p\_S(\mathbf{x})$ without estimating high-dimensional densities $p\_S$ and $p\_T$ separately? Pool the $n$ source inputs (assigned domain label $z = 0$) with $m$ unlabeled target inputs (assigned domain label $z = 1$) and train a binary logistic regression *domain classifier* $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ with logit $h(\mathbf{x})$. By Bayes' theorem,

$$
\begin{aligned}
\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} &= \frac{m}{n}\\,\frac{p\_T(\mathbf{x})}{p\_S(\mathbf{x})} = \exp(h(\mathbf{x})), \\
\textrm{so} \quad \beta(\mathbf{x}) &= \frac{n}{m}\exp(h(\mathbf{x})).
\end{aligned}
$$

Dropping the constant factor $n/m$ (which scales the objective without moving its minimizer), we simply weight each source example by $\beta\_i = \exp(h(\mathbf{x}^{(i)}))$ (or $\min(\exp(h(\mathbf{x}^{(i)})), c)$​).

The domain classifier has a second use: it tells us whether there is any shift to correct. If $p\_T(\mathbf{x}) = p\_S(\mathbf{x})$, nothing separates source inputs from target inputs, and on pooled inputs that it was not trained on the domain classifier stays at chance ($1/2$ when $n = m$). An accuracy clearly above chance is therefore evidence that the inputs have shifted. This check is known as a *classifier two-sample test* (Lopez-Paz & Oquab, 2017). Label shift has an even cheaper check: run the deployed classifier on the unlabeled target inputs and compare how often it predicts each class with the same frequencies on source validation data. A deployed system should watch both numbers, since a shift has to be noticed before it can be corrected.

#### A Two-Dimensional Example <a id="a-two-dimensional-example" name="a-two-dimensional-example"></a>

Let us watch domain-classifier reweighting rescue a linear classifier on a 2D problem where $p\_S = \mathcal{N}(\mathbf{0}, \mathbf{I}\_2)$, $p\_T = \mathcal{N}((2, 0)^\top, \mathbf{I}\_2)$, and the true label is $y = \mathbf{1}(x\_2 \gt  \frac{1}{2}x\_1^2 - 1)$. Because the true parabolic boundary curves upward, the best linear boundary near $(0, 0)$ is nearly horizontal and fails miserably near $(2, 0)$. We generate $n = 1{,}000$ source and $1{,}000$ target points, fit the logistic domain classifier $h(\mathbf{x})$ to estimate $\beta\_i = \exp(h(\mathbf{x}^{(i)}))$, and compare unweighted, importance-weighted, and clipped ($c = 5$) logistic regression:

<a id="environment-and-distribution-shift-covariate-shift-correction-1" name="environment-and-distribution-shift-covariate-shift-correction-1"></a>

```python
rng = np.random.default_rng()
n = 1000
X_src = rng.normal(0, 1, (n, 2))            # source p_S: centered at (0, 0)
X_tgt = rng.normal(0, 1, (n, 2)) + [2, 0]   # target p_T: centered at (2, 0)
label = lambda X: (X[:, 1] > 0.5 * X[:, 0]**2 - 1).astype(float)
y_src, y_tgt = label(X_src), label(X_tgt)   # one labeling rule for both
```

Our sole learning primitive is weighted logistic regression trained by
gradient descent. By [The Gradient](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax_and_derivatives), the
cross-entropy gradient with respect to the logit is the residual
$\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$, so weighting example $i$ by
$\beta\_i$ simply multiplies its residual by $\beta\_i$.

<a id="environment-and-distribution-shift-a-two-dimensional-example-2" name="environment-and-distribution-shift-a-two-dimensional-example-2"></a>

```python
def fit_logreg(X, y, weights=None, lr=0.1, steps=2000):
    """Logistic regression by gradient descent on the weighted mean loss."""
    w, b = np.zeros(X.shape[1]), 0.0
    v = np.ones(len(y)) if weights is None else weights / weights.mean()
    for _ in range(steps):
        r = v * (1 / (1 + np.exp(-(X @ w + b))) - y)   # weighted error
        w -= lr * X.T @ r / len(y)
        b -= lr * r.mean()
    return w, b
```

First, we pool `X_src` (domain label $z = 0$) and `X_tgt` ($z = 1$) to train our domain classifier `(w_h, b_h)` via `fit_logreg`, compare the learned logit $h(\mathbf{x})$ against the analytical Gaussian log-ratio $2x\_1 - 2$, and inspect the resulting source importance weights `beta` and their effective sample size `ess`. The last lines draw fresh source and target inputs and measure how often the domain classifier tells them apart:

<a id="environment-and-distribution-shift-covariate-shift-correction-2" name="environment-and-distribution-shift-covariate-shift-correction-2"></a>

```python
z = np.concatenate([np.zeros(n), np.ones(n)])      # domain label: 1 = target
w_h, b_h = fit_logreg(np.concatenate([X_src, X_tgt]), z)
beta = np.exp(X_src @ w_h + b_h)                   # weights of source examples
ess = lambda v: v.sum()**2 / (v**2).sum()          # effective sample size
print(f'learned h(x) = {w_h[0]:.2f} x1 {w_h[1]:+.2f} x2 {b_h:+.2f}'
      f'   (true log-ratio: 2 x1 - 2)')
print(f'largest weight: {beta.max():.0f}; effective sample size: '
      f'{ess(beta):.0f} of {n}, {ess(np.minimum(beta, 5)):.0f} if clipped at 5')
X_out = np.concatenate([rng.normal(0, 1, (n, 2)),          # fresh source and
                        rng.normal(0, 1, (n, 2)) + [2, 0]])  # target inputs
print(f'domain classifier accuracy on held-out inputs: '
      f'{((X_out @ w_h + b_h > 0) == (z == 1)).mean():.2f} (chance: 0.50)')
```

On fresh inputs the domain classifier separates source from target with an accuracy of about $0.84$, against $0.50$ by chance, so this shift is easy to detect. No classifier can do better here: the two Gaussians differ only in the mean of $x\_1$, the best rule is $x\_1 \gt  1$, and it is right with probability $\Phi(1) \approx 0.84$, where $\Phi$ is the standard normal distribution function.

Next, we train `fit_logreg` on the labeled source data `(X_src, y_src)` under three weighting schemes (`'unweighted'`, raw importance weights `'weighted'`, and clipped weights `'clipped'` at $5$) and evaluate each classifier's accuracy on `X_tgt` and `X_src`:

<a id="environment-and-distribution-shift-covariate-shift-correction-3" name="environment-and-distribution-shift-covariate-shift-correction-3"></a>

```python
acc = lambda wb, X, y: ((X @ wb[0] + wb[1] > 0) == (y == 1)).mean()
models = {name: fit_logreg(X_src, y_src, v) for name, v in [
    ('unweighted', None), ('weighted', beta), ('clipped', np.minimum(beta, 5))]}
for name, wb in models.items():
    print(f'{name:10s}  target accuracy {acc(wb, X_tgt, y_tgt):.3f}'
          f'   source accuracy {acc(wb, X_src, y_src):.3f}')
print(f'always predicting the most common target class: '
      f'{max(y_tgt.mean(), 1 - y_tgt.mean()):.3f}')
```

To visualize why reweighting helps so dramatically, we plot the target and source point clouds (scaling each source marker's area by `beta`) together with the true parabolic curve $x\_2 = \frac{1}{2}x\_1^2 - 1$ and the `'unweighted'` and `'weighted'` linear decision boundaries:

<a id="environment-and-distribution-shift-a-two-dimensional-example-3" name="environment-and-distribution-shift-a-two-dimensional-example-3"></a>

```python
x1 = np.linspace(-2.5, 4.5, 50)
d2l.set_figsize((4.5, 3.5))
d2l.plt.scatter(*X_tgt.T, s=2, c='C1', label='target')
d2l.plt.scatter(*X_src.T, s=np.clip(beta, 0.2, 20), c='C0',
                label=r'source, area $\propto \beta$')
d2l.plt.plot(x1, 0.5 * x1**2 - 1, 'k--', label='true boundary')
for name, fmt in [('unweighted', 'C2'), ('weighted', 'C3')]:
    (w1, w2), b = models[name]
    d2l.plt.plot(x1, -(w1 * x1 + b) / w2, fmt, label=name)
d2l.plt.xlabel('$x_1$'), d2l.plt.ylabel('$x_2$'), d2l.plt.ylim(-3, 5)
d2l.plt.legend();
```

Look at the result: on the shifted target cloud, unweighted training scores only $\sim 50\\%$– $60\\%$ (worse than always guessing the majority class at $\sim 70\\%$), whereas importance reweighting tilts the linear decision boundary along the right arm of the parabola and boosts target accuracy to $\sim 95\\%$ using *zero* target labels.

It would be wrong to conclude that we should always reweight under covariate shift. Reweighting helped here because a line cannot follow a parabola: the model is misspecified and has to choose where to be accurate. A model flexible enough to fit $p(y \mid \mathbf{x})$ wherever the source has data gains nothing, since the weighted and the unweighted objective then share the same minimizer (Shimodaira, 2000). Deep networks are close to this regime. Once they are trained to a low training loss, the effect of importance weights fades (Byrd & Lipton, 2019), and on the WILDS collection of real-world shifts, methods designed for distribution shift rarely beat plain empirical risk minimization (Koh et al., 2021). In practice, covariate shift is handled mostly by training on broader data and by fine-tuning on a few labeled target examples.

### Label Shift Correction <a id="subsec_label-shift-correction" name="subsec_label-shift-correction"></a>

Under label shift ($p\_T(\mathbf{x} \mid y) = p\_S(\mathbf{x} \mid y)$ while class proportions $p\_T(y) \neq p\_S(y)$ shift), the exact same importance-weighting identity weights each source example of class $y$ by the class-prior ratio $\beta(y) = p\_T(y) / p\_S(y)$. Since $p\_S(y)$ is known from the training labels, the only challenge is estimating the target class proportions $\mathbf{p}\_T \in \mathbb{R}^q$ from *unlabeled* target data.

#### Estimating Target Proportions via the Confusion Matrix <a id="estimating-target-proportions-via-the-confusion-matrix" name="estimating-target-proportions-via-the-confusion-matrix"></a>

Let $\mathbf{C} \in \mathbb{R}^{q \times q}$ be our source classifier's column-normalized confusion matrix from [Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch), with entries $C\_{ij} = P\_S(\hat{c} = i \mid y = j)$ estimated on labeled source validation data. Because $\hat{c}$ is a function of $\mathbf{x}$ alone and $p(\mathbf{x} \mid y)$ is invariant under label shift, $P\_T(\hat{c} = i \mid y = j) = C\_{ij}$ holds on the target domain as well. By the law of total probability, the vector $\boldsymbol{\mu} \in \mathbb{R}^q$ of predicted class frequencies on the unlabeled target inputs satisfies (Saerens et al., 2002; Lipton et al., 2018)

$$
\begin{aligned}
\mu\_i &= \sum\_{j=1}^q P(\hat{c} = i \mid y = j)\\, p\_T(y = j) = \sum\_{j=1}^q C\_{ij}\\, p\_T(y = j), \\
\textrm{or} \quad \mathbf{C}\\, \mathbf{p}\_T &= \boldsymbol{\mu}.
\end{aligned}
$$

<p align="right">(3.6.3)</p>

<a id="eq_label-shift-system" name="eq_label-shift-system"></a>

Whenever $\mathbf{C}$ is invertible (which is guaranteed if the classifier gets more than half of each class right, $C\_{jj} \gt  1/2$; see Exercise [The label shift system](#ex_environment-and-distribution-shift-label-shift-system)), solving the $q \times q$ linear system $\hat{\mathbf{p}}\_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recovers the unknown target class proportions without a single target label. Furthermore, if the source classifier's probabilities approximate the source posterior $p\_S(y \mid \mathbf{x})$ (a stronger requirement than the top-class calibration of [Section 3.4](08_chapter_linear-classification-01-softmax-regression.md#sec_classification)), Bayes' rule adapts its predictions to the target domain immediately, without retraining, by adding the log-prior shift $\log(\hat{p}\_T(y) / p\_S(y))$ to each class's logit.

Let us test confusion-matrix inversion and Bayes logit adjustment on Fashion-MNIST. We first train `d2l.SoftmaxRegression` on the balanced training split and collect its validation logits `O`, labels `y`, and predicted classes `pred = O.argmax(axis=1)`:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist" name="environment-and-distribution-shift-label-shift-on-fashion-mnist"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
pred = O.argmax(axis=1)
```

Next, we randomly partition the $10{,}000$ validation examples into a $5{,}000$-image source validation set `src` (used to estimate the column-normalized $10 \times 10$ confusion matrix `C`) and a target pool `pool` from which we draw a skewed target set `tgt` where $50\\%$ of all garments are shirts ($400$ shirts and $45$ of each other class), then solve `p_hat = np.linalg.solve(C, mu)` from the unlabeled target prediction frequencies `mu`:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist-2" name="environment-and-distribution-shift-label-shift-on-fashion-mnist-2"></a>

```python
perm = rng.permutation(len(y))
src, pool = perm[:5000], perm[5000:]  # Source validation set; target pool
C = np.zeros((10, 10))
np.add.at(C, (pred[src], y[src]), 1)  # The confusion matrix of the source
C /= C.sum(axis=0, keepdims=True)     # Each column sums to 1
counts = np.full(10, 45)
counts[6] = 400                       # Half of the target images are shirts
p_T = counts / counts.sum()
tgt = np.concatenate([rng.choice(pool[y[pool] == j], counts[j], replace=False)
                      for j in range(10)])
mu = np.bincount(pred[tgt], minlength=10) / len(tgt)  # Needs no labels
p_hat = np.linalg.solve(C, mu)
for j, name in enumerate(data.text_labels(range(10))):
    print(f'{name:10s} true {p_T[j]:.2f}, predicted {mu[j]:.3f}, '
          f'estimated {p_hat[j]:.3f}')
```

Finally, we adapt the classifier's predictions to the estimated target distribution by adding the log-prior shift `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` to the target logits `O[tgt]` and comparing target accuracy before and after adjustment:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist-3" name="environment-and-distribution-shift-label-shift-on-fashion-mnist-3"></a>

```python
log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)  # log p_T(y) - log p_S(y)
accuracy = lambda O: (O.argmax(axis=1) == y[tgt]).mean()
print(f'target accuracy: {accuracy(O[tgt]):.3f} as trained, '
      f'{accuracy(O[tgt] + log_w):.3f} adapted to the estimated proportions')
```

Even though the raw classifier predicts "shirt" on only $\sim 20\\%$– $40\\%$ of the target images (spilling the rest into look-alike tops), $\mathbf{C}^{-1}\boldsymbol{\mu}$ unscrambles that confusion to recover a shirt proportion near the true $0.50$ (typically within a few hundredths, occasionally off by almost a tenth), and adding $\log(\hat{\mathbf{p}}\_T / 0.1)$ to the logits lifts target accuracy by roughly 5 to 15 percentage points with zero target labels and zero gradient steps.

### Concept Shift and Feedback <a id="concept-shift-and-feedback" name="concept-shift-and-feedback"></a>

When *concept shift* alters $p(y \mid \mathbf{x})$ itself, historical labels are outdated and no importance reweighting of old data can teach the new labeling rule; continuous monitoring on a trickle of freshly labeled examples and periodic fine-tuning or retraining are essential.

Even more care is needed when a model's predictions trigger *actions that reshape future training data* (*performative prediction* and *feedback loops*). In predictive policing (Figure: A runaway feedback loop in predictive policing: model predictions…), dispatching extra patrols to neighborhoods with high predicted crime causes more incidents to be recorded there; feeding those biased arrest records back into the next training round reinforces the forecast in a runaway loop. Breaking or auditing such loops requires randomized exploration or independent data collection, crossing from passive supervised learning into *reinforcement learning* ([Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning)).

![A runaway feedback loop in predictive policing: model predictions steer patrol allocation, patrol presence determines where incidents are observed, and logged incidents become the next training dataset.](img/mdl-clf-feedback-loop.svg)

<a id="fig_mdl-clf-feedback-loop" name="fig_mdl-clf-feedback-loop"></a>

### Summary <a id="summary-6" name="summary-6"></a>

Adapting to an unlabeled deployment environment is impossible without a structural invariance connecting source $p\_S(\mathbf{x}, y)$ and target $p\_T(\mathbf{x}, y)$, factored either as covariate shift ($p(y \mid \mathbf{x})$ fixed while $p(\mathbf{x})$ drifts), label shift ($p(\mathbf{x} \mid y)$ fixed while $p(y)$ drifts), or concept shift ($p(y \mid \mathbf{x})$ drifts). Under covariate shift with overlapping support, weighting source losses by $\beta(\mathbf{x}) = p\_T(\mathbf{x})/p\_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$—estimated by a logistic domain classifier separating source from unlabeled target inputs—aligns misspecified models with the target risk. Under label shift, inverting the source confusion matrix via $\hat{\mathbf{p}}\_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recovers target class proportions from unlabeled target predictions and adapts calibrated logits directly by adding $\log(\hat{\mathbf{p}}\_T/\mathbf{p}\_S)$. When concept shift or decision-driven feedback loops alter the environment itself, passive reweighting is not enough: deployed systems need fresh target labels and independent exploration.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Missing support.** Suppose that $p\_S(\mathbf{x}) = 0$ on a region
   $\mathcal{A}$ of inputs that has probability $\pi \gt  0$ under the target,
   and that $p\_S(\mathbf{x}) \gt  0$ everywhere else. Define
   $\beta(\mathbf{x}) = p\_T(\mathbf{x})/p\_S(\mathbf{x})$ outside
   $\mathcal{A}$.
    1. Show that the weighted source risk
       $\mathbb{E}\_{(\mathbf{x}, y) \sim p\_S}[\beta(\mathbf{x})\\, l(f(\mathbf{x}), y)]$
       equals the target risk with the contribution of $\mathcal{A}$
       removed. Write the missing term as $\pi$ times a conditional
       expectation.
    1. Explain why no choice of weights on source examples can recover the
       missing term. Construct two models that agree outside
       $\mathcal{A}$ and have the same weighted source risk but different
       target risks.

1. <a id="ex_environment-and-distribution-shift-when-reweighting-fails" name="ex_environment-and-distribution-shift-when-reweighting-fails"></a>[code] **When reweighting fails.** The code of
   [Covariate Shift Correction](#subsec_covariate-shift-correction) (`fit_logreg`, `X_src`,
   `X_tgt`, `label`) places the target mean at $(2, 0)$. Sweep the target
   mean over $(s, 0)$ for $s \in \\{0, 0.5, 1, 2, 3, 4, 6\\}$, keeping
   $n = 1000$ and the labeling rule fixed.
    1. For each $s$, report the accuracy of the domain classifier $h$ on
       held-out pooled data, and interpret its growth with $s$ in terms of
       how detectable the shift is.
    1. For each $s$, record the target accuracy of the unweighted,
       weighted, and clipped ($c = 5$) models, and of always predicting the
       most common target class. Explain why target accuracy alone cannot
       show whether reweighting worked at large $s$.

1. <a id="ex_environment-and-distribution-shift-label-shift-system" name="ex_environment-and-distribution-shift-label-shift-system"></a>**The label shift system.** Let $\mathbf{C}$ be the column-normalized
   confusion matrix of [Eq. 3.6.3](#eq_label-shift-system).
    1. Show that $\mathbf{C}$ is invertible whenever $C\_{jj} \gt  \frac{1}{2}$
       for every class $j$. Hint: suppose that $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$
       for some $\mathbf{v} \neq \mathbf{0}$, look at the column $j$ for
       which $|v\_j|$ is largest, and use that the column sums to 1.
    1. Give an example of a classifier for which $\mathbf{C}$ is singular,
       and describe what $\boldsymbol{\mu}$ can still reveal about
       $\mathbf{p}\_T$ in that case.
    1. For two classes, show that an error $\delta$ in the fraction
       $\mu\_1$ of positive predictions changes the estimated fraction of
       positives by $\delta/(C\_{11} - C\_{10})$. Using the standard error
       $\sqrt{\mu\_1 (1 - \mu\_1)/m}$ of a fraction estimated from $m$ target
       inputs, find how many target inputs the screening example needs for
       a standard error of 0.01 in the estimated fraction of sick patients.
       Repeat for a weaker test with $C\_{11} = 0.6$ and $C\_{10} = 0.4$ on
       the same population.

1. <a id="ex_environment-and-distribution-shift-learned-true-weights" name="ex_environment-and-distribution-shift-learned-true-weights"></a>[code] **Learned versus true weights.** ● Reuse the sweep of exercise
   [When reweighting fails](#ex_environment-and-distribution-shift-when-reweighting-fails)
   over target means $(s, 0)$.
    1. Derive the true log-ratio $\log(p\_T(\mathbf{x})/p\_S(\mathbf{x}))$ as
       a function of $s$, and compare it with the learned $h$ at each $s$.
       Explain how the domain classifier can reach high accuracy at large
       $s$ while $h$ is far from the true log-ratio.
    1. Show that under the source the true weights satisfy
       $\mathbb{E}[\beta(\mathbf{x})] = 1$ and $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$, so
       that for large $n$ their effective sample size is about
       $n e^{-s^2}$. Evaluate this for $n = 1000$ and $s = 1, 2, 3$.
    1. For each $s$, compute the effective sample size of the true weights
       and of the learned weights on the actual source sample. Explain why
       at $s = 2$ the sample value is usually much larger than
       $1000\\, e^{-4} \approx 18$, and what this means for judging the
       reliability of a reweighted fit from the sample alone. Does clipping
       at $c = 5$ repair the shortage?

1. **Shift assumptions from unlabeled data.** ● In a binary source domain,
   $p\_S(y = 1) = p\_S(y = 0) = \frac{1}{2}$, and the scalar input satisfies
   $x \mid y = 1 \sim \mathcal{N}(1, 1)$ and
   $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. Hence
   $p\_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. Unlabeled target inputs follow
   the mixture

   $\displaystyle p\_T(x) = 0.8\\, \mathcal{N}(x; 1, 1) + 0.2\\, \mathcal{N}(x; -1, 1).$

    1. Assume label shift. Give $p\_T(y = 1)$ and the threshold on $x$ of
       the Bayes-optimal target classifier.
    1. Assume instead covariate shift with the same $p\_T(x)$. Compute
       $p\_T(y = 1)$ numerically and give the Bayes-optimal threshold.
    1. Use your results to explain why no statistic of the unlabeled
       target sample can decide which of the two corrections of this
       section applies.

[Discussions](https://d2l.discourse.group/t/105)
