# Multilayer Perceptrons — Part 2 of 2

Part 2 of 2 of [Multilayer Perceptrons](09_chapter_multilayer-perceptrons.md).

## Generalization in Deep Learning <a id="sec_generalization_deep" name="sec_generalization_deep"></a>

In [Section 2.6](07_chapter_linear-regression-02-generalization.md#sec_generalization_basics), a degree-19 polynomial with $20$ parameters interpolated $20$ noisy data points and blew up on test data. By that classical intuition, our Fashion-MNIST MLP in [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), with $203{,}530$ parameters for $60{,}000$ training images ($3.4$ parameters per image), ought to overfit severely, especially if trained until it interpolates every single training image. Yet it reached $\sim 87\\%$ accuracy on unseen images. And as we will see below, the same architecture given only $1{,}000$ training images and driven to $100\\%$ training accuracy still classifies about $80\\%$ of unseen images correctly.

Understanding why heavily overparameterized networks generalize is one of the central open problems of modern machine learning. In this section, we combine controlled experiments with exact results on tractable models to uncover four key pieces of the puzzle:

1. **Random-label memorization:** Standard MLPs easily reach $100\\%$ training accuracy on completely random labels (Zhang, 2021), proving that classical distribution-free capacity bounds (like VC dimension) cannot explain their generalization on real labels.
2. **Double descent:** Sweeping model width past the interpolation threshold $h = n$ reveals a spike in test error at $h = n$ (where the feature matrix is nearly singular) followed by a *second descent* as extra parameters allow smaller-norm interpolators (Belkin et al., 2019).
3. **Implicit bias of gradient descent:** Among infinitely many zero-loss solutions, gradient descent automatically selects the minimum-norm interpolator under squared loss and the maximum-margin separator under logistic loss (Soudry et al., 2018).
4. **Clean-first learning and early stopping:** On noisy datasets, gradient descent fits clean structured patterns long before memorizing corrupted labels (Arpit et al., 2017), making *early stopping* a potent regularizer.

<a id="generalization-deep-fitting-random-labels-1" name="generalization-deep-fitting-random-labels-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Memorization and Capacity <a id="memorization-and-capacity" name="memorization-and-capacity"></a>

#### Random Labels <a id="subsec_random_labels" name="subsec_random_labels"></a>

To test raw memorization capacity following Zhang (2021), we draw $2{,}000$ Fashion-MNIST training images ($1{,}000$ for training, $1{,}000$ for validation) and $2{,}000$ test images, define `ArrayData` and `Tracker` helpers along with a He-initialized 256-unit `MLP`, and train for 200 epochs once on the true labels (`fraction=0`) and once on completely random labels (`fraction=1`):

<a id="generalization-deep-fitting-random-labels-2" name="generalization-deep-fitting-random-labels-2"></a>

```python
data = d2l.FashionMNIST(batch_size=2000)
X, y = next(iter(data.train_dataloader()))          # 2,000 random images
X_test, y_test = next(iter(data.val_dataloader()))  # the first 2,000
X, y, X_test, y_test = (d2l.numpy(a) for a in (X, y, X_test, y_test))
X, X_test = X.reshape(2000, -1), X_test.reshape(2000, -1)
X_train, y_train, X_val, y_val = X[:1000], y[:1000], X[1000:], y[1000:]
```

Two lightweight helpers streamline the experiments ahead: `ArrayData` wraps
NumPy arrays into shuffled minibatches, and `Tracker` subclasses `Trainer`
to log epoch-by-epoch accuracy across an arbitrary dictionary of named
datasets.

<a id="generalization-deep-fitting-random-labels-3" name="generalization-deep-fitting-random-labels-3"></a>

```python
class ArrayData(d2l.DataModule):  #@save
    """Minibatches of the arrays X and y; training batches are shuffled."""
    def __init__(self, X, y, batch_size=64):
        super().__init__()
        self.save_hyperparameters()

    def get_dataloader(self, train):
        return self.get_tensorloader(
            (d2l.tensor(self.X), d2l.tensor(self.y)), train)

class Tracker(d2l.Trainer):  #@save
    """A Trainer that records the accuracy on named datasets every epoch."""
    def __init__(self, max_epochs, datasets):
        super().__init__(max_epochs, num_gpus=1)
        self.datasets = datasets
        self.accuracy = {name: [] for name in datasets}
        self.board.display = False  # We plot the accuracies ourselves

    def validate(self):
        for name, dataset in self.datasets.items():
            self.val_dataloader = dataset.val_dataloader()
            self.accuracy[name].append(super().validate()['acc'])
        return {}
```

Our model is the same 256-unit ReLU MLP from
[Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), upgraded with He initialization
([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)) in place of `std=0.01` so training takes off
immediately from epoch 1 (with zero biases and pre-flattened inputs).

<a id="generalization-deep-fitting-random-labels-4" name="generalization-deep-fitting-random-labels-4"></a>

```python
class MLP(d2l.Classifier):
    def __init__(self, num_hiddens, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(10))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

Now we define `corrupt(y, fraction, rng)` to replace each training label with a uniform random class in $\\{0, \ldots, 9\\}$ with probability `fraction`, train `MLP(num_hiddens=256, lr=0.1)` for $200$ epochs at `fraction = 0` (true labels) and `fraction = 1` (pure random labels), and plot both training and test accuracy trajectories:

<a id="generalization-deep-fitting-random-labels-5" name="generalization-deep-fitting-random-labels-5"></a>

```python
def corrupt(y, fraction, rng):  #@save
    """Replace each label, with probability fraction, by a random class."""
    redraw = rng.random(len(y)) < fraction
    y = y.copy()
    y[redraw] = rng.integers(0, 10, redraw.sum())
    return y

rng = np.random.default_rng()
curves = []
for fraction in (0, 1):
    labels = corrupt(y_train, fraction, rng)
    trainer = Tracker(max_epochs=200, datasets={
        'train': ArrayData(X_train, labels, 1000),
        'test': ArrayData(X_test, y_test, 1000)})
    trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
    curves += [trainer.accuracy['train'], trainer.accuracy['test']]
d2l.plot(list(range(1, 201)), curves, 'epoch', 'accuracy',
         fmts=('C0-', 'C1-', 'C0--', 'C1--'), figsize=(5, 3))
d2l.plt.legend(['train, true labels', 'test, true labels',
                'train, random labels', 'test, random labels'],
               loc='center right', bbox_to_anchor=(1, 0.4));
```

Look at what the two runs prove:

- On **true labels**, training accuracy hits $100\\%$ within 60–90 epochs while test accuracy plateaus above $80\\%$ (even on just $1{,}000$ training images).
- On **completely random labels**, the exact same architecture and optimizer still reach $100\\%$ training accuracy (taking slightly longer, $\sim 120$– $150$ epochs) while test accuracy remains at $10\\%$ random chance.

#### Limits of Capacity Bounds and Inductive Bias <a id="limits-of-capacity-bounds-and-inductive-bias" name="limits-of-capacity-bounds-and-inductive-bias"></a>

Because our MLP achieves zero training error ($\epsilon\_{\mathcal{S}}(f) = 0$) on random labels where the true population error is $\epsilon(f) = 0.90$, *any* distribution-free bound of the form $\epsilon(f) \leq \epsilon\_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$ that depends only on the hypothesis class $\mathcal{F}$ must have $B(\mathcal{F}, n, \delta) \geq 0.90$, making it vacuous on real labels as well (Exercise [Limits of complexity measures](#ex_generalization-deep-complexity)).

By the *no free lunch theorem* (Wolpert, 1996), no learner can generalize across all distributions; generalization depends on whether the learner's *inductive bias*—which interpolating function it prefers among infinitely many—matches the structure of real data, just as a 1-nearest-neighbor classifier interpolates $100\\%$ of its training data yet generalizes well whenever nearby inputs share labels (Cover & Hart, 1967).

### Double Descent <a id="subsec_double_descent" name="subsec_double_descent"></a>

#### The Interpolation Threshold and Conditioning <a id="the-interpolation-threshold-and-conditioning" name="the-interpolation-threshold-and-conditioning"></a>

What happens when we increase model width $h$ right past the sample size $n$? Let us test a tractable *random-features* model (Rahimi & Recht, 2007): we freeze a He-initialized first layer $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ on our $n = 1{,}000$ centered training images to precompute $10{,}000$ random ReLU features `H` and `H_test`, encode the labels as a one-hot matrix `Y`, and define `error(H, W2, y)`:

<a id="generalization-deep-beyond-the-interpolation-threshold-1" name="generalization-deep-beyond-the-interpolation-threshold-1"></a>

```python
W1 = rng.normal(0, np.sqrt(2 / 784), (784, 10000))  # He-initialized, frozen
mean = X_train.mean(axis=0)                         # The mean training image
H = np.maximum((X_train - mean) @ W1, 0)
H_test = np.maximum((X_test - mean) @ W1, 0)
Y = np.eye(10)[y_train]                             # One-hot labels

def error(H, W2, y):
    """Fraction of examples whose largest output is not their label."""
    return (np.argmax(H @ W2, axis=1) != y).mean()
```

We now sweep the hidden width `h` across 15 values from $50$ to $10{,}000$, fitting the output weights $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$ on the first `h` feature columns `H[:, :h]` by minimum-norm least squares (`np.linalg.lstsq`) while recording the smallest singular value `s_min[h]` and Frobenius norm `norm[h]`:

<a id="generalization-deep-beyond-the-interpolation-threshold-2" name="generalization-deep-beyond-the-interpolation-threshold-2"></a>

```python
widths = [50, 100, 200, 400, 600, 800, 900, 1000, 1100, 1200, 1500, 2000,
          3000, 5000, 10000]
train_err, test_err, s_min, norm = [], [], {}, {}
for h in widths:
    W2, _, _, s = np.linalg.lstsq(H[:, :h], Y, rcond=None)
    train_err.append(error(H[:, :h], W2, y_train))
    test_err.append(error(H_test[:, :h], W2, y_test))
    s_min[h], norm[h] = s.min(), np.linalg.norm(W2)
d2l.plot([widths, widths, [1000, 1000]], [train_err, test_err, [0, 1]],
         'hidden units h', 'error', legend=['train', 'test', 'h = n'],
         xscale='log', fmts=('C0-', 'C1-', 'k:'), figsize=(5, 3))
```

This is the celebrated *double-descent* curve (Belkin et al., 2019):

1. **Classical U-curve ($h \lt  n$):** Test error drops from $\sim 30\\%$ at $h = 50$ to $\sim 23\\%$ around $h = 200$, then shoots up to $\sim 90\\%$ right at the *interpolation threshold* $h = n = 1{,}000$.
2. **Second descent ($h \gt  n$):** As $h$ grows past $n = 1{,}000$ up to $10{,}000$, every model interpolates the training set, yet test error plunges back down to $\sim 20\\%$, beating the best underparameterized model.

Why does test error spike so violently at $h = n$ and heal for $h \gg n$? Let us inspect the smallest singular value $s\_{\min}$ of $\mathbf{H}\_{:, :h}$ and the Frobenius norm $\\|\mathbf{W}^{(2)}\\|\_{\textrm{F}}$:

<a id="generalization-deep-conditioning-at-the-threshold-1" name="generalization-deep-conditioning-at-the-threshold-1"></a>

```python
for h in (200, 900, 1000, 1100, 10000):
    print(f'h = {h:5d}: smallest singular value {s_min[h]:.1e}, '
          f'norm of W2 {norm[h]:6.1f}')
```

At $h = n = 1{,}000$, $\mathbf{H}$ is a square $1000 \times 1000$ matrix with a tiny smallest singular value $s\_{\min}$, so the unique exact inverse $\mathbf{H}^{-1}\mathbf{Y}$ divides label noise by $s\_{\min}$ and explodes $\\|\mathbf{W}^{(2)}\\|\_{\textrm{F}}$ into the hundreds or more. For $h \gg n$, the extra columns open up an $(h - n)$-dimensional subspace of exact interpolators, allowing the *minimum-norm* solution to avoid poorly conditioned directions and shrink $\\|\mathbf{W}^{(2)}\\|\_{\textrm{F}}$ all the way down to $\sim 2$. In fact, holding $h = 1{,}000$ fixed, doubling the training set from $n = 500$ to $n = 1{,}000$ lands the unregularized fit squarely on the $h = n$ cliff and drives test error *up* from $\sim 30\\%$ to $85\text{--}90\\%$:

<a id="generalization-deep-conditioning-at-the-threshold-2" name="generalization-deep-conditioning-at-the-threshold-2"></a>

```python
for n in (500, 1000):
    W2 = np.linalg.lstsq(H[:n, :1000], Y[:n], rcond=None)[0]
    test_error = error(H_test[:, :1000], W2, y_test)
    print(f'{n} training images: test error {test_error:.2f}')
```

### Implicit Bias of Gradient Descent <a id="subsec_implicit_regularization" name="subsec_implicit_regularization"></a>

The second descent above relied on `lstsq` picking the *minimum-norm* interpolator among infinitely many zero-loss solutions. Remarkably, gradient descent has that exact preference built in—an *implicit bias* (or *implicit regularization*) that operates even without any explicit penalty term.

#### Minimum-Norm Interpolation under Squared Loss <a id="minimum-norm-interpolation-under-squared-loss" name="minimum-norm-interpolation-under-squared-loss"></a>

For an overparameterized linear system $\mathbf{H}\mathbf{w} = \mathbf{y}$ ($h \gt  n$, full row rank), the unique minimum-norm interpolator is $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$.

**Proposition.** Gradient descent on $L(\mathbf{w}) = \frac{1}{2}\\|\mathbf{H}\mathbf{w} - \mathbf{y}\\|\_2^2$ initialized at $\mathbf{w}\_0 = \mathbf{0}$ (with a converging step size) converges to the minimum-norm interpolator $\mathbf{w}^\star$.

**Proof.** Every gradient $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ lies in the row space of $\mathbf{H}$. Starting at $\mathbf{w}\_0 = \mathbf{0}$, every iterate $\mathbf{w}\_t$, and hence the limit $\mathbf{w}\_{\infty} = \mathbf{H}^\top\mathbf{a}$, remains in the row space of $\mathbf{H}$ (Figure: Gradient descent on an underdetermined linear equation…). Since $\mathbf{H}\mathbf{w}\_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$, we have $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ and $\mathbf{w}\_{\infty} = \mathbf{w}^\star$. Any other interpolator $\mathbf{w}^\star + \mathbf{v}$ has $\mathbf{H}\mathbf{v} = \mathbf{0}$ (so $\mathbf{v} \perp \mathbf{w}^\star$) and strictly larger norm $\\|\mathbf{w}^\star\\|\_2^2 + \\|\mathbf{v}\\|\_2^2$. $\blacksquare$

![Gradient descent on an underdetermined linear equation $\mathbf{h}^\top\mathbf{w} = y$ moves strictly perpendicular to the solution hyperplane, so starting from $\mathbf{0}$ (blue) lands at the minimum-norm solution $\mathbf{w}^\star$, whereas starting from $\mathbf{w}\_0 \neq \mathbf{0}$ (orange) preserves the null-space component of $\mathbf{w}\_0$.](img/mdl-mlp-min-norm.svg)

<a id="fig_mdl-mlp-min-norm" name="fig_mdl-mlp-min-norm"></a>

Let us verify this proposition numerically on $20$ equations in $100$ unknowns, comparing $\mathbf{w}\_0 = \mathbf{0}$ against a random initialization:

<a id="generalization-deep-minimum-norm-interpolation" name="generalization-deep-minimum-norm-interpolation"></a>

```python
H_small = rng.normal(size=(20, 100))
y_small = rng.normal(size=20)
w_star = np.linalg.lstsq(H_small, y_small, rcond=None)[0]
lr = 1 / np.linalg.norm(H_small, 2) ** 2  # Below 2 / largest curvature
for name, w in (('zero', np.zeros(100)), ('random', rng.normal(size=100))):
    for _ in range(2000):
        w = w - lr * H_small.T @ (H_small @ w - y_small)
    residual = np.linalg.norm(H_small @ w - y_small)
    print(f'start {name:6s}: residual {residual:.0e}, norm '
          f'{np.linalg.norm(w):5.2f}, distance to w* '
          f'{np.linalg.norm(w - w_star):.1f}')
```

#### Maximum-Margin Classification under Logistic Loss <a id="maximum-margin-classification-under-logistic-loss" name="maximum-margin-classification-under-logistic-loss"></a>

On linearly separable binary classification data ($y\_i \in \\{-1, +1\\}$) under the logistic (cross-entropy) loss $\sum\_i \log(1 + \exp(-y\_i \mathbf{w}^\top\mathbf{x}\_i))$, $\\|\mathbf{w}\_t\\|\_2 \to \infty$ as $t \to \infty$, and Soudry et al. (2018) proved that the *direction* $\mathbf{w}\_t / \\|\mathbf{w}\_t\\|\_2$ converges (at a $1/\log t$ rate) to the hard-margin SVM *maximum-margin separator* (Figure: Gradient descent on linearly separable logistic regression rotates…), because support vectors with the smallest margins dominate the exponentially decaying tail of $\log(1 + e^{-m})$ (see Exercise [Implicit bias of the logistic loss](#ex_generalization-deep-implicit-bias) for how layer rescaling complicates parameter-norm margins in multi-layer ReLU networks).

![Gradient descent on linearly separable logistic regression rotates $\mathbf{w}\_t / \\|\mathbf{w}\_t\\|\_2$ toward the maximum-margin hyperplane (left) at a logarithmic rate that continues long after training accuracy reaches $100\\%$ (right).](img/mdl-mlp-max-margin.svg)

<a id="fig_mdl-mlp-max-margin" name="fig_mdl-mlp-max-margin"></a>

### Early Stopping <a id="subsec_early_stopping" name="subsec_early_stopping"></a>

Even when an MLP has enough capacity to memorize corrupted labels, gradient descent learns *clean structured patterns first* and memorizes *label noise much later* (Arpit et al., 2017). Let us corrupt $20\\%$ of the labels in our $1{,}000$-image training set and track accuracy separately on the clean training examples, the mislabeled training examples (scored against their corrupted labels), and the $1{,}000$ clean validation images over 200 epochs:

<a id="generalization-deep-clean-labels-first" name="generalization-deep-clean-labels-first"></a>

```python
labels = corrupt(y_train, 0.2, rng)
wrong = labels != y_train
trainer = Tracker(max_epochs=200, datasets={
    'clean': ArrayData(X_train[~wrong], labels[~wrong], 1000),
    'mislabeled': ArrayData(X_train[wrong], labels[wrong], 1000),
    'validation': ArrayData(X_val, y_val, 1000),
    'test': ArrayData(X_test, y_test, 1000)})
trainer.fit(MLP(num_hiddens=256, lr=0.1), ArrayData(X_train, labels))
acc = trainer.accuracy
d2l.plot(list(range(1, 201)), [acc['clean'], acc['mislabeled'],
                               acc['validation']], 'epoch', 'accuracy',
         legend=['clean training labels', 'wrong training labels',
                 'validation'], figsize=(5, 3))
```

By epoch 20, the MLP gets over $80\\%$ of the clean training images right while memorizing fewer than $20\\%$ of the corrupted labels, and validation accuracy reaches its peak in this early window before late-epoch noise memorization drags it down. *Early stopping*, halting training once validation performance fails to improve for a specified *patience* window (Exercise [Patience-based stopping](#ex_generalization-deep-patience)) and restoring the best validation checkpoint, recovers several percentage points of test accuracy while saving compute (and in linear least squares acts analogously to $\ell\_2$ weight decay; see Exercise [Early stopping and weight decay](#ex_generalization-deep-early-stopping-ridge)):

<a id="generalization-deep-stopping-rule" name="generalization-deep-stopping-rule"></a>

```python
best = int(np.argmax(acc['validation']))
print(f'best validation accuracy after epoch {best + 1}: '
      f'test accuracy {acc["test"][best]:.3f}')
print(f'after all 200 epochs: test accuracy {acc["test"][-1]:.3f}')
```

One famous exception to early stopping is *grokking* (Power et al., 2022) (Figure: Grokking (Power et al, Exercise [Grokking](#ex_generalization-deep-grokking)), where networks trained with weight decay on small algorithmic tasks (such as modular addition) memorize the training table rapidly while validation accuracy remains near chance for $100\times$ longer before suddenly jumping to $100\\%$.

![Grokking (Power et al. (2022)): on modular arithmetic, training accuracy saturates within $\sim 10^3$ steps while validation accuracy jumps to generalization only after $\sim 10^5$ steps.](img/mdl-mlp-grokking.svg)

<a id="fig_grokking" name="fig_grokking"></a>

### Summary <a id="summary-5" name="summary-5"></a>

Overparameterized neural networks can memorize completely random labels while generalizing well on structured data, rendering distribution-free capacity bounds vacuous and placing the burden of explanation on inductive bias. In random-features least squares, test error spikes at the interpolation threshold $h = n$, where a tiny smallest singular value $s\_{\min}(\mathbf{H})$ inflates $\\|\mathbf{W}^{(2)}\\|$, and descends a second time for $h \gg n$ as minimum-norm interpolation spreads weights across redundant features. Remarkably, gradient descent from zero finds this minimum-norm interpolator automatically under squared loss and converges in direction to the maximum-margin separator under logistic loss. Because gradient descent also fits coherent patterns before memorizing corrupted labels, early stopping on a validation set serves as a simple and effective regularizer.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_generalization-deep-complexity" name="ex_generalization-deep-complexity"></a>**Limits of complexity measures.** Consider a generalization bound that
   holds for every data distribution: with probability at least
   $1 - \delta$ over the draw of $n$ training examples, every classifier
   $f$ in a class $\mathcal{F}$ satisfies

    $\displaystyle \epsilon(f) \leq \epsilon\_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$

    Here $\epsilon(f)$ is the population error, $\epsilon\_\mathcal{S}(f)$ is
    the training error, and the term $B$ depends only on $\mathcal{F}$, $n$,
    and $\delta$, as the term $c\sqrt{(v + \log(1/\delta))/n}$ of the VC
    bound does. The text ran the random-label argument against such a bound
    for 1,000 images.
    1. Suppose that training also finds a member of $\mathcal{F}$ with zero
       training error on all 60,000 Fashion-MNIST training images when their
       labels are drawn uniformly at random, as
       Zhang (2021) observed for image classifiers. What
       lower bound on $B(\mathcal{F}, 60{,}000, \delta)$ follows, and what
       does the bound then guarantee for the network trained on the true
       labels?
    1. Many later bounds let the second term depend on the classifier that
       training returns, for example through the norm of its weights or
       through its margins on the training examples. Which step of the
       argument no longer goes through? What must such a quantity do on the
       random-label run if the bound is to say something on the true labels?
1. <a id="ex_generalization-deep-patience" name="ex_generalization-deep-patience"></a>[code] **Patience-based stopping.** `FashionMNIST` uses the Fashion-MNIST
   test set as its validation data, so hold out 10,000 training images as a
   validation set instead. Train an MLP with one hidden layer of 256 units,
   as in [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), on the remaining images for a
   fixed number of epochs large enough to overfit, and record the validation loss
   and the test accuracy after every epoch. A patience rule with tolerance
   $\theta$ and patience $k$ stops once the validation loss has failed to
   improve on its best value by more than $\theta$ for $k$ consecutive
   epochs. It then retains the parameters of the epoch with the lowest
   validation loss so far.
    1. Fix $\theta$ and apply the rule to the recorded curves for
       $k \in \\{1, 5, 20\\}$. For each $k$, report the stopping epoch, the
       retained epoch, and the test accuracy at both.
    1. How does the test accuracy at the retained epoch depend on $k$?
       Relate the dependence to the epoch-to-epoch fluctuation of the
       validation loss.

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html),
    Chapter 3.*

1. [code] **Weight decay at the threshold.** Replace the minimum-norm fit of
   the double-descent experiment by the ridge solution
   $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ of
   [Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay), which, as there, averages the squared error
   over the $n$ examples.
    1. Plot the test error against the width for $\lambda \in \\{10^{-5},
       10^{-3}, 10^{-1}\\}$. What happens to the peak at $h = n$?
    1. Show that the ridge solution approaches the minimum-norm solution as
       $\lambda \to 0$ for $h \gt  n$. Hint: write
       $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$.
    1. For each width, choose $\lambda$ on the 1,000 validation images. Does
       the curve of the tuned model still descend twice?
1. <a id="ex_generalization-deep-early-stopping-ridge" name="ex_generalization-deep-early-stopping-ridge"></a>**Early stopping and weight decay.** ● Early stopping limits the number
   of training epochs where weight decay limits the weights. Linear least
   squares makes this precise. Let $\mathbf{X}^\top\mathbf{X}/n$ have
   eigenvalues $\mu\_i \gt  0$, let $\mathbf{w}^\ast$ minimize
   $L(\mathbf{w}) = \frac{1}{2n}\\|\mathbf{X}\mathbf{w} - \mathbf{y}\\|^2$, and
   run gradient descent on $L$ from $\mathbf{w}\_0 = \mathbf{0}$ with learning
   rate $\eta \lt  1/\max\_i \mu\_i$.
    1. Show that after $t$ steps the coordinate of $\mathbf{w}\_t$ along the
       $i$-th eigenvector equals $1 - (1 - \eta\mu\_i)^t$ times that of
       $\mathbf{w}^\ast$.
    1. The minimizer of $L(\mathbf{w}) + \frac{\lambda}{2}\\|\mathbf{w}\\|^2$
       scales the same coordinate by
       $\mu\_i/(\mu\_i + \lambda)$ ([Shrinkage Along Eigenvectors](07_chapter_linear-regression-02-generalization.md#subsec_wd-shrinkage)). For which
       $\lambda$, as a function of $\eta$ and $t$, do the two factors
       approximately agree both in the directions with $\eta\mu\_i t \ll 1$
       and in those with $\eta\mu\_i t \gg 1$?

    *Adapted from Ian Goodfellow, Yoshua Bengio, and Aaron Courville,
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html),
    Section 7.8.*
1. <a id="ex_generalization-deep-implicit-bias" name="ex_generalization-deep-implicit-bias"></a>**Implicit bias of the logistic loss.** ● For linearly separable data,
   gradient descent on the logistic loss converges in direction to the
   maximum-margin separator (Soudry et al., 2018). Take
   labels $y\_i \in \\{-1, +1\\}$.
    1. For a linear predictor $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$,
       show that on separable data the loss
       $\sum\_i \log\left(1 + \exp(-y\_i \mathbf{w}^\top\mathbf{x}\_i)\right)$
       is positive for every $\mathbf{w}$ but has infimum zero. Conclude that
       $\\|\mathbf{w}\_t\\|$ grows without bound when gradient descent drives
       the loss to zero, so that only the direction
       $\mathbf{w}\_t/\\|\mathbf{w}\_t\\|$ can converge.
    1. For a two-layer ReLU network
       $f(\mathbf{x}) = \sum\_j v\_j \max(0, \mathbf{w}\_j^\top\mathbf{x})$,
       show that replacing $(\mathbf{w}\_j, v\_j)$ by
       $(c\_j\mathbf{w}\_j, v\_j/c\_j)$ with $c\_j \gt  0$ leaves $f$ unchanged. Find
       the smallest value of $\sum\_j (\\|\mathbf{w}\_j\\|^2 + v\_j^2)$ over these
       rescalings. Explain why a margin measured with the parameter norm of
       the network, unlike one measured with $\\|\mathbf{w}\\|$ for the linear
       predictor, is not a property of the function $f$ alone.

1. <a id="ex_generalization-deep-grokking" name="ex_generalization-deep-grokking"></a>[extended] **Grokking.** ●● Reproduce the setup of
   Power et al. (2022): train a small network (they use a
   two-layer transformer, but a wide MLP on one-hot pairs also works) to
   predict $c = (a + b) \bmod 97$ from the pair $(a, b)$, using a random 50%
   of all pairs for training, with weight decay, for $10^5$ or more steps.
   Plot training and validation accuracy against the logarithm of the step
   count, and compare with Figure: Grokking (Power et al. How does the delay before
   generalization change with the training fraction and with the
   weight-decay strength?

[Discussions](https://d2l.discourse.group/t/7473)

## Dropout <a id="sec_dropout" name="sec_dropout"></a>

When an overparameterized network trains for many epochs on scarce or noisy data, it eventually memorizes training quirks and corrupted labels ([Section 4.5](#sec_generalization_deep)). Where weight decay ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)) penalizes large weights and early stopping ([Early Stopping](#subsec_early_stopping)) halts training before late-stage memorization, *dropout* (Hinton et al., 2012; Srivastava et al., 2014) regularizes a network by injecting multiplicative noise directly into its hidden layers during training: on every forward pass, each hidden unit is independently zeroed out with probability $p$, forcing every unit to learn features that work reliably without counting on specific partner units (*co-adaptation*). At test time, dropout is disabled and the full network runs deterministically.

In this section, we formulate inverted dropout masking and rescaling, implement it from scratch and concisely in a two-hidden-layer MLP on Fashion-MNIST, and demonstrate on a heavily corrupted label-noise experiment how dropout slows memorization and how much validation accuracy that saves.

<a id="dropout" name="dropout"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Noise in Hidden Layers <a id="noise-in-hidden-layers" name="noise-in-hidden-layers"></a>

#### Masking and Rescaling (Inverted Dropout) <a id="masking-and-rescaling-inverted-dropout" name="masking-and-rescaling-inverted-dropout"></a>

Injecting random noise into inputs during training encourages smooth, perturbation-resilient functions (Bishop, 1995); in fact, for a linear model $\mathbf{w}^\top\mathbf{x} + b$ under squared error, adding zero-mean independent noise of variance $s^2$ to the inputs adds $s^2\\|\mathbf{w}\\|\_2^2$ to the expected loss, which is $\ell\_2$ weight decay. Dropout extends noise injection to hidden layers via random binary masking.

For a hidden activation $h\_j$ and *dropout probability* $p \in [0, 1)$, on each training step we draw an independent Bernoulli mask $\xi\_j \in \\{0, 1\\}$ with $P(\xi\_j = 0) = p$ and $P(\xi\_j = 1) = 1 - p$, and replace $h\_j$ with

$$
h\_j' = \frac{\xi\_j h\_j}{1 - p} =
\begin{cases}
0 & \textrm{with probability } p,\\
\dfrac{h\_j}{1 - p} & \textrm{with probability } 1 - p.
\end{cases}
$$

<p align="right">(4.6.1)</p>

<a id="eq_dropout" name="eq_dropout"></a>

Dividing the surviving activations by $1 - p$ during training (*inverted dropout*) keeps the expectation unbiased:

$$\mathbb{E}[h\_j'] = p \cdot 0 + (1 - p)\\,\frac{h\_j}{1 - p} = h\_j, \qquad \mathrm{Var}[h\_j'] = \frac{p}{1 - p}\\,h\_j^2.$$

Because $\mathbb{E}[h\_j'] = h\_j$ is preserved during training, **at inference time we simply turn dropout off ($h\_j' = h\_j$) without any weight rescaling**. (Note that for a linear regression model with input dropout, the variance formula $\mathrm{Var}[x\_j'] = \frac{p}{1-p}x\_j^2$ adds an adaptive ridge penalty $\mathbb{E}[(\mathbf{w}^\top\mathbf{x}' + b - y)^2] = (\mathbf{w}^\top\mathbf{x} + b - y)^2 + \frac{p}{1-p}\sum\_j x\_j^2 w\_j^2$ to the squared loss; in a deep nonlinear network, because $\mathbb{E}[\mathrm{ReLU}(z)] \neq \mathrm{ReLU}(\mathbb{E}[z])$, the deterministic test-time network is an effective approximation to the ensemble of $2^h$ thinned subnetworks—see Exercises [Monte Carlo dropout](#ex_dropout-monte-carlo-dropout) and [Exercise: Dropout at test time](#ex_dropout-geometric-mean).)

### Implementation <a id="implementation" name="implementation"></a>

#### The Dropout Layer <a id="the-dropout-layer" name="the-dropout-layer"></a>

Our from-scratch `dropout_layer(X, dropout)` draws a uniform tensor in $[0, 1)$, keeps entries $\geq$ `dropout`, and divides by `1.0 - dropout` (returning zeros when `dropout == 1`):

<a id="dropout-implementation-from-scratch-1" name="dropout-implementation-from-scratch-1"></a>

```python
def dropout_layer(X, dropout):
    assert 0 <= dropout <= 1
    if dropout == 1: return torch.zeros_like(X)
    mask = torch.rand_like(X) >= dropout
    return mask.to(X.dtype) * X / (1.0 - dropout)
```

Let us test `dropout_layer` on a $2 \times 8$ tensor with dropout probabilities
$0$, $0.5$, and $1$. We also apply $p = 0.2$ to a vector of one million ones and
verify that its empirical mean and variance match the theoretical values $1$ and
$p/(1 - p) = 0.25$.

<a id="dropout-implementation-from-scratch-2" name="dropout-implementation-from-scratch-2"></a>

```python
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (2, 8))
for p in (0, 0.5, 1):
    print(f'p = {p}:', dropout_layer(X, p))
Y = dropout_layer(d2l.ones(10**6), 0.2)
print(f'mean {float(d2l.reduce_mean(Y)):.3f}, '
      f'variance {float(d2l.reduce_mean((Y - 1) ** 2)):.3f}')
```

#### Defining and Training the Model from Scratch <a id="defining-and-training-the-model-from-scratch" name="defining-and-training-the-model-from-scratch"></a>

We apply dropout to the outputs of each hidden layer right after its ReLU activation (Figure: Dropout silences a random subset of hidden units ($h\_2$ and $h\_5$…)—active *only* during training. Below we define our He-initialized two-hidden-layer classifier `DropoutMLPScratch` ($784 \to 256 \to 256 \to 10$) with separate dropout probabilities `dropout_1` and `dropout_2`:

![Dropout silences a random subset of hidden units ($h\_2$ and $h\_5$ shown) and their incident connections on each training step.](img/dropout2.svg)

<a id="fig_dropout2" name="fig_dropout2"></a>

The layers test `self.training`, which the trainer's `model.eval()` sets to `False`.

<a id="dropout-defining-the-model" name="dropout-defining-the-model"></a>

```python
class DropoutMLPScratch(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr, num_inputs=784):
        super().__init__()
        self.save_hyperparameters()
        he = lambda n_in, n_out: nn.Parameter(  # Variance 2 / n_in
            d2l.normal(0, (2 / n_in) ** 0.5, (n_in, n_out)))
        self.W1 = he(num_inputs, num_hiddens_1)
        self.W2 = he(num_hiddens_1, num_hiddens_2)
        self.W3 = he(num_hiddens_2, num_outputs)
        self.b1 = nn.Parameter(d2l.zeros(num_hiddens_1))
        self.b2 = nn.Parameter(d2l.zeros(num_hiddens_2))
        self.b3 = nn.Parameter(d2l.zeros(num_outputs))

    def forward(self, X):
        X = X.reshape(-1, self.num_inputs)
        H1 = torch.relu(X @ self.W1 + self.b1)
        if self.training:
            H1 = dropout_layer(H1, self.dropout_1)
        H2 = torch.relu(H1 @ self.W2 + self.b2)
        if self.training:
            H2 = dropout_layer(H2, self.dropout_2)
        return H2 @ self.W3 + self.b3
```

We now instantiate `DropoutMLPScratch` with `dropout_1 = 0.2` after the first hidden layer, `dropout_2 = 0.5` after the second, and learning rate `lr = 0.1` (packing the hyperparameters into `hparams` for reuse below), and train it for $20$ epochs on Fashion-MNIST:

<a id="dropout-training" name="dropout-training"></a>

```python
hparams = {'num_outputs': 10, 'num_hiddens_1': 256, 'num_hiddens_2': 256,
           'dropout_1': 0.2, 'dropout_2': 0.5, 'lr': 0.1}
model = DropoutMLPScratch(**hparams)
data = d2l.FashionMNIST(batch_size=256)
trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
trainer.fit(model, data)
```

Notice that during the opening epochs, training loss sits *above* validation loss because training loss is evaluated with noisy dropout masks active while validation loss runs the full deterministic network.

#### Concise Implementation <a id="concise-implementation-2" name="concise-implementation-2"></a>

Using framework `Dropout` layers inside `Sequential`, we can express the exact same two-hidden-layer architecture in a few lines:

<a id="dropout-concise-implementation-1" name="dropout-concise-implementation-1"></a>

```python
class DropoutMLP(d2l.Classifier):
    def __init__(self, num_outputs, num_hiddens_1, num_hiddens_2,
                 dropout_1, dropout_2, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.LazyLinear(num_hiddens_1), nn.ReLU(),
            nn.Dropout(dropout_1), nn.LazyLinear(num_hiddens_2), nn.ReLU(),
            nn.Dropout(dropout_2), nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

### Effects of Dropout under Label Noise <a id="effects-of-dropout-under-label-noise" name="effects-of-dropout-under-label-noise"></a>

On the full $60{,}000$-image Fashion-MNIST dataset over 20 epochs, an unregularized MLP barely overfits, leaving little room for dropout to shine. To watch dropout combat severe memorization, we return to the $1{,}000$-image noisy-label benchmark from [Early Stopping](#subsec_early_stopping), corrupting $40\\%$ of the training labels at random via `d2l.corrupt` ($\sim 36\\%$ wrong labels, indexed by the Boolean mask `wrong = labels != y`):

<a id="dropout-noisy-labels-1" name="dropout-noisy-labels-1"></a>

```python
images = d2l.FashionMNIST(batch_size=2000)
X, y = (d2l.numpy(a) for a in next(iter(images.train_dataloader())))
X_val, y_val = (d2l.numpy(a) for a in next(iter(images.val_dataloader())))
X, y, X_val = X[:1000].reshape(1000, -1), y[:1000], X_val.reshape(2000, -1)
labels = d2l.corrupt(y, 0.4, np.random.default_rng())
wrong = labels != y  # The training labels that are now wrong
```

We now train `DropoutMLP` for $200$ epochs on `(X, labels)` with dropout probability `p = 0` (no dropout) versus `p = 0.5` in both hidden layers, using `d2l.Tracker` to record accuracy on the corrupted training subset `X[wrong]` alongside held-out validation accuracy on `X_val`:

<a id="dropout-noisy-labels-2" name="dropout-noisy-labels-2"></a>

```python
acc = {}
for p in (0, 0.5):
    trainer = d2l.Tracker(max_epochs=200, datasets={
        'wrong labels': d2l.ArrayData(X[wrong], labels[wrong], 1000),
        'validation': d2l.ArrayData(X_val, y_val, 1000)})
    trainer.fit(DropoutMLP(**{**hparams, 'dropout_1': p, 'dropout_2': p}),
                d2l.ArrayData(X, labels))
    acc[p] = trainer.accuracy
    print(f'dropout {p}: wrong labels reproduced '
          f'{acc[p]["wrong labels"][-1]:.2f}, validation accuracy over the '
          f'last 10 epochs {np.mean(acc[p]["validation"][-10:]):.3f}')
d2l.plot(list(range(1, 201)), [acc[0]['wrong labels'], acc[0.5]['wrong labels'],
                               acc[0]['validation'], acc[0.5]['validation']],
         'epoch', 'accuracy', fmts=('C0--', 'C1--', 'C0-', 'C1-'),
         legend=['wrong labels, p = 0', 'wrong labels, p = 0.5',
                 'validation, p = 0', 'validation, p = 0.5'],
         legend_loc='outside', figsize=(4.5, 3))
```

Look at the two trajectories:

- **Without dropout ($p = 0$):** By epoch 100, the MLP memorizes $100\\%$ of the corrupted training labels, and validation accuracy degrades by $\sim 10$ percentage points from its early peak.
- **With dropout ($p = 0.5$):** Memorization of wrong labels slows down. At epoch 200 the MLP reproduces roughly $70$– $85\\%$ of them instead of all, and validation accuracy over the final 10 epochs is **3 to 6 percentage points higher** than for the unregularized network. The wrong-label curve is still rising, though: dropout delays the damage rather than removing it, which is why it is combined with early stopping.

In practice, dropout is most valuable precisely when parameter count dwarfs dataset size and training runs for many epochs (as in early-2010s vision classifiers like AlexNet in [Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet)); in single-pass foundation-model pretraining or directly before batch normalization layers ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm), where dropout's $1/(1-p)$ training variance inflation creates a train--test variance shift (Li et al., 2019)), dropout is typically reduced or omitted.

### Summary <a id="summary-6" name="summary-6"></a>

Inverted dropout zeroes out each hidden activation independently with probability $p$ and rescales surviving activations by $1/(1 - p)$ during training. Because this rescaling preserves $\mathbb{E}[h\_j'] = h\_j$ while injecting variance $\frac{p}{1 - p}h\_j^2$, the full unmasked network runs deterministically at test time without any weight rescaling. On small or noisy datasets where parameter count far exceeds sample size, dropout discourages fragile co-adaptation across hidden units, slows the memorization of corrupted labels, and lifts held-out accuracy by several percentage points. Because it delays rather than prevents eventual memorization, dropout works best alongside early stopping and weight decay.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. [code] **Dropout probabilities.** The model of this section drops units
   with probability 0.2 after the first hidden layer and 0.5 after the
   second.
    1. Train it with the two probabilities swapped, with both set to 0.5,
       and with both set to 0.8. For each run, report the best validation
       accuracy. Which layer tolerates the higher probability?
    1. The `Trainer` computes the training loss that it plots with the masks
       switched on. After training, evaluate the loss on the training images
       with the masks switched off, and compare the gap between training and
       validation loss for the networks trained with and without dropout.
1. **Dropout and He initialization.** The He initialization of
   [He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init) chooses the variance of the weights so that the
   mean square of the pre-activations stays the same from layer to layer.
    1. During training, by what factor does dropout with probability $p$
       change the mean square of the pre-activations of the next layer?
       Give the factor for each of the two dropout layers of this section's
       model.
    1. In a network with $K - 1$ hidden layers, each followed by dropout
       with probability $p$, how does the factor grow with $K$? Should the
       initialization correct for it, given that the network runs without
       dropout at test time? Relate your answer to the mismatch between
       training and test that dropout causes before a batch normalization
       layer.

1. <a id="ex_dropout-monte-carlo-dropout" name="ex_dropout-monte-carlo-dropout"></a>[code] **Monte Carlo dropout.** Instead of switching dropout off at test
   time, keep it on in the trained `DropoutMLPScratch` and run $T = 20$
   forward passes per validation image, then average the softmax outputs
   (Gal & Ghahramani, 2016). Compare the accuracy and the calibration
   (the mean of the largest softmax probability against the accuracy) with
   those of the single pass of the full network. How does the accuracy
   change as $T$ grows from 1 to 20?
1. [code] **Dropout and weight decay.** Weight decay and dropout both
   regularize the model of this section, by different mechanisms. Measure
   each run by its best validation accuracy and by the gap between training
   and validation loss, with both losses evaluated with the masks switched
   off.
    1. With both dropout probabilities set to zero, add weight decay as in
       [Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay) at strengths
       $\lambda \in \\{10^{-4}, 10^{-3}, 10^{-2}\\}$. Compare these runs
       with the runs with and without dropout of this section.
    1. Keep the dropout probabilities at 0.2 and 0.5, and add weight decay
       at the same strengths. Are the effects of the two regularizers
       additive, do they show diminishing returns, or do they cancel each
       other out?
1. <a id="ex_dropout-geometric-mean" name="ex_dropout-geometric-mean"></a>**Dropout at test time.** ● Set `dropout_1` to zero, so that only the
   second hidden layer is masked, and let $\boldsymbol{\xi}$ range over its
   masks. Let $\mathbf{o}(\boldsymbol{\xi})$ and $\hat{\mathbf{y}}(\boldsymbol{\xi})$
   be the logits and the softmax output under mask $\boldsymbol{\xi}$, which
   occurs with probability $P(\boldsymbol{\xi})$. Show that the logits of the
   full network equal $\sum\_{\boldsymbol{\xi}} P(\boldsymbol{\xi})\\, \mathbf{o}(\boldsymbol{\xi})$.
   Show further that its softmax output equals the normalized weighted
   geometric mean

    $\displaystyle \tilde{y}\_j = \frac{\prod\_{\boldsymbol{\xi}} \hat{y}\_j(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}{\sum\_k \prod\_{\boldsymbol{\xi}} \hat{y}\_k(\boldsymbol{\xi})^{P(\boldsymbol{\xi})}}.$

    Explain why neither equality holds in general once `dropout_1` is
    nonzero.

[Discussions](https://d2l.discourse.group/t/101)

## Predicting House Prices on Kaggle <a id="sec_kaggle_house" name="sec_kaggle_house"></a>

Clean image benchmarks like Fashion-MNIST arrive with uniform pixel grids in $[0, 1]$ and zero missing values. Real-world tabular data rarely looks so tidy. In this capstone section of the chapter, we tackle the Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) competition compiled by De-Cock (2011) from Ames, Iowa property sales (2006–2010): $1{,}460$ labeled training homes and $1{,}459$ unlabeled test homes, each described by $79$ heterogeneous numerical and categorical attributes with scales spanning five orders of magnitude and missing entries across $19$ columns.

Working through this end-to-end tabular pipeline brings together the tools of [Chapter 1](06_chapter_preliminaries.md#chap_preliminaries) through [Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons): `pandas` preprocessing without data leakage, logarithmic target transformation, $K$-fold cross-validation on shared folds, linear regression baselines, and He-initialized MLPs regularized with weight decay.

<a id="kaggle-house-price-predicting-house-prices-on-kaggle" name="kaggle-house-price-predicting-house-prices-on-kaggle"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="kaggle-house-price-predicting-house-prices-on-kaggle-1" name="kaggle-house-price-predicting-house-prices-on-kaggle-1"></a>

```python
import pandas as pd
```

### The Dataset and the Log-RMSE Metric <a id="the-dataset-and-the-log-rmse-metric" name="the-dataset-and-the-log-rmse-metric"></a>

We download and cache the training and test CSV files via `d2l.download` and load them into `pandas` DataFrames ([Section 1.2](06_chapter_preliminaries-01-data-manipulation.md#sec_pandas)):

<a id="kaggle-house-price-accessing-and-reading-the-dataset-1" name="kaggle-house-price-accessing-and-reading-the-dataset-1"></a>

```python
def read_house_prices(root='../data'):
    """Download and read the training and test tables of the competition."""
    train = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_train.csv', root,
        sha1_hash='585e9cc93e70b39160e7921475f9bcd7d31219ce'))
    test = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_test.csv', root,
        sha1_hash='fa19780a7b011d9b009e8bff8e99922a8ee2eb90'))
    return train, test
```

Calling `read_house_prices()` loads the two tables into `raw_train` and `raw_test`, whose shapes confirm $1{,}460$ training homes across $81$ columns (including `SalePrice`) and $1{,}459$ test homes across $80$ columns:

<a id="kaggle-house-price-accessing-and-reading-the-dataset-2" name="kaggle-house-price-accessing-and-reading-the-dataset-2"></a>

```python
raw_train, raw_test = read_house_prices()
print(raw_train.shape, raw_test.shape)
```

Inspecting the first four rows across a few leading and trailing columns of `raw_train` shows a representative mix of integer codes (`Id`, `MSSubClass`), string categories (`MSZoning`, `SaleType`, `SaleCondition`), continuous measurements (`LotFrontage`), and the dollar target `SalePrice`:

<a id="kaggle-house-price-data-preprocessing-1" name="kaggle-house-price-data-preprocessing-1"></a>

```python
print(raw_train.iloc[:4, [0, 1, 2, 3, -3, -2, -1]])
```

Of the $79$ predictive attributes (after dropping the non-informative row index `Id`), $36$ are stored as numbers and $43$ as strings, with missing values often encoding the absence of a feature (such as `PoolQC = NaN` for homes without a swimming pool).

Because home prices range from $\\$34{,}900$ to $\\$755{,}000$, a $\\$50{,}000$ error is catastrophic on a starter home yet modest on a mansion. Kaggle therefore scores predictions by *relative* accuracy via the root-mean-squared error of the *logarithms* of the prices:

$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum\_{i=1}^n\left(\log y\_i - \log \hat{y}\_i\right)^2}.$$

For small $\delta = |\log \hat{y} - \log y|$, $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$, so a log-RMSE of $0.135$ corresponds to roughly a $13.5\\%$ typical percentage error. By training our models to predict $\log y$ under squared error loss, we optimize the square of the competition metric directly.

### Leakage-Free Preprocessing <a id="leakage-free-preprocessing" name="leakage-free-preprocessing"></a>

Turning the raw DataFrames into float32 feature matrices requires four careful steps, implemented in `preprocess(train, *others)` below:

1. **Recast numeric category codes to strings:** `MSSubClass` uses numbers ($20, 60, 90, \ldots$) to name dwelling styles (1-story, 2-story, duplex); converting it to `str` prevents the model from treating code $90$ as a linear multiple of code $20$.
2. **Standardize numerical features using *training-set* statistics only:** Computing means $\mu$ and standard deviations $s$ exclusively on `train` and applying $(x - \mu)/s$ to both training and validation/test tables puts all numerical features on a unit scale for SGD and weight decay while preventing *data leakage* from validation or test rows.
3. **Impute missing numerical values with $0$ (the training mean):** Filling standardized `NaN` entries with `0` replaces missing numerical measurements by their training-set mean (Exercise [Mean imputation](#ex_kaggle-house-mean-imputation)).
4. **One-hot encode categoricals (`pd.get_dummies(..., dummy_na=True)`):** Expands each categorical column into binary indicators (including an explicit indicator for `NaN`) and aligns validation/test columns to the exact training column vocabulary via `reindex(..., fill_value=0)`:

<a id="kaggle-house-price-data-preprocessing-2" name="kaggle-house-price-data-preprocessing-2"></a>

```python
def preprocess(train, *others):
    """Fit the feature preprocessing on train; apply it to all tables."""
    frames = [df.drop(columns=['Id', 'SalePrice'], errors='ignore')
                .astype({'MSSubClass': str})  # A code, not a quantity
              for df in (train, *others)]
    numeric = frames[0].select_dtypes(include='number').columns
    mean, std = frames[0][numeric].mean(), frames[0][numeric].std()
    for df in frames:
        df[numeric] = ((df[numeric] - mean) / std).fillna(0)
    frames = [pd.get_dummies(df, dummy_na=True) for df in frames]
    return [df.reindex(columns=frames[0].columns, fill_value=0)
              .to_numpy(dtype=np.float32) for df in frames]
```

Running `preprocess(raw_train, raw_test)` on the full competition tables expands the $79$ raw attributes into aligned `float32` design matrices `X_train` and `X_test` with $345$ features per house:

<a id="kaggle-house-price-data-preprocessing-3" name="kaggle-house-price-data-preprocessing-3"></a>

```python
X_train, X_test = preprocess(raw_train, raw_test)
X_train.shape, X_test.shape
```

Finally, `KaggleHouse(d2l.DataModule)` pairs `preprocess` with logarithmic target centering, subtracting the training split's mean log price `self.offset` ($\approx 12.02$) from $\log(\textrm{SalePrice})$ so the network starts at the right baseline from step 1 (Exercise [Scaling the features and the target](#ex_kaggle-house-scaling)):

<a id="kaggle-house-price-error-measure" name="kaggle-house-price-error-measure"></a>

```python
class KaggleHouse(d2l.DataModule):
    """Features and centered log prices, fitted on the training rows."""
    def __init__(self, raw_train, raw_val, batch_size=64):
        super().__init__()
        self.save_hyperparameters(ignore=['raw_train', 'raw_val'])
        self.X_train, self.X_val = preprocess(raw_train, raw_val)
        self.num_inputs = self.X_train.shape[1]
        log_price = lambda df: np.log(
            df['SalePrice'].to_numpy(np.float32)).reshape(-1, 1)
        self.offset = log_price(raw_train).mean()  # Mean log price
        self.y_train = log_price(raw_train) - self.offset
        self.y_val = (log_price(raw_val) - self.offset
                      if 'SalePrice' in raw_val else None)

    def get_dataloader(self, train):
        X, y = ((self.X_train, self.y_train) if train
                else (self.X_val, self.y_val))
        if y is None:  # No prices to validate against
            return None
        return self.get_tensorloader((d2l.tensor(X), d2l.tensor(y)), train)
```

### Model Selection via $K$-Fold Cross-Validation <a id="model-selection-via-k-fold-cross-validation" name="model-selection-via-k-fold-cross-validation"></a>

#### Shared 5-Fold Splits and the Linear Baseline <a id="shared-5-fold-splits-and-the-linear-baseline" name="shared-5-fold-splits-and-the-linear-baseline"></a>

With only $1{,}460$ labeled houses, a single $20\\%$ validation split ($292$ houses) has a fold-to-fold standard error of several hundredths in log-RMSE. Our `k_fold_data(raw, k)` helper partitions `raw` into $K$ random folds and builds a separate `KaggleHouse` data module for each round so validation folds never leak into the training feature statistics:

<a id="kaggle-house-price-k-fold-cross-validation-1" name="kaggle-house-price-k-fold-cross-validation-1"></a>

```python
def k_fold_data(raw, k):
    """Split the table raw into k random folds; one data module per round."""
    folds = np.array_split(np.random.default_rng().permutation(len(raw)), k)
    return [KaggleHouse(raw.drop(index=raw.index[f]), raw.iloc[f])
            for f in folds]
```

Given a list of pre-built `folds` and a model factory `make_model`, `k_fold` trains a fresh model on each fold for `max_epochs` epochs, averages the last five epochs of squared loss before taking the square root to damp single-epoch jitter, and prints the mean training and validation log-RMSEs across all folds:

<a id="kaggle-house-price-k-fold-cross-validation-2" name="kaggle-house-price-k-fold-cross-validation-2"></a>

```python
def k_fold(folds, make_model, max_epochs=100):
    """Train a fresh model in each round; return the RMSEs of every fold."""
    rmse = []
    for fold in folds:
        trainer = d2l.Trainer(max_epochs=max_epochs)
        trainer.board.display = False
        trainer.fit(make_model(fold.num_inputs), fold)
        rmse.append([np.mean(trainer.history[f'{split}_loss'][-5:]) ** 0.5
                     for split in ('train', 'val')])  # Last five epochs
    train, val = np.array(rmse).T
    print(f'training RMSE {train.mean():.3f}, validation RMSE '
          f'{val.mean():.3f} (folds {val.min():.3f} to {val.max():.3f})')
    return train, val
```

We now generate our shared 5-fold partition `folds` once so every candidate model below is evaluated on the exact same five training and validation splits:

<a id="kaggle-house-price-k-fold-cross-validation-3" name="kaggle-house-price-k-fold-cross-validation-3"></a>

```python
folds = k_fold_data(raw_train, 5)
```

First, let us define `make_linear` for our `d2l.LinearRegression` baseline ($100$ epochs, batch size $64$, learning rate $\eta = 0.02$):

<a id="kaggle-house-price-model-selection-linear" name="kaggle-house-price-model-selection-linear"></a>

```python
make_linear = lambda num_inputs: d2l.LinearRegression(lr=0.02)
```

Running `k_fold(folds, make_linear)` trains the unregularized linear baseline across all five folds and records its training and validation log-RMSE vectors in `linear`:

<a id="kaggle-house-price-a-linear-baseline-1" name="kaggle-house-price-a-linear-baseline-1"></a>

```python
linear = k_fold(folds, make_linear)
```

The linear baseline achieves a 5-fold validation log-RMSE of $\sim 0.15$ ($\sim 15\\%$ typical price error) vs. $\sim 0.11$ training log-RMSE.

#### An MLP with Weight Decay <a id="an-mlp-with-weight-decay" name="an-mlp-with-weight-decay"></a>

Now let us build `HouseMLP`: a one-hidden-layer MLP with $64$ ReLU units ($\sim 22{,}000$ parameters, or $\sim 19$ parameters per training house in a fold), He-initialized weights, and $\ell\_2$ weight decay `wd` applied exclusively to the weight matrices (excluding biases):

<a id="kaggle-house-price-mlp-model" name="kaggle-house-price-mlp-model"></a>

```python
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(1))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        weights = [p for p in self.parameters() if p.dim() > 1]
        biases = [p for p in self.parameters() if p.dim() == 1]
        return torch.optim.SGD([{'params': weights, 'weight_decay': self.wd},
                                {'params': biases}], lr=self.lr)

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

We now sweep `wd` across `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` on our shared 5-fold splits `folds` and plot the mean training and validation RMSEs against the linear baseline:

<a id="kaggle-house-price-mlp-select" name="kaggle-house-price-mlp-select"></a>

```python
wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
mlp = {}
for wd in wds:
    print(f'weight decay {wd}: ', end='')
    mlp[wd] = k_fold(folds, lambda num_inputs: make_mlp(num_inputs, wd))
d2l.plot(wds, [[mlp[wd][0].mean() for wd in wds],
               [mlp[wd][1].mean() for wd in wds], [linear[1].mean()] * 6],
         'weight decay', 'RMSE', xscale='log', fmts=('C0-o', 'C1-o', 'k:'),
         legend=['MLP, training', 'MLP, validation', 'linear, validation'],
         legend_loc='outside', figsize=(4.5, 3))
```

Selecting the weight decay `best` with the lowest 5-fold mean validation RMSE, we can also inspect the paired per-fold difference `mlp[best][1] - linear[1]` where fold-sampling noise cancels out:

<a id="kaggle-house-price-mlp-paired" name="kaggle-house-price-mlp-paired"></a>

```python
best = min(wds, key=lambda wd: mlp[wd][1].mean())
print(f'weight decay {best}: MLP minus linear, per fold',
      np.round(mlp[best][1] - linear[1], 3))
```

The cross-validation curve traces a textbook U-shape: weak weight decay (`wd = 0.001`) overfits the training folds (training RMSE $\sim 0.09$, validation RMSE $\sim 0.15$– $0.18$, worse than linear regression), intermediate weight decay (`wd = 0.03` or `0.1`) hits the sweet spot at validation RMSE $\sim 0.13$– $0.14$ (beating the linear baseline on most folds), and excessive decay (`wd = 0.3`) underfits.

### Submitting Predictions <a id="subsec_kaggle_submission" name="subsec_kaggle_submission"></a>

With the winning weight decay `best` selected by 5-fold cross-validation, we retrain `HouseMLP` on all $1{,}460$ labeled houses (or ensemble the 5 fold models; see Exercise [Fold ensembling versus retraining](#ex_kaggle-house-fold-ensemble)), add back the training mean log-price `data.offset`, exponentiate to dollar predictions, and save `submission.csv`:

<a id="kaggle-house-price-submitting-predictions-on-kaggle" name="kaggle-house-price-submitting-predictions-on-kaggle"></a>

```python
data = KaggleHouse(raw_train, raw_test)
model = make_mlp(data.num_inputs, wd=best)
trainer = d2l.Trainer(max_epochs=100)
trainer.board.display = False
trainer.fit(model, data)
log_price = d2l.numpy(model(d2l.tensor(data.X_val))).reshape(-1) + data.offset
submission = pd.DataFrame({'Id': raw_test['Id'],
                           'SalePrice': np.exp(log_price)})
submission.to_csv('submission.csv', index=False)
submission.head()
```

### Summary <a id="summary-7" name="summary-7"></a>

Real-world tabular regression hinges on disciplined, leakage-free preprocessing: dropping arbitrary row identifiers, recasting numeric category codes to strings, standardizing numerical columns with training-split means and standard deviations before zero-imputing missing entries, one-hot encoding categoricals with an explicit missingness indicator, and centering log-transformed targets around the training mean. Evaluating all candidate models on the same $K = 5$ cross-validation folds—each refitting its own preprocessor on its four training folds—cancels fold-sampling noise when comparing models head to head. On Ames Housing, tuning $\ell\_2$ weight decay moves a 22,000-parameter ReLU MLP from overfitting ($\sim 0.15$– $0.18$ log-RMSE) past the linear baseline ($\sim 0.15$) to $\sim 0.13$– $0.14$ log-RMSE, though gradient-boosted decision trees remain a strong competitor on heterogeneous tabular features (Exercise [Gradient-boosted trees](#ex_kaggle-house-trees)).

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_kaggle-house-mean-imputation" name="ex_kaggle-house-mean-imputation"></a>[code] **Mean imputation.** `preprocess` replaces every missing
   numerical value by the training-set mean of its column. Its call to
   `pd.get_dummies` with `dummy_na=True` also adds a missing-value
   indicator column for every categorical feature.
    1. Identify a numerical feature in this dataset whose missingness is not
       random with respect to the sale price.
    1. Explain what bias mean imputation alone would introduce for that
       feature, and in which direction it would shift the predictions for
       the affected houses. Then determine whether the indicator columns
       that `preprocess` already creates let a linear model remove this
       bias.
    1. Replace mean imputation by median imputation, and separately add a
       binary missingness indicator column for each imputed feature. Compare
       the cross-validated errors of the three variants.

    *Adapted from Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Exercise 2.*

1. <a id="ex_kaggle-house-scaling" name="ex_kaggle-house-scaling"></a>[code] **Scaling the features and the target.** Remove the
   standardization from `preprocess`. Because `fillna(0)` imputes the
   column mean only for standardized columns, fill missing numerical values
   with the training-set column means explicitly instead.
    1. Rerun the cross-validation of the linear model at the section's
       learning rate of $0.02$, and describe the training loss.
    1. Find, to within a factor of ten, the largest learning rate at which
       the unstandardized linear model trains without diverging. Compare
       its cross-validated error after $100$ epochs with that of the
       standardized pipeline, and explain both observations.
    1. Restore the standardization, but train on the log prices without
       subtracting their mean. Compare the cross-validated error after
       $100$ epochs with that of the centered targets, and explain the
       difference.
    1. With the section's pipeline, record the validation RMSE of the linear
       model and the mean of its residuals on the validation fold after
       every epoch. In the epochs where the RMSE jumps, what has moved?
       Every house has exactly 44 one-hot features equal to 1 (45 inputs
       equal to 1 if we count the bias). Explain why a step of SGD
       changes the mean prediction more than it changes any single weight,
       and check whether halving the learning rate removes the jumps.
1. <a id="ex_kaggle-house-trees" name="ex_kaggle-house-trees"></a>[code] **Gradient-boosted trees.** On tabular data like this,
   ensembles of decision trees often predict better than neural networks
   (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022). Fit a
   gradient-boosted tree model (for example scikit-learn's
   `GradientBoostingRegressor`, or XGBoost or LightGBM if installed) to the
   centered log prices of the training rows of each fold in `folds`, and
   compute its validation RMSE on each fold. Compare the average with those
   of this section's models. Which properties of the data favor trees?
1. [code] **Target leakage.** A feature that is recorded only after, or
   because of, the event being predicted inflates validation scores without
   helping a deployed model.
    1. Identify at least one raw feature in this dataset that could
       plausibly be filled in only after the sale, and explain why
       cross-validation does not catch the problem.
    1. Verify the mechanism empirically: add a synthetic feature equal to
       the log sale price plus small Gaussian noise, rerun the
       cross-validation, and report the change in the validation RMSE.

    *Adapted from Kaggle Learn,
    [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning),
    Exercise 7.*
1. <a id="ex_kaggle-house-fold-ensemble" name="ex_kaggle-house-fold-ensemble"></a>[code] **Fold ensembling versus retraining.**
   [Submitting Predictions](#subsec_kaggle_submission) retrains the selected MLP on all
   houses. Alternatively, the five models trained during cross-validation
   could each predict the test houses, with the preprocessing of their own
   round, and their log-price predictions could be averaged.
    1. Implement this fold ensemble and submit both its predictions and
       those of the retrained model. Compare the two leaderboard scores with
       each other and with the cross-validated RMSE.
    1. Each model of the ensemble was trained on four fifths of the houses.
       Why might the ensemble nevertheless predict better than the model
       retrained on all of them?
    1. Explain why the training error of the retrained model is not a
       substitute for the cross-validated estimate.
1. [code] **Target encoding.** ● *Target encoding* replaces each category
   of a categorical column by the mean log sale price of the training rows
   in that category, so that the feature occupies a single column instead
   of the one column per category that `preprocess` creates.
    1. Target-encode every categorical column with more than ten categories
       instead of one-hot encoding it, computing the category means from
       the training rows of each fold. Give a category that does not occur
       in those rows the overall mean, and standardize the encoded columns
       like the numerical features. Compare the cross-validated error with
       that of one-hot encoding.
    1. The encoding above computes each training row's value from a mean
       that includes that row's own label. Encode the training rows out of
       fold instead: split the training rows of each fold into five parts,
       and encode each part with category means computed from the other four
       parts. Compare the cross-validated error with that of the in-sample
       encoding, and explain how the size of a category affects the
       difference between the two encodings.

1. **Geometric averaging.** ● An ensemble of $K$ models that predict the log
   prices $z\_1, \ldots, z\_K$ of a house can average them before
   exponentiating, which amounts to a geometric mean in price space.
    1. Compare $\exp\bigl(\frac{1}{K}\sum\_{k=1}^K z\_k\bigr)$ with the
       price-space average $\frac{1}{K}\sum\_{k=1}^K e^{z\_k}$. Show which of
       the two never exceeds the other, and state when they coincide.
    1. Let $\log y$ be the true log price of the house. Show that the
       log-space average satisfies

       $\displaystyle \Bigl(\log y - \frac{1}{K}\sum\_{k=1}^K z\_k\Bigr)^2 \leq \frac{1}{K}\sum\_{k=1}^K \left(\log y - z\_k\right)^2.$

       Determine whether the logarithm of the price-space average satisfies
       the same bound for all predictions $z\_1, \ldots, z\_K$.

[Discussions](https://d2l.discourse.group/t/107)
