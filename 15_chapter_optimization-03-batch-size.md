# Optimization Algorithms — Part 3 of 3

Part 3 of 3 of [Optimization Algorithms](15_chapter_optimization.md).

## Batch Size <a id="sec_batch_size" name="sec_batch_size"></a>

In practice, the minibatch size $b$ is often chosen to fill accelerator memory and then left untouched. Yet the moment we scale training across multiple GPUs, or trade wall-clock training time against total compute FLOPs, we face a fundamental question: if we double the minibatch size $b$ (doubling the parallel computation per step), does the run reach our target loss in half as many steps?

In [Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd), we saw that a minibatch of $b$ examples reduces the gradient sampling variance to $\mathrm{tr}(\boldsymbol{\Sigma})/b$. This implies two distinct regimes:

1. **Small-batch (noise-dominated) regime:** When sampling noise is larger than the true gradient, doubling $b$ halves the noise variance, allowing a larger learning rate that cuts the required step count $S(b)$ in half while keeping total examples processed $E(b) = b\\,S(b)$ constant (*perfect linear scaling*).
2. **Large-batch (curvature-dominated) regime:** Once $b$ is large enough that the minibatch gradient closely approximates the true full-batch gradient, further increasing $b$ yields diminishing reductions in $S(b)$ while multiplying the data and compute cost $E(b)$ linearly.

McCandlish et al. (2018) showed that the transition between these two regimes occurs at the **critical batch size** $b\_{\text{crit}}$, which is predicted by the **gradient-noise scale** $b\_{\text{noise}} = \mathrm{tr}(\boldsymbol{\Sigma}) / \\|\nabla f\\|^2$. In this section, we build a two-batch estimator for $b\_{\text{noise}}$, derive the step-versus-data trade-off frontier and the learning-rate scaling rules for SGD ($\eta \propto b$) and Adam ($\eta \propto \sqrt{b}$), and test both predictions on `TinyLM` and `FashionCNN`.

<a id="batch-size" name="batch-size"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="batch-size-1" name="batch-size-1"></a>

```python
import random
```

### The Gradient-Noise Scale <a id="the-gradient-noise-scale" name="the-gradient-noise-scale"></a>

#### Signal, Noise, and a Two-Batch Estimator <a id="subsec_batch-size-estimator" name="subsec_batch-size-estimator"></a>

Let $\nabla f(\mathbf{x})$ denote the exact full-dataset gradient and $\hat{\mathbf{g}}\_b$ denote a minibatch gradient averaged over $b$ independent examples, with per-example gradient covariance $\boldsymbol{\Sigma}$. Because $\mathbb{E}[\hat{\mathbf{g}}\_b] = \nabla f$ and $\mathbb{E}[\\|\hat{\mathbf{g}}\_b - \nabla f\\|^2] = \mathrm{tr}(\boldsymbol{\Sigma})/b$, the expected squared norm of the minibatch gradient decomposes into signal power $\\|\nabla f\\|^2$ plus noise power $\mathrm{tr}(\boldsymbol{\Sigma})/b$:

$$\mathbb{E}\big[\\|\hat{\mathbf{g}}\_b\\|^2\big] = \\|\nabla f\\|^2 + \frac{\mathrm{tr} \boldsymbol{\Sigma}}{b}.$$

<p align="right">(9.8.1)</p>

<a id="eq_sqnorm-bias" name="eq_sqnorm-bias"></a>

The signal power and noise power are equal at the **simple gradient-noise scale** (McCandlish et al., 2018):

$$b\_{\textrm{noise}} = \frac{\mathrm{tr} \boldsymbol{\Sigma}}{\\|\nabla f\\|^2}.$$

<p align="right">(9.8.2)</p>

<a id="eq_noise-scale" name="eq_noise-scale"></a>

We can estimate both $\mathrm{tr}\boldsymbol{\Sigma}$ and $\\|\nabla f\\|^2$ without a full pass over the dataset by measuring the mean squared gradient norm $N\_b = \mathbb{E}[\\|\hat{\mathbf{g}}\_b\\|^2]$ at two batch sizes $b\_{\text{s}} \lt  b\_{\text{l}}$ and solving the two-by-two linear system [Eq. 9.8.1](#eq_sqnorm-bias):

$$
\mathrm{tr} \boldsymbol{\Sigma} \approx
\frac{N\_{b\_{\textrm{s}}} - N\_{b\_{\textrm{l}}}}{1/b\_{\textrm{s}} - 1/b\_{\textrm{l}}},
\qquad
\\|\nabla f\\|^2 \approx
\frac{b\_{\textrm{l}} N\_{b\_{\textrm{l}}} - b\_{\textrm{s}} N\_{b\_{\textrm{s}}}}{b\_{\textrm{l}} - b\_{\textrm{s}}}.
$$

We first load WikiText-103 and Fashion-MNIST onto the accelerator and define the random minibatch samplers `sample_fashion(b)` and `sample_lm(b)`:

<a id="batch-size-a-two-batch-estimator-1" name="batch-size-a-two-batch-estimator-1"></a>

```python
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = (fashion.train.data.float() / 255).unsqueeze(1).to(device)
y_f = fashion.train.targets.to(device)

def sample_fashion(b):  # b random training images
    i = torch.randint(len(y_f), (b,), device=device)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(device), Y.to(device)
```

Using these samplers, we save the cross-entropy helper `ce_loss`, the parameter-wide squared gradient norm `grad_sq_norm`, and the two-batch estimator `noise_scale` in `d2l`:

<a id="batch-size-a-two-batch-estimator-2" name="batch-size-a-two-batch-estimator-2"></a>

```python
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           Y.reshape(-1))

def grad_sq_norm(model, X, Y):  #@save
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = torch.autograd.grad(ce_loss(model, X, Y),
                                list(model.parameters()))
    return sum((g ** 2).sum() for g in grads)

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return torch.stack([grad_sq_norm(model, *sample(b))
                            for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return (tr_sigma / sq_norm).item()
```

We now evaluate `noise_scale` on `TinyLM` ($b\_{\text{s}} = 8, b\_{\text{l}} = 256$) at initialization and again after $500$ steps of Adam ($\eta = 3 \times 10^{-3}$):

<a id="batch-size-a-two-batch-estimator-4" name="batch-size-a-two-batch-estimator-4"></a>

```python
lm = d2l.TinyLM(len(data.vocab)).to(device)
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = torch.optim.Adam(lm.parameters(), lr=0.003)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

Does the noise scale of a convolutional network on images grow in the same way? We repeat the measurement on `FashionCNN`, with the default $b\_{\text{s}} = 16$ and $b\_{\text{l}} = 2{,}048$ images, at initialization and after $200$ steps of Adam ($\eta = 0.004$, the rate the sweep below uses at $b = 256$):

<a id="batch-size-signal-noise-and-a-two-batch-estimator-1" name="batch-size-signal-noise-and-a-two-batch-estimator-1"></a>

```python
cnn = d2l.FashionCNN().to(device)
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.004)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

On `TinyLM` at initialization, every window demands the same coarse unigram adjustment, so the signal $\\|\nabla f\\|^2$ is large and $b\_{\text{noise}} \approx 2$ sequences. Once common byte statistics are learned (by step $500$), $\\|\nabla f\\|^2$ drops while inter-sequence variance $\mathrm{tr}\boldsymbol{\Sigma}$ persists, causing $b\_{\text{noise}}$ to grow more than tenfold to $\sim 50\text{--}150$ sequences.

`FashionCNN` behaves differently. Its ten classes are balanced, so an untrained network finds no adjustment that every image agrees on, and the noise scale is of the order of $100$ images from the first step. Over the $200$ steps the estimate moves by less than a factor of two, in either direction depending on the run, and stays of the order of $100$ images.

### Batch Size, Step Efficiency, and Learning-Rate Scaling <a id="batch-size-step-efficiency-and-learning-rate-scaling" name="batch-size-step-efficiency-and-learning-rate-scaling"></a>

#### Optimal Step Size and the Efficiency Frontier <a id="optimal-step-size-and-the-efficiency-frontier" name="optimal-step-size-and-the-efficiency-frontier"></a>

Taking expectations of the $L$-smooth descent bound $f(\mathbf{x} - \eta\hat{\mathbf{g}}\_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}\_b + \frac{L}{2}\eta^2\\|\hat{\mathbf{g}}\_b\\|^2$ and substituting [Eq. 9.8.1](#eq_sqnorm-bias) gives

$$
\mathbb{E}\big[f(\mathbf{x} - \eta\\, \hat{\mathbf{g}}\_b)\big] - f(\mathbf{x})
\leq -\eta\\, \\|\nabla f\\|^2
+ \frac{L}{2}\\, \eta^2 \Big(\\|\nabla f\\|^2 + \frac{\mathrm{tr} \boldsymbol{\Sigma}}{b}\Big).
$$

<p align="right">(9.8.3)</p>

<a id="eq_noisy-step" name="eq_noisy-step"></a>

Minimizing the right-hand side over $\eta$ yields the optimal step size $\eta\_{\text{opt}}(b)$ and single-step guaranteed decrease:

$$
\begin{aligned}
\eta\_{\textrm{opt}}(b) &= \frac{1}{L} \cdot \frac{1}{1 + b\_{\textrm{noise}} / b}, \\
f(\mathbf{x}) - \mathbb{E}\big[f(\mathbf{x} - \eta\_{\textrm{opt}}\\, \hat{\mathbf{g}}\_b)\big]
&\geq \frac{\\|\nabla f\\|^2}{2L} \cdot \frac{1}{1 + b\_{\textrm{noise}} / b}.
\end{aligned}
$$

<p align="right">(9.8.4)</p>

<a id="eq_best-step" name="eq_best-step"></a>

*(Replacing the scalar smoothness bound $L\mathbf{I}$ with the local Hessian $\mathbf{H}$ yields the exact same expressions with the curvature-weighted noise scale $\mathrm{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ (McCandlish et al., 2018), for which $b\_{\text{noise}}$ in [Eq. 9.8.2](#eq_noise-scale) serves as a Hessian-free proxy.)*

Because each step at batch size $b$ makes a fraction $(1 + b\_{\text{noise}}/b)^{-1}$ of the progress of an exact full-batch step, reaching a target loss that requires $S\_{\min}$ full-batch steps takes $S(b)$ steps and $E(b) = b\\,S(b)$ total training examples:

$$
\frac{S(b)}{S\_{\min}} = 1 + \frac{b\_{\textrm{noise}}}{b},
\qquad
\frac{E(b)}{E\_{\min}} = 1 + \frac{b}{b\_{\textrm{noise}}},
$$

<p align="right">(9.8.5)</p>

<a id="eq_steps-examples" name="eq_steps-examples"></a>

where $E\_{\min} = b\_{\text{noise}} S\_{\min}$ is the minimal data budget achieved in the small-batch limit $b \ll b\_{\text{noise}}$. At the **critical batch size** $b\_{\text{crit}} = b\_{\text{noise}}$, both the step count and the example count equal twice their theoretical minimum ($S = 2S\_{\min}, E = 2E\_{\min}$), marking the knee of the Pareto frontier $((E/E\_{\min} - 1)(S/S\_{\min} - 1) = 1$).

#### Linear vs. Square-Root Learning-Rate Scaling <a id="subsec_batch-size-limits" name="subsec_batch-size-limits"></a>

When increasing the batch size from $b\_0$ to $b$ in the noise-dominated regime ($b\_0, b \ll b\_{\text{noise}}$), how must the learning rate $\eta$ scale?

* **SGD and Momentum (linear scaling):** From [Eq. 9.8.4](#eq_best-step), when $b \ll b\_{\text{noise}}$, $\eta\_{\text{opt}}(b) \approx \frac{b}{L b\_{\text{noise}}} \propto b$. Equivalently, $k$ steps of size $\eta\_0$ on batch size $b\_0$ match one step of size $k\eta\_0$ on batch size $k b\_0$ while preserving the stationary noise floor $\propto \eta / b$ (Goyal et al., 2017; Smith et al., 2018).
* **Adam and AdamW (square-root scaling):** In the noise-dominated regime where a coordinate gradient has mean $\bar{g}$ and standard deviation $\sigma / \sqrt{b}$, Adam normalizes the gradient by its RMS scale $\sqrt{\hat{v}\_t} \approx \sigma / \sqrt{b}$, yielding single-step drift $-\eta(\sqrt{b}/\sigma)\bar{g}$ and step noise $-\eta z$ ($z \sim \mathcal{N}(0, 1)$). Because the denominator $\sigma/\sqrt{b}$ already supplies a factor of $\sqrt{b/b\_0}$, matching the drift and cumulative variance of $k = b/b\_0$ small steps in a single large step requires scaling $\eta$ by $\sqrt{b/b\_0}$ (Malladi et al., 2022):

$$
\begin{aligned}
\eta(b) &= \frac{b}{b\_0}\\, \eta\_0 \\;\\; \textrm{(SGD)}, \\
\eta(b) &= \sqrt{\frac{b}{b\_0}}\\, \eta\_0 \\;\\; \textrm{(Adam / AdamW)}.
\end{aligned}
$$

<p align="right">(9.8.6)</p>

<a id="eq_lr-rules" name="eq_lr-rules"></a>

Once $b$ exceeds $b\_{\text{crit}}$, gradient noise no longer dominates the denominator and the optimal learning rate saturates at the deterministic curvature limit rather than continuing to grow with $b$ (Shallue et al., 2019).

### Empirical Verification: Steps to Target and Scaling Rules <a id="subsec_batch-size-steps" name="subsec_batch-size-steps"></a>

To measure the steps $S(b)$ required to reach a fixed held-out loss target, we first define `eval_loss` to evaluate `ce_loss` over validation tensors in chunks of $4{,}096$ examples:

<a id="batch-size-steps-to-a-target" name="batch-size-steps-to-a-target"></a>

```python
def eval_loss(model, X, Y, chunk=4096):
    with torch.inference_mode():
        return torch.stack([ce_loss(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean().item()
```

The stopping harness `train_to_target` checks `eval_loss` every `eval_every` steps inside `d2l.train_steps` and returns the step count at which `target` is reached (or `inf` if `max_steps` is exhausted):

<a id="batch-size-steps-to-a-target-1" name="batch-size-steps-to-a-target-1"></a>

```python
def train_to_target(model, data, optimizer, X_eval, Y_eval, target,
                    max_steps, eval_every=10):
    """Return the number of steps until the eval loss reaches target."""
    def reached(step):
        return (step % eval_every == 0
                and eval_loss(model, X_eval, Y_eval) <= target)
    steps = len(d2l.train_steps(model, data, optimizer, max_steps,
                                stop=reached))
    return steps if reached(steps) else float('inf')
```

We first run `train_to_target` on `TinyLM` (target validation loss $1.9$ nats/byte) across $b \in \\{4, 16, 64, 256\\}$ sequences from a shared initialization, scaling the Adam learning rate as $\eta = 0.003\sqrt{b / 64}$:

<a id="batch-size-the-language-model" name="batch-size-the-language-model"></a>

```python
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = (t.to(device) for t in data.windows(data.val,
                                                   starts[::8][:2048]))
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in lm_bs:
    torch.manual_seed(seed)
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=0.003 * math.sqrt(b / 64))
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

We repeat the step-to-target sweep on `FashionCNN` (target loss $0.35$) across $b \in \\{8, 32, 128, 512, 2048\\}$ images, scaling $\eta = 0.004\sqrt{\min(b, 512)/256}$ up to $b = 512$:

<a id="batch-size-the-cnn" name="batch-size-the-cnn"></a>

```python
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in cnn_bs:
    torch.manual_seed(seed)
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN().to(device)
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

Because $S(b) = S\_{\min}(1 + b\_{\text{crit}}/b)$ is linear in $1/b$, `fit_steps` extracts the asymptotic step floor $S\_{\min}$ and empirical critical batch size $b\_{\text{crit}}$ for both models via weighted least squares:

<a id="batch-size-the-critical-batch-size-1" name="batch-size-the-critical-batch-size-1"></a>

```python
def fit_steps(bs, steps):
    """Fit S(b) = S_min (1 + b_crit / b) by least squares in 1/b."""
    b, S = np.array(bs, dtype=float), np.array(steps, dtype=float)
    ok = np.isfinite(S)  # Leave out runs that never reached the target
    slope, S_min = np.polyfit(1 / b[ok], S[ok], 1, w=1 / S[ok])
    assert S_min > 0, 'step counts never level off: no floor to fit'
    return S_min, slope / S_min

fits = {'TinyLM': fit_steps(lm_bs, lm_steps),
        'FashionCNN': fit_steps(cnn_bs, cnn_steps)}
for name, (S_min, b_crit) in fits.items():
    print(f'{name:10s}  S_min = {S_min:4.0f} steps  b_crit = {b_crit:4.0f}')
```

Normalizing each run's example count $E(b) = b\\,S(b)$ by $E\_{\min} = b\_{\text{crit}} S\_{\min}$ and step count by $S\_{\min}$ plots both models against the universal Pareto frontier [Eq. 9.8.5](#eq_steps-examples):

<a id="batch-size-the-bill-in-examples" name="batch-size-the-bill-in-examples"></a>

```python
x = np.logspace(0.005, 1.3, 100)  # E / E_min along the model curve
xs, ys = [x], [1 + 1 / (x - 1)]
for (S_min, b_crit), bs, steps in zip(fits.values(), (lm_bs, cnn_bs),
                                      (lm_steps, cnn_steps)):
    xs.append([b * S / (b_crit * S_min) for b, S in zip(bs, steps)])
    ys.append([S / S_min for S in steps])
d2l.plot(xs, ys, 'examples / minimum', 'steps / minimum', xscale='log',
         yscale='log', fmts=('-', 'o', 's'),
         legend=['model', 'TinyLM', 'FashionCNN'])
```

Both architectures fall near the universal curve $(E/E\_{\min} - 1)(S/S\_{\min} - 1) = 1$ (a point close to $E = E\_{\min}$ sits on the curve's steep wall, where a small error in the measured step count moves it far up or down) with fitted critical batch sizes $b\_{\text{crit}} \sim 100$ sequences for `TinyLM` and $b\_{\text{crit}} \sim 200\text{--}400$ images for `FashionCNN`. For `TinyLM` the fit agrees with the two-batch estimate of $b\_{\text{noise}}$ measured above, somewhat under $100$ sequences. For `FashionCNN` it is two to four times the estimate of about $100$ images. The simple noise scale ignores curvature, so it gives the order of magnitude of $b\_{\text{crit}}$ and not its value.

Finally, we directly verify the linear ($\eta \propto b$) versus square-root ($\eta \propto \sqrt{b}$) learning-rate scaling rules [Eq. 9.8.6](#eq_lr-rules) on `FashionCNN` at a fixed data budget of $12{,}800$ images ($1/5$ epoch). The helper `final_loss_at` runs `d2l.lr_sweep` for `num_examples // b` steps at batch size `b` and returns the terminal losses averaged over the final quarter of each run:

<a id="batch-size-learning-rate-rules-1" name="batch-size-learning-rate-rules-1"></a>

```python
def final_loss_at(make_optimizer, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_optimizer,
                             d2l.FashionMNIST(batch_size=b), lrs, seed,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

Under SGD with momentum ($\beta = 0.9$), increasing the batch size $8\times$ from $b = 8$ to $b = 64$ across `sgd_lrs` shifts the optimal learning rate rightward by $4\text{--}8\times$ (at $b = 64$ the final loss is nearly flat between $\eta = 0.05$ and $0.1$):

<a id="batch-size-learning-rate-rules-2" name="batch-size-learning-rate-rules-2"></a>

```python
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
seed = random.getrandbits(32)
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

By contrast, increasing the batch size $64\times$ from $b = 2$ to $b = 128$ under Adam across `adam_lrs` shifts the optimal learning rate by only $4\text{--}8\times$ ($2$ to $3$ grid steps of $2\times$), matching $\sqrt{64} = 8\times$ rather than $64\times$:

<a id="batch-size-learning-rate-rules-3" name="batch-size-learning-rate-rules-3"></a>

```python
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seed = random.getrandbits(32)
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

#### Practical Procedure for Selecting Batch Size <a id="practical-procedure-for-selecting-batch-size" name="practical-procedure-for-selecting-batch-size"></a>

1. **Saturate hardware arithmetic first:** Increase $b$ at least until per-step execution time begins to scale linearly with $b$ ([Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)).
2. **Estimate $b\_{\text{noise}}$ post-warmup:** Measure `noise_scale` after the initial loss drop (e.g., a few hundred steps into training), as $b\_{\text{noise}}$ can start very small at initialization and grow by $1\text{--}2$ orders of magnitude during training, as it did for `TinyLM` (motivating batch-size warmup ramps in large pretraining runs such as GPT-3 (Brown, 2020)).
3. **Position $b$ relative to $b\_{\text{crit}} \approx b\_{\text{noise}}$:** When compute/data is the bottleneck, choose $b \lesssim 0.3\\,b\_{\text{crit}}$; when wall-clock time across parallel accelerators is the bottleneck, choose $b \approx b\_{\text{crit}}$ (where $S = 2S\_{\min}$ and $E = 2E\_{\min}$), and avoid $b \gg b\_{\text{crit}}$.
4. **Scale $\eta$ via [Eq. 9.8.6](#eq_lr-rules):** Scale $\eta \propto b$ for SGD/Momentum and $\eta \propto \sqrt{b}$ for AdamW up to $b\_{\text{crit}}$, paired with linear warmup ([Learning-Rate Warmup](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-warmup)).

### Summary <a id="summary-8" name="summary-8"></a>

The **gradient-noise scale** $b\_{\text{noise}} = \mathrm{tr}(\boldsymbol{\Sigma}) / \\|\nabla f\\|^2$ marks the batch size at which sampling noise power equals signal power, and can be estimated online without full-dataset passes from squared gradient norms at two batch sizes $b\_{\text{s}} \lt  b\_{\text{l}}$ ([Eq. 9.8.1](#eq_sqnorm-bias)). Under tuned learning rates, the steps $S(b)$ and examples $E(b) = b\\,S(b)$ required to reach a target loss follow the hyperbolic trade-off $S(b)/S\_{\min} = 1 + b\_{\text{crit}}/b$ and $E(b)/E\_{\min} = 1 + b/b\_{\text{crit}}$ around the knee $b\_{\text{crit}} \approx b\_{\text{noise}}$, separating a data-efficient small-batch regime ($b \ll b\_{\text{crit}}$) from a step-saturated large-batch regime ($b \gg b\_{\text{crit}}$). Below $b\_{\text{crit}}$, the optimal learning rate scales linearly ($\eta \propto b$) for SGD and momentum and as the square root ($\eta \propto \sqrt{b}$) for Adam and AdamW, leveling off once $b$ passes $b\_{\text{crit}}$.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_batch-size-fixed-rate" name="ex_batch-size-fixed-rate"></a>**Larger batch size at an unchanged learning rate.** Using [Eq. 9.8.3](#eq_noisy-step) and [Eq. 9.8.4](#eq_best-step), show that if $\eta$ is held fixed at $\eta\_0 = \eta\_{\text{opt}}(b\_0)$ while the batch size is increased to $b \gt  b\_0$, the guaranteed single-step decrease improves by factor $2 - (1 + b\_{\text{noise}}/b)/(1 + b\_{\text{noise}}/b\_0) \lt  2$, never more than doubling even as $b \to \infty$.

1. <a id="ex_batch-size-time-optimal-compute-optimal" name="ex_batch-size-time-optimal-compute-optimal"></a>**Time-optimal vs. compute-optimal batch size.** If one step at batch size $b$ takes wall-clock time $t(b) = t\_0(1 + b/b\_{\text{sat}})$, use [Eq. 9.8.5](#eq_steps-examples) to derive the batch size $b^\star$ that minimizes total wall-clock time $T(b) = t(b)S(b)$ and compute its data overhead $E(b^\star)/E\_{\min}$.

1. <a id="ex_batch-size-noise-scale-over-training" name="ex_batch-size-noise-scale-over-training"></a>[code] **Evolution of signal and noise over training.** Modify `noise_scale` to return $\mathrm{tr}\boldsymbol{\Sigma}$, $\\|\nabla f\\|^2$, and their ratio $b\_{\text{noise}}$ separately, track all three on `TinyLM` at steps $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$, and verify that the $100\times$ growth in $b\_{\text{noise}}$ is driven primarily by the drop in signal $\\|\nabla f\\|^2$ rather than an increase in $\mathrm{tr}\boldsymbol{\Sigma}$.

1. <a id="ex_batch-size-past-elbow" name="ex_batch-size-past-elbow"></a>[code] **Scaling past the critical batch size.** Extend the `TinyLM` step-to-target sweep of [Empirical Verification: Steps to Target and Scaling Rules](#subsec_batch-size-steps) to $b = 1{,}024$ under the square-root rule $\eta \propto \sqrt{b}$ versus clamping $\eta$ at its $b = 256$ value, and explain why continuing to scale $\eta$ above $b\_{\text{crit}}$ degrades convergence.

[Discussions](https://d2l.discourse.group/t/36765)

## Scaling Up <a id="sec_scaling" name="sec_scaling"></a>

Neural networks are developed at small scale and deployed at large scale. Because a multi-billion-parameter pretraining run cannot afford a grid search over learning rates, practitioners tune hyperparameters on a small **proxy model** of the same architectural family and transfer them to the target scale.

Under the **standard parametrization** (SP) used by default in deep learning frameworks, where layer weights are initialized with variance $1/\text{fan-in}$ and all layers share a single global learning rate $\eta$, the optimal learning rate *does not transfer across model width*. As layer width $n$ increases, a single Adam step changes hidden-layer pre-activations by $O(\eta n)$ because the $n$ terms in the matrix-vector product $\Delta\mathbf{W}\\,\mathbf{h}$ align in sign with the incoming activations $\mathbf{h}$. Consequently, the optimal learning rate drifts downward as the model widens.

The **Maximal Update Parametrization** ($\mu\text{P}$, Yang & Hu (2021); Yang et al. (2022)) eliminates this drift by scaling the learning rate and output multiplier of each layer according to its fan-in and fan-out growth, ensuring that every hidden layer experiences $\Theta(1)$ feature updates as width $n \to \infty$. In this section, we measure the learning-rate drift under SP across a $64\times$ range of MLP widths ($n = 128$ to $8{,}192$), derive the first-step scaling rule, implement $\mu\text{P}$ and verify it with the one-step **coordinate check** (Yang et al., 2022; Dey et al., 2024), demonstrate zero-shot learning-rate transfer across widths, and extend the rules to Transformers, spectral-norm optimizers, and depth.

<a id="scaling-scaling-up" name="scaling-scaling-up"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="scaling-scaling-up-1" name="scaling-scaling-up-1"></a>

```python
import random
```

### Learning Rate and Width Under Standard Parametrization <a id="learning-rate-and-width-under-standard-parametrization" name="learning-rate-and-width-under-standard-parametrization"></a>

#### A Family of Widths and Learning-Rate Drift <a id="subsec_scaling-sweep" name="subsec_scaling-sweep"></a>

Consider a three-hidden-layer ReLU MLP on Fashion-MNIST whose hidden width $n$ varies across $\\{128, 512, 2048, 8192\\}$ (from $1.35 \times 10^5$ to $1.41 \times 10^8$ parameters). Note how each weight matrix scales with $n$:

* **Input layer (`fc_in`, $784 \to n$):** fan-in is fixed ($784$), fan-out grows with $n$.
* **Hidden layers (`fc_h1`, `fc_h2`, $n \to n$):** both fan-in and fan-out grow with $n$.
* **Output readout (`fc_out`, $n \to 10$):** fan-in grows with $n$, fan-out is fixed ($10$).

Under standard parametrization (SP), every weight matrix is initialized from $\mathcal{N}(0, 1/\text{fan-in})$, biases are initialized to zero, and all parameters share a single Adam learning rate $\eta$. We first flatten and normalize the $60{,}000$ Fashion-MNIST training images onto the accelerator:

<a id="scaling-a-family-of-widths-1" name="scaling-a-family-of-widths-1"></a>

```python
fashion = d2l.FashionMNIST()
device = d2l.try_gpu()
X = (fashion.train.data.float().reshape(-1, 784) / 255).to(device)
Y = fashion.train.targets.to(device)
```

Next we define `MLP(width)` with layers $784 \to n \to n \to n \to 10$ initialized with standard deviation $\text{fan-in}^{-1/2}$ and a single Adam learning rate across all parameters:

<a id="scaling-a-family-of-widths-2" name="scaling-a-family-of-widths-2"></a>

```python
class MLP(nn.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width):
        super().__init__()
        self.fc_in = nn.Linear(784, width)
        self.fc_h1 = nn.Linear(width, width)
        self.fc_h2 = nn.Linear(width, width)
        self.fc_out = nn.Linear(width, 10)
        for lin in (self.fc_in, self.fc_h1, self.fc_h2, self.fc_out):
            nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
            nn.init.zeros_(lin.bias)

    def features(self, X):
        h = F.relu(self.fc_h1(F.relu(self.fc_in(X))))
        return F.relu(self.fc_h2(h))

    def forward(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return torch.optim.Adam(self.parameters(), lr)
```

To measure how the optimal learning rate varies with width $n$, `train_mlp` trains `arch(width)` for $400$ steps of Adam ($b = 512$) and returns the mean loss over the final $50$ steps (capped at $2.5$ for diverged runs):

<a id="scaling-a-family-of-widths-3" name="scaling-a-family-of-widths-3"></a>

```python
def train_step(model, optimizer, Xb, Yb):
    loss = F.cross_entropy(model(Xb), Yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    torch.manual_seed(seed)
    model = arch(width).to(device)
    optimizer = model.configure_adam(lr)
    idx = torch.as_tensor(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)), device=device)
    losses = torch.stack([train_step(model, optimizer, X[i], Y[i])
                          for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

The helpers `sweep`, `print_optimum`, and `plot_sweep` evaluate `train_mlp` across a grid of widths, learning rates, and seeds, fit the log–log slope of the optimal learning rate $\eta^\star(n)$ versus $n$, and plot the seed-averaged loss curves:

<a id="scaling-learning-rate-sweep-1" name="scaling-learning-rate-sweep-1"></a>

```python
def sweep(arch, widths, lrs, seeds):
    """Score of every width and learning rate, one column per seed."""
    return {w: np.array([[train_mlp(arch, w, lr, s) for s in seeds]
                         for lr in lrs]) for w in widths}

def print_optimum(loss, lrs):
    """Best rate of the seed-averaged loss per width; slope in log-log."""
    widths = list(loss)
    best = [lrs[loss[w].mean(1).argmin()] for w in widths]
    slope = np.polyfit(np.log(widths), np.log(best), 1)[0]
    print('best lr:', '  '.join(f'{lr:.1e}' for lr in best),
          f'   slope {slope:+.2f}')

def plot_sweep(loss, lrs):
    d2l.plot(lrs, [l.mean(1) for l in loss.values()], 'learning rate',
             'training loss', xscale='log', ylim=[0.2, 0.8],
             legend=[f'width {w}' for w in loss])
```

We now execute `sweep` on `MLP` across widths $n \in \\{128, 512, 2048, 8192\\}$ and $10$ log-spaced learning rates $\eta \in \\{2^{-14}, \ldots, 2^{-5}\\}$ over two shared seeds:

<a id="scaling-the-sweep" name="scaling-the-sweep"></a>

```python
widths = [128, 512, 2048, 8192]
lrs = [2.0 ** k for k in range(-14, -4)]
seeds = [random.getrandbits(32) for _ in range(2)]  # Shared by every sweep
sp_loss = sweep(MLP, widths, lrs, seeds)
print_optimum(sp_loss, lrs)
plot_sweep(sp_loss, lrs)
```

Under standard parametrization, the U-shaped loss curves shift steadily to the left as width grows: the optimal learning rate drops $16$–$32\times$ (from $\sim 3.9 \times 10^{-3}$ at width $128$ to $\sim 1$–$2 \times 10^{-4}$ at width $8{,}192$, a log–log slope of $-0.7$ to $-0.8$). Applying the width-$128$ optimal learning rate directly to the width-$8{,}192$ model pushes it far up the unstable right arm of its curve, wiping out the benefit of the $1{,}000\times$ larger parameter count.

#### Optimal Learning Rate Drift on the First Adam Step <a id="optimal-learning-rate-drift-on-the-first-adam-step" name="optimal-learning-rate-drift-on-the-first-adam-step"></a>

To see why $\eta^\star$ must fall with width $n$, consider a square hidden weight matrix $\mathbf{W} \in \mathbb{R}^{n \times n}$ mapping activation vector $\mathbf{h} \in \mathbb{R}^n$ to $\mathbf{z} = \mathbf{W}\mathbf{h}$. Because $W\_{ij} \sim \mathcal{N}(0, 1/n)$ is independent of $\mathbf{h}$ at initialization, each coordinate $z\_i$ has variance $\Theta(1)$ independent of $n$.

For a single example with backpropagated output gradient $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$, the weight gradient is the outer product $\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$. On step $1$, Adam's bias-corrected update is $\Delta\mathbf{W} = -\eta\\,\mathrm{sign}(\mathbf{G}) = -\eta\\,\mathrm{sign}(\boldsymbol{\delta})\mathrm{sign}(\mathbf{h})^\top$. Evaluated on the same activation vector $\mathbf{h}$, the resulting shift in pre-activation $z\_i$ is

$$
\begin{aligned}
(\Delta\mathbf{W}\\, \mathbf{h})\_i
&= -\eta \sum\_{j=1}^{n} \mathrm{sign}(\delta\_i h\_j)\\, h\_j
= -\eta\\, \mathrm{sign}(\delta\_i) \sum\_{j=1}^{n} |h\_j| \\
&= -\eta\\, \mathrm{sign}(\delta\_i)\\, n\\, \overline{|h|},
\end{aligned}
$$

<p align="right">(9.9.1)</p>

<a id="eq_scaling_first_step" name="eq_scaling_first_step"></a>

where $\overline{|h|} = \frac{1}{n}\sum\_{j=1}^n |h\_j| = \Theta(1)$. Because $\Delta W\_{ij}$ is correlated with $h\_j$, all $n$ terms in the sum share the same sign and add coherently ($O(n)$) rather than cancelling like random-sign initialization terms ($O(\sqrt{n})$). To keep the feature update $(\Delta\mathbf{W}\\,\mathbf{h})\_i = \Theta(1)$ invariant to width $n$, the learning rate of a hidden matrix with fan-in $n$ must scale as **$\eta \propto 1/n$** (log–log slope $-1$; the empirical slope of $-0.7$ to $-0.8$ on the full MLP reflects a compromise between the $n \times n$ hidden matrices and the fixed-fan-in input layer and biases).

### Maximal Update Parametrization ($\mu\text{P}$) <a id="maximal-update-parametrization" name="maximal-update-parametrization"></a>

#### The $\mu\text{P}$ Scaling Rules <a id="the-scaling-rules" name="the-scaling-rules"></a>

Rather than forcing a single global learning rate across layers with different fan-in scaling, **Maximal Update Parametrization** ($\mu\text{P}$, Yang & Hu (2021); Yang et al. (2022)) scales each layer relative to a reference **base width** $n\_{\text{base}}$ via the **width multiplier** $m = n / n\_{\text{base}}$ ([Table: Maximal Update Parametrization ($\mu\text{P}$) rules for Adam…](#tab_mup-rules)):

1. **Input weights and 1D biases/norms (fixed fan-in):** Keep initial variance $1/\text{fan-in}$ and learning rate $\eta$ unchanged.
2. **Hidden matrices (fan-in and fan-out $\propto n$):** Keep initial variance $1/\text{fan-in} = 1/n$ and scale the Adam learning rate as **$\eta / m$**, so that $(\eta / m)\\,n\\,\overline{|h|} = \eta\\,n\_{\text{base}}\\,\overline{|h|} = \Theta(1)$ at every width.
3. **Output readout matrix (fan-in $\propto n$, fixed fan-out):** Because both $\Delta\mathbf{W}\_{\text{out}}\\,\mathbf{h}$ and $\mathbf{W}\_{\text{out}}\\,\Delta\mathbf{h}$ sum $n$ correlated terms into the output logits, $\mathbf{W}\_{\text{out}}$ must have entry magnitude $O(1/n)$ rather than $O(1/\sqrt{n})$. Fixing the unscaled weight initialization variance at $1/n\_{\text{base}}$, multiplying the output logits by **$1/m$** in the forward pass, and keeping the Adam learning rate at $\eta$ ensures that both the effective output weights and their updates scale as $O(1/n)$, producing $\Theta(1)$ logit updates at every width.

Maximal Update Parametrization ($\mu\text{P}$) rules for Adam relative to base width $n\_{\textrm{base}}$ with width multiplier $m = n/n\_{\textrm{base}}$.

<a id="tab_mup-rules" name="tab_mup-rules"></a>

| Parameter group | Initial variance | Adam learning rate | Forward multiplier |
|:--|:--|:--|:--|
| Input weights & all biases | $1/\textrm{fan-in}$ (biases $0$) | $\eta$ | $1$ |
| Hidden matrices ($n \times n$) | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |
| Output readout ($n \times d\_{\text{out}}$) | $1/n\_{\textrm{base}}$ | $\eta$ | $1/m$ |

<a id="scaling-the-rules" name="scaling-the-rules"></a>

```python
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192):
        super().__init__(width)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        with torch.no_grad():
            self.fc_out.weight.mul_(self.m ** 0.5)

    def forward(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        hidden = [self.fc_h1.weight, self.fc_h2.weight]
        rest = [p for p in self.parameters()
                if not any(p is q for q in hidden)]
        return torch.optim.Adam([
            {'params': rest, 'lr': lr},
            {'params': hidden, 'lr': lr / self.m}])  # Rule 2: hidden LR / m
```

*(Setting `base_width=8192` makes `MuMLP` identical to `MLP` at the largest width $n = 8{,}192$, allowing direct comparison with the SP sweep above; in production, `base_width` is set to the small proxy width and $m \gt  1$ scales up to the target model.)*

#### The Coordinate Check and Learning-Rate Transfer <a id="subsec_scaling-coord-check" name="subsec_scaling-coord-check"></a>

To verify a $\mu\text{P}$ implementation before launching a sweep, the **coordinate check** (Yang et al., 2022; Dey et al., 2024) takes a single Adam step across widths $n \in \\{128, 256, \ldots, 8192\\}$ and measures the mean absolute activation $\overline{|h\_\ell|}$ of each layer via `activations` and `coord_check`:

<a id="scaling-the-coordinate-check-1" name="scaling-the-coordinate-check-1"></a>

```python
def activations(model, Xb):
    with torch.inference_mode():
        h1 = F.relu(model.fc_in(Xb))
        h2 = F.relu(model.fc_h1(h1))
        h3 = F.relu(model.fc_h2(h2))
        return [float(h.abs().mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        torch.manual_seed(seed)
        model = arch(width).to(device)
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

Running `coord_check` on the standard-parametrization `MLP` across seven widths $n \in \\{128, 256, \ldots, 8192\\}$ at width $128$'s optimal learning rate `lr_128` reveals severe activation blow-up with width:

<a id="scaling-the-coordinate-check-2" name="scaling-the-coordinate-check-2"></a>

```python
check_widths = [128 * 2 ** k for k in range(7)]  # 128 to 8,192
lr_128 = lrs[sp_loss[128].mean(1).argmin()]  # SP's best rate at width 128
sp_acts = coord_check(MLP, check_widths, lr_128, seeds[0])
d2l.plot(check_widths, list(sp_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

Running the exact same one-step `coord_check` on `MuMLP` at the base-width learning rate `lr_base` confirms that $\mu\text{P}$ keeps all three hidden layers and the output logits invariant across widths:

<a id="scaling-the-coordinate-check-3" name="scaling-the-coordinate-check-3"></a>

```python
lr_base = lrs[sp_loss[8192].mean(1).argmin()]  # Best at the base width
mup_acts = coord_check(MuMLP, check_widths, lr_base, seeds[0])
d2l.plot(check_widths, list(mup_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

Under SP (`MLP`), layer $2$, layer $3$ and the output logits approach $O(n)$, $O(n^2)$ and $O(n^3)$ growth at the widest widths (the logits rise about $1{,}000\times$ from width $128$ to width $8{,}192$ after a single step). Under $\mu\text{P}$ (`MuMLP`), every layer's activation and logit scale remains flat across all seven widths.

Repeating the $400$-step learning-rate sweep under $\mu\text{P}$ confirms that the optimal learning rate aligns across the entire $64\times$ width range:

<a id="scaling-learning-rate-transfer" name="scaling-learning-rate-transfer"></a>

```python
mup_loss = sweep(MuMLP, widths[:-1], lrs, seeds)
mup_loss[widths[-1]] = sp_loss[widths[-1]]  # At the base width muP is SP
print_optimum(mup_loss, lrs)
plot_sweep(mup_loss, lrs)
```

Finally, we compare the training loss achieved at width $8{,}192$ when transferring the learning rate tuned on the narrow width-$128$ proxy versus tuning directly at width $8{,}192$ under both SP and $\mu\text{P}$:

<a id="scaling-learning-rate-transfer-1" name="scaling-learning-rate-transfer-1"></a>

```python
for name, loss in (('SP', sp_loss), ('muP', mup_loss)):
    mean = {w: l.mean(1) for w, l in loss.items()}
    print(f'{name:3s} best loss per width:',
          '  '.join(f'{m.min():.3f}' for m in mean.values()))
    small, wide = widths[0], widths[-1]
    tuned, own = mean[small].argmin(), mean[wide].argmin()
    for label, i in ((f'the width-{small} lr', tuned), ('its own lr', own)):
        runs = '  '.join(f'{v:.3f}' for v in loss[wide][i])
        print(f'    width {wide} at {label:16s} {mean[wide][i]:.3f}'
              f'  (seeds {runs})')
```

Under $\mu\text{P}$, the log–log slope of $\eta^\star(n)$ collapses from $-0.7$ or steeper under SP to near zero (the optimum moves by at most one grid step across the $64\times$ width range): transferring the learning rate tuned at width $128$ directly to width $8{,}192$ incurs $\le 0.003$ nats of suboptimality (well below seed noise), compared to a $0.10\text{--}0.15$-nat penalty under SP.

### Extensions to Transformers and Spectral Optimizers <a id="extensions-to-transformers-and-spectral-optimizers" name="extensions-to-transformers-and-spectral-optimizers"></a>

#### $\mu\text{P}$ Rules for a Transformer <a id="rules-for-a-transformer" name="rules-for-a-transformer"></a>

Applying $\mu\text{P}$ to a Transformer such as `TinyLM` ([The Language Model TinyLM](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_tinylm)) with model dimension $d$ and width multiplier $m = d / d\_{\text{base}}$ follows the exact same fan-in/fan-out classification, with one additional rule for attention logits ([Table: Maximal Update Parametrization ($\mu\text{P}$) rules for a…](#tab_mup-transformer)): because learned query and key vectors align during training, their dot product $\mathbf{q}^\top\mathbf{k}$ over head dimension $d\_k \propto d$ grows as $O(d\_k)$, requiring attention scaling by $1/d\_k$ (an extra factor of $1/\sqrt{m}$ relative to standard $1/\sqrt{d\_k}$ scaling (Yang et al., 2022)).

Maximal Update Parametrization ($\mu\text{P}$) rules for a Transformer under Adam ($m = d/d\_{\textrm{base}}$).

<a id="tab_mup-transformer" name="tab_mup-transformer"></a>

| Component | Scaling reason | $\mu\text{P}$ rule |
|:--|:--|:--|
| Embeddings, 1D biases, LayerNorm scales/shifts | Fixed fan-in (lookup or elementwise) | Learning rate $\eta$ |
| Internal block matrices (`qkv`, `proj`, `mlp1`, `mlp2`) | Both fan-in and fan-out $\propto d$ | Learning rate $\eta/m$, init variance $1/\text{fan-in}$ |
| Output readout `head` | Fan-in $\propto d$, fixed vocabulary size $V$ | Init variance $1/d\_{\text{base}}$, logits $\times 1/m$, learning rate $\eta$ |
| Attention dot-product scores | Inner product of aligned $d\_k$-vectors | Scale scores by $1/d\_k$ (extra factor $1/\sqrt{m}$) |
| Residual branches, when the depth $L$ also grows | $L$ branch outputs add in the residual stream | Multiply each branch by $L\_{\text{base}}/L$ ([Depth, Weight Decay, and Finite Size](#subsec_scaling-depth)) |

#### The Spectral Scaling Condition and Muon <a id="the-spectral-scaling-condition-and-muon" name="the-spectral-scaling-condition-and-muon"></a>

As Yang et al. (2023) show, all $\mu\text{P}$ rules can be unified under a single operator-norm principle: for a layer mapping $\mathbf{h} \in \mathbb{R}^{d\_{\text{in}}}$ with $\\|\mathbf{h}\\|\_2 = \Theta(\sqrt{d\_{\text{in}}})$ to $\mathbf{z} \in \mathbb{R}^{d\_{\text{out}}}$ with $\\|\mathbf{z}\\|\_2 = \Theta(\sqrt{d\_{\text{out}}})$, preserving $\Theta(1)$ entrywise activations and updates requires both the weight matrix $\mathbf{W}$ and its update $\Delta\mathbf{W}$ to have spectral norm

$$
\\|\Delta\mathbf{W}\\|\_2 = \Theta\\!\left(\sqrt{\frac{d\_{\textrm{out}}}{d\_{\textrm{in}}}}\right).
$$

<p align="right">(9.9.2)</p>

<a id="eq_spectral_condition" name="eq_spectral_condition"></a>

For a square $n \times n$ hidden matrix, [Eq. 9.9.2](#eq_spectral_condition) requires $\\|\Delta\mathbf{W}\\|\_2 = \Theta(1)$. Under Adam, a rank-$1$ sign update has $\\|\Delta\mathbf{W}\\|\_2 = \Theta(\eta n)$, requiring $\eta \propto 1/n$. Under Muon ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)), the orthogonalized update $\mathrm{NS}\_5(\cdot)$ has unit spectral norm by construction; if scaled by $\sqrt{d\_{\text{out}}/d\_{\text{in}}}$ (Bernstein, 2025), its learning rate transfers across widths directly with no $1/m$ correction (whereas the AdamW-matched factor $0.2\sqrt{\max(d\_{\text{out}}, d\_{\text{in}})}$ of [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon) has spectral norm $\Theta(\eta\sqrt{n})$ and therefore scales as $\eta \propto 1/\sqrt{n}$; Exercise [Spectral norm condition across layers and optimizers](#ex_scaling-spectral)).

#### Depth, Weight Decay, and Finite Size <a id="subsec_scaling-depth" name="subsec_scaling-depth"></a>

So far we have varied the width alone. A real scale-up also adds layers, and under AdamW the weight decay has to follow whatever is done to the learning rate. Both need a rule of their own.

Consider depth first. In a network of $L$ residual blocks, the residual stream is the sum of $L$ branch outputs. If every branch contributes $\Theta(1)$, the sum grows with $L$, and so does the effect of one optimizer step, since every block moves the output. The remedy has the same form as the logit multiplier: multiply each residual branch by $(L\_{\text{base}}/L)^{\alpha}$. Two exponents have been proposed. With $\alpha = 1/2$ the branch outputs add like independent random terms, which they are at initialization (Bordelon et al., 2024; Yang et al., 2024). With $\alpha = 1$ they add like aligned terms, which they become once training has correlated them. This is the argument that gave the readout $1/n$ and not $1/\sqrt{n}$. Dey et al. (2025) find that in Transformers only $\alpha = 1$ keeps every block learning features as $L$ grows, and that the learning rate then transfers across depth as it does across width.

Weight decay comes next. Under AdamW, the decay timescale $\tau = 1/(\eta\lambda)$ sets how fast the weights approach their equilibrium norm ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)). A rule that divides a layer's learning rate by $m$ and leaves $\lambda$ alone makes that layer's $\tau$ grow $m$-fold, so the wide model is regularized differently from the small one it was tuned on. One consistent choice is to hold $\tau$ fixed: multiply $\lambda$ by $m$ wherever $\eta$ is divided by $m$ (Wang & Aitchison, 2025).

Finally, all of these rules are exact only in the limit of infinite size. At practical widths the optimum still drifts a little; in our own sweep it moved by one grid step. A transferred learning rate is therefore best used as the center of a narrow sweep at the target size, not as a substitute for one.

### Summary <a id="summary-9" name="summary-9"></a>

Under standard parametrization (SP), a single Adam step changes the output of a hidden layer with fan-in $n$ by $\Theta(\eta n)$, causing the optimal learning rate $\eta^\star(n)$ to drift downward as the network widens. **Maximal Update Parametrization ($\mu\text{P}$)** scales hidden-matrix learning rates by $1/m$ (where $m = n/n\_{\text{base}}$), fixes output-layer initialization variance at $1/n\_{\text{base}}$ while scaling logits by $1/m$, and scales Transformer attention scores by $1/d\_k$, achieving $\Theta(1)$ feature updates and zero-shot learning-rate transfer across widths. A one-step **coordinate check** verifies across a geometric progression of widths that layer activation magnitudes remain flat after an optimizer step. Extending hyperparameter transfer to full scale-ups additionally scales residual branches by $L\_{\text{base}}/L$ with depth and holds the AdamW decay timescale $\tau = 1/(\eta\lambda)$ constant as layer learning rates vary, providing an asymptotic anchor around which narrow target-scale sweeps can be centered.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. <a id="ex_scaling-breaking-mup" name="ex_scaling-breaking-mup"></a>[code] **Diagnosing broken $\mu\text{P}$ rules with the coordinate check.** Set `base_width=128` in `MuMLP` and use `coord_check` at `lr_128` to test three deliberate bugs one at a time: (a) omitting the $1/m$ logit multiplier, (b) omitting the $\eta/m$ hidden learning-rate scaling, and (c) scaling the hidden learning rate by $\eta/m^2$. Identify which errors `coord_check` catches immediately and why over-shrinking updates ($\eta/m^2$) requires a multi-step loss sweep to detect.

1. <a id="ex_scaling-base" name="ex_scaling-base"></a>[code] **Effect of the reference base width.** Rerun the $\mu\text{P}$ sweep with `base_width=128` across widths $\\{128, 512, 2048, 8192\\}$, verify that the log–log slope of $\eta^\star(n)$ remains near zero, and identify which constant ratio (input-to-hidden learning-rate ratio vs. initial logit scale) accounts for the loss difference at width $8{,}192$.

1. <a id="ex_scaling-spectral" name="ex_scaling-spectral"></a>**Spectral norm condition across layers and optimizers.** ● Using [Eq. 9.9.2](#eq_spectral_condition), verify that the $\mu\text{P}$ rules of [Table: Maximal Update Parametrization ($\mu\text{P}$) rules for Adam…](#tab_mup-rules) give input, hidden, and output layers updates of spectral norm $\Theta(\sqrt{d\_{\text{out}}/d\_{\text{in}}})$ under a rank-$1$ Adam step, and derive the width scaling of $\eta$ required for Muon ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)) on the four block matrices of `TinyLM`.

1. <a id="ex_scaling-tinylm" name="ex_scaling-tinylm"></a>[code] **Implementing $\mu\text{P}$ and the coordinate check on `TinyLM`.** ● Apply [Table: Maximal Update Parametrization ($\mu\text{P}$) rules for a…](#tab_mup-transformer) to `d2l.TinyLM` across `d_model` $\in \\{64, 128, 256, 512, 1024\\}$ (`num_heads=2`, `base_width=64`) and verify with a one-step coordinate check at $\eta = 3 \times 10^{-3}$ that all sublayer output and logit magnitudes remain flat with width.

[Discussions](https://d2l.discourse.group/t/36766)

## Practice <a id="sec_practice" name="sec_practice"></a>

In our small experiments so far, training took a few seconds per run, allowing us to sweep grids of learning rates and repeat runs whenever an update diverged. Production training runs are different: when a single training run takes days or weeks, most settings must be fixed in advance, a single unguarded gradient spike can corrupt hours of progress, and the final checkpoint must not depend on the luck of the last minibatch draw.

Even at extreme scale (such as the $540$-billion-parameter PaLM model trained across $6{,}144$ TPU chips, which experienced roughly $20$ sudden loss spikes despite active gradient clipping (Chowdhery, 2022)), reliable training rests on three operational pillars:

1. **Guards against transient instabilities:** Global-norm **gradient clipping** ([An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch)) caps anomalous steps under SGD and protects AdamW's second-moment accumulator $\mathbf{v}\_t$ from transient gradient spikes, paired with checkpoint-and-rewind recovery.
2. **Iterate smoothing:** Maintaining an **exponential moving average (EMA)** of model weights eliminates high-frequency noise-ball fluctuations without requiring a full learning-rate decay to zero.
3. **Systematic calibration from short proxy runs:** Selecting the batch size from device throughput and $b\_{\text{noise}}$ ([Section 9.8](#sec_batch_size)), adopting battle-tested optimizer defaults, and calibrating the peak learning rate on a short run ($10\\%$ of the horizon) before executing the full warmup-and-decay schedule ([Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)).

In this section, we examine each of these three pillars and assemble them into a complete end-to-end configuration for an untuned $3.3$-million-parameter, $4$-block `TinyLM`.

<a id="practice" name="practice"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="practice-1" name="practice-1"></a>

```python
import random
```

### Gradient Clipping and Spike Recovery <a id="gradient-clipping-and-spike-recovery" name="gradient-clipping-and-spike-recovery"></a>

As introduced for recurrent networks in [An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch), global-norm **gradient clipping** treats the concatenated gradient across all parameters as a single vector $\mathbf{g}$ and rescales it whenever its Euclidean norm $\\|\mathbf{g}\\|\_2$ exceeds a threshold $\theta$:

$$
\mathbf{g} \leftarrow \min\left(1,\\; \frac{\theta}{\\|\mathbf{g}\\|\_2}\right) \mathbf{g}.
$$

<p align="right">(9.10.1)</p>

<a id="eq_practice_clip" name="eq_practice_clip"></a>

Because the scaling factor $\theta / \\|\mathbf{g}\\|\_2$ is global, clipping preserves the relative direction across all layers while capping the Euclidean norm of the gradient entering the optimizer at $\theta$.

<a id="practice-gradient-clipping-1" name="practice-gradient-clipping-1"></a>

```python
class Clipped:
    """Clip the global gradient norm before every optimizer step."""
    def __init__(self, optimizer, params, max_norm=1.0):
        self.optimizer, self.params = optimizer, list(params)
        self.max_norm, self.norms = max_norm, []

    def step(self):
        self.norms.append(nn.utils.clip_grad_norm_(self.params, self.max_norm))
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()
```

#### Clipping as a Guard vs. a Constant Brake <a id="subsec_practice-nan" name="subsec_practice-nan"></a>

In [Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam), SGD with momentum $0.9$ on `TinyLM` diverged to `inf` at $\eta = 1.0$ within the first $20$ steps. Is $\eta = 1.0$ too large for the entire loss surface, or only during the initial transient steps where freshly initialized weights produce large gradients? We first load the `WikiText103` stream ($b = 64$, window length $64$):

<a id="practice-a-nan-averted-1" name="practice-a-nan-averted-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

Next, `run(seed, lr, max_norm)` trains `TinyLM` for $2{,}000$ steps of SGD with momentum $0.9$ clipped at `max_norm`, returning both the step losses and the pre-clip gradient norms:

<a id="practice-preventing-a-numerical-failure-1" name="practice-preventing-a-numerical-failure-1"></a>

```python
new_seed = lambda: random.getrandbits(31)

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.TinyLM(len(data.vocab))
    optimizer = Clipped(torch.optim.SGD(model.parameters(), lr, momentum=0.9),
                        model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, torch.stack(optimizer.norms).cpu().numpy()
```

We now test $(\eta, \theta) \in \\{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\\}$ across two seeds, logging how many steps trigger clipping ($\\|\mathbf{g}\_t\\|\_2 \gt  \theta$), the last step on which clipping fires, and the median gradient norm:

<a id="practice-a-nan-averted-2" name="practice-a-nan-averted-2"></a>

```python
settings = [(1.0, math.inf), (1.0, 1.0), (0.3, math.inf), (3.0, 1.0)]
seeds, runs = [new_seed() for _ in range(2)], {}
print(f'{"lr":>4}{"clip at":>9}{"final loss":>12}{"steps clipped":>15}'
      f'{"last":>6}{"median norm":>13}{"largest / median":>18}')
for seed in seeds:
    for lr, max_norm in settings:
        losses, norms = runs[seed, lr, max_norm] = run(seed, lr, max_norm)
        line = f'{lr:4g}{max_norm:9g}{d2l.final_loss(losses):12.3f}'
        if max_norm < math.inf:
            fired = np.nonzero(norms > max_norm)[0]  # Steps clipping changed
            median = np.median(norms)
            line += (f'{len(fired):15d}{fired.max(initial=0):6d}{median:13.2f}'
                     f'{norms[100:].max() / median:18.1f}')  # After step 100
        print(line)
```

At $\eta = 1.0$, clipping at $\theta = 1.0$ fires on only the first few dozen steps (all before step $50$) and never fires again over the remaining $1{,}950$ steps (where the median gradient norm is $\sim 0.25$), rescuing the run from `inf` down to $\sim 1.61\text{--}1.64$ nats. Here clipping acts as a **guard**: it intervenes on $\lt 2\\%$ of steps to prevent early transient blow-up (and handle heavy-tailed gradient noise (Zhang et al., 2020)). By contrast, at $\eta = 3.0$, clipping fires on every step for as long as the gradient norm stays finite, and the run still fails to train (its loss stalls at $100\text{--}200$ nats or overflows to `inf`): when clipping is permanently active as a **brake**, the learning rate $\eta$ is simply too large (Godbole et al., 2023). In practice, set $\theta$ roughly $3\text{--}5\times$ above the steady-state median gradient norm (typically $\theta = 1.0$) and monitor the clipping fraction.

#### Clipping Under AdamW and Operational Spike Recovery <a id="subsec_practice-spikes" name="subsec_practice-spikes"></a>

Under AdamW ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)), a single anomalous gradient $g \gg \sqrt{v\_{t-1}}$ already produces a bounded step of at most $\eta(1-\beta\_1)/\sqrt{1-\beta\_2}$ ($\approx 3.2\\,\eta$ at $\beta\_2 = 0.999$, or $0.45\\,\eta$ at $\beta\_2 = 0.95$). Instead of bounding the immediate step, **clipping under AdamW protects the second-moment state $\mathbf{v}\_t$**: an unclipped $100\times$ gradient spike injects $(1-\beta\_2) \times 10^4$ times the normal squared gradient into $v\_t$, inflating the denominator $\sqrt{\hat{v}\_t}$ and paralyzing learning for the next $\sim 1/(1-\beta\_2)$ steps ($1{,}000$ steps at $\beta\_2 = 0.999$; $20$ steps at $\beta\_2 = 0.95$).

When a sudden loss spike occurs despite gradient clipping (and auxiliary logit regularizers such as PaLM's $z$-loss $10^{-4}\log^2(\sum\_j e^{o\_j})$; Exercise [Softmax logit drift and PaLM's $z$-loss](#ex_practice-logit-drift)), the standard operational remedy (Chowdhery, 2022; Zhang, 2022) is to **rewind to a checkpoint saved $\sim 100$ steps prior to the spike and skip the $200\text{--}500$ minibatches surrounding the trigger**, which requires checkpointing the model weights, optimizer moments $(\mathbf{m}\_t, \mathbf{v}\_t)$, scheduler step counter, and data-stream cursor at regular intervals.

### Weight Averaging (EMA) <a id="subsec_practice-weight-averaging" name="subsec_practice-weight-averaging"></a>

At a constant or non-zero learning rate, stochastic iterates fluctuate continuously around the optimum inside the noise ball ([Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)), where a mode of curvature $\lambda\_{\text{curv}}$ has autocorrelation time $\sim 1/(\eta\lambda\_{\text{curv}})$ steps. Maintaining an **exponential moving average (EMA)** $\bar{\mathbf{x}}\_t$ of the live parameters $\mathbf{x}\_t$ with decay coefficient $\alpha \in [0.99, 0.9999]$ (Polyak & Juditsky, 1992),

$$
\bar{\mathbf{x}}\_t = \alpha\\, \bar{\mathbf{x}}\_{t-1} + (1 - \alpha)\\, \mathbf{x}\_t,
$$

<p align="right">(9.10.2)</p>

<a id="eq_practice_ema" name="eq_practice_ema"></a>

averages over a trailing window of $1/(1-\alpha)$ steps to cancel noise-ball fluctuations at evaluation time without altering the live training trajectory.

We compare constant-rate SGD ($\eta = 0.3$) with and without weight EMA ($\alpha = 0.999$, window $1{,}000$ steps $\approx 4.2$ epochs, started after epoch $5$ to avoid initial lag) against cosine learning-rate decay over $15$ epochs ($3{,}525$ steps) on `FashionCNN`. First we load `FashionMNIST` ($b = 256$) and define the validation accuracy helper `test_acc`:

<a id="practice-weight-averaging-1" name="practice-weight-averaging-1"></a>

```python
fashion = d2l.FashionMNIST(batch_size=256)
num_epochs, num_batches = 15, len(fashion.train_dataloader())
test_acc = lambda model: d2l.evaluate_accuracy(model, fashion.val_dataloader())
```

Next we define the `warmup_cosine` schedule helper and a weight EMA:

PyTorch's `torch.optim.swa_utils.AveragedModel` keeps the EMA, so only the schedule needs defining here.

<a id="practice-weight-averaging-4" name="practice-weight-averaging-4"></a>

```python
def warmup_cosine(peak, warmup, num_steps):
    """A linear warmup to peak over warmup steps, then a cosine to zero."""
    def schedule(t):
        if t < warmup:
            return peak * t / warmup
        return peak * (1 + math.cos(math.pi * (t - warmup)
                                    / (num_steps - warmup))) / 2
    return schedule
```

The training loop `train_fashion` runs plain SGD under `schedule(t)` for `num_epochs=15` epochs, recording held-out test accuracy at the end of every epoch for both the live weights and their EMA (started at epoch `start=5`):

<a id="practice-averaging-at-a-constant-learning-rate-1" name="practice-averaging-at-a-constant-learning-rate-1"></a>

```python
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.FashionCNN().to(d2l.try_gpu())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    optimizer.register_step_post_hook(lambda *_: scheduler.step())
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    live, avg = [], []
    for epoch in range(num_epochs):
        if epoch == start:  # Its first update copies the current weights
            optimizer.register_step_post_hook(
                lambda *_: ema.update_parameters(model))
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(ema) if epoch >= start else math.nan)
    return live, avg
```

We run `train_fashion` across two seeds for both a constant learning rate ($\eta = 0.3$) and cosine decay ($\eta: 0.3 \to 0$), comparing the range of live accuracies over the last five epochs against the final EMA accuracy:

<a id="practice-weight-averaging-2" name="practice-weight-averaging-2"></a>

```python
schedules = {'constant rate': lambda t: 0.3,
             'cosine decay': warmup_cosine(0.3, 0, num_epochs * num_batches)}
cnn_seeds, curves = [new_seed() for _ in range(2)], {}
print(f'{"test accuracy":<15}{"live, last five epochs":>24}{"live, final":>13}'
      f'{"EMA, final":>12}')
for seed in cnn_seeds:
    for name, schedule in schedules.items():
        live, avg = curves[seed, name] = train_fashion(seed, schedule)
        print(f'{name:<15}{min(live[-5:]):15.3f} to {max(live[-5:]):.3f}'
              f'{live[-1]:13.3f}{avg[-1]:12.3f}')
```

Plotting the epoch-by-epoch test accuracy trajectories for the first seed visualizes how the constant-rate EMA eliminates the noise-ball jitter of the live weights:

<a id="practice-weight-averaging-3" name="practice-weight-averaging-3"></a>

```python
(live, avg), (decayed, _) = (curves[cnn_seeds[0], name] for name in schedules)
d2l.plot(list(range(1, num_epochs + 1)), [live, avg, decayed], 'epoch',
         'test accuracy', ylim=[0.85, 0.925], figsize=(5, 2.5),
         legend=['constant rate, live weights', 'constant rate, EMA',
                 'cosine decay, live weights'], legend_loc='outside')
```

At a constant learning rate, the live weights jitter over a test-accuracy band of a few percentage points across the last five epochs, and occasionally far more when a single epoch goes badly, whereas their EMA rises smoothly along the top of the band to about $91\\%$—matching the final accuracy of the cosine-decayed run without ever lowering the learning rate. Thus, during the constant plateau of a WSD schedule, weight EMA is a cheap approximation to a cooldown branch ([Branching Off the Plateau](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-branching)): it costs no extra steps. It is not a full replacement. On language models, averaging along the plateau recovers part of the cooldown gain, not all of it (Hagele et al., 2024).

### A Worked End-to-End Configuration <a id="a-worked-end-to-end-configuration" name="a-worked-end-to-end-configuration"></a>

We now synthesize the entire chapter to configure a $3{,}000$-step training run for an untuned $4$-block, width-$256$, $4$-head `TinyLM` ($3.3$ million parameters). [Table: Published optimizer configurations for four large language model…](#tab_practice_recipes) summarizes the published optimizer configurations of four frontier pretraining runs, and [Table: Diagnosing optimization failures from logged metrics (loss, pre-clip…](#tab_practice_symptoms) provides a diagnostic lookup table mapping training log symptoms to their remedies.

Published optimizer configurations for four large language model pretraining runs.

<a id="tab_practice_recipes" name="tab_practice_recipes"></a>

| Model | Optimizer | $\beta\_1, \beta\_2$ | Peak LR & schedule | Warmup | Clip $\theta$ | Weight decay $\lambda$ | Batch size |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Llama 3 405B (Grattafiori et al., 2024) | AdamW | — | $8{\times}10^{-5}$, cosine to $8{\times}10^{-7}$ | 8k steps | — | — | ramp 4M $\to$ 16M tokens |
| DeepSeek-V3 (Liu et al., 2024) | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, WSD cosine to $2.2{\times}10^{-5}$ | 2k steps | 1.0 | 0.1 | ramp 3,072 $\to$ 15,360 seqs |
| OLMo 2 7B (OLMo, 2025) | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, cosine to $3{\times}10^{-5}$ | 2k steps | 1.0 | 0.1 (no emb) | 1,024 seqs |
| Kimi K2 (Kimi & Team, 2025) | MuonClip | — | $2{\times}10^{-4}$, WSD cosine to $2{\times}10^{-5}$ | 500 steps | — | 0.1 | 67M tokens |

Diagnosing optimization failures from logged metrics (loss, pre-clip gradient norm, clipping fraction, and relative step size $\\|\Delta\mathbf{W}\\|\_{\text{RMS}}/\\|\mathbf{W}\\|\_{\text{RMS}}$).

<a id="tab_practice_symptoms" name="tab_practice_symptoms"></a>

| Logged symptom | Diagnosis | Primary remedy |
|:--|:--|:--|
| Loss diverges in first few steps with exploding gradient norms | Step size exceeds initial local sharpness $2/L$ | Add linear warmup or global-norm clipping |
| Loss stalls high under Adam; initial relative weight updates $\gt 10\\%$ | Cold-start step corrupts initialization | Add linear warmup ($1\\%\text{--}5\\%$ of steps) |
| Loss stalls high under Adam even behind warmup | Peak learning rate $\eta\_0$ too large | Lower $\eta\_0$ by $2\text{--}3\times$ |
| Clipping fires on $\gt 20\\%\text{--}50\\%$ of steps throughout training | Clipping acting as a constant brake | Lower $\eta\_0$ before adjusting $\theta$ |
| Loss plateaus early with high step-to-step variance | Stationary noise ball at current $\eta / b$ | Decay $\eta\_t \to 0$, evaluate weight EMA, or increase $b$ |
| Loss descends smoothly at constant slope until final step | Under-budgeted cumulative travel $B\_T$ | Increase peak $\eta\_0$ or total steps $T$ |

Following [Table: Published optimizer configurations for four large language model…](#tab_practice_recipes), we configure our $3.3\text{M}$-parameter `TinyLM` with:

1. **Batch size:** $b = 256$ sequences (where hardware throughput saturates and comparable to the post-warmup gradient-noise scale $b\_{\text{noise}} \sim 100\text{--}200$).
2. **Optimizer & guards:** AdamW with $(\beta\_1, \beta\_2) = (0.9, 0.95)$, decoupled weight decay $\lambda = 0.1$ applied exclusively to 2D hidden matrices ([Parameters Exempt from Weight Decay and Optimizer State Memory](15_chapter_optimization-02-adam-and-adamw.md#subsec_adamw-what-not-to-decay)), global-norm gradient clipping at $\theta = 1.0$, and a short-window weight EMA ($\alpha = 0.995$).
3. **Peak learning rate calibration:** Three $300$-step ($10\\%$-horizon) trial runs across $\eta \in \\{10^{-3}, 3 \times 10^{-3}, 10^{-2}\\}$ identify $\eta\_0 = 3 \times 10^{-3}$ as optimal (with $\lt 5\\%$ of steps clipped, confirming that $\theta = 1.0$ acts purely as a guard).
4. **Schedule:** $60$-step linear warmup ($2\\%$ of $T = 3{,}000$) followed by cosine decay to zero, which lowers validation loss by $0.05\text{--}0.06$ nats below the constant-rate baseline ($\lt 0.01$-nat seed spread).

We first define `tiny_lm(seed)` to instantiate the $4$-block, width-$256$, $4$-head `TinyLM` and `sample_lm(b)` to draw random training windows for noise-scale estimation:

<a id="practice-a-worked-configuration-1" name="practice-a-worked-configuration-1"></a>

```python
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256 on the GPU."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4,
                      num_blks=4).to(d2l.try_gpu())

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(d2l.try_gpu()), Y.to(d2l.try_gpu())
```

The harness `train(seed, schedule, num_steps)` configures AdamW with $(\beta\_1, \beta\_2) = (0.9, 0.95)$ and weight decay $0.1$ restricted to 2D non-embedding matrices, wraps it in global-norm clipping (`max_norm=1.0`) and weight EMA (`alpha=0.995`), and returns the losses, live model, EMA model, and clipping rate:

<a id="practice-a-worked-configuration-3" name="practice-a-worked-configuration-3"></a>

```python
def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    matrices = [p for name, p in model.named_parameters()
                if p.ndim == 2 and 'emb' not in name]
    others = [p for name, p in model.named_parameters()
              if p.ndim != 2 or 'emb' in name]
    adamw = torch.optim.AdamW([{'params': matrices, 'weight_decay': 0.1},
                               {'params': others, 'weight_decay': 0.0}],
                              lr=1.0, betas=(0.9, 0.95))  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(adamw, schedule)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    adamw.register_step_post_hook(lambda *_: scheduler.step())
    adamw.register_step_post_hook(lambda *_: ema.update_parameters(model))
    optimizer = Clipped(adamw, model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    clip_rate = (torch.stack(optimizer.norms) > max_norm).float().mean()
    return losses, model, ema, float(clip_rate)
```

At $b = 256$, we measure `d2l.noise_scale` at initialization, run three $300$-step ($10\\%$-horizon) proxy trials across $\eta \in \\{10^{-3}, 3 \times 10^{-3}, 10^{-2}\\}$ to select the peak learning rate `peak`, and re-estimate `noise_scale` after $300$ steps:

<a id="practice-a-worked-configuration-4" name="practice-a-worked-configuration-4"></a>

```python
data.batch_size = 256  # Where the throughput levels off
seed, short = new_seed(), {}
print('noise scale at initialization: '
      f'{d2l.noise_scale(tiny_lm(seed), sample_lm, b_small=8, b_big=256):.0f}')
for lr in [1e-3, 3e-3, 1e-2]:
    losses, model, _, clip_rate = train(seed, lambda t: lr, num_steps=300)
    short[lr] = (d2l.final_loss(losses), model)
    print(f'lr {lr:g}: loss {short[lr][0]:.3f} after 300 steps, '
          f'{clip_rate:.0%} of the steps clipped')
peak = min(short, key=lambda lr: short[lr][0])
print(f'peak rate {peak:g}; noise scale after its 300 steps: '
      f'{d2l.noise_scale(short[peak][1], sample_lm, b_small=8, b_big=256):.0f}')
```

Finally, we execute the full $3{,}000$-step run across two seeds comparing our configured schedule (`warmup_cosine(peak, 60, 3000)`) and its weight EMA against a constant-rate baseline at `peak`:

<a id="practice-a-worked-configuration-5" name="practice-a-worked-configuration-5"></a>

```python
num_steps = 3000
val_loss = lambda model: math.log(d2l.lm_perplexity(model, data.val_dataloader()))
print(f'{"validation loss":<16}{"configured":>11}{"its EMA":>9}'
      f'{"clipped":>9}{"baseline":>10}{"gap":>7}')
results = []
for seed in [new_seed() for _ in range(2)]:
    _, model, ema, clip_rate = train(
        seed, warmup_cosine(peak, num_steps // 50, num_steps), num_steps)
    _, baseline, _, _ = train(seed, lambda t: peak, num_steps)
    results.append((val_loss(model), val_loss(baseline)))
    print(f'{"seed " + str(len(results)):<16}{results[-1][0]:11.3f}'
          f'{val_loss(ema):9.3f}{clip_rate:9.1%}{results[-1][1]:10.3f}'
          f'{results[-1][1] - results[-1][0]:7.3f}')
(c1, b1), (c2, b2) = results
print(f'spread between the seeds: configured {abs(c1 - c2):.3f}, '
      f'baseline {abs(b1 - b2):.3f}')
```

### Summary <a id="summary-10" name="summary-10"></a>

**Global-norm gradient clipping** ($\mathbf{g} \leftarrow \min(1, \theta/\\|\mathbf{g}\\|\_2)\mathbf{g}$) acts as a **guard** when it fires on a small fraction ($\lt 5\\%$) of early or anomalous steps, preventing initial blow-up under SGD and protecting AdamW's second-moment buffer $\mathbf{v}\_t$ from gradient spikes, whereas continuous firing signals that $\eta$ is too large and clipping has become a **brake**. **Exponential moving averaging (EMA)** of model weights ($\bar{\mathbf{x}}\_t = \alpha\bar{\mathbf{x}}\_{t-1} + (1-\alpha)\mathbf{x}\_t$) smooths out stationary noise-ball fluctuations without modifying the live trajectory, matching the accuracy of a full cosine decay on constant-rate runs. Reliable large-scale training combines hardware-saturated batch sizes positioned near $b\_{\text{noise}}$, AdamW with $(\beta\_1, \beta\_2) = (0.9, 0.95)$ and decoupled weight decay $\lambda = 0.1$ restricted to 2D weight matrices, global-norm clipping at $\theta = 1.0$, short-horizon peak-LR calibration, and linear warmup followed by cosine or WSD cooldown.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. <a id="ex_practice-clipping-regimes" name="ex_practice-clipping-regimes"></a>[code] **Clipping regimes: guard vs. brake.** Sweep $\theta \in \\{0.01, 0.1, 0.5, 1.0, 4.0, \infty\\}$ at $\eta = 1.0$ with `run` on `TinyLM`, recording the final loss and clipping fraction, and compare clipping against replacing clipping with a $20$-step or $100$-step linear warmup.

1. <a id="ex_practice-logit-drift" name="ex_practice-logit-drift"></a>**Softmax logit drift and PaLM's $z$-loss.** For output logits $\mathbf{o} \in \mathbb{R}^V$ and partition function $Z = \sum\_{j=1}^V e^{o\_j}$, show that the cross-entropy gradient has zero sum ($\mathbf{1}^\top \nabla\_{\mathbf{o}}\ell\_{\text{CE}} = 0$) whereas adding the auxiliary penalty $10^{-4}\log^2 Z$ (Chowdhery, 2022) introduces a restoring gradient $2 \times 10^{-4}(\log Z)\\,\mathbf{p}$ that pulls $\log Z$ toward $0$ without altering the uniform-shift invariance of $\mathbf{p} = \mathrm{softmax}(\mathbf{o})$.

1. <a id="ex_practice-averaging-window" name="ex_practice-averaging-window"></a>[code] **Weight EMA window and start time.** Sweep the EMA decay $\alpha \in \\{0.9, 0.99, 0.999, 0.9999\\}$ and start epoch `start` $\in \\{0, 5, 10\\}$ on `train_fashion` at constant $\eta = 0.3$, relating the accuracy trajectories to the effective window $1/(1-\alpha)$ in epochs.

1. <a id="ex_practice-worked-configuration" name="ex_practice-worked-configuration"></a>[code] **Ablating the worked configuration.** ● On the $4$-block width-$256$ `TinyLM` of `train`, run two-seed ablations testing: (a) WSD late linear decay vs. cosine decay, (b) removing warmup or removing gradient clipping, (c) shifting the peak rate to $10^{-3}$ or $10^{-2}$, and (d) evaluating the weight EMA of the constant-rate baseline at $\alpha \in \\{0.995, 0.999\\}$.

[Discussions](https://d2l.discourse.group/t/36767)

## Further Reading <a id="sec_optimization-further-reading" name="sec_optimization-further-reading"></a>

This section collects foundational textbooks, survey papers, and recent research extending the methods of this chapter. Mathematical proofs of the convergence rates cited in the text are given in [Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization) (with additional theory references in [Further Reading](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-optimization-further-reading)), automated hyperparameter optimization is covered in [Hyperparameter Optimization](40_chapter_hyperparameter-optimization.md#chap_hyperopt), and distributed multi-device training systems are covered in [Chapter 13](19_chapter_computational-performance.md#chap_performance).

### Foundational Textbooks, Surveys, and Playbooks <a id="foundational-textbooks-surveys-and-playbooks" name="foundational-textbooks-surveys-and-playbooks"></a>

* **Convex and Numerical Optimization:** Boyd & Vandenberghe (2004) (*[Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)*) is the standard reference for conditioning, gradient descent, Newton's method ([Section 9.1](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_gd)), and steepest descent under general norms ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)). Nocedal & Wright (2006) (*Numerical Optimization*) provides a comprehensive treatment of Newton, quasi-Newton, line-search, and trust-region methods.
* **Stochastic Optimization:** Bottou et al. (2018) (*[Optimization Methods for Large-Scale Machine Learning](https://arxiv.org/abs/1606.04838)*) surveys stochastic gradient noise balls, step-size decay ([Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)), and variance reduction.
* **Interactive Guides and Practitioner Playbooks:** Gabriel Goh's *[Why Momentum Really Works](https://distill.pub/2017/momentum/)* (Distill, 2017) provides interactive visualizations of critical damping and the $\sqrt{\kappa}$ acceleration law ([Section 9.4](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum)); Jeremy Bernstein's *[Deriving Muon](https://jeremybernste.in/writing/deriving-muon)* and Bernstein & Newhouse (2024) unify steepest descent across norm balls ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)); EleutherAI's *[Practitioner's Guide to Maximal Update Parameterization](https://blog.eleuther.ai/mutransfer/)* details $\mu\text{P}$ coordinate checks ([Section 9.9](#sec_scaling)); and Google Research's *[Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook)* (Godbole et al., 2023) formalizes the distinction between scientific, nuisance, and fixed hyperparameters used throughout [Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models) and [Section 9.10](#sec_practice).

### The Loss Surface <a id="the-loss-surface" name="the-loss-surface"></a>

#### Visualizing High-Dimensional Loss Landscapes and Mode Connectivity <a id="subsec_optimization-fr-connected-minima" name="subsec_optimization-fr-connected-minima"></a>

Low-dimensional cross-sections of neural network loss surfaces can be misleading unless perturbation directions are normalized filter-by-filter to remove positive-homogeneity scale invariances ($c\\,\mathbf{W}\_1$ and $c^{-1}\mathbf{W}\_2$ compute the same ReLU network). Using filter-normalized slices, Li et al. (2018) showed that residual connections ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) transform jagged, non-convex surfaces into smooth basins.

While linear interpolation between two independently trained networks crosses a high-loss barrier, Garipov et al. (2018) and Draxler et al. (2018) discovered **mode connectivity**: simple piecewise-linear curves with a single bend connect independent minima along paths of uniformly low training and test loss. Entezari et al. (2022) and Ainsworth et al. (2023) demonstrated that after aligning hidden units via permutation symmetry ([Section 9.1](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_gd)), the linear barrier between wide networks nearly vanishes.

#### Flat Minima and Sharpness-Aware Minimization (SAM) <a id="subsec_optimization-fr-flat-minima" name="subsec_optimization-fr-flat-minima"></a>

Motivated by the hypothesis that flatter minima generalize better, **Sharpness-Aware Minimization (SAM)** (Foret et al., 2021) minimizes the worst-case loss inside an $\ell\_2$ ball around the current weights by taking a gradient-ascent perturbation step before evaluating the descent gradient (at $2\times$ the gradient cost per update). Note, however, that raw Hessian sharpness is not invariant to layerwise reparametrization (Dinh et al., 2017).

### Classical Second-Order and Variance-Reduced Methods <a id="classical-second-order-and-variance-reduced-methods" name="classical-second-order-and-variance-reduced-methods"></a>

#### Quasi-Newton, Line Search, and Trust-Region Methods <a id="subsec_optimization-fr-quasi-newton" name="subsec_optimization-fr-quasi-newton"></a>

**Quasi-Newton methods** approximate the inverse Hessian $\mathbf{H}^{-1}$ from successive secant pairs $(\mathbf{x}\_{t+1} - \mathbf{x}\_t, \mathbf{g}\_{t+1} - \mathbf{g}\_t)$ using only first-order gradients. Limited-memory BFGS (**L-BFGS**, Liu & Nocedal (1989)) stores the $m$ most recent pairs in $O(md)$ memory and is the method of choice for deterministic smooth problems ([BFGS](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-quasi-newton)), though it is sensitive to minibatch gradient differences. **Line search** (choosing $\eta\_t$ dynamically via Armijo sufficient-decrease checks) and **trust-region methods** ([Trust Regions](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-trust-region); see Kovalev (2025) for a trust-region analysis of Muon) similarly excel in deterministic optimization.

#### Hessian-Free and Saddle-Free Newton Methods <a id="subsec_optimization-fr-hessian-free" name="subsec_optimization-fr-hessian-free"></a>

To apply second-order methods to deep networks without forming the $d \times d$ Hessian, **Hessian-free optimization** (Martens, 2010) solves $\mathbf{H}\mathbf{d} = -\mathbf{g}$ approximately via conjugate gradients using Hessian–vector products ([Hessian--Vector Products](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-hvp)) on the positive-semidefinite Gauss–Newton matrix, while **Saddle-Free Newton** (Dauphin et al., 2014) preconditions via $|\mathbf{H}|^{-1}$ on a low-dimensional Krylov subspace so that negative-curvature directions repel rather than attract iterates.

#### Stochastic Convergence Rates and Variance Reduction <a id="stochastic-convergence-rates-and-variance-reduction" name="stochastic-convergence-rates-and-variance-reduction"></a>

For general convex objectives, minibatch SGD achieves the minimax-optimal $O(1/\sqrt{T})$ rate (Nemirovski & Yudin, 1983) ([Rates for a Fixed Budget](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-fixed-budget-rates)), while on non-convex smooth objectives it guarantees $\min\_{t \le T} \mathbb{E}[\\|\nabla f(\mathbf{x}\_t)\\|^2] = O(1/\sqrt{T})$ (Ghadimi & Lan, 2013) ([Random Iterates on Nonconvex Losses](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-nonconvex-sgd)). Polyak–Ruppert iterate averaging (Polyak & Juditsky, 1992) achieves optimal asymptotic covariance ([Weight Averaging (EMA)](#subsec_practice-weight-averaging)). On finite datasets, **SVRG** (Johnson & Zhang, 2013) ([Variance Reduction](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-variance-reduction)) eliminates the stationary noise ball via periodic full-dataset control variates, though data augmentation and rapidly shifting features limit its effectiveness in deep learning.

### Matrix and Structural Optimizers <a id="matrix-and-structural-optimizers" name="matrix-and-structural-optimizers"></a>

* **Natural Gradient, K-FAC, and SOAP:** The **natural gradient** (Amari, 1998) preconditions updates by the inverse Fisher information matrix to measure step length in output-distribution space. **K-FAC** (Martens & Grosse, 2015) approximates layerwise Fisher blocks as Kronecker products of input covariances and output-gradient covariances ([Structured Preconditioners](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-preconditioning-ladder)), while **SOAP** (Vyas et al., 2024) runs Adam in the eigenbasis of Shampoo's left and right preconditioners (Gupta et al., 2018).
* **Understanding and Scaling Muon:** Wang et al. (2025) trace Muon's speedup over AdamW to associative-memory projections (attention value/output and MLP matrices) on tail features, mirroring Adam's advantage over SGD on rare tokens (Kunstner et al., 2023; Kunstner et al., 2024), while Shah et al. (2025) find that Muon remains data-efficient at larger batch sizes than AdamW. **Scion** (Pethick et al., 2025) extends operator-norm steepest descent to every layer (including embeddings and readout heads) without falling back to AdamW.
* **Efficient and Distributed Orthogonalization:** **Polar Express** (Amsel et al., 2026) and Cesista et al. (2025) optimize per-step Newton–Schulz polynomial coefficients (Figure: Newton–Schulz polynomials acting on singular values), Kim & Oh (2026) analyze convergence under inexact $q$-step orthogonalization, and **Dion** (Ahn et al., 2025) orthogonalizes low-rank momentum approximations to reduce cross-device communication in sharded training.

### Schedules, Averaging, and Large-Scale Benchmarks <a id="schedules-averaging-and-large-scale-benchmarks" name="schedules-averaging-and-large-scale-benchmarks"></a>

* **Warm Restarts, Schedule-Free Optimization, and Model Soups:** Cosine annealing was originally introduced with periodic warm restarts (**SGDR**, Loshchilov & Hutter (2016)), enabling **snapshot ensembles** (Huang et al., 2017) that average predictions across cycles, whereas **model soups** (Wortsman et al., 2022) average the weights of models fine-tuned from a shared initialization. **Schedule-Free SGD and AdamW** (Defazio et al., 2024) eliminate predetermined horizon schedules $T$ by evaluating gradients at an interpolation between the live iterate and the running iterate average.
* **Batch-Size Ramps and Scaling Laws:** Malladi et al. (2022) derive full SDE scaling rules for Adam moments $(\beta\_1, \beta\_2, \epsilon)$ as batch size grows; Zhang et al. (2024) and Merrill et al. (2025) show that the critical batch size grows primarily with tokens processed rather than model size; and Dey et al. (2023), Bi et al. (2024), and Meta (2025) document hyperparameter transfer across scales in production language models.
* **Optimizer Benchmarks and Protocols:** Apparent gains from new optimizers (such as LARS/LAMB (You et al., 2017) or NorMuon (Li et al., 2026)) often shrink or vanish once baseline nuisance hyperparameters are tuned with equal effort (Nado et al., 2021; Schmidt et al., 2021; Wen et al., 2025). Standardized benchmarks such as **AlgoPerf** (Dahl et al., 2023; Kasimbeg et al., 2025), language-model benchmarking suites (Semenov et al., 2025), and the **NanoGPT speedrun** optimization track (Jordan, 2024; Jordan, 2026) enforce explicit tuning budgets and statistical significance thresholds. Finally, the public **OPT-175B training logbook** (Zhang, 2022) provides an unfiltered day-by-day record of mid-run loss spikes, checkpoint rewinds, and hardware recovery at scale.

[Discussions](https://d2l.discourse.group/t/36851)
