# Optimization Algorithms — Part 2 of 3

Part 2 of 3 of [Optimization Algorithms](15_chapter_optimization.md).

## Adam and AdamW <a id="sec_adam" name="sec_adam"></a>

In [Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models), plain minibatch SGD required a learning rate of $\eta = 0.5$ on `TinyLM` to reach a loss of about $2.1$ nats/byte. Adam with $\eta = 3 \times 10^{-3}$, a learning rate more than a hundred times smaller, reaches $1.59$ nats/byte in the same $2{,}000$ steps, as we will measure below. Why does an optimizer with a hundredfold smaller nominal learning rate train faster, and why is it the universal default for Transformers?

Momentum ([Section 9.4](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum)) averages gradients over time but still applies a single scalar step size to every parameter. Yet in deep networks, and especially in Transformers, gradient magnitudes vary by orders of magnitude across embeddings, attention projections, MLP layers, and normalization parameters. **Adam** (*Adaptive Moment Estimation*, Kingma & Ba (2014)) combines momentum with a per-coordinate root-mean-square (RMS) gradient preconditioner developed through **AdaGrad** (Duchi et al., 2011) and **RMSProp** (Tieleman & Hinton, 2012). Dividing each coordinate's update by its own historical gradient scale makes the learning rate $\eta$ a direct step length in parameter space rather than a multiplier on raw gradients.

That same per-coordinate division, however, breaks standard $\ell\_2$ regularization: adding $\frac{\lambda}{2}\\|\mathbf{x}\\|^2$ to the loss rescales each weight's decay rate by the inverse of its gradient scale. Loshchilov & Hutter (2019) resolved this by decoupling weight decay from the adaptive preconditioner, creating **AdamW**. In this section, we trace the progression from AdaGrad and RMSProp to Adam, measure coordinate gradient scales and compare Adam against SGD with momentum on `TinyLM`, derive AdamW and its weight-decay timescale $\tau = 1/(\eta\lambda)$ and equilibrium norm, and detail which parameter groups must be exempt from weight decay.

<a id="adam" name="adam"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="adam-adam-and-adamw-1" name="adam-adam-and-adamw-1"></a>

```python
import copy
import random
```

### Per-Coordinate Adaptive Learning Rates <a id="per-coordinate-adaptive-learning-rates" name="per-coordinate-adaptive-learning-rates"></a>

#### AdaGrad and RMSProp <a id="adagrad-and-rmsprop" name="adagrad-and-rmsprop"></a>

In models with sparse or heterogeneous features (such as token embeddings where common tokens appear in every minibatch and rare tokens appear only occasionally), a single global learning rate cannot serve all coordinates. **AdaGrad** (Duchi et al., 2011) accumulates the running sum of squared gradients $\mathbf{s}\_t$ elementwise and scales each coordinate's step inversely by $\sqrt{\mathbf{s}\_t + \epsilon}$:

$$
\mathbf{s}\_t = \mathbf{s}\_{t-1} + \mathbf{g}\_t^2,
\qquad
\mathbf{x}\_{t+1} = \mathbf{x}\_t - \frac{\eta}{\sqrt{\mathbf{s}\_t + \epsilon}} \odot \mathbf{g}\_t,
$$

<p align="right">(9.5.1)</p>

<a id="eq_adagrad" name="eq_adagrad"></a>

where $\mathbf{s}\_0 = \mathbf{0}$ and $\epsilon \gt  0$ prevents division by zero. On an axis-aligned valley, scaling each coordinate by its own gradient magnitude automatically cancels the directional curvature difference, acting as a gradient-only approximation to the diagonal preconditioner of [Newton's Method and Preconditioning](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-preconditioning) ([Per-Coordinate Step Sizes](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-per-coordinate)).

<a id="adam-per-coordinate-learning-rates-1" name="adam-per-coordinate-learning-rates-1"></a>

```python
def adagrad_2d(x1, x2, s1, s2, f_grad, eta=2.0, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    s1, s2 = s1 + g1 ** 2, s2 + g2 ** 2
    x1 -= eta / math.sqrt(s1 + eps) * g1
    x2 -= eta / math.sqrt(s2 + eps) * g2
    return x1, x2, s1, s2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(adagrad_2d, d2l.valley_grad))
```

Because $\mathbf{s}\_t$ accumulates squared gradients monotonically without bound, AdaGrad's effective step size decays as $O(t^{-1/2})$ under persistent stochastic gradients, eventually halting progress on non-convex deep networks. **RMSProp** (Tieleman & Hinton, 2012) replaces the cumulative sum with an exponential moving average (EMA) $\mathbf{v}\_t$ of squared gradients over a window of $\sim 1/(1-\beta\_2)$ steps:

$$
\mathbf{v}\_t = \beta\_2\\, \mathbf{v}\_{t-1} + (1 - \beta\_2)\\, \mathbf{g}\_t^2,
\qquad
\mathbf{x}\_{t+1} = \mathbf{x}\_t - \frac{\eta}{\sqrt{\mathbf{v}\_t + \epsilon}} \odot \mathbf{g}\_t.
$$

<p align="right">(9.5.2)</p>

<a id="eq_rmsprop" name="eq_rmsprop"></a>

*(Note: following standard optimization notation, $\mathbf{v}\_t$ here denotes the second-moment squared-gradient average rather than the velocity vector of [Section 9.4](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum).)* By forgetting ancient gradients, RMSProp maintains a non-vanishing step size even from a moderate learning rate $\eta = 0.4$:

<a id="adam-rmsprop-forgetting-on-purpose-1" name="adam-rmsprop-forgetting-on-purpose-1"></a>

```python
def rmsprop_2d(x1, x2, v1, v2, f_grad, eta=0.4, beta2=0.9, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    v1 = beta2 * v1 + (1 - beta2) * g1 ** 2
    v2 = beta2 * v2 + (1 - beta2) * g2 ** 2
    x1 -= eta / math.sqrt(v1 + eps) * g1
    x2 -= eta / math.sqrt(v2 + eps) * g2
    return x1, x2, v1, v2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(rmsprop_2d, d2l.valley_grad))
```

Notice two properties of [Eq. 9.5.2](#eq_rmsprop):

1. **Early step amplification without bias correction:** Because $\mathbf{v}\_0 = \mathbf{0}$, the first step has $\mathbf{v}\_1 = (1 - \beta\_2)\mathbf{g}\_1^2$, causing an oversized initial jump of magnitude $\eta/\sqrt{1-\beta\_2} \approx 3.16\\,\eta$ at $\beta\_2 = 0.9$ (and $31.6\\,\eta$ at $\beta\_2 = 0.999$).
2. **Normalized step length:** Whenever a coordinate's gradient has roughly steady magnitude, $\sqrt{v\_t} \approx |g\_t|$ and the update has magnitude $\approx \eta$ regardless of how small $|g\_t|$ becomes. Near a minimum, a constant-rate adaptive method therefore oscillates within an $O(\eta)$ neighborhood until $\eta$ is decayed by a schedule ([Section 9.7](#sec_scheduler)).

#### Adam and Bias Correction <a id="adam-and-bias-correction" name="adam-and-bias-correction"></a>

**Adam** (Kingma & Ba, 2014) combines an EMA of the first moment (momentum, $\mathbf{m}\_t$) with an EMA of the uncentered second moment ($\mathbf{v}\_t$), and applies exact **bias correction** to both estimators. Unrolling $\mathbf{v}\_t = (1-\beta\_2)\sum\_{s=1}^t \beta\_2^{t-s}\mathbf{g}\_s^2$ from $\mathbf{v}\_0 = \mathbf{0}$ shows that the weights sum to $1 - \beta\_2^t$ rather than $1$. Dividing by $1 - \beta\_1^t$ and $1 - \beta\_2^t$ yields unbiased moment estimators $\hat{\mathbf{m}}\_t$ and $\hat{\mathbf{v}}\_t$:

$$
\begin{aligned}
\mathbf{m}\_t &= \beta\_1\\, \mathbf{m}\_{t-1} + (1 - \beta\_1)\\, \mathbf{g}\_t,
\qquad &
\hat{\mathbf{m}}\_t &= \frac{\mathbf{m}\_t}{1 - \beta\_1^t}, \\
\mathbf{v}\_t &= \beta\_2\\, \mathbf{v}\_{t-1} + (1 - \beta\_2)\\, \mathbf{g}\_t^2,
\qquad &
\hat{\mathbf{v}}\_t &= \frac{\mathbf{v}\_t}{1 - \beta\_2^t}.
\end{aligned}
$$

<p align="right">(9.5.3)</p>

<a id="eq_adam-moments" name="eq_adam-moments"></a>

The parameter update divides the bias-corrected first moment by the coordinate RMS scale $\sqrt{\hat{\mathbf{v}}\_t}$:

$$
\mathbf{x}\_{t+1} = \mathbf{x}\_t - \eta\\, \frac{\hat{\mathbf{m}}\_t}{\sqrt{\hat{\mathbf{v}}\_t} + \epsilon}.
$$

<p align="right">(9.5.4)</p>

<a id="eq_adam-update" name="eq_adam-update"></a>

Standard defaults are $\beta\_1 = 0.9$, $\beta\_2 = 0.999$ (or $\beta\_2 = 0.95$ in large language model training (Brown, 2020)), and $\epsilon = 10^{-8}$. At $t = 1$, $\hat{\mathbf{m}}\_1 = \mathbf{g}\_1$ and $\hat{\mathbf{v}}\_1 = \mathbf{g}\_1^2$, so the initial step is exactly $-\eta\\,\mathrm{sign}(\mathbf{g}\_1)$.

More generally, rescaling any coordinate of the objective by a positive constant $c \gt  0$ multiplies both $\hat{m}\_{t,i}$ and $\sqrt{\hat{v}\_{t,i}}$ by $c$, leaving their ratio invariant (for $\epsilon \to 0$). Thus, **under Adam, $\eta$ specifies a direct coordinate step length in parameter space**: a coordinate with consistent gradient sign moves by $\approx \eta$ per step, whereas a coordinate dominated by zero-mean noise moves by $\approx \eta\sqrt{(1-\beta\_1)/(1+\beta\_1)} \approx 0.23\\,\eta$.

<a id="adam-adam-on-the-valley-1" name="adam-adam-on-the-valley-1"></a>

```python
def adam_2d(x1, x2, s1, s2, f_grad, eta=0.4, beta1=0.9, beta2=0.999,
            eps=1e-8):
    def update(x, g, state):  # state: (m, v, t), 0 before the first step
        m, v, t = state if state else (0, 0, 0)
        m, v = beta1 * m + (1 - beta1) * g, beta2 * v + (1 - beta2) * g ** 2
        m_hat, v_hat = m / (1 - beta1 ** (t + 1)), v / (1 - beta2 ** (t + 1))
        return x - eta * m_hat / (math.sqrt(v_hat) + eps), (m, v, t + 1)
    g1, g2 = f_grad(x1, x2)
    (x1, s1), (x2, s2) = update(x1, g1, s1), update(x2, g2, s2)
    return x1, x2, s1, s2

path = d2l.train_2d(adam_2d, d2l.valley_grad, steps=200, beta2=0.999)
d2l.show_trace_2d(d2l.f_valley, path)
```

Implementing Adam from scratch requires maintaining the step counter $t$ and the two buffers $(\mathbf{m}, \mathbf{v})$ for each parameter tensor:

<a id="adam-adam-both-moments-debiased-1" name="adam-adam-both-moments-debiased-1"></a>

```python
class Adam(torch.optim.Optimizer):
    """Adam from scratch: steps scaled by two debiased moving averages."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            (beta1, beta2), lr, eps = group['betas'], group['lr'], group['eps']
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: t = 0 and m = v = 0
                    state.update(t=0, m=torch.zeros_like(p),
                                 v=torch.zeros_like(p))
                state['t'] += 1
                t, m, v = state['t'], state['m'], state['v']
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).add_(p.grad ** 2, alpha=1 - beta2)
                m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
```

### Adam on a Language Model <a id="adam-on-a-language-model" name="adam-on-a-language-model"></a>

#### Gradient Scales and Comparison with SGD on `TinyLM` <a id="subsec_adam-where-wins" name="subsec_adam-where-wins"></a>

Why is per-coordinate scaling so critical for Transformers? To measure gradient scales across `TinyLM` ([The Language Model TinyLM](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_tinylm)), we first load the `WikiText103` dataset ($b = 64$, window length $64$):

<a id="adam-adam-from-scratch-1" name="adam-adam-from-scratch-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

Next we define `gradients(model, data)` to compute the root-mean-square (RMS) gradient of each parameter tensor over $10$ minibatches, `snapshot(model)` to clone parameter values, and an initial `TinyLM` instance with Adam ($\eta = 3 \times 10^{-3}$):

<a id="adam-gradient-scales-in-a-network-1" name="adam-gradient-scales-in-a-network-1"></a>

```python
def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    device = d2l.try_gpu()
    sq = {name: 0 for name, _ in model.named_parameters()}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        model.zero_grad()
        loss = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                               Y.to(device).flatten())
        loss.backward()
        for name, p in model.named_parameters():
            sq[name] += p.grad ** 2 / num_batches
    return {name: v.sqrt() for name, v in sq.items()}

def snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}

model = d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
```

Grouping tensors into the $8$ functional parameter kinds via `rms_by_kind`, we compare their RMS gradient magnitudes at step $0$ and step $500$ alongside the normalized Adam step length $\\|\Delta\mathbf{x}\\|\_{\text{RMS}} / \eta$:

<a id="adam-gradient-scales-in-a-network-2" name="adam-gradient-scales-in-a-network-2"></a>

```python
KINDS = ['token_emb', 'pos_emb', 'qkv', 'proj', 'mlp', 'head']

def rms_by_kind(tensors):
    """RMS of the entries of each kind of parameter, from {name: tensor}."""
    sums, counts = {}, {}
    for name, t in tensors.items():
        kind = (('LayerNorm' if 'norm' in name else 'biases')
                if len(t.shape) == 1 else
                next(k for k in KINDS if k in name))
        sums[kind] = sums.get(kind, 0) + float((t ** 2).sum())
        counts[kind] = counts.get(kind, 0) + math.prod(t.shape)
    return {kind: math.sqrt(sums[kind] / counts[kind]) for kind in sums}

grad_init = rms_by_kind(gradients(model, data))
d2l.train_steps(model, data, optimizer, num_steps=500)
grad_500 = rms_by_kind(gradients(model, data))
before = snapshot(model)
d2l.train_steps(model, data, optimizer, num_steps=1)
after = snapshot(model)
step = rms_by_kind({name: (before[name] - after[name]) / 3e-3
                    for name in before})
print(f'{"":<11}{"RMS gradient at step 0":>24}{"at step 500":>13}'
      f'{"Adam step / lr":>16}')
for kind in KINDS + ['LayerNorm', 'biases']:
    print(f'{kind:<11}{grad_init[kind]:>24.1e}{grad_500[kind]:>13.1e}'
          f'{step[kind]:>16.2f}')
ratio = lambda column: max(column.values()) / min(column.values())
print(f'{"max / min":<11}{ratio(grad_init):>24.0f}{ratio(grad_500):>13.0f}'
      f'{ratio(step):>16.1f}')
```

Raw gradient magnitudes span a **$40\times$ range** at initialization (from $\sim 2 \times 10^{-4}$ on token embeddings to $\sim 7 \times 10^{-3}$ on biases) and a **$15\times$ range** at step $500$. Under SGD, a single scalar learning rate moves the groups with the largest gradients (biases, LayerNorm, the output head) $15\text{--}40\times$ faster than the embeddings; under Adam, the normalized step size across all eight parameter groups lies within a narrow $2\times$ band ($0.1\eta\text{--}0.3\eta$, close to the pure-noise ratio $\sqrt{(1-\beta\_1)/(1+\beta\_1)} \approx 0.23$).

Because gradient scales in `TinyLM` lie around $10^{-4}\text{--}10^{-2}$ and Adam's EMA includes $(1-\beta\_1) = 0.1$, Adam at $\eta \sim 3 \times 10^{-3}$ produces parameter steps comparable in magnitude to SGD with momentum $0.9$ at $\eta \sim 0.3$. To compare both optimizers across $3$ shared seeds, we first set up the model and optimizer closures `make_lm`, `make_sgd`, and `make_adam`:

<a id="adam-comparison-on-the-language-model-1" name="adam-comparison-on-the-language-model-1"></a>

```python
make_lm = lambda: d2l.TinyLM(len(data.vocab))
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seeds = [random.getrandbits(31) for _ in range(3)]
```

We then sweep SGD with momentum across $\eta \in \\{0.1, 0.3, 0.5, 1.0\\}$ and Adam across $\eta \in \\{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\\}$ from identical initial weights per seed:

<a id="adam-the-race-on-the-language-model-2" name="adam-the-race-on-the-language-model-2"></a>

```python
def sweep(make_optimizer, lrs):
    """Loss curves of one run per learning rate and seed, printing the final
    losses; the runs of one seed start from the same initialization."""
    runs = [d2l.lr_sweep(make_lm, make_optimizer, data, lrs, seed,
                         verbose=False)[0] for seed in seeds]
    for lr in lrs:
        print(f'  lr {lr:<7g}', *(f'{d2l.final_loss(run[lr]):6.3f}'
                                  for run in runs))
    return {lr: [run[lr] for run in runs] for lr in lrs}

print('final loss of three runs, SGD with momentum')
sgd_lm = sweep(make_sgd, [0.1, 0.3, 0.5, 1.0])
print('Adam')
adam_lm = sweep(make_adam, [3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
```

Summarizing each optimizer at its best learning rate (`best_rate`), we compare the usable learning-rate range (within $0.15$ nats of the optimum), steps to reach $1.8$ nats, maximum single-step loss spikes, and smoothed loss trajectories:

<a id="adam-the-race-on-the-language-model-3" name="adam-the-race-on-the-language-model-3"></a>

```python
def best_rate(curves):
    """The lr with the lowest mean final loss, and each lr's mean."""
    mean = {lr: sum(map(d2l.final_loss, runs)) / len(runs)
            for lr, runs in curves.items()}
    return min(mean, key=mean.get), mean

print(f'{"":6}{"best lr":>8}{"final loss":>17}   {"within 0.15 nats":<18}'
      f'{"steps to 1.8":<16}largest one-step rise')
for name, curves in [('SGD', sgd_lm), ('Adam', adam_lm)]:
    best, mean = best_rate(curves)
    runs = curves[best]
    finals = [d2l.final_loss(run) for run in runs]
    usable = [f'{lr:g}' for lr in curves if mean[lr] <= mean[best] + 0.15]
    steps = ' '.join(str(d2l.steps_to_reach(run, 1.8)) for run in runs)
    rises = ' '.join(f'{max(b - a for a, b in zip(run, run[1:])):.2f}'
                     for run in runs)
    print(f'{name:<6}{best:>8g}{min(finals):>8.3f} to {max(finals):.3f}   '
          f'{" ".join(usable):<18}{steps:<16}{rises}')
best_sgd, best_adam = best_rate(sgd_lm)[0], best_rate(adam_lm)[0]
d2l.plot(list(range(0, 2000, 25)),
         [d2l.smooth(sgd_lm[best_sgd][0]),
          d2l.smooth(adam_lm[best_adam][0])],
         'step', 'training loss',
         legend=[f'SGD + momentum, lr {best_sgd:g}',
                 f'Adam, lr {best_adam:g}'])
```

On `TinyLM`, Adam reaches a target loss of $1.8$ nats in nearly half the steps of SGD with momentum ($650\text{--}800$ vs. $1{,}100\text{--}1{,}500$), finishes at a lower final loss, operates across a $10\times$ usable learning-rate window ($10^{-3}$ to $10^{-2}$), and remains finite even at $\eta = 3 \times 10^{-2}$ because its normalized update length is bounded by $\eta$. SGD's best rate, $\eta = 0.3$, sits one grid step below divergence: its worst one-step loss spikes are several times Adam's, and at $\eta = 0.5$ most runs diverge to `inf`. On larger Transformers with subword vocabularies, this gap widens further due to block-level Hessian heterogeneity (Zhang et al., 2024) and heavy-tailed token frequencies (Kunstner et al., 2023; Kunstner et al., 2024).

In this run, one spike sets an SGD seed back so far that it never reaches $1.8$.

#### Role of $\epsilon$ and Limits of the Second-Moment Estimate <a id="subsec_adam-variance-estimate" name="subsec_adam-variance-estimate"></a>

In [Eq. 9.5.4](#eq_adam-update), $\epsilon$ caps the maximum effective coordinate learning rate at $\eta / \epsilon$; in the limit $\epsilon \gg \sqrt{\hat{v}\_{t,i}}$, Adam reduces to SGD with momentum at step size $(1-\beta\_1)\eta/\epsilon$. Conversely, when $\beta\_2$ is too small, a short-memory second-moment estimate can weight frequent small gradients more heavily than occasional large opposing gradients—a phenomenon used by Reddi et al. (2019) to construct a synthetic periodic convex counterexample ($+4, -1, -1$) on which small-$\beta\_2$ Adam fails to converge ([A Convex Counterexample to Adam](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-adam-counterexample); Exercise [Adversarial periodic gradients and second-moment repairs](#ex_adam-two-repairs-variance-estimate)). In practice, keeping $\beta\_2 \in [0.95, 0.999]$ prevents this pathology without requiring monotonic running maxima (AMSGrad).

### Decoupled Weight Decay (AdamW) <a id="sec_adamw" name="sec_adamw"></a>

#### Coupled $\ell\_2$ Regularization vs. Decoupled Weight Decay <a id="coupled-2-regularization-vs-decoupled-weight-decay" name="coupled-2-regularization-vs-decoupled-weight-decay"></a>

Under plain SGD ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)), adding an $\ell\_2$ penalty $\frac{\lambda}{2}\\|\mathbf{x}\\|^2$ to the objective adds $\lambda\mathbf{x}\_t$ to the gradient, which is mathematically identical to shrinking the weights by $(1 - \eta\lambda)$ before each step:

$$
\mathbf{x}\_{t+1} = \mathbf{x}\_t - \eta\\,(\mathbf{g}\_t + \lambda \mathbf{x}\_t)
= (1 - \eta\lambda)\\,\mathbf{x}\_t - \eta\\,\mathbf{g}\_t.
$$

<p align="right">(9.5.5)</p>

<a id="eq_l2-is-decay" name="eq_l2-is-decay"></a>

When the penalized gradient $\mathbf{g}\_t + \lambda\mathbf{x}\_t$ is fed into Adam, however, the penalty term is divided by the coordinate preconditioner $\sqrt{\hat{v}\_{t,i}} + \epsilon$:

$$
\underbrace{\frac{\eta\\,\lambda}{\sqrt{\hat{v}\_{t,i}} + \epsilon}\\; x\_{t,i}}\_{\textrm{coupled $\ell\_2$ penalty in Adam}}
\qquad \textrm{versus} \qquad
\underbrace{\eta\\,\lambda\\; x\_{t,i}}\_{\textrm{decoupled weight decay}}.
$$

<p align="right">(9.5.6)</p>

<a id="eq_coupled-decay" name="eq_coupled-decay"></a>

Under coupled $\ell\_2$ regularization, weights with small loss gradients are decayed up to $10^3\times$ more aggressively than weights with large gradients—or, when $\lambda|x\_{t,i}|$ dominates the loss gradient, Adam normalizes the penalty by its own magnitude and drives the weight toward zero at speed $\eta$ per step until $\lambda|x| \sim |g\_{\text{loss}}|$.

Loshchilov & Hutter (2019) introduced **AdamW**, which decouples weight decay from the adaptive gradient step:

$$
\mathbf{x}\_{t+1} = (1 - \eta\lambda)\\,\mathbf{x}\_t
- \eta\\, \frac{\hat{\mathbf{m}}\_t}{\sqrt{\hat{\mathbf{v}}\_t} + \epsilon},
$$

<p align="right">(9.5.7)</p>

<a id="eq_adamw" name="eq_adamw"></a>

where $\hat{\mathbf{m}}\_t$ and $\hat{\mathbf{v}}\_t$ are computed solely from the data loss gradient $\mathbf{g}\_t$.

<a id="adamw-adamw-from-scratch-1" name="adamw-adamw-from-scratch-1"></a>

```python
class AdamW(torch.optim.Adam):
    """Adam with decoupled weight decay: shrink the weights, then step."""
    def __init__(self, params, lr=1e-3, weight_decay=0.01):
        super().__init__(params, lr)  # Adam's own weight_decay stays 0
        self.weight_decay = weight_decay

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.mul_(1 - group['lr'] * self.weight_decay)
        super().step()
```

To compare no decay, coupled `Adam + l2`, and decoupled `AdamW` on `TinyLM`, we first define `matrix_rms` to measure the entrywise RMS of the 2D non-embedding weight matrices and `train_tracked` to record both the step losses and the matrix RMS every $250$ steps:

<a id="adamw-coupled-and-decoupled-decay-compared-2" name="adamw-coupled-and-decoupled-decay-compared-2"></a>

```python
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    W = torch.cat([p.detach().flatten() for name, p in model.named_parameters()
                   if p.ndim == 2 and 'emb' not in name])
    return float(W.square().mean().sqrt())

def train_tracked(make_optimizer, data, seed, num_steps, every=250):
    """Train TinyLM from seed with make_optimizer(params); return the losses,
    the matrix RMS at the start and every `every` steps, and the model."""
    torch.manual_seed(seed)
    model = d2l.TinyLM(len(data.vocab))
    optimizer = make_optimizer(model.parameters())
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

Running all three configurations for $1{,}000$ steps at $\eta = 3 \times 10^{-3}$ and $\lambda = 0.1$ from a shared seed shows the dramatic difference between coupled $\ell\_2$ penalty and decoupled weight decay:

<a id="adamw-one-number-two-meanings" name="adamw-one-number-two-meanings"></a>

```python
seed = random.getrandbits(31)
curves = {}
for name, make_optimizer in [
        ('no decay', lambda params: torch.optim.Adam(params, 3e-3)),
        ('Adam + ℓ2', lambda params: torch.optim.Adam(params, 3e-3,
                                                       weight_decay=0.1)),
        ('AdamW', lambda params: torch.optim.AdamW(params, 3e-3,
                                                    weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(make_optimizer, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

Coupled `Adam + l2` at $\lambda = 0.1$ collapses the hidden weight matrices from an initial RMS of $0.045$ down to $\lt  0.003$, destroying the network's representation and stalling at the unigram byte-frequency entropy ($\sim 3.2$ nats/byte). Decoupled `AdamW` trains cleanly alongside the unregularized baseline while bounding weight growth.

#### The Timescale of Decay and Equilibrium Norm <a id="subsec_wd-at-scale" name="subsec_wd-at-scale"></a>

Writing $\mathbf{u}\_t = \hat{\mathbf{m}}\_t / (\sqrt{\hat{\mathbf{v}}\_t} + \epsilon)$ for Adam's normalized update direction and unrolling [Eq. 9.5.7](#eq_adamw) over $t$ steps yields

$$
\mathbf{x}\_t = (1 - \eta\lambda)^t\\, \mathbf{x}\_0
- \eta \sum\_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\\, \mathbf{u}\_s.
$$

<p align="right">(9.5.8)</p>

<a id="eq_adamw-unrolled" name="eq_adamw-unrolled"></a>

Thus, AdamW expresses the parameters $\mathbf{x}\_t$ as an exponentially weighted moving average of past updates with decay factor $1 - \eta\lambda \approx e^{-\eta\lambda}$ and characteristic **decay timescale**

$$\tau = \frac{1}{\eta\lambda}$$

steps (Wang & Aitchison, 2025). At $\eta = 3 \times 10^{-3}$ and $\lambda = 0.1$, the decay timescale is $\tau = 1 / 0.0003 \approx 3{,}333$ steps. Over a $T$-step run, weight decay acts across $T / \tau = T\eta\lambda$ timescales.

Over runs longer than $\tau = 1/(\eta\lambda)$, the initial weights decay away and each coordinate $x\_{t,i}$ reaches a stochastic **equilibrium norm** where per-step shrinkage $\eta\lambda x\_{t,i}$ balances the injection of normalized updates $-\eta n\_{t,i}$ (with $n\_{t,i} = g\_{t,i}/\sqrt{\hat{v}\_{t,i}}$ of unit mean square $\sigma^2 \approx 1$). By the exact same variance recursion as the SGD noise ball ([Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)) with $\lambda\_{\text{decay}}$ in place of curvature:

$$
\begin{aligned}
\mathbb{E}\big[x\_{t+1}^2\big] &= (1 - \eta\lambda)^2\\, \mathbb{E}\big[x\_t^2\big] + \eta^2 \sigma^2 \\
\Longrightarrow \quad \mathbb{E}\big[x\_\infty^2\big] &\approx \frac{\eta\\, \sigma^2}{2\lambda} \approx \frac{\eta}{2\lambda}.
\end{aligned}
$$

<p align="right">(9.5.9)</p>

<a id="eq_adamw-equilibrium" name="eq_adamw-equilibrium"></a>

Stabilizing the root-mean-square weight magnitude at $\text{RMS}(\mathbf{x}\_\infty) \propto \sqrt{\eta / (2\lambda)}$ stabilizes the **relative angular update rate** of normalized weight matrices at $\eta / \text{RMS}(\mathbf{x}\_\infty) \propto \sqrt{2\eta\lambda}$ (*rotational equilibrium*, Kosson et al. (2024)), preventing the uncontrolled $\sqrt{t}$ random-walk growth of unregularized weights that would otherwise decay the effective angular step size as $1/\sqrt{t}$ over long pretraining runs (DAngelo et al., 2024). When sweeping $\eta$, holding the per-step shrinkage $s = \eta\lambda$ (and thus the timescale $\tau = 1/s$) fixed decouples the learning-rate search from the decay timescale (Loshchilov & Hutter, 2019; Wang & Aitchison, 2025; Bergsma et al., 2025b).

#### Parameters Exempt from Weight Decay and Optimizer State Memory <a id="subsec_adamw-what-not-to-decay" name="subsec_adamw-what-not-to-decay"></a>

Standard Transformer recipes apply decoupled weight decay to the weight matrices and exempt biases and normalization parameters. OLMo 2 additionally exempts the embedding tables, and we adopt that choice here. Decay is then applied **only to 2D internal projection matrices** ($90\\%$ of `TinyLM`), while two parameter groups are exempted ($\lambda = 0$):

1. **1D biases and LayerNorm/RMSNorm gain and shift vectors:** Normalization scales start near $1$ and directly control feature variance; decaying them toward zero distorts layer activations rather than regulating angular update speed.
2. **Token and positional embedding tables (the OLMo 2 exemption):** Token embedding rows receive gradients only when their token appears in a minibatch, whereas decoupled decay shrinks every row on every step, collapsing rare token representations and inflating downstream LayerNorm gradients (OLMo, 2025).

<a id="adamw-what-not-to-decay-1" name="adamw-what-not-to-decay-1"></a>

```python
model = d2l.TinyLM(len(data.vocab))
decay = [p for name, p in model.named_parameters()
         if p.ndim == 2 and 'emb' not in name]
no_decay = [p for name, p in model.named_parameters()
            if p.ndim != 2 or 'emb' in name]
optimizer = torch.optim.AdamW([
    {'params': decay, 'weight_decay': 0.1},
    {'params': no_decay, 'weight_decay': 0.0}], lr=3e-3)
n_decay = sum(p.numel() for p in decay)
n = n_decay + sum(p.numel() for p in no_decay)
print(f'decayed: {n_decay} of {n} parameters')
```

#### Optimizer State Memory <a id="subsec_adamw-memory" name="subsec_adamw-memory"></a>

Finally, maintaining the two per-parameter buffers $(\mathbf{m}\_t, \mathbf{v}\_t)$ doubles the static parameter memory footprint. In 32-bit floating point ($4$ bytes per scalar), each trainable parameter requires **$16$ bytes** of device memory: $4$ bytes for the parameter $\mathbf{x}$, $4$ bytes for the gradient $\mathbf{g}$, and $8$ bytes for the AdamW state $(\mathbf{m}, \mathbf{v})$ ([Section 13.4](19_chapter_computational-performance.md#sec_memory_precision)). For a $10^9$-parameter model, the optimizer state alone consumes $8\text{ GB}$ before storing any activations. Freezing parameters (leaving them out of the optimizer) or quantizing/factoring $(\mathbf{m}, \mathbf{v})$ directly eliminates or compresses this $8$-byte-per-parameter overhead.

While AdamW normalizes each weight entry independently, 2D weight matrices act as linear operators on activation vectors. [Section 9.6](#sec_muon) asks whether we can do even better by normalizing the update of each 2D weight matrix as a whole operator rather than entry by entry.

### Summary <a id="summary-5" name="summary-5"></a>

**AdaGrad** scales each coordinate inversely by the root of its cumulative squared gradients, **RMSProp** replaces that unbounded sum with a leaky exponential moving average $\mathbf{v}\_t$, and **Adam** adds first-moment momentum $\mathbf{m}\_t$ together with bias corrections $1 - \beta\_1^t$ and $1 - \beta\_2^t$. Dividing $\hat{\mathbf{m}}\_t$ by $\sqrt{\hat{\mathbf{v}}\_t}$ makes Adam invariant to diagonal rescaling of the gradient, turning $\eta$ into a direct coordinate step length in parameter space and equalizing update magnitudes across Transformer parameter groups whose raw gradients differ by $15\text{--}40\times$. **AdamW** decouples weight decay $\mathbf{x}\_{t+1} = (1 - \eta\lambda)\mathbf{x}\_t - \eta\hat{\mathbf{m}}\_t/(\sqrt{\hat{\mathbf{v}}\_t}+\epsilon)$ from the adaptive preconditioner, establishing a uniform decay timescale $\tau = 1/(\eta\lambda)$, an equilibrium weight RMS proportional to $\sqrt{\eta/(2\lambda)}$, and a steady relative angular step proportional to $\sqrt{2\eta\lambda}$. Standard recipes decay only 2D weight matrices while exempting 1D biases and normalization parameters (and, following OLMo 2, embedding tables), with $(\mathbf{m}\_t, \mathbf{v}\_t)$ accounting for $8$ of the $16$ bytes per trainable parameter in `float32`.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_adam-rotation" name="ex_adam-rotation"></a>[code] **Coordinate rotation vs. diagonal scale invariance.**
    1. Verify with `adam_2d` on `d2l.f_valley` that Adam is invariant to rescaling the objective by $c \gt  0$ (for $c \gg \epsilon$) and to changing $\lambda\_2$ from $4$ to $400$.
    1. Rotate the valley by $45^\circ$ via $f(\mathbf{x}) = 0.05(x\_1 + x\_2)^2 + (x\_1 - x\_2)^2$. Run `adagrad_2d`, `rmsprop_2d`, and `adam_2d` at $\eta = 0.4$ for $2{,}000$ steps on the unrotated and rotated valleys (and with $\lambda\_2 = 400$), and explain why rotating the eigenbasis away from the coordinate axes restores ill-conditioning for diagonal preconditioners.

1. <a id="ex_adam-constant-rate" name="ex_adam-constant-rate"></a>[code] **Constant-rate limit cycles and AMSGrad.** ●
    1. Show that if a 1D coordinate alternates as $x\_t = (-1)^t a$ on $f(x) = \frac{\lambda}{2}x^2$ under Adam, its amplitude is $a = \frac{1-\beta\_1}{1+\beta\_1}\frac{\eta}{2}$ independent of $\lambda$.
    1. Run `adam_2d` on `f_valley` for $20{,}000$ steps and explain why the iterate approaches within $10^{-40}$ of the origin while $\hat{v}\_t$ remembers the initial gradients, then gets ejected once $\hat{v}\_t$ decays below the momentum stability threshold. Verify that replacing $\hat{v}\_t$ with $\max\_{s \le t} \hat{v}\_s$ (AMSGrad) prevents the ejection.

1. [extended] **Frequent and rare tokens and per-group learning rates.**
    1. <a id="ex_adam-frequent-and-rare-tokens" name="ex_adam-frequent-and-rare-tokens"></a>Following Kunstner et al. (2024), partition the $256$ byte values of `WikiText103` into frequent ($\ge 0.1\\%$) and rare ($\lt  0.1\\%$) tokens, and compare validation loss on each group under tuned SGD with momentum, Adam, and sign descent with momentum ($\eta\\,\mathrm{sign}(\mathbf{m}\_t)$).
    1. <a id="ex_adam-per-group-learning-rates" name="ex_adam-per-group-learning-rates"></a>Assign separate learning rates to the three parameter groups of `TinyLM` (embeddings, 2D matrices, 1D vectors) under SGD with momentum, and measure how much of the SGD–Adam gap is closed by group-level versus coordinate-level scaling.

1. <a id="ex_adam-two-repairs-variance-estimate" name="ex_adam-two-repairs-variance-estimate"></a>[code] **Adversarial periodic gradients and second-moment repairs.** On the 3-periodic sequence $f\_t(x) = 4x$ ($t \equiv 1 \pmod 3$) and $f\_t(x) = -x$ otherwise on $x \in [-1, 1]$ (Reddi et al., 2019), run Adam with $\beta\_1 = 0, \beta\_2 = 1/17, \eta\_t = 0.5/\sqrt{t}$ and compare it against AMSGrad and Yogi (Zaheer et al., 2018).

1. <a id="ex_adamw-two-limits" name="ex_adamw-two-limits"></a>**Two limits of AdamW and rotational equilibrium.**
    1. For $x\_{t+1} = (1 - \eta\lambda)x\_t - \eta n\_t$, derive the deterministic equilibrium $|x\_\infty| = 1/\lambda$ when $n\_t = -1$ is constant, the zero-mean noise equilibrium $\mathbb{E}[x\_\infty^2] \approx \eta/(2\lambda)$ when $n\_t$ is i.i.d. with $\mathbb{E}[n\_t]=0, \mathbb{E}[n\_t^2]=1$, and the mixed equilibrium $\mathbb{E}[x\_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$ when $n\_t = \bar{n} + \xi\_t$.
    1. Simulate $\mathbf{x}\_{t+1} = (1 - \eta\lambda)\mathbf{x}\_t - \eta\mathbf{u}\_t$ in $\mathbb{R}^{1000}$ with $\mathbf{u}\_t \perp \mathbf{x}\_t$ (Kosson et al., 2024) to verify that the equilibrium RMS matches $\sqrt{\eta/(2\lambda)}$ and the per-step rotation angle matches $\sqrt{2\eta\lambda}$.

1. [code] **Joint $(\eta, \lambda)$ search and parameter-group exemptions.** ●
    1. <a id="ex_adamw-joint-search" name="ex_adamw-joint-search"></a>Train `TinyLM` on $8{,}000$ overlapping windows of `d2l.TimeMachine` for $800$ steps across a grid of $\eta \in \\{10^{-3}, 3 \times 10^{-3}, 10^{-2}\\}$ and $\lambda$, comparing parametrization by $\lambda$ versus per-step shrinkage $s = \eta\lambda$.
    1. <a id="ex_adamw-exemptions" name="ex_adamw-exemptions"></a>Compare validation perplexity on `WikiText103` at $\lambda \in \\{0.5, 1.0\\}$ when decaying all parameters versus decaying only 2D weight matrices ([Parameters Exempt from Weight Decay and Optimizer State Memory](#subsec_adamw-what-not-to-decay)), and identify whether exempting embeddings or 1D vectors accounts for most of the gain.

[Discussions](https://d2l.discourse.group/t/1078)

## Muon <a id="sec_muon" name="sec_muon"></a>

Every optimizer examined so far (SGD, Momentum, and AdamW) treats the parameters of a neural network as an unstructured flat vector. Even AdamW maintains two scalar averages $(m\_{t,ij}, v\_{t,ij})$ independently for each entry $W\_{ij}$ of a weight matrix $\mathbf{W}$: if the entries of $\mathbf{W}$ were arbitrarily permuted, AdamW would take the exact same steps.

Yet more than $80\\%$ of the parameters in a Transformer reside in two-dimensional hidden projection matrices $\mathbf{W} \in \mathbb{R}^{m \times n}$ that act as linear operators mapping layer activations $\mathbf{x} \in \mathbb{R}^n$ to $\mathbf{y} = \mathbf{W}\mathbf{x} \in \mathbb{R}^m$. What is the direction of steepest descent for a weight matrix *viewed as a linear operator*?

As Bernstein & Newhouse (2024) emphasize, steepest descent is defined relative to the norm chosen to bound the update step. Measuring the step in the Euclidean ($\ell\_2$) norm yields the raw gradient direction of SGD; measuring it in the coordinate-wise $\ell\_\infty$ box norm yields sign descent, the memoryless limit of Adam. If instead we bound the maximum change that an update $\Delta\mathbf{W}$ can induce in the layer output $\\|\Delta\mathbf{W}\mathbf{x}\\|\_2 / \\|\mathbf{x}\\|\_2$, namely the **spectral norm** $\\|\Delta\mathbf{W}\\|\_2$, the direction of steepest descent replaces every nonzero singular value of the gradient matrix with $1$, yielding the **orthogonalized gradient** $\mathbf{U}\mathbf{V}^\top$.

Computing an exact Singular Value Decomposition (SVD) at every step is too slow for GPUs, but a five-step odd matrix polynomial (**Newton–Schulz iteration**) approximates $\mathbf{U}\mathbf{V}^\top$ using only matrix multiplications. Applied to Nesterov momentum buffers on hidden 2D weight matrices (while leaving embeddings, 1D parameters, and the output head to AdamW), this yields **Muon** (*Momentum Orthogonalized by Newton–Schulz*, Jordan et al. (2024)). In this section, we derive steepest descent across the Euclidean, $\ell\_\infty$, and spectral norm balls, analyze the tuned quintic Newton–Schulz iteration, implement the hybrid Muon+AdamW optimizer from scratch, and benchmark it against AdamW on `TinyLM`.

<a id="muon" name="muon"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="muon-1" name="muon-1"></a>

```python
import random
```

### Norms and Steepest Descent <a id="norms-and-steepest-descent" name="norms-and-steepest-descent"></a>

#### Steepest Descent in a Norm Ball <a id="steepest-descent-in-a-norm-ball" name="steepest-descent-in-a-norm-ball"></a>

Given the first-order Taylor expansion $f(\mathbf{x} + \mathbf{d}) \approx f(\mathbf{x}) + \langle \mathbf{g}, \mathbf{d} \rangle$ with gradient $\mathbf{g} = \nabla f(\mathbf{x})$, the steepest descent step of radius $\eta \gt  0$ under a norm $\\|\cdot\\|$ solves

$$
\mathbf{d}^\star = \mathop{\mathrm{argmin}}\_{\\|\mathbf{d}\\| \leq \eta} \\; \langle \mathbf{g}, \mathbf{d} \rangle.
$$

<p align="right">(9.6.1)</p>

<a id="eq_muon-ball" name="eq_muon-ball"></a>

Different norm geometries yield fundamentally different update directions (Bernstein & Newhouse, 2024) (Figure: Steepest descent directions under three norm balls: Euclidean… and [Table: Steepest descent under three norm geometries](#tab_muon_norms)):

1. **Euclidean ball ($\\|\mathbf{d}\\|\_2 \le \eta$):** By Cauchy–Schwarz, the minimizer aligns with the negative gradient, $\mathbf{d}^\star = -\eta\\,\mathbf{g}/\\|\mathbf{g}\\|\_2$, decreasing the linearized objective by $\eta\\|\mathbf{g}\\|\_2$ (the direction of SGD).
2. **Coordinate box ($\\|\mathbf{d}\\|\_\infty = \max\_i |d\_i| \le \eta$):** Minimizing $\sum\_i g\_i d\_i$ subject to $|d\_i| \le \eta$ pushes every coordinate to its boundary, $\mathbf{d}^\star = -\eta\\,\mathrm{sign}(\mathbf{g})$, decreasing the linearized objective by the dual $\ell\_1$ norm $\eta\\|\mathbf{g}\\|\_1$. This is sign descent, the zero-memory ($\beta\_1 = \beta\_2 = 0$) limit of Adam ([Section 9.5](#sec_adam)).

#### Matrices and the Spectral Norm <a id="matrices-and-the-spectral-norm" name="matrices-and-the-spectral-norm"></a>

For a hidden weight matrix $\mathbf{W} \in \mathbb{R}^{m \times n}$ mapping $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$, a perturbation $\Delta\mathbf{W}$ shifts the output by $\\|\Delta\mathbf{W}\mathbf{x}\\|\_2 \le \\|\Delta\mathbf{W}\\|\_2 \\|\mathbf{x}\\|\_2$, where $\\|\Delta\mathbf{W}\\|\_2 = \sigma\_1(\Delta\mathbf{W})$ is the **spectral norm** (operator norm, [Eigenvectors and Eigenvalues](06_chapter_preliminaries-01-data-manipulation.md#subsec_lin-alg-eigenvalues)). Let the gradient matrix $\mathbf{G} \in \mathbb{R}^{m \times n}$ have reduced Singular Value Decomposition ([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank))

$$
\mathbf{G} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top = \sum\_{i=1}^r \sigma\_i\\, \mathbf{u}\_i \mathbf{v}\_i^\top,
$$

where $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns and $\sigma\_1 \ge \cdots \ge \sigma\_r \gt  0$. Notice that the Frobenius norm $\\|\mathbf{G}\\|\_F = \sqrt{\sum\_i \sigma\_i^2}$ (the Euclidean norm of the flattened matrix) can exceed the spectral norm $\sigma\_1$ by up to $\sqrt{\min(m, n)}$ when singular values are comparable.

Solving [Eq. 9.6.1](#eq_muon-ball) under the spectral norm constraint $\\|\Delta\mathbf{W}\\|\_2 \le \eta$ yields the **orthogonalized gradient**:

$$
\Delta \mathbf{W}^\star = \mathop{\mathrm{argmin}}\_{\\|\Delta \mathbf{W}\\|\_2 \leq \eta} \\; \langle \mathbf{G}, \Delta \mathbf{W} \rangle = -\eta\\, \mathbf{U} \mathbf{V}^\top,
$$

<p align="right">(9.6.2)</p>

<a id="eq_muon-spectral-step" name="eq_muon-spectral-step"></a>

which sets every nonzero singular value of $\mathbf{G}$ to $1$. The proof is immediate: for any $\mathbf{A}$ with $\\|\mathbf{A}\\|\_2 \le 1$, cyclic trace invariance gives

$$
\langle \mathbf{G}, \mathbf{A} \rangle = \mathrm{tr}(\mathbf{G}^\top \mathbf{A}) = \mathrm{tr}(\boldsymbol{\Sigma}\\, \mathbf{U}^\top \mathbf{A} \mathbf{V}) = \sum\_{i=1}^r \sigma\_i\\, (\mathbf{U}^\top \mathbf{A} \mathbf{V})\_{ii} \leq \sum\_{i=1}^r \sigma\_i,
$$

since $\\|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\\|\_2 \le \\|\mathbf{A}\\|\_2 \le 1$ implies $|(\mathbf{U}^\top \mathbf{A} \mathbf{V})\_{ii}| \le 1$ (Exercise [Diagonal-entry bound and uniqueness of the spectral step](#ex_muon-diagonal-entry)). Setting $\mathbf{A} = -\mathbf{U}\mathbf{V}^\top$ makes $\mathbf{U}^\top\mathbf{A}\mathbf{V} = -\mathbf{I}\_r$, achieving the minimum $-\eta\sum\_i \sigma\_i = -\eta\\|\mathbf{G}\\|\_\ast$ (the dual **nuclear norm**).

![Steepest descent directions under three norm balls: Euclidean $\ell\_2$ (gradient direction), coordinate $\ell\_\infty$ box (sign descent), and spectral norm $\\|\cdot\\|\_2$ (orthogonalized gradient $\mathbf{U}\mathbf{V}^{\top}$, where every active singular value equals $1$).](img/mdl-opt-norm-balls.svg)

<a id="fig_opt_norm_balls" name="fig_opt_norm_balls"></a>

Whereas Adam equalizes update magnitudes across *individual matrix entries* (which can still collapse onto a rank-$1$ direction, as $\mathrm{sign}\\!\begin{bmatrix}3 & 1\\\\ 1 & 1\end{bmatrix} = \begin{bmatrix}1 & 1\\\\ 1 & 1\end{bmatrix}$ has singular values $2$ and $0$), spectral steepest descent $-\eta\mathbf{U}\mathbf{V}^\top$ moves with equal step size $\eta$ along every active singular direction $(\mathbf{u}\_i, \mathbf{v}\_i)$ of the gradient. Figure: Singular values of a gradient matrix… shows what this does to the spectrum: a gradient dominated by a few directions becomes an update that weights all of them equally.

![Singular values of a gradient matrix $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ relative to the largest, $\sigma\_i/\sigma\_1$ (left), and of its orthogonalization $\mathbf{U}\mathbf{V}^\top$ (right). Orthogonalization keeps the singular vectors and sets every nonzero singular value to $1$, so the update moves by $\eta$ along each of them.](img/mdl-opt-muon-spectrum.svg)

<a id="fig_opt_muon_spectrum" name="fig_opt_muon_spectrum"></a>

Steepest descent under three norm geometries.

<a id="tab_muon_norms" name="tab_muon_norms"></a>

| Norm ball on update | Steepest direction | Linearized decrease (dual norm) | Suited parameter group |
|:--|:--|:--|:--|
| Euclidean ($\\|\mathbf{d}\\|\_2 \leq \eta$) | $-\eta\\, \mathbf{g} / \\|\mathbf{g}\\|\_2$ | $\eta\\, \\|\mathbf{g}\\|\_2$ | Unstructured vector (SGD) |
| Coordinate box ($\\|\mathbf{d}\\|\_\infty \leq \eta$) | $-\eta\\, \mathrm{sign}(\mathbf{g})$ | $\eta\\, \\|\mathbf{g}\\|\_1$ | Heterogeneous coordinates / embeddings (AdamW) |
| Spectral ($\\|\Delta \mathbf{W}\\|\_2 \leq \eta$) | $-\eta\\, \mathbf{U}\mathbf{V}^\top$ | $\eta \\|\mathbf{G}\\|\_\ast = \eta \sum\_i \sigma\_i$ | Dense 2D hidden weight matrices (Muon) |

#### Connection to Matrix Preconditioners (Shampoo) and Parameter Partitioning <a id="connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning" name="connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning"></a>

The orthogonalized gradient $\mathbf{U}\mathbf{V}^\top$ also arises as the zero-memory limit of Kronecker-factored matrix preconditioning. **Shampoo** (Gupta et al., 2018) accumulates left and right Gram matrices $\mathbf{L}\_t = \sum\_{s \le t} \mathbf{G}\_s \mathbf{G}\_s^\top$ and $\mathbf{R}\_t = \sum\_{s \le t} \mathbf{G}\_s^\top \mathbf{G}\_s$ and preconditions the gradient via $\mathbf{L}\_t^{-1/4}\mathbf{G}\_t\mathbf{R}\_t^{-1/4}$. Evaluated on a single gradient $\mathbf{G} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ without historical accumulation, the singular values cancel identically:

$$
(\mathbf{G}\mathbf{G}^\top)^{-1/4}\\, \mathbf{G}\\, (\mathbf{G}^\top\mathbf{G})^{-1/4} = \mathbf{U}\boldsymbol{\Sigma}^{-1/2}\mathbf{U}^\top \cdot \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \cdot \mathbf{V}\boldsymbol{\Sigma}^{-1/2}\mathbf{V}^\top = \mathbf{U}\mathbf{V}^\top.
$$

<p align="right">(9.6.3)</p>

<a id="eq_muon-shampoo" name="eq_muon-shampoo"></a>

By applying orthogonalization to a standard first-moment momentum buffer rather than storing and inverting $\mathbf{L}\_t$ and $\mathbf{R}\_t$, Muon captures full-matrix preconditioning with only a single momentum buffer per matrix ([Structured Preconditioners](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-preconditioning-ladder)).

Because the spectral-norm geometry applies specifically to dense linear maps between activation spaces, Muon is applied **only to hidden 2D weight matrices** (attention `qkv`/`proj` and MLP weights). Embedding tables (which perform one-hot row lookups), 1D biases and LayerNorm scales, and the final vocabulary readout head are optimized with AdamW (Jordan et al., 2024).

### Orthogonalization by Newton–Schulz <a id="subsec_muon-newton-schulz" name="subsec_muon-newton-schulz"></a>

Computing $\mathbf{U}\mathbf{V}^\top$ via an explicit SVD is prohibitively slow during training. Instead, observe that any **odd matrix polynomial** acts independently on the singular values of $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ while preserving its singular vectors:

$$
p(\mathbf{X}) = a\mathbf{X} + b\\,(\mathbf{X}\mathbf{X}^\top)\mathbf{X} + c\\,(\mathbf{X}\mathbf{X}^\top)^2\mathbf{X} = \mathbf{U}\\, p(\boldsymbol{\Sigma})\\, \mathbf{V}^\top,
$$

<p align="right">(9.6.4)</p>

<a id="eq_muon-odd-poly" name="eq_muon-odd-poly"></a>

since $\mathbf{X}\mathbf{X}^\top = \mathbf{U}\boldsymbol{\Sigma}^2\mathbf{U}^\top$. Normalizing $\mathbf{X} \leftarrow \mathbf{X} / \\|\mathbf{X}\\|\_F$ first ensures that all singular values lie in $[0, 1]$. Iterating an odd scalar polynomial $p(x)$ that maps $(0, 1]$ toward $1$ (**Newton–Schulz iteration**, [Orthogonalized Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-orthogonalized-updates)) therefore orthogonalizes $\mathbf{X}$ using only fast matrix multiplications.

Rather than the classical cubic $p(x) = \frac{3}{2}x - \frac{1}{2}x^3$ (whose small slope $p'(0) = 1.5$ lifts small singular values too slowly over $5$ steps), Jordan et al. (2024) use a tuned quintic polynomial with a steep initial slope $p'(0) = 3.4445$:

$$
p(x) = 3.4445\\,x - 4.7750\\,x^3 + 2.0315\\,x^5.
$$

<p align="right">(9.6.5)</p>

<a id="eq_muon-quintic" name="eq_muon-quintic"></a>

As shown in Figure: Newton–Schulz polynomials acting on singular values, five compositions of [Eq. 9.6.5](#eq_muon-quintic) lift every singular value in $[0.01, 1]$ into the narrow band $[0.68, 1.13]$ (and every singular value above $0.0015$ to at least $0.68$), trading exact asymptotic convergence to $1$ for rapid $5$-step inflation of small singular directions.

![Newton–Schulz polynomials acting on singular values. Left: single application of the classical cubic vs. the tuned quintic Eq. 9.6.5. Right: five composed iterations on $[10^{-3}, 1]$ (alongside the multi-polynomial Polar Express variant (Amsel et al., 2026)).](img/mdl-opt-ns-maps.svg)

<a id="fig_opt_ns_maps" name="fig_opt_ns_maps"></a>

<a id="muon-orthogonalization-by-newton-schulz-1" name="muon-orthogonalization-by-newton-schulz-1"></a>

```python
def newton_schulz(M, num_iters=5, a=3.4445, b=-4.7750, c=2.0315, eps=1e-7):
    """Approximate the orthogonalization U V^T of M by num_iters steps of
    the odd polynomial a x + b x^3 + c x^5 (Jordan et al.'s tuned quintic)."""
    tall = M.shape[0] > M.shape[1]
    X = M.T if tall else M  # Keep the Gram factor X @ X.T small
    X = X / (X.norm() + eps)
    for _ in range(num_iters):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X
```

For an $m \times n$ matrix ($m \le n$) and token batch size $B$, five Newton–Schulz iterations cost $5(4m^2n + 2m^3)$ FLOPs compared to $6mnB$ FLOPs for the forward and backward passes—an overhead of $\sim 5m/B$ ($\lt 1\\%$ at production batch sizes $B \sim 5 \times 10^5$, and $\sim 12\\%$ on `TinyLM` at $B = 4{,}096$). Applying `newton_schulz` to a $96 \times 64$ Gaussian matrix illustrates how the iterations collapse the singular value spectrum: into $[0.68, 1.20]$ after $k = 3$ and $[0.68, 1.13]$ after $k = 5$:

<a id="muon-orthogonalization-by-newton-schulz-2" name="muon-orthogonalization-by-newton-schulz-2"></a>

```python
G = torch.randn(96, 64)
sigmas = [torch.linalg.svdvals(newton_schulz(G, num_iters=k))
          for k in (0, 1, 3, 5)]
d2l.plot(torch.arange(1, 65), sigmas, 'index', 'singular value',
         legend=[f'k = {k}' for k in (0, 1, 3, 5)], yscale='log')
for k, sigma in zip((3, 5), sigmas[2:]):
    print(f'after {k} iterations: [{sigma.min():.2f}, {sigma.max():.2f}]')
```

On real network gradients, two details work in Muon's favor: first, Muon orthogonalizes the Nesterov momentum buffer $\mathbf{G}\_t + \beta\mathbf{M}\_t$ (averaged over $\sim 1/(1-\beta) = 20$ steps at $\beta = 0.95$) rather than a noisy single-batch gradient; second, any singular value below $0.15\\%$ of the Frobenius norm (where $3.4445^5 \approx 485$ is insufficient to reach $0.68$) is amplified linearly rather than pushed all the way to $1$, naturally damping pure noise directions in the trailing spectrum.

### Muon from Scratch <a id="muon-from-scratch" name="muon-from-scratch"></a>

#### The Update and RMS Alignment <a id="the-update-and-rms-alignment" name="the-update-and-rms-alignment"></a>

For an $m \times n$ hidden weight matrix $\mathbf{W}$ with gradient $\mathbf{G}\_t$, Muon updates the momentum buffer $\mathbf{M}\_t$ ($\beta = 0.95$) and applies five Newton–Schulz iterations $\mathrm{NS}\_5$ to the Nesterov look-ahead gradient $\mathbf{G}\_t + \beta\mathbf{M}\_t$, combined with decoupled weight decay (Liu et al., 2025):

$$
\begin{aligned}
\mathbf{M}\_t &= \beta\\, \mathbf{M}\_{t-1} + \mathbf{G}\_t, \\
\mathbf{W}\_{t+1} &= (1 - \eta\lambda)\\, \mathbf{W}\_t - \eta \cdot 0.2 \sqrt{\max(m, n)}\\; \mathrm{NS}\_5(\mathbf{G}\_t + \beta\\, \mathbf{M}\_t).
\end{aligned}
$$

<p align="right">(9.6.6)</p>

<a id="eq_muon-update" name="eq_muon-update"></a>

Why multiply by $0.2\sqrt{\max(m, n)}$? An orthogonal $m \times n$ matrix $\mathbf{U}\mathbf{V}^\top$ has $\min(m, n)$ unit singular values, Frobenius norm $\sqrt{\min(m, n)}$, and entrywise RMS $\sqrt{\min(m, n)/(mn)} = 1/\sqrt{\max(m, n)}$. Multiplying by $0.2\sqrt{\max(m, n)}$ gives the update an entrywise RMS of $0.2\\,\eta$ regardless of matrix dimensions—matching the empirical $\sim 0.2\\,\eta$ entrywise RMS step of AdamW measured in [Section 9.5](#sec_adam) so that both optimizers can share the same learning rate $\eta$ and weight decay $\lambda$ (Liu et al., 2025).

<a id="muon-the-update" name="muon-the-update"></a>

```python
class Muon(torch.optim.Optimizer):
    """Steepest descent under the spectral norm: orthogonalized momentum."""
    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: allocate the momentum buffer
                    state['buf'] = torch.zeros_like(p)
                buf = state['buf'].mul_(group['momentum']).add_(p.grad)
                G = p.grad + group['momentum'] * buf  # Nesterov momentum
                M = G.reshape(len(G), -1)             # Flattens conv kernels
                O = newton_schulz(M).reshape(p.shape)
                rms_scale = 0.2 * math.sqrt(max(M.shape))  # AdamW's RMS
                p.mul_(1 - group['lr'] * group['weight_decay'])  # Decoupled
                p.add_(O, alpha=-group['lr'] * rms_scale)
```

We wrote Muon ourselves to see every step of it, but the framework also ships one. How do its settings relate to the factor $0.2\sqrt{\max(m, n)}$ of [Eq. 9.6.6](#eq_muon-update)? To find out, we take a single step from zero weights on a $96 \times 64$ Gaussian gradient, once with our implementation and once with the library's, and compare the two updates:

<a id="muon-the-update-and-rms-alignment-1" name="muon-the-update-and-rms-alignment-1"></a>

```python
grad, steps = torch.randn(96, 64), []
for make in (lambda p: Muon([p], lr=0.01),
             lambda p: torch.optim.Muon([p], lr=0.01,
                                        adjust_lr_fn='match_rms_adamw')):
    p = nn.Parameter(torch.zeros(96, 64))
    p.grad = grad.clone()
    make(p).step()
    steps.append(p.detach())  # The update, since p started at zero
for name, step in zip(('ours', 'torch.optim.Muon'), steps):
    rms = step.pow(2).mean().sqrt()
    print(f'{name:16s} update RMS / lr = {rms / 0.01:.3f}')
gap = (steps[0] - steps[1]).norm() / steps[0].norm()
print(f'relative difference: {gap:.1e}')
```

The two updates agree to within about a percent, and both have an entrywise RMS of about $0.18\\,\eta$. This is a little below the nominal $0.2\\,\eta$ because five Newton–Schulz iterations leave the singular values spread between $0.68$ and $1.13$, not at $1$. The experiments below keep our own implementation.

`torch.optim.Muon` accepts only 2D parameters, so biases, normalization parameters, and embeddings still need a second optimizer. Its setting `adjust_lr_fn='match_rms_adamw'` is the factor $0.2\sqrt{\max(m, n)}$; the default, `'original'`, multiplies by $\sqrt{\max(1, m/n)}$ instead, and the default weight decay is $0.1$. The library runs Newton–Schulz in bfloat16, which accounts for the difference of about a percent between the two updates.

#### Parameter Groups and Hybrid Optimizer <a id="subsec_muon-parameter-groups" name="subsec_muon-parameter-groups"></a>

On `TinyLM`, routing the $8$ internal block matrices (`qkv`, `proj`, `mlp1`, `mlp2` across $2$ blocks) to Muon and the remaining $22$ tensors (embeddings, LayerNorm vectors, biases, and output head) to AdamW assigns $393{,}216$ of the $470{,}784$ parameters ($84\\%$) to Muon. Because Muon stores only one momentum buffer per parameter instead of AdamW's two moments, the hybrid optimizer reduces total optimizer-state memory by $42\\%$.

<a id="muon-dividing-the-census-1" name="muon-dividing-the-census-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)

def split_lm(model):
    hidden, rest = [], []
    for name, p in model.named_parameters():
        is_hidden = p.ndim == 2 and 'emb' not in name and 'head' not in name
        (hidden if is_hidden else rest).append(p)
    return hidden, rest

hidden, rest = split_lm(d2l.TinyLM(len(data.vocab)))
print(f'Muon:  {len(hidden):>2} tensors, '
      f'{sum(p.numel() for p in hidden):>7} parameters')
print(f'AdamW: {len(rest):>2} tensors, '
      f'{sum(p.numel() for p in rest):>7} parameters')
```

We then combine `Muon` (with decoupled weight decay on the hidden 2D matrices) and `AdamW` (without weight decay on the remaining parameters) into a single hybrid optimizer via `muon_adamw`:

<a id="muon-dividing-the-census-2" name="muon-dividing-the-census-2"></a>

```python
class MultiOptimizer:
    """Apply independent optimizers to disjoint parameter groups."""
    def __init__(self, *optimizers):
        self.optimizers = optimizers

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

def muon_adamw(hidden, rest, lr, weight_decay):
    """Muon with decoupled weight decay on hidden, AdamW without it on rest."""
    return MultiOptimizer(Muon(hidden, lr, weight_decay=weight_decay),
                          torch.optim.AdamW(rest, lr, weight_decay=0.0))
```

#### Comparison with AdamW <a id="subsec_muon-comparison" name="subsec_muon-comparison"></a>

We benchmark the Muon+AdamW hybrid against standard AdamW across $\eta \in \\{10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\\}$ with $\lambda = 0.1$ on the hidden matrices for $2{,}000$ steps from shared initial weights, evaluating validation loss every $250$ steps. First we run the `adamw` baseline sweep via `run_lm`:

<a id="muon-the-race-on-the-language-model-1" name="muon-the-race-on-the-language-model-1"></a>

```python
def val_loss(model):
    """Mean cross-entropy per byte over the validation split."""
    return math.log(d2l.lm_perplexity(model, data.val_dataloader()))

def run_lm(make_optimizer, lrs, seed):
    """d2l.lr_sweep of TinyLM, validated every 250 steps."""
    return d2l.lr_sweep(lambda: d2l.TinyLM(len(data.vocab)), make_optimizer,
                        data, lrs, seed, evaluate=val_loss,
                        metric='validation loss', every=250)

lrs, wd = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1], 0.1

def adamw(model, lr):  # Decay on the hidden matrices only, as for Muon
    hidden, rest = split_lm(model)
    return torch.optim.AdamW([{'params': hidden, 'weight_decay': wd},
                              {'params': rest, 'weight_decay': 0.0}], lr=lr)

seed = random.getrandbits(32)  # One draw, shared by every run below
adamw_lm, adamw_val = run_lm(adamw, lrs, seed)
```

Next we sweep the `muon_adamw` hybrid across the exact same learning-rate grid `lrs` and initial `seed`:

<a id="muon-the-race-on-the-language-model-2" name="muon-the-race-on-the-language-model-2"></a>

```python
muon_lm, muon_val = run_lm(
    lambda model, lr: muon_adamw(*split_lm(model), lr, wd), lrs, seed)
```

Comparing each optimizer at its best validation learning rate (`best_adamw` and `best_muon`), we plot the smoothed training and validation curves and tabulate the step at which validation loss drops below $1.6$ nats alongside the usable learning-rate window:

<a id="muon-the-race-on-the-language-model-3" name="muon-the-race-on-the-language-model-3"></a>

```python
best_adamw = min(adamw_val, key=lambda lr: adamw_val[lr][-1])
best_muon = min(muon_val, key=lambda lr: muon_val[lr][-1])
d2l.plot([list(range(0, 2000, 25))] * 2 + [list(range(250, 2001, 250))] * 2,
         [d2l.smooth(adamw_lm[best_adamw]), d2l.smooth(muon_lm[best_muon]),
          adamw_val[best_adamw], muon_val[best_muon]], 'step', 'loss',
         legend=['AdamW, training', 'Muon + AdamW, training',
                 'AdamW, validation', 'Muon + AdamW, validation'],
         fmts=('C0-', 'C1-', 'C0o--', 'C1o--'), ylim=(1.4, 2.6),
         figsize=(5, 3.5))
print('validation loss  lr     step 500  step 2000  below 1.6  within 0.15')
for name, lr, vals in [('AdamW', best_adamw, adamw_val),
                       ('Muon+AdamW', best_muon, muon_val)]:
    below = d2l.steps_to_reach(vals[lr], 1.6, k=1)  # Checkpoint 1, 2, ...
    near = [r for r in lrs if vals[r][-1] < vals[lr][-1] + 0.15]
    print(f'{name:<16} {lr:<6g} {vals[lr][1]:<9.3f} {vals[lr][-1]:<10.3f} '
          f'{250 * below if below else "never":<10} '
          f'{near[0]:g} to {near[-1]:g}')
```

On `TinyLM`, Muon+AdamW establishes a $\gt 0.1$-nat validation lead at step $500$, crosses the $1.6$-nat threshold at least one checkpoint ($250$ steps) earlier than AdamW, and expands the usable learning-rate window up to $\eta = 3 \times 10^{-2}$ (where AdamW finishes well above $2$ nats because rank-$1$ early gradients under entrywise normalization can have spectral norm $\sqrt{\min(m, n)}$ times larger than an orthogonalized update).

At larger scale the advantage is smaller and less well documented. With full learning-rate decay, Wen et al. (2025) measure step reductions over heavily tuned AdamW that shrink as the model grows, from about $1.4\times$ at $0.1\text{B}$ parameters to about $1.1\times$ at $1.2\text{B}$. Liu et al. (2025) report roughly twice the compute efficiency of AdamW in their own scaling experiments. The trillion-parameter Kimi K2 was trained with Muon and attention-logit clipping (Kimi & Team, 2025), but no AdamW run exists at that size to compare it with. The saving in optimizer state, nearly half, does not depend on scale.

### Summary <a id="summary-6" name="summary-6"></a>

Steepest descent is defined relative to the norm ball bounding the update: the Euclidean $\ell\_2$ ball yields SGD, the coordinate $\ell\_\infty$ box yields sign descent (smoothed by Adam), and the spectral norm ball $\\|\Delta\mathbf{W}\\|\_2 \le \eta$ yields the orthogonalized gradient $-\eta\mathbf{U}\mathbf{V}^\top$, which steps equally along every active singular direction of a matrix operator. **Muon** approximates $\mathbf{U}\mathbf{V}^\top$ on the Nesterov momentum buffer of each hidden 2D weight matrix via five iterations of a tuned quintic Newton–Schulz polynomial [Eq. 9.6.5](#eq_muon-quintic), scales the update by $0.2\sqrt{\max(m, n)}$ to match AdamW's entrywise RMS step size, and applies decoupled weight decay while leaving embeddings, 1D vectors, and the readout head to AdamW. On `TinyLM`, this Muon+AdamW hybrid accelerates early convergence, remains stable at $3\times$ higher learning rates than AdamW, and reduces optimizer-state memory by $42\\%$.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_muon-diagonal-entry" name="ex_muon-diagonal-entry"></a>**Diagonal-entry bound and uniqueness of the spectral step.** Let $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns. Show that $\\|\mathbf{U}^\top\mathbf{A}\mathbf{V}\\|\_2 \le \\|\mathbf{A}\\|\_2$ and $|(\mathbf{U}^\top\mathbf{A}\mathbf{V})\_{ii}| \le \\|\mathbf{A}\\|\_2$, and determine when the minimizer $\Delta\mathbf{W}^\star = -\eta\mathbf{U}\mathbf{V}^\top$ in [Eq. 9.6.2](#eq_muon-spectral-step) is unique.

1. <a id="ex_muon-step-size" name="ex_muon-step-size"></a>[code] **Empirical update RMS and singular value spectrum.** Instrument `Muon` on `TinyLM` to track the entrywise RMS of $\Delta\mathbf{W} / \eta$ across $2{,}000$ steps and compare the singular value spectrum of a single minibatch gradient $\mathbf{G}\_t$ against the momentum buffer $\mathbf{M}\_t$ at step $0$ and step $500$.

1. <a id="ex_muon-iterations" name="ex_muon-iterations"></a>[code] **Newton–Schulz iteration count and polynomial degree.** Compare `num_iters` $\in \\{1, 3, 5, 10\\}$ with the tuned quintic [Eq. 9.6.5](#eq_muon-quintic) against $5$ iterations of the classical cubic $p(x) = 1.5x - 0.5x^3$ on `TinyLM`, reporting validation loss and wall-clock step time.

1. <a id="ex_muon-embeddings" name="ex_muon-embeddings"></a>[code] **Why embeddings remain with AdamW.**
    1. If an $m \times n$ gradient matrix $\mathbf{M}$ has only $r \le n$ nonzero linearly independent rows (corresponding to $r$ distinct tokens in a minibatch), show that every active row of $\mathbf{U}\mathbf{V}^\top$ has unit $\ell\_2$ norm regardless of whether its token occurred once or $500$ times.
    1. Move `token_emb` into the Muon parameter group on `TinyLM` and verify empirically that validation perplexity degrades compared to keeping `token_emb` in the AdamW group.

[Discussions](https://d2l.discourse.group/t/36764)

## Schedules <a id="sec_scheduler" name="sec_scheduler"></a>

Throughout the preceding sections, we held the learning rate $\eta$ constant across training—and twice observed why a fixed step size is suboptimal. Under minibatch SGD ([Section 9.2](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)), a constant learning rate traps the iterate in a stationary noise ball of variance $O(\eta\sigma^2 / \lambda)$: halving $\eta$ halves the noise floor but doubles the transient steps required to reach it. Under normalized optimizers such as AdamW ([Section 9.5](#sec_adam)) and Muon ([Section 9.6](#sec_muon)), the update magnitude remains $O(\eta)$ even as the gradient approaches zero, preventing the iterate from settling at a minimum until $\eta$ is reduced.

Modern training recipes resolve this trade-off with a **learning-rate schedule** $\eta\_t$ that varies across steps $t = 0, \ldots, T-1$. Almost every contemporary schedule combines two phases: an initial **warmup** ramp from zero to a peak learning rate $\eta\_0$, followed by a **decay** phase toward zero. In this section, we first analyze learning-rate decay on the noisy quadratic valley in terms of two quantities—the **cumulative learning-rate budget** $B\_T = \sum\_{t=0}^{T-1}\eta\_t$ and the **terminal learning rate** $\eta\_T$. We then compare constant, cosine, and warmup–stable–decay (WSD) schedules on `TinyLM`, demonstrate why linear warmup prevents early step instability at high peak learning rates, and show how branching short decay phases off a constant-rate plateau produces competitive checkpoints across multiple training horizons.

<a id="lr-scheduler-a-testbed-1" name="lr-scheduler-a-testbed-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="lr-scheduler-schedules-1" name="lr-scheduler-schedules-1"></a>

```python
import copy
import random
```

### Learning-Rate Decay on the Noisy Valley <a id="subsec_scheduler-valley" name="subsec_scheduler-valley"></a>

Consider a single coordinate of the quadratic valley with curvature $\lambda \gt  0$ and zero-mean gradient noise $\xi\_t$ of variance $\sigma^2$ under time-varying step sizes $\eta\_t$:

$$x\_{t+1} = (1 - \eta\_t \lambda)\\, x\_t - \eta\_t\\, \xi\_t.$$

Over $t$ steps, the deterministic mean contracts by $\prod\_{s \lt  t}(1 - \eta\_s\lambda) \approx e^{-\lambda B\_t}$, where

$$B\_t = \sum\_{s=0}^{t-1} \eta\_s$$

is the **cumulative learning-rate budget** (the area under the learning-rate curve up to step $t$). Provided that $\eta\_t$ changes slowly over the local relaxation window $1/(\eta\_t\lambda)$, the variance tracks the instantaneous noise ball $\eta\_t\sigma^2 / (2\lambda)$, yielding the mean-squared error decomposition

$$\mathbb{E}\big[x\_t^2\big] \approx e^{-2\lambda B\_t}\\, x\_0^2 + \frac{\eta\_t\\, \sigma^2}{2\lambda}.$$

<p align="right">(9.7.1)</p>

<a id="eq_scheduler-bias-noise" name="eq_scheduler-bias-noise"></a>

Equation [Eq. 9.7.1](#eq_scheduler-bias-noise) highlights the two requirements on any finite-horizon schedule over $T$ steps:

1. **Sufficient cumulative budget $B\_T$:** The total budget $B\_T = \sum\_{t=0}^{T-1}\eta\_t$ must be large enough that the initial bias $e^{-2\lambda\_{\min} B\_T} x\_0^2$ vanishes along the flattest direction.
2. **Small terminal learning rate $\eta\_T$ with sufficient remaining budget:** The terminal rate $\eta\_T$ must decay toward zero slowly enough that noise injected at intermediate steps $s$ is contracted by the remaining budget $R\_s = \sum\_{u=s}^{T-1}\eta\_u \gtrsim 1/\lambda\_{\min}$.

Three classical parametric schedule families are piecewise-constant (step) decay, exponential decay, and polynomial decay:

$$
\begin{aligned}
\eta\_t &= \eta\_i \quad \textrm{for } t\_i \leq t \lt  t\_{i+1} && \textrm{(piecewise constant)}, \\
\eta\_t &= \eta\_0\\, \gamma^t && \textrm{(exponential)}, \\
\eta\_t &= \eta\_0\\, (1 + t/\tau)^{-\alpha} && \textrm{(polynomial)},
\end{aligned}
$$

<p align="right">(9.7.2)</p>

<a id="eq_scheduler-classical" name="eq_scheduler-classical"></a>

with decay factor $\gamma \in (0, 1)$, timescale $\tau \gt  0$, and exponent $\alpha \gt  0$. Simulating $1{,}000$ independent SGD runs on the valley $f(\mathbf{x}) = 0.1 x\_1^2 + 2 x\_2^2$ over $T = 3{,}000$ steps illustrates how the cumulative budget $B\_T$ and terminal rate $\eta\_T$ govern convergence—and why overly rapid exponential decay freezes noise:

<a id="lr-scheduler-four-schedules-on-the-valley" name="lr-scheduler-four-schedules-on-the-valley"></a>

```python
def sgd_valley(schedule, num_steps=3000, num_runs=1000):
    """Mean squared distance to the minimum of SGD runs on the valley."""
    rng = np.random.default_rng()
    h = np.array(d2l.VALLEY_CURVATURES)  # Curvatures along x1 and x2
    x = np.tile([-5.0, -2.0], (num_runs, 1))
    dist = []
    for t in range(num_steps):
        x = x - schedule(t) * (h * x + rng.normal(size=x.shape))
        dist.append((x ** 2).sum(axis=1).mean())
    return dist

valley_schedules = {
    'constant': lambda t: 0.1,
    'exponential': lambda t: 0.4 * 0.98 ** t,
    'polynomial 1/2': lambda t: 0.4 / (1 + t / 25) ** 0.5,
    'polynomial 1': lambda t: 0.4 / (1 + t / 25)}
dists = {}
for name, schedule in valley_schedules.items():
    dists[name] = sgd_valley(schedule)
    budget = sum(schedule(t) for t in range(3000))
    print(f'{name:15s} budget {budget:6.1f}, final rate {schedule(2999):.2g}, '
          f'mean squared distance {dists[name][-1]:.3f}')
d2l.plot(np.arange(1, 3001), list(dists.values()), 'step',
         'mean squared distance', legend=list(dists), xscale='log',
         yscale='log')
```

The constant rate ($\eta = 0.1$) plateaus at its stationary noise ball ($0.25 + 0.016 \approx 0.27$). Polynomial decay with $\alpha = 1/2$ ($\eta\_T \approx 0.036$) and $\alpha = 1$ ($\eta\_T \approx 0.0033$) track [Eq. 9.7.1](#eq_scheduler-bias-noise) down to $0.09\text{--}0.10$ and $0.011\text{--}0.012$, respectively. By contrast, exponential decay ($\gamma = 0.98$) has a terminal rate of $10^{-27}$ yet freezes at a mean-squared error of $0.12\text{--}0.13$: because its remaining budget after step $s$ is only $R\_s \approx \eta\_s / (1-\gamma) = 50\eta\_s$, noise injected once $\eta\_s \lesssim 0.1$ ($R\_s \lambda\_1 \lesssim 1$) is never contracted away, leaving a frozen variance of $(1-\gamma)\sigma^2 / (4\lambda\_1^2) = 0.125$ (Exercise [Frozen noise under exponential decay](#ex_scheduler-frozen-noise)).

### Decay Shapes on a Language Model <a id="subsec_scheduler-decay-shapes" name="subsec_scheduler-decay-shapes"></a>

On a fixed step budget $T$, two decay profiles dominate modern deep learning:

* **Cosine decay** (Loshchilov & Hutter, 2016), which follows a half-cosine wave from peak rate $\eta\_0$ at $t = 0$ to terminal rate $\eta\_T$ at $t = T$:
  $$
  \eta\_t = \eta\_T + \frac{\eta\_0 - \eta\_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$

  <p align="right">(9.7.3)</p>

<a id="eq_scheduler-cosine" name="eq_scheduler-cosine"></a>

  When $\eta\_T = 0$, cosine decay has cumulative budget $B\_T = \frac{1}{2}\eta\_0 T$ (half the budget of a constant rate $\eta\_0$).
* **Stable–then–decay (late linear decay)**, which holds the peak rate $\eta\_0$ constant until step $t\_{\text{decay}}$ (here $0.8\\,T = 1{,}600$) and then decays linearly to $0$ over the final $20\\%$ of training, preserving $90\\%$ of the constant-rate budget ($B\_T = 0.9\\,\eta\_0 T$) while still finishing at $\eta\_T = 0$.

To compare constant, cosine, and stable–then–decay schedules ($\eta\_0 = 3 \times 10^{-3}, T = 2{,}000$) with AdamW ($\lambda = 0$) on `TinyLM`, we first load `WikiText103` and define the model constructor `tiny_lm(seed)` and scheduled optimizer wrapper `adamw(model, schedule)`:

<a id="lr-scheduler-language-model-1" name="lr-scheduler-language-model-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = lambda: random.getrandbits(31)

def tiny_lm(seed):
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())

class Scheduled:
    """An optimizer whose learning rate at step t is schedule(t)."""
    def __init__(self, optimizer, schedule, start=0):
        self.optimizer = optimizer  # Its rate is 1, which LambdaLR multiplies
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, schedule, last_epoch=start - 1)

    def step(self):
        self.optimizer.step()
        self.scheduler.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return Scheduled(torch.optim.AdamW(model.parameters(), lr=1.0,
                                       weight_decay=0), schedule)
```

Next we define the schedule functions `constant`, `cosine`, and `stable_decay` (which holds $\eta\_0$ until `decay_start=1600` before decaying linearly to zero at $T = 2{,}000$), along with the linear ramp wrapper `warmup`:

<a id="lr-scheduler-language-model-2" name="lr-scheduler-language-model-2"></a>

```python
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + math.cos(math.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * min(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: min(1, (t + 1) / num_steps) * schedule(t)
```

We now train `TinyLM` under each of the three decay profiles across two seeds, recording the cumulative budget $B\_T$ and the validation loss at step $1{,}500$ (before late decay starts) and step $2{,}000$:

<a id="lr-scheduler-decay-on-a-language-model-1" name="lr-scheduler-decay-on-a-language-model-1"></a>

```python
schedules = {'constant': constant, 'cosine': cosine,
             'stable, then decay': stable_decay}
val_loss = lambda model: math.log(d2l.lm_perplexity(model,
                                                    data.val_dataloader()))
seeds, curves = [new_seed(), new_seed()], {}
print(f'{"schedule":<20}{"budget":>7}  validation loss at step 1500, 2000')
for name, schedule in schedules.items():
    at_1500, at_2000 = [], []
    for seed in seeds:
        model = tiny_lm(seed)
        optimizer = adamw(model, schedule)
        losses = d2l.train_steps(model, data, optimizer, 1500)
        at_1500.append(val_loss(model))
        losses += d2l.train_steps(model, data, optimizer, 500)
        at_2000.append(val_loss(model))
    curves[name] = d2l.smooth(losses)
    budget = sum(float(schedule(t)) for t in range(2000))
    print(f'{name:<20}{budget:7.2f}  ', ' '.join(f'{v:.3f}' for v in at_1500),
          '  ', ' '.join(f'{v:.3f}' for v in at_2000))
d2l.plot(list(range(25, 2001, 25)), list(curves.values()), 'step',
         'training loss', legend=list(curves), xlim=[500, 2000],
         ylim=[1.45, 1.95])
```

At step $1{,}500$, cosine decay leads because its learning rate has already fallen to $15\\%$ of the peak, damping high-frequency oscillation. However, between steps $1{,}600$ and $2{,}000$, when `stable_decay` linearly reduces $\eta\_t \to 0$, its loss drops sharply by $\sim 0.10$ nats—finishing $0.05\text{--}0.06$ nats below the constant schedule and $\sim 0.05$ nats ahead of cosine decay, which had only half the cumulative travel budget ($B\_T = 3.0$ vs. $5.4$). Notice that comparing checkpoints before learning-rate decay completes can reverse the true end-of-training ranking (Wen et al., 2025).

### Learning-Rate Warmup <a id="subsec_scheduler-warmup" name="subsec_scheduler-warmup"></a>

While decay settles the iterate at the end of training, **learning-rate warmup** stabilizes the opening steps by ramping $\eta\_t$ linearly from $0$ to $\eta\_0$ over $W$ steps (typically $1\\%\text{--}5\\%$ of $T$).

Why is warmup needed? First, under Adam ([Section 9.5](#sec_adam)), step $1$ moves every coordinate by $\pm\eta\_0$ based on a single minibatch before the momentum average $\mathbf{m}\_t$ and second-moment average $\mathbf{v}\_t$ have accumulated multi-batch statistics. On `TinyLM`, where initial linear weight matrices have $\text{RMS}(\mathbf{W}\_0) \approx 0.045$, a cold start at $\eta\_0 = 0.03$ alters every weight by $\sim 67\\%$ of its initial magnitude on step $1$, corrupting the initialization and causing the run to stall near $2.8$ nats. Second, as shown in [The Edge of Stability](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-edge-of-stability), gradually raising $\eta\_t$ lowers the sharpness ceiling progressively ($2/\eta\_t$ for gradient descent, about $38/\eta\_t$ on the preconditioned sharpness for Adam), guiding the network into a flat region that can tolerate the peak learning rate (Goyal et al., 2017; Kalra & Barkeshli, 2024).

Adding a $20$-step linear ramp (`warmup(peak, 20)`, just $1\\%$ of the $2{,}000$-step run) caps the initial relative weight change at about $10\\%$ and rescues training at $\eta\_0 = 0.03$, lowering the final validation loss by about a full nat. To measure the step-by-step weight change, `linear_weights` extracts the 2D non-embedding weight matrices of `TinyLM`:

<a id="lr-scheduler-cold-and-ramped-1" name="lr-scheduler-cold-and-ramped-1"></a>

```python
def linear_weights(model):
    return [p.detach().clone() for name, p in model.named_parameters()
            if p.ndim == 2 and 'emb' not in name]
```

Using `relative_change` to compute $\\|\Delta\mathbf{W}\\|\_{\text{RMS}} / \\|\mathbf{W}\\|\_{\text{RMS}}$ at steps $1, 5, 20,$ and $100$, we compare a cold start at $\eta\_0 = 0.03$ against a $20$-step linear warmup over $2{,}000$ steps:

<a id="lr-scheduler-cold-and-ramped-2" name="lr-scheduler-cold-and-ramped-2"></a>

```python
def relative_change(old, new):
    """RMS change of a list of weight matrices relative to their RMS."""
    return math.sqrt(float(sum(((n - o) ** 2).sum() for o, n in zip(old, new))
                           / sum((o ** 2).sum() for o in old)))

peak = lambda t: constant(t, eta=3e-2)
seed = new_seed()
print('step size / weight size at steps 1, 5, 20, 100; final loss')
for name, schedule in [('cold start', peak),
                       ('20-step ramp', warmup(peak, 20))]:
    model = tiny_lm(seed)
    optimizer = adamw(model, schedule)
    losses, sizes = [], []
    for step in range(1, 101):
        before = linear_weights(model)
        losses += d2l.train_steps(model, data, optimizer, 1)
        if step in (1, 5, 20, 100):
            sizes.append(relative_change(before, linear_weights(model)))
    losses += d2l.train_steps(model, data, optimizer, 1900)
    print(f'{name:<14}', ' '.join(f'{s:.2f}' for s in sizes),
          f'  training {d2l.final_loss(losses):.3f},',
          f'validation {val_loss(model):.3f}')
```

### Warmup–Stable–Decay (WSD) and Checkpoint Branching <a id="warmupstabledecay-wsd-and-checkpoint-branching" name="warmupstabledecay-wsd-and-checkpoint-branching"></a>

Cosine decay [Eq. 9.7.3](#eq_scheduler-cosine) requires fixing the total step horizon $T$ before step $1$: intermediate checkpoints are still at elevated learning rates, and extending training beyond $T$ requires restarting or splicing schedules. Combining a short warmup with a constant peak-rate plateau and a short final decay yields the **warmup–stable–decay (WSD)** schedule (Hu et al., 2024; Hagele et al., 2024).

Geometrically, Wen et al. (2024) model the WSD trajectory via a **river valley** landscape (Figure: The river-valley geometry of warmup–stable–decay (WSD): the high…): during the high-rate plateau, the iterate oscillates across the steep transverse walls while making rapid progress down the flat longitudinal river bed; the short final decay damps the transverse oscillations (which have large curvature $\lambda\_{\text{steep}}$ and therefore require only a small remaining budget $R \gtrsim 1/\lambda\_{\text{steep}}$) and drops the iterate directly onto the valley floor.

![The river-valley geometry of warmup–stable–decay (WSD): the high constant plateau makes rapid progress downstream while oscillating across steep transverse walls, and a short decay branch quickly settles onto the valley floor.](img/mdl-opt-river-valley.svg)

<a id="fig_opt_river_valley" name="fig_opt_river_valley"></a>

#### Branching Off the Plateau <a id="subsec_scheduler-branching" name="subsec_scheduler-branching"></a>

Because the plateau phase does not depend on the target horizon $T$, we can maintain a single continuous plateau run and **branch** a short linear cooldown ($250$ steps) from any checkpoint. First, `branch(model, optimizer, schedule)` clones both the model weights and AdamW's moment buffers $(\mathbf{m}\_t, \mathbf{v}\_t)$ to continue under a cooldown `schedule`:

<a id="lr-scheduler-branching-1" name="lr-scheduler-branching-1"></a>

```python
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model, adam = copy.deepcopy((model, optimizer.optimizer))  # With moments
    return model, Scheduled(adam, schedule, optimizer.scheduler.last_epoch)
```

We now run a $2{,}000$-step constant-rate plateau on `TinyLM`, fork $250$-step linear decay branches at steps $500, 1{,}000,$ and $1{,}500$, and compare the step-$1{,}000 \to 1{,}250$ branch against a dedicated $1{,}250$-step run planned from scratch:

<a id="lr-scheduler-branching-2" name="lr-scheduler-branching-2"></a>

```python
seed = new_seed()  # The planned run below starts from the same weights
model = tiny_lm(seed)
optimizer = adamw(model, constant)
plateau, branched = {}, {}
for step in range(250, 2001, 250):
    d2l.train_steps(model, data, optimizer, 250)
    plateau[step] = val_loss(model)
    if step in (500, 1000, 1500):  # A 250-step decay on a copy
        decay = lambda t, s=step: stable_decay(t, decay_start=s, T=s + 250)
        twin, twin_optimizer = branch(model, optimizer, decay)
        d2l.train_steps(twin, data, twin_optimizer, 250)
        branched[step + 250] = val_loss(twin)
planned = tiny_lm(seed)  # Decays from step 1000 to 1250 by design
d2l.train_steps(planned, data, adamw(planned, lambda t: stable_decay(
    t, decay_start=1000, T=1250)), 1250)
print('step  plateau  branch')
for step, v in branched.items():
    print(f'{step:>4} {plateau[step]:8.3f} {v:7.3f}')
planned_loss = val_loss(planned)
print(f'planned run of 1250 steps: {planned_loss:.3f}')
d2l.plot([list(plateau), [1250]] + [[s - 250, s] for s in branched],
         [list(plateau.values()), [planned_loss]] +
         [[plateau[s - 250], v] for s, v in branched.items()],
         'step', 'validation loss', legend=['plateau', 'planned', 'branches'],
         fmts=('-', 'ko', 'r--', 'r--', 'r--'))
```

Every branched cooldown drops the validation loss sharply below the continuing plateau ($0.05\text{--}0.06$ nats at steps $1{,}250$ and $1{,}750$), and the branch at step $1{,}000 \to 1{,}250$ matches a dedicated $1{,}250$-step run planned from scratch—delivering finished models across three training horizons in $2{,}250$ total steps instead of $3{,}750$.

### Summary <a id="summary-7" name="summary-7"></a>

A learning-rate schedule $\eta\_t$ is governed by its **cumulative learning-rate budget** $B\_T = \sum\_{t=0}^{T-1}\eta\_t$, which sets how far the iterate travels along flat directions, and its **terminal learning rate** $\eta\_T$, which determines the final noise floor provided the remaining budget $R\_s \gtrsim 1/\lambda$ decays slowly enough to damp earlier noise. On `TinyLM`, decaying the learning rate to zero at the end of training eliminates the $O(\eta)$ step jitter of constant-rate AdamW and reduces validation loss by $0.05\text{--}0.06$ nats. **Linear warmup** over the first $1\\%\text{--}5\\%$ of steps prevents oversized initial Adam jumps before $(\mathbf{m}\_t, \mathbf{v}\_t)$ stabilize and steers the trajectory below the sharpness ceiling. Finally, **warmup–stable–decay (WSD)** holds $\eta\_0$ constant after warmup and decays only over the final $10\\%\text{--}20\\%$ of steps, preserving roughly $90\\%$ of the travel budget and allowing short cooldown branches to be forked from any intermediate checkpoint.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_scheduler-frozen-noise" name="ex_scheduler-frozen-noise"></a>[code] **Frozen noise under exponential decay.** Under $\eta\_s = \eta\_0\gamma^s$ with remaining budget $R\_s \approx \eta\_s/(1-\gamma)$, integrate $\sum\_{s} \eta\_s^2 \sigma^2 e^{-2\lambda R\_s}$ to show that the asymptotic frozen variance along curvature $\lambda$ is $(1-\gamma)\sigma^2 / (4\lambda^2)$ when $2\lambda\eta\_0 \gg 1-\gamma$. Verify this prediction with `sgd_valley` for $\gamma \in \\{0.98, 0.99, 0.995\\}$.

1. <a id="ex_scheduler-step-decay" name="ex_scheduler-step-decay"></a>[code] **Piecewise-constant step decay.** Use [Eq. 9.7.1](#eq_scheduler-bias-noise) to design a $3$-stage piecewise-constant schedule over $3{,}000$ steps on `sgd_valley` and compare its final mean-squared distance against $\alpha = 1$ polynomial decay (about $0.01$).

1. <a id="ex_scheduler-same-two-numbers" name="ex_scheduler-same-two-numbers"></a>[code] **Schedules with identical cumulative budget $B\_T$ and terminal rate $\eta\_T$.** ● Compare full-horizon linear decay $\eta\_t = \eta\_0(1 - t/T)$ and cosine decay [Eq. 9.7.3](#eq_scheduler-cosine) with $\eta\_T = 0$ (both of which have $B\_T = \eta\_0 T / 2$ and $\eta\_T = 0$) on `sgd_valley` ($\eta\_0 = 0.4, T = 3{,}000$), and explain why cosine decay finishes at a lower terminal distance by comparing their remaining budgets $R\_t$ near $t \approx T$.

1. <a id="ex_scheduler-warmup-length" name="ex_scheduler-warmup-length"></a>[code] **Warmup duration and maximum tolerable peak rate.** ● On `TinyLM`, vary the linear warmup length across $W \in \\{2, 5, 10, 20, 50\\}$ steps at $\eta\_0 = 0.03$, compare the minimum stable warmup against Adam's first-moment window $1/(1-\beta\_1) = 10$, and find how much a $20$-step warmup increases the maximum trainable peak learning rate $\eta\_0$.

[Discussions](https://d2l.discourse.group/t/1080)

