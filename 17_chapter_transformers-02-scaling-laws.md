# Transformers — Part 2 of 2

Part 2 of 2 of [Transformers](17_chapter_transformers.md).

## Scaling Laws <a id="sec_scaling-laws" name="sec_scaling-laws"></a>

When pretraining a Transformer language model ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)), two macroscopic quantities determine the compute bill: the number of **non-embedding parameters $N$** in the $L$ Transformer blocks, and the number of **training tokens $D$** streamed through the optimizer. Because each token requires a predictable number of floating-point operations (FLOPs) per parameter, a fixed training compute budget $C$ (in FLOPs) forces a direct trade-off between model size $N$ and data budget $D$: should we train a larger model for fewer steps, or a smaller model on more tokens?

Empirical **neural scaling laws** (Kaplan, 2020) revealed that validation cross-entropy loss follows a smooth power-law surface $\mathcal{L}(N, D)$ across orders of magnitude in $N$ and $D$. Hoffmann (2022) then showed that minimizing loss at fixed pretraining compute $C \approx 6 N D$ requires scaling model parameters $N^\ast(C)$ and training tokens $D^\ast(C)$ in **equal proportion** ($N^\ast \propto C^{1/2}, D^\ast \propto C^{1/2}$, with roughly $D^\ast / N^\ast \approx 20$ tokens per parameter, [Figure: Loss contours of the Chinchilla law with the refit constants of…](#fig_mdl-transformers-chinchilla)). This section derives the parameter census $N \approx 12 L d^2$ and the FLOP rule $C \approx 6 N D$, verifies both against exact operator counters, runs a 15-model scaling grid across 5 sizes and 3 token budgets on WikiText-103, and explains why accounting for **inference cost** shifts modern open models toward training smaller models far past the Chinchilla ratio.

<a id="scaling-laws-scaling-laws-and-the-modern-recipe" name="scaling-laws-scaling-laws-and-the-modern-recipe"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="scaling-laws-1" name="scaling-laws-1"></a>

```python
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
```

### Counting Parameters ($N \approx 12 L d^2$) and FLOPs ($C \approx 6 N D$) <a id="counting-parameters-n-12-l-d-2-and-flops-c-6-n-d" name="counting-parameters-n-12-l-d-2-and-flops-c-6-n-d"></a>

#### Blocks vs. Embeddings <a id="blocks-vs-embeddings" name="blocks-vs-embeddings"></a>

In a dense $L$-block `GPT` of hidden width $d$ with standard multi-head attention ($H_{\textrm{kv}} = H$) and `SwiGLU` width $d_{\textrm{ff}} = \mathrm{round}(\frac{8}{3}d)$ ([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)):

- Each attention sublayer holds four $d \times d$ projection matrices ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$): **$4 d^2$** parameters.
- Each `SwiGLU` FFN holds three matrices ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ and $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$): **$8 d^2$** parameters.
- Each block therefore holds **$12 d^2$** matrix parameters (plus $2d$ `RMSNorm` gains), and $L$ blocks hold

  $$N \\;=\\; 12 L d^2$$

  non-embedding matrix parameters, while the tied token embedding table adds $V d$ parameters:

<a id="scaling-laws-counting-parameters-1" name="scaling-laws-counting-parameters-1"></a>

```python
gpt = d2l.GPT
```

We verify that the non-embedding parameter count equals $12 L d^2$ (to within the negligible $O(Ld)$ normalization gains and biases) on both our 6-block byte-level `GPT` and 12-block GPT-2 Small:

<a id="scaling-laws-a-parameter-census" name="scaling-laws-a-parameter-census"></a>

```python
def census(model):
    L, d = len(model.blks), model.num_hiddens
    emb = d2l.num_params(model.token_emb) + (
        d2l.num_params(model.pos_emb) if model.pos == 'learned' else 0)
    total = d2l.num_params(model)
    print(f'embedding {emb / 1e6:6.2f}M ({emb / total:5.1%}),  '
          f'blocks {(total - emb) / 1e6:6.2f}M '
          f'= {(total - emb) / (L * d ** 2):.2f} L d^2,  '
          f'total {total / 1e6:.2f}M')

census(gpt(256))
census(gpt(50257, num_hiddens=768, num_heads=12, num_blks=12,
           pos='learned', norm='layer', act='gelu', bias=True))
```

#### Six FLOPs per Parameter and Token ($C \approx 6 N D$) <a id="six-flops-per-parameter-and-token-c-6-n-d" name="six-flops-per-parameter-and-token-c-6-n-d"></a>

Why does one training token consume approximately $6 N$ FLOPs across the $N = 12 L d^2$ linear-projection parameters?

1. **Forward pass ($2 N$ FLOPs/token):** Multiplying a token vector $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ by a weight matrix $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ performs $d_{\textrm{in}} d_{\textrm{out}}$ multiply--adds $= 2 P$ FLOPs (where $P = d_{\textrm{in}} d_{\textrm{out}}$ is the matrix's parameter count). Summing over all $N$ matrix parameters over $D$ tokens gives $2 N D$ forward FLOPs.
2. **Backward pass ($4 N$ FLOPs/token):** Backpropagating through $\mathbf{Y} = \mathbf{X}\mathbf{W}$ requires *two* matrix multiplications of size $P$ per token: $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOPs) and $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOPs), totaling $4 N D$ backward FLOPs.

Adding the forward and backward passes gives the fundamental training compute approximation (Kaplan, 2020):

$$
C \\;\approx\\; 6 N D.
$$

<p align="right">(11.6.1)</p>

<a id="eq_six_nd" name="eq_six_nd"></a>

(Including the $Q K^\top$ and $A V$ attention score dot products over context window length $T$ adds $12 L T d D$ FLOPs, multiplying $6 N D$ by $1 + \frac{T}{6d}$, which is close to $1$ whenever $T \ll 6d$. An implementation that skips the masked half of a causal attention matrix halves the correction.)

#### Checking the Arithmetic Against Hardware Counters <a id="subsec_scaling-laws-checking" name="subsec_scaling-laws-checking"></a>

We can verify [Eq. 11.6.1](#eq_six_nd) directly against exact FLOP counts of the framework on a single training step of `gpt(256, act='gelu')`:

PyTorch's `FlopCounterMode` counts the FLOPs of every operator.

<a id="scaling-laws-checking-the-arithmetic" name="scaling-laws-checking-the-arithmetic"></a>

```python
model = gpt(256, act='gelu')
X = torch.randint(0, 256, (64, 128))
Y = torch.randint(0, 256, (64, 128))
N = sum(p.numel() for p in model.parameters() if p.ndim == 2)
with sdpa_kernel(SDPBackend.MATH):  # Attention as visible matrix products
    with FlopCounterMode(display=False) as fwd:
        loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten())
    with FlopCounterMode(display=False) as bwd:
        loss.backward()
f, b = fwd.get_total_flops(), bwd.get_total_flops()
print(f'forward {f:.3e} FLOPs, {f / (2 * N * X.numel()):.3f} x 2ND')
print(f'step    {f + b:.3e} FLOPs, {(f + b) / (6 * N * X.numel()):.3f} x 6ND')
print(f'backward / forward = {b / f:.2f}')
```

The measured backward pass is about twice the forward pass ($2.0\text{--}2.1\times$), and $6 N D$ (with the tied output head and attention score term $12 L T d D$ accounted for) matches the exact operator count to within a few percent.

### A Miniature Scaling Study on WikiText-103 <a id="a-miniature-scaling-study-on-wikitext-103" name="a-miniature-scaling-study-on-wikitext-103"></a>

#### Five Model Sizes Across Three Data Budgets <a id="subsec_scaling-laws-five-sizes" name="subsec_scaling-laws-five-sizes"></a>

To observe scaling behavior firsthand, we train a grid of **15 models** on WikiText-103: five architectures spanning $N \in [0.3\textrm{M}, 14\textrm{M}]$ non-embedding parameters (`(d, L, H)` from `(96, 3, 4)` up to `(384, 8, 8)`) crossed with three step budgets $s \in \\{500, 1000, 2000\\}$ steps (corresponding to $D \in \\{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\\}$ training bytes):

<a id="scaling-laws-a-corpus-bigger-than-a-novella" name="scaling-laws-a-corpus-bigger-than-a-novella"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

With the corpus loaded, we train all $5 \times 3 = 15$ `(size, budget)` configurations using width-scaled peak learning rates $\eta = 2 \times 10^{-3} \cdot (256 / d)$ and record each model's non-embedding parameter count `Ns` and validation cross-entropy `val`:

<a id="scaling-laws-five-sizes-one-diet-1" name="scaling-laws-five-sizes-one-diet-1"></a>

```python
sizes = ((96, 3, 4), (128, 3, 4), (192, 4, 6), (256, 6, 8), (384, 8, 8))
budgets = (500, 1000, 2000)  # Steps of 64 windows of 128 bytes
Ns, train, val = [], [], {num_steps: [] for num_steps in budgets}
for d, num_blks, num_heads in sizes:
    for num_steps in budgets:
        model = gpt(len(data.vocab), num_hiddens=d, num_heads=num_heads,
                    num_blks=num_blks)
        optimizer = d2l.LMOptimizer(model, lr=2e-3 * 256 / d,
                                    num_steps=num_steps,
                                    warmup=max(100, num_steps // 10))
        losses = d2l.train_steps(model, data, optimizer, num_steps)
        val[num_steps].append(
            math.log(d2l.lm_perplexity(model, data.val_dataloader())))
    # The size of the models just trained, and the training loss of the
    # longest of their runs
    Ns.append(d2l.num_params(model) - d2l.num_params(model.token_emb))
    train.append(sum(losses[-50:]) / 50)
    print(f'd = {d:3d}, {num_blks} blocks, N = {Ns[-1] / 1e6:5.2f}M: '
          'validation ' + ' / '.join(f'{val[s][-1]:.2f}' for s in budgets)
          + f', training {train[-1]:.2f}')
```

#### Loss Against Model Size, Data Budget, and Compute <a id="loss-against-model-size-data-budget-and-compute" name="loss-against-model-size-data-budget-and-compute"></a>

Plotting validation cross-entropy against non-embedding parameters $N$ on a log axis for each token budget $D$, and against total training compute $C = 6 N D$:

<a id="scaling-laws-five-sizes-one-diet-2" name="scaling-laws-five-sizes-one-diet-2"></a>

```python
tokens = {s: s * 64 * 128 for s in budgets}  # Tokens read in s steps
d2l.plot(Ns, [val[s] for s in budgets], 'non-embedding parameters N',
         'validation loss (nats)',
         legend=[f'D = {tokens[s] / 1e6:.1f}M' for s in budgets],
         xscale='log', yscale='log', fmts=('C0o-', 'C1s-', 'C2^-'),
         legend_loc='outside')
```

Re-plotting the same 15 validation losses against total training compute $C = 6 N D$ (and printing three runs of similar compute, $C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ and within $2\times$ of each other) reveals how the compute-optimal model size shifts upward as the FLOP budget grows:

<a id="scaling-laws-equal-compute" name="scaling-laws-equal-compute"></a>

```python
d2l.plot([[6 * N * tokens[s] for s in budgets] for N in Ns],
         [[val[s][i] for s in budgets] for i in range(len(Ns))],
         'training compute C = 6ND (FLOPs)', 'validation loss (nats)',
         legend=[f'N = {N / 1e6:.2f}M' for N in Ns], xscale='log',
         fmts=('C0o-', 'C1s-', 'C2^-', 'C3v-', 'C4D-'), legend_loc='outside')
for i, s in ((2, 2000), (3, 1000), (4, 500)):  # Larger N, fewer tokens
    print(f'N = {Ns[i] / 1e6:5.2f}M, D = {tokens[s] / 1e6:4.1f}M tokens: '
          f'C = {6 * Ns[i] * tokens[s]:.1e} FLOPs, '
          f'validation {val[s][i]:.2f}')
```

Two patterns stand out:

1. At the largest token budget ($2{,}000$ steps, $D = 16.4\textrm{M}$ bytes), validation loss decreases almost linearly with $\log N$ across the small and medium models before bending flat at the largest model ($N = 14.16\textrm{M}$), where $2{,}000$ steps ($D/N \approx 1.2$ bytes per parameter) is still starved of data relative to $14\textrm{M}$ parameters.
2. When all 15 runs are plotted against total training FLOPs $C = 6 N D$, their lower envelope traces the **Pareto-optimal compute frontier**: at low compute, small models win; at higher compute, larger models overtake them once given enough steps.

### Compute-Optimal Allocation (Chinchilla Scaling) <a id="compute-optimal-allocation-chinchilla-scaling" name="compute-optimal-allocation-chinchilla-scaling"></a>

#### The Chinchilla Parametric Law <a id="the-chinchilla-parametric-law" name="the-chinchilla-parametric-law"></a>

Hoffmann (2022) (and the refit of Besiroglu et al. (2024)) model the validation loss surface $\mathcal{L}(N, D)$ as the sum of an irreducible text-entropy floor $L_\infty$ and two power-law penalties in $N$ and $D$:

$$
\mathcal{L}(N, D) \\;=\\; L_\infty \\;+\\; \frac{A}{N^\alpha} \\;+\\; \frac{B}{D^\beta}.
$$

<p align="right">(11.6.2)</p>

<a id="eq_chinchilla_law" name="eq_chinchilla_law"></a>

#### The Compute-Optimal Split ($N^\ast(C)$ and $D^\ast(C)$) <a id="the-compute-optimal-split-n-c-and-d-c" name="the-compute-optimal-split-n-c-and-d-c"></a>

Minimizing [Eq. 11.6.2](#eq_chinchilla_law) with respect to $N$ and $D$ subject to $C = 6 N D$ (substituting $D = C / (6N)$ and setting $\partial \mathcal{L} / \partial N = 0$) yields power-law scaling for both the optimal model size $N^\ast(C)$ and optimal token budget $D^\ast(C)$:

$$
N^\ast(C) \\;=\\; G \left(\frac{C}{6}\right)^a, \qquad D^\ast(C) \\;=\\; G^{-1} \left(\frac{C}{6}\right)^b,
$$

<p align="right">(11.6.3)</p>

<a id="eq_chinchilla_optimum" name="eq_chinchilla_optimum"></a>

where

$$
\begin{aligned}
a &\\;=\\; \frac{\beta}{\alpha + \beta}, \qquad b \\;=\\; \frac{\alpha}{\alpha + \beta}, \\
G &\\;=\\; \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}.
\end{aligned}
$$

<p align="right">(11.6.4)</p>

<a id="eq_chinchilla_allocation" name="eq_chinchilla_allocation"></a>

![Loss contours of the Chinchilla law with the refit constants of Besiroglu et al. (2024), introduced below, over parameters and training tokens. Dashed: budgets of equal compute $C = 6ND$; dots: the compute-optimal model of each budget; orange: the compute-optimal path. Chinchilla's square sits on the optimum of its budget, covering its dot; Llama 3 8B, on a budget close to Chinchilla's, lies far from the path at a tenth of the optimal size.](img/mdl-transformers-chinchilla.svg)

<a id="fig_mdl-transformers-chinchilla" name="fig_mdl-transformers-chinchilla"></a>

Because $\alpha \approx \beta \approx 0.34\text{--}0.37$, the exponents satisfy $a \approx b \approx 0.5$: when training compute $C$ increases by $100\times$, both model size $N^\ast$ and training tokens $D^\ast$ increase by $\sim 10\times$, keeping the compute-optimal ratio $D^\ast / N^\ast \approx 20$ tokens per parameter roughly constant.

This was not the first answer to the question. Two years earlier, Kaplan (2020) had fitted power laws of the same kind and concluded that most of any extra compute should go into the model: $N^\ast \propto C^{0.73}$, which leaves only $D^\ast \propto C^{0.27}$ for data ([Figure: Compute-optimal model size against training compute under the two…](#fig_mdl-transformers-kaplan-chinchilla)). The two studies disagree mainly because of the learning-rate schedule. Kaplan et al. used one schedule for all runs and read the losses of smaller token budgets off intermediate checkpoints, where the learning rate had not yet decayed. This makes training on fewer tokens look worse than it is, so data appears to help less than it does. Their models were also small, at most $1.5\textrm{B}$ parameters. Hoffmann et al. trained models of up to $16\textrm{B}$ parameters and matched the cosine schedule to the length of each run. Our grid above did the same, which is why each of its 15 runs has a cosine horizon of its own (Exercise [Cosine decay horizon vs. fixed step horizon](#ex_scaling-laws-frozen-learning-rate) measures what happens otherwise).

![Compute-optimal model size against training compute under the two published exponents, $0.73$ (Kaplan et al.) and $0.5$ (Hoffmann et al.). Both lines are drawn through the same model at $10^{18}$ FLOPs, and only their slopes come from the papers. A $100\times$ larger budget calls for a $29\times$ larger model under the first exponent and a $10\times$ larger one under the second. The square marks Chinchilla.](img/mdl-transformers-kaplan-chinchilla.svg)

<a id="fig_mdl-transformers-kaplan-chinchilla" name="fig_mdl-transformers-kaplan-chinchilla"></a>

The function `optimum` below evaluates [Eq. 11.6.3](#eq_chinchilla_optimum) at the training budget of Chinchilla, $C = 5.76 \times 10^{23}$ FLOPs, once with the constants published by Hoffmann et al. and once with the refit of Besiroglu et al.:

<a id="scaling-laws-the-optimal-split" name="scaling-laws-the-optimal-split"></a>

```python
fits = {'Hoffmann et al.': (1.69, 406.4, 410.7, 0.34, 0.28),
        'Besiroglu et al.': (1.82, 482.0, 2085.4, 0.348, 0.366)}

def optimum(C, L_inf, A, B, alpha, beta):
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

for name, fit in fits.items():
    N, D = optimum(5.76e23, *fit)
    print(f'{name:17s} N* = {N / 1e9:3.0f}B, D* = {D / 1e12:.2f}T, '
          f'{D / N:3.0f} tokens per parameter')
```

#### Training Past the Chinchilla Optimum for Inference <a id="training-past-the-chinchilla-optimum-for-inference" name="training-past-the-chinchilla-optimum-for-inference"></a>

Why did Llama 3 8B ([Figure: Loss contours of the Chinchilla law with the refit constants of…](#fig_mdl-transformers-chinchilla)) train an 8B-parameter model on $15\textrm{T}$ tokens ($D / N \approx 1{,}875$ tokens per parameter, nearly $100\times$ the Chinchilla ratio) instead of training a Chinchilla-optimal $70\textrm{B}$ model on $1.4\textrm{T}$ tokens at the same pretraining compute $C \approx 7 \times 10^{23}$ FLOPs?

Because Chinchilla minimizes **pretraining FLOPs $6 N D$ alone**, ignoring the $2 N D_{\textrm{inf}}$ inference FLOPs and KV-cache memory spent serving the model after deployment (Sardana et al., 2024). Traveling along a constant-loss contour $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ shows that an 8B model over-trained on $15\textrm{T}$ tokens reaches a loss close to a Chinchilla-allocated $30\textrm{B}\text{--}40\textrm{B}$ model while making every subsequent inference token $4\text{--}5\times$ cheaper to serve:

<a id="scaling-laws-training-past-the-optimum" name="scaling-laws-training-past-the-optimum"></a>

```python
L_inf, A, B, alpha, beta = fits['Besiroglu et al.']
loss = lambda N, D: L_inf + A / N ** alpha + B / D ** beta
reported = {'Chinchilla': (70e9, 1.4e12), 'Llama 3 8B': (8e9, 15e12),
            'Llama 3 405B': (405e9, 15.6e12), 'OLMo 2 7B': (7e9, 4.05e12),
            'Gemma 3 27B': (27e9, 14e12)}
for name, (N, D) in reported.items():
    N_opt, D_opt = optimum(6 * N * D, L_inf, A, B, alpha, beta)
    print(f'{name:12s} {D / N:5.0f} tokens per parameter, '
          f'{N / N_opt:4.2f} x optimal size, '
          f'loss +{loss(N, D) - loss(N_opt, D_opt):.3f}')
```

### Summary <a id="summary-6" name="summary-6"></a>

A dense $L$-layer Transformer of width $d$ with SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) contains **$N \approx 12 L d^2$** non-embedding matrix parameters ($4 L d^2$ in attention and $8 L d^2$ in the FFN) and consumes **$C \approx 6 N D$** training FLOPs over $D$ tokens ($2 N D$ forward and $4 N D$ backward, [Eq. 11.6.1](#eq_six_nd)). Under the **Chinchilla scaling law** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ ([Eq. 11.6.2](#eq_chinchilla_law)), minimizing validation loss at fixed pretraining compute $C = 6 N D$ scales parameters and tokens with exponents $a = \beta/(\alpha+\beta) \approx 0.5$ and $b = \alpha/(\alpha+\beta) \approx 0.5$ ([Eq. 11.6.3](#eq_chinchilla_optimum)--[Eq. 11.6.4](#eq_chinchilla_allocation)), yielding roughly $D^\ast / N^\ast \approx 20$ tokens per parameter. Accounting for **lifetime inference compute** ($2 N D_{\textrm{inf}}$) and serving latency shifts the total-compute optimum along the constant-loss contour toward smaller models $N$ over-trained on hundreds or thousands of tokens per parameter.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Attention-score FLOP correction ($1 + T / (6d)$).** Equation [Eq. 11.6.1](#eq_six_nd) omits the attention score/value products $\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$, and the output head $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Show that in an $L$-block model of width $d$ and window length $T$, the forward attention dot products perform $4 L T^2 d$ FLOPs per window ($4 L T d$ FLOPs per token), and forward + backward attention dot products perform $12 L T d$ FLOPs per token (or $6 L T d$ when causal symmetry is exploited by FlashAttention).
   2. Take the ratio of $6 L T d$ to $6 N = 72 L d^2$ to show that causal attention adds a relative FLOP fraction of $T / (12 d)$ (or $T / (6 d)$ without causal tile skipping). At what context length $T^\ast$ does attention match the linear-projection FLOPs of Llama 3 8B ($d = 4096$)?

2. <a id="ex_scaling-laws-embedding-count" name="ex_scaling-laws-embedding-count"></a>**Total vs. non-embedding parameters in the scaling grid.** Each model in our 5-size WikiText-103 sweep used a byte vocabulary ($V = 256$), where $V d$ is at most about $7\\%$ of $12 L d^2$. Repeat `census` for the same five `(d, L, H)` backbones if they instead used a BPE vocabulary of $V = 128{,}256$ tokens (Llama 3). What fraction of total parameters would the embedding table represent in the smallest (`d=96, L=3`) versus largest (`d=384, L=8`) model, and why do Kaplan (2020) fit power laws against $N_{\textrm{non-emb}} = 12 L d^2$ rather than $N_{\textrm{total}}$?

3. <a id="ex_scaling-laws-frozen-learning-rate" name="ex_scaling-laws-frozen-learning-rate"></a>**Cosine decay horizon vs. fixed step horizon.** In our 15-run scaling study, each budget $s \in \\{500, 1000, 2000\\}$ ran a cosine schedule of its own, which decays the learning rate to zero at step $s$ (matching the schedule to the length of the run was the crucial correction of Hoffmann (2022) to Kaplan (2020)). Re-run the three budgets for the medium model `(192, 4, 6)` using a single fixed cosine horizon `num_steps=2000` inside `LMOptimizer` and merely reading off the validation loss at steps 500, 1000, and 2000. By how much does failing to decay the learning rate at $s = 500$ and $s = 1000$ overestimate the loss of short runs?

4. <a id="ex_scaling-laws-fit-grid" name="ex_scaling-laws-fit-grid"></a>**Fitting the Chinchilla law to our 15-point grid.** Using `scipy.optimize.minimize` (or grid search + nonlinear least squares), fit the parameters $(L_\infty, A, B, \alpha, \beta)$ of [Eq. 11.6.2](#eq_chinchilla_law) to the 15 `(N, D, val_loss)` points measured in our WikiText-103 sweep. What scaling exponents $a = \beta/(\alpha+\beta)$ and $b = \alpha/(\alpha+\beta)$ does the byte-level 15-point grid produce?

5. <a id="ex_scaling-laws-training-for-inference" name="ex_scaling-laws-training-for-inference"></a>**Lifetime compute optimization with inference demand $D_{\textrm{inf}}$.** A model of size $N$ trained on $D$ tokens and deployed to serve $D_{\textrm{inf}}$ inference tokens consumes total lifetime FLOPs $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$.
   1. Using Lagrange multipliers on $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$, show that at the lifetime-compute minimum $(N^\ast, D^\ast)$, the marginal ratio satisfies

      $$\frac{\beta B (D^\ast)^{-\beta}}{\alpha A (N^\ast)^{-\alpha}} \\;=\\; \frac{6 N^\ast D^\ast}{6 N^\ast D^\ast + 2 N^\ast D_{\textrm{inf}}} \\;=\\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^\ast}}.$$

   2. Verify that when $D_{\textrm{inf}} = 0$ this recovers the Chinchilla balance $\alpha A (N^\ast)^{-\alpha} = \beta B (D^\ast)^{-\beta}$, and solve numerically for $(N^\ast, D^\ast)$ at $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ when $D_{\textrm{inf}} \in \\{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\\}$ tokens.

6. **Activation checkpointing and the $8 N D$ rule.** Full block-level activation checkpointing saves only the input $\mathbf{X}^{(\ell-1)}$ to each block during the forward pass ($2 N D$ FLOPs) and recomputes each block's forward pass once during backpropagation before computing the backward matrix products ($4 N D$ FLOPs). Show that activation checkpointing changes the pretraining compute formula from $C \approx 6 N D$ to $C \approx 8 N D$, and find how replacing $6$ with $8$ in [Eq. 11.6.3](#eq_chinchilla_optimum) scales $N^\ast(C)$ and $D^\ast(C)$ at fixed FLOP budget $C$.

[Discussions](https://d2l.discourse.group/t/36780)

## Mixture of Experts (MoE) <a id="sec_moe" name="sec_moe"></a>

In a dense Transformer ([Section 11.6](#sec_scaling-laws)), every token uses every parameter: doubling model capacity $N \approx 12 L d^2$ doubles the training cost ($6 N$ FLOPs/token) and doubles the inference compute ($2 N$ FLOPs/token). Can we grow a model's stored parameter capacity $N_{\textrm{total}}$ without growing the active parameters $N_{\textrm{active}}$ executed per token?

Recall from [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block) that the feed-forward network holds two-thirds of a dense block's parameters ($8 d^2$ out of $12 d^2$) and acts **position-wise** on each token vector $\mathbf{x} \in \mathbb{R}^d$ independently. A **Sparse Mixture-of-Experts (MoE)** layer (Jacobs et al., 1991; Shazeer et al., 2017; Lepikhin et al., 2021; Fedus, 2022) exploits this independence ([Figure: A mixture-of-experts layer with eight experts, two of which are…](#fig_moe-layer)): it replaces a block's single FFN with a bank of $E$ parallel FFN **experts** $\\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\\}$ and uses a lightweight linear **router** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ to dispatch each token $\mathbf{x}$ to only its top-$k$ experts ($1 \le k \ll E$).

<a id="moe-mixture-of-experts" name="moe-mixture-of-experts"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Conditional Computation: Stored vs. Active Parameters <a id="subsec_moe-conditional" name="subsec_moe-conditional"></a>

In an $L$-layer MoE Transformer where each block has attention parameters $P_{\textrm{attn}}$, $E$ routed SwiGLU experts of intermediate width $w$ ($P_{\textrm{exp}} = 3 d w$ parameters per expert), and $E_{\textrm{shared}}$ always-active shared experts (Dai et al., 2024), all $E + E_{\textrm{shared}}$ experts must be stored in memory ($N_{\textrm{total}}$), but each token executes only $k + E_{\textrm{shared}}$ experts ($N_{\textrm{active}}$):

<a id="moe-conditional-computation" name="moe-conditional-computation"></a>

```python
def moe_accounting(name, d, width, num_experts, num_active, num_layers,
                   shared=0, unit=1e9):
    """Expert parameters stored, and expert and router parameters active
    per token, in a stack of SwiGLU expert layers."""
    per_expert = 3 * d * width          # SwiGLU: three d x width matrices
    store = num_layers * (num_experts + shared) * per_expert
    active = num_layers * ((num_active + shared) * per_expert
                           + d * num_experts)      # + the router
    tag = 'B' if unit == 1e9 else 'M'
    print(f'{name:>12}: {store/unit:5.3g}{tag} in experts, '
          f'{active/unit:5.3g}{tag} active per token, '
          f'ratio {store/active:4.1f}x')
    return store, active

moe_accounting('ours', 128, 341, 8, 1, 2, unit=1e6)
moe_accounting('DeepSeek-V3', 7168, 2048, 256, 8, 58, shared=1)
store, active = moe_accounting('Mixtral 8x7B', 4096, 14336, 8, 2, 32)
attn = 32 * (2 * 4096 * 4096 + 2 * 4096 * 1024)  # GQA: 32 Q, 8 KV heads
emb = 2 * 32000 * 4096                           # embedding + output head
print(f'{"":>12}  with attention and embeddings: '
      f'{(store + attn + emb)/1e9:.1f}B stored, '
      f'{(active + attn + emb)/1e9:.1f}B active')
```

Notice how $N_{\textrm{total}}$ and $N_{\textrm{active}}$ govern different system resources:

- **Per-token FLOPs (training and prefill)** scale with **$N_{\textrm{active}}$** ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).
- **VRAM capacity** scales with **$N_{\textrm{total}}$**, because all $E$ experts must reside in device memory.
- **Batched decode bandwidth:** At batch size $B = 1$, a token streams only $k$ experts from HBM ($N_{\textrm{active}}$ weight bytes). Across a batch of $B$ tokens, however, different tokens activate different experts: once $B \gg E / k$, almost all $E$ experts are touched by at least one token in the batch, so each decode step streams nearly **$N_{\textrm{total}}$** weight bytes from HBM while performing $2 B N_{\textrm{active}}$ FLOPs.

### A Mixture-of-Experts Layer <a id="a-mixture-of-experts-layer" name="a-mixture-of-experts-layer"></a>

#### Top-$k$ Routing <a id="top-k-routing" name="top-k-routing"></a>

For each token $\mathbf{x} \in \mathbb{R}^d$, the router computes probabilities $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$, selects the set $T(\mathbf{x}) \subset \\{1, \dots, E\\}$ of $k$ highest-scoring experts, keeps their raw probabilities as weights, $g_e(\mathbf{x}) = p_e(\mathbf{x})$ (renormalizing them over $T(\mathbf{x})$ would leave a top-1 router without a gradient; Exercise [Router gradient under $k = 1$ vs. $k \gt  1$ renormalization](#ex_moe-router-gradient)), and forms the weighted sum:

$$
\textrm{MoE}(\mathbf{x}) \\;=\\; \sum_{e \in T(\mathbf{x})} g_e(\mathbf{x}) \\, \textrm{FFN}_e(\mathbf{x}).
$$

<p align="right">(11.7.1)</p>

<a id="eq_moe-layer" name="eq_moe-layer"></a>

![A mixture-of-experts layer with eight experts, two of which are active per token. The router scores every expert. The two most probable experts run, and their outputs are weighted by their probabilities and added. The other six experts are stored but do no work for this token.](img/mdl-transformers-moe.svg)

<a id="fig_moe-layer" name="fig_moe-layer"></a>

#### Dispatching Tokens to Fixed-Capacity Expert Buffers <a id="dispatching-tokens-to-fixed-capacity-expert-buffers" name="dispatching-tokens-to-fixed-capacity-expert-buffers"></a>

In compiled or distributed training, each expert $e \in \\{1, \dots, E\\}$ pre-allocates a fixed buffer of capacity $S = \lceil \gamma \cdot n k / E \rceil$ slots for a batch of $n$ tokens, where $n k / E$ is the perfectly balanced load per expert and $\gamma \ge 1$ is the **capacity factor** ($\gamma = E$ disables dropping by setting $S = n k$). If more than $S$ token--expert assignments target expert $e$, the excess assignments are **dropped** (contributing zero to [Eq. 11.7.1](#eq_moe-layer), so those tokens pass through the surrounding block's residual skip connection). [Figure: Dispatching six tokens to four experts, top-2 each, with capacity…](#fig_mdl-transformers-moe-capacity) follows six tokens through this dispatch.

![Dispatching six tokens to four experts, top-2 each, with capacity factor $\gamma = 1.25$, so $S = 4$ slots per expert. Assignments queue per expert in token order. The fifth and sixth assignments to expert 1 fall past its $S$ slots and are dropped, so tokens 5 and 6 get only their second expert. A token whose every assignment is dropped keeps only its residual.](img/mdl-transformers-moe-capacity.svg)

<a id="fig_mdl-transformers-moe-capacity" name="fig_mdl-transformers-moe-capacity"></a>

`MoELayer` implements the router, the dispatch into buffers of $S$ slots, and the drop rule:

<a id="moe-a-mixture-of-experts-layer-1" name="moe-a-mixture-of-experts-layer-1"></a>

```python
class MoELayer(nn.Module):
    """Token-choice top-k mixture of SwiGLU d2l.FeedForward experts, each
    with a buffer of S = capacity_factor * n k / E slots for n tokens."""
    def __init__(self, num_hiddens, num_experts, num_active,
                 capacity_factor=1.25):
        super().__init__()
        self.num_experts, self.num_active = num_experts, num_active
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(num_hiddens, num_experts, bias=False)
        self.experts = nn.ModuleList([d2l.FeedForward(num_hiddens)
                                      for _ in range(num_experts)])
        # Added to the probabilities for the selection only; zero until a
        # balancing method moves it
        self.register_buffer('expert_bias', torch.zeros(num_experts))
        # Assignments per expert, dropped or not, and the dropped ones,
        # counted by record() until reset_stats()
        self.register_buffer('load', torch.zeros(num_experts))
        self.register_buffer('dropped', torch.zeros(()))

    def forward(self, X):
        x = X.reshape(-1, X.shape[-1])                 # (n, d): the tokens
        (n, d), E, k = x.shape, self.num_experts, self.num_active
        S = math.ceil(self.capacity_factor * n * k / E)  # slots per expert
        P = F.softmax(self.router(x), -1)              # (n, E)
        idx = (P + self.expert_bias).topk(k).indices   # (n, k)
        e = idx.flatten()                              # expert of each pair
        onehot = F.one_hot(e, E)                       # (n k, E)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # place in its queue
        slot = torch.where(rank < S, e * S + rank, E * S)  # E S: dropped
        buf = x.new_zeros(E * S + 1, d)                # + an overflow row
        buf[slot] = x.repeat_interleave(k, 0)
        Y = self.run_experts(buf[:-1].reshape(E, S, d)).reshape(E * S, d)
        Y = torch.cat([Y, Y.new_zeros(1, d)])[slot]    # dropped: zeros
        weights = P.gather(-1, idx)                    # (n, k): the p_i
        out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
        self.record(onehot.sum(0), (rank >= S).sum(), P)
        return out.reshape(X.shape)

    def run_experts(self, H):
        """Each expert's SwiGLU on its own buffer: (E, S, d) -> (E, S, d)."""
        W = lambda name: torch.stack(  # (E, d_in, d_out): one per expert
            [getattr(e, name).weight for e in self.experts]).mT
        return (F.silu(H @ W('W_g')) * (H @ W('W_1'))) @ W('W_2')

    def record(self, counts, num_dropped, P):
        """Add a batch's assignments per expert and drops to the totals,
        and keep its balancing loss, a measure of imbalance."""
        self.load += counts
        self.dropped += num_dropped
        f = counts / counts.sum()                      # this batch's shares
        self.aux_loss = self.num_experts * (f * P.mean(0)).sum()

    def reset_stats(self):
        self.load.zero_()
        self.dropped.zero_()
```

Two small utilities, `moe_layers(model)` and `active_params(model)`, collect all `MoELayer` submodules in a network and tally how many parameters participate in the forward pass of a single token ($k / E$ of the expert bank plus all shared parameters):

<a id="moe-dispatching-tokens-to-experts-1" name="moe-dispatching-tokens-to-experts-1"></a>

```python
def moe_layers(model):
    """The MoELayer modules of a model."""
    return [m for m in model.modules() if isinstance(m, MoELayer)]

def active_params(model):
    """Parameters used per token: all but the unselected experts."""
    return d2l.num_params(model) - sum(
        d2l.num_params(l.experts) * (l.num_experts - l.num_active)
        // l.num_experts for l in moe_layers(model))
```

Because `d2l.TransformerBlock` ([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)) accepts an `ffn_factory` hook, replacing the dense FFN with an 8-expert Top-2 `MoELayer` requires passing a single lambda:

<a id="moe-a-mixture-of-experts-layer-2" name="moe-a-mixture-of-experts-layer-2"></a>

```python
blk = d2l.TransformerBlock(256, num_heads=8,
                           ffn_factory=lambda: MoELayer(256, 8, 2))
X = torch.randn(4, 100, 256)
d2l.check_shape(blk(X), X.shape)  # The expert layer fits into the block
moe = MoELayer(256, num_experts=8, num_active=2)
print(f'{d2l.num_params(moe)} parameters stored, '
      f'{active_params(moe)} active per token')
```

### Routing Collapse and Load Balancing <a id="routing-collapse-and-load-balancing" name="routing-collapse-and-load-balancing"></a>

#### Uneven Load and Positive Feedback <a id="subsec_moe-init-load" name="subsec_moe-init-load"></a>

Even at initialization, random router weights send more tokens to some experts than others. During training without a load-balancing mechanism, a **positive-feedback loop** amplifies this asymmetry into **routing collapse** (Shazeer et al., 2017): whichever experts receive more tokens at step 1 receive larger gradient updates, reduce the language-modeling loss faster on step 2, get rewarded by $\nabla_{\mathbf{W}_r}\mathcal{L}$ with higher router logits on step 3. Left unchecked, the loop can end with a few experts holding most of the top-$k$ slots while the others receive too few tokens to learn anything.

#### Two Solutions: Auxiliary Balancing Loss vs. Loss-Free Bias Controller <a id="two-solutions-auxiliary-balancing-loss-vs-loss-free-bias-controller" name="two-solutions-auxiliary-balancing-loss-vs-loss-free-bias-controller"></a>

1. **Switch auxiliary load-balancing loss** (Fedus, 2022): Let $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ be the empirical fraction of routed slots dispatched to expert $e$ in a batch of $n$ tokens, and let $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ be the mean router probability assigned to expert $e$. Adding $\alpha \mathcal{L}_{\textrm{aux}}$ to the training loss, where

   $$
   \mathcal{L}_{\textrm{aux}} \\;=\\; E \sum_{e=1}^{E} f_e \\, \bar{p}_e,
   $$

   <p align="right">(11.7.2)</p>

<a id="eq_moe-aux" name="eq_moe-aux"></a>

   penalizes high probability $\bar{p}_e$ on heavily loaded experts (large $f_e$) and achieves its minimum $\mathcal{L}_{\textrm{aux}} = 1$ when $f_e = 1/E$ for all $e$.

2. **Loss-free dynamic router bias control** (Wang et al. (2024), used in DeepSeek-V3 (Liu et al., 2024)): Because $\nabla \mathcal{L}_{\textrm{aux}}$ pushes token representations toward uniform routing even when specialization would lower language-modeling loss, this method balances the load without an auxiliary gradient (DeepSeek-V3 keeps only a very small sequence-wise balance loss next to it). Instead, each expert maintains a non-differentiable selection bias $b_e$ added *only* inside top-$k$ selection ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, leaving the gating weights $g_e(\mathbf{x})$ unbiased), updated after each step by a sign controller with rate $\eta_b$:

   $$
   b_e \\;\leftarrow\\; b_e \\;+\\; \eta_b \\, \textrm{sign}\\!\left(\frac{1}{E} - f_e\right).
   $$

   <p align="right">(11.7.3)</p>

<a id="eq_moe-bias" name="eq_moe-bias"></a>

#### Load-Balancing Methods Compared <a id="subsec_moe-balance-comparison" name="subsec_moe-balance-comparison"></a>

We add `balance(rate)` to `MoELayer` and compare five configurations on a 2-block byte-level `GPT` ($E = 8, k = 1$, each expert a full-width FFN so the 1 active expert equals 1 dense FFN) over 800 steps on WikiText-103: (1) initialization, (2) no balancing, (3) a **frozen router** control (testing whether collapse requires router--expert feedback), (4) Switch auxiliary loss ($\alpha = 0.01$), and (5) loss-free bias control ($\eta_b = 10^{-2}$):

<a id="moe-three-runs-one-budget-1" name="moe-three-runs-one-budget-1"></a>

```python
@d2l.add_to_class(MoELayer)
@torch.no_grad()  # Not a gradient step
def balance(self, rate):
    """The controller: move each bias one step toward the even load, then
    count the next batch's assignments afresh."""
    self.expert_bias += rate * torch.sign(self.load.mean() - self.load)
    self.load.zero_()

def train_moe_lm(model, data, optimizer, num_steps, aux_weight=0.0,
                 bias_rate=0.0):
    """d2l.train_steps with a balancing loss and the bias controller."""
    device = d2l.try_gpu()
    model.to(device)
    layers, losses = moe_layers(model), []
    for l in layers:
        l.reset_stats()
    while len(losses) < num_steps:
        for X, Y in data.train_dataloader():
            ce = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                                 Y.to(device).flatten())
            optimizer.zero_grad()
            (ce + aux_weight * sum(l.aux_loss for l in layers)).backward()
            optimizer.step()
            for l in layers:
                l.balance(bias_rate)
            losses.append(ce.detach())
            if len(losses) == num_steps:
                return torch.stack(losses).tolist()
```

To inspect routing balance on the validation set, `evaluate_moe` records the validation cross-entropy, the sorted per-expert token shares, and the fraction of dropped assignments, while `measure` compares the validation loss at the configured capacity factor against an unclipped buffer ($S = n k$, zero drops):

<a id="moe-three-runs-one-budget-2" name="moe-three-runs-one-budget-2"></a>

```python
def evaluate_moe(model, data):
    """Validation loss; each expert layer's shares of the validation
    tokens, busiest expert first; and the fraction of assignments dropped."""
    layers = moe_layers(model)
    for l in layers:
        l.reset_stats()
    loss = math.log(d2l.lm_perplexity(model, data.val_dataloader()))
    shares = [sorted((l.load / l.load.sum()).tolist(), reverse=True)
              for l in layers]
    dropped = sum(float(l.dropped) for l in layers) / sum(
        float(l.load.sum()) for l in layers)
    return loss, shares, dropped

def measure(model, data):
    """The validation loss, the same with buffers that drop nothing, the
    busiest expert's load in units of the even share, and the fraction
    dropped; and the shares."""
    layers = moe_layers(model)
    val, shares, dropped = evaluate_moe(model, data)
    peak = max(l.num_experts * s[0] for l, s in zip(layers, shares))
    capacity = [l.capacity_factor for l in layers]
    for l in layers:  # S = n k slots: room for every assignment
        l.capacity_factor = l.num_experts
    val_all = evaluate_moe(model, data)[0]
    for l, c in zip(layers, capacity):
        l.capacity_factor = c
    return (val, val_all, peak, dropped), shares
```

Next, we load `WikiText103` and define `small_gpt`, a 2-block byte-level `GPT` of width $d = 128$ that uses a dense FFN when `capacity_factor=None` and an 8-expert Top-1 `MoELayer` otherwise, along with `freeze_router` for our frozen-router control arm:

<a id="moe-balancing-methods-compared-1" name="moe-balancing-methods-compared-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)

def small_gpt(vocab_size, capacity_factor=None):
    """Two blocks of width 128; with a capacity factor, each feed-forward
    network becomes eight experts with one active per token."""
    experts = lambda: MoELayer(128, 8, 1, capacity_factor=capacity_factor)
    model = d2l.GPT(vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                    ffn_factory=None if capacity_factor is None else experts)
    return model.to(d2l.try_gpu())

def freeze_router(model):
    """Keep every router at its initial weights: no gradient, no update."""
    for l in moe_layers(model):
        l.router.weight.requires_grad_(False)
```

The driver `balancing_run` trains a fresh `small_gpt` with capacity factor $\gamma = 1.25$ for `num_steps=800` under a chosen balancing regime and returns the `measure` summary:

<a id="moe-balancing-methods-compared-2" name="moe-balancing-methods-compared-2"></a>

```python
def balancing_run(data, num_steps=800, frozen=False, aux_weight=0.0,
                  bias_rate=0.0):
    """Measure a fresh small MoE GPT after num_steps steps of training with
    one balancing setting."""
    model = small_gpt(len(data.vocab), capacity_factor=1.25)
    if frozen:
        freeze_router(model)
    if num_steps:
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        train_moe_lm(model, data, optimizer, num_steps, aux_weight,
                     bias_rate)
    return measure(model, data)
```

Running two independent seeds of each of the five balancing arms tabulates their validation losses (with and without buffer drops), peak expert load, and drop rates:

<a id="moe-three-runs-one-budget-3" name="moe-three-runs-one-budget-3"></a>

```python
arms = {'initialization': dict(num_steps=0), 'no balancing': {},
        'frozen router': dict(frozen=True),
        'auxiliary loss': dict(aux_weight=0.01),
        'bias controller': dict(bias_rate=0.01)}
print(f'spaces: {(data.val == ord(" ")).mean():.1%} of the validation bytes')
print(f'{"two runs each":>15}  {"loss":^9}  {"no drops":^9}  '
      f'{"busiest":^9}  {"dropped":^7}')
shares = {}  # The first run's shares
for name, kwargs in arms.items():
    (a, shares[name]), (b, _) = [balancing_run(data, **kwargs)
                                 for _ in range(2)]
    print(f'{name:>15}  {a[0]:.2f} {b[0]:.2f}  {a[1]:.2f} {b[1]:.2f}  '
          f'{a[2]:3.1f}x {b[2]:3.1f}x  {a[3]:3.0%} {b[3]:3.0%}')
```

Plotting the ranked expert token shares averaged across both MoE layers against the uniform $1/8 = 12.5\\%$ reference line visualizes how both balancing mechanisms prevent routing collapse:

<a id="moe-three-runs-one-budget-4" name="moe-three-runs-one-budget-4"></a>

```python
ranks = list(range(1, 9))
mean_shares = [[sum(rank) / len(rank) for rank in zip(*s)]
               for s in shares.values()]  # Mean over the layers
d2l.plot(ranks, mean_shares + [[1 / 8] * 8], 'expert, busiest first',
         'share of tokens', legend=list(shares) + ['even share'],
         fmts=('C7x:', 'C0o-', 'C4v:', 'C1s--', 'C2^-.', 'k-'),
         legend_loc='outside')
```

Without balancing (`no balancing`), the 3 busiest experts capture about $70\\%$ of all routed tokens while the idlest receives almost none, and under a capacity factor $\gamma = 1.25$ a quarter to a third of all assignments are dropped. Freezing the router (`frozen router`) ends somewhat less skewed, but the fresh model (`initialization`) is already about as lopsided as the unbalanced one, so at this scale much of the skew comes from the inputs rather than from feedback between expert learning and router updates; two runs per row cannot separate the two (Exercise [Disentangling positive feedback from input distribution skew](#ex_moe-feedback)). Both the Switch auxiliary loss and the loss-free bias controller hold every expert near the ideal $1/E = 12.5\\%$ share (the busiest below twice it, with at most a few percent dropped at $\gamma = 1.25$).

### Mixture-of-Experts Language Models <a id="mixture-of-experts-language-models" name="mixture-of-experts-language-models"></a>

#### MoE GPT vs. Dense GPT at Matched Active Parameters <a id="subsec_moe-gpt" name="subsec_moe-gpt"></a>

Comparing our balanced 8-expert Top-1 MoE GPT ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$) against a dense GPT with the **exact same active parameters and per-token FLOPs** ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$) across 6,000 training steps on WikiText-103 demonstrates the IsoFLOP advantage of sparse conditional capacity:

<a id="moe-a-mixture-of-experts-gpt-1" name="moe-a-mixture-of-experts-gpt-1"></a>

```python
capacity = {'dense': None, 'MoE': 2}  # The dense model has no buffers
models = {name: small_gpt(len(data.vocab), capacity_factor=c)
          for name, c in capacity.items()}
for name, model in models.items():
    print(f'{name:>5}: {d2l.num_params(model) / 1e6:5.2f}M parameters, '
          f'{active_params(model) / 1e6:.2f}M active per token')
```

Training two independent runs of both models for $6{,}000$ steps with the Switch auxiliary loss ($\alpha = 0.01$) and evaluating validation loss every $250$ steps tracks when the sparse model overtakes the dense baseline:

<a id="moe-a-mixture-of-experts-gpt" name="moe-a-mixture-of-experts-gpt"></a>

```python
num_steps, every = 6000, 250
curves = {name: [] for name in capacity}  # Validation loss every 250 steps
for run in range(2):
    for name, c in capacity.items():  # Dense first, then MoE
        model = small_gpt(len(data.vocab), capacity_factor=c)
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        curve = []
        for _ in range(num_steps // every):  # Dense: no aux loss to add
            train_moe_lm(model, data, optimizer, every, aux_weight=0.01)
            curve.append(
                math.log(d2l.lm_perplexity(model, data.val_dataloader())))
        curves[name].append(curve)
    dense, moe = curves['dense'][-1], curves['MoE'][-1]
    ahead = next((every * (i + 1) for i, (m, d) in enumerate(zip(moe, dense))
                  if m < d), None)
    print(f'run {run + 1}: dense {dense[-1]:.3f}, MoE {moe[-1]:.3f}; '
          + (f'MoE ahead from step {ahead}, ' if ahead else 'MoE never ahead, ')
          + f'{evaluate_moe(model, data)[2]:.1%} dropped at the end')
d2l.plot(list(range(every, num_steps + 1, every)),
         [curves['dense'][0], curves['MoE'][0]], 'step',
         'validation loss (nats)', legend=['dense', 'MoE'], fmts=('-', '--'))
```

The MoE model starts behind the dense model, overtakes it within the first 2,000 steps, and ends about 0.05 nats lower in validation cross-entropy at the same per-token FLOP cost.

#### Fine-Grained and Shared Experts in Released Models <a id="subsec_moe-fine-grained" name="subsec_moe-fine-grained"></a>

Recent frontier MoE families ([Table: Routed-expert configurations of released MoE language models](#tab_moe-experts)) refine the coarse 8-expert Top-2 recipe of Mixtral 8x7B in two ways ([Figure: Three ways to spend the same expert parameters](#fig_moe-fine-grained)):

1. **Fine-grained expert segmentation:** Splitting each of $E$ full-width experts into $m$ experts of width $w / m$ and routing each token to $m k$ of the $m E$ leaves both stored and active parameter counts unchanged while expanding the number of distinct active expert combinations, for example from $\binom{16}{2} = 120$ to $\binom{64}{8} \approx 4.4 \times 10^9$ at $m = 4$. Released models go further, with $128$–$256$ experts of which $4$–$8$ are active, which also lowers the active fraction.
2. **Shared experts** (Dai et al., 2024): Dedicating $E_{\textrm{shared}} \ge 1$ narrow experts that execute on *every* token without routing lets shared experts absorb common grammatical and formatting transformations so routed experts can specialize without redundancy.

![Three ways to spend the same expert parameters. Each box is an expert, its width proportional to its size, and the highlighted experts are the ones selected for one token. Top: 16 experts, of which a token uses 2. Middle: the same parameters as 64 experts of a quarter width, of which a token uses 8. Bottom: one of the narrow experts becomes a shared expert that every token uses, and each token selects 7 of the other 63. All three rows store and use the same number of parameters per token.](img/mdl-transformers-moe-fine.svg)

<a id="fig_moe-fine-grained" name="fig_moe-fine-grained"></a>

Routed-expert configurations of released MoE language models.

<a id="tab_moe-experts" name="tab_moe-experts"></a>

| Model | Experts per layer ($E$) | Active $k$ | Expert width / $d$ | Shared expert | Stored / active parameters |
|:--|:--:|--:|--:|:--:|--:|
| Mixtral 8x7B (Jiang et al., 2024) | 8 | 2 | 3.5 | none | 46.7B / 12.9B = 3.6 |
| DeepSeek-V3 (Liu et al., 2024) | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |
| Qwen3-235B (Yang et al., 2025) | 128 | 8 | 0.38 | none | 235B / 22B = 11 |
| gpt-oss-120b (OpenAI, 2025) | 128 | 4 | 1.0 | none | 117B / 5.1B = 23 |

### Summary <a id="summary-7" name="summary-7"></a>

**Mixture-of-Experts (MoE)** layers ([Eq. 11.7.1](#eq_moe-layer)) replace a dense FFN with $E$ routed expert FFNs and activate only the top $k \ll E$ experts per token, decoupling **stored parameters $N_{\textrm{total}}$** (memory capacity) from **active parameters $N_{\textrm{active}}$** (per-token FLOPs). Without load balancing, expert utilization is heavily skewed: much of this skew is already present at initialization, and positive feedback between router and experts can amplify it into **routing collapse**, whereas both the **Switch auxiliary loss** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ ([Eq. 11.7.2](#eq_moe-aux)) and **loss-free dynamic router biases** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ ([Eq. 11.7.3](#eq_moe-bias)) hold expert loads near $1/E$. At matched active parameters and training FLOPs, a balanced MoE language model reaches lower validation cross-entropy than a dense GPT. Recent open-weights MoE architectures ([Table: Routed-expert configurations of released MoE language models](#tab_moe-experts)) further segment experts into **fine-grained** banks ($E \in [128, 256], k \in [4, 8]$) to expand combinatorial specialization, often alongside an always-active **shared expert** ([Figure: Three ways to spend the same expert parameters](#fig_moe-fine-grained)).

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_moe-router-gradient" name="ex_moe-router-gradient"></a>**Router gradient under $k = 1$ vs. $k \gt  1$ renormalization.** Many MoE layers renormalize the selected probabilities by their sum: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Show that if you apply this same renormalization when $k = 1$, then $g_{e^\ast}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ is constant, so $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ and the router never receives a task-loss gradient.
   2. Verify in code that our `MoELayer` avoids this by weighting each selected expert by its raw probability (so $g_{e^\ast}(\mathbf{x}) = p_{e^\ast}(\mathbf{x})$ as in Switch Transformer (Fedus, 2022)).

2. **Minimum and gradient of the Switch auxiliary loss.** Consider $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ ([Eq. 11.7.2](#eq_moe-aux)), where $f_e$ is treated as a stop-gradient constant and $\sum_e \bar{p}_e = 1$.
   1. Compute $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ with respect to token $t$'s router logit $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$, and show that it vanishes if and only if all empirical loads are equal ($f_1 = \dots = f_E = 1/E$).
   2. Prove via Cauchy--Schwarz that when $\bar{p}_e = f_e$, $\mathcal{L}_{\textrm{aux}} \ge 1$ with equality if and only if $f_e = 1/E$, and find its maximum value $E$ under complete single-expert collapse ($f_1 = \bar{p}_1 = 1$).

3. <a id="ex_moe-feedback" name="ex_moe-feedback"></a>**Disentangling positive feedback from input distribution skew.** In `balancing_run`, compare the `frozen router` arm against `no balancing` at steps $100, 200, 400, 800$. Starting from the fresh model's top-expert share (already about a third in our byte-level model), does the trainable router's top-expert share move further from it than the frozen router's, over enough seeds to tell, and what happens if you initialize all expert output projections `W_2` to zero so all experts produce identical outputs on early steps?

4. <a id="ex_moe-bias-controller" name="ex_moe-bias-controller"></a>**Step-size dynamics of the loss-free bias controller.** Run `balancing_run` with `bias_rate` $\eta_b \in \\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\\}$ and plot the top-expert share and validation loss across training steps. Why does an overly large controller step size ($\eta_b = 10^{-1}$) cause expert loads to oscillate from step to step?

5. <a id="ex_moe-data-regime" name="ex_moe-data-regime"></a>**Overfitting of MoE in the tiny-data regime.** Repeat the 6,000-step `dense` vs. `MoE` comparison ([MoE GPT vs. Dense GPT at Matched Active Parameters](#subsec_moe-gpt)), but restrict `data.train` to only its first $65{,}536$ bytes ($64\textrm{ KB}$) so the models pass over the same text hundreds of times. Plot both training loss and validation loss for `dense` and `MoE`: why does the $2.26\textrm{M}$-parameter MoE memorize the small corpus much faster and start overfitting earlier than the $0.43\textrm{M}$-parameter dense model even though both use the exact same FLOPs per token?

6. <a id="ex_moe-granularity" name="ex_moe-granularity"></a>**Shared experts and fine-grained granularity at fixed budget.** Implement a `SharedMoELayer` that runs 1 always-active shared expert of width $w$ plus Top-$k$ of $E$ routed experts of width $w$, and compare three FFN configurations inside `small_gpt` at matched stored and active expert width ($16 \times 170$ stored, $2 \times 170$ active per block): (a) coarse $E = 8, k = 1, w = 340$, (b) medium $E = 16, k = 2, w = 170$, and (c) fine + shared $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Compare their validation losses after 800 steps.

[Discussions](https://d2l.discourse.group/t/36779)

## Further Reading <a id="sec_transformers-further-reading" name="sec_transformers-further-reading"></a>

The architectures built in this chapter share a common design: a pre-norm residual stream ([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)), causal or bidirectional multi-head attention ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt), [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer)), a key--value cache compressed across heads, tokens, or channels ([Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache)), and feed-forward layers scaled either densely ([Section 11.6](#sec_scaling-laws)) or through sparse expert routing ([Section 11.7](#sec_moe)). This section surveys important architectural variations and research directions that build on these foundations.

### Normalization Placement and Residual Stream Variants <a id="normalization-placement-and-residual-stream-variants" name="normalization-placement-and-residual-stream-variants"></a>

Pre-norm (`RMSNorm` before each sublayer) is the default in most modern Transformers because it preserves an unattenuated identity path from the output back to the first layer ([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)). In very deep models or long FP16/BF16 training runs, however, an unnormalized residual stream can accumulate large activation norms across depth, while attention score magnitudes can drift upward until softmax saturates. Two families of refinements address this ([Figure: Four ways to place normalization around a sublayer $f$: post-LN…](#fig_norm-taxonomy)):

![Four ways to place normalization around a sublayer $f$: post-LN normalizes the residual stream itself; pre-LN normalizes only the sublayer input; post-sublayer normalization (OLMo 2) normalizes only the sublayer output before adding back to the stream; Peri-LN (Sandwich-LN, Gemma 3) normalizes both the sublayer input and the sublayer output.](img/mdl-transformers-norm-taxonomy.svg)

<a id="fig_norm-taxonomy" name="fig_norm-taxonomy"></a>

- **Sublayer output normalization (Sandwich-LN / Peri-LN) and post-norm variants.** Normalizing both the input and the output of each sublayer ($x + \mathrm{Norm}(f(\mathrm{Norm}(x)))$) bounds the magnitude of each residual update while keeping the identity skip connection intact, a pattern used in CogView (Ding et al., 2021) and Gemma 2/3 (Gemma & Team, 2024; Gemma & Team, 2025). OLMo 2 (OLMo, 2025) instead moves the RMSNorm to the output of each sublayer ($x + \mathrm{Norm}(f(x))$) and combines it with QK-Norm, bounding residual stream growth without gating the identity path through a post-addition normalization.
- **Query--key normalization (QK-Norm).** Applying RMSNorm to queries and keys per head before computing $QK^\top / \sqrt{d_h}$ ([Query--Key Normalization (QK-Norm)](17_chapter_transformers-01-the-transformer-block.md#subsec_qk-norm)) bounds the pre-softmax logits by Cauchy--Schwarz regardless of residual stream growth (Henry et al., 2020; Dehghani et al., 2023). It is standard in ViT-22B, Gemma 3, Qwen3, and OLMo 2.
- **Depth-scaled post-norm and soft-capped logits.** DeepNorm (Wang et al., 2024) keeps the Post-LN block but up-weights its skip path by an explicit depth-dependent constant, $\mathrm{Norm}(\alpha x + f(x))$ with $\alpha = (2L)^{1/4}$, while down-scaling the initialization of the branch weights by $\beta = (8L)^{-1/4}$. Both make each update small relative to the stream, which stabilizes Post-LN Transformers to 1,000 layers. Alternatively, Gemma 2 bounds attention and final logits via smooth tanh soft-capping ($c \tanh(z / c)$), though QK-Norm largely supersedes attention logit soft-capping in newer models.

### Feed-Forward Networks and Activation Functions <a id="feed-forward-networks-and-activation-functions" name="feed-forward-networks-and-activation-functions"></a>

The original Transformer used a two-matrix ReLU feed-forward network with intermediate width $d_{\textrm{ff}} = 4d$ (Vaswani et al., 2017). GPT-2 and BERT replaced ReLU with GELU (Hendrycks & Gimpel, 2016). Following Shazeer (2020), almost all modern language models use gated linear units (Dauphin et al., 2017), either **SwiGLU** (SiLU gate) or **GeGLU** (GELU gate), with intermediate width $d_{\textrm{ff}} \approx \frac{8}{3}d$ rounded to a hardware-friendly multiple of 128 or 256 so that the three projection matrices ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) match the $8d^2$ parameter and FLOP budget of an un-gated $4d$ FFN ([Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)). At extreme widths, **parallel Transformer blocks** (PaLM (Chowdhery, 2022), ViT-22B (Dehghani et al., 2023)) compute attention and the FFN in parallel from the same normalized input ($x + \mathrm{Attn}(\mathrm{Norm}(x)) + \mathrm{FFN}(\mathrm{Norm}(x))$), allowing the input projections of attention and the FFN to be fused into a single large matrix multiplication.

### Long-Context Inference and Cache Compression <a id="long-context-inference-and-cache-compression" name="long-context-inference-and-cache-compression"></a>

Because decoding is memory-bandwidth bound ([Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode)), reducing key--value cache traffic is central to efficient serving:

- **Grouped-query and multi-head latent attention.** Multi-query attention (MQA) (Shazeer, 2019) and grouped-query attention (GQA) (Ainslie et al., 2023) share key and value heads across groups of query heads ([Shrinking the KV Cache](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache-reduction)). **Multi-head latent attention (MLA)**, introduced in DeepSeek-V2 (DeepSeek-AI, 2024) and kept in DeepSeek-V3 (Liu et al., 2024), generalizes low-rank KV compression ([Axis 2: Low-Rank Key--Value Projections](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-low-rank)) by projecting keys and values jointly into a single low-dimensional latent vector $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) cached in memory, while pairing it with a decoupled low-dimensional RoPE key vector so rotary position encodings remain compatible with weight absorption during decoding.
- **Sliding windows, attention sinks, and hybrid stacks.** Retaining the initial prompt tokens alongside a rolling window of recent tokens (**StreamingLLM** (Xiao et al., 2024), [Axis 3: Sliding Windows and Attention Sinks](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-sinks)) preserves generation quality during streaming inference because the softmax denominator absorbs excess probability mass on the initial "sink" tokens. Several recent architectures interleave local sliding-window attention layers with full global causal attention layers (five local layers per global one in Gemma 3, alternating layers in gpt-oss), or interleave attention layers with linear-time state space / recurrent layers ([Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)).
- **Speculative decoding.** Because verifying $m$ candidate tokens in parallel has nearly the same memory-bandwidth cost as decoding a single token ([Prefill vs. Decode on the Roofline](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-prefill-decode)), **speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) uses a fast draft model (or extra multi-token prediction heads attached to the target model) to propose $m$ tokens and verifies them in a single target-model forward pass via a rejection-sampling rule that preserves the exact target distribution.

### Encoders, Cross-Attention, and Vision Backbones <a id="encoders-cross-attention-and-vision-backbones" name="encoders-cross-attention-and-vision-backbones"></a>

- **Bidirectional encoders and retrieval.** While causal decoders dominate open-ended generation, bidirectional encoders ([Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer)) remain the workhorse for dense text embeddings, reranking, and token-level classification. RoBERTa (Liu et al., 2019) and DeBERTa (He et al., 2021) refine BERT's masked language modeling pretraining recipe, while ModernBERT (Warner et al., 2024) brings the modern pre-norm, RoPE, SwiGLU, and unpadded FlashAttention stack to bidirectional encoders.
- **Vision Transformers and hierarchical hybrids.** Training ViTs effectively at moderate data scales relies on strong data augmentation and regularization (DeiT (Touvron, 2021)), self-supervised masked patch prediction (MAE (He, 2022)) or self-distillation (DINOv2 (Oquab et al., 2024)), and 2D rotary position embeddings. For dense prediction tasks (detection, segmentation) requiring multi-scale feature maps, Swin Transformers (Liu, 2021) restrict self-attention to shifted local 2D windows across a hierarchical pyramid, while ConvNeXt (Liu, 2022) transfers Transformer block design choices back into pure depthwise-separable convolutional networks.

### Scaling Laws and Mixture-of-Experts Design <a id="scaling-laws-and-mixture-of-experts-design" name="scaling-laws-and-mixture-of-experts-design"></a>

- **Compute-optimal vs. inference-aware scaling.** Kaplan (2020) first established power-law scaling of language model cross-entropy loss with model size $N$, dataset size $D$, and compute $C$. Hoffmann (2022) (Chinchilla) showed via IsoFLOP curves that training loss is minimized at fixed pretraining compute when $N$ and $D$ scale in equal proportion ($D \approx 20 N$). Modern open-weights models (such as Llama 3 8B trained on 15T tokens, or Qwen3) deliberately over-train smaller models far beyond the Chinchilla ratio ([Section 11.6](#sec_scaling-laws)) to amortize training compute against total lifetime inference cost (Sardana et al., 2024).
- **Sparse Mixture of Experts.** Building on Top-$K$ noisy gating (Shazeer et al., 2017), GShard (Lepikhin et al., 2021), and Switch Transformer (Fedus, 2022), modern MoE models differ mainly in granularity ([Section 11.7](#sec_moe)): Mixtral 8x7B (Jiang et al., 2024) routes each token to 2 of 8 full-width experts, whereas Qwen3 (Yang et al., 2025) and DeepSeek-V3 (Liu et al., 2024) select 8 of more than a hundred narrow ones. DeepSeek-V3 also adds an always-active shared expert (Dai et al., 2024) and balances its load mainly through dynamic per-expert router biases (Wang et al., 2024), with only a very small auxiliary penalty left. Dense checkpoints can also be converted into MoE models via **sparse upcycling** (Komatsuzaki et al., 2023), initializing each expert from the trained dense FFN before continuing pretraining.

[Discussions](https://d2l.discourse.group/t/36853)
