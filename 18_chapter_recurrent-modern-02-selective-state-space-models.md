# State Space Models — Part 2 of 3

Part 2 of 3 of [State Space Models](18_chapter_recurrent-modern.md).

## Selective State Space Models <a id="sec_mamba" name="sec_mamba"></a>

The S4D layer of [Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm) treats every token at lag $k$ identically: an input from $k$ steps ago contributes to the present output with the fixed convolution weight $K\_k$, whether that input was the key noun of a paragraph or a comma. Natural language requires *content-based selection*: most tokens can be discarded quickly, while a few critical tokens must be written strongly and held across hundreds of steps at positions that vary from sentence to sentence. Can a state space model decide, token by token, what to keep and for how long?

Two models from earlier sections each hold half of the answer:

- `MinGRU` ([Section 12.3](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_linear-recurrence)) computes its decay gate from the current input token, so it can keep one token and overwrite the next, but its gates start with a one-step half-life and each channel holds only a single scalar state.
- `S4D` ([Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm)) starts with half-lives spanning $1$ to $\sim 700$ steps across $N$ states per channel, but its dynamics are time-invariant.

*Selective* state space models, introduced with the Mamba architecture by Gu & Dao (2023), unify the two: the step size $\Delta\_t$ of the discretized SSM, along with the write vector $\mathbf{B}\_t$ and read vector $\mathbf{C}\_t$, becomes a function of the current input $\mathbf{x}\_t$. Setting $\Delta\_t \to 0$ freezes the state and ignores an uninformative filler token; setting $\Delta\_t$ large writes a salient token and decays what the state held before. Because the dynamics now vary by step, the FFT convolution no longer applies, but the parallel associative scan of [Section 12.3](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_linear-recurrence) still trains the layer in $O(\log\_2 T)$ rounds. Below we benchmark `S4D` and `MinGRU` on selective copying, show that a 1-state selective SSM is mathematically equivalent to a `MinGRU` gate, build `SelectiveSSM` and `Mamba` with a memory-efficient custom backward scan (`adjoint_scan`), inspect how a trained Mamba layer populates its state, and evaluate it on byte-level WikiText-103.

<a id="mamba-selective-state-space-models" name="mamba-selective-state-space-models"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Selective Copying <a id="selective-copying" name="selective-copying"></a>

The synthetic *selective copying* benchmark of Gu & Dao (2023) isolates content-dependent retention (Figure: The selective copying task). In our setup, a sequence consists of $1{,}024$ filler tokens (`0`), into which $4$ marked symbols (drawn uniformly from tokens `2..9`) are inserted at *random* positions, followed by $4$ query tokens (`1`) at the end. At the $j$-th query token, the model must output the $j$-th marked symbol in order (chance accuracy $1/8 = 0.125$). Because the symbol positions vary randomly from sequence to sequence, any time-invariant filter that weights inputs solely by lag $T - s$ must fail.

![The selective copying task. A few marked symbols (color) are scattered among filler tokens (grey) at positions that change from sequence to sequence; at the query tokens, the model must output the symbols in order.](img/mdl-modernrnn-selective-copy.svg)

<a id="fig_selective_copy" name="fig_selective_copy"></a>

<a id="mamba-selective-copying-1" name="mamba-selective-copying-1"></a>

```python
def copy_batch(batch_size, num_fillers=1024, num_marked=4, num_symbols=8,
               device=None):
    """Symbols at random positions among fillers, then query tokens."""
    X = torch.zeros(batch_size, num_fillers + num_marked, dtype=torch.long,
                    device=device)
    X[:, num_fillers:] = 1  # Query tokens
    Y = torch.randint(2, 2 + num_symbols, (batch_size, num_marked),
                      device=device)
    positions = torch.rand(batch_size, num_fillers, device=device).argsort(1)
    X.scatter_(1, positions[:, :num_marked].sort(1).values, Y)
    return X, Y

X, Y = copy_batch(2, num_fillers=12)
print(X, Y, sep='\n')
```

To evaluate models on selective copying, `train_copy` trains a network for 1,500 steps of Adam (`lr=3e-3`, batch size 64) using `d2l.train_queries` and evaluates query accuracy across 1,024 fresh test sequences:

<a id="mamba-selective-copying-2" name="mamba-selective-copying-2"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def train_copy(model):
    """Train for 1,500 steps on fresh batches of selective copying; return
    the test accuracy."""
    num_steps = 1500
    device = d2l.try_gpu()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    d2l.train_queries(model, lambda step: copy_batch(64, device=device),
                      num_steps, optimizer)
    X, Y = copy_batch(1024, device=device)
    return float(torch.stack([d2l.query_accuracy(model, X_i, Y_i)  # In parts
                              for X_i, Y_i in zip(X.split(128), Y.split(128))
                              ]).mean())
```

The wrapper `copy_runs` trains `num_runs=2` independent seeds of an architecture, prints its parameter count and test accuracies, and returns the trained models:

<a id="mamba-selective-copying-4" name="mamba-selective-copying-4"></a>

```python
def copy_runs(name, make_model, num_runs=2):
    """Train num_runs fresh models; print their accuracies; return them."""
    models = [make_model() for _ in range(num_runs)]
    accuracies = [train_copy(model) for model in models]
    print(f'{name:20s} {d2l.num_params(models[0]):6,} parameters, accuracy '
          + ', '.join(f'{acc:.2f}' for acc in accuracies))
    return models
```

We first benchmark two-block `d2l.SeqLM` models at width $d = 48$ using time-invariant `d2l.S4D` versus input-selective `d2l.MinGRU` as the sequence mixer:

<a id="mamba-selective-copying-3" name="mamba-selective-copying-3"></a>

```python
models = {}
for name, mixer in (('S4D', lambda: d2l.S4D(48)),
                    ('minGRU', lambda: d2l.MinGRU(48, 48))):
    models[name] = copy_runs(name, lambda: d2l.SeqLM(
        10, 48, [mixer() for _ in range(2)]))
```

As predicted, time-invariant `S4D` stays near chance ($\le 0.20$), whereas input-selective `minGRU` reaches between about $0.75$ and $0.95$, depending on the run. Notice why `minGRU` succeeds here despite starting with one-step gate half-lives (which failed on 1,000-step fixed-delay recall in [Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm)): in selective copying, marked symbols occasionally land close to the queries, providing short-horizon gradients that progressively teach the gates to hold symbols across longer filler spans (Exercise [Short initial memories](#ex_mamba-short-memories)).

### Selective Dynamics <a id="selective-dynamics" name="selective-dynamics"></a>

#### Input-Dependent Step Sizes <a id="subsec_selective-dynamics" name="subsec_selective-dynamics"></a>

We build the selective SSM in two steps. First, consider a single channel with a single state ($N = 1$) at rate $\lambda = -1$ under zero-order hold ([Discretization](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_zoh)): $h\_t = e^{-\Delta} h\_{t-1} + (1 - e^{-\Delta}) x\_t$. Instead of treating $\Delta$ as a fixed parameter, compute $\Delta\_t = \textrm{softplus}(s\_t) = \log(1 + e^{s\_t}) \gt  0$ from a linear projection $s\_t = \mathbf{w}^\top \mathbf{x}\_t + b$ of the current token. Exponentiating $-\Delta\_t$ yields an exact algebraic identity:

$$
e^{-\Delta\_t} = e^{-\log(1 + e^{s\_t})} = \frac{1}{1 + e^{s\_t}} = \sigma(-s\_t).
$$

<p align="right">(12.5.1)</p>

<a id="eq_step-gate" name="eq_step-gate"></a>

Setting $z\_t = \sigma(-s\_t)$ turns the ZOH update into $h\_t = z\_t h\_{t-1} + (1 - z\_t) x\_t$, the exact convex blend of `MinGRU` ([The Minimal GRU](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_mingru), Theorem 1 of Gu & Dao (2023)). When a filler token produces $s\_t = -4.6$, $\Delta\_t \approx 0.01$ and $z\_t = 0.99$ (retaining $99\\%$ of the state, half-life 69 steps); when a marked symbol produces $s\_t = 2$, $\Delta\_t \approx 2.1$ and $z\_t \approx 0.12$ (overwriting the state with the new symbol). Parameterizing the gate through $\Delta\_t = \textrm{softplus}(s\_t)$ also makes S4D's multi-timescale initialization immediate: choosing the bias $b$ so $\textrm{softplus}(b) \in [0.001, 0.1]$ starts the gate at half-lives of $7$ to $693$ steps, and, crucially, a single channel step size $\Delta\_{t,c}$ can drive $N$ states with distinct rates $\lambda\_1, \ldots, \lambda\_N$ simultaneously.

#### Write and Read Vectors <a id="write-and-read-vectors" name="write-and-read-vectors"></a>

Now give each of the layer's $H$ channels ($H = 2d$ in Mamba) an $N$-dimensional state vector $\mathbf{h}\_t^{(c)} \in \mathbb{R}^N$ with rates $\boldsymbol{\lambda} = (\lambda\_1, \ldots, \lambda\_N)^\top$ initialized to $(-1, \ldots, -N)^\top$. From the current $H$-dimensional input $\mathbf{x}\_t$, the layer computes per-channel step sizes $\boldsymbol{\Delta}\_t \in \mathbb{R}\_+^H$ together with a shared write direction $\mathbf{B}\_t \in \mathbb{R}^N$ and read direction $\mathbf{C}\_t \in \mathbb{R}^N$:

$$
\begin{aligned}
\boldsymbol{\Delta}\_t &= \textrm{softplus}(\mathbf{W}\_\Delta \mathbf{x}\_t + \mathbf{b}\_\Delta), \\
\mathbf{B}\_t &= \mathbf{W}\_B \mathbf{x}\_t, \qquad
\mathbf{C}\_t = \mathbf{W}\_C \mathbf{x}\_t.
\end{aligned}
$$

Each channel $c \in \\{1, \ldots, H\\}$ then updates its $N$ states and reads out its output via:

$$
\begin{aligned}
\mathbf{h}\_t^{(c)} &= e^{\Delta\_{t,c} \boldsymbol{\lambda}} \odot
\mathbf{h}\_{t-1}^{(c)} + \Delta\_{t,c}\\, x\_{t,c}\\, \mathbf{B}\_t, \\
y\_{t,c} &= \mathbf{C}\_t^\top \mathbf{h}\_t^{(c)} + D\_c\\, x\_{t,c}.
\end{aligned}
$$

<p align="right">(12.5.2)</p>

<a id="eq_selective_ssm" name="eq_selective_ssm"></a>

![One step of the selective SSM. From the input $\mathbf{x}\_t$ of $H$ channels, three projections compute the step sizes $\boldsymbol{\Delta}\_t$ (one per channel), the write vector $\mathbf{B}\_t$, and the read vector $\mathbf{C}\_t$ (each of length $N$). Row $c$ of the $H \times N$ state decays by $e^{\Delta\_{t,c}\boldsymbol{\lambda}}$ and receives $\Delta\_{t,c}\\, x\_{t,c}\\, \mathbf{B}\_t$; the output $y\_{t,c}$ reads that row with $\mathbf{C}\_t$ and adds the skip term $D\_c\\, x\_{t,c}$.](img/mdl-modernrnn-selective-ssm.svg)

<a id="fig_selective_ssm" name="fig_selective_ssm"></a>

Figure: One step of the selective SSM shows where the three projections act: $\boldsymbol{\Delta}\_t$ scales the rows of the state, one channel each, while $\mathbf{B}\_t$ and $\mathbf{C}\_t$ act along its columns and are shared by all channels. Following Gu & Dao (2023), [Eq. 12.5.2](#eq_selective_ssm) retains the exact ZOH decay $e^{\Delta\_{t,c}\boldsymbol{\lambda}}$ while approximating the ZOH input weight $(e^{\Delta\lambda} - 1)/\lambda$ by the first-order Euler weight $\Delta\_{t,c}$ (which agrees when $\Delta|\lambda| \ll 1$ and allows large steps $\Delta\_{t,c}$ to write with weight exceeding $1/|\lambda|$; see Exercise [The approximate write](#ex_mamba-approximate-write)). The shapes of all quantities in [Eq. 12.5.2](#eq_selective_ssm) are summarized below:

| Quantity | Shape | Computed from |
|---|---|---|
| input $\mathbf{x}\_t$ | $H$ | the layer's input at step $t$ |
| step sizes $\boldsymbol{\Delta}\_t$ | $H$, one per channel | $\mathbf{x}\_t$, through rank-$R$ factored $\mathbf{W}\_\Delta \in \mathbb{R}^{H \times H}$ |
| write and read vectors $\mathbf{B}\_t$, $\mathbf{C}\_t$ | $N$ each, shared by all channels | $\mathbf{x}\_t$, through $\mathbf{W}\_B, \mathbf{W}\_C \in \mathbb{R}^{N \times H}$ |
| rates $\boldsymbol{\lambda}$ | $N$ per channel | learned parameters initialized to $-1, \ldots, -N$ |
| state $\mathbf{h}\_t^{(1)}, \ldots, \mathbf{h}\_t^{(H)}$ | $H \times N$ | the recurrence [Eq. 12.5.2](#eq_selective_ssm) |
| output $\mathbf{y}\_t$ | $H$ | readout with $\mathbf{C}\_t$ plus skip $D\_c x\_{t,c}$ |

### The Mamba Layer <a id="the-mamba-layer" name="the-mamba-layer"></a>

#### Projections, Convolution, and Gate <a id="projections-convolution-and-gate" name="projections-convolution-and-gate"></a>

The `Mamba` block (Gu & Dao, 2023) wraps the selective SSM inside channel-mixing projections, a width-4 depthwise causal convolution, and a SwiGLU-style multiplicative output gate (Figure: The Mamba layer):

1. An input projection $\mathbf{W}\_\textrm{in}$ expands the $d$-dimensional input into two branches of width $H = 2d$.
2. The first branch passes through a width-4 depthwise causal convolution and SiLU activation before entering the selective SSM—allowing $\boldsymbol{\Delta}\_t, \mathbf{B}\_t, \mathbf{C}\_t$ to condition on a 4-token local window rather than a single isolated token.
3. The SSM output is multiplied elementwise by the SiLU of the second branch and projected back to width $d$ via $\mathbf{W}\_\textrm{out}$.
4. To save parameters, $\mathbf{W}\_\Delta \in \mathbb{R}^{H \times H}$ is factored through bottleneck rank $R = \lceil d / 16 \rceil$.

![The Mamba layer. The input is projected to two branches of width $H = 2d$; one passes through a short causal convolution, a SiLU, and the selective SSM, whose step sizes and write and read vectors are computed from its input; the other, through a SiLU, gates the result. A final projection returns to width $d$.](img/mdl-modernrnn-mamba-block.svg)

<a id="fig_mamba_block" name="fig_mamba_block"></a>

#### Training with a Scan <a id="training-with-a-scan" name="training-with-a-scan"></a>

Because [Eq. 12.5.2](#eq_selective_ssm) is still an affine recurrence $\mathbf{h}\_t = \mathbf{a}\_t \odot \mathbf{h}\_{t-1} + \mathbf{b}\_t$ over the $H \times N$ state at each step, `d2l.linear_scan` evaluates all $T$ states in parallel. However, expanding the state to $H \times N$ numbers per token multiplies activation memory by $2N$: differentiating naively through $\lceil \log\_2 T \rceil$ rounds of a doubling scan retains $\sim 2\lceil \log\_2 T \rceil$ tensors of shape $(B, T, H, N)$ (already $\sim 2\textrm{ GB}$ per layer in our small copying model, and hundreds of gigabytes at LLM scale).

We can avoid storing the intermediate scan rounds by noting that the backpropagated state gradient $\mathbf{g}\_t = \partial \ell / \partial \mathbf{h}\_t$ satisfies the reverse-time affine recurrence:

$$\mathbf{g}\_t = \frac{\partial \ell}{\partial \mathbf{h}\_t}\Big|\_\textrm{direct}
+ \mathbf{a}\_{t+1} \odot \mathbf{g}\_{t+1},$$

with parameter gradients $\partial \ell / \partial \mathbf{b}\_t = \mathbf{g}\_t$ and $\partial \ell / \partial \mathbf{a}\_t = \mathbf{g}\_t \odot \mathbf{h}\_{t-1}$. Thus the backward pass is simply a second call to `linear_scan` run in reverse time, requiring only the forward decays $\mathbf{a}$ and states $\mathbf{h}$ (two tensors instead of $\sim 20$; Mamba's fused CUDA kernel goes one step further by keeping $\mathbf{h}$ in on-chip SRAM and recomputing it during the backward pass, as discussed in [Section 13.4](19_chapter_computational-performance.md#sec_memory_precision)). Let us implement `adjoint_scan` with a custom backward pass and verify it against standard autograd.

<a id="mamba-training-with-a-scan-1" name="mamba-training-with-a-scan-1"></a>

```python
class AdjointScan(torch.autograd.Function):  #@save
    """linear_scan whose backward pass is a second scan, run backward."""
    @staticmethod
    def forward(ctx, a, b):
        h = d2l.linear_scan(a, b)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h = ctx.saved_tensors
        # g_t = grad_h_t + a_{t+1} g_{t+1}: a linear recurrence from the end
        a_next = torch.cat([a[:, 1:], torch.ones_like(a[:, :1])], 1)
        g = d2l.linear_scan(a_next.flip(1), grad_h.flip(1)).flip(1)
        h_prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        return g * h_prev, g

def adjoint_scan(a, b):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t, differentiated by a scan."""
    return AdjointScan.apply(a.expand_as(b), b)
```

We verify on random sequences of length $T = 100$ that differentiating `adjoint_scan` matches standard autograd through `d2l.linear_scan` to float32 precision:

<a id="mamba-training-with-a-scan-2" name="mamba-training-with-a-scan-2"></a>

```python
a = torch.rand(2, 100, 8, requires_grad=True)
b = torch.randn(2, 100, 8, requires_grad=True)
w = torch.randn(2, 100, 8)  # A loss that weights every state
grads_scan = torch.autograd.grad((d2l.linear_scan(a, b) * w).sum(), (a, b))
grads_adjoint = torch.autograd.grad((adjoint_scan(a, b) * w).sum(), (a, b))
deviation = max(float((g1 - g2).abs().max())
                for g1, g2 in zip(grads_scan, grads_adjoint))
print(f'max deviation: {deviation:.1e}')
```

The custom reverse-time scan gradient matches autograd to $\sim 10^{-6}$.

#### Implementation <a id="implementation-3" name="implementation-3"></a>

`SelectiveSSM` implements [Eq. 12.5.2](#eq_selective_ssm), initializing `dt_bias` so $\textrm{softplus}(\textrm{dt\\_bias})$ is distributed log-uniformly on $[\textrm{dt\\_min}, \textrm{dt\\_max}] = [0.001, 0.1]$. Passing `selective=False` replaces $\boldsymbol{\Delta}\_t, \mathbf{B}\_t, \mathbf{C}\_t$ with learned per-channel constants (an LTI control inside the exact same Mamba block).

<a id="mamba-the-layer-1" name="mamba-the-layer-1"></a>

```python
class SelectiveSSM(nn.Module):  #@save
    """A diagonal SSM with N states for each of num_channels channels. Its
    step sizes and write and read vectors depend on the input, or, with
    selective=False, are learned constants of each channel."""
    def __init__(self, num_channels, dt_rank, num_states=16, dt_min=1e-3,
                 dt_max=1e-1, selective=True):
        super().__init__()
        H, N, R = num_channels, num_states, dt_rank
        self.selective = selective
        self.log_neg_rate = nn.Parameter(  # Rates -1, ..., -N in every channel
            torch.log(torch.arange(1., N + 1)).repeat(H, 1))
        dt = dt_min * (dt_max / dt_min) ** torch.rand(H)
        dt_bias = dt + torch.log(-torch.expm1(-dt))  # softplus(dt_bias) = dt
        if selective:
            self.W_dt = nn.Sequential(  # Step size per channel, rank R
                nn.Linear(H, R, bias=False), nn.Linear(R, H))
            self.W_B = nn.Linear(H, N, bias=False)  # Write vector
            self.W_C = nn.Linear(H, N, bias=False)  # Read vector
            d2l.init_lecun(self)
            with torch.no_grad():  # Small up-projection, step sizes dt
                nn.init.uniform_(self.W_dt[1].weight, -R ** -0.5, R ** -0.5)
                self.W_dt[1].bias.copy_(dt_bias)
        else:  # Fixed dynamics: S4D with a learned write vector
            self.dt_bias = nn.Parameter(dt_bias)
            self.B = nn.Parameter(torch.ones(H, N))
            self.C = nn.Parameter(torch.randn(H, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(H))
```

We next add `log_coefficients` to compute the per-step log-decays $\Delta\_{t,c}\boldsymbol{\lambda}$ and writes $\Delta\_{t,c} u\_{t,c}\mathbf{B}\_t$ of shape `(batch_size, T, H, N)`, and the layer's forward pass to run `adjoint_scan` and contract the states with $\mathbf{C}\_t$:

<a id="mamba-the-layer-2" name="mamba-the-layer-2"></a>

```python
@d2l.add_to_class(SelectiveSSM)  #@save
def log_coefficients(self, U):
    """Log-decays and writes, each of shape (batch_size, T, H, N)."""
    if self.selective:  # Step sizes (batch_size, T, H), write vectors
        dt, B = F.softplus(self.W_dt(U)), self.W_B(U).unsqueeze(-2)
    else:  # One step size and one write vector per channel
        dt, B = F.softplus(self.dt_bias), self.B
    b = (dt * U).unsqueeze(-1) * B
    log_a = dt.unsqueeze(-1) * -torch.exp(self.log_neg_rate)
    return log_a.expand_as(b), b

@d2l.add_to_class(SelectiveSSM)  #@save
def forward(self, U):  # U: (batch_size, num_steps, num_channels)
    log_a, b = self.log_coefficients(U)
    H = adjoint_scan(torch.exp(log_a), b)  # States, (batch_size, T, H, N)
    C = self.W_C(U).unsqueeze(-2) if self.selective else self.C  # Read
    return torch.einsum('...n,...n->...', H, C) + self.D * U  # Sum over n
```

The `Mamba` module wraps `SelectiveSSM` in the two-branch architecture of Figure: The Mamba layer, expanding width $d$ to $2H = 4d$ via `W_in`, applying the causal depthwise `conv` and SiLU on the SSM branch, gating with `silu(Z)`, and projecting back via `W_out`:

<a id="mamba-the-layer-3" name="mamba-the-layer-3"></a>

```python
class Mamba(nn.Module):  #@save
    """The Mamba layer: a gated selective SSM between two projections."""
    def __init__(self, num_hiddens, num_states=16, expand=2, conv_width=4,
                 **ssm_args):
        super().__init__()
        H = expand * num_hiddens
        self.W_in = nn.Linear(num_hiddens, 2 * H, bias=False)
        self.conv = nn.Conv1d(H, H, conv_width, groups=H,  # One per channel
                              padding=conv_width - 1)
        self.W_out = nn.Linear(H, num_hiddens, bias=False)
        d2l.init_lecun(self)  # The SSM, built next, has its own init
        self.ssm = SelectiveSSM(H, math.ceil(num_hiddens / 16), num_states,
                                **ssm_args)

    def ssm_input(self, X):
        """The input of the SSM and the gate branch."""
        U, Z = self.W_in(X).chunk(2, -1)
        U = self.conv(U.transpose(1, 2))[..., :X.shape[1]]  # Keep it causal
        return F.silu(U.transpose(1, 2)), Z

    def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
        U, Z = self.ssm_input(X)
        return self.W_out(self.ssm(U) * F.silu(Z))
```

### Trained Mamba Models <a id="trained-mamba-models" name="trained-mamba-models"></a>

#### Selective Copying with Mamba <a id="selective-copying-with-mamba" name="selective-copying-with-mamba"></a>

We now train `Mamba` ($N = 4$ states per channel) alongside its non-selective ablation `Mamba, not selective` (`selective=False`, keeping the exact same projections, width-4 convolution, and SiLU gate) on selective copying:

<a id="mamba-selective-copying-with-mamba" name="mamba-selective-copying-with-mamba"></a>

```python
for name, selective in (('Mamba', True), ('Mamba, not selective', False)):
    # Compiled, since eagerly each round of the scan would be its own kernel
    models[name] = copy_runs(name, lambda: d2l.SeqLM(10, 48, [
        torch.compile(Mamba(48, num_states=4, selective=selective))
        for _ in range(2)]))
```

`Mamba` copies nearly every symbol: its accuracy is $95\\%$ or more and usually close to $100\\%$, ahead of `minGRU`. The non-selective control loses more than $30$ percentage points and scatters widely from run to run, which matches the ablation reported in Gu & Dao (2023). The projections, the convolution, and the gate are the same in both models, so the difference is due to selection alone. Exercise [Longer sequences](#ex_mamba-longer-sequences) tests zero-shot length extrapolation to $4{,}096$ fillers.

#### Contributions to the State <a id="contributions-to-the-state" name="contributions-to-the-state"></a>

To see *how* `Mamba` retains the four marked symbols while ignoring fillers, we decompose the final state at the first query token into the contribution of each earlier position $s \le T$. In the unrolled recurrence $\mathbf{h}\_T = \sum\_{s=1}^T (\prod\_{r=s+1}^T \mathbf{a}\_r) \odot \mathbf{b}\_s$, the Euclidean norm of position $s$'s decayed term $\\|\exp(\sum\_{r=s+1}^T \log \mathbf{a}\_r) \odot \mathbf{b}\_s\\|\_2$ measures how much of position $s$'s write survives in the state at step $T$.

<a id="mamba-where-the-state-comes-from-1" name="mamba-where-the-state-comes-from-1"></a>

```python
def state_contributions(log_a, b):
    """Size of each position's term in the final state of h = a h + b."""
    cum = log_a.cumsum(1)
    terms = torch.exp(cum[:, -1:] - cum) * b  # Decayed to the last step
    return torch.linalg.vector_norm(terms.flatten(2), dim=-1)  # (batch, T)
```

Adding `log_coefficients` to `d2l.S4D` exposes its per-step log-decays and writes in the same `(batch_size, T, d, N)` format as `SelectiveSSM`:

<a id="mamba-contributions-to-the-state-1" name="mamba-contributions-to-the-state-1"></a>

```python
@d2l.add_to_class(d2l.S4D)
def log_coefficients(self, X):
    """Log-decays and writes of the recurrence, each (batch_size, T, d, N)."""
    rate = -torch.exp(self.log_neg_rate)
    log_a = torch.exp(self.log_dt) * rate  # log a_bar = dt * lambda
    b_bar = torch.expm1(log_a) / rate
    return log_a.expand(*X.shape, -1), b_bar * X.unsqueeze(-1)
```

Which of the two layers should we look at? Nothing in the training tells a model where to do its selecting, so we probe both. `layer_contributions` runs the blocks below a given layer, extracts that layer's log-decays and writes on a test sequence `X` truncated at the first query token (`X[:, :-3]`), and evaluates `state_contributions`. We apply it to both layers of `S4D` and of both trained `Mamba` runs:

<a id="mamba-contributions-to-the-state-2" name="mamba-contributions-to-the-state-2"></a>

```python
def layer_contributions(model, X, layer):
    """Contributions to the state of a layer at the last step of X."""
    H = model.embedding(X)
    for i in range(layer):  # The blocks below it, as in the forward pass
        H = H + model.mixers[i](model.norms[i](H))
        H = H + model.mlps[i](H)
    mixer, X = model.mixers[layer], model.norms[layer](H)
    if isinstance(mixer, d2l.S4D):
        return state_contributions(*mixer.log_coefficients(X))
    U, _ = mixer.ssm_input(X)  # Mamba: what its selective SSM reads
    return state_contributions(*mixer.ssm.log_coefficients(U))

X, _ = copy_batch(1, device=d2l.try_gpu())
X = X[:, :-3]  # Up to the first query token
probed = {'S4D': models['S4D'][0], 'Mamba, run 1': models['Mamba'][0],
          'Mamba, run 2': models['Mamba'][1]}  # Both trained Mamba runs
with torch.inference_mode():  # Both layers of each model
    contributions = {(name, layer): layer_contributions(model, X, layer)[0]
                     for name, model in probed.items() for layer in (0, 1)}
```

Because the width-4 causal convolution spreads each marked symbol across up to 4 consecutive positions, `symbol_windows` collects the 4-position window starting at each symbol ($\le 1.6\\%$ of the sequence). For each layer we print the share of the final state that originates in those windows. For each model we then plot the contribution of all $1{,}025$ positions in the layer with the larger share:

<a id="mamba-where-the-state-comes-from-2" name="mamba-where-the-state-comes-from-2"></a>

```python
def symbol_windows(X, width=4):
    """Positions of each symbol and the width - 1 after it, without repeats."""
    starts = (X[0] > 1).nonzero().flatten()  # The four symbols
    offsets = torch.arange(width, device=X.device)
    windows = (starts[:, None] + offsets).flatten()
    windows = windows.unique()  # Windows of nearby symbols may overlap
    return windows[windows < X.shape[1]]  # A window may reach past the end

windows = symbol_windows(X)
print(f'symbol windows: {len(windows) / X.shape[1]:.1%} of the positions')
share = {key: float(c[windows].sum() / c.sum())
         for key, c in contributions.items()}
print('share of the state from them  layer 1  layer 2')
for name in probed:
    print(f'{name:28s}  {share[name, 0]:7.2f}  {share[name, 1]:7.2f}')
best = {name: max((0, 1), key=lambda layer: share[name, layer])
        for name in probed}  # The layer that selects more
curves = {f'{name}, layer {layer + 1}': contributions[name, layer]
          for name, layer in best.items()}
d2l.plot(torch.arange(X.shape[1]), [(c / c.max()).cpu() for c in
                                    curves.values()],
         'position', 'contribution to the state',
         legend=list(curves), yscale='log', figsize=(6, 3),
         legend_loc='outside')  # The curves fill the axes
```

The share depends on where the symbols happen to fall in one sequence. A local measure is the *spike ratio*: the maximum contribution inside a symbol's 4-step window, divided by the contribution of the filler token immediately preceding it. We compute its median over the symbols of 64 fresh test sequences, again in both layers:

<a id="mamba-contributions-to-the-state-3" name="mamba-contributions-to-the-state-3"></a>

```python
X_test = copy_batch(64, device=X.device)[0][:, :-3]  # 64 new sequences
rows, starts = (X_test[:, 1:] > 1).nonzero(as_tuple=True)  # The symbols,
starts = starts + 1                                       # not at position 0
window = (starts[:, None] + torch.arange(4, device=X.device)).clamp(
    max=X_test.shape[1] - 1)  # A window may reach past the end
def spike_ratio(c):  # Median over the symbols
    return float((c[rows[:, None], window].amax(1) / c[rows, starts - 1])
                 .median())

print(f'spike ratio, median over {len(rows)} symbols   layer 1   layer 2')
with torch.inference_mode():
    for name, model in probed.items():
        spikes = [spike_ratio(layer_contributions(model, X_test, layer))
                  for layer in (0, 1)]
        print(f'{name:36s} {spikes[0]:9,.1f} {spikes[1]:9,.1f}')
```

The profile of `S4D` follows recency: it rises smoothly toward the end of the sequence, and the symbol windows supply only a few percent of the state, not much more than their share of the positions. A symbol does stand out from the filler before it, by a factor of a few tens at most, because a fixed filter can respond more strongly to one token than to another. It cannot hold that token for longer. In `Mamba`, a layer that selects lifts the symbols above the neighboring fillers by a factor of several hundred to tens of thousands, and the four windows supply a large part of its state, often most of it. Training does not decide in advance which layer this is. In some runs both layers select; in others only one does, it may be either, and the spike ratio of the other layer is then no larger than that of `S4D`. This is why the tables list both layers and the plot shows the more selective one.

How does a layer produce such a spike? The natural guess is that it takes a large step on every symbol, which writes the symbol and flushes the fillers before it. The step sizes of the trained models say otherwise. Averaged over the $H = 96$ channels, the step on a symbol is usually no larger than the step on a filler. Selection is the work of very few channels: each symbol is carried by two or three of them. On fillers these channels take steps $\Delta\_{t,c}$ of about $10^{-5}$, so that they neither decay nor write, and their state is frozen. On the symbol the same channels take steps between about $0.1$ and $1.5$, and since the write $\Delta\_{t,c}\\, x\_{t,c}\\, \mathbf{B}\_t$ is proportional to the step, the symbol enters the state at full strength. Such a step also decays what the channel held before, but only by a small factor, and erasing the preceding fillers adds little to the spike. Selection here is a strong write into a few frozen channels, not a flush of the state.

#### Language Modeling <a id="subsec_mamba-lm" name="subsec_mamba-lm"></a>

Finally, we compare `Mamba`, `minGRU`, and `attention` on our byte-level WikiText-103 benchmark (`d2l.SeqLM`, 4 blocks at width $d = 256$, 128-byte windows, 1,000 steps). We first load the 128-byte `WikiText103` stream:

<a id="mamba-language-modeling-4" name="mamba-language-modeling-4"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

Next we define `text_model(mixer, d)` and configure the four experimental `arms`, including a parameter-matched `minGRU, d=309` ($3.99\textrm{M}$ parameters) that matches `Mamba`'s expanded-channel parameter count:

<a id="mamba-language-modeling-3" name="mamba-language-modeling-3"></a>

```python
def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

mamba = lambda d: torch.compile(Mamba(d))  # Compiled, as in the copying
min_gru = lambda d: d2l.MinGRU(d, d)
attention = lambda d: d2l.AttentionMixer(d, num_heads=8)
arms = {'Mamba': (mamba, 256), 'minGRU': (min_gru, 256),
        'attention': (attention, 256),
        'minGRU, d=309': (min_gru, 309)}  # As many parameters as Mamba
```

Calling `d2l.text_table` trains two seeds of each architecture for $1{,}000$ steps and tabulates validation loss across window position bands alongside step latency:

<a id="mamba-language-modeling-2" name="mamba-language-modeling-2"></a>

```python
trained = d2l.text_table(text_model, arms, data)
```

`Mamba` reaches $1.30$ nats/byte—matching the full `LSTM` and `GRU` of [Gated Networks on Text](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_deep-rnn) while training via a parallel scan, and outperforming equal-width `minGRU` by $0.05$ nats/byte and parameter-matched `minGRU, d=309` by $0.03$ nats/byte. Because `Mamba` scans an $H \times N = 512 \times 16 = 8{,}192$-number state per token ($32\times$ larger than `minGRU`'s 256-number state), its un-fused training step takes $2\times$–$4\times$ longer than `minGRU`, though at inference time that $32d$-number state (plus $6d$ numbers for the width-4 convolution buffer) equals the KV cache of just 19 tokens of multi-head attention. Moreover, viewing Mamba's $H \times N$ state as an outer-product matrix memory $\mathbf{S}\_t$ updated by $(\boldsymbol{\Delta}\_t \odot \mathbf{x}\_t)\mathbf{B}\_t^\top$ and queried by $\mathbf{C}\_t$ leads directly to the matrix-state recurrences and chunked matrix-multiply training of [Section 12.6](#sec_matrix-state).

### Summary <a id="summary-5" name="summary-5"></a>

Time-invariant state space models weight past inputs purely by lag and fail on content-selective tasks such as selective copying. Selective state space models compute per-channel step sizes $\boldsymbol{\Delta}\_t = \textrm{softplus}(\mathbf{W}\_\Delta \mathbf{x}\_t + \mathbf{b}\_\Delta)$ and shared write and read vectors $\mathbf{B}\_t, \mathbf{C}\_t$ from each input token. For a single state ($N = 1$), $e^{-\textrm{softplus}(s\_t)} = \sigma(-s\_t)$ recovers the `MinGRU` update gate; with $N$ states initialized at rates $-1, \ldots, -N$ and log-uniform $\Delta$ biases, `Mamba` combines content selection with multi-timescale memory. Differentiating the parallel scan via a reverse-time scan (`adjoint_scan`) avoids storing the $O(\log\_2 T)$ intermediate doubling rounds. On selective copying, `Mamba` reaches $95\\%$ accuracy or more (dropping by $\gt 30$ points when selectivity is disabled), which it owes to a few channels that stay frozen on fillers and write each symbol with a large step, and on byte-level WikiText-103 it matches the full LSTM and GRU while outperforming a parameter-matched `MinGRU` by $0.03$ nats/byte.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mamba-approximate-write" name="ex_mamba-approximate-write"></a>**The approximate write.** Mamba keeps the decay $e^{\Delta\lambda}$ of
   the zero-order hold but writes with weight $\Delta$ instead of
   $(e^{\Delta\lambda} - 1)/\lambda$.
    1. For $\lambda = -1$, find the largest $\Delta$ for which the two
       weights differ by less than 10%.
    1. For one state with $\lambda = -1$, write vector 1, and the exact weight,
       show that a state that starts at zero stays within the interval spanned
       by zero and the inputs it has seen. Find a sequence of inputs in $[-1,
       1]$ for which the state with weight $\Delta$ leaves that interval. What
       keeps the values of a trained Mamba model in range?

1. **Memory of the scan.** For a Mamba layer with $H$ channels and $N$
   states, a minibatch of $B$ sequences of length $T$, and 32-bit numbers,
   count the bytes that backpropagation stores for the scan, (a) through the
   rounds of the doubling scan, (b) with the adjoint scan, and (c) with a
   kernel that stores only the inputs of the layer and recomputes the
   states. Evaluate the three for $H = 4096$, $N = 16$, $B = 8$, and $T =
   8192$, and compare with the memory of a GPU.

1. <a id="ex_mamba-longer-sequences" name="ex_mamba-longer-sequences"></a>[code] **Longer sequences.** Evaluate the Mamba model trained with
   1,024 positions before the queries on sequences with 2,048 and 4,096
   (`num_fillers`), without retraining.
    1. Does it still copy the symbols? Compare with the minGRU.
    1. For each channel of the more selective layer, compute the decay of
       its slowest state over 1,000 filler tokens. How many channels can
       carry a symbol across 4,096 fillers?

1. [code] **Which part must be selective?** ●
    1. Between the two Mamba models of this section lie two more:
       input-dependent step sizes with fixed write and read vectors
       $\mathbf{B}$ and $\mathbf{C}$, and fixed step sizes with
       input-dependent $\mathbf{B}\_t$ and $\mathbf{C}\_t$. Train both,
       twice each. Which of them solve the task? Relate the result to the
       spike ratios measured above.
    1. In the trained Mamba model, replace the step sizes of both layers
       at the four positions starting at each symbol (the windows measured
       above) by their median over the filler positions, so that no layer
       can write the symbols with a large step. How much does the accuracy
       drop? Repeat with the step sizes at all other positions replaced by
       their median over the windows, so that no layer can skip the
       fillers. Then intervene on one layer at a time. Does the result
       agree with the shares measured above?

1. [code] **Generation.** Add a method `step` to `SelectiveSSM` and to
   `Mamba` that processes one token, given the state of the SSM and the
   last three inputs of the convolution, and returns the output and the
   new state. Check that stepping through a sequence reproduces the
   outputs of the forward pass. How many numbers does the layer carry from
   token to token?

1. <a id="ex_mamba-short-memories" name="ex_mamba-short-memories"></a>[code] **Short initial memories.** The minGRU learned to copy although
   its gates start with a memory of about one step. Test the explanation
   that the symbols closest to the queries teach the gates.
    1. Record the minGRU's gates on filler tokens before and after
       training, and, for the trained model, its accuracy on each query
       separately, sorted by the distance between the symbol and its
       query. Which symbols does it copy best?
    1. Train the Mamba model with step sizes initialized between 0.5 and 1
       (`dt_min=0.5, dt_max=1.0`), so that every state starts with a memory
       of at most two steps. Does it learn to copy the symbols within the
       training budget? If so, plot the step sizes of the first layer on
       filler tokens before and after training.
    1. Repeat both with 4,096 positions before the queries, where a symbol
       near a query is rarer, and with the minGRU initialized as in the
       long-range recall experiment of [Section 12.4](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_ssm).

[Discussions](https://d2l.discourse.group/t/36782)

## Matrix-State Recurrences <a id="sec_matrix-state" name="sec_matrix-state"></a>

The selective state space models of [Section 12.5](#sec_mamba) decide, token by token, what to keep and for how long, yet we have not asked how many distinct associations a fixed-size state can store and retrieve. Much of language modeling requires *associative recall*—binding a key to a value (`rate = 0.05`, or *"Mira is the ship's engineer"*) and retrieving the value hundreds of tokens later when the key reappears. Transformers solve associative recall by keeping every past key and value in a growing KV cache and comparing the query against all of them. Can a recurrent state of fixed size store and retrieve key–value pairs too, and how does its capacity scale with state size?

Yes—when the state is a *matrix* $\mathbf{S}\_t \in \mathbb{R}^{d\_v \times d\_k}$ updated by adding outer products $\mathbf{v}\_t \mathbf{k}\_t^\top$ and queried by matrix-vector multiplication $\mathbf{S}\_t \mathbf{q}\_t$. We have already met two instances of this structure: unnormalized linear attention ([Section 10.6](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention)) and the $H \times N$ channel-by-state matrix of Mamba ([Section 12.5](#sec_mamba)). Below we derive the exact retrieval-error and capacity scaling law of outer-product matrix memories, add an input-dependent scalar decay to forget stale pairs, establish *state space duality* between decayed matrix recurrences and causally masked linear attention, implement the hardware-efficient chunked training algorithm (`chunked_linear_attention`), and test whether trained `GatedLinearAttention` layers obey the theoretical capacity law on multi-query associative recall.

<a id="matrix-state-matrix-state-recurrences" name="matrix-state-matrix-state-recurrences"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### An Associative Memory <a id="an-associative-memory" name="an-associative-memory"></a>

#### Writing and Reading Pairs <a id="writing-and-reading-pairs" name="writing-and-reading-pairs"></a>

The simplest associative memory stores pairs by summing outer products. For a toy illustration in $\mathbb{R}^2$, bind orthogonal unit keys $\mathbf{k}\_1 = (1, 0)^\top$ and $\mathbf{k}\_2 = (0, 1)^\top$ to scalar values $v\_1 = 3$ and $v\_2 = 5$ in the row vector $\mathbf{S} = v\_1 \mathbf{k}\_1^\top + v\_2 \mathbf{k}\_2^\top = (3, 5)$. Multiplying by either key retrieves its value without error: $\mathbf{S}\mathbf{k}\_1 = 3$ and $\mathbf{S}\mathbf{k}\_2 = 5$. Once we add a third pair $\mathbf{k}\_3 = (1, 1)^\top / \sqrt{2}$ with $v\_3 = 7$, however, $\mathbf{k}\_3$ overlaps $\mathbf{k}\_1$ and $\mathbf{k}\_2$: $\mathbf{S}$ becomes $(3 + 7/\sqrt{2}, 5 + 7/\sqrt{2}) \approx (7.95, 9.95)$, and querying $\mathbf{k}\_1$ returns $7.95$ instead of $3$. Two key dimensions hold at most two orthogonal keys without cross-talk.

In general, with key vectors $\mathbf{k}\_t \in \mathbb{R}^{d\_k}$, value vectors $\mathbf{v}\_t \in \mathbb{R}^{d\_v}$, and query vectors $\mathbf{q}\_t \in \mathbb{R}^{d\_k}$, the state is a matrix $\mathbf{S}\_t \in \mathbb{R}^{d\_v \times d\_k}$ updated and read at each step via:

$$
\mathbf{S}\_t = \mathbf{S}\_{t-1} + \mathbf{v}\_t \mathbf{k}\_t^\top, \qquad
\mathbf{y}\_t = \mathbf{S}\_t \mathbf{q}\_t.
$$

<p align="right">(12.6.1)</p>

<a id="eq_ms-recurrence" name="eq_ms-recurrence"></a>

Each write adds a rank-one matrix $\mathbf{v}\_t \mathbf{k}\_t^\top$ mapping the direction $\mathbf{k}\_t$ to $\mathbf{v}\_t$, where $(\mathbf{q}\_t, \mathbf{k}\_t, \mathbf{v}\_t)$ are learned linear projections of the token representation.

#### Linear Attention <a id="linear-attention" name="linear-attention"></a>

Unrolling [Eq. 12.6.1](#eq_ms-recurrence) from $\mathbf{S}\_0 = \mathbf{0}$ reveals that an additive matrix recurrence computes unnormalized causal linear attention ([Section 10.6](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention), Katharopoulos et al. (2020)):

$$\mathbf{y}\_t = \Big(\sum\_{s \le t} \mathbf{v}\_s \mathbf{k}\_s^\top\Big)
\mathbf{q}\_t = \sum\_{s \le t} (\mathbf{k}\_s^\top \mathbf{q}\_t)\\,
\mathbf{v}\_s.$$

Evaluated from the right, each output $\mathbf{y}\_t$ weights every past value $\mathbf{v}\_s$ by the dot-product similarity $\mathbf{k}\_s^\top \mathbf{q}\_t$; evaluated from the left, the sum of outer products is carried forward in the fixed-size recurrent state $\mathbf{S}\_t \in \mathbb{R}^{d\_v \times d\_k}$.

#### Interference <a id="interference" name="interference"></a>

How many pairs can $\mathbf{S} = \sum\_{i=1}^n \mathbf{v}\_i \mathbf{k}\_i^\top$ store before cross-talk overwhelms the signal? Querying with a stored unit key $\mathbf{k}\_j$ ($\\|\mathbf{k}\_j\\| = 1$) separates the target value from the interference of the other $n - 1$ pairs:

$$
\mathbf{S}\mathbf{k}\_j = \mathbf{v}\_j + \sum\_{i \neq j}
(\mathbf{k}\_i^\top \mathbf{k}\_j)\\, \mathbf{v}\_i.
$$

<p align="right">(12.6.2)</p>

<a id="eq_ms-retrieval-error" name="eq_ms-retrieval-error"></a>

Exact zero-error readout requires mutually orthogonal keys, of which $\mathbb{R}^{d\_k}$ admits at most $d\_k$. For random unit keys, we can compute the expected interference exactly.

**Proposition.** Let $\mathbf{k}\_1, \ldots, \mathbf{k}\_n$ be independent and uniformly distributed on the unit sphere of $\mathbb{R}^{d\_k}$, and let $\mathbf{v}\_1, \ldots, \mathbf{v}\_n \in \mathbb{R}^{d\_v}$ be unit vectors chosen independently of the keys. Then the expected squared retrieval error at every stored key is:

$$
\mathbb{E}\\,\big\\|\mathbf{S}\mathbf{k}\_j - \mathbf{v}\_j\big\\|^2 =
\frac{n - 1}{d\_k}.
$$

<p align="right">(12.6.3)</p>

<a id="eq_ms-capacity-law" name="eq_ms-capacity-law"></a>

**Proof.** Expanding the squared norm of $\sum\_{i \neq j} (\mathbf{k}\_i^\top \mathbf{k}\_j)\mathbf{v}\_i$, cross terms with $i \neq l$ vanish in expectation because, conditioned on $\mathbf{k}\_j$, $\mathbf{k}\_i^\top \mathbf{k}\_j$ and $\mathbf{k}\_l^\top \mathbf{k}\_j$ are independent with mean zero. Since $\\|\mathbf{v}\_i\\|^2 = 1$, there remain $n - 1$ diagonal terms $\mathbb{E}[(\mathbf{k}\_i^\top \mathbf{k}\_j)^2]$. By rotational symmetry of the unit sphere in $\mathbb{R}^{d\_k}$, each coordinate of $\mathbf{k}\_i$ has expected square $1/d\_k$, so $\mathbb{E}[(\mathbf{k}\_i^\top \mathbf{k}\_j)^2] = 1/d\_k$. Summing over the $n - 1$ interfering pairs gives $(n - 1)/d\_k$. $\blacksquare$

Notice that retrieval error depends on the load ratio $(n - 1)/d\_k$ and not on *when* a pair was written: an additive memory loses pairs through crowding, not aging.

To test [Eq. 12.6.3](#eq_ms-capacity-law) empirically in NumPy, `matrix_memory` writes $n$ pairs of unit keys and codebook values into $\mathbf{S} = \sum\_{i=1}^n \mathbf{v}\_i \mathbf{k}\_i^\top$ (with optional shared-direction correlation $\rho$) and returns both the mean squared retrieval error and nearest-neighbor recall over a 256-vector unit codebook:

<a id="matrix-state-interference-1" name="matrix-state-interference-1"></a>

```python
def matrix_memory(d_k, nums, rho=0, num_values=256, trials=20, seed=0):
    """Read error and recall of S = sum_i v_i k_i^T over random unit keys."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d_k)))
    errors, recalls = [], []
    for n in nums:
        error = recall = 0
        for _ in range(trials):
            K = unit(rng.standard_normal((n, d_k)))  # Keys as rows
            shared = unit(rng.standard_normal(d_k))  # A common direction
            K = unit(np.sqrt(1 - rho**2) * K + rho * shared)
            ids = rng.integers(0, num_values, n)
            S = codebook[ids].T @ K  # Sum of v_i k_i^T
            reads = K @ S.T  # Row j is S k_j
            error += ((reads - codebook[ids]) ** 2).sum(1).mean() / trials
            recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
        errors.append(error)
        recalls.append(recall)
    return errors, recalls
```

We evaluate `matrix_memory` across pair loads $n \in \\{8, 16, \ldots, 512\\}$ for independent random keys ($d\_k \in \\{32, 64, 128\\}, \rho = 0$) and correlated keys ($d\_k = 64, \rho = 0.5$), plotting the squared read errors against the theoretical line $(n - 1)/d\_k$:

<a id="matrix-state-interference-2" name="matrix-state-interference-2"></a>

```python
nums = [8, 16, 32, 64, 128, 256, 512]
results = {f'dₖ = {d_k}': matrix_memory(d_k, nums) for d_k in (32, 64, 128)}
results['dₖ = 64, ρ = 0.5'] = matrix_memory(64, nums, rho=0.5)
predictions = [[(n - 1) / d_k for n in nums] for d_k in (32, 64, 128)]
d2l.plot(nums, [err for err, _ in results.values()] + predictions,
         'stored pairs n', 'squared read error',
         legend=list(results) + ['$(n-1)/d_k$'], xscale='log', yscale='log',
         fmts=('-o', '-o', '-o', '-s', 'k:', 'k:', 'k:'), figsize=(5, 3.5))
print('recall at n =    ', ' '.join(f'{n:4d}' for n in nums))
for name, (_, recalls) in results.items():
    print(f'{name:17s}', ' '.join(f'{r:4.2f}' for r in recalls))
```

Two properties jump out from the plot and table:

1. **Recall scales with the total state entries $d\_k d\_v$:** The squared error curves lie directly on $(n - 1)/d\_k$. Yet at $n = d\_k = d\_v = 64$, where the total squared error is $\approx 1$ (as large as the unit signal $\\|\mathbf{v}\_j\\|^2 = 1$), nearest-neighbor recall is still $1.00$ ($96\\%$ at $n = 128$). Why? Because the interference vector is spread isotropically across all $d\_v$ value dimensions, so its projection onto any single candidate codebook vector has variance $\approx n / (d\_k d\_v)$. With $d\_v = d\_k$, doubling $d\_k$ quadruples the state entries $d\_k d\_v$ and quadruples the number of pairs recalled at a fixed accuracy ($96\\%$ at $n = 32$ for $d\_k = 32$ and at $n = 128$ for $d\_k = 64$; $94\\%$ at $n = 512$ for $d\_k = 128$; Exercise [Keys and values of different widths](#ex_ms-value-width) varies $d\_k$ and $d\_v$ independently).
2. **Key correlation creates an irreducible error floor:** When keys share a direction with weight $\rho$, pairwise key overlap averages $\approx \rho^2$, yielding expected squared error:

   $$
   \mathbb{E}\\,\big\\|\mathbf{S}\mathbf{k}\_j - \mathbf{v}\_j\big\\|^2 \approx
   (n - 1)\Big(\rho^4 + \frac{(1 - \rho^2)^2}{d\_k}\Big)
   $$

   for zero-mean values (plus a quadratic term in $n$ from the finite-codebook sample mean; see Exercise [Correlated keys](#ex_ms-correlated-keys)). Because $\rho^4$ does not shrink with $d\_k$, correlated keys ($\rho = 0.5$) cut recall at $n = d\_k = 64$ from $1.00$ to $0.49$.

### Decay <a id="decay" name="decay"></a>

#### Forgetting Old Pairs <a id="forgetting-old-pairs" name="forgetting-old-pairs"></a>

Without decay, every pair ever written remains in $\mathbf{S}\_t$ with full weight, so interference grows unboundedly with sequence length. Multiplying the state by a scalar decay $a\_t \in (0, 1)$ before each write fades older pairs:

$$
\mathbf{S}\_t = a\_t\\, \mathbf{S}\_{t-1} + \mathbf{v}\_t \mathbf{k}\_t^\top,
\qquad a\_t \in (0, 1).
$$

<p align="right">(12.6.4)</p>

<a id="eq_ms-decay" name="eq_ms-decay"></a>

At a constant decay $a$, a pair written $\ell$ steps ago carries weight $a^\ell$. The weights sum to $1/(1 - a)$ (an effective window of $1/(1 - a)$ pairs), while the squared weights entering the interference variance sum to $1/(1 - a^2)$, bounding steady-state expected interference by $1 / ((1 - a^2) d\_k)$ regardless of total sequence length (Exercise [Decay as a sliding window](#ex_ms-sliding-window)). Computing $a\_t$ from the input token lets each head hold its state across a span and flush it at topic or clause boundaries. (Related variants use fixed per-head decays in RetNet (Sun et al., 2023), input-dependent scalar decays per head in Mamba-2 (Dao & Gu, 2024), or per-key-coordinate vector decays $\mathbf{S}\_{t-1}\textrm{diag}(\boldsymbol{\alpha}\_t)$ in Gated Linear Attention (Yang et al., 2024); we use one input-dependent scalar decay per head.)

#### Selective State Space Models as Matrix Memories <a id="selective-state-space-models-as-matrix-memories" name="selective-state-space-models-as-matrix-memories"></a>

Stacking the $H$ channel states $\mathbf{h}\_t^{(c)} \in \mathbb{R}^N$ of Mamba's selective SSM ([Section 12.5](#sec_mamba), omitting the skip connection $D\_c x\_{t,c}$) as rows of a matrix $\mathbf{S}\_t \in \mathbb{R}^{H \times N}$ reveals that Mamba is already a decayed matrix-state recurrence:

$$
\begin{aligned}
\mathbf{S}\_t &= \mathbf{E}\_t \odot \mathbf{S}\_{t-1} + (\boldsymbol{\Delta}\_t
\odot \mathbf{x}\_t)\\, \mathbf{B}\_t^\top, \\
\mathbf{y}\_t &= \mathbf{S}\_t \mathbf{C}\_t, \qquad
\mathbf{E}\_t = \exp(\textrm{diag}(\boldsymbol{\Delta}\_t)\\,
\boldsymbol{\Lambda}).
\end{aligned}
$$

Matching terms against [Eq. 12.6.4](#eq_ms-decay), the value vector is $\mathbf{v}\_t = \boldsymbol{\Delta}\_t \odot \mathbf{x}\_t \in \mathbb{R}^H$, the key vector is $\mathbf{k}\_t = \mathbf{B}\_t \in \mathbb{R}^N$, and the query vector is $\mathbf{q}\_t = \mathbf{C}\_t \in \mathbb{R}^N$. The only difference is that Mamba's decay matrix $\mathbf{E}\_t \in \mathbb{R}^{H \times N}$ varies across both channels and states; restricting $\mathbf{E}\_t$ to a single scalar $a\_t$ per head yields Mamba-2 (Dao & Gu, 2024) (Exercise [Mamba as a matrix memory](#ex_ms-mamba)) and unlocks the matrix-multiplication dual form below.

### The Dual Form <a id="the-dual-form" name="the-dual-form"></a>

#### Unrolling with Decay <a id="unrolling-with-decay" name="unrolling-with-decay"></a>

Unrolling [Eq. 12.6.4](#eq_ms-decay) from $\mathbf{S}\_0 = \mathbf{0}$ shows that a pair written at step $s$ arrives at step $t \ge s$ attenuated by the cumulative decay product $L\_{ts} = a\_{s+1} a\_{s+2} \cdots a\_t$:

$$\mathbf{y}\_t = \sum\_{s \le t} L\_{ts}\\, (\mathbf{k}\_s^\top \mathbf{q}\_t)\\,
\mathbf{v}\_s, \qquad L\_{ts} = a\_{s+1} a\_{s+2} \cdots a\_t.$$

Stacking $\mathbf{q}\_t, \mathbf{k}\_t, \mathbf{v}\_t, \mathbf{y}\_t$ as rows of $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{Y}$ and setting $L\_{ts} = 0$ for $s \gt  t$ yields the *dual form*:

$$\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\\, \mathbf{V}.$$

<p align="right">(12.6.5)</p>

<a id="eq_ms-semiseparable" name="eq_ms-semiseparable"></a>

Equation [Eq. 12.6.5](#eq_ms-semiseparable) is causal linear attention with a *learned, input-dependent decay mask* $\mathbf{L}$—a correspondence Dao & Gu (2024) term *state space duality* (SSD). Evaluating [Eq. 12.6.5](#eq_ms-semiseparable) as a step-by-step recurrence takes $O(T d\_v d\_k)$ work and $O(d\_v d\_k)$ memory; evaluating it via the full $T \times T$ matrix $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ runs in parallel matrix multiplications at $O(T^2(d\_k + d\_v))$ work and $O(T^2)$ memory. Let us write both forms explicitly, starting with the sequential step-by-step recurrence `linear_attention_recurrent`:

<a id="matrix-state-unrolling-with-decay-1" name="matrix-state-unrolling-with-decay-1"></a>

```python
def linear_attention_recurrent(Q, K, V, a):
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, step by step."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, a_t in zip(Q, K, V, a):
        S = a_t * S + torch.outer(v, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

Next, `decay_mask(log_a)` forms the lower-triangular decay matrix $L\_{ts} = \exp(\sum\_{r=s+1}^t \log a\_r)$ via cumulative sums so `linear_attention_dual` can evaluate $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$ across all positions at once:

<a id="matrix-state-unrolling-with-decay-2" name="matrix-state-unrolling-with-decay-2"></a>

```python
def decay_mask(log_a):  #@save
    """L[t, s] = a_{s+1} * ... * a_t for s <= t, and 0 for s > t."""
    cum = log_a.cumsum(-1)
    log_L = cum[..., :, None] - cum[..., None, :]  # Sum of log a over (s, t]
    causal = torch.ones(log_L.shape[-2:], dtype=torch.bool,
                        device=log_a.device).tril()
    return torch.exp(log_L.masked_fill(~causal, -torch.inf))

def linear_attention_dual(Q, K, V, a):
    """The same outputs as Y = (L * Q K^T) V, all positions at once."""
    return (decay_mask(torch.log(a)) * (Q @ K.T)) @ V
```

#### Chunked Computation <a id="chunked-computation" name="chunked-computation"></a>

Neither pure form is ideal for GPU training: the token-level recurrence runs $T$ tiny sequential steps, while the full dual form materializes a $T \times T$ matrix per head. *Chunking* gets the best of both worlds by partitioning the sequence into $T / m$ chunks of length $m$ (Figure: The mask $\mathbf{L}$ of Eq. 12.6.5 for random decays, partitioned…). Because any cross-chunk decay $L\_{ts}$ factors into (key decay to the end of its chunk) $\times$ (intermediate chunk decays) $\times$ (query decay from the start of its chunk), every off-diagonal block of $\mathbf{L}$ has rank $1$—and every off-diagonal block of $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$ has rank at most $d\_k$, summarized completely by the $d\_v \times d\_k$ state matrix carried across chunk boundaries (Exercise [Rank-one blocks](#ex_ms-rank-one)).

![The mask $\mathbf{L}$ of Eq. 12.6.5 for random decays, partitioned into chunks. Diagonal blocks (outlined in blue) are small masked-attention products computed in parallel. Every block below the diagonal (outlined in orange) has rank one in $\mathbf{L}$ and rank at most $d\_k$ in $\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top$, and is accounted for by the state passed from chunk to chunk (arrows); the shading fades as the decays compound.](img/mdl-modernrnn-semiseparable.svg)

<a id="fig_ms-semiseparable" name="fig_ms-semiseparable"></a>

Indexing positions within each chunk from $1$ to $m$, `chunked_linear_attention` proceeds in three batched steps:

1. **Within chunks (diagonal blocks):** Evaluate the dual form [Eq. 12.6.5](#eq_ms-semiseparable) inside each length-$m$ chunk in parallel using its $m \times m$ decay mask.
2. **Across chunks (chunk-boundary states):** Let $\gamma^{(c)} = a\_1 \cdots a\_m$ be the total decay of chunk $c$. The state at the end of chunk $c$ satisfies the chunk-level linear recurrence

   $$\mathbf{S}^{(c)} = \gamma^{(c)}\\, \mathbf{S}^{(c-1)} + \sum\_{t=1}^{m}
   L\_{mt}\\, \mathbf{v}\_t \mathbf{k}\_t^\top,$$

   which `d2l.linear_scan` evaluates across all $T / m$ chunks in $\lceil \log\_2(T/m) \rceil$ rounds.
3. **Past-state readout (off-diagonal blocks):** Add $(a\_1 \cdots a\_t)\\,\mathbf{S}^{(c-1)}\mathbf{q}\_t$ to each position $t$ in chunk $c$.

Almost all FLOPs are now dense matrix multiplications, and peak working memory drops from $O(T^2)$ to $O(Tm + (T/m) d\_v d\_k)$.

<a id="matrix-state-chunked-computation-1" name="matrix-state-chunked-computation-1"></a>

```python
def chunked_linear_attention(Q, K, V, log_a, chunk_size):  #@save
    """y_t = S_t q_t with S_t = a_t S_{t-1} + v_t k_t^T, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v); log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    log_a = log_a.reshape(B, T // m, m)
    # 1. Within chunks: the dual form, one m x m mask per chunk
    Y = (decay_mask(log_a) * (Q @ K.mT)) @ V
    # 2. Across chunks: S^(c) = gamma^(c) S^(c-1) + sum_t L_mt v_t k_t^T
    cum = log_a.cumsum(-1).unsqueeze(-1)  # Log decay from the chunk's start
    writes = V.mT @ (K * torch.exp(cum[:, :, -1:] - cum))
    S = d2l.linear_scan(torch.exp(cum[:, :, -1:]), writes)  # At chunk ends
    S = torch.cat([torch.zeros_like(S[:, :1]), S[:, :-1]], 1)  # At the starts
    # 3. Every step reads the state at its chunk's start, decayed to it
    return (Y + (Q * torch.exp(cum)) @ S.mT).reshape(B, T, -1)
```

Let us check that the sequential recurrence, the full dual form, and the chunked algorithm across chunk sizes $m \in \\{16, 64, 256\\}$ agree to float32 precision on a sequence of length $T = 512$.

<a id="matrix-state-chunked-computation-2" name="matrix-state-chunked-computation-2"></a>

```python
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 512, 64, 64
Q, K, V = (torch.randn(T, d, generator=gen) for d in (d_k, d_k, d_v))
a = 0.8 + 0.19 * torch.rand(T, generator=gen)  # Decays in (0.8, 0.99)
Y = linear_attention_recurrent(Q, K, V, a)
forms = {'dual form': linear_attention_dual(Q, K, V, a)}
for m in (16, 64, 256):
    forms[f'chunks of {m}'] = chunked_linear_attention(
        Q[None], K[None], V[None], torch.log(a)[None], m)[0]
for name, Y_form in forms.items():
    print(f'{name:13s} relative deviation from the recurrence: '
          f'{(Y_form - Y).abs().max() / Y.abs().max():.1e}')
```

All forms agree to $\sim 10^{-6}$ relative error (Exercise [Counting operations](#ex_ms-operations) analyzes the optimal chunk size $m$).

### A Gated Linear Attention Layer <a id="a-gated-linear-attention-layer" name="a-gated-linear-attention-layer"></a>

#### The Layer <a id="the-layer" name="the-layer"></a>

`GatedLinearAttention` wraps multi-head chunked linear attention into a sequence mixer. For each head $h$, it computes an input-dependent scalar decay $a\_{t,h} = \sigma(\mathbf{w}\_h^\top \mathbf{x}\_t + b\_h)$, with biases initialized via `init_decays` so initial timescales $\tau\_h$ ($a\_{t,h} \approx e^{-1/\tau\_h}$) span $[4, 256]$ steps log-uniformly across heads.

<a id="matrix-state-the-layer-1" name="matrix-state-the-layer-1"></a>

```python
class GatedLinearAttention(nn.Module):  #@save
    """Multi-head linear attention with one input-dependent decay per head."""
    def __init__(self, num_hiddens, num_heads, chunk_size=16, conv_width=4,
                 timescales=(4, 256)):
        super().__init__()
        d = num_hiddens
        self.num_heads, self.chunk_size = num_heads, chunk_size
        self.W_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(3 * d, 3 * d, conv_width, groups=3 * d,
                              padding=conv_width - 1)  # One filter per channel
        self.W_a = nn.Linear(d, num_heads)  # Decay gate, one per head
        self.W_g = nn.Linear(d, d)  # Output gate
        self.W_o = nn.Linear(d, d, bias=False)
        d2l.init_lecun(self)
        self.init_decays(*timescales)  # Memories of 4 to 256 steps by default

    def init_decays(self, tau_min, tau_max):
        """Start the decays at exp(-1/tau), tau log-uniform in range."""
        b = self.W_a.bias
        tau = torch.logspace(math.log10(tau_min), math.log10(tau_max), len(b))
        with torch.no_grad():  # log sigmoid(b) = -1 / tau
            b.copy_(-torch.log(torch.expm1(1 / tau)))
```

We isolate the memory update in a `memory` method so [Section 12.7](#sec_deltanet) can subclass `GatedLinearAttention` and swap in the delta rule without duplicating the rest of the block. `heads_to_batch` and `batch_to_heads` fold and unfold the head axis into the batch axis.

<a id="matrix-state-the-layer-3" name="matrix-state-the-layer-3"></a>

```python
def heads_to_batch(Z, num_heads):  #@save
    """(batch_size, T, num_heads * e) -> (batch_size * num_heads, T, e)."""
    B, T, _ = Z.shape
    return Z.reshape(B, T, num_heads, -1).transpose(1, 2).flatten(0, 1)

def batch_to_heads(Y, batch_size):  #@save
    """(batch_size * num_heads, T, e) -> (batch_size, T, num_heads * e)."""
    _, T, e = Y.shape
    return Y.reshape(batch_size, -1, T, e).transpose(1, 2).flatten(2)

@d2l.add_to_class(GatedLinearAttention)  #@save
def decays(self, X):
    """Log decays, (batch_size * num_heads, T)."""
    return heads_to_batch(F.logsigmoid(self.W_a(X)), self.num_heads)[..., 0]

@d2l.add_to_class(GatedLinearAttention)  #@save
def memory(self, X, Q, K, V, log_a):
    """Outputs of the decayed matrix memory of every head. X is unused here;
    the delta rule of the next section reads its write strengths from it."""
    return chunked_linear_attention(Q, K, V, log_a, self.chunk_size)
```

In the forward pass (Figure: The gated linear attention layer):

1. A width-4 depthwise causal convolution and SiLU mix adjacent tokens into $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ so a value token at position $t$ can bind directly to the key token at position $t - 1$ inside a single layer ([Section 12.8](18_chapter_recurrent-modern-03-hybrid-architectures.md#sec_hybrids) ablates this convolution).
2. Queries and keys are $\ell\_2$-normalized to unit length (matching the setting of [Eq. 12.6.3](#eq_ms-capacity-law)).
3. Each head's readout is RMS-normalized, gated by $\textrm{SiLU}(\mathbf{W}\_g \mathbf{x}\_t)$, and projected back to width $d$ (Yang et al., 2024).

![The gated linear attention layer. One projection and a short causal convolution give the queries, keys, and values of every head, and a second projection gives each head its decay $a\_t$. The matrix memory is computed in chunks. Its readout is RMS-normalized per head, multiplied by a gate computed from the input, and projected back to width $d$.](img/mdl-modernrnn-gla-layer.svg)

<a id="fig_ms-gla-layer" name="fig_ms-gla-layer"></a>

<a id="matrix-state-the-layer-2" name="matrix-state-the-layer-2"></a>

```python
@d2l.add_to_class(GatedLinearAttention)  #@save
def forward(self, X):  # X: (batch_size, num_steps, num_hiddens)
    B, T = X.shape[:2]
    QKV = self.conv(self.W_qkv(X).mT)[..., :T].mT  # Causal: drop the tail
    Q, K, V = (heads_to_batch(Z, self.num_heads)
               for Z in F.silu(QKV).chunk(3, -1))
    Q, K = F.normalize(Q, dim=-1), F.normalize(K, dim=-1)  # Unit length
    Y = self.memory(X, Q, K, V, self.decays(X))  # (B * num_heads, T, d / h)
    Y = F.rms_norm(Y, Y.shape[-1:], eps=1e-6)  # Unit RMS per head
    return self.W_o(batch_to_heads(Y, B) * F.silu(self.W_g(X)))
```

#### Associative Recall <a id="associative-recall" name="associative-recall"></a>

Does a trained neural network populate its matrix state according to the $O(d\_k d\_v)$ capacity law derived for random keys? We test this using the synthetic *multi-query associative recall* benchmark (Arora et al., 2024). Each sequence presents $n$ key–value pairs (a distinct key token followed by a value token drawn from 4 classes), optional filler tokens, and finally all $n$ keys again in random order as queries. (The options `num_rebound` and `gap` overwrite a subset of keys with a new value and are used in [Section 12.7](#sec_deltanet).)

<a id="hybrids-associative-recall-1" name="hybrids-associative-recall-1"></a>

```python
def associative_recall(rng, batch_size, num_pairs, num_keys=512,  #@save
                       num_values=4, num_steps=256, num_rebound=0, gap=None):
    """Key-value pairs, filler, then every key again as a query. The first
    num_rebound keys are written twice, the second time with a new value,
    at any later write or, given gap, gap writes after the first one.
    Returns the tokens (values, then keys, then the filler), the latest
    value of each query's key, and a mask of the queries for rebound keys."""
    n, r = num_pairs, num_rebound
    keys = np.argsort(rng.random((batch_size, num_keys)), 1)[:, :n]
    values = rng.integers(0, num_values, (batch_size, n + r))
    values[:, n:] = (values[:, :r] + rng.integers(  # A new value
        1, num_values, (batch_size, r))) % num_values
    if gap is None:  # Random write order, each second write after the first
        slots = np.argsort(rng.random((batch_size, n + r)), 1)
        slots[:, :r], slots[:, n:] = (np.minimum(slots[:, :r], slots[:, n:]),
                                      np.maximum(slots[:, :r], slots[:, n:]))
    else:  # First writes in random order, second ones gap first writes later
        first = np.argsort(rng.random((batch_size, n)), 1)
        times = np.concatenate([first, first[:, :r] + gap - 0.5], 1)
        slots = np.argsort(np.argsort(times, 1), 1)
    X = np.full((batch_size, num_steps), num_values + num_keys)  # Filler
    rows = np.arange(batch_size)[:, None]
    X[rows, 2 * slots] = num_values + np.concatenate([keys, keys[:, :r]], 1)
    X[rows, 2 * slots + 1] = values
    order = np.argsort(rng.random((batch_size, n)), 1)  # Queries
    X[:, -n:] = num_values + np.take_along_axis(keys, order, 1)
    latest = np.concatenate([values[:, n:], values[:, r:n]], 1)
    return X, np.take_along_axis(latest, order, 1), order < r
```

Let us inspect one short sequence with 4 pairs and 1 rebound key (tokens `0..3` are values, `4..515` are keys, and `516` is filler):

<a id="matrix-state-associative-recall-1" name="matrix-state-associative-recall-1"></a>

```python
X, Y, rebound = associative_recall(np.random.default_rng(0), 1, 4,
                                   num_steps=16, num_rebound=1)
print('tokens: ', X[0])
print('answers:', Y[0], ' written twice:', rebound[0])
```

We save the training harness `train_recall`, which trains a model for 2,000 steps of AdamW (peak learning rate $0.01$ with cosine warmup) cycling through pair loads $n \in \\{4, 8, 16, 32, 64\\}$ and evaluates recall at each load on 1,024 fresh sequences.

<a id="hybrids-the-recall-sweep-1" name="hybrids-the-recall-sweep-1"></a>

```python
def train_recall(model, pairs=(4, 8, 16, 32, 64), num_updates=2000,  #@save
                 **task):
    """Train on associative recall (task: options of associative_recall)
    with a cycling number of pairs, 256 sequences per update, AdamW at peak
    rate 0.01; return the accuracy per number of pairs."""
    rng = np.random.default_rng()
    length = lambda n: 32 * math.ceil(
        (3 * n + 2 * task.get('num_rebound', 0)) / 32)
    data = lambda n, size: associative_recall(
        rng, size, n, num_steps=length(n), **task)[:2]
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: data(pairs[step % len(pairs)],
                      256), num_updates, optimizer, scheduler)
    return {n: float(d2l.query_accuracy(model, *data(n, 1024)))
            for n in pairs}
```

To vary matrix-state capacity *without* changing model width or parameter count, we fix a two-block `SeqLM` at width $d = 32$ in `memory_model(num_heads)` and partition the width into $h \in \\{8, 4, 2\\}$ heads of dimension $e = d / h \in \\{4, 8, 16\\}$:

<a id="matrix-state-associative-recall-2" name="matrix-state-associative-recall-2"></a>

```python
def memory_model(num_heads, num_hiddens=32, vocab_size=4 + 128 + 1):
    """Two blocks of gated linear attention; tokens: values, keys, filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [GatedLinearAttention(
        num_hiddens, num_heads, timescales=(256, 2048)) for _ in range(2)])
```

Because each head maintains an $e \times e$ state matrix, total state entries per layer scale as $h \cdot e^2 = d \cdot e \in \\{128, 256, 512\\}$ while total parameters stay nearly identical (about $37{,}000$). We train two runs of each head configuration with `train_recall`:

<a id="matrix-state-associative-recall-3" name="matrix-state-associative-recall-3"></a>

```python
recall = {}
for num_heads in (8, 4, 2):
    d_h = 32 // num_heads
    name = f'{num_heads} heads of {d_h}, {num_heads * d_h ** 2} entries'
    models = [memory_model(num_heads) for _ in range(2)]
    recall[name] = [train_recall(model, num_keys=128) for model in models]
    print(f'{name:26s} {d2l.num_params(models[0]):,} parameters')
```

Plotting and tabulating the mean recall accuracy against the number of pairs $n \in \\{4, 8, 16, 32, 64\\}$ shows how retrieval capacity scales with total state entries:

<a id="matrix-state-associative-recall-4" name="matrix-state-associative-recall-4"></a>

```python
pairs = list(recall[name][0])
d2l.plot(pairs, [[np.mean([run[n] for run in runs]) for n in pairs]
                 for runs in recall.values()], 'pairs in the sequence',
         'recall, mean of two runs', legend=list(recall), xscale='log',
         ylim=(0.2, 1.02), fmts=('-o', '-s', '-^'), figsize=(4.5, 3))
d2l.plt.xticks(pairs, pairs)  # Ticks at the numbers of pairs
print(f'{"pairs":26s}', ''.join(f'{n:>11d}' for n in pairs))
for name, runs in recall.items():
    print(f'{name:26s}', ''.join(f'{runs[0][n]:6.2f}/{runs[1][n]:.2f}'
                                 for n in pairs))
```

All three configurations solve 4 pairs ($\ge 98\\%$), and as the pair load grows, recall scales directly with state entries: doubling state capacity from 128 entries ($8 \times 4^2$) to 256 entries ($4 \times 8^2$) roughly doubles the number of pairs recalled at a given accuracy (from $\sim 0.50$ to $\sim 0.75$ at 64 pairs), and 512 entries ($2 \times 16^2$) outperforms 128 entries across all loads $\ge 16$.

One structural flaw remains in every additive matrix memory: writing $\mathbf{v}\_t \mathbf{k}\_t^\top$ simply *adds* to whatever value is already stored under $\mathbf{k}\_t$. If a key is bound a second time to a new value, querying that key returns a superposition of old and new values. Teaching the memory to *overwrite* a key's value is the subject of [Section 12.7](#sec_deltanet).

### Summary <a id="summary-6" name="summary-6"></a>

A matrix-valued state $\mathbf{S}\_t \in \mathbb{R}^{d\_v \times d\_k}$ stores key–value pairs via outer-product writes $\mathbf{v}\_t \mathbf{k}\_t^\top$ and retrieves them via linear queries $\mathbf{S}\_t \mathbf{q}\_t$. Unrolled, this recurrence is causal linear attention—and Mamba's selective SSM is an instance with key $\mathbf{B}\_t$ and query $\mathbf{C}\_t$. Under random unit keys, pairwise cross-talk produces an expected squared retrieval error of $(n - 1)/d\_k$ after $n$ writes, while nearest-neighbor recall capacity scales with the total state entries $d\_k d\_v$. Adding an input-dependent scalar decay $a\_t \in (0, 1)$ per head fades old pairs and yields *state space duality* with causally masked linear attention $\mathbf{Y} = (\mathbf{L} \odot \mathbf{Q}\mathbf{K}^\top)\mathbf{V}$. Evaluating this dual form in chunks combines parallel intra-chunk matrix multiplications with an inter-chunk scan in $O(T)$ memory. On multi-query associative recall at fixed parameter count, doubling a `GatedLinearAttention` layer's state entries roughly doubles the number of pairs it can recall, though purely additive writes still cannot overwrite a previously bound key.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_ms-mamba" name="ex_ms-mamba"></a>**Mamba as a matrix memory.** In the form
   $\mathbf{S}\_t = \mathbf{E}\_t \odot \mathbf{S}\_{t-1} +
   (\boldsymbol{\Delta}\_t \odot \mathbf{x}\_t)\\, \mathbf{B}\_t^\top$ with
   $\mathbf{E}\_t = \exp(\textrm{diag}(\boldsymbol{\Delta}\_t)\\,
   \boldsymbol{\Lambda})$, the logarithm of the decay is the matrix of
   rates with row $c$ scaled by the step size $\Delta\_{t,c}$.
    1. Under which conditions on $\boldsymbol{\Delta}\_t$ and on the rates
       $\boldsymbol{\Lambda}$ is $\mathbf{E}\_t$ a scalar multiple of the
       matrix of ones, so that the update has the form
       [Eq. 12.6.4](#eq_ms-decay)? Which of these conditions does Mamba-2
       impose, and what does it keep input-dependent?
    1. For each form of decay in this section (RetNet, Mamba-2, gated
       linear attention, Mamba), count the input-dependent numbers per
       token that determine the decay of one head of $d\_v \times d\_k$
       entries.

1. <a id="ex_ms-rank-one" name="ex_ms-rank-one"></a>**Rank-one blocks.** Let $p\_t = a\_1 a\_2 \cdots a\_t$ be the products of
   the decays in [Eq. 12.6.5](#eq_ms-semiseparable).
    1. Express $L\_{ts}$ through the $p\_t$, and show that every submatrix of
       $\mathbf{L}$ whose row indices are all at least as large as its
       column indices has rank one.
    1. Deduce that every block of $\mathbf{L} \odot
       \mathbf{Q}\mathbf{K}^\top$ that couples a chunk to an earlier chunk
       has rank at most $d\_k$. Identify where `chunked_linear_attention`
       applies the query-side and the key-side decays of such a block.
    1. With a decay per key coordinate, $\mathbf{S}\_t = \mathbf{S}\_{t-1}
       \textrm{diag}(\boldsymbol{\alpha}\_t) + \mathbf{v}\_t
       \mathbf{k}\_t^\top$, no single mask $\mathbf{L}$ multiplies
       $\mathbf{Q}\mathbf{K}^\top$. Write the decayed score of query $t$
       and key $s$, and show that a block coupling two chunks still has
       rank at most $d\_k$.

1. <a id="ex_ms-operations" name="ex_ms-operations"></a>**Counting operations.** Count one multiply-add as two floating-point
   operations, set $d\_k = d\_v = d$, and keep the leading terms.
    1. Count the operations of the recurrence, the dual form, and the
       chunked form at length $T$ and chunk size $m$. Split the chunked
       count into the three parts of the algorithm.
    1. Show that the chunked form costs at most a small constant times the
       recurrence while $m \le d$, and compute the ratio of chunked to dual
       operations at $T = 4096$, $d = 64$, and $m = 256$.
    1. Model the run time of a schedule as its operations divided by a
       throughput $P$, plus a fixed time $\tau$ per sequential step: $T$
       steps for the recurrence and $T/m$ for the chunked form. Find the
       chunk size that minimizes the chunked time, and evaluate it for
       $T = 4096$, $d = 64$, $P = 10^{13}$ operations per second, and
       $\tau = 5\\,\mu\textrm{s}$. How much faster than the recurrence does
       the model predict the chunked form to be?

1. <a id="ex_ms-correlated-keys" name="ex_ms-correlated-keys"></a>**Correlated keys.** ● The keys with $\rho \gt  0$ in `matrix_memory` are
   normalized versions of $\sqrt{1-\rho^2}\\, \mathbf{g}\_i + \rho\\,
   \mathbf{c}$, with independent random unit vectors $\mathbf{g}\_i$ and
   one shared unit vector $\mathbf{c}$. The formula in the text models
   the overlap of two distinct keys as $\rho^2 + \epsilon\_{ij}$, with
   independent $\epsilon\_{ij}$ of mean zero and variance $(1-\rho^2)^2/d\_k$,
   and assumes values of mean zero.
    1. The values of `matrix_memory` come from a codebook of 256 random
       vectors, whose mean $\bar{\mathbf{v}}$ is not exactly zero. Show
       that this adds a term proportional to $(n-1)(n-2)\\,
       \\|\bar{\mathbf{v}}\\|^2$ to the expected squared error, and compare
       your complete prediction with the measured errors.
    1. Center the codebook (subtract its mean, then normalize each entry
       again) and check that the upward bend of the curve disappears.
    1. Measure the error and the recall for $\rho \in \\{0, 0.25, 0.5,
       0.75\\}$ at $d\_k = 64$ and $d\_k = 256$. For which $\rho$ does the
       wider key still help, and where does the error approach $(n-1)
       \rho^4$?

1. <a id="ex_ms-value-width" name="ex_ms-value-width"></a>[code] **Keys and values of different widths.** ● Give `matrix_memory`
   a value width `d_v` of its own, so that the codebook holds 256 random
   unit vectors in $\mathbb{R}^{d\_v}$.
    1. Keep $n/(d\_k d\_v) = 1/32$ and measure recall for $(d\_k, d\_v) = (64,
       64)$, $(256, 16)$, and $(16, 256)$. Does recall depend on the product
       $d\_k d\_v$ alone?
    1. Show that the expected squared read error does not depend on $d\_v$,
       so that it cannot explain what you measured.
    1. Every codebook entry is stored under about $n/256$ of the keys. Show
       that their overlaps with the read key add a component of variance
       about $n/(256\\, d\_k)$ along that entry, and use it to explain for
       which shapes the product law fails.

1. <a id="ex_ms-sliding-window" name="ex_ms-sliding-window"></a>[code] **Decay as a sliding window.** ● Add a constant decay $a$ to
   `matrix_memory`, so that the pair written $\ell$ steps before the end
   enters the final memory with weight $a^\ell$.
    1. At $d\_k = 64$ and $n = 256$, measure recall separately for the
       oldest and the newest quarter of the pairs, for $a \in \\{1, 0.99,
       0.95, 0.9\\}$. What does the decay give the newest pairs, and what
       does it cost the oldest?
    1. Following the proof of the proposition, show that the expected
       squared interference at any key is at most $1 / ((1-a^2)\\, d\_k)$.
       Show that the number of pairs whose squared signal $a^{2\ell}$
       exceeds this bound is at most about $d\_k / e$, whatever $a \lt  1$ is.

[Discussions](https://d2l.discourse.group/t/36783)

## The Delta Rule <a id="sec_deltanet" name="sec_deltanet"></a>

The additive matrix memories of [Section 12.6](#sec_matrix-state) store each new pair by adding $\mathbf{v}\_t \mathbf{k}\_t^\top$ to whatever is already in $\mathbf{S}\_{t-1}$. That works as long as every key is bound only once. Real text and code frequently *rebind* keys: a program assigns `rate = 0.05` and later updates `rate = 0.07`; a story moves a character from Paris to Rome. Under additive writes, querying a key that has been written twice returns the sum of its old and new values, and repeated updates bury the latest value under stale ones. How can a fixed-size matrix memory overwrite the value stored under a key?

The answer is to *read before writing*: compute what the memory currently predicts for $\mathbf{k}\_t$ ($\hat{\mathbf{v}}\_t = \mathbf{S}\_{t-1}\mathbf{k}\_t$) and write only the prediction error $\beta\_t(\mathbf{v}\_t - \hat{\mathbf{v}}\_t)\mathbf{k}\_t^\top$. This *delta rule* (Widrow & Hoff, 1960; Schlag et al., 2021) performs one online step of gradient descent on the squared recall loss $\frac{1}{2}\\|\mathbf{S}\mathbf{k}\_t - \mathbf{v}\_t\\|^2$ during the forward pass. Below we derive the delta rule's projection geometry, measure both its rebinding benefit and its signal-erosion cost on random vs. correlated keys, combine it with scalar decay in `GatedDeltaNet` (Yang et al., 2024) evaluated via a chunked triangular solve (Yang et al., 2024), and conclude with a unified view of sequence memories as online regression solvers.

<a id="deltanet-the-delta-rule" name="deltanet-the-delta-rule"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Additive Writes <a id="additive-writes" name="additive-writes"></a>

#### A Key Written Twice <a id="a-key-written-twice" name="a-key-written-twice"></a>

First let us quantify how additive writes fail when a key is rebound. If a unit key $\mathbf{k}$ is written $R$ times with values $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, an additive memory returns their unweighted sum:

$$
\mathbf{S}\mathbf{k} = \mathbf{v}^{(1)} + \mathbf{v}^{(2)} + \cdots +
\mathbf{v}^{(R)},
$$

<p align="right">(12.7.1)</p>

<a id="eq_dn-superposition" name="eq_dn-superposition"></a>

plus cross-key interference $\sum\_i (\mathbf{k}\_i^\top \mathbf{k})\mathbf{v}\_i$. A scalar decay $a\_t \in (0, 1)$ attenuates older values relative to newer ones, but it decays *all* keys of the same age indiscriminately—fading facts that were written once just as fast as stale values of rebound keys (Exercise [Decay instead of correction](#ex_dn-decay)).

To isolate rebinding from cross-key interference, `overwrite_recall` tests 8 mutually orthonormal keys in $\mathbb{R}^{64}$, writing each key $R \in \\{1, 2, 4, 8\\}$ times with values drawn from a 32-vector unit codebook and measuring how often the nearest codebook neighbor to $\mathbf{S}\mathbf{k}$ matches the latest value $\mathbf{v}^{(R)}$.

<a id="deltanet-a-key-written-twice-1" name="deltanet-a-key-written-twice-1"></a>

```python
def overwrite_recall(write, num_writes, d=64, num_keys=8, num_values=32,
                     trials=200, seed=0):
    """Recall of the latest value after every key is written num_writes
    times."""
    rng = np.random.default_rng(seed)
    codebook = rng.standard_normal((num_values, d))
    codebook /= np.linalg.norm(codebook, axis=1, keepdims=True)
    recall = 0
    for _ in range(trials):
        keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T  # Rows
        S = np.zeros((d, d))
        for _ in range(num_writes):
            ids = rng.integers(0, num_values, num_keys)
            for k, v in zip(keys, codebook[ids]):
                S = write(S, k, v)
        reads = keys @ S.T  # Row j is S k_j
        recall += ((reads @ codebook.T).argmax(1) == ids).mean() / trials
    return recall

additive = lambda S, k, v: S + np.outer(v, k)
writes = [1, 2, 4, 8]
print('additive:', ' '.join(f'{overwrite_recall(additive, R):.2f}'
                            for R in writes))
```

Even with zero interference between the 8 orthonormal keys in $\mathbb{R}^{64}$, additive recall drops from $1.00$ at $R = 1$ to $0.51$ at $R = 2$ (a coin toss between the two summed values) and $0.21$ at $R = 8$ (Exercise [Order does not matter](#ex_dn-order)).

### Writes as Gradient Steps <a id="writes-as-gradient-steps" name="writes-as-gradient-steps"></a>

#### The Delta Rule <a id="the-delta-rule" name="the-delta-rule"></a>

To replace the value bound to $\mathbf{k}\_t$ while disturbing other directions as little as possible, we measure the memory's squared prediction error on the incoming pair $(\mathbf{k}\_t, \mathbf{v}\_t)$:

$$
\ell\_t(\mathbf{S}) = \tfrac{1}{2}\\, \\|\mathbf{S}\mathbf{k}\_t -
\mathbf{v}\_t\\|^2,
$$

<p align="right">(12.7.2)</p>

<a id="eq_dn-recall-loss" name="eq_dn-recall-loss"></a>

and take one gradient descent step $\mathbf{S}\_t = \mathbf{S}\_{t-1} - \beta\_t \nabla\_{\mathbf{S}} \ell\_t(\mathbf{S}\_{t-1})$ with step size (*write strength*) $\beta\_t$:

$$
\mathbf{S}\_t = \mathbf{S}\_{t-1} - \beta\_t (\mathbf{S}\_{t-1}\mathbf{k}\_t -
\mathbf{v}\_t)\mathbf{k}\_t^\top.
$$

<p align="right">(12.7.3)</p>

<a id="eq_dn-delta" name="eq_dn-delta"></a>

This is the *delta rule* (Widrow & Hoff, 1960; Schlag et al., 2021): read the current prediction $\hat{\mathbf{v}}\_t = \mathbf{S}\_{t-1}\mathbf{k}\_t$, and add the rank-one correction $\beta\_t(\mathbf{v}\_t - \hat{\mathbf{v}}\_t)\mathbf{k}\_t^\top$. Notice that this gradient step occurs *inside the forward pass* on every token at both training and inference time. For a unit key $\\|\mathbf{k}\_t\\| = 1$, querying $\mathbf{k}\_t$ immediately after [Eq. 12.7.3](#eq_dn-delta) returns $\mathbf{S}\_t \mathbf{k}\_t = (1 - \beta\_t)\hat{\mathbf{v}}\_t + \beta\_t \mathbf{v}\_t$—an exact replacement when $\beta\_t = 1$ and a convex blend when $\beta\_t \in (0, 1)$. (By contrast, the additive write $\mathbf{v}\_t \mathbf{k}\_t^\top$ is a gradient ascent step on the linear alignment $\mathbf{v}\_t^\top \mathbf{S}\mathbf{k}\_t$, which has no saturation point.)

#### The Transition <a id="the-transition" name="the-transition"></a>

Factoring $\mathbf{S}\_{t-1}$ out of [Eq. 12.7.3](#eq_dn-delta) exposes the matrix transition applied to the existing memory:

$$
\mathbf{S}\_t = \mathbf{S}\_{t-1}(\mathbf{I} - \beta\_t \mathbf{k}\_t
\mathbf{k}\_t^\top) + \beta\_t \mathbf{v}\_t \mathbf{k}\_t^\top.
$$

<p align="right">(12.7.4)</p>

<a id="eq_dn-transition" name="eq_dn-transition"></a>

For a unit key $\mathbf{k}\_t$, the symmetric matrix $\mathbf{I} - \beta\_t \mathbf{k}\_t \mathbf{k}\_t^\top$ fixes every subspace orthogonal to $\mathbf{k}\_t$ (eigenvalue $1$) and scales the direction $\mathbf{k}\_t$ by eigenvalue $1 - \beta\_t$ (Figure: The transition $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ acting…):

- $\beta\_t = 0$: identity (no write);
- $\beta\_t \in (0, 1)$: partial contraction along $\mathbf{k}\_t$;
- $\beta\_t = 1$: orthogonal projection $\mathbf{I} - \mathbf{k}\_t \mathbf{k}\_t^\top$, completely erasing the $\mathbf{k}\_t$ component before writing $\mathbf{v}\_t \mathbf{k}\_t^\top$;
- $\beta\_t = 2$: Householder reflection $\mathbf{I} - 2\mathbf{k}\_t \mathbf{k}\_t^\top$ (eigenvalue $-1$), reversing the sign along $\mathbf{k}\_t$.

![The transition $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ acting on a vector $\mathbf{s}$ in the plane spanned by a unit key $\mathbf{k}$ and an orthogonal direction. The component along $\mathbf{k}$ is multiplied by $1 - \beta$: kept at $\beta = 0$, halved at $\beta = 0.5$, removed at $\beta = 1$, and reversed at $\beta = 2$. The orthogonal component is unchanged.](img/mdl-modernrnn-delta-geometry.svg)

<a id="fig_dn-geometry" name="fig_dn-geometry"></a>

Two consequences follow from the eigenvalue $1 - \beta\_t\\|\mathbf{k}\_t\\|^2$:

1. **Unit-norm keys prevent instability:** With $\\|\mathbf{k}\_t\\| = 1$ and $\beta\_t \in [0, 2]$, all eigenvalues of the transition lie in $[-1, 1]$, so homogeneous memory states never blow up geometrically.
2. **Negative eigenvalues enable modulo-2 counting (parity):** When $\beta\_t \in [0, 1]$, all transition eigenvalues are non-negative, which in finite precision cannot track parity over arbitrary sequence lengths (Grazzi et al., 2025). Extending $\beta\_t$ to $2$ allows reflections (eigenvalue $-1$) that toggle a stored state on each counted token, computing exact parity at any length. [State Tracking](#subsec_dn-state-tracking) tests whether a trained layer finds this solution.

#### The Cost of Correction <a id="the-cost-of-correction" name="the-cost-of-correction"></a>

On orthonormal keys, $\beta\_t = 1$ erases stale values on rebound keys without touching any other key. What happens when $n \gt  d\_k$ or keys are random unit vectors so that distinct keys $\mathbf{k}\_i$ and $\mathbf{k}\_t$ have non-zero overlap $\mathbf{k}\_t^\top \mathbf{k}\_i$? Each subsequent delta step along $\mathbf{k}\_t$ projects out the $\mathbf{k}\_t$-component of $\mathbf{v}\_i \mathbf{k}\_i^\top$, shrinking key $i$'s stored signal by $1 - (\mathbf{k}\_t^\top \mathbf{k}\_i)^2 \approx 1 - 1/d\_k$ per step—so after $m$ later writes, only $(1 - 1/d\_k)^m \approx e^{-m/d\_k}$ of an old pair's signal survives.

To see when targeted erasure helps and when it hurts, `delta_rule(beta)` implements online delta writes and `correction_cost` measures both squared read error and nearest-neighbor recall at width $d = 64$ across multiple write rounds and key correlations:

<a id="deltanet-what-correction-costs-1" name="deltanet-what-correction-costs-1"></a>

```python
def delta_rule(beta):
    """The memory after writing the pairs in order with the delta rule."""
    def fit(K, V):
        S = np.zeros((V.shape[1], K.shape[1]))
        for k, v in zip(K, V):
            S = S + beta * np.outer(v - S @ k, k)
        return S
    return fit

def correction_cost(memories, num_keys, writes=1, orthonormal=False, rho=0,
                    d=64, num_values=256, trials=20, seed=0):
    """Squared read error and recall of the latest value when each of
    num_keys keys is written `writes` times, for each memory."""
    rng = np.random.default_rng(seed)
    unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    codebook = unit(rng.standard_normal((num_values, d)))
    error, recall = dict.fromkeys(memories, 0), dict.fromkeys(memories, 0)
    for _ in range(trials):
        if orthonormal:
            keys = np.linalg.qr(rng.standard_normal((d, num_keys)))[0].T
        else:  # Random unit keys that share one direction with weight rho
            keys = unit(np.sqrt(1 - rho**2) * unit(rng.standard_normal(
                (num_keys, d))) + rho * unit(rng.standard_normal(d)))
        ids = rng.integers(0, num_values, (writes, num_keys))  # Row = round
        K, V = np.tile(keys, (writes, 1)), codebook[ids.ravel()]
        for name, fit in memories.items():
            reads = keys @ fit(K, V).T  # Row j is S k_j
            error[name] += ((reads - codebook[ids[-1]]) ** 2).sum(1).mean()
            recall[name] += ((reads @ codebook.T).argmax(1) == ids[-1]).mean()
    return ({name: e / trials for name, e in error.items()},
            {name: r / trials for name, r in recall.items()})
```

We compare four memory rules (`additive`, `delta, β = 1`, `delta, β = 0.5`, and offline `least squares`, where `np.linalg.lstsq` minimizes $\sum\_{s} \\|\mathbf{S}\mathbf{k}\_s - \mathbf{v}\_s\\|^2$ over all pairs simultaneously) across three regimes: (1) 8 orthonormal keys written 4 times each, (2) $n \in \\{32, 64, 128, 256\\}$ independent random unit keys written once, and (3) 64 correlated keys ($\rho = 0.5$) written once:

<a id="deltanet-what-correction-costs-2" name="deltanet-what-correction-costs-2"></a>

```python
memories = {'additive': lambda K, V: V.T @ K,  # Sum of the v k^T
            'delta, β = 1': delta_rule(1), 'delta, β = 0.5': delta_rule(0.5),
            'least squares': lambda K, V: np.linalg.lstsq(K, V)[0].T}
cases = {'8 orthonormal keys, 4 writes': dict(num_keys=8, writes=4,
                                              orthonormal=True),
         **{f'{n} keys': dict(num_keys=n) for n in (32, 64, 128, 256)},
         '64 keys, ρ = 0.5': dict(num_keys=64, rho=0.5)}
results = {case: correction_cost(memories, **args)
           for case, args in cases.items()}
for i, measure in enumerate(['squared read error', 'recall']):
    print(f'{measure:28s}', ''.join(f'{name:>15s}' for name in memories))
    for case, result in results.items():
        print(f'{case:28s}', ''.join(f'{result[i][name]:15.2f}'
                                     for name in memories))
```

The table highlights the trade-off of online projection:

- **Rebinding (`8 orthonormal keys, 4 writes`):** `delta` achieves $1.00$ recall at both $\beta = 1$ and $\beta = 0.5$ (squared error $0.00$ and $0.33$), whereas `additive` and unweighted `least squares` average all 4 values bound to each key and score just $0.28$.
- **Correlated keys (`64 keys, ρ = 0.5`):** Because every key shares a common direction, `additive` piles every value onto that shared component (squared error $5.82$, recall $0.54$), whereas `delta` subtracts the prediction along the shared direction before writing (recall $0.77$ at $\beta = 1$ and $0.89$ at $\beta = 0.5$).
- **Crowded independent keys (`128 keys`, `256 keys`):** Here `delta, β = 1` has lower squared error than `additive` ($1.06$ vs. $1.99$ at $n = 128$), yet *lower* nearest-neighbor recall ($0.53$ vs. $0.96$). Why? Because shrinking old reads toward $\mathbf{0}$ lowers their squared error toward $\\|\mathbf{0} - \mathbf{v}\_j\\|^2 = 1$ while eroding the signal of early pairs relative to later ones. Using a gentler step $\beta = 0.5$ recovers both lower squared error ($0.67$) and much higher recall ($0.82$), motivating making $\beta\_t$ an input-dependent gate so the network can use $\beta\_t \approx 1$ to overwrite a rebound key and smaller $\beta\_t$ when accumulating facts.

### Gated DeltaNet <a id="gated-deltanet" name="gated-deltanet"></a>

#### Decay and Correction <a id="decay-and-correction" name="decay-and-correction"></a>

Because the delta rule modifies $\mathbf{S}\_{t-1}$ only along the current key $\mathbf{k}\_t$, directions orthogonal to recent keys never decay on their own. *Gated DeltaNet* (Yang et al., 2024) combines an input-dependent scalar decay $a\_t \in (0, 1)$ (for global forgetting) with the delta rule's rank-one directional update (for targeted key overwriting):

$$
\mathbf{S}\_t = a\_t\\, \mathbf{S}\_{t-1}(\mathbf{I} - \beta\_t
\mathbf{k}\_t\mathbf{k}\_t^\top) + \beta\_t \mathbf{v}\_t \mathbf{k}\_t^\top.
$$

<p align="right">(12.7.5)</p>

<a id="eq_dn-gated" name="eq_dn-gated"></a>

The two gates do different jobs, and their joint settings give the layer three ways to treat a new pair (Figure: One step of Gated DeltaNet on a $2 \times 2$ memory under three…). With $a\_t$ near zero the layer flushes everything it has stored and keeps only the new pair, which is the right response to a change of topic. With $a\_t \approx 1$ and $\beta\_t = 1$ it replaces the value under the current key and leaves orthogonal keys untouched, as in the rebinding test above. With $a\_t \approx 1$ and a small $\beta\_t$ it moves the read only part of the way toward the new value, so that several writes under similar keys are averaged rather than the last one winning.

![One step of Gated DeltaNet on a $2 \times 2$ memory under three settings of its gates. The arrows are the reads along the current key $\mathbf{k}\_t$ (blue) and along an orthogonal key (purple), before the step (dashed) and after it (solid). A decay $a\_t$ near zero flushes the memory, and only the new pair remains. With $a\_t \approx 1$, a write strength $\beta\_t = 1$ replaces the value under $\mathbf{k}\_t$ by $\mathbf{v}\_t$ and leaves the other key alone, while a small $\beta\_t$ moves the read only part of the way toward $\mathbf{v}\_t$.](img/mdl-modernrnn-gated-delta-modes.svg)

<a id="fig_dn-gate-modes" name="fig_dn-gate-modes"></a>

#### Chunked Computation <a id="chunked-computation-2" name="chunked-computation-2"></a>

Because the transition $a\_t(\mathbf{I} - \beta\_t \mathbf{k}\_t \mathbf{k}\_t^\top)$ is a $d\_k \times d\_k$ matrix rather than a scalar, a naive token-level scan would multiply $d\_k \times d\_k$ matrices at $O(T d\_k^3)$ cost. Yang et al. (2024) showed how to evaluate [Eq. 12.7.5](#eq_dn-gated) in chunks of size $m$ using the *WY representation*. Rewrite [Eq. 12.7.5](#eq_dn-gated) as an additive decayed update $\mathbf{S}\_t = a\_t \mathbf{S}\_{t-1} + \mathbf{u}\_t \mathbf{k}\_t^\top$ with *effective corrected value* $\mathbf{u}\_t = \beta\_t(\mathbf{v}\_t - a\_t \mathbf{S}\_{t-1}\mathbf{k}\_t)$. Inside a chunk of length $m$ starting from initial state $\mathbf{S}\_0$, unrolling $a\_t \mathbf{S}\_{t-1}\mathbf{k}\_t = \gamma\_t \mathbf{S}\_0 \mathbf{k}\_t + \sum\_{s \lt  t} L\_{ts}(\mathbf{k}\_s^\top \mathbf{k}\_t)\mathbf{u}\_s$ (where $L\_{ts} = \prod\_{r=s+1}^t a\_r$ and $\gamma\_t = \prod\_{r=1}^t a\_r$) yields a strictly lower-triangular $m \times m$ linear system for the chunk's corrected values $\mathbf{u}\_1, \ldots, \mathbf{u}\_m$:

$$
\mathbf{u}\_t + \beta\_t \sum\_{s \lt  t} L\_{ts}\\, (\mathbf{k}\_s^\top
\mathbf{k}\_t)\\, \mathbf{u}\_s = \beta\_t\big(\mathbf{v}\_t - \gamma\_t
\mathbf{S}\_0\mathbf{k}\_t\big).
$$

Because the right-hand side is affine in $\mathbf{S}\_0$, `delta_rule_writes` solves the unit-lower-triangular $m \times m$ system $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\\,\textrm{tril}\_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$ in parallel across all chunks and heads for two right-hand sides, $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ and $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$, so that $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}\_0^\top$ once $\mathbf{S}\_0$ is known.

<a id="deltanet-chunked-computation-1" name="deltanet-chunked-computation-1"></a>

```python
def delta_rule_writes(K, V, beta, log_a):  #@save
    """W and Z with corrected values U = W - Z S_0^T, for every chunk.

    K: (..., m, d_k); V: (..., m, d_v); beta, log_a: (..., m)
    """
    L = d2l.decay_mask(log_a)  # Products of decays within the chunk
    gamma = torch.exp(log_a.cumsum(-1)).unsqueeze(-1)  # Decay since start
    beta = beta.unsqueeze(-1)
    M = torch.eye(K.shape[-2], device=K.device) + (
        beta * L.tril(-1) * (K @ K.mT))  # Lower triangular
    W = torch.linalg.solve_triangular(M, beta * V, upper=False)
    Z = torch.linalg.solve_triangular(M, beta * gamma * K, upper=False)
    return W, Z
```

Substituting $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}\_0^\top$ into the chunk-end state $\mathbf{S}\_m = \gamma\_m \mathbf{S}\_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$ (where $\mathbf{D}$ is the diagonal matrix of decays to the end of the chunk) expresses the chunk transition as an affine matrix recurrence across the $T / m$ chunks:

$$
\mathbf{S}\_m = \mathbf{S}\_0 \mathbf{A} + \mathbf{W}^\top \mathbf{D}
\mathbf{K}, \qquad \mathbf{A} = \gamma\_m \mathbf{I} - \mathbf{Z}^\top
\mathbf{D} \mathbf{K}.
$$

Scanning $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ across the $T / m$ chunks costs only $(T/m) d\_k^3$ operations (matching the intra-chunk $O(T d\_k^2)$ matrix products when $m \approx d\_k$), after which $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}\_0^\top$ and all outputs $\mathbf{Y}$ follow in one batched matrix product.

<a id="deltanet-chunked-computation-2" name="deltanet-chunked-computation-2"></a>

```python
def chunked_delta_rule(Q, K, V, beta, log_a, chunk_size):  #@save
    """Outputs y_t = S_t q_t of the gated delta rule, computed in chunks.

    Q, K: (batch_size, T, d_k); V: (batch_size, T, d_v);
    beta, log_a: (batch_size, T)
    """
    B, T, m = Q.shape[0], Q.shape[1], chunk_size
    Q, K, V = (X.reshape(B, T // m, m, -1) for X in (Q, K, V))
    beta, log_a = beta.reshape(B, T // m, m), log_a.reshape(B, T // m, m)
    W, Z = delta_rule_writes(K, V, beta, log_a)
    L, cum = d2l.decay_mask(log_a), log_a.cumsum(-1)
    # Each chunk maps the memory S at its start to S A + W^T D K at its end
    to_end = torch.exp(cum[..., -1:] - cum).unsqueeze(-1)
    I = torch.eye(K.shape[-1], device=K.device)
    A = torch.exp(cum[..., -1, None, None]) * I - (Z * to_end).mT @ K
    def combine(earlier, later):  # A scan over chunks, with matrix products
        (A1, W1), (A2, W2) = earlier, later
        return A1 @ A2, W1 @ A2 + W2
    W_end = d2l.associative_scan(combine, (A, (W * to_end).mT @ K))[1]
    S = torch.cat([torch.zeros_like(W_end[:, :1]), W_end[:, :-1]], 1)
    U = W - Z @ S.mT  # Corrected values, with the memory at each start
    Y = torch.exp(cum).unsqueeze(-1) * (Q @ S.mT) + (L * (Q @ K.mT)) @ U
    return Y.reshape(B, T, -1)
```

To verify `chunked_delta_rule`, we first implement the sequential token-by-token reference `delta_rule_recurrent`:

<a id="deltanet-chunked-computation-4" name="deltanet-chunked-computation-4"></a>

```python
def delta_rule_recurrent(Q, K, V, beta, a):
    """The same outputs, one step at a time."""
    S, outputs = Q.new_zeros(V.shape[-1], K.shape[-1]), []
    for q, k, v, b, a_t in zip(Q, K, V, beta, a):
        S = a_t * S
        S = S + b * torch.outer(v - S @ k, k)
        outputs.append(S @ q)
    return torch.stack(outputs)
```

We now compare `chunked_delta_rule` at chunk sizes $m \in \\{16, 64\\}$ against `delta_rule_recurrent` on a random sequence of length $T = 256$ with unit-normalized keys:

<a id="deltanet-chunked-computation-3" name="deltanet-chunked-computation-3"></a>

```python
gen = torch.Generator().manual_seed(0)  # Local: later training stays unseeded
T, d_k, d_v = 256, 32, 32
Q, V = torch.randn(T, d_k, generator=gen), torch.randn(T, d_v, generator=gen)
K = F.normalize(torch.randn(T, d_k, generator=gen), dim=-1)
beta = torch.rand(T, generator=gen)
a = 0.8 + 0.19 * torch.rand(T, generator=gen)
Y = delta_rule_recurrent(Q, K, V, beta, a)
for m in [16, 64]:
    Y_chunked = chunked_delta_rule(Q[None], K[None], V[None], beta[None],
                                   torch.log(a)[None], m)[0]
    print(f'chunk size {m}: relative deviation '
          f'{(Y_chunked - Y).abs().max() / Y.abs().max():.1e}')
```

The chunked algorithm matches the token-level recurrence to $\sim 10^{-7}$ relative error.

#### The Layer <a id="the-layer-2" name="the-layer-2"></a>

`GatedDeltaNet` subclasses `d2l.GatedLinearAttention` ([Section 12.6](#sec_matrix-state)), adding only the write-strength projection `W_beta` ($\beta\_{t,h} = \sigma(\mathbf{w}\_{\beta,h}^\top \mathbf{x}\_t + b\_{\beta,h}) \in (0, 1)$ per head) and overriding `memory` to call `chunked_delta_rule`. Every other component (the width-4 causal convolution, $\ell\_2$-normalized queries and keys, scalar per-head decay, RMS head normalization, and SiLU output gate) is identical.

<a id="deltanet-the-layer" name="deltanet-the-layer"></a>

```python
class GatedDeltaNet(d2l.GatedLinearAttention):  #@save
    """Gated linear attention whose memory is written by the delta rule."""
    def __init__(self, num_hiddens, num_heads, chunk_size=32, conv_width=4,
                 timescales=(4, 256)):
        super().__init__(num_hiddens, num_heads, chunk_size, conv_width,
                         timescales)
        self.W_beta = nn.Linear(num_hiddens, num_heads)  # Write strength
        d2l.init_lecun(self.W_beta)

    def memory(self, X, Q, K, V, log_a):
        beta = d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                  self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)
```

#### Rebinding <a id="rebinding" name="rebinding"></a>

Can a trained `GatedDeltaNet` layer overwrite rebound keys where `GatedLinearAttention` struggles? We test a single-block `SeqLM` ($d = 64$, 4 heads of dimension 16, initial decay timescales $[256, 2048]$) on `d2l.associative_recall` with 16 keys drawn from 128 and values from 16, where 8 of the 16 keys are rebound to a new value just 2 writes after their initial binding (`num_rebound=8, gap=2`). Keeping the gap short ensures the two bindings have nearly the same age, so global age-based decay cannot easily separate the new value from the stale one without also forgetting keys written only once. (We use a single block because a two-block additive model can approximate one delta step across depth; see Exercise [Other routes to rebinding](#ex_dn-rebinding).)

<a id="deltanet-rebinding-1" name="deltanet-rebinding-1"></a>

```python
def rebinding_model(layer, num_hiddens=64, num_heads=4,
                    vocab_size=16 + 128 + 1):
    """One block of `layer`; tokens: 16 values, 128 keys, the filler."""
    return d2l.SeqLM(vocab_size, num_hiddens, [layer(
        num_hiddens, num_heads, chunk_size=16, timescales=(256, 2048))])
```

Using `recall_by_kind` to separate accuracy on rebound keys (`rebound`) from keys written only once (`~rebound`), we train two seeds each of `GatedLinearAttention` and `GatedDeltaNet` on the 16-pair rebinding task:

<a id="deltanet-rebinding-2" name="deltanet-rebinding-2"></a>

```python
def recall_by_kind(model, X, Y, rebound):
    """Recall on the queries for keys written twice and for keys written
    once; a label of -1 matches no prediction."""
    accuracy = lambda mask: float(d2l.query_accuracy(
        model, X, np.where(mask, Y, -1))) / mask.mean()
    return accuracy(rebound), accuracy(~rebound)

task = dict(num_keys=128, num_values=16, num_rebound=8, gap=2)
test = d2l.associative_recall(np.random.default_rng(1), 2048, 16,
                              num_steps=64, **task)
print(f'{"":24s}{"parameters":>12s}{"written twice":>16s}'
      f'{"written once":>16s}')
for name, layer in (('gated linear attention', d2l.GatedLinearAttention),
                    ('Gated DeltaNet', d2l.GatedDeltaNet)):
    models = [rebinding_model(layer) for _ in range(2)]  # Two runs
    for model in models:
        d2l.train_recall(model, pairs=(16,), **task)
    twice, once = zip(*[recall_by_kind(model, *test) for model in models])
    print(f'{name:24s}{d2l.num_params(models[0]):12,d}'
          f'{twice[0]:11.3f} {twice[1]:.3f}{once[0]:11.3f} {once[1]:.3f}')
```

Adding the 260-parameter `W_beta` head raises recall on rebound keys from about $0.9$ (`gated linear attention`) to $0.96$ or more (`Gated DeltaNet`), bringing rebound keys within about $2$ percentage points of keys written only once.

#### State Tracking <a id="subsec_dn-state-tracking" name="subsec_dn-state-tracking"></a>

Every experiment so far asked a memory to store something and to return it later. A different demand is to *track* a state that every token may change: which cup hides the ball after a series of swaps, whether a quotation is open, or, in the simplest case, whether the number of ones read so far is odd or even. Parity needs a single bit of state. A 1 flips it and a 0 leaves it alone. Nothing has to be kept for long, but nothing may be skipped either, since one missed bit makes every later answer wrong.

A GRU solves this task the way a program would. Its gates see the previous state $\mathbf{h}\_{t-1}$, so one step can compute "flip if the input is 1". The linear recurrences of this chapter gave that up for parallel training: their decays and writes depend on the input alone ([Section 12.3](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_linear-recurrence)). To flip a stored bit, such a recurrence has to multiply a coordinate of its state by a negative number, and the decay $\mathbf{z}\_t \in (0, 1)$ of a minGRU can shrink a coordinate but never change its sign. The delta rule is under the same restriction as long as its write strength is a sigmoid, because the transition [Eq. 12.7.4](#eq_dn-transition) then has an eigenvalue $1 - \beta\_t \in (0, 1)$ along the key. With $\beta\_t \in (0, 2)$ the eigenvalue can reach $-1$. A layer that writes a value $\mathbf{v}$ with $\beta\_t = 2$ under one fixed key $\mathbf{k}$ on every 1, and writes nothing on a 0, changes its read by $\mathbf{S}\_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}\_{t-1}\mathbf{k}$ on every 1. Starting from an empty memory, the read alternates between $2\mathbf{v}$ and $\mathbf{0}$, which is the parity.

The construction exists, then, but does training find it? We train a `d2l.SeqLM` of two blocks and width 64, the depth Grazzi et al. (2025) use for this task, on random strings of 64 bits to output, at every step, the parity of the bits so far. We then test it on strings of 256 bits, which separates a model that has learned the rule from one that has only fit the lengths it was trained on. Four mixers compete: a GRU, a minGRU, `GatedDeltaNet`, and `GatedDeltaNetReflect`, which doubles the sigmoid of the write strength and is otherwise the same layer. If the argument above is right, the GRU and the layer with $\beta\_t \in (0, 2)$ should be correct at every position, including those beyond the training length, while the minGRU and the sigmoid delta rule should fail, and fall to the chance level of $0.5$ once the strings are longer than those they were trained on.

<a id="deltanet-state-tracking-1" name="deltanet-state-tracking-1"></a>

```python
class GatedDeltaNetReflect(d2l.GatedDeltaNet):
    """Gated DeltaNet with write strengths in (0, 2), so that the transition
    can reflect the memory along the key."""
    def memory(self, X, Q, K, V, log_a):
        beta = 2 * d2l.heads_to_batch(torch.sigmoid(self.W_beta(X)),
                                      self.num_heads).squeeze(-1)
        return chunked_delta_rule(Q, K, V, beta, log_a, self.chunk_size)

def running_parity(rng, batch_size, num_steps):
    """Random bits and, at every step, the parity of the bits so far."""
    X = rng.integers(0, 2, (batch_size, num_steps))
    return X, np.cumsum(X, 1) % 2

def train_parity(model, num_updates=1000):
    """Train on strings of 64 bits; return the accuracy on positions 1-64
    and on positions 65-256 of new strings of 256 bits."""
    rng = np.random.default_rng()
    model.to(d2l.try_gpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2,
                                  weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: (
        d2l.cosine_warmup(t, num_updates, num_updates // 10)))
    d2l.train_queries(model, lambda step: running_parity(rng, 128, 64),
                      num_updates, optimizer, scheduler)
    X, Y = running_parity(np.random.default_rng(1), 1024, 256)
    return (float(d2l.query_accuracy(model, X[:, :64], Y[:, :64])),
            float(d2l.query_accuracy(model, X, Y[:, 64:])))

d = 64  # Width; the delta rules have 4 heads of size 16
parity_mixers = {
    'GRU': lambda: d2l.Recurrent(d2l.init_lecun(
        nn.GRU(d, d, batch_first=True))),
    'minGRU': lambda: d2l.MinGRU(d, d),
    'Gated DeltaNet': lambda: d2l.GatedDeltaNet(
        d, 4, chunk_size=32, timescales=(256, 2048)),
    'Gated DeltaNet, 2σ': lambda: GatedDeltaNetReflect(
        d, 4, chunk_size=32, timescales=(256, 2048))}

def parity_model(mixer):  # Tokens and outputs: the bits 0 and 1
    return d2l.SeqLM(2, d, [mixer(), mixer()])  # Two blocks
```

We train two runs of each mixer and report the accuracy on positions 1–64, the lengths seen in training, and on positions 65–256:

<a id="deltanet-state-tracking-2" name="deltanet-state-tracking-2"></a>

```python
print(f'{"":24s}{"positions 1-64":>16s}{"65-256":>12s}')
for name, mixer in parity_mixers.items():
    (a, b), (c, e) = [train_parity(parity_model(mixer)) for _ in range(2)]
    print(f'{name:24s}{a:11.2f}/{c:.2f}{b:7.2f}/{e:.2f}')
```

The GRU is correct at every position in both runs, at the training lengths and beyond them. The minGRU and the sigmoid delta rule are not. On the first 64 positions they sit above chance, the minGRU a little above $0.5$ and Gated DeltaNet at about $0.75$ to $0.8$, but neither has learned the rule: beyond position 64 both answer at $0.50$, a coin toss. Doubling the write strength changes this. `GatedDeltaNetReflect` reaches $1.00$ on the training lengths and keeps that accuracy out to 256 bits. This is the typical outcome and not a lucky pair of runs: of some fifty further runs, all but one generalized in this way, and the exception still scored about $0.9$ beyond position 64. Linearity, then, is not the obstacle. What the linear recurrences gave up is an update that depends on the state, and whether a matrix memory can track a state anyway is decided by the range of its transition's eigenvalues. The minGRU has neither a negative eigenvalue nor a gate that sees its state. A second block does not supply the missing sign, and the model fails.

The reflection is delicate, though. A doubled sigmoid only approaches $\beta\_t = 2$, so every flip also shrinks the stored bit a little, and a run that stops short of 2 loses accuracy on long strings (Exercise [Parity](#ex_dn-parity)). Harder state tracking, such as following several cups through their swaps, needs more than one reflection per token.

### Memory as Regression <a id="memory-as-regression" name="memory-as-regression"></a>

Stepping back, every matrix memory in this chapter, as well as softmax attention, can be understood as fitting a regression predictor from keys $\mathbf{K}\_t \in \mathbb{R}^{t \times d\_k}$ to values $\mathbf{V}\_t \in \mathbb{R}^{t \times d\_v}$ on the fly as a sequence is read (Wang et al., 2025). The exact linear least-squares minimizer of $\sum\_{s \le t} \\|\mathbf{S}\mathbf{k}\_s - \mathbf{v}\_s\\|^2$ is:

$$
\mathbf{S}\_t^\star = \mathbf{V}\_t^\top \mathbf{K}\_t\\,
(\mathbf{K}\_t^\top \mathbf{K}\_t)^{-1},
$$

<p align="right">(12.7.6)</p>

<a id="eq_dn-least-squares" name="eq_dn-least-squares"></a>

where $(\mathbf{K}\_t^\top \mathbf{K}\_t)^{-1}$ is replaced by the pseudoinverse when $t \lt  d\_k$. Look at the two factors of [Eq. 12.7.6](#eq_dn-least-squares) ([Table: Memories as regressions on the pairs read so far](#tab_dn-regression)):

- **Linear attention** keeps only the first factor, the unnormalized cross-moment $\mathbf{V}\_t^\top \mathbf{K}\_t = \sum\_{s \le t} \mathbf{v}\_s \mathbf{k}\_s^\top$, omitting the Gram inverse $(\mathbf{K}\_t^\top \mathbf{K}\_t)^{-1}$ that decorrelates overlapping keys.
- **The delta rule** takes one online stochastic gradient step per token toward [Eq. 12.7.6](#eq_dn-least-squares), while **Gated DeltaNet** adds weight decay ($a\_t \lt  1$) before each step. Replacing the explicit gradient step by the proximal implicit step $\arg\min\_{\mathbf{S}} \frac{1}{2}\\|\mathbf{S} - \mathbf{S}\_{t-1}\\|^2 + \frac{\beta\_t}{2}\\|\mathbf{S}\mathbf{k}\_t - \mathbf{v}\_t\\|^2$ yields the normalized step size $\beta\_t / (1 + \beta\_t\\|\mathbf{k}\_t\\|^2)$ of Longhorn (Liu et al., 2024) (Exercise [The implicit step](#ex_dn-implicit)), while carrying $(\mathbf{K}\_t^\top \mathbf{K}\_t + \lambda\mathbf{I})^{-1}$ explicitly yields recursive least squares (Exercise [Recursive least squares](#ex_dn-rls)).
- **Softmax attention** performs *nonparametric* Nadaraya–Watson kernel regression ([Attention Pooling with Fixed Kernels](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-pooling)) at query time over all stored pairs, avoiding parametric compression at the cost of an $O(t)$ KV cache.

The exact fit can also be kept up to date one pair at a time. Each pair changes $\mathbf{K}\_t^\top \mathbf{K}\_t$ by the rank-one term $\mathbf{k}\_t\mathbf{k}\_t^\top$, so the Sherman–Morrison formula ([Block Matrices and Low-Rank Updates](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-block-matrices)) updates the inverse without a new matrix inversion. This is recursive least squares. It carries a second state of size $d\_k \times d\_k$ next to the memory (Exercise [Recursive least squares](#ex_dn-rls)).

Memories as regressions on the pairs read so far.

<a id="tab_dn-regression" name="tab_dn-regression"></a>

| Memory | What it fits | How | State |
| :-- | :-- | :-- | :-- |
| Softmax attention | kernel-weighted average of all values | at query time | all pairs |
| Linear attention | $\mathbf{V}^\top\mathbf{K}$, least squares without the key correction | one addition per pair | $d\_v \times d\_k$ |
| Gated linear attention | the same, weighted toward recent pairs | one addition per pair | $d\_v \times d\_k$ |
| Delta rule | least squares, approximately | one gradient step per pair | $d\_v \times d\_k$ |
| Gated DeltaNet | least squares with weight decay, approximately | one gradient step per pair | $d\_v \times d\_k$ |

In all these architectures, learning operates at two timescales: the *fast weights* of the state $\mathbf{S}\_t$ fit the key–value associations of the current context during the forward pass, while the *slow weights* of the network ($\mathbf{W}\_{qkv}, \mathbf{W}\_a, \mathbf{W}\_\beta, \ldots$) are trained across sequences by backpropagation to produce keys, values, queries, and step sizes that make that online fit effective. Even with an optimal write rule, however, a $d\_v \times d\_k$ matrix has finite rank and finite bit capacity; [Section 12.8](18_chapter_recurrent-modern-03-hybrid-architectures.md#sec_hybrids) measures that hard limit and shows how interleaving a small fraction of full attention layers lifts it.

### Summary <a id="summary-7" name="summary-7"></a>

Because additive matrix memories superpose every write to the same key, querying a rebound key returns the sum of its old and new values. The delta rule reads the current prediction $\mathbf{S}\_{t-1}\mathbf{k}\_t$ before writing and adds only the error correction $\beta\_t(\mathbf{v}\_t - \mathbf{S}\_{t-1}\mathbf{k}\_t)\mathbf{k}\_t^\top$—one online gradient descent step on $\frac{1}{2}\\|\mathbf{S}\mathbf{k}\_t - \mathbf{v}\_t\\|^2$ whose transition $\mathbf{I} - \beta\_t \mathbf{k}\_t \mathbf{k}\_t^\top$ selectively contracts the memory along $\mathbf{k}\_t$. While targeted erasure outperforms additive writes whenever keys are rebound or correlated, aggressive erasure ($\beta\_t = 1$) can erode earlier signals when many random keys overlap. `GatedDeltaNet` pairs an input-dependent write strength $\beta\_t$ with a scalar head decay $a\_t$ and evaluates the recurrence in parallel chunks via a lower-triangular solve (`delta_rule_writes`) and a chunk-level scan (`chunked_delta_rule`), reliably recovering rebound keys on associative recall.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. <a id="ex_dn-order" name="ex_dn-order"></a>**Order does not matter.** Show that the additive memory after a
   sequence of writes does not depend on the order of the writes. Conclude
   that no read rule, however clever, can recover the latest of $R$ values
   written under one key from an additive memory alone, and compute the
   recall that the best rule achieves when the $R$ values are distinct.
   How does the measured recall after eight writes change when the codebook
   grows from 32 to 1,024 values, and why?

1. <a id="ex_dn-decay" name="ex_dn-decay"></a>[code] **Decay instead of correction.** Give the additive write of
   `overwrite_recall` a constant decay, $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. For $R = 2, 4, 8$, find the largest decay $a$ at which the latest
       value is recalled at least 95% of the time. Why does the answer
       depend on how many writes separate two writes of the same key, and
       why does a smaller decay never hurt in this test?
    1. Now replace the orthonormal keys by 16 random unit keys in width 64.
       Rewrite 8 of them $R$ times as before, write the other 8 once at the
       start, and measure the recall of both kinds of key at the end. Which
       write rule serves both kinds of key?

1. <a id="ex_dn-implicit" name="ex_dn-implicit"></a>**The implicit step.** Show that the minimizer of
   $\tfrac{1}{2}\\|\mathbf{S} - \mathbf{S}\_{t-1}\\|^2 +
   \tfrac{\beta}{2}\\|\mathbf{S}\mathbf{k} - \mathbf{v}\\|^2$ is
   $\mathbf{S}\_{t-1} - \frac{\beta}{1 + \beta\\|\mathbf{k}\\|^2}
   (\mathbf{S}\_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$. (Hint: set
   the gradient to zero and multiply the result by $\mathbf{k}$ to find
   $\mathbf{S}\mathbf{k}$ first.) Give the eigenvalues of its transition,
   and show that the step recalls the new pair exactly only in the limit
   $\beta \to \infty$.

1. <a id="ex_dn-rls" name="ex_dn-rls"></a>[code] **Recursive least squares.** A regularized least-squares fit,
   which approaches [Eq. 12.7.6](#eq_dn-least-squares) as $\lambda \to 0$, can be
   updated one pair at a time if the memory also keeps $\mathbf{P}\_t =
   (\mathbf{K}\_t^\top \mathbf{K}\_t + \lambda\mathbf{I})^{-1}$.
    1. Use the Sherman–Morrison formula of
       [Block Matrices and Low-Rank Updates](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-block-matrices) to derive the updates of
       $\mathbf{P}\_t$ and $\mathbf{S}\_t$ after one new pair, and show that
       the update of $\mathbf{S}\_t$ is a delta rule that writes along
       $\mathbf{P}\_t\mathbf{k}\_t$ instead of $\mathbf{k}\_t$. How many
       numbers does the state now hold, against $d\_v d\_k$ for the delta
       rule?
    1. Implement it and compare it with the delta rule on the overwrite
       test. Why does recursive least squares, the best fit of all pairs,
       recall the latest value poorly? What would fix it?

1. <a id="ex_dn-parity" name="ex_dn-parity"></a>[code] **Parity.** ● The write strength of `GatedDeltaNet` is a sigmoid,
   so the eigenvalue $1 - \beta\_t$ of its transition along the key lies in
   $(0, 1)$. With $2\sigma(\cdot)$ in place of $\sigma(\cdot)$ it lies in
   $(-1, 1)$.
    1. Even then, a trained layer can only approach $\beta\_t = 2$. In the
       parity construction of [State Tracking](#subsec_dn-state-tracking), write
       $\beta = 2 - \epsilon$ on every counted token, and show that after
       $n$ counted tokens the read is
       $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$. How fast does the
       difference between the reads after an odd and after an even count
       shrink? For $\epsilon = 0.01$, after how many counted tokens is it
       below 1% of $\\|\mathbf{v}\\|$, and what does that mean for a readout
       with finite precision?
    1. [State Tracking](#subsec_dn-state-tracking) tested its models at four times
       the training length. Train `Gated DeltaNet, 2σ` again and test it on
       strings of 1,024 and of 4,096 bits. At what length does the accuracy
       begin to fall, and is that length consistent with your answer to the
       first part?

1. <a id="ex_dn-rebinding" name="ex_dn-rebinding"></a>[code] **Other routes to rebinding.** The rebinding experiment fixed
   three choices so that only the write rule could correct a value. Relax
   them one at a time and explain each result.
    1. Switch off the decay of gated linear attention by overriding its
       method `decays` (it returns $\log a\_t$) to return zeros of the same
       shape, so that every $a\_t = 1$, and train again. How does its recall
       change on rewritten keys and on keys written once?
    1. Restore the decay and let each rewrite come at any later position
       (`gap=None` in `task`). Does the gap between the two layers shrink?
       Explain with the ages of the two values.
    1. Train both layers with two blocks instead of one. How can two
       additive layers together correct a value?

[Discussions](https://d2l.discourse.group/t/36784)

