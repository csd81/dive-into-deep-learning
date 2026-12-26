# State Space Models — Part 1 of 3

Part 1 of 3 of [State Space Models](18_chapter_recurrent-modern.md).

## Gated Recurrent Networks <a id="sec_lstm" name="sec_lstm"></a>

The plain recurrent network of [An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch) generates recognizable words and punctuation, yet its grammar unravels over more than a few words. Consider predicting the verb after *"the keys to the cabinet in the hall"*: choosing *"are"* rather than *"is"* requires remembering that *"keys"*, 30 characters back, is plural. Because a plain RNN overwrites its entire state at every step through the same recurrent matrix and $\tanh$ nonlinearity, both the forward signal and the backward gradient decay rapidly over tens of steps. How can a recurrent network hold what it has read across hundreds of steps?

The solution introduced in the late 1990s is to let the network decide, unit by unit and step by step, what fraction of its state to keep via a *gate*: a vector of values in $(0, 1)$ computed from the current input and previous state. A unit whose gate stays near $1$ passes both its stored content and the backward gradient across the step essentially unchanged. Below we build the two classic gated architectures, the long short-term memory (LSTM) and the gated recurrent unit (GRU), and evaluate them on synthetic delayed recall and on the byte-level WikiText-103 benchmark of [Chapter 11](17_chapter_transformers.md#chap_transformers). While gates solve long-range retention, their dependence on the previous state still forces sequential step-by-step training; [Section 12.3](#sec_linear-recurrence) removes that bottleneck.

Throughout this chapter we write equations for a single sequence using column vectors, while the code processes minibatches of sequences with row vectors.

<a id="lstm-gated-recurrent-networks" name="lstm-gated-recurrent-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Gates <a id="gates" name="gates"></a>

#### Vanishing Gradients <a id="vanishing-gradients" name="vanishing-gradients"></a>

Recall from [Vanishing and Exploding Gradients](13_chapter_recurrent-neural-networks.md#subsec_bptt_analysis) how gradients propagate through a plain RNN with hidden state $\mathbf{h}\_t \in \mathbb{R}^d$:

$$\mathbf{h}\_t = \tanh(\mathbf{W}\_\textrm{hh} \mathbf{h}\_{t-1} +
\mathbf{W}\_\textrm{xh} \mathbf{x}\_t + \mathbf{b}\_\textrm{h}).$$

A perturbation to $\mathbf{h}\_{t-k}$ reaches $\mathbf{h}\_t$ multiplied by a chain of $k$ step Jacobians $\mathbf{J}\_s = \textrm{diag}(1 - \mathbf{h}\_s^2)\\,\mathbf{W}\_\textrm{hh}$:

$$
\frac{\partial \mathbf{h}\_t}{\partial \mathbf{h}\_{t-k}} = \mathbf{J}\_t
\mathbf{J}\_{t-1} \cdots \mathbf{J}\_{t-k+1}.
$$

<p align="right">(12.1.1)</p>

<a id="eq_lstm-jacobian-product" name="eq_lstm-jacobian-product"></a>

For a single scalar unit, each factor is $w(1 - h\_s^2)$ of magnitude at most $|w|$. When $|w| \lt  1$, the product shrinks at least as fast as $|w|^k$ (at $w = 0.9$, to about $4\\%$ over 30 steps and $\le 0.003\\%$ over 100 steps).

For a matrix $\mathbf{W}\_\textrm{hh}$, if its largest singular value is below $1$, every factor contracts every vector and the product must vanish. Over many steps, matrix powers scale as $\rho^k$, where the *spectral radius* $\rho$ (the largest eigenvalue magnitude) satisfies $\rho \le \\|\mathbf{W}\_\textrm{hh}\\|\_2$. If $\rho \approx 1$ and the state remains small so $\tanh$ is nearly linear, components along the leading eigenvectors can survive for many steps—a borderline regime we will observe in our experiments below. Away from $\rho \approx 1$, gradients either explode (which gradient clipping can cap) or vanish (which no post-hoc rescaling can recover).

#### An Additive Memory <a id="an-additive-memory" name="an-additive-memory"></a>

The simplest recurrence with unit Jacobian is a pure running sum, $c\_t = c\_{t-1} + x\_t$, for which $\partial c\_t / \partial c\_{t-k} = 1$ at every lag $k$. However, an unweighted sum never forgets: every past input remains superposed with equal weight, and the state's variance grows with sequence length.

#### Gates as Learned Decay <a id="gates-as-learned-decay" name="gates-as-learned-decay"></a>

To retain relevant inputs while discarding irrelevant ones, we let the network choose at each step a retention fraction $f\_t \in (0, 1)$ and an input fraction $i\_t \in (0, 1)$ multiplying new candidate content $\tilde{c}\_t$:

$$c\_t = f\_t\\, c\_{t-1} + i\_t\\, \tilde{c}\_t.$$

<p align="right">(12.1.2)</p>

<a id="eq_lstm-gated-sum" name="eq_lstm-gated-sum"></a>

Along the direct memory path, the $k$-step derivative is the product of the kept fractions, $\partial c\_t / \partial c\_{t-k} = \prod\_{s=t-k+1}^t f\_s$. At a constant keep fraction $f$, a stored value decays as $f^k$ with a *half-life* of $\ln 2 / \ln(1/f)$ steps: roughly 7 steps at $f = 0.9$, 69 at $f = 0.99$, and 693 at $f = 0.999$. Setting $f\_t \to 1$ preserves a value and its gradient indefinitely; setting $f\_t \to 0$ flushes the cell in a single step.

In a layer of width $d$, the memory becomes a vector $\mathbf{c}\_t \in \mathbb{R}^d$ accompanied by an exposed hidden state $\mathbf{h}\_t \in \mathbb{R}^d$. Each *gate* computes a vector in $(0, 1)^d$ via a sigmoid layer reading the current input $\mathbf{x}\_t$ and previous output $\mathbf{h}\_{t-1}$:

$$
\mathbf{f}\_t = \sigma(\mathbf{W}\_\textrm{xf} \mathbf{x}\_t +
\mathbf{W}\_\textrm{hf} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{f}).
$$

<p align="right">(12.1.3)</p>

<a id="eq_gate" name="eq_gate"></a>

Unlike a plain RNN, which multiplies the entire state by a dense matrix $\mathbf{W}\_\textrm{hh}$ and applies $\tanh$ at every step, the gated memory updates each coordinate by elementwise multiplication with its own learned factor $f\_{t,j} \in (0, 1)$. Because $f\_{t,j} \le 1$, gradients along the direct memory path cannot explode, and holding $f\_{t,j}$ near $1$ prevents them from vanishing.

Two practical details remain. First, while $f\_t \approx 1$, repeated writes can still cause the stored value $c\_t$ to grow, so the LSTM applies a $\tanh$ when reading $\mathbf{c}\_t$ out to $\mathbf{h}\_t$. Second, under zero bias initialization, sigmoid gates start near $\sigma(0) = 1/2$ (a half-life of a single step), so a gated network can represent long memories but does not start with them by default.

### Long Short-Term Memory <a id="long-short-term-memory" name="long-short-term-memory"></a>

#### The Memory Cell <a id="the-memory-cell" name="the-memory-cell"></a>

The *long short-term memory* (LSTM) of Hochreiter & Schmidhuber (1997), augmented with the forget gate of Gers et al. (2000), builds a recurrent layer around [Eq. 12.1.2](#eq_lstm-gated-sum). It maintains two vectors of width $d$: an internal *memory cell* $\mathbf{c}\_t$ evolved purely by elementwise gating and addition, and an exposed *hidden state* $\mathbf{h}\_t$ that provides a gated, squashed view of $\mathbf{c}\_t$ to subsequent layers and to the next step's gates.

Three sigmoid gates, the *input gate* $\mathbf{i}\_t$, *forget gate* $\mathbf{f}\_t$, and *output gate* $\mathbf{o}\_t$, control access to the cell:

$$
\begin{aligned}
\mathbf{i}\_t &= \sigma(\mathbf{W}\_\textrm{xi} \mathbf{x}\_t + \mathbf{W}\_\textrm{hi} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{i}),\\
\mathbf{f}\_t &= \sigma(\mathbf{W}\_\textrm{xf} \mathbf{x}\_t + \mathbf{W}\_\textrm{hf} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{f}),\\
\mathbf{o}\_t &= \sigma(\mathbf{W}\_\textrm{xo} \mathbf{x}\_t + \mathbf{W}\_\textrm{ho} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{o}).
\end{aligned}
$$

<p align="right">(12.1.4)</p>

<a id="lstm_gates" name="lstm_gates"></a>

A fourth projection with $\tanh$ activation proposes the candidate *input node* $\tilde{\mathbf{c}}\_t = \tanh(\mathbf{W}\_\textrm{xc} \mathbf{x}\_t + \mathbf{W}\_\textrm{hc} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{c})$. The cell and hidden state then update via elementwise multiplication ($\odot$):

$$
\mathbf{c}\_t = \mathbf{f}\_t \odot \mathbf{c}\_{t-1} + \mathbf{i}\_t \odot
\tilde{\mathbf{c}}\_t, \qquad \mathbf{h}\_t = \mathbf{o}\_t \odot
\tanh(\mathbf{c}\_t).
$$

<p align="right">(12.1.5)</p>

<a id="lstm_update" name="lstm_update"></a>

Separating $\mathbf{c}\_t$ from $\mathbf{h}\_t$ lets a unit hold information silently until it is needed: for instance, if $c\_{t-1} = 0.8$ with $f\_t = 0.95$, $i\_t = 0.1$, $\tilde{c}\_t = -0.5$, and $o\_t = 0.2$, the cell stays at $c\_t = 0.71$ while exposing only $h\_t = 0.2\tanh(0.71) = 0.12$ (Figure: The LSTM memory cell).

![The LSTM memory cell. The previous output $\mathbf{h}\_{t-1}$ and the input $\mathbf{x}\_t$ feed four layers: three sigmoid gates and a $\tanh$ input node. The cell $\mathbf{c}\_t$ is updated additively, scaled by the forget gate, and the output gate controls what the rest of the network sees.](img/mdl-modernrnn-lstm-cell.svg)

<a id="fig_lstm_cell" name="fig_lstm_cell"></a>

With the gates treated as fixed, the direct cell-to-cell Jacobian $\partial \mathbf{c}\_t / \partial \mathbf{c}\_{t-1}$ is simply $\textrm{diag}(\mathbf{f}\_t)$ (the top rail in Figure: The LSTM memory cell). The full derivative also includes indirect terms through $\mathbf{h}\_{t-1}$ and the gates, but the cell rail provides an unattenuated highway whenever $\mathbf{f}\_t$ stays near $1$.

#### Implementation <a id="implementation" name="implementation"></a>

Because $\mathbf{i}\_t$, $\mathbf{f}\_t$, $\tilde{\mathbf{c}}\_t$, and $\mathbf{o}\_t$ all read $(\mathbf{x}\_t, \mathbf{h}\_{t-1})$, we stack their weights into two matrices $\mathbf{W}\_\textrm{x} \in \mathbb{R}^{d\_\textrm{in} \times 4d}$ and $\mathbf{W}\_\textrm{h} \in \mathbb{R}^{d \times 4d}$, compute a single matrix multiplication per input, and split the result into four chunks.

<a id="lstm-implementation-1" name="lstm-implementation-1"></a>

```python
class LSTMScratch(nn.Module):
    """An LSTM layer computed one time step at a time."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.num_hiddens = num_hiddens
        # Weights of i, f, c_tilde, and o, stacked along the last axis, with
        # variance 1 / fan-in
        self.W_x = nn.Parameter(torch.randn(num_inputs, 4 * num_hiddens)
                                / math.sqrt(num_inputs))
        self.W_h = nn.Parameter(torch.randn(num_hiddens, 4 * num_hiddens)
                                / math.sqrt(num_hiddens))
        self.b = nn.Parameter(torch.zeros(4 * num_hiddens))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        h = c = torch.zeros(X.shape[0], self.num_hiddens, device=X.device)
        outputs = []
        for x in X.unbind(1):  # One time step at a time
            i, f, c_tilde, o = (x @ self.W_x + h @ self.W_h + self.b).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(c_tilde)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs, 1)  # (batch_size, num_steps, num_hiddens)
```

To verify that `LSTMScratch` computes the exact same recurrence as the framework's LSTM layer, we copy the library weights into our class and compare outputs on a random batch.

The library layer is the fused `nn.LSTM`.

<a id="lstm-implementation-2" name="lstm-implementation-2"></a>

```python
lstm = nn.LSTM(16, 32, batch_first=True)  # Stacks its weights as i, f, c~, o
cell = LSTMScratch(16, 32)
with torch.no_grad():
    cell.W_x.copy_(lstm.weight_ih_l0.T)
    cell.W_h.copy_(lstm.weight_hh_l0.T)
    cell.b.copy_(lstm.bias_ih_l0 + lstm.bias_hh_l0)
X = torch.randn(4, 9, 16)  # (batch_size, num_steps, num_inputs)
print(f'max difference: {(cell(X) - lstm(X)[0]).abs().max():.1e}')
```

The outputs agree to float32 rounding error ($\sim 10^{-7}$), so we use the faster fused library layers from here on.

### Gated Recurrent Units <a id="sec_gru" name="sec_gru"></a>

Does a gated layer really need two state vectors and three gates? The *gated recurrent unit* (GRU) of Cho et al. (2014) merges the cell and hidden state into a single vector $\mathbf{h}\_t$ controlled by just two gates (a *reset gate* $\mathbf{r}\_t$ and an *update gate* $\mathbf{z}\_t$) while matching the LSTM on many sequence tasks (Chung et al., 2014):

$$
\mathbf{r}\_t = \sigma(\mathbf{W}\_\textrm{xr} \mathbf{x}\_t +
\mathbf{W}\_\textrm{hr} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{r}), \qquad
\mathbf{z}\_t = \sigma(\mathbf{W}\_\textrm{xz} \mathbf{x}\_t +
\mathbf{W}\_\textrm{hz} \mathbf{h}\_{t-1} + \mathbf{b}\_\textrm{z}).
$$

<p align="right">(12.1.6)</p>

<a id="gru_gates" name="gru_gates"></a>

The reset gate filters how much of $\mathbf{h}\_{t-1}$ enters the proposed *candidate state*:

$$
\tilde{\mathbf{h}}\_t = \tanh\big(\mathbf{W}\_\textrm{xh} \mathbf{x}\_t +
\mathbf{W}\_\textrm{hh} (\mathbf{r}\_t \odot \mathbf{h}\_{t-1}) +
\mathbf{b}\_\textrm{h}\big).
$$

<p align="right">(12.1.7)</p>

<a id="gru_tilde_H" name="gru_tilde_H"></a>

The update gate $\mathbf{z}\_t$ then interpolates convexly between the old state and the candidate:

$$
\mathbf{h}\_t = \mathbf{z}\_t \odot \mathbf{h}\_{t-1} + (1 - \mathbf{z}\_t)
\odot \tilde{\mathbf{h}}\_t.
$$

<p align="right">(12.1.8)</p>

<a id="gru_H" name="gru_H"></a>

Equation [Eq. 12.1.8](#gru_H) is the gated sum [Eq. 12.1.2](#eq_lstm-gated-sum) with coupled forget and input gates ($f\_t = z\_t, i\_t = 1 - z\_t$). Because each coordinate convexly blends two values in $[-1, 1]$, $\mathbf{h}\_t$ stays bounded in $[-1, 1]$ without an extra output $\tanh$ (Figure: The GRU cell), and a GRU layer requires $6d^2$ recurrent/input weights compared to an LSTM's $8d^2$. (Fused library GRUs apply $\mathbf{r}\_t$ *after* multiplying by $\mathbf{W}\_\textrm{hh}$ so all recurrent matrix products can be batched into one call; see the exercises.)

![The GRU cell. The reset gate filters the previous state inside the candidate $\tilde{\mathbf{h}}\_t$; the update gate blends the old state and the candidate.](img/mdl-modernrnn-gru-cell.svg)

<a id="fig_gru_cell" name="fig_gru_cell"></a>

### Training Gated Networks <a id="sec_gated-training" name="sec_gated-training"></a>

#### Delayed Recall <a id="subsec_delayed-recall" name="subsec_delayed-recall"></a>

The gated equations *allow* memories lasting hundreds of steps, but does gradient descent actually find them? We test retention directly on a synthetic *delayed recall* task: a sequence begins with one of 8 target symbols (0–7), followed by $T - 1$ random filler tokens drawn from 8 other symbols (8–15), and at step $T$ the model must classify the initial symbol (chance accuracy $1/8 = 0.125$).

<a id="lstm-delayed-recall-1" name="lstm-delayed-recall-1"></a>

```python
def delayed_recall(rng, batch_size, num_steps, num_symbols=8,  #@save
                   blank_fillers=False):
    """A symbol, then num_steps - 1 fillers; the target is the symbol."""
    Y = rng.integers(0, num_symbols, (batch_size, 1))  # One query, at the end
    X = rng.integers(num_symbols, 2 * num_symbols, (batch_size, num_steps))
    if blank_fillers:  # The same filler token at every step
        X[:] = num_symbols
    X[:, :1] = Y
    return X, Y

X, Y = delayed_recall(np.random.default_rng(0), 2, 6)
print(X, Y)
```

Our evaluation model (`RecallModel`) embeds tokens into 32 dimensions, runs a single recurrent layer of width 64, and applies a linear classifier at the final step. Throughout this chapter, we initialize all linear, convolutional, and recurrent weight matrices with LeCun normal initialization (variance $1 / n\_\textrm{in}$) and zero biases ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)).

`init_lecun` applies LeCun normal weights and zero biases across linear, convolutional, and recurrent modules, and `Recurrent` wraps PyTorch recurrent modules to return only the output sequence tensor.

<a id="lstm-delayed-recall-6" name="lstm-delayed-recall-6"></a>

```python
def init_lecun(module):  #@save
    """LeCun normal weights and zero biases for all linear, convolutional,
    and recurrent layers."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            fan_in = layer.weight[0].numel()  # Inputs of one output unit
            nn.init.normal_(layer.weight, std=fan_in ** -0.5)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.RNNBase):  # Input and recurrent matrices
            for name, param in layer.named_parameters():
                if name.startswith('weight'):
                    nn.init.normal_(param, std=param.shape[1] ** -0.5)
                else:
                    nn.init.zeros_(param)
    return module

class Recurrent(nn.Module):  #@save
    """A batch-first recurrent layer that returns only its outputs."""
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, X):
        return self.rnn(X)[0]
```

We compare six recurrent configurations in three pairs:

1. **Plain RNNs:** one with LeCun normal recurrent weights ($\sigma = 1/\sqrt{64} = 1/8$) and a control with uniform weights on $[-1/8, 1/8]$ (variance $1/3$ of LeCun normal).
2. **Default LSTM and GRU:** zero gate biases, so all gates start near $\sigma(0) = 1/2$ (half-life 1 step).
3. **Keep-gate LSTM and GRU (`init_keep_gate`):** the LSTM forget-gate bias and GRU update-gate bias are initialized to $+5$ ($\sigma(5) = 0.993$, half-life $\approx 100$ steps), and the LSTM input-gate bias is set to $-5$ ($\sigma(-5) = 1 - \sigma(5) = 0.007$). Pairing $b\_\textrm{i} = -b\_\textrm{f}$ bounds the LSTM cell magnitude by $\sigma(-5)/(1 - \sigma(5)) = 1$ across long filler runs so the output $\tanh$ never saturates, matching the GRU's built-in $1 - \mathbf{z}\_t$ coupling (see Jozefowicz et al. (2015) and the *chrono initialization* of Tallec & Ollivier (2018)).

The uniform control matches PyTorch's default `nn.RNN` initialization.

<a id="lstm-delayed-recall-2" name="lstm-delayed-recall-2"></a>

```python
class RecallModel(nn.Module):  #@save
    """Embedding, a sequence layer, and a classifier at every position."""
    def __init__(self, layer, num_hiddens, vocab_size=16, num_inputs=32,
                 num_outputs=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, num_inputs)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)
        self.layer = layer
        self.head = init_lecun(nn.Linear(num_hiddens, num_outputs))

    def forward(self, X):  # Logits, (batch_size, num_steps, num_outputs)
        return self.head(self.layer(self.embedding(X)))

def init_keep_gate(rnn, bias=5.0):
    """Start an LSTM's forget gate, or a GRU's update gate, near one."""
    h = rnn.hidden_size
    with torch.no_grad():
        rnn.bias_ih_l0.zero_()  # Independent of the earlier initialization
        rnn.bias_hh_l0.zero_()
        rnn.bias_ih_l0[h:2 * h] = bias  # LSTM: i, f, c~, o; GRU: r, z, n
        if isinstance(rnn, nn.LSTM):
            rnn.bias_ih_l0[:h] = -bias  # Input gate near zero
    return rnn
```

Notice what simple arithmetic predicts for the default zero-bias gated networks: when every gate starts at $1/2$, the direct path between step $1$ and step $T$ is attenuated by $2^{-(T-1)}$ in both directions—roughly $10^{-6}$ at $T = 20$ (still resolvable in float32) but $10^{-15}$ at $T = 50$. The state at step $T$ adds the symbol's contribution to the $O(1)$ contributions of recent steps, so anything below float32's $\sim 10^{-7}$ relative precision is rounded away before the readout sees it, and the gradient that returns to the symbol's embedding is just as small. We therefore expect default LSTM/GRU to succeed at $T = 20$ and fail by $T = 50$, while the keep-gate variants should succeed across all delays up to $T = 200$.

We save the training helpers `train_queries`, `query_accuracy`, and `train_delayed_recall` for reuse across all synthetic recall tasks in this chapter.

<a id="lstm-delayed-recall-4" name="lstm-delayed-recall-4"></a>

```python
def train_queries(model, batch, num_steps, optimizer,  #@save
                  scheduler=None):
    """Train on fresh batches; the queries are the last Y.shape[1] steps."""
    device = next(model.parameters()).device
    for step in range(num_steps):
        X, Y = (torch.as_tensor(A, device=device) for A in batch(step))
        logits = model(X)[:, -Y.shape[1]:]  # Predictions at the queries
        loss = F.cross_entropy(logits.flatten(0, 1), Y.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

def query_accuracy(model, X, Y):  #@save
    """Fraction of queries answered correctly."""
    device = next(model.parameters()).device
    X, Y = (torch.as_tensor(A, device=device) for A in (X, Y))
    with torch.inference_mode():
        return (model(X)[:, -Y.shape[1]:].argmax(-1) == Y).float().mean()

def train_delayed_recall(model, num_steps, blank_fillers=False):  #@save
    """Train with Adam at rate 0.003 on 1,500 fresh batches of 128 sequences
    of delayed recall; return the accuracy on 2,048 new sequences."""
    task = lambda rng, n: delayed_recall(rng, n, num_steps,
                                         blank_fillers=blank_fillers)
    rng = np.random.default_rng(0)
    model.to(d2l.try_gpu())
    train_queries(model, lambda step: task(rng, 128), 1500,
                  torch.optim.Adam(model.parameters(), lr=3e-3))
    return float(query_accuracy(model, *task(np.random.default_rng(1), 2048)))
```

Before training, let us also check the spectral radius and largest singular value of the two $64 \times 64$ plain RNN initializations:

<a id="lstm-delayed-recall-8" name="lstm-delayed-recall-8"></a>

```python
rng, n = np.random.default_rng(0), 64  # n hidden units
for name, W in (('LeCun normal', rng.normal(0, n ** -0.5, (n, n))),
                ('default scale', rng.uniform(-n ** -0.5, n ** -0.5, (n, n)))):
    print(f'{name:>13}: spectral radius {np.abs(np.linalg.eigvals(W)).max():.2f},'
          f' largest singular value {np.linalg.norm(W, 2):.2f}')
```

The LeCun normal matrix has spectral radius $1.02$ (sitting right at the $\rho \approx 1$ borderline where leading eigenmodes neither vanish nor explode when states are small), whereas the uniform default-scale matrix has spectral radius $0.62$ (shrinking states by $\sim 0.6$ per step). Now we train two seeds of all six models across delays $T \in \\{20, 50, 100, 200\\}$.

<a id="lstm-delayed-recall-5" name="lstm-delayed-recall-5"></a>

```python
def recurrent(layer, keep_gate=False):
    """A batch-first layer, 32 inputs to 64 hidden units, LeCun-initialized."""
    layer = init_lecun(layer(32, 64, batch_first=True))
    return init_keep_gate(layer) if keep_gate else layer

def rnn_default_scale():  # The recurrent matrix as nn.RNN draws it
    rnn = recurrent(nn.RNN)
    nn.init.uniform_(rnn.weight_hh_l0, -64 ** -0.5, 64 ** -0.5)
    return rnn

layers = {'RNN': lambda: recurrent(nn.RNN),
          'RNN, default scale': rnn_default_scale,
          'LSTM': lambda: recurrent(nn.LSTM), 'GRU': lambda: recurrent(nn.GRU),
          'LSTM, keep gate': lambda: recurrent(nn.LSTM, keep_gate=True),
          'GRU, keep gate': lambda: recurrent(nn.GRU, keep_gate=True)}
delays = [20, 50, 100, 200]
print(' ' * 18, ' '.join(f'{T:>9d}' for T in delays))
for name, layer in layers.items():
    runs = [[train_delayed_recall(RecallModel(Recurrent(layer()), 64), T)
             for _ in range(2)] for T in delays]
    print(f'{name:18s}', ' '.join(f'{a:.2f}/{b:.2f}' for a, b in runs))
```

The results confirm the analysis for the GRU and for every delay $T \ge 50$, and they correct it for the LSTM:

- **Default vs. keep-gate LSTM and GRU:** With zero gate biases, the GRU succeeds at $T = 20$ and both cells collapse to chance ($0.12$) at $T \ge 50$. The default LSTM, however, is already unreliable at $T = 20$, where the arithmetic predicted success. That estimate counted only the forget gates. We did not isolate the cause, but the likely one is that the LSTM's symbol must also enter the cell through a half-open input gate and leave it through a half-open output gate and a $\tanh$, which puts $T = 20$ at the edge of what training can recover. With `init_keep_gate`, both achieve $1.00$ accuracy across every run at every delay up to $T = 200$.
- **Borderline vs. contracting plain RNN:** Because the LeCun normal RNN starts with spectral radius $\rho \approx 1$, some seeds carry the symbol surprisingly far (even to $T = 100$), though unreliably across seeds, whereas the $\rho \approx 0.62$ default-scale RNN is hit-or-miss up to $T = 50$ and fails on every seed from $T = 100$ onward. Gates with well-initialized biases turn hit-or-miss spectral retention into dependable, per-unit memory control.

#### Gated Networks on Text <a id="subsec_deep-rnn" name="subsec_deep-rnn"></a>

In [Comparing Against a Matched Recurrent Baseline](17_chapter_transformers-01-the-transformer-block.md#subsec_gpt-rnn-baseline), a single wide plain RNN fell behind a multi-block GPT after the first few bytes of context and never caught up. To compare sequence mixers on equal footing, without confounding recurrence against residual depth and positionwise MLPs, we place every mixer in this chapter inside the same pre-norm residual backbone (`SeqLM`), matching [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block): token embedding, a stack of blocks each applying `H = H + mixer(norm(H))` followed by a two-layer GELU MLP `H = H + mlp(H)`, and a final layer norm and linear output head (Figure: The shared backbone `SeqLM`).

![The shared backbone `SeqLM`. A block adds the output of a mixer, and then of an MLP, to the residual stream, each after its own layer normalization. Only the mixer changes from one model of this chapter to the next; the language models stack $L = 4$ blocks.](img/mdl-modernrnn-seqlm-backbone.svg)

<a id="fig_seqlm_backbone" name="fig_seqlm_backbone"></a>

<a id="lstm-deep-recurrent-networks-1" name="lstm-deep-recurrent-networks-1"></a>

```python
class SeqLM(nn.Module):  #@save
    """A language model of residual blocks: a sequence mixer, then an MLP."""
    def __init__(self, vocab_size, num_hiddens, mixers):
        super().__init__()
        d = num_hiddens
        self.embedding = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.embedding.weight, std=d ** -0.5)  # Unit length
        self.mixers = nn.ModuleList(mixers)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in mixers])
        self.mlps = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
            nn.Linear(4 * d, d)) for _ in mixers])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        for module in (self.mlps, self.head):  # Mixers initialize themselves
            init_lecun(module)

    def forward(self, X):
        H = self.embedding(X)  # (batch_size, num_steps, num_hiddens)
        for norm, mixer, mlp in zip(self.norms, self.mixers, self.mlps):
            H = H + mixer(norm(H))
            H = H + mlp(H)
        return self.head(self.norm(H))  # (batch_size, num_steps, vocab_size)
```

Our attention baseline within `SeqLM` is `AttentionMixer`, which wraps causal multi-head attention with RoPE ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt), [Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information)), LeCun normal initialization, and an optional depthwise causal convolution over $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ (used later in [Section 12.8](18_chapter_recurrent-modern-03-hybrid-architectures.md#sec_hybrids)).

<a id="lstm-gated-networks-on-text-1" name="lstm-gated-networks-on-text-1"></a>

```python
class AttentionMixer(d2l.CausalAttention):  #@save
    """Causal multi-head attention, with rotary positions unless rope is
    False, as a sequence mixer; with conv_width, a causal convolution per
    channel first mixes each query, key, and value with those of the
    previous steps."""
    def __init__(self, num_hiddens, num_heads, conv_width=None, rope=True):
        super().__init__(num_hiddens, num_heads, rope=rope)
        d = 3 * num_hiddens  # Channels of q, k, and v; one filter each
        self.conv = None if conv_width is None else nn.Conv1d(
            d, d, conv_width, groups=d, padding=conv_width - 1)
        init_lecun(self)  # Like every mixer of the chapter

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        QKV = self.W_qkv(X)
        if self.conv is not None:  # Causal: drop the last conv_width - 1 steps
            QKV = self.conv(QKV.mT)[..., :T].mT
        q, k, v = (u.reshape(B, T, self.num_heads, -1).transpose(1, 2)
                   for u in QKV.chunk(3, -1))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v  # Each (batch_size, num_heads, num_steps, head width)
```

We also save three evaluation helpers used across the chapter. First, `loss_by_position` computes the mean validation cross-entropy in nats at each position of the context window:

<a id="lstm-gated-networks-on-text-2" name="lstm-gated-networks-on-text-2"></a>

```python
@torch.inference_mode()  #@save
def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    device = next(model.parameters()).device
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        logits = model(X.to(device))  # (batch, T, V)
        total += F.cross_entropy(logits.transpose(1, 2), Y.to(device),
                                 reduction='none').sum(0)
        count += len(X)
    return (total / count).tolist()
```

Next, `train_text` trains a model for 1,000 steps of AdamW (100-step warmup to $2 \times 10^{-3}$ followed by cosine decay), and `text_table` runs two seeds per configuration to report parameter count, overall and position-band (`0-15`, `16-63`, `64-127`) validation losses, and milliseconds per step:

<a id="lstm-gated-networks-on-text-3" name="lstm-gated-networks-on-text-3"></a>

```python
def train_text(model, data, lr=2e-3, num_steps=1000):  #@save
    """Train a language model with LMOptimizer; return its validation loss
    in nats at each position and its milliseconds per training step."""
    optimizer = d2l.LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=100)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return loss_by_position(model, data), 1000 * bench.time / 50

def text_table(make_model, arms, data, num_runs=2, num_steps=1000):  #@save
    """Train num_runs fresh models make_model(*args) for each arm (a name
    and its args) for num_steps steps; print the parameters, the validation loss of every run,
    its losses at early, middle, and late positions of the window, and the
    milliseconds per step. Return the trained models of each arm."""
    T = data.num_steps
    bands = [(0, T // 8), (T // 8, T // 2), (T // 2, T)]
    width = max(len(name) for name in arms)
    header = ['validation'] + [f'{a}-{b - 1}' for a, b in bands]
    print(' ' * (width + 12), *(f'{h:>11}' for h in header), '  ms/step')
    trained = {}
    for name, args in arms.items():
        models = [make_model(*args) for _ in range(num_runs)]
        runs = [train_text(model, data, num_steps=num_steps)  # (losses, ms)
                for model in models]
        columns = [[np.mean(loss) for loss, _ in runs]] + [
            [np.mean(loss[a:b]) for loss, _ in runs] for a, b in bands]
        print(f'{name:{width}s} {d2l.num_params(models[0]):11,d}',
              *('/'.join(f'{v:.3f}' for v in column) for column in columns),
              '/'.join(f'{ms:.0f}' for _, ms in runs))
        trained[name] = models
    return trained
```

We now benchmark our recurrent and attention mixers on byte-level WikiText-103 (`d2l.WikiText103`, windows of 128 bytes, batch size 64):

<a id="lstm-gated-networks-on-text-4" name="lstm-gated-networks-on-text-4"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

Each `text_model` stacks 4 residual blocks at width $d = 256$, comparing a plain `RNN`, an `LSTM`, a `GRU`, and 8-head causal `attention`, plus a parameter-matched plain RNN widened to $d = 302$ ($3.81\textrm{M}$ parameters, matching the GRU stack):

<a id="lstm-gated-networks-on-text-5" name="lstm-gated-networks-on-text-5"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

rnn = lambda d: Recurrent(init_lecun(nn.RNN(d, d, batch_first=True)))
lstm = lambda d: Recurrent(init_lecun(nn.LSTM(d, d, batch_first=True)))
gru = lambda d: Recurrent(init_lecun(nn.GRU(d, d, batch_first=True)))
attention = lambda d: AttentionMixer(d, num_heads=8)
arms = {'RNN': (rnn, 256), 'LSTM': (lstm, 256), 'GRU': (gru, 256),
        'attention': (attention, 256),
        'RNN, d=302': (rnn, 302)}  # As many parameters as the GRU
```

Calling `text_table` trains two runs of each arm and prints the side-by-side comparison:

<a id="lstm-gated-networks-on-text-6" name="lstm-gated-networks-on-text-6"></a>

```python
trained = text_table(text_model, arms, data)
```

Three findings stand out from the table:

1. **Residual stacking + gating:** Simply placing 4 narrow $\tanh$ RNN layers inside a pre-norm residual + MLP backbone reaches $\sim 1.35$ nats/byte—already matching the 6-block SwiGLU GPT of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt). Replacing the plain RNN mixer with an LSTM or GRU lowers validation loss by a further $0.05$ nats/byte (to $\sim 1.30$), whereas widening the plain RNN to match the GRU's parameter count (`RNN, d=302`) closes less than a third of that gap (about $1.33$).
2. **Short-context utilization:** Across all models in this 1,000-step, 128-byte regime, loss drops sharply from band `0-15` to `16-63` and changes by less than $0.005$ beyond byte 16. Here the gates earn their lead by managing short-range byte context more effectively rather than by carrying 100-step memories; the attention stack (about $1.38$) trails the recurrent mixers already in the first 16 bytes at this small training budget.
3. **Step cost:** Despite fused library loops, the LSTM and GRU take $1.4\times$–$3\times$ longer per training step than the plain RNN. The cause is the work inside each step: three or four gate products where the plain RNN computes one. It is not the sequential evaluation, because the plain RNN waits for the previous step's hidden state $\mathbf{h}\_{t-1}$ in the same way. At 128 steps that dependence is not yet the dominant cost, so this table cannot show it. The length sweep of [Cost against Attention](#subsec_linear-recurrence-cost) isolates it: there the GRU's step time grows more than fifteenfold between 512 and 16,384 tokens.

### Summary <a id="summary" name="summary"></a>

In a plain recurrent network, signals and gradients pass through a product of step Jacobians governed by a single shared matrix $\mathbf{W}\_\textrm{hh}$, surviving over long horizons only when its spectral radius sits near $1$. Gated recurrent networks introduce an elementwise additive memory path $c\_t = f\_t c\_{t-1} + i\_t \tilde{c}\_t$ controlled by learned sigmoid gates. The LSTM separates an internal memory cell $\mathbf{c}\_t$ (guarded by input, forget, and output gates) from the exposed state $\mathbf{h}\_t$, while the GRU couples the forget and input gates ($1 - \mathbf{z}\_t$) and filters the recurrent state via a reset gate $\mathbf{r}\_t$ on a single state vector. On synthetic delayed recall, initializing forget/update gates near $1$ (`init_keep_gate`) is decisive, turning chance accuracy at $T \ge 50$ into $100\\%$ recall at $T = 200$. On byte-level WikiText-103 inside a residual backbone (`SeqLM`), LSTM and GRU mixers outperform both equal-width and parameter-matched plain RNNs by $0.03$–$0.05$ nats/byte, but their dependence on $\mathbf{h}\_{t-1}$ inside the gates still forces $T$ sequential steps during training.

### Exercises <a id="exercises" name="exercises"></a>

1. **Holding a value.** Suppose that the character at step $s$ determines
   the prediction at a much later step $t$, and that one LSTM unit is to
   carry it from $s$ to $t$.
    1. State the value that each gate of that unit in [Eq. 12.1.4](#lstm_gates)
       should take at step $s$, at the steps strictly between $s$ and $t$,
       and at step $t$. Then do the same for the update gate of a GRU unit
       in [Eq. 12.1.8](#gru_H).
    1. A sigmoid gate never reaches 1. Suppose that the forget gate's
       pre-activation stays at a constant $b$, so that its value is
       $\sigma(b)$ at every step. What fraction of the stored value survives
       $k$ steps along the direct path? How large must $b$ be for 90% of
       the value to survive 1,000 steps?
    1. Show that a forget-gate bias of $\log(T - 1)$ gives an initial
       forget gate of $1 - 1/T$ when the weights are zero, so that for large
       $T$ a stored value decays by a factor of about $e$ over $T$ steps.
       The *chrono initialization* of Tallec & Ollivier (2018) draws
       the forget-gate bias of each unit as $\log u$, with $u$ uniform on
       $[1, T\_\textrm{max} - 1]$, and sets $\mathbf{b}\_\textrm{i} =
       -\mathbf{b}\_\textrm{f}$. Show that with zero weights this makes
       $\mathbf{f}\_t + \mathbf{i}\_t = 1$, and compare the resulting cell
       update with [Eq. 12.1.8](#gru_H).

1. **Output squashing.** The input node $\tilde{\mathbf{c}}\_t$ is already
   squashed by a $\tanh$, yet [Eq. 12.1.5](#lstm_update) applies $\tanh$ to
   $\mathbf{c}\_t$ again before the output gate.
    1. Starting from $\mathbf{c}\_0 = \mathbf{0}$, show that every entry of
       $\mathbf{c}\_t$ is smaller than $t$ in magnitude. Show further that if
       every forget-gate value is at most $f\_\textrm{max} \lt  1$ and every
       input-gate value at most $i\_\textrm{max}$, every entry stays below
       $i\_\textrm{max} / (1 - f\_\textrm{max})$ in magnitude, whatever $t$
       is.
    1. Suppose that the output were $\mathbf{h}\_t = \mathbf{o}\_t \odot
       \mathbf{c}\_t$ instead. After many steps of accumulation, what happens
       to the gate pre-activations at the next step, and what does that do
       to the gradients that flow through the gates?

1. **Reset before or after.** The fused GRU layers of deep learning
   frameworks apply the reset gate after the recurrent matrix product. Apart
   from the placement of the bias terms, they compute the candidate
   $$\tilde{\mathbf{h}}\_t = \tanh(\mathbf{W}\_\textrm{xh} \mathbf{x}\_t + \mathbf{r}\_t \odot (\mathbf{W}\_\textrm{hh} \mathbf{h}\_{t-1}) + \mathbf{b}\_\textrm{h})$$
   in place of [Eq. 12.1.7](#gru_tilde_H).
    1. Show that the two candidates agree for every $\mathbf{r}\_t$ and
       $\mathbf{h}\_{t-1}$ if and only if $\mathbf{W}\_\textrm{hh}$ is
       diagonal. For a general $\mathbf{W}\_\textrm{hh}$, which reset-gate
       values still make them agree?
    1. The input products $\mathbf{W}\_{\textrm{x}\cdot} \mathbf{x}\_t$ of all
       steps can be computed as one large product before the recurrence
       starts. Under each form of the candidate, how many matrix products
       involving the previous state must each step perform one after the
       other? Why do fused GRU kernels use the form above?

4. [code] **GRU from scratch.** Write a class `GRUScratch` by editing
   `LSTMScratch`: three heads following [Eq. 12.1.6](#gru_gates) and
   [Eq. 12.1.7](#gru_tilde_H), the update [Eq. 12.1.8](#gru_H), and a state that
   consists of $\mathbf{h}\_t$ alone.
    1. Copy the weights of the library GRU layer into your layer, as we did
       for the LSTM, and compare the outputs. They will not agree. Use the
       previous exercise to change one line of your layer so that they do.
       (Also keep the last third of `bias_hh_l0`, the recurrent
       bias of the candidate, as a separate vector inside the reset gate,
       or zero it before copying.)
    1. Remove the reset gate by fixing $\mathbf{r}\_t = \mathbf{1}$, and in
       a second layer remove the update gate by fixing $\mathbf{z}\_t =
       \mathbf{0}$. Before training, predict from [Eq. 12.1.8](#gru_H) which
       removal hurts delayed recall more. Then run the experiment of
       [Delayed Recall](#subsec_delayed-recall) and check your prediction.

5. [code] **The cell's other paths.** ● Consider an LSTM with one input and
   one hidden unit, so that every quantity in [Eq. 12.1.4](#lstm_gates) and
   [Eq. 12.1.5](#lstm_update) is a scalar, and write $w\_\textrm{hf}$,
   $w\_\textrm{hi}$, and $w\_\textrm{hc}$ for the recurrent weights of the
   forget gate, the input gate, and the input node.
    1. The output gate $o\_{t-1}$ depends on $h\_{t-2}$ but not on $c\_{t-1}$.
       Using $h\_{t-1} = o\_{t-1} \tanh(c\_{t-1})$, derive the total derivative
       $\textrm{d}c\_t / \textrm{d}c\_{t-1}$. Write it as the direct-path value
       $f\_t$ plus a correction, and factor the correction into a term from
       step $t$ and the derivative $\textrm{d}h\_{t-1} / \textrm{d}c\_{t-1}$.
    1. For which values of the gates, of $\tilde{c}\_t$, and of $c\_{t-1}$
       does the correction vanish? Which of these conditions can the network
       set through its gates while the cell is storing a value?
    1. Train an LSTM on delayed recall at a delay where it succeeds. For one
       test sequence, compute the norm of the gradient of the loss with
       respect to the cell $\mathbf{c}\_{T-k}$ for every $k$, by automatic
       differentiation, and compare it with the gradient carried by the
       direct path alone, which multiplies the gradient at $\mathbf{c}\_T$
       elementwise by the product of the forget-gate values over the last
       $k$ steps. Where do the two curves part, and which is larger?

1. [code] **Bidirectional leak.** ● A recurrent layer can also read the
   sequence backward. A *bidirectional* network
   (Schuster & Paliwal, 1997) runs a second layer from the last step to
   the first and concatenates the outputs of the two, so that the
   representation of each position depends on the whole sequence. This
   helps whenever the whole input is given, as in tagging the words of a
   sentence or encoding a sentence for translation. A language model is
   another matter.
    1. Build a bidirectional mixer by running a second LSTM over the
       reversed sequence, reversing its outputs, concatenating them with
       those of a forward LSTM, and projecting the result back to width
       $d$. Train `SeqLM` with such mixers in place of the LSTMs of
       [Gated Networks on Text](#subsec_deep-rnn), with `train_text`, and compare its
       validation loss with that of the forward model. Explain the number:
       which input does the backward layer read at position $t$? What
       could the model do at generation time, when the following bytes do
       not exist yet?
    1. A leak-free bidirectional predictor of the byte $x\_t$ combines the
       forward state after step $t-1$ with the backward state after step
       $t+1$, so it models the probability of $x\_t$ given all other bytes
       of the window. Show with a sequence of two binary tokens that the
       product of these conditionals over $t$ need not sum to one over all
       sequences. What does this imply for using the product to score
       whole sequences, or to report a perplexity?

[Discussions](https://d2l.discourse.group/t/1057)

## Sequence-to-Sequence Learning <a id="sec_seq2seq" name="sec_seq2seq"></a>

The language models of the previous chapters continue a single sequence: they read text and predict the next token. Many tasks map one sequence to another of a different length, where positions do not align one-to-one: a translator reads an English sentence and writes a French one, or a speech recognizer transcribes an audio clip into words. Translation was the benchmark on which neural networks first rivaled statistical phrase-based systems in 2014 (Sutskever et al., 2014; Cho et al., 2014). Their architecture was simple: one recurrent network reads the source, a second writes the target, and a single fixed-width state vector passes between them.

You have already met the successors of this design, cross-attention ([Chapter 10](16_chapter_attention.md#chap_attention)) and the Transformer encoder--decoder ([Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer)), which were invented to bypass its single-vector bottleneck. Why revisit the 2014 design here? Because that bottleneck is the central subject of this chapter: every recurrent model in the sections that follow compresses its past into a state of fixed size. Here we set up the encoder--decoder abstraction and the standard lexical translation metrics (`chrF` and `BLEU`), and then measure directly on a string-reversal benchmark how much information a single fixed state vector can carry as the input grows.

<a id="seq2seq-imports" name="seq2seq-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="seq2seq-encoder-decoder-models-for-sequence-transduction-1" name="seq2seq-encoder-decoder-models-for-sequence-transduction-1"></a>

```python
import collections
```

### The Encoder--Decoder Abstraction <a id="sec_encoder-decoder" name="sec_encoder-decoder"></a>

Mapping one sequence to another of variable length (*sequence-to-sequence learning* or *sequence transduction*) splits naturally into two modules (Figure: The encoder--decoder architecture: the encoder reads the source…): an *encoder* that consumes the source sequence and summarizes it into a state, and a *decoder* that consumes that state and generates the target one token at a time. Everything the decoder learns about the source must pass through that state.

![The encoder--decoder architecture: the encoder reads the source sequence into a state, and the decoder generates the target sequence from that state.](img/mdl-modernrnn-encoder-decoder.svg)

<a id="fig_encoder_decoder" name="fig_encoder_decoder"></a>

Given a source $x\_1, \ldots, x\_T$ and a target $y\_1, \ldots, y\_{T'}$ (where $T'$ need not equal $T$), the decoder factorizes the conditional probability autoregressively just like a language model ([Section 8.3](13_chapter_recurrent-neural-networks.md#sec_language-model)), except that every factor is conditioned on the encoder state $\mathbf{c}$:

$$P(y\_1, \ldots, y\_{T'} \mid x\_1, \ldots, x\_T) = \prod\_{t'=1}^{T'} P(y\_{t'} \mid y\_1, \ldots, y\_{t'-1}, \mathbf{c}).$$

<p align="right">(12.2.1)</p>

<a id="eq_seq2seq_conditional" name="eq_seq2seq_conditional"></a>

Notice that the source sequence disappears on the right-hand side, leaving only $\mathbf{c}$: the equation holds only if $\mathbf{c}$ retains everything about the source that the decoder will need. During training we minimize next-token cross-entropy under teacher forcing ([RNN Language Models and Teacher Forcing](13_chapter_recurrent-neural-networks.md#subsec_teacher-forcing)), feeding ground-truth previous target tokens; at inference time the decoder feeds back its own emitted tokens until it produces an end-of-sequence token.

Two groups introduced this recurrent design in 2014. Cho et al. (2014) used a GRU encoder--decoder ([Gated Recurrent Units](#sec_gru)) to score phrase pairs inside a statistical translation system, while Sutskever et al. (2014) translated English to French end-to-end with deep LSTMs connected through a single vector. Notably, Sutskever et al. fed the source sentence to the encoder *backward* so that the first words of the translation sat only a few recurrent steps from the corresponding source words—shortening the gradient path without changing how much total information the state had to hold.

While recurrent encoders and decoders were later superseded by Transformers (such as Whisper for speech (Radford, 2023) or vision-language captioners), the encoder--decoder abstraction endured. What changed in [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) is that the state passed to the decoder became a sequence of one vector per source token rather than a single vector for the entire source. Here we keep the 2014 single-vector state because its capacity limit is the exact quantity we want to measure.

### Scoring Translations <a id="sec_translation-scoring" name="sec_translation-scoring"></a>

Because human evaluation is too slow to run inside a training loop, machine translation models are scored by lexical $n$-gram overlap against a reference translation. The 2014 papers reported BLEU; modern evaluation benchmarks recommend character-level chrF in its place (Popovic, 2015; Kocmi et al., 2021). We implement both here.

**chrF** compares character $n$-grams (with spaces stripped) for orders $n = 1, \ldots, 6$, avoiding tokenization sensitivity and granting partial credit for shared stems or near-miss inflections. For each order $n$, precision is the fraction of candidate $n$-grams present in the reference, and recall is the fraction of reference $n$-grams present in the candidate (using multiset intersection `p & r` so repeated $n$-grams are clipped at their reference count). Averaging precision and recall across the six orders to obtain $P$ and $R$, chrF computes the $F\_\beta$-score:

$$F\_\beta = \frac{(1 + \beta^2)\\, P R}{\beta^2 P + R}.$$

With $\beta = 2$, recall weighs more heavily than precision.

<a id="seq2seq-chrf" name="seq2seq-chrf"></a>

```python
def chrf(pred, label, n=6, beta=2):  #@save
    """chrF (Popovic, 2015): character n-gram F-score."""
    def ngrams(s, k):
        s = s.replace(' ', '')
        return collections.Counter(s[i:i + k] for i in range(len(s) - k + 1))
    prec = rec = 0.0
    for k in range(1, n + 1):
        p, r = ngrams(pred, k), ngrams(label, k)
        overlap = sum((p & r).values())
        if sum(p.values()) and sum(r.values()):
            prec += overlap / sum(p.values())
            rec += overlap / sum(r.values())
    prec, rec = prec / n, rec / n
    if prec + rec == 0:
        return 0.0
    return (1 + beta**2) * prec * rec / (beta**2 * prec + rec)
```

**BLEU** (Papineni et al., 2002) measures clipped word $n$-gram precisions $p\_n$ ($n = 1, \ldots, k$) and multiplies their weighted geometric mean by a *brevity penalty* so short, high-precision fragments cannot game the score:

$$\text{BLEU} = \exp\\!\left(\min\\!\left(0, 1 - \frac{\text{len}\_{\text{label}}}{\text{len}\_{\text{pred}}}\right)\right) \prod\_{n=1}^{k} p\_n^{1/2^n}.$$

<p align="right">(12.2.2)</p>

<a id="eq_bleu" name="eq_bleu"></a>

Because it is a product, a single zero precision $p\_n = 0$ at any order $n \le k$ drives sentence-level BLEU to $0$. (Standard corpus-level BLEU weights orders $n \le 4$ equally by $1/4$ and pools counts across an entire test set, where zero counts are rare.)

<a id="seq2seq-bleu" name="seq2seq-bleu"></a>

```python
def bleu(pred_seq, label_seq, k):  #@save
    """Compute the BLEU."""
    pred_tokens, label_tokens = pred_seq.split(' '), label_seq.split(' ')
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    score = math.exp(min(0, 1 - len_label / len_pred))
    for n in range(1, min(k, len_pred) + 1):
        num_matches, label_subs = 0, collections.defaultdict(int)
        for i in range(len_label - n + 1):
            label_subs[' '.join(label_tokens[i: i + n])] += 1
        for i in range(len_pred - n + 1):
            if label_subs[' '.join(pred_tokens[i: i + n])] > 0:
                num_matches += 1
                label_subs[' '.join(pred_tokens[i: i + n])] -= 1
        score *= math.pow(num_matches / (len_pred - n + 1), math.pow(0.5, n))
    return score
```

To see how the two metrics diverge on a single sentence, we score an exact copy, a near miss with one wrong inflection on the third of six words, and a valid paraphrase. Because every 4-gram in a six-word sentence touches the third word, $p\_4 = 0$ on the near miss, driving BLEU with $k = 4$ to zero while chrF loses only the character $n$-grams overlapping the stray *s*.

<a id="seq2seq-scoring-translations-1" name="seq2seq-scoring-translations-1"></a>

```python
reference = 'we will visit our grandparents tomorrow'
candidates = {'copy': reference,
              'near miss': 'we will visits our grandparents tomorrow',
              'paraphrase': 'we are going to see our grandparents tomorrow'}
for name, candidate in candidates.items():
    print(f'{name:10s}  chrF {chrf(candidate, reference):.2f}  '
          f'BLEU {bleu(candidate, reference, k=4):.2f}')
```

The near miss scores 0.91 on chrF and 0.00 on BLEU, while the meaning-preserving paraphrase scores 0.67 on chrF and 0.00 on BLEU. Because both metrics count surface overlap rather than semantics, modern evaluation pairs chrF (or corpus-level sacreBLEU (Post, 2018) for historical comparisons) with learned neural evaluators such as COMET (Rei et al., 2020) or LLM judges.

### The Fixed-State Bottleneck <a id="the-fixed-state-bottleneck" name="the-fixed-state-bottleneck"></a>

How much of an input sequence fits through a single state vector? Natural language confounds length with syntactic rarity, so we isolate state capacity using the synthetic string-reversal benchmark of [A Sequence-to-Sequence Task with Known Alignment](17_chapter_transformers-01-the-transformer-block.md#subsec_reversal-task): reversing a random string of $T$ independent letters drawn uniformly from an alphabet of 16 symbols. Because the letters are independent, previously decoded letters give zero information about the next letter—every letter must travel through the encoder's final state $\mathbf{c}$. Reversal also naturally gives the last encoder token first to the decoder, matching Sutskever et al.'s reversed-input ordering.

Each minibatch draws fresh random strings. `Reversal` packs the source string and the right-shifted reversed target (prefixed by a start token `V`) into a single tensor `X` for `d2l.train_steps`.

<a id="seq2seq-the-fixed-state-bottleneck-1" name="seq2seq-the-fixed-state-bottleneck-1"></a>

```python
class Reversal:
    """Fresh batches of random strings and their reversals."""
    def __init__(self, length, batch_size=128, num_letters=16):
        self.length, self.batch_size = length, batch_size
        self.num_letters = num_letters

    def batch(self, batch_size):
        V = self.num_letters  # Letters 0 to V - 1; V is the start token
        src = torch.randint(0, V, (batch_size, self.length),
                            device=d2l.try_gpu())
        tgt = src.flip(1)
        dec_in = torch.cat([torch.full_like(tgt[:, :1], V), tgt[:, :-1]], 1)
        return torch.cat([src, dec_in], 1), tgt

    def train_dataloader(self):
        while True:
            yield self.batch(self.batch_size)
```

In raw bit count, each of the 16 equiprobable letters carries $\log\_2 16 = 4$ bits, so a length-$T$ string carries $4T$ bits (32 bits at $T = 8$; 256 bits at $T = 64$). In principle, 64 single-precision floats occupy 2,048 bits—room for 512 letters. How many letters can a trained GRU actually pack and unpack through 64 or 256 floats?

Following Figure: A GRU encoder--decoder on reversal, unrolled and Cho et al. (2014), the GRU encoder's final state $\mathbf{c}$ both initializes the GRU decoder ($\mathbf{s}\_0 = \mathbf{c}$) and is concatenated to the input embedding at every decoding step:

$$\mathbf{s}\_{t'} = g(y\_{t'-1}, \mathbf{c}, \mathbf{s}\_{t'-1}).$$

<p align="right">(12.2.3)</p>

<a id="eq_seq2seq_s_t" name="eq_seq2seq_s_t"></a>

![A GRU encoder--decoder on reversal, unrolled. The encoder reads the source; its final state $\mathbf{c}$ starts the decoder and enters every decoder step. The decoder reads the reversed string shifted right behind a start token and predicts the reversed string.](img/mdl-modernrnn-seq2seq.svg)

<a id="fig_seq2seq_details" name="fig_seq2seq_details"></a>

<a id="seq2seq-the-fixed-state-bottleneck-2" name="seq2seq-the-fixed-state-bottleneck-2"></a>

```python
class Reverser(nn.Module):
    """A GRU encoder whose final state starts and conditions a GRU decoder."""
    def __init__(self, num_letters, num_hiddens, num_inputs=32):
        super().__init__()  # One more embedding: the start token
        self.embedding = nn.Embedding(num_letters + 1, num_inputs)
        self.encoder = nn.GRU(num_inputs, num_hiddens, batch_first=True)
        self.decoder = nn.GRU(num_inputs + num_hiddens, num_hiddens,
                              batch_first=True)
        self.head = nn.Linear(num_hiddens, num_letters)
        d2l.init_lecun(self)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)

    def forward(self, X):  # X: the source, then the decoder input
        src, dec_in = X.chunk(2, dim=1)
        _, c = self.encoder(self.embedding(src))  # (1, batch, num_hiddens)
        context = c[0, :, None].expand(-1, dec_in.shape[1], -1)
        dec_X = torch.cat([self.embedding(dec_in), context], -1)
        return self.head(self.decoder(dec_X, c)[0])
```

We train each model for 1,000 steps on minibatches of 128 fresh strings using AdamW with a cosine decay from $3 \times 10^{-3}$ to zero (`d2l.LMOptimizer` and `d2l.train_steps`), matching [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer). We evaluate per-letter accuracy on 1,000 fresh strings under teacher forcing: because the letters are independent, feeding ground-truth previous tokens leaks nothing about the next target letter while preventing early decoding errors from confounding the state-capacity measurement.

<a id="seq2seq-the-fixed-state-bottleneck-3" name="seq2seq-the-fixed-state-bottleneck-3"></a>

```python
def reversal_accuracy(num_hiddens, length):
    """Train a fresh model for 1,000 steps; return its per-letter accuracy."""
    data = Reversal(length)
    model = Reverser(data.num_letters, num_hiddens).to(d2l.try_gpu())
    optimizer = d2l.LMOptimizer(model, lr=3e-3, num_steps=1000, warmup=0,
                                weight_decay=0.0)
    d2l.train_steps(model, data, optimizer, 1000)
    X, Y = data.batch(1000)
    with torch.inference_mode():
        return (model(X).argmax(-1) == Y).float().mean().item()
```

We run two seeds for state widths 64 and 256 across lengths $T \in \\{8, 16, 32, 64\\}$ (chance accuracy is $1/16 \approx 0.06$).

<a id="seq2seq-the-fixed-state-bottleneck-4" name="seq2seq-the-fixed-state-bottleneck-4"></a>

```python
lengths, widths = (8, 16, 32, 64), (64, 256)
print('width' + ''.join(f'{f"T = {T}":>12}' for T in lengths))
for num_hiddens in widths:
    row = [[reversal_accuracy(num_hiddens, T) for _ in range(2)]
           for T in lengths]
    print(f'{num_hiddens:5d}' + ''.join(f'   {a:.2f}/{b:.2f}' for a, b in row))
```

At width 64, accuracy drops from 0.99 at $T = 8$ to about 0.73 at $T = 16$ and 0.26–0.27 at $T = 64$. Quadrupling the state width to 256 holds accuracy at 0.99 through $T = 16$ and recovers roughly half the letters at $T = 64$. Even so, effective capacity is a small fraction of raw floating-point bits: at $T = 16$, the string carries just 64 bits (1 bit per state float at width 64), yet a quarter of the letters are lost. Moreover, scaling state width proportionally with sequence length still loses ground ($T = 8$ at width 64 reaches 0.99, whereas $T = 32$ at width 256 reaches ~0.80), because the network must also propagate early letters across a longer chain of nonlinear recurrent updates.

Neural machine translation hit the exact same bottleneck in 2014 (Cho et al., 2014), prompting Bahdanau et al. (2014) to introduce cross-attention so the decoder could look back at every encoder state ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions), [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer))—solving length-12 reversal perfectly within 300 steps at the cost of a cache that grows linearly with input length. The remainder of this chapter explores the complementary path: keeping a fixed-size state, making it parallelizable to train, expanding it from a vector into a key--value matrix memory, and finally combining it with a small fraction of attention layers.

### Summary <a id="summary-2" name="summary-2"></a>

The encoder--decoder architecture maps a variable-length source sequence to a variable-length target sequence by summarizing the source into an encoder state $\mathbf{c}$ and conditioning an autoregressive decoder on $\mathbf{c}$. Translation quality is commonly measured by character $n$-gram overlap (chrF) or word $n$-gram precision with a brevity penalty (BLEU), supplemented by learned semantic metrics. On synthetic string reversal, a single fixed-width GRU state vector degrades rapidly as sequence length grows, storing well under one effective bit per state coordinate and motivating both attention mechanisms and the structured higher-capacity recurrent states developed in the rest of this chapter.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **BLEU against chrF.** Score the near miss and the paraphrase with
   `bleu` for $k = 1, 2, 3, 4$, and explain each value from the $n$-gram
   counts. Then
   construct a candidate on which chrF and BLEU disagree as much as
   possible, in either direction, and explain which property of each
   metric the candidate exploits.
1. **Bits through the state.** The counting argument of this section says
   that a state of $N$ numbers of $b$ bits each can take at most $2^{Nb}$
   values.
    1. Show that reversing every string of $T$ letters over 16 letters
       without error requires $Nb \ge 4T$.
    1. Let $p$ be the per-letter accuracy of the decoder, measured as in
       this section with the correct previous letters as input. Use Fano's
       inequality ([Fano's Inequality](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-fano)) and the chain rule of mutual
       information to show that at least
       $T\\,(4 - H\_\textrm{b}(1 - p) - (1 - p)\log\_2 15)$ bits about the
       string came through $\mathbf{c}$, where $H\_\textrm{b}$ is the binary
       entropy in bits.
    1. Evaluate this bound for each entry of the table and compare it with
       $32N$. How many bits per number does the trained encoder use, and
       does that number depend on $T$?
    1. Train the width-64 model four times longer at each length. Which
       lengths gain most, and does the fall with length disappear? What
       does your answer say about whether the state or the training sets
       the limit?
1. **Sutskever's trick, undone.** Our reversal task already has the
   layout that reversing the source gave Sutskever et al.: the first letter
   to write is the last one read. Undo it by feeding the encoder the source
   backward, so that the decoder has to copy the string in the order in
   which the encoder read it.
    1. For each letter, count the steps between reading it and writing it,
       in reversal and in copying. Which task has the shorter dependencies
       on average, and which has the shortest single dependency?
    1. Train both tasks at width 64 and $T = 16$, and measure the accuracy
       overall and at each output position. Which task is easier to learn?
       Does the answer agree with the argument of
       Sutskever et al. (2014) for reversing the source?
1. **Context at every step.** Pass the context $\mathbf{c}$ to the
   decoder only as its initial state, as Sutskever et al. did, and not as
   an input at every step. How does that change the accuracies at each
   length, and why might repeating the context help a small model?

[Discussions](https://d2l.discourse.group/t/1062)

## Linear Recurrences and Parallel Scans <a id="sec_linear-recurrence" name="sec_linear-recurrence"></a>

The gated networks of [Section 12.1](#sec_lstm) can retain information over hundreds of steps, yet they still process a sequence one token after another because each step's gates and candidate depend on the previous state $\mathbf{h}\_{t-1}$. On a sequence of $4{,}096$ tokens, a GRU executes $4{,}096$ sequential updates, leaving most of a GPU idle during training while a Transformer processes all positions in parallel via large matrix multiplications. Can a recurrent network retain $O(1)$-state autoregressive generation while training across all positions in parallel?

Yes—as soon as the gates and candidate depend only on the current input $\mathbf{x}\_t$, making the recurrence *linear* (or more precisely, *affine*) in $\mathbf{h}\_{t-1}$. Affine updates can be composed associatively just like prefix sums (Hillis & Steele, 1986), evaluating all $T$ states in $\lceil \log\_2 T \rceil$ parallel rounds. Below we progress from a scalar decay to the minimal GRU (`MinGRU`) of Feng et al. (2024), implement the parallel associative scan, evaluate `MinGRU` on byte-level WikiText-103, and benchmark wall-clock scaling against both sequential GRUs and causal attention up to $16{,}384$ tokens.

<a id="linear-recurrence-linear-recurrences-and-parallel-scans" name="linear-recurrence-linear-recurrences-and-parallel-scans"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Linear Recurrences <a id="subsec_linear-recurrences" name="subsec_linear-recurrences"></a>

#### A Single Decaying Number <a id="a-single-decaying-number" name="a-single-decaying-number"></a>

Start with a scalar state $h\_t$ that retains a fixed fraction $a \in (0, 1)$ of its previous value and adds the input $x\_t$:

$$h\_t = a\\, h\_{t-1} + x\_t, \qquad h\_0 = 0.$$

<p align="right">(12.3.1)</p>

<a id="eq_lr-scalar" name="eq_lr-scalar"></a>

Unrolling [Eq. 12.3.1](#eq_lr-scalar) expresses $h\_t$ directly in terms of past inputs:

$$h\_t = \sum\_{s=1}^{t} a^{t-s} x\_s.$$

<p align="right">(12.3.2)</p>

<a id="eq_lr-unrolled" name="eq_lr-unrolled"></a>

Every $h\_t$ is an exponentially weighted moving average of past inputs with half-life $\ln 2 / \ln(1/a)$ steps ($\approx 7$ steps at $a = 0.9$; $\approx 693$ steps at $a = 0.999$), and the gradient $\partial h\_t / \partial x\_s = a^{t-s}$ decays at the exact same rate.

#### Input-Dependent Decay <a id="input-dependent-decay" name="input-dependent-decay"></a>

Generalizing to a vector state $\mathbf{h}\_t \in \mathbb{R}^d$ with input-dependent elementwise decay $\mathbf{a}\_t \in (0, 1)^d$ and *write* vector $\mathbf{b}\_t \in \mathbb{R}^d$ yields the affine recurrence:

$$
\mathbf{h}\_t = \mathbf{a}\_t \odot \mathbf{h}\_{t-1} + \mathbf{b}\_t,
\qquad \mathbf{a}\_t = \mathbf{a}(\mathbf{x}\_t), \quad
\mathbf{b}\_t = \mathbf{b}(\mathbf{x}\_t).
$$

<p align="right">(12.3.3)</p>

<a id="eq_affine_recurrence" name="eq_affine_recurrence"></a>

Unrolling [Eq. 12.3.3](#eq_affine_recurrence) replaces the power $a^{t-s}$ by the cumulative product of intermediate decays:

$$
\mathbf{h}\_t = \sum\_{s=1}^{t} \Big( \prod\_{r=s+1}^{t} \mathbf{a}\_r \Big)
\odot \mathbf{b}\_s.
$$

<p align="right">(12.3.4)</p>

<a id="eq_lr-unrolled-gated" name="eq_lr-unrolled-gated"></a>

Because $\mathbf{a}\_t$ and $\mathbf{b}\_t$ depend only on $\mathbf{x}\_t$, all $T$ decay and write vectors can be computed in parallel across the entire sequence before the recurrence runs. And because each $\mathbf{a}\_r \in (0, 1)^d$, past writes can be selectively preserved ($\mathbf{a}\_r \approx \mathbf{1}$) or flushed ($\mathbf{a}\_r \approx \mathbf{0}$) without ever exploding.

#### The Minimal GRU <a id="subsec_mingru" name="subsec_mingru"></a>

Look at the three places where the previous state $\mathbf{h}\_{t-1}$ enters the standard GRU of [Gated Recurrent Units](#sec_gru):

$$
\begin{aligned}
\mathbf{z}\_t &= \sigma(\mathbf{W}\_{\textrm{xz}} \mathbf{x}\_t + \underbrace{\mathbf{W}\_{\textrm{hz}} \mathbf{h}\_{t-1}}\_{\textrm{(1)}} + \mathbf{b}\_\textrm{z}),\\
\mathbf{r}\_t &= \sigma(\mathbf{W}\_{\textrm{xr}} \mathbf{x}\_t + \underbrace{\mathbf{W}\_{\textrm{hr}} \mathbf{h}\_{t-1}}\_{\textrm{(2)}} + \mathbf{b}\_\textrm{r}),\\
\tilde{\mathbf{h}}\_t &= \tanh\big(\mathbf{W}\_{\textrm{xh}} \mathbf{x}\_t + \underbrace{\mathbf{W}\_{\textrm{hh}} (\mathbf{r}\_t \odot \mathbf{h}\_{t-1})}\_{\textrm{(3)}} + \mathbf{b}\_\textrm{h}\big),
\end{aligned}
$$

followed by $\mathbf{h}\_t = \mathbf{z}\_t \odot \mathbf{h}\_{t-1} + (1 - \mathbf{z}\_t) \odot \tilde{\mathbf{h}}\_t$. Dropping the three marked recurrent dependencies (which eliminates the reset gate $\mathbf{r}\_t$ altogether) yields the *minimal GRU* (*minGRU*) of Feng et al. (2024):

$$
\begin{aligned}
\mathbf{z}\_t &= \sigma(\mathbf{W}\_\textrm{z} \mathbf{x}\_t + \mathbf{b}\_\textrm{z}), \qquad
\tilde{\mathbf{h}}\_t = \tanh(\mathbf{W}\_\textrm{h} \mathbf{x}\_t + \mathbf{b}\_\textrm{h}), \\
\mathbf{h}\_t &= \mathbf{z}\_t \odot \mathbf{h}\_{t-1} + (1 - \mathbf{z}\_t) \odot \tilde{\mathbf{h}}\_t.
\end{aligned}
$$

<p align="right">(12.3.5)</p>

<a id="eq_mingru" name="eq_mingru"></a>

This is an affine recurrence [Eq. 12.3.3](#eq_affine_recurrence) with decay $\mathbf{a}\_t = \mathbf{z}\_t$ and write $\mathbf{b}\_t = (1 - \mathbf{z}\_t) \odot \tilde{\mathbf{h}}\_t$, cutting the layer's parameter count from $6d^2$ to $2d^2$. While a single minGRU layer cannot condition its gate on what is already in $\mathbf{h}\_{t-1}$, stacking multiple minGRU blocks with positionwise MLPs recovers part of that ability without sacrificing parallel evaluation across time: the gates of each layer see the states of the layer below. This gives one round of state-dependent gating per layer, where a GRU has one at every step. [State Tracking](18_chapter_recurrent-modern-02-selective-state-space-models.md#subsec_dn-state-tracking) measures what a fixed number of rounds cannot do.

### Parallel Scans <a id="subsec_parallel-scans" name="subsec_parallel-scans"></a>

#### Composing Affine Steps <a id="composing-affine-steps" name="composing-affine-steps"></a>

Evaluating the unrolled sum [Eq. 12.3.4](#eq_lr-unrolled-gated) naively for all $t = 1, \ldots, T$ would take $O(T^2)$ operations. Instead, we exploit the associativity of function composition. Represent step $t$'s affine map $\mathbf{h} \mapsto \mathbf{a}\_t \odot \mathbf{h} + \mathbf{b}\_t$ by the pair $(\mathbf{a}\_t, \mathbf{b}\_t)$. Applying step 1 followed by step 2 yields $\mathbf{a}\_2 \odot (\mathbf{a}\_1 \odot \mathbf{h} + \mathbf{b}\_1) + \mathbf{b}\_2$, which is another affine map with coefficients:

$$
(\mathbf{a}\_1, \mathbf{b}\_1) \bullet (\mathbf{a}\_2, \mathbf{b}\_2) =
(\mathbf{a}\_1 \odot \mathbf{a}\_2,\ \mathbf{a}\_2 \odot \mathbf{b}\_1 +
\mathbf{b}\_2).
$$

<p align="right">(12.3.6)</p>

<a id="eq_scan_combine" name="eq_scan_combine"></a>

Because function composition is associative and the composite of any block of steps is still a single $(\mathbf{a}, \mathbf{b})$ pair of the same size, computing $\mathbf{h}\_1, \ldots, \mathbf{h}\_T$ from $\mathbf{h}\_0 = \mathbf{0}$ reduces to an associative prefix *scan* under $\bullet$ (with $\mathbf{h}\_t$ read from the second component of the $t$-th prefix).

#### The Doubling Schedule <a id="the-doubling-schedule" name="the-doubling-schedule"></a>

Figure: A parallel scan on eight steps illustrates the parallel doubling schedule of Hillis & Steele (1986) on $T = 8$ steps. In round $r = 0, 1, \ldots, \lceil \log\_2 T \rceil - 1$, every position combines with the position at stride $2^r$ behind it. After $\lceil \log\_2 T \rceil$ rounds, every position holds its complete prefix.

![A parallel scan on eight steps. Each box shows which steps its value
combines, $(1{:}4)$ meaning steps 1 to 4. In every round each position
combines with the position a fixed stride back (blue arrows), and the stride
doubles from round to round; dashed arrows copy a value unchanged. Teal
boxes hold complete prefixes. After $\log\_2 8 = 3$ rounds every position
does.](img/mdl-modernrnn-scan-tree.svg)

<a id="fig_scan_tree" name="fig_scan_tree"></a>

The Hillis–Steele doubling schedule performs $O(T \log\_2 T)$ combines across $\lceil \log\_2 T \rceil$ parallel rounds, whereas the *work-efficient* up-sweep/down-sweep tree schedule of Blelloch (1990) performs $\sim 2T$ combines across $2\lceil \log\_2 T \rceil$ shrinking rounds.

We write the concise doubling schedule as `associative_scan`.

#### Implementation <a id="implementation-2" name="implementation-2"></a>

`linear_scan` computes all states $\mathbf{h}\_1, \ldots, \mathbf{h}\_T$ of [Eq. 12.3.3](#eq_affine_recurrence) along the time axis (axis 1), folding an optional initial state $\mathbf{h}\_0$ into the first write $\mathbf{b}\_1 \leftarrow \mathbf{a}\_1 \odot \mathbf{h}\_0 + \mathbf{b}\_1$.

<a id="ssm-implementation-1" name="ssm-implementation-1"></a>

```python
def associative_scan(combine, elems):  #@save
    """All prefixes of elems under an associative combine; time is axis 1."""
    s = 1
    # Autograd keeps the tensors of every round for the backward pass
    while s < elems[0].shape[1]:  # Combine every position with the one s back
        earlier = tuple(x[:, :-s] for x in elems)
        later = tuple(x[:, s:] for x in elems)
        elems = tuple(torch.cat([x[:, :s], y], 1)
                      for x, y in zip(elems, combine(earlier, later)))
        s *= 2
    return elems

def linear_scan(a, b, h0=None):  #@save
    """All states of h_t = a_t * h_{t-1} + b_t; time is the second axis."""
    a = a.expand_as(b)  # Decays may omit axes on which they do not vary
    if h0 is not None:  # Fold the initial state into the first step
        b = torch.cat([a[:, :1] * h0.unsqueeze(1) + b[:, :1], b[:, 1:]], 1)
    def combine(earlier, later):
        (a1, b1), (a2, b2) = earlier, later
        return a1 * a2, a2 * b1 + b2
    return associative_scan(combine, (a, b))[1]
```

Let us verify `linear_scan` against a sequential step-by-step loop on length $T = 100$ (a non-power of two).

<a id="ssm-implementation-2" name="ssm-implementation-2"></a>

```python
def sequential_scan(a, b):
    h, states = torch.zeros_like(b[:, 0]), []
    for a_t, b_t in zip(a.unbind(1), b.unbind(1)):
        h = a_t * h + b_t
        states.append(h)
    return torch.stack(states, 1)

a, b = torch.rand(4, 100, 8), torch.randn(4, 100, 8)
print(f'max deviation: '
      f'{(linear_scan(a, b) - sequential_scan(a, b)).abs().max():.1e}')
```

The parallel scan and sequential loop agree to float32 rounding tolerance ($\lt  10^{-6}$).

### A Linear Recurrent Language Model <a id="a-linear-recurrent-language-model" name="a-linear-recurrent-language-model"></a>

#### The minGRU on Text <a id="the-mingru-on-text" name="the-mingru-on-text"></a>

Wrapping `linear_scan` around two linear projections ($\mathbf{W}\_\textrm{z}$ and $\mathbf{W}\_\textrm{h}$) implements `MinGRU` [Eq. 12.3.5](#eq_mingru) as a drop-in sequence mixer for `d2l.SeqLM`.

<a id="ssm-a-linear-recurrent-language-model-1" name="ssm-a-linear-recurrent-language-model-1"></a>

```python
class MinGRU(nn.Module):  #@save
    """The minimal GRU: its gate and candidate read only the input."""
    def __init__(self, num_inputs, num_hiddens):
        super().__init__()
        self.W_z = nn.Linear(num_inputs, num_hiddens)  # Update gate (decay)
        self.W_h = nn.Linear(num_inputs, num_hiddens)  # Candidate state
        d2l.init_lecun(self)

    def coefficients(self, X):
        """Decays a_t and writes b_t of the linear recurrence."""
        Z = torch.sigmoid(self.W_z(X))
        return Z, (1 - Z) * torch.tanh(self.W_h(X))

    def forward(self, X):  # X: (batch_size, num_steps, num_inputs)
        return linear_scan(*self.coefficients(X))
```

How much modeling quality does dropping $\mathbf{h}\_{t-1}$ from the gates cost on byte-level WikiText-103? Using the exact setup of [Gated Networks on Text](#subsec_deep-rnn) (4 blocks of `d2l.SeqLM`, 128-byte windows, 1,000 steps), we first define `text_model` and the three comparison `arms`: `GRU` ($d = 256$, $3.81\textrm{M}$ parameters), `minGRU` at equal width ($d = 256$, $2.76\textrm{M}$ parameters), and `minGRU` widened to equal parameter count (`minGRU, d=302`, $3.81\textrm{M}$ parameters):

<a id="linear-recurrence-a-linear-recurrent-language-model-1" name="linear-recurrence-a-linear-recurrent-language-model-1"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def text_model(mixer, d):  # 256 byte values; four blocks of width d
    return d2l.SeqLM(256, d, [mixer(d) for _ in range(4)]).to(d2l.try_gpu())

gru = lambda d: d2l.Recurrent(d2l.init_lecun(nn.GRU(d, d, batch_first=True)))
min_gru = lambda d: MinGRU(d, d)
arms = {'GRU': (gru, 256), 'minGRU': (min_gru, 256),
        'minGRU, d=302': (min_gru, 302)}  # As many parameters as the GRU
```

We load the 128-byte `WikiText103` dataset, run `d2l.text_table` across all three arms, and retain the first trained `minGRU` model for inspection:

<a id="linear-recurrence-a-linear-recurrent-language-model-2" name="linear-recurrence-a-linear-recurrent-language-model-2"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
trained = d2l.text_table(text_model, arms, data)
model = trained['minGRU'][0]  # The model we look inside below
```

At equal width ($d = 256$), `minGRU` finishes $\sim 0.05$ nats/byte behind `GRU` ($1.35$ vs. $1.30$), and at equal parameter count (`minGRU, d=302`) it closes about two fifths of the gap ($\sim 1.33$), landing right alongside the plain $\tanh$ RNN of [Gated Networks on Text](#subsec_deep-rnn) while beating the attention baseline ($1.38$) and training via a parallel scan rather than a sequential loop.

#### Inside the Trained Model <a id="inside-the-trained-model" name="inside-the-trained-model"></a>

To check how much `minGRU` relies on its recurrent state, we evaluate the trained $d = 256$ model with its state zeroed before every step (`StateReset`, so $\mathbf{h}\_t = \mathbf{b}\_t$ depends only on the current byte).

<a id="ssm-a-linear-recurrent-language-model-4" name="ssm-a-linear-recurrent-language-model-4"></a>

```python
class StateReset(nn.Module):
    """A minGRU layer whose state is reset to zero before every step."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, X):
        return self.layer.coefficients(X)[1]

layers = model.mixers
loss = np.mean(d2l.loss_by_position(model, data))
model.mixers = nn.ModuleList([StateReset(layer) for layer in layers])
reset = np.mean(d2l.loss_by_position(model, data))
model.mixers = layers
print(f'validation loss: {loss:.3f} nats per byte, '
      f'with the state reset at every step: {reset:.3f}')
```

Zeroing the state raises validation loss from $1.35$ to $2.48$ nats/byte (essentially the $2.45$ nats/byte empirical byte-bigram baseline of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)), confirming that over $1.1$ nats/byte comes from context carried in the state.

We can also inspect the distribution of update-gate decays $\mathbf{z}\_t$ in the first block before and after training. Adding `first_mixer_input` to `d2l.SeqLM` lets us extract the normalized token embeddings fed to the first mixer.

<a id="ssm-a-linear-recurrent-language-model-5" name="ssm-a-linear-recurrent-language-model-5"></a>

```python
@d2l.add_to_class(d2l.SeqLM)  #@save
def first_mixer_input(self, X):
    """What the first mixer reads: the normalized token embeddings."""
    return self.norms[0](self.embedding(X))
```

Passing a validation minibatch through `first_gates` on both an untrained `minGRU` and our trained `model` tabulates the fraction of update gates exceeding $0.5$, $0.9$, and $0.99$:

<a id="ssm-a-linear-recurrent-language-model-6" name="ssm-a-linear-recurrent-language-model-6"></a>

```python
def first_gates(model, X):  # Gates of the first layer
    return model.mixers[0].coefficients(model.first_mixer_input(X))[0]

X, _ = next(iter(data.val_dataloader()))  # Validation text
X = X.to(next(model.parameters()).device)
with torch.inference_mode():
    Z_init = first_gates(text_model(min_gru, 256), X)  # Untrained
    Z = first_gates(model, X)
print('gate above  half-life in steps  share at initialization  trained')
for g in (0.5, 0.9, 0.99):
    print(f'{g:10}  {math.log(2) / -math.log(g):17.0f}  '
          f'{(Z_init > g).float().mean():23.1%}  '
          f'{(Z > g).float().mean():7.1%}')
```

Training increases the share of gates with half-life $\ge 7$ bytes ($g \gt  0.9$) more than tenfold (from $\sim 1\\%$ to about $18\\%$), matching the word-level timescales needed over 128-byte windows, while almost no gates reach $g \gt  0.99$ (half-life 69 bytes) from zero-bias initialization.

### Cost against Attention <a id="subsec_linear-recurrence-cost" name="subsec_linear-recurrence-cost"></a>

#### Work, Depth, and Memory <a id="work-depth-and-memory" name="work-depth-and-memory"></a>

[Table: Cost of one layer of width $d$ on $T$ tokens, up to constant factors](#tab_linear-recurrence-cost) compares the asymptotic training work, sequential depth, and autoregressive generation state of one layer of width $d$ across $T$ tokens.

Cost of one layer of width $d$ on $T$ tokens, up to constant factors.

<a id="tab_linear-recurrence-cost" name="tab_linear-recurrence-cost"></a>

| Layer | Training work | Steps in a row | Memory at generation |
| :-- | :-- | :-- | :-- |
| GRU, one step at a time | $T d^2$ | $T$ | $d$ |
| minGRU, doubling scan | $T d^2 + T d \log\_2 T$ | $\log\_2 T$ | $d$ |
| minGRU, work-efficient scan | $T d^2 + T d$ | $2 \log\_2 T$ | $d$ |
| Causal attention | $T d^2 + T^2 d$ | a few matrix products | $2 T d$ |

Both `GRU` and `minGRU` perform $O(Td^2)$ projection work and carry an $O(d)$ state vector during decoding, but `minGRU` reduces sequential training depth from $T$ matrix-vector steps to $O(\log\_2 T)$ elementwise scan rounds. Causal attention has $O(1)$ sequential depth during training, but its attention score and mixing work grows quadratically as $O(T^2 d)$ (crossing its $8Td^2$ projection FLOPs around $T \approx 4d$) and its inference KV cache grows linearly as $2Td$.

#### Measured Cost <a id="measured-cost" name="measured-cost"></a>

To see where these scaling laws cross on real hardware, we time a forward-plus-backward pass in float16 at width $d = 256$ keeping the total token count per batch fixed at $B \times T = 65{,}536$ as sequence length $T$ sweeps from $512$ to $16{,}384$. With total tokens fixed, any layer whose cost is strictly linear in $T$ will have a flat curve, while a layer dominated by $O(T)$ sequential steps or $O(T^2)$ pairwise work will double its runtime each time $T$ doubles.

<a id="linear-recurrence-cost-against-attention-1" name="linear-recurrence-cost-against-attention-1"></a>

```python
d, tokens = 256, 65536  # Width; tokens per call, in sequences of length T
device, half = d2l.try_gpu(), torch.float16  # 16-bit floats throughout
timed = {'GRU': d2l.Recurrent(nn.GRU(d, d, batch_first=True)),
         'minGRU': torch.compile(MinGRU(d, d)),
         'attention': d2l.CausalAttention(d, num_heads=4)}
for layer in timed.values():
    layer.to(device, half)

def time_call(layer, T):
    """Milliseconds for a forward and backward pass over tokens / T
    sequences of length T."""
    X = torch.randn(tokens // T, T, d, device=device, dtype=half,
                    requires_grad=True)
    return 1000 * d2l.Benchmark(lambda: layer(X).float().sum().backward(),
                                warmup=1, repeats=3).time
```

Sweeping `time_call` across sequence lengths $T \in \\{512, 1024, 2048, 4096, 8192, 16384\\}$ compares the wall-clock runtime of `GRU`, `minGRU`, and `attention` on log–log axes:

<a id="linear-recurrence-cost-against-attention-2" name="linear-recurrence-cost-against-attention-2"></a>

```python
lengths = [512, 1024, 2048, 4096, 8192, 16384]
times = {name: [time_call(layer, T) for T in lengths]
         for name, layer in timed.items()}
print('T        ', *(f'{T:>7d}' for T in lengths))
for name, ms in times.items():
    print(f'{name:9s}', *(f'{t:7.1f}' for t in ms))
d2l.plot(lengths, list(times.values()), 'sequence length',
         'milliseconds per call', legend=list(times), xscale='log',
         yscale='log', figsize=(4.5, 3))
```

The empirical scaling curves match [Table: Cost of one layer of width $d$ on $T$ tokens, up to constant factors](#tab_linear-recurrence-cost):

- **`GRU`:** slowest at every length, growing more than $15\times$ from $T = 512$ to $16{,}384$ because its $T$ sequential steps cannot be parallelized across time.
- **`minGRU`:** nearly flat across the entire 32-fold increase in sequence length.
- **`attention`:** nearly flat up to $T \approx 2{,}048$ where $O(Td^2)$ projections and memory traffic dominate, then bending upward toward $2\times$ per doubling once the $O(T^2 d)$ attention term takes over.

The doubling scan of `minGRU` grows by under $50\\%$; `attention`, faster at short lengths, crosses it near $T = 4{,}096$ and trails it by about $2.5\times$ at $T = 16{,}384$.

What `minGRU` still lacks is a structured way to initialize and control multi-timescale memories—the question [Section 12.4](#sec_ssm) addresses via continuous-time state space models.

### Summary <a id="summary-3" name="summary-3"></a>

Removing the previous state $\mathbf{h}\_{t-1}$ from a recurrent layer's gates yields an affine recurrence $\mathbf{h}\_t = \mathbf{a}\_t \odot \mathbf{h}\_{t-1} + \mathbf{b}\_t$ whose steps compose associatively via $(\mathbf{a}\_1, \mathbf{b}\_1) \bullet (\mathbf{a}\_2, \mathbf{b}\_2) = (\mathbf{a}\_1 \odot \mathbf{a}\_2, \mathbf{a}\_2 \odot \mathbf{b}\_1 + \mathbf{b}\_2)$. An associative scan evaluates all $T$ states in $O(\log\_2 T)$ parallel rounds during training while preserving $O(1)$-state sequential updates during decoding. Applied to the GRU, this simplification produces `MinGRU`, which matches a parameter-matched plain RNN on byte-level WikiText-103 (about $0.03$ nats/byte behind a full GRU) while training at nearly constant per-token time up to $16{,}384$ tokens—over an order of magnitude faster than a sequential GRU and several times faster than quadratic attention at long contexts.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **Closure under composition.** A parallel scan needs more than
   associativity: the composite of any run of steps must be described by as
   many numbers as a single step, so that every combine costs the same.
    1. Generalize [Eq. 12.3.6](#eq_scan_combine) to the recurrence
       $\mathbf{h}\_t = \mathbf{A}\_t \mathbf{h}\_{t-1} + \mathbf{b}\_t$ with
       dense matrices $\mathbf{A}\_t \in \mathbb{R}^{d \times d}$, keeping
       the factors of each product in the right order. Count the
       multiply-adds of one combine and of one sequential step. Compare the
       total work of the doubling scan, about $T \log\_2 T$ combines, with
       that of the loop at $T = 4096$ and $d = 64$. What does the
       comparison suggest about dense transition matrices?
    1. For the scalar step $h \mapsto \tanh(w\_t h + c\_t)$, show that the
       composite of two steps with $w\_1, w\_2 \neq 0$ is not of the form
       $h \mapsto \tanh(w h + c)$ for any $w$ and $c$. What would a scan
       have to store to represent the composite of $k$ steps?

1. [code] **The direct route.** For scalar decays, the unrolled sum
   [Eq. 12.3.4](#eq_lr-unrolled-gated) can be evaluated without a scan, from
   cumulative products $P\_t = a\_1 a\_2 \cdots a\_t$ and one cumulative sum.
    1. Show that $h\_t = P\_t \sum\_{s=1}^{t} b\_s / P\_s$. Implement it with a
       library `cumprod` and `cumsum` and compare it with `linear_scan` in
       32-bit floats on decays drawn near 0.9. At what length does it fail,
       and why does the scan not fail there?
    1. Feng et al. (2024) repair the formula by working with
       logarithms of the decays and of the writes, replacing the sum by a
       cumulative log-sum-exp. Implement the repair. What does it require
       of the signs of the writes, and how do the authors arrange it?

1. [code] **Candidate nonlinearity.** `MinGRU` keeps a $\tanh$ on the
   candidate $\tilde{\mathbf{h}}\_t$, whereas
   Feng et al. (2024) use a linear candidate.
    1. Starting from $\mathbf{h}\_0 = \mathbf{0}$, write each coordinate of
       $\mathbf{h}\_t$ as a weighted sum of the candidates
       $\tilde{\mathbf{h}}\_1, \ldots, \tilde{\mathbf{h}}\_t$. Show that the
       weights are nonnegative and sum to at most one, and derive a bound on
       $|\mathbf{h}\_t|$ that holds at every length, with and without the
       $\tanh$.
    1. Remove the $\tanh$, train the language model of this section twice
       with `d2l.train_text`, and compare its validation loss with the two
       runs of `MinGRU`. Is the difference larger than the spread between
       runs? Relate what you observe to your bound.

1. [code] **State passing.** `linear_scan` accepts an initial state, so a
   long sequence can be processed in pieces.
    1. Split a sequence of length $T$ into chunks of length $\tau$, run the
       scan on each chunk starting from the final state of the previous
       one, and check that the concatenated states match a single call on
       the whole sequence.
    1. Now stop gradients through the carried state at every chunk
       boundary. The states do not change. Which contributions to the
       gradient of the loss at step $t$ disappear, and which dependencies
       can the trained model still use when it generates text? Compare with
       truncated backpropagation through time ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)).

1. [code] **Work-efficient scans.** ● A recursive schedule does less work
   than the doubling schedule: combine adjacent pairs, which halves the
   sequence; scan the half-length sequence recursively, which yields every
   second prefix; then obtain each remaining prefix with one more combine.
    1. For $T = 2^k$, count the combines and the rounds of combines of each
       schedule, and compare both with the $T - 1$ steps of the loop at
       $T = 16384$.
    1. Implement both schedules with slicing, check both against
       `sequential_scan`, and time them at the lengths of the measurement
       in [Cost against Attention](#subsec_linear-recurrence-cost). Does the ratio of times
       follow the ratio of combines? Explain why it might not at short
       lengths.

[Discussions](https://d2l.discourse.group/t/36885)

## State Space Models <a id="sec_ssm" name="sec_ssm"></a>

How long should a memory last? The subject of a sentence matters for a few words, the topic of a paragraph for a few hundred, and the identity of a character in a novel for an entire book. In principle, the minGRU of [Section 12.3](#sec_linear-recurrence) can learn any of these timescales, yet its gates start near $\sigma(0) = 1/2$ (a half-life of one step). Retaining a symbol over 1,000 steps requires a decay near $0.999$ (half-life 693 steps), and a gradient carried back 1,000 steps through initial decays of $1/2$ shrinks by $2^{-1000}$, which underflows to zero in single precision. Nor does uniform gate initialization give each channel a diverse bank of timescales from the start.

Continuous-time dynamical systems provide a natural parameterization of multi-timescale decay. A *state space model* (SSM) treats each channel's memory as a bank of continuous-time linear differential equations with distinct decay rates, sampled at discrete step size $\Delta$. Discretizing the system yields a linear recurrence whose per-step decay is set by the product of a state rate and a channel step size—letting us initialize a wide spectrum of half-lives before training begins, give each channel $N$ timescales at once, and evaluate time-invariant dynamics in parallel as a causal convolution via the FFT. Below we derive exact zero-order-hold discretization, implement the diagonal S4D layer of Gu et al. (2022), and test on 1,000-step delayed recall whether multi-timescale initialization is the key ingredient for long-range memory.

<a id="ssm-linear-recurrence-and-state-space-models" name="ssm-linear-recurrence-and-state-space-models"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### From Continuous Time to a Recurrence <a id="from-continuous-time-to-a-recurrence" name="from-continuous-time-to-a-recurrence"></a>

#### Continuous-Time Dynamics <a id="subsec_state-space" name="subsec_state-space"></a>

Start with a scalar state $h(t)$ that decays at rate $\lambda$ while driven by an input signal $x(t)$:

$$h'(t) = \lambda\\, h(t) + x(t).$$

<p align="right">(12.4.1)</p>

<a id="eq_ssm_scalar" name="eq_ssm_scalar"></a>

With $x(t) = 0$, the solution is $h(t) = e^{\lambda t} h(0)$. Stability requires $\lambda \lt  0$, so that $h(t)$ decays exponentially (at $\lambda = -1$, a fraction $e^{-1} \approx 0.37$ remains after one unit of continuous time), whereas $\lambda \gt  0$ grows without bound. Crucially, $\lambda$ is a decay rate *per unit of time*, not per token step.

A *state space model* (SSM) generalizes [Eq. 12.4.1](#eq_ssm_scalar) to an $N$-dimensional state vector $\mathbf{h}(t) \in \mathbb{R}^N$ driven by a scalar input $x(t)$ and projected to a scalar output $y(t)$:

$$
\begin{aligned}
\mathbf{h}'(t) &= \mathbf{A}\\, \mathbf{h}(t) + \mathbf{B}\\, x(t), \\
y(t) &= \mathbf{C}\\, \mathbf{h}(t) + D\\, x(t),
\end{aligned}
$$

<p align="right">(12.4.2)</p>

<a id="eq_ssm_cont" name="eq_ssm_cont"></a>

where $\mathbf{B} \in \mathbb{R}^N$ projects the input into the state, the *state matrix* $\mathbf{A} \in \mathbb{R}^{N \times N}$ evolves the state, $\mathbf{C} \in \mathbb{R}^{1 \times N}$ reads it out, and $D \in \mathbb{R}$ is a direct skip connection.

We restrict $\mathbf{A} = \textrm{diag}(\lambda\_1, \ldots, \lambda\_N)$ to be diagonal, reducing [Eq. 12.4.2](#eq_ssm_cont) to $N$ independent copies of [Eq. 12.4.1](#eq_ssm_scalar) evolving at rates $\lambda\_1, \ldots, \lambda\_N$ and linearly combined by $\mathbf{C}$. While a dense $\mathbf{A}$ costs $O(N^2)$ per step and $O(N^3)$ per associative scan combine, a diagonal $\mathbf{A}$ costs $O(N)$ scalar operations. Over the complex numbers, almost every matrix is diagonalizable and $\mathbf{B}, \mathbf{C}$ absorb the eigenvector change of basis, so diagonal structure sacrifices almost no expressive power (Gu et al., 2022). Using *real* rates $\lambda\_n \lt  0$ drops oscillatory modes ($\lambda = -\alpha + i\omega$, explored in the exercises) in exchange for purely real arithmetic.

An SSM layer processes a $d$-dimensional input sequence by running one such $N$-state system independently per coordinate (*channel*), giving a total layer state of $d \times N$ numbers—$N$ times larger than a minGRU of width $d$.

#### Discretization <a id="subsec_zoh" name="subsec_zoh"></a>

To apply [Eq. 12.4.2](#eq_ssm_cont) to a discrete token sequence, we sample the system at intervals of step size $\Delta$, so step $t$ corresponds to continuous time $t\Delta$. Holding the input constant at $x\_t$ over the interval $((t-1)\Delta, t\Delta]$ (the *zero-order hold*, or ZOH, assumption) allows us to integrate [Eq. 12.4.1](#eq_ssm_scalar) exactly. Since $\frac{\textrm{d}}{\textrm{d}t}(h + x\_t/\lambda) = \lambda(h + x\_t/\lambda)$, the shifted state $h + x\_t/\lambda$ decays by $e^{\Delta\lambda}$ over one step: $h\_t + x\_t/\lambda = e^{\Delta\lambda}(h\_{t-1} + x\_t/\lambda)$. Rearranging yields the exact discrete linear recurrence:

$$
\begin{aligned}
h\_t &= \bar{a}\\, h\_{t-1} + \bar{b}\\, x\_t, \\
\bar{a} &= e^{\Delta \lambda}, \qquad
\bar{b} = \frac{e^{\Delta \lambda} - 1}{\lambda}.
\end{aligned}
$$

<p align="right">(12.4.3)</p>

<a id="eq_zoh" name="eq_zoh"></a>

When $\lambda = -1$, we have $\bar{b} = 1 - \bar{a}$, so [Eq. 12.4.3](#eq_zoh) becomes the convex combination $h\_t = \bar{a}\\, h\_{t-1} + (1 - \bar{a})\\, x\_t$, identical to the minimal GRU update ([The Minimal GRU](#subsec_mingru)) with $\bar{a} = e^{-\Delta}$ acting as the update gate. The step size $\Delta$ directly controls memory length: at $\lambda = -1$, $\Delta = 0.01$ gives $\bar{a} = 0.990$ (half-life 69 steps), $\Delta = 0.1$ gives $\bar{a} = 0.905$ (half-life 7 steps), and $\Delta = 1$ gives $\bar{a} = 0.37$.

Parameterizing $\lambda = -e^\theta \lt  0$ and $\Delta \gt  0$ guarantees $\bar{a} = e^{\Delta\lambda} \in (0, 1)$, just like a sigmoid gate. What is new is the factored structure of the half-life $\ln 2 / (\Delta|\lambda|)$ (Figure: Zero-order hold turns a real rate $\lambda \lt  0$ into a decay per step…): the $N$ rates $\lambda\_1, \ldots, \lambda\_N$ spread the states of a channel across distinct relative timescales, while the single channel step size $\Delta$ dilates or compresses all $N$ timescales together.

![Zero-order hold turns a real rate $\lambda \lt  0$ into a decay per step $\bar{a} = e^{-\Delta|\lambda|}$, which depends only on the product $\Delta|\lambda|$. The labels give the half-life in steps, $\ln 2 / (\Delta|\lambda|)$. The shaded band is the range that the S4D initialization covers, with $\Delta$ between 0.001 and 0.1 and $|\lambda|$ between 1 and 16.](img/mdl-modernrnn-discretization.svg)

<a id="fig_ssm_discretization" name="fig_ssm_discretization"></a>

For a diagonal $\mathbf{A}$, ZOH applies elementwise: $\bar{a}\_n = e^{\Delta \lambda\_n}$ and $\bar{b}\_n = (e^{\Delta \lambda\_n} - 1) b\_n / \lambda\_n$ (computed via `expm1` to avoid catastrophic cancellation when $\Delta\lambda\_n$ is small; for the dense matrix exponential $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$, see [Linear Systems with an Input](35_chapter_mdl-dynamics-01-notation.md#subsec_mdl-ode-driven-linear)).

Real-valued S4D initializes $\lambda\_n = -n$ for $n = 1, \ldots, N$ (the diagonal of the HiPPO legendre projection matrix (Gu et al., 2020)) and draws each channel's step size $\Delta$ log-uniformly from $[0.001, 0.1]$. With $N = 16$, initial half-lives span from under half a step ($\Delta = 0.1, \lambda = -16$) to 693 steps ($\Delta = 0.001, \lambda = -1$), covering the shaded band of Figure: Zero-order hold turns a real rate $\lambda \lt  0$ into a decay per step… before a single gradient step is taken.

#### The Convolutional Form <a id="subsec_ssm-conv" name="subsec_ssm-conv"></a>

When $\bar{a}\_n$, $\bar{b}\_n$, and $\mathbf{C}$ do not vary with token position $t$, the system is *linear time-invariant* (LTI). Unrolling [Eq. 12.4.3](#eq_zoh) from $\mathbf{h}\_0 = \mathbf{0}$ shows that state $n$ accumulates $\sum\_{k \ge 0} \bar{a}\_n^k \bar{b}\_n x\_{t-k}$, and the readout $\mathbf{C}$ sums the $N$ states into a single *causal convolution*:

$$
\begin{aligned}
y\_t &= \sum\_{k=0}^{t-1} K\_k\\, x\_{t-k} + D x\_t, \\
K\_k &= \sum\_{n=1}^{N} c\_n \bar{a}\_n^k \bar{b}\_n.
\end{aligned}
$$

<p align="right">(12.4.4)</p>

<a id="eq_ssm_kernel" name="eq_ssm_kernel"></a>

Each channel's impulse response $\mathbf{K} = (K\_0, K\_1, \ldots)$ is a linear combination of $N$ decaying exponentials. A time-invariant SSM therefore admits three equivalent views (Figure: Three forms of one state space model):

1. **Continuous-time ODE**, where parameters specify rates and step sizes;
2. **Discrete recurrence**, used during autoregressive generation in $O(1)$ time and state per token;
3. **Causal convolution**, evaluated across all $T$ training positions in $O(T \log T)$ work via the Fast Fourier Transform (FFT). S4 (Gu et al., 2022) used this convolutional view to solve the 16,384-step Path-X benchmark. Note that the convolutional view requires time-invariant dynamics, whereas the parallel scan of [Section 12.3](#sec_linear-recurrence) works even when decays vary per token.

![Three forms of one state space model. Left: the continuous-time state responds to an input pulse. Middle: the discretized system is a linear recurrence, one step per token. Right: unrolled, the same system is a causal convolution whose kernel is the response to a single pulse.](img/mdl-modernrnn-ssm-views.svg)

<a id="fig_ssm_views" name="fig_ssm_views"></a>

#### Timescales and Learned Kernels <a id="timescales-and-learned-kernels" name="timescales-and-learned-kernels"></a>

What does a multi-state diagonal SSM add beyond setting a minGRU's initial gate biases to match S4D's decays? First, the single step size $\Delta$ per channel scales all $N$ timescales together, which [Section 12.5](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_mamba) will make input-dependent. Second, combining $N$ states via the readout $\mathbf{C}$ lets each channel shape a convolutional kernel $K\_k = \sum\_{n=1}^N c\_n \bar{a}\_n^k \bar{b}\_n$ that is a sum of $N$ exponentials rather than a single monotone decay.

How closely can $N$ real exponentials approximate a non-monotone delay kernel? Suppose a channel needs to read the input from 20 steps back: either a sharp spike ($K\_{20} = 1$, zero elsewhere) or a smooth Gaussian bump around lag 20. A single state ($N = 1$) always peaks at lag $0$. Below we fit the readout weights $\mathbf{c}$ of $N \in \\{1, 4, 16\\}$ states (at S4D rates $\lambda\_n = -n$ and fixed $\Delta = 0.05$) by least squares and inspect both the relative residual error $\\|\mathbf{K} - \textrm{target}\\| / \\|\textrm{target}\\|$ and the magnitude of the required readout weights $|\mathbf{c}|\_\infty$.

<a id="ssm-what-the-continuous-time-view-adds" name="ssm-what-the-continuous-time-view-adds"></a>

```python
def fit_kernel(N, target, dt=0.05):
    """Fit the readout c of N states at S4D's rates to a target kernel."""
    rate = -np.arange(1., N + 1)
    a_bar, b_bar = np.exp(dt * rate), np.expm1(dt * rate) / rate
    basis = a_bar ** np.arange(len(target))[:, None] * b_bar  # K = basis @ c
    c = np.linalg.lstsq(basis, target, rcond=None)[0]
    K = basis @ c
    return K, c, np.linalg.norm(K - target) / np.linalg.norm(target)

k = np.arange(100)
spike = (k == 20).astype(float)      # Exactly the input 20 steps back
bump = np.exp(-(k - 20) ** 2 / 32)   # About 20 steps back, give or take 4
print(' N  peak  spike |c|  spike residual  bump |c|  bump residual')
for N in [1, 4, 16]:
    K, c, spike_error = fit_kernel(N, spike)
    _, c_bump, bump_error = fit_kernel(N, bump)
    print(f'{N:2d}  {K.argmax():4d}  {np.abs(c).max():9.0e}  '
          f'{spike_error:14.2f}  {np.abs(c_bump).max():8.0e}  '
          f'{bump_error:13.2f}')
```

With $N = 1$, the kernel peaks at lag 0 and misses both targets. With $N = 16$, the peak shifts to lag 20 and fits the smooth bump to 0.03 relative error, while the sharp spike remains poorly approximated (0.89 error). Look at `|c|`, however: achieving that fit with real exponentials requires readout weights around $10^{11}$ of alternating sign that nearly cancel, because real exponentials $e^{-n\Delta k}$ are severely ill-conditioned as a basis. Gradient descent from order-one weights cannot reach such cancellation, so real-valued SSM kernels remain broad averages over time windows (whereas complex oscillatory rates $\lambda = -\alpha + i\omega$ provide an orthogonal Fourier-like basis; see Exercise 3).

### A Diagonal State Space Layer <a id="subsec_s4d" name="subsec_s4d"></a>

#### The S4D Layer <a id="the-s4d-layer" name="the-s4d-layer"></a>

The `S4D` layer maintains $N$ real states for each of its $d$ channels. It parameterizes rates as $\lambda\_n = -e^{\theta\_n} \lt  0$ (`log_neg_rate`) and step sizes via `log_dt`, fixes $\mathbf{B} = \mathbf{1}$ (since only the product $b\_n c\_n$ enters [Eq. 12.4.4](#eq_ssm_kernel) and $\mathbf{C}$ is learned), and computes $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$ in `discretize` via [Eq. 12.4.3](#eq_zoh).

<a id="ssm-the-s4d-layer-1" name="ssm-the-s4d-layer-1"></a>

```python
class S4D(nn.Module):  #@save
    """A diagonal state space layer: N states per channel, fixed dynamics."""
    def __init__(self, num_hiddens, num_states=16, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        d, N = num_hiddens, num_states
        # lambda_n = -n for n = 1..N, stored as log(-lambda) to stay negative
        self.log_neg_rate = nn.Parameter(
            torch.log(torch.arange(1., N + 1)).repeat(d, 1))
        self.log_dt = nn.Parameter(  # Log-uniform in [dt_min, dt_max]
            torch.rand(d, 1) * math.log(dt_max / dt_min) + math.log(dt_min))
        self.C = nn.Parameter(torch.randn(d, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(d))

    def discretize(self):
        """Zero-order hold with B = 1: decays a_bar and input weights b_bar."""
        rate = -torch.exp(self.log_neg_rate)  # (d, N)
        dt_rate = torch.exp(self.log_dt) * rate
        return torch.exp(dt_rate), torch.expm1(dt_rate) / rate
```

During training, the forward pass forms the length-$T$ kernel [Eq. 12.4.4](#eq_ssm_kernel) for every channel and performs causal convolution via a zero-padded length-$2T$ FFT (preventing circular wrap-around).

<a id="ssm-the-s4d-layer-2" name="ssm-the-s4d-layer-2"></a>

```python
@d2l.add_to_class(S4D)  #@save
def forward(self, X):  # X: (batch_size, num_steps, d)
    T = X.shape[1]
    a_bar, b_bar = self.discretize()
    # All powers a_bar^k for k < T: d * N * T numbers held in memory
    powers = a_bar.unsqueeze(-1) ** torch.arange(T, device=X.device)
    K = ((self.C * b_bar).unsqueeze(-1) * powers).sum(1)  # Kernel, (d, T)
    Y = torch.fft.irfft(torch.fft.rfft(X, n=2 * T, dim=1) *
                        torch.fft.rfft(K.T, n=2 * T, dim=0), n=2 * T, dim=1)
    return Y[:, :T] + self.D * X
```

During autoregressive generation, `step` advances the $d \times N$ recurrent state by one token in $O(dN)$ time and constant memory.

<a id="ssm-the-s4d-layer-3" name="ssm-the-s4d-layer-3"></a>

```python
@d2l.add_to_class(S4D)  #@save
def step(self, x, h):
    """One step: x is (batch_size, d); the state h is (batch_size, d, N)."""
    a_bar, b_bar = self.discretize()
    h = a_bar * h + b_bar * x.unsqueeze(-1)
    return (h * self.C).sum(-1) + self.D * x, h
```

Let us verify that the FFT convolution, the parallel `linear_scan`, and sequential `step` evaluation agree to single-precision floating-point tolerance.

<a id="ssm-the-s4d-layer-4" name="ssm-the-s4d-layer-4"></a>

```python
layer = S4D(8, num_states=4)
X = torch.randn(2, 50, 8)  # (batch_size, num_steps, d)
with torch.no_grad():
    a_bar, b_bar = layer.discretize()
    H = d2l.linear_scan(a_bar, b_bar * X.unsqueeze(-1))  # (batch, T, d, N)
    Y_scan = (H * layer.C).sum(-1) + layer.D * X
    h, Y_step = torch.zeros(2, 8, 4), []
    for x in X.unbind(1):
        y, h = layer.step(x, h)
        Y_step.append(y)
    Y_conv = layer(X)
Y_step = torch.stack(Y_step, 1)
print(f'convolution vs scan: {(Y_conv - Y_scan).abs().max():.1e}, '
      f'convolution vs steps: {(Y_conv - Y_step).abs().max():.1e}')
```

All three views match to $\sim 10^{-7}$. Notice that for LTI layers, the FFT convolution avoids materializing the four-dimensional $(B, T, d, N)$ intermediate state tensor across the batch, requiring only the $(d, N, T)$ kernel powers.

#### Long-Range Recall <a id="long-range-recall" name="long-range-recall"></a>

To test whether initial timescales govern long-range memory, we return to the delayed recall benchmark of [Section 12.1](#sec_lstm) at delays of $T = 100$ and $T = 1{,}000$ steps, using identical blank fillers (`blank_fillers=True`) so the task tests pure retention duration rather than content-based filtering ([Section 12.5](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_mamba)).

We compare four configurations, which cross the layer with its initial timescales (Figure: The four configurations of the long-range recall experiment: two…):

1. **Default `minGRU`**, whose gates start near $1/2$;
2. **Default `S4D`** ($d = 64, N = 16$, $\Delta \in [0.001, 0.1]$, half-lives up to 693 steps);
3. **`S4D, short timescales`**, initialized with $\Delta \in [0.1, 1.0]$ so no initial half-life exceeds 7 steps;
4. **`minGRU, S4D timescales`**, whose update-gate biases are initialized via `init_timescales` so $\sigma(b) = e^{-\Delta}$ with $\Delta \in [0.001, 0.1]$ ($b = -\log(e^\Delta - 1)$), matching the slowest state of each S4D channel.

![The four configurations of the long-range recall experiment: two layers (minGRU and S4D), each with short and with long initial timescales. Every cell gives the slowest half-life at initialization and the fraction of a stored value that this slowest state still holds after the delay of 1,000 steps. If the timescales decide the outcome, the columns will differ; if the layer does, the rows will.](img/mdl-modernrnn-recall-grid.svg)

<a id="fig_ssm-recall-design" name="fig_ssm-recall-design"></a>

<a id="ssm-long-range-recall-1" name="ssm-long-range-recall-1"></a>

```python
def init_timescales(layer, dt_min=1e-3, dt_max=1e-1):  #@save
    """Start a minGRU's gates at the decays exp(-dt) of S4D."""
    dt = dt_min * (dt_max / dt_min) ** torch.rand(layer.W_z.bias.shape)
    with torch.no_grad():  # sigmoid(b) = exp(-dt)
        layer.W_z.bias.copy_(-torch.log(torch.expm1(dt)))
    return layer
```

We train two seeds of each model via `d2l.train_delayed_recall` (1,500 steps of Adam at learning rate $3 \times 10^{-3}$) and also print the slowest half-life $\ln 2 / \min\_{d,n}(\Delta|\lambda\_n|)$ after training for the two S4D variants.

<a id="ssm-long-range-recall-2" name="ssm-long-range-recall-2"></a>

```python
# (layer, embedding width): S4D keeps its width; the minGRUs map 32 to 64
layers = {
    'minGRU': lambda: (d2l.MinGRU(32, 64), 32),
    'S4D': lambda: (S4D(64), 64),
    'S4D, short timescales': lambda: (S4D(64, dt_min=0.1, dt_max=1.0), 64),
    'minGRU, S4D timescales': lambda: (
        init_timescales(d2l.MinGRU(32, 64)), 32)}

def recall(make_layer, T):
    """Train a fresh model at delay T; return its test accuracy and layer."""
    layer, num_inputs = make_layer()
    model = d2l.RecallModel(layer, 64, num_inputs=num_inputs)
    return d2l.train_delayed_recall(model, T, blank_fillers=True), layer

def slowest_half_life(layer):  # ln 2 / min(dt |lambda|), in steps
    rates = torch.exp(layer.log_dt + layer.log_neg_rate).detach()
    return math.log(2) / rates.min().item()

runs = {name: {T: [recall(make_layer, T) for _ in range(2)]  # Two runs each
               for T in [100, 1000]} for name, make_layer in layers.items()}
print(f"{'accuracy':23s} {'T=100':^11s}  {'T=1000':^11s}")
for name, by_T in runs.items():
    print(f'{name:23s}', '  '.join(' '.join(f'{acc:5.2f}' for acc, _ in r)
                                   for r in by_T.values()))
print('slowest half-life after training, in steps')
for name in ['S4D', 'S4D, short timescales']:
    print(f'{name:23s}', '  '.join(' '.join(
        f'{slowest_half_life(layer):5.0f}' for _, layer in r)
        for r in runs[name].values()))
```

The outcome tracks initial timescales rather than layer class: at $T = 1{,}000$, both `S4D` and `minGRU, S4D timescales` achieve 100% accuracy across all runs, whereas default `minGRU` and `S4D, short timescales` remain stuck at chance ($0.12$). Notice why `S4D, short timescales` still succeeds at $T = 100$: even though its slowest initial half-life is 7 steps, the attenuation over 99 steps is $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$, which remains above float32 precision and supplies enough gradient signal for Adam to stretch the slowest half-life to 100–200 steps. Over 999 steps, however, $e^{-100} \approx 10^{-44}$ vanishes below machine precision, leaving the slowest half-life frozen near 7 steps.

Yet time-invariant dynamics have a fundamental blind spot: every token at lag $k$ receives the exact same weight $K\_k$, regardless of whether that token was a crucial symbol or an uninformative filler. In [Section 12.5](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_mamba), we combine S4D's multi-timescale state bank with input-dependent selection by letting each token choose its own step size $\Delta\_t$.

### Summary <a id="summary-4" name="summary-4"></a>

Discretizing a continuous-time diagonal state space model $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ with rates $\lambda\_n \lt  0$ under zero-order hold at step size $\Delta$ yields a linear recurrence with decays $\bar{a}\_n = e^{\Delta\lambda\_n}$ and half-lives $\ln 2 / (\Delta|\lambda\_n|)$. Initializing $\lambda\_n = -n$ and drawing $\Delta$ log-uniformly across $[0.001, 0.1]$ equips each channel of `S4D` with $N$ exponentially decaying states spanning half-lives from under 1 step to nearly 700 steps. Because its parameters are time-invariant, `S4D` can be evaluated equivalently as an $O(1)$-state recurrence at inference time or as a causal convolution via the FFT during training. On 1,000-step delayed recall, starting with long-timescale decays (whether in `S4D` or transferred to `minGRU` gate biases) is the decisive factor that enables learning, though fixed dynamics still cannot selectively ignore irrelevant inputs.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. [code] **Discretization rules.** The zero-order hold is one of several
   ways to turn [Eq. 12.4.1](#eq_ssm_scalar) into a recurrence. The forward Euler
   rule uses $\bar{a} = 1 + \Delta\lambda$, the backward Euler rule
   $\bar{a} = 1/(1 - \Delta\lambda)$, and the bilinear rule $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$
   ([Stiffness and Implicit Methods](35_chapter_mdl-dynamics-02-numerical-solvers.md#sec_mdl-stiffness-implicit) studies the two Euler rules as
   solvers of a differential equation).
    1. For each rule, find the step sizes $\Delta$ for which every
       $\lambda \lt  0$ gives $|\bar{a}| \lt  1$. Which rule can make a stable
       continuous system unstable?
    1. Show that backward Euler with $\lambda = -1$ gives the update $h\_t =
       z h\_{t-1} + (1 - z) x\_t$ with $z = \sigma(-\log\Delta)$, the blend of
       a GRU whose update gate has the negative logarithm of the step size as
       its pre-activation.
    1. Simulate the response of each rule to a unit step input for
       $\lambda = -1$ and $\Delta \in \\{0.1, 1, 3\\}$, and compare with the
       exact solution $1 - e^{-t}$.

1. [code] **Delays and kernels.** Use `fit_kernel` to study which memories
   $N$ real exponentials can represent.
    1. Fit a unit spike at delays 5, 20, and 50 with $N = 16$ states and
       $\Delta = 0.05$. How does the error change with the delay? Relate
       your answer to the half-lives of the slowest and the fastest state.
    1. Fit the spike at delay 20 for step sizes $\Delta$ between 0.01 and
       0.2. Which $\Delta$ fits best? What does this suggest about how a
       trained S4D should set the step size of a channel that needs a
       memory of a particular length?
    1. Fit $\mathbf{c}$ by gradient descent from zero (Adam, a few thousand
       steps) instead of least squares. How close do you come to the
       least-squares error for the bump, and for the spike? What do the
       weights of the least-squares fits predict?

1. [code] **Complex rates.** A state with the complex rate $\lambda =
   -\alpha + i\omega$, $\alpha \gt  0$, decays while it rotates.
    1. Show that the zero-order hold gives $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$, and that two states with conjugate rates, input
       weights, and readout weights contribute a real kernel $K\_k = r\\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$ for some $r \ge 0$
       and $\varphi$. How many real parameters does such a pair have, and
       how many does a pair of real states have?
    1. Which kernels can such pairs represent that real rates cannot? Think
       of an input that repeats with a fixed period.
    1. Change `fit_kernel` to use the complex rates $\lambda\_m = -1/2 + i\pi
       m$ for $m = 0, \ldots, N-1$ (the S4D-Lin initialization of
       Gu et al. (2022)) and to fit the real part of the
       kernel. For the spike at delay 20, compare the error and the size of
       the weights with the fit of real rates, and explain the difference.

1. [code] **Convolution by the FFT.** The forward pass of `S4D` pads the
   sequence and the kernel to length $2T$ before the FFT.
    1. Remove the padding, so that the FFT has length $T$, and compare the
       outputs with those of `step`. Which outputs are wrong, and what has
       been added to them?
    1. What is the shortest padded length that gives the exact causal
       convolution? Why do implementations often round it up to a power of
       two?

[Discussions](https://d2l.discourse.group/t/36781)

