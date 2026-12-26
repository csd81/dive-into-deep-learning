# Transformers <a id="chap_transformers" name="chap_transformers"></a>

## Table of Contents

- [The Transformer Block](#sec_transformer-block)
  - [Components of a Transformer Block](#components-of-a-transformer-block)
  - [Normalization](#normalization)
    - [Pre-Norm vs. Post-Norm](#pre-norm-vs-post-norm)
    - [Signal Propagation and Token Collapse at Initialization](#subsec_signal-propagation)
    - [Gradients at Initialization](#gradients-at-initialization)
    - [RMSNorm](#subsec_rmsnorm)
    - [Query--Key Normalization (QK-Norm)](#subsec_qk-norm)
  - [The Feed-Forward Network: From GELU to SwiGLU](#the-feed-forward-network-from-gelu-to-swiglu)
  - [A Configurable `TransformerBlock`](#a-configurable-transformerblock)
    - [Parameter Count](#parameter-count)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Decoder-Only Language Models (GPT)](#sec_gpt)
  - [From Blocks to a Language Model](#subsec_gpt-blocks-to-lm)
  - [Training a Byte-Level GPT on WikiText-103](#subsec_gpt-training)
    - [The Autoregressive Objective](#subsec_gpt-objective)
    - [The Training Recipe (`LMOptimizer`)](#the-training-recipe-lmoptimizer)
  - [Controlled Comparisons](#subsec_gpt-comparisons)
    - [Run-to-Run Spread and FFN Activation (`SwiGLU` vs. `GELU`)](#subsec_gpt-run-to-run)
    - [Comparing Against a Matched Recurrent Baseline](#subsec_gpt-rnn-baseline)
  - [Sampling from the Model](#subsec_gpt-sampling)
  - [Loading Pretrained GPT-2 (`124M`)](#subsec_gpt-loading)
  - [The Modern Recipe](#sec_modern-recipe)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [The KV Cache and Cache Reduction](#sec_kv-cache)
  - [From Recomputation to Caching](#from-recomputation-to-caching)
    - [The Cached Forward Pass](#subsec_kv-cache-cached-forward)
    - [Checking Exact Equivalence](#subsec_kv-cache-same-logits)
    - [Measuring the Quadratic-to-Linear Speedup](#subsec_kv-cache-speedup)
  - [Memory Capacity and the Hardware Roofline](#subsec_kv-cache-memory)
    - [Prefill vs. Decode on the Roofline](#subsec_kv-cache-prefill-decode)
    - [Batched Decoding](#subsec_kv-cache-batching)
  - [Shrinking the KV Cache](#sec_kv-cache-reduction)
    - [Axis 1: Grouped-Query Attention and Checkpoint Uptraining](#subsec_kv-cache-gqa-quality)
    - [Axis 2: Low-Rank Key--Value Projections](#subsec_kv-cache-low-rank)
    - [Axis 3: Sliding Windows and Attention Sinks](#subsec_kv-cache-sinks)
  - [Comparison of Cache-Reduction Methods](#comparison-of-cache-reduction-methods)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Encoders, Decoders, and Cross-Attention](#sec_transformer)
  - [Encoder, Decoder, and Encoder--Decoder Architectures](#encoder-decoder-and-encoder-decoder-architectures)
  - [Bidirectional Context and Masked-Token Prediction](#bidirectional-context-and-masked-token-prediction)
    - [A Bidirectional Encoder](#a-bidirectional-encoder)
    - [The Masked Language Modeling (MLM) Objective](#the-masked-language-modeling-mlm-objective)
    - [Loss by Available Context](#subsec_mlm-loss-by-position)
  - [Cross-Attention in an Encoder--Decoder](#cross-attention-in-an-encoder-decoder)
    - [A Sequence-to-Sequence Task with Known Alignment](#subsec_reversal-task)
    - [The Decoder Block and `EncoderDecoder`](#the-decoder-block-and-encoderdecoder)
    - [Training and Autoregressive Decoding](#training-and-autoregressive-decoding)
    - [Reading Cross-Attention Alignment](#subsec_reading-alignment)
  - [Cross-Attention as an Interface: Fixed-Size Latent Bottlenecks](#cross-attention-as-an-interface-fixed-size-latent-bottlenecks)
  - [Choosing Among the Three Wirings](#subsec_encdec-choosing)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Vision Transformer (ViT)](#sec_vision-transformer)
  - [Patches as Tokens (`PatchEmbedding`)](#patches-as-tokens-patchembedding)
  - [The Vision Transformer Architecture](#the-vision-transformer-architecture)
    - [The Encoder Block (`ViTBlock`)](#the-encoder-block-vitblock)
    - [The `<cls>` Token, Position Embeddings, and `ViT`](#the-token-position-embeddings-and-vit)
  - [Training on Fashion-MNIST](#training-on-fashion-mnist)
    - [A First Run](#subsec_vit-first-run)
    - [The Role of Spatial Position and Learned 2D Grid Topology](#subsec_vit-pos-grid)
  - [Comparison with a Parameter-Matched Convolutional Network](#subsec_vit-cnn-baseline)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Scaling Laws](#sec_scaling-laws)
  - [Counting Parameters ($N \approx 12 L d^2$) and FLOPs ($C \approx 6 N D$)](#counting-parameters-n-12-l-d-2-and-flops-c-6-n-d)
    - [Blocks vs. Embeddings](#blocks-vs-embeddings)
    - [Six FLOPs per Parameter and Token ($C \approx 6 N D$)](#six-flops-per-parameter-and-token-c-6-n-d)
    - [Checking the Arithmetic Against Hardware Counters](#subsec_scaling-laws-checking)
  - [A Miniature Scaling Study on WikiText-103](#a-miniature-scaling-study-on-wikitext-103)
    - [Five Model Sizes Across Three Data Budgets](#subsec_scaling-laws-five-sizes)
    - [Loss Against Model Size, Data Budget, and Compute](#loss-against-model-size-data-budget-and-compute)
  - [Compute-Optimal Allocation (Chinchilla Scaling)](#compute-optimal-allocation-chinchilla-scaling)
    - [The Chinchilla Parametric Law](#the-chinchilla-parametric-law)
    - [The Compute-Optimal Split ($N^*(C)$ and $D^*(C)$)](#the-compute-optimal-split-n-c-and-d-c)
    - [Training Past the Chinchilla Optimum for Inference](#training-past-the-chinchilla-optimum-for-inference)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Mixture of Experts (MoE)](#sec_moe)
  - [Conditional Computation: Stored vs. Active Parameters](#subsec_moe-conditional)
  - [A Mixture-of-Experts Layer](#a-mixture-of-experts-layer)
    - [Top-$k$ Routing](#top-k-routing)
    - [Dispatching Tokens to Fixed-Capacity Expert Buffers](#dispatching-tokens-to-fixed-capacity-expert-buffers)
  - [Routing Collapse and Load Balancing](#routing-collapse-and-load-balancing)
    - [Uneven Load and Positive Feedback](#subsec_moe-init-load)
    - [Two Solutions: Auxiliary Balancing Loss vs. Loss-Free Bias Controller](#two-solutions-auxiliary-balancing-loss-vs-loss-free-bias-controller)
    - [Load-Balancing Methods Compared](#subsec_moe-balance-comparison)
  - [Mixture-of-Experts Language Models](#mixture-of-experts-language-models)
    - [MoE GPT vs. Dense GPT at Matched Active Parameters](#subsec_moe-gpt)
    - [Fine-Grained and Shared Experts in Released Models](#subsec_moe-fine-grained)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Further Reading](#sec_transformers-further-reading)
  - [Normalization Placement and Residual Stream Variants](#normalization-placement-and-residual-stream-variants)
  - [Feed-Forward Networks and Activation Functions](#feed-forward-networks-and-activation-functions)
  - [Long-Context Inference and Cache Compression](#long-context-inference-and-cache-compression)
  - [Encoders, Cross-Attention, and Vision Backbones](#encoders-cross-attention-and-vision-backbones)
  - [Scaling Laws and Mixture-of-Experts Design](#scaling-laws-and-mixture-of-experts-design)

[Chapter 10](16_chapter_attention.md#chap_attention) developed the multi-head attention layer, positional encodings, and attention variants that scale to long contexts. Attention alone, however, is only a token-mixing operator: without per-token nonlinear transformations, residual connections, and normalization, stacking attention layers does not yield a trainable deep network. This chapter assembles attention into complete **Transformer** architectures (Vaswani et al., 2017) and studies how they are trained, served, and scaled.

We begin by building and training the causal stack from the ground up. [Section 11.1](#sec_transformer-block) pairs multi-head attention with a position-wise feed-forward network inside a pre-norm residual stream (`RMSNorm` and `SwiGLU`), showing why residual projection scaling ($1/\sqrt{2L}$) and query--key normalization keep signal norms and attention logits bounded across depth. [Section 11.2](#sec_gpt) stacks these causal blocks between token embeddings and a weight-tied language-modeling head, trains a byte-level GPT on WikiText-103 against a matched recurrent baseline, loads pretrained GPT-2 weights (`124M`) to examine temperature and top-$k$ sampling, and distills the architectural recipe shared by modern open-weights LLMs ([The Modern Recipe](#sec_modern-recipe)). Because naive autoregressive generation recomputes the entire prefix at every step, [Section 11.3](#sec_kv-cache) introduces the key--value cache, contrasts compute-bound prefill with memory-bandwidth-bound decode on the hardware roofline, and compresses the cache across head count (grouped-query and multi-query attention), channel width (low-rank key--value projections), and sequence length (sliding windows with attention sinks).

Not every task is causal text generation. [Section 11.4](#sec_transformer) contrasts causal decoders with bidirectional encoders trained via masked language modeling (Devlin et al., 2018) and sequence-to-sequence encoder--decoders coupled by cross-attention, including fixed-size latent bottlenecks (Jaegle et al., 2021). [Section 11.5](#sec_vision-transformer) then applies the bidirectional encoder directly to images by projecting non-overlapping pixel patches into token embeddings (Dosovitskiy et al., 2021), comparing learned 2D positional structure and data efficiency against a parameter-matched ResNet.

Finally, we turn to scaling and conditional computation. [Section 11.6](#sec_scaling-laws) counts parameters ($N \approx 12 L d^2$) and training FLOPs ($C \approx 6 N D$), trains a 15-model grid, uses the published Chinchilla power-law fits (Kaplan, 2020; Hoffmann, 2022) to draw IsoFLOP curves and the compute-optimal split, and explains why lifetime inference cost pushes modern pretraining toward smaller models trained far past the Chinchilla token-per-parameter ratio. [Section 11.7](#sec_moe) decouples stored parameter capacity from per-token FLOPs by replacing the dense feed-forward network with a bank of routed experts (Shazeer et al., 2017; Fedus, 2022), comparing auxiliary-loss balancing against loss-free router bias control (Wang et al., 2024), and [Further Reading](#sec_transformers-further-reading) surveys extensions across normalization placement, latent attention, and speculative decoding.

## The Transformer Block <a id="sec_transformer-block" name="sec_transformer-block"></a>

Self-attention ([Chapter 10](16_chapter_attention.md#chap_attention)) mixes information across sequence positions: each token's output is a weighted average of value vectors from the positions it attends to. On its own, however, an attention layer applies only linear projections ($W_Q, W_K, W_V, W_O$) around the weighted sum. Without a position-wise nonlinearity, residual connections, and normalization, stacking attention layers cannot build hierarchical per-token features or propagate signals reliably across dozens of layers.

The **Transformer block** (Vaswani et al., 2017) pairs multi-head attention with a position-wise **feed-forward network (FFN)**, wraps each sublayer in an additive **residual connection** (He et al., 2016), and stabilizes activations with **layer normalization** ([Figure: The transformer block: attention and a position-wise FFN read from…](#fig_transformer-block)). Three design upgrades separate modern blocks from the original 2017 Transformer:

1. **Normalization placement:** Moving normalization from the residual stream itself (**post-norm**) to the input of each sublayer (**pre-norm**) preserves an unattenuated identity path across depth.
2. **Normalization form:** Replacing mean-centered `LayerNorm` with root-mean-square normalization (**`RMSNorm`**) and optional per-head **query--key normalization (`QK-Norm`)** bounds activations and attention logits with less memory-bandwidth overhead.
3. **Gated feed-forward networks:** Replacing the two-matrix ReLU/GELU MLP ($d_{\textrm{ff}} = 4d$) with a gated **`SwiGLU`** network ($d_{\textrm{ff}} \approx \frac{8}{3}d$) improves representation quality at the exact same $8d^2$ parameter and FLOP budget.

<a id="transformer-block-the-transformer-block" name="transformer-block-the-transformer-block"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Components of a Transformer Block <a id="components-of-a-transformer-block" name="components-of-a-transformer-block"></a>

A Transformer block operates on a shared **residual stream** $\mathbf{X} \in \mathbb{R}^{B \times n \times d}$ ([Section 10.7](16_chapter_attention.md#sec_what-attention-computes)). Rather than overwriting $\mathbf{X}$, two consecutive sublayers read from the stream, compute an update, and add their result back:

- **Multi-head attention (token mixing)** is the only place where sequence positions interact: each token queries the sequence ([Section 10.3](16_chapter_attention.md#sec_multihead-attention)) and adds the retrieved context vector to its stream.
- **Position-wise feed-forward network (channel mixing)** applies the same MLP independently to each token vector $\mathbf{x}_i \in \mathbb{R}^d$, transforming the features accumulated by attention. Roughly two-thirds of a dense block's parameters reside in the FFN.

In the **pre-norm** arrangement used by modern Transformers ([Figure: The transformer block: attention and a position-wise FFN read from…](#fig_transformer-block)), each sublayer normalizes its own input before computing its update:

$$
\begin{aligned}
\mathbf{H} &= \mathbf{X} + \textrm{Attn}\!\bigl(\textrm{Norm}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \mathbf{H} + \textrm{FFN}\!\bigl(\textrm{Norm}(\mathbf{H})\bigr).
\end{aligned}
$$

<p align="right">(11.1.1)</p>

<a id="eq_preln-block" name="eq_preln-block"></a>

![The transformer block: attention and a position-wise FFN read from the residual stream and add their results back. Left, the 2017 arrangement: normalization sits on the stream itself, after each addition. Right, the modern arrangement: normalization moves onto each branch, and the stream runs uninterrupted from input to output.](img/mdl-transformers-block-anatomy.svg)

<a id="fig_transformer-block" name="fig_transformer-block"></a>

### Normalization <a id="normalization" name="normalization"></a>

#### Pre-Norm vs. Post-Norm <a id="pre-norm-vs-post-norm" name="pre-norm-vs-post-norm"></a>

The original 2017 Transformer (Vaswani et al., 2017) and BERT (Devlin et al., 2018) used **post-norm**, placing normalization *on the residual stream itself* after each addition:

$$
\begin{aligned}
\mathbf{H} &= \textrm{Norm}\!\bigl(\mathbf{X} + \textrm{Attn}(\mathbf{X})\bigr), \\
\mathbf{Y} &= \textrm{Norm}\!\bigl(\mathbf{H} + \textrm{FFN}(\mathbf{H})\bigr).
\end{aligned}
$$

<p align="right">(11.1.2)</p>

<a id="eq_postln-block" name="eq_postln-block"></a>

Why did modern architectures switch from [Eq. 11.1.2](#eq_postln-block) to [Eq. 11.1.1](#eq_preln-block)? We can see the difference directly at initialization without training a single step, using a minimal block `MiniBlock` whose flag `pre_norm` switches between the two arrangements:

<a id="transformer-block-two-arrangements" name="transformer-block-two-arrangements"></a>

```python
class MiniBlock(nn.Module):
    """Attention + MLP on a residual stream; norm placement as a flag."""
    def __init__(self, num_hiddens, pre_norm):
        super().__init__()
        self.pre_norm = pre_norm
        self.attention = d2l.MultiHeadAttention(num_hiddens, 4)
        self.W_1 = nn.Linear(num_hiddens, 4 * num_hiddens)
        self.W_2 = nn.Linear(4 * num_hiddens, num_hiddens)
        self.norm1 = nn.LayerNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.LayerNorm(num_hiddens, eps=1e-5)

    def ffn(self, X):  # exact GELU
        return self.W_2(F.gelu(self.W_1(X)))

    def forward(self, X):
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.attention(Y, Y, Y)
            return X + self.ffn(self.norm2(X))
        X = self.norm1(X + self.attention(X, X, X))
        return self.norm2(X + self.ffn(X))
```

#### Signal Propagation and Token Collapse at Initialization <a id="subsec_signal-propagation" name="subsec_signal-propagation"></a>

Consider passing a batch of random unit-variance token vectors $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times n \times d}$ through $L = 32$ freshly initialized blocks. The function `signal_stats` below draws every weight matrix of the stack afresh, with Xavier initialization as in the 2017 Transformer, or with $\mathcal{N}(0, \textrm{std}^2)$ entries if `std` is given. At each block $\ell \in \{1, \dots, L\}$, we track three quantities:

1. **Stream standard deviation** across all entries of $\mathbf{X}^{(\ell)}$;
2. **Token spread**, measured as the standard deviation across the $n$ sequence positions (which vanishes if all $n$ tokens collapse onto the same vector); and
3. **Query gradient norm** $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ flowing back from a unit scalar loss at the top of the stack:

<a id="transformer-block-signal-propagation-at-initialization-1" name="transformer-block-signal-propagation-at-initialization-1"></a>

```python
def signal_stats(pre_norm, std=None, num_blks=32, num_hiddens=256):
    """Token spread, stream RMS, and gradient norms of a fresh stack whose
    weight matrices are Xavier, or N(0, std^2) if std is given."""
    blks = nn.ModuleList([MiniBlock(num_hiddens, pre_norm)
                          for _ in range(num_blks)])
    init = (nn.init.xavier_uniform_ if std is None  # the 2017 initialization
            else lambda W: nn.init.normal_(W, std=std))
    for p in blks.parameters():
        if p.ndim == 2:
            init(p)
    norm = torch.linalg.vector_norm
    H = torch.randn(2, 64, num_hiddens)
    spread, rms = [], []
    for blk in blks:
        H = blk(H)
        spread.append(norm(H - H.mean(1, keepdim=True)) / norm(H))
        rms.append(H.pow(2).mean().sqrt())
    (H * torch.randn_like(H)).mean().backward()  # generic readout loss
    grad_q = [norm(blk.attention.W_q.weight.grad) for blk in blks]
    proj = {n: norm(getattr(blks[-1].attention, n).weight.grad).item()
            for n in ('W_q', 'W_k', 'W_v', 'W_o')}
    return {'spread': torch.stack(spread).tolist(),
            'rms': torch.stack(rms).tolist(),
            'grad_q': torch.stack(grad_q).tolist(), 'proj': proj}
```

Why does post-norm lose token diversity across depth? Split each token into the part that all tokens share and the part that is its own, $\mathbf{x}_i = \boldsymbol{\mu} + \boldsymbol{\delta}_i$, where $\boldsymbol{\mu} = \frac{1}{n}\sum_j \mathbf{x}_j$ is the mean over the $n$ positions ([Figure: Token collapse in one post-norm block](#fig_mdl-transformers-token-collapse)). At initialization the attention weights are close to uniform, so every token receives nearly the same update $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$: the deviations average out and only the mean is passed on. Each of the two projections multiplies the squared length of its input by $g^2 = d\sigma^2$, where $\sigma^2$ is the variance of a weight entry, and the random vector $\mathbf{u}$ is nearly orthogonal to $\boldsymbol{\mu}$. The energy of the shared part therefore grows by the factor $1 + g^4$, while the deviations stay as they were. The normalization that follows cannot repair this. It rescales every token by the same factor, which restores the length of the stream but not the balance between the mean and the deviations.

![Token collapse in one post-norm block. Each token splits into the shared mean $\boldsymbol{\mu}$ and its own deviation $\boldsymbol{\delta}_i$. Nearly uniform attention adds the same update $\mathbf{u} \approx \mathbf{W}_o\mathbf{W}_v\boldsymbol{\mu}$ to every token, so only the mean grows. The normalization that follows rescales all tokens by one factor, which shrinks the deviations. Drawn for Xavier initialization ($g = 1$), where $\mathbf{u}$ is as long as $\boldsymbol{\mu}$ and the factor is $1/\sqrt{2}$.](img/mdl-transformers-token-collapse.svg)

<a id="fig_mdl-transformers-token-collapse" name="fig_mdl-transformers-token-collapse"></a>

Let $\rho = n\|\boldsymbol{\mu}\|^2 / \sum_i \|\boldsymbol{\delta}_i\|^2$ be the ratio of shared to token-specific energy. Each block multiplies $\rho$ by $1 + g^4$. The token spread, the fraction of the stream's norm that lies in the deviations, is $s = (1 + \rho)^{-1/2}$, and $n$ independent random tokens start at $\rho_0 = 1/(n-1)$. After $k$ blocks we thus expect

$$
s_k \approx \Bigl(1 + \frac{(1 + g^4)^k}{n - 1}\Bigr)^{-1/2}.
$$

<p align="right">(11.1.3)</p>

<a id="eq_collapse-rate" name="eq_collapse-rate"></a>

Once the mean dominates, the spread shrinks by the factor $1/\sqrt{1 + g^4}$ per block, which is $1/\sqrt{2}$ under Xavier initialization ($g = 1$). Note that the FFN does not appear in [Eq. 11.1.3](#eq_collapse-rate). It acts on each token separately and cannot tell the mean from the deviations, so it changes their ratio very little (Exercise [Rate of token collapse](#ex_transformer-block-ffn-width-rounding)).

Under pre-norm ([Eq. 11.1.1](#eq_preln-block)), the residual stream is never divided by a normalization denominator: unrolling $L$ blocks gives a direct sum $\mathbf{X}^{(L)} = \mathbf{X}^{(0)} + \sum_{\ell=1}^{2L} \mathbf{U}^{(\ell)}$. Because $2L$ independent sublayer outputs add variance to the stream, the unscaled pre-norm stream RMS grows with depth as $\sqrt{1 + 2\ell\sigma^2}$ (to keep the total variance deposited by all $2L$ sublayers $O(1)$ at any depth $L$, GPT-2 (Radford et al., 2019) scales the initialization standard deviation of each block's residual output projections `W_o` and `W_2` by $1/\sqrt{2L}$, as we implement in [Section 11.2](#sec_gpt) and test in Exercise [Stream variance budget across depth](#ex_transformer-block-stream-variance)). Meanwhile, in post-norm, BERT (Devlin et al., 2018) slows down the collapse [Eq. 11.1.3](#eq_collapse-rate) by initializing all linear weights with a smaller standard deviation $\sigma = 0.02$ (so $g^2 \approx 0.10$ and $g^4 \approx 0.01$ at $d = 256$). Let us compare these three configurations (`post-norm`, `pre-norm`, and `post-norm, std 0.02`) across 32 blocks:

<a id="transformer-block-signal-propagation-at-initialization" name="transformer-block-signal-propagation-at-initialization"></a>

```python
arms = {'post-norm': (False, None), 'pre-norm': (True, None),
        'post-norm, std 0.02': (False, 0.02)}
stats, predicted = {}, {}
at = lambda xs, ks=(8, 16, 32): ' '.join(f'{xs[k - 1]:.1e}' for k in ks)
for name, (pre_norm, std) in arms.items():
    stats[name] = s = signal_stats(pre_norm, std)
    print(f'{name}: stream RMS at k=32 {s["rms"][-1]:.2f}')
    print(f'  token spread at k=8,16,32: {at(s["spread"])}')
    if not pre_norm:  # rho_0 = 1/63 for 64 random tokens; Xavier: g = 1
        g2 = 1 if std is None else 256 * std ** 2
        predicted[name] = [(1 + (1 + g2 ** 2) ** k / 63) ** -0.5
                           for k in range(1, 33)]
        print(f'  predicted:                 {at(predicted[name])}')
    print(f'  W_q grad norm at k=1,8,16,32: {at(s["grad_q"], (1, 8, 16, 32))}')
    print('  grad norms at k=32: ' + '  '.join(
        f'{n} {g:.1e}' for n, g in s['proj'].items()))
```

We plot the measured token spread across blocks $k = 1, \ldots, 32$ next to the prediction [Eq. 11.1.3](#eq_collapse-rate) for the two post-norm arms (dotted, with $n = 64$):

<a id="transformer-block-signal-propagation-at-initialization-3" name="transformer-block-signal-propagation-at-initialization-3"></a>

```python
d2l.plot(list(range(1, 33)), [s['spread'] for s in stats.values()]
         + list(predicted.values()), 'block index k', 'token spread',
         legend=list(arms) + ['predicted'], yscale='log', ylim=(1e-6, 2),
         fmts=('C0-', 'C1-', 'C2-', 'k:', 'k:'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

Under standard Xavier post-norm (`post-norm`), token spread collapses to nearly zero ($\sim 10^{-4}$) by block 32, closely tracking the prediction [Eq. 11.1.3](#eq_collapse-rate): all tokens in the sequence have been squeezed into nearly identical vectors. The measured curve runs slightly below the dotted one, which is the small contribution of the FFN. Shrinking the post-norm initialization (`post-norm, std 0.02`) slows the per-block contraction enough to preserve token spread across 32 blocks. Pre-norm (`pre-norm`) is not immune, since its attention sublayers also add to the shared mean. But its stream grows with depth, so each update weighs less than the one before, and the spread decays slowly: more than a third of it is left after 32 blocks, even at Xavier scale (the stream RMS meanwhile grows as $\sqrt{L}$ unless paired with $1/\sqrt{2L}$ output-projection scaling; Exercise [Stream variance budget across depth](#ex_transformer-block-stream-variance)).

#### Gradients at Initialization <a id="gradients-at-initialization" name="gradients-at-initialization"></a>

Token collapse is a property of the forward pass, but it also decides which weights can learn. We plot the gradient norm $\|\partial \mathcal{L} / \partial W_q^{(\ell)}\|_F$ of the query projection across block index $\ell \in \{1, \dots, 32\}$:

<a id="transformer-block-signal-propagation-at-initialization-2" name="transformer-block-signal-propagation-at-initialization-2"></a>

```python
d2l.plot(list(range(1, 33)), [s['grad_q'] for s in stats.values()],
         'block index k', 'query projection gradient norm',
         legend=list(arms), yscale='log', ylim=(1e-12, 1),
         fmts=('C0-', 'C1-', 'C2-'), figsize=(4.5, 3.3),
         legend_loc='lower left')
```

In `post-norm`, the query gradient is largest at block 1, around $10^{-2}$, and falls to about $10^{-9}$ at block 32. This is the reverse of the vanishing gradients of a deep MLP, where the layers farthest from the loss receive the least. The gradient is not lost on the way back. It is lost because of what the deep blocks see on the way forward: once the tokens entering a block nearly coincide, every key receives the same score and every value is the same, so moving a query changes nothing in the output. The query gradient accordingly shrinks with the square of the token spread, one factor because the scores differ only through the deviations $\boldsymbol{\delta}_i$ and a second because the values do, and the key gradient shrinks with it. The other weights are not affected. At block 32 the gradients of `W_v` and `W_o` have the same order of magnitude in `post-norm` and `pre-norm` (the last line printed for each arm above).

In `pre-norm`, the identity term $I$ in $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(\ell)} = I + \cdots$ carries the gradient from the loss to every block. Its query gradient is not uniform either: it declines by a factor of about 30 over the stack, as the token spread slowly decays. But it stays above $10^{-3}$ where post-norm loses more than six orders of magnitude. Xiong (2020) analyze a different imbalance of post-norm Transformers at initialization, namely large gradients for the parameters near the output, and show that this is why post-norm training depends on a learning-rate warmup while pre-norm trains without one.

#### RMSNorm <a id="subsec_rmsnorm" name="subsec_rmsnorm"></a>

Standard LayerNorm ([Section 7.3](12_chapter_convolutional-modern.md#sec_batch_norm)) centers each token vector $\mathbf{x} \in \mathbb{R}^d$ by its mean $\mu = \frac{1}{d}\sum_j x_j$, scales by its standard deviation, and applies learned gain $\boldsymbol{\gamma}$ and bias $\boldsymbol{\beta}$. Zhang & Sennrich (2019) showed that mean-centering and the additive bias contribute little to training stability: what matters is normalizing the root-mean-square magnitude. Dropping $\mu$ and $\boldsymbol{\beta}$ yields **RMSNorm**:

$$
\begin{aligned}
\textrm{RMSNorm}(\mathbf{x}) &= \frac{\mathbf{x}}{\textrm{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}, \\
\textrm{RMS}(\mathbf{x}) &= \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon},
\end{aligned}
$$

<p align="right">(11.1.4)</p>

<a id="eq_rmsnorm" name="eq_rmsnorm"></a>

where $\boldsymbol{\gamma} \in \mathbb{R}^d$ is initialized to ones and $\epsilon = 10^{-5}$. Because RMSNorm computes only a single mean-of-squares reduction $\frac{1}{d}\sum_j x_j^2$ per token instead of both mean and variance, it performs fewer memory reductions while matching LayerNorm accuracy:

<a id="transformer-block-rmsnorm" name="transformer-block-rmsnorm"></a>

```python
def rms_norm(X, weight=1, eps=1e-5):
    return X / torch.sqrt((X * X).mean(-1, keepdim=True) + eps) * weight

x = torch.tensor([1.0, 2.0, 3.0, 6.0])
rmsnorm, layernorm = nn.RMSNorm(4, eps=1e-5), nn.LayerNorm(4, eps=1e-5)
show = lambda v: ' '.join(f'{a:5.2f}' for a in v.tolist())
print(f'ours vs. nn.RMSNorm: max deviation '
      f'{(rms_norm(x) - rmsnorm(x)).abs().max():.1e}')
for name, v in (('x', x), ('3x', 3 * x), ('x + 10', x + 10)):
    print(f'{name:>6}: RMSNorm {show(rms_norm(v))} | '
          f'LayerNorm {show(layernorm(v))}')
```

#### Query--Key Normalization (QK-Norm) <a id="subsec_qk-norm" name="subsec_qk-norm"></a>

Pre-norm normalizes the input $\mathbf{X}$ entering the attention sublayer, but inside attention the queries $\mathbf{Q} = \textrm{Norm}(\mathbf{X})\mathbf{W}_q$ and keys $\mathbf{K} = \textrm{Norm}(\mathbf{X})\mathbf{W}_k$ are multiplied by learned projection matrices $\mathbf{W}_q, \mathbf{W}_k$. If the singular values of $\mathbf{W}_q$ and $\mathbf{W}_k$ grow during training, the scaled dot-product logits $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ grow quadratically with weight scale, pushing softmax into one-hot saturation where its gradients vanish (Henry et al., 2020; Dehghani et al., 2023).

**QK-Norm** applies per-head `RMSNorm` of width $d_h$ to $\mathbf{Q}$ and $\mathbf{K}$ immediately before computing attention scores. By Cauchy--Schwarz, two vectors of unit RMS have dot product bounded by $d_h$, so the scaled logit $\mathbf{q}_i^\top \mathbf{k}_j / \sqrt{d_h}$ is bounded in magnitude by $\sqrt{d_h}$ (and has unit variance for random directions) regardless of how large $\|\mathbf{W}_q\|$ and $\|\mathbf{W}_k\|$ grow:

<a id="transformer-block-normalizing-queries-and-keys" name="transformer-block-normalizing-queries-and-keys"></a>

```python
def logit_stats(Q, K):
    """Std of the scaled logits; mean entropy of each query's weights."""
    S = Q @ K.T / math.sqrt(Q.shape[-1])
    entropy = -(F.softmax(S, -1) * F.log_softmax(S, -1)).sum(-1).mean()
    return S.std(), entropy

d, d_h = 256, 64
X = torch.randn(64, d)                                # 64 random tokens
W_q, W_k = torch.randn(2, d, d_h) / math.sqrt(d)      # one head
for lam in (1, 4, 16):
    Q, K = X @ (lam * W_q), X @ (lam * W_k)
    s, h = logit_stats(Q, K)
    s_n, h_n = logit_stats(rms_norm(Q), rms_norm(K))
    print(f'lambda {lam:2d}: logit std {s:5.1f}, entropy {h:.2f} | '
          f'QK-norm: logit std {s_n:.2f}, entropy {h_n:.2f}')
```

When $Q$ and $K$ are scaled by $\lambda = 4\times$ and $\lambda = 16\times$ without QK-Norm, the logit standard deviation jumps quadratically ($\approx 16$ and $\approx 256$) and softmax entropy collapses toward zero; with `rms_norm` applied to $Q$ and $K$, logit spread and attention entropy remain completely invariant to the weight scale.

### The Feed-Forward Network: From GELU to SwiGLU <a id="the-feed-forward-network-from-gelu-to-swiglu" name="the-feed-forward-network-from-gelu-to-swiglu"></a>

The original Transformer feed-forward network is a two-layer MLP that expands channel width from $d$ to $d_{\textrm{ff}} = 4d$, applies an elementwise activation ($\textrm{ReLU}$ in Vaswani et al. (2017), $\textrm{GELU}$ in GPT-2 and BERT), and projects back to $d$:

$$
\begin{aligned}
\textrm{FFN}_{\textrm{GELU}}(\mathbf{x}) &= \textrm{GELU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2, \\
\mathbf{W}_1 &\in \mathbb{R}^{d \times 4d}, \qquad \mathbf{W}_2 \in \mathbb{R}^{4d \times d},
\end{aligned}
$$

<p align="right">(11.1.5)</p>

<a id="eq_ffn" name="eq_ffn"></a>

using $2 \cdot d \cdot 4d = 8d^2$ weight parameters.

Following Dauphin et al. (2017) and Shazeer (2020), modern Transformers replace [Eq. 11.1.5](#eq_ffn) with a bias-free **SwiGLU** gated linear unit, which takes the elementwise product of a $\textrm{SiLU}$-activated gate projection $\mathbf{x}\mathbf{W}_g$ ($\textrm{SiLU}(z) = z \sigma(z)$) and a linear up-projection $\mathbf{x}\mathbf{W}_1$ before projecting back down to $\mathbb{R}^d$ with $\mathbf{W}_2$:

$$
\textrm{FFN}_{\textrm{SwiGLU}}(\mathbf{x}) = \bigl(\textrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot (\mathbf{x}\mathbf{W}_1)\bigr)\mathbf{W}_2.
$$

<p align="right">(11.1.6)</p>

<a id="eq_swiglu" name="eq_swiglu"></a>

Because `SwiGLU` uses *three* matrices of shape $d \times d_{\textrm{ff}}$ ($\mathbf{W}_g, \mathbf{W}_1$) and $d_{\textrm{ff}} \times d$ ($\mathbf{W}_2$), setting $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ gives $3 d d_{\textrm{ff}} \approx 8d^2$, matching both the parameter count and the FLOP count of the $4d$ GELU MLP:

<a id="transformer-block-the-feed-forward-network-1" name="transformer-block-the-feed-forward-network-1"></a>

```python
class FeedForward(nn.Module):  #@save
    """Position-wise FFN: GELU MLP or SwiGLU at matched parameter count."""
    def __init__(self, num_hiddens, act='swiglu', bias=False):
        super().__init__()
        assert act in ('swiglu', 'gelu'), f'unknown act: {act!r}'
        self.act = act
        if act == 'gelu':
            width = 4 * num_hiddens
        else:  # 'swiglu': three matrices; width 8d/3 matches the MLP budget
            width = round(8 * num_hiddens / 3)
            self.W_g = nn.Linear(num_hiddens, width, bias=bias)
        self.W_1 = nn.Linear(num_hiddens, width, bias=bias)
        self.W_2 = nn.Linear(width, num_hiddens, bias=bias)

    def forward(self, X):
        if self.act == 'gelu':  # The tanh approximation, as in GPT-2
            return self.W_2(F.gelu(self.W_1(X), approximate='tanh'))
        return self.W_2(F.silu(self.W_g(X)) * self.W_1(X))
```

### A Configurable `TransformerBlock` <a id="a-configurable-transformerblock" name="a-configurable-transformerblock"></a>

We now assemble `TransformerBlock` combining pre-norm or post-norm placement (`pre_norm`), `RMSNorm` or `LayerNorm` (`norm`), `SwiGLU` or `GELU` FFN (`act`), bias toggle (`bias`), and pluggable `attn_factory` and `ffn_factory` hooks (which allow upcoming sections to drop in causal RoPE attention in [Section 11.2](#sec_gpt) or Mixture-of-Experts layers in [Section 11.7](#sec_moe) without rewriting the block):

<a id="transformer-block-a-configurable-block" name="transformer-block-a-configurable-block"></a>

```python
class TransformerBlock(nn.Module):  #@save
    """Configurable transformer block: attention + FFN on a residual
    stream."""
    def __init__(self, num_hiddens, num_heads, *, dropout=0, norm='rms',
                 act='swiglu', pre_norm=True, bias=False, attn_factory=None,
                 ffn_factory=None):
        super().__init__()
        assert norm in ('rms', 'layer'), f'unknown norm: {norm!r}'
        assert num_hiddens % num_heads == 0
        self.pre_norm = pre_norm
        make_norm = nn.RMSNorm if norm == 'rms' else nn.LayerNorm
        self.norm1 = make_norm(num_hiddens, eps=1e-5)
        self.norm2 = make_norm(num_hiddens, eps=1e-5)
        self.attention = (d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                 dropout, bias=bias)
                          if attn_factory is None else attn_factory())
        self.ffn = (FeedForward(num_hiddens, act, bias=bias)
                    if ffn_factory is None else ffn_factory())
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None, **attn_args):
        # attn_args go on to the attention, e.g. the RoPE tables of d2l.GPT
        if self.pre_norm:
            Y = self.norm1(X)
            X = X + self.dropout(self.attention(Y, Y, Y, mask, **attn_args))
            return X + self.dropout(self.ffn(self.norm2(X)))
        X = self.norm1(X + self.dropout(self.attention(X, X, X, mask,
                                                       **attn_args)))
        return self.norm2(X + self.dropout(self.ffn(X)))
```

#### Parameter Count <a id="parameter-count" name="parameter-count"></a>

Comparing the default modern block (`RMSNorm`, `SwiGLU`, `bias=False`) against the 2017/GPT-2 variants (`GELU`, `LayerNorm`, `bias=True`) at $d = 256, H = 8$ confirms that every configuration holds $\approx 12 d^2 = 786{,}432$ parameters ($4d^2$ in attention and $8d^2$ in the FFN):

<a id="transformer-block-shapes-and-parameters-1" name="transformer-block-shapes-and-parameters-1"></a>

```python
blocks = {'default': TransformerBlock(256, 8),
          'GELU': TransformerBlock(256, 8, act='gelu'),
          '2017': TransformerBlock(256, 8, norm='layer', act='gelu',
                                   pre_norm=False, bias=True)}
for name, blk in blocks.items():
    attn, ffn, total = (d2l.num_params(m)
                        for m in (blk.attention, blk.ffn, blk))
    print(f'{name:>7}: attention {attn:,}, FFN {ffn:,}, total {total:,} '
          f'= {total / 256 ** 2:.2f} d^2')
```

### Summary <a id="summary" name="summary"></a>

A **Transformer block** separates **token mixing** (multi-head attention across sequence positions) from **channel mixing** (a position-wise feed-forward network across the $d$ features), adding both updates to a shared residual stream. **Pre-norm** ([Eq. 11.1.1](#eq_preln-block)) normalizes only the input to each sublayer and leaves the residual stream an uninterrupted identity path, whereas **post-norm** ([Eq. 11.1.2](#eq_postln-block)) normalizes the stream itself; at Xavier scale a deep post-norm stack loses inter-token differences exponentially fast ([Eq. 11.1.3](#eq_collapse-rate)) and starves the query and key gradients of its upper blocks, whereas scaling each block's residual output projections (`W_o` and `W_2`) by $1/\sqrt{2L}$ keeps pre-norm stream variance $O(1)$ across arbitrary depth $L$. Modern blocks pair **RMSNorm** ([Eq. 11.1.4](#eq_rmsnorm)), which drops LayerNorm's mean subtraction and additive bias, with per-head **QK-Norm** to bound attention logits via Cauchy--Schwarz regardless of projection weight growth. Finally, **SwiGLU** ([Eq. 11.1.6](#eq_swiglu)) replaces the two-matrix $4d$ feed-forward network with a three-matrix gated product at width $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$, matching the $8d^2$ parameter and FLOP budget of a standard FFN.

### Exercises <a id="exercises" name="exercises"></a>

1. **Scale invariance of RMSNorm and its Jacobian.** Let $\mathbf{y} = \textrm{RMSNorm}(\mathbf{x})$ act as in [Eq. 11.1.4](#eq_rmsnorm) with $\epsilon = 0$ and $\boldsymbol{\gamma} = \mathbf{1}$.
   1. Show that $\textrm{RMSNorm}(c\mathbf{x}) = \textrm{RMSNorm}(\mathbf{x})$ for every scalar $c > 0$.
   2. Differentiate $\mathbf{y} = \sqrt{d}\, \mathbf{x} / \|\mathbf{x}\|_2$ to show that the Jacobian is $J(\mathbf{x}) = \frac{\sqrt{d}}{\|\mathbf{x}\|_2}\bigl(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^\top}{\|\mathbf{x}\|_2^2}\bigr)$, and verify that $J(\mathbf{x})\mathbf{x} = \mathbf{0}$. Why must any radial perturbation parallel to $\mathbf{x}$ lie in the null space of $J(\mathbf{x})$?

2. **Unrolled residual stream and gradient identity path.** Number the $2L$ sublayers of an $L$-block pre-norm stack as $f_1, f_2, \dots, f_{2L}$, where odd indices are attention sublayers and even indices are FFN sublayers.
   1. Unroll [Eq. 11.1.1](#eq_preln-block) to express $\mathbf{X}^{(L)}$ explicitly as $\mathbf{X}^{(0)} + \sum_{m=1}^{2L} f_m(\textrm{Norm}(\mathbf{X}^{(m-1)/2}))$.
   2. Apply the chain rule to write $\partial \mathbf{X}^{(L)} / \partial \mathbf{X}^{(0)}$ as a product of $2L$ Jacobians, expand the leading terms, and contrast the resulting identity term $\mathbf{I}$ with the post-norm product where every factor is premultiplied by $J_{\textrm{Norm}}$.

3. **QK-Norm inside `TransformerBlock`.** Write an `attn_factory` that wraps `d2l.MultiHeadAttention` and applies an RMSNorm of width `d // h` to queries and keys per head before computing attention scores. Verify on a 16-block stack with projection weights multiplied by $4\times$ (or $16\times$) that attention entropy remains bounded away from zero.

4. <a id="ex_transformer-block-stream-variance" name="ex_transformer-block-stream-variance"></a>**Stream variance budget across depth.** In the pre-norm arrangement, every sublayer adds an update to the residual stream. Modify `signal_stats` so that `W_o` and `W_2` are drawn with std $0.02/\sqrt{2L}$ and all other matrices with std $0.02$, and compare against all matrices at std $0.02$ for $L \in \{8, 16, 32, 64\}$. Verify that the final stream RMS grows with $L$ without the scaling but stays near a constant under the $1/\sqrt{2L}$ rule.

5. <a id="ex_transformer-block-ffn-width-rounding" name="ex_transformer-block-ffn-width-rounding"></a>**Rate of token collapse.** The prediction [Eq. 11.1.3](#eq_collapse-rate) has no factor for the FFN, on the argument that only the attention sublayer mixes across tokens while the FFN acts position-wise.
   1. Modify `MiniBlock` so that the attention sublayer is skipped ($\mathbf{H} = \textrm{Norm}(\mathbf{X})$) and only the post-norm FFN runs, and re-run `signal_stats(pre_norm=False)` (remove its gradient lines, since no attention weight is used any more). How much token spread is left after 32 blocks?
   2. Now skip the FFN and keep the attention sublayer. How close does the measured spread come to [Eq. 11.1.3](#eq_collapse-rate) at $k = 8, 16, 32$?
   3. The FFN-only stack does contract a little. Which property of GELU lets a position-wise network add a small vector that all tokens share?

[Discussions](https://d2l.discourse.group/t/36774)

## Decoder-Only Language Models (GPT) <a id="sec_gpt" name="sec_gpt"></a>

A single `TransformerBlock` ([Section 11.1](#sec_transformer-block)) maps a sequence of $d$-dimensional token representations to a sequence of the same shape $(B, T, d)$. To turn a stack of causal Transformer blocks into an autoregressive **Generative Pre-trained Transformer (GPT)** (Radford et al., 2018; Radford et al., 2019; Brown, 2020), we wrap $L$ blocks between two boundary layers ([Figure: A GPT from bottom to top](#fig_gpt-stack)):

1. **Input embedding:** A token embedding table $\mathbf{E} \in \mathbb{R}^{V \times d}$ maps discrete token IDs $x_1, \dots, x_T \in \{0, \dots, V-1\}$ to vectors in $\mathbb{R}^d$ (optionally adding learned absolute position embeddings $\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$ when rotary position embeddings are not used inside attention).
2. **Final normalization and language-modeling head:** After $L$ causal `TransformerBlock` layers, a final normalization layer stabilizes the residual stream $\mathbf{H}^{(L)}$ and a linear head projects each position $t$ to next-token logits $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$, **tying** the output projection weights to the input embedding table $\mathbf{E}$ (Press & Wolf, 2017; Inan et al., 2017).

<a id="gpt-a-gpt-from-scratch" name="gpt-a-gpt-from-scratch"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### From Blocks to a Language Model <a id="subsec_gpt-blocks-to-lm" name="subsec_gpt-blocks-to-lm"></a>

![A GPT from bottom to top. A table $\mathbf{E}$ embeds the token ids into the residual stream; $L$ causal `TransformerBlock` layers read from and write to the stream; a final normalization and the transposed table $\mathbf{E}^\top$ turn each position's vector into logits over the vocabulary. The modern configuration shown here rotates queries and keys inside each attention layer via RoPE; GPT-2 instead adds learned position vectors once at the bottom.](img/mdl-transformers-gpt-stack.svg)

<a id="fig_gpt-stack" name="fig_gpt-stack"></a>

Inside each block, `CausalAttention` fuses the query, key, and value projections, supports **grouped-query attention** (`num_kv_heads` $\le$ `num_heads`, [Section 10.3](16_chapter_attention.md#sec_multihead-attention)), optionally rotates queries and keys via **RoPE** (`rope=True`, [Section 10.4](16_chapter_attention.md#sec_positional-information)), and applies the causal mask so position $t$ attends only to positions $s \le t$:

<a id="gpt-from-blocks-to-a-language-model-4" name="gpt-from-blocks-to-a-language-model-4"></a>

```python
class CausalAttention(nn.Module):  #@save
    """Fused causal self-attention, optionally rotary; num_kv_heads <
    num_heads shares each key-value head across a group of queries."""
    def __init__(self, num_hiddens, num_heads, *, bias=False, rope=False,
                 num_kv_heads=None):
        super().__init__()
        self.num_heads, self.rope = num_heads, rope
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.W_qkv = nn.Linear(num_hiddens, num_hiddens + 2 * self.kv_hiddens,
                               bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def qkv(self, X, offset=0, tables=None):
        """Queries, keys, and values of X, each (batch, heads, length, head
        width), at positions offset, offset + 1, ...; tables, if given, are
        the d2l.rope_tables of these positions."""
        B, T, D = X.shape
        q, k, v = self.W_qkv(X).split([D, self.kv_hiddens, self.kv_hiddens],
                                      -1)
        q = q.reshape(B, T, self.num_heads, -1).transpose(1, 2)
        k, v = (u.reshape(B, T, self.num_kv_heads, -1).transpose(1, 2)
                for u in (k, v))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v

    def forward(self, X, keys=None, values=None, mask=None, tables=None):
        # Self-attention: X also serves as the keys and the values, and the
        # mask is causal, so a block's mask argument must stay None
        if mask is not None:
            raise ValueError('CausalAttention applies its own mask')
        q, k, v = self.qkv(X, tables=tables)
        Y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            enable_gqa=self.num_kv_heads < self.num_heads)
        return self.W_o(Y.transpose(1, 2).flatten(2))  # (batch, length, d)
```

Our `GPT` class stacks `num_blks` configurable `TransformerBlock` modules (`norm='rms'`, `act='swiglu'`, `pos='rope'`, `pre_norm=True` by default, while also supporting GPT-2's `norm='layer'`, `act='gelu'`, `pos='learned'`, `bias=True`) and ties the output projection to the token embedding table `token_emb`:

<a id="gpt-from-blocks-to-a-language-model-1" name="gpt-from-blocks-to-a-language-model-1"></a>

```python
class GPT(nn.Module):  #@save
    """Decoder-only transformer language model built from configurable
    blocks."""
    CausalAttention = CausalAttention  # A subclass may replace it

    def __init__(self, vocab_size, *, num_hiddens=256, num_heads=8,
                 num_blks=6, max_len=1024, pos='rope', norm='rms',
                 act='swiglu', pre_norm=True, bias=False, dropout=0,
                 num_kv_heads=None, ffn_factory=None):
        super().__init__()
        assert pos in ('rope', 'learned'), f'unknown pos: {pos!r}'
        self.pos, self.max_len, self.num_hiddens = pos, max_len, num_hiddens
        self.head_width = num_hiddens // num_heads
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        attn = lambda: self.CausalAttention(
            num_hiddens, num_heads, bias=bias, rope=pos == 'rope',
            num_kv_heads=num_kv_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads, dropout=dropout,
                                 norm=norm, act=act, pre_norm=pre_norm,
                                 bias=bias, attn_factory=attn,
                                 ffn_factory=ffn_factory)
            for _ in range(num_blks)])
        self.norm = (nn.RMSNorm if norm == 'rms'
                     else nn.LayerNorm)(num_hiddens, eps=1e-5)
        self.init_weights()

    def forward(self, X):                     # X: (batch, T) token ids
        H, tables = self.token_emb(X), None   # (batch, T, d)
        if self.pos == 'learned':
            H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
        else:  # RoPE angles of positions 0, ..., T - 1, for every block
            tables = d2l.rope_tables(X.shape[1], self.head_width,
                                     device=X.device)
        for blk in self.blks:                 # L blocks, causal attention
            H = blk(H, tables=tables)
        return F.linear(self.norm(H), self.token_emb.weight)  # (batch, T, V)
```

Following GPT-2 (Radford et al., 2019) and [Signal Propagation and Token Collapse at Initialization](#subsec_signal-propagation), `init_weights` draws linear and embedding weights from $\mathcal{N}(0, 0.02^2)$ while scaling the two residual output projections of each block (`attention.W_o` and `ffn.W_2`) by $1 / \sqrt{2L}$:

<a id="gpt-from-blocks-to-a-language-model-5" name="gpt-from-blocks-to-a-language-model-5"></a>

```python
@d2l.add_to_class(GPT)  #@save
def init_weights(self):
    """GPT-2's initialization of the linear layers: N(0, 0.02^2) weights and
    zero biases; W_o and W_2, which write to the stream, get std
    0.02 / sqrt(2L)."""
    L = len(self.blks)
    for name, m in self.named_modules():
        if isinstance(m, nn.Linear):
            std = 0.02 / (2 * L) ** 0.5 if name.endswith(
                ('W_o', 'W_2')) else 0.02
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
```

### Training a Byte-Level GPT on WikiText-103 <a id="subsec_gpt-training" name="subsec_gpt-training"></a>

To keep our from-scratch experiments self-contained and free of tokenizer artifacts, we train directly on raw UTF-8 bytes ($V = 256$) from **WikiText-103** (Merity et al., 2016) using mini-batches of $B = 64$ windows of length $T = 128$ bytes ($8{,}192$ tokens per step):

<a id="gpt-training-the-model-1" name="gpt-training-the-model-1"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

We also define a convenience constructor `gpt(...)` that builds a freshly initialized `GPT` ready to train:

`gpt` moves the model to the GPU, compiles it with `torch.compile`, and lets fp32 matrix products use the tf32 tensor cores.

<a id="gpt-training-the-model-3" name="gpt-training-the-model-3"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def gpt(*args, **kwargs):  # A fresh model, on the GPU, compiled
    return torch.compile(GPT(*args, **kwargs).to(d2l.try_gpu()))
```

#### The Autoregressive Objective <a id="subsec_gpt-objective" name="subsec_gpt-objective"></a>

Given an input window $\mathbf{x} = (x_1, \dots, x_T)$ and shifted target window $\mathbf{y} = (x_2, \dots, x_{T+1})$, the causal mask ensures that row $t$ of the output logits $\mathbf{z}_t \in \mathbb{R}^V$ depends only on $(x_1, \dots, x_t)$. Training minimizes the mean cross-entropy loss across all $T$ positions in parallel:

$$
\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{T}\sum_{t=1}^{T} \log \textrm{softmax}(\mathbf{z}_t)_{x_{t+1}}.
$$

<p align="right">(11.2.1)</p>

<a id="eq_gpt-loss" name="eq_gpt-loss"></a>

At initialization, before any learning occurs, the model assigns roughly uniform probability $1/V$ to every byte, so the initial cross-entropy loss is close to $\ln V = \ln 256 \approx 5.55$ nats/byte. First, we inspect one shifted input--target window pair `(X[0], Y[0])` alongside a $5 \times 5$ lower-triangular causal mask:

<a id="gpt-the-objective" name="gpt-the-objective"></a>

```python
start = data.train.tobytes().find(b'the European lobster')
X, Y = data.windows(data.train, [start])  # One window and its targets
print('X[0]:', repr(data.vocab.decode(X[0, :24].tolist())))
print('Y[0]:', repr(data.vocab.decode(Y[0, :24].tolist())))
print(np.asarray(d2l.causal_mask(5)).astype(int))
```

Evaluating our freshly initialized 6-block `GPT` ($\approx 4.79\textrm{M}$ parameters) on a validation minibatch confirms that its untrained cross-entropy sits close to $\ln 256 \approx 5.55$ nats/byte:

<a id="gpt-from-blocks-to-a-language-model-2" name="gpt-from-blocks-to-a-language-model-2"></a>

```python
model = gpt(len(data.vocab), max_len=128)
loss = math.log(d2l.lm_perplexity(model, [next(data.val_dataloader())]))
print(f'{d2l.num_params(model) / 1e6:.2f}M parameters; loss before '
      f'training {loss:.2f} nats per byte, log 256 = {math.log(256):.2f}')
```

#### The Training Recipe (`LMOptimizer`) <a id="the-training-recipe-lmoptimizer" name="the-training-recipe-lmoptimizer"></a>

Modern LLM pretraining pairs **AdamW** ([Section 9.5](15_chapter_optimization.md#sec_adam), using standard momentum parameters $\beta_1 = 0.9, \beta_2 = 0.999$ by default, or $\beta_2 = 0.95$ in large-batch runs) with **selective weight decay** (applying weight decay $\lambda = 0.1$ only to 2D linear projection matrices while exempting embeddings, biases, and 1D normalization scales), **linear warmup followed by cosine learning-rate decay** ([Section 9.7](15_chapter_optimization.md#sec_scheduler)), and **global gradient-norm clipping** ($\|\nabla \mathcal{L}\|_2 \le 1.0$):

<a id="gpt-training-the-model-2" name="gpt-training-the-model-2"></a>

```python
class LMOptimizer:  #@save
    """AdamW with weight decay on the weight matrices only, a linear warmup
    and a cosine decay of the learning rate, and gradient-norm clipping."""
    def __init__(self, model, lr, num_steps, warmup, weight_decay=0.1,
                 max_norm=1.0):
        named = list(model.named_parameters())
        # Embedding tables are named *emb* (token_emb, pos_emb) by convention
        decay = [p for n, p in named if p.ndim == 2 and 'emb' not in n]
        rest = [p for n, p in named if p.ndim != 2 or 'emb' in n]
        self.optimizer = torch.optim.AdamW(
            [{'params': decay, 'weight_decay': weight_decay},
             {'params': rest, 'weight_decay': 0.0}], lr=lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda t: d2l.cosine_warmup(t, num_steps, warmup))
        self.params, self.max_norm = decay + rest, max_norm

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        nn.utils.clip_grad_norm_(self.params, self.max_norm)
        self.optimizer.step()
        self.scheduler.step()
```

Training our 6-block byte-level `GPT` ($d = 256, H = 8, L = 6$, $\approx 4.8\textrm{M}$ parameters) for 1,000 steps ($\approx 8.2\textrm{M}$ bytes) drives validation cross-entropy well below both the empirical unigram entropy ($3.17$ nats/byte) and the empirical bigram entropy ($2.45$ nats/byte) of English Wikipedia text:

<a id="gpt-training-the-modern-configuration" name="gpt-training-the-modern-configuration"></a>

```python
model = gpt(len(data.vocab), max_len=128)
num_steps, every = 1000, 50
optimizer = LMOptimizer(model, lr=2e-3, num_steps=num_steps, warmup=100)
steps, train_curve, val_curve, timer = [], [], [], d2l.Timer()
for step in range(every, num_steps + 1, every):
    timer.start()
    losses = d2l.train_steps(model, data, optimizer, every)
    timer.stop()  # Training time only, without the validation passes
    steps.append(step)
    train_curve.append(sum(losses) / every)
    val_curve.append(math.log(d2l.lm_perplexity(model, data.val_dataloader())))
d2l.plot(steps, [train_curve, val_curve], 'step', 'loss (nats)',
         legend=['train', 'validation'], fmts=('-', '--'))
print(f'step {num_steps}: train {train_curve[-1]:.2f}, '
      f'validation {val_curve[-1]:.2f} nats per byte; '
      f'{timer.sum():.0f} s of training')
```

For reference, we compute the empirical unigram and bigram byte entropies directly from the first $10\textrm{M}$ bytes of the training corpus to verify how far the 6-block Transformer progresses beyond local character statistics:

<a id="gpt-training-the-model-4" name="gpt-training-the-model-4"></a>

```python
text = data.train[:10**7].astype(np.int64)  # The first 10M training bytes
V = len(data.vocab)
unigram = np.bincount(text, minlength=V) / len(text)
pairs = np.bincount(text[:-1] * V + text[1:], minlength=V * V).reshape(V, V)
bigram = pairs / np.maximum(pairs.sum(1, keepdims=True), 1)
p = unigram[unigram > 0]
print(f'unigram {-(p * np.log(p)).sum():.2f}, '
      f'bigram {-np.log(bigram[text[:-1], text[1:]]).mean():.2f} '
      f'nats per byte')
```

### Controlled Comparisons <a id="subsec_gpt-comparisons" name="subsec_gpt-comparisons"></a>

#### Run-to-Run Spread and FFN Activation (`SwiGLU` vs. `GELU`) <a id="subsec_gpt-run-to-run" name="subsec_gpt-run-to-run"></a>

To separate genuine architectural improvements from random seed noise, we train three independent seeds of our default `SwiGLU` model and three seeds of a parameter-matched `GELU` model (`act='gelu'`):

<a id="gpt-run-to-run-spread" name="gpt-run-to-run-spread"></a>

```python
def train_lm(model, data, lr=2e-3, num_steps=1000, warmup=100):
    """Train with the recipe of the main run; return milliseconds per step."""
    optimizer = LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=warmup)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return 1000 * bench.time / 50

runs = {'swiglu': [val_curve[-1]], 'gelu': []}  # The main run comes first
times = {'swiglu': [], 'gelu': []}  # Milliseconds per step
for act, repeats in (('swiglu', 2), ('gelu', 3)):
    for _ in range(repeats):
        net = gpt(len(data.vocab), act=act, max_len=128)
        times[act].append(train_lm(net, data))
        runs[act].append(math.log(d2l.lm_perplexity(net,
                                                    data.val_dataloader())))
    print(f'{act:>6} ({d2l.num_params(net):,} parameters): validation '
          + ', '.join(f'{v:.3f}' for v in runs[act])
          + f'; mean {np.mean(runs[act]):.3f}, range {np.ptp(runs[act]):.3f}')
```

Run-to-run variation across random seeds is only $\sim 0.01$ nats/byte, whereas `SwiGLU` consistently beats `GELU` at the same parameter and FLOP budget by $\sim 0.06$ nats/byte.

With `train_lm` we can also test the other design choice of [Section 11.1](#sec_transformer-block), the placement of the normalization. At initialization, [Signal Propagation and Token Collapse at Initialization](#subsec_signal-propagation) found nothing wrong with post-norm at the weight scale $0.02$ that `init_weights` uses: tokens stay apart and the query gradients survive. Whether post-norm also *trains* as well is a separate question. We train the same model with post-norm blocks (`pre_norm=False`) three times: with 500 warmup steps, with the 100 steps of the main run, and with none. The peak learning rate is that of the main run in all three:

<a id="gpt-run-to-run-spread-and-ffn-activation-swiglu-vs-gelu-1" name="gpt-run-to-run-spread-and-ffn-activation-swiglu-vs-gelu-1"></a>

```python
for warmup in (500, 100, 0):  # Post-norm: long, pre-norm's, and no warmup
    net = gpt(len(data.vocab), pre_norm=False, max_len=128)
    train_lm(net, data, warmup=warmup)
    loss = math.log(d2l.lm_perplexity(net, data.val_dataloader()))
    print(f'post-norm, warmup {warmup:>3}: validation {loss:.3f}')
```

The answer depends on the warmup. With the 100 warmup steps that train the pre-norm model to about $1.34$ nats per byte, the post-norm model ends at $3.17$, and so does the run without warmup. We have seen this number before: it is the unigram entropy computed above, so these two models have learned how often each byte occurs and nothing about the bytes that precede it. The early updates are too large. When the learning rate rises to its peak within a few steps, the outputs of the attention and FFN sublayers grow far larger than the normalized residual stream to which they are added. After the normalizations every token then ends with nearly the same final vector, and from the same vector at every position only the byte frequencies can be predicted. The gradients that could pull the tokens apart again shrink with the token spread ([Signal Propagation and Token Collapse at Initialization](#subsec_signal-propagation)), so training does not recover.

With 500 warmup steps the sublayer outputs stay smaller than the stream, and the post-norm model trains to about $1.38$ nats per byte, a little behind the pre-norm model. The warmup that suffices for pre-norm is thus not enough for post-norm. Where the boundary lies we cannot say: it is not sharp, and at intermediate warmup lengths some runs train and others collapse. This is the behavior Xiong (2020) reported for the original Transformer: post-norm needs a long warmup, whereas pre-norm trains without one and converges faster.

#### Comparing Against a Matched Recurrent Baseline <a id="subsec_gpt-rnn-baseline" name="subsec_gpt-rnn-baseline"></a>

How does our 6-block `GPT` compare against the recurrent language model (`d2l.RNNLM`, [An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch)) given the **same parameter count** ($d_{\textrm{rnn}} = 1920$, $\approx 4.7\textrm{M}$ parameters) and training steps? We sweep the RNN learning rate across $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ and compare validation loss as a function of window position $t \in \{0, \dots, 127\}$ (`loss_by_position`):

<a id="gpt-against-a-recurrent-network-1" name="gpt-against-a-recurrent-network-1"></a>

```python
def rnnlm(vocab_size, num_hiddens):  # The tanh RNN LM of the Basics
    return d2l.RNNLM(d2l.RNN(256, num_hiddens), vocab_size).to(d2l.try_gpu())

@torch.inference_mode()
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

We now train two `RNNLM` seeds at each candidate peak learning rate $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ and compare the best recurrent run against `GPT` across window positions $t \in \{0, 1, 4, 16, 64, 127\}$:

<a id="gpt-against-a-recurrent-network" name="gpt-against-a-recurrent-network"></a>

```python
rnn_runs = []  # (validation loss, model, ms per step) of every run
for lr in (1e-3, 2e-3, 4e-3):
    for _ in range(2):
        rnn = rnnlm(len(data.vocab), 1920)
        ms = train_lm(rnn, data, lr=lr)
        rnn_runs.append((np.mean(loss_by_position(rnn, data)), rnn, ms))
    print(f'RNN ({d2l.num_params(rnn):,} parameters), peak rate {lr:g}: '
          'validation ' + ', '.join(f'{r[0]:.3f}' for r in rnn_runs[-2:]))
best = min(rnn_runs, key=lambda run: run[0])
positions = (0, 1, 4, 16, 64, 127)
print('validation loss at positions', ', '.join(map(str, positions)))
for name, net, ms in (('GPT', model, np.mean(times['swiglu'])),
                      ('best RNN', *best[1:])):
    loss = loss_by_position(net, data)
    print(f'{name:>8}: ' + ' '.join(f'{loss[t]:.2f}' for t in positions)
          + f'; {ms:.1f} ms per training step')
```

At position $t = 0$ (where only a single byte of context is available), `GPT` and `RNNLM` start at nearly the same loss. As more prefix context becomes available ($t \to 127$), the Transformer's validation loss drops more steeply than the RNN's because self-attention reads any prior byte in $O(1)$ hops rather than compressing history through $t$ sequential recurrent steps.

### Sampling from the Model <a id="subsec_gpt-sampling" name="subsec_gpt-sampling"></a>

Autoregressive generation (`GPT.generate`) appends one token at a time: at each step it feeds the current prefix through the model, divides the final position's logits $\mathbf{z}_t$ by a **temperature** $\tau > 0$, optionally masks all but the **top-$k$** highest logits to $-\infty$ (Fan et al., 2018), and samples the next token from $\textrm{softmax}(\mathbf{z}_t / \tau)$ (greedy decoding, the limit $\tau \to 0$, is the case `top_k=1`):

<a id="gpt-sampling-from-the-model-1" name="gpt-sampling-from-the-model-1"></a>

```python
@d2l.add_to_class(GPT)  #@save
@torch.inference_mode()
def generate(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample a continuation of the token-id list prefix."""
    ids = torch.tensor(prefix, device=next(self.parameters()).device)
    for _ in range(num_tokens):  # The tokens stay on the device
        logits = self(ids[None, -self.max_len:])[0, -1] / temperature
        if top_k is not None:
            cutoff = torch.topk(logits, top_k).values[-1]
            logits[logits < cutoff] = -torch.inf
        ids = torch.cat((ids, torch.multinomial(F.softmax(logits, -1), 1)))
    return ids.tolist()
```

Sampling 120-byte continuations of `'The history of the '` under three `(temperature, top_k)` settings shows how lower temperature and top-$k$ filtering trade diversity for local coherence:

<a id="gpt-sampling-from-the-model-2" name="gpt-sampling-from-the-model-2"></a>

```python
prefix = data.vocab.encode('The history of the ')
for temperature, top_k in ((1.0, None), (0.7, 8), (2.0, None)):
    out = model.generate(prefix, 120, temperature=temperature, top_k=top_k)
    d2l.print_wrapped(f'T={temperature}, top_k={top_k}: '
                      + repr(data.vocab.decode(out)))
```

### Loading Pretrained GPT-2 (`124M`) <a id="subsec_gpt-loading" name="subsec_gpt-loading"></a>

Because our `GPT` class supports `norm='layer'`, `act='gelu'`, `pos='learned'`, and `bias=True`, it can instantiate OpenAI's 124M-parameter **GPT-2 Small** architecture ($V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$) and load the official `model.safetensors` weights and byte-level BPE tokenizer (`gpt2_tokenizer`) directly:

<a id="gpt-loading-gpt-2-1" name="gpt-loading-gpt-2-1"></a>

```python
#@save
GPT2_URL = 'https://huggingface.co/openai-community/gpt2/resolve/main/'
d2l.DATA_HUB['gpt2-weights'] = (
    GPT2_URL + 'model.safetensors',
    '89a76996d7c6ee89b86618a265483aab73e61d50')
d2l.DATA_HUB['gpt2-merges'] = (
    GPT2_URL + 'merges.txt', '396d4d8ec90cb02f4d56e049e0e4add868bcd943')
d2l.DATA_HUB['gpt2-encoder'] = (
    GPT2_URL + 'vocab.json', 'f0223209235343bc067d7da838328bced8085ae1')

def gpt2_tokenizer():  #@save
    """GPT-2's byte-level BPE tokenizer, assembled by tiktoken."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    from tiktoken.load import data_gym_to_mergeable_bpe_ranks
    return tiktoken.Encoding(
        'gpt2', explicit_n_vocab=50257,
        pat_str=d2l.BPETokenizer.GPT2_PATTERN,
        mergeable_ranks=data_gym_to_mergeable_bpe_ranks(
            d2l.download('gpt2-merges', '../data/gpt2'),
            d2l.download('gpt2-encoder', '../data/gpt2')),
        special_tokens={'<|endoftext|>': 50256})

enc = gpt2_tokenizer()
ids = enc.encode('Attention is all you need.')
print(ids, [enc.decode([i]) for i in ids])
```

Mapping between OpenAI's GPT-2 `safetensors` checkpoint keys and our `GPT` module attributes (`Conv1D` weights have shape `(in, out)`).

<a id="tab_gpt2-weight-map" name="tab_gpt2-weight-map"></a>

| Checkpoint tensor | `GPT` attribute | Note |
|:--|:--|:--|
| `wte.weight` | `token_emb` | Shared with output head (`V x d`) |
| `wpe.weight` | `pos_emb` | 1,024 learned position vectors |
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | Pre-attention and pre-FFN LayerNorms |
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | Fused QKV (`Conv1D`) |
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | Output projection (`Conv1D`) |
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | Two-layer GELU MLP (`Conv1D`) |
| `ln_f` | `norm` | Final LayerNorm before output head |

`nn.Linear` stores `(out, in)`, so `load_gpt2` transposes every `Conv1D` weight.

<a id="gpt-loading-gpt-2-2" name="gpt-loading-gpt-2-2"></a>

```python
def load_gpt2():  #@save
    """GPT-2 small (124M) as a GPT with the released weights, in eval
    mode."""
    from safetensors.torch import load_file  # lazy, like tiktoken above
    gpt2 = GPT(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
               max_len=1024, pos='learned', norm='layer', act='gelu',
               pre_norm=True, bias=True)
    weights = load_file(d2l.download('gpt2-weights', '../data/gpt2'))
    with torch.no_grad():
        gpt2.token_emb.weight.copy_(weights['wte.weight'])
        gpt2.pos_emb.weight.copy_(weights['wpe.weight'])
        gpt2.norm.weight.copy_(weights['ln_f.weight'])
        gpt2.norm.bias.copy_(weights['ln_f.bias'])
        for i, blk in enumerate(gpt2.blks):
            modules = {f'h.{i}.ln_1': blk.norm1, f'h.{i}.ln_2': blk.norm2,
                       f'h.{i}.attn.c_attn': blk.attention.W_qkv,
                       f'h.{i}.attn.c_proj': blk.attention.W_o,
                       f'h.{i}.mlp.c_fc': blk.ffn.W_1,
                       f'h.{i}.mlp.c_proj': blk.ffn.W_2}
            for key, module in modules.items():
                W = weights[key + '.weight']  # Conv1D: (in, out)
                module.weight.copy_(W.T if W.ndim == 2 else W)
                module.bias.copy_(weights[key + '.bias'])
    return gpt2.eval()

gpt2 = load_gpt2().to(d2l.try_gpu())
print(f'{d2l.num_params(gpt2) / 1e6:.1f}M parameters')
```

We verify the loaded checkpoint by computing its cross-entropy on the opening paragraph of *The Time Machine* ($\approx 3.9$ nats/token, or perplexity $\approx 49$) and generating continuations:

<a id="gpt-loading-gpt-2-3" name="gpt-loading-gpt-2-3"></a>

```python
text = ("The Time Machine, by H. G. Wells. The Time Traveller was "
        "expounding a recondite matter to us.")
x = torch.tensor(enc.encode(text), device=d2l.try_gpu())[None]
with torch.inference_mode():
    logits = gpt2(x)
loss = F.cross_entropy(logits[0, :-1], x[0, 1:])
print(f'per-token loss {loss.item():.2f}, '
      f'perplexity {loss.exp().item():.0f}')
```

With the pretrained weights verified, we can prompt `gpt2.generate` using greedy decoding (`top_k=1`) for a deterministic continuation:

<a id="gpt-loading-gpt-2-4" name="gpt-loading-gpt-2-4"></a>

```python
out = gpt2.generate(enc.encode('Alan Turing theorized that computers '
                               'would one day become'), 16, top_k=1)
d2l.print_wrapped(enc.decode(out))
```

Switching to stochastic top-$k$ sampling (`temperature=0.8, top_k=50`) over 40 subword tokens produces a fluent, varied completion:

<a id="gpt-loading-gpt-2-5" name="gpt-loading-gpt-2-5"></a>

```python
out = gpt2.generate(enc.encode('The secret of a good deep learning '
                               'textbook is'), 40, temperature=0.8,
                    top_k=50)
d2l.print_wrapped(enc.decode(out))
```

### The Modern Recipe <a id="sec_modern-recipe" name="sec_modern-recipe"></a>

Comparing the 2019 `load_gpt2()` configuration against our default `GPT` highlights the four core upgrades that define modern open-weights decoder-only language models ([Table: Architectures of seven open-weights model families, as reported in…](#tab_modern-recipe)):

1. **Normalization:** Pre-norm `RMSNorm` without biases ([RMSNorm](#subsec_rmsnorm)) instead of `LayerNorm`, often paired with per-head **QK-Norm** ([Query--Key Normalization (QK-Norm)](#subsec_qk-norm)) or sublayer-output normalization (OLMo 2, Gemma 3).
2. **Positions:** **Rotary Position Embeddings (RoPE)** ([Section 10.4](16_chapter_attention.md#sec_positional-information)) inside each attention layer instead of a fixed learned position table `wpe`.
3. **Feed-forward network:** Bias-free gated **`SwiGLU`** (or `GeGLU`) instead of a two-layer `GELU` MLP.
4. **Inference cache & capacity scaling:** **Grouped-query attention (GQA)**, **sliding-window attention**, or **low-rank latent compression (MLA)** to shrink the KV cache ([Section 11.3](#sec_kv-cache)), and **Mixture-of-Experts (MoE)** layers ([Section 11.7](#sec_moe)) to scale total parameters without scaling per-token FLOPs.

Architectures of seven open-weights model families, as reported in their technical reports, 2023 to 2025. Attention and cache: [Shrinking the KV Cache](#sec_kv-cache-reduction). Normalization: [Section 11.1](#sec_transformer-block). Positions: [Section 10.4](16_chapter_attention.md#sec_positional-information). Mixture of experts: [Section 11.7](#sec_moe).

<a id="tab_modern-recipe" name="tab_modern-recipe"></a>

| Model | Attention and cache | Normalization | Positions | FFN | Dense or MoE |
|:--|:--|:--|:--|:--|:--|
| Mistral 7B (2023) (Jiang et al., 2023) | GQA $32{:}8$; sliding window 4096 | RMSNorm, pre | RoPE, base $10^4$ | SwiGLU | Dense |
| Llama 3 (2024) | GQA $32{:}8$ (8B), $64{:}8$ (70B), $128{:}8$ (405B) | RMSNorm, pre | RoPE, base $5 \times 10^5$ | SwiGLU | Dense |
| Qwen3 (2025) (Yang et al., 2025) | GQA: $64{:}8$ dense (32B), $64{:}4$ MoE (235B-A22B) | RMSNorm, pre; QK-norm | RoPE, base $10^6$; YaRN | SwiGLU | Dense, and MoE: 128 experts, 8 active |
| OLMo 2/3 (2024/25) (OLMo, 2025; OLMo3, 2025) | MHA (7B), GQA (32B); OLMo 3: window 4096 on 3 of 4 layers | RMSNorm on sublayer outputs; QK-norm | RoPE | SwiGLU | Dense |
| DeepSeek-V3 (2024) (Liu et al., 2024) | MLA: KV compressed to a 512-dim latent | RMSNorm, pre | Decoupled RoPE (64-dim shared key) | SwiGLU | MoE: 256 experts + 1 shared, 8 active |
| Gemma 3 (2025) (Gemma & Team, 2025) | GQA; local:global $5{:}1$, window 1024 | RMSNorm, pre and post; QK-norm | RoPE, base $10^6$ global, $10^4$ local | GeGLU | Dense |
| gpt-oss (2025) (OpenAI, 2025) | GQA $64{:}8$; window 128 on alternate layers; learned sinks | RMSNorm, pre | RoPE; YaRN | SwiGLU, clamped | MoE: 128 or 32 experts, 4 active |

### Summary <a id="summary-2" name="summary-2"></a>

A **decoder-only GPT** places $L$ causal `TransformerBlock` layers between a token embedding table $\mathbf{E} \in \mathbb{R}^{V \times d}$ and a final normalization plus weight-tied output projection $\mathbf{E}^\top$, predicting next-token logits at all $T$ sequence positions in a single parallel forward pass ([Eq. 11.2.1](#eq_gpt-loss)). Training with **AdamW** (applying weight decay selectively to 2D matrices), linear warmup, cosine decay, and gradient clipping (`LMOptimizer`) drives our 4.8M-parameter byte-level `GPT` well below the bigram entropy of English text within 1,000 steps. In controlled comparisons at matched parameter count and compute, `SwiGLU` outperforms `GELU` by roughly $0.06$ nats/byte against a $0.01$-nat seed spread, and `GPT` opens a steadily widening advantage over a matched `RNNLM` at deeper context positions $t$. Contemporary open-weights LLMs ([Table: Architectures of seven open-weights model families, as reported in…](#tab_modern-recipe)) share this pre-norm `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` recipe, differing mainly in how they compress the KV cache ([Section 11.3](#sec_kv-cache)) and whether they replace the dense FFN with a Mixture of Experts ([Section 11.7](#sec_moe)).

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_gpt-recipe" name="ex_gpt-recipe"></a>**Ablating the training recipe (`LMOptimizer`).** `LMOptimizer` combines four ingredients: selective weight decay ($\lambda = 0.1$ on 2D weight matrices only), linear warmup (100 steps), cosine decay, and global gradient clipping ($\|\nabla \mathcal{L}\|_2 \le 1.0$). Train our 6-block byte-level `GPT` for 1,000 steps while disabling one ingredient at a time: (a) applying weight decay to *all* parameters including embeddings and RMSNorm gains, (b) no warmup (`warmup=0`), (c) constant learning rate (`lr=2e-3` throughout), and (d) no gradient clipping. Which single change hurts validation loss the most?

2. <a id="ex_gpt-checkpoint-mismatches" name="ex_gpt-checkpoint-mismatches"></a>**Auditing the GPT-2 checkpoint tensor map.** The GPT-2 `model.safetensors` file holds 148 weight/bias tensors (plus 12 legacy causal mask buffers `h.i.attn.bias`). Write a short check verifying that `d2l.num_params(gpt2)` equals the total element count of the 148 parameter tensors in the file ($124{,}439{,}808$), and explain from your framework's linear-layer weight layout whether `c_attn.weight` must be transposed on load.

3. <a id="ex_gpt-tied-head" name="ex_gpt-tied-head"></a>**Zero-layer tied-embedding baseline ($L = 0$).** Consider `GPT` with `num_blks=0`: input token $x_t$ is embedded as $\mathbf{e}_{x_t}$, normalized by `RMSNorm`, and dotted with $\mathbf{E}^\top$ to produce logits $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$.
   1. What class of statistical language model ($n$-gram order) can a 0-block model represent?
   2. Why does tying the input and output embeddings ($\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$) force the symmetric matrix $\mathbf{E}\mathbf{E}^\top$ to assign its largest diagonal entry to $x_{t+1} = x_t$ if all rows of $\mathbf{E}$ have equal norm, and how does the untied or 1-block model break this symmetry?

4. <a id="ex_gpt-bits-per-byte" name="ex_gpt-bits-per-byte"></a>**Comparing bits-per-byte across tokenizers (Byte-level GPT vs. BPE GPT-2).** A byte-level model reports cross-entropy in nats/byte, whereas GPT-2 reports cross-entropy in nats/subword-token.
   1. Show that on any passage of $N_B$ UTF-8 bytes that `enc.encode` tokenizes into $N_T$ subword tokens, the exact **bits-per-byte (bpb)** of a subword model with mean per-token negative log-likelihood $\mathcal{L}_{\textrm{tok}}$ (in nats/token) is $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$.
   2. Evaluate both our 4.8M-parameter byte-level `model` and pretrained 124M-parameter `gpt2` in bits-per-byte on the first 10,000 bytes of the WikiText-103 validation set.

5. **Top-$p$ (nucleus) sampling.** Extend `GPT.generate` with an optional `top_p` argument ($0 < p < 1$) (Holtzman et al., 2020) that sorts the temperature-scaled probabilities in descending order and masks out tokens beyond the smallest prefix whose cumulative probability exceeds $p$. Compare completions from `gpt2` on the prompt `"Alan Turing theorized that computers would"` using `top_p=0.9, temperature=0.8` versus unfiltered `temperature=1.2`.

6. <a id="ex_gpt-qk-norm-sensitivity" name="ex_gpt-qk-norm-sensitivity"></a>**Learning-rate stability with QK-Norm.** Train our 6-block byte-level `GPT` across peak learning rates $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ with standard `CausalAttention` versus a variant that applies `RMSNorm(d_h)` to `q` and `k` inside `CausalAttention.qkv` ([Query--Key Normalization (QK-Norm)](#subsec_qk-norm)). How does QK-Norm shift the maximum stable learning rate?

[Discussions](https://d2l.discourse.group/t/36775)

## The KV Cache and Cache Reduction <a id="sec_kv-cache" name="sec_kv-cache"></a>

Look closely at what `GPT.generate` ([Sampling from the Model](#subsec_gpt-sampling)) does at decoding step $t$: to sample token $t+1$, it runs a full forward pass over the entire prefix $x_{1:t}$ of length $t$, reads only the last logit vector $\mathbf{z}_t \in \mathbb{R}^V$, appends $x_{t+1}$, and on step $t+1$ feeds $x_{1:t+1}$ through all $L$ blocks all over again. Because causal attention is lower-triangular, representation $s \le t$ at every layer depends only on tokens $1, \dots, s$, so recomputing the keys and values at positions $1, \dots, t-1$ on step $t$ reproduces the exact same tensors computed on step $t-1$. Across $T$ generated tokens, this redundant recomputation passes $O(T^2)$ tokens through the weight matrices where $T$ would do.

Storing past keys and values in a **key--value (KV) cache** ([Figure: One decoding step at position $t$](#fig_kv-cache)) eliminates this redundancy: at step $t$, each layer projects only the single new token $x_t$ into $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$, writes $(\mathbf{k}_t, \mathbf{v}_t)$ into slot $t$ of a pre-allocated buffer, and attends $\mathbf{q}_t$ against the cached prefix $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$.

Eliminating redundant FLOPs, however, exposes a hardware bottleneck: **memory capacity and memory bandwidth**. During single-token decoding, every generated token must stream both the model weights and the entire KV cache from GPU memory (HBM) to perform a handful of matrix--vector products. At long contexts or large batches, the KV cache grows to tens of gigabytes and caps decoding throughput. The first half of this section builds the cached forward pass and analyzes **prefill**, **decode**, and **batching** on the hardware roofline. The second half ([Shrinking the KV Cache](#sec_kv-cache-reduction)) compresses the KV cache along its three dimensions: head count (**GQA/MQA**), channel width (**low-rank key--value projections**), and sequence length (**sliding windows with attention sinks**).

<a id="kv-cache-generation-and-the-kv-cache" name="kv-cache-generation-and-the-kv-cache"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### From Recomputation to Caching <a id="from-recomputation-to-caching" name="from-recomputation-to-caching"></a>

![One decoding step at position $t$. Naive generation recomputes every key, value, and score row of the prefix and then uses only the last row. With a KV cache, the past keys and values are read from memory, and the step computes a single new key, value, and score row.](img/mdl-transformers-kv-cache.svg)

<a id="fig_kv-cache" name="fig_kv-cache"></a>

#### The Cached Forward Pass <a id="subsec_kv-cache-cached-forward" name="subsec_kv-cache-cached-forward"></a>

Why do we cache keys and values $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ at each block rather than queries $\mathbf{Q}_{1:t}$ or residual states $\mathbf{H}_{1:t}$? Under causal masking, query $\mathbf{q}_s$ ($s < t$) is used only when emitting token $s+1$ and is never referenced again. And caching the *post-RoPE* keys $\mathbf{k}_s$ and values $\mathbf{v}_s$ (each of shape $(B, H_{\textrm{kv}}, 1, d_h)$) means past tokens never need to be re-projected by $\mathbf{W}_k, \mathbf{W}_v$ or re-rotated by RoPE.

`init_cache` pre-allocates zeroed key and value buffers `ks, vs` of shape $(B, H_{\textrm{kv}}, T_{\max}, d_h)$ for each of the $L$ blocks. [Figure: The cache buffer of one block during the step at position $t$ (one…](#fig_mdl-transformers-kv-buffer) shows one such buffer in the middle of generation: the slots before position $t$ are filled, the current step writes slot $t$, and the remaining slots are still zero and hidden by the mask.

![The cache buffer of one block during the step at position $t$ (one sequence, one key--value head). Slots $0, \dots, t-1$ hold the keys and values of earlier steps. The step writes $\mathbf{k}_t$ and $\mathbf{v}_t$ into slot $t$. The slots after $t$ are still zero and the mask hides them, so query $t$ attends to slots $0, \dots, t$.](img/mdl-transformers-kv-buffer.svg)

<a id="fig_mdl-transformers-kv-buffer" name="fig_mdl-transformers-kv-buffer"></a>

`forward_cached(model, X, ks, vs, t)` processes a slice `X` of $n$ new tokens starting at position offset `t` (passing `offset=t` to RoPE or indexing `pos_emb[t:t+n]`), writes their keys and values into `[:, :, t:t+n, :]`, and attends against `[:, :, :t+n, :]`:

<a id="kv-cache-the-cached-forward-pass-1" name="kv-cache-the-cached-forward-pass-1"></a>

```python
def init_cache(model, batch_size, max_len):
    """Zeroed keys and values: for every block one buffer of each, of
    shape (batch, kv heads, max_len, head width)."""
    attn = model.blks[0].attention
    shape = (batch_size, attn.num_kv_heads, max_len,
             attn.kv_hiddens // attn.num_kv_heads)
    p = next(model.parameters())
    cache = [torch.zeros(shape, device=p.device, dtype=p.dtype)
             for _ in range(2 * len(model.blks))]
    for u in cache:  # Fixed addresses, which a compiled step writes into
        torch._dynamo.mark_static_address(u)
    return cache[::2], cache[1::2]

def forward_cached(model, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    T = X.shape[1]
    pos = t + torch.arange(T, device=X.device)  # t: an int or a tensor
    H, tables = model.token_emb(X), None
    if model.pos == 'learned':
        H = H + model.pos_emb(pos)
    else:  # RoPE angles of positions t, ..., t + T - 1, for every block
        tables = d2l.rope_tables(T, model.head_width, t, device=X.device)
    # Query t + i sees the filled positions 0, ..., t + i of the buffer
    mask = torch.arange(ks[0].shape[2], device=X.device) <= pos[:, None]
    for i, blk in enumerate(model.blks):  # Pre-norm, as in d2l.GPT
        attn = blk.attention
        q, k, v = attn.qkv(blk.norm1(H), t, tables)  # Rotated at t, ...
        ks[i][:, :, pos], vs[i][:, :, pos] = k, v    # Written in place
        # Attention over the whole buffer; each group of query heads
        # reads one key-value head: (batch, kv heads, group, T, max_len)
        q = q.unflatten(1, (attn.num_kv_heads, -1))
        S = q @ ks[i][:, :, None].transpose(-1, -2) / math.sqrt(q.shape[-1])
        Y = d2l.masked_softmax(S, mask) @ vs[i][:, :, None]
        H = H + attn.W_o(Y.flatten(1, 2).transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H[:, -1]), model.token_emb.weight), ks, vs
```

Using `forward_cached`, `generate_cached` splits generation into two stages: (1) **prefill**, which processes the entire prompt of length $T_p$ in one parallel call (`t = 0, n = T_p`), and (2) **decode**, which processes one newly sampled token per step (`n = 1` at offset `t = T_p, T_p+1, ...`):

<a id="kv-cache-the-cached-forward-pass-2" name="kv-cache-the-cached-forward-pass-2"></a>

```python
def sample(logits, temperature=1.0, top_k=None):
    """One token per row of logits (batch, vocab), as generate draws it."""
    logits = logits / temperature
    if top_k is not None:
        cutoff = torch.topk(logits, top_k).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
    return torch.multinomial(F.softmax(logits, -1), 1)

# One-token steps of fixed shape, compiled once and replayed as CUDA graphs
# (mode='reduce-overhead' sets the first option; the second turns off a
# one-pass softmax that does not apply to a single query over a long cache)
decode_step = torch.compile(forward_cached, dynamic=True, options={
    'triton.cudagraphs': True, 'online_softmax': False})

@torch.inference_mode()
def decode(model, logits, ks, vs, t, num_tokens, temperature=1.0,
           top_k=None):
    """Sample num_tokens tokens per sequence, the first from logits and
    each next one after a step at positions t, t + 1, ...; returns them as
    (batch, num_tokens), and the cache."""
    pos = torch.arange(t, t + num_tokens, device=logits.device)
    tokens = [sample(logits, temperature, top_k)]
    for i in range(num_tokens - 1):  # No step after the last token
        logits, ks, vs = decode_step(model, tokens[-1], ks, vs, pos[i])
        tokens.append(sample(logits, temperature, top_k))
    return torch.cat(tokens, 1), ks, vs

@d2l.add_to_class(d2l.GPT)
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    X = torch.tensor(prefix, device=next(self.parameters()).device)[None]
    ks, vs = init_cache(self, 1, len(prefix) + num_tokens)
    with torch.inference_mode():  # Prefill: the whole prompt in one call
        logits, ks, vs = forward_cached(self, X, ks, vs, 0)
    tokens = decode(self, logits, ks, vs, len(prefix), num_tokens,
                    temperature, top_k)[0]
    return list(prefix) + tokens[0].tolist()
```

#### Checking Exact Equivalence <a id="subsec_kv-cache-same-logits" name="subsec_kv-cache-same-logits"></a>

Before timing `generate_cached`, we verify that prefilling a prompt and stepping one token at a time through the cache produces the **exact same logits** (to within floating-point rounding $\sim 10^{-6}$) as running `model(X)` on the full sequence at once, for both `pos='rope'` and `pos='learned'`:

<a id="kv-cache-checking-the-cache-2" name="kv-cache-checking-the-cache-2"></a>

```python
gpt = d2l.GPT
```

We now instantiate a 3-block `GPT` under both rotary (`pos='rope'`) and learned absolute (`pos='learned'`) positional embeddings, prefill the first $16$ tokens of a $48$-token sequence in one call, step through the remaining $32$ positions one token at a time, and measure the maximum absolute discrepancy against the full uncached forward pass `model(x)`:

<a id="kv-cache-same-logits-measured-1" name="kv-cache-same-logits-measured-1"></a>

```python
for pos in ('rope', 'learned'):
    model = gpt(vocab_size=97, num_hiddens=128, num_heads=4, num_blks=3,
                pos=pos).eval()
    x = torch.randint(0, 97, (1, 48))
    ks, vs = init_cache(model, 1, 48)
    with torch.inference_mode():
        full = model(x)[0, 15:]  # Logits after positions 15, ..., 47
        logits, ks, vs = forward_cached(model, x[:, :16], ks, vs, 0)
        outs = [logits]
        for t in range(16, 48):
            logits, ks, vs = forward_cached(model, x[:, t:t + 1], ks, vs, t)
            outs.append(logits)
    err = (torch.cat(outs) - full).abs().max()
    print(f'{pos}: max |full - cached| = {err:.1e}')
```

#### Measuring the Quadratic-to-Linear Speedup <a id="subsec_kv-cache-speedup" name="subsec_kv-cache-speedup"></a>

On a 12-layer GPT-2-sized model ($d = 768, H = 12, L = 12$), comparing the wall-clock time of one uncached forward pass over $n$ tokens (`time_forward`, which naive decoding repeats at *every* step) against one cached decode step at context length $n$ (`time_decode`) shows why caching is mandatory for long-context generation:

<a id="kv-cache-same-logits-measured-2" name="kv-cache-same-logits-measured-2"></a>

```python
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
device = d2l.try_gpu()
model = gpt(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
            max_len=4096).to(device).eval()  # GPT-2's vocabulary and size
print(f'{d2l.num_params(model) / 1e6:.0f}M parameters')
```

Next, we define two timing helpers using `d2l.Benchmark`: `time_forward(model, n)` measures a compiled full-prefix forward pass over $n$ tokens, while `time_decode(model, batch_size, n)` averages the wall-clock latency of $32$ single-token cached decode steps starting at context length $n$:

<a id="kv-cache-checking-the-cache-3" name="kv-cache-checking-the-cache-3"></a>

```python
def time_forward(model, n):
    """Seconds for a compiled forward pass over n random tokens."""
    device = next(model.parameters()).device
    x = torch.randint(0, model.token_emb.num_embeddings, (1, n),
                      device=device)
    forward = torch.compile(model)
    with torch.inference_mode():
        return d2l.Benchmark(lambda: forward(x)[:, -1]).time

def time_decode(model, batch_size, n):
    """Seconds per decode step for batch_size sequences at context n,
    averaged over 32 steps."""
    device = next(model.parameters()).device
    logits = torch.zeros(batch_size, model.token_emb.num_embeddings,
                         device=device)  # Uniform: random first tokens
    ks, vs = init_cache(model, batch_size, n + 32)
    return d2l.Benchmark(
        lambda: decode(model, logits, ks, vs, n, 33)).time / 32
```

Sweeping the context length $n$ across powers of two from $256$ to $4{,}032$ tokens contrasts the linear growth of each uncached step against the nearly flat latency of a cached decode step:

<a id="kv-cache-checking-the-cache-4" name="kv-cache-checking-the-cache-4"></a>

```python
lengths, t_naive, t_cached = [256, 512, 1024, 2048, 4032], [], []
for n in lengths:
    t_naive.append(time_forward(model, n))
    t_cached.append(time_decode(model, 1, n))
    print(f'n={n:4d}: naive {1e3 * t_naive[-1]:5.1f} ms, '
          f'cached {1e3 * t_cached[-1]:4.1f} ms per token')
```

Plotting both per-token latency curves on log--log axes shows a naive step whose cost grows in proportion to the context length $n$ and a cached step that is nearly flat (the new query is still scored against all $n$ cached keys, but this cost has a small constant):

<a id="kv-cache-checking-the-cache-1" name="kv-cache-checking-the-cache-1"></a>

```python
d2l.plot(lengths, [[1e3 * t for t in t_naive], [1e3 * t for t in t_cached]],
         'context length', 'ms per token', legend=['naive', 'cached'],
         xscale='log', yscale='log')
```

Cumulated over an end-to-end generation of $256$ new tokens after a $3{,}584$-token prompt, replacing `model.generate` with `model.generate_cached` yields more than an order-of-magnitude wall-clock speedup:

<a id="kv-cache-same-logits-measured-3" name="kv-cache-same-logits-measured-3"></a>

```python
prefix = list(range(3584))  # Any token ids will do for timing
for name, gen in (('naive ', model.generate),
                  ('cached', model.generate_cached)):
    t = d2l.Benchmark(lambda: gen(prefix, 256), warmup=1, repeats=1).time
    print(f'{name}: 256 tokens in {t:4.1f} s = {256 / t:5.1f} tokens/s')
```

### Memory Capacity and the Hardware Roofline <a id="subsec_kv-cache-memory" name="subsec_kv-cache-memory"></a>

For a model with $L$ blocks, batch size $B$, sequence length $n$, and $H_{\textrm{kv}}$ key--value heads of width $d_h$ stored at $b$ bytes per number ($b = 4$ for FP32, $2$ for BF16/FP16, $1$ for FP8), each block stores two tensors ($\mathbf{K}$ and $\mathbf{V}$) of shape $(B, H_{\textrm{kv}}, n, d_h)$. The total KV cache footprint is therefore

$$
M_{\textrm{KV}}(n, B) \;=\; 2 \, b \, B \, L \, n \, H_{\textrm{kv}} \, d_h \;\;\textrm{bytes}.
$$

<p align="right">(11.3.1)</p>

<a id="eq_kv-cache-bytes" name="eq_kv-cache-bytes"></a>

<a id="kv-cache-memory-required-by-the-kv-cache-1" name="kv-cache-memory-required-by-the-kv-cache-1"></a>

```python
#@save
def kv_cache_bytes(model, num_tokens, batch_size=1, bytes_per_elem=4):
    """Bytes of the keys and values of num_tokens positions in every block
    of a GPT, for batch_size sequences."""
    attn = model.blks[0].attention
    return (2 * len(model.blks) * attn.kv_hiddens * num_tokens * batch_size
            * bytes_per_elem)
```

Evaluating `kv_cache_bytes` on our 124M-parameter FP32 model at $n = 4{,}096$ tokens confirms that the allocated cache buffers match [Eq. 11.3.1](#eq_kv-cache-bytes) ($288\textrm{ MiB}$) and already exceed half the $471\textrm{ MiB}$ footprint of the model weights:

<a id="kv-cache-the-memory-bill" name="kv-cache-the-memory-bill"></a>

```python
bytes_per_param = 4  # fp32 weights
weight_bytes = bytes_per_param * d2l.num_params(model)
ks, vs = init_cache(model, 1, 4096)
print(f'cache buffers {sum(u.nbytes for u in ks + vs) / 2**20:.0f} MiB, '
      f'formula {kv_cache_bytes(model, 4096) / 2**20:.0f} MiB, '
      f'weights {weight_bytes / 2**20:.0f} MiB')
```

#### Prefill vs. Decode on the Roofline <a id="subsec_kv-cache-prefill-decode" name="subsec_kv-cache-prefill-decode"></a>

Why did a 2,048-token prefill take nearly the same order of magnitude of time per call as some fifteen single-token decode steps? The **roofline model** ([Figure: The fp32 roofline of an RTX 4090](#fig_kv-cache-roofline)) explains the difference via **arithmetic intensity** (FLOPs performed per byte transferred between HBM and the compute units):

- **Prefill ($n = 2048$ tokens in parallel, compute-bound):** Each weight matrix $\mathbf{W}$ is read from HBM once and multiplied by $B n$ token vectors ($2 B n N_{\textrm{params}}$ FLOPs across $b_w N_{\textrm{params}}$ weight bytes), giving an arithmetic intensity of $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$—well above the GPU's ridge point, saturating the tensor cores.
- **Single-stream decode ($B = 1, n = 1$ token per step, memory-bandwidth bound):** Each step performs only $2 N_{\textrm{params}}$ matrix--vector FLOPs while streaming **all** $b_w N_{\textrm{params}}$ weight bytes plus $M_{\textrm{KV}}(n, 1)$ cache bytes from HBM, giving an arithmetic intensity of $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$ (in FP32, or $1.0\textrm{ FLOP/byte}$ in BF16)—more than $100\times$ below the compute roof.

![The fp32 roofline of an RTX 4090. Attainable throughput is the smaller of the compute roof, about 83 TFLOP/s, and the arithmetic intensity times the memory bandwidth of about 1 TB/s; the two meet at the ridge point of about 82 FLOPs per byte. A decode step of a GPT-2-sized model at a context of 2,048 tokens performs 0.38 FLOPs per byte and sits far down the bandwidth slope; a prefill of 2,048 tokens, at about 780 counting weights and cache only, sits under the roof.](img/mdl-transformers-roofline.svg)

<a id="fig_kv-cache-roofline" name="fig_kv-cache-roofline"></a>

<a id="kv-cache-prefill-is-compute-bound-decode-is-memory-bound" name="kv-cache-prefill-is-compute-bound-decode-is-memory-bound"></a>

```python
t_prefill = time_forward(model, 2048)
t_decode = time_decode(model, 1, 2048)
```

Comparing the resulting token throughputs and arithmetic intensities against a $1\textrm{ TB/s}$ HBM bandwidth budget shows why single-stream decode sits near the memory-bandwidth ceiling while a $2{,}048$-token prefill achieves more than $100\times$ higher throughput:

<a id="kv-cache-prefill-and-decode-1" name="kv-cache-prefill-and-decode-1"></a>

```python
bandwidth = 1e12  # bytes/s, about an RTX 4090
flops = 2 * d2l.num_params(model)  # One decode step at context 2048
moved = weight_bytes + kv_cache_bytes(model, 2048)
print(f'prefill: {2048 / t_prefill:6.0f} tokens/s')
print(f'decode:  {1 / t_decode:6.0f} tokens/s, bandwidth ceiling '
      f'{bandwidth / moved:.0f} tokens/s')
print(f'FLOPs per byte: decode {flops / moved:.2f}, '
      f'prefill about {2048 * flops / moved:.0f}')
```

#### Batched Decoding <a id="subsec_kv-cache-batching" name="subsec_kv-cache-batching"></a>

Because a single-stream decode step ($B = 1$) spends its time streaming the model's weight bytes $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ from HBM, decoding a batch of $B$ sequences simultaneously reuses each weight read across all $B$ tokens while reading $B$ distinct KV caches ($B \, M_{\textrm{KV}}(n, 1)$ bytes). At memory bandwidth $\mathcal{B}_{\textrm{HBM}}$ (bytes/s), the bandwidth-limited decode throughput (tokens/s) is

$$
\textrm{Throughput}(B, n) \;\le\; \frac{B \, \mathcal{B}_{\textrm{HBM}}}{M_{\textrm{weights}} + B \, M_{\textrm{KV}}(n, 1)}.
$$

<p align="right">(11.3.2)</p>

<a id="eq_kv-cache-batch-throughput" name="eq_kv-cache-batch-throughput"></a>

At small batch sizes ($B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$), throughput grows nearly linearly with $B$ ("free batching"); as $B$ or $n$ grows large ($B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$), KV cache reads dominate HBM traffic and throughput saturates at the **KV-bandwidth ceiling** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$:

<a id="kv-cache-batched-decoding" name="kv-cache-batched-decoding"></a>

```python
batches, measured, bounds = [1, 4, 16, 64], [], []
for n in (128, 1024):
    measured.append([b / time_decode(model, b, n) for b in batches])
    nc = kv_cache_bytes(model, n)  # One sequence's cache
    bounds.append([b * bandwidth / (weight_bytes + b * nc) for b in batches])
    print(f'n={n}: ' + ', '.join(f'{r:.0f}' for r in measured[-1])
          + ' tokens/s')
d2l.plot(batches, measured + bounds, 'batch size', 'tokens per second',
         legend=['n=128', 'n=1024'], fmts=('C0-o', 'C1-s', 'C0:', 'C1:'),
         xscale='log', yscale='log', legend_loc='lower right')
```

### Shrinking the KV Cache <a id="sec_kv-cache-reduction" name="sec_kv-cache-reduction"></a>

Because both memory capacity ([Eq. 11.3.1](#eq_kv-cache-bytes)) and the large-batch decode throughput ceiling ([Eq. 11.3.2](#eq_kv-cache-batch-throughput)) are governed by the per-sequence cache size $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$, modern Transformer architectures compress the product $n \cdot H_{\textrm{kv}} \cdot d_h$ along three orthogonal axes:

1. **Fewer key--value heads ($H_{\textrm{kv}} < H$):** Grouped-query attention (GQA) (Ainslie et al., 2023) and multi-query attention (MQA) (Shazeer, 2019) share each key--value head across $G = H / H_{\textrm{kv}}$ query heads ([Figure: Query heads and the key--value heads they read](#fig_gqa)).
2. **Narrower per-token representations ($2 H_{\textrm{kv}} d_h \to r$):** Low-rank key--value projections and Multi-Head Latent Attention (MLA) (Liu et al., 2024) compress all heads' keys and values into a low-dimensional latent vector ([Axis 2: Low-Rank Key--Value Projections](#subsec_kv-cache-low-rank)).
3. **Shorter cached context ($n \to w + s$):** Sliding-window attention evicts tokens older than a window $w$, while keeping $s \ge 1$ initial **attention sink** tokens (Xiao et al., 2024) so the softmax denominator remains stable ([Axis 3: Sliding Windows and Attention Sinks](#subsec_kv-cache-sinks)).

![Query heads and the key--value heads they read. Multi-head attention gives every query head its own key--value head; grouped-query attention shares one per group of query heads; multi-query attention shares a single one across all of them. The cache scales with the number of key--value heads.](img/mdl-transformers-gqa.svg)

<a id="fig_gqa" name="fig_gqa"></a>

#### Axis 1: Grouped-Query Attention and Checkpoint Uptraining <a id="subsec_kv-cache-gqa-quality" name="subsec_kv-cache-gqa-quality"></a>

Our `CausalAttention` class ([Section 11.2](#sec_gpt)) already accepts `num_kv_heads`: setting $H_{\textrm{kv}} = H / G$ shrinks $\mathbf{W}_{qkv}$ and cuts $M_{\textrm{KV}}$ by a factor of $G = H / H_{\textrm{kv}}$. Moreover, Ainslie et al. (2023) showed that an existing multi-head checkpoint ($H_{\textrm{kv}} = H$) can be converted into a GQA or MQA model by **mean-pooling** each group of $G$ key and value projection heads (`pool_heads`) and **uptraining** for a small fraction ($\sim 5\text{--}10\%$) of the original training budget.

We compare training our 6-block byte-level `GPT` ($H = 8$) from scratch for 1,000 steps at $H_{\textrm{kv}} \in \{8, 2\}$ (and at $H_{\textrm{kv}} = 2$ for only 50 steps) against converting the trained $H_{\textrm{kv}} = 8$ checkpoint down to $H_{\textrm{kv}} = 2$, by mean-pooling and by keeping the first head of each group, both zero-shot (0 steps) and after 50 and 100 steps ($10\%$) of uptraining, in two runs:

<a id="kv-cache-reduction-cache-size-and-validation-loss-1" name="kv-cache-reduction-cache-size-and-validation-loss-1"></a>

```python
def pool_heads(target, source, pool):
    """Load the weights of source into target, which has fewer key-value
    heads. Each key (and value) projection of target is the mean of those
    of a group of consecutive heads of source (pool='mean'), or the first
    of them (pool='first')."""
    src, tgt = source.blks[0].attention, target.blks[0].attention
    group = src.num_kv_heads // tgt.num_kv_heads
    state = source.state_dict()
    for name, W in state.items():
        if name.endswith('W_qkv.weight'):  # Rows: d queries, keys, values
            q, k, v = W.split([W.shape[1], src.kv_hiddens, src.kv_hiddens])
            k, v = (u.unflatten(0, (tgt.num_kv_heads, group, -1))
                    for u in (k, v))
            k, v = ((u.mean(1) if pool == 'mean' else u[:, 0]).flatten(0, 1)
                    for u in (k, v))
            state[name] = torch.cat([q, k, v])
    target.load_state_dict(state)
    return target.to(next(source.parameters()).device)
```

We now train our 6-block byte-level `GPT` on `WikiText103` at $H_{\textrm{kv}} \in \{8, 2\}$ and evaluate `pool_heads` with both `'mean'` and `'first'` head pooling across $0$, $50$, and $100$ uptraining steps:

<a id="kv-cache-cache-against-quality" name="kv-cache-cache-against-quality"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=128)

def trained(num_kv_heads, num_steps=1000):
    """A d2l.GPT trained from scratch with the recipe of the GPT section."""
    lm = gpt(len(data.vocab), num_kv_heads=num_kv_heads)
    optimizer = d2l.LMOptimizer(lm, lr=2e-3, num_steps=num_steps,
                                warmup=min(100, num_steps // 10))
    d2l.train_steps(lm, data, optimizer, num_steps)
    return lm

def val_loss(lm):
    return math.log(d2l.lm_perplexity(lm, data.val_dataloader()))

for run in (1, 2):
    mha = trained(8)
    print(f'run {run}, trained from scratch: H_kv=8 {val_loss(mha):.2f}, '
          f'H_kv=2 {val_loss(trained(2)):.2f}, '
          f'H_kv=2 for 50 steps only {val_loss(trained(2, 50)):.2f}')
    for pool in ('mean', 'first'):
        lm = pool_heads(gpt(len(data.vocab), num_kv_heads=2), mha, pool)
        losses = [val_loss(lm)]
        optimizer = d2l.LMOptimizer(lm, lr=3e-4, num_steps=10**9, warmup=0)
        for _ in range(2):  # Uptraining at a constant rate
            d2l.train_steps(lm, data, optimizer, 50)
            losses.append(val_loss(lm))
        print(f'  H_kv=8 converted by {pool:5s}: {losses[0]:.2f}, after 50 '
              f'steps {losses[1]:.2f}, after 100 steps {losses[2]:.2f}')
```

Sharing keys and values across 4 query heads ($H_{\textrm{kv}} = 2$, a $4\times$ smaller KV cache) costs no measurable quality when trained from scratch (1.34--1.35 against 1.34 nats/byte). Head pooling starts near 2.8 nats/byte, and 100 steps of uptraining bring the mean-pooled model to about 1.47, roughly 90% of the way back, while 50 steps from scratch reach only about 2.7 and keeping the first head of each group trails mean-pooling after uptraining.

#### Axis 2: Low-Rank Key--Value Projections <a id="subsec_kv-cache-low-rank" name="subsec_kv-cache-low-rank"></a>

Instead of reducing the number of heads $H_{\textrm{kv}}$, can we compress the $2 d$-dimensional concatenated key--value vector $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ of each token at layer $i$ into a rank-$r$ subspace ($r \ll 2d$)? We test this directly on pretrained **GPT-2 Small** (`124M`, where $d = 768$ and $2d = 1536$) on a passage of $T = 1024$ tokens of The Time Machine:

<a id="kv-cache-compressing-the-cache-further-1" name="kv-cache-compressing-the-cache-further-1"></a>

```python
gpt2, enc = d2l.load_gpt2().to(device), d2l.gpt2_tokenizer()
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
tokens = torch.tensor(enc.encode(open(fname).read()), device=device)
x, calib = tokens[None, :1024], tokens[None, 1024:2048]
print(f'{len(tokens)} tokens of The Time Machine')
```

To intercept and transform the keys and values inside every layer without rewriting `GPT`, we define `forward_blocks(model, X, attn_fn)`, which delegates block $i$'s attention to a callback `attn_fn(q, k, v, i)`, and verify that standard causal attention matches `gpt2(x)` to within $10^{-5}$ while establishing our baseline `tail_loss` on positions $512 \dots 1023$:

<a id="kv-cache-compressing-the-cache-further-2" name="kv-cache-compressing-the-cache-further-2"></a>

```python
def forward_blocks(model, X, attn_fn):
    """The forward pass of a d2l.GPT with attention computed by
    attn_fn(q, k, v, i) in block i, on inputs of shape (batch, heads,
    length, head width)."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    H = model.token_emb(X)
    if model.pos == 'learned':
        H = H + model.pos_emb(torch.arange(X.shape[1], device=X.device))
    for i, blk in enumerate(model.blks):
        attn = blk.attention
        Y = attn_fn(*attn.qkv(blk.norm1(H)), i)
        H = H + attn.W_o(Y.transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H), model.token_emb.weight)

def tail_loss(logits, X):
    """Mean loss of the next-token predictions from position 512 on."""
    return F.cross_entropy(logits[0, 512:-1], X[0, 513:])

causal = lambda q, k, v, i: F.scaled_dot_product_attention(
    q, k, v, is_causal=True)
with torch.inference_mode():
    logits = forward_blocks(gpt2, x, causal)
    print(f'helper vs model: max deviation '
          f'{(logits - gpt2(x)).abs().max():.1e}')
    full = tail_loss(logits, x)
print(f'full attention: loss {full:.2f}, perplexity {full.exp():.0f}')
```

Using the next 1,024 tokens of the book (`calib`) to fit an empirical PCA/SVD basis $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$ for each layer's concatenated key--value rows (`fit_bases`) and projecting the keys and values of the evaluated passage `x` onto the top $r \in \{512, 256, 128\}$ directions (`projected`) measures how compressible GPT-2's KV cache is even without retraining:

<a id="kv-cache-low-rank-keys-and-values" name="kv-cache-low-rank-keys-and-values"></a>

```python
def kv_rows(k, v):
    """Keys and values of all heads of each token as one row: (T, 2d)."""
    return torch.cat([u[0].transpose(0, 1).flatten(1) for u in (k, v)], 1)

def fit_bases(model, X):
    """Right singular vectors of the key-value rows of X in every block."""
    bases = []
    def fit(q, k, v, i):
        bases.append(torch.linalg.svd(kv_rows(k, v), full_matrices=False)[2])
        return causal(q, k, v, i)
    forward_blocks(model, X, fit)
    return bases

def projected(bases, r):
    """Attention with keys and values projected onto the top r bases."""
    def attn_fn(q, k, v, i):
        P = bases[i][:r]  # (r, 2d), orthonormal rows
        KV = kv_rows(k, v) @ P.T @ P
        k, v = (u.unflatten(1, (k.shape[1], -1)).transpose(0, 1)[None]
                for u in KV.chunk(2, 1))
        return causal(q, k, v, i)
    return attn_fn

with torch.inference_mode():
    bases = fit_bases(gpt2, calib)
    for r in (512, 256, 128):
        loss = tail_loss(forward_blocks(gpt2, x, projected(bases, r)), x)
        print(f'rank {r} of 768: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
```

Because each block computes its $2d$ keys and values from one $d$-dimensional input with one matrix and one bias, they lie in an affine subspace of only $d = 768$ dimensions, the "of 768" in the output. Even post-hoc linear projection compresses GPT-2's KV vectors by $6\times$ ($r = 256$ out of $2d = 1536$) with no measurable degradation (3.61 against 3.58 nats), while $r = 128$ costs more than half a nat; when the low-rank bottleneck is trained end-to-end as in DeepSeek-V2/V3's **Multi-Head Latent Attention (MLA)** (Liu et al., 2024), a single 512-dimensional latent vector replaces all heads' keys and values at $>16\times$ compression.

#### Axis 3: Sliding Windows and Attention Sinks <a id="subsec_kv-cache-sinks" name="subsec_kv-cache-sinks"></a>

Our third axis bounds the sequence length $n$ stored in the cache to a rolling window of the $w$ most recent tokens ([Section 10.6](16_chapter_attention.md#sec_windowed-linear-attention)). However, if we apply a pure sliding window ($w = 256$) to pretrained GPT-2 on a 1,024-token passage, cross-entropy on the tail tokens ($t \ge 512$) jumps from $\sim 3.6$ nats to over $8$ nats.

To see why, `sink_mass` measures the average attention probability that queries at positions $t \ge 64$ assign to **token 0** (the very first token of the sequence) in each of GPT-2's 12 layers:

<a id="kv-cache-a-window-needs-a-sink-1" name="kv-cache-a-window-needs-a-sink-1"></a>

```python
def sink_mass(model, X):
    """Mean attention weight on token 0 of the queries from position 64
    on, one entry per block."""
    masses = []
    def watch(q, k, v, i):  # Explicit causal attention
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        alpha = d2l.masked_softmax(scores, d2l.causal_mask(
            q.shape[2], device=q.device))
        masses.append(alpha[..., 64:, 0].mean())
        return alpha @ v
    forward_blocks(model, X, watch)
    return masses

with torch.inference_mode():
    masses = sink_mass(gpt2, x)
print('mean attention weight on token 0 (uniform would be about 0.003)')
print('block ' + ''.join(f'{i:6d}' for i in range(len(masses))))
print('weight' + ''.join(f'{m:6.2f}' for m in torch.stack(masses).tolist()))
```

In the middle and upper layers of GPT-2, queries place **30% to nearly 60% of their entire attention weight on token 0**, regardless of what word sits at position 0. Because softmax probabilities must sum to $1$, attention heads use the earliest token(s), the only positions visible to *every* causal query, as a default **attention sink** (Xiao et al., 2024) when no local token matches. Once a pure sliding window slides past position 0 ($t \ge w$), removing token 0 from the softmax denominator forces that $30\text{--}60\%$ probability mass onto the remaining window tokens and scrambles the residual stream.

Keeping just $s \in \{1, 4\}$ initial sink tokens fixed at the front of the cache alongside the $w = 256$ most recent tokens ($w + s$ cached tokens in total) restores GPT-2's validation loss almost completely to its full-context baseline:

<a id="kv-cache-a-window-needs-a-sink-2" name="kv-cache-a-window-needs-a-sink-2"></a>

```python
j = torch.arange(x.shape[1], device=device)
allowed = d2l.causal_mask(x.shape[1], device=device)
w = 256  # The window: each query sees itself and the 255 tokens before it
window = allowed & (j[:, None] - j[None, :] < w)
with torch.inference_mode():
    for nsink in (0, 1, 4):
        mask = window | (allowed & (j[None, :] < nsink))
        loss = tail_loss(forward_blocks(
            gpt2, x, lambda q, k, v, i: F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask)), x)
        print(f'window {w} + {nsink} sink tokens: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
print(f'full attention:            loss {full:.2f}, '
      f'perplexity {full.exp():.0f}')
```

### Comparison of Cache-Reduction Methods <a id="comparison-of-cache-reduction-methods" name="comparison-of-cache-reduction-methods"></a>

Summary of KV cache reduction mechanisms along the three factors of $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$.

<a id="tab_kv-cache-reduction" name="tab_kv-cache-reduction"></a>

| Method | Factor reduced | Stored numbers per sequence | Needs training? |
|:--|:--|:--|:--|
| **Shared KV heads (GQA, MQA)** (Shazeer, 2019; Ainslie et al., 2023) | Heads $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | Yes: train from scratch or uptrain ($\sim 5\text{--}10\%$) |
| **Low-rank latent (MLA)** (Liu et al., 2024) | Width $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$ (plus a small rotary key) | Yes for MLA; a post-hoc SVD basis works to $\sim 6\times$ |
| **Sliding window with sinks** (Xiao et al., 2024) | Length $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | Works zero-shot on pretrained models when $s \ge 1$ |

### Summary <a id="summary-3" name="summary-3"></a>

**KV caching** stores the post-RoPE keys and values of past tokens so each decoding step projects only the single new token (`n = 1`), reducing projection work across $T$ generated tokens from $O(T^2)$ to $O(T)$ token evaluations (and attention scoring from $O(T^3)$ to $O(T^2)$) while producing identical logits. On the hardware roofline ([Figure: The fp32 roofline of an RTX 4090](#fig_kv-cache-roofline)), serving splits into compute-bound **prefill** ($n = T_p$ prompt tokens processed in parallel at high arithmetic intensity) and memory-bandwidth-bound **decode** ($n = 1$ token per step at low arithmetic intensity). **Batched decoding** amortizes weight reads across $B$ concurrent sequences ([Eq. 11.3.2](#eq_kv-cache-batch-throughput)), scaling throughput linearly with $B$ until KV cache traffic dominates and throughput saturates at $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$. To raise both capacity and large-batch throughput, modern architectures compress $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$ ([Eq. 11.3.1](#eq_kv-cache-bytes)) along three orthogonal axes ([Table: Summary of KV cache reduction mechanisms along the three factors of…](#tab_kv-cache-reduction)): head count (**GQA/MQA**), channel width (**low-rank KV / MLA**), and sequence length (**sliding windows with attention sinks**).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_kv-cache-70b" name="ex_kv-cache-70b"></a>**Cache memory and batch limits of a 70B model.** Llama 3.1 70B has $L = 80$ layers, hidden size $d = 8192$, $H = 64$ query heads ($d_h = 128$), and $H_{\textrm{kv}} = 8$ key--value heads, stored in BF16 ($b = 2$ bytes).
   1. Use [Eq. 11.3.1](#eq_kv-cache-bytes) to compute the KV cache size $M_{\textrm{KV}}(n, 1)$ of a single sequence at full context length $n = 131{,}072$ ($128\textrm{K}$), and compare it with what the cache would cost under standard MHA ($H_{\textrm{kv}} = 64$).
   2. On an 8-GPU node with $8 \times 80 = 640\textrm{ GB}$ of total HBM (of which $140\textrm{ GB}$ holds the BF16 model weights), what is the maximum batch size $B$ of $128\textrm{K}$-token sequences that can fit in the remaining $500\textrm{ GB}$ under GQA ($H_{\textrm{kv}} = 8$) versus MHA ($H_{\textrm{kv}} = 64$)?

2. <a id="ex_kv-cache-70b-batch" name="ex_kv-cache-70b-batch"></a>**Batched decode throughput and the KV-bandwidth ceiling.** Serve the 70B model of [Exercise: Cache memory and batch limits of a 70B model](#ex_kv-cache-70b) at context length $n = 32{,}768$ on a system with aggregate HBM bandwidth $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$ and $M_{\textrm{weights}} = 140\textrm{ GB}$.
   1. Evaluate the bandwidth upper bound [Eq. 11.3.2](#eq_kv-cache-batch-throughput) at batch sizes $B \in \{1, 8, 32, 128, 512\}$ for both GQA ($H_{\textrm{kv}} = 8$) and MHA ($H_{\textrm{kv}} = 64$).
   2. At what batch size $B_{1/2}$ does each configuration reach half of its asymptotic ceiling $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$?

3. <a id="ex_kv-cache-shared-reads" name="ex_kv-cache-shared-reads"></a>**Prefix sharing across $K$ completions.** Suppose $K = 16$ sequences in a batch share a common system prompt of $n_{\textrm{shared}} = 4096$ tokens and each has generated $n_{\textrm{unique}} = 256$ unique tokens. Modify the denominator of [Eq. 11.3.2](#eq_kv-cache-batch-throughput) when the shared prefix KV cache is stored and read **once** per step for all $K$ sequences, and compute the resulting throughput speedup at $K = 16$ for the 70B GQA model.

4. <a id="ex_kv-cache-quantization" name="ex_kv-cache-quantization"></a>**INT8 / FP8 KV cache quantization.** Store the cached keys and values of GPT-2 in `forward_blocks` using symmetric per-token 8-bit integer quantization: for each token vector $\mathbf{u} \in \mathbb{R}^d$, compute scale $s = \max_j |u_j| / 127$, quantize $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$, and use $\tilde{\mathbf{u}}$ in attention. Measure the change in `tail_loss` on `x` when quantizing keys and values to 8 bits ($4\times$ smaller than our FP32 cache, $2\times$ smaller than BF16) versus 4 bits (`max / 7`, $8\times$ / $4\times$).

5. <a id="ex_kv-cache-sink-logit" name="ex_kv-cache-sink-logit"></a>**Attention sinks and a virtual sink logit ($\textrm{softmax}_1$).** Xiao et al. (2024) and gpt-oss ([Table: Architectures of seven open-weights model families, as reported in…](#tab_modern-recipe)) note that a head needs an attention sink because standard softmax forces attention weights to sum to $1$.
   1. Replace the softmax in `forward_blocks` with $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$ (adding a non-token sink logit $b = 5.0$ to the denominator without adding any value vector).
   2. Evaluate the pure sliding window ($w = 256, s = 0$ kept sink tokens) on GPT-2 with $b = 5.0$. How much of the $s = 0$ loss spike does the virtual denominator logit eliminate?

6. <a id="ex_kv-cache-absorbed" name="ex_kv-cache-absorbed"></a>**Absorbing low-rank key--value reconstructions into $\mathbf{W}_q$ and $\mathbf{W}_o$.** Suppose layer $\ell$ compresses each token $j$ into a single latent vector $\mathbf{c}_j \in \mathbb{R}^r$ ($r \ll d_h H$), from which head $m$'s key and value are reconstructed via $\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$ and $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$ ($\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$).
   1. Show that $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$ and $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$.
   2. Explain why absorbing $\mathbf{B}_{k,m}^\top$ into $\mathbf{W}_{q,m}$ and $\mathbf{B}_{v,m}$ into $\mathbf{W}_{o,m}$ during decoding avoids ever materializing the full keys $\mathbf{k}_{j,m}$ or values $\mathbf{v}_{j,m}$ in HBM, and explain why DeepSeek-V2/V3 applies RoPE to a separate narrow decoupled key $\mathbf{k}_j^{\textrm{RoPE}}$ rather than rotating $\mathbf{c}_j \mathbf{B}_{k,m}$.

7. <a id="ex_kv-cache-streaming" name="ex_kv-cache-streaming"></a>**Implementing a fixed-size streaming ring-buffer cache.** Write a `StreamingCache` variant of `init_cache` and `forward_cached` that pre-allocates only $s + w$ token slots per layer (retaining the first $s = 4$ sink positions in slots $0 \dots s-1$ and overwriting slots $s + ((t - s) \bmod w)$ in a circular buffer for $t \ge s$), and verify that it generates 2,048 tokens using constant $O(s + w)$ cache memory. `gpt2` has only 1,024 learned positions, so either use a model with rotary positions (`pos='rope'`), whose position index may grow without bound, or assign each token of `gpt2` the position of its cache slot, as Xiao et al. (2024) do.

[Discussions](https://d2l.discourse.group/t/36776)

## Encoders, Decoders, and Cross-Attention <a id="sec_transformer" name="sec_transformer"></a>

Every Transformer stack we have built so far has been a **causal decoder** ([Section 11.2](#sec_gpt)): a triangular mask restricts token $i$ to attending to prefix positions $j \le i$, turning a single forward pass into $T$ parallel next-token predictions. Causal masking is essential when generating tokens one by one, since future tokens do not yet exist at inference time. When the *entire* input sequence is already available, as when embedding a document for retrieval, classifying tokens, encoding a source sentence for translation, or encoding an image patch grid ([Section 11.5](#sec_vision-transformer)), forbidding position $i$ from reading positions $j > i$ discards half of the surrounding context.

Depending on which tokens are available at the start of the computation and whether the input and output belong to the same sequence, the same `TransformerBlock` ([Section 11.1](#sec_transformer-block)) supports three canonical wirings ([Figure: The three wirings and their attention patterns (query position runs…](#fig_three-wirings)):

1. **Encoder-only (bidirectional self-attention):** Every token attends to every token (`is_causal=False`), computing a context-aware representation of a complete input sequence in one pass (BERT (Devlin et al., 2018), RoBERTa (Liu et al., 2019), ViT (Dosovitskiy et al., 2021)).
2. **Decoder-only (causal self-attention):** Each token attends only to itself and earlier positions (`is_causal=True`), supporting both prompt reading and autoregressive generation in a single homogeneous stack (GPT, Llama 3, Qwen3).
3. **Encoder--decoder (bidirectional encoder + causal decoder with cross-attention):** A bidirectional encoder maps a source sequence $\mathbf{X}_{\textrm{src}}$ to contextual representations $\mathbf{H}_{\textrm{enc}}$, and a causal decoder generates the target sequence $\mathbf{Y}_{\textrm{tgt}}$ one token at a time while querying $\mathbf{H}_{\textrm{enc}}$ through **cross-attention** (the original 2017 Transformer (Vaswani et al., 2017), T5 (Raffel, 2020), Whisper (Radford, 2023)).

<a id="encoders-decoders-encoders-decoders-and-cross-attention" name="encoders-decoders-encoders-decoders-and-cross-attention"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Encoder, Decoder, and Encoder--Decoder Architectures <a id="encoder-decoder-and-encoder-decoder-architectures" name="encoder-decoder-and-encoder-decoder-architectures"></a>

![The three wirings and their attention patterns (query position runs downward, key position rightward; a filled cell means the query may attend to that key). Encoder-only: every token attends to every token. Decoder-only: each token attends only to itself and its past. Encoder--decoder: the source attends to itself bidirectionally, while each target token attends to the full source through cross-attention (light cells) and to its own past causally. The third panel hides one structural fact: its source rows and its target rows belong to two separate stacks, and every decoder block reads the output of the last encoder block.](img/mdl-transformers-three-wirings.svg)

<a id="fig_three-wirings" name="fig_three-wirings"></a>

### Bidirectional Context and Masked-Token Prediction <a id="bidirectional-context-and-masked-token-prediction" name="bidirectional-context-and-masked-token-prediction"></a>

#### A Bidirectional Encoder <a id="a-bidirectional-encoder" name="a-bidirectional-encoder"></a>

Removing the causal mask from `d2l.TransformerBlock` turns a causal stack into a **bidirectional Transformer encoder** (`TransformerEncoder`), mapping an input batch of token IDs (and an optional padding mask) to contextual representations of shape $(B, n, d)$:

<a id="encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines" name="encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines"></a>

```python
class TransformerEncoder(nn.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.token_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(
            torch.arange(X.shape[1], device=X.device))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

#### The Masked Language Modeling (MLM) Objective <a id="the-masked-language-modeling-mlm-objective" name="the-masked-language-modeling-mlm-objective"></a>

Why can a bidirectional stack not be trained with the next-token prediction objective of [Section 11.2](#sec_gpt)? The target of position $t$ is the token $x_{t+1}$, and that token is the input at position $t+1$. Without a mask, a single block already lets position $t$ attend to position $t+1$ and read its own target there ([Figure: Next-token prediction in one block](#fig_mdl-transformers-leakage)), which collapses next-token prediction to a trivial copy.

![Next-token prediction in one block. Without a mask, position 3 attends to every input, including $x_4$, which is its own target. With the causal mask it reads only positions 1 to 3.](img/mdl-transformers-leakage.svg)

<a id="fig_mdl-transformers-leakage" name="fig_mdl-transformers-leakage"></a>

**Masked Language Modeling (MLM)**, introduced in **BERT** (Devlin et al., 2018), replaces next-token prediction with a cloze task: randomly select a subset of positions $M \subset \{1, \dots, n\}$ (typically $p = 15\%$ of tokens), replace each $x_i$ ($i \in M$) with a dedicated `<mask>` token ID in the corrupted input $\tilde{\mathbf{x}}$, and minimize the cross-entropy of reconstructing the original tokens *only at the masked positions* $i \in M$:

$$
\mathcal{L}_{\textrm{MLM}}(\boldsymbol{\theta}) \;=\; -\frac{1}{|M|} \sum_{i \in M} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}}).
$$

<p align="right">(11.4.1)</p>

<a id="eq_mlm" name="eq_mlm"></a>

We train a 4-block byte-level `MaskedLM` ($d = 128, H = 4, L = 4$) on the exact same WikiText-103 byte stream as in [Section 11.2](#sec_gpt), reserving token ID `MASK = len(data.vocab)` ($256$) for `<mask>`:

<a id="encoders-decoders-the-masked-token-objective" name="encoders-decoders-the-masked-token-objective"></a>

```python
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, p=0.15):
    mask = torch.rand(X.shape, device=X.device) < p
    return torch.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        for X, _ in batches:
            Xm, mask = mask_tokens(X)
            yield Xm, torch.where(mask, X, -100)

class MaskedLM(nn.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, X):
        return F.linear(self.encoder(X), self.encoder.token_emb.weight)

device = d2l.try_gpu()
model = MaskedLM(TransformerEncoder(len(data.vocab) + 1)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                              weight_decay=0.0)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

#### Loss by Available Context <a id="subsec_mlm-loss-by-position" name="subsec_mlm-loss-by-position"></a>

In [Comparing Against a Matched Recurrent Baseline](#subsec_gpt-rnn-baseline), a causal language model's per-position validation loss decreased monotonically from left ($t = 0$, one byte of context) to right ($t = T - 1$, full prefix context). What does `loss_by_position` look like for a bidirectional `MaskedLM` when we evaluate reconstruction loss at each window position $t \in \{0, \dots, n-1\}$?

<a id="encoders-decoders-what-the-second-side-is-worth-1" name="encoders-decoders-what-the-second-side-is-worth-1"></a>

```python
def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    device = next(model.parameters()).device
    model.eval()
    total = count = correct = 0
    with torch.no_grad():
        for X, Y in batches:
            X, Y = X.to(device), Y.to(device)
            logits, scored = model(X), Y != -100
            total += F.cross_entropy(logits.transpose(1, 2), Y,
                                     reduction='none').sum(0)  # 0 at -100
            count += scored.sum(0)
            correct += ((logits.argmax(-1) == Y) & scored).sum()
    return (total / count).cpu(), float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

The bidirectional encoder traces a symmetric **bathtub (U-shaped) curve**: every interior position enjoys both left and right context (about 1.5–1.6 nats/byte), and loss rises only at the two window edges ($t \approx 0$ and $t \approx n-1$, about 2.4 nats/byte) where one side of the context is cut off by the window boundary. Evaluating `model` on a masked sentence shows how right context disambiguates missing interior bytes:

<a id="encoders-decoders-what-the-second-side-is-worth-2" name="encoders-decoders-what-the-second-side-is-worth-2"></a>

```python
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = torch.tensor(data.vocab.encode(snippet), device=device)[None]
for pos in (11, 22, 28):
    Xm = ids.clone()
    Xm[0, pos] = MASK
    with torch.no_grad():
        logits = model(Xm)
    probs = F.softmax(logits[0, pos], -1)
    top = probs.topk(3)
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {p:.2f}'
                      for p, i in zip(top.values, top.indices)))
```

### Cross-Attention in an Encoder--Decoder <a id="cross-attention-in-an-encoder-decoder" name="cross-attention-in-an-encoder-decoder"></a>

#### A Sequence-to-Sequence Task with Known Alignment <a id="subsec_reversal-task" name="subsec_reversal-task"></a>

To study an **encoder--decoder** ([Figure: The three wirings and their attention patterns (query position runs…](#fig_three-wirings), right) on a clean sequence-to-sequence alignment problem, we train on string reversal over an alphabet of $V = 16$ letters (`a`--`p`) and length $T = 12$: given source string $\mathbf{x} = (x_1, \dots, x_T)$, the decoder receives $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$ and predicts the reversed string $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$:

<a id="encoders-decoders-a-task-whose-alignment-we-know" name="encoders-decoders-a-task-whose-alignment-we-know"></a>

```python
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, device):
    src = torch.randint(0, V, (batch_size, T), device=device)
    tgt = src.flip(1)
    dec_in = torch.cat([torch.full((batch_size, 1), BOS, device=device),
                        tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, device)
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

#### The Decoder Block and `EncoderDecoder` <a id="the-decoder-block-and-encoderdecoder" name="the-decoder-block-and-encoderdecoder"></a>

A `DecoderBlock` inserts a **cross-attention** sublayer (`d2l.MultiHeadAttention`) between causal self-attention and the SwiGLU FFN. In cross-attention, **queries come from the decoder** ($\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$) while **keys and values come from the top of the encoder** ($\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$, $\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$). Because the entire encoded source $\mathbf{H}_{\textrm{enc}}$ exists before decoding begins, cross-attention uses **no causal mask**:

<a id="encoders-decoders-the-decoder-block-one-more-sublayer-1" name="encoders-decoders-the-decoder-block-one-more-sublayer-1"></a>

```python
class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm3 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.ffn = d2l.FeedForward(num_hiddens)

    def forward(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1], device=X.device)
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

`EncoderDecoder` pairs a `TransformerEncoder` with a stack of `DecoderBlock` layers and a linear output head. Notice that `decode(dec_in, enc)` takes the precomputed encoder output `enc`, so during autoregressive generation the encoder runs **only once** on the source sequence while `decode` steps through the target tokens:

<a id="encoders-decoders-the-decoder-block-one-more-sublayer-2" name="encoders-decoders-the-decoder-block-one-more-sublayer-2"></a>

```python
class EncoderDecoder(nn.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len)
        self.tgt_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.tgt_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([DecoderBlock(num_hiddens, num_heads)
                                   for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.head = nn.Linear(num_hiddens, vocab_size, bias=False)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(
            torch.arange(dec_in.shape[1], device=dec_in.device))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def forward(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

#### Training and Autoregressive Decoding <a id="training-and-autoregressive-decoding" name="training-and-autoregressive-decoding"></a>

Training `EncoderDecoder` for 300 steps on random batches of 128 strings and running greedy autoregressive decoding (`reverse`) achieves near-perfect exact-string reversal:

<a id="encoders-decoders-training-and-decoding-1" name="encoders-decoders-training-and-decoding-1"></a>

```python
def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    losses = []
    for step in range(num_steps):
        src, dec_in, tgt = sample_batch(128, device)
        logits = model(src, dec_in)
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())  # Stays on the device
    return torch.stack(losses).tolist()  # One transfer at the end

seq2seq = EncoderDecoder(V + 1).to(device)
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

At inference time, `reverse(model, src)` encodes the source sequence once and greedily decodes one target token per step from `<bos>`, achieving near-perfect exact-string match on $1{,}000$ held-out random strings:

<a id="encoders-decoders-training-and-decoding-2" name="encoders-decoders-training-and-decoding-2"></a>

```python
def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    with torch.no_grad():
        enc = model.encoder(src)
        out = torch.full((len(src), T + 1), BOS, device=src.device)
        for t in range(T):
            logits = model.decode(out[:, :t + 1], enc)
            out[:, t + 1] = logits[:, -1].argmax(-1)
    return out[:, 1:]

src, _, tgt = sample_batch(1000, device)
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).float().mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

#### Reading Cross-Attention Alignment <a id="subsec_reading-alignment" name="subsec_reading-alignment"></a>

In string reversal, target step $t$ outputs source token $T - 1 - t$. Does the cross-attention weight matrix therefore have to concentrate on the anti-diagonal $(t, T - 1 - t)$? Let us compare our trained `EncoderDecoder`, with one encoder block and one decoder block (`with` encoder self-attention), against an otherwise identical model whose encoder has no blocks, only its embeddings (`without`, so encoder position $j$ can only hold information about source token $j$):

<a id="encoders-decoders-reading-the-alignment-1" name="encoders-decoders-reading-the-alignment-1"></a>

```python
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1).to(device)
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0).to(device)
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, device)
    match = (reverse(model, src) == tgt).all(-1).float().mean()
    with torch.no_grad():
        src, dec_in, _ = sample_batch(256, device)
        model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = torch.arange(T - 1, -1, -1, device=device)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).float().mean(), maps[0].cpu()
```

Running six independent seeds of both `with` and `without` encoder self-attention and plotting the least anti-diagonally aligned cross-attention heatmap from each group contrasts direct positional lookup against multi-layer routing:

<a id="encoders-decoders-reading-the-alignment" name="encoders-decoders-reading-the-alignment"></a>

```python
encoders = {'with': [seq2seq] + [reversal_model() for _ in range(5)],
            'without': [reversal_model(False) for _ in range(6)]}
maps, titles = [], []
for name, models in encoders.items():
    runs = [alignment(m) for m in models]
    print(f'encoder {name} self-attention, six runs')
    print('  exact match:', ' '.join(f'{m:.3f}' for m, _, _ in runs))
    print('  rows on the true source position:',
          ' '.join(f'{100 * h:.0f}%' for _, h, _ in runs))
    _, hit, least = min(runs, key=lambda run: run[1])  # the least aligned
    maps.append(least)
    titles.append(f'{name}: {100 * hit:.0f}% of rows')
d2l.show_heatmaps(d2l.stack(maps)[None], xlabel='source position',
                  ylabel='target position', titles=titles, figsize=(6, 3),
                  cmap='Blues')
```

When the encoder has no self-attention (`without`), cross-attention *must* look directly at the anti-diagonal $(t, T - 1 - t)$ to retrieve source token $T - 1 - t$. When the encoder includes bidirectional self-attention (`with`), the encoder layers can already route or reorganize source information across positions before cross-attention reads $\mathbf{H}_{\textrm{enc}}$—a classic reminder (Jain & Wallace, 2019) that raw attention weights in a multi-layer network reflect inter-layer routing rather than a direct token-to-token attribution map.

### Cross-Attention as an Interface: Fixed-Size Latent Bottlenecks <a id="cross-attention-as-an-interface-fixed-size-latent-bottlenecks" name="cross-attention-as-an-interface-fixed-size-latent-bottlenecks"></a>

Because cross-attention requires only that queries $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ and key--values $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ share feature width $d$, it can decouple internal processing length $M$ from raw input length $N$ ([Figure: A latent bottleneck with input length $N$, $M$ learned latents, width…](#fig_latent-bottleneck)).

![A latent bottleneck with input length $N$, $M$ learned latents, width $d$, and $L$ latent blocks. Every latent reads every input (shaded band); the read of one latent is drawn in full. One cross-attention read has mixing cost $O(MNd)$; each subsequent latent self-attention layer has mixing cost $O(M^2d)$, for $O(LM^2d)$ across the stack. These terms hold batch size, head count, and width fixed and omit projections and FFNs.](img/mdl-transformers-latent-bottleneck.svg)

<a id="fig_latent-bottleneck" name="fig_latent-bottleneck"></a>

In **Perceiver** (Jaegle et al., 2021) (and multimodal vision--language resamplers (Alayrac, 2022)), a learned array of $M \ll N$ latent query vectors $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ cross-attends to an $N$-token input $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ in $O(M N d)$ operations, after which $L$ self-attention blocks process the compact latent array of length $M$ in $O(L M^2 d)$ operations instead of $O(L N^2 d)$:

<a id="encoders-decoders-queries-need-not-come-from-a-sequence" name="encoders-decoders-queries-need-not-come-from-a-sequence"></a>

```python
class PerceiverEncoder(nn.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2):
        super().__init__()
        self.latents = nn.Parameter(
            0.02 * torch.randn(num_latents, num_hiddens))
        self.norm_q = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X):
        Z = self.latents.expand(X.shape[0], -1, -1)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

### Choosing Among the Three Wirings <a id="subsec_encdec-choosing" name="subsec_encdec-choosing"></a>

* **Encoder-only (`is_causal=False`)** gives every token full bidirectional context in a single pass, making it the standard backbone for dense text embeddings, reranking, token classification, and non-autoregressive vision backbones ([Section 11.5](#sec_vision-transformer)).
* **Decoder-only (`is_causal=True`)** trains on $100\%$ of sequence tokens via next-token prediction (versus $15\%$ in MLM) and processes prompts and generated continuations in a single unified parameter stack and KV cache ([Section 11.3](#sec_kv-cache)), making it the dominant architecture for general-purpose language models.
* **Encoder--decoder (with cross-attention)** shines when the input and output have different modalities or lengths—such as speech spectrograms to text in Whisper (Radford, 2023), or high-resolution visual/sensor arrays compressed through a fixed-size latent cross-attention interface ([Figure: A latent bottleneck with input length $N$, $M$ learned latents, width…](#fig_latent-bottleneck)).

### Summary <a id="summary-4" name="summary-4"></a>

The same `TransformerBlock` can be wired as a **bidirectional encoder** (`is_causal=False`), a **causal decoder** (`is_causal=True`), or a **cross-attending encoder--decoder** ([Figure: The three wirings and their attention patterns (query position runs…](#fig_three-wirings)). Because unmasked self-attention lets every position read its own target under next-token prediction, bidirectional encoders are trained with **Masked Language Modeling (MLM)** ([Eq. 11.4.1](#eq_mlm)), producing a symmetric U-shaped `loss_by_position` curve across the window. In an **encoder--decoder**, each `DecoderBlock` interleaves causal target self-attention with **cross-attention** (decoder queries attending to encoder keys and values) and a position-wise FFN, so the encoder runs once on the source while the decoder steps autoregressively. More generally, cross-attention with $M \ll N$ learned query vectors (`PerceiverEncoder`) compresses an $N$-token input into an $M$-token latent bottleneck in $O(M N d + L M^2 d)$ time ([Figure: A latent bottleneck with input length $N$, $M$ learned latents, width…](#fig_latent-bottleneck)).

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_encdec-masking-recipe" name="ex_encdec-masking-recipe"></a>**BERT's 80 / 10 / 10 masking recipe.** `mask_tokens` replaces every selected position ($15\%$ of bytes) with `<mask>`. Because `<mask>` never appears at fine-tuning or inference time, Devlin et al. (2018) replace selected tokens with `<mask>` $80\%$ of the time, with a uniformly random vocabulary token $10\%$ of the time, and leave the original token unchanged $10\%$ of the time. Implement this 80 / 10 / 10 rule in `mask_tokens` and explain why keeping $10\%$ unmasked and $10\%$ random forces the encoder to maintain accurate representations at *unmasked* tokens as well as `<mask>` tokens.

2. <a id="ex_encdec-padding" name="ex_encdec-padding"></a>**Padding masks on ragged sequence-to-sequence batches.** When a batch contains variable-length source strings of lengths $(s_1, \dots, s_B) \le S$ and target strings of lengths $(t_1, \dots, t_B) \le T_{\textrm{dec}}$, three boolean masks are needed: (a) a $(B, 1, S, S)$ encoder padding mask, (b) a $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ decoder causal + padding mask, and (c) a $(B, 1, T_{\textrm{dec}}, S)$ rectangular cross-attention source-padding mask. Write a helper `make_seq2seq_masks(src_len, tgt_len, S, T_dec)` that constructs all three masks and verify that appending padded tokens to `src` in `EncoderDecoder` does not alter the non-padded decoder logits.

3. **Varying the MLM masking fraction $p$.** Train `MaskedLM` for 2,000 steps at masking fractions $p \in \{0.05, 0.15, 0.30, 0.50\}$ and evaluate all four models on the same $p = 0.15$ validation set `masked.val_dataloader()`. How does $p$ trade off the number of supervised gradient signals per batch against the amount of uncorrupted context available around each mask?

4. <a id="ex_encdec-times-arrow" name="ex_encdec-times-arrow"></a>**Forward vs. backward direction of time in causal and bidirectional models.** A causal language model processes text left-to-right ($x_1 \to x_n$). Reverse every byte window in `WikiText103` so a causal model predicts right-to-left ($x_n \to x_1$), train for 1,000 steps, and compare its average per-byte validation loss and its `loss_by_position` curve against the left-to-right causal model and the bidirectional `MaskedLM`. Why is the total joint log-likelihood $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ theoretically invariant to time reversal, and where does the bidirectional model gain its advantage over both one-sided directions?

5. <a id="ex_encdec-depth-heads" name="ex_encdec-depth-heads"></a>**Content-addressed vs. position-addressed cross-attention alignment.** In our string reversal experiment, every letter in a random string can repeat, so position is required to distinguish duplicate letters. Modify `sample_batch` so each length-12 string is a random permutation of 12 *distinct* letters, and train `EncoderDecoder` with the position term removed from the encoder's forward pass. Why does a 1-layer encoder without position embeddings fail on string reversal even when all 12 letters are distinct, whereas a sorting task (outputting the input letters in alphabetical order `a..p`) succeeds without any encoder positional embeddings?

6. <a id="ex_encdec-perceiver-reversal" name="ex_encdec-perceiver-reversal"></a>**Perceiver IO for sequence-to-sequence reversal.** Perceiver IO (Jaegle et al., 2022) pairs a `PerceiverEncoder` ($M$ learned latent queries attending to the $N$-token input) with a cross-attention **decoder** in which $N_{\textrm{out}}$ target position embeddings $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ cross-attend to the $M$ latent vectors $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$. Build a `PerceiverAutoencoder` that encodes a 12-letter string into $M \in \{2, 4, 8, 12\}$ latents ($d = 128$) and decodes the reversed string in one parallel cross-attention readout pass. How does reversal accuracy vary with the bottleneck size $M$?

[Discussions](https://d2l.discourse.group/t/36777)

## Vision Transformer (ViT) <a id="sec_vision-transformer" name="sec_vision-transformer"></a>

Convolutional neural networks ([Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn), [Chapter 7](12_chapter_convolutional-modern.md#chap_modern_cnn)) bake two geometric priors about images directly into their architecture: **spatial locality** (a $k \times k$ kernel couples only neighboring pixels) and **translation equivariance** (the same kernel weights slide across every $(r, c)$ location). Can a standard bidirectional Transformer encoder ([Section 11.4](#sec_transformer)), which has *no* built-in notion of 2D grid neighbors or shift equivariance, classify images competitively?

Applying self-attention directly to individual pixels is quadratic in pixel count: even a $96 \times 96$ image has $9{,}216$ pixels ($9216^2 \approx 8.5 \times 10^7$ attention pairs per head). Dosovitskiy et al. (2021) introduced the **Vision Transformer (ViT)** ([Figure: The vision transformer on a $96 \times 96$ image](#fig_vit)) by tokenizing an image into a grid of non-overlapping $p \times p$ **patches**: a $96 \times 96$ image with patch size $p = 16$ becomes a short sequence of $m = (96 / 16)^2 = 36$ patch tokens. Each patch is projected to width $d$, a learnable `<cls>` token is prepended, learned 1D positional embeddings are added, and the 37 tokens pass through $L$ bidirectional pre-norm Transformer blocks.

<a id="vision-transformer" name="vision-transformer"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Patches as Tokens (`PatchEmbedding`) <a id="patches-as-tokens-patchembedding" name="patches-as-tokens-patchembedding"></a>

Partitioning an image tensor of shape $(B, C, H, W)$ into non-overlapping $p \times p$ patches and applying a shared linear projection $\mathbb{R}^{C p^2} \to \mathbb{R}^d$ to each patch is identical to a **2D convolution with kernel size $p \times p$, stride $p$, and $d$ output channels**, followed by flattening the 2D spatial grid of height $H/p$ and width $W/p$ into a sequence of $m = (H/p)(W/p)$ token vectors:

<a id="vision-transformer-patches-as-tokens-1" name="vision-transformer-patches-as-tokens-1"></a>

```python
class PatchEmbedding(nn.Module):  #@save
    """Image-to-sequence stem of the vision transformer."""
    def __init__(self, img_size=96, patch_size=16, num_hiddens=512,
                 num_channels=3):
        super().__init__()
        # A partial trailing patch would silently shrink the token grid
        assert img_size % patch_size == 0, 'patches must tile the image'
        self.num_patches = (img_size // patch_size) ** 2
        self.conv = nn.Conv2d(num_channels, num_hiddens,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, X):  # (batch, c, h, w) -> (batch, patches, d)
        return self.conv(X).flatten(2).transpose(1, 2)
```

On a minibatch of four $96 \times 96$ single-channel images with patch size $p = 16$, `PatchEmbedding` outputs $(96 / 16)^2 = 36$ patch tokens of width $d = 512$:

<a id="vision-transformer-patches-as-tokens-2" name="vision-transformer-patches-as-tokens-2"></a>

```python
img_size, patch_size, num_hiddens, batch_size = 96, 16, 512, 4
patch_emb = PatchEmbedding(img_size, patch_size, num_hiddens, num_channels=1)
X = torch.zeros(batch_size, 1, img_size, img_size)
d2l.check_shape(patch_emb(X),
                (batch_size, (img_size//patch_size)**2, num_hiddens))
```

### The Vision Transformer Architecture <a id="the-vision-transformer-architecture" name="the-vision-transformer-architecture"></a>

![The vision transformer on a $96 \times 96$ image. A strided convolution turns the $6 \times 6$ grid of $16 \times 16$ patches into 36 tokens. A learned “&lt;cls&gt;” token is prepended and learned position embeddings are added; $L$ pre-norm transformer blocks process all 37 tokens, and a linear head classifies the final representation of the “&lt;cls&gt;” token.](img/mdl-transformers-vit.svg)

<a id="fig_vit" name="fig_vit"></a>

#### The Encoder Block (`ViTBlock`) <a id="the-encoder-block-vitblock" name="the-encoder-block-vitblock"></a>

Following Dosovitskiy et al. (2021), `ViTBlock` subclasses our configurable `d2l.TransformerBlock` ([Section 11.1](#sec_transformer-block)) with pre-norm `LayerNorm` and a two-layer `GELU` MLP of custom hidden width `mlp_num_hiddens`. The attention projections carry no bias by default (`use_bias=False`), while the two linear layers of the MLP and the `LayerNorm` keep theirs:

<a id="vision-transformer-the-vision-transformer-block-1" name="vision-transformer-the-vision-transformer-block-1"></a>

```python
class ViTBlock(d2l.TransformerBlock):  #@save
    """Pre-norm block with LayerNorm and an exact-GELU MLP."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, dropout,
                 use_bias=False):
        super().__init__(
            num_hiddens, num_heads, dropout=dropout, norm='layer',
            bias=use_bias, ffn_factory=lambda: nn.Sequential(
                nn.Linear(num_hiddens, mlp_num_hiddens),
                nn.GELU(),  # Exact GELU
                nn.Dropout(dropout),
                nn.Linear(mlp_num_hiddens, num_hiddens)))
```

#### The `<cls>` Token, Position Embeddings, and `ViT` <a id="the-token-position-embeddings-and-vit" name="the-token-position-embeddings-and-vit"></a>

To aggregate the $m$ patch representations into a single image-level vector without favoring any spatial location, `ViT` prepends a learnable parameter vector `cls_token` of shape $(1, 1, d)$ at index $0$, adds a learnable positional embedding table `pos_embedding` of shape $(1, m + 1, d)$ across the $m + 1$ positions, runs $L$ `ViTBlock` layers, normalizes with `LayerNorm`, and feeds index $0$ (`X[:, 0]`) into a linear classification head:

<a id="vision-transformer-the-full-model" name="vision-transformer-the-full-model"></a>

```python
class ViT(d2l.Classifier):  #@save
    """Vision transformer."""
    def __init__(self, *, img_size, patch_size, num_hiddens, mlp_num_hiddens,
                 num_heads, num_blks, num_steps, emb_dropout=0.0,
                 blk_dropout=0.0, lr=1e-3, use_bias=False, num_classes=10,
                 num_channels=1):
        super().__init__()
        self.save_hyperparameters()
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, num_hiddens, num_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, num_hiddens))
        num_tokens = self.patch_embedding.num_patches + 1  # Add the cls token
        # Positional embeddings are learnable, initialized to small noise
        self.pos_embedding = nn.Parameter(
            torch.randn(1, num_tokens, num_hiddens) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.blks = nn.ModuleList([
            ViTBlock(num_hiddens, mlp_num_hiddens, num_heads, blk_dropout,
                     use_bias=use_bias) for _ in range(num_blks)])
        self.head = nn.Sequential(nn.LayerNorm(num_hiddens, eps=1e-5),
                                  nn.Linear(num_hiddens, num_classes))

    def forward(self, X):
        X = self.patch_embedding(X)  # (batch, patches, d)
        cls = self.cls_token.expand(X.shape[0], -1, -1)
        X = self.dropout(torch.cat((cls, X), 1) + self.pos_embedding)
        for blk in self.blks:
            X = blk(X)
        return self.head(X[:, 0])

    def configure_optimizers(self):
        # AdamW decays weight matrices and kernels; it exempts biases, norm
        # parameters, the class token, and the position embeddings
        named = list(self.named_parameters())
        decay = lambda n, p: p.ndim >= 2 and n not in ('cls_token',
                                                        'pos_embedding')
        optim = torch.optim.AdamW(
            [{'params': [p for n, p in named if decay(n, p)]},
             {'params': [p for n, p in named if not decay(n, p)],
              'weight_decay': 0.0}], lr=self.lr, weight_decay=0.05)
        # Linear warmup over the first tenth of the steps, then cosine
        return optim, torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
```

### Training on Fashion-MNIST <a id="training-on-fashion-mnist" name="training-on-fashion-mnist"></a>

#### A First Run <a id="subsec_vit-first-run" name="subsec_vit-first-run"></a>

We train a 2-block `ViT` ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ parameters) on $96 \times 96$ Fashion-MNIST for 10 epochs using AdamW ($\lambda = 0.05$) with linear warmup and cosine learning-rate decay:

<a id="vision-transformer-a-first-run-1" name="vision-transformer-a-first-run-1"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # Ten epochs of minibatches
hparams = dict(img_size=96, patch_size=16, num_hiddens=512,
               mlp_num_hiddens=2048, num_heads=8, num_blks=2,
               emb_dropout=0.1, blk_dropout=0.1, num_steps=num_steps)
```

Before training, we instantiate `model = vit()` and save a copy of its initial random patch position embeddings `pos_init` so we can later measure how much spatial structure training adds beyond initialization:

<a id="vision-transformer-a-first-run-3" name="vision-transformer-a-first-run-3"></a>

```python
vit = lambda: ViT(**hparams, lr=3e-4)  # A fresh model at the tuned rate
model = vit()
pos_init = model.pos_embedding[0, 1:].detach().clone()  # The initial noise
```

Fitting `model` for 10 epochs with `d2l.Trainer` reaches roughly $89\%$ validation accuracy on the upsampled $96 \times 96$ Fashion-MNIST images:

<a id="vision-transformer-a-first-run-2" name="vision-transformer-a-first-run-2"></a>

```python
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
vit_history = trainer.history
vit_params, vit_acc = d2l.num_params(model), vit_history['val_acc'][-1]
print(f'ViT: {vit_params/1e6:.1f}M parameters, '
      f'validation accuracy {vit_acc:.2f}')
```

#### The Role of Spatial Position and Learned 2D Grid Topology <a id="subsec_vit-pos-grid" name="subsec_vit-pos-grid"></a>

Without `pos_embedding`, `ViT` is **permutation-invariant** over the $m = 36$ patches: any permutation of the 36 patches simply permutes rows $1 \dots 36$ of every attention matrix and leaves row $0$ (`<cls>`) literally unchanged. With learned `pos_embedding`, patch $k$ receives positional vector $\mathbf{p}_k$ according to the slot $k$ where it lands. We can test how much the trained `ViT` relies on spatial layout by permuting the 36 patches of each validation image across 5 random permutations at test time (`shuffled_accuracy`):

<a id="vision-transformer-does-the-vit-use-position-1" name="vision-transformer-does-the-vit-use-position-1"></a>

```python
def shuffle_patches(X, perm, p=16):
    """Move the p x p blocks of images X: block perm[k] goes to grid cell k."""
    n, c, h, w = X.shape
    B = X.reshape(n, c, h // p, p, w // p, p).transpose(3, 4)  # Grid of blocks
    B = B.reshape(n, c, -1, p, p)[:, :, perm]  # Blocks in raster order, moved
    B = B.reshape(n, c, h // p, w // p, p, p).transpose(3, 4)
    return B.reshape(X.shape)

def shuffled_accuracy(model, data, perm):
    """Validation accuracy on images whose blocks are moved by perm."""
    return d2l.evaluate_accuracy(model, ((shuffle_patches(X, perm), y)
                                         for X, y in data.val_dataloader()))
```

Evaluating `shuffled_accuracy` across five fixed random permutations of the $36$ patches measures how sharply accuracy drops when the spatial layout is scrambled at test time:

<a id="vision-transformer-does-the-vit-use-position-2" name="vision-transformer-does-the-vit-use-position-2"></a>

```python
rng = np.random.default_rng(0)
perms = [rng.permutation(36) for _ in range(5)]  # Five fixed shuffles
accs = [shuffled_accuracy(model, data, perm) for perm in perms]
print(f'trained ViT: {vit_acc:.3f} as is, '
      f'{min(accs):.2f} to {max(accs):.2f} with its patches shuffled')
```

Scrambling the $6 \times 6$ patch arrangement drops validation accuracy from about 0.89 to roughly 0.25–0.45, depending on the shuffle, so the trained `ViT` relies heavily on where each patch sits. It still stays far above the 0.1 of chance, because local $16 \times 16$ patch textures, such as shoe heels or collar shapes, already identify many coarse garment classes as a "bag of patches".

Does the unstructured 1D positional table `pos_embedding` ($36 \times d$) actually discover the 2D geometry of the $6 \times 6$ image grid? Computing the mean cosine similarity between patch position vectors as a function of their 2D grid distance $\max(|r - r'|, |c - c'|)$ on the $6 \times 6$ grid (`grid_similarity`) answers the question; for reference we compute the same curve for a 2D sinusoidal code, which encodes the grid by construction, and for random vectors, which do not:

<a id="vision-transformer-do-the-position-embeddings-discover-the-grid" name="vision-transformer-do-the-position-embeddings-discover-the-grid"></a>

```python
def grid_similarity(P):
    """Mean cosine similarity of 36 position embeddings, by grid distance."""
    P = P - P.mean(0)                    # Drop the part shared by all
    P = P / torch.linalg.vector_norm(P, dim=1, keepdim=True)
    sim = P @ P.T                        # (36, 36) cosine similarities
    rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6),
                                indexing='ij')
    ij = torch.stack((rows.flatten(), cols.flatten()), 1)  # Grid cells
    dist = (ij[:, None] - ij[None]).abs().amax(-1)  # Max of the two offsets
    return [float(sim[dist == k].mean()) for k in range(1, 6)]

S = d2l.sinusoidal_encoding(6, 256)      # 1-D codes of the 6 rows/columns
rows, cols = torch.meshgrid(torch.arange(6), torch.arange(6), indexing='ij')
fixed = torch.cat((S[rows.flatten()], S[cols.flatten()]), 1)  # (36, 512)
learned = model.pos_embedding[0, 1:].detach().cpu()  # Drop the cls slot
noise = torch.randn(36, 512)
curves = {'learned': grid_similarity(learned),
          'learned - initial': grid_similarity(learned - pos_init),
          '2-D sinusoidal': grid_similarity(fixed),
          'random': grid_similarity(noise)}
for name, curve in curves.items():
    print(f'{name:>17}:', '  '.join(f'{c:+.2f}' for c in curve))
d2l.plot(list(range(1, 6)), list(curves.values())[:3], 'grid distance',
         'mean cosine similarity', legend=list(curves)[:3])
```

After ten epochs the answer is: barely. Adjacent patches (distance 1) and patches on opposite borders (distance 5) come out slightly more similar than random vectors (about $+0.05$ against $-0.03$); in between, the learned curve sits slightly below zero, and what training added to the initial noise is largest at distance 5. The 2D sinusoidal code, by contrast, falls from about $0.75$ at distance 1 to well below zero. The clear 2D structure that Dosovitskiy et al. (2021) find in ViT position embeddings emerges from far longer training on far larger datasets.

### Comparison with a Parameter-Matched Convolutional Network <a id="subsec_vit-cnn-baseline" name="subsec_vit-cnn-baseline"></a>

How does our 6.5M-parameter `ViT` compare on this 60,000-image dataset against a parameter-matched ResNet-style convolutional baseline (`CompactResNet`, $\approx 6.5\textrm{M}$ parameters) trained for 10 epochs with the exact same cosine AdamW schedule?

<a id="vision-transformer-a-convolutional-baseline-at-the-same-budget-1" name="vision-transformer-a-convolutional-baseline-at-the-same-budget-1"></a>

```python
class CompactResNet(d2l.Classifier):
    """A ResNet-style CNN parameter-matched to the ViT above."""
    configure_optimizers = ViT.configure_optimizers  # The same recipe

    def __init__(self, num_steps, lr=1e-3, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            d2l.Residual(64), d2l.Residual(64),
            d2l.Residual(128, strides=2), d2l.Residual(128),
            d2l.Residual(256, strides=2), d2l.Residual(256),
            d2l.Residual(512, strides=2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.LazyLinear(num_classes))

    def forward(self, X):
        return self.net(X)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

We create a factory `compact_cnn` and instantiate `cnn` with peak learning rate $10^{-3}$:

<a id="vision-transformer-a-convolutional-baseline-at-the-same-budget-4" name="vision-transformer-a-convolutional-baseline-at-the-same-budget-4"></a>

```python
compact_cnn = lambda: CompactResNet(num_steps, lr=1e-3)  # A fresh CNN
cnn = compact_cnn()
```

Training `CompactResNet` for 10 epochs (plus a second seed of both `CompactResNet` and `ViT` to check run-to-run stability) compares the two architectures at the exact same $6.5\textrm{M}$-parameter budget:

<a id="vision-transformer-a-convolutional-baseline-at-the-same-budget-2" name="vision-transformer-a-convolutional-baseline-at-the-same-budget-2"></a>

```python
def final_accuracy(model, data):
    """Validation accuracy after the ten epochs of the first run."""
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # No progress plot for the repeats
    trainer.fit(model, data)
    return trainer.history['val_acc'][-1]

trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(cnn, data)
cnn_history = trainer.history
cnn_params, cnn_acc = d2l.num_params(cnn), cnn_history['val_acc'][-1]
cnn_runs = [cnn_acc, final_accuracy(compact_cnn(), data)]  # Run-to-run range
learned_runs = [vit_acc, final_accuracy(vit(), data)]  # A second ViT run
print(f'CNN: {cnn_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in cnn_runs))
print(f'ViT: {vit_params/1e6:.1f}M parameters, validation accuracy',
      ', '.join(f'{a:.3f}' for a in learned_runs))
```

Overlaying the 10-epoch validation accuracy trajectories of `ViT` and `CompactResNet` highlights the sample-efficiency gap across the entire run:

<a id="vision-transformer-a-convolutional-baseline-at-the-same-budget-3" name="vision-transformer-a-convolutional-baseline-at-the-same-budget-3"></a>

```python
d2l.plot(list(range(1, 11)), [vit_history['val_acc'], cnn_history['val_acc']],
         'epoch', 'validation accuracy', legend=['ViT', 'CNN'])
```

On a small 60,000-image dataset without data augmentation or large-scale pretraining, `CompactResNet` converges faster and finishes roughly 5 percentage points ahead of `ViT`. This illustrates the fundamental trade-off identified by Dosovitskiy et al. (2021): a CNN's hard-coded 2D locality and translation equivariance provide a strong **inductive bias** in the small-data regime, whereas a Vision Transformer learns spatial relationships flexibly from data—trailing CNNs on small unaugmented datasets, but matching or surpassing them when pretrained on tens of millions of images (or trained with strong augmentation, distillation (Touvron, 2021), or masked patch reconstruction (He, 2022)).

### Summary <a id="summary-5" name="summary-5"></a>

**Vision Transformers (ViT)** convert an image of shape $(C, H, W)$ into a sequence of $m = (H/p)(W/p)$ tokens via a stride-$p$ convolution (`PatchEmbedding`), prepend a `<cls>` token, add learned 1D positional embeddings, and apply a bidirectional pre-norm Transformer encoder ([Figure: The vision transformer on a $96 \times 96$ image](#fig_vit)). Without positional embeddings, a ViT is strictly permutation-invariant over its patches; with learned 1D positional embeddings, the trained model relies heavily on the patch layout, even though ten epochs on Fashion-MNIST imprint the 2D grid onto its position table only faintly. Because ViT lacks the built-in 2D locality and translation equivariance of convolutions, a parameter-matched ResNet outperforms it when trained from scratch on small unaugmented datasets, whereas ViT overtakes CNNs at large pretraining scales and provides a unified token interface for multimodal models.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_vision-transformer-parameters-compute" name="ex_vision-transformer-parameters-compute"></a>**Patch size $p$, parameter count, and attention FLOPs.** In our $96 \times 96$ `ViT`, the patch size is $p = 16$ ($m = 36$ patches).
   1. How do the parameter count of `PatchEmbedding`, the parameter count of `pos_embedding`, and the parameter count of the $L$ `ViTBlock` layers change when you halve the patch size to $p = 8$ ($m = 144$) or quarter it to $p = 4$ ($m = 576$)?
   2. By what factor does the per-layer attention score matrix size $(m + 1)^2$ grow from $p = 16$ to $p = 8$ and $p = 4$? Train the $p = 8$ `ViT` for 10 epochs and compare its wall-clock time and validation accuracy against $p = 16$.

2. **`<cls>` readout vs. global average pooling.** Replace the `<cls>` token readout in `ViT` with global average pooling across the $m = 36$ patch tokens (`self.head(X[:, 1:].mean(1))`, or removing `cls_token` altogether and averaging all 36 tokens). Train for 10 epochs on Fashion-MNIST and compare validation accuracy against `<cls>` readout.

3. <a id="ex_vision-transformer-position-information" name="ex_vision-transformer-position-information"></a>**Exact permutation invariance without positional embeddings.** Set `model.pos_embedding` to all zeros and switch `model` to evaluation mode (disabling dropout). Prove algebraically, and verify numerically on a validation batch to within $10^{-6}$, that applying `shuffle_patches(X, perm)` for any permutation `perm` of $\{0, \dots, 35\}$ leaves the output logits `model(X)` completely unchanged.

4. <a id="ex_vision-transformer-grid-test" name="ex_vision-transformer-grid-test"></a>**Statistical permutation test for 2D grid discovery.** Let $\Delta$ be the difference in `grid_similarity` between adjacent patches (grid distance 1) and patches at grid distance $\ge 4$ for the trained `model.pos_embedding`. Compute the null distribution of $\Delta$ across 1,000 random permutations of the 36 rows of `pos_embedding`, and report the empirical $p$-value. Is the faint grid structure of the learned positional embeddings distinguishable from chance?

5. **Sub-patch vs. whole-patch translation sensitivity.** In a CNN, shifting an input image by $s$ pixels shifts the internal feature maps by $s$ pixels (up to pooling stride). In `ViT` ($p = 16$), shifting an image by $s = 16$ pixels (one full patch width) merely shifts each patch into the adjacent patch slot, whereas shifting by $s = 8$ pixels (half a patch) cuts across every $16 \times 16$ patch boundary. Evaluate the validation accuracy of our trained `ViT` and `CompactResNet` on validation images shifted right by $s \in \{0, 2, 4, 8, 12, 16\}$ pixels (zero-padding the left border). Why does `ViT` show a non-monotonic dip at $s = 8$ relative to $s = 16$?

6. **Mean attention distance across depth.** Dosovitskiy et al. (2021) define a head's **mean attention distance** as the attention-weighted average 2D Euclidean pixel distance $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$ between query patch $i$ and key patch $j$. Compute the mean attention distance for each of the 8 heads in blocks 1 and 2 of our trained `ViT`. Do early-layer heads attend more locally than deeper-layer heads, analogous to the growing receptive field of a CNN?

[Discussions](https://d2l.discourse.group/t/36778)

## Scaling Laws <a id="sec_scaling-laws" name="sec_scaling-laws"></a>

When pretraining a Transformer language model ([Section 11.2](#sec_gpt)), two macroscopic quantities determine the compute bill: the number of **non-embedding parameters $N$** in the $L$ Transformer blocks, and the number of **training tokens $D$** streamed through the optimizer. Because each token requires a predictable number of floating-point operations (FLOPs) per parameter, a fixed training compute budget $C$ (in FLOPs) forces a direct trade-off between model size $N$ and data budget $D$: should we train a larger model for fewer steps, or a smaller model on more tokens?

Empirical **neural scaling laws** (Kaplan, 2020) revealed that validation cross-entropy loss follows a smooth power-law surface $\mathcal{L}(N, D)$ across orders of magnitude in $N$ and $D$. Hoffmann (2022) then showed that minimizing loss at fixed pretraining compute $C \approx 6 N D$ requires scaling model parameters $N^*(C)$ and training tokens $D^*(C)$ in **equal proportion** ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, with roughly $D^* / N^* \approx 20$ tokens per parameter, [Figure: Loss contours of the Chinchilla law with the refit constants of…](#fig_mdl-transformers-chinchilla)). This section derives the parameter census $N \approx 12 L d^2$ and the FLOP rule $C \approx 6 N D$, verifies both against exact operator counters, runs a 15-model scaling grid across 5 sizes and 3 token budgets on WikiText-103, and explains why accounting for **inference cost** shifts modern open models toward training smaller models far past the Chinchilla ratio.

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

In a dense $L$-block `GPT` of hidden width $d$ with standard multi-head attention ($H_{\textrm{kv}} = H$) and `SwiGLU` width $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ ([Section 11.1](#sec_transformer-block)):

- Each attention sublayer holds four $d \times d$ projection matrices ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$): **$4 d^2$** parameters.
- Each `SwiGLU` FFN holds three matrices ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ and $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$): **$8 d^2$** parameters.
- Each block therefore holds **$12 d^2$** matrix parameters (plus $2d$ `RMSNorm` gains), and $L$ blocks hold

  $$N \;=\; 12 L d^2$$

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
C \;\approx\; 6 N D.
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

To observe scaling behavior firsthand, we train a grid of **15 models** on WikiText-103: five architectures spanning $N \in [0.3\textrm{M}, 14\textrm{M}]$ non-embedding parameters (`(d, L, H)` from `(96, 3, 4)` up to `(384, 8, 8)`) crossed with three step budgets $s \in \{500, 1000, 2000\}$ steps (corresponding to $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ training bytes):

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
\mathcal{L}(N, D) \;=\; L_\infty \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}.
$$

<p align="right">(11.6.2)</p>

<a id="eq_chinchilla_law" name="eq_chinchilla_law"></a>

#### The Compute-Optimal Split ($N^*(C)$ and $D^*(C)$) <a id="the-compute-optimal-split-n-c-and-d-c" name="the-compute-optimal-split-n-c-and-d-c"></a>

Minimizing [Eq. 11.6.2](#eq_chinchilla_law) with respect to $N$ and $D$ subject to $C = 6 N D$ (substituting $D = C / (6N)$ and setting $\partial \mathcal{L} / \partial N = 0$) yields power-law scaling for both the optimal model size $N^*(C)$ and optimal token budget $D^*(C)$:

$$
N^*(C) \;=\; G \left(\frac{C}{6}\right)^a, \qquad D^*(C) \;=\; G^{-1} \left(\frac{C}{6}\right)^b,
$$

<p align="right">(11.6.3)</p>

<a id="eq_chinchilla_optimum" name="eq_chinchilla_optimum"></a>

where

$$
\begin{aligned}
a &\;=\; \frac{\beta}{\alpha + \beta}, \qquad b \;=\; \frac{\alpha}{\alpha + \beta}, \\
G &\;=\; \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}.
\end{aligned}
$$

<p align="right">(11.6.4)</p>

<a id="eq_chinchilla_allocation" name="eq_chinchilla_allocation"></a>

![Loss contours of the Chinchilla law with the refit constants of Besiroglu et al. (2024), introduced below, over parameters and training tokens. Dashed: budgets of equal compute $C = 6ND$; dots: the compute-optimal model of each budget; orange: the compute-optimal path. Chinchilla's square sits on the optimum of its budget, covering its dot; Llama 3 8B, on a budget close to Chinchilla's, lies far from the path at a tenth of the optimal size.](img/mdl-transformers-chinchilla.svg)

<a id="fig_mdl-transformers-chinchilla" name="fig_mdl-transformers-chinchilla"></a>

Because $\alpha \approx \beta \approx 0.34\text{--}0.37$, the exponents satisfy $a \approx b \approx 0.5$: when training compute $C$ increases by $100\times$, both model size $N^*$ and training tokens $D^*$ increase by $\sim 10\times$, keeping the compute-optimal ratio $D^* / N^* \approx 20$ tokens per parameter roughly constant.

This was not the first answer to the question. Two years earlier, Kaplan (2020) had fitted power laws of the same kind and concluded that most of any extra compute should go into the model: $N^* \propto C^{0.73}$, which leaves only $D^* \propto C^{0.27}$ for data ([Figure: Compute-optimal model size against training compute under the two…](#fig_mdl-transformers-kaplan-chinchilla)). The two studies disagree mainly because of the learning-rate schedule. Kaplan et al. used one schedule for all runs and read the losses of smaller token budgets off intermediate checkpoints, where the learning rate had not yet decayed. This makes training on fewer tokens look worse than it is, so data appears to help less than it does. Their models were also small, at most $1.5\textrm{B}$ parameters. Hoffmann et al. trained models of up to $16\textrm{B}$ parameters and matched the cosine schedule to the length of each run. Our grid above did the same, which is why each of its 15 runs has a cosine horizon of its own (Exercise [Cosine decay horizon vs. fixed step horizon](#ex_scaling-laws-frozen-learning-rate) measures what happens otherwise).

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

A dense $L$-layer Transformer of width $d$ with SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) contains **$N \approx 12 L d^2$** non-embedding matrix parameters ($4 L d^2$ in attention and $8 L d^2$ in the FFN) and consumes **$C \approx 6 N D$** training FLOPs over $D$ tokens ($2 N D$ forward and $4 N D$ backward, [Eq. 11.6.1](#eq_six_nd)). Under the **Chinchilla scaling law** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ ([Eq. 11.6.2](#eq_chinchilla_law)), minimizing validation loss at fixed pretraining compute $C = 6 N D$ scales parameters and tokens with exponents $a = \beta/(\alpha+\beta) \approx 0.5$ and $b = \alpha/(\alpha+\beta) \approx 0.5$ ([Eq. 11.6.3](#eq_chinchilla_optimum)--[Eq. 11.6.4](#eq_chinchilla_allocation)), yielding roughly $D^* / N^* \approx 20$ tokens per parameter. Accounting for **lifetime inference compute** ($2 N D_{\textrm{inf}}$) and serving latency shifts the total-compute optimum along the constant-loss contour toward smaller models $N$ over-trained on hundreds or thousands of tokens per parameter.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Attention-score FLOP correction ($1 + T / (6d)$).** Equation [Eq. 11.6.1](#eq_six_nd) omits the attention score/value products $\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$, and the output head $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Show that in an $L$-block model of width $d$ and window length $T$, the forward attention dot products perform $4 L T^2 d$ FLOPs per window ($4 L T d$ FLOPs per token), and forward + backward attention dot products perform $12 L T d$ FLOPs per token (or $6 L T d$ when causal symmetry is exploited by FlashAttention).
   2. Take the ratio of $6 L T d$ to $6 N = 72 L d^2$ to show that causal attention adds a relative FLOP fraction of $T / (12 d)$ (or $T / (6 d)$ without causal tile skipping). At what context length $T^*$ does attention match the linear-projection FLOPs of Llama 3 8B ($d = 4096$)?

2. <a id="ex_scaling-laws-embedding-count" name="ex_scaling-laws-embedding-count"></a>**Total vs. non-embedding parameters in the scaling grid.** Each model in our 5-size WikiText-103 sweep used a byte vocabulary ($V = 256$), where $V d$ is at most about $7\%$ of $12 L d^2$. Repeat `census` for the same five `(d, L, H)` backbones if they instead used a BPE vocabulary of $V = 128{,}256$ tokens (Llama 3). What fraction of total parameters would the embedding table represent in the smallest (`d=96, L=3`) versus largest (`d=384, L=8`) model, and why do Kaplan (2020) fit power laws against $N_{\textrm{non-emb}} = 12 L d^2$ rather than $N_{\textrm{total}}$?

3. <a id="ex_scaling-laws-frozen-learning-rate" name="ex_scaling-laws-frozen-learning-rate"></a>**Cosine decay horizon vs. fixed step horizon.** In our 15-run scaling study, each budget $s \in \{500, 1000, 2000\}$ ran a cosine schedule of its own, which decays the learning rate to zero at step $s$ (matching the schedule to the length of the run was the crucial correction of Hoffmann (2022) to Kaplan (2020)). Re-run the three budgets for the medium model `(192, 4, 6)` using a single fixed cosine horizon `num_steps=2000` inside `LMOptimizer` and merely reading off the validation loss at steps 500, 1000, and 2000. By how much does failing to decay the learning rate at $s = 500$ and $s = 1000$ overestimate the loss of short runs?

4. <a id="ex_scaling-laws-fit-grid" name="ex_scaling-laws-fit-grid"></a>**Fitting the Chinchilla law to our 15-point grid.** Using `scipy.optimize.minimize` (or grid search + nonlinear least squares), fit the parameters $(L_\infty, A, B, \alpha, \beta)$ of [Eq. 11.6.2](#eq_chinchilla_law) to the 15 `(N, D, val_loss)` points measured in our WikiText-103 sweep. What scaling exponents $a = \beta/(\alpha+\beta)$ and $b = \alpha/(\alpha+\beta)$ does the byte-level 15-point grid produce?

5. <a id="ex_scaling-laws-training-for-inference" name="ex_scaling-laws-training-for-inference"></a>**Lifetime compute optimization with inference demand $D_{\textrm{inf}}$.** A model of size $N$ trained on $D$ tokens and deployed to serve $D_{\textrm{inf}}$ inference tokens consumes total lifetime FLOPs $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$.
   1. Using Lagrange multipliers on $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$, show that at the lifetime-compute minimum $(N^*, D^*)$, the marginal ratio satisfies

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. Verify that when $D_{\textrm{inf}} = 0$ this recovers the Chinchilla balance $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$, and solve numerically for $(N^*, D^*)$ at $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ when $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ tokens.

6. **Activation checkpointing and the $8 N D$ rule.** Full block-level activation checkpointing saves only the input $\mathbf{X}^{(\ell-1)}$ to each block during the forward pass ($2 N D$ FLOPs) and recomputes each block's forward pass once during backpropagation before computing the backward matrix products ($4 N D$ FLOPs). Show that activation checkpointing changes the pretraining compute formula from $C \approx 6 N D$ to $C \approx 8 N D$, and find how replacing $6$ with $8$ in [Eq. 11.6.3](#eq_chinchilla_optimum) scales $N^*(C)$ and $D^*(C)$ at fixed FLOP budget $C$.

[Discussions](https://d2l.discourse.group/t/36780)

## Mixture of Experts (MoE) <a id="sec_moe" name="sec_moe"></a>

In a dense Transformer ([Section 11.6](#sec_scaling-laws)), every token uses every parameter: doubling model capacity $N \approx 12 L d^2$ doubles the training cost ($6 N$ FLOPs/token) and doubles the inference compute ($2 N$ FLOPs/token). Can we grow a model's stored parameter capacity $N_{\textrm{total}}$ without growing the active parameters $N_{\textrm{active}}$ executed per token?

Recall from [Section 11.1](#sec_transformer-block) that the feed-forward network holds two-thirds of a dense block's parameters ($8 d^2$ out of $12 d^2$) and acts **position-wise** on each token vector $\mathbf{x} \in \mathbb{R}^d$ independently. A **Sparse Mixture-of-Experts (MoE)** layer (Jacobs et al., 1991; Shazeer et al., 2017; Lepikhin et al., 2021; Fedus, 2022) exploits this independence ([Figure: A mixture-of-experts layer with eight experts, two of which are…](#fig_moe-layer)): it replaces a block's single FFN with a bank of $E$ parallel FFN **experts** $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ and uses a lightweight linear **router** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ to dispatch each token $\mathbf{x}$ to only its top-$k$ experts ($1 \le k \ll E$).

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

For each token $\mathbf{x} \in \mathbb{R}^d$, the router computes probabilities $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$, selects the set $T(\mathbf{x}) \subset \{1, \dots, E\}$ of $k$ highest-scoring experts, keeps their raw probabilities as weights, $g_e(\mathbf{x}) = p_e(\mathbf{x})$ (renormalizing them over $T(\mathbf{x})$ would leave a top-1 router without a gradient; Exercise [Router gradient under $k = 1$ vs. $k > 1$ renormalization](#ex_moe-router-gradient)), and forms the weighted sum:

$$
\textrm{MoE}(\mathbf{x}) \;=\; \sum_{e \in T(\mathbf{x})} g_e(\mathbf{x}) \, \textrm{FFN}_e(\mathbf{x}).
$$

<p align="right">(11.7.1)</p>

<a id="eq_moe-layer" name="eq_moe-layer"></a>

![A mixture-of-experts layer with eight experts, two of which are active per token. The router scores every expert. The two most probable experts run, and their outputs are weighted by their probabilities and added. The other six experts are stored but do no work for this token.](img/mdl-transformers-moe.svg)

<a id="fig_moe-layer" name="fig_moe-layer"></a>

#### Dispatching Tokens to Fixed-Capacity Expert Buffers <a id="dispatching-tokens-to-fixed-capacity-expert-buffers" name="dispatching-tokens-to-fixed-capacity-expert-buffers"></a>

In compiled or distributed training, each expert $e \in \{1, \dots, E\}$ pre-allocates a fixed buffer of capacity $S = \lceil \gamma \cdot n k / E \rceil$ slots for a batch of $n$ tokens, where $n k / E$ is the perfectly balanced load per expert and $\gamma \ge 1$ is the **capacity factor** ($\gamma = E$ disables dropping by setting $S = n k$). If more than $S$ token--expert assignments target expert $e$, the excess assignments are **dropped** (contributing zero to [Eq. 11.7.1](#eq_moe-layer), so those tokens pass through the surrounding block's residual skip connection). [Figure: Dispatching six tokens to four experts, top-2 each, with capacity…](#fig_mdl-transformers-moe-capacity) follows six tokens through this dispatch.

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

Because `d2l.TransformerBlock` ([Section 11.1](#sec_transformer-block)) accepts an `ffn_factory` hook, replacing the dense FFN with an 8-expert Top-2 `MoELayer` requires passing a single lambda:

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
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$

   <p align="right">(11.7.2)</p>

<a id="eq_moe-aux" name="eq_moe-aux"></a>

   penalizes high probability $\bar{p}_e$ on heavily loaded experts (large $f_e$) and achieves its minimum $\mathcal{L}_{\textrm{aux}} = 1$ when $f_e = 1/E$ for all $e$.

2. **Loss-free dynamic router bias control** (Wang et al. (2024), used in DeepSeek-V3 (Liu et al., 2024)): Because $\nabla \mathcal{L}_{\textrm{aux}}$ pushes token representations toward uniform routing even when specialization would lower language-modeling loss, this method balances the load without an auxiliary gradient (DeepSeek-V3 keeps only a very small sequence-wise balance loss next to it). Instead, each expert maintains a non-differentiable selection bias $b_e$ added *only* inside top-$k$ selection ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, leaving the gating weights $g_e(\mathbf{x})$ unbiased), updated after each step by a sign controller with rate $\eta_b$:

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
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

Plotting the ranked expert token shares averaged across both MoE layers against the uniform $1/8 = 12.5\%$ reference line visualizes how both balancing mechanisms prevent routing collapse:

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

Without balancing (`no balancing`), the 3 busiest experts capture about $70\%$ of all routed tokens while the idlest receives almost none, and under a capacity factor $\gamma = 1.25$ a quarter to a third of all assignments are dropped. Freezing the router (`frozen router`) ends somewhat less skewed, but the fresh model (`initialization`) is already about as lopsided as the unbalanced one, so at this scale much of the skew comes from the inputs rather than from feedback between expert learning and router updates; two runs per row cannot separate the two (Exercise [Disentangling positive feedback from input distribution skew](#ex_moe-feedback)). Both the Switch auxiliary loss and the loss-free bias controller hold every expert near the ideal $1/E = 12.5\%$ share (the busiest below twice it, with at most a few percent dropped at $\gamma = 1.25$).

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

1. <a id="ex_moe-router-gradient" name="ex_moe-router-gradient"></a>**Router gradient under $k = 1$ vs. $k > 1$ renormalization.** Many MoE layers renormalize the selected probabilities by their sum: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Show that if you apply this same renormalization when $k = 1$, then $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ is constant, so $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ and the router never receives a task-loss gradient.
   2. Verify in code that our `MoELayer` avoids this by weighting each selected expert by its raw probability (so $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$ as in Switch Transformer (Fedus, 2022)).

2. **Minimum and gradient of the Switch auxiliary loss.** Consider $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ ([Eq. 11.7.2](#eq_moe-aux)), where $f_e$ is treated as a stop-gradient constant and $\sum_e \bar{p}_e = 1$.
   1. Compute $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ with respect to token $t$'s router logit $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$, and show that it vanishes if and only if all empirical loads are equal ($f_1 = \dots = f_E = 1/E$).
   2. Prove via Cauchy--Schwarz that when $\bar{p}_e = f_e$, $\mathcal{L}_{\textrm{aux}} \ge 1$ with equality if and only if $f_e = 1/E$, and find its maximum value $E$ under complete single-expert collapse ($f_1 = \bar{p}_1 = 1$).

3. <a id="ex_moe-feedback" name="ex_moe-feedback"></a>**Disentangling positive feedback from input distribution skew.** In `balancing_run`, compare the `frozen router` arm against `no balancing` at steps $100, 200, 400, 800$. Starting from the fresh model's top-expert share (already about a third in our byte-level model), does the trainable router's top-expert share move further from it than the frozen router's, over enough seeds to tell, and what happens if you initialize all expert output projections `W_2` to zero so all experts produce identical outputs on early steps?

4. <a id="ex_moe-bias-controller" name="ex_moe-bias-controller"></a>**Step-size dynamics of the loss-free bias controller.** Run `balancing_run` with `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ and plot the top-expert share and validation loss across training steps. Why does an overly large controller step size ($\eta_b = 10^{-1}$) cause expert loads to oscillate from step to step?

5. <a id="ex_moe-data-regime" name="ex_moe-data-regime"></a>**Overfitting of MoE in the tiny-data regime.** Repeat the 6,000-step `dense` vs. `MoE` comparison ([MoE GPT vs. Dense GPT at Matched Active Parameters](#subsec_moe-gpt)), but restrict `data.train` to only its first $65{,}536$ bytes ($64\textrm{ KB}$) so the models pass over the same text hundreds of times. Plot both training loss and validation loss for `dense` and `MoE`: why does the $2.26\textrm{M}$-parameter MoE memorize the small corpus much faster and start overfitting earlier than the $0.43\textrm{M}$-parameter dense model even though both use the exact same FLOPs per token?

6. <a id="ex_moe-granularity" name="ex_moe-granularity"></a>**Shared experts and fine-grained granularity at fixed budget.** Implement a `SharedMoELayer` that runs 1 always-active shared expert of width $w$ plus Top-$k$ of $E$ routed experts of width $w$, and compare three FFN configurations inside `small_gpt` at matched stored and active expert width ($16 \times 170$ stored, $2 \times 170$ active per block): (a) coarse $E = 8, k = 1, w = 340$, (b) medium $E = 16, k = 2, w = 170$, and (c) fine + shared $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Compare their validation losses after 800 steps.

[Discussions](https://d2l.discourse.group/t/36779)

## Further Reading <a id="sec_transformers-further-reading" name="sec_transformers-further-reading"></a>

The architectures built in this chapter share a common design: a pre-norm residual stream ([Section 11.1](#sec_transformer-block)), causal or bidirectional multi-head attention ([Section 11.2](#sec_gpt), [Section 11.4](#sec_transformer)), a key--value cache compressed across heads, tokens, or channels ([Section 11.3](#sec_kv-cache)), and feed-forward layers scaled either densely ([Section 11.6](#sec_scaling-laws)) or through sparse expert routing ([Section 11.7](#sec_moe)). This section surveys important architectural variations and research directions that build on these foundations.

### Normalization Placement and Residual Stream Variants <a id="normalization-placement-and-residual-stream-variants" name="normalization-placement-and-residual-stream-variants"></a>

Pre-norm (`RMSNorm` before each sublayer) is the default in most modern Transformers because it preserves an unattenuated identity path from the output back to the first layer ([Section 11.1](#sec_transformer-block)). In very deep models or long FP16/BF16 training runs, however, an unnormalized residual stream can accumulate large activation norms across depth, while attention score magnitudes can drift upward until softmax saturates. Two families of refinements address this ([Figure: Four ways to place normalization around a sublayer $f$: post-LN…](#fig_norm-taxonomy)):

![Four ways to place normalization around a sublayer $f$: post-LN normalizes the residual stream itself; pre-LN normalizes only the sublayer input; post-sublayer normalization (OLMo 2) normalizes only the sublayer output before adding back to the stream; Peri-LN (Sandwich-LN, Gemma 3) normalizes both the sublayer input and the sublayer output.](img/mdl-transformers-norm-taxonomy.svg)

<a id="fig_norm-taxonomy" name="fig_norm-taxonomy"></a>

- **Sublayer output normalization (Sandwich-LN / Peri-LN) and post-norm variants.** Normalizing both the input and the output of each sublayer ($x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$) bounds the magnitude of each residual update while keeping the identity skip connection intact, a pattern used in CogView (Ding et al., 2021) and Gemma 2/3 (Gemma & Team, 2024; Gemma & Team, 2025). OLMo 2 (OLMo, 2025) instead moves the RMSNorm to the output of each sublayer ($x + \operatorname{Norm}(f(x))$) and combines it with QK-Norm, bounding residual stream growth without gating the identity path through a post-addition normalization.
- **Query--key normalization (QK-Norm).** Applying RMSNorm to queries and keys per head before computing $QK^\top / \sqrt{d_h}$ ([Query--Key Normalization (QK-Norm)](#subsec_qk-norm)) bounds the pre-softmax logits by Cauchy--Schwarz regardless of residual stream growth (Henry et al., 2020; Dehghani et al., 2023). It is standard in ViT-22B, Gemma 3, Qwen3, and OLMo 2.
- **Depth-scaled post-norm and soft-capped logits.** DeepNorm (Wang et al., 2024) keeps the Post-LN block but up-weights its skip path by an explicit depth-dependent constant, $\operatorname{Norm}(\alpha x + f(x))$ with $\alpha = (2L)^{1/4}$, while down-scaling the initialization of the branch weights by $\beta = (8L)^{-1/4}$. Both make each update small relative to the stream, which stabilizes Post-LN Transformers to 1,000 layers. Alternatively, Gemma 2 bounds attention and final logits via smooth tanh soft-capping ($c \tanh(z / c)$), though QK-Norm largely supersedes attention logit soft-capping in newer models.

### Feed-Forward Networks and Activation Functions <a id="feed-forward-networks-and-activation-functions" name="feed-forward-networks-and-activation-functions"></a>

The original Transformer used a two-matrix ReLU feed-forward network with intermediate width $d_{\textrm{ff}} = 4d$ (Vaswani et al., 2017). GPT-2 and BERT replaced ReLU with GELU (Hendrycks & Gimpel, 2016). Following Shazeer (2020), almost all modern language models use gated linear units (Dauphin et al., 2017), either **SwiGLU** (SiLU gate) or **GeGLU** (GELU gate), with intermediate width $d_{\textrm{ff}} \approx \frac{8}{3}d$ rounded to a hardware-friendly multiple of 128 or 256 so that the three projection matrices ($W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$) match the $8d^2$ parameter and FLOP budget of an un-gated $4d$ FFN ([Section 11.1](#sec_transformer-block)). At extreme widths, **parallel Transformer blocks** (PaLM (Chowdhery, 2022), ViT-22B (Dehghani et al., 2023)) compute attention and the FFN in parallel from the same normalized input ($x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$), allowing the input projections of attention and the FFN to be fused into a single large matrix multiplication.

### Long-Context Inference and Cache Compression <a id="long-context-inference-and-cache-compression" name="long-context-inference-and-cache-compression"></a>

Because decoding is memory-bandwidth bound ([Prefill vs. Decode on the Roofline](#subsec_kv-cache-prefill-decode)), reducing key--value cache traffic is central to efficient serving:

- **Grouped-query and multi-head latent attention.** Multi-query attention (MQA) (Shazeer, 2019) and grouped-query attention (GQA) (Ainslie et al., 2023) share key and value heads across groups of query heads ([Shrinking the KV Cache](#sec_kv-cache-reduction)). **Multi-head latent attention (MLA)**, introduced in DeepSeek-V2 (DeepSeek-AI, 2024) and kept in DeepSeek-V3 (Liu et al., 2024), generalizes low-rank KV compression ([Axis 2: Low-Rank Key--Value Projections](#subsec_kv-cache-low-rank)) by projecting keys and values jointly into a single low-dimensional latent vector $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll H d_h$) cached in memory, while pairing it with a decoupled low-dimensional RoPE key vector so rotary position encodings remain compatible with weight absorption during decoding.
- **Sliding windows, attention sinks, and hybrid stacks.** Retaining the initial prompt tokens alongside a rolling window of recent tokens (**StreamingLLM** (Xiao et al., 2024), [Axis 3: Sliding Windows and Attention Sinks](#subsec_kv-cache-sinks)) preserves generation quality during streaming inference because the softmax denominator absorbs excess probability mass on the initial "sink" tokens. Several recent architectures interleave local sliding-window attention layers with full global causal attention layers (five local layers per global one in Gemma 3, alternating layers in gpt-oss), or interleave attention layers with linear-time state space / recurrent layers ([Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)).
- **Speculative decoding.** Because verifying $m$ candidate tokens in parallel has nearly the same memory-bandwidth cost as decoding a single token ([Prefill vs. Decode on the Roofline](#subsec_kv-cache-prefill-decode)), **speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) uses a fast draft model (or extra multi-token prediction heads attached to the target model) to propose $m$ tokens and verifies them in a single target-model forward pass via a rejection-sampling rule that preserves the exact target distribution.

### Encoders, Cross-Attention, and Vision Backbones <a id="encoders-cross-attention-and-vision-backbones" name="encoders-cross-attention-and-vision-backbones"></a>

- **Bidirectional encoders and retrieval.** While causal decoders dominate open-ended generation, bidirectional encoders ([Section 11.4](#sec_transformer)) remain the workhorse for dense text embeddings, reranking, and token-level classification. RoBERTa (Liu et al., 2019) and DeBERTa (He et al., 2021) refine BERT's masked language modeling pretraining recipe, while ModernBERT (Warner et al., 2024) brings the modern pre-norm, RoPE, SwiGLU, and unpadded FlashAttention stack to bidirectional encoders.
- **Vision Transformers and hierarchical hybrids.** Training ViTs effectively at moderate data scales relies on strong data augmentation and regularization (DeiT (Touvron, 2021)), self-supervised masked patch prediction (MAE (He, 2022)) or self-distillation (DINOv2 (Oquab et al., 2024)), and 2D rotary position embeddings. For dense prediction tasks (detection, segmentation) requiring multi-scale feature maps, Swin Transformers (Liu, 2021) restrict self-attention to shifted local 2D windows across a hierarchical pyramid, while ConvNeXt (Liu, 2022) transfers Transformer block design choices back into pure depthwise-separable convolutional networks.

### Scaling Laws and Mixture-of-Experts Design <a id="scaling-laws-and-mixture-of-experts-design" name="scaling-laws-and-mixture-of-experts-design"></a>

- **Compute-optimal vs. inference-aware scaling.** Kaplan (2020) first established power-law scaling of language model cross-entropy loss with model size $N$, dataset size $D$, and compute $C$. Hoffmann (2022) (Chinchilla) showed via IsoFLOP curves that training loss is minimized at fixed pretraining compute when $N$ and $D$ scale in equal proportion ($D \approx 20 N$). Modern open-weights models (such as Llama 3 8B trained on 15T tokens, or Qwen3) deliberately over-train smaller models far beyond the Chinchilla ratio ([Section 11.6](#sec_scaling-laws)) to amortize training compute against total lifetime inference cost (Sardana et al., 2024).
- **Sparse Mixture of Experts.** Building on Top-$K$ noisy gating (Shazeer et al., 2017), GShard (Lepikhin et al., 2021), and Switch Transformer (Fedus, 2022), modern MoE models differ mainly in granularity ([Section 11.7](#sec_moe)): Mixtral 8x7B (Jiang et al., 2024) routes each token to 2 of 8 full-width experts, whereas Qwen3 (Yang et al., 2025) and DeepSeek-V3 (Liu et al., 2024) select 8 of more than a hundred narrow ones. DeepSeek-V3 also adds an always-active shared expert (Dai et al., 2024) and balances its load mainly through dynamic per-expert router biases (Wang et al., 2024), with only a very small auxiliary penalty left. Dense checkpoints can also be converted into MoE models via **sparse upcycling** (Komatsuzaki et al., 2023), initializing each expert from the trained dense FFN before continuing pretraining.

[Discussions](https://d2l.discourse.group/t/36853)
