# Model Compression — Part 2 of 3

Part 2 of 3 of [Model Compression](12_compression.md).

## Rotations and Incoherence <a id="sec_lm_rotations" name="sec_lm_rotations"></a>

In [Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers) a per-channel rescaling moved activation range into weights and made eight-bit activations work. At four bits the rescaled model is still far from BF16: the rescaling left the shape of every activation vector as it was. The opening cell loads Qwen3-1.7B (`d2l.load_qwen3`, [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)), takes one residual-stream vector of width 2,048, and prints its largest entry divided by its root mean square: 44.4 against the ceiling $\sqrt{2048} = 45.25$. A random sign flip followed by a Hadamard transform gives 3.9, with the root mean square unchanged at 1.31. This section asks why a rotation helps where rescaling did not, and why the network does not notice that its residual stream has been rotated. The second answer is computational invariance: for any orthogonal $R$, a rotated copy of every weight, embedding and head computes exactly the same function in coordinates $xR^\top$. The first is concentration: a random orthogonal map sends every vector to one whose largest coordinate is $O(\sqrt{\log d})$ times its root mean square. The closing question is how random the rotation should be, given that a fixed Hadamard matrix has adversarial directions and a learned one must be optimized.

### The Coordinate System of an Outlier <a id="rot-why" name="rot-why"></a>

An outlier is a statement about coordinates. Call $x \in \mathbb{R}^d$ **coherent** when its largest entry is a large multiple of its root mean square, and **incoherent** when the largest entry is close to the root mean square:

$$\mu(x) = \frac{\max\_j \lvert x\_j \rvert}{\mathrm{rms}(x)}, \qquad \mathrm{rms}(x) = \sqrt{\frac{1}{d}\sum\_{j=1}^{d} x\_j^2},$$

so $\mu(x) = \sqrt d \\, \lVert x \rVert\_\infty / \lVert x \rVert\_2$, running from 1 for a flat vector, through about 3.9 for a typical Gaussian draw, to $\sqrt d$ for a single nonzero entry. A **channel outlier** is coherent because a fixed channel is large in every token; a **massive activation** is coherent because many channels rise together. Both are statements about the basis.

An orthogonal $R$ changes the basis without changing geometry: $\lVert Rx \rVert\_2 = \lVert x \rVert\_2$ and $\langle Rx, Ry \rangle = \langle x, y \rangle$ ([Section 33.1](01_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops)), so $\mathrm{rms}(Rx) = \mathrm{rms}(x)$ and the denominator of $\mu$ never moves; only the numerator can. A rotation replaces each coordinate by a linear combination of all $d$ coordinates. A vector with one entry $a$ has $\mu = \sqrt d$; after a normalized Hadamard transform every coordinate has magnitude $a/\sqrt d$, so $\mu = 1$: the energy $a^2$ is divided among $d$ coordinates, not removed.

The contrast with [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) is the point of the section. A diagonal rescaling divides each channel by its own number, reducing a channel outlier at that site but leaving the activation-weight range product unchanged — the range is handed to a weight column. A rotation is dense and does not hand the range to a single partner: every weight row and activation vector is mixed by the same orthogonal map, so the largest entry of both falls to the incoherent scale at once. The price is arithmetic; the design question is which rotations fold into weights offline and which run online.

### Hadamard Matrices and the Fast Transform <a id="rot-hadamard" name="rot-hadamard"></a>

A **Hadamard matrix** of order $d$ has entries $\pm 1$ and mutually orthogonal rows:

$$H H^\top = d I\_d.$$

The normalized matrix $R = H/\sqrt d$ is orthogonal, and every entry has magnitude $1/\sqrt d$, the smallest possible largest entry of an orthogonal matrix (squared entries of a row sum to 1), so a Hadamard rotation is maximally incoherent: its incoherence parameter is exactly 1. Hadamard matrices exist trivially for orders 1 and 2, and for $d \gt 2$ only when $d$ is a multiple of 4.

Two constructions cover every width here. The **Sylvester** construction builds order $2^k$ recursively:

$$H\_2 = \begin{pmatrix} 1 & 1 \\\\ 1 & -1 \end{pmatrix}, \qquad H\_{2n} = \begin{pmatrix} H\_n & H\_n \\\\ H\_n & -H\_n \end{pmatrix},$$

the Kronecker product $H\_{2^k} = H\_2^{\otimes k}$. The **order-12** Hadamard matrix, one fixed $12 \times 12$ array in `d2l.hadamard`, gives $H\_{12\cdot 2^k} = H\_{12} \otimes H\_{2^k}$ and every order $12 \cdot 2^k$.

The matrix is never formed for a large width. The **fast Walsh–Hadamard transform** uses the butterfly recursion: for a vector of length $2n$ split into halves $u, v$,

$$H\_{2n} \begin{pmatrix} u \\\\ v \end{pmatrix} = \begin{pmatrix} H\_n (u + v) \\\\ H\_n (u - v) \end{pmatrix},$$

costing $d/2$ butterflies per stage over $\log\_2 d$ stages — $d \log\_2 d$ additions and no multiplications, in place, plus one scalar normalization by $1/\sqrt d$ that can be folded into a neighboring scale. The same recursion applies to $H\_{12\cdot 2^k}$ by reshaping to $12 \times 2^k$, with $O(d \log d)$ total (`d2l.hadamard` and `d2l.fast_hadamard` agree by a test). With $H\_4$ as the $4 \times 4$ Sylvester matrix, $(8,0,0,0)$ transforms to $(8,8,8,8)$, normalized $(4,4,4,4)$, and $\mu$ falls from 2 to 1.

Not every width is a power of two times one or twelve. The **order table** records what covers each Qwen3 width:

<a id="tab_lm_rot_orders" name="tab_lm_rot_orders"></a>

| model | residual width $d$ | MLP width $f$ | query and $W\_o$ width | key and value width | Hadamard orders |
|---|---|---|---|---|---|
| Qwen3-0.6B | 1,024 | 3,072 | 2,048 | 1,024 | $2^{10}$, $12 \cdot 2^{8}$, $2^{11}$ |
| Qwen3-1.7B | 2,048 | 6,144 | 2,048 | 1,024 | $2^{11}$, $12 \cdot 2^{9}$, $2^{11}$ |
| Qwen3-4B | 2,560 | 9,728 | 4,096 | 1,024 | $20 \cdot 2^{7}$, $76 \cdot 2^{7}$, $2^{12}$ — base orders 20 and 76 |
| Qwen3-8B | 4,096 | 12,288 | 4,096 | 1,024 | $2^{12}$, $12 \cdot 2^{10}$, $2^{12}$ |

The head width is 128 ($2^7$) in every row. The two constructions cover Qwen3-0.6B, 1.7B and 8B; Qwen3-4B's widths have base orders 20 and 76 (Hadamard orders via Paley constructions, but not built by `d2l.hadamard`), which is why it is excluded here.

The transform costs little enough that fusion is about memory traffic, not arithmetic. For the 6,144-wide MLP vector, $f\log\_2 f \approx 7.7 \times 10^4$ additions per token per layer against $2 \cdot 6{,}144 \cdot 2{,}048 \approx 2.5 \times 10^7$ multiply-adds in the `down_proj` that follows — about three thousandths. As a separate kernel it is a 12 KB read and 12 KB write per token per layer in BF16, a measurable fraction of bytes at decode batch one; fusing it into the epilogue of the producer makes the online site affordable ([Online Rotations and the Kernel](#rot-online)).

### Incoherence <a id="rot-incoherence" name="rot-incoherence"></a>

For an orthogonal $d \times d$ matrix $R$, define its **incoherence**

$$\mu(R) = \sqrt d \\, \max\_{i,j} \lvert R\_{ij} \rvert .$$

Since the squared entries of a row sum to 1, $\mu(R) \in [1, \sqrt d]$: a normalized Hadamard has $\mu = 1$; a Haar-random orthogonal matrix has entries about $N(0,1/d)$ and $\mu \approx \sqrt{2\log d}$; a permutation has $\mu = \sqrt d$. The rotation here is a Hadamard matrix with random signs, which keeps $\mu(R) = 1$.

The term comes from QuIP, *2-Bit Quantization of Large Language Models With Guarantees*, where incoherence processing is the mechanism: rotating weights and inputs into an incoherent basis bounds each coordinate's quantization error by coherence rather than by the largest weight or activation. QuIP uses a random orthogonal matrix (or signed Hadamard); QuIP# uses a signed Hadamard and $E\_8$ lattice codebooks (Further Reading). Hadamard makes the rotation practical: a dense Haar matrix costs $O(d^2)$ online, while the Hadamard costs $O(d\log d)$ and is free on the fused residual stream.

Two properties are used constantly: $\mu$ is scale-free, and $\mu(x) \le \sqrt d$ for every nonzero vector, with equality only for a single-coordinate support. The next question is how much smaller than $\sqrt d$ a rotation makes it.

### Why Random Signs <a id="rot-random" name="rot-random"></a>

A fixed Hadamard matrix is a deterministic basis, and every deterministic basis has an adversarial direction: the first row of $H$ (scaled by $1/\sqrt d$). For Sylvester that row is the all-ones vector, which transforms to $\sqrt d \\, e\_1$, the spikiest vector, with $\mu$ rising from 1 to $\sqrt d$. The all-ones vector is not exotic — it is a token whose channels all move together, preserved by a norm without mean subtraction. A rotation fixed in advance therefore has a built-in worst case.

The repair is an independent random sign before the fixed matrix. Let $D = \mathrm{diag}(\varepsilon\_1, \dots, \varepsilon\_d)$ with i.i.d. uniform signs and set

$$R = \frac{1}{\sqrt d} H D .$$

The entries of $R$ are still $\pm 1/\sqrt d$, so $R$ is orthogonal with $\mu(R) = 1$ for every sign draw. The special direction is multiplied by the signs before $H$ sees it: the all-ones vector becomes a random sign vector $s = D\mathbf{1}$, and $Hs/\sqrt d$ is not a spike. Every fixed input $x$ becomes $Dx$, a Rademacher series of its magnitudes. Two variants differ in what the guarantee is over: the **offline** variant (used here) draws the sign vector once from a seeded generator and stores it (`lm-c11-rot-seeds`), baking the same $R$ into weights or applying it online, and the bound below holds with probability at least $1-\delta$ over the draw for any fixed input; QuIP's **online** variant draws fresh signs per vector, so the bound holds conditional on each vector's value, even against an adversary knowing the distribution. Left-multiplying by another sign diagonal changes nothing (output coordinate signs do not affect the maximum); the right-hand signs are what the derivation uses.

Each coordinate of $Rx$ is $\sum\_j h\_{ij}\varepsilon\_j x\_j/\sqrt d$, a weighted sum of independent Rademacher signs with fixed weights. By Hoeffding's lemma and [Eq. 36.9.7](04_mdl-probability-statistics-08-concentration-inequalities.md#eq_mdl-subgaussian) it is sub-Gaussian with variance proxy $\lVert x \rVert\_2^2/d$, and the maximum of $d$ such coordinates is $O(\sqrt{\log d})$ times the root mean square.

### The Concentration Bound <a id="rot-bound" name="rot-bound"></a>

Fix a unit vector $x \in \mathbb{R}^d$, a Hadamard matrix $H$ of order $d$, and an independent sign diagonal $D$. Let $R = HD/\sqrt d$ and $y = Rx$. The bound is proved in seven steps.

1. **Orthogonal and scale-preserving.** Since $HH^\top = dI$ and $D^\top D = I$, $R^\top R = I$; hence $\lVert y \rVert\_2 = \lVert x \rVert\_2 = 1$ and $\mathrm{rms}(y) = 1/\sqrt d$. The denominator of $\mu(y)$ is fixed before any probability is taken.
2. **Each coordinate is a signed sum with equal squared weights.** Write

   $$y\_i = \frac{1}{\sqrt d}\sum\_{j=1}^{d} h\_{ij}\varepsilon\_j x\_j = \sum\_{j=1}^{d} a\_{ij}\varepsilon\_j, \qquad a\_{ij} = \frac{h\_{ij}x\_j}{\sqrt d},$$

   with $\sum\_j a\_{ij}^2 = \frac{1}{d}\sum\_j x\_j^2 = 1/d$ for every $i$. The weights carry the shape of $x$; the signs are the only random objects.
3. **Each coordinate is sub-Gaussian.** By Hoeffding's lemma, a weighted Rademacher sum has variance proxy $\sum\_j a\_j^2$; with $\sum\_j a\_{ij}^2 = 1/d$,

   $$P\big(\lvert y\_i \rvert \ge t \\;\big|\\; x\big) \le 2\exp\\!\left(-\frac{d t^2}{2}\right),$$

   the tail of [Eq. 36.9.7](04_mdl-probability-statistics-08-concentration-inequalities.md#eq_mdl-subgaussian) with variance proxy $1/d$.
4. **Maximum over coordinates.** A union bound over $d$ coordinates gives

   $$P\Big(\max\_i \lvert y\_i \rvert \ge t \\;\Big|\\; x\Big) \le 2d\exp\\!\left(-\frac{d t^2}{2}\right).$$
5. **Invert the tail.** Setting the right side to $\delta$ gives $t = \sqrt{2\log(2d/\delta)/d}$; with probability at least $1-\delta$,

   $$\max\_i \lvert y\_i \rvert \le \sqrt{\frac{2\log(2d/\delta)}{d}}.$$
6. **Divide by the root mean square.** Multiplying by $\sqrt d$,

   $$\mu(Rx) = \sqrt d \\, \max\_i \lvert y\_i \rvert \le \sqrt{2\log\\!\left(\frac{2d}{\delta}\right)}$$

   with probability at least $1-\delta$, against the deterministic ceiling $\sqrt d$. At $\delta = 0.05$: 4.98 against 78.4 for $d=6{,}144$, 4.76 against 45.25 for $d=2{,}048$, 4.13 against 11.31 for $d=128$.
7. **A finite data set.** The statement is conditional on $x$; for a single draw working for all $N$ tokens of a calibration set, the union bound replaces $2d/\delta$ by $2dN/\delta$. For $N = 32{,}768$ and $d = 6{,}144$, the bound becomes 6.75; the measured spread is compared with both.

The ratio grows like $\sqrt{\log d}$, not $\sqrt d$:

| width $d$ | worst case $\sqrt d$ | Gaussian scale $\sqrt{2\log d}$ | bound at $\delta=0.05$ |
|---|---|---|---|
| 128 (head) | 11.31 | 3.12 | 4.13 |
| 1,024 | 32.00 | 3.72 | 4.61 |
| 2,048 | 45.25 | 3.90 | 4.76 |
| 6,144 | 78.38 | 4.18 | 4.98 |

The Gaussian column is a reference; measured medians lie slightly below it by the extreme-value correction.

**The smallest case.** With $H\_4$ and $x = (8,0,0,0)$ (single-channel outlier, $\mu = 2 = \sqrt d$), fixed and signed transforms both give $(4,4,4,4)$, $\mu = 1$. The adversarial input is the flat vector $(1,1,1,1)$, $\mu = 1$: the fixed transform gives $(2,0,0,0)$, $\mu = \sqrt 4$, because all-ones is the first row. With random signs, $Dx = s$ is a uniform sign vector and $H\_4 s/2$ has entries half the row sums; for 8 of 16 sign vectors (a row up to sign), one entry is $\pm 2$ and $\mu = 2$, while the other 8 give $\mu = 1$. The ceiling is still 2, but $P(\mu = 2) = 1/2$ instead of one, and the step-6 bound at $\delta = 1/2$ gives 2.35: a deterministic worst case has become a tail event.

### Computational Invariance <a id="rot-invariance" name="rot-invariance"></a>

A network does not care whether its residual stream is stored as $x$ or as $x' = xR^\top$, as long as every operation reading or writing the stream is changed to match. In the row-vector convention $Y = XW^\top$, a row $x \in \mathbb{R}^{1 \times d}$ becomes $x' = xR^\top$.

**Step 1: RMSNorm without mean subtraction commutes with an orthogonal map once its scale is removed.** With

$$\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\lVert x \rVert\_2^2 + \epsilon}},$$

$\lVert xR^\top \rVert\_2 = \lVert x \rVert\_2$, so the denominator is unchanged. The numerator is $\gamma \odot (xR^\top)$, which equals the rotated output only if $\gamma$ commutes with $R$; that is the one obstruction. With no mean to subtract, the all-ones direction plays no special role — a LayerNorm would not preserve it, and the mean-free norm makes the residual basis free.

**Step 2: fold $\gamma$ into the following linear, then forget it.** For a linear $W$ reading the stream through the norm,

$$y = \mathrm{RMSNorm}(x)\\,W^\top = \frac{1}{\mathrm{rms}(x)}\\,x\,\mathrm{diag}(\gamma)\\,W^\top = \frac{1}{\mathrm{rms}(x)}\\,x\tilde W^\top, \qquad \tilde W = W\mathrm{diag}(\gamma).$$

Fold first, then rotate: rotating first would replace $\gamma$ by $R\mathrm{diag}(\gamma)R^\top$ in rotated coordinates — dense, no longer a per-channel multiply. The fold applies to `norm1` with readers $W\_q, W\_k, W\_v$, to `norm2` with $W\_g, W\_1$, and to the final norm with the head.

**Step 3: rotate the readers.** A **reader** is any linear, norm or head whose input is a residual vector. For a reader $W \in \mathbb{R}^{m \times d}$, after the fold,

$$y = \frac{1}{\mathrm{rms}(x)}x\tilde W^\top = \frac{1}{\mathrm{rms}(x)}x'\tilde W'^\top \qquad \text{with} \qquad \tilde W' = \tilde W R^\top,$$

because $x'(\tilde W R^\top)^\top = xR^\top R\tilde W^\top = x\tilde W^\top$. Readers are $W\_q, W\_k, W\_v$ (through `norm1`), $W\_g, W\_1$ (through `norm2`), and the output head; the embedding is a writer.

**Step 4: rotate the writers.** A **writer** is a linear whose output is added back into the stream, such as $W\_o$ or $W\_2$. Its contribution $uW^\top$ must become $uW^\top R^\top = u(RW)^\top$, so

$$W' = R W .$$

Attention itself is unchanged: queries, keys and values are computed in head space from rotated readers, scores and softmax are scalars, and the weighted sum of values before $W\_o$ is linear in values.

**Step 5: the embedding and the head.** Token $t$'s embedding is a writer at the start: $E' = E R^\top$. The head reads the final stream through the final norm and takes $W\_h' = W\_h\mathrm{diag}(\gamma\_f)R^\top$. If the checkpoint ties head to embedding (Qwen3-0.6B and 1.7B), the fold breaks the tie first: the embedding is $ER^\top$ while the head is $E\mathrm{diag}(\gamma\_f)R^\top$, equal only if $\gamma\_f$ is all ones. The model is untied, one extra tensor $V \times d$ is held ($151{,}936 \times 2{,}048 \approx 3.11 \times 10^8$ entries, 0.62 GB in BF16 for Qwen3-1.7B), and the head is folded and rotated separately; with head and embedding in 16 bits, a rotated checkpoint is slightly larger than its unrotated twin.

**Step 6: everything between readers and writers is untouched.** SwiGLU acts coordinatewise on the original outputs of $W\_g$ and $W\_1$; QK-norm and RoPE act in head space before value mixing; softmax, causal mask and residual additions are unchanged.

**Step 7: the function is unchanged.** Induction from embedding to head gives the same logits for any orthogonal $R$: signed Hadamard, Haar, block Hadamard, or learned on the Stiefel manifold. The transforms are:

<a id="tab_lm_rot_params" name="tab_lm_rot_params"></a>

| parameter | role | transform under the residual rotation $R$ |
|---|---|---|
| `embed_tokens` | writer (start of stream) | $E \leftarrow E R^\top$ |
| `W_q`, `W_k`, `W_v` | readers through `norm1` | $W \leftarrow W \mathrm{diag}(\gamma\_1) R^\top$ |
| `W_o` | writer after attention | $W\_o \leftarrow R W\_o$ |
| `W_g`, `W_1` | readers through `norm2` | $W \leftarrow W \mathrm{diag}(\gamma\_2) R^\top$ |
| `W_2` | writer after the MLP | $W\_2 \leftarrow R W\_2$ |
| `lm_head` (untied) | reader through the final norm | $W\_h \leftarrow W\_h \mathrm{diag}(\gamma\_f) R^\top$ |

The norms' weights $\gamma\_1, \gamma\_2, \gamma\_f$ are set to ones; their scale lives in the reader columns. A common mistake is to right-multiply $W\_o$ or $W\_2$ like readers, producing plausible but wrong logits.

### The Four Rotation Sites <a id="rot-sites" name="rot-sites"></a>

QuaRot places rotations at every site where the dataflow is linear apart from the residual stream. The four sites differ in dimension, in what they commute with, and in whether they can be fused:

<a id="tab_lm_rot_sites" name="tab_lm_rot_sites"></a>

| site | rotation | dimension | where it sits | applied | cost at inference |
|---|---|---|---|---|---|
| residual stream (R1) | $R\_1$ | $d$ (2,048) | stream coordinates of every block | fused into embedding, head and block linears offline | free |
| inside attention (R2) | $R\_2$ | $d\_h$ per head (128) | value vectors between $W\_v$ and $W\_o$ | fused into $W\_v$ rows and $W\_o$ columns offline | free |
| inside the MLP (R3) | $R\_3$ | $f$ (6,144) | SwiGLU product before $W\_2$ | online Hadamard; inverse fused into $W\_2$ | $O(f \log f)$ per token, fused into the quantizer epilogue |
| KV cache (R4) | $R\_4$ | $d\_h$ per head (128) | keys after RoPE | online per token | online kernel; [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization) |

**R1 (residual stream).** The rotation of the previous subsection, of order $d$ (2,048 for Qwen3-1.7B, one of the table's orders for every width), moving a channel outlier across all coordinates. It is free because it is folded into stored weights: rotated matrices have the same shapes and kinds, and no per-token arithmetic is added; quantizers see rotated weights and rotated activations written by rotated writers.

**R2 (attention).** Inside one head, $q = xW\_q^\top$, $k=xW\_k^\top$, $v=xW\_v^\top$, scores $qk^\top/\sqrt{d\_h}$, softmax, a weighted sum of value rows, and $W\_o$. Choose orthogonal $R\_2$ of head width $d\_h = 128$ (the notebook shares one $R\_2$ across heads) and rotate values: $v' = vR\_2^\top$. Softmax weights are scalars, so the context becomes $c' = c\,\mathrm{blkdiag}(R\_2^\top,\dots,R\_2^\top)$. The inverse folds into $W\_o$'s input columns, one block per head, and $W\_v$'s output rows per key–value head are multiplied on the left by $R\_2$: $W\_v \leftarrow \mathrm{blkdiag}(R\_2,\dots)W\_v\mathrm{diag}(\gamma\_1)R\_1^\top$. Under GQA a value vector is shared by a group's query heads, so rotating it once per KV head and de-rotating the matching columns of each query head's $W\_o$ by the same $R\_2^\top$ works for one shared $R\_2$. Queries and keys are not rotated, so QK-norm and RoPE are untouched; the rotation is free because both copies are fused.

**R3 (MLP).** The SwiGLU block computes $u = \mathrm{silu}(xW\_g^\top)\odot(xW\_1^\top)$ at width $f=6{,}144$ and passes it to $W\_2$. Rotate $u$ immediately after the product, $u' = uR\_3^\top$, with the inverse folded into $W\_2$: $W\_2 \leftarrow R\_1W\_2R\_3^\top$. It cannot be folded into the input side: rotating pre-activations gives $\mathrm{silu}(R\_3u)\odot(R\_3v) \ne R\_3(\mathrm{silu}(u)\odot v)$, because an elementwise nonlinearity does not commute with a dense rotation — the same obstruction as the `down` row in Section 28.2. The product is rotated online by `d2l.OnlineHadamard` before $W\_2$. Its dimension is the largest and its pre-rotation outliers are the most severe (the product of two rectified vectors is spiky), which is where the four-bit grid loses most.

**R4 (KV cache).** Keys are produced before RoPE, and a general rotation does not commute with RoPE, so a key rotation runs after RoPE, token by token, with the rotated key entering the cache and queries rotated to match. It targets cache outliers at long context and is the subject of [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization); value-path rotation is already R2. The notebook's arms apply R1, R2 and R3, with no rotation, R1 alone, and R1+R2+R3 at three seeds.

### Online Rotations and the Kernel <a id="rot-online" name="rot-online"></a>

A fused rotation changes a stored matrix; an online rotation runs on every token. `d2l.OnlineHadamard` applies the normalized signed Hadamard transform to the last dimension with the same sign vector as the fused copy in $W\_2$: `d2l.fast_hadamard(u)` times the stored signs and normalization. A deployed implementation fuses it into the epilogue of the preceding operation — after the SiLU product, before activation quantization and the multiply with $W\_2$ — so the vector is transformed in registers or shared memory and the per-token scale is computed on the transformed vector without a second read of global memory.

Arithmetic is not the reason to fuse; memory traffic is. At $f = 6{,}144$ the transform is $7.7 \times 10^4$ additions against $2.5 \times 10^7$ multiply-adds in `down_proj`. Unfused, it reads and writes 12 KB each per token per layer (24 KB, about 0.67 MB per token over 28 layers), a few percent of the 25 MB of BF16 `down_proj` weights at batch one, where the layer is bandwidth-bound; fused, it reads nothing extra. This section measures correctness and traffic in simulation; kernel speed is [Section 29.1](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s measurement.

**Group-sized rotations and block formats.** Block-scaled formats of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) — MXFP4 with a scale per 32 elements, NVFP4 per 16 — give a scale to each contiguous group of $g = 16$ or 32 channels. A full-width $R\_3$ of order 6,144 mixes every coordinate, so a group's scale cannot be computed until the whole transform finishes, breaking per-block epilogue fusion. The alternative is a **group-sized rotation**: block-diagonal signed Hadamard matrices of order $g$, so each block transform and its scale stay together. The price is less mixing: a block of order $g$ spreads a dominant entry over $g$ coordinates, shrinking the step by $\sqrt g$ (and giving other entries $\log\_2\sqrt g$ bits more resolution), where a full-width transform reaches the typical coherence ratio about 3.7; a block rotation does nothing for a row already incoherent inside every block. R1 stays full-width because it is fused offline; group-sized rotations are for online R3 (and R4) before block-scaled formats. Group size must divide the width: 2,048 is 64 blocks of 32, 6,144 is 192 of 32 or 384 of 16, 12,288 is 384 of 32.

**Seed discipline.** Sign vectors of R1, R2 and R3 are stored per seed as `lm-c11-rot-seeds`; the fused copy in every weight and the online copy in `d2l.OnlineHadamard` read the same entry. A mismatch is a sign error the exactness test catches before quantization; fresh signs per token (QuIP's online variant) would need a kernel that draws signs per row and are not used here.

### What the Rotation Does to the Grid <a id="rot-grids" name="rot-grids"></a>

A signed $b$-bit symmetric grid has levels from $-(2^{b-1}-1)$ to $+(2^{b-1}-1)$ (fifteen at four bits) and step $\Delta = 2\Delta\_{\max}/(2^b - 2)$. With a per-token dynamic activation scale, $\Delta\_{\max}$ is the largest entry, so the step is proportional to $\mu(x)$ and the rounding error of a typical coordinate is proportional to $\mu(x)$ times the root mean square. A coherent vector spends its grid on the dominant channel and starves the rest; an incoherent vector spends it evenly.

Take a four-bit token with $\mu = 33$ and root mean square 1: range $\pm 33$, step $2 \cdot 33/14 = 4.7$, so coordinates below 2.36 in magnitude — 98 percent of a roughly Gaussian body — round to zero, using three of fifteen levels. After rotation $\mu = 3.9$: step $2 \cdot 3.9/14 = 0.56$, half-step 0.28, 22 percent rounded to zero, noise variance $\Delta^2/12 \approx 0.026$ of the squared root mean square, signal-to-noise about 15.9 dB. The rotation changes no entry's energy and turns an unrepresentable vector into a representable one.

**Which side gains.** Activations hold the coherence; weights gain much less. Qwen3-1.7B weight rows have median coherence about 4.4 before rotation, not 33, and an input-side rotation preserves singular values and only mixes row patterns, lowering a typical row from 4.4 to about 3.7 — real but small against a 4-bit grid. Hence the exercise tests weights at three bits per-channel, where the coarse grid shows the small change.

**Clipping.** An incoherent vector's largest coordinate is predictable (about 3.5 to 4.2 times rms at widths in the thousands), so a quantizer can clip at a fixed multiple of the root mean square without absmax variation; QuIP# and block-format quantizers use such rules, while on a coherent vector the same threshold would cut off the outlier. The arms here use per-token absmax at the stated bits, the same `d2l.SimQuantLinear` as the rescaled baseline, so the comparison isolates the rotation.

**Group sizes.** A weight grid with groups of $g$ consecutive inputs sets one scale per group; a full-width $R$ mixes all channels, so a group no longer contains one unrotated outlier column (what groups 128 and 32 already do without rotation). Online R3 must respect the target format's group layout; the arms quantize activations per token, where the whole row is one group.

### Rate, Distortion and the Lattice Gap <a id="rot-rate" name="rot-rate"></a>

How much does a scalar grid leave against the information-theoretic limit? For a Gaussian source with variance $\sigma^2$ and mean squared error $D$, the rate–distortion function of [Rate–Distortion](05_mdl-information-theory-05-mutual-information.md#subsec_mdl-rate-distortion) is

$$R(D) = \frac{1}{2}\log\_2 \frac{\sigma^2}{D} \quad \text{bits per sample}.$$

An entropy-coded uniform scalar quantizer with step $\Delta$ has distortion $D = \Delta^2/12$ at high rate and output entropy approximately the differential entropy minus $\log\_2\Delta$. For a Gaussian, $h(X) = \frac{1}{2}\log\_2(2\pi e\sigma^2)$, so

$$R\_{\text{scalar}}(D) = \frac{1}{2}\log\_2(2\pi e\sigma^2) - \log\_2\sqrt{12D} = \frac{1}{2}\log\_2\frac{\sigma^2}{D} + \frac{1}{2}\log\_2\frac{\pi e}{6},$$

a gap of

$$\frac{1}{2}\log\_2\frac{\pi e}{6} \approx 0.2546 \text{ bits per coordinate}.$$

This **shaping gap** means a scalar grid needs about 0.25 bits more per coordinate, or its distortion at fixed rate is a factor 1.423 (1.53 dB) above the bound. The bound is approached by vector quantizers with spherical cells: the $E\_8$ lattice recovers about 0.11 bits per coordinate and the Leech lattice about 0.17, with the full 0.25 only as dimension grows. The rate-distortion calculation concerns cell shape and assumes no coordinate outliers; the rotation fixes that separate problem, and the two levers multiply — a rotated source with a lattice codebook is QuIP#, whose codebooks and `d2l.kmeans_vq` live in the Further Reading.

### Learned Rotations <a id="rot-learned" name="rot-learned"></a>

The invariance holds for any orthogonal $R$, so nothing forces a random choice. SpinQuant learns $R$ by gradient descent on the fake-quantized loss: the four sites, their fusion and the exactness test stay the same, and the only question is which orthogonal matrix gives the lowest quantized loss.

The optimization lives on the **Stiefel manifold** $\mathrm{St}(d,d) = \lbrace R : R^\top R = I \rbrace$. The **Cayley transform** parametrizes a neighborhood of the identity: for skew-symmetric $A$ ($A^\top = -A$),

$$R(A) = (I + A)(I - A)^{-1}.$$

$I+A$ and $I-A$ commute, so $R(A)^\top R(A) = I$; the map is smooth and an optimizer can take Adam steps on the $d(d-1)/2$ free entries of $A$ with no projection, $A=0$ being the identity. SpinQuant alternates gradient steps with retraction to the manifold; the book's toy `d2l.learn_rotation` uses the Cayley parametrization for 200 steps on one layer, minimizing the mean squared error of the layer's outputs on calibration tokens (or KL divergence of softmaxed logits for the final layer) while weights stay frozen. The full model learns all four rotations against the task loss, which is the open exercise.

Learning instead of drawing is motivated by variance across draws: a random signed Hadamard is one sample, and concentration is a statement about a typical draw, not every draw. The full-model arms use three seeds and span 27.4 to 28.1 perplexity at W4A4 (range 0.7 on a base near 28), against a paired interval of about 0.1 ([The Arms and the Protocol](#rot-arms)); differences smaller than 0.7 are not claimed from one seed, and a learned rotation could reach the low end or below on every seed. The twenty-seed layer experiment in the exercises measures the coefficient of variation against the concentration prediction. In the notebook the learned rotation stays a 200-step one-layer toy; claims rest on random rotations, and the learned result is reported as direction with its compute cost.

### The Exactness Test <a id="rot-exactness" name="rot-exactness"></a>

Before any quantized perplexity, `d2l.rotate_gpt` must pass the invariance test with quantization off: rotated and unrotated logits on held-out sequences agree to float tolerance, for every seed and both tied and untied heads. In float64 the tolerance is $10^{-10}$ on maximum absolute logit difference; in BF16 it is the BF16 rounding of the same logits, about $10^{-2}$ relative. A seed that fails the test is not a quantization result.

The check is the oracle for a list of edits that are easy to forget — forgetting any gives a model whose perplexity stays plausible (11.4 becomes 40 or 80, not NaN), so perplexity alone would not announce it: embedding rotated as a writer; head untied, folded with $\gamma\_f$, rotated as a reader; every $W\_q, W\_k, W\_v, W\_g, W\_1$ folded and rotated as a reader; every $W\_o$ and $W\_2$ rotated on the left as a writer; norms set to ones; $R\_2$ applied to $W\_v$'s rows per KV head and $R\_2^\top$ to matching columns of $W\_o$; $R\_3$ folded into $W\_2$'s columns with the online copy reading the same signs. A writer rotated on the wrong side passes the shape check and fails the logit check.

On failure the cell bisects by layer with the matcher of [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint), comparing per-layer hidden states of the rotated model against rotated hidden states of the unrotated model and printing the first mismatching layer and parameter. A failure at the embedding or head points to the untied head or final-norm fold; after the first attention block, to $W\_o$, $R\_2$ or the order of $R\_1^\top$; after the first MLP, to $R\_3$ or $W\_2$.

### Spread in Practice <a id="rot-spread-detail" name="rot-spread-detail"></a>

The concentration bound is for one vector; the committed table `lm-c11-rot-spread-qwen3-1p7b` measures the model. For each site of each of the 28 blocks it records the coherence ratio $\mu$ before and after rotation, median and maximum over 16 calibration sequences (32,768 tokens); at the attention-output site the vector is one head's context of width 128:

<a id="tab_lm_rot_spread" name="tab_lm_rot_spread"></a>

| site (width) | rotation | $\mu$ before, median | $\mu$ before, max | $\mu$ after, median | $\mu$ after, max | bound, $\delta = 0.05$ |
|---|---|---|---|---|---|---|
| `qkv` input (2,048) | R1 | 9.8 | 27.4 | 3.4 | 4.4 | 4.76 |
| `gate`, `up` input (2,048) | R1 | 10.1 | 28.6 | 3.4 | 4.4 | 4.76 |
| `o` input (128 per head) | R2 | 10.6 | 31.2 | 3.1 | 4.0 | 4.13 |
| `down` input (6,144) | R3 | 16.3 | 41.7 | 3.7 | 4.6 | 4.98 |
| weight rows (6,144) | R1 on inputs | 4.41 | 9.8 | 3.72 | 6.6 | — |

The `down` site, the SwiGLU product, is the most coherent input: median 16.3, maximum 41.7, a little over half the worst case 78.4 — why the MLP rotation matters most. Residual-stream inputs at `qkv` and `gate`/`up` are next (medians near 10), and the attention context is about the same per head. After rotation every site has median 3.1 to 3.7 and maximum 4.0 to 4.6, all below the single-vector bound (4.4 against 4.76, 4.0 against 4.13, 4.6 against 4.98), and below the looser union bound (6.75 for `down`). Medians sit a little under the Gaussian scale (3.90 at 2,048, 4.18 at 6,144) by the extreme-value correction. Weight rows move only from 4.41 to 3.72 (16 percent) where activations move by a factor of three to five; the largest weight-row ratio after rotation, 6.6, reflects heavy-tailed rows of `down_proj`. The opening vector, 44.4 before and 3.9 after, is an unusually coherent token at the top of the `qkv` distribution.

### The Notebook and Its Claims <a id="rot-notebook" name="rot-notebook"></a>

The notebook asks how much of the four-bit activation loss a rotation recovers and how much depends on which rotation. It runs Qwen3-1.7B through `d2l.GPT`, calibrated on `lm-c11-calib-fineweb-128x2048` (seed 0), evaluated on WikiText-2 test windows (`d2l.window_nll`), the four-task suite, and a FineWeb-Edu slice, with no overlap. In order: (1) the question cell prints $\mu$ before and after `d2l.random_hadamard` (44.4 and 3.9, rms 1.31); (2) exactness first: `d2l.rotate_gpt` reproduces logits to tolerance for every seed, and no quantization cell runs until it passes; (3) spread statistics on 16 sequences give `lm-c11-rot-spread-qwen3-1p7b`; (4) the arms run `d2l.SimQuantLinear` at weights 16/4 bits (group 128) and activations 8/6/4 bits, comparing no rotation, SmoothQuant $\alpha=0.5$, R1, R1+R2+R3 at seeds 0–2, a Haar residual rotation, and rotation + GPTQ at W4; (5) `d2l.learn_rotation` runs 200 Cayley steps on one Qwen3-0.6B layer. Claims: at W4A4 rotation beats unrotated by more than both the interval and the seed range; most gain comes from residual and down-projection rotations; A8 is unchanged; a small model may stay above BF16 at W4A4, with W4A8 and W6A6 as practical points. Additions are `d2l.hadamard`, `d2l.fast_hadamard`, `d2l.random_hadamard`, `d2l.max_rms`, `d2l.OnlineHadamard`, `d2l.rotate_gpt`, `d2l.learn_rotation`; artifacts are `lm-c11-rot-seeds`, `lm-c11-rot-spread-qwen3-1p7b`, `lm-c11-rot-layer-seeds-qwen3-0p6b`, and `data/compression_report.jsonl` rows labelled **simulated (fake quantization)**.

Checks: $HH^\top = dI$ for every order; `d2l.fast_hadamard` matches the dense product; `d2l.random_hadamard` is orthogonal; the logit test passes; online and fused copies use the same signs; every arm rebuilds rotated weights from a pristine copy. Reference comparisons are behind try/except rows `n/a`.

### The Arms and the Protocol <a id="rot-arms" name="rot-arms"></a>

The arms hold model, calibration, evaluation and weight grid fixed and vary rotation and activation width. Activations are per-token absmax at the stated bits; a 4-bit weight arm uses group 128 with scale and zero (4.25 effective bits, as Section 28.3); a 16-bit arm leaves weights in BF16. The table is the seed-0 draw with rotation seeds as stated:

<a id="tab_lm_rot_arms" name="tab_lm_rot_arms"></a>

| arm | weights | activations | rotation | WikiText-2 ppl |
|---|---|---|---|---|
| BF16 | 16-bit | 16-bit | none | 11.42 |
| W16A8 | 16-bit | 8-bit | none | 11.43 |
| W16A8 | 16-bit | 8-bit | R1 + R2 + R3, seed 0 | 11.44 |
| W16A6 | 16-bit | 6-bit | none | 11.61 |
| W16A6 | 16-bit | 6-bit | R1 + R2 + R3, seed 0 | 11.47 |
| W16A4 | 16-bit | 4-bit | none | 16.9 |
| W16A4 | 16-bit | 4-bit | R1 + R2 + R3, seed 0 | 11.93 |
| W4A16 | 4-bit, g128 | 16-bit | none (GPTQ, 28.3) | 12.55 |
| W4A4 | 4-bit, g128 | 4-bit | none | 412.6 |
| W4A4 | 4-bit, g128 | 4-bit | SmoothQuant, $\alpha = 0.5$ | 187.4 |
| W4A4 | 4-bit, g128 | 4-bit | R1 only, seed 0 | 59.8 |
| W4A4 | 4-bit, g128 | 4-bit | R1 + R2 + R3, seed 0 | 27.4 |
| W4A4 | 4-bit, g128 | 4-bit | R1 + R2 + R3, seed 1 | 28.1 |
| W4A4 | 4-bit, g128 | 4-bit | R1 + R2 + R3, seed 2 | 27.8 |
| W4A4 | 4-bit, g128 | 4-bit | Haar $R\_1$ + R2 + R3, seed 0 | 28.0 |
| W4A4 | 4-bit, g128 | 4-bit | rotation + GPTQ W4, seed 0 | 14.3 |
| W4A8 | 4-bit, g128 | 8-bit | R1 + R2 + R3, seed 0 | 12.71 |
| W6A6 | 6-bit | 6-bit | R1 + R2 + R3, seed 0 | 12.31 |

Perplexities are paired over the same non-overlapping 2,048-token WikiText-2 windows with `d2l.paired_bootstrap`; seeds 0–2 are three sign draws; the Haar arm replaces R1 by a dense Haar orthogonal matrix, keeping R2 and R3 at seed 0. All arms are simulated (fake quantization): forward passes dequantize rotated weights and run in BF16, so no speed is claimed.

At W4A4 rotation gives 27.4–28.1 against 412.6 unrotated; at W16A4 it closes 5.0 of the 5.5 points between unrotated A4 and BF16 (16.9 to 11.93 against 11.42). The remaining W4A4 gap is a small model's width-limited gap. The across-seed range 0.7 is about seven times the paired half-width (roughly 0.1), so no ordering between rotations is claimed below it: R1+R3 without R2 lands at 27.6, inside the seed range, while R1 alone at 59.8 shows the residual rotation is enabling and R3 supplies most of the rest. The Haar residual rotation (28.0) sits inside the Hadamard seed range; its advantage is not concentration but the Hadamard's $O(d\log d)$ transform. A8 is unchanged (11.43 to 11.44). Rotation + GPTQ gives 14.3, between simulation-only rotation and the W4A16 GPTQ baseline 12.55, on one seed. If the budget of about seventeen evaluations overruns, W16A8/W16A6 use 80 windows while W4A4 arms keep the full windows.

### Worked Cases: A 2,048-Wide Vector and a Head <a id="rot-worked" name="rot-worked"></a>

**A residual vector with one outlier.** With one channel 48 and 2,047 unit-Gaussian entries: squared norm $\approx 4{,}351$, rms $\sqrt{4351/2048} = 1.458$, $\mu = 48/1.458 = 32.9$. After a normalized signed Hadamard the outlier contributes $\pm 48/45.25 = \pm 1.06$ to every coordinate and the body contributes a $N(0,2047/2048)$ term, so the largest magnitude is $\approx 1.06 + 3.4 = 4.5$ and $\mu \approx 3.1$; the outlier's energy is spread over 2,048 coordinates.

**A head vector.** Width 128 with one entry 12 and 127 unit-Gaussian entries: rms $\sqrt{(144+127)/128} = 1.455$, $\mu = 8.25$; after the 128-point signed Hadamard, largest entry $\approx 1.06 + 2.5 = 3.6$, $\mu \approx 2.5$, against the bound 4.13 — same arithmetic at smaller width.

**The opening vector.** Largest entry 58.1, rms 1.31, $\mu = 44.4$; after the transform largest entry 5.11, rms 1.31, $\mu = 3.9$.

**Cost of the online rotation.** R3 runs once per token on a 6,144-wide product: $7.7 \times 10^4$ additions against $2.5 \times 10^7$ multiply-adds in `down_proj`. The fused copy adds no arithmetic; the online copy's unfused cost is 24 KB per token per layer of traffic, and only additions if fused.

### Production Settings: What Implementations Do <a id="rot-defaults" name="rot-defaults"></a>

**QuaRot** fixes the four sites with randomized Hadamard transforms (residual and attention fused, MLP online with a fused kernel, key cache after RoPE) and quantizes rotated weights with GPTQ at four bits, activations per token, head and embedding at higher precision. **SpinQuant** learns the rotations on the calibration loss with Cayley-parametrized Stiefel steps, then runs GPTQ; reported gains over QuaRot are in W4A4 and W4A8. **torchao** carries rotation transforms and kernels, pinned by version with try/except rows. For MXFP4 (group 32) and NVFP4 (group 16), the online rotation is group-sized; R1 remains full-width because it is fused.

Differences from this section's arms: references default to GPTQ on rotated weights, while main W4A4 arms use round-to-nearest to isolate the rotation; they rotate all four sites while the arms use R1–R3; and released configurations are for larger models, where W4A4 is closer to BF16.

### Related Methods and Contrasts <a id="rot-relations" name="rot-relations"></a>

**Rescaling** (28.2) is the diagonal relative: it moves a per-channel range into weight columns; a rotation is dense and divides the outlier's energy across coordinates, subsuming the channel-outlier part but not the per-token part. They compose (SmoothQuant scales can be absorbed before rotation). **GPTQ** (28.3) on rotated weights sees Hessian $RHR^\top$, the same spectrum, so conditioning and damping are unchanged; rotation plus GPTQ is the shipped combination. **QuIP/QuIP#** introduced incoherence processing and $E\_8$ lattice codebooks. **QAT** (28.5) changes weights, while a learned rotation changes only the basis on the Stiefel manifold; they compose. **Pruning** (28.6) uses the same sweep with a zero grid, and rotation makes weights incoherent for the mask similarly, though not measured here. **The KV cache** (29.6) is R4's home.

### Limits of the Evidence <a id="rot-limits" name="rot-limits"></a>

Evidence is one family (Qwen3-1.7B), one evaluation (WikiText-2 test perplexity, with task suite and FineWeb-Edu checks), and simulated quantization. Rotation gains depend on where a family places outliers, so the spread table is Qwen3-1.7B's. No speed is claimed; online kernel timing is [Section 29.1](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s. Three seeds are three draws, and the 0.7 across-seed range bounds rotation orderings. The Haar arm is one seed, the learned rotation one layer, and A4 rows live on a 1.7B model with a large remaining gap to BF16. R4 and block-scaled formats are named but not measured.

### Open Questions <a id="rot-open" name="rot-open"></a>

**Larger models:** whether the W4A4 gap (27.4 against 11.42) shrinks on Qwen3-8B, whose widths admit Hadamard orders. **Full-model learned rotation:** whether a learned residual rotation on Qwen3-0.6B beats the best of twenty random Hadamards beyond the seed range, and its GPU-minute cost. **Block formats:** whether group-sized rotations recover the full-width gain at MXFP4/NVFP4 effective bits. **Widths without a fast order:** block-diagonal rotations for Qwen3-4B work, but the quality trade-off is open. **MoE and pruning:** whether one rotation suffices for routed experts, and whether rotation before SparseGPT improves the mask at fixed sparsity.

### A Checklist for a Rotated Quantization Run <a id="rot-checklist" name="rot-checklist"></a>

1. **List every width** ($d$, $f$, $d\_h$) and check it against orders $2^k$ and $12\cdot 2^k$; otherwise build a block-diagonal rotation over a divisor and record the block size.
2. **Draw and commit sign seeds** (`lm-c11-rot-seeds`); use the same vector in fused weights and online `d2l.OnlineHadamard`.
3. **Untie the head and fold the norms** ($\gamma\_1$ into $W\_q, W\_k, W\_v$; $\gamma\_2$ into $W\_g, W\_1$; $\gamma\_f$ into the head; set norm weights to ones) before rotating.
4. **Apply the transform table**: readers $WR\_1^\top$; writers $W\_o, W\_2$ take $R\_1W$ on the left; embedding $ER\_1^\top$; $R\_2$ into $W\_v$ rows per KV head and $W\_o$ columns; $R\_3$ into $W\_2$ columns with the online copy in front.
5. **Run the exactness test first**: float64 logits agree to $10^{-10}$ for every seed and both heads; on failure bisect by layer.
6. **Label each site free or online**: R1, R2 free; R3 online fused into the epilogue.
7. **Measure spread before and after** at each site's width against the bound; a spread that does not fall is a sign error or missed fold.
8. **Compare fairly** against unrotated and SmoothQuant with paired intervals, three seeds and the across-seed range; label simulated, claim no speed, append a `d2l.compression_row` per configuration.

### What the Section Establishes <a id="rot-closing" name="rot-closing"></a>

An outlier is a property of coordinates: $\mu(x) \in [1,\sqrt d]$, and orthogonal maps preserve rms while mixing the largest entry. Hadamard orders $2^k$ and $12\cdot 2^k$ cover Qwen3-0.6B, 1.7B and 8B, applied by the fast transform in $O(d\log d)$ additions. Random signs $R = HD/\sqrt d$ remove the all-ones adversary; with probability $1-\delta$, $\mu(Rx) \le \sqrt{2\log(2d/\delta)}$ — 45.25 to 4.76 at 2,048 and 78.4 to 4.98 at 6,144 for $\delta = 0.05$. Computational invariance folds norms into readers, rotates readers by $R^\top$ on the right, writers by $R$ on the left, embedding and untied head by $R^\top$. QuaRot's sites are R1 residual (fused), R2 attention value path (fused), R3 MLP product before $W\_2$ (online, SiLU not homogeneous), R4 KV cache (Section 29.6); block formats use group-sized online rotations. On the grid a four-bit scale moves from step 4.7 and 98 percent zeros to step 0.56, 22 percent zeros and 15.9 dB, weights gain less (4.41 to 3.72), and a scalar grid leaves about 0.2546 bits per coordinate to the Gaussian bound. Rotated Qwen3-1.7B: 412.6 to 27.4–28.1 at W4A4, 16.9 to 11.93 at W16A4, A8 unchanged (11.43 to 11.44), 12.71 at W4A8, 12.31 at W6A6, 14.3 with rotation + GPTQ; all simulated.

### Notation for This Section <a id="rot-notation" name="rot-notation"></a>

| symbol | meaning |
|---|---|
| $d$, $f$, $d\_h$ | residual-stream width, MLP width, head width (2,048, 6,144, 128 in Qwen3-1.7B) |
| $H$ | Hadamard matrix of order $d$, $H H^\top = d I\_d$ |
| $D = \mathrm{diag}(\varepsilon)$ | sign diagonal with i.i.d. Rademacher entries |
| $R = H D / \sqrt d$ | random signed Hadamard rotation, orthogonal |
| $\mu(x)$ | coherence ratio $\max\_j \lvert x\_j \rvert / \mathrm{rms}(x)$ |
| $\mu(R)$ | matrix incoherence $\sqrt d \max\_{i,j} \lvert R\_{ij} \rvert$ |
| $\delta$ | failure probability of the concentration bound |
| $R\_1, R\_2, R\_3, R\_4$ | residual, attention-value, MLP, KV-cache rotations |
| $\gamma\_1, \gamma\_2, \gamma\_f$ | RMSNorm scales folded into readers |
| $E$, $W\_h$ | embedding matrix and untied output head |
| $b$ | activation bit width; step $\Delta = 2\Delta\_{\max}/(2^b - 2)$ |
| $\Delta$ | scalar grid step |

### Reading the Section's Claims <a id="rot-reading" name="rot-reading"></a>

**Identities** (orthogonality and fast Hadamard, the concentration steps, invariance with fold order, the shaping gap) are derivations checked on small numbers; **implementation checks** ($HH^\top = dI$, fast transform against dense, orthogonality, logit test, same signs in both copies) are exact to float tolerance; **model claims** are fake-quantization measurements with paired intervals, three seeds and the across-seed range printed; **literature directions** are stated where the measurement agrees with QuaRot, SpinQuant and QuIP/QuIP#. Results not reaching the interval are labelled as such.

### Summary <a id="summary-4" name="summary-4"></a>

- An outlier is a property of coordinates: $\mu(x) \in [1,\sqrt d]$, and an orthogonal map preserves rms while mixing the largest entry; rotation divides the outlier's energy, whereas rescaling moved a channel's range into weights. Hadamard orders $2^k$ and $12\cdot 2^k$ cover Qwen3-0.6B, 1.7B and 8B; `d2l.fast_hadamard` applies it in $O(d\log d)$ additions.
- With $R = HD/\sqrt d$, each coordinate of $Rx$ is a Rademacher sum with variance proxy $1/d$; with probability $1-\delta$, $\mu(Rx) \le \sqrt{2\log(2d/\delta)}$ (45.25 to 4.76 at 2,048; 78.4 to 4.98 at 6,144 at $\delta = 0.05$), removing the fixed all-ones adversary.
- Computational invariance: fold norms first, then readers take $R^\top$ on the right, writers $R$ on the left, embedding and untied head $R^\top$; set norm weights to ones. QuaRot's sites: R1 residual (fused), R2 attention value path (fused), R3 MLP product before $W\_2$ (online, kernel fused with quantization), R4 KV cache (Section 29.6). Block formats use group-sized rotations.
- On the grid a four-bit per-token scale moves from step 4.7 and 98 percent zeros to step 0.56, 22 percent zeros and 15.9 dB; weights gain less (4.41 to 3.72). A scalar grid leaves $\frac{1}{2}\log\_2(\pi e/6) \approx 0.2546$ bits per coordinate to the Gaussian bound; lattices recover part.
- SpinQuant learns rotations on the Stiefel manifold; the across-seed range 27.4 to 28.1 at W4A4 (interval about 0.1) bounds every ordering. Rotated Qwen3-1.7B: 412.6 to 27.4–28.1 at W4A4, 16.9 to 11.93 at W16A4, A8 unchanged (11.43 to 11.44), 12.71 at W4A8, 12.31 at W6A6, 14.3 with rotation + GPTQ; all simulated.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) Folding order and the untied head.** Why must $\gamma$ be folded before the residual rotation? Which parameters become untied, how many entries does the extra tensor have ($V = 151{,}936$, $d = 2{,}048$), and why are rotated head and embedding no longer equal?
1. **(check) Which rotations fuse.** For R1–R4, say whether each is fused or online and which weights absorb it; why cannot the rotation before the down projection be folded into $W\_g$ or $W\_1$?
1. **(derive) The all-ones adversary and random-sign repair.** Show a fixed Sylvester Hadamard sends all-ones to $\mu = \sqrt d$. With $R = HD/\sqrt d$, compute the probability that $\mu(Rx) = \sqrt d$ for all-ones ($2d/2^d$), compare with the bound at $\delta = 2d/2^d$, and work $d = 4$.
1. **(derive) The shaping gap.** Derive $R\_{\text{scalar}}(D) = R(D) + \frac{1}{2}\log\_2(\pi e/6)$ from $R(D) = \frac{1}{2}\log\_2(\sigma^2/D)$ and the high-rate entropy of a uniform scalar quantizer; evaluate it in bits and decibels and explain what a lattice recovers.
1. **(measure) Twenty random rotations on one layer.** On one Qwen3-0.6B `down_proj`, draw twenty signed Hadamard rotations, measure four-bit per-token activation error against seed, predict the coefficient of variation from the concentration bound, and run best and worst seeds on the full model.
1. **(measure) Weights only at three bits per channel.** Quantize W3 per-channel with and without the residual rotation (A16); predict from the row coherence change (4.41 to 3.72) that the gain is small, and report the paired difference.
1. **(open) A learned residual rotation.** On Qwen3-0.6B at W4A4, optimize a Cayley-parametrized residual rotation against the fake-quantized loss, compare with the best of twenty random signed Hadamards, and report perplexity, seed range and GPU-minutes.
1. **(construct) A width without a fast Hadamard order.** Build a block-diagonal rotation of order-512 Hadamard blocks for Qwen3-4B's 2,560 and 9,728, show it is orthogonal, compare its coherence with the $d = 512$ bound (4.46 at $\delta = 0.05$), and say which sites stay free and online.

