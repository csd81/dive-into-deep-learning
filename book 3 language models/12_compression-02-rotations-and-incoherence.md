# Model Compression — Part 2 of 3

Part 2 of 3 of [Model Compression](12_compression.md).

## Rotations and Incoherence <a id="sec_lm_rotations" name="sec_lm_rotations"></a>

In [Activation Outliers and Equivalent Rescaling](12_compression-01-quantization-for-inference.md#sec_lm_outliers) a
per-channel rescaling moved the activation range into the weights and made
eight-bit activations work. At four bits the rescaled model is still far from
the BF16 model: the rescaling moved the difficulty into the weights, but it
left the shape of every activation vector as it was. The opening cell of the
notebook makes the shape visible. It loads Qwen3-1.7B in BF16
(`d2l.load_qwen3`, [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)),
takes one residual-stream vector of width 2,048, and prints its largest entry
divided by its root mean square. The ratio is 44.4 against a ceiling of
$\sqrt{2048} = 45.25$: one channel dominates the vector. The cell then
applies a random sign flip followed by a Hadamard transform, prints the ratio
again, and gets 3.9. The root mean square did not move — 1.31 before, 1.31
after — because an orthogonal map rotates a vector without changing its
length. What changed is where the energy sits.

The questions of this section are why a rotation helps where the rescaling of
[Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) did not, and why the network does not notice
that its residual stream has been rotated at all. The answer to the second is
computational invariance: for any orthogonal matrix $R$, there is a rotated
copy of every weight and of the embedding and head that computes exactly the
same function and reads and writes its residual stream in the coordinates
$x R^\top$. The answer to the first is concentration: a random orthogonal map
sends every vector to one whose largest coordinate is only
$O(\sqrt{\log d})$ times its root mean square, whatever the vector was
before. The closing question is how random the rotation should be, given that
a fixed Hadamard matrix has its own adversarial directions and a learned one
has to be optimized.

### The Coordinate System of an Outlier <a id="rot-why" name="rot-why"></a>

An outlier is a statement about coordinates. Call a vector $x \in
\mathbb{R}^d$ **coherent** when its largest entry is a large multiple of its
root mean square, and **incoherent** when the largest entry is close to the
root mean square. The scalar that measures the property is

$$\mu(x) = \frac{\max\_j \lvert x\_j \rvert}{\mathrm{rms}(x)}, \qquad \mathrm{rms}(x) = \sqrt{\frac{1}{d}\sum\_{j=1}^{d} x\_j^2},$$

and since $\mathrm{rms}(x) = \lVert x \rVert\_2 / \sqrt d$, the same number is
$\mu(x) = \sqrt d \\, \lVert x \rVert\_\infty / \lVert x \rVert\_2$. It runs
from $1$ for a flat vector such as $(1, \dots, 1)$, through about $3.9$ for a
typical draw from a Gaussian, to $\sqrt d$ for a vector with one nonzero
entry. A **channel outlier** of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) is a vector
whose $\mu$ is large because a fixed channel is large in every token; a
**massive activation** is a token whose $\mu$ is large because many channels
rise together. Both are coherent, and both are statements about the basis in
which the vector is written.

An orthogonal matrix $R$ changes the basis without changing the geometry.
From [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops),
$\lVert R x \rVert\_2 = \lVert x \rVert\_2$ and $\langle R x, R y \rangle =
\langle x, y \rangle$ for every pair of vectors: lengths and angles are
preserved, so $\mathrm{rms}(R x) = \mathrm{rms}(x)$ and the denominator of
$\mu$ never moves. Only the numerator can. What the rotation does to the
numerator is to replace each coordinate of $x$ by a linear combination of all
$d$ coordinates, so that no output coordinate can inherit a single large
input alone. Take the extreme case: a residual vector with one entry $a$ and
zeros elsewhere has $\mu = \sqrt d$, and after a normalized Hadamard transform
— whose entries all have magnitude $1/\sqrt d$ — every output coordinate has
magnitude $a/\sqrt d$, so $\mu = 1$. The outlier has not disappeared; its
energy $a^2$ has been divided among $d$ coordinates, and each of them now
carries $a/\sqrt d$, the same magnitude as the root mean square would give it
if the energy were spread evenly.

The contrast with the rescaling identity of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers)
is what the section is built on. A diagonal rescaling $X
\mathrm{diag}(s)^{-1}$ divides each channel by its own number. It reduces a
channel outlier at the site where the scale is applied, but the product of
the activation and weight ranges is unchanged, so the range is still there —
it has been handed to the weight column, where a per-channel weight grid
absorbs it. A rotation is not diagonal and does not hand the range to a
single partner: every weight row and every activation vector is mixed by the
same dense orthogonal map, so the largest entry of either side falls to the
incoherent scale at once. The price is that the map is dense, and a dense map
applied at every token costs arithmetic; the whole design question of the
section is which rotations can be folded into weights offline and which have
to run online. The gain is the subject of the rest of the section.

### Hadamard Matrices and the Fast Transform <a id="rot-hadamard" name="rot-hadamard"></a>

A **Hadamard matrix** of order $d$ is a $d \times d$ matrix with entries
$\pm 1$ whose rows are mutually orthogonal:

$$H H^\top = d I\_d.$$

The normalized matrix $R = H / \sqrt d$ is orthogonal, $R^\top R = I\_d$, and
it is the rotation the notebook uses. Every entry of $R$ has the same
magnitude $1/\sqrt d$, which is the smallest possible largest entry of an
orthogonal matrix of order $d$ (the squared entries sum to $d$ and the rows
have unit norm), so a Hadamard rotation is the most incoherent orthogonal
matrix there is: its incoherence parameter, defined below, is exactly $1$.
Hadamard matrices of orders $1$ and $2$ exist trivially, and for $d \gt 2$ a
Hadamard matrix can exist only when $d$ is a multiple of $4$.

Two constructions cover every width in this section. The **Sylvester**
construction builds order $2^k$ recursively, starting from

$$H\_2 = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \qquad H\_{2n} = \begin{pmatrix} H\_n & H\_n \\ H\_n & -H\_n \end{pmatrix},$$

which is the Kronecker product $H\_{2^k} = H\_2^{\otimes k}$. The second
construction is the **order-12** Hadamard matrix, one fixed $12 \times 12$
array of $\pm 1$ with orthogonal rows (its rows index a Hadamard design on
twelve points; the explicit matrix is in the notebook's `d2l.hadamard`), and
the Kronecker product $H\_{12\cdot 2^k} = H\_{12} \otimes H\_{2^k}$ gives
every order $12\cdot 2^k$. Between them the notebook can build rotations of
order $2^k$ and $12\cdot 2^k$, and every width it needs is one of the two.

The matrix is never formed for a large width. A matrix-vector product with
$H_{2^k}$ is computed by the **fast Walsh–Hadamard transform**, the butterfly
recursion that the Kronecker form suggests. Write a vector of length $2n$ as
two halves $u$ and $v$; then

$$H\_{2n} \begin{pmatrix} u \\ v \end{pmatrix} = \begin{pmatrix} H\_n (u + v) \\ H\_n (u - v) \end{pmatrix}.$$

Applying the recursion from the bottom costs $d/2$ butterflies per stage,
each a sum and a difference, over $\log\_2 d$ stages: $d \log\_2 d$
additions and no multiplications for $H x$, in place, and one pass of
multiplying by $1/\sqrt d$ at the end (the normalization is a single scalar
that can equally be folded into a neighboring scale). The same recursion
applies to $H_{12\cdot 2^k}$: a vector of length $12\cdot 2^k$ is reshaped to
$12 \times 2^k$ (or $2^k \times 12$, the two Kronecker factorizations differ
by an index permutation that `d2l.hadamard` and `d2l.fast_hadamard` agree on
by a test), the $2^k$ transform runs along one axis, the fixed $12 \times 12$
transform along the other, and the total is again $O(d \log d)$. The
smallest case confirms the convention: with
$H\_4 = \begin{pmatrix} 1 & 1 & 1 & 1 \\ 1 & -1 & 1 & -1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & -1 & 1 \end{pmatrix}$,
the transform of $(8, 0, 0, 0)$ is $(8, 8, 8, 8)$ and the normalized transform
$R x$ is $(4, 4, 4, 4)$: each coordinate carries $8/\sqrt 4 = 4$, and the
coherence ratio falls from $\mu(x) = 2$ to $\mu(R x) = 1$.

Not every width is a power of two times one or twelve. The **order table**
records what protects each width of the Qwen3 family:

<a id="tab_lm_rot_orders" name="tab_lm_rot_orders"></a>

| model | residual width $d$ | MLP width $f$ | query and $W\_o$ width | key and value width | Hadamard orders |
|---|---|---|---|---|---|
| Qwen3-0.6B | 1,024 | 3,072 | 2,048 | 1,024 | $2^{10}$, $12 \cdot 2^{8}$, $2^{11}$ |
| Qwen3-1.7B | 2,048 | 6,144 | 2,048 | 1,024 | $2^{11}$, $12 \cdot 2^{9}$, $2^{11}$ |
| Qwen3-4B | 2,560 | 9,728 | 4,096 | 1,024 | $20 \cdot 2^{7}$, $76 \cdot 2^{7}$, $2^{12}$ — base orders 20 and 76 |
| Qwen3-8B | 4,096 | 12,288 | 4,096 | 1,024 | $2^{12}$, $12 \cdot 2^{10}$, $2^{12}$ |

The head width is 128 in every row, which is $2^7$ and admits a Hadamard
rotation of its own. The notebook's two constructions therefore cover Qwen3-0.6B
and Qwen3-1.7B completely, and Qwen3-8B as well; Qwen3-4B's residual and MLP
widths factor as $2560 = 20 \cdot 2^7$ and $9728 = 76 \cdot 2^7$, whose base
orders 20 and 76 are Hadamard orders (the Paley constructions supply both),
but neither is the power of two or twelve times a power of two that
`d2l.hadamard` builds, which is why Qwen3-4B is not used in this section; the
last exercise builds a block rotation for a width whose order the
construction does not cover, and names the general case.

The transform's cost is small enough that it is not the reason to fuse it.
For the 6,144-wide MLP vector, $f \log\_2 f = 6144 \times 12.6 \approx 7.7
\times 10^4$ additions per token per layer, against $2 \times 6144 \times
2048 \approx 2.5 \times 10^7$ multiply-adds in the `down_proj` matrix product
that follows it, a ratio of about three thousandths. As arithmetic the online
Hadamard is free; as a separate kernel that reads the vector from global
memory and writes it back, it is a memory round trip of 12 KB per token per
layer in BF16, which at decode batch one is a measurable fraction of the
layer's bytes. Fusing the transform into the epilogue of the operation that
produces the vector — so that the vector stays in registers and the
quantization scales are computed after the transform — is what makes the
online site affordable, and [Online Rotations and the Kernel](#rot-online)
returns to that kernel.

### Incoherence <a id="rot-incoherence" name="rot-incoherence"></a>

The measure $\mu(x)$ of the opening subsection extends to a matrix. For an
orthogonal $d \times d$ matrix $R$, define its **incoherence**

$$\mu(R) = \sqrt d \\, \max\_{i,j} \lvert R\_{ij} \rvert .$$

Since the $d$ squared entries of a row sum to $1$, the maximum entry is at
least $1/\sqrt d$ and at most $1$, so $\mu(R) \in [1, \sqrt d]$. A normalized
Hadamard matrix has all entries $1/\sqrt d$ and $\mu = 1$; a Haar-random
orthogonal matrix has entries distributed approximately as $\mathcal
N(0, 1/d)$ and $\mu \approx \sqrt{2 \log d}$; a permutation matrix has $\mu =
\sqrt d$. The product of two incoherent matrices is again incoherent at the
scale of the bound below, and the rotation of the previous subsection is a
Hadamard matrix with random signs, which keeps $\mu(R) = 1$ and changes which
vectors are rotated where.

The term comes from QuIP, *2-Bit Quantization of Large Language Models With
Guarantees*, where incoherence processing is the whole mechanism: if both the
weights and the inputs of each layer are rotated into an incoherent basis,
the quantization error of each coordinate is bounded by a function of the
coherence rather than of the largest weight or activation, and a scalar grid
can quantize both sides at very low width. QuIP applies a random orthogonal
matrix (or a random signed Hadamard matrix) to the weights and inputs of each
layer; QuIP# replaces the random rotation with a signed Hadamard transform
and adds lattice codebooks, named here and left to the Further Reading
notebook. The Hadamard choice is what makes the rotation practical: a dense
Haar matrix would cost $O(d^2)$ arithmetic to apply at every token if it had
to run online, while the Hadamard transform costs $O(d \log d)$ and, for the
residual stream, is fused into the weights and costs nothing at all.

Two properties of incoherent vectors will be used constantly. First, the
root mean square of a vector is its scale, and $\mu(x)$ is by construction
scale-free: multiplying $x$ by a constant changes neither numerator nor
denominator. Second, the uniform bound $\mu(x) \le \sqrt d$ holds for every
nonzero vector, with equality exactly when $x$ is supported on one
coordinate; a rotation cannot make $\mu$ larger than $\sqrt d$, and the
interesting statement is how much smaller than $\sqrt d$ it makes it. The
next subsection is about the "how much": first why a fixed Hadamard matrix is
not enough, then the concentration bound for a random one.

### Why Random Signs <a id="rot-random" name="rot-random"></a>

A fixed Hadamard matrix is a deterministic basis, and every deterministic
basis has an adversarial direction: the vector that is the first row of $H$
(up to the scale $1/\sqrt d$). For the Sylvester matrix that row is the
all-ones vector $(1, \dots, 1)$, and the transform sends it to $\sqrt d \\, e\_1$,
the spikiest possible vector, with $\mu$ rising from $1$ to $\sqrt d$. The
all-ones vector is not exotic: it is the direction of a token whose channels
all move together, and a norm without mean subtraction preserves it. A
rotation chosen in advance from the Sylvester family therefore has a built-in
worst case, and the question is whether real activations line up with that
worst case; the right design removes the possibility rather than hoping it is
not hit.

The repair is to multiply by an independent random sign before the fixed
matrix. Let $D = \mathrm{diag}(\varepsilon\_1, \dots, \varepsilon\_d)$ with
$\varepsilon\_j \in \lbrace -1, +1 \rbrace$ independent and uniform, and set

$$R = \frac{1}{\sqrt d} H D .$$

The entries of $R$ are still all $\pm 1/\sqrt d$, so $R$ is still orthogonal
and $\mu(R) = 1$; the product $R^\top R = D H^\top H D / d = D^2 = I$ holds
for every sign draw. What changed is that the special direction of $H$ has
been multiplied by the signs before $H$ sees it: the all-ones vector becomes
a random sign vector $s = D \mathbf{1}$, and $H s / \sqrt d$ is not a spike.
The leading sign flip alone already destroys the fixed adversarial direction
for the all-ones input; multiplying the input by a random sign is equivalent
to flipping the sign of each row of $H$, so the transform's rows are a random
set of sign patterns rather than the fixed Sylvester set, and every fixed
input vector $x$ becomes $D x$, whose components are $x$ with random signs —
a fixed vector of magnitudes turned into a Rademacher series.

Two variants appear in practice and they differ in what the guarantee is
over. In the offline variant, used in this section, the sign vector is drawn
once from a seeded generator and stored (`lm-c11-rot-seeds`), and the same
$R$ is baked into the weights or applied online to every token. For a fixed
input $x$, the bound below holds with probability at least $1 - \delta$ over
the draw of the signs; the data are not adaptive, so the draw is taken before
the data are seen, and a model whose calibration text is fixed gets the bound
with the seed's draw. In the online variant of QuIP, fresh signs are drawn
independently for every vector that is rotated; then the bound holds for each
vector conditional on its value, including a vector chosen by an adversary
who knows the distribution of the signs but not the draw. The notebook's
seeds are of the first kind, and the spread statistics over the calibration
set in [Spread in Practice](#rot-spread-detail) are the check that the draw
was a representative one. Left-multiplying by a second independent sign
diagonal, $D\_1 H D\_2 / \sqrt d$, leaves the bound unchanged because the left
signs only flip output coordinates and the maximum over coordinates is
insensitive to them; the right-hand signs are the ones the derivation uses.

The rest of the mechanism is the sub-Gaussian tail of a signed sum, which the
book has already established. Each coordinate of $R x$ is
$\sum\_j h\_{ij} \varepsilon\_j x\_j / \sqrt d$, a weighted sum of independent
Rademacher signs with fixed weights; by Hoeffding's lemma and
[Eq. 36.9.7](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#eq_mdl-subgaussian)
it is sub-Gaussian with variance proxy $\sum\_j x\_j^2 / d =
\lVert x \rVert\_2^2 / d$, and the maximum of $d$ such coordinates is
$O(\sqrt{\log d})$ times the root mean square. The next subsection makes the
constants and the steps explicit.

### The Concentration Bound <a id="rot-bound" name="rot-bound"></a>

Fix a unit vector $x \in \mathbb{R}^d$, a Hadamard matrix $H$ of order $d$,
and a sign diagonal $D = \mathrm{diag}(\varepsilon\_1, \dots, \varepsilon\_d)$
whose entries are independent and uniformly $\pm 1$, drawn independently of
$x$. Let $R = H D / \sqrt d$ and $y = R x$. The bound is proved in seven
steps.

1. **The rotation is orthogonal and preserves the root mean square.** Since
   $H H^\top = d I$ and $D^\top D = I$, $R^\top R = D H^\top H D / d = D^2 =
   I$. Therefore $\lVert y \rVert\_2 = \lVert x \rVert\_2 = 1$ and
   $\mathrm{rms}(y) = 1/\sqrt d$. The denominator of $\mu(y)$ is fixed before
   any probability is taken.

2. **Each coordinate is a signed sum with equal squared weights.** Write the
   coordinate $y\_i$ as

   $$y\_i = \frac{1}{\sqrt d}\sum\_{j=1}^{d} h\_{ij} \varepsilon\_j x\_j = \sum\_{j=1}^{d} a\_{ij} \varepsilon\_j, \qquad a\_{ij} = \frac{h\_{ij} x\_j}{\sqrt d}.$$

   Because every $h\_{ij}$ is $\pm 1$, the squared weights sum to
   $\sum\_j a\_{ij}^2 = \frac{1}{d}\sum\_j x\_j^2 = \frac{1}{d}$ for every
   $i$. The weights carry the shape of $x$; the signs $\varepsilon\_j$ are
   the only random objects, and they are independent of $x$.

3. **Each coordinate is sub-Gaussian.** A weighted sum of independent
   Rademacher signs with weights $a\_j$ has, by Hoeffding's lemma, variance
   proxy $\sum\_j a\_j^2$; equivalently its moment generating function is
   bounded by that of $\mathcal N(0, \sum\_j a\_j^2)$. With the sum of
   squares equal to $1/d$, the tail of coordinate $i$ is bounded by

   $$P\big(\lvert y\_i \rvert \ge t \\;\big|\\; x\big) \le 2 \exp\\!\left(-\frac{d t^2}{2}\right),$$

   the sub-Gaussian tail of
   [Eq. 36.9.7](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#eq_mdl-subgaussian)
   with variance proxy $\sigma^2 = 1/d$.

4. **The maximum over coordinates.** A union bound over the $d$ coordinates
   gives

   $$P\Big(\max\_i \lvert y\_i \rvert \ge t \\;\Big|\\; x\Big) \le 2d \exp\\!\left(-\frac{d t^2}{2}\right).$$

5. **Invert the tail.** Set the right side equal to $\delta$ and solve for
   $t$: $t = \sqrt{2 \log(2d / \delta) / d}$. With probability at least
   $1 - \delta$ over the sign draw,

   $$\max\_i \lvert y\_i \rvert \le \sqrt{\frac{2 \log(2d / \delta)}{d}}.$$

6. **Divide by the root mean square.** Multiplying by $\sqrt d$ gives the
   coherence ratio

   $$\mu(R x) = \sqrt d \\, \max\_i \lvert y\_i \rvert \le \sqrt{2 \log\\!\left(\frac{2d}{\delta}\right)}$$

   with probability at least $1 - \delta$, against the deterministic ceiling
   $\mu(x) \le \sqrt d$ for a vector without a rotation. For $d = 6{,}144$
   the ceiling is $78.4$ and the bound at $\delta = 0.05$ is $4.98$; for $d =
   2{,}048$ the two numbers are $45.25$ and $4.76$; for $d = 128$, the head
   width, they are $11.31$ and $4.13$.

7. **A finite data set.** The statement is conditional on the vector $x$: for
   each fixed $x$, the inequality holds with probability $1 - \delta$ over
   the signs. If one wants a single sign draw that works for all $N$ tokens
   of a calibration set at once, the union bound adds $\log N$ inside the
   logarithm, replacing $2d / \delta$ by $2dN / \delta$. For $N = 32{,}768$
   tokens and $d = 6{,}144$ the bound becomes
   $\sqrt{2 \log(2 \cdot 6144 \cdot 32768 / 0.05)} = 6.75$; the single-vector
   bound above is the tighter of the two, and the measured spread in
   [Spread in Practice](#rot-spread-detail) is compared with both.

The ratio $\sqrt{2 \log(2d/\delta)}$ grows like $\sqrt{\log d}$, not like
$\sqrt d$. The table records the comparison for the widths the notebook
touches, with the Gaussian reference $\sqrt{2 \log d}$, the value a
coordinate of an i.i.d. Gaussian vector takes as its typical maximum scale:

| width $d$ | worst case $\sqrt d$ | Gaussian scale $\sqrt{2 \log d}$ | bound at $\delta = 0.05$ |
|---|---|---|---|
| 128 (head) | 11.31 | 3.12 | 4.13 |
| 1,024 | 32.00 | 3.72 | 4.61 |
| 2,048 | 45.25 | 3.90 | 4.76 |
| 6,144 | 78.38 | 4.18 | 4.98 |

The Gaussian column is a reference, not an expectation: the expected
maximum of $d$ standard Gaussian coordinates sits slightly below
$\sqrt{2 \log d}$, by the extreme-value correction, which is why the measured
medians of the next subsections lie a little under the column. The gap
between the first and the last columns is the whole claim: a vector that a
fixed coordinate system can place at 45 or 78 times its root mean square is
placed by a random signed Hadamard at under 5, with probability 0.95, and at
about 4 in the typical case.

**The smallest case.** Four points make the two mechanisms visible. With
$H\_4$ as in the Hadamard subsection and $x = (8, 0, 0, 0)$ — a single-channel
outlier, $\mu(x) = 8 / \sqrt{64/4} = 2 = \sqrt d$ — the fixed transform gives
$H\_4 x / 2 = (4, 4, 4, 4)$ and $\mu = 1$. The signs cannot change this:
$D x = \pm x$ because $x$ has only one nonzero coordinate, so $(H\_4 D x) /
2 = \pm (4, 4, 4, 4)$ and $\mu = 1$ with probability one. A single-coordinate
outlier is already spread perfectly by the fixed matrix.

The adversarial input is the other extreme, the flat vector $x = (1, 1, 1,
1)$, which has $\mu(x) = 1$. The fixed transform maps it to $H\_4 x / 2 =
(2, 0, 0, 0)$: $\mu$ jumps from 1 to 2, the ceiling $\sqrt 4$, because the
all-ones vector is the first row of the Sylvester matrix. With the random
signs, $D x = s$ is a uniform sign vector and $R x = H\_4 s / 2$ has entries
that are half the row sums of $s$. Each row sum is $\pm 4$ when $s$ equals
that row up to sign (8 of the 16 sign vectors), giving an entry of $\pm 2$
and $\mu = 2$; for the other 8 sign vectors every row sum is $\pm 2$ and
$\mu = 1$. The ceiling is still 2 in this four-point case, but the input on
which it is attained is no longer fixed: $P(\mu = 2) = 1/2$ instead of one,
and the bound of step 6 at $\delta = 1/2$ gives $\sqrt{2 \log(2 \cdot 4 /
0.5)} = 2.35$, which holds. The deterministic worst case of the fixed basis
has become a tail event of the random one.

### Computational Invariance <a id="rot-invariance" name="rot-invariance"></a>

The reason a rotation can be applied to a trained model at all is that the
residual stream's coordinate system is internal. A network that reads a
vector $x$, computes with it, and adds a function of it back into the stream
does not care whether the stream is stored as $x$ or as $x' = x R^\top$, as
long as every operation that reads or writes the stream is changed to match.
The transform on weights is a small algebra, and it is written here in the
row-vector convention of the chapter, $Y = X W^\top$, so a residual-stream
row $x \in \mathbb{R}^{1 \times d}$ becomes $x' = x R^\top$, the row form of
the column rotation $R x$.

**Step 1: the RMSNorm without mean subtraction commutes with an orthogonal
map once its scale is removed.** [Section 11.1](17_chapter_transformers-01-the-transformer-block.md#sec_transformer-block)
writes the normalization as

$$\mathrm{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\lVert x \rVert\_2^2 + \epsilon}},$$

componentwise multiplication by the learned vector $\gamma \in
\mathbb{R}^d$ and $\epsilon \gt 0$ the constant inside the square root. For
an orthogonal $R$, $\lVert x R^\top \rVert\_2 = \lVert x \rVert\_2$, so the
denominator of $\mathrm{RMSNorm}(x R^\top)$ equals the denominator of
$\mathrm{RMSNorm}(x)$. The numerator is $\gamma \odot (x R^\top)$, while
the rotated version of the unnormalized output would be $\gamma \odot x$
times $R^\top$ only if $\gamma$ commuted with $R$, which it does not in
general. That is the one obstruction, and the next step removes it. Note
what the denominator does *not* need: there is no mean to subtract, so the
all-ones direction plays no special role. A LayerNorm subtracts the mean,
and an orthogonal map does not preserve the all-ones direction; it is the
mean-free form of the norm that makes the residual stream's basis free.

**Step 2: fold $\gamma$ into the following linear, then forget it.** Let $W$
be any linear that reads the residual stream through the norm, so that its
output is

$$y = \mathrm{RMSNorm}(x)\\, W^\top = \frac{1}{\mathrm{rms}(x)}\\, x\\, \mathrm{diag}(\gamma)\\, W^\top = \frac{1}{\mathrm{rms}(x)}\\, x \tilde W^\top, \qquad \tilde W = W \mathrm{diag}(\gamma).$$

Right-multiplying $W$ by the diagonal scales input column $j$ by $\gamma\_j$
and removes $\gamma$ from the norm. The order is forced: fold first, then
rotate. If the rotation were done first, the scale would be $\gamma$ in the
rotated basis, and the equivalent per-channel vector would be $R
\mathrm{diag}(\gamma) R^\top$ applied to $x'$ — a dense matrix, no longer
the diagonal per-channel multiply the RMSNorm kernel performs, and it would
have to be paid at every token. After the fold the norm is a pure scalar
$\mathrm{rms}(x)$, the kernel keeps a vector of ones as its weight, and the
following linear carries the scale in its columns. In the book's model the
fold applies to `norm1` with the three readers $W\_q, W\_k, W\_v$,
to `norm2` with the two readers $W\_g, W\_1$, and to the final norm with the
output head.

**Step 3: rotate the readers.** A **reader** of the residual stream is any
linear, norm, or head whose input is a residual-stream vector. For a reader
$W \in \mathbb{R}^{m \times d}$, after the fold,

$$y = \frac{1}{\mathrm{rms}(x)} x \tilde W^\top = \frac{1}{\mathrm{rms}(x)} x' \tilde W'^\top \qquad \text{with} \qquad \tilde W' = \tilde W R^\top,$$

because $x' (\tilde W R^\top)^\top = x R^\top R \tilde W^\top = x
\tilde W^\top$. The reader's weights are multiplied on the right by $R^\top$;
its input columns are expressed in rotated coordinates. Every token's output
is unchanged. The readers of the residual stream in one Qwen3 block are
$W\_q$, $W\_k$, $W\_v$ (through `norm1`), $W\_g$, $W\_1$ (through `norm2`),
and the output head; the embedding is the writer that starts the stream.

**Step 4: rotate the writers.** A **writer** of the residual stream is a
linear whose output is added back into the stream, such as $W\_o$ after
attention or $W\_2$ after the MLP. If the writer's output contribution in
the original coordinates is $u W^\top$, the same contribution in rotated
coordinates has to be $u W^\top R^\top = u (R W)^\top$, so

$$W' = R W .$$

The writer's weights are multiplied on the left by $R$: its output rows are
expressed in rotated coordinates. The residual addition $x' \leftarrow x' +
u (W')^\top$ then matches the rotated version of $x \leftarrow x + u W^\top$
term by term. Attention itself is unchanged by this step: the queries, keys
and values are computed in head space from the rotated readers, the scores
$q^\top k$ and the softmax are scalars and weights over tokens, and the
weighted sum of values before $W\_o$ is linear in the values in a way that
does not involve the residual basis.

**Step 5: the embedding and the head.** Token $t$'s embedding row $e\_t$ is
the stream's initial value, so it is a writer at the very start: $E' = E
R^\top$. The output head reads the final residual stream through the final
norm: after folding $\gamma\_f$ it is a reader and takes $W\_h' = W\_h
\mathrm{diag}(\gamma\_f) R^\top$. If the checkpoint ties the output layer to
the embedding — Qwen3-0.6B and Qwen3-1.7B do
([Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)) — the
tie is broken by the fold, not by the rotation: the embedding is $E R^\top$
while the head is $E \mathrm{diag}(\gamma\_f) R^\top$, and these are equal
only if every entry of $\gamma\_f$ is one. The model is therefore untied
first, one extra tensor of shape $V \times d$ is held for the head ($151{,}936
\times 2{,}048 \approx 3.11 \times 10^8$ entries for Qwen3-1.7B, 0.62 GB in
BF16), and the untied head is folded and rotated as a separate reader. The
extra tensor is a cost of the procedure that the notebook reports: the
rotated model has one more matrix than the tied original, and the head and
embedding stay in 16 bits as [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference)
recommends, so a rotated checkpoint is slightly larger than its unrotated
twin at the same body width.

**Step 6: everything between the readers and the writers is untouched.**
The SwiGLU nonlinearity is applied coordinatewise to the outputs of $W\_g$
and $W\_1$; with the readers rotated, those outputs are the original ones,
so SiLU and the product see the original intermediate vector. QK-norm and
RoPE act in head space, on the outputs of $W\_q$ and $W\_k$, before any
value mixing; the residual rotation does not enter head space and leaves
them as they were. The softmax, the causal mask, and the residual additions
are unchanged. What this step says is that the residual rotation requires no
change to any nonlinearity, only to the linears that touch the residual
stream and to the two norms' scales that were folded into them.

**Step 7: the function is unchanged.** Composing steps 1 to 6, every block's
computation on $x'$ produces the rotated version of what the block produced
on $x$, induction from the embedding to the head gives the same logits, and
the rotated model computes the same function as the original. The argument
used only $R^\top R = I$: $R$ can be a signed Hadamard, a dense Haar matrix,
a product of block Hadamards, or a matrix learned on the Stiefel manifold.
The sum of the transforms is recorded in one table:

<a id="tab_lm_rot_params" name="tab_lm_rot_params"></a>

| parameter | role | transform under the residual rotation $R$ |
|---|---|---|
| `embed_tokens` | writer (start of stream) | $E \leftarrow E R^\top$ |
| `W_q`, `W_k`, `W_v` | readers through `norm1` | $W \leftarrow W \mathrm{diag}(\gamma\_1) R^\top$ |
| `W_o` | writer after attention | $W\_o \leftarrow R W\_o$ |
| `W_g`, `W_1` | readers through `norm2` | $W \leftarrow W \mathrm{diag}(\gamma\_2) R^\top$ |
| `W_2` | writer after the MLP | $W\_2 \leftarrow R W\_2$ |
| `lm_head` (untied) | reader through the final norm | $W\_h \leftarrow W\_h \mathrm{diag}(\gamma\_f) R^\top$ |

The two block norms' weights $\gamma\_1, \gamma\_2$ are set to ones after the
fold, as is the final norm's $\gamma\_f$; the checkpoint's copy of each
scale lives in the columns of the reader it was folded into. The formula for
$W\_o$ and $W\_2$ is the left multiplication; a common mistake is to
right-multiply them like the readers, which mixes the output features instead
of the input features and produces plausible but wrong logits.

### The Four Rotation Sites <a id="rot-sites" name="rot-sites"></a>

The invariance of the previous subsection is one of four that QuaRot uses,
and the paper's contribution is to place a rotation at every site where the
dataflow is linear apart from the residual stream itself. The four sites are
distinct in dimension, in what they commute with, and in whether they can be
fused into weights. The figure `fig_lm_rot_sites` draws the residual stream
with the four sites marked: the embedding and the head at the two ends, the
writers and readers of each block, the folded $\gamma$ of each norm, and the
online transform in front of $W\_2$. The table is the map of the section:

<a id="tab_lm_rot_sites" name="tab_lm_rot_sites"></a>

| site | rotation | dimension | where it sits | applied | cost at inference |
|---|---|---|---|---|---|
| residual stream (R1) | $R\_1$ | $d$ (2,048) | stream coordinates of every block | fused into embedding, head and block linears offline | free |
| inside attention (R2) | $R\_2$ | $d\_h$ per head (128) | value vectors between $W\_v$ and $W\_o$ | fused into $W\_v$ rows and $W\_o$ columns offline | free |
| inside the MLP (R3) | $R\_3$ | $f$ (6,144) | SwiGLU product before $W\_2$ | online Hadamard; inverse fused into $W\_2$ | $O(f \log f)$ per token, fused into the quantizer epilogue |
| KV cache (R4) | $R\_4$ | $d\_h$ per head (128) | keys after RoPE | online per token | online kernel; [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization) |

**The residual site (R1).** The rotation of the previous subsection: the
stream is stored in rotated coordinates, every reader takes $W R\_1^\top$
after folding its norm's $\gamma$, every writer takes $R\_1 W$, the embedding
takes $E R\_1^\top$, and the untied head takes $W\_h \mathrm{diag}(\gamma\_f)
R\_1^\top$. It is the largest rotation, order $d = 2{,}048$ for Qwen3-1.7B
and $12 \cdot 2^k$ or $2^k$ for every width in the order table, and it is
the one that moves a channel outlier in the activation vector across all
$d$ coordinates. It costs nothing at inference because it is applied to
weights: the model stores rotated matrices of the original shapes, the
matrix products are the same shapes and kinds, and no per-token arithmetic
was added. "Free" means this and only this — the fusion is done once and the
quantizers see the rotated weights. The activation the quantizer sees is
also already rotated, because the residual stream it reads was written in
rotated coordinates by the writers.

**The attention site (R2).** Inside one attention head the computation is
$q = x W\_q^\top$, $k = x W\_k^\top$, $v = x W\_v^\top$, scores $q k^\top /
\sqrt{d\_h}$, softmax over the causal prefix, a weighted sum of the value
rows, and the output projection $W\_o$. Choose an orthogonal $R\_2$ of the
head width $d\_h = 128$ (the notebook uses one $R\_2$ shared by all heads,
which keeps one sign vector and one 128-point transform) and rotate every
value vector by it: $v' = v R\_2^\top$. The softmax weights are scalars, so
the weighted sum of the rotated values is the rotated weighted sum, and the
context $c$ becomes $c' = c \\,\mathrm{blkdiag}(R\_2^\top, \dots, R\_2^\top)$,
one block per query head. The inverse rotation is folded into the input
columns of $W\_o$, one block per head: $W\_o \leftarrow R\_1 W\_o
\\,\mathrm{blkdiag}(R\_2^\top, \dots)$. On the value side, $W\_v$'s output rows
for each key–value head are multiplied on the left by $R\_2$:
$W\_v \leftarrow \mathrm{blkdiag}(R\_2, \dots) W\_v \mathrm{diag}(\gamma\_1)
R\_1^\top$. Under grouped-query attention the value vector of a key–value
head is shared by the query heads of its group; rotating it once per key–value
head and de-rotating the matching slice of each query head's $W\_o$ columns
by the same $R\_2^\top$ keeps the identity for every query head, which is why
one shared $R\_2$ is the natural choice. The rotation is free at inference
because both copies are fused into weights; queries and keys are not rotated
at this site, so QK-norm and RoPE are untouched.

**The MLP site (R3).** The SwiGLU block computes $u = \mathrm{silu}(x W\_g^\top)
\odot (x W\_1^\top)$ at width $f = 6{,}144$ and passes $u$ to the down
projection $W\_2$. Choose an orthogonal $R\_3$ of order $f$ and rotate $u$
immediately after the product: $u' = u R\_3^\top$, with the inverse folded
into $W\_2$'s input columns, $W\_2 \leftarrow R\_1 W\_2 R\_3^\top$. Unlike
R1 and R2, this rotation cannot be folded into the linears on the input side
of the nonlinearity. One might try to rotate the pre-activations instead, by
$W\_g \leftarrow R\_3 W\_g$ and $W\_1 \leftarrow R\_3 W\_1$ on the left, but
then the product would be $\mathrm{silu}(R\_3 u) \odot (R\_3 v)$ in column
form, which is not $R\_3(\mathrm{silu}(u) \odot v) = u R\_3^\top$: an
elementwise nonlinearity does not commute with a dense rotation, and SiLU is
not homogeneous, the same
obstruction that the fusion table of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) meets
at the `down` row. So the product's output is rotated online by
`d2l.OnlineHadamard` before $W\_2$, and only $W\_2$ carries a fused copy of
$R\_3^\top$. The dimension is the largest of the four ($6{,}144$ for
Qwen3-1.7B), and the vector is the one whose pre-rotation outliers are the
most severe, since the product of two rectified, sparsely large vectors is
spiky; the transformer's middle is where the 4-bit grid loses the most, and
R3 is what addresses it.

**The KV-cache site (R4).** Keys are produced before RoPE and RoPE multiplies
pairs of coordinates by a rotation whose angle depends on position. A general
orthogonal rotation of the head space does not commute with RoPE, so a key
rotation has to be applied after RoPE, token by token, and the rotated key is
what enters the KV cache: the cache stores keys in rotated coordinates and
the queries are rotated by the matching transform at the same time. This is
an online site with its own kernel, and it targets the cache's outliers at
long context; it is named here for completeness and is the subject of
[Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization), where
the KV cache is compressed. The values of the cache need no separate R4
treatment at this site because the value rotation $R\_2$ already covers the
value path at the attention site.

The notebook's full-rotation arm applies R1, R2 and R3. R4 touches the KV
cache, not the prefill activations this section's perplexity evaluates, and
it is left to the inference chapter. The three arms of the notebook isolate
the sites: no rotation; R1 alone; R1, R2 and R3 together, at three sign
seeds. For the model's 28 blocks the residual rotations are folded into the
seven linears of each block plus the embedding and the two norms; the
attention rotations into $W\_v$ and $W\_o$; the MLP rotations into $W\_2$
with the online transform in front of it. The next subsection is about the
one kernel that cannot be a weight edit.

### Online Rotations and the Kernel <a id="rot-online" name="rot-online"></a>

A fused rotation changes a stored matrix and nothing else; an online rotation
has to run on every token. The one the notebook's arms use is
`d2l.OnlineHadamard`, a module that applies the normalized signed Hadamard
transform to the last dimension of its input, with the same sign vector as
the fused copy in $W\_2$, and hands the result to the next linear. On a
correctness-first implementation this is three lines: `d2l.fast_hadamard(u)`
times the stored sign vector and the normalization. On a deployed
implementation it is a kernel fused into the epilogue of the preceding
operation — after the SiLU product and before the quantization of the
activation and the matrix product with $W\_2$ — so that the vector is
transformed in registers (or shared memory) and the per-token quantization
scale is computed on the transformed vector without a second read of global
memory.

The arithmetic is not the reason to fuse; memory traffic is. For one token
of one block at $f = 6{,}144$ the butterfly transform is $f \log\_2 f
\approx 7.7 \times 10^4$ additions, against $2 \cdot 6{,}144 \cdot 2{,}048
\approx 2.5 \times 10^7$ multiply-adds in the `down_proj` that follows, as
the Hadamard subsection noted. A separate unfused kernel would read the
6,144-element vector (12 KB in BF16) and write it back (12 KB) per token per
layer, 24 KB of traffic for 28 layers, about 0.67 MB per token; at decode
batch one the `down_proj` weights alone are $6{,}144 \times 2{,}048 \times 2$
bytes $\approx 25$ MB in BF16, so the unfused transform adds a few percent
of the layer's bytes, and at batch one the layer is bandwidth-bound enough
for a few percent to matter. Fused, the transform reads nothing extra: the
producer already holds the product vector, and the epilogue produces the
rotated, quantized vector. The notebook's measurement of the fused path is
a correctness and traffic statement in simulation; the kernel's speed is
[Section 29.1](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s kind of
measurement, not this section's.

**Group-sized rotations and block formats.** The block-scaled formats of
[Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) — MXFP4 with a scale per 32 elements and NVFP4
with a scale per 16 — give a scale to each contiguous group of $g = 16$ or
$32$ input channels. A full-width $R\_3$ of order 6,144 mixes every
coordinate with every other, so after it the scale of a group is shared by
coordinates that each depend on the whole row, and the kernel cannot compute
the first group's scale until the whole transform has finished; the
per-block epilogue fusion is lost and the transform has to materialize a
6,144-wide row before the first block scale can be taken. The alternative is
a **group-sized rotation**: a block-diagonal orthogonal matrix whose blocks
are signed Hadamard matrices of order $g$ (16 or 32, both powers of two), so
each block transform and its scale are computed together inside the block
and the epilogue stays fused. The price is less mixing. A block of order $g$
spreads a dominant entry over its $g$ coordinates and lowers the block's
range by $\sqrt g$: a block whose entries are $(a, 0, \dots, 0)$ before the
transform has all entries of magnitude $a/\sqrt g$ after it, so its step
shrinks by $\sqrt g$ and its other entries gain $\log\_2 \sqrt g$ bits of
resolution, where a full-width transform of order 6,144 would lower the
row's coherence ratio to the typical 3.7. The block rotation does nothing
for a row already incoherent inside every block, and a coherent channel is
spread only inside the block it sits in; on the other hand each block's
scale sees only its own $g$ entries, and the transform and the scale
computation stay in one epilogue. The residual and weight-side rotations R1
stay full-width, because they are fused into weights offline and there is no
kernel to fuse; the group-sized choice is for the online R3 (and R4) in
front of a block-scaled format. The group size also has to divide the width:
2,048 is $64$ blocks of 32, 6,144 is $192$ blocks of 32 or $384$ blocks of
16, and 12,288 is $384$ blocks of 32, so both formats fit every width here.

Finally, the seed discipline. The notebook stores the sign vectors of R1, R2
and R3 for each seed as `lm-c11-rot-seeds`, and the fused copy in every
weight and the online copy in `d2l.OnlineHadamard` read the same entry. A
mismatch between the two copies is a sign error in one block, which the
exactness test of the next subsection catches before any quantization; a
sign vector drawn fresh per token, as in QuIP's online variant, would need a
kernel that draws and applies the signs per row and is not used here.

### What the Rotation Does to the Grid <a id="rot-grids" name="rot-grids"></a>

A scalar grid sees two numbers: the width $b$ and the range $[-\Delta\_{\max},
\Delta\_{\max}]$ it is stretched over, with step $\Delta = 2
\Delta\_{\max}/(2^b - 2)$ for the signed $b$-bit symmetric grid whose levels
run from $-(2^{b-1} - 1)$ to $+(2^{b-1} - 1)$ (fifteen levels at four bits). With a
per-token dynamic activation scale, $\Delta\_{\max}$ is the largest entry of
the token's vector, so the step is proportional to the coherence ratio
$\mu(x)$ of that vector and the rounding error of a typical coordinate is
proportional to $\mu(x)$ times the root mean square. A coherent vector spends
its grid on the one channel that dominates and starves the rest; an
incoherent vector spends it evenly. The arithmetic is worth doing on the
opening cell's numbers.

Take a token vector at four bits with $\mu = 33$, the unrotated case, and
root mean square $1$. Its range is $\pm 33$, the step is $2 \cdot 33 / 14 =
4.7$, and every coordinate with magnitude below $2.36$ — which for a roughly
Gaussian body is 98 percent of the coordinates — rounds to zero. The grid
has fifteen levels and the vector uses three of them. After the rotation the
same token has $\mu = 3.9$, the step is $2 \cdot 3.9 / 14 = 0.56$, the
half-step is $0.28$, and the fraction of coordinates rounded to zero is 22
percent; the quantization noise has variance $\Delta^2 / 12 \approx 0.026$
of the squared root mean square, a signal-to-noise ratio of about 15.9 dB.
The rotation changed no entry's energy and made the difference between a
grid that cannot represent the vector and a grid that represents it at four
bits. The figure `fig_lm_rot_bits` draws the arms of
[The Arms and the Protocol](#rot-arms) against the activation width for the
unrotated, rescaled and rotated models at 16-bit and 4-bit weights.

**Which side gains.** Activations are where the coherence lives in a trained
language model, and the survey of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) found the
outliers at every site that reads the residual stream or the SwiGLU product.
Weights gain much less, for two reasons. A trained weight matrix's rows are
already close to isotropic — the per-row coherence of a Qwen3-1.7B weight
matrix has a median of about 4.4 before any rotation, not 33 — so the typical
row has little range to recover. And a rotation of the input side of a
weight matrix, $W \leftarrow W R^\top$, is an orthogonal mixing of its
columns that preserves the singular values of $W$ (the spectrum of $W^\top
W$ is unchanged by $R^\top$) and preserves the norm of every row pattern
only up to the mixing; it can lower the largest entry of a particular row
from 4.4 to about 3.7 times its root mean square, which is a real but small
change against a 4-bit grid. The section's claim, stated as the direction
and measured in the arms below, is that the activations gain the large part
of the rotation's benefit and the weight-only arms gain the small part. It is
also why the weight-side test in the exercises is at three bits
per-channel: at four bits the gain is near the noise floor, and three bits
per-channel is the coarse grid where a small change in shape can show.

**Clipping and the fixed threshold.** Once a vector is incoherent, its
largest coordinate is predictable — about $3.5$ to $4.2$ times its root mean
square for widths in the thousands — and a quantizer can clip the range at a
fixed multiple of the root mean square instead of at the observed maximum,
without the token-by-token variation of the absmax rule. QuIP# and the
block-format quantizers of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) use such rules because
an incoherent vector's max is stable; on a coherent vector the same fixed
threshold would cut off the outlier that carries much of the energy, and the
clip would be the error. For the section's arms the activation quantizer is
per-token absmax at the stated bit width, the same `d2l.SimQuantLinear` of
[Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) as the rescaled baseline, so that the
comparison isolates the rotation and not a change of range rule.

**Group sizes.** A weight grid with groups of $g$ consecutive input channels
sets one scale per group from the largest scaled weight in that group. The
rotation $W \leftarrow W R^\top$ with a full-width $R$ mixes all input
channels into every rotated channel, so every group's scale is set by a
mixture of the whole row; that is good for the grid, because a group no
longer contains one unrotated outlier column, and it is what
[Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq)'s groups 128 and 32 already do without the
rotation. For the activation side, the online R3 of the MLP site has to
respect the group layout of the format the quantizer targets, as the
previous subsection explained; the arms here quantize activations per token,
where the whole row is one group and a full-width rotation is the natural
choice.

### Rate, Distortion and the Lattice Gap <a id="rot-rate" name="rot-rate"></a>

The rotation fixes the shape of a vector relative to the coordinate axes, and
a scalar grid is the crudest way to encode the resulting incoherent
coordinates. It is worth asking how much a scalar grid leaves on the table
against the information-theoretic limit, because the answer is a fixed
number of bits per coordinate, independent of the rotation. The question is
the rate–distortion problem of
[Rate–Distortion](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-rate-distortion):
a source with variance $\sigma^2$ is reconstructed with mean squared error
$D$, and the rate–distortion function is

$$R(D) = \frac{1}{2}\log\_2 \frac{\sigma^2}{D} \quad \text{bits per sample}$$

for a Gaussian source. An entropy-coded uniform scalar quantizer with step
$\Delta$ has distortion $D = \Delta^2/12$ at high rate (the rounding error is
uniform on $[-\Delta/2, \Delta/2]$), and its output entropy is approximately
the differential entropy of the source minus $\log\_2 \Delta$. For a Gaussian
source, $h(X) = \frac{1}{2}\log\_2(2\pi e \sigma^2)$, so

$$R\_{\text{scalar}}(D) = \frac{1}{2}\log\_2(2\pi e \sigma^2) - \log\_2 \sqrt{12 D} = \frac{1}{2}\log\_2\frac{\sigma^2}{D} + \frac{1}{2}\log\_2 \frac{\pi e}{6},$$

and the gap is

$$\frac{1}{2}\log\_2 \frac{\pi e}{6} \approx \frac{1}{2}\log\_2 1.4233 \approx 0.2546 \text{ bits per coordinate}.$$

The number is the **shaping gap** of scalar quantization: a scalar grid needs
about 0.25 bits per coordinate more than the rate–distortion bound, or
equivalently its distortion at a fixed rate is a factor $10^{1.53/10} =
1.423$ — about 1.53 dB — above the bound. The bound is attained in the limit
by a vector quantizer whose cells are spherical rather than cubic, and a
lattice quantizer recovers part of the gap at finite dimension: the $E\_8$
lattice in eight dimensions recovers about 0.11 bits per coordinate and the
Leech lattice in twenty-four about 0.17, with the full 0.25 reached only as
the dimension grows (the exercise derives the gap from the two rate
expressions and checks these numbers). The rate-distortion calculation is
about the *shape* of the cells; it assumes the source has no outliers in its
coordinates. The rotation of this section fixes that separate problem, and
the two levers multiply: a rotated source quantized by a lattice codebook is
what QuIP# does, and the lattice codebooks and the `d2l.kmeans_vq` export
live in the chapter's Further Reading notebook rather than here.

### Learned Rotations <a id="rot-learned" name="rot-learned"></a>

The rotation so far is random: a Hadamard matrix with a drawn sign vector.
The invariance of [Computational Invariance](#rot-invariance) holds for any
orthogonal $R$, so nothing forces the choice to be random. SpinQuant makes
the rotation a parameter and learns it. Its one-difference relative to the
random signed Hadamard is that $R$ is chosen by gradient descent on the
fake-quantized loss instead of by a draw: the four sites of
[The Four Rotation Sites](#rot-sites) keep their places and their fusion,
the model's function with quantization turned off is unchanged for any
orthogonal $R$ (the exactness test of the next subsection is again the
oracle), and the only question is which orthogonal matrix gives the
quantized model the lowest loss.

The optimization lives on the **Stiefel manifold** $\mathrm{St}(d, d) =
\lbrace R : R^\top R = I \rbrace$, the set of orthogonal matrices. One
smooth parametrization of a neighborhood of the identity is the **Cayley
transform**: for a skew-symmetric matrix $A$ ($A^\top = -A$),

$$R(A) = (I + A)(I - A)^{-1}.$$

Since $I + A$ and $I - A$ commute (both are polynomials in $A$), $R(A)^\top
R(A) = (I + A)^{-1}(I - A)(I + A)(I - A)^{-1} = I$, so every skew-symmetric
$A$ gives an orthogonal matrix, the map is smooth, and an optimizer can take
ordinary Adam steps on the $d(d-1)/2$ free entries of $A$ with no constraint
to project; $A = 0$ is the identity. SpinQuant's implementation alternates
such gradient steps with the retraction back to the manifold, and the
book's toy `d2l.learn_rotation` uses the Cayley parametrization for 200
steps on one layer: the layer's output on calibration tokens is compared
between the BF16 layer and the fake-quantized rotated layer, the loss is the
mean squared error of the outputs (or the KL divergence of the softmaxed
logits when the layer is the final one), and the rotation is updated while
the layer's weights stay frozen. The toy is one layer and one rotation; the
full learned model of SpinQuant optimizes all four rotations with the whole
model's task loss, which is why the full version is the open exercise.

Why learn instead of draw? Because the variance across random draws is real.
A random signed Hadamard is one sample from a distribution over orthogonal
matrices, and its coherence on a given data set fluctuates; the
concentration bound is a statement about the worst vector for a typical draw,
not about every draw. The full-model arms of this section use three seeds
and their WikiText-2 perplexities at W4A4 span 27.4 to 28.1, a range of 0.7
on a base of about 28, while the paired interval over windows is about 0.1
(see [The Arms and the Protocol](#rot-arms)). A difference between two
methods that is smaller than 0.7 is therefore not claimed from a single seed;
and a rotation *trained* on the calibration data could in principle reach
the low end of the range or below it on every seed. The twenty-seed
layer-level experiment in the exercises measures the coefficient of
variation of the layer-output error against the seed and compares it with
what the concentration argument predicts, as the bridge between the
across-seed spread seen at model level and the derivation. In the notebook
itself the learned rotation stays the 200-step one-layer toy; the claims
that survive noise rest on the random rotations, and the learned result is
reported as direction with the compute it cost.

### The Exactness Test <a id="rot-exactness" name="rot-exactness"></a>

Before any quantized perplexity is computed, `d2l.rotate_gpt` must pass the
invariance test with quantization turned off: the rotated model's logits on
a few held-out sequences must equal the unrotated model's logits to floating
tolerance, for every seed the notebook uses and for both the tied and the
untied head. In float64 the tolerance is $10^{-10}$ on the maximum absolute
logit difference (the two models are the same function with a different
order of floating-point additions, so the difference is rounding); in BF16
the tolerance is the BF16 rounding of the same logits, about $10^{-2}$
relative. The test is run for every sign seed before the seed's arm, because
a sign vector is part of the model's definition, and a seed that fails the
test is not a quantization result.

The check is the oracle for a list of edits that are easy to forget, and
forgetting any one of them gives a model whose perplexity stays in a
plausible range — 11.4 becomes 40 or 80, not NaN — so that a perplexity
number alone would not announce the mistake. The list is the table of
[Computational Invariance](#rot-invariance) plus the internal sites: the
embedding rotated as a writer; the head untied, folded with the final norm's
$\gamma\_f$, and rotated as a reader; every $W\_q, W\_k, W\_v$ and $W\_g,
W\_1$ rotated as a reader after its norm's $\gamma$ is folded; every $W\_o$
and $W\_2$ rotated as a writer, on the left; the norms' weights set to ones
after folding; the attention rotation $R\_2$ applied to $W\_v$'s rows per
key–value head and its inverse $R\_2^\top$ to the matching columns of
$W\_o$; and the MLP rotation $R\_3$ folded into $W\_2$'s columns with the
online copy in front of $W\_2$ reading the same sign vector. A rotation
applied to a writer on the wrong side, or an attention rotation applied to
$W\_o$'s rows instead of its columns, passes the shape check and fails the
logit check.

When the logit check fails, the cell bisects by layer with the matcher of
[Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint): it
compares per-layer hidden states of the rotated model against the rotated
hidden states of the unrotated model (the unrotated states multiplied by
the appropriate rotation on the right), layer by layer, and prints the first
layer and the parameter name whose mismatch exceeds tolerance. The matcher
is the same parameter-name map that
[Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint) uses to
lay the book's `d2l.GPT` names over the Hugging Face file, so the name it
prints is the name of the tensor a reader would edit. A failure at the
embedding or head points to the untied head or the final-norm fold; a
failure after the first attention block points to $W\_o$, $R\_2$, or the
order of the $R\_1^\top$; a failure after the first MLP points to $R\_3$
or $W\_2$.

### Spread in Practice <a id="rot-spread-detail" name="rot-spread-detail"></a>

The concentration bound says what a random signed Hadamard does to one
vector with probability $1 - \delta$; the notebook measures what it does to
the model. The committed table `lm-c11-rot-spread-qwen3-1p7b` records, for
each site of each of the 28 blocks and each linear that reads the residual
stream, the coherence ratio $\mu$ of the input vector before and after the
rotations, as a median and a maximum over 16 calibration sequences (32,768
tokens); for the attention-output site the vector is one head's context of
width $d\_h = 128$, because $R\_2$ rotates within a head, so its ratio is
taken per head and medians are over tokens and heads:

<a id="tab_lm_rot_spread" name="tab_lm_rot_spread"></a>

| site (width) | rotation | $\mu$ before, median | $\mu$ before, max | $\mu$ after, median | $\mu$ after, max | bound, $\delta = 0.05$ |
|---|---|---|---|---|---|---|
| `qkv` input (2,048) | R1 | 9.8 | 27.4 | 3.4 | 4.4 | 4.76 |
| `gate`, `up` input (2,048) | R1 | 10.1 | 28.6 | 3.4 | 4.4 | 4.76 |
| `o` input (128 per head) | R2 | 10.6 | 31.2 | 3.1 | 4.0 | 4.13 |
| `down` input (6,144) | R3 | 16.3 | 41.7 | 3.7 | 4.6 | 4.98 |
| weight rows (6,144) | R1 on inputs | 4.41 | 9.8 | 3.72 | 6.6 | — |

The figure `fig_lm_rot_spread` draws the opening vector's coordinates
sorted by magnitude before and after the transform, with the $\sqrt d$ and
$\sqrt{\log d}$ levels marked. The rows tell the story the section promised.
The `down` site, the SwiGLU
product, is the most coherent input in the model: its median ratio is 16.3
and its maximum 41.7, a little more than half the worst case $\sqrt{6144} =
78.4$, and that is why the MLP rotation matters most. The residual-stream
inputs at `qkv` and `gate`/`up` are the next, with medians near 10; the
attention context is about the same once measured per head. After the
rotations every site has a median between 3.1 and 3.7 and a maximum between
4.0 and 4.6, and every maximum is below the single-vector bound of step 6:
4.4 against 4.76 for width 2,048, 4.0 against 4.13 for 128, 4.6 against
4.98 for 6,144. The maximum over 32,768 tokens is the quantity the union
bound of step 7 covers, and its bound (6.75 for the `down` site) is looser
than the per-vector bound; the measured maxima sit below both. The median
sits a little under the Gaussian scale column of the bound's table (3.90
for 2,048 and 4.18 for 6,144), consistent with the extreme-value correction
for the typical draw of a vector that is not purely Gaussian.

The weight row is the contrast that the grid subsection predicted. Its
median ratio moves from 4.41 to 3.72, a change of 16 percent where the
activations move by a factor of three to five; the largest weight-row ratio
after rotation, 6.6, is above the Gaussian scale because a few rows of the
`down_proj` matrix still carry a heavy tail of trained weights, and those
gains are in the group scales rather than in the token's dynamic range. The
opening cell's residual-stream vector, 44.4 before and 3.9 after, is an
unusually coherent token at the top of the `qkv` distribution; it is the one
the section started with.

### The Notebook and Its Claims <a id="rot-notebook" name="rot-notebook"></a>

The notebook asks how much of the four-bit activation loss a rotation
recovers, and how much of the result depends on which rotation. It runs
Qwen3-1.7B through the book's `d2l.GPT` module tree (`d2l.load_qwen3`,
[Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)), the
tree with Qwen3's wider heads, QK-norm and tied head; the widths 2,048 and
6,144 admit the Hadamard orders, as [the order table](#rot-hadamard)
records. Qwen3-0.6B is used for the exactness checks and the layer-level
seed experiment, where the smaller model makes twenty seeds affordable. The
calibration array is `lm-c11-calib-fineweb-128x2048` of
[Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference) with seed 0; evaluation is
WikiText-2 test in non-overlapping 2,048-token windows with `d2l.window_nll`,
and the task suite is `d2l.EvalSuite(['arc_challenge', 'hellaswag',
'arc_easy', 'piqa'], n=500, seed=0)`, with a held-out FineWeb-Edu slice as
the second corpus. Calibration and evaluation never overlap.

The notebook proceeds in the order the section's argument did.

1. **The question cell.** Load Qwen3-1.7B, take a residual-stream vector at
   the input of the first block, and print $\mu$ before and after
   `d2l.random_hadamard` with seed 0: 44.4 and 3.9, with the root mean square
   unchanged at 1.31. The cell is the hook of the section; it uses no
   quantization and no calibration.
2. **Exactness first.** `d2l.rotate_gpt` with quantization off must
   reproduce the logits of the unrotated model to float tolerance for every
   seed, on Qwen3-0.6B for the tied and untied head and on Qwen3-1.7B for
   each arm's seed. The tolerance and the bisection on failure are
   [The Exactness Test](#rot-exactness)'s. No quantization cell runs until
   this cell passes.
3. **The spread statistics.** On 16 calibration sequences, record the
   coherence ratio of every reading site before and after the rotation and
   write `lm-c11-rot-spread-qwen3-1p7b`; the table of
   [Spread in Practice](#rot-spread-detail) is the summary.
4. **The arms.** Run `d2l.SimQuantLinear` of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers)
   with weights at 16 or 4 bits (4 bits at group 128, the
   [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq) layout) and activations per token at 8, 6 or
   4 bits; the methods are no rotation, SmoothQuant at $\alpha = 0.5$, the
   residual rotation $R\_1$ only, $R\_1 + R\_2 + R\_3$ at seeds 0, 1 and 2, a
   dense Haar-random residual rotation, and rotation followed by
   `d2l.gptq_quantize` at W4 for one seed if the time budget allows. The
   arms and their numbers are [The Arms and the Protocol](#rot-arms).
5. **The learned-rotation toy.** `d2l.learn_rotation` runs 200 Cayley steps
   on one layer of Qwen3-0.6B and prints the layer-output error before and
   after learning beside the mean and spread over random seeds. It is the
   bridge to SpinQuant and stays a one-layer result.
6. **The claims that survive noise.** At W4A4 the rotated model's
   perplexity is below the unrotated model's by more than both the paired
   interval and the across-seed range; most of the gain comes from the
   residual and down-projection rotations, stated as direction and measured;
   and A8 is unchanged by the rotation within the interval. A small model may
   remain well above BF16 at W4A4 even after rotation; that is reported as
   the result, with W4A8 and W6A6 as the practical points.
7. **The reused pieces and additions.** The reused pieces are
   `d2l.fake_quant`, `d2l.pack_int4`, `d2l.effective_bits`,
   `d2l.replace_linears`, `d2l.window_nll`, `d2l.calib_tokens` and
   `d2l.compression_row` from [Section 28.1](12_compression-01-quantization-for-inference.md#sec_lm_quant_inference),
   `d2l.SimQuantLinear` and `d2l.apply_smoothing` from
   [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers), `d2l.gptq_quantize` from
   [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq), `d2l.load_qwen3` from
   [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint) and
   `d2l.paired_bootstrap` and `d2l.EvalSuite` from
   [Section 18.5](02_pretrained.md#sec_lm_eval_suites). The
   additions are `d2l.hadamard`, `d2l.fast_hadamard`,
   `d2l.random_hadamard`, `d2l.max_rms`, `d2l.OnlineHadamard`,
   `d2l.rotate_gpt` and `d2l.learn_rotation`. The artifacts are the
   committed sign vectors `lm-c11-rot-seeds`, the per-site spread table
   `lm-c11-rot-spread-qwen3-1p7b`, the layer-level seed table
   `lm-c11-rot-layer-seeds-qwen3-0p6b`, and one `d2l.compression_row` per
   configuration appended to `data/compression_report.jsonl`, labelled
   **simulated (fake quantization)**.

The implementation checks are separate from the model claims.
`d2l.hadamard(d)` satisfies $H H^\top = d I$ for every order it builds, and
`d2l.fast_hadamard` applied to random vectors matches the dense product
`d2l.hadamard(d) @ x` to float tolerance for both the power-of-two and the
order-12 constructions; `d2l.random_hadamard` returns an orthogonal matrix,
$R^\top R = I$ to float tolerance, for every seed; `d2l.rotate_gpt` passes
the logit check with quantization off; the online `d2l.OnlineHadamard`
uses the same sign vector as the copy fused into $W\_2$, checked by comparing
the two rotations on a random vector; and the rotated weights of every arm
are rebuilt before quantization by applying the table of
[Computational Invariance](#rot-invariance) to a pristine copy, so an arm
never starts from a previously rotated model. The optional comparison against
the QuaRot or SpinQuant reference implementation is behind a try/except that
marks the row `n/a` when the package is absent; their code is not vendored,
and their licences are checked before any vendoring.

<!-- Figure slot: fig_lm_rot_spread: one vector before and after a random Hadamard: coordinates sorted by magnitude, with the sqrt(d) and sqrt(log d) levels. -->
<!-- Figure slot: fig_lm_rot_sites: the residual stream with the four rotation sites, writers and readers marked, gamma folded. -->
<!-- Figure slot: fig_lm_rot_bits: perplexity against activation bits for unrotated, rescaled and rotated at W16 and W4. -->

### The Arms and the Protocol <a id="rot-arms" name="rot-arms"></a>

The arms hold the model, the calibration, the evaluation and the weight grid
fixed and vary the rotation and the activation width. Each activation is
per-token absmax at the stated bits, the same quantizer as the rescaled
baseline of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers); a 4-bit weight arm uses group
128 with a scale and a zero (4.25 effective bits), as
[Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq); a 16-bit arm leaves the weights in BF16. The
table is the seed-0 draw with the rotation seeds as stated; the rightmost
column is the WikiText-2 test perplexity at 2,048-token windows:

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

Every perplexity is paired over the same non-overlapping 2,048-token
WikiText-2 test windows, with `d2l.paired_bootstrap` for the interval and
the half-width printed beside every table, as in
[Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq). The rotation seeds 0, 1 and 2 are three sign
draws of the same three-site recipe; the Haar arm replaces the Hadamard
residual rotation by a dense Haar-random orthogonal matrix (the $Q$ of a QR
factorization of a Gaussian matrix) and keeps the attention and MLP
rotations at seed 0. The arms are all simulated (fake quantization): the
forward pass dequantizes the rotated weights and runs in BF16, so the
perplexities are the rotated checkpoints' qualities and no speed is claimed
from any row.

The claims that survive the noise are the ones [The Notebook and Its
Claims](#rot-notebook) listed. At W4A4 the rotated model is below the
unrotated model by an interval far outside anything the draws produce (27.4
to 28.1 against 412.6), and the rotation recovers most of the activation
loss at W16A4 as well (16.9 to 11.93 against BF16's 11.42). The ordering of
the rotation arms is the second: at W16A4, where the weights are 16 bits and
only the activations carry the loss, the rotation closes 5.0 of the 5.5
perplexity points between unrotated A4 and BF16; at W4A4, where the 4-bit
weights add the loss that [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq) measured (12.55
against 11.42 at W4A16), the remaining gap to BF16 is a small model's
width-limited gap and is reported as such. The across-seed range, 27.4 to
28.1, is about seven times the paired half-width of roughly 0.1; no ordering
between two rotations is claimed unless it exceeds the range. For that
reason the attention site's contribution is reported as direction only: a
diagnostic arm with R1 and R3 but no R2 lands at 27.6, inside the seed
range of the full recipe, while R1 alone at 59.8 shows that the residual
rotation is the enabling step and the MLP's R3 supplies the larger part of
the rest; the per-site spread table of
[Spread in Practice](#rot-spread-detail) agrees, with the `down` input the
most coherent site before rotation. The Haar residual rotation, 28.0,
sits inside the Hadamard seeds' range: the choice among dense orthogonal
residual rotations is not resolved by this measurement, and the Hadamard's
advantage is its $O(d \log d)$ transform for the online sites, not its
concentration on the fused site. A8 is unchanged within the interval: 11.43
without and 11.44 with the rotation at W16A8, a difference of 0.01. The
rotation followed by GPTQ, 14.3, is below the simulation-only rotation,
27.4, by a wide interval, and above the W4A16 GPTQ baseline, 12.55, as
expected when the activation grid is added; it is one seed and one draw, so
the ordering against the other rotation arms is stated with that caveat.

The budget is about seventeen simulated evaluations of the model: the
rotated and unrotated W4A4 rows with their seed repetitions, the W16
activation rows and the W4A8 and W6A6 rows; the BF16 base and the W4A16 GPTQ
row are reused from [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq). If the run exceeds the
time budget, the W16A8 and W16A6 rows are
evaluated on 80 windows rather than the full test set and the reduction is
stated beside the table; the W4A4 arms, which decide the claims, keep the
full windows.

### Worked Cases: A 2,048-Wide Vector and a Head <a id="rot-worked" name="rot-worked"></a>

**A residual vector with one outlier.** Let $x \in \mathbb{R}^{2048}$ have one
channel equal to 48 and the other 2,047 entries drawn from a unit Gaussian.
The squared norm is about $48^2 + 2047 = 4{,}351$, the root mean square is
$\sqrt{4351/2048} = 1.458$, and the coherence ratio is $48 / 1.458 = 32.9$.
After the normalized signed Hadamard, each coordinate is
$\frac{1}{\sqrt{2048}}\sum\_j \pm x\_j$: the outlier contributes a fixed
$\pm 48 / 45.25 = \pm 1.06$ to every coordinate (its sign flips with the
coordinate's row of $H$ and the drawn sign of channel 0, so the magnitude is
the same everywhere), and the Gaussian body contributes an approximately
$N(0, 2047/2048)$ term of unit scale. The transformed coordinates are
therefore a unit Gaussian shifted by $\pm 1.06$, and their largest magnitude
is about $1.06 + 3.4 = 4.5$; the root mean square is still 1.458, so $\mu$
falls from 32.9 to $4.5 / 1.458 = 3.1$. The outlier's energy, 2,304 of the
4,351, is now spread over 2,048 coordinates, about 1.1 per coordinate
against the body's 1.0 — which is exactly the statement that the transformed
vector is close to a Gaussian of the same norm.

**A head vector.** The attention context is rotated per head at width
$d\_h = 128$. Take one head's context with one entry equal to 12 and 127
unit-Gaussian entries: the root mean square is $\sqrt{(144 + 127)/128} =
1.455$, the ratio before is $12 / 1.455 = 8.25$, and after the 128-point
signed Hadamard the outlier contributes $\pm 12 / 11.31 = \pm 1.06$ to every
coordinate and the body contributes unit-scale noise, giving a largest entry
of roughly $1.06 + 2.5 = 3.6$ and $\mu \approx 3.6 / 1.455 = 2.5$, against
the bound 4.13 at $\delta = 0.05$. The two cases are the same arithmetic at
different width; the head width's smaller bound is the price of the shorter
mix — a 128-point transform averages 128 entries, not 2,048.

**The opening vector.** The vector of the notebook's first cell has one
dominant channel at $\mu = 44.4$, close to the ceiling $\sqrt{2048} = 45.25$:
its largest entry is 58.1 with root mean square 1.31. After the transform
the largest entry is 5.11, the root mean square is still 1.31, and $\mu =
3.9$.

**The cost of the online rotation.** One block of Qwen3-1.7B applies R3 once
per token to a 6,144-wide product: $6{,}144 \log\_2 6{,}144 \approx 7.7
\times 10^4$ additions against $2 \cdot 6{,}144 \cdot 2{,}048 \approx 2.5
\times 10^7$ multiply-adds in the `down_proj` that follows. The fused copy
in $W\_2$ adds no arithmetic; the online copy's cost is its 24 KB per token
per layer of memory traffic if unfused, and nothing but the additions if
fused into the epilogue.

### Production Settings: What Implementations Do <a id="rot-defaults" name="rot-defaults"></a>

The notebook's recipe is one point in a small space of settings that the
reference implementations choose differently. The entries below are read as
text from the published code and configuration files on the date the
notebook prints, without downloading weights, in the manner of
[Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq)'s production table.

**QuaRot** fixes the four sites of [The Four Rotation Sites](#rot-sites) and
uses a randomized Hadamard transform at each: the residual rotation fused
offline, the attention-site rotation fused into the value and output
projections, the MLP-site rotation applied online after the SwiGLU product
with a fused Hadamard kernel, and the key-cache rotation after RoPE. Its
quantizer is GPTQ at four bits on the rotated weights, with the activation
grid per token at the same width; the head and the embedding stay at higher
precision, and the rotation is applied before GPTQ so the reconstruction
sweep sees the incoherent weights. **SpinQuant** keeps the four sites but
learns the rotations: R1 and R2 (and R3, R4) are optimized with the
Cayley-parametrized Stiefel steps of [Learned Rotations](#rot-learned) on
the calibration loss, then GPTQ runs on the rotated weights; the reported
gain over QuaRot is an improvement in the W4A4 and W4A8 settings, with the
learned rotations replacing the random draws. **torchao** carries the
rotation transforms and kernels that consume rotated checkpoints; its
configuration API changes between releases, so the notebook pins the
version and gates every library row with a try/except that marks the row
`n/a`. For the block formats of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat), MXFP4's group
of 32 and NVFP4's group of 16, the online rotation is the group-sized
rotation of [Online Rotations and the Kernel](#rot-online), since the
full-width transform would break the per-block epilogue; the residual
rotation remains full-width in every implementation because it is fused.

Three differences from the notebook's arms are worth naming. The reference
implementations quantize the rotated weights with GPTQ as the default,
where this section's main W4A4 arms use round-to-nearest to isolate the
rotation's effect and reserve rotation plus GPTQ for one row. They rotate
all four sites; this section's arms apply R1, R2 and R3 and leave the key
cache to [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization).
And the released configurations are for larger models than Qwen3-1.7B,
where the same W4A4 recipe is closer to the BF16 model; the small model's
persistent gap at W4A4 is a property of the model's size in this section's
measurement, not evidence against the rotation.

### Related Methods and Contrasts <a id="rot-relations" name="rot-relations"></a>

The section's method sits beside the two post-training methods of the
chapter and a family of relatives, and each relative changes one thing.

**Rescaling** of [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers) is the diagonal relative.
The identity $X W^\top = (X \mathrm{diag}(s)^{-1})(W \mathrm{diag}(s))^\top$
moves a per-channel range from the activations into weight columns, where a
per-channel or per-group grid absorbs it. A rotation is a dense orthogonal
map applied to both sides of every linear; it does not move the range, it
divides the energy of an outlier across all coordinates. The two compose:
a rescaling can be applied before a rotation (SmoothQuant's scales are
absorbed into the rotated weights) and the notebook's SmoothQuant arm is the
rescaled baseline against which the rotation's W4A4 number is read.
Rotation subsumes the channel-outlier part of the rescaling's job but not
its per-token part: a massive activation is a token whose norm is large,
which the per-token activation scale already handles.

**GPTQ** of [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq) acts on the rotated weights when
the rotation is applied first. The layer's Hessian in rotated coordinates
is $R H R^\top$, the same spectrum as $H$ because $R$ is orthogonal, so the
compensation's conditioning and damping analysis is unchanged; what changes
is which coordinates the grid sees and how the layer's inputs distribute
over them. Rotation plus GPTQ is the shipped combination (the `rotation +
GPTQ W4` arm), and the two methods address different errors: the rotation
makes the grid represent the activations, and GPTQ chooses the grid points
to minimize the layer's reconstruction loss in the rotated coordinates.

**QuIP and QuIP#** are the incoherence-processing relatives named in the
Incoherence subsection. QuIP introduced the random orthogonal / Hadamard
incoherence processing with a proof that quantization error depends on the
coherence, and quantized to two bits with a coordinate-descent step; QuIP#
keeps the Hadamard incoherence but replaces the scalar codebook with an
$E\_8$ lattice codebook, the rate-distortion lever of
[Rate, Distortion and the Lattice Gap](#rot-rate), and lives in the Further
Reading notebook.

**Quantization-aware training** of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) changes the
weights through the simulated quantizer; a learned rotation changes only the
basis, a constrained parameter on the Stiefel manifold, and leaves the
weights' function untouched. The two compose — a trained model can be
rotated and quantized, or trained with both the rotation and the quantizer
in the loop — and the learned-rotation toy is the piece of SpinQuant that
sits closest to QAT.

**Pruning** of [Section 28.6](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning) uses the same SparseGPT sweep
as [Section 28.3](12_compression-01-quantization-for-inference.md#sec_lm_gptq) with a zero grid; rotating the weights makes
them incoherent for the pruning mask the same way, but the mask's patterns
and the speed claims are a separate subject and are not measured here.

**The KV cache** of [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization)
is the fourth site's home: the key-cache rotation after RoPE is an online
rotation at the same head width as R2, and the cache's quantization
measurements belong there.

### Limits of the Evidence <a id="rot-limits" name="rot-limits"></a>

The evidence is one model family, one evaluation and one kind of simulation.
The model is Qwen3-1.7B through the book's module tree; the primary metric is
WikiText-2 test perplexity at 2,048-token windows with the four-task suite
and a held-out FineWeb-Edu slice as checks. The rotation's gain depends on
where a family places its outliers and how coherent its activation vectors
are; the spread table of [Spread in Practice](#rot-spread-detail) is
Qwen3-1.7B's, and another family would need its own table before the arm
ordering could be assumed. The quality is the rotated checkpoint's quality
evaluated through fake quantization in the book's forward pass: no speed is
claimed here, the fused rotations add no arithmetic but the online rotation
needs a kernel, and the kernel's timing belongs to
[Section 29.1](13_inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder). The three
seeds are three draws of the signs; the across-seed range 0.7 exceeds the
paired interval and is the reason no ordering between rotations is claimed
below it. The Haar arm is one seed, the learned rotation is one layer for
200 steps, and the practical A4 rows live on a 1.7B model where the
remaining gap to BF16 is large; whether the same recipe closes the gap on a
larger model is the T2-sized extension named in the open questions, not a
result here. The attention site's contribution is inside the seed spread and
is stated as direction only. The key-cache rotation R4 and the block-scaled
formats of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) are named with their sites but not
measured in this section's tables.

### Open Questions <a id="rot-open" name="rot-open"></a>

**Larger models and the residual gap.** The W4A4 rotated model stays at 27.4
against BF16's 11.42 on Qwen3-1.7B, while the published QuaRot and SpinQuant
results are for models several times larger and come closer to BF16 at the
same width. The open measurement is the same arm table on Qwen3-8B, whose
4,096 and 12,288 widths admit the Hadamard orders, and a test of whether the
gap at a fixed width shrinks with scale as the scaling-law literature
reports.

**A full-model learned rotation.** SpinQuant's gain over a random Hadamard
comes from optimizing all four rotations against the model's loss; this
section's toy learns one layer's rotation. Whether a learned residual
rotation on Qwen3-0.6B beats the best of twenty random Hadamards at W4A4 by
more than the across-seed range, and what the optimization costs in
GPU-minutes, is the open exercise of [Learned Rotations](#rot-learned).

**Block formats and group-sized rotations.** The interaction between the
online rotation and the block-scaled formats of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat)
— MXFP4 at group 32 and NVFP4 at group 16 — is argued here from the group
layout and the epilogue fusion, not measured; whether a group-sized rotation
recovers the full-width gain at those formats' effective bits is a
measurement for the QAT section's arms.

**Widths without a fast Hadamard order.** Qwen3-4B's 2,560 and 9,728 are
excluded because their base orders 20 and 76 are not built by
`d2l.hadamard`. A block-diagonal rotation over a divisor (the last exercise)
works for any width; whether the loss of mixing from the block structure is
paid back in quality, and whether a Paley construction for the base orders
recovers it, are open.

**Rotations and sparse experts.** In a mixture-of-experts layer each expert's
width is smaller than the dense model's and the router's inputs are read by
many experts at once; whether one residual rotation suffices for the routed
experts, and whether each expert's intermediate width admits an efficient
online rotation, is the MoE question the chapter's other sections also face.

**Rotation with pruning.** The reconstruction sweep of
[Section 28.6](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_pruning) prefers incoherent weights the same way the
quantizer does; whether a residual rotation before the SparseGPT sweep
improves the pruned mask at a fixed sparsity, and how the mask composes
with the rotated basis, is not settled here.

### A Checklist for a Rotated Quantization Run <a id="rot-checklist" name="rot-checklist"></a>

1. **List every width** that will be rotated — the residual width $d$, the
   MLP width $f$, the head width $d\_h$, the query and value widths — and
   check each against the Hadamard orders $2^k$ and $12 \cdot 2^k$. For a
   width outside them, build a block-diagonal rotation over a divisor and
   record the block size; do not silently pad.
2. **Draw and commit the sign seeds.** Store each site's sign vector
   (`lm-c11-rot-seeds`), use the same vector in the fused weights and in
   the online `d2l.OnlineHadamard`, and report the seed beside every arm.
3. **Untie the head and fold the norms.** Untie `lm_head` from the
   embedding if the checkpoint ties them; fold $\gamma\_1$ into
   $W\_q, W\_k, W\_v$, $\gamma\_2$ into $W\_g, W\_1$ and $\gamma\_f$ into the
   head; set the norm weights to ones. Fold before rotating.
4. **Apply the transform table.** Readers take $W R\_1^\top$; writers
   $W\_o$ and $W\_2$ take $R\_1 W$ on the left; the embedding takes
   $E R\_1^\top$; the attention rotation goes into $W\_v$'s rows per
   key–value head and $W\_o$'s matching columns; the MLP rotation goes into
   $W\_2$'s columns with the online copy in front of $W\_2$.
5. **Run the exactness test first.** With quantization off, float64 logits of
   the rotated and unrotated models agree to $10^{-10}$ for every seed and
   for both the tied and untied head; on failure, bisect by layer with the
   matcher of [Section 18.2](02_pretrained.md#sec_lm_d2l_checkpoint)
   and fix the name it prints before computing any perplexity.
6. **Label each site free or online.** R1 and R2 are fused into weights and
   cost nothing; R3 runs online and is fused into the quantizer's epilogue;
   do not describe an online site as free, and do not time a fused site as
   if it were.
7. **Measure the spread before and after** at each site's own width, against
   the bound $\sqrt{2 \log(2d/\delta)}$ at the site's width, and commit the
   table; a spread that does not fall is a sign error or a missed fold.
8. **Quantize and compare fairly.** Activations per token at the stated bits,
   weights at the chapter's grid; compare rotated against unrotated and
   against SmoothQuant with paired intervals over the same windows, three
   rotation seeds and the across-seed range printed; claim an ordering only
   above both.
9. **Label the result simulated**, claim no speed from the fake-quantized
   path, append one `d2l.compression_row` per configuration to
   `data/compression_report.jsonl`, and name the online kernel's timing as
   the inference chapter's measurement.

### What the Section Establishes <a id="rot-closing" name="rot-closing"></a>

An outlier is a property of coordinates: the coherence ratio $\mu(x) = \max\_j
\lvert x\_j \rvert / \mathrm{rms}(x)$ lies between 1 and $\sqrt d$, and an
orthogonal map preserves the root mean square while mixing every coordinate
of the numerator. A normalized Hadamard matrix has entries $\pm 1/\sqrt d$
and $\mu = 1$; orders $2^k$ (Sylvester) and $12 \cdot 2^k$ (order 12 times
Sylvester) cover the widths of Qwen3-0.6B, 1.7B and 8B, and the fast
Walsh–Hadamard transform applies the matrix in $O(d \log d)$ additions with
no multiplication. Multiplying by a random sign diagonal $D$, $R = H D /
\sqrt d$, removes the fixed matrix's adversarial all-ones direction; the
signed sum in each coordinate is sub-Gaussian with variance proxy $1/d$, and
with probability at least $1 - \delta$ the coherence ratio falls from a
ceiling of $\sqrt d$ to $\sqrt{2 \log(2d/\delta)}$ — from 45.25 to 4.76 at
width 2,048 and from 78.4 to 4.98 at width 6,144 at $\delta = 0.05$.

Computational invariance says the rotated model computes the same function:
fold each RMSNorm's $\gamma$ into the readers that follow it, multiply every
reader by $R^\top$ on the right and every writer by $R$ on the left, rotate
the embedding as a writer and the untied head as a reader, and set the
norms' weights to ones. QuaRot places rotations at four sites: the residual
stream (fused, free), the attention value path per head (fused into $W\_v$
and $W\_o$, free), the MLP product before the down projection (online,
because SiLU does not pass a rotation through, with its inverse folded into
$W\_2$ and its kernel fused into the quantizer's epilogue), and the KV cache
after RoPE (online, [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization)).
For the block formats of [Section 28.5](12_compression-03-quantization-aware-training-and-native-low-bit-formats.md#sec_lm_qat) the online rotation is
group-sized to keep the per-block epilogue. On the grid, a four-bit per-token
scale moves from a step of 4.7 root mean squares with 98 percent of
coordinates rounded to zero to a step of 0.56 with 22 percent rounded to
zero and 15.9 dB of signal-to-noise; weights, already near-Gaussian, gain
less. A scalar grid leaves the rate-distortion bound of a Gaussian source
by $\frac{1}{2}\log\_2(\pi e/6) \approx 0.25$ bits per coordinate, which
lattices partly recover. Learning the rotation on the Stiefel manifold is
SpinQuant's one difference, motivated by the across-seed spread of 0.7 at
W4A4. The notebook's rotated Qwen3-1.7B moves from 412.6 to 27.4–28.1 at
W4A4, from 16.9 to 11.93 at W16A4, leaves A8 unchanged (11.43 to 11.44), and
reaches 12.71 at W4A8 and 12.31 at W6A6; all are simulated results and no
speed is claimed.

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

The section makes four kinds of statements, and they carry different
warrant. The **identities** — that a normalized Hadamard matrix is
orthogonal and its fast transform equals the dense product, the seven steps
of the concentration bound and its values at $\delta = 0.05$, the two
smallest cases, the invariance of the network under reader and writer
rotations with the fold in the stated order, and the scalar shaping gap
$\frac{1}{2}\log\_2(\pi e/6)$ — are derivations, and the hand cases check
them on numbers small enough to recompute. The **implementation checks** —
$H H^\top = d I$ for every order, the fast transform against the dense
product, orthogonality of `d2l.random_hadamard`, the float64 logit test of
`d2l.rotate_gpt` for every seed, and the same sign vector in the fused and
online copies — are exact to float tolerance and fail loudly. The **model
claims** — the perplexities and the spread maxima of the tables — are
measured through simulated (fake) quantization on Qwen3-1.7B with paired
intervals over 2,048-token WikiText-2 windows, three rotation seeds and the
across-seed range printed beside every ordering; they are labelled simulated
and no speed is claimed from them. The **directions from the literature** —
that the residual and down-projection rotations carry most of the gain, that
weights gain less than activations, that A8 is unchanged, and that a small
model stays above BF16 at W4A4 — are stated where the section's measurement
agrees with the citation (QuaRot for the sites and the W4A4 setting,
SpinQuant for the learned-rotation gain, QuIP and QuIP# for incoherence and
lattice codebooks); the magnitudes are the notebook's, not the papers'.
Where the section reports a result that does not reach the interval (the
attention site's contribution inside the seed spread) or a practice item
outside its measurements (the online kernel's timing, the KV-cache site),
it says so.

### Summary <a id="summary-4" name="summary-4"></a>

- An outlier is a property of coordinates: the coherence ratio
  $\mu(x) = \max\_j \lvert x\_j \rvert / \mathrm{rms}(x)$ lies in
  $[1, \sqrt d]$, and an orthogonal map leaves $\mathrm{rms}(x)$ unchanged
  while mixing every coordinate of the numerator. [Section 28.2](12_compression-01-quantization-for-inference.md#sec_lm_outliers)'s
  rescaling moves a channel's range into the weights; a rotation divides
  the outlier's energy over all coordinates.
- A Hadamard matrix has entries $\pm 1$ and $H H^\top = d I$; the Sylvester
  construction gives order $2^k$, the order-12 matrix gives $12 \cdot 2^k$,
  and `d2l.fast_hadamard` applies it in $O(d \log d)$ additions. Qwen3-0.6B,
  1.7B and 8B widths are admissible; Qwen3-4B's 2,560 and 9,728 need base
  orders 20 and 76 and are excluded here.
- With $R = H D / \sqrt d$ and random signs $D$, each coordinate of $R x$ is
  a Rademacher sum with variance proxy $1/d$; with probability at least
  $1 - \delta$, $\mu(R x) \le \sqrt{2 \log(2d/\delta)}$, against the
  unrotated ceiling $\sqrt d$: 45.25 to 4.76 at 2,048 and 78.4 to 4.98 at
  6,144 for $\delta = 0.05$. A fixed Hadamard has the all-ones direction as
  its worst case; the random signs remove it.
- Computational invariance: fold each RMSNorm's $\gamma$ into the readers
  after it, then multiply readers on the right by $R^\top$, writers on the
  left by $R$, the embedding by $R^\top$, and the untied head (after folding
  $\gamma\_f$) by $R^\top$; set the norms' weights to ones. The function is
  unchanged for every orthogonal $R$, and a tied head must be untied first
  because the fold separates the head from the embedding.
- The four sites of QuaRot: R1, the residual stream, fused and free; R2, the
  attention value path per head, fused into $W\_v$'s rows and $W\_o$'s
  columns, free; R3, the MLP product before the down projection, online
  because SiLU does not commute with a rotation, its inverse folded into
  $W\_2$ and its kernel fused into the quantizer epilogue; R4, the KV cache
  after RoPE, online and left to [Section 29.6](13_inference-03-kv-cache-quantization.md#sec_lm_kv_quantization).
  Block formats use group-sized rotations to keep per-block scale fusion.
- On the grid, a per-token four-bit absmax scale moves from a step of 4.7
  root mean squares and 98 percent zeros to 0.56 and 22 percent zeros
  (15.9 dB) at the opening vector's ratios 33 and 3.9; weights gain less
  (median row ratio 4.41 to 3.72). A scalar grid leaves
  $\frac{1}{2}\log\_2(\pi e/6) \approx 0.2546$ bits per coordinate to the
  Gaussian rate-distortion bound; lattice codebooks recover part of it and
  live in the Further Reading notebook.
- SpinQuant learns the rotations on the Stiefel manifold with a Cayley
  parametrization against the fake-quantized loss; the notebook's toy is one
  layer for 200 steps. The across-seed range of 27.4 to 28.1 at W4A4
  (interval about 0.1) motivates learning and bounds every rotation
  ordering.
- The notebook's rotated Qwen3-1.7B moves from 412.6 to 27.4–28.1 at W4A4,
  from 16.9 to 11.93 at W16A4, leaves W16A8 unchanged (11.43 to 11.44), and
  reaches 12.71 at W4A8 and 12.31 at W6A6; rotation plus GPTQ W4 gives 14.3.
  A small model may remain well above BF16 at W4A4 even after rotation; that
  is reported as the result, and all perplexities are simulated, with no
  speed claimed.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **(check) Folding order and the untied head.** Explain why the RMSNorm
   scale $\gamma$ must be folded into the following linear before the
   residual rotation, and what would go wrong if the rotation came first.
   Say which parameters become untied when the final norm's scale is folded
   into the head, how many entries the extra tensor has for Qwen3-1.7B
   ($V = 151{,}936$, $d = 2{,}048$), and why the rotated head and rotated
   embedding are no longer equal.
1. **(check) Which rotations fuse.** For each of R1, R2, R3 and R4, say
   whether it is fused into weights offline or runs online, which weights it
   fuses into, and why the rotation before the down projection cannot be
   folded into $W\_g$ or $W\_1$ (the SiLU product is not linear in any
   weight).
1. **(derive) The all-ones adversary and the random-sign repair.** Show that
   under a fixed Sylvester Hadamard $H$ the all-ones vector attains
   $\mu(H x / \sqrt d) = \sqrt d$. With $R = H D / \sqrt d$ and uniform
   signs, compute the probability that $\mu(R x) = \sqrt d$ for the
   all-ones input (a sign vector that equals a row of $H$ up to sign, so
   $2d / 2^d$), compare it with the bound
   $\sqrt{2 \log(2d/\delta)}$ at $\delta = 2d / 2^d$, and work the case
   $d = 4$ exactly.
1. **(derive) The shaping gap of a scalar grid.** From
   $R(D) = \frac{1}{2}\log\_2(\sigma^2/D)$ for a Gaussian source and the
   high-rate entropy of a uniform scalar quantizer with step $\Delta$,
   derive $R\_{\text{scalar}}(D) = R(D) + \frac{1}{2}\log\_2(\pi e/6)$,
   evaluate the gap in bits and in decibels, and explain what a lattice
   quantizer recovers (the $E\_8$ and Leech numbers are quoted in the text;
   derive the sphere-bound limit).
1. **(measure) Twenty random rotations on one layer.** Take one
   `down_proj` layer of Qwen3-0.6B, draw twenty signed Hadamard rotations,
   and measure the layer-output relative error with four-bit per-token
   activations against the seed. Predict the coefficient of variation from
   the concentration bound and compare it with the measured one; then run
   the best and worst seed on the full model and report their perplexities
   against the across-seed range of the three-seed arms.
1. **(measure) Weights only at three bits per channel.** Quantize weights
   only at W3 per channel with and without the residual rotation (A16
   activations), predict from the weight-row coherence change (4.41 to 3.72)
   that the gain is small against the activation-side gain, and report the
   measured perplexity difference with the paired interval.
1. **(open) A learned residual rotation.** On Qwen3-0.6B at W4A4, optimize a
   Cayley-parametrized residual rotation against the fake-quantized loss
   with `d2l.learn_rotation`'s recipe, compare with the best of twenty
   random signed Hadamard rotations, and report the perplexity, the across-seed
   range of the random rotations and the GPU-minutes spent on the
   optimization.
1. **(construct) A width without a fast Hadamard order.** Qwen3-4B's widths
   are $2560 = 5 \cdot 512$ and $9728 = 19 \cdot 512$, whose base orders
   20 and 76 are not built by `d2l.hadamard`. Build a block-diagonal rotation
   of Hadamard blocks of order 512 for both widths, show it is orthogonal,
   compare its coherence ratio with what the full-width bound
   $\sqrt{2 \log(2d/\delta)}$ at $d = 512$ predicts (4.46 at $\delta =
   0.05$), and say which sites of Qwen3-4B would still be free and which
   online.
