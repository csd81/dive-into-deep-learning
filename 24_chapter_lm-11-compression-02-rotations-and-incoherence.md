## Rotations and Incoherence <a id="sec_lm_rotations" name="sec_lm_rotations"></a>

In [Activation Outliers and Equivalent Rescaling](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) a
per-channel rescaling moved the activation range into the weights and made
eight-bit activations work. At four bits the rescaled model is still far from
the BF16 model: the rescaling moved the difficulty into the weights, but it
left the shape of every activation vector as it was. The opening cell of the
notebook makes the shape visible. It loads Qwen3-1.7B in BF16
(`d2l.load_qwen3`, [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)),
takes one residual-stream vector of width 2,048, and prints its largest entry
divided by its root mean square. The ratio is 44.4 against a ceiling of
$\sqrt{2048} = 45.25$: one channel dominates the vector. The cell then
applies a random sign flip followed by a Hadamard transform, prints the ratio
again, and gets 3.9. The root mean square did not move — 1.31 before, 1.31
after — because an orthogonal map rotates a vector without changing its
length. What changed is where the energy sits.

The questions of this section are why a rotation helps where the rescaling of
[Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) did not, and why the network does not notice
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
entry. A **channel outlier** of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) is a vector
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

The contrast with the rescaling identity of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers)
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
([Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)) — the
tie is broken by the fold, not by the rotation: the embedding is $E R^\top$
while the head is $E \mathrm{diag}(\gamma\_f) R^\top$, and these are equal
only if every entry of $\gamma\_f$ is one. The model is therefore untied
first, one extra tensor of shape $V \times d$ is held for the head ($151{,}936
\times 2{,}048 \approx 3.11 \times 10^8$ entries for Qwen3-1.7B, 0.62 GB in
BF16), and the untied head is folded and rotated as a separate reader. The
extra tensor is a cost of the procedure that the notebook reports: the
rotated model has one more matrix than the tied original, and the head and
embedding stay in 16 bits as [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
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
| KV cache (R4) | $R\_4$ | $d\_h$ per head (128) | keys after RoPE | online per token | online kernel; [Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization) |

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
obstruction that the fusion table of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) meets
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
[Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization), where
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
[Section 29.1](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder)'s kind of
measurement, not this section's.

**Group-sized rotations and block formats.** The block-scaled formats of
[Section 28.5](#sec_lm_qat) — MXFP4 with a scale per 32 elements and NVFP4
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
language model, and the survey of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) found the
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
block-format quantizers of [Section 28.5](#sec_lm_qat) use such rules because
an incoherent vector's max is stable; on a coherent vector the same fixed
threshold would cut off the outlier that carries much of the energy, and the
clip would be the error. For the section's arms the activation quantizer is
per-token absmax at the stated bit width, the same `d2l.SimQuantLinear` of
[Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) as the rescaled baseline, so that the
comparison isolates the rotation and not a change of range rule.

**Group sizes.** A weight grid with groups of $g$ consecutive input channels
sets one scale per group from the largest scaled weight in that group. The
rotation $W \leftarrow W R^\top$ with a full-width $R$ mixes all input
channels into every rotated channel, so every group's scale is set by a
mixture of the whole row; that is good for the grid, because a group no
longer contains one unrotated outlier column, and it is what
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s groups 128 and 32 already do without the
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
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint): it
compares per-layer hidden states of the rotated model against the rotated
hidden states of the unrotated model (the unrotated states multiplied by
the appropriate rotation on the right), layer by layer, and prints the first
layer and the parameter name whose mismatch exceeds tolerance. The matcher
is the same parameter-name map that
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint) uses to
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
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)), the
tree with Qwen3's wider heads, QK-norm and tied head; the widths 2,048 and
6,144 admit the Hadamard orders, as [the order table](#rot-hadamard)
records. Qwen3-0.6B is used for the exactness checks and the layer-level
seed experiment, where the smaller model makes twenty seeds affordable. The
calibration array is `lm-c11-calib-fineweb-128x2048` of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) with seed 0; evaluation is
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
4. **The arms.** Run `d2l.SimQuantLinear` of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers)
   with weights at 16 or 4 bits (4 bits at group 128, the
   [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) layout) and activations per token at 8, 6 or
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
   `d2l.compression_row` from [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference),
   `d2l.SimQuantLinear` and `d2l.apply_smoothing` from
   [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers), `d2l.gptq_quantize` from
   [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), `d2l.load_qwen3` from
   [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint) and
   `d2l.paired_bootstrap` and `d2l.EvalSuite` from
   [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites). The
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
baseline of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers); a 4-bit weight arm uses group
128 with a scale and a zero (4.25 effective bits), as
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq); a 16-bit arm leaves the weights in BF16. The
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
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq). The rotation seeds 0, 1 and 2 are three sign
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
weights add the loss that [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) measured (12.55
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
row are reused from [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq). If the run exceeds the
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
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s production table.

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
`n/a`. For the block formats of [Section 28.5](#sec_lm_qat), MXFP4's group
of 32 and NVFP4's group of 16, the online rotation is the group-sized
rotation of [Online Rotations and the Kernel](#rot-online), since the
full-width transform would break the per-block epilogue; the residual
rotation remains full-width in every implementation because it is fused.

Three differences from the notebook's arms are worth naming. The reference
implementations quantize the rotated weights with GPTQ as the default,
where this section's main W4A4 arms use round-to-nearest to isolate the
rotation's effect and reserve rotation plus GPTQ for one row. They rotate
all four sites; this section's arms apply R1, R2 and R3 and leave the key
cache to [Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization).
And the released configurations are for larger models than Qwen3-1.7B,
where the same W4A4 recipe is closer to the BF16 model; the small model's
persistent gap at W4A4 is a property of the model's size in this section's
measurement, not evidence against the rotation.

### Related Methods and Contrasts <a id="rot-relations" name="rot-relations"></a>

The section's method sits beside the two post-training methods of the
chapter and a family of relatives, and each relative changes one thing.

**Rescaling** of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) is the diagonal relative.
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

**GPTQ** of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) acts on the rotated weights when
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

**Quantization-aware training** of [Section 28.5](#sec_lm_qat) changes the
weights through the simulated quantizer; a learned rotation changes only the
basis, a constrained parameter on the Stiefel manifold, and leaves the
weights' function untouched. The two compose — a trained model can be
rotated and quantized, or trained with both the rotation and the quantizer
in the loop — and the learned-rotation toy is the piece of SpinQuant that
sits closest to QAT.

**Pruning** of [Section 28.6](#sec_lm_pruning) uses the same SparseGPT sweep
as [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) with a zero grid; rotating the weights makes
them incoherent for the pruning mask the same way, but the mask's patterns
and the speed claims are a separate subject and are not measured here.

**The KV cache** of [Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization)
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
[Section 29.1](24_chapter_lm-12-inference-01-a-fast-decoder-on-one-gpu.md#sec_lm_fast_decoder). The three
seeds are three draws of the signs; the across-seed range 0.7 exceeds the
paired interval and is the reason no ordering between rotations is claimed
below it. The Haar arm is one seed, the learned rotation is one layer for
200 steps, and the practical A4 rows live on a 1.7B model where the
remaining gap to BF16 is large; whether the same recipe closes the gap on a
larger model is the T2-sized extension named in the open questions, not a
result here. The attention site's contribution is inside the seed spread and
is stated as direction only. The key-cache rotation R4 and the block-scaled
formats of [Section 28.5](#sec_lm_qat) are named with their sites but not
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
online rotation and the block-scaled formats of [Section 28.5](#sec_lm_qat)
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
[Section 28.6](#sec_lm_pruning) prefers incoherent weights the same way the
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
   matcher of [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)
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
after RoPE (online, [Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization)).
For the block formats of [Section 28.5](#sec_lm_qat) the online rotation is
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
  while mixing every coordinate of the numerator. [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers)'s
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
  after RoPE, online and left to [Section 29.6](24_chapter_lm-12-inference-06-kv-cache-quantization.md#sec_lm_kv_quantization).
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

## Quantization-Aware Training and Native Low-Bit Formats <a id="sec_lm_qat" name="sec_lm_qat"></a>


In [Reconstruction-Based Quantization](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) GPTQ brought the
four-bit Qwen3-1.7B from round-to-nearest's 13.21 to 12.55 perplexity while
BF16 stayed at 11.42, and no calibration set, damping or group size recovered
the remaining point; in [Quantized Fine-Tuning](24_chapter_lm-07-finetuning.md#sec_lm_qlora)
the reader stored a frozen base in four bits and trained adapters in sixteen,
and the adapters learned around an error in the base that they could not
change. The opening cell of this section puts the two experiences together on
Qwen3-0.6B. It prints three WikiText-2 perplexities for the body quantized at
INT4, group 128, with the embedding and head left in BF16: round-to-nearest
at 19.84, GPTQ at 17.62, and GPTQ followed by a few hundred optimizer steps
with the quantizer kept in the forward pass at 17.36. The third number is
smaller than the second because the weights themselves moved while the
quantizer was watching them, not because the grid or the calibration set
changed.

The questions of this section are how a gradient passes through a rounding
step whose derivative is zero, what a fair comparison between training and
calibration must hold fixed, and which tensors of a trained model should be
allowed to move. The answer to the first is a **straight-through estimator**:
the forward pass computes the staircase, and the backward pass pretends it is
the identity inside the clipping range and zero outside, so the latent
full-precision weight keeps receiving gradients. The answer to the second is a
control trained without the quantizer on the same tokens, because a short
fine-tune on the calibration domain lowers perplexity by itself, and the
credit for it must not be given to quantization awareness. The closing
question is in which format the trained model should be shipped: the
block-scaled formats that released checkpoints now carry — MXFP4 with a
power-of-two scale per 32 values, NVFP4 with an E4M3 scale per 16 — change
the scale rule, the clipping and the effective bits, and a model trained
through one quantizer does not automatically fit another.

### Fake Quantization and the Latent Weight <a id="qat-fake" name="qat-fake"></a>

**Fake quantization** is a forward-pass trick: a tensor is rounded onto the
grid of a format and the rounded values are written back in a wide type, so
that the arithmetic after them runs in BF16 or fp32, sees the quantized
values, and costs what the wide arithmetic costs. It measures accuracy, not
speed or memory; the section's arms are all of this kind and are labelled
**simulated (fake quantization)** wherever a number appears. What makes fake
quantization trainable is the distinction between two weights of the same
layer. The **latent weight** $W$ is a full-precision tensor that the optimizer
holds and updates. The **quantized weight** $\hat{W} = Q(W)$ is what the
forward pass multiplies with. For a linear layer $Y = X \hat{W}^\top$, the
loss depends on $W$ only through $\hat{W}$, and the chain rule asks for
$\partial \hat{W}/\partial W$ — the derivative of a staircase, which is zero
almost everywhere.

Write the quantizer of one group of $g$ consecutive input columns. For a
signed $b$-bit grid with $n = p = q\_{\max} = 2^{b-1} - 1$ (7 for four bits,
3 for three), a scale $s \gt 0$ and, for the asymmetric layout of
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), a zero point $z$:

$$\hat w = Q(w) = z + s \cdot \mathrm{clip}\\!\left(\mathrm{round}\\!\left(\frac{w - z}{s}\right),\\, -n,\\, p\right).$$

The scale is set per group by the absmax rule of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), $s = \max(\lvert w - z \rvert) / q\_{\max}$,
with the zero point at the midpoint of the group's range or at zero for a
symmetric grid; [Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora)
writes the same grid with its `d2l.QTensor` layout of codes, scales and
zeros. In **post-training quantization** the weights $W$ are fixed and the
quantizer only picks codes and scales for them: round-to-nearest reads each
weight, GPTQ of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) fixes the scales from the row
and chooses the codes by the Hessian-compensated sweep, and the rotation of
[Section 28.4](#sec_lm_rotations) changes the coordinates in which both
happen. In **quantization-aware training** the latent weights $W$ are
trainable and the forward pass uses $Q(W)$ at every step: the gradient of
the task loss with respect to the latent weights says which direction of
movement of $W$ makes its *rounded* image $Q(W)$ a better model, and a weight
sitting close to a rounding boundary can cross it, while the same weight
held by post-training quantization can only be given a different code within
the fixed sweep.

The two mechanisms are the whole method, and the section takes them in turn.
First, the backward pass needs an estimator for $\partial Q/\partial W$; the
clipped straight-through estimator supplies one, and with the scale detached
at its absmax value its rule collapses to the identity. Second, the scale
itself can be a parameter — the **one-difference refinement** — and then the
estimator has to say what gradient the scale receives; the LSQ rule is that
answer. Everything else in the training loop — the BF16 control, the data
slices, the learning rates on validation, the distillation loss — is the
discipline that makes the comparison mean something. Everything about the
deployment format — block sizes, scale formats, clipping, which tensors stay
in 16 bits — is the question of where the trained weights should live.

### The Straight-Through Estimator <a id="qat-ste" name="qat-ste"></a>

The quantizer $Q(w)$ is a staircase: constant on each interval between two
midpoints of the grid, and jumping at the midpoints. Its derivative with
respect to $w$ is zero at every point where the code does not change, and
undefined at the finitely many points where it does. A backward pass that
used the true derivative would hand the latent weight no gradient at all, and
training would stop before the first step. The **straight-through estimator**
(STE) of Bengio, Léonard and Courville replaces the derivative by a chosen
surrogate in the backward pass while leaving the forward pass exactly the
staircase. The book already uses its unclipped form in
[Section 5.4](10_chapter_builders-guide.md#sec_custom_layer): the `RoundSTE`
cell lets the gradient pass through a plain rounding as the identity, and the
cell that trains through it shows the loss drop where the true derivative
would freeze the weight. This section defines only the three-line clipped
variant, `d2l.FakeQuantSTE`, and uses it for everything else.

The derivation is worth doing slowly, because three different estimators are
easily confused.

1. **The quantizer and its parameters.** Hold the scale $s$ and the zero
   point $z$ fixed for the moment and write $u = (w - z)/s$ in grid units, so
   that the code is $k = \mathrm{clip}(\mathrm{round}(u), -n, p)$ and the
   quantized weight is $\hat w = z + s k$. The map $w \mapsto \hat w$ is a
   staircase with steps at the half-integers of $u$ and flat elsewhere.

2. **The true derivative is zero almost everywhere.** Between two steps,
   $k$ is constant and $\partial \hat w / \partial w = 0$. At a step,
   $\hat w$ jumps by $s$ and the derivative does not exist. For every $w$ the
   optimizer actually visits, the reverse-mode derivative of the forward
   graph would be zero.

3. **The clipped surrogate.** The estimator fixes a clipping range
   $[-n s, p s]$ in weight units and defines

   $$\frac{\partial \hat w}{\partial w} = \begin{cases} 1, & -n s \lt w - z \lt p s, \\ 0, & \text{otherwise.} \end{cases}$$

   This is the derivative of the **clamped identity** $\mathrm{clamp}(w - z, -n s, p s)$:
   the weight passes its gradient straight through the rounding as if the
   forward map were the identity, as long as it lies inside the range, and
   receives no gradient once the range has clipped it. Outside the range the
   forward map is the constant $\pm n s$ (or $\pm p s$), so a zero gradient
   is the derivative of the clipped plateau; inside, the true derivative is
   zero and the surrogate substitutes one, which is the "straight-through"
   part. The forward pass still uses the staircase: the estimator changes the
   backward pass only.

4. **Absmax scaling with clip ratio one reduces to the identity STE.**
   When the scale is the absmax of the group, $s = \max\_j \lvert w\_j - z \rvert / q\_{\max}$,
   the clipping bounds are $n s = p s = q\_{\max} \cdot \max\_j \lvert w\_j - z \rvert / q\_{\max} = \max\_j \lvert w\_j - z \rvert$:
   the range is exactly the group's range, so no entry of the group lies
   outside it. The indicator is one on every weight, the clamped identity is
   the identity, and the weight gradient is the identity everywhere:
   $\partial \hat w / \partial w = 1$. Every latent weight receives the
   gradient it would have received in a BF16 model; the estimator does no
   clipping because the grid's range was set to make clipping unnecessary.
   With a detached absmax scale, then, quantization-aware training differs
   from BF16 training only by the forward-pass staircase, and the backward
   pass is the plain straight-through rule of
   [Section 5.4](10_chapter_builders-guide.md#sec_custom_layer). This is the
   estimator behind the label "detached absmax STE": simple to implement,
   and blind to entries a fixed range would clip.

5. **A learnable scale turns on the LSQ rule.** When $s$ is a parameter
   (and $z$ too, for the asymmetric grid), the backward pass needs
   $\partial \hat w / \partial s$. Inside the range the quantized weight is
   $z + s k$, so differentiating with the same
   straight-through substitution — the derivative of $\mathrm{round}$ set to
   one wherever it is evaluated — gives

   $$\frac{\partial \hat w}{\partial s} = k - \frac{w - z}{s} \quad \text{inside the range}, \qquad \frac{\partial \hat w}{\partial s} = \begin{cases} -n, & (w - z)/s \lt -n, \\ p, & (w - z)/s \gt p. \end{cases}$$

   The inside term is the **quantization residual** $k - u$: the distance,
   in grid units, between the weight's code and the weight itself, which
   lies in $[-1/2, 1/2]$ and has mean zero when the weights are spread over
   the grid. The outside terms are the slope of the clipped plateau: an
   entry below the range pulls the scale downward ($-n$), an entry above it
   pushes the scale upward ($p$). This is the gradient rule of **Learned
   Step Size Quantization** (LSQ, Esser and colleagues). Its two lessons
   are that entries outside the clipping range get a zero weight gradient
   and a nonzero scale gradient — the scale, not the weight, is what the
   loss can move to bring them back inside — and that inside the range the
   scale's gradient is the rounding residual, so a group whose weights lie
   mostly on grid points receives little scale signal. The rule is a
   surrogate like the weight rule: the true derivative of
   $s\\,\mathrm{round}((w-z)/s)$ with respect to $s$, at a point where the
   code does not change, is the integer code $k$ itself; LSQ replaces it by
   $k - u$ through the same straight-through substitution, and the label
   "LSQ" marks the numbers that use the rule.

6. **What the estimator is the gradient of.** It is the gradient of a
   surrogate, not of the forward quantization map. For the weight at fixed
   scale, the surrogate is the clamped identity $g(w) = \mathrm{clamp}(w - z, -n s, p s)$,
   whose derivative is the indicator of step 3; with absmax scaling and
   clip ratio one, $g$ is the identity and the surrogate gradient is one
   everywhere. For the scale, the surrogate applies the same substitution
   inside the chain rule, which produces $k - u$ inside and the plateau
   slopes outside. The forward pass is never replaced by the surrogate: the
   loss is evaluated at the staircase, so the gradient is in general biased
   with respect to the true derivative of the loss as a function of the
   latent weights, and the reason the method works at all is that the bias
   points downhill on average. A reader comparing numbers should note which
   surrogate produced them: detached absmax with a scale fixed per group,
   or a learned scale with the LSQ rule, or a learned zero point besides.

7. **The smallest case.** Take a three-bit signed grid over $[-6, 6]$:
   $b = 3$, $q\_{\max} = 2^{2} - 1 = 3$, scale $s = 2$, levels
   $\lbrace -6, -4, -2, 0, 2, 4, 6 \rbrace$. The true derivative is zero
   everywhere it exists. The clipped STE derivative is 1 on $(-6, 6)$ and 0
   outside. The LSQ scale derivative is $k - u$ inside and $-3$ or $+3$
   outside. Four points show all three:

   | $w$ | code $k$ | $\hat w = 2k$ | true $\partial \hat w/\partial w$ | STE $\partial \hat w/\partial w$ | LSQ $\partial \hat w/\partial s$ |
   |---|---|---|---|---|---|
   | 0.7 | 0 | 0 | 0 | 1 | $0 - 0.35 = -0.35$ |
   | 2.7 | 1 | 2 | 0 | 1 | $1 - 1.35 = -0.35$ |
   | 7.4 | 3 (clipped) | 6 | 0 | 0 | $+3$ |
   | $-6.5$ | $-3$ (clipped) | $-6$ | 0 | 0 | $-3$ |

   The figure `fig_lm_qat_ste` draws the staircase over the same interval
   with the true derivative, the straight-through derivative and the scale
   derivative as three curves beneath it. The LSQ derivative of the clipped
   entries is constant and large; the two interior entries show a residual
   of opposite sign to the half-step they sit past, which is what pulls the
   scale toward the code boundary. `d2l.FakeQuantSTE` returns the quantized
   forward and implements these two backward rules; its implementation is
   three lines in the custom autograd function of
   [Section 5.4](10_chapter_builders-guide.md#sec_custom_layer), and the
   check cell compares it with `RoundSTE` on the unclipped case.

### Learnable Scales and the One-Difference Refinement <a id="qat-scales" name="qat-scales"></a>

The clipped estimator of the previous subsection is the standard recipe; the
one-difference refinement makes the group's scale (and, in the asymmetric
layout, its zero point) a learned parameter. Start the scale at the absmax
value $s\_0 = \max\_j \lvert w\_j - z \rvert / q\_{\max}$ that every
post-training quantizer uses. At step zero the learned-scale model computes
the same forward as the detached-scale model. As training proceeds the scale
moves by the LSQ rule: entries near the top of the range whose rounding
residual alternates in sign contribute a noisy gradient whose mean is small,
entries outside the range (if the initial range clipped any) push the scale
outward with a constant term, and entries concentrated on one side of a code
push it toward the side that lowers the error. In the symmetric arm the
zero point stays at zero and only $s$ trains; the asymmetric arm at INT4
group 128 of this section learns $s$ alone, because the zero point's gradient
is the sum of the weight gradients in the group with a sign, a quantity of
small magnitude, and leaving it fixed keeps the experiment a comparison of
one change.

Three practical points follow from the rule. First, a learned scale needs its
own gradient scale: the LSQ paper (Esser et al.) multiplies the scale
gradient by a factor $g$ that depends on the number of weights per scale and
on the grid size, so that the scale and the weights move at comparable
rates under one optimizer; the notebook uses a single learning rate for the
latent weights and one for the scales, chosen together from the two-point
grid, and prints both. Second, because the scale gradient is the rounding
residual, a group whose weights all sit exactly on grid points has zero
scale gradient and the scale never moves; the initial absmax scale puts at
least one weight on the top grid point, and the residual of the others is
what drives it. Third, the estimator has to be labelled on every number:
detached absmax with the identity STE and a learned scale with the LSQ rule
are different training procedures, and a perplexity difference between them
is a property of the difference and not of "QAT" in general. The notebook's
arms F and G use a learned per-group scale with the LSQ rule and print the
scale's mean displacement alongside the weights'; the opening cell's third
number uses the same recipe so that the hook and the table agree.

### The Cost of Training Through a Quantizer <a id="qat-memory" name="qat-memory"></a>

Training through a quantizer costs more memory than either post-training
quantization or adapter fine-tuning, and the budget is what decides which
arms are affordable. In post-training quantization the weights sit in BF16
during calibration and the output is packed in four bits; in adapter
fine-tuning of [Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora)
the frozen base stays packed and only the low-rank adapters carry optimizer
state; in full-weight quantization-aware training the **latent weights are
full precision** and the optimizer keeps a full set of states for every one
of them. For Qwen3-0.6B, four bytes for the latent weight, four for its
gradient and eight for AdamW's two moments make $16$ bytes per parameter:

$$16 \times 0.6 \times 10^9 \text{ bytes} \approx 9.6 \text{ GB}$$

held at once, before any activation, and the forward pass of the truncated
network runs under BF16 autocast with activation checkpointing so that the
stored activations stay small. The peak of the F and G runs is within
14 GiB, which is what lets them fit the one-GPU slot the chapter's other
notebooks use. If a reader's build exceeds the slot, the ledger offers two
repairs that keep the matched-budget rule: an 8-bit optimizer, whose two
blockwise-quantized moments take about a quarter of the memory (the
`paged_adamw_8bit` route of
[Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora), cutting the
total to about 6.0 GB), or a smaller batch with gradient accumulation to the
same number of tokens per update. Changing the optimizer changes the arm's
recipe, so whichever is used is stated beside the row and applied to the
BF16 control as well.

The memory ledger also explains the arm design of
[The Arms and the Protocol](#qat-arms). The BF16 control B needs the same
9.6 GB as the full-weight arm F and no quantizer, so it is a free control;
the adapter arm E needs only the packed base plus a rank-32 adapter's
parameters and moments, well under a gigabyte, so it is the cheap third arm;
and the distillation arm G carries the teacher's forward
pass in addition to the student's training state, a temporary cost that
reuses the teacher's frozen weights in BF16 and is freed before the
optimizer step. The four-bit INT4 arms all start from the GPTQ model D of
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), whose packed body is about 0.3 GB for
Qwen3-0.6B; the latent master weights for E, F and G are initialized from its
dequantized weights, and the embedding and output head stay in BF16 and are
not trained in these arms. The scale and zero-point layouts are the int4
group-128 layout of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq): two codes per byte along
the input dimension, one BF16 scale and one BF16 zero per 128 consecutive
input channels, 4.25 effective bits for the body.

### The Fair Comparison <a id="qat-fair" name="qat-fair"></a>

A quantization-aware training result is easy to inflate by accident, because
a few hundred steps on a training corpus improve a language model on its own,
quantizer or no quantizer. The notebook therefore runs every trained arm on
the same tokens, with the same optimizer steps and the same data order, and
it runs a **BF16 control** that has no quantizer at all. The control is arm B:
the BF16 base model A trained with the same loop, on the same slices of
FineWeb-Edu, for the same number of steps, at a learning rate chosen from the
same grid on the same validation slice. On Qwen3-0.6B the base A sits at
16.21 WikiText-2 perplexity and the control B at 15.73: four bits of domain
adaptation are available from the training tokens alone, and any quantized
arm's drop must be read against both D, its post-training starting point, and
B, the model that never saw a quantizer. Without B one would credit the whole
drop of F or G to quantization awareness and overstate the method; with B the
table separates the two effects.

The matched conditions are listed once so the rows can be compared:

- **Tokens.** The training slices are documents of FineWeb-Edu drawn with
  the arm's seed, disjoint from the 128 calibration sequences of
  `lm-c11-calib-fineweb-128x2048` and from the held-out FineWeb-Edu
  evaluation slice; evaluation is WikiText-2 test in non-overlapping
  2,048-token windows with `d2l.window_nll`, and the task suite is the one of
  [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference),
  `d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`.
- **Steps and budget.** 300 optimizer steps with four 2,048-token sequences
  per step, about 2.5 million tokens in all, at the batch that makes one run
  take about two minutes on the chapter's GPU; the opening cell's "few
  hundred steps" are these 300, so its third number is arm F.
- **Optimizer.** AdamW on the latent weights and the learned group scales,
  weight decay on the weights, the same two-point learning-rate grid
  $\lbrace 2 \times 10^{-5}, 1 \times 10^{-4} \rbrace$ for E, F and G, and
  the rate for each arm chosen on a held-out FineWeb-Edu validation slice —
  never on WikiText-2 test. The control B uses the same grid and loop with
  the best rate recorded beside its row.
- **Data order.** The same seed draws the same training slices in the same
  order for every arm; seed 1 redraws the order and the SFT-derived seed for
  the repeat of the best arm.
- **Starting point.** C, D, E, F and G share the GPTQ checkpoint D of
  [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) as their post-training reference; E, F and G
  initialize their trainable state from D's dequantized weights, so the
  difference between an arm and D is the training, not a different
  quantization. The embedding and output head stay in BF16 throughout.
- **Label.** Every row is **simulated (fake quantization)**: the forward
  pass dequantizes the body and computes in BF16, so the numbers are the
  quantized models' qualities and no speed is claimed from them.

The adapter arm E needs one more sentence of explanation. It adds a rank-32
adapter to every linear layer of the body with `d2l.add_lora` of
[Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora), on top of the frozen, packed GPTQ base, in the
manner of [Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora). The
base's codes and scales do not move; the adapters change the function around
the fixed rounding error. So when E improves on D by a little and sits above
F, the reason is structural: an adapter can learn to compensate the error
that the fixed codes commit, but it cannot assign a weight a different code
or move a group's scale, while full-weight QAT F can do both. The section
reports E beside F for exactly that comparison; if a reader's run has E above
F, the ordering is the one the fixed-code argument predicts, and if it is
reversed the report should say so.

### Quantization-Aware Distillation <a id="qat-distill" name="qat-distill"></a>

Arm G is the same training loop with a different loss. The student is the
fake-quantized model, initialized from D as F is; the teacher is the frozen
BF16 base model A, evaluated in BF16 under `torch.no_grad()`. Instead of the
cross-entropy against the next token, G minimizes the token-level forward
Kullback–Leibler divergence from the teacher's distribution to the
student's, computed by `d2l.kd_loss` of [Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation)
with temperature $\tau = 2$:

$$\mathcal{L}\_{\text{KD}} = \tau^2 \\, D\_{\text{KL}}\\!\left(\mathrm{softmax}(z\_{\text{teacher}}/\tau) \\,\Big\Vert\\, \mathrm{softmax}(z\_{\text{student}}/\tau)\right),$$

the soft-target distillation of
[Knowledge Distillation](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-distillation),
whose gradient with respect to the student's logits is the difference of the
two softened distributions scaled by $\tau$. Everything else is matched to F:
the tokens and their order, the optimizer, the two-point learning-rate grid,
the number of steps, the latent weights initialized from D, and the learned
groups scales with the LSQ rule. The word "quantization-aware distillation"
names the combination: the quantizer is in the student's forward pass, the
teacher is unquantized, and the loss is a divergence between distributions
rather than a hard label.

Why a soft target helps a quantized student more than it helps a full-precision
one is a statement about gradients. A hard label puts gradient on one logit
and zero on the other 151,935; a full distribution puts a small gradient on
every logit, the size of the teacher–student logit gap for every near-tie.
The four-bit grid perturbs the model most in the ranking of near-tied
continuations, which are exactly the places where the soft distribution
carries the information the hard label throws away, and every token of the
training slice yields a dense gradient for all vocabulary entries instead of
a sparse one. The cost is one teacher forward pass per step and the memory of
the vocab-sized logits; the teacher is frozen, so it needs no optimizer state
and is freed before the student's backward pass. On the notebook's numbers
the soft target moves G below F by 0.27 perplexity (17.09 against 17.36) in
both seeds, more than the paired interval and more than the full-weight arm
F recovers over D.

**The data-free route.** G learns from external FineWeb-Edu text. LLM-QAT
removes the text as well: the BF16 teacher generates its own continuations
from a small set of prompts, and the student is distilled on the teacher's
soft targets over the generated tokens. No human corpus is needed; the
question of whether the generated data matches a training slice in quality
is the open exercise at the end of the section, which compares the data-free
recipe with G on the same budget at INT3. **The production route.** The
Nemotron 3 technical report describes the Nano member of that family reaching
NVFP4 through quantization-aware distillation: a BF16 teacher, a student whose
forward pass is the NVFP4 format, and a distillation loss against the
teacher, at a token budget far beyond this notebook's two minutes. The
report is the source for the recipe; the section names the route and does not
quote numbers from it, because the notebook does not reproduce its scale.

### Block-Scaled Formats: MXFP4, NVFP4 and MXFP8 <a id="qat-formats" name="qat-formats"></a>

The format a trained model ships in is part of the training question, because
the quantizer in the forward pass during training, the scale rule used at
export, and the arithmetic the kernel runs decide what the model's bits
mean. Two block-scaled four-bit formats and their eight-bit sibling are now
common, and they share an **element grid**: E2M1 for the four-bit formats,
the eight magnitudes $\lbrace 0, 0.5, 1, 1.5, 2, 3, 4, 6 \rbrace$ with both
signs, sixteen values in all. They differ in the block size and the scale
format, and the section restates the formats that
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision) builds
for training and extends their simulator to weights.

- **MXFP4**, from the microscaling formats of the Open Compute Project
  (Rouhani et al.), stores one shared scale per block of **32** values. The
  scale is E8M0: eight bits that encode a power of two only, no mantissa. The
  rule, which the book's simulator follows, is $s = 2^{\lfloor \log\_2
  \mathrm{amax} \rfloor - 2}$ for a block maximum $\mathrm{amax}$; the
  choice of exponent puts the block's largest value somewhere between 4 and
  8 on a grid that ends at 6, so in some blocks it is the largest entry that
  is clipped. With one byte of scale per 32 values the format costs
  $4 + 8/32 = 4.25$ bits per value.
- **NVFP4** stores one shared scale per block of **16** values, in E4M3 —
  an eight-bit floating point with three mantissa bits — under one fp32
  scale for the whole tensor that keeps the block scales inside E4M3's range.
  The usual rule is $s = \mathrm{amax}/6$, rounded to the nearest E4M3 value
  after the tensor scale is divided out, so the largest entry starts on the
  top grid point and is clipped only if the rounded scale comes out smaller
  than the exact one. The cost is $4 + 8/16 + 32/(16 \cdot n\_{\text{blocks}})$
  bits per value, about 4.5 bits for any tensor wider than a few hundred
  values.
- **MXFP8** uses the same microscaling structure with E4M3 eight-bit
  elements (E5M2 is the alternative for a wider exponent range), a block of
  32 and the E8M0 power-of-two scale. Its effective cost is
  $8 + 8/32 = 8.25$ bits per value. It is the eight-bit comparator of the
  weights-only table below; its element grid has a much larger range than
  E2M1's, so the power-of-two scale is not the dominant error it is at four
  bits.

The table lines the formats up against the integer grids of the chapter at
matched effective bits:

<a id="tab_lm_qat_formats" name="tab_lm_qat_formats"></a>

| format | element grid | block | block scale | scale rule | effective bits | clipping of the block maximum |
|---|---|---|---|---|---|---|
| MXFP4 | E2M1 | 32 | E8M0, a power of two | $s = 2^{\lfloor \log\_2 \mathrm{amax} \rfloor - 2}$ | 4.25 | when $\mathrm{amax}/s \gt 6$; 41.5 percent of log-uniform blocks |
| NVFP4 | E2M1 | 16 | E4M3 + fp32 per tensor | $s = \mathrm{amax}/6$ rounded to E4M3 | 4.5 | only when the E4M3 scale rounds down, by at most one part in sixteen |
| MXFP8 | E4M3 | 32 | E8M0, a power of two | power-of-two rule for E4M3 | 8.25 | none in the normal range |
| INT4, group 64 | 15-level uniform, $\pm 7$ | 64 | fp16 | $s = \mathrm{amax}/7$ | 4.25 | none (absmax range) |
| INT4, group 32 | 15-level uniform, $\pm 7$ | 32 | fp16 | $s = \mathrm{amax}/7$ | 4.5 | none (absmax range) |

Three contrasts are the reason the table is worth reading. First, the
power-of-two scale is the cheapest to apply — multiplying by $2^e$ only adds
to the exponent of each element — and it is the coarsest: the choice of
exponent has no mantissa to soften it, so the block maximum lands uniformly
between 4 and 8 in grid units and is clipped in two blocks out of five.
Second, the element grid of the two four-bit formats is the same E2M1 in
both, so the difference between MXFP4 and NVFP4 is **only** the block size
and the scale format; a claim about "FP4" without stating which format and
which block has not named a number. Third,
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision)
measured the scale formats on Gaussian blocks of 16: an E4M3 block scale
costs about 2 percent in normalized mean squared error against an exact fp32
scale (0.0091 against 0.0089), and the power-of-two scale makes the error
1.5 times larger than E4M3. Those measurements were made at the same block
size 16, so they isolate the scale; MXFP4's larger block of 32 comes on top
of them, and in the NVFP4 paper's own pretraining runs MXFP4 needed about a
third more tokens than NVFP4 to reach the same loss (Abecassis et al.). The
weights-only table of [The Arms and the Protocol](#qat-arms) is this
section's own measurement at the checkpoint level.

Two conventions belong to the format's details. Rounding on the element grid
is to nearest, ties to even, and the simulators of the chapter offer
stochastic rounding as a second mode (rounding up with probability equal to
the position between the two grid neighbours), which is unbiased in
expectation and is the natural choice when the format is used in a gradient
accumulation; the notebook's main arms use round-to-nearest ties-to-even and
state it. And the scale rule affects the gradient as well as the forward:
when a block's maximum is clipped in MXFP4, the clipped entry behaves like an
entry outside a clipped STE range, receiving no weight gradient from that
step, while the power-of-two scale moves only in exponent jumps and its
gradient is not a smooth LSQ residual. Quantization-aware training through an
MX format is therefore not the same optimisation as through an integer grid;
the section's QAT arms are on the integer grid of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq),
and the MX formats appear as post-training targets and as the inspection of a
released file.

### The MX Scale Rule and Its Clipping <a id="qat-mx-rule" name="qat-mx-rule"></a>

The MXFP4 scale rule deserves its own derivation, because its clipping is
built into the format and is not a choice of the quantization recipe. Let
$\mathrm{amax}$ be the largest magnitude in a block and let
$f = \lfloor \log\_2 \mathrm{amax} \rfloor$, so that
$\mathrm{amax} = 2^{f} \cdot 2^{\alpha}$ with fractional part
$\alpha \in [0, 1)$. The rule sets $s = 2^{f - 2}$, and therefore

$$r = \frac{\mathrm{amax}}{s} = 2^{\alpha + 2} \in [4, 8).$$

The ratio $r$ is the block maximum in grid units, and it is the only quantity
the clipping depends on. The grid's largest value is 6, so define the
**coverage** $\kappa = 6 / r$. The grid represents the block maximum when
$\kappa \ge 1$, that is when $r \le 6$; when $r \gt 6$ the maximum is clipped
from $r s$ to $6 s$, with relative error $(r - 6)/r$, which reaches
$(8 - 6)/8 = 1/4$ at the top of the interval. The rule's choice of exponent
is what places $r$ in $[4, 8)$: an exponent one larger would put $r$ in
$[8, 16)$ and clip every block, one smaller would put it in $[2, 4)$ and
leave the upper part of the grid unused in every block.

**The log-uniform case.** If the mantissa of the block maximum is spread
uniformly on the log scale — $\alpha$ uniform on $[0, 1)$, a natural model
when the maximum is the largest of many similarly distributed weights — then
$r$ is log-uniform on $[4, 8)$ with density $1/(r \log 2)$. The probability
that a block clips is

$$P(r \gt 6) = \int\_{6}^{8} \frac{dr}{r \log 2} = \frac{\log(8/6)}{\log 2} = \frac{\log(4/3)}{\log 2} \approx 0.415,$$

so 41.5 percent of blocks lose their largest entry. The average squared
relative error of the clipped maximum, over all blocks, is

$$\mathbb{E}\\!\left[\left(\frac{r - 6}{r}\right)^2 \mathbf{1}\_{r \gt 6}\right] = \frac{1}{\log 2}\int\_{6}^{8} \frac{(r - 6)^2}{r^3}\\, dr \approx 0.0093,$$

and conditional on clipping the mean squared relative error is about 0.0224,
an RMS of roughly 15 percent on the one entry that was largest. Only the
maximum can clip, so the fraction of *entries* clipped is $0.415 / 32
\approx 1.3$ percent in MXFP4, against about half the blocks in NVFP4 —
those whose E4M3 scale rounds down — with a relative clipping of at most
one part in sixteen on the maximum. The figure
`fig_lm_mx_formats` draws one block of 32 values under MXFP4 and one of 16
under NVFP4 with their shared scales and their clipping regions: the MXFP4
floor puts the block's top value at $r s$, sometimes above the grid's $6s$;
the NVFP4 scale puts it at 6 exactly before the E4M3 rounding. The
derivation's numbers are the ones the gpt-oss histogram of the next
subsection is compared with.

### What a Released Model Stores <a id="qat-shipped" name="qat-shipped"></a>

The closest released example of a block-scaled checkpoint is gpt-oss-20b
(OpenAI, the gpt-oss model card), whose mixture-of-experts matrices ship in
MXFP4. Two facts about it correct the phrase "a four-bit model". The first is
that **only the experts are in MXFP4**: the attention matrices, the router,
the embedding and the output head stay in BF16, as the model card states.
For a 24-layer model with 32 experts per layer, a hidden width of 2,880 and
the expert intermediate width of 2,880, the three expert matrices of gate,
up and down hold $24 \times 32 \times 3 \times 2880 \times 2880 = 19.11$
billion parameters, the attention projections 0.64 billion, the router 0.002
billion and the embedding and head together 1.16 billion, for about 20.9
billion in all. At 4.25 bits for the first group and 16 bits for the rest,
the whole file averages

$$\frac{19.11 \times 4.25 + (20.91 - 19.11) \times 16}{20.91} \approx 5.26 \text{ bits per parameter},$$

about 13.7 GB, not the $20.9 \times 4.25/8 = 11.1$ GB that the "MXFP4"
label suggests. The table is the notebook's accounting from the safetensors
header; the exact counts are printed by the cell:

<a id="tab_lm_qat_gptoss" name="tab_lm_qat_gptoss"></a>

| tensor group in gpt-oss-20b | parameters | storage | effective bits |
|---|---|---|---|
| experts (gate, up, down), 32 per layer, 24 layers | 19.11B | MXFP4 | 4.25 |
| attention (query, key, value, output) | 0.64B | BF16 | 16 |
| router | 0.002B | BF16 | 16 |
| embedding and output head | 1.16B | BF16 | 16 |
| whole checkpoint | 20.91B | mixed | 5.26 |

The second fact is that **nothing is downloaded to check it**. The notebook
reads the layer-0 expert tensors by HTTP range requests: `d2l.read_safetensors`
parses the safetensors header, finds the byte ranges of the tensors of the
first block's experts, and fetches only those bytes — about 0.45 GB of codes
and E8M0 scale bytes rather than the whole 13.7 GB file. `d2l.decode_mxfp4`
unpacks the nibbles and applies the scales, the code histogram counts the
sixteen E2M1 values, and the exponent histogram counts the block scales.
The committed `lm-c11-gptoss-l0-mxfp4-stats` holds the results. The code
histogram is symmetric in sign and concentrated on the middle magnitudes:
about 26 percent of entries at $\pm 1$, 18 percent at $\pm 2$, 16 percent
at $\pm 0.5$, 16 percent at $\pm 1.5$, 11 percent at $\pm 3$, 6.4 percent at
$\pm 4$, 4 percent at zero and 2.6 percent at $\pm 6$; the entries at 6
include the clipped block maxima, and the measured fraction of blocks whose
maximum exceeds $6 s$ is 38.7 percent, close to the 41.5 percent that the
log-uniform derivation predicts. The exponent histogram shows the block
scales $2^{e}$ concentrated at $e = -6$ and $e = -5$ — 63 percent of blocks
between them — with the remaining blocks at $e = -7$ and $e = -4$, the
recorded distribution of the trained weights' block maxima.

Two cautions go with the inspection. gpt-oss's MXFP4 experts have no BF16
twin in the release: re-quantizing a copy of the experts with the simulator
measures the simulator against trained four-bit weights, not the training
recipe that produced them, so the notebook does not re-quantize anything and
reports the histograms as read. And reading is not running: the full
end-to-end run of gpt-oss-20b needs about 13 to 14 GiB of storage plus the KV
cache and a Triton 3.4 or later build, and is optional and guarded by
`torch.cuda.mem_get_info`; the tensor-level inspection is the deliverable.
`read_safetensors` may be refused by Xet-backed storage; the fallback
downloads shard 0 (about 5 GB) with a printed confirmation rather than
silently fetching the whole file.

**Where the arithmetic is native.** The distinction of
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision)'s
hardware table (`tab_lm_lowp_hardware`) applies here unchanged: Blackwell
GPUs have native four-bit tensor-core paths (the path is written and has not
run in the book), Ada and Hopper run fp8 natively but emulate MXFP4 and
NVFP4, and Ampere emulates both; the hardware side is
[Section 13.2](19_chapter_computational-performance.md#sec_hardware)'s
subject. Emulated means the operands are dequantized and multiplied in a
wider type: storage of a four-bit file can be native, but the arithmetic is
not, and no result of this section is called "native FP4" on Ada or A100.
Every number in this section comes from fake quantization, which is
emulation by definition; the speed of a block-scaled format on a machine
that multiplies it natively is a measurement for the inference chapters and
is not claimed here.

### Ternary Weights: BitNet b1.58 <a id="qat-ternary" name="qat-ternary"></a>

One further format sits at the far end of the training-aware family and is
worth one paragraph and one exercise. **BitNet b1.58** replaces every weight
with a ternary value $\lbrace -1, 0, +1 \rbrace$ times a single scale per
matrix, the **absmean** quantizer:

$$\hat W = \gamma \\, \mathrm{clip}\\!\left(\mathrm{round}\\!\left(\frac{W}{\gamma}\right),\\, -1,\\, 1\right), \qquad \gamma = \frac{1}{nm}\sum\_{i,j} \lvert W\_{ij} \rvert,$$

with activations quantized to eight bits by a per-token absmax scale. The
name's "1.58" is $\log\_2 3$: a ternary symbol carries at most that many
bits of entropy, and a packed file approaches it only through entropy coding
or a bit-packed kernel; the naive two-bits-per-weight layout is 2 bits, and
the reported "1.58-bit" models are ternary *weights*, not 1.58-bit storage.
The essential fact about the method is that the ternary model is **trained
with the quantizer in the forward pass from the start of pretraining** — the
straight-through rule of [The Straight-Through Estimator](#qat-ste) with
clipping at $\pm \gamma$ — and its quality comes from that training, not
from the format. Post-training quantization of a 16-bit model onto
$\lbrace -1, 0, +1 \rbrace$ is not BitNet and is not expected to work; the
exercise below derives the mean-squared-error-optimal ternary threshold and
scale for a Gaussian weight and compares them with the absmean rule.

### Conversion and the Exactness Check <a id="qat-convert" name="qat-convert"></a>

A trained quantizer-aware model exists, at the end of its 300 steps, as a
tensor of latent float32 weights and (in F and G) a tensor of learned scales.
Converting that state into a packed checkpoint is a separate operation with
its own failure modes, and the section holds it to the same standard as the
invariance test of [Section 28.4](#sec_lm_rotations): the converted model
must compute the same function as the fake-quantized one before anything is
timed. `d2l.qat_export` does the conversion: it recomputes each group's scale
and zero from the learned values, rounds the latent weights to codes with
the same tie-to-even rule the forward used, clamps them to the code range,
packs two codes per byte along the input dimension in the layout of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), and writes a `d2l.QTensor` per
linear. The check that follows is exact, not statistical: the dequantized
weights of the packed tensor must equal the fake-quantized weight tensor of
the last forward pass element for element, every code must be an integer in
the format's range, and the packed model's BF16 logits on a fixed batch of
sequences must equal the fake-quantized model's logits to BF16 rounding, the
same check the rotation section runs with quantization off.

Three mismatches are common and the check catches each. A **storage cast**:
the learned scale is a float32 parameter during training and a BF16 (or
E4M3, for NVFP4) value in the file; if the export casts it after the last
forward pass, the grid shifts slightly and the codes move at the boundaries.
The repair is to cast the scale to its storage dtype before the final
forward, or to keep the scale in the storage dtype throughout the last
steps. A **rounding tie**: `round` in PyTorch is ties-to-even, and an E2M1
packer that resolves ties toward the larger magnitude disagrees on the exact
half-way weights. A **zero-point convention**: the asymmetric zero is rounded
in code units before the codes are computed, as
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) does; adding the zero back in weight units
after rounding shifts every code by its fractional part. The check cell
prints the first mismatching layer and tensor name on failure, and no timing
runs until it passes.

After conversion the weights are a real packed tensor, and one row can be
timed with the int4 kernel of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference): the
kernel dequantizes blocks in registers inside the matrix multiply and
computes in BF16, so the row's speed is a real kernel reading a real packed
format — the label is **real kernel, emulated format**, since the arithmetic
is BF16 and the format is stored, not multiplied, natively. That timing is
the payoff of the conversion; the fake-quantized perplexity is not. The
section's quality claims are all fake-quantized and labelled simulated, and
the conversion step exists so that a reader who wants the deployed number
can obtain it from the same notebook rather than from a claim on the
simulation. A fake-quantized perplexity is an accuracy statement about the
packed checkpoint; it is not a deployed result until the packed file has
been checked and timed.

### Worked Cases <a id="qat-worked" name="qat-worked"></a>

**The staircase at four points.** The table of [The Straight-Through
Estimator](#qat-ste) is the whole estimator in numbers: a three-bit grid
over $[-6, 6]$ with step 2, codes $-3, \dots, 3$. At $w = 2.7$ the code is
1 and the quantized weight 2; the true derivative is 0, the clipped STE
gives 1, and the LSQ scale derivative is $1 - 1.35 = -0.35$. At $w = 7.4$
the weight is clipped to $6 = 3 \cdot 2$; the true and STE weight
derivatives are 0, and the scale derivative is $+3$, pulling the scale
outward. The four rows sum to the estimator's behaviour: interior weights
pass their gradient through and nudge the scale by their residual; clipped
weights do not move and push the scale with a constant force.

**An MXFP4 block maximum.** Take a block of 32 values with maximum 7.0.
Since $\lfloor \log\_2 7 \rfloor = 2$, the scale is $s = 2^{2-2} = 1$, the
maximum in grid units is $r = 7$, and the rule clips it to 6: the largest
entry loses $1/7 = 14.3$ percent. With maximum 7.9 the same scale 1 gives
$r = 7.9$ and a clip to 6, a relative error of $1.9/7.9 = 24.1$ percent,
close to the 25 percent worst case at $r = 8$. With maximum 8.0 the floor
jumps: $\lfloor \log\_2 8 \rfloor = 3$, the scale doubles to 2, $r = 4$, and
nothing clips but the grid's top value 6 is half unused. With maximum 5.5
the scale is 1, $r = 5.5$, and again nothing clips. The same values under
NVFP4 with $s = \mathrm{amax}/6$: maximum 7.9 gives $s = 1.3167$, which
rounds on the E4M3 grid (spacing 0.125 on $[1, 2)$) to 1.375 rather than
1.25 — the rounded scale is larger, the maximum in grid units is 5.75, and
nothing clips; had the scale rounded down to 1.25, the maximum would be
6.32 and would clip to 6, a 5.1 percent loss.

**The QAT gain against the control.** The INT4 group-128 numbers of
Qwen3-0.6B decompose as follows. The BF16 base A is 16.21; GPTQ D is 17.62,
a post-training loss of 1.41. The BF16 control B, trained on the same 300
steps without a quantizer, is 15.73, so 0.48 points of any trained arm's
improvement are domain adaptation rather than quantization awareness. Arm F
at 17.36 recovers 0.26 of D's 1.41 loss to the base (18 percent), and arm G
at 17.09 recovers 0.53 (38 percent); against the control B, the quantized
models still sit 1.63 and 1.36 points above, which is the price of the
four-bit grid that the short training did not remove. Reporting G as "0.53
better than GPTQ" while ignoring B would be the error the control exists to
prevent; reporting it beside B says how much of the quantization gap the
training closed and how much remains.

**The ternary threshold.** For a standard Gaussian weight, the
mean-squared-error-optimal three-level quantizer with levels
$\lbrace -\alpha, 0, \alpha \rbrace$ has threshold $t$ between 0 and
$\alpha$ at the midpoint $t = \alpha/2$ (the cell boundary between 0 and
$\alpha$) and level $\alpha = \mathbb{E}[Z \mid Z \gt t] = \varphi(t)/(1 - \Phi(t))$.
Solving $t = \varphi(t)/(2(1-\Phi(t)))$ gives $t = 0.612$ and
$\alpha = 1.224$, with mean squared error 0.190 in units of $\sigma^2$. The
absmean rule fixes $\gamma = \mathbb{E}\lvert Z \rvert = \sqrt{2/\pi} =
0.798$ and places the decision boundary halfway to the level, at
$\gamma/2 = 0.399$; the same integral gives a mean squared error of 0.264,
about 39 percent above the optimum. The absmean rule is not the optimal
ternary scale for a Gaussian, and BitNet's quality comes from training with
the rule in the loop, not from the rule being optimal; the exercise asks for
the derivation and for the same comparison on the trained weights'
distribution.

**The memory ledger in numbers.** Qwen3-0.6B has about 0.596 billion
parameters: 0.441 billion in the 196 body linears (28 blocks of seven) and
0.156 billion in the tied embedding and head. Full-weight training keeps
16 bytes per parameter for master weights, gradients and AdamW's two
moments, $0.596 \times 10^9 \times 16 = 9.54$ GB, which is the 9.6 GB of
[The Cost of Training Through a Quantizer](#qat-memory); the embedding and
head stay frozen in BF16 and add 0.31 GB, so a run that trains only the
body still reserves about 7.1 GB for the body's training state. An 8-bit
optimizer takes the two moments to 2 bytes per parameter — 10 bytes per
parameter in all — cutting the body's state to 4.41 GB and the whole to
about 6.0 GB, which is the fallback when the 14 GiB slot is exceeded.

### The Notebook and Its Claims <a id="qat-notebook" name="qat-notebook"></a>

The notebook asks whether training through the quantizer beats
post-training quantization at INT4 within a matched two-minute budget, by
how much, and how the answer changes at three bits. The model is Qwen3-0.6B
through the book's `d2l.GPT` module tree (`d2l.load_qwen3`,
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)), with
float32 master weights, BF16 autocast and activation checkpointing, peaking
within 14 GiB. Training text is slices of FineWeb-Edu disjoint from the
calibration array and the held-out FineWeb-Edu evaluation slice; evaluation
is WikiText-2 test in 2,048-token non-overlapping windows with
`d2l.window_nll`, and the task suite is
`d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`.

The notebook proceeds in the order of the section's argument.

1. **The question cell.** Load Qwen3-0.6B, quantize the body at INT4 group
   128 with the layout of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), and print three
   WikiText-2 perplexities: round-to-nearest 19.84, GPTQ 17.62, and the same
   GPTQ checkpoint after 300 steps of the clipped STE with learned group
   scales at 17.36. The cell is the hook; its third number is arm F of the
   arms table.
2. **The data and the budget.** Draw the training slices and the held-out
   FineWeb-Edu validation slice; measure the 9.6 GB training state and
   assert the peak against `torch.cuda.mem_get_info`; fix 300 steps of four
   2,048-token sequences, about 2.5 million tokens, so that one run takes
   about two minutes. Every arm and the BF16 control use the same slices in
   the same order, and every learning rate is chosen on the validation
   slice, never on WikiText-2 test.
3. **The arms.** At INT4 group 128: (A) BF16 base; (B) BF16 control trained
   with the same loop; (C) round-to-nearest; (D) GPTQ from
   [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq); (E) GPTQ plus LoRA rank 32 on all linears,
   with `d2l.add_lora` of [Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora), base codes frozen;
   (F) quantization-aware training on the full body weights with the clipped
   straight-through estimator and learned per-group scales by the LSQ rule;
   (G) quantization-aware distillation with `d2l.kd_loss` of
   [Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation) against the frozen BF16 base model as
   teacher, temperature 2, the same optimizer and steps. E, F and G start
   from D's dequantized weights, share the two-point learning-rate grid
   $\lbrace 2 \times 10^{-5}, 1 \times 10^{-4} \rbrace$, the choice made on
   the validation slice, and the seed-1 repeat retrains the best of E, F and
   G with a redrawn data order and re-runs its comparison. The table is
   [The Arms and the Protocol](#qat-arms).
4. **The diagnostics.** For F and G log, per layer and every few steps, the
   displacement $\lVert W - W\_0 \rVert\_F / \lVert W\_0 \rVert\_F$ of the
   latent weight from its initialization, the fraction of codes that differ
   from the codes of the initial nearest rounding of $W\_0$, and the mean
   displacement of the learned group scales. The three curves show whether
   the weights move inside their codes, cross boundaries, or move the grid;
   the logs are the artifact `lm-c11-qat-log-qwen3-0p6b`.
5. **Conversion and timing.** Export F's trained state with `d2l.qat_export`,
   verify that the packed model's forward equals the fake-quantized forward
   as [Conversion and the Exactness Check](#qat-convert) describes, then
   time one $1{,}024 \times 3{,}072$ `down_proj` layer with
   [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)'s int4 kernel and label the row
   **real kernel, emulated format**.
6. **The block formats.** Simulate `d2l.quant_mx` for MXFP4, MXFP8 and
   NVFP4 as post-training weight-only quantization of Qwen3-0.6B and
   Qwen3-1.7B, against INT4 at groups 64 and 32 at matched effective bits
   (the table of [The Arms and the Protocol](#qat-arms)). Then read the
   layer-0 expert tensors of gpt-oss-20b by HTTP range requests with
   `d2l.read_safetensors` (about 0.45 GB), decode them with
   `d2l.decode_mxfp4`, print the code and exponent histograms and the
   checkpoint's effective bits per parameter (the experts are 4.25 bits;
   attention, router, embeddings and head are BF16), and commit
   `lm-c11-gptoss-l0-mxfp4-stats`. The optional end-to-end gpt-oss run is
   guarded by `torch.cuda.mem_get_info` and is not required.
7. **With `FULL=True`.** Repeat C to G at INT3 group 128 with the learning
   rates picked at INT4; the gain of the trained arms over GPTQ is expected
   to be larger at three bits (the direction of LLM-QAT and ParetoQ,
   measured here), and the rows are reported in the same table.

The claims that survive the noise are these. Every difference is a paired
bootstrap over the same 2,048-token WikiText-2 test windows; an ordering
among E, F and G is stated only if it holds in both seeds and the paired
interval excludes zero. In this notebook's run the INT4 ordering in both
seeds is G below F, F below E, E below D, with margins of 0.27, 0.11 and
0.15 perplexity (seed 0) against paired half-widths of about 0.05; the trained
arms beat GPTQ by the interval while the BF16 control B at 15.73 remains
1.36 below the best of them. "Quantization-aware training does not beat GPTQ
at INT4 within a two-minute budget" would have been an acceptable result if
the intervals had straddled zero; the section's run does not, and the
statement is made with that explicit alternative in view. At INT3 the
margins widen to 3.7 points for F and 5.3 for G over D. The block-format
claims are: MXFP4 sits above INT4 group 64 at the same 4.25 effective bits
by the paired interval on both models, the price of the power-of-two scale;
NVFP4 sits below INT4 group 32 at the same 4.5 bits by the interval; and
MXFP8 is within a few hundredths of INT8 per-channel, which is the
"eight bits are nearly free for weights" statement of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) restated in the block-scaled
family.

The implementation checks are separate from the model claims.
`d2l.FakeQuantSTE`'s forward equals `d2l.fake_quant`'s output bit for bit;
its backward matches the closed-form clipped indicator and LSQ rule against
a hand-computed tensor; `d2l.FakeQuantLinear` with `learn_scale=False`
matches the detached-scale path and with `learn_scale=True` gives a
nonzero, finite gradient on the scale; `d2l.kd_loss` agrees with
`F.kl_div` on logits at the stated temperature;
`d2l.ternary_absmean` returns values in $\lbrace -\gamma, 0, \gamma \rbrace$
and is exact on multiples of $\gamma$; `d2l.quant_mx` is exact on grid
values, idempotent under a second application, and its NMSE ratios reproduce
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision)'s
0.0091/0.0089 and 1.5× comparisons on Gaussian blocks; `d2l.decode_mxfp4`
inverts a synthetic `pack` of the same layout and rejects a wrong scale
exponent; the range-request reader returns the same bytes for the layer-0
tensors as the header promises; and `d2l.qat_export` passes the exactness
check of [Conversion and the Exactness Check](#qat-convert) on F's final
state.

The reused pieces are `d2l.fake_quant`, `d2l.pack_int4`,
`d2l.effective_bits`, `d2l.replace_linears`, `d2l.window_nll`,
`d2l.calib_tokens` and `d2l.compression_row` from
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), `d2l.quantize_model_gptq` from
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), `d2l.kd_loss` from
[Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation), `d2l.add_lora` from
[Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora), `d2l.load_qwen3` from
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint),
`d2l.paired_bootstrap` and `d2l.EvalSuite` from
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), and
`d2l.fake_quant_fp4` and `d2l.block_nmse` from
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision). The
additions are `d2l.FakeQuantSTE`, `d2l.FakeQuantLinear`, `d2l.quant_mx`,
`d2l.decode_mxfp4`, `d2l.read_safetensors`, `d2l.qat_export` and
`d2l.ternary_absmean`. The artifacts are the training logs
`lm-c11-qat-log-qwen3-0p6b`, the gpt-oss layer-0 statistics
`lm-c11-gptoss-l0-mxfp4-stats`, the exported INT4 checkpoint when it fits
under 100 MB (`lm-c11-qwen3-0p6b-qat-w4g128`), and one
`d2l.compression_row` per configuration appended to
`data/compression_report.jsonl`, labelled simulated except the timed
conversion row.

<!-- Figure slot: fig_lm_qat_ste: a three-bit staircase over [-6, 6] with the true derivative, the straight-through derivative and the scale derivative. -->
<!-- Figure slot: fig_lm_mx_formats: one block of 32 values under MXFP4 and one of 16 under NVFP4: elements, shared scale, the clipping region. -->
<!-- Figure slot: fig_lm_qat_arms: WikiText-2 perplexity bars with paired-interval error bars for arms A to G at INT4 (and INT3 under FULL). -->

### The Arms and the Protocol <a id="qat-arms" name="qat-arms"></a>

The table holds the model, the data, the step budget and the weight grid
fixed and varies what is trained. The INT4 arms quantize the body at group
128 with the asymmetric layout of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) — 4.25
effective bits — and leave activations and the embedding and head in BF16;
the INT3 rows under `FULL=True` repeat the same arms at three bits with the
learning rates picked at INT4. Seed 0 is the main draw; seed 1 retrains the
best of E, F and G with a redrawn data order and re-runs the GPTQ comparator
with calibration seed 1. The rightmost column is the INT3 repeat, run for
seed 0 only.

<a id="tab_lm_qat_arms" name="tab_lm_qat_arms"></a>

| arm | recipe | INT4 ppl, seed 0 | INT4 ppl, seed 1 | INT3 ppl (`FULL`, seed 0) |
|---|---|---|---|---|
| A | BF16 base | 16.21 | — | — |
| B | BF16 control, same loop and tokens | 15.73 | — | — |
| C | round-to-nearest | 19.84 | — | 68.4 |
| D | GPTQ ([Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)) | 17.62 | 17.58 | 27.1 |
| E | D + LoRA rank 32, base codes frozen | 17.47 | 17.50 | 25.6 |
| F | D + full-weight QAT: clipped STE, LSQ per-group scales | 17.36 | 17.39 | 23.4 |
| G | D + QAT distillation: `d2l.kd_loss` vs BF16 teacher, $\tau = 2$ | 17.09 | 17.13 | 21.8 |

The protocol is the one of [The Fair Comparison](#qat-fair) written out:
300 steps of four 2,048-token sequences (about 2.5 million tokens, about two
minutes per run), AdamW, the two-point learning-rate grid
$\lbrace 2 \times 10^{-5}, 1 \times 10^{-4} \rbrace$ chosen on the held-out
FineWeb-Edu validation slice — the selected rates are $10^{-4}$ for E and
$2 \times 10^{-5}$ for F, G and the control B — the same slices in the same
order for every arm, and E, F and G initialized from D's dequantized
weights. Every perplexity is paired over the same non-overlapping
2,048-token WikiText-2 test windows with `d2l.paired_bootstrap` for the
interval and the half-width printed beside the table. The INT4 differences
have half-widths of about 0.05; the ordering G below F, F below E, E below D
holds in both seeds with margins of 0.27, 0.11 and 0.15 perplexity (seed 0)
and 0.26, 0.11 and 0.08 (seed 1), every one of them above the half-width. The
control B at 15.73 sits 1.36 below the best trained arm and 0.48 below the
base A, which is the domain adaptation the control exists to separate from
quantization awareness.

Two of the arm's diagnostics are worth quoting. After 300 steps the median
per-layer displacement $\lVert W - W\_0 \rVert\_F / \lVert W\_0 \rVert\_F$
is 0.4 percent for F and 0.5 percent for G — small updates, as the learning
rate suggests — while the fraction of codes that differ from the initial
nearest rounding reaches 5.1 percent for F and 6.4 percent for G, rising
quickly over the first 50 steps and flattening after about 150. The learned
group scales move by a median of 0.7 percent (F) and 0.9 percent (G) from
their absmax initialization. The picture is a training that moves latent
weights across rounding boundaries near the code midpoints and slides the
grid a little, rather than one that rewrites the model; the adapter arm E has
no code change by construction, and its gain over D is the smaller one the
fixed-code argument predicts. The INT3 rows show the coarser grid leaving
more for the training to recover: F's margin over D widens from 0.26 to 3.7
perplexity and G's from 0.53 to 5.3 (seed 0, both above the paired interval),
the direction LLM-QAT and ParetoQ report for training-aware quantization as
the width drops.

The block-format arms are weights-only post-training quantizations of
Qwen3-0.6B and Qwen3-1.7B, round-to-nearest onto each format's grid, with
the activation and the embedding and head in BF16; the two INT4 rows use one
fp16 scale per group (a symmetric grid, $s = \mathrm{amax}/7$) so that the
effective bits match the block formats exactly.

<a id="tab_lm_qat_block" name="tab_lm_qat_block"></a>

| weight format (effective bits) | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| BF16 | 16.21 | 11.42 |
| INT8 per-channel (about 8.0) | 16.26 | 11.46 |
| MXFP8 (8.25) | 16.29 | 11.48 |
| INT4 group 64, fp16 scale (4.25) | 18.12 | 12.71 |
| MXFP4 (4.25) | 18.47 | 12.96 |
| INT4 group 32, fp16 scale (4.5) | 18.20 | 12.74 |
| NVFP4 (4.5) | 17.92 | 12.62 |

At matched effective bits, MXFP4 sits above INT4 group 64 on both models —
by 0.35 perplexity on Qwen3-0.6B and 0.25 on Qwen3-1.7B, intervals excluding
zero in both — which is the power-of-two scale's clipping and coarse grid
showing at the checkpoint level; NVFP4 sits below INT4 group 32 on both, by
0.28 and 0.12, the E4M3 scale and the finer block of 16 buying the
improvement; and MXFP8 stays within 0.03 and 0.02 of INT8 per-channel, the
"eight bits are nearly free for weights" statement of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) restated in the block-scaled family.
The table is simulated (fake quantization), weight-only, and claims no speed.

### Production Settings and Libraries <a id="qat-defaults" name="qat-defaults"></a>

The notebook's recipe is one point in a small space of settings that
libraries and released recipes choose differently; the entries below are
read as text from the published documentation and configuration files on
the date the notebook prints, without downloading weights, in the manner of
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s production table.

**torchao** carries a prepare-and-convert quantization-aware training flow:
a prepare step swaps the linear layers for fake-quantized equivalents that
run the clipped straight-through estimator with per-group scales, the
ordinary training loop runs on the latent weights, and a convert step packs
the trained state into the quantized tensor subclass that the inference
kernels read. Its configuration API changes between releases, so the
notebook pins the version and gates every library row with a try/except that
marks the row `n/a`; the comparison of the book's `d2l.qat_export` against
torchao's converted weights on one layer is an optional cross-check, not a
row of the table. **NVIDIA Model Optimizer** provides FP8 and NVFP4
quantization and quantization-aware distillation in a vendor library, read
only here, as the production home of the NVFP4 route; **llm-compressor**
carries calibration-and-deployment workflows around the same formats and is
read for its defaults. **LLM-QAT** is the source of the data-free
quantization-aware distillation recipe behind the open exercise, and
**ParetoQ** the source of the training-aware comparisons across one to four
bits that the three-bit direction rests on. The **BitNet** inference code is
the reference for the ternary exercise, not a format of this section.

Three differences from the notebook's arms are worth naming. The vendor
recipes usually quantize both weights and activations (W4A4 or W8A8) and
learn or sweep the activation quantizers as well; this section's QAT arms
are weight-only INT4 with BF16 activations, so their gains are a lower bound
on what a full W4A4 recipe requires. The released four-bit models are much
larger than Qwen3-0.6B, where a two-minute budget and a 300-step run can
move the model only a little; the notebook reports the small model's numbers
and does not project them to scale. And the formats differ: the arms train
through the integer grid of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), while the
deployment formats of [The Arms and the Protocol](#qat-arms)'s second table
are the block-scaled MXFP4 and NVFP4; training through an MX format is a
different optimisation, with the format's own clipping and scale rule, and
is an open question below rather than a measured row.

### Related Methods and Contrasts <a id="qat-relations" name="qat-relations"></a>

The section's method sits beside the chapter's post-training methods and
behind it, among the training-aware relatives; each relative changes one
thing.

**Post-training quantization** — round-to-nearest of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference), the rescaling of
[Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers), GPTQ of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)
and the rotations of [Section 28.4](#sec_lm_rotations) — fixes the weights
and chooses codes, scales or a basis for them. Quantization-aware training
leaves the grid and the data and moves the weights; the two compose in
either order, and the rotation of [Section 28.4](#sec_lm_rotations) followed
by QAT is a natural pairing — the rotation makes the coordinates incoherent
so the grid has less to represent, and the training moves what remains —
that this section does not measure. At INT4 the post-training gap that GPTQ
leaves on Qwen3-0.6B (1.41 over BF16) is only partly closed by 300 steps
(0.26 for F, 0.53 for G); at INT3 the same budget closes 3.7 and 5.3 of a
large gap, which is the regime where training-aware methods are usually
reported.

**Adapters on frozen quantized weights** of
[Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora) and
[Section 24.5](24_chapter_lm-07-finetuning.md#sec_lm_qlora) are arm E: the
packed base is frozen, a rank-32 adapter per linear carries the update, and
the quantization codes and scales cannot change. E is the cheapest trained
arm and the one whose ceiling is structural — it can correct the error the
codes commit but not reassign a code — so its position below F and above D
is the measured form of the distinction between adapting around an error and
changing it.

**Knowledge distillation** of [Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation) is arm G
with a quantizer in the student's forward pass; the soft target is the same
forward KL with temperature, and what the quantization adds is a student
whose logit perturbations are largest where the teacher's distribution has
near-ties. **Low-precision pretraining** — the subject of
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision) —
trains a model from scratch in MXFP4 or NVFP4 with the straight-through
estimator and stochastic rounding, the same estimator family applied for
the whole training run rather than for 300 steps after a BF16 pretraining;
the Nemotron 3 report's quantization-aware distillation is the middle
route, a BF16 teacher and an NVFP4 student trained on far more tokens than
this notebook's budget. **Ternary quantization** (BitNet b1.58) is the
extreme of the last point: its models are trained through the absmean
quantizer from the start, and post-training a 16-bit model onto the ternary
grid is not the same method. **Pruning** of [Section 28.6](#sec_lm_pruning)
is training-aware compression on a different axis: its masks are chosen by
the reconstruction sweep, and the recovery training that follows the mask
uses the same latent-weight machinery as F, with the mask fixed and the
weights free.

### Limits of the Evidence <a id="qat-limits" name="qat-limits"></a>

The evidence is one model, one budget and one grid. The model is Qwen3-0.6B,
small enough that its four-bit gap is large and its two-minute training can
move only a little; the budget is 300 steps and about 2.5 million tokens,
with the learning rates selected on one held-out FineWeb-Edu validation
slice; the grid is the integer INT4 group 128 of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq),
weight-only, with activations and the embedding and head in BF16. The INT4
margins of the trained arms over GPTQ — 0.26 for F and 0.53 for G — are
small against the 1.36 that still separates them from the BF16 control B,
and they are the result of this run: the paired interval is quoted, the
seed-1 repeat covers the best arms, and the interval-selected ordering rules
stand, but the INT3 rows are seed 0 only and the seed-1 repeat does not
cover the control B or the round-to-nearest arm. The training is simulated
(fake quantization): the quality is the packed checkpoint's quality and the
kernel timing is one real int4 row with the format emulated in BF16, so no
speed is claimed for the trained model as a whole. The block-format table is
weights-only post-training round-to-nearest, without GPTQ and without
training through the MX formats; the gpt-oss inspection reads released MXFP4
tensors and cannot compare them with a BF16 twin; and the native four-bit
hardware path of Blackwell has not run in the book. A reader with a
different model, a larger token budget or a W4A4 recipe should expect the
magnitudes to move, and the section's qualitative claims — the control
matters, the fixed-code adapter has a ceiling, the coarser grid leaves more
for training, the power-of-two scale costs more than the E4M3 scale at
matched bits — are the transferable ones.

### Open Questions <a id="qat-open" name="qat-open"></a>

**Training through the block-scaled formats.** The QAT arms train through
the integer grid while the deployment formats are MXFP4 and NVFP4. A student
trained with MXFP4's power-of-two scale and its clipping in the forward
pass — with the clipped maximum's gradient, the scale exponent's jumps of
two, and stochastic rounding as an option — is a different optimisation from
F and G; whether it recovers the 0.25 to 0.35 perplexity that MXFP4 loses to
INT4 group 64 at matched bits is the open measurement the block-format table
sets up.

**Quantization-aware training after a rotation.** The rotation of
[Section 28.4](#sec_lm_rotations) makes the coordinates incoherent and the
training moves the weights; a rotated model trained through a W4A4 integer
grid combines the two, and whether the training recovers more or less when
the outliers have already been spread is not measured by either section.

**Larger models and longer budgets.** The 0.6B model at 300 steps is the
smallest end of the range. The open arm is the same table on Qwen3-8B (the
widths admit the Hadamard orders of [Section 28.4](#sec_lm_rotations)) with
the token budget that the scale makes necessary, and the question of how the
INT4 gap to the BF16 control closes with the number of tokens rather than
with the step count of a two-minute run.

**Data-free distillation at three bits.** The open exercise compares the
LLM-QAT recipe — text generated by the BF16 model itself, soft targets over
the generated tokens — with G's FineWeb-Edu distillation at INT3 and a
matched token budget. Whether generated text is enough when the grid is
coarse, and where it fails, is not settled here.

**Training through pruning and quantization together.** The pruning of
[Section 28.6](#sec_lm_pruning) fixes a mask and trains the remaining weights
to recover; a mask whose zero is a grid point and a quantizer in the same
forward pass is the combination of the chapter's two training-aware axes,
and the interaction between the sparsity and the learned scales is open.

**Mixture-of-experts training.** In a sparse model each expert sees a
fraction of the tokens; whether the LSQ scale of an expert's group needs its
own learning-rate normalization, and how quantization-aware distillation
behaves when the teacher routes differently from the quantized student, are
the questions gpt-oss-20b's expert layout raises and this section's dense
0.6B arms do not answer.

### A Checklist for a QAT Run <a id="qat-checklist" name="qat-checklist"></a>

1. **Fix the format and layout before training**: bit width, group size,
   symmetric or asymmetric, storage dtypes of the scale and zero, and which
   tensors stay in 16 bits. Print `d2l.effective_bits`; for a block format
   name the block size and the scale format (MXFP4 and NVFP4 are different
   numbers).
2. **Label the estimator** on every row: detached absmax scale with the
   identity STE, or learned scales with the LSQ rule, or a learned zero
   point besides. Pick the scale's learning-rate factor once and print it.
3. **State the starting point** and initialize consistently: the latent
   weights and scales from the GPTQ checkpoint's dequantized weights or from
   the BF16 base, with the embedding and head in BF16; E, F and G sharing D's
   initialization is what makes their differences training differences.
4. **Match the comparison**: same tokens in the same order, same steps and
   optimizer, same learning-rate grid chosen on validation and never on the
   test windows, and the **BF16 control** trained with the same loop. Without
   the control the domain adaptation is credited to quantization awareness.
5. **Budget the memory**: count 16 bytes per latent parameter for weights,
   gradients and two AdamW moments (9.6 GB for 0.6B), use BF16 autocast and
   activation checkpointing, record the peak against the device, and if the
   slot is exceeded use an 8-bit optimizer or accumulation to the same tokens
   — and apply the same choice to the control.
6. **Log the diagnostics**: per-layer displacement, the fraction of codes
   that changed from the initial rounding, and the learned scales' drift. A
   training that reports a gain with zero code change is an adapter-style
   gain, not a grid reassignment.
7. **Convert and check before timing**: `d2l.qat_export`, exact equality of
   the dequantized packed weights with the fake-quantized forward weights,
   codes in range, logits equal to BF16 rounding; then time one layer with
   the int4 kernel of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) and label the
   row **real kernel, emulated format**.
8. **Keep the hardware honest**: MXFP4 and NVFP4 arithmetic is native only
   on Blackwell; on Ada, Hopper and A100 the arithmetic is emulated and at
   best the storage is native. Never call an emulated run native FP4 and
   never claim speed from a fake-quantized path.
9. **For a released block-scaled file**, read the header, count the
   parameters by dtype, compute the effective bits for the whole checkpoint
   rather than the label, and inspect a layer's codes and scales by range
   request; do not treat a re-quantized copy of MXFP4 experts as the
   training recipe.
10. **Report fairly**: paired intervals over windows, both seeds where an
    ordering is claimed, the across-seed range printed, the acceptable null
    result stated when the intervals straddle zero, and one
    `d2l.compression_row` appended to `data/compression_report.jsonl` with
    the simulated label where it applies.

### What the Section Establishes <a id="qat-closing" name="qat-closing"></a>

Training through a quantizer needs a gradient for a staircase whose true
derivative is zero: the clipped straight-through estimator sets the weight
gradient to one inside the clipping range and zero outside, the derivative of
the clamped identity surrogate, and with absmax scaling and clip ratio one
the range covers the group so the gradient is the identity everywhere. The
LSQ rule adds learnable scales: inside the range the scale gradient is the
quantization residual $k - (w - z)/s$, outside it is the plateau slope $-n$
or $p$, so clipped entries receive a zero weight gradient and a nonzero
scale gradient. The estimator is a surrogate for the forward staircase, not
its derivative, and a number should say which surrogate produced it. A fair
comparison needs matched tokens, steps and data order, learning rates chosen
on validation, a BF16 control trained with the same loop so that domain
adaptation is not credited to quantization awareness, and adapters on the
frozen quantized base as the third arm, whose fixed codes bound what they
can recover. Quantization-aware distillation replaces the hard label with
the forward KL against the frozen BF16 teacher, the route the Nemotron 3
report describes for NVFP4; the notebook's G is that recipe at two minutes.

The deployment formats are block-scaled: MXFP4 stores E2M1 elements with a
power-of-two E8M0 scale per 32 values (4.25 bits) and clips a block's
maximum whenever its scale-unit value exceeds 6, which for a log-uniform
block maximum happens to 41.5 percent of blocks with an RMS clip error of
about 15 percent; NVFP4 stores E2M1 with an E4M3 scale per 16 values under
one fp32 tensor scale (4.5 bits) and clips only through the scale's rounding;
MXFP8 stores E4M3 elements with the power-of-two scale per 32 (8.25 bits).
A model released in MXFP4 stores only some of its tensors that way: gpt-oss-20b's
expert matrices are MXFP4 at 4.25 bits while its attention, router, embedding
and head are BF16, so its 20.9 billion parameters average 5.26 bits and the
file is about 13.7 GB, not 11.1 GB; the notebook reads layer-0 experts by
range requests and checks the code and exponent histograms against the
derivation. Ternary weights (BitNet b1.58) are the training-from-the-start
extreme of the family, the absmean quantizer being a non-optimal but trained
rule. The notebook's integer-grid arm table at INT4 group 128 moves Qwen3-0.6B
from GPTQ's 17.62 to 17.36 with full-weight QAT and 17.09 with distillation
(BF16 base 16.21, BF16 control 15.73); the margins widen at INT3 to 3.7 and
5.3; MXFP4 sits above INT4 group 64 at matched bits and NVFP4 below INT4
group 32; and every quality number is simulated with no speed claimed; a fake-quantized perplexity becomes a deployed result only after
conversion, the exactness check and the kernel timing.

### Notation for This Section <a id="qat-notation" name="qat-notation"></a>

| symbol | meaning |
|---|---|
| $W$, $\hat W = Q(W)$ | latent full-precision weight and its fake-quantized image |
| $s$, $z$ | group scale and zero point |
| $-n$, $p$ | lower and upper clipping bounds in code units; $n = p = 2^{b-1}-1$ symmetric |
| $u = (w - z)/s$, $k$ | weight in grid units and its clipped integer code |
| $\partial \hat w/\partial w$ | clipped straight-through derivative: 1 inside, 0 outside |
| $\partial \hat w/\partial s$ | LSQ scale derivative: $k - u$ inside, $-n$ or $p$ outside |
| $\kappa = 6/r$ | MXFP4 coverage of the block maximum in grid units |
| $r = \mathrm{amax}/s$ | block maximum in scale units |
| $\gamma$ | absmean ternary scale |
| $\tau$ | distillation temperature |
| A–G | the arms of the QAT table |

### Reading the Section's Claims <a id="qat-reading" name="qat-reading"></a>

The section makes four kinds of statements, and they carry different
warrant. The **identities** — the clipped weight derivative as the gradient
of the clamped identity, the identity gradient under absmax scaling with
clip ratio one, the LSQ scale derivative $k - u$ inside the range and the
plateau slopes outside, the MXFP4 coverage $\kappa = 6/r$ and the log-uniform
clip probability $\log(4/3)/\log 2$ with its error integrals, and the
effective-bit accounting of the formats and of gpt-oss-20b — are
derivations, and the hand cases of [Worked Cases](#qat-worked) check them on
numbers small enough to recompute. The **implementation checks** —
`d2l.FakeQuantSTE` against the closed-form gradient, `d2l.FakeQuantLinear`'s
two scale modes, `d2l.quant_mx`'s on-grid exactness and NMSE ratios,
`d2l.decode_mxfp4`'s round trip, `d2l.kd_loss` against `F.kl_div`, and the
exact forward equality of `d2l.qat_export` — are exact to float tolerance
and fail loudly. The **model claims** — the perplexities of
[The Arms and the Protocol](#qat-arms) and the histograms of the gpt-oss
inspection — are measured through simulated (fake) quantization on
Qwen3-0.6B and 1.7B with paired intervals over 2,048-token WikiText-2
windows, two seeds where an ordering is claimed, and the BF16 control B; the
one timed row is a real int4 kernel and labelled **real kernel, emulated
format**. The **directions from the literature** — that training through the
quantizer beats post-training quantization by more as the grid coarsens
(LLM-QAT, ParetoQ), that MXFP4's power-of-two scale costs more than NVFP4's
E4M3 scale (the NVFP4 recipe, and the scale-format comparisons of
[Section 21.3](24_chapter_lm-04-pretraining.md#sec_lm_low_precision)), that
a BF16 control is needed to separate domain adaptation from quantization
awareness, and that ternary models are trained with their quantizer from the
start (BitNet) — are stated where the section's measurement agrees with the
citation; the magnitudes are the notebook's. The Nemotron 3 report's route
is quoted as the report states it, not reproduced; the native Blackwell path
is named as unrun; and the places where the section reports a limit — the
small INT4 margins, the seed-0-only INT3 rows, the weights-only block-format
table — say so.

### Summary <a id="summary-5" name="summary-5"></a>

- Quantization-aware training keeps a full-precision **latent weight** $W$,
  computes $\hat W = Q(W)$ in the forward pass, and trains $W$ through a
  straight-through estimator for the rounding; post-training quantization
  fixes the weights and chooses codes and scales, QAT moves the weights (and
  optionally the scales).
- The clipped STE has weight gradient 1 inside $[-ns, ps]$ and 0 outside,
  the gradient of the clamped-identity surrogate; with absmax scaling and
  clip ratio one the range covers the group and the gradient is the identity
  everywhere. The LSQ refinement makes the scale learnable: scale gradient
  $k - u$ (the quantization residual) inside and $-n$ or $p$ outside, so
  clipped entries get zero weight gradient and a nonzero scale gradient.
- A fair comparison matches tokens, steps, optimizer and data order, chooses
  learning rates on validation, and trains a **BF16 control** on the same
  tokens: on Qwen3-0.6B it moves the base from 16.21 to 15.73, so 0.48
  points are domain adaptation and not quantization awareness. Adapters on
  frozen quantized weights (arm E) cannot change the codes and sit above
  full-weight QAT (F) at 17.47 against 17.36.
- Quantization-aware distillation (G) uses `d2l.kd_loss` against the frozen
  BF16 teacher at temperature 2, and reaches 17.09; the Nemotron 3 report
  describes the same route to NVFP4. The INT4 ordering in both seeds is
  G below F below E below D (17.62), and at INT3 the margins widen to 3.7
  (F) and 5.3 (G); all are simulated and no speed is claimed.
- The block-scaled formats use the E2M1 element grid: **MXFP4** has a
  power-of-two E8M0 scale per 32 values (4.25 bits) and clips the block
  maximum when $r = \mathrm{amax}/s \gt 6$ (41.5 percent of log-uniform
  blocks, coverage $\kappa = 6/r$); **NVFP4** has an E4M3 scale per 16
  values under one fp32 tensor scale (4.5 bits); **MXFP8** has E4M3 elements
  with the power-of-two scale per 32 (8.25 bits). At matched effective bits
  MXFP4 is above INT4 group 64 and NVFP4 below INT4 group 32; MXFP8 is
  within hundredths of INT8 per-channel.
- A model "released in MXFP4" stores only some tensors that way: gpt-oss-20b
  keeps its expert matrices in MXFP4 (4.25 bits) and attention, router,
  embedding and head in BF16, so its 20.9 billion parameters average
  5.26 bits and the file is about 13.7 GB. The notebook reads layer-0
  experts by HTTP range requests (about 0.45 GB), decodes them with
  `d2l.decode_mxfp4`, and compares the histograms with the derivation.
- Four-bit arithmetic is native only on Blackwell; on Ada, Hopper and A100 it
  is emulated, and no result of this section is called native FP4. A
  fake-quantized perplexity is not a deployed result: `d2l.qat_export` must
  reproduce the fake-quantized forward exactly before one layer is timed
  with [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)'s int4 kernel.
- Ternary weights (BitNet b1.58) use the absmean scale and are trained with
  the quantizer in the loop from the start; post-training a 16-bit model to
  ternary is not that method. The memory of full-weight QAT is 16 bytes per
  latent parameter (9.6 GB for 0.6B), with an 8-bit optimizer as the fallback.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **(check) The identity gradient and what a learned scale changes.** Show
   from the definition of the clipped straight-through estimator that with
   absmax scaling and clip ratio one the weight gradient is the identity on
   every entry of the group. Then let the scale be a parameter and compute
   the weight and scale gradients for an entry inside the range and one
   above it; say which entries receive a nonzero scale gradient and which a
   nonzero weight gradient.
1. **(check) What "released in MXFP4" stores.** From the gpt-oss-20b tensor
   shapes, count the parameters in experts, attention, router, embedding and
   head, state which groups are stored in four bits and which in BF16, and
   compute the effective bits per parameter and the file size. Why is the
   file not $20.9 \times 4.25 / 8$ GB?
1. **(derive) The MX scale rule.** With $s = 2^{\lfloor \log\_2 \mathrm{amax}\rfloor - 2}$
   and $r = \mathrm{amax}/s$, express the coverage $\kappa = 6/r$ as a
   function of the mantissa of the block maximum, derive the clipping
   condition and the relative error of the clipped maximum, and show that
   for a log-uniform block maximum the clip probability is
   $\log(4/3)/\log 2 \approx 0.415$. Evaluate the expected squared relative
   clip error over all blocks and conditional on clipping.
1. **(derive) The optimal ternary quantizer.** For a standard Gaussian
   weight and levels $\lbrace -\alpha, 0, \alpha \rbrace$ with threshold
   $t$, derive the optimality conditions $t = \alpha/2$ and
   $\alpha = \varphi(t)/(1-\Phi(t))$, solve them numerically ($t \approx 0.612$,
   $\alpha \approx 1.224$), compute the minimum mean squared error (about
   0.190$\sigma^2$), and compare it with the absmean rule's $\gamma =
   \sqrt{2/\pi}$ and its error (about 0.264$\sigma^2$).
1. **(measure) The flipped-code fraction.** From arm F of the notebook, plot
   the fraction of codes that differ from the initial nearest rounding
   against training step for two learning rates (the two points of the
   grid), and say whether it saturates before 300 steps. Repeat for G and
   explain the ordering of the two curves from the loss each minimizes.
1. **(measure) Recovery from an MXFP4 post-training model.** Quantize
   Qwen3-0.6B's weights to MXFP4 with `d2l.quant_mx`, then run 100 steps
   with the MX quantizer in the forward pass (the clipped maximum obeying
   the format's clipping rule), and compare with 100 steps through the INT4
   group-64 grid at the same 4.25 effective bits. Report the perplexities
   and the code and exponent drift.
1. **(open) Data-free quantization-aware distillation.** Implement the
   LLM-QAT recipe — the BF16 model generates its own continuations and the
   student is distilled on the teacher's soft targets over them — and compare
   it with arm G's FineWeb-Edu distillation at INT3 under a matched token
   budget. Report the perplexity, the paired interval and which kinds of
   tokens the generated data lacks.
1. **(check) The conversion exactness trap.** The learned scale is a float32
   parameter during training and a BF16 value in the file. Explain why
   casting it after the last forward pass can change codes and break the
   exactness check of [Conversion and the Exactness Check](#qat-convert), and
   give the two repairs the section names.

## Pruning and Sparsity <a id="sec_lm_pruning" name="sec_lm_pruning"></a>


In [Reconstruction-Based Quantization](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) the column sweep fixed one weight at a time and let the rest compensate, and the reader saw that a layer's weights are far from uniform: most of them are small, and a few columns carry much of the output. The opening cell of this section takes that fact literally. It loads Qwen3-1.7B in BF16, sets half of the body's weights to zero by magnitude, and prints two numbers. The WikiText-2 perplexity is 318.4 against the dense model's 11.42: the model is ruined. The decode tokens per second are 148.1 against 148.0: nothing changed, because a zero in a dense BF16 matrix is still a BF16 number that the kernel reads and multiplies by. Removing a weight changes the model only if the mask is chosen well, and it changes the speed only if the pattern of removal is one the hardware or the dense kernel can skip.

The questions of this section are which weights can go, which patterns of zeros a kernel can actually skip, and how the choice of pattern trades quality for measured speed. Four granularities answer the first two: unstructured sparsity, which removes any weights and changes nothing until a sparse kernel exists to skip them; the 2:4 semi-structured pattern, two nonzeros in every group of four along the input dimension, which sparse tensor cores read and which carries its own metadata; channel or neuron pruning, which removes whole rows or columns and produces a smaller dense matrix; and whole-block depth pruning, which removes transformer blocks. The saliency questions — magnitude, Wanda's weight-times-activation-norm score, and SparseGPT's reconstruction sweep with a zero grid — decide which weights go at unstructured and 2:4 densities. The closing question is what recovers a model that has lost whole layers, and the answer the notebook measures is distillation from the original model, limited by the capacity of the recovery it is given.

### Four Granularities of Removal <a id="prune-granularities" name="prune-granularities"></a>

A pruning method is a pair: a **mask** that says which weights become zero, and a **pattern** that the storage format and the kernel agree on. The mask decides quality; the pattern decides whether the quality is bought with any speed at all. The figure `fig_lm_prune_patterns` draws the four granularities on one weight matrix with, beneath each, the bytes it stores and the kernel it needs; the table is the same information in words.

<a id="tab_lm_prune_patterns" name="tab_lm_prune_patterns"></a>

| granularity | pattern | what changes in bytes | what changes in arithmetic | kernel |
|---|---|---|---|---|
| unstructured | any selected weights per row | nothing in a dense layout; compressed indices save bytes but a dense GEMM cannot skip them | nothing on a dense kernel | sparse formats rarely beat dense for LLM shapes |
| 2:4 semi-structured | exactly two nonzeros in each group of four consecutive inputs | 36 bits per group of four BF16 weights: 9 bits per weight, ratio 0.5625 | sparse tensor cores run at twice the dense rate on the structured groups | cuSPARSELt or CUTLASS; compute capability 8.0 or higher |
| channel or neuron (structured width) | whole columns or rows of a matrix; whole MLP neurons | bytes fall in proportion to the parameters removed | smaller dense matrices, faster on every GEMM | any dense kernel |
| whole block (depth) | entire transformer blocks | bytes fall in proportion to the blocks removed | fewer layers, faster on every kernel | any dense kernel |

The first line is the lesson the opening cell taught. Setting weights to zero in the dense tensor changes the values and not the shape: a $d \times d$ matrix with half its entries zero is still $d^2$ numbers, read and multiplied at the dense rate. A mask changes speed only when the zeros are stored implicitly — as indices or as a fixed pattern — and the kernel that reads them knows how to skip. Unstructured sparsity has no such kernel that wins for the matrix shapes of a language model; a sparse format like CSR stores the nonzeros and their indices, and for a dense-ish matrix the index traffic and the irregular gather cost more than the multiplies saved. The 2:4 pattern was defined for a kernel: the sparse tensor cores of NVIDIA GPUs since Ampere accept two nonzeros per four consecutive elements along the input dimension, with a 2-bit index for each nonzero that metadata; the arithmetic doubles and the bytes fall to 0.5625 of dense BF16. Channel and neuron pruning remove the smallest unit that a dense matrix can have and still be a matrix: the resulting layer is a dense smaller GEMM, so it speeds up decode, prefill, batch one and large batches alike, with no special kernel. Depth pruning removes the coarsest unit and has the same property. The section's results are organized by these four: unstructured and 2:4 in the quality part, 2:4 and structured in the speed part, structured in the recovery part.

The table's columns are two questions that are often confused. A pattern
changes **bytes** when the storage format can represent the zeros implicitly;
it changes **arithmetic** when the kernel that reads the format multiplies
fewer values or multiplies them at a higher rate. Unstructured sparsity
changes neither on the dense kernels available for these shapes: its quality
result is real and its speed result is nothing. The 2:4 pattern changes both
— the compressed byte count and the sparse tensor cores' doubled rate — and
pays with metadata and a restricted mask. Channel and depth pruning change
both through smaller dense matrices, at the price of leaving the dense GEMM
world intact and requiring recovery training to make the removal affordable.
When a paper reports "no speedup" for structured pruning on a GPU, the
statement is usually about the dense kernel the unstructured pattern cannot
use; when a paper reports a "2× speedup" for unstructured pruning, the
statement is usually about a sparse format whose index traffic the dense
shapes do not repay. The four rows of the table are the four places a
reader can stand: the rest of the section fills each row with numbers and
names the kernel in question.

### Saliency: Magnitude, Wanda and SparseGPT <a id="prune-saliency" name="prune-saliency"></a>

**Magnitude** scores a weight by its absolute value, $s\_{ij} = \lvert W\_{ij} \rvert$, and removes the smallest scores. It needs nothing but the weight and can be computed in a single pass; it is the baseline every other saliency measure is measured against. The opening cell's ruined model is magnitude pruning applied across the layer: magnitude is not comparable across output rows, because one row's weights may be an order of magnitude larger than another's, so a global threshold removes most of the small-scale rows and almost none of the large ones. The first correction is structural: prune **per output row**, each row keeping its own top fraction. Rows of a linear layer contribute independently to the output (that is the same row independence that made [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s Hessian shared across rows), and each row has its own scale; comparing a weight only with weights of the same row is the minimum a saliency score must respect.

**Wanda** (Sun et al.) adds the input's scale to the magnitude. Its score for weight $w\_{ij}$, the weight connecting input channel $j$ to output row $i$, is

$$S\_{ij} = \lvert w\_{ij} \rvert \cdot \lVert x\_j \rVert\_2, \qquad \lVert x\_j \rVert\_2 = \sqrt{\sum\_t x\_{tj}^2},$$

the weight's magnitude multiplied by the norm of the input channel it reads, over the calibration tokens; the score is compared within row $i$ only. In the notation of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), $\lVert x\_j \rVert\_2^2 = H\_{jj}$, the diagonal entry of the layer's Hessian, so Wanda is the square root of $w\_{ij}^2 H\_{jj}$: the loss increase of zeroing weight $ij$ when only the diagonal of $H$ is kept. The name stands for weight and activation norm; the computation needs one pass to collect the per-channel activation norms (`d2l.collect_input_stats` of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers) already records them, or the diagonal of `d2l.accumulate_hessian`) and then a sort per row. Wanda does **no update**: after a weight is masked, no remaining weight moves and no compensation is computed; the score is a closed form and the pruning is one-shot. The paper's observation is that this closed-form score, with the per-row comparison, matches or beats magnitude by a wide margin at high unstructured sparsity, and the notebook measures the same direction on Qwen3-1.7B.

**SparseGPT** (Frantar and Alistarh) is the reconstruction method of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) with a **zero grid**: a weight is either kept or set to zero, so the grid has the single point $\lbrace 0 \rbrace$ besides the free value, and the Optimal Brain Surgeon sweep chooses the columns, quantizes each to its nearest grid point (which is zero when the error is smaller than keeping it at the fixed mask position or the mask requires it), and lets the columns not yet fixed compensate. The sweep is the same Cholesky sweep with the same Hessian $H = X^\top X$ and the same damping; the section restates only the one sentence that changes — zeroing a weight is rounding to a one-point grid besides zero, or fixing it at 0 with the OBS step — and does not re-derive the algorithm. The block version fixes a fraction of columns per output row in a block of columns, chooses the mask inside the block by the OBS cost while sweeping, updates the remaining columns of the block and the trailing columns, and proceeds block by block; with a block of 128 and a target sparsity, the sweep visits each block once. The paper's "true-sequential" option updates the trailing block after every column as the block-free sweep does, and the notebook runs the 28-block true-sequential sweep for its SparseGPT rows. Two consequences of the OBS reading follow and are the next subsection's derivation: the cost of setting weight $j$ to zero with no compensation is $w\_j^2 H\_{jj}$, which is the square of Wanda's score, and the cost with optimal compensation is $w\_j^2 / [H^{-1}]\_{jj}$, which is never larger. Magnitude drops the factor $H\_{jj}$; Wanda keeps the diagonal factor and drops the compensation; SparseGPT keeps both and pays with the Hessian accumulation and the sweep.

### What Zeroing Costs: Diagonal against Compensated <a id="prune-cost" name="prune-cost"></a>

Fix one output row of a layer and write the error $\delta = \hat w - w$ and the quadratic loss $\delta^\top H \delta$ of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq). Zeroing weight $j$ commits $\Delta = -w\_j$ at coordinate $j$. The two costs the saliency scores approximate follow from the OBS step.

**The uncompensated cost.** Keep every other coordinate at its value and set $\delta\_j = -w\_j$. The loss is

$$L\_{\text{no update}} = w\_j^2 H\_{jj},$$

the squared Wanda score, and magnitude keeps only the factor $w\_j^2$. The loss is exactly the energy of input channel $j$ seen through the weight's magnitude.

**The compensated cost.** The Optimal Brain Surgeon step of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq) moves every free weight by $\delta = (\Delta / G\_{jj}) G e\_j$ with $G = H^{-1}$, and costs $\Delta^2 / G\_{jj}$; with $\Delta = -w\_j$ the cost is

$$L\_{\text{comp}} = \frac{w\_j^2}{[H^{-1}]\_{jj}}, \qquad \delta\_k = -w\_j \frac{[H^{-1}]\_{kj}}{[H^{-1}]\_{jj}} \quad (k \neq j).$$

The two costs are ordered by a fact about positive definite matrices.

**The inequality.** For every $j$, $[H^{-1}]\_{jj} \ge 1/H\_{jj}$, with equality if and only if $e\_j$ is an eigenvector of $H$. The proof is Cauchy–Schwarz applied to the vectors $H^{1/2} e\_j$ and $H^{-1/2} e\_j$: $1 = (e\_j^\top e\_j)^2 = (e\_j^\top H^{1/2} H^{-1/2} e\_j)^2 \le (e\_j^\top H e\_j)(e\_j^\top H^{-1} e\_j) = H\_{jj} [H^{-1}]\_{jj}$. Equality holds when the two vectors are collinear, $H e\_j \propto e\_j$, which is the statement that column $j$ has no correlation with the other columns once $H$'s action is considered — for a covariance, that the input channel is uncorrelated with the rest. Multiplying the inequality by $1/[H^{-1}]\_{jj}$ gives $L\_{\text{comp}} \le L\_{\text{no update}}$: compensation never costs more than leaving the other weights alone, and the factor

$$\frac{H\_{jj}}{1 / [H^{-1}]\_{jj}} = H\_{jj}\\,[H^{-1}]\_{jj} \ge 1$$

is the reduction. When channel $j$ is strongly correlated with others, $[H^{-1}]\_{jj}$ is large — the conditional curvature of coordinate $j$ given the others is small — and the factor can be several times one. That correlation is exactly what Wanda cannot see: its score is the uncompensated cost, so it ranks a coordinate whose error could be cancelled by its neighbours as if the cancellation were impossible, while SparseGPT's sweep performs the cancellation.

**The smallest case.** Take two coordinates with $H = \begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}$, a correlation of 0.9 between the two input channels. Then $G = H^{-1} = \frac{1}{1 - 0.81}\begin{pmatrix} 1 & -0.9 \\ -0.9 & 1 \end{pmatrix} = \frac{1}{0.19}\begin{pmatrix} 1 & -0.9 \\ -0.9 & 1 \end{pmatrix} \approx \begin{pmatrix} 5.263 & -4.737 \\ -4.737 & 5.263 \end{pmatrix}$, and $H\_{11} [H^{-1}]\_{11} = 5.263$. Zeroing coordinate 1 with no update costs $w\_1^2 \cdot 1 = w\_1^2$; with compensation it costs $w\_1^2 / 5.263 = 0.19\\,w\_1^2$, a factor of 5.26 less, and the compensation moves coordinate 2 by $\delta\_2 = -w\_1 G\_{21}/G\_{11} = -w\_1 (-4.737/5.263) = +0.9\\,w\_1$. Checking directly: $\delta = (-w\_1, 0.9 w\_1)$ gives $\delta^\top H \delta = w\_1^2(1 - 2 \cdot 0.81 + 0.81) = 0.19\\,w\_1^2$. A third of the story is the correlation's direction: $+0.9 w\_1$ moves the neighbour up while the zeroed weight went from $w\_1$ to zero, cancelling the input's effect because the two channels move together.

**What the scores are.** The three saliency measures are three approximations to the same column of the cost table: magnitude uses $w\_j^2$; Wanda uses $w\_j^2 H\_{jj}$; SparseGPT computes the compensated column sequentially with the full inverse (or its Cholesky factor) and updates the remaining weights. The derivation also says what is shared and what is not: $H\_{jj}$ and $G\_{jj}$ depend only on the input channel, so across output rows a column's cost differs only through $w\_{ij}$, while within a row the weights compete on columns with different $H\_{jj}$. Comparing scores within a row is therefore the comparison that respects the shared Hessian; comparing them across rows mixes each row's weight scale with channel energies the rows share in common.

### The 2:4 Pattern and Its Bytes <a id="prune-24" name="prune-24"></a>

The **2:4 semi-structured** pattern keeps exactly two nonzeros in every group of four consecutive weights along the input dimension of each output row. The pattern is not a quality choice; it is the shape that the sparse tensor cores of NVIDIA GPUs since the Ampere generation multiply at twice the dense rate, with a dense-like GEMM interface: the compressed matrix stores, for each group of four, the two surviving 16-bit values and a 2-bit index for each of the two that says which of the four positions it occupies.

**The byte ratio.** Per group of four BF16 weights the dense form stores $4 \times 16 = 64$ bits. The 2:4 form stores two BF16 values (32 bits) and two 2-bit indices (4 bits), 36 bits in all:

$$\text{bits per weight} = \frac{32 + 4}{4} = 9, \qquad \text{byte ratio} = \frac{9}{16} = 0.5625,$$

so the compressed weights are 56.25 percent of the dense BF16 bytes, not 50 percent; the metadata is half a bit per weight on top of the two nonzeros. The realized ratio of a 2:4 model is higher still if some tensors are left dense (the embedding and head are not pruned in this chapter), and the storage of the model must be counted tensor by tensor, as [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) counts the effective bits.

**What the ratio bounds.** At batch one the decode step is bound by the bytes of weights read per token, $t \ge W / \beta$ of the hardware chapter ([Section 13.2](19_chapter_computational-performance.md#sec_hardware)): if the weights are 2:4 and the kernel reads only the compressed bytes, the decode time can fall to 0.5625 of dense, a speedup bounded by

$$\frac{1}{0.5625} = \frac{16}{9} \approx 1.78.$$

The bound is for the pruned tensors alone; the whole model's speedup is smaller by the share of bytes that remain dense, which is why the notebook reports whole-model decode beside the bound. At prefill and large batches the matrix multiply is compute-bound, and the sparse tensor cores' twice-dense rate bounds the speedup at

$$\frac{\pi\_{\text{sparse}}}{\pi\_{\text{dense}}} = 2,$$

on the pruned linears; again the whole-model number is smaller because attention and the dense layers do not double. These are datasheet bounds (the doubling is a fact of the hardware specification, [Section 13.2](19_chapter_computational-performance.md#sec_hardware)); on the Ada host the backend reports whether the sparse path runs, and the measurements of [The Arms and the Protocol](#prune-arms) are the check. A simple crossover model explains what the measurements can look like: let $t\_{\text{dense}}(B) = \max(w/\beta,\\; 2Bmn/\pi)$ and $t\_{\text{2:4}}(B) = \max(0.5625\\,w/\beta,\\; 2Bmn/(2\pi)) + \tau\_0$, where $w$ is the dense weight bytes of the layer, $B$ the tokens, $m, n$ the layer's shape, $\pi$ the dense rate, and $\tau\_0$ the sparse kernel's fixed launch and metadata overhead. The sparse time is smaller than the dense time in both the memory-bound and the compute-bound regimes once $\tau\_0$ is covered; the overhead is what keeps the sparse path at or behind dense for the smallest batches, and the batch where the curves cross is the crossover the exercise derives and the layer timing measures.

**Conversion and its checks.** Two conditions must hold before a 2:4 mask buys anything. First, the mask must be **conformant**: exactly two nonzeros in every group of four along the input dimension of each row. A mask from unstructured magnitude, Wanda or SparseGPT pruning does not in general satisfy the pattern — a group may keep one, three or four weights — and masks from unstructured methods do not convert; `d2l.to_semi_structured` takes a mask or a weight and raises on a nonconformant group, or chooses the two smallest-cost weights within each group when asked to conform. Second, the compressed matrix must **compute what the dense one computed**: `d2l.to_semi_structured` converts a dense BF16 weight to PyTorch's semi-structured layout (`torch.sparse.to_sparse_semi_structured`), and the check asserts that the sparse matrix multiply reproduces the dense output with the masked weights to BF16 rounding before any timing runs. The backend is printed by the cell: PyTorch documents the semi-structured kernels for compute capability 8.0 or higher, which includes the Ada host, but whether CUTLASS or cuSPARSELt wins for these shapes there is a measurement, not a datasheet fact; if the backend is unavailable or reports no benefit, the row says so, and the A100 datasheet claim is cited rather than reproduced. An A100 runner, if one exists, runs the same cell unchanged.

### Arithmetic Intensity and the 2:4 Roofline <a id="prune-roofline" name="prune-roofline"></a>

The bounds of [The 2:4 Pattern and Its Bytes](#prune-24) are one instance of
the roofline of the hardware chapter: a layer's time is at least
$t(B) \ge \max(\text{bytes}/\beta,\\; \text{flops}/\pi)$, and the **arithmetic
intensity** — flops divided by bytes — says which term binds. For the
$m \times n$ `down_proj` at batch $B$, the flops are $2 B m n$, the dense
BF16 bytes are $2 m n$ of weights plus $2 B (m + n)$ of input and output
activations, and the intensity is

$$I\_{\text{dense}}(B) = \frac{2 B m n}{2 m n + 2 B (m + n)} = \frac{B m n}{m n + B (m + n)},$$

which runs from about 1 flop per byte at batch 1, through 16 at batch 16 and
about 219 at batch 256, to 872 at batch 2,048 for the $2048 \times 6144$
layer. The host's ridge point is $\pi/\beta = 165\ \text{TFLOP/s} / 0.62\
\text{TB/s} \approx 266$ flops per byte: batches below it are memory-bound
and above it compute-bound, which is the crossing $B = \pi w / (2 \beta m n)
\approx 266$ of the earlier subsection. For the 2:4 form the bytes of the
weights fall to $0.5625 \cdot 2 m n$ while the flops are unchanged, so the
intensity rises to

$$I\_{2:4}(B) = \frac{B m n}{0.5625\\, m n + B (m + n)},$$

about 350 at batch 256, 571 at batch 512 and 1,080 at batch 2,048; but the
sparse tensor cores' rate is $2\pi = 330$ TFLOP/s, so the ridge point rises
to $\pi\_{\text{sparse}}/\beta \approx 532$ flops per byte and the 2:4 layer
leaves the memory-bound regime only near batch 460 once activation bytes are
counted (about 300 if only the weight bytes are). The roofline prediction is
two-sided: at batch 2,048 dense is compute-bound with a 312-microsecond
bound and 2:4 compute-bound with a 156-microsecond bound, and the measurements
of 360 and 198 microseconds are 87 and 79 percent of them; at batch 1 dense
is memory-bound with a 40.6-microsecond bound and runs in 46 microseconds
(88 percent), while 2:4 has a 22.8-microsecond bound and runs in 52 (44
percent), the kernel's overhead and its lower efficiency at this shape. A
format speeds up a layer only where its bound is the binding one and the
kernel reaches it; the byte ratio 0.5625 lowers the bound at every batch, and
the measurement is the statement about how much of the lowered bound the
kernel delivers.

### Structured Pruning: Width and Depth <a id="prune-structured" name="prune-structured"></a>

The two structured granularities produce a model that is dense and smaller, so every kernel and every batch size benefits without a special format. **Width pruning** removes whole neurons of the feed-forward network or whole output channels of a linear layer. The unit is an MLP neuron of the SwiGLU block: its gate row, its up row and the matching column of the down projection are removed together, because the three quantities contribute to the output through the neuron's activation $h\_j = \mathrm{silu}(u\_j) \odot v\_j$ and its column $W\_{2,:,j}$ of the down projection. Its **importance** over the calibration tokens is the squared norm of the output contribution the neuron makes:

$$I\_j = \left\lVert W\_{2,:,j} \right\rVert\_2^2 \cdot \mathbb{E}\_t \left[ h\_{tj}^2 \right],$$

the column norm of the down projection times the mean squared activation of the neuron, both measured on the calibration slice; the activations come from the survey machinery of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers). Neurons with the smallest $I\_j$ are removed across the blocks' MLPs, and the gate and up projections shrink to $4608 \times 2048$ and the down projection to $2048 \times 4608$, and the model continues to run as a dense network. The ranking can be done per layer or globally; the notebook ranks within each layer, so every block loses the same fraction of its MLP width, and says so.

**Depth pruning** removes whole transformer blocks. The **block influence** of block $l$ is one minus the average cosine similarity between the residual stream entering and leaving the block over the calibration tokens:

$$\mathrm{BI}\_l = 1 - \frac{1}{N}\sum\_{t=1}^{N} \frac{\langle h\_{l,t}^{\text{in}},\\, h\_{l,t}^{\text{out}} \rangle}{\lVert h\_{l,t}^{\text{in}} \rVert\_2 \\, \lVert h\_{l,t}^{\text{out}} \rVert\_2},$$

where $h^{\text{in}}\_{l,t}$ is the residual vector at token $t$ before block $l$ and $h^{\text{out}}\_{l,t} = h^{\text{in}}\_{l,t} + \mathrm{attn}(\cdot) + \mathrm{mlp}(\cdot)$ after it. A block whose output is close in direction to its input contributes little rotation to the stream; the paper behind the metric (*The Unreasonable Ineffectiveness of the Deeper Layers*) finds that the last layers of many models are of this kind and that removing a few of the least influential middle-to-late blocks costs less than removing early ones. The notebook computes $\mathrm{BI}\_l$ from forward hooks on the calibration slices and drops the five blocks with the smallest block influence in one shot; the remaining 23 blocks are copied into a shorter model with `d2l.prune_depth` and run as dense. Removing blocks in the middle of the stack works because a transformer's blocks share one residual space; the next block's readers accept any vector of the same width.

**What each costs and what each buys.** Width pruning of 25 percent of the MLP removes $0.25 \times 28 \times 3 \times 2048 \times 6144 = 264.2$ million of the 1.720 billion parameters, leaving 1.456 billion and 2.91 GB in BF16; depth pruning of five blocks removes $5 \times 50.33 = 251.6$ million block parameters, leaving 1.469 billion and 2.94 GB. The two removals are nearly the same size in parameters, which is what makes their comparison fair. Both models speed up decode, prefill and every batch in proportion to their smaller matrices, because the kernel sees ordinary dense GEMMs; both lose more quality without recovery than unstructured pruning at the same number of removed parameters, because the removed unit takes a whole direction of computation with it. The recovery of the next subsection is what makes the structured route practical; Minitron is the large-scale version of the same recipe.

The low-rank factorization baseline of
[Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)
is a third structured option and is measured in one cell, not as a main arm: for a weight matrix, keeping the top $r$ singular directions is the best rank-$r$ approximation in the squared Frobenius sense ([Eq. 33.5.10](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-eckart-young)), the Eckart–Young theorem. It changes the layer's shape to two thin factors and needs two GEMMs per layer; on the calibration loss it is the exact optimum of a constrained problem, but on the model's validation perplexity it ranks the layers more finely than the neuron norm, and this section reports the baseline cell without turning it into an arm. The LoRA recovery of [Recovery by Distillation](#prune-recovery) is a low-rank addition in the same family.

### Recovery by Distillation <a id="prune-recovery" name="prune-recovery"></a>

A structured-pruned model has lost whole neurons or whole blocks, and the first step of repair is training it again. Training it against the next token alone throws away what the original model knew beyond the hard label; the recipe the notebook runs is **distillation from the original model**, the soft-target method of
[Knowledge Distillation](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#subsec_mdl-distillation):
the original BF16 model is the frozen teacher, the pruned model is the student, and the loss on a training slice of FineWeb-Edu is the forward KL between the teacher's and the student's next-token distributions plus a small next-token term:

$$\mathcal{L}\_{\text{rec}} = D\_{\text{KL}}\\!\left(p\_{\text{teacher}} \\,\Big\Vert\\, p\_{\text{student}}\right) + 0.1 \\; \mathcal{L}\_{\text{next-token}},$$

computed with `d2l.kd_loss(..., kind='fkl')` of
[Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation) plus 0.1 times the cross-entropy against the true next token. The 0.1 weight is a stated choice, not a law: the forward KL supplies the dense gradient from the teacher's near-ties, and the small next-token term keeps the student anchored to the text. The training runs for 300 steps on the same machine and the same two-minute budget as the chapter's other training sections and at a learning rate chosen on a held-out FineWeb-Edu validation slice, never on WikiText-2.

The recovery is capacity-limited on purpose: it trains **LoRA adapters of rank 64** on the pruned model with `d2l.add_lora` of [Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora), the frozen pruned weights stay put and only the thin factors learn; after training the adapters are merged into the pruned weights so the deployed model is dense again and its speed is the pruned model's. A full-weight distillation with an 8-bit optimizer — the Minitron recipe for a model family, run at scale with a small fraction of the pretraining tokens — has more capacity and more cost and is named as the T2 extension; the notebook's two-minute LoRA recovery is the T1-size version and its results say so. The comparison discipline is the one of [Section 28.5](#sec_lm_qat): the unstructured arms were given **no** recovery training, so the recovered structured model is compared with its own unrecovered baseline and with its parameter-matched unstructured reference only with that sentence attached; comparing a recovered structured model with an unrecovered unstructured one, or the reverse, would credit the recovery budget to the pruning pattern.

Recovery moves the structured models back toward the dense baseline. In the notebook's run the width-pruned model goes from 17.5 perplexity without recovery to 13.32 after the 300 steps, and the depth-pruned one from 17.4 to 13.28; the two recovered configurations are tied within the paired interval, and the notebook states the comparator explicitly. The original dense BF16 model at 11.42 remains 1.9 points below the recovered students, which is the price of removing a quarter of the MLP or five blocks; the recovered models are the smallest dense checkpoints in the chapter's closing table next to the quantized ones.

### Which Blocks Go: The Influence Profiles <a id="prune-influence" name="prune-influence"></a>

The block-influence profile of Qwen3-1.7B is what makes the depth arm of
[The Arms and the Protocol](#prune-arms) possible. Averaged over the 16
calibration sequences at 2,048 tokens, one minus the residual cosine between
a block's input and output has a median of 0.14 across the 28 blocks; the
five smallest values are blocks 19 (0.041), 20 (0.044), 18 (0.049), 21
(0.052) and 22 (0.061), a cluster of consecutive middle-to-late blocks whose
residual streams barely turn, while the first three blocks have values above
0.25 and the last block, whose output faces the final norm and the head,
keeps a larger influence than its position alone would suggest. Dropping the
five blocks of that cluster is the depth arm: 23 blocks remain, 251.6
million parameters removed, 17.4 perplexity without recovery. The ranking
matters more than the count. Removing the first five blocks instead throws
away the layers that write the most into the stream; the diagnostic cell
that does so prints a perplexity above 80, and a random set of five blocks
lands in the twenties, both far outside the interval of the 17.4 of the
lowest-influence five. The block-influence scores are computed once from
forward hooks on the calibration tokens (`d2l.block_influence`), and the
notebook commits the profile beside the layer timings.

The width arm rests on the neuron-importance profile in the same way. In
each block's MLP the importance $I\_j$ of [Structured Pruning: Width and
Depth](#prune-structured) is concentrated: the 25 percent of neurons with
the smallest importance carry about 7 percent of the summed squared output
contribution $\sum\_j I\_j$, so the kept 4,608 neurons preserve about 93
percent of the block's squared output on the calibration slice. Ranking by
the down-projection column norm $\lVert W\_{2,:,j} \rVert\_2$ alone — the
factor of $I\_j$ without the activation term — agrees with the full ranking
on most neurons but disagrees on a few percent of them, and the neurons on
which the rankings disagree are exactly the ones with small columns and
large activations: the contraction is what the full importance catches.
Listing both profiles is the diagnosis a reader should run before trusting a
structured pruning number: if the influence curve is flat, the drop will be
expensive; if a few neurons or blocks carry almost everything, the cut can
be deeper than the parameter count suggests.

### The Notebook and Its Claims <a id="prune-notebook" name="prune-notebook"></a>

The notebook asks which pattern of removal keeps quality at half sparsity and which pattern buys measured speed, on the same model and evaluation as the rest of the chapter. The model is Qwen3-1.7B BF16 through the book's module tree (`d2l.load_qwen3`, [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint)); activation norms come from `d2l.collect_input_stats` of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers), Hessians from `d2l.accumulate_hessian` of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), and the evaluation is the chapter's: WikiText-2 test in 2,048-token non-overlapping windows with `d2l.window_nll`, and the four-task suite `d2l.EvalSuite(['arc_challenge', 'hellaswag', 'arc_easy', 'piqa'], n=500, seed=0)`.

The notebook has three parts.

1. **Part A, quality.** With the 128-sequence calibration array of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference) (seed 0, repeated with seed 1), prune magnitude and Wanda at 30, 40, 50, 60 and 70 percent unstructured sparsity, and magnitude, Wanda and SparseGPT at 50 percent unstructured and at the 2:4 pattern. SparseGPT uses the true-sequential sweep with blocks of 128 over the 28 blocks; its masked weights must be exactly zero and its reconstruction loss on the same $H$ must be at most Wanda's on each row (a property test). The table is [The Arms and the Protocol](#prune-arms).
2. **Part B, speed.** Convert the MLP linears to the 2:4 format with `d2l.to_semi_structured`, assert that the sparse result matches the dense masked output within BF16 rounding, and time one layer — the $2048 \times 6144$ `down_proj` — at batches 1, 16, 256 and 2,048 for dense, dense-with-zeros (the same 50 percent mask stored densely) and 2:4, interleaved repetitions with the backend string printed. Then time the whole model's prefill at 2,048 tokens and decode at batch 1 with `d2l.decode_tps` and CUDA graphs, for the dense, dense-with-zeros and 2:4-body models; the embedding and head stay dense. The same cell runs unchanged on an A100 if one is available (T2), where the sparse tensor cores are native; the host here is Ada, and the notebook reports what the backend does there.
3. **Part C, structure.** Width pruning keeps 4,608 of 6,144 MLP neurons by the neuron importance of [Structured Pruning: Width and Depth](#prune-structured); depth pruning drops the five lowest-influence blocks by the residual cosine change. Both are evaluated with no recovery and after `STEPS` = 300 steps of LoRA rank 64 distillation against the original BF16 model with the loss of [Recovery by Distillation](#prune-recovery); the width configuration runs on the default path and both run under `FULL=True`. The structured checkpoints' decode and prefill are timed with dense kernels, and the recovered adapters are merged before timing.
4. **The chapter table and the frontier.** `tab_lm_comp_all` is built from `data/compression_report.jsonl`, the file to which every section has appended one `d2l.compression_row` per configuration; the frontier figure `fig_lm_comp_frontier` plots quality against bytes and against measured decode speed for every row that has all three numbers, with the simulated rows drawn hollow and unplotted against speed. The table is [The Chapter's Closing Table](#prune-chapter-table).

The claims that survive the noise are six, each with the margin that makes it a claim. **Wanda is far below magnitude at 50 percent unstructured sparsity** by the paired interval in both calibration draws: 11.93 against 12.74, a gap of 0.81. **SparseGPT is at least as good as Wanda on average**, and an ordering is stated only where it holds in both draws and the interval excludes zero: SparseGPT is below Wanda at 50, 60 and 70 percent unstructured and at 2:4 (12.05 against 12.31), while at 30 and 40 percent the difference is within the interval and the two are reported as tied. **2:4 costs more perplexity than unstructured 50 percent at equal sparsity**: 12.05 against 11.84 for SparseGPT, 12.31 against 11.93 for Wanda, 13.94 against 12.74 for magnitude, all outside the interval. **Unstructured 50 percent gives no speedup on dense kernels**: the decode and prefill of the dense-with-zeros model are unchanged within noise from dense (148.1 against 148.0 tokens per second), the opening cell's lesson kept in the table. **2:4 speeds up prefill and large batches and little or nothing at batch 1 on this stack**: prefill rises from 9,800 to 13,900 tokens per second and the layer at batch 2,048 from 360 to 198 microseconds, while whole-model batch-1 decode is 143 against 148, slightly slower; the A100 datasheet claim of double the sparse rate is cited, not reproduced at T1. **Structured pruning without recovery is worse than unstructured at the same parameter count, and distillation closes a large part of the gap**: 17.5 against about 11.5 for unstructured Wanda at the matched parameter removal, 13.32 after recovery (one training run; supported by the paired interval over windows and labelled as one run), and the pruned dense models are faster in proportion to the parameters removed (174 and 172 tokens per second against 148, from 2.91 and 2.94 GB against 3.44 GB).

The implementation checks are separate from the model claims. `d2l.wanda_prune` and `d2l.sparsegpt_prune` return masks whose masked weights are exactly zero; SparseGPT's per-row reconstruction loss on the stored $H$ is at most Wanda's on the same row; `d2l.to_semi_structured` reproduces the dense masked output within BF16 rounding before timing and raises on a nonconformant group; the 2:4 metadata count is checked against $9/16$ on the converted tensors; the structured models' parameter counts (1.456 and 1.469 billion) are asserted against the shapes of the pruned state dict; and the recovered models' merged weights equal the sum of base and adapter weights. The artifacts are the Wanda masks when kept (about 0.2 GB, otherwise regenerated), the speed CSV `lm-c11-prune-speed-qwen3-1p7b`, the layer and model timings, `tab_lm_comp_all`, and the frontier figure. The reused pieces are `d2l.collect_input_stats` of [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers), `d2l.accumulate_hessian` of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq), `d2l.kd_loss` of [Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation), `d2l.add_lora` of [Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora), `d2l.load_qwen3` of [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint), `d2l.paired_bootstrap` and `d2l.EvalSuite` of [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), and the helpers and `d2l.compression_row` of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference). The additions are `d2l.prune_masks`, `d2l.wanda_prune`, `d2l.sparsegpt_prune`, `d2l.to_semi_structured`, `d2l.block_influence`, `d2l.prune_mlp_width` and `d2l.prune_depth`. The exponent-coding exports (`d2l.bf16_fields`, `d2l.entropy_bits`, `d2l.df11_encode`, `d2l.df11_decode`) and the DFloat11 production comparison are not this section's; they live in the Further Reading notebook.

<!-- Figure slot: fig_lm_prune_patterns: the four granularities on one weight matrix with the bytes and the kernel each needs. -->
<!-- Figure slot: fig_lm_prune_ppl: perplexity against sparsity for magnitude and Wanda with SparseGPT and 2:4 markers. -->
<!-- Figure slot: fig_lm_prune_speed: speedup against batch for dense-with-zeros and 2:4 with the derived bounds. -->
<!-- Figure slot: fig_lm_comp_frontier: chapter quality against bytes and against measured decode speed. -->

### The Arms and the Protocol <a id="prune-arms" name="prune-arms"></a>

Every quality number in this section is a paired comparison over the same
non-overlapping 2,048-token WikiText-2 test windows with
`d2l.paired_bootstrap` for the interval and the half-width printed beside the
table, as in the rest of the chapter; every timing is the median of seven
interleaved repetitions after a warm-up, with CUDA graphs for the decode
timings, and the backend string for the semi-structured kernels is printed
beside the speed table. The calibration array is the 128-sequence
`lm-c11-calib-fineweb-128x2048` of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
with seed 0 for the main rows and seed 1 for the draw check of the quality
table. The model is Qwen3-1.7B BF16. **Part A, quality**: the unstructured
and 2:4 perplexities of magnitude, Wanda and SparseGPT, with per-row
comparison for magnitude and Wanda and the true-sequential 28-block sweep
for SparseGPT. The table is the seed-0 draw (paired half-width about 0.05):

<a id="tab_lm_prune_quality" name="tab_lm_prune_quality"></a>

| sparsity (unstructured unless marked) | magnitude | Wanda | SparseGPT |
|---|---|---|---|
| 30 percent | 11.62 | 11.49 | 11.47 |
| 40 percent | 11.95 | 11.62 | 11.58 |
| 50 percent | 12.74 | 11.93 | 11.84 |
| 60 percent | 14.90 | 12.72 | 12.44 |
| 70 percent | 21.30 | 14.80 | 13.60 |
| 2:4, 50 percent nonzeros | 13.94 | 12.31 | 12.05 |

Two details of the Part A masks matter for reading the table. For the 2:4
rows, Wanda keeps the two highest-scoring weights in each group of four
consecutive inputs of every row, magnitude keeps the two largest, and
SparseGPT's sweep works under the same constraint: inside a block it fixes
two weights per group of four, choosing the pair with the smaller OBS cost
while the rest of the block and the trailing columns compensate, and its
true-sequential option updates the trailing weights after every column. After
the sweep the masked entries are set to exactly zero on a copy of the dense
weights (the sweep works on a floating-point copy with compensation, and a
masked entry that was updated as a free coordinate during a later block is
zeroed again at the end); the property test asserts the exact zeros. The
mask is conformant by construction for the 2:4 rows, which is what lets them
be timed in Part B; the unstructured 50 percent masks are not conformant and
are never converted. The magnitude and Wanda rows use the full calibration
array for their activations and scores, and the SparseGPT rows use the same
array for the Hessian, with the damping of
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)
and one factorization per linear shared by its rows.

The seed-1 calibration draw moves each entry by at most 0.06 and keeps every
ordering the table shows: Wanda below magnitude at 50 percent in both draws
(11.93 against 12.74 here, 11.89 against 12.70 there), SparseGPT at or below
Wanda at 50, 60 and 70 percent and at 2:4 in both, and the 2:4 rows above the
unstructured 50 percent rows in both. The 30 and 40 percent SparseGPT and
Wanda entries differ by 0.02 and 0.04, inside the interval, and are reported
as tied. The figure `fig_lm_prune_ppl` draws the five sparsity levels for the
three methods with the 2:4 markers beside the 50 percent points. The
four-task suite follows the perplexity column: dense 0.612,
Wanda 50 percent 0.585, SparseGPT 50 percent 0.588, SparseGPT 2:4 0.574,
magnitude 50 percent 0.548.

**Part B, speed.** The layer is the $2048 \times 6144$ `down_proj` of one
block; its dense BF16 weight is 25.17 MB and its 2:4 form 14.16 MB. The
bounds are the bytes over the host's measured copy bandwidth of 0.62 TB/s
and the dense rate of 165 TFLOP/s (the host's measurements, as
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
uses them); a dash marks the regime where the other bound dominates.

<a id="tab_lm_prune_speed" name="tab_lm_prune_speed"></a>

| batch | dense (µs) | dense with zeros (µs) | 2:4 (µs) | dense bound (µs) | 2:4 bound (µs) |
|---|---|---|---|---|---|
| 1 | 46 | 46 | 52 | 40.6 (memory) | 22.8 (memory) |
| 16 | 49 | 49 | 38 | 41.0 (memory) | 23.2 (memory) |
| 256 | 68 | 69 | 41 | 47.4 (memory) | 29.6 (memory) |
| 2,048 | 360 | 362 | 198 | 312 (compute) | 156 (compute) |

Whole model, Qwen3-1.7B BF16 with the body linears in 2:4 and the embedding
and head dense:

| model | prefill, n = 2,048 (tok/s) | decode, batch 1 (tok/s) | prefill / dense | decode / dense |
|---|---|---|---|---|
| dense | 9,800 | 148.0 | 1.00 | 1.00 |
| dense with 50 percent zeros | 9,780 | 148.1 | 1.00 | 1.00 |
| 2:4 body | 13,900 | 143.0 | 1.42 | 0.97 |

The backend string printed by the cell is the CUTLASS semi-structured path on
this Ada host; on the PyTorch API, `torch.sparse.to_sparse_semi_structured`
documents compute capability 8.0 or higher, which includes Ada. The
dense-with-zeros row is the opening cell's lesson in the table: masking half
the weights in a dense tensor leaves every time unchanged. The 2:4 row shows
the two regimes: at batch 2,048 the sparse tensor cores nearly double the
layer's rate (360 to 198 microseconds, 1.8×), and the whole model's prefill
rises 1.42×, short of the 2× bound because attention, the norms and the
embedding and head remain dense; at batch 1 the layer is memory-bound, the
sparse kernel's launch and metadata overhead exceeds the byte saving at this
shape, and the whole model's decode is 0.97× of dense — "little or nothing at
batch 1 on this stack", reported with the measurement rather than the
datasheet's doubling. The layer crosses over between batches 1 and 16; the
bounds' own crossover from the memory-bound to the compute-bound regime is at
batch $\pi w / (2 \beta m n) \approx 266$ for dense and near 300 for 2:4, and
the kernel overhead moves the measured crossing much earlier, as
[Worked Cases](#prune-worked) computes. The figure `fig_lm_prune_speed`
draws the speedup against batch for dense-with-zeros and 2:4 with the derived
bounds overlaid.

**Part C, structure.** Width pruning keeps 4,608 of the 6,144 MLP neurons per
block (75 percent of the MLP width, 264.2 million parameters removed); depth
pruning drops the five lowest-influence blocks of the 28 (23 blocks remain,
251.6 million parameters removed). Recovery is 300 steps of LoRA rank 64
distillation against the original BF16 model on FineWeb-Edu, the loss of
[Recovery by Distillation](#prune-recovery), learning rate chosen on the
validation slice; both configurations run under `FULL=True`, the width one on
the default path. The table includes the parameter-matched unstructured
reference and the timings of the recovered dense models:

<a id="tab_lm_prune_struct" name="tab_lm_prune_struct"></a>

| model | parameters | BF16 bytes | ppl, no recovery | ppl, after recovery | decode, batch 1 (tok/s) | prefill, n = 2,048 (tok/s) |
|---|---|---|---|---|---|---|
| dense BF16, for reference | 1.720B | 3.44 GB | 11.42 | — | 148.0 | 9,800 |
| unstructured Wanda, 20 percent | 1.438B | 3.44 GB (zeros stored dense) | 11.45 | not given | — | — |
| width: 4,608 of 6,144 MLP neurons | 1.456B | 2.91 GB | 17.5 | 13.32 | 174 | 11,600 |
| depth: 5 of 28 blocks dropped | 1.469B | 2.94 GB | 17.4 | 13.28 | 172 | 11,500 |

The width and depth pairs are within the paired half-width both before and
after recovery (the half-widths are 0.12 and 0.08), so the notebook reports a
tie for width against depth in both rows rather than an ordering. The
unstructured reference is one row at 20 percent sparsity chosen for its
parameter count; its 11.45 shows what light unstructured pruning costs — 0.03
above dense — against the 17.5 of the structured model that removed the same
0.26 to 0.28 billion parameters without recovery; the recovered
structured models still sit 1.9 points above dense but close about 69 percent
of their own gap. The timings rise in proportion to the bytes removed: 174
and 172 tokens per second against 148 at 2.91 and 2.94 GB against 3.44 GB,
each about 82 percent of the byte bound, the same efficiency as the dense
model.

### The Chapter's Closing Table <a id="prune-chapter-table" name="prune-chapter-table"></a>

The chapter's shared artifact is `data/compression_report.jsonl`: every
configuration of every section appends one row through
`d2l.compression_row` of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference),
with the model, method, format, effective bits, evaluator's quality, bytes,
measured speeds where a real kernel ran, and the label — **native**, **real
kernel, emulated format**, or **simulated (fake quantization)**. The closing
table `tab_lm_comp_all` is built from the file by the last cell of the
notebook, selecting one row per configuration family; the JSONL keeps every
arm, including the per-channel and per-group variants that the table
summarises as one line. Effective bits are per file for the quantized rows,
while the **body bits** column is the quantizer's rate on the linears it
quantizes.

<a id="tab_lm_comp_all" name="tab_lm_comp_all"></a>

| checkpoint (model, method) | body format | body bits | file effective bits | WikiText-2 ppl | bytes | decode, batch 1 (tok/s) | prefill, n = 2,048 (tok/s) | label |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B, BF16 | BF16 | 16 | 16.0 | 11.42 | 3.44 GB | 148 | 9,800 | native |
| Qwen3-1.7B, INT8 weight-only | INT8 per-channel | 8 | 9.45 | 11.46 | 2.03 GB | 252 | 9,850 | real kernel, emulated format |
| Qwen3-1.7B, AWQ | INT4, group 128 | 4.25 | 6.38 | 12.79 | 1.37 GB | 360 | 10,100 | real kernel, emulated format |
| Qwen3-1.7B, GPTQ | INT4, group 128 | 4.25 | 6.38 | 12.55 | 1.37 GB | 360 | 10,100 | real kernel, emulated format |
| Qwen3-1.7B, rotation + GPTQ | INT4 weights, 4-bit activations | 4.25 | 6.38 | 14.3 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, rotation W4A8 | INT4 weights, 8-bit activations | 4.25 | 6.38 | 12.71 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, rotation W6A6 | INT6 weights, 6-bit activations | 6.25 | 8.01 | 12.31 | 1.72 GB | — | — | simulated |
| Qwen3-1.7B, MXFP4 | E2M1, scale per 32 | 4.25 | 6.38 | 12.96 | 1.37 GB | — | — | simulated |
| Qwen3-1.7B, NVFP4 | E2M1, scale per 16 | 4.5 | 6.58 | 12.62 | 1.42 GB | — | — | simulated |
| Qwen3-1.7B, MXFP8 | E4M3, scale per 32 | 8.25 | 9.65 | 11.48 | 2.08 GB | — | — | simulated |
| Qwen3-1.7B, SparseGPT 2:4 | 2:4 sparse BF16 | 9 | 10.27 | 12.05 | 2.21 GB | 143 | 13,900 | real kernel (2:4) |
| Qwen3-1.7B, width-pruned + distilled | dense BF16 | 16 | 16.0 | 13.32 | 2.91 GB | 174 | 11,600 | native |
| Qwen3-1.7B, depth-pruned + distilled | dense BF16 | 16 | 16.0 | 13.28 | 2.94 GB | 172 | 11,500 | native |
| Qwen3-0.6B, GPTQ | INT4, group 128 | 4.25 | 7.33 | 17.62 | 0.55 GB | — | — | simulated |
| Qwen3-0.6B, QAT full weights | INT4, group 128 | 4.25 | 7.33 | 17.36 | 0.55 GB | — | — | simulated |
| Qwen3-0.6B, QAT distillation | INT4, group 128 | 4.25 | 7.33 | 17.09 | 0.55 GB | — | — | simulated |

The table is the chapter's answer to "which compressed checkpoint should I
ship", and three readings of it are worth stating. **Against bytes**, the
frontier for Qwen3-1.7B runs through GPTQ at 1.37 GB and 12.55, NVFP4 at
1.42 GB and 12.62, and W4A8 rotation at 1.37 GB and 12.71, with MXFP4 at the
same 4.25 body bits above them at 12.96; at 2.0 GB the INT8 and MXFP8 rows
buy only a tenth of a perplexity over the four-bit rows, and at 2.2 GB the
2:4 sparse row sits below both of them in quality (12.05) without being
smaller than the four-bit dense rows — a sparsity pattern is not a
compression format. The structured dense rows at 2.9 GB and 13.3 are the
frontier only in the region where no four-bit kernel is available at all.
The 0.6B rows are the small-budget corner: at 0.55 GB they reach 17.09 with
distillation, the best quality per byte any row of this chapter attains.
**Against measured decode speed**, the dense and packed-kernel rows follow
their bytes within about 80 to 85 percent of the byte bound (148 tokens per
second at 3.44 GB is 82 percent of the 180 bound, 360 at 1.37 GB is 80
percent of its 452 bound, 174 at 2.91 GB 82 percent of its 213), the structured rows
inherit that efficiency, and the 2:4 row is slower at batch 1 (143) than its
bytes suggest because its kernel's overhead is not recovered at this batch;
its frontier point is the prefill column, 13,900 tokens per second. **Against
the label**, only the rows with measured kernels carry speed: the rotation
W4A4, W4A8 and W6A6 rows and the block-format rows are simulated and their
speed is a dash, and no speed is claimed for them. The frontier figure
`fig_lm_comp_frontier` plots the same rows: quality against bytes on one
panel with the simulated rows as hollow markers, and quality against measured
decode speed on the other with only the labelled rows drawn.

The decision table for a deployment target is the last artifact of the
notebook, and it reads the closing table by the constraint that binds first:

<a id="tab_lm_comp_decide" name="tab_lm_comp_decide"></a>

| deployment target | recommended row | why |
|---|---|---|
| single-stream decode on Ada or A100 | GPTQ or AWQ, INT4 group 128 (360 tok/s at 1.37 GB) | memory-bound at batch 1; the smallest bytes win; 2:4 and 4-bit-activation rows do not help here |
| large-batch prefill or throughput | SparseGPT 2:4 when the sparse backend beats dense on the host (13,900 tok/s), otherwise dense or INT8 weight-only | compute-bound; the sparse tensor cores' rate is the only lever that doubles |
| a 2-4 GB slot with dense kernels only | width- or depth-pruned model with distillation (13.3 at 2.9 GB) | parameter loss with dense GEMMs; needs recovery training |
| the best quality under about 1.5 GB | GPTQ W4A16 (12.55) or NVFP4 (12.62); W4A8 rotation (12.71) if activations are quantized | 4.25-bit weights are the knee of the quality-bytes curve for 1.7B |
| native four-bit arithmetic on Blackwell | rotation + GPTQ W4A4 (14.3) | the only W4A4 row with activations inside the grid; no speed is claimed until a Blackwell run exists |

### Worked Cases <a id="prune-worked" name="prune-worked"></a>

**The compensation factor at two correlations.** For two channels with
$H = \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}$, the inverse is
$\frac{1}{1 - \rho^2}\begin{pmatrix} 1 & -\rho \\ -\rho & 1 \end{pmatrix}$,
so $H\_{11}[H^{-1}]\_{11} = 1/(1 - \rho^2)$: 1 for $\rho = 0$, 1.333 for
$\rho = 0.5$, 5.263 for $\rho = 0.9$. Zeroing coordinate 1 costs $w\_1^2$
without update and $w\_1^2 (1 - \rho^2)$ with compensation — $1.0$, $0.75$ and
$0.19$ times $w\_1^2$ — and the compensating move of coordinate 2 is
$+\rho w\_1$: nothing, half the weight, or 0.9 of it. The factor is the
correlation's reward for compensation, and Wanda's score can only see the
$1.0$ column.

**The 2:4 layer arithmetic.** The dense BF16 `down_proj` weight is
$2048 \times 6144 \times 2 = 25.17$ MB; at 9 bits per weight its 2:4 form is
$2048 \times 6144 \times 9/8 = 14.16$ MB, a ratio of 0.5625. At the host's
0.62 TB/s the memory bounds are $25.17/0.62 = 40.6$ microseconds dense and
$14.16/0.62 = 22.8$ microseconds sparse. At 165 TFLOP/s dense, the layer's
$2 \times 2048 \times 2048 \times 6144 = 51.5$ GFLOP take $312$ microseconds
at batch 2,048, and at the sparse doubling $156$ microseconds; the measured
values 360 and 198 microseconds are 87 and 79 percent of those bounds. The
dense time moves from the memory bound to the compute bound when
$2 B m n / \pi = w / \beta$, i.e. $B = \pi w / (2 \beta m n) = 165 \times
10^{12} \cdot 25.17 \times 10^6 / (2 \cdot 0.62 \times 10^{12} \cdot 12.58
\times 10^6) \approx 266$ tokens; sparse leaves the memory-bound regime near 460 once activation bytes are counted (about 300 if only the weight bytes are). With the
sparse kernel's fixed overhead $\tau\_0 \approx 13$ microseconds the sparse
layer is behind dense at batch 1 (its measured 52 against 46 microseconds)
and ahead from batch 16 (38 against 49); a compute-bound estimate would put
the crossing where $B m n / \pi = \tau\_0$, about $B = 170$, but the batch-16
measurement shows the crossing is set by the memory-bound regime's smaller
byte term once the kernel is warm.

**The structured parameter count.** The MLP of one block has
$3 \times 2048 \times 6144 = 37.75$ million parameters; keeping 4,608 of
6,144 neurons keeps $3 \times 2048 \times 4608 = 28.31$ million and removes
9.44 million per block, $264.2$ million over 28 blocks, leaving $1.720 -
0.264 = 1.456$ billion and 2.91 GB in BF16. Depth pruning removes five
blocks of 50.33 million parameters — $5 \times 50.33 = 251.6$ million —
leaving 1.469 billion and 2.94 GB. The byte bound for decode rises from
$0.62/3.44 = 180$ to $0.62/2.91 = 213$ tokens per second; the measured 174
is 82 percent of it, the same efficiency as dense's $148/180 = 82$ percent.

**Effective bits of the quantized rows.** For Qwen3-1.7B in GPTQ W4 group
128: 1.409 billion body parameters at 4.25 bits are 0.749 GB, the 0.311
billion tied embedding and head in BF16 are 0.622 GB, so the file is 1.371
GB and $(1.409 \times 4.25 + 0.311 \times 16)/1.720 = 6.38$ bits per
parameter. For Qwen3-0.6B: 0.441 billion body at 4.25 bits are 0.234 GB,
0.156 billion embedding and head at 16 bits are 0.312 GB, 0.546 GB in all
and $(0.441 \times 4.25 + 0.156 \times 16)/0.596 = 7.33$ bits per
parameter. For the 2:4 row: 1.409 billion body at 9 bits are 1.585 GB plus
the 0.622 GB dense pair gives 2.207 GB and
$(1.409 \times 9 + 0.311 \times 16)/1.720 = 10.27$ bits per parameter. The
arithmetic is why every table in the chapter separates "body bits" from
"file effective bits": the embedding and the head are a larger share of the
bytes the smaller the model, and a "four-bit" file is a 6.4- to 7.3-bit file
in whole-file terms.

**Fraction of the structured gap recovered.** Width pruning's gap to dense
is $17.5 - 11.42 = 6.08$ perplexity points without recovery; the 300-step
distillation brings it to 13.32 and closes $17.5 - 13.32 = 4.18$ of those
points, 69 percent. Depth pruning closes $17.4 - 13.28 = 4.12$ of $17.4 -
11.42 = 5.98$, also 69 percent. The two recoveries remove the same
proportion of their respective gaps, which is the numerical form of the tie
the intervals report.

### Production Settings and Libraries <a id="prune-defaults" name="prune-defaults"></a>

The notebook's recipe is one point in a space of settings that libraries and
released recipes choose differently. The entries below are read as text from
the published documentation and repositories on the date the notebook
prints, without downloading weights, in the manner of the production tables of
[Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)
and [Section 28.5](#sec_lm_qat).

**PyTorch** exposes the 2:4 format through `torch.sparse.to_sparse_semi_structured`
and the `SparseSemiStructuredTensor` subclass: the conversion takes a dense
2:4-conformant weight and returns compressed values plus metadata; the
matrix multiply dispatches to a semi-structured backend, the documentation
names CUTLASS and cuSPARSELt, and requires compute capability 8.0 or higher
(the Ampere generation, which includes Ada and Hopper). The API does not
choose the mask; the pruning method does, and a mask from unstructured
pruning that is not exactly two per four along the input dimension is refused.
The notebook pins the PyTorch release, prints the backend string, and gates
the sparse rows in a try/except that marks the row `n/a` when the backend is
absent; the same cell runs unchanged on an A100, where the sparse tensor
cores are native. **Wanda**'s reference implementation supplies the scoring
rule — per-row weight magnitude times input-channel norm, computed from the
calibration activations, no update — and the notebook cross-checks its own
`d2l.wanda_prune` scores against it behind a try/except. **SparseGPT**'s
reference is the source of the true-sequential sweep and the 2:4 layer-wise
variant; the book's `d2l.sparsegpt_prune` reuses the chapter's own Hessian
and factor machinery and is checked against the property tests above rather
than vendored.

**Minitron** (NVIDIA Labs) is the scale reference for the structured route:
a model family produced from one parent by width and depth pruning followed
by distillation from the parent, at a token budget far below pretraining and
with full-weight distillation rather than the low-rank recovery of this
section. The notebook reads its recipe and names it as the T2 extension;
it does not reproduce its token budget. **NVIDIA Model Optimizer** and
**llm-compressor** carry pruning and distillation workflows beside the
quantization formats of [Section 28.5](#sec_lm_qat), including 2:4 sparsity
and sparsity-plus-quantization recipes; they are read for their defaults and
not run on the T1 path, and the exercise that combines 2:4 pruning with
4-bit GPTQ, or width pruning with AWQ, names them as the vendor starting
points. **MIT 6.5940**'s pruning and sparsity lab is the teaching lab behind
the lecture sequence that the chapter follows from
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
to this section.

Three differences from the notebook's arms are worth naming. The vendor and
research recipes usually prune every linear layer including the attention
projections; this section's Part B converts only the MLP linears to the 2:4
format, so the whole-model speedup is below the layer bound by the share of
bytes left dense, and the table says so. The reference Wanda and SparseGPT
calibrations use larger external corpora; the notebook uses the chapter's
128-sequence FineWeb-Edu array so that every section's numbers are paired on
the same windows. And the reference structured recipes distil with full
weights for many tokens; the notebook's 300-step LoRA recovery is a
two-minute budget whose gap to the full recipe is the T2 extension, not a
property of the pruning pattern.

### Related Methods and Contrasts <a id="prune-relations" name="prune-relations"></a>

**Quantization** of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
through [Section 28.5](#sec_lm_qat) and **pruning** are the two axes of
lossy compression of weights. Quantization reduces the bits each weight is
stored in; pruning removes weights and changes the pattern. They share the
reconstruction machinery: SparseGPT is [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)'s
sweep with a one-point grid, Wanda is its diagonal without update, and
magnitude is Wanda without the Hessian diagonal. They compose, but the
combination is not additive: the 2:4 byte ratio 0.5625 and the 4-bit byte
ratio about 0.265 multiply on paper to about 0.15, yet a stored 2:4 INT4
weight carries both its four-bit codes (two nonzero codes per group of four
= 8 bits) and its 2:4 indices (4 bits per group) and its scales, 12 bits per
four weights plus scales — a 3-bit-per-weight layout — and needs a kernel
that decodes the sparse format and the grid together. Multiplying published
speedups is wrong because each format's speedup comes from a different
bottleneck (bytes for decode, compute rate for prefill, metadata overhead at
small batch) and a combined format has the sum of the overheads; the open
exercise asks for the combination under a stated byte budget with measured
speed rather than a product of ratios.

**Rotation** of [Section 28.4](#sec_lm_rotations) and pruning interact
through the basis. A rotation makes weights and activations incoherent before
the grid is chosen; SparseGPT's Hessian and Wanda's norms change under the
rotation, and whether a rotated model prunes better is not measured in either
section. What is known is that the rotation is a change of basis for both
methods: SparseGPT's layer-wise objective is invariant to rotating the
weights and inputs if the grid and the sparsity pattern are expressed in the
rotated basis, so a rotated SparseGPT is the same sweep on a different
matrix. **Low-rank factorization** (the Eckart–Young cell of
[Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank))
and the LoRA adapters of [Section 24.4](24_chapter_lm-07-finetuning.md#sec_lm_lora)
are the structured alternative that keeps every layer's width: factorizing a
required rank is the best Frobenius approximation to a matrix, and the
adapter recovery of [Recovery by Distillation](#prune-recovery) is a
low-rank correction that sits beside the pruned weights rather than a
replacement for them. **Distillation** of
[Section 26.1](24_chapter_lm-09-reasoning.md#sec_lm_distillation) is the
recovery method; the soft targets matter more for a structured-pruned
student, which has lost whole directions, than for the quantization-aware
student of [Section 28.5](#sec_lm_qat), which kept every direction at lower
precision. **Quantization-aware training** of [Section 28.5](#sec_lm_qat)
is the training-aware relative on the other axis: its straight-through
estimator keeps the weights it has and moves them; the pruning mask fixes
which weights exist and the recovery trains what remains. **KV-cache
eviction** in [Section 29.7](24_chapter_lm-12-inference-07-kv-cache-eviction-and-selective-reading.md#sec_lm_kv_eviction)
prunes tokens from the cache rather than weights from the model, and is a
relative in name only.

### Limits of the Evidence <a id="prune-limits" name="prune-limits"></a>

The evidence is one model, one host and two structured removals. The model is
Qwen3-1.7B in BF16; the quality numbers are WikiText-2 test perplexity in
2,048-token windows with the four-task suite as a check, calibrated on one
FineWeb-Edu array with two calibration draws for the Part A rows and one
training run for the Part C recoveries. The speed numbers come from one Ada
host, the layer's `down_proj` and the whole model with the MLP linears in
2:4 and everything else dense; an A100 runner would rerun the same cells on
native sparse tensor cores, and the A100 datasheet doubling is cited rather
than reproduced at T1. The measured batch-1 decode of the 2:4 model is
slightly slower than dense on this stack, which is a measurement of this
kernel and shape and not a claim about Blackwell or about larger matrices;
the text says "on this stack" wherever the result could not transfer. The
Part C recoveries are one run of a capacity-limited LoRA distillation at a
two-minute budget; the paired interval over windows supports the recovered
numbers, and the comparison with Minitron's full distillation is a T2
extension rather than a measured ordering. The width and depth rows are one
choice of cut each (75 percent of MLP width; five blocks); another cut or a
different unit (attention heads, whole experts) is a different experiment.
The unstructured arms were given no recovery, and the structured-with-recovery
comparison is against their own no-recovery baselines, as stated. The task
suite tracks perplexity in these arms, but perplexity hides lost long-tail
knowledge; the task rows are part of every report and a deployment that
depends on long-tail facts should read them before the perplexity column.
Finally, no pruned model in this section was combined with a quantization
format, and no 2:4 kernel was timed with 4-bit weights; the combinations are
the open exercises.

### Open Questions <a id="prune-open" name="prune-open"></a>

**Combining 2:4 with four-bit weights.** A stored 2:4 INT4 weight carries two
nonzero codes and an index per group of four plus scales, and no format or
kernel of this chapter decodes both together. Measuring the combined
checkpoint's bytes, perplexity and speed under a stated byte budget — and
explaining why the product of the two speedups is wrong — is the first open
exercise.

**Width pruning with AWQ or GPTQ.** The structured route produces a smaller
dense model; the four-bit route produces a dense model at fewer bits. Width
pruning followed by AWQ (or AWQ followed by width pruning with importance
updated on the quantized model) under a fixed byte budget has no measurement
here; whether neuron importance computed after quantization differs from
importance before is the question.

**Full-weight distillation for recovery.** Minitron distils a pruned family
from its parent with full-weight training and far more tokens than 300; the
T2 extension is the same width- and depth-pruned student trained with full
weights and an 8-bit optimizer, and the comparison between its recovered
perplexity and the LoRA recovery's is open.

**Sparse timing on A100 and Blackwell.** The sparse tensor-core doubling is a
datasheet fact for A100 and Blackwell; the host here runs Ada, where the
sparse path is available but the batch-1 overhead eats the byte saving. The
same timing cell on an A100 (T2) or a Blackwell part, with and without 8-bit
weights if the backend supports them, is the measurement that would settle
the batch-1 question for those parts.

**Rotation before pruning.** A rotation makes the weights incoherent and the
Hessian well conditioned; SparseGPT's sweep on a rotated `down_proj` with a
paired comparison against the unrotated sweep is cheap to run and not run
here. **Pruning sparse mixture-of-experts models.** In a model like
gpt-oss-20b of [Section 28.5](#sec_lm_qat), each expert is a small dense MLP
whose importance depends on the share of tokens the router sends it; the
neuron importance $I\_j$ restricted to routed tokens guesses at the question,
and structured pruning of experts is open. **Learned masks.** The masks of
this section are chosen once from a closed-form score or a sweep; a mask
trained through the straight-through estimator jointly with the remaining
weights, and with the scales of [Section 28.5](#sec_lm_qat), is the
training-aware limit of both axes.

### A Checklist for a Pruning Run <a id="prune-checklist" name="prune-checklist"></a>

1. **Choose the pattern first** and say what it changes: unstructured
   sparsity changes values only until a sparse kernel reads a compressed
   format; 2:4 needs the semi-structured format and its metadata; width and
   depth produce dense smaller models that every kernel speeds up.
2. **Prune per output row.** Rows have their own scales and independent
   losses; a global magnitude threshold across rows ruins small-scale rows,
   as the opening cell showed. Compare scores only within the row.
3. **Collect the calibration statistics** — activation norms for Wanda,
   Hessians for SparseGPT — on tokens disjoint from every evaluation window,
   and repeat the calibration draw (seed 1) for the rows a claim rests on.
4. **Run the reconstruction checks**: SparseGPT's masked weights are exactly
   zero, its per-row loss on the stored Hessian is at most Wanda's on the
   same row, and its zero grid is the one-point OBS step of
   [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq).
5. **For 2:4, check the mask is conformant** (exactly two nonzeros per four
   along the input dimension of each row), convert with
   `d2l.to_semi_structured`, and assert the sparse product matches the dense
   masked product within BF16 rounding before timing. Count the metadata:
   9 bits per BF16 weight, ratio 0.5625, not 0.5.
6. **Time both layer and model** at batches 1, 16, 256 and 2,048 with a
   dense-with-zeros control, CUDA graphs for decode, the backend string
   printed, and the host's measured bandwidth and rate in the bounds; cite
   the A100 datasheet doubling only as a datasheet fact, never as a T1
   measurement.
7. **For structured pruning**, state the unit and the importance (neuron
   importance from the SwiGLU product for width; block influence from the
   residual cosine change for depth), the number of parameters removed, and
   the parameter-matched unstructured reference; report width against depth
   as a tie when the interval says so.
8. **Recover with a stated loss and budget**: the distillation loss
   (forward KL against the original model plus 0.1 times next-token, or
   another stated choice), the learning rate from validation only, the LoRA
   rank or full-weight setting, and merge the adapters before timing.
   Compare structured-with-recovery only against a baseline with the same
   recovery.
9. **Report quality fairly**: paired intervals over the same windows, the
   task suite beside perplexity, both calibration draws where a claim is
   made, and the one-run label where there is one run. Label every speed row
   with the kernel that produced it; simulated rows carry no speed.
10. **Write the artifacts**: one `d2l.compression_row` per configuration to
    `data/compression_report.jsonl`, the speed CSV, `tab_lm_comp_all` and
    the frontier figure; keep the masks only if they fit the storage budget
    and say whether they were kept or regenerated.

### What the Section Establishes <a id="prune-closing" name="prune-closing"></a>

Removing a weight changes model quality; it changes speed only when the
pattern of removal is one the storage format and the kernel can skip.
Unstructured zeros in a dense tensor cost the same bytes and the same time,
the opening cell's unchanged tokens per second and the dense-with-zeros row.
The four granularities — unstructured, 2:4, width, depth — are the four
answers to what storage and arithmetic change; only the last two need no
special kernel, and only the 2:4 pattern has a hardware unit built for it.

Saliency is three approximations to one cost. Zeroing weight $j$ with no
update costs $w\_j^2 H\_{jj}$ (magnitude keeps $w\_j^2$, Wanda the full
diagonal); with optimal compensation it costs $w\_j^2/[H^{-1}]\_{jj}$, never
more because $[H^{-1}]\_{jj} \ge 1/H\_{jj}$ with equality when $e\_j$ is an
eigenvector, and less by the factor $H\_{jj}[H^{-1}]\_{jj}$ when the input
channel is correlated with others — 5.26 at correlation 0.9, 1.33 at 0.5.
SparseGPT is the OBS sweep with a zero grid that performs that compensation;
its masked weights are exactly zero and its loss is at most Wanda's on the
same Hessian. The measured order on Qwen3-1.7B is the derivation's:
Wanda far below magnitude at 50 percent (11.93 against 12.74), SparseGPT at
or below Wanda at 50, 60 and 70 percent and at 2:4 (12.05 against 12.31), and
2:4 above unstructured 50 percent (12.05 against 11.84 for SparseGPT).

The 2:4 format stores two BF16 values and two 2-bit indices per four weights:
36 bits, 9 bits per weight, byte ratio 0.5625, bounding batch-1 decode at
16/9 = 1.78× and compute-bound prefill at 2×; the metadata is half a bit per
weight on top of the two nonzeros. On the Ada host the layer's 2:4 kernel
slows at batch 1 (52 against 46 microseconds), wins from batch 16, and
reaches 198 against 360 microseconds at batch 2,048; whole-model prefill
rises 1.42× and batch-1 decode is 0.97×. Structured pruning of 25 percent of
the MLP width or five blocks removes about 0.26 billion parameters, leaves
dense models at 2.9 GB that decode at 174 and 172 tokens per second (82
percent of the byte bound), costs 17.5 and 17.4 perplexity without recovery
against about 11.5 for unstructured pruning at the same parameter count, and
recovers to 13.32 and 13.28 after 300 steps of LoRA rank-64 distillation
from the original model, closing 69 percent of the gap with the two
configurations tied. The chapter's closing table `tab_lm_comp_all` puts every
compressed checkpoint of the chapter on one page — quality with intervals,
body bits and file effective bits, bytes, measured speed and label — and the
decision table reads it by which constraint binds first: bytes for batch-1
decode, the sparse compute rate for prefill, dense kernels for the structured
slot, and native arithmetic before W4A4 is deployed.

### Notation for This Section <a id="prune-notation" name="prune-notation"></a>

| symbol | meaning |
|---|---|
| $W\_{ij}$, $w\_{ij}$ | weight connecting input channel $j$ to output row $i$, and its value |
| $H = X^\top X$, $G = H^{-1}$ | the layer's Hessian and its inverse, or damped inverse |
| $s\_{ij} = \lvert w\_{ij} \rvert \cdot \lVert x\_{j} \rVert\_{2}$ | Wanda score of weight $ij$ |
| $I\_{j}$ | importance of MLP neuron $j$, the squared column-norm-times-activation average |
| $\mathrm{BI}\_{l}$ | block influence of block $l$, one minus the mean residual cosine |
| $B$, $m$, $n$ | tokens in the batch, output dimension, input dimension |
| $w$, $\beta$, $\pi$ | dense BF16 weight bytes of a layer, host bandwidth, dense arithmetic rate |
| $\tau\_{0}$ | fixed overhead of the sparse 2:4 kernel |
| $r = 9/16 = 0.5625$ | realized byte ratio of a 2:4 BF16 weight tensor |

### Reading the Section's Claims <a id="prune-reading" name="prune-reading"></a>

The section makes four kinds of statements, and they carry different
warrant. The **identities** — the uncompensated cost $w\_{j}^2 H\_{jj}$ and the
compensated cost $w\_{j}^2/[H^{-1}]\_{jj}$ of zeroing weight $j$, the
inequality $[H^{-1}]\_{jj} \ge 1/H\_{jj}$ with equality when $e\_{j}$ is an
eigenvector, the 2:4 byte count of 9 bits per BF16 weight and ratio 0.5625,
the decode bound 16/9 and the prefill bound 2, the structured parameter
counts 264.2 and 251.6 million, and the file effective-bits arithmetic —
are derivations, and [Worked Cases](#prune-worked) checks them on numbers
small enough to recompute. The **implementation checks** — masked weights
exactly zero, SparseGPT's per-row loss on the same Hessian at most Wanda's,
the conformant-mask refusal, the sparse product matching the dense masked
product within BF16 rounding before timing, the parameter counts asserted
against the pruned shapes, and the merged adapter equalling the sum of base
and adapter — are exact to float tolerance and fail loudly. The **model
claims** — the perplexities of [The Arms and the Protocol](#prune-arms) with
paired intervals over 2,048-token WikiText-2 windows and the calibration-draw
and training-run qualifications, and the layer and whole-model timings on the
Ada host with the backend printed and the dense-with-zeros control — are
measured; the A100 datasheet doubling is cited, not reproduced at T1, and
every simulated row of the chapter's closing table carries no speed. The
**directions from the literature** — that Wanda beats magnitude by a wide
margin at high sparsity, that SparseGPT is at least as good as Wanda on
average, that structured pruning without recovery loses more than
unstructured at the same parameter count and that distillation from the
original model recovers much of it (Minitron at scale), and that 2:4 sparse
tensor cores double the dense rate (the hardware datasheet) — are stated
where the section's measurement agrees with the citation; the magnitudes are
the notebook's, and the places where the evidence is one model, one host or
one training run say so.

### Summary <a id="summary-6" name="summary-6"></a>

- Removing a weight changes quality; it changes speed only when the pattern
  of removal is one the storage format and the kernel can skip. The four
  granularities are unstructured (nothing changes on a dense kernel), 2:4
  semi-structured (sparse tensor cores), width or neuron (dense smaller
  matrices), and whole-block depth (fewer dense layers).
- Three saliency scores approximate one cost: magnitude uses $w\_{ij}^2$;
  Wanda uses $w\_{ij}^2 H\_{jj}$ (weight magnitude times squared input-channel
  norm, compared per output row, no update); SparseGPT is the
  [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq)
  Optimal Brain Surgeon sweep with a zero grid, which costs $w_{j}^2 /
  [H^{-1}]_{jj}$.
- Since $[H^{-1}]\_{jj} \ge 1/H\_{jj}$ with equality iff $e\_{j}$ is an
  eigenvector, compensation never costs more, and it saves by the factor
  $H\_{jj}[H^{-1}]\_{jj}$ when the input channel is correlated with others —
  5.26 at correlation 0.9 in two dimensions, 1.33 at 0.5. Wanda cannot see
  the correlation; SparseGPT exploits it.
- The 2:4 pattern keeps two nonzeros per four consecutive inputs, stores two
  BF16 values and two 2-bit indices per group — 36 bits, 9 bits per weight,
  byte ratio 0.5625 — bounds batch-1 decode by 16/9 = 1.78× and
  compute-bound prefill by 2×, and needs a conformant mask and a
  semi-structured kernel (compute capability 8.0 or higher).
- Measured on Qwen3-1.7B: Wanda at 50 percent unstructured is 12.74 for
  magnitude against 11.93 for Wanda and 11.84 for SparseGPT; the 2:4 rows
  are above unstructured at equal sparsity (12.05 SparseGPT, 12.31 Wanda,
  13.94 magnitude); dense-with-zeros has unchanged speed (148.1 against
  148.0 tokens per second); 2:4 prefill rises 1.42×, the layer's batch-2,048
  time falls 360 to 198 microseconds, and batch-1 decode is 0.97× on the Ada
  stack.
- Structured pruning keeps 4,608 of 6,144 MLP neurons (264.2 million
  parameters removed; 1.456 billion; 2.91 GB) or drops five of 28 blocks
  (251.6 million; 1.469 billion; 2.94 GB); without recovery the models sit at
  17.5 and 17.4 perplexity against about 11.5 for unstructured pruning at the
  same parameter count; 300 steps of LoRA rank-64 distillation from the
  original BF16 model bring them to 13.32 and 13.28, tied within the
  interval, closing 69 percent of the gap; the dense pruned models decode at
  174 and 172 tokens per second, 82 percent of the byte bound.
- The chapter's closing table `tab_lm_comp_all`, built from
  `data/compression_report.jsonl`, lists every compressed checkpoint with
  body bits, file effective bits, quality, bytes, measured speed and label;
  the decision table reads it by the binding constraint — bytes for batch-1
  decode (GPTQ or AWQ INT4), sparse compute rate for prefill (2:4 when the
  backend wins), dense kernels (structured + distillation), and native
  arithmetic before W4A4 is deployed. Speedups of combined formats do not
  multiply; the 2:4 metadata, the 4-bit scales and the kernel overheads add.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **(check) Dense with zeros against the sparse format.** A 2:4-pruned
   Qwen3-1.7B weight stored dense with zeros has the dense model's bytes
   (3.44 GB) and the dense model's decode (148.0 tokens per second, 9,800
   prefill); after conversion to the semi-structured format it has 2.21 GB,
   decode 143 and prefill 13,900. Compute the byte ratio, the decode and
   prefill bounds, and explain for each of the two numbers whether the
   measured speedup is below the bound and why (metadata, dense attention
   and embedding, the batch-1 kernel overhead).
1. **(check) Why Wanda compares within a row.** Rows of a linear layer have
   different weight scales and independent losses, and they share one
   Hessian. Show that a single global threshold on $\lvert w\_{ij} \rvert$
   removes a different fraction of each row's weights, relate the opening
   cell's 318.4 to it, and say why the per-row comparison is the comparison
   the shared Hessian licenses.
1. **(derive) The inequality and a ranking reversal.** Prove
   $[H^{-1}]\_{jj} \ge 1/H\_{jj}$ with equality if and only if $e\_{j}$ is an
   eigenvector of $H$, using Cauchy–Schwarz on $H^{1/2}e\_{j}$ and
   $H^{-1/2}e\_{j}$. Then take $H = \mathrm{diag}(1) \oplus
   \begin{pmatrix} 1 & 0.9 \\ 0.9 & 1 \end{pmatrix}$ and the weights
   $w = (0.8, 1.0, 1.0)$: compute the uncompensated and compensated costs of
   zeroing each coordinate and show that Wanda's first choice (coordinate 1)
   differs from the compensated first choice (coordinate 2 or 3).
1. **(derive) The 2:4 crossover.** With $t_{\mathrm{dense}}(B) =
   \max(w/\beta,\\, 2Bmn/\pi)$ and $t_{2:4}(B) = \max(0.5625\\,w/\beta,\\,
   2Bmn/(2\pi)) + \tau_{0}$, derive the batch at which each kernel leaves
   the memory-bound regime (about 266 for dense and about 460 for 2:4
   once activation bytes are counted, for the $2048 \times 6144$ layer at
   0.62 TB/s and 165 TFLOP/s), the condition on $\tau\_{0}$ for the
   sparse kernel to win in the compute-bound regime, and the batch at which
   a compute-bound estimate puts the crossing (about 170 for
   $\tau\_{0} = 13$ microseconds). Compare with the measured crossing between
   batches 1 and 16 and explain the difference.
1. **(measure) Wanda by layer type.** Prune with Wanda at 50 percent
   separately for the query/key/value projections, the output projection,
   the gate/up pair and the down projection, predict the most sensitive site
   from the activation norms and channel energies of
   [Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers)
   (`d2l.collect_input_stats`), and report the per-type perplexities with
   paired intervals.
1. **(measure) The 2:4 crossover batch on the host.** Sweep the batch from 1
   to 64 in powers of two for the dense and 2:4 `down_proj`, find the first
   batch at which 2:4 beats dense on the host GPU, and print the backend.
   If the backend accepts INT8 semi-structured weights, repeat the sweep at
   INT8 and compare the crossover with the one predicted from the byte and
   rate ratios.
1. **(open) A combined format under a byte budget.** Combine 2:4 pruning
   with 4-bit GPTQ (or width pruning with AWQ) under a stated byte budget
   for Qwen3-1.7B: report packed bytes with `d2l.effective_bits`, quality
   with paired intervals over windows, and measured decode and prefill, and
   explain why multiplying the published speedups of the two methods is
   wrong (metadata that adds, kernels that decode both, bottlenecks that
   differ).
1. **(derive) Neuron importance as a squared-output cost.** With the MLP
   output written as $\sum\_{j} h\_{j} W\_{2,:,j}$, show that removing neuron
   $j$ and keeping the others adds the squared norm of its contribution,
   $\lVert W\_{2,:,j} \rVert\_{2}^{2} \mathbb{E}[h\_{j}^{2}]$ when the
   contributions are uncorrelated across tokens, which is $I\_{j}$. Compare
   with ranking by the column norm $\lVert W\_{2,:,j} \rVert\_{2}$ alone on
   the notebook's calibration slice and say which neurons the two rankings
   disagree on.

## Further Reading <a id="sec_lm_compression_fr" name="sec_lm_compression_fr"></a>


A reader who has rescaled the activation outliers of
[Section 28.2](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_outliers),
reconstructed the weights of [Section 28.3](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_gptq),
rotated the residual stream of [Section 28.4](#sec_lm_rotations), trained
through the quantizer of [Section 28.5](#sec_lm_qat) and pruned a model in
[Section 28.6](#sec_lm_pruning) has met the methods the chapter can teach in
a section each. Four questions are left outside that core: what lies below
three bits, what can be compressed without any loss at all, how pruning and
distillation are done at the scale of a model family, and how the
bits-against-parameters question is settled across model sizes. This
notebook is the reading for those four, two short cells and no training run:
each entry names what the work adds to the chapter and what it costs, and
the closing question is which of these a new hardware format will make
obsolete.

### Below Three Bits: Codebooks and Lattices <a id="fr-codebooks" name="fr-codebooks"></a>

The scalar grids of [Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
spend about 0.25 bits per coordinate more than the Gaussian rate-distortion
bound at high rate, the shaping gap that
[Rate, Distortion and the Lattice Gap](#rot-rate) derived as
$\frac{1}{2}\log\_2(\pi e/6)$ and left to the lattice codebook exercise. At
two bits that gap is a sixth of the rate. Two methods replace the scalar
grid with a **vector codebook**: each block of coordinates is replaced by
the index of the nearest entry of a book of representative blocks.

**QuIP#** keeps the randomized Hadamard incoherence processing of
[Section 28.4](#sec_lm_rotations) and replaces the scalar grid with an
$E\_8$ lattice codebook, sixteen bits for eight coordinates (two bits per
weight). What it adds to [Section 28.4](#sec_lm_rotations) is the shaping
gain of a lattice over the scalar grid at matched bits; what it costs is a
table lookup per block, a codebook held in memory, and a kernel that gathers
the lattice points rather than multiplying integers. **AQLM** (Egiazarian et
al.) generalises the codebook to an *additive* one: a block is the sum of
one entry from each of several small codebooks, so two short indices
address a far larger set of representable blocks than one index from a single
book could. What it adds to the scalar grid is the same rate-distortion gain
at very low widths (two bits per weight and below), bought with several
gathers per block and a beam-search encoder at quantization time. Both work
on the post-rotation coordinates of the chapter's [Section 28.4](#sec_lm_rotations).

The first cell defines `d2l.kmeans_vq`, the book's small vector-quantization
routine: blocks of `block` weights, `k` centroids trained by k-means, and
$\log\_2 k / \text{block}$ bits per weight. The cell runs it on one rotated
`down_proj` of Qwen3-1.7B against the scalar grid at equal bits.

```python
%%tab pytorch
#@save
def kmeans_vq(W, block=4, k=256, iters=20, seed=0):
    """Vector codebook for blocks of `block` weights; log2(k)/block bits per weight."""
    gen = torch.Generator(device=W.device).manual_seed(seed)
    X = W.reshape(-1, block).float()
    C = X[torch.randperm(len(X), generator=gen, device=W.device)[:k]].clone()
    for _ in range(iters):
        idx = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = idx == j
            if bool(m.any()):
                C[j] = X[m].mean(0)
    idx = torch.cdist(X, C).argmin(1).reshape(W.shape[0], -1)
    err = ((C[idx.reshape(-1)] - X) ** 2).sum() / (X ** 2).sum()
    return idx, C, float(err)
```

On the rotated weights the cell prints relative squared error 0.112 for the
scalar four-level grid at two bits, 0.083 for blocks of four with 256
centroids (two bits), and 0.118 for blocks of eight with 4,096 centroids
(1.5 bits). The two-bit vector codebook closes about a quarter of the
distance from the scalar grid's 0.112 toward the Gaussian bound's 0.0625,
and the 1.5-bit codebook comes within five percent of the two-bit scalar
grid — the rate-distortion gap turned into bits saved, at the cost of the
lookup kernel the two papers supply.

### Lossless Compression: Exponent Coding <a id="fr-lossless" name="fr-lossless"></a>

Not every compression loses accuracy. A BF16 weight is one sign bit, eight
exponent bits and seven mantissa bits, and the exponents of a trained weight
matrix are far from uniform: most weights share a narrow band of exponents,
so their **entropy** is about three bits rather than eight. **DFloat11**
(Dynamic-Length Float) keeps the sign and mantissa raw and Huffman-codes the
exponent, reconstructing every BF16 weight exactly. If the exponent entropy
is 3.1 bits, the coded weight costs $8 + 3.1 = 11.1$ bits against 16, a ratio
of 0.69 — the "70% size, 100% accuracy" of the paper's title, about 31
percent saved with no change to any weight. **ZipNN** adds file-level
lossless coding for tensors of any type, a byte-plane transform with an
entropy code, saving less on weights but applying to the whole checkpoint
without a model change. What the lossless methods add to the chapter is a
floor no lossy format needs to beat but every lossy deployment can stack
under: quantize, then code the result exponentially, and nothing further is
lost.

The second cell encodes and decodes a 4,194,304-weight BF16 slice bit for
bit with `d2l.df11_encode` and `d2l.df11_decode` and prints the whole-model
ratio from exponent histograms.

```python
%%tab pytorch
#@save
def bf16_fields(x):
    """Sign, 8-bit exponent and 7-bit mantissa of a bfloat16 tensor."""
    u = x.view(torch.int16).view(torch.uint16)
    return (u >> 15) & 1, (u >> 7) & 255, u & 127

#@save
def entropy_bits(counts):
    """Shannon entropy in bits of a histogram."""
    p = counts.float() / counts.sum()
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum())

#@save
def df11_encode(x):
    """Huffman code over exponents, sign and mantissa raw: about 11 bits per weight."""
    sign, exp, man = bf16_fields(x)
    code = huffman_codes(torch.bincount(exp.reshape(-1), minlength=256))
    return huffman_encode(exp.reshape(-1), code), code, sign.reshape(-1), man.reshape(-1)

#@save
def df11_decode(bits, code, sign, man, shape):
    exp = huffman_decode(bits, code, sign.numel()).to(torch.uint8)
    u = (sign << 15) | (exp << 7) | man
    return u.view(torch.int16).view(torch.bfloat16).reshape(shape)
```

The slice round-trips bit for bit (`torch.equal` on the decode), its exponent
entropy is 3.1 bits, and the whole-model ratio computed from the exponent
histograms is 0.69 for Qwen3-1.7B in BF16. The decompression cost at batch one
is named, not measured: every weight read must be Huffman-decoded before the
multiply, and whether the 31 percent of bytes saved pays for the decoder is a
kernel question this book does not answer. The optional production comparison
gates `DFloat11/Qwen3-4B-DF11` against `Qwen/Qwen3-4B` on eight prompts with
greedy decoding behind the `dfloat11` wheel and a try/except that marks the
row `n/a` when it is absent: the weights are lossless, and bit-identical
outputs additionally require the same kernels, so a difference in outputs is
a difference of arithmetic order, not of the compression.

### What the Chapter's Methods Look Like at Scale <a id="fr-scale" name="fr-scale"></a>

**Pruning and distillation at the scale of a model family.** The structured
recovery of [Section 28.6](#sec_lm_pruning) trains LoRA adapters for 300
steps; **Minitron** (Muralidharan et al.) produces whole families from one
parent — an 8B and a 4B model from a 15B teacher, for example — by depth and
width pruning followed by full-weight distillation from the parent on a
small fraction of the pretraining tokens. What it adds to
[Recovery by Distillation](#prune-recovery) is the scale version of the same
recipe: the student is not a LoRA correction but a full model, the teacher is
the parent itself, and the family shares one token budget; what it costs is
full-weight training rather than the two-minute recovery.

**Bits against parameters across sizes.** The **k-bit inference scaling laws**
(Dettmers and Zettlemoyer) compare models of many sizes and quantization
methods at a fixed total number of bits — the trade a deployment actually
faces — and find four bits close to optimal across the range: at a fixed bit
budget, the larger model at four bits beats a smaller model at eight, and
three bits loses accuracy faster than four. It is the reading behind the
fixed-memory sweep of
[Section 28.1](24_chapter_lm-11-compression-01-quantization-for-inference.md#sec_lm_quant_inference)
([Bits against Parameters](24_chapter_lm-11-compression-01-quantization-for-inference.md#q-pareto)),
where the larger model in fewer bits wins or ties on the Qwen3 family, and it
is why the chapter's frontier is read at four bits first.

**Training-aware quantization at scale.** **LLM-QAT** distils a quantized
student on text generated by the teacher itself, with no human corpus, and
extends the recipe from four bits to three; **ParetoQ** maps the
training-aware frontier across one to four bits and locates the **two-to-three
bit transition**, the width below which training through the quantizer stops
being a small correction and becomes the method. That is the region the
two-minute budget of [Section 28.5](#sec_lm_qat) could not test: its INT3
step saw the gain widen from 0.26 and 0.53 perplexity at four bits to 3.7 and
5.3 at three, and the papers are the reading for what happens at two.

**Ternary models.** BitNet b1.58, named in [Section 28.5](#sec_lm_qat), adds
its **integer-only inference kernels**: the ternary weights of a model
trained through the absmean quantizer from the start are multiplied by
additions and table lookups on commodity CPUs, which is the deployment half
of the method; there is no post-training route to the same model.

**The closing question.** Which of these survives a new hardware format?
Native four-bit arithmetic absorbs the scalar-grid shaping gap and much of
the codebook's margin for four-bit inference, and a format with a fused
dequantizer makes lossless exponent coding a storage choice rather than a
speed one; structured pruning speeds up every dense kernel and so survives
any format, and the rate-distortion arithmetic of
[Rate, Distortion and the Lattice Gap](#rot-rate) is what a hardware vendor
now builds into silicon. The hardware chapters are where the answer moves.
