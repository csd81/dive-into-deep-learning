# Linear Algebra — Part 6 of 7

Part 6 of 7 of [Linear Algebra](30_chapter_mdl-linear-algebra.md).

### Low-Rank Approximation <a id="low-rank-approximation" name="low-rank-approximation"></a>

#### Best Low-Rank Approximation <a id="subsec_mdl-eckart-young" name="subsec_mdl-eckart-young"></a>

We can now return to the cat photograph from the start of the section: which
twenty rank-one pieces should we keep? The dyadic sum [Eq. 33.5.3](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-svd-dyadic)
already orders the pieces of $\mathbf{A}$ from heaviest to lightest, so the
natural candidate is to keep the first $k$ terms. This gives the *truncated
SVD*,

$$
\mathbf{A}\_k = \sum\_{i=1}^{k}\sigma\_i\\,\mathbf{u}\_i\mathbf{v}\_i^\top .
$$

<p align="right">(33.5.8)</p>

<a id="eq_mdl-truncated-svd" name="eq_mdl-truncated-svd"></a>

The matrix $\mathbf{A}\_k$ has rank at most $k$, and storing it requires only
$k$ singular values, $k$ columns of length $m$, and $k$ columns of length $n$,
for a total of $k(m+n+1)$ numbers instead of $mn$. For our $400\times500$
photograph with $k=20$, that is 18,020 numbers out of 200,000. Two questions
immediately arise: how large is the approximation error, and could some cleverer
rank-$k$ matrix do even better?

**Matrix norms as singular values.** To measure approximation error, we need a
matrix norm. The Frobenius norm from [Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra),
$\\|\mathbf{A}\\|\_F^2=\sum\_{ij}a\_{ij}^2$, sums the squared lengths of the columns
of $\mathbf{A}$, which are the diagonal entries of $\mathbf{A}^\top\mathbf{A}$;
thus $\\|\mathbf{A}\\|\_F^2=\mathrm{tr}(\mathbf{A}^\top\mathbf{A})$.
Substituting the SVD and using the cyclic property of the trace
([Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps)) to move $\mathbf{V}$ across, we find

$$
\\|\mathbf{A}\\|\_F^2
  = \mathrm{tr}(\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \mathrm{tr}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\\,\mathbf{V}^\top\mathbf{V})
  = \sum\_i \sigma\_i^2 .
$$

<p align="right">(33.5.9)</p>

<a id="eq_mdl-frobenius-singular" name="eq_mdl-frobenius-singular"></a>

The Frobenius norm is therefore the square root of the sum of squared singular
values, which immediately tells us that multiplying on either side by an
orthogonal matrix never changes it. For the shear,
$1+1+0+1=3=\varphi^2+\varphi^{-2}$. Meanwhile, the spectral norm is simply the
largest singular value, $\\|\mathbf{A}\\|\_2=\sigma\_1$, by
[Eq. 33.5.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-sigma1-variational).

With both norms expressed in terms of singular values, we can state the central
approximation theorem of linear algebra.

**Theorem (Eckart--Young--Mirsky).** *Let $\sigma\_i=0$ for $i\gt r$. For every
$k\ge0$, the smallest spectral-norm error attainable by a matrix of rank at
most $k$ is*

$$
\min\_{\mathrm{rank}\mathbf{B}\le k}\\|\mathbf{A}-\mathbf{B}\\|\_2 = \sigma\_{k+1},
$$

<p align="right">(33.5.10)</p>

<a id="eq_mdl-eckart-young" name="eq_mdl-eckart-young"></a>

*and the smallest squared Frobenius error is
$\min\_{\mathrm{rank}\mathbf{B}\le k}\\|\mathbf{A}-\mathbf{B}\\|\_F^2=\sum\_{i\gt k}\sigma\_i^2$.
Both minima are attained at the truncated SVD $\mathbf{B}=\mathbf{A}\_k$.*

In short, no rank-$k$ matrix can beat the truncated SVD in either norm: the best
rank-$k$ approximation misses by the first singular value it omits (in the
spectral norm), or by the combined energy of all omitted singular values (in the
Frobenius norm). Eckart and Young proved the Frobenius case
(Eckart & Young, 1936), and Mirsky later extended it to every norm that is
invariant under orthogonal multiplication on both sides (Mirsky, 1960). We
prove the spectral-norm bound first; the Frobenius bound then follows cleanly
from one extra ingredient, Weyl's inequality, which drops right out of the same
argument.

Before writing the general proof, picture $n=3$ and $k=1$. Any matrix
$\mathbf{B}$ of rank one collapses an entire plane of inputs to zero, while the
top two right singular vectors of $\mathbf{A}$ span another plane. In
$\mathbb{R}^3$, two planes through the origin must intersect in at least a line.
Along that line, $\mathbf{B}$ outputs zero while $\mathbf{A}$ stretches every
vector by at least $\sigma\_2$, so $\mathbf{A}-\mathbf{B}$ must stretch some
unit vector by at least $\sigma\_2$ (Figure: The dimension count behind Eckart--Young for $n=3$, $k=1$: the plane…).
The proof below simply carries this dimension count into $n$ dimensions.

![The dimension count behind Eckart--Young for $n=3$, $k=1$: the plane $\ker\mathbf{B}$ and the plane spanned by the top two right singular vectors must meet in a line. On that line $\mathbf{B}$ vanishes while $\mathbf{A}$ still stretches by at least $\sigma\_2$.](img/mdl-la-svd-dimension-count.svg)

<a id="fig_mdl-la-svd-dimension-count" name="fig_mdl-la-svd-dimension-count"></a>

**Proof (spectral norm).** *First, the truncation achieves $\sigma\_{k+1}$.* The
residual
$\mathbf{A}-\mathbf{A}\_k=\sum\_{i\gt k}\sigma\_i\mathbf{u}\_i\mathbf{v}\_i^\top$ is
already in compact SVD form with largest singular value $\sigma\_{k+1}$, so
$\\|\mathbf{A}-\mathbf{A}\_k\\|\_2=\sigma\_{k+1}$ by
[Eq. 33.5.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-sigma1-variational). Likewise, [Eq. 33.5.9](#eq_mdl-frobenius-singular)
gives $\\|\mathbf{A}-\mathbf{A}\_k\\|\_F^2=\sum\_{i\gt k}\sigma\_i^2$.

*Second, no matrix of rank at most $k$ can do better.* If $k\ge r$ the error is
zero and there is nothing to prove, so assume $k\lt r$ and let
$\mathrm{rank}\mathbf{B}\le k$. By rank--nullity
([Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps)), the null space $\mathcal{K}=\ker\mathbf{B}$
has dimension at least $n-k$. Meanwhile, the span
$\mathcal{V}=\mathrm{span}\\{\mathbf{v}\_1,\ldots,\mathbf{v}\_{k+1}\\}$ of
the top $k+1$ right singular vectors has dimension $k+1$. Because these two
dimensions add to more than $n$, the subspaces must share a nonzero vector:

$$
\dim(\mathcal{K}\cap\mathcal{V})
  = \dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}+\mathcal{V})
  \ge (n-k) + (k+1) - n = 1 ,
$$

where the equality is the dimension formula for two subspaces and the
inequality uses $\dim(\mathcal{K}+\mathcal{V})\le n$. (To verify the dimension
formula, extend a basis of $\mathcal{K}\cap\mathcal{V}$ separately to a basis of
$\mathcal{K}$ and a basis of $\mathcal{V}$; the combined vectors are linearly
independent, span $\mathcal{K}+\mathcal{V}$, and number
$\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$.) Pick a
unit vector $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ and expand it as
$\mathbf{x}=\sum\_{i\le k+1}c\_i\mathbf{v}\_i$ with $\sum\_i c\_i^2=1$. Then
$\mathbf{B}\mathbf{x}=\mathbf{0}$, and using
$\mathbf{A}\mathbf{v}\_i=\sigma\_i\mathbf{u}\_i$ together with the orthonormality
of the $\mathbf{u}\_i$,

$$
\\|\mathbf{A}\mathbf{x}\\|^2 = \Bigl\\|\sum\_{i\le k+1}c\_i\sigma\_i\mathbf{u}\_i\Bigr\\|^2
   = \sum\_{i\le k+1} c\_i^2\sigma\_i^2
   \ge \sigma\_{k+1}^2 \sum\_{i\le k+1} c\_i^2
   = \sigma\_{k+1}^2 .
$$

Hence
$\\|\mathbf{A}-\mathbf{B}\\|\_2\ge\\|(\mathbf{A}-\mathbf{B})\mathbf{x}\\|=\\|\mathbf{A}\mathbf{x}\\|\ge\sigma\_{k+1}$.
$\blacksquare$

The geometry is worth repeating in one sentence: any rank-$k$ competitor
$\mathbf{B}$ must annihilate at least one direction inside the span of the top
$k+1$ right singular vectors, and $\mathbf{A}$ stretches every direction in that
span by at least $\sigma\_{k+1}$. For the shear $\mathbf{T}$ with $k=1$, the
truncation
$\mathbf{T}\_1=\varphi\\,\mathbf{u}\_1\mathbf{v}\_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\\\0.447&0.724\end{smallmatrix}\right)$
misses by $1/\varphi=0.618$ in both norms (the residual has rank one, so its
spectral and Frobenius norms coincide), and no rank-one matrix can get closer.

To complete the theorem for the Frobenius norm, we first harvest a general
perturbation inequality from the spectral-norm bound we just proved.

**Lemma (Weyl's inequality for singular values).** *For any two matrices
$\mathbf{X},\mathbf{Y}$ of the same shape and indices $i,j\ge1$ with
$i+j-1\le\min(m,n)$,*

$$
\sigma\_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\sigma\_i(\mathbf{X})+\sigma\_j(\mathbf{Y}) .
$$

<p align="right">(33.5.11)</p>

<a id="eq_mdl-weyl-singular" name="eq_mdl-weyl-singular"></a>

**Proof.** Let $\mathbf{X}\_{i-1}$ and $\mathbf{Y}\_{j-1}$ be the truncated SVDs
[Eq. 33.5.8](#eq_mdl-truncated-svd) (with $\mathbf{X}\_0=\mathbf{0}$). Their sum
$\mathbf{X}\_{i-1}+\mathbf{Y}\_{j-1}$ has rank at most $i+j-2$, so applying the
spectral-norm lower bound to $\mathbf{X}+\mathbf{Y}$ with $k=i+j-2$ gives
$\sigma\_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\\|\mathbf{X}+\mathbf{Y}-\mathbf{X}\_{i-1}-\mathbf{Y}\_{j-1}\\|\_2$.
By the triangle inequality and the achievability half of Eckart--Young, the
right-hand side is at most
$\\|\mathbf{X}-\mathbf{X}\_{i-1}\\|\_2+\\|\mathbf{Y}-\mathbf{Y}\_{j-1}\\|\_2=\sigma\_i(\mathbf{X})+\sigma\_j(\mathbf{Y})$.
$\blacksquare$

In words, adding $\mathbf{Y}$ to $\mathbf{X}$ can lift the $(i+j-1)$-th
singular value above the $i$-th singular value of $\mathbf{X}$ by at most
$\sigma\_j(\mathbf{Y})$. Setting $j=1$ and applying the inequality in both
directions shows that perturbing a matrix by $\mathbf{Y}$ moves no singular
value by more than $\\|\mathbf{Y}\\|\_2$ (Horn & Johnson, 2012); Exercise
[Weyl perturbation bound](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-weyl-perturbation) works out the details.

**Proof (Frobenius norm).** Apply Weyl's lemma with
$\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$, and $j=k+1$.
Because $\mathrm{rank}\mathbf{B}\le k$, we have
$\sigma\_{k+1}(\mathbf{B})=0$, which yields
$\sigma\_{k+i}(\mathbf{A})\le\sigma\_i(\mathbf{A}-\mathbf{B})$ for every $i\ge1$.
Squaring and summing over $i$, then applying [Eq. 33.5.9](#eq_mdl-frobenius-singular),

$$
\\|\mathbf{A}-\mathbf{B}\\|\_F^2=\sum\_{i\ge1}\sigma\_i(\mathbf{A}-\mathbf{B})^2
  \ge\sum\_{i\ge1}\sigma\_{k+i}(\mathbf{A})^2=\sum\_{j\gt k}\sigma\_j(\mathbf{A})^2 ,
$$

which the truncation $\mathbf{A}\_k$ attains. $\blacksquare$

**Uniqueness of the minimizer.** One subtle difference separates the two norms.
In the spectral norm, the best rank-$k$ approximation is never unique when
$k\ge1$ and $\sigma\_{k+1}\gt 0$: for $\mathbf{A}=\mathrm{diag}(3,2,1)$ and
$k=1$, every matrix $\mathbf{B}=\mathrm{diag}(3+t,0,0)$ with $|t|\le1$
gives $\\|\mathbf{A}-\mathbf{B}\\|\_2=\max(|t|,2,1)=2=\sigma\_2$. In the Frobenius
norm, by contrast, $\mathbf{A}\_k$ is the *unique* minimizer whenever
$\sigma\_k\gt \sigma\_{k+1}$ or $\sigma\_{k+1}=0$ (in which case $\mathbf{A}\_k=\mathbf{A}$)
(Golub & Van-Loan, 1996). This uniqueness is one reason principal component
analysis, which we meet next, is formulated in the Frobenius norm.

Let us now test the theorem on our $400\times500$ cat photograph. Eckart--Young
fixes the spectral error of every truncation at $\sigma\_{k+1}$, but it does not
tell us how quickly the singular values of a real image decay, nor how much
worse a natural rank-$k$ competitor performs. The cell below loads
`img/cat1.jpg`, converts it to grayscale using standard luminance weights for
red, green, and blue, and builds the truncations with `np.einsum` (which
multiplies its inputs and sums over every index omitted after the arrow; since
row $i$ of `Vt` is $\mathbf{v}\_i^\top$, `'i,mi,in->mn'` computes the dyadic
sum).

<a id="mdl-svd-low-rank-rotate-scale-rotate" name="mdl-svd-low-rank-rotate-scale-rotate"></a>

```python
img = d2l.plt.imread('../img/cat1.jpg') @ np.array([0.299, 0.587, 0.114])  # 400 x 500
U, s, Vt = np.linalg.svd(img, full_matrices=False)
m, n = img.shape
fro = np.linalg.norm(img)
energy = np.cumsum(s**2) / (s**2).sum()                        # energy kept at each rank
slope = np.polyfit(np.log(np.arange(1, 101)), np.log(s[:100]), 1)[0]
print(f'{m} x {n} = {m * n} numbers;  slope of log sigma_i on log i: {slope:.2f}')
print(f'energy kept at rank 1: {energy[0]:.3f}, at rank 4: {energy[3]:.3f}')
for k in [1, 5, 20, 50]:
    A_k = np.einsum('i,mi,in->mn', s[:k], U[:, :k], Vt[:k])    # first k dyads
    print(f'k={k:2d}: ||A-A_k||_2={np.linalg.norm(img - A_k, 2):6.0f}  '
          f'sigma_{k + 1}={s[k]:6.0f}  rel. err {np.linalg.norm(img - A_k) / fro:.3f}  '
          f'stores {k * (m + n + 1) / (m * n):.1%}')
cols = np.argsort(-np.linalg.norm(img, axis=0))[:20]           # 20 largest columns
C = img[:, cols]
proj = C @ np.linalg.pinv(C) @ img
print(f'projection onto the 20 largest columns: rel. err {np.linalg.norm(img - proj) / fro:.3f}')
```

The spectral error matches $\sigma\_{k+1}$ at every rank, as guaranteed, and
rank 20 stores just 9% of the numbers at an 8% relative error. In
Figure: Eckart--Young on a $400\times500$ photograph, the cat appears as a bright blur at rank 1,
a recognizable silhouette with four paws at rank 5, and unmistakably a cat lying
on its back by rank 20. The left panel reveals why so few pieces suffice: over
the first hundred indices, the singular values decay roughly as a power law,
$\sigma\_i\propto i^{-1.1}$.

![Eckart--Young on a $400\times500$ photograph. Left: the singular values fall roughly as a power law (log--log axes; the shaded band marks the twenty kept in the rank-20 panel). Right: the truncations $\mathbf{A}\_k$ with their relative Frobenius error and the fraction $k(m+n+1)/mn$ of the original numbers they store.](img/mdl-la-eckart-young.svg)

<a id="fig_mdl-la-eckart-young" name="fig_mdl-la-eckart-young"></a>

**The energy ratio.** The Frobenius error formula gives a practical rule for
choosing $k$. The fraction of total squared "energy" $\sum\_i\sigma\_i^2$
retained by the rank-$k$ truncation is

$$
\frac{\sum\_{i\le k}\sigma\_i^2}{\sum\_{i}\sigma\_i^2}
  = 1 - \frac{\\|\mathbf{A}-\mathbf{A}\_k\\|\_F^2}{\\|\mathbf{A}\\|\_F^2} ,
$$

<p align="right">(33.5.12)</p>

<a id="eq_mdl-energy-ratio" name="eq_mdl-energy-ratio"></a>

meaning the relative Frobenius error is the square root of one minus the energy
ratio. Retaining 95% of the energy thus corresponds to a relative error of
$\sqrt{0.05}\approx22\\%$, while retaining 99% brings the error down to 10%. One
must read this ratio with care, however. On the photograph, $\sigma\_1^2$ alone
accounts for 89% of the energy because a constant image has rank one (all rows
identical) and the photograph's average brightness is large, so the first dyad
mostly captures that mean. Rank 4 already retains 95% of the energy (at 21%
relative error), whereas once we subtract the mean pixel value, reaching 95%
requires rank 8 instead of 4 (as we verify in
[Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control)). Always check whether $\sigma\_1$ is
dominated by a nonzero mean, or subtract the mean first, just as principal
component analysis does.

To see how much Eckart--Young saves over a naive rank-20 scheme, the last lines
of the cell select the 20 actual columns of the photograph with the largest
norms and project every column onto their span (the idea behind CUR
decompositions, which approximate a matrix using subsets of its own rows and
columns). Its relative error is 0.31, nearly four times worse than the 0.08 of
the truncated SVD.

**Truncation as denoising.** Compression is not the only reason to truncate an
SVD; denoising is another. Suppose an observed $m\times n$ matrix ($m\le n$)
consists of a low-rank signal plus random noise,
$\mathbf{A}=\mathbf{B}+\mathbf{N}$, where the entries of $\mathbf{N}$ are
independent with mean zero and standard deviation $\sigma\_{\text{noise}}$. By
the Marchenko--Pastur law of [Sample Covariance and the Marchenko--Pastur Law](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-sample-covariance-mp) applied
to $\mathbf{N}\mathbf{N}^\top/n$, the singular values of a large noise matrix
concentrate inside the interval
$[(\sqrt n-\sqrt m)\sigma\_{\text{noise}},(\sqrt n+\sqrt m)\sigma\_{\text{noise}}]$.
Signal components whose singular values rise well above the upper edge stand out
cleanly from the noise bulk, while weaker ones disappear into it. For square
matrices with a known noise level, Gavish and Donoho proved that the
asymptotically optimal hard threshold is
$\tfrac{4}{\sqrt3}\sqrt n\\,\sigma\_{\text{noise}}\approx2.309\sqrt n\\,\sigma\_{\text{noise}}$,
sitting slightly above the noise edge $2\sqrt n\\,\sigma\_{\text{noise}}$
(Gavish & Donoho, 2014). Exercise
[Optimal hard threshold](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-optimal-hard-threshold)
derives the constant $4/\sqrt3$.

#### Principal Component Analysis <a id="subsec_mdl-pca" name="subsec_mdl-pca"></a>

Suppose we are given a dataset whose examples are the rows of
$\mathbf{X}\in\mathbb{R}^{n\times d}$, with $n$ data points and $d$ features.
Often most of the variation in the data lies along just a few directions. Two
natural questions arise: which unit direction captures the largest variance of
the data, and which $k$-dimensional affine subspace approximates the points with
the smallest squared error? Surprisingly, both questions have the exact same
answer, and it is simply the truncated SVD of the centered data.

**Centering.** First fix any $k$-dimensional subspace with orthogonal projector
$\mathbf{P}$, and ask which offset $\mathbf{c}$ minimizes the total squared
reconstruction error
$\sum\_i\\|(\mathbf{I}-\mathbf{P})(\mathbf{x}\_i-\mathbf{c})\\|^2$. This objective
is a convex quadratic in $\mathbf{c}$, and its gradient
$-2(\mathbf{I}-\mathbf{P})\sum\_i(\mathbf{x}\_i-\mathbf{c})$ vanishes at the
sample mean $\mathbf{c}=\bar{\mathbf{x}}$, regardless of $\mathbf{P}$. The
best affine subspace therefore always passes through the mean, so we begin by
*centering* the data:
$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Its empirical
covariance is the symmetric positive semidefinite matrix
$\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$. (Using the
unbiased factor $\tfrac1{n-1}$ rescales every eigenvalue identically and changes
neither the principal directions nor the fraction of variance they explain.)

**Proposition (PCA via Rayleigh).** *Over all unit vectors $\mathbf{w}$, the
projected variance
$\tfrac1n\\|\tilde{\mathbf{X}}\mathbf{w}\\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$
is maximized by the top eigenvector of $\mathbf{C}$, which is the top right
singular vector $\mathbf{v}\_1$ of $\tilde{\mathbf{X}}$, with maximal variance
$\sigma\_1^2/n$.*

**Proof.** Projecting a centered point onto $\mathbf{w}$ yields the scalar
coordinate $\tilde{\mathbf{x}}^\top\mathbf{w}$, whose empirical variance is
$\tfrac1n\sum\_i(\tilde{\mathbf{x}}\_i^\top\mathbf{w})^2=\tfrac1n\\|\tilde{\mathbf{X}}\mathbf{w}\\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$.
By the Rayleigh proposition of [The Rayleigh Quotient](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-rayleigh), this quadratic
form is maximized by the top eigenvector of $\mathbf{C}$, with value
$\lambda\_1(\mathbf{C})$. By [Eq. 33.5.6](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-svd-gram),
$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$,
so the eigenvectors of $\mathbf{C}$ are the right singular vectors
$\mathbf{v}\_i$ of $\tilde{\mathbf{X}}$ and its eigenvalues are $\sigma\_i^2/n$.
$\blacksquare$

Among unit vectors orthogonal to $\mathbf{v}\_1$, the variance is maximized by
$\mathbf{v}\_2$, and continuing inductively gives the top $k$ *principal
directions* $\mathbf{v}\_1,\ldots,\mathbf{v}\_k$, with component $i$ explaining
variance $\sigma\_i^2/n$. Now check the reconstruction error. Projecting every
centered point onto $\mathrm{span}\\{\mathbf{v}\_1,\ldots,\mathbf{v}\_k\\}$
corresponds to right-multiplying $\tilde{\mathbf{X}}$ by
$\mathbf{V}\_k\mathbf{V}\_k^\top$. Since $\mathbf{V}^\top\mathbf{V}\_k$ selects
the first $k$ columns of the identity,

$$
\tilde{\mathbf{X}}\mathbf{V}\_k\mathbf{V}\_k^\top
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{V}\_k\mathbf{V}\_k^\top
  = \mathbf{U}\_k\boldsymbol{\Sigma}\_k\mathbf{V}\_k^\top
  = \tilde{\mathbf{X}}\_k .
$$

Projecting onto the top $k$ principal directions is therefore identical to
taking the rank-$k$ truncated SVD of the centered data. By Eckart--Young in the
Frobenius norm, no other projection, and indeed no other rank-$k$ matrix at all, can
reconstruct the centered points with smaller squared error. The discarded
variance $\sum\_{i\gt k}\sigma\_i^2/n$ equals the mean squared reconstruction error,
and the explained-variance ratio is simply the energy ratio
[Eq. 33.5.12](#eq_mdl-energy-ratio) of $\tilde{\mathbf{X}}$.

Figure: A cloud of 300 points centered at $(1,0.6)$ with standard deviations… shows a cloud of 300 points with standard deviations
3 and 0.8 along axes rotated by $\pi/5=36^\circ$, together with its two
principal axes. In the population, the first direction holds
$9/9.64\approx93.4\\%$ of the variance and aligns with the long axis. The cell
below checks how accurately a finite sample of 300 points recovers these values.

![A cloud of 300 points centered at $(1,0.6)$ with standard deviations 3 and 0.8 along axes rotated by $36^\circ$, and its principal axes drawn from the mean, each two standard deviations $2\sigma\_i/\sqrt{n}$ long. The first axis points along the direction of largest variance.](img/mdl-la-pca.svg)

<a id="fig_mdl-la-pca" name="fig_mdl-la-pca"></a>

<a id="svd-pca" name="svd-pca"></a>

```python
theta = np.pi / 5
rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
X = np.random.standard_normal((300, 2)) * np.array([3.0, 0.8]) @ rot.T   # the cloud
Xc = X - X.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
X1 = np.outer(U[:, 0] * s[0], Vt[0])                                    # rank-1 reconstruction
print('explained-variance ratio:', (s**2 / (s**2).sum()).round(3), ' (population 0.934, 0.066)')
print('angle of v_1 to the long axis:',
      np.degrees(np.arccos(abs(Vt[0] @ rot[:, 0]))).round(1), 'degrees')
print('mean squared rank-1 error:', (((Xc - X1)**2).sum() / 300).round(4),
      '  sigma_2^2 / n:', (s[1]**2 / 300).round(4))
```

Across random draws, the first principal direction explains roughly 91% to 95%
of the variance and lands within a few degrees of the true long axis. If we
forget to center the data, however, the first singular vector swings toward the
mean of the cloud as soon as the mean's offset exceeds the spread of the points;
it then describes *where* the cloud sits rather than *how* it varies. Exercise
[Centering in PCA, and Fashion-MNIST](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-centering-pca) quantifies this effect.

### Solving Linear Systems with the SVD <a id="solving-linear-systems-with-the-svd" name="solving-linear-systems-with-the-svd"></a>

#### The Pseudoinverse and Least Squares <a id="subsec_mdl-pseudoinverse" name="subsec_mdl-pseudoinverse"></a>

A linear system $\mathbf{A}\mathbf{x}=\mathbf{b}$ with more equations than
unknowns generally has no exact solution, while one with fewer equations than
unknowns has infinitely many. In both situations, we look for the least-squares
solution introduced in [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops) (writing
the target as $\mathbf{b}$ instead of $\mathbf{y}$),

$$
\min\_{\mathbf{x}} \\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|^2 ,
$$

and whenever multiple $\mathbf{x}$ achieve the same minimum residual, we choose
the one with the smallest norm.

Consider the simplest underdetermined example first: a single equation in two
unknowns, $x\_1+x\_2=2$. Its solutions form an entire line, and the residual is
zero everywhere on it. Which point on the line should we pick? Here
$\mathbf{A}=(1\\;\\;1)$, which has one nonzero singular value $\sigma\_1=\sqrt2$,
right singular vector $\mathbf{v}\_1=(1,1)/\sqrt2$, and $u\_1=1$. The equation
fixes the coordinate of $\mathbf{x}$ along $\mathbf{v}\_1$ to $\sqrt2$, while the
coordinate along the null-space direction $\mathbf{v}\_2=(1,-1)/\sqrt2$ does not
affect the residual at all. Setting that free coordinate to zero yields $(1,1)$,
the foot of the perpendicular from the origin to the line, with norm $\sqrt2$;
every other solution $(1+t,1-t)$ has strictly larger squared norm $2+2t^2$
(Figure: Least squares with one equation and two unknowns).

![Least squares with one equation and two unknowns. Every point of the line solves $x\_1+x\_2=2$; the pseudoinverse returns the one closest to the origin, the foot of the perpendicular.](img/mdl-la-min-norm.svg)

<a id="fig_mdl-la-min-norm" name="fig_mdl-la-min-norm"></a>

The general rule simply inverts every nonzero singular value and transposes the
orthogonal factors. The *Moore--Penrose pseudoinverse* of $\mathbf{A}$ is

$$
\mathbf{A}^{+} = \mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top,
\qquad
\boldsymbol{\Sigma}^{+}\_{ii} = \begin{cases} 1/\sigma\_i & \sigma\_i\gt 0,\\\\ 0 & \sigma\_i=0,\end{cases}
$$

<p align="right">(33.5.13)</p>

<a id="eq_mdl-pseudoinverse" name="eq_mdl-pseudoinverse"></a>

where $\boldsymbol{\Sigma}^{+}$ has shape $n\times m$, the transpose shape of
$\boldsymbol{\Sigma}$. Geometrically, $\mathbf{A}^{+}$ reverses every stretch
that can be reversed and sends the left null space to zero. For the shear,
$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\\\0&1\end{smallmatrix}\right)$;
for $\mathbf{A}=(1\\;\\;1)$,
$\mathbf{A}^{+}=\mathbf{v}\_1\sigma\_1^{-1}u\_1=(\tfrac12,\tfrac12)^\top$, so
$\mathbf{A}^{+}\cdot2=(1,1)$.

**Proposition (minimum-norm least squares).** *Among all minimizers of
$\\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|$, the unique one of smallest norm is
$\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

**Proof.** Change variables to the singular bases by setting
$\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ and $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$.
Because $\mathbf{U}$ is orthogonal, it preserves Euclidean norms, so

$$
\\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|^2
   = \\|\mathbf{U}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})\\|^2
   = \\|\boldsymbol{\Sigma}\mathbf{y}-\mathbf{c}\\|^2
   = \sum\_{i\le r}(\sigma\_i y\_i - c\_i)^2 + \sum\_{i\gt  r} c\_i^2 .
$$

Rotating into the singular bases decouples the system into independent scalar
equations. The first sum is minimized term by term by setting $y\_i=c\_i/\sigma\_i$
for $i\le r$. The second sum is a fixed constant, the component of $\mathbf{b}$
outside the column space, which no choice of $\mathbf{x}$ can reduce. Meanwhile,
the coordinates $y\_i$ for $i\gt r$ do not enter the residual at all, and since
$\\|\mathbf{x}\\|=\\|\mathbf{y}\\|$, setting them to zero gives the unique minimizer
of smallest norm. That choice is $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$,
which translates back to
$\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$.
$\blacksquare$

In the singular bases, minimizing the residual and minimizing the norm govern
completely disjoint coordinates ($i\le r$ versus $i\gt r$), so both goals are
achieved simultaneously. When $\mathbf{A}$ is square and invertible, every
$\sigma\_i$ is positive and
$\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$.
Yet the same formula also exposes the main danger of least squares: dividing by
a tiny $\sigma\_i$ multiplies any noise in $\mathbf{b}$ along $\mathbf{u}\_i$ by
$1/\sigma\_i$.

Two standard remedies tame these unstable directions. *Ridge regression*
minimizes $\\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|^2+\lambda\\|\mathbf{x}\\|^2$ for
$\lambda\gt 0$, giving
$\mathbf{x}\_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$.
The *truncated pseudoinverse* $\mathbf{x}\_k$ instead keeps only the first $k$
singular terms of $\mathbf{A}^{+}\mathbf{b}$. Substituting the SVD and noting
that
$\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$,
both solutions take a transparent filter form:

$$
\mathbf{x}\_\lambda = \sum\_{i\le r}\frac{\sigma\_i^2}{\sigma\_i^2+\lambda}\\,
   \frac{\mathbf{u}\_i^\top\mathbf{b}}{\sigma\_i}\\,\mathbf{v}\_i,
\qquad
\mathbf{x}\_k = \sum\_{i\le k}\frac{\mathbf{u}\_i^\top\mathbf{b}}{\sigma\_i}\\,\mathbf{v}\_i .
$$

<p align="right">(33.5.14)</p>

<a id="eq_mdl-ridge-filter" name="eq_mdl-ridge-filter"></a>

Both start from the unregularized pseudoinverse terms
$\mathbf{u}\_i^\top\mathbf{b}/\sigma\_i$. Ridge regression scales component $i$ by
the smooth filter factor $\sigma\_i^2/(\sigma\_i^2+\lambda)$, which stays near 1
when $\sigma\_i^2\gg\lambda$ and shrinks toward 0 when $\sigma\_i^2\ll\lambda$;
truncation applies a sharp step function of 1 or 0. For $\lambda=1$, singular
values $3$, $1$, and $0.3$ receive filter factors $0.9$, $0.5$, and $0.083$. For
a linear model trained with squared loss, weight decay
([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)) is precisely ridge regression, and these filter
factors show exactly which directions it damps.

**The normal equations.** The classical textbook route to least squares solves
the normal equations $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$.
For any $\mathbf{A}$, its solutions are the least-squares minimizers (since
$\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ states that the
residual is orthogonal to the column space), and the solution is unique whenever
$\mathbf{A}$ has full column rank. Numerically, however, forming
$\mathbf{A}^\top\mathbf{A}$ is a bad idea because it squares the condition
number ([The Condition Number](#subsec_mdl-condition-number)). Modern libraries therefore solve
least-squares problems via the SVD or a QR factorization instead.

Let us test the pseudoinverse on one overdetermined and one underdetermined
system. The first fits a line $b\approx x\_1+x\_2 t$ to the four observations
$\mathbf{b}=(6,5,7,10)$ at $t=1,2,3,4$; the second is our single equation
$x\_1+x\_2=2$.

<a id="svd-least-squares" name="svd-least-squares"></a>

```python
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])     # 4 equations, 2 unknowns
b = np.array([6., 5., 7., 10.])
x_pinv = np.linalg.pinv(A) @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
print('overdetermined: pinv', x_pinv.round(4), ' lstsq', x_lstsq.round(4),
      ' residual', np.linalg.norm(A @ x_pinv - b).round(4))
A1 = np.array([[1., 1.]])                                  # 1 equation: x1 + x2 = 2
x1 = np.linalg.pinv(A1) @ np.array([2.])
print('underdetermined: pinv gives', x1.round(4), ' norm', np.linalg.norm(x1).round(4))
```

The pseudoinverse and `np.linalg.lstsq` agree on the fitted line $3.5+1.4t$,
with residual $\sqrt{4.2}\approx2.049$, and for the single equation the
pseudoinverse returns the foot of the perpendicular, $(1,1)$.

#### The Condition Number <a id="subsec_mdl-condition-number" name="subsec_mdl-condition-number"></a>

In practice, the entries of a linear system come from noisy measurements or
finite-precision rounding. Before trusting a computed solution, we need to know
how much a tiny change in the data can alter the answer. A simple $2\times2$
system reveals how dramatic the amplification can be. Consider
$\mathbf{K}\mathbf{x}=\mathbf{b}$ with
$\mathbf{K}=\left(\begin{smallmatrix}1&1\\\\1&1.0001\end{smallmatrix}\right)$
and $\mathbf{b}=(2,2.0001)$. Its exact solution is $\mathbf{x}=(1,1)$. Now
nudge $b\_2$ by just $10^{-4}$, to $2.0002$: the solution jumps all the way to
$(0,2)$. A perturbation of roughly three parts in $10^5$ in the data has
completely changed the answer. The singular values of $\mathbf{K}$, roughly
$2.00005$ and $5\times10^{-5}$, tell us why.

The *condition number* of a matrix $\mathbf{A}$ of rank $r$ is the ratio of its
largest to its smallest nonzero singular value,

$$
\kappa(\mathbf{A}) = \frac{\sigma\_1}{\sigma\_r} .
$$

<p align="right">(33.5.15)</p>

<a id="eq_mdl-condition-number" name="eq_mdl-condition-number"></a>

Geometrically, $\kappa(\mathbf{A})$ measures how unevenly $\mathbf{A}$ stretches
different directions: for $\mathbf{K}$ it is about $4\times10^4$, whereas for
the shear it is only $\varphi^2\approx2.618$. When $\mathbf{A}$ is symmetric
positive definite, its singular values coincide with its eigenvalues, so
$\kappa=\lambda\_{\max}/\lambda\_{\min}$, recovering the condition number for
quadratic bowls in [The Rayleigh Quotient](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-rayleigh). The next proposition shows
that $\kappa(\mathbf{A})$ is the exact worst-case amplification factor for
relative errors in a linear solve.

**Proposition (error amplification).** *Let $\mathbf{A}$ be square and
invertible, $\mathbf{A}\mathbf{x}=\mathbf{b}$ with $\mathbf{b}\ne\mathbf{0}$,
and let a perturbation $\delta\mathbf{b}$ shift the solution to
$\mathbf{x}+\delta\mathbf{x}$. Then*

$$
\frac{\\|\delta\mathbf{x}\\|}{\\|\mathbf{x}\\|}
   \le \kappa(\mathbf{A})\\,\frac{\\|\delta\mathbf{b}\\|}{\\|\mathbf{b}\\|},
$$

<p align="right">(33.5.16)</p>

<a id="eq_mdl-condition-bound" name="eq_mdl-condition-bound"></a>

*and for every $\mathbf{A}$ there exist $\mathbf{b}$ and $\delta\mathbf{b}$
that attain equality.*

**Proof.** From $\mathbf{A}\\,\delta\mathbf{x}=\delta\mathbf{b}$ we have
$\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. The largest singular value
of $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ is
$1/\sigma\_n$, so [Eq. 33.5.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-sigma1-variational) gives
$\\|\delta\mathbf{x}\\|\le\sigma\_n^{-1}\\|\delta\mathbf{b}\\|$. Likewise,
$\mathbf{b}=\mathbf{A}\mathbf{x}$ gives $\\|\mathbf{b}\\|\le\sigma\_1\\|\mathbf{x}\\|$.
Combining the two inequalities yields

$$
\frac{\\|\delta\mathbf{x}\\|}{\\|\mathbf{x}\\|}
   \le \frac{\sigma\_1}{\sigma\_n}\\,\frac{\\|\delta\mathbf{b}\\|}{\\|\mathbf{b}\\|}
   = \kappa(\mathbf{A})\\,\frac{\\|\delta\mathbf{b}\\|}{\\|\mathbf{b}\\|} .
$$

Equality holds in both bounds simultaneously when $\mathbf{b}=\mathbf{u}\_1$
(making $\mathbf{x}=\sigma\_1^{-1}\mathbf{v}\_1$ as short as possible for a unit
right-hand side) and $\delta\mathbf{b}=\varepsilon\mathbf{u}\_n$ (making
$\delta\mathbf{x}=\varepsilon\sigma\_n^{-1}\mathbf{v}\_n$ as large as possible
for a perturbation of size $\varepsilon$). $\blacksquare$

The relative error in the data is therefore amplified by at most $\kappa$. With
$\kappa=10^4$, a relative error of $10^{-8}$ in $\mathbf{b}$ can grow into
$10^{-4}$ in $\mathbf{x}$, costing four digits of accuracy. In our $2\times2$
example, the relative change in $\mathbf{b}$ is
$10^{-4}/\\|\mathbf{b}\\|\approx3.5\times10^{-5}$, so the bound allows a relative
change of $1.41$ in $\mathbf{x}$, and the realized change is $1.0$. The
perturbation $(0,10^{-4})$ places $1/\sqrt2$ of its length along the most
amplified direction $\mathbf{u}\_2\approx(1,-1)/\sqrt2$, while $\mathbf{b}$
points almost directly along $\mathbf{u}\_1$.

At the ideal extreme, an orthogonal matrix has all singular values equal to 1,
so $\kappa=1$: rotations and reflections never amplify error. That is why
computing with the orthogonal factors $\mathbf{U}$ and $\mathbf{V}$ is
numerically safe, and why an orthogonally initialized weight matrix preserves
the norm of every input vector. At the opposite extreme, forming the Gram
matrix squares the condition number,

$$
\kappa(\mathbf{A}^\top\mathbf{A})=\kappa(\mathbf{A})^2 ,
$$

because [Eq. 33.5.6](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-svd-gram) is the SVD of $\mathbf{A}^\top\mathbf{A}$,
with singular values $\sigma\_i^2$ (for any matrix $\mathbf{A}$ of any rank). For
the shear, $\kappa$ jumps from $\varphi^2\approx2.62$ to $\varphi^4\approx6.85$.
The cell below verifies our $2\times2$ example and compares $\kappa(\mathbf{A})$
with $\kappa(\mathbf{A}^\top\mathbf{A})$ for the line-fitting matrix above.

<a id="mdl-svd-low-rank-the-condition-number" name="mdl-svd-low-rank-the-condition-number"></a>

```python
K = np.array([[1., 1.], [1., 1.0001]])
b = np.array([2., 2.0001])
x = np.linalg.solve(K, b)
x2 = np.linalg.solve(K, b + np.array([0., 1e-4]))
print('x =', x.round(4), '  after changing b_2 by 1e-4:', x2.round(4) + 0.)
kappa = np.linalg.cond(K)
print(f'kappa(K) = {kappa:.0f};  bound {kappa * 1e-4 / np.linalg.norm(b):.2f};  '
      f'realized {np.linalg.norm(x2 - x) / np.linalg.norm(x):.2f}')
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])
print(f'kappa(A) = {np.linalg.cond(A):.3f};  kappa(A^T A) = {np.linalg.cond(A.T @ A):.2f};  '
      f'kappa(A)^2 = {np.linalg.cond(A)**2:.2f}')
```

The output confirms our hand calculation: the solution jumps from $(1,1)$ to
$(0,2)$, with $\kappa(\mathbf{K})\approx40{,}002$. Even for the modest
$4\times2$ line-fitting matrix, $\kappa=7.47$, so forming the normal equations
would already inflate the condition number to $\kappa^2=55.8$.

**Conditioning and the shape of a bowl.** A large condition number also shows
up directly in optimization as elongated level sets. For a full-column-rank
least-squares objective $\tfrac12\\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|^2$, the
Hessian is $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, whose level sets are
ellipsoids with semi-axes proportional to $1/\sigma\_i$ along the $\mathbf{v}\_i$.
The contours therefore have axis ratio $\kappa(\mathbf{A})$, while the Hessian
itself has condition number $\kappa(\mathbf{A})^2$. On such a narrow valley,
gradient descent zig-zags across the steep walls and makes slow progress along
the floor (Figure: Gradient descent on a well-conditioned quadratic bowl…), at a convergence rate governed by
$\kappa(\mathbf{H})$ that we derive in
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization).

![Gradient descent on a well-conditioned quadratic bowl ($\kappa(\mathbf{H})=1.3$, near-circular contours, an almost straight path) versus an ill-conditioned one ($\kappa(\mathbf{H})=18$, a zig-zag trajectory across the narrow valley). The panel titles give the condition number $\kappa(\mathbf{H})$ of the Hessian; the contours are elongated by its square root, a factor of about $4.2$ in the second panel.](img/mdl-la-condition.svg)

<a id="fig_mdl-la-condition" name="fig_mdl-la-condition"></a>

### The SVD in Deep Learning <a id="sec_mdl-svd-modern-dl" name="sec_mdl-svd-modern-dl"></a>

Three recurring questions in modern large-model training come down directly to
the singular values of a weight matrix: how many parameters a fine-tuning
adapter needs, how to construct an update that treats every direction of weight
space equally, and how much a single layer can stretch its input.

#### Low-Rank Updates <a id="subsec_mdl-low-rank-updates" name="subsec_mdl-low-rank-updates"></a>

Updating every parameter of a large pretrained model during fine-tuning is
costly in both memory and compute. LoRA (Hu et al., 2021) avoids
this by freezing each pretrained weight matrix
$\mathbf{W}\in\mathbb{R}^{m\times n}$ and learning only a rank-$k$ correction
$\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, where
$\mathbf{B}\in\mathbb{R}^{m\times k}$ and $\mathbf{A}\in\mathbb{R}^{k\times n}$
(here $\mathbf{A}$ follows the paper's notation for the $k\times n$
down-projection, not the generic matrix of earlier subsections). The adapter
uses $k(m+n)$ trainable parameters instead of $mn$. For a $4096\times4096$
layer with $k=8$, that drops the parameter count from $16{,}777{,}216$ to
$8\cdot8192=65{,}536$, or just 0.39%. As Figure: The LoRA architecture for one layer illustrates,
the frozen weight and the low-rank bypass act in parallel on the same input and
add their outputs.

![The LoRA architecture for one layer. The pretrained $\mathbf{W}$ (all $mn = 16.8$M parameters for $m=n=4096$) stays frozen; a parallel bypass first compresses the input to $k=8$ dimensions with $\mathbf{A}$ and then expands back with $\mathbf{B}$, so only $k(m+n) \approx 65.5$K parameters (about $0.39\\%$) are trained. The two branches add: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. After training, $\mathbf{B}\mathbf{A}$ can be merged into $\mathbf{W}$, so deployment costs nothing extra.](img/mdl-la-lora.svg)

<a id="fig_mdl-la-lora" name="fig_mdl-la-lora"></a>

What does Eckart--Young tell us here, and what does it *not* tell us? If full
fine-tuning would produce an update with singular values
$\sigma\_1\ge\sigma\_2\ge\cdots$, then Eckart--Young guarantees that no rank-$k$
adapter can approximate that specific update closer than $\sigma\_{k+1}$ in the
spectral norm or $(\sum\_{i\gt k}\sigma\_i^2)^{1/2}$ in the Frobenius norm. It does
*not* dictate which adapter gradient descent actually learns. LoRA succeeds
whenever *some* low-rank update achieves low loss—even if it is not the closest
rank-$k$ approximation to the full fine-tuning update. That such low-rank
solutions exist for many downstream tasks is the empirical discovery behind
LoRA. Exercise [Weyl perturbation bound](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-weyl-perturbation) bounds how much a
rank-$k$ adapter can perturb the singular values of $\mathbf{W}$.

#### Orthogonalized Updates <a id="subsec_mdl-orthogonalized-updates" name="subsec_mdl-orthogonalized-updates"></a>

The Muon optimizer (Jordan et al., 2024) updates a weight matrix not
along its raw momentum matrix $\mathbf{M}$, but along the *polar factor* of
$\mathbf{M}$, the matrix that keeps the singular vectors of $\mathbf{M}$ while
setting every nonzero singular value to 1. [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon) motivates and
develops the full optimizer; here we supply the two linear-algebraic tools it
relies on: what the polar factor is, and how to compute it using only matrix
multiplications.

**The polar decomposition.** For a square matrix $\mathbf{A}$, inserting
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ into the SVD splits it into an
orthogonal factor times a symmetric stretch:

$$
\mathbf{A}
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
  = (\mathbf{U}\mathbf{V}^\top)\\,(\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \mathbf{Q}\\,\mathbf{P}.
$$

<p align="right">(33.5.17)</p>

<a id="eq_mdl-polar" name="eq_mdl-polar"></a>

Here $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ is orthogonal (as a product of
orthogonal matrices) and $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$
is symmetric positive semidefinite with eigenvalues $\sigma\_i$. Every square
matrix thus decomposes into a symmetric stretch followed by an orthogonal map,
the matrix analogue of writing a complex number in polar form as
$z=e^{i\theta}|z|$. Note that $\mathbf{Q}$ need not be a pure rotation: when
$\mathbf{A}$ is invertible, $\det\mathbf{Q}=\mathrm{sign}\det\mathbf{A}$,
so $\mathbf{Q}$ includes a reflection whenever $\det\mathbf{A}\lt 0$. For the
shear $\mathbf{T}$, [Eq. 33.5.4](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-shear-svd) yields
$\mathbf{Q}=\mathbf{R}\_{31.7^\circ}\mathbf{R}\_{58.3^\circ}^\top=\mathbf{R}\_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\\\-1&2\end{smallmatrix}\right)$
(since $\tan26.6^\circ=\tfrac12$) and
$\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\\\1&3\end{smallmatrix}\right)$.
Checking the product confirms
$\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\\\0&5\end{smallmatrix}\right)=\mathbf{T}$
and $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

For a rectangular matrix $\mathbf{M}$ with thin SVD
$\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, the polar factor is
still $\mathbf{U}\mathbf{V}^\top$: it shares the singular vectors of
$\mathbf{M}$ and has all singular values equal to 1, so its columns (when
$m\ge n$) or its rows (when $m\le n$) are orthonormal. When $\mathbf{M}$ is
rank-deficient ($r\lt \min(m,n)$), the polar factor is not unique, and the natural
canonical choice is $\mathbf{U}\_r\mathbf{V}\_r^\top$ from the compact SVD.
Exercise [Polar factor and Procrustes](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-polar-procrustes) shows that for a square
matrix, $\mathbf{U}\mathbf{V}^\top$ is also the closest orthogonal matrix to
$\mathbf{A}$ in the Frobenius norm.

**Odd polynomials of a matrix.** Computing a full SVD of every weight matrix at
every training step would be prohibitively slow. Fortunately, we can transform
the singular values without touching the singular vectors using nothing more
than matrix multiplications.

**Proposition (odd polynomials act on singular values).** *Let
$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ be a thin SVD and
let $p(\sigma)=\sum\_j c\_j\sigma^{2j+1}$ be an odd polynomial. Then*

$$
p(\mathbf{X}) := \sum\_j c\_j\\,\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j
  = \mathbf{U}\\,p(\boldsymbol{\Sigma})\\,\mathbf{V}^\top .
$$

<p align="right">(33.5.18)</p>

<a id="eq_mdl-odd-polynomial" name="eq_mdl-odd-polynomial"></a>

**Proof.** Since $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$,
taking powers gives
$(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$,
and left-multiplying by $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$
gives $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$.
Summing over $j$ completes the proof. $\blacksquare$

Any odd matrix polynomial therefore leaves $\mathbf{U}$ and $\mathbf{V}$
untouched while applying the scalar function $p$ independently to each singular
value. To reach the polar factor $\mathbf{U}\mathbf{V}^\top$, we simply need an
odd polynomial $p$ whose repeated application drives every positive singular
value to 1.

**Newton--Schulz.** The classic *Newton--Schulz iteration*
$\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
applies the cubic polynomial $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ to every
singular value. Its fixed points are $0$ and $\pm1$. On $(0,1]$, $p$ pushes
every value upward without ever overshooting 1, since
$p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ and $p$ reaches its maximum
$p(1)=1$. In fact, $p$ maps the entire interval $(0,\sqrt3)$ into $(0,1]$, so
every starting value in this *immediate basin* of 1 converges to 1, whereas
larger starting values can behave erratically (Exercise
[Newton--Schulz basin](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-newton-schulz-basin)). Scaling the initial matrix
as $\mathbf{X}\_0=\mathbf{M}/\\|\mathbf{M}\\|\_F$ guarantees that every singular
value starts inside $(0,1]$, because $\\|\mathbf{M}\\|\_F\ge\sigma\_1(\mathbf{M})$.
Any zero singular value stays zero (since $p(0)=0$), so a rank-deficient
$\mathbf{M}$ converges cleanly to $\mathbf{U}\_r\mathbf{V}\_r^\top$.

How many iterations does this take? Near 0, $p(\sigma)\approx\tfrac32\sigma$,
so a small singular value $s$ grows by a factor of $3/2$ per step and needs
roughly $\log\_{3/2}(1/s)$ steps to reach order one. Near 1, expanding gives
$p(1-e)=1-\tfrac32e^2+\tfrac12e^3$: the error roughly squares at every step,
shrinking from order one to $10^{-6}$ in about four additional steps. Gluing
the two phases together predicts roughly $\log\_{3/2}(1/s\_{\min})+4$ steps,
governed by the smallest normalized singular value
$s\_{\min}=\sigma\_{\min}(\mathbf{M})/\\|\mathbf{M}\\|\_F$. Let us test this rough
estimate on a random $6\times4$ matrix standing in for the momentum.

<a id="mdl-svd-low-rank-the-svd-in-modern-deep-learning-1" name="mdl-svd-low-rank-the-svd-in-modern-deep-learning-1"></a>

```python
M = np.random.standard_normal((6, 4))                # a stand-in momentum matrix
X = M / np.linalg.norm(M)                            # Frobenius normalization: sigma in (0, 1]
s_min = np.linalg.svd(X, compute_uv=False)[-1]
for k in range(1, 41):
    X = 1.5 * X - 0.5 * X @ X.T @ X                  # p(sigma) = (3 sigma - sigma^3) / 2
    if np.abs(np.linalg.svd(X, compute_uv=False) - 1).max() < 1e-6:
        break
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print(f'smallest scaled sigma {s_min:.3f};  predicted steps '
      f'{np.log(1 / s_min) / np.log(1.5) + 4:.1f}')
print(f'steps until max|sigma_i - 1| < 1e-6: {k};  distance to U V^T: '
      f'{np.linalg.norm(X - U @ Vt):.1e}')
```

The actual step count matches the prediction to within a single iteration, and
the iterate lands within $10^{-5}$ of the exact polar factor from a full SVD.
Because $s\_{\min}$ varies across random draws, so does the step count; a nearly
rank-deficient $\mathbf{M}$ takes longer. In practice, Muon replaces the cubic
with a tuned quintic polynomial that trades exact convergence to 1 for speed
([Orthogonalization by Newton–Schulz](15_chapter_optimization-02-adam-and-adamw.md#subsec_muon-newton-schulz)).

#### Measuring and Controlling the Spectrum <a id="subsec_mdl-spectrum-control" name="subsec_mdl-spectrum-control"></a>

Our third question asks how much a linear layer can stretch its input, and the
largest singular value answers it directly. More broadly, the full singular
spectrum tells us whether a matrix is truly close to low rank. Modern
training recipes therefore bound, inspect, and approximate singular values
without ever paying for a full SVD.

**Spectral normalization.** By [Eq. 33.5.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-sigma1-variational), a linear
layer $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ satisfies
$\\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\\|\le\sigma\_1\\|\mathbf{x}-\mathbf{x}'\\|$,
with equality whenever $\mathbf{x}-\mathbf{x}'$ aligns with $\mathbf{v}\_1$. The
smallest constant bounding how much a map can amplify input differences is its
*Lipschitz constant*, so here the Lipschitz constant is simply
$\sigma\_1=\\|\mathbf{W}\\|\_2$. Dividing $\mathbf{W}$ by $\sigma\_1$ caps the
layer's stretch at 1, a technique that stabilizes the training of GAN
discriminators (Miyato et al., 2018). Rather than computing a
full SVD, $\sigma\_1$ is estimated via power iteration on
$\mathbf{W}^\top\mathbf{W}$ ([Power Iteration](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-power-iteration)). In
practice, one alternates $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ and
$\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$, normalizing at each half-step;
together they perform one multiplication by $\mathbf{W}^\top\mathbf{W}$, with
$\\|\mathbf{W}\mathbf{v}\\|$ as the estimate of $\sigma\_1$. Each round pulls
$\mathbf{v}$ closer to $\mathbf{v}\_1$, shrinking the error by roughly
$(\sigma\_2/\sigma\_1)^2$. Miyato et al. (2018) found
empirically that a single round per training step suffices when warm-started
from the previous step's vector. (For a convolutional layer,
reshaping the kernel into a 2D matrix gives an approximation to the
convolution's spectral norm, though not its exact value.)

**Measuring the spectrum.** Our earlier 0.39% LoRA figure assumed that rank 8
suffices. Whether a matrix is truly close to low rank depends entirely on how
fast its singular values decay, so one should measure before truncating. The
cell below compares two $400\times500$ matrices: a random Gaussian matrix with
no structure at all, and our cat photograph with its mean pixel value
subtracted.

<a id="svd-weight-spectrum" name="svd-weight-spectrum"></a>

```python
G = np.random.standard_normal(img.shape)                       # no structure
for name, W in [('Gaussian', G), ('photograph', img - img.mean())]:
    s = np.linalg.svd(W, compute_uv=False)
    r95 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.95)) + 1
    print(f'{name:10s}: sigma from {s[0]:.3g} to {s[-1]:.2g};  95% energy at rank {r95:3d};  '
          f'adapter {r95 * (m + n) / (m * n):.1%} of W')
```

The contrast is stark. The singular values of the Gaussian matrix spread across
the Marchenko--Pastur interval
$[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ from
[Best Low-Rank Approximation](#subsec_mdl-eckart-young), with no drop-off: capturing 95% of its
energy takes rank roughly 270 out of 400, so a low-rank adapter would actually
use *more* parameters than the original matrix. The centered photograph, by
contrast, reaches 95% of its energy at rank 8, corresponding to an adapter with
under 4% of the parameters. Neither matrix is a trained neural-network weight,
so this pair only illustrates the two extremes; for LoRA, the matrix that
matters is the task-specific update, whose spectrum must be measured rather
than assumed.

**Randomized SVD.** When a matrix is too large to factor directly, *randomized
SVD* (Halko et al., 2011) computes an accurate rank-$k$
approximation using only a handful of matrix--vector products with
$\mathbf{A}$. Its core ingredient is a *range finder*: multiply $\mathbf{A}$ by
a random Gaussian matrix $\boldsymbol{\Omega}$ with slightly more than $k$
columns, orthonormalize the columns of $\mathbf{A}\boldsymbol{\Omega}$ into
$\mathbf{Q}$, and compute the SVD of the much smaller matrix
$\mathbf{Q}^\top\mathbf{A}$. Whenever the singular values decay, the top
singular directions dominate every random linear combination of the columns of
$\mathbf{A}$, so $\mathbf{Q}$ captures them with high probability. Exercise
[Randomized range finder](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-randomized-range-finder) implements this algorithm
along with a power-iteration refinement for slowly decaying spectra, and
[Further Reading](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#sec_mdl-linear-algebra-further-reading) places it in the broader
context of randomized sketching.

Finally, keep three limits of the SVD in mind. First, a full SVD costs
$O(mn\min(m,n))$ operations (roughly $4096^3\approx7\times10^{10}$ for a single
$4096\times4096$ weight matrix), which is why practical algorithms like
Newton--Schulz and randomized range finders rely solely on matrix products.
Second, low rank is a property of the data, never a free guarantee, as the
Gaussian matrix just demonstrated. Third, the SVD captures only *linear*
structure: points lying on a circle in the plane form a rank-2 data matrix even
though the circle is inherently one-dimensional. Understanding curved functions
and nonlinear structure requires derivatives, which is where we turn in the next
chapter.

### Summary <a id="summary-5" name="summary-5"></a>

Every real matrix $\mathbf{A}$, regardless of its shape, admits an orthonormal
input basis $\\{\mathbf{v}\_i\\}$ and an orthonormal output basis
$\\{\mathbf{u}\_i\\}$ between which it acts as a simple list of non-negative
stretches, $\mathbf{A}\mathbf{v}\_i=\sigma\_i\mathbf{u}\_i$ with
$\sigma\_1\ge\sigma\_2\ge\cdots\ge0$. The factorization follows from applying the
spectral theorem to the Gram matrix $\mathbf{A}^\top\mathbf{A}$, with
$\sigma\_i=\sqrt{\lambda\_i(\mathbf{A}^\top\mathbf{A})}$.

From that single ordered list of singular values, five core quantities fall out
at once: the rank (the number of positive $\sigma\_i$), the spectral and
Frobenius norms ($\\|\mathbf{A}\\|\_2=\sigma\_1$ and
$\\|\mathbf{A}\\|\_F^2=\sum\_i\sigma\_i^2$), the optimal rank-$k$ approximation
given by the truncated SVD $\mathbf{A}\_k$ (Eckart--Young, which becomes
principal component analysis on centered data), the Moore--Penrose
pseudoinverse $\mathbf{A}^{+}$ that returns the minimum-norm least-squares
solution, and the condition number $\kappa=\sigma\_1/\sigma\_r$ that bounds
relative error amplification. In deep learning, the same singular spectrum sizes
low-rank fine-tuning adapters, defines the polar factor used by Muon, and gives
the Lipschitz constant controlled by spectral normalization.

