# Linear Algebra — Part 7 of 7

Part 7 of 7 of [Linear Algebra](30_chapter_mdl-linear-algebra.md).

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-svd-low-rank-norms-singular-values" name="ex_mdl-svd-low-rank-norms-singular-values"></a>**Norms and the maximum stretch.** The text obtained
   [Eq. 33.5.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#eq_mdl-sigma1-variational) from the spectral theorem. The maximum
   stretch can also build the SVD on its own.
    1. Let $\sigma\_1=\max\_{\\|\mathbf{x}\\|=1}\\|\mathbf{A}\mathbf{x}\\|$, assume
       $\sigma\_1\gt 0$, and build an SVD without the spectral theorem. (i) Show
       that the maximum is attained at some unit $\mathbf{v}\_1$, and set
       $\mathbf{u}\_1=\mathbf{A}\mathbf{v}\_1/\sigma\_1$. (ii) For a unit
       $\mathbf{w}\perp\mathbf{v}\_1$, the function
       $t\mapsto\\|\mathbf{A}(\mathbf{v}\_1+t\mathbf{w})\\|^2/(1+t^2)$ has a
       maximum at $t=0$, so its derivative there vanishes. Deduce
       $\mathbf{u}\_1^\top\mathbf{A}\mathbf{w}=0$: $\mathbf{A}$ maps
       $\mathbf{v}\_1^\perp$ into $\mathbf{u}\_1^\perp$. (iii) Recurse on the
       restriction of $\mathbf{A}$ to $\mathbf{v}\_1^\perp$. Where did
       compactness of the unit sphere enter?
    1. Show that
       $\\|\mathbf{A}\\|\_2 \le \\|\mathbf{A}\\|\_F \le \sqrt{r}\\,\\|\mathbf{A}\\|\_2$
       with $r = \mathrm{rank}\mathbf{A}$. Which matrices attain
       equality on each side?
    1. The ratio $\\|\mathbf{A}\\|\_F^2/\\|\mathbf{A}\\|\_2^2$ is called the *stable
       rank* of $\mathbf{A}$; by (b) it lies between 1 and
       $\mathrm{rank}\mathbf{A}$. Compute it in closed form for the
       decaying spectrum $\sigma\_i=e^{-i/12}$, $i=0,\ldots,255$ (a geometric
       series), and show that rank 18 is needed to hold 95% of the energy of
       this spectrum. Then estimate the stable rank of the $400\times500$ Gaussian
       matrix of [Measuring and Controlling the Spectrum](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-spectrum-control) from
       $\\|\mathbf{G}\\|\_F^2\approx mn$ and $\sigma\_1\approx\sqrt m+\sqrt n$,
       and compare it with the rank of about 270 that holds 95% of its
       energy. Why can the stable rank be far below the rank?

1. <a id="ex_mdl-svd-low-rank-weyl-perturbation" name="ex_mdl-svd-low-rank-weyl-perturbation"></a>**Weyl perturbation bound.** An update $\boldsymbol{\Delta}$, for instance
   a rank- $k$ LoRA update $\mathbf{B}\mathbf{A}$ (the paper's letters),
   changes the singular values of a weight matrix $\mathbf{W}$. The Weyl
   inequality [Eq. 33.5.11](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-weyl-singular), proved in
   [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young), limits how far they move.
    1. Set $j = 1$ in [Eq. 33.5.11](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-weyl-singular) and apply the inequality
       in both directions to derive
       $|\sigma\_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma\_i(\mathbf{W})|\le\sigma\_1(\boldsymbol{\Delta})$
       for every $i$.
    1. Take $\mathbf{W} = \mathrm{diag}(1, 2)$ and
       $\boldsymbol{\Delta} = 0.1\\,\mathbf{1}\mathbf{1}^\top$. Compute the
       singular values of $\mathbf{W}+\boldsymbol{\Delta}$ and compare each
       change with $\sigma\_1(\boldsymbol{\Delta})$.
    1. Now let $\mathrm{rank}\boldsymbol{\Delta}\le k$. The Frobenius
       proof in [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young) applies
       [Eq. 33.5.11](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-weyl-singular) with $j = k+1$ to a matrix of rank at
       most $k$. Apply the same step to $\boldsymbol{\Delta}$ to obtain the
       interlacing inequalities
       $\sigma\_{i+k}(\mathbf{W})\le\sigma\_i(\mathbf{W}+\boldsymbol{\Delta})$ and
       $\sigma\_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma\_i(\mathbf{W})$.
       Use them to show that the ranks of $\mathbf{W}+\boldsymbol{\Delta}$ and
       $\mathbf{W}$ differ by at most $k$, and that at most $k$ singular values
       of $\mathbf{W}+\boldsymbol{\Delta}$ exceed $\sigma\_1(\mathbf{W})$,
       however large $\sigma\_1(\boldsymbol{\Delta})$ is. Why does the bound of
       (a) not give these conclusions?

1. <a id="ex_mdl-svd-low-rank-centering-pca" name="ex_mdl-svd-low-rank-centering-pca"></a>[code] **Centering in PCA, and Fashion-MNIST.** Let the rows of
   $\mathbf{X}\in\mathbb{R}^{n\times d}$ be data points with mean row
   $\bar{\mathbf{x}}$ and covariance $\mathbf{C}$ as in the principal
   component analysis of [Principal Component Analysis](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pca).
    1. Show that
       $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Generate a cloud like the one of [Principal Component Analysis](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pca) (300 points
       with standard deviations 3 and 0.8 along axes rotated by $\pi/5$) and
       shift every point by $c\\,(1,-1)/\sqrt2$ for $c\in\\{0, 1, 3, 10, 30\\}$.
       For each $c$, compute the top right singular vector of the
       *uncentered* data, its angle to the principal axis
       $(\cos\frac\pi5, \sin\frac\pi5)$, and the ratio
       $\sigma\_1^2/\sum\_i\sigma\_i^2$.
    1. Use (a) to predict, from the eigenvalues of $\mathbf{C}$, the offset at
       which the top singular vector turns from the principal axis toward the
       mean.
    1. Use (a) again to approximate the ratio $\sigma\_1^2/\sum\_i\sigma\_i^2$
       for large $c$, and find its limit as $c\to\infty$. At $c = 10$ the
       ratio is close to the centered explained-variance ratio. Does this
       agreement reflect the data or the chosen offset?
    1. Load the Fashion-MNIST test images of t-shirts and trousers through
       `d2l.FashionMNIST`, as in
       [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops), flatten them to
       vectors of length 784, center them, and compute the top two right
       singular vectors. Plot the two classes in the plane of the first two
       principal components. What fraction of the variance do these two
       directions hold? Compute the angle between $\mathbf{v}\_1$ and the
       difference of the class means
       $\bar{\mathbf{x}}\_{\text{trouser}}-\bar{\mathbf{x}}\_{\text{t-shirt}}$,
       and explain why the two directions are close but not equal. Finally,
       reconstruct one t-shirt from its first 5, 20 and 50 components and
       report the relative error of each.

1. <a id="ex_mdl-svd-low-rank-ridgeless-gradient-descent" name="ex_mdl-svd-low-rank-ridgeless-gradient-descent"></a>[code] **Ridgeless limit and gradient descent.** An overparameterized
   linear model has more parameters than equations, so least squares has
   infinitely many minimizers. Part (a) holds for every shape and rank;
   (b) and (c) use $\mathbf{A}\in\mathbb{R}^{m\times n}$ with $m \lt  n$.
    1. Use the filter form [Eq. 33.5.14](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-ridge-filter) to show that
       $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$
       as $\lambda\to0^{+}$, for a matrix $\mathbf{A}$ of any shape and
       rank. Why does $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ not
       exist when $m\lt n$?
    1. Gradient descent on $\tfrac12\\|\mathbf{A}\mathbf{x}-\mathbf{b}\\|^2$
       with step size $0 \lt  \eta \lt  2/\sigma\_1^2$ updates
       $\mathbf{x}\_{t+1} = \mathbf{x}\_t-\eta\\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}\_t-\mathbf{b})$.
       Show that $\mathbf{x}\_t-\mathbf{x}\_0$ stays in the row space of
       $\mathbf{A}$ and that $\mathbf{x}\_t$ converges to
       $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}\_0$.
       Which solution does the initialization $\mathbf{x}\_0 = \mathbf{0}$
       select?
    1. Check (a) and (b) for a $20\times50$ Gaussian $\mathbf{A}$ and a
       Gaussian $\mathbf{b}$: run gradient descent from $\mathbf{x}\_0 = \mathbf{0}$
       and from a random $\mathbf{x}\_0$, and compare both limits and their
       norms with $\mathbf{A}^{+}\mathbf{b}$.

1. <a id="ex_mdl-svd-low-rank-newton-schulz-basin" name="ex_mdl-svd-low-rank-newton-schulz-basin"></a>[code] **Newton--Schulz basin.** The Newton--Schulz iteration
   $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
   of [Orthogonalized Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-orthogonalized-updates) starts from
   $\mathbf{X} = \mathbf{M}/\\|\mathbf{M}\\|\_F$.
    1. Let $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ be a
       thin SVD. Show directly, without [Eq. 33.5.18](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-odd-polynomial), that
       one step produces $\mathbf{U}\\,p(\boldsymbol{\Sigma})\\,\mathbf{V}^\top$
       with $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ applied to every diagonal
       entry.
    1. Show that $(0,\sqrt3)$ is the immediate basin of 1: $p$ maps it into
       $(0, 1]$, and the iterates $p(p(\cdots p(\sigma\_0)))$ converge to 1
       for every $\sigma\_0\in(0,\sqrt3)$. Show that some starting values
       beyond $\sqrt3$ also reach 1 (try $2.15$) and others do not (try 2).
       Expand $p(1-e)$ in powers of $e$. How fast does the distance to 1
       shrink once it is small?
    1. For a $6\times4$ Gaussian $\mathbf{M}$, count the steps until
       $\\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\\|\_F \lt  10^{-6}$ when the
       iteration starts from $\mathbf{M}/c$ with $c = \\|\mathbf{M}\\|\_F$ and
       with $c = \sigma\_1(\mathbf{M})$. Compare both counts with
       $\log\_{3/2}(1/s\_{\min})+4$, where $s\_{\min}$ is the smallest singular
       value after scaling. Why does Muon divide by $\\|\mathbf{M}\\|\_F$
       although $\sigma\_1(\mathbf{M})$ saves a step?
    1. Start the iteration from $\mathbf{M}/c$ with
       $c = \sigma\_1(\mathbf{M})/2$ and with $c = \sigma\_1(\mathbf{M})/2.5$.
       What does it converge to in each case? Explain both outcomes with the
       polynomial $p$ of (b).

1. <a id="ex_mdl-svd-low-rank-polar-procrustes" name="ex_mdl-svd-low-rank-polar-procrustes"></a>[code] **Polar factor and Procrustes.** ● The polar decomposition
   [Eq. 33.5.17](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-polar) writes a square matrix as
   $\mathbf{A} = \mathbf{Q}\mathbf{P}$ with $\mathbf{Q}$ orthogonal and
   $\mathbf{P}$ symmetric positive semidefinite.
    1. Show that $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ is
       determined by $\mathbf{A}$, and that $\mathbf{Q}$ is determined by
       $\mathbf{A}$ when $\mathbf{A}$ is invertible. Give two different polar
       decompositions of $\mathrm{diag}(1, 0)$.
    1. Show that $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ is an orthogonal
       matrix closest to $\mathbf{A}$ in the Frobenius norm. Reduce the
       problem to maximizing $\mathrm{tr}(\mathbf{R}^\top\mathbf{A})$
       over orthogonal $\mathbf{R}$.
    1. Two embedding spaces that differ by a rotation can be aligned from
       paired points $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ by
       minimizing $\\|\mathbf{R}\mathbf{X}-\mathbf{Y}\\|\_F$ over orthogonal
       $\mathbf{R}$. Use (b) to show that the minimizer is the polar factor of
       $\mathbf{Y}\mathbf{X}^\top$. Test it with $d = 50$, $N = 1000$, a random
       orthogonal $\mathbf{R}$ (the $\mathbf{Q}$ factor of a QR decomposition
       of a Gaussian matrix), Gaussian $\mathbf{X}$, and
       $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, where $\mathbf{E}$ has
       i.i.d. $\mathcal{N}(0, s^2)$ entries for $s\in\\{0, 0.1, 1, 3\\}$.
       Compare $\\|\hat{\mathbf{R}}-\mathbf{R}\\|\_F/\sqrt d$ for this estimate
       and for the unconstrained least-squares estimate
       $\mathbf{Y}\mathbf{X}^{+}$.

1. <a id="ex_mdl-svd-low-rank-randomized-range-finder" name="ex_mdl-svd-low-rank-randomized-range-finder"></a>[code] **Randomized range finder.** ● The randomized SVD of
   [Measuring and Controlling the Spectrum](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-spectrum-control) multiplies $\mathbf{A}$ by a Gaussian
   $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, orthonormalizes
   $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ into $\mathbf{Q}$, and
   truncates the SVD of $\mathbf{Q}^\top\mathbf{A}$ to rank $k$.
    1. Implement it. Build $\mathbf{A}\in\mathbb{R}^{1000\times500}$ as
       $\mathbf{U}\mathrm{diag}(\sigma\_1,\ldots,\sigma\_{500})\mathbf{V}^\top$
       with random orthonormal $\mathbf{U}$ and $\mathbf{V}$, once with the
       fast decay $\sigma\_i = e^{-i/5}$ and once with the slow decay
       $\sigma\_i = 1/i$. For $k = 20$ and $p\in\\{0, 5, 10\\}$, divide the
       spectral-norm error of the rank- $k$ result by $\sigma\_{k+1}$, the
       minimum of [Eq. 33.5.10](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#eq_mdl-eckart-young), and average over 10 draws of
       $\boldsymbol\Omega$. Why does oversampling alone suffice for one
       spectrum but not for the other?
    1. Replace $\mathbf{Y}$ by
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ for
       $q\in\\{1, 2\\}$. How do the ratios change for each spectrum? Explain
       the effect of $q$ with the singular values of
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. How many products with
       $\mathbf{A}$ or $\mathbf{A}^\top$ does each variant cost?

1. <a id="ex_mdl-svd-low-rank-optimal-hard-threshold" name="ex_mdl-svd-low-rank-optimal-hard-threshold"></a>[code] **Optimal hard threshold.** ●● The threshold
   $\tfrac{4}{\sqrt3}\sqrt n\\,\sigma\_{\text{noise}}$ of
   Gavish & Donoho (2014) follows from the behavior of a single signal
   component. Let $\mathbf{A} = \theta\\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$
   be $n\times n$, with unit vectors $\mathbf{u},\mathbf{v}$, $\theta \gt  0$,
   and $\mathbf{N}$ with i.i.d. Gaussian entries
   $\mathcal{N}(0, \sigma\_{\text{noise}}^2)$. Write $x = \theta/(\sqrt n\\,\sigma\_{\text{noise}})$
   and let $(\sigma\_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ be the top singular
   triple of $\mathbf{A}$, with the sign of the pair chosen so that
   $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. As $n\to\infty$,
   Benaych-Georges & Nadakuditi (2012) show that $\sigma\_1$ tends to the
   bulk edge $2\sqrt n\\,\sigma\_{\text{noise}}$ and the singular vectors become
   orthogonal to $\mathbf{u}$ and $\mathbf{v}$ when $x\le1$, and that for
   $x \gt  1$

   $\displaystyle \frac{\sigma\_1}{\sqrt n\\,\sigma\_{\text{noise}}}\to x+\frac1x,\qquad (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$

   The transition at $x = 1$ is the singular-value counterpart of the
   eigenvalue transition at $\beta = \sqrt c$ in exercise
   [Spikes above the bulk](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#ex_mdl-eigendecomposition-spiked-covariance)
   of [Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions).

    1. Two estimates of the signal $\theta\\,\mathbf{u}\mathbf{v}^\top$ are
       the rank-one truncation $\sigma\_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$
       and the zero matrix. Express the squared Frobenius error of each in
       terms of $\theta$, $\sigma\_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ and
       $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. Use the limits to show that the truncation has the smaller asymptotic
       error exactly when $x \gt  \sqrt3$, and that the singular value at
       $x = \sqrt3$ is $\tfrac{4}{\sqrt3}\sqrt n\\,\sigma\_{\text{noise}}$. Which
       signal strengths produce a singular value above the noise edge that
       should nevertheless be discarded?
    1. Check (a) and (b) for $n = 500$ and $\sigma\_{\text{noise}} = 1/\sqrt n$,
       with $x\in\\{0.5, 1.2, 1.5, \sqrt3, 2, 3\\}$ and 10 draws each: compare
       $\sigma\_1$, the squared cosines, and both errors with their limits.

[Discussions](https://d2l.discourse.group/t/36826)

## Further Reading <a id="sec_mdl-linear-algebra-further-reading" name="sec_mdl-linear-algebra-further-reading"></a>

This section connects the linear algebra developed in this chapter to numerical
analysis, random matrix theory, and deep-learning applications, followed by a
curated list of textbooks and courses covering the chapter's core material.
If your main interest is deep learning, start with random projections,
iterative solvers, random matrices and trainable depth, and sketching, then
jump to the final two entries on low-rank attention and spectral-norm
optimizers. Nothing elsewhere in the book depends on this section.

### Geometry and Linear Maps <a id="geometry-and-linear-maps" name="geometry-and-linear-maps"></a>

#### Other Inner Products: Kernel Methods <a id="other-inner-products-kernel-methods" name="other-inner-products-kernel-methods"></a>

The nearest-mean rule of [The Nearest-Mean Classifier](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#subsec_mdl-nearest-mean) classifies a test
image by comparing it with two class averages through a single dot product,
which forces the decision boundary to be a flat hyperplane. That simplicity
breaks down whenever a class is curved or split into clusters, as happens when
distinguishing t-shirts from shirts. Kernel methods keep the exact same
geometric rule and change only the inner product: we replace
$\mathbf{x}\cdot\mathbf{x}\_i$ by a similarity function
$k(\mathbf{x},\mathbf{x}\_i)$ that corresponds to a genuine inner product in
some other, possibly infinite-dimensional, feature space. The class average
becomes a mean in that hidden space, every training example votes with weight
$k(\mathbf{x},\mathbf{x}\_i)$, and the resulting boundary can bend freely in the
original input space. Asking which training points actually need nonzero
weights leads directly to the support vector machine.
Scholkopf & Smola (2002) open their book with this very classifier and
build the full theory of kernel methods from it.

#### Random Projections <a id="random-projections" name="random-projections"></a>

In [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops), we saw that random
directions in high-dimensional space $\mathbb{R}^d$ are almost orthogonal to
one another. Surprisingly, that geometric quirk lets us shrink the dimension of
a dataset without looking at the data at all. The Johnson--Lindenstrauss lemma
(Johnson & Lindenstrauss, 1984) guarantees that for any collection of $n$
points, multiplying by a suitably scaled random Gaussian matrix into $k$
dimensions of order $\varepsilon^{-2}\log n$ preserves all $\binom{n}{2}$
pairwise distances within a factor of $1\pm\varepsilon$, with high probability.
Unlike principal component analysis ([Principal Component Analysis](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pca)), a random
projection is completely data-independent, and its target dimension $k$ does
not even depend on the ambient dimension $d$. The trick therefore pays off most
when $d$ is vastly larger than $\varepsilon^{-2}\log n$.
Dasgupta & Gupta (2003) give a remarkably short proof with explicit
constants, while Vershynin (2018) situates the lemma inside the broader
theory of concentration for random vectors.

#### Solving Linear Systems at Scale <a id="solving-linear-systems-at-scale" name="solving-linear-systems-at-scale"></a>

In [Solving Linear Systems in Practice](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-numerical-issues), we solved linear systems via LU
factorization and noted that the inverse of a large sparse matrix is typically
dense. Why does Gaussian elimination with partial pivoting work so reliably in
floating-point arithmetic, even though pathological worst-case matrices exist?
Trefethen & Bau (1997) give an illuminating explanation of this gap
between worst-case and practical stability, and Higham (2002) provides
the definitive rounding-error analysis.

At large scale, sparse solvers never form $\mathbf{A}^{-1}$, and often avoid
forming dense LU factors altogether. Sparse direct methods carefully reorder
the unknowns so that elimination introduces as few new nonzeros as possible.
Iterative methods go a step further and access the matrix solely through
matrix--vector products $\mathbf{A}\mathbf{x}$, much like power iteration
([Power Iteration](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-power-iteration)). When $\mathbf{A}$ is symmetric positive
definite, the conjugate gradient method of Hestenes & Stiefel (1952)
shrinks the error after $k$ steps by at least a factor of
$2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ in the norm induced by
$\mathbf{A}$, where $\kappa$ is the condition number from
[The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number). Golub & Van-Loan (1996) treat
conjugate gradient and its relatives in full detail.

#### Contraction Order and Tensor Decompositions <a id="contraction-order-and-tensor-decompositions" name="contraction-order-and-tensor-decompositions"></a>

The `einsum` notation of [Tensors and Einstein Summation](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-einsum) specifies the mathematical
result of contracting several tensors, but it leaves open the order in which
pairwise contractions are carried out. That choice can make a dramatic
difference: for $n\times n$ matrices, computing $(\mathbf{A}\mathbf{B})\mathbf{x}$
takes roughly $n^3$ multiplications, whereas $\mathbf{A}(\mathbf{B}\mathbf{x})$
takes only $2n^2$. When many factors are involved, choosing the cheapest order
becomes a search over parenthesizations, which `np.einsum(..., optimize=True)`
and the `opt_einsum` package (Smith & Gray, 2018) automate.

The idea of low-rank approximation also extends beyond matrices to higher-order
tensors, though with a sobering catch. A three-way tensor can be written as a
sum of rank-one outer products
$\mathbf{a}\_i\otimes\mathbf{b}\_i\otimes\mathbf{c}\_i$ (the CP decomposition), as
a small core tensor multiplied by a factor matrix along each mode (the Tucker
decomposition), or as a chain of three-way cores (the tensor train of
Oseledets (2011)). Unfortunately, nothing as clean as the Eckart--Young
theorem holds in general for tensors: determining the CP rank is NP-hard, and a
best approximation of a given CP rank may not even exist. The survey by
Kolda & Bader (2009) is the standard guide to CP and Tucker decompositions
and their algorithms.

### Eigenvalues and Spectra <a id="eigenvalues-and-spectra" name="eigenvalues-and-spectra"></a>

#### Computing Eigenvalues in Practice <a id="computing-eigenvalues-in-practice" name="computing-eigenvalues-in-practice"></a>

There is no formula in radicals for the roots of a general polynomial of degree
five or higher, so every practical eigensolver must iterate. Worse still, no
production library forms the characteristic polynomial of
[The Characteristic Polynomial](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-finding-eigenvalues), because the roots of a polynomial can
be extraordinarily sensitive to tiny rounding errors in its coefficients.
Instead, `eig` first applies orthogonal similarity transformations to reduce
the matrix to Hessenberg form (zero everywhere below the first subdiagonal),
which takes $O(n^3)$ operations. It then runs the shifted QR algorithm: factor
$\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$, form
$\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$, and repeat. Every step is a similarity
transformation, so the eigenvalues never change, while the subdiagonal entries
shrink toward zero and the diagonal reveals the spectrum (complex conjugate
pairs of a real matrix settle into $2\times 2$ diagonal blocks). For symmetric
matrices, the Hessenberg form is tridiagonal, and `eigh` exploits that
structure for major speedups. Trefethen & Bau (1997) derive the QR
algorithm cleanly from power iteration on subspaces, and
Golub & Van-Loan (1996) supply the production engineering details.

#### Pseudospectra and the Kreiss Matrix Theorem <a id="pseudospectra-and-the-kreiss-matrix-theorem" name="pseudospectra-and-the-kreiss-matrix-theorem"></a>

In [Pseudospectra](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-pseudospectra), we saw that for a non-normal matrix,
eigenvalues inside the unit disc do not prevent large transient growth in
$\\|\mathbf{A}^k\\|\_2$. The Kreiss matrix theorem turns the visual intuition of
pseudospectra into a quantitative bound. Defining the Kreiss constant as
$K(\mathbf{A})=\sup\_{|z|\gt 1}(|z|-1)\\|(z\mathbf{I}-\mathbf{A})^{-1}\\|\_2$, the
theorem brackets the worst-case power norm for any $n\times n$ matrix:
$K(\mathbf{A})\le\sup\_k\\|\mathbf{A}^k\\|\_2\le e\\,n\\,K(\mathbf{A})$. You can
prove the lower bound in an exercise in [Section 33.4](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-spectra-in-practice);
the upper bound guarantees that a matrix whose pseudospectra hug the unit disc
closely cannot experience unbounded transient growth.
Trefethen & Embree (2005) develop this theory thoroughly, including its
classic application to fluid flows that transition to turbulence even when
every linearized eigenvalue is strictly stable.

#### Mixing Times and the Spectral Gap <a id="mixing-times-and-the-spectral-gap" name="mixing-times-and-the-spectral-gap"></a>

In the two-page Markov chain of [Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions), the
distance to the stationary distribution shrinks by a factor of 4 at every click
because the second eigenvalue is $1/4$. How many steps does a general Markov
chain need to mix? For a reversible chain, let $\lambda\_\star$ be the largest
modulus among all eigenvalues other than $1$. The number of steps required to
come within total variation distance $\varepsilon$ of the stationary
distribution is bounded both above and below by multiples of
$1/(1-\lambda\_\star)$, where the constants depend on $\varepsilon$ and on the
smallest stationary probability. For a lazy chain—one that stays at its current
state with probability at least $1/2$—all eigenvalues are nonnegative, so
$\lambda\_\star$ is simply the second eigenvalue $\lambda\_2$. Cheeger's
inequality then links the spectral gap $1-\lambda\_2$ from both sides to the
chain's *conductance*, the smallest probability flow leaving any subset
relative to its stationary mass. In other words, you can read the convergence
rate directly from the bottlenecks of the graph. Levin & Peres (2017)
present this theory with great clarity, alongside the convergence results that
[PageRank](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-pagerank) cites from Horn & Johnson (2012).

#### Random Matrices and Trainable Depth <a id="random-matrices-and-trainable-depth" name="random-matrices-and-trainable-depth"></a>

In [Products of Jacobians](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-jacobian-products), we observed that the spectral radii
of individual layer Jacobians do not control the behavior of a long product of
Jacobians. What, then, determines whether a very deep network can be trained
from initialization? Saxe et al. (2014) solve the learning
dynamics of deep linear networks exactly and show that orthogonal initial
weights keep the training time independent of depth, whereas scaled Gaussian
weights cause learning to slow down as depth grows. Extending the analysis to
nonlinear networks, Pennington et al. (2017) use free
probability to compute the full singular value distribution of the
input--output Jacobian. They show that *dynamical isometry*, the regime in
which all singular values cluster tightly near $1$, is achievable with
orthogonal weights and $\tanh$ activations but not with ReLU, and that networks
initialized in this regime train substantially faster at large depth.

#### Spectra of Trained Weights <a id="spectra-of-trained-weights" name="spectra-of-trained-weights"></a>

The Marchenko--Pastur law of [Sample Covariance and the Marchenko--Pastur Law](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-sample-covariance-mp)
describes the singular value spectrum of a matrix of pure independent noise,
which is what the weight matrices of a freshly initialized network look like.
Martin & Mahoney (2021) compare the spectra of trained neural network
weights against this random-matrix baseline and observe that training produces
both sharp outliers and a heavy, power-law tail. They interpret the tail
exponent as a signature of implicit self-regularization. While this departure
from Marchenko--Pastur appears consistently across many architectures, using
the tail exponent to rank model quality without evaluating on test data remains
an empirical correlation rather than a proven theorem.

### Low Rank Beyond the Truncated SVD <a id="low-rank-beyond-the-truncated-svd" name="low-rank-beyond-the-truncated-svd"></a>

#### Matrix Completion and the Nuclear Norm <a id="matrix-completion-and-the-nuclear-norm" name="matrix-completion-and-the-nuclear-norm"></a>

A movie-ratings matrix might have only a few percent of its entries observed,
whereas the Eckart--Young theorem ([Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young)) requires
knowing the entire matrix up front. Matrix completion bridges this gap by
minimizing the *nuclear norm* $\\|\mathbf{Z}\\|\_\ast=\sum\_i\sigma\_i$, which serves
as a convex stand-in for matrix rank in the same way that the $\ell\_1$ norm
stands in for vector sparsity, subject to matching all observed entries.
Candes & Recht (2009) prove that this convex optimization problem recovers
an underlying low-rank matrix exactly, with high probability, from far fewer
than $n^2$ randomly observed entries, provided its singular vectors are spread
out across the coordinates rather than concentrated on a few spikes.
Soft-Impute (Mazumder et al., 2010)
solves the penalized version of this problem by alternating a fill-in step with
soft-thresholding of the singular values.

#### CUR Decompositions and Sketching <a id="cur-decompositions-and-sketching" name="cur-decompositions-and-sketching"></a>

Although the truncated SVD is optimal in approximation error, its singular
vectors mix together all rows and columns, making them difficult to interpret,
and computing a full SVD of an $m\times n$ matrix costs $O(mn\min(m,n))$
operations. A CUR decomposition instead builds an approximation from actual
columns $\mathbf{C}$ and actual rows $\mathbf{R}$ of the data matrix, linked by
a small core matrix $\mathbf{U}$. In [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young), we saw
that the naive strategy of picking the columns with the largest norms loses
badly to the truncated SVD. Mahoney & Drineas (2009) show how to fix this:
sampling columns and rows according to their *leverage scores*, the squared
lengths of their projections onto the top singular vectors, gets within a small
constant factor of the Eckart--Young error with high probability.

More broadly, the randomized range finder of
[Measuring and Controlling the Spectrum](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-spectrum-control) (Halko et al., 2011) is
one example of *sketching*: multiply a large matrix by a thin random matrix and
solve the problem on the much smaller sketch. Woodruff (2014) surveys
how this same idea accelerates least squares and regression, returning a
solution within a $1+\varepsilon$ factor of optimal from a sketch with far
fewer rows than the original dataset.

#### Adapter Variants <a id="adapter-variants" name="adapter-variants"></a>

LoRA ([Low-Rank Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates)) initializes its low-rank update
$\mathbf{B}\mathbf{A}$ with $\mathbf{B}=\mathbf{0}$ and a random
$\mathbf{A}$, which means the earliest gradient steps see the input only
through a random $k$-dimensional subspace unrelated to the pretrained weight.
Several variants change this initialization or parameterization in simple ways.
PiSSA (Meng et al., 2024) initializes $\mathbf{B}\mathbf{A}$ to the
rank- $k$ truncated SVD of the pretrained weight and freezes the residual, so
fine-tuning immediately adapts the principal directions of the original matrix.
DoRA (Liu et al., 2024) decomposes each weight column into a scalar
magnitude and a unit direction, trains the magnitudes directly, and applies the
low-rank update only to the directions.

#### Low Rank in Attention <a id="low-rank-in-attention" name="low-rank-in-attention"></a>

Self-attention over a sequence of $n$ tokens forms an $n\times n$ score matrix,
and several efficient architectures in the attention chapters replace either
that matrix or its key--value cache with a low-rank factorization. Linear
attention ([Section 10.6](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention)) expresses the attention
scores as feature dot products $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$,
capping the rank of the score matrix at the feature dimension. Multi-head
latent attention ([Axis 2: Low-Rank Key--Value Projections](17_chapter_transformers-01-the-transformer-block.md#subsec_kv-cache-low-rank)) (DeepSeek-AI, 2024) compresses
the cache by storing a single low-dimensional latent vector per token instead
of separate keys and values for every head. Linformer
(Wang et al., 2020) starts from the empirical observation that
trained attention matrices have rapidly decaying singular values, and projects
the keys and values along the sequence dimension down to a fixed length.

#### Steepest Descent under Other Norms <a id="steepest-descent-under-other-norms" name="steepest-descent-under-other-norms"></a>

In [Orthogonalized Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-orthogonalized-updates), we computed the polar factor
$\mathbf{U}\mathbf{V}^\top$ of a gradient matrix. Geometrically, this matrix is
the steepest-descent direction when step sizes are measured in the spectral
norm rather than the Euclidean norm. Bernstein & Newhouse (2024) turn that
observation into a unifying lens for deep-learning optimizers: with their
moving averages turned off, Adam reduces to sign descent (steepest descent
under the $\ell\_\infty$ norm), while Shampoo reduces to steepest descent under
the spectral norm. From this viewpoint, choosing the right norm for each layer
is the core design decision, and the update rule follows automatically. The
spectral-norm optimizer built on this idea is developed in [Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon).

### Books, Courses, and Notes <a id="books-courses-and-notes" name="books-courses-and-notes"></a>

**Books**

- [Mathematics for Machine Learning](https://mml-book.github.io/) by Deisenroth, Faisal, and Ong: a free textbook whose Chapters 2 (Linear Algebra), 3 (Analytic Geometry), and 4 (Matrix Decompositions) cover the material of this chapter from a machine-learning perspective.
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/) by Boyd and Vandenberghe: a free book with slides and code organized around least squares and data, pairing well with [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops) and [Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank).
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) and [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) by Gilbert Strang: the classic introduction built around the column picture and the four fundamental subspaces, and its SVD-centered companion for data analysis and optimization.
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/) by Sheldon Axler: a free, determinant-free treatment of eigenvalues, operators, and the spectral theorem ([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)).
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) by Trefethen and Bau: an accessible treatment of conditioning, stability, QR, and the floating-point algorithms behind `solve`, `eig`, and `svd`.

**Courses and Tutorials**

- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) and [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) by Gilbert Strang: complete lecture courses with notes and problem sets.
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) by 3Blue1Brown and [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) by Steve Brunton: visual lectures on linear maps, determinants, eigenvectors, and the SVD.
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) by Kolter and Do (Stanford CS229) and [Immersive Linear Algebra](http://immersivemath.com/ila/index.html) by Ström, Åström, and Akenine-Möller.

[Discussions](https://d2l.discourse.group/t/36856)
