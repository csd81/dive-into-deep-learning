# Linear Algebra <a id="chap_mdl-linear-algebra" name="chap_mdl-linear-algebra"></a>

## Table of Contents

- [Vectors, Angles, and Projections](#sec_mdl-geometry-linear-algebraic-ops)
  - [Vectors and Their Geometry](#vectors-and-their-geometry)
    - [Points and Directions](#points-and-directions)
    - [Projection onto a Line](#projection-onto-a-line)
    - [Cauchy–Schwarz and the Angle](#cauchyschwarz-and-the-angle)
  - [Subspaces and Least Squares](#subspaces-and-least-squares)
    - [Span, Bases, and Subspaces](#span-bases-and-subspaces)
    - [Projection onto a Subspace](#projection-onto-a-subspace)
    - [Gram–Schmidt and QR](#subsec_mdl-gram-schmidt)
  - [Similarity in High Dimensions](#similarity-in-high-dimensions)
    - [Cosine Similarity](#cosine-similarity)
    - [Near-Orthogonality of Random Directions](#near-orthogonality-of-random-directions)
    - [The Scale of Attention Scores](#the-scale-of-attention-scores)
  - [Hyperplanes and Decision Boundaries](#hyperplanes-and-decision-boundaries)
    - [Hyperplanes and Signed Distance](#hyperplanes-and-signed-distance)
    - [The Nearest-Mean Classifier](#subsec_mdl-nearest-mean)
    - [Layers as Stacked Hyperplanes](#layers-as-stacked-hyperplanes)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Matrices as Linear Maps](#sec_mdl-linear-maps)
  - [Linear Maps](#linear-maps)
    - [Columns as Images of the Axes](#subsec_mdl-column-view)
    - [Composition](#subsec_mdl-composition)
    - [Orthogonal Matrices](#subsec_mdl-orthogonal-matrices)
    - [Tensors and Einstein Summation](#subsec_mdl-einsum)
  - [Rank and Invertibility](#rank-and-invertibility)
    - [Column Space and Null Space](#subsec_mdl-column-null-space)
    - [Rank](#subsec_mdl-rank)
    - [Inverses](#subsec_mdl-inverses)
    - [Solving Linear Systems in Practice](#subsec_mdl-numerical-issues)
  - [The Determinant](#the-determinant)
    - [Area of a Parallelogram](#subsec_mdl-parallelogram-area)
    - [The Determinant in General](#subsec_mdl-determinant-general)
    - [Multiplicativity](#subsec_mdl-multiplicativity)
    - [Invertibility and the Determinant](#subsec_mdl-invertibility-determinant)
    - [Block Matrices and Low-Rank Updates](#subsec_mdl-block-matrices)
    - [Limits of the Determinant](#subsec_mdl-det-limits)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Eigendecompositions](#sec_mdl-eigendecompositions)
  - [Eigenvalues and Diagonalization](#eigenvalues-and-diagonalization)
    - [Eigenvectors and Eigenvalues](#subsec_mdl-eigen-definition)
    - [The Characteristic Polynomial](#subsec_mdl-finding-eigenvalues)
    - [Diagonalization](#subsec_mdl-diagonalization)
    - [Algebraic and Geometric Multiplicity](#subsec_mdl-multiplicity)
    - [The Jordan Normal Form](#subsec_mdl-jordan)
    - [Complex Eigenvalues](#subsec_mdl-complex-rotation)
  - [Symmetric Matrices and Quadratic Forms](#symmetric-matrices-and-quadratic-forms)
    - [The Spectral Theorem](#subsec_mdl-spectral-theorem)
    - [Positive Definiteness](#subsec_mdl-psd)
    - [The Rayleigh Quotient](#subsec_mdl-rayleigh)
    - [Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Spectra in Practice](#sec_mdl-spectra-in-practice)
  - [Locating and Computing Eigenvalues](#locating-and-computing-eigenvalues)
    - [Gershgorin Discs](#subsec_mdl-gershgorin)
    - [Power Iteration](#subsec_mdl-power-iteration)
    - [PageRank](#subsec_mdl-pagerank)
  - [Iteration and Stability](#iteration-and-stability)
    - [The Spectral Radius](#subsec_mdl-spectral-radius)
    - [Normal Matrices](#subsec_mdl-normal-matrices)
    - [Transient Growth](#subsec_mdl-transient-growth)
    - [Pseudospectra](#subsec_mdl-pseudospectra)
    - [Products of Jacobians](#subsec_mdl-jacobian-products)
    - [Random Matrices at Initialization](#subsec_mdl-random-matrices)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Singular Value Decomposition and Low-Rank Approximation](#sec_mdl-svd-low-rank)
  - [The Singular Value Decomposition](#the-singular-value-decomposition)
    - [The Factorization and Its Geometry](#subsec_mdl-svd-rotate-scale-rotate)
    - [Existence](#subsec_mdl-svd-via-ata)
    - [Uniqueness and the Largest Stretch](#subsec_mdl-svd-uniqueness)
    - [Singular Values and Eigenvalues](#subsec_mdl-svd-eigenvalues)
    - [The Four Fundamental Subspaces](#subsec_mdl-svd-subspaces)
  - [Low-Rank Approximation](#low-rank-approximation)
    - [Best Low-Rank Approximation](#subsec_mdl-eckart-young)
    - [Principal Component Analysis](#subsec_mdl-pca)
  - [Solving Linear Systems with the SVD](#solving-linear-systems-with-the-svd)
    - [The Pseudoinverse and Least Squares](#subsec_mdl-pseudoinverse)
    - [The Condition Number](#subsec_mdl-condition-number)
  - [The SVD in Deep Learning](#sec_mdl-svd-modern-dl)
    - [Low-Rank Updates](#subsec_mdl-low-rank-updates)
    - [Orthogonalized Updates](#subsec_mdl-orthogonalized-updates)
    - [Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Further Reading](#sec_mdl-linear-algebra-further-reading)
  - [Geometry and Linear Maps](#geometry-and-linear-maps)
    - [Other Inner Products: Kernel Methods](#other-inner-products-kernel-methods)
    - [Random Projections](#random-projections)
    - [Solving Linear Systems at Scale](#solving-linear-systems-at-scale)
    - [Contraction Order and Tensor Decompositions](#contraction-order-and-tensor-decompositions)
  - [Eigenvalues and Spectra](#eigenvalues-and-spectra)
    - [Computing Eigenvalues in Practice](#computing-eigenvalues-in-practice)
    - [Pseudospectra and the Kreiss Matrix Theorem](#pseudospectra-and-the-kreiss-matrix-theorem)
    - [Mixing Times and the Spectral Gap](#mixing-times-and-the-spectral-gap)
    - [Random Matrices and Trainable Depth](#random-matrices-and-trainable-depth)
    - [Spectra of Trained Weights](#spectra-of-trained-weights)
  - [Low Rank Beyond the Truncated SVD](#low-rank-beyond-the-truncated-svd)
    - [Matrix Completion and the Nuclear Norm](#matrix-completion-and-the-nuclear-norm)
    - [CUR Decompositions and Sketching](#cur-decompositions-and-sketching)
    - [Adapter Variants](#adapter-variants)
    - [Low Rank in Attention](#low-rank-in-attention)
    - [Steepest Descent under Other Norms](#steepest-descent-under-other-norms)
  - [Books, Courses, and Notes](#books-courses-and-notes)

Every neural network in this book is built out of matrix products: a linear
layer multiplies its input by a weight matrix, attention multiplies queries by
keys, and a recurrent network multiplies its hidden state by the same matrix at
every step. In [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra), we computed these products without
asking what a matrix actually *does* to the vectors it acts on. This optional
chapter takes up that geometric question, proofs included; nothing in the main
text depends on it, yet seeing the geometry behind matrix products changes how
you read almost every model in the book.

Consider a 784-pixel Fashion-MNIST image mapped to 256 features. How similar
are two images, how much information does the layer discard, and what happens
if we apply the same linear map fifty times in a row? Because we cannot draw in
784 dimensions, our answers come from algebra that carries plane geometry into
any dimension.

A complicated matrix becomes transparent once viewed along the right
directions. Around 1810, Gauss fitted the orbit of the asteroid Pallas to more
observations than unknowns via least squares, a problem our first section
solves and our last revisits. In orthonormal axes, lengths and angles reduce to
dot products; along eigenvectors, a square matrix scales each direction by a
single scalar; and in a pair of singular bases, *any* matrix decomposes into
independent stretches. These ideas explain why attention divides scores by
$\sqrt{d}$ ([Section 10.2](16_chapter_attention.md#sec_attention-scoring-functions)), when recurrent
gradients explode ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)), and what a low-rank adapter can
represent.

The chapter moves in two stages. First, we apply a matrix once:
[Section 33.1](#sec_mdl-geometry-linear-algebraic-ops) extends lengths, angles, and
orthogonal projections (giving the closest point in a subspace), while
[Section 33.2](#sec_mdl-linear-maps) tracks which directions collapse to zero and when
a map is invertible. Next, we choose coordinates tailored to the matrix:
eigenvectors and the spectral theorem for symmetric matrices
([Section 33.3](#sec_mdl-eigendecompositions)), non-normal behavior that eigenvalues
alone miss ([Section 33.4](#sec_mdl-spectra-in-practice)), and singular vectors with
optimal low-rank truncation for any shape ([Section 33.5](#sec_mdl-svd-low-rank)). Two
small matrices keep us honest throughout:
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, with
complex eigenvalues, and the shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, whose
eigenvectors fail to span the plane.

On a first reading, feel free to skim $n$-dimensional determinants and the
discussions of Gershgorin discs, PageRank, and pseudospectra in
[Section 33.4](#sec_mdl-spectra-in-practice). Numerical eigensolvers and linear
solvers are surveyed in [Further Reading](#sec_mdl-linear-algebra-further-reading).

## Vectors, Angles, and Projections <a id="sec_mdl-geometry-linear-algebraic-ops" name="sec_mdl-geometry-linear-algebraic-ops"></a>

Throughout the Basics chapters, we represented every input as a vector: an
image became a list of pixel values, and a word became an embedding. At heart,
machine learning models perform three geometric operations on these vectors.
They *compare* them, as when we measure whether two embeddings are similar;
they *fit* them, as when we seek the combination of features that best matches
a set of targets; and they *separate* them, as when a classifier decides which
side of a boundary an input falls on. In the two-dimensional plane, each of
these operations is a familiar picture of lengths, angles, and shadows. Real
inputs, however, live in spaces of hundreds or thousands of dimensions that
nobody can draw. Do those geometric pictures still mean anything there?

Telling t-shirts from trousers offers a concrete test. Each $28 \times 28$
Fashion-MNIST image ([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)) is a list of $784$ pixel
intensities, so it is a point in $\mathbb{R}^{784}$. Consider the simplest rule
imaginable: compute the average t-shirt and the average pair of trousers, and
assign each new image to whichever average lies closer. In the plane, "closer"
is something we can check by eye; in $\mathbb{R}^{784}$, it becomes a
calculation requiring a single dot product per image. On the $2{,}000$ test
images from these two classes, this rule is right about $92\%$ of the time. The
fact that such a simple rule works so well tells us that the two clouds of
points sit well apart, and that geometric notions like distance remain
meaningful even where we cannot see them.

What carries the geometry of the plane into arbitrary dimensions is the dot
product. Lengths are square roots of dot products, the shadow of one vector
onto another is a ratio of dot products, and the angle between two vectors is
defined directly from them. We develop this geometry in three stages. First, we
study a pair of vectors: projection onto a line, the angle between them, and
the Cauchy–Schwarz inequality, which [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra) proved
algebraically and which we prove again here from a right triangle. Second, we
introduce the language of subspaces (span, independence, basis, and dimension)
that the rest of the chapter relies on, and we solve least squares as a
projection, with the QR factorization as our computational tool. Third, we take
these ideas to high-dimensional images, asking how similar unrelated vectors
are in $\mathbb{R}^d$ and reading a linear classifier as a hyperplane.

Three results stand out above the rest: the residual of a projection is
orthogonal to the line or subspace we project onto, which is what makes the
projection the closest point; Cauchy–Schwarz, which ensures that angles remain
well defined in any dimension; and the typical scale $1/\sqrt{d}$ of the cosine
between random directions in $\mathbb{R}^d$. Aside from loading the dataset,
all code in this section is plain NumPy and runs identically across frameworks.

<a id="geometry-linear-algebraic-ops-imports" name="geometry-linear-algebraic-ops-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Vectors and Their Geometry <a id="vectors-and-their-geometry" name="vectors-and-their-geometry"></a>

#### Points and Directions <a id="points-and-directions" name="points-and-directions"></a>

We can picture a vector in two complementary ways. Viewed as a *point*,
$\mathbf{v} = (3, 2)$ marks the location $3$ units to the right of the *origin*
and $2$ units up. This viewpoint turns an entire dataset into a cloud of
points, turning a classification task such as separating t-shirts from trousers
into a geometric problem of separating two clouds. Viewed as a *direction* (or
displacement), the same vector instructs us to move $3$ steps right and $2$
steps up. Because a displacement can start anywhere, all of the parallel arrows
in [Figure: Two ways to read a vector: as a *point* with coordinates $(x, y)$…](#fig_mdl-la-vectors) represent the same vector.

![Two ways to read a vector: as a *point* with coordinates $(x, y)$ (left), or as a *direction*, an arrow that can start anywhere, so every arrow shown represents the same vector $(3, 2)$ (right).](img/mdl-la-vectors.svg)

<a id="fig_mdl-la-vectors" name="fig_mdl-la-vectors"></a>

The direction viewpoint makes vector addition immediate: follow the first
arrow, then follow the second from its tip, as shown in
[Figure: Vector addition visualized tip to tail: follow the first arrow, then…](#fig_mdl-la-vector-add).

![Vector addition visualized tip to tail: follow the first arrow, then follow the second from where the first ends.](img/mdl-la-vector-add.svg)

<a id="fig_mdl-la-vector-add" name="fig_mdl-la-vector-add"></a>

Subtraction works the same way. Because
$\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$, the difference
$\mathbf{u}-\mathbf{v}$ is simply the displacement arrow that carries us from
the point $\mathbf{v}$ to the point $\mathbf{u}$.

Everything else in this section grows out of a single operation, the *dot
product* introduced in [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra). Given two vectors
$\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$, it multiplies their corresponding
entries and sums the results:

$$\mathbf{u}^\top\mathbf{v} = \sum_{i=1}^d u_i v_i.$$

<p align="right">(33.1.1)</p>

<a id="eq_mdl-dot_def" name="eq_mdl-dot_def"></a>

Since the dot product is symmetric,
$\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$, we often write it as
$\mathbf{u}\cdot\mathbf{v}$: using the dot when we picture two arrows and the
transpose when the product sits inside a matrix expression. For
$\mathbf{u} = (1, 3)$ and $\mathbf{v} = (2, 1)$, we have
$\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$, and the squared length of
$\mathbf{u}$ is $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$.

#### Projection onto a Line <a id="projection-onto-a-line" name="projection-onto-a-line"></a>

How much of a vector $\mathbf{v}$ points along another vector $\mathbf{w}$?
Equivalently, which scalar multiple $t\mathbf{w}$ comes closest to
$\mathbf{v}$? This is the simplest fitting problem in linear algebra: we
approximate $\mathbf{v}$ using a single direction and seek the best
coefficient $t$.

Let us test this on our pair $\mathbf{v} = (1, 3)$ and $\mathbf{w} = (2, 1)$ by
trying a few values of $t$. At $t = 1$, the error
$\mathbf{v} - t\mathbf{w} = (-1, 2)$ has squared length $5$. At $t = 0.5$, the
error is $(0, 2.5)$ with squared length $6.25$; at $t = 1.5$, it is
$(-2, 1.5)$, again with squared length $6.25$. The minimum occurs at $t = 1$,
giving the closest point $(2, 1)$. We call the remaining error the *residual*.
Here the residual is $\mathbf{r} = (-1, 2)$, and notice its dot product with
$\mathbf{w}$: $\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$. The shortest error
meets the line at a right angle. Even better, the squared lengths satisfy a
right-triangle relation: $\|\mathbf{v}\|^2 = 10$, the closest point has squared
length $5$, the residual has squared length $5$, and $10 = 5 + 5$.

This pattern holds in every dimension.

**Proposition (orthogonal projection).** *Let $\mathbf{w} \neq \mathbf{0}$.
The multiple of $\mathbf{w}$ closest to $\mathbf{v}$ is*

$$
\operatorname{proj}_{\mathbf{w}}\mathbf{v}
 = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\,\mathbf{w},
$$

<p align="right">(33.1.2)</p>

<a id="eq_mdl-projection" name="eq_mdl-projection"></a>

*and the residual $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$
satisfies $\mathbf{r}\cdot\mathbf{w} = 0$.*

**Proof.** We minimize the squared error as a function of $t$. Expanding the
dot product of $\mathbf{v} - t\mathbf{w}$ with itself yields a quadratic in
$t$,

$$
q(t) = \|\mathbf{v} - t\mathbf{w}\|^2
 = \|\mathbf{w}\|^2\, t^2 - 2\,(\mathbf{v}\cdot\mathbf{w})\, t + \|\mathbf{v}\|^2.
$$

Because its leading coefficient $\|\mathbf{w}\|^2$ is positive, $q(t)$ has a
unique minimum where its derivative
$q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ vanishes, namely
at $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$.
Substituting $t^\star$ gives [Eq. 33.1.2](#eq_mdl-projection). Checking the residual,
we find
$\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$.
$\blacksquare$

For our example, $q(t) = 5t^2 - 10t + 10$, which reaches its minimum value of
$5$ at $t^\star = 5/5 = 1$, confirming our trial values. We call
$\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ the *projection*, or *shadow*, of
$\mathbf{v}$ onto $\mathbf{w}$. The projection captures the part of
$\mathbf{v}$ aligned with $\mathbf{w}$, while the residual captures the part at
right angles to it. Notice why we required $\mathbf{w} \neq \mathbf{0}$: the
zero vector defines no direction, and setting $\mathbf{w} = \mathbf{0}$ would
divide by zero.

That right angle is the reason squared lengths add cleanly. Two vectors
$\mathbf{a}$ and $\mathbf{b}$ are *orthogonal* whenever
$\mathbf{a}\cdot\mathbf{b} = 0$. Expanding the squared length of their sum
then gives *Pythagoras' theorem*,

$$
\|\mathbf{a} + \mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 .
$$

<p align="right">(33.1.3)</p>

<a id="eq_mdl-pythagoras" name="eq_mdl-pythagoras"></a>

In any dimension, orthogonal components add in squared length with no cross
term. Applying this to the decomposition
$\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$ gives
$\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$,
which is $10 = 5 + 5$ in our example.

We will also need the length of the shadow together with a sign indicating
whether it points in the same direction as $\mathbf{w}$ or opposite to it.
Multiplying the coefficient $t^\star$ by $\|\mathbf{w}\|$ gives this *signed
length*:

$$
\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{w}\|}.
$$

<p align="right">(33.1.4)</p>

<a id="eq_mdl-signed-length" name="eq_mdl-signed-length"></a>

In our example it equals $5/\sqrt{5} = \sqrt{5}$, the length of $(2, 1)$. This
signed length will reappear at the end of the section as the signed distance
from a point to a hyperplane. [Figure: (a) The projection (shadow) of $\mathbf{v}=(1, 3)$ onto…](#fig_mdl-la-projection) illustrates the
entire geometry.

![(a) The projection (shadow) of $\mathbf{v}=(1, 3)$ onto $\mathbf{w}=(2, 1)$ is $(2, 1)$; the residual $(-1, 2)$ meets $\mathbf{w}$ at a right angle, so $\|\mathbf{v}\|^2 = 10 = 5 + 5$. (b) The Cauchy–Schwarz equality case: $\mathbf{v}$ is collinear with $\mathbf{w}$ and the residual vanishes.](img/mdl-la-projection.svg)

<a id="fig_mdl-la-projection" name="fig_mdl-la-projection"></a>

#### Cauchy–Schwarz and the Angle <a id="cauchyschwarz-and-the-angle" name="cauchyschwarz-and-the-angle"></a>

In $784$ dimensions there is no protractor. Can "the angle between two images"
still mean anything? Surprisingly, the answer comes from a much simpler
question: can the shadow of a vector ever be longer than the vector itself?
Panel (a) of [Figure: (a) The projection (shadow) of $\mathbf{v}=(1, 3)$ onto…](#fig_mdl-la-projection) says no, because the shadow is a
leg of a right triangle whose hypotenuse is $\mathbf{v}$. Pythagoras' theorem
turns that picture into a proof that works in every dimension.

**Proposition (Cauchy–Schwarz).** *For all vectors $\mathbf{v}, \mathbf{w}$,*

$$
|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|,
$$

<p align="right">(33.1.5)</p>

<a id="eq_mdl-cauchy-schwarz" name="eq_mdl-cauchy-schwarz"></a>

*with equality if and only if $\mathbf{v}$ and $\mathbf{w}$ are collinear (one
is a scalar multiple of the other).*

**Proof.** If $\mathbf{w} = \mathbf{0}$, both sides vanish and the vectors are
collinear. Otherwise, split $\mathbf{v}$ into its projection onto $\mathbf{w}$
and its orthogonal residual $\mathbf{r}$. By Pythagoras' theorem
[Eq. 33.1.3](#eq_mdl-pythagoras),

$$
\|\mathbf{v}\|^2
 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2
 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2
 = \frac{(\mathbf{v}\cdot\mathbf{w})^2}{\|\mathbf{w}\|^2}.
$$

Multiplying both sides by $\|\mathbf{w}\|^2$ and taking square roots yields the
inequality. Equality holds precisely when $\mathbf{r} = \mathbf{0}$, meaning
$\mathbf{v} = t^\star\mathbf{w}$. Conversely, if $\mathbf{v} = t\mathbf{w}$,
then
$|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$.
$\blacksquare$

In plain terms, a vector's shadow is never longer than the vector itself, and
matches its length only when nothing is left over in the residual. Where
[Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra) proved Cauchy–Schwarz algebraically, here it falls
straight out of panel (a) of [Figure: (a) The projection (shadow) of $\mathbf{v}=(1, 3)$ onto…](#fig_mdl-la-projection), with panel (b)
showing the equality case.

Now we can define angles in any dimension. In the plane, the law of cosines
gives $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$
([Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra)). In $\mathbb{R}^d$ we have no physical triangle
to measure, so we turn this identity into a definition. For nonzero vectors
$\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$, the *angle* between them is

$$\theta = \arccos\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi].$$

<p align="right">(33.1.6)</p>

<a id="eq_mdl-angle_formula" name="eq_mdl-angle_formula"></a>

Because $\arccos$ is defined only on $[-1, 1]$, this formula makes sense only
if the ratio lies inside that interval, and Cauchy–Schwarz guarantees that it
always does. Thus the angle is well defined in every dimension, and the planar
dot-product formula now holds everywhere as an immediate consequence:

$$
\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta.
$$

<p align="right">(33.1.7)</p>

<a id="eq_mdl-dot_geom" name="eq_mdl-dot_geom"></a>

The two equality cases of Cauchy–Schwarz correspond to $\theta = 0$ (vectors
pointing in the same direction) and $\theta = \pi$ (vectors pointing in
opposite directions).

A natural objection arises: does this algebraic definition agree with the angle
a protractor would actually measure? It does. Any two vectors lie inside a
single plane (or a line, if they are collinear), and inside that plane ordinary
geometry applies. Projection gives us rectangular coordinates for that plane:
set $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$ and, provided
$\mathbf{r} \neq \mathbf{0}$, set $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$.
These two vectors have unit length and are orthogonal, so dot products of their
combinations behave just like dot products in $\mathbb{R}^2$. In this
coordinate system, $\mathbf{w} = (\|\mathbf{w}\|, 0)$ and
$\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$.
The angle a protractor measures between these two planar arrows has cosine
$(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$, matching
[Eq. 33.1.6](#eq_mdl-angle_formula). For our worked pair $\mathbf{v} = (1, 3)$ and
$\mathbf{w} = (2, 1)$, we get
$\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$, so $\theta = 45^\circ$.

For nonzero vectors, orthogonality means $\theta = \pi/2$. Defining
orthogonality via $\mathbf{v}\cdot\mathbf{w} = 0$ has the minor convenience of
including the zero vector as well: it is orthogonal to every vector, even
though no angle is defined for it.

Turning [Eq. 33.1.6](#eq_mdl-angle_formula) into code takes only two lines, with one
practical safeguard worth noticing. Let us test it on our worked pair and on a
deliberately tricky collinear pair, $\mathbf{v} = (10^8 + 1, 3, 7)$ and
$3\mathbf{v}$, whose true cosine is $1$ and whose true angle is $0$. For the
collinear pair, we also print the raw cosine minus $1$ and the unclipped
`arccos`.

<a id="geometry-linear-algebraic-ops-dot-products-and-angles" name="geometry-linear-algebraic-ops-dot-products-and-angles"></a>

```python
def angle(v, w):
    cos = v @ w / (np.linalg.norm(v) * np.linalg.norm(w))
    return np.arccos(np.clip(cos, -1, 1))  # roundoff can push |cos| past 1

v = np.array([1e8 + 1, 3, 7])
cos = v @ (3 * v) / (np.linalg.norm(v) * np.linalg.norm(3 * v))
with np.errstate(invalid='ignore'):        # silence the warning for nan
    print(angle(np.array([1., 3]), np.array([2., 1])), cos - 1,
          np.arccos(cos), angle(v, 3 * v))
```

The first number is $0.785 = \pi/4$, matching the $45^\circ$ angle of our
worked pair. The remaining three values show why `np.clip` is essential. In
exact arithmetic, Cauchy–Schwarz keeps the ratio inside $[-1, 1]$. In
floating-point arithmetic, rounding can nudge it past the boundary by one unit
in the last place: here the collinear pair yields $1 + 2.2 \times 10^{-16}$,
causing `np.arccos` to return `nan`. Clipping to $[-1, 1]$ restores the right
answer, $0$.

Cauchy–Schwarz also shows that the length of a sum never exceeds the sum of
the lengths. Expanding $\|\mathbf{v} + \mathbf{w}\|^2$ and bounding the cross
term $2\,\mathbf{v}\cdot\mathbf{w}$ by $2\,\|\mathbf{v}\|\|\mathbf{w}\|$ via
[Eq. 33.1.5](#eq_mdl-cauchy-schwarz) yields the *triangle inequality*,
$\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$, just as in
[Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra).

### Subspaces and Least Squares <a id="subspaces-and-least-squares" name="subspaces-and-least-squares"></a>

#### Span, Bases, and Subspaces <a id="span-bases-and-subspaces" name="span-bases-and-subspaces"></a>

Suppose we measure a quantity three times, at $t = 0, 1, 2$, and want to fit
the best straight line $C + Dt$ to our data. Stack the measurements into a
vector $\mathbf{y} \in \mathbb{R}^3$, collect the times in
$\mathbf{t} = (0, 1, 2)$, and let $\mathbf{1} = (1, 1, 1)$. Evaluating the line
at the three times produces the vector $C\mathbf{1} + D\mathbf{t}$. Finding the
best line therefore means finding the vector of the form
$C\mathbf{1} + D\mathbf{t}$ that lies closest to $\mathbf{y}$. As $C$ and $D$
vary over all real numbers, these candidate vectors sweep out a plane through
the origin in $\mathbb{R}^3$. Projection onto a line handled a single
direction; to handle planes and their higher-dimensional counterparts, we need
a small set of standard terms. Readers already comfortable with span, bases,
and subspaces can skip straight to the next subsection, where we finish the
line fit.

A weighted sum $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ is called a *linear
combination* of $\mathbf{v}_1, \ldots, \mathbf{v}_k$. The collection of all
such combinations is their *span*,

$$
\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k)
 = \bigl\{ a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k
   : a_1, \ldots, a_k \in \mathbb{R} \bigr\}.
$$

In $\mathbb{R}^2$ ([Figure: Left: the span of a single nonzero vector $\mathbf{v}$ is the set of…](#fig_mdl-la-span)), the span of a single nonzero
vector is the line through the origin along its direction, while the span of
two vectors not lying on a common line through the origin is the entire plane.
In our line-fitting problem, the set of all candidate fits is
$\operatorname{span}(\mathbf{1}, \mathbf{t})$.

![Left: the span of a single nonzero vector $\mathbf{v}$ is the set of all its scalar multiples, forming a line through the origin and thus a one-dimensional subspace. Right: two vectors not on a common line through the origin span the whole plane; the dashed parallelogram resolves $\mathbf{x}$ as $2\mathbf{u} + \mathbf{w}$, with unique coordinates because $\mathbf{u}$ and $\mathbf{w}$ are linearly independent.](img/mdl-la-span.svg)

<a id="fig_mdl-la-span" name="fig_mdl-la-span"></a>

Notice that a span is always closed under addition and scalar multiplication:
adding two linear combinations, or scaling one by a real number, produces
another linear combination. Any nonempty set of vectors with these two closure
properties is called a *subspace*. Every subspace must contain the zero vector
$\mathbf{0}$ (just multiply any element by $0$), which means a line or plane
that misses the origin is not a subspace. In $\mathbb{R}^2$, the only subspaces
are the origin alone, the lines through the origin, and $\mathbb{R}^2$ itself;
in $\mathbb{R}^3$, planes through the origin join the list.

A list of vectors that spans a subspace can contain redundancies. Whenever one
vector already lies in the span of the others, we can drop it without shrinking
the span. A list of vectors is *linearly independent* when no such redundancy
exists, meaning that the only linear combination
$a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ equal to $\mathbf{0}$ is the
trivial one with every $a_i = 0$. Our vectors $\mathbf{1}$ and $\mathbf{t}$ are
linearly independent:
$a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ vanishes
only when $a_1 = a_2 = 0$.

A *basis* of a subspace is a linearly independent list of vectors that spans
it. The familiar vectors $\mathbf{e}_1 = (1, 0)$ and $\mathbf{e}_2 = (0, 1)$
form the *standard basis* of $\mathbb{R}^2$, though the slanted pair in
[Figure: Left: the span of a single nonzero vector $\mathbf{v}$ is the set of…](#fig_mdl-la-span) is an equally good basis. A fundamental theorem of
linear algebra (which we use without proof) states that every basis of a given
subspace has the same number of vectors; that shared count is the subspace's
*dimension*. This gives a crisp meaning to the $d$ in "$d$-dimensional space":
$\mathbb{R}^d$ has dimension $d$ because $\mathbf{e}_1, \ldots, \mathbf{e}_d$
is a basis. Likewise, our candidate line fits form a two-dimensional subspace
of $\mathbb{R}^3$.

Linear independence is what gives every point in a subspace unique coordinates.
If $\mathbf{v}_1, \ldots, \mathbf{v}_k$ is a basis of a subspace $S$, then
every $\mathbf{x} \in S$ can be written as
$\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ in only one way. At
least one representation exists because the basis spans $S$. If two
representations existed with coefficients $a_i$ and $b_i$, subtracting them
would give $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$, and independence
forces $a_i = b_i$ for every $i$.

Once we fix a basis, a $k$-dimensional subspace behaves just like
$\mathbb{R}^k$: each point is uniquely named by its coefficient tuple
$(a_1, \ldots, a_k)$. For our line fit, those coordinates are simply the
intercept $C$ and the slope $D$.

#### Projection onto a Subspace <a id="projection-onto-a-subspace" name="projection-onto-a-subspace"></a>

Let us return to the line fit with concrete measurements
$\mathbf{y} = (6, 0, 0)$. We want the point $C\mathbf{1} + D\mathbf{t}$ in the
plane $\operatorname{span}(\mathbf{1}, \mathbf{t})$ closest to $\mathbf{y}$.
When we projected onto a single line, the closest point left a residual
orthogonal to that line. Projecting onto a plane should leave a residual
orthogonal to the entire plane, and therefore orthogonal to both $\mathbf{1}$
and $\mathbf{t}$ (a fact we prove in a moment). Setting both dot products to
zero gives two linear equations in two unknowns:

$$
\begin{aligned}
\mathbf{1}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 6 - 3C - 3D = 0,\\
\mathbf{t}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 0 - 3C - 5D = 0.
\end{aligned}
$$

Subtracting the first equation from the second yields $2D = -6$, so $D = -3$
and $C = 5$. The best-fitting line is $5 - 3t$. Its predicted values at
$t = 0, 1, 2$ are $(5, 2, -1)$, leaving the residual
$\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$. Both orthogonality checks
hold: $\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$ and
$\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$. Pythagoras' theorem again splits
the squared length of $\mathbf{y}$ cleanly: $36 = 30 + 6$. By comparison,
projecting $\mathbf{y}$ onto $\mathbf{1}$ alone yields the constant fit
$\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$ (the sample mean),
whose residual $(4, -2, -2)$ has squared length $24$. Allowing a slope along
$\mathbf{t}$ reduces the squared error from $24$ down to $6$.
[Figure: Least squares as projection: the measurements $\mathbf{y}=(6, 0, 0)$…](#fig_mdl-la-least-squares) shows this projection in $\mathbb{R}^3$.

![Least squares as projection: the measurements $\mathbf{y}=(6, 0, 0)$ lie outside the plane of candidate lines $C\mathbf{1}+D\mathbf{t}$; the closest point in the plane is $(5, 2, -1)$ (the line $5-3t$), and the residual $(1, -2, 1)$ is perpendicular to both $\mathbf{1}$ and $\mathbf{t}$.](img/mdl-la-least-squares.svg)

<a id="fig_mdl-la-least-squares" name="fig_mdl-la-least-squares"></a>

To state and prove the general result cleanly, it helps to choose a basis whose
vectors are mutually orthogonal and have unit length. A basis
$\mathbf{q}_1, \ldots, \mathbf{q}_k$ of a subspace $S \subseteq \mathbb{R}^n$
is *orthonormal* when every vector satisfies $\|\mathbf{q}_i\| = 1$ and
distinct vectors satisfy $\mathbf{q}_i\cdot\mathbf{q}_j = 0$. Every finite
spanning list admits such a basis: [Gram–Schmidt and QR](#subsec_mdl-gram-schmidt) constructs
one using nothing more than projection onto a line. If we place these basis
vectors as the columns of an $n \times k$ matrix $\mathbf{Q}$, orthonormality
takes the compact form $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$, because
entry $(i, j)$ of $\mathbf{Q}^\top\mathbf{Q}$ is
$\mathbf{q}_i\cdot\mathbf{q}_j$. Throughout this chapter, we reserve the letter
$\mathbf{Q}$ for a matrix with orthonormal columns. The following proposition
is the workhorse result that the rest of the chapter draws on most.

**Proposition (projection onto a subspace).** *Let $\mathbf{Q}$ have
orthonormal columns spanning $S$, and set $\mathbf{P} =
\mathbf{Q}\mathbf{Q}^\top$. Then for every $\mathbf{x} \in \mathbb{R}^n$:*
(i) *$\mathbf{P}\mathbf{x} \in S$, and the residual $\mathbf{x} -
\mathbf{P}\mathbf{x}$ is orthogonal to every vector of $S$;*
(ii) *$\mathbf{P}\mathbf{x}$ is the unique closest point of $S$ to
$\mathbf{x}$;*
(iii) *$\mathbf{P}^2 = \mathbf{P}$ and $\mathbf{P}^\top = \mathbf{P}$.*

**Proof.** For (i), $\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$
is a linear combination of the columns of $\mathbf{Q}$, so it lies in $S$.
Multiplying the residual on the left by $\mathbf{Q}^\top$ gives

$$
\mathbf{Q}^\top(\mathbf{x} - \mathbf{P}\mathbf{x})
 = \mathbf{Q}^\top\mathbf{x} - (\mathbf{Q}^\top\mathbf{Q})\,\mathbf{Q}^\top\mathbf{x}
 = \mathbf{0},
$$

so the residual is orthogonal to every column $\mathbf{q}_i$, and therefore to
every linear combination of them. For (ii), take any $\mathbf{s} \in S$ and
write
$\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$.
Since $\mathbf{P}\mathbf{x} - \mathbf{s}$ lies in $S$ while
$\mathbf{x} - \mathbf{P}\mathbf{x}$ is orthogonal to $S$, Pythagoras' theorem
[Eq. 33.1.3](#eq_mdl-pythagoras) gives

$$
\|\mathbf{x} - \mathbf{s}\|^2
 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2
 \ge \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2,
$$

with equality only when $\mathbf{s} = \mathbf{P}\mathbf{x}$. For (iii),
$\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top =
\mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$, and
$\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$.
$\blacksquare$

Conversely, the orthogonality condition in (i) uniquely identifies the closest
point. If some $\mathbf{s} \in S$ leaves a residual $\mathbf{x} - \mathbf{s}$
orthogonal to $S$, then the difference
$\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$
both lies in $S$ and is orthogonal to $S$, hence orthogonal to itself, which
forces $\mathbf{s} = \mathbf{P}\mathbf{x}$. That is why solving the two
orthogonality equations in our line fit was guaranteed to produce the closest
point.

Each half of property (iii) has a clear geometric meaning. The identity
$\mathbf{P}^2 = \mathbf{P}$ says that projecting a second time changes nothing,
since the first projection already landed in $S$. Symmetry,
$\mathbf{P}^\top = \mathbf{P}$, is what makes the projection *orthogonal*. A
matrix satisfying $\mathbf{P}^2 = \mathbf{P}$ without symmetry is an *oblique*
projector: it maps vectors into its column space along a slanted direction and
generally misses the closest point
([Exercise: Orthogonal and oblique projectors](#ex_mdl-geometry-linear-algebraic-ops-projectors)). In the
one-dimensional case $k = 1$, taking the single unit column
$\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$ reduces
$\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ directly to our earlier line
projection [Eq. 33.1.2](#eq_mdl-projection).

Our line fit is one example of *least squares*, the optimization problem at the
heart of linear regression. Let $\mathbf{A}$ be a data matrix whose rows are
examples and whose columns are features, and let $\mathbf{y}$ be the vector of
targets. Least squares seeks the coefficient vector $\mathbf{x}$ that minimizes
the squared error:

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{y}\|^2 .
$$

<p align="right">(33.1.8)</p>

<a id="eq_mdl-least-squares" name="eq_mdl-least-squares"></a>

As $\mathbf{x}$ varies over all coefficient vectors, $\mathbf{A}\mathbf{x}$
traces out the span of the columns of $\mathbf{A}$, known as its *column space*
$\operatorname{col}(\mathbf{A})$. Least squares therefore asks for the point in
$\operatorname{col}(\mathbf{A})$ closest to $\mathbf{y}$. By our projection
proposition, that point is the one whose residual $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$
is orthogonal to every column of $\mathbf{A}$. Writing this orthogonality
condition as $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$
produces the *normal equations*,

$$
\mathbf{A}^\top\mathbf{A}\,\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}.
$$

<p align="right">(33.1.9)</p>

<a id="eq_mdl-normal-equations" name="eq_mdl-normal-equations"></a>

These are the matrix form of the $2 \times 2$ system we solved by hand:
for the line fit, $\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ gives
$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$
and $\mathbf{A}^\top\mathbf{y} = (6, 0)$. Whenever the columns of $\mathbf{A}$
are linearly independent, $\mathbf{A}^\top\mathbf{A}$ is invertible and the
optimal coefficients $\hat{\mathbf{x}}$ are unique. Even when the columns are
dependent, the fitted vector $\mathbf{A}\hat{\mathbf{x}}$ remains unique
because it is still the closest point in $\operatorname{col}(\mathbf{A})$,
though more than one coefficient vector $\hat{\mathbf{x}}$ can produce it.

In code, we therefore have two ways to compute the fit $5 - 3t$: solve the
normal equations directly, or project using $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$.
To obtain $\mathbf{Q}$, we call `np.linalg.qr`, which builds an orthonormal
basis for the column space of a matrix with independent columns (we will
construct one by hand in the next subsection).

<a id="mdl-geometry-linear-algebraic-ops-projection-onto-a-subspace" name="mdl-geometry-linear-algebraic-ops-projection-onto-a-subspace"></a>

```python
A = np.array([[1., 0], [1, 1], [1, 2]])     # columns 1 and t
y = np.array([6., 0, 0])
x_hat = np.linalg.solve(A.T @ A, A.T @ y)   # normal equations
Q, R = np.linalg.qr(A)                      # orthonormal basis of col(A)
P = Q @ Q.T
r = y - P @ y
print(x_hat.round(6), (P @ y).round(6), r.round(6))
print(np.linalg.norm(P @ P - P), np.linalg.norm(Q.T @ r))
```

Both routes recover our hand calculation: the coefficients $C = 5$ and
$D = -3$, the projected values $(5, 2, -1)$, and the residual $(1, -2, 1)$. The
two check norms on the second line vanish up to floating-point roundoff,
confirming $\mathbf{P}^2 = \mathbf{P}$ and $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$.

On a tiny, well-behaved problem like this, the two methods agree completely.
When the columns of $\mathbf{A}$ are nearly dependent, however, forming
$\mathbf{A}^\top\mathbf{A}$ squares the problem's condition number, its
sensitivity to rounding errors (as we will show in
[The Condition Number](#subsec_mdl-condition-number)). For
that reason, production least-squares solvers avoid the normal equations and
work with an orthonormal basis of the column space instead.

#### Gram–Schmidt and QR <a id="subsec_mdl-gram-schmidt" name="subsec_mdl-gram-schmidt"></a>

How do we actually build an orthonormal basis? By repeated projection. Given
two linearly independent vectors, keep the direction of the first and subtract
from the second its shadow along the first. By our projection proposition,
whatever remains is orthogonal to the first vector.

Let us carry this out on $\mathbf{a}_1 = (3, 4)$ and $\mathbf{a}_2 = (1, 0)$.
Normalizing $\mathbf{a}_1$ gives $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$.
The shadow of $\mathbf{a}_2$ onto $\mathbf{q}_1$ is
$(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$.
Subtracting it leaves $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$, a vector of
length $0.8$ that is indeed orthogonal to $\mathbf{q}_1$
($0.384 - 0.384 = 0$). Normalizing this remainder gives
$\mathbf{q}_2 = (0.8, -0.6)$. Reading the steps in reverse writes each original
vector in terms of the new orthonormal basis:

$$
\mathbf{a}_1 = 5\,\mathbf{q}_1,
\qquad
\mathbf{a}_2 = 0.6\,\mathbf{q}_1 + 0.8\,\mathbf{q}_2 .
$$

In matrix notation, this is $\mathbf{A} = \mathbf{Q}\mathbf{R}$, where
$\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$,
$\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$, and
$\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$
collects the dot products $\mathbf{q}_i\cdot\mathbf{a}_j$. Notice why
$\mathbf{R}$ is upper triangular: by construction, each $\mathbf{a}_j$ depends
only on $\mathbf{q}_1, \ldots, \mathbf{q}_j$.

Extending this idea to any linearly independent list
$\mathbf{a}_1, \ldots, \mathbf{a}_k$ gives the *Gram–Schmidt process*. We
process the vectors in order: for each $\mathbf{a}_j$, subtract its projections
[Eq. 33.1.2](#eq_mdl-projection) onto the unit vectors $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$
already constructed, and normalize the remainder to obtain $\mathbf{q}_j$. The
result is both an orthonormal basis for
$\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ and the *QR
factorization* $\mathbf{A} = \mathbf{Q}\mathbf{R}$, where $\mathbf{Q}$ has
orthonormal columns and $\mathbf{R}$ is upper triangular with positive diagonal
entries. Linear independence is essential for the factorization, because a
vector that already lies in the span of its predecessors leaves a zero
remainder that cannot be normalized. If we only want an orthonormal basis for
the span, we can simply skip any vector with a zero remainder and continue.
Every finite spanning list therefore yields an orthonormal basis, justifying
the existence claim we relied on earlier.

Numerical libraries compute the QR factorization using a different algorithm
based on reflections, which behaves much better in floating-point arithmetic.
Its output matches Gram–Schmidt only up to signs: negating a column of
$\mathbf{Q}$ together with the corresponding row of $\mathbf{R}$ leaves the
product $\mathbf{Q}\mathbf{R}$ untouched. When $\mathbf{A}$ has independent
columns, those sign flips are the only ambiguity. Let us compare our two-step
Gram–Schmidt calculation against `np.linalg.qr` and verify that they produce
the same columns up to sign.

<a id="mdl-geometry-linear-algebraic-ops-gram-schmidt-and-qr" name="mdl-geometry-linear-algebraic-ops-gram-schmidt-and-qr"></a>

```python
a1, a2 = np.array([3., 4]), np.array([1., 0])
q1 = a1 / np.linalg.norm(a1)
v = a2 - (q1 @ a2) * q1                     # remove the shadow on q1
q2 = v / np.linalg.norm(v)
Q_qr, R_qr = np.linalg.qr(np.stack([a1, a2], axis=1))
print(np.stack([q1, q2], axis=1).round(6))
print(Q_qr.round(6))
print(R_qr.round(6))
```

Gram–Schmidt produces $(0.6, 0.8)$ and $(0.8, -0.6)$, while `np.linalg.qr`
returns the negatives of both columns along with diagonal entries $-5$ and
$-0.8$ in $\mathbf{R}$: the same basis and, up to sign, the same dot products
$5$, $0.6$, and $0.8$ we found by hand. In floating point, the order in which
we perform the subtractions also matters. On nearly dependent columns, the
formulation above, known as *classical* Gram–Schmidt, gradually loses
orthogonality ([Exercise: Gram–Schmidt in floating point](#ex_mdl-geometry-linear-algebraic-ops-gram-schmidt)).

### Similarity in High Dimensions <a id="similarity-in-high-dimensions" name="similarity-in-high-dimensions"></a>

Up to this point, every result came with a picture in $\mathbb{R}^2$ or
$\mathbb{R}^3$. Now we move to spaces where no picture is possible, asking how
similar two real images are and what similarity we should expect between
unrelated vectors by pure chance. We load the Fashion-MNIST dataset
([Section 3.2](08_chapter_linear-classification.md#sec_fashion_mnist)) through `d2l.FashionMNIST` as NumPy arrays,
flattening each image into a $784$-pixel row scaled to $[0, 1]$.

<a id="geometry-linear-algebraic-ops-hyperplanes-1" name="geometry-linear-algebraic-ops-hyperplanes-1"></a>

```python
data = d2l.FashionMNIST()
X_train = data.train.data.numpy().reshape(-1, 784) / 255
y_train = data.train.targets.numpy()
X_test = data.val.data.numpy().reshape(-1, 784) / 255
y_test = data.val.targets.numpy()
X_train.shape, X_test.shape
```

Each of these $70{,}000$ images is now a point in $\mathbb{R}^{784}$.

#### Cosine Similarity <a id="cosine-similarity" name="cosine-similarity"></a>

The ratio inside [Eq. 33.1.6](#eq_mdl-angle_formula) is the *cosine similarity*
([Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra)),

$$
\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\,\|\mathbf{w}\|}
 \;\in\; [-1, 1].
$$

<p align="right">(33.1.10)</p>

<a id="eq_mdl-cosine-sim" name="eq_mdl-cosine-sim"></a>

Cosine similarity compares directions while ignoring lengths: an image and a
copy of it dimmed to $10\%$ brightness sit far apart in Euclidean distance, yet
their cosine similarity is still $1$.

That scale invariance makes cosine similarity the standard metric for
nearest-neighbor retrieval over embeddings and for contrastive learning
objectives such as SimCLR (Chen et al., 2020), which align
the directions of embeddings produced from two views of the same image.
The attention layer of the original transformer makes a different choice: it
uses the *unnormalized* dot product scaled by $1/\sqrt{d}$ (for reasons we
derive shortly), so vector lengths remain informative there. Many later models
normalize queries and keys first ([Query--Key Normalization (QK-Norm)](17_chapter_transformers.md#subsec_qk-norm)), which turns the
score back into a scaled cosine.

#### Near-Orthogonality of Random Directions <a id="near-orthogonality-of-random-directions" name="near-orthogonality-of-random-directions"></a>

Suppose we pick two unrelated images or two unrelated embeddings. What cosine
similarity should we expect between them purely by chance? Without a baseline,
we cannot judge whether an observed cosine is meaningfully large. The cleanest
baseline is a direction chosen uniformly at random on the unit sphere, with no
preference for any region of space.

**Proposition (near-orthogonality).** *Fix a unit vector $\mathbf{u} \in
\mathbb{R}^d$ and let $\mathbf{v}$ be drawn uniformly from the unit sphere in
$\mathbb{R}^d$. Then $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ satisfies*

$$
\mathbb{E}[\cos\theta] = 0,
\qquad
\textrm{Var}(\cos\theta) = \frac{1}{d},
\qquad
\Pr\bigl(|\cos\theta| \ge \varepsilon\bigr) \le \frac{1}{d\,\varepsilon^2}
\quad \textrm{for every } \varepsilon > 0.
$$

**Proof.** Because the uniform distribution on the sphere is invariant under
rotations, we may rotate coordinates so that $\mathbf{u} = \mathbf{e}_1$; then
$\cos\theta = v_1$. The distribution is also unchanged by sign reversal
$\mathbf{v} \mapsto -\mathbf{v}$, so $\mathbb{E}[v_1] = 0$. By symmetry, every
coordinate has the same second moment $\mathbb{E}[v_i^2]$. Since
$\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$, taking expectations yields
$d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$, and
therefore $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$. The tail bound
follows immediately from Chebyshev's inequality,
$\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$
([Section 1.6](06_chapter_preliminaries.md#sec_prob)).
$\blacksquare$

The typical cosine between two random directions is therefore of order
$1/\sqrt{d}$. In $d = 784$, the standard deviation is $1/28 \approx 0.036$,
meaning two random directions in image space are almost always within a few
degrees of orthogonal. Chebyshev's inequality bounds the probability of seeing
$|\cos\theta| \ge 0.1$ by $1/(784 \cdot 0.01) \approx 0.13$, whereas the true
probability is under $0.01$. Chebyshev is loose because it uses only the
variance; sharper exponential bounds appear in
[Section 36.9](33_chapter_mdl-probability-statistics.md#sec_mdl-concentration-generalization).

Low dimensions look completely different ([Figure: Histograms of the cosine between independent random unit vectors in…](#fig_mdl-la-cosine-highd)).
In the plane ($d = 2$), the angle between a fixed direction and a random one is
uniform on $[0, \pi]$, so landing within $0.1$ radians of orthogonal is just as
likely as landing within $0.1$ radians of collinear (about $6\%$ each). Yet the
*cosine* piles up near $\pm 1$, because $\cos\theta$ flattens out near
$\theta = 0$ and $\theta = \pi$: the probability that $|\cos\theta| > 0.9$ is
about $0.29$, compared with only $0.06$ for $|\cos\theta| < 0.1$. In $d = 3$,
the cosine is uniform on $[-1, 1]$, a classical result known to
Archimedes. Starting at $d = 4$, the density peaks at $0$; by $d = 10$ it forms
a bell of width $1/\sqrt{10} \approx 0.32$, and by $d = 1000$ it has narrowed
into a sharp spike of width roughly $0.03$.

![Histograms of the cosine between independent random unit vectors in dimensions $d = 2$, $10$, and $1000$. In $d = 2$, the cosine piles up near $\pm 1$ even though the angle is uniform. By $d = 10$ it forms a bell around $0$, and by $d = 1000$ it concentrates into a narrow spike of width $\approx 1/\sqrt{d}$, matching the proposition.](img/mdl-la-cosine-highd.svg)

<a id="fig_mdl-la-cosine-highd" name="fig_mdl-la-cosine-highd"></a>

Let us check this isotropic baseline in $d = 784$ by simulation. Because a
standard Gaussian vector's distribution is rotationally invariant, normalizing
it produces a uniformly random unit vector. In the same cell, we also estimate
a variance we will need for attention in a moment: the variance of
$\mathbf{q}\cdot\mathbf{k}$ for independent standard normal vectors in $64$
dimensions.

<a id="mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-1" name="mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-1"></a>

```python
rng = np.random.default_rng()
d = 784
U = rng.standard_normal((10000, d))
U /= np.linalg.norm(U, axis=1, keepdims=True)
V = rng.standard_normal((10000, d))
V /= np.linalg.norm(V, axis=1, keepdims=True)
q, k = rng.standard_normal((10000, 64)), rng.standard_normal((10000, 64))
np.std((U * V).sum(axis=1)), 1 / np.sqrt(d), np.var((q * k).sum(axis=1))
```

The empirical standard deviation matches $1/\sqrt{784} \approx 0.036$, and the
variance of the unnormalized dot product is close to $64$, the dimension.

Real data, however, rarely look isotropic. Do two unrelated Fashion-MNIST
images behave like nearly orthogonal vectors? Let us sample $5{,}000$ random
pairs of test images and measure their cosines, first on the raw pixels and
then after subtracting the mean training image.

<a id="mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-2" name="mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-2"></a>

```python
def cosines(A, B):
    """Cosine similarity between corresponding rows of A and B."""
    return (A * B).sum(axis=1) / (np.linalg.norm(A, axis=1)
                                  * np.linalg.norm(B, axis=1))

i, j = rng.integers(0, len(X_test), (2, 5000))
mean_image = X_train.mean(axis=0)
raw = cosines(X_test[i], X_test[j])
centered = cosines(X_test[i] - mean_image, X_test[j] - mean_image)
raw.mean(), raw.std(), centered.mean(), centered.std()
```

Not even close. Raw images have an average cosine around $0.6$ with a standard
deviation of roughly $0.18$, nowhere near $0 \pm 0.036$. The reason is simple:
pixel intensities are non-negative, so every image lives in the same positive
orthant of $\mathbb{R}^{784}$, making negative dot products impossible.
Subtracting the mean image centers the cosines at $0$, yet their standard
deviation, about $0.34$, is still nearly ten times the isotropic value. By our
proposition, a spread of $0.34$ corresponds to random directions in only eight
or nine dimensions ($1/0.34^2$ lies between $8$ and $9$). Judged by their
cosines, the centered images behave like a cloud living in fewer than ten
dimensions rather than $784$, an early glimpse of the low-rank structure we
will study in [Section 33.5](#sec_mdl-svd-low-rank). Practically, this means a cosine
counts as large only when it stands out above the spread of unrelated pairs
from the *same* dataset; training an embedding model is what pushes related
pairs above that background.

#### The Scale of Attention Scores <a id="the-scale-of-attention-scores" name="the-scale-of-attention-scores"></a>

Dot-product attention ([Section 10.2](16_chapter_attention.md#sec_attention-scoring-functions)) scores a
query $\mathbf{q} \in \mathbb{R}^d$ against keys
$\mathbf{k}_1, \mathbf{k}_2, \ldots$ using
$\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ and passes those scores through a
softmax (Vaswani et al., 2017). A brief variance calculation
explains where the $\sqrt{d}$ comes from. Suppose all $2d$ entries of
$\mathbf{q}$ and $\mathbf{k}$ are mutually independent with mean $0$ and
variance $1$. Each product $q_i k_i$ then has mean $0$ and variance
$\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, and distinct terms are uncorrelated
because
$\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$
for $i \neq j$. The variances of the $d$ terms therefore add:

$$
\textrm{Var}(\mathbf{q}\cdot\mathbf{k})
 = \sum_{i=1}^d \textrm{Var}(q_i k_i) = d.
$$

Thus the raw dot products have standard deviation $\sqrt{d}$, which grows with
the head dimension; dividing by $\sqrt{d}$ restores unit variance. Without that
scaling, the softmax saturates into near-one-hot weights. For $d = 64$, raw
scores have standard deviation $8$, and two scores separated by $8$ receive
softmax weights $0.9997$ and $0.0003$; dividing by $\sqrt{d} = 8$ brings the
weights back to a healthy $0.73$ and $0.27$. Geometry gives the exact same
scaling: each vector has length roughly $\sqrt{d}$, while the cosine between
unrelated directions is roughly $1/\sqrt{d}$, so their dot product has typical
magnitude $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$.

Near-orthogonality does not, however, make unrelated keys harmless when there
are many of them. Although any single unrelated cosine has scale $1/\sqrt{d}$,
the *largest* cosine among $n$ independent keys grows, to leading order, like
$\sqrt{2\ln n / d}$. In a large retrieval index, that worst-case background
match is several times larger than $1/\sqrt{d}$, so a relevant key
must clear a much higher bar, which is what training arranges
([Exercise: Cosines between random vectors](#ex_mdl-geometry-linear-algebraic-ops-random-cosines) puts concrete
numbers on this effect).

### Hyperplanes and Decision Boundaries <a id="hyperplanes-and-decision-boundaries" name="hyperplanes-and-decision-boundaries"></a>

A linear classifier asks two geometric questions about an input $\mathbf{x}$:
which side of a decision boundary does it fall on, and how far is it from that
boundary? Throughout this section, we write the boundary as
$\mathbf{w}\cdot\mathbf{x} + b = 0$.

#### Hyperplanes and Signed Distance <a id="hyperplanes-and-signed-distance" name="hyperplanes-and-signed-distance"></a>

In the plane, this equation defines a straight line, and a quick example shows
the roles of $\mathbf{w}$ and $b$. Take $\mathbf{w} = (2, 1)$ and $b = -1$. The
points satisfying $2x + y - 1 = 0$ form the line $y = 1 - 2x$. Every point
$\mathbf{x}$ on this line satisfies $\mathbf{w}\cdot\mathbf{x} = -b$, so its
shadow onto $\mathbf{w}$ has the same signed length
[Eq. 33.1.4](#eq_mdl-signed-length):

$$
\frac{\mathbf{w}\cdot\mathbf{x}}{\|\mathbf{w}\|} = \frac{-b}{\|\mathbf{w}\|} = \frac{1}{\sqrt{5}}.
$$

Geometrically, the line runs perpendicular to $\mathbf{w}$ and crosses it at
signed position $-b/\|\mathbf{w}\|$, at distance
$|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$ from the origin.

Nothing changes in higher dimensions. A *hyperplane* in $\mathbb{R}^d$ is a set
$\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ with
$\mathbf{w} \neq \mathbf{0}$; we call $\mathbf{w}$ its *normal* vector and $b$
its *offset*. It is simply a shifted copy of the subspace
$\mathbf{w}\cdot\mathbf{x} = 0$, which has dimension $d - 1$
([Rank](#subsec_mdl-rank)): a line in $\mathbb{R}^2$, a plane in
$\mathbb{R}^3$, and a $783$-dimensional flat sheet inside image space. The
hyperplane partitions $\mathbb{R}^d$ into two *half-spaces*,
$\mathbf{w}\cdot\mathbf{x} + b > 0$ and $\mathbf{w}\cdot\mathbf{x} + b < 0$.
Adjusting $b$ translates the hyperplane parallel to itself along $\mathbf{w}$
without tilting it.

How far is an arbitrary point $\mathbf{x}$ from the hyperplane? Pick any point
$\mathbf{x}_0$ lying on the hyperplane, so $\mathbf{w}\cdot\mathbf{x}_0 = -b$.
The distance from $\mathbf{x}$ to the hyperplane is the signed length of the
shadow of the displacement $\mathbf{x} - \mathbf{x}_0$ onto the normal
$\mathbf{w}$, giving the *signed distance*

$$
\frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|}
 = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}.
$$

<p align="right">(33.1.11)</p>

<a id="eq_mdl-signed-distance" name="eq_mdl-signed-distance"></a>

Notice that $\mathbf{x}_0$ drops out completely: the signed distance depends
only on $\mathbf{x}$, $\mathbf{w}$, and $b$. It is positive on the side
$\mathbf{w}$ points toward, negative on the opposite side, and zero on the
hyperplane itself. In our planar example, the origin sits at signed distance
$-1/\sqrt{5}$, while the point $(1, 1)$ has score
$\mathbf{w}\cdot\mathbf{x} + b = 2$, placing it at signed distance
$+2/\sqrt{5} \approx 0.89$ on the positive side; its closest point on the line
is $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$. The point $(0, 1)$ scores $0$ and lies
directly on the line ([Figure: The hyperplane $\mathbf{w}\cdot\mathbf{x}+b=0$ with normal…](#fig_mdl-la-hyperplane)).

![The hyperplane $\mathbf{w}\cdot\mathbf{x}+b=0$ with normal $\mathbf{w}$. Left: for $\mathbf{w}=(2, 1)$ and $b=-1$, the hyperplane is the line $2x+y=1$ at distance $1/\sqrt{5}$ from the origin; the point $(1, 1)$ lies at signed distance $2/\sqrt{5}$ on the side $\mathbf{w}$ points toward, and the shaded half-plane is $\mathbf{w}\cdot\mathbf{x}+b>0$. Right: in three dimensions the same equation defines a plane.](img/mdl-la-hyperplane.svg)

<a id="fig_mdl-la-hyperplane" name="fig_mdl-la-hyperplane"></a>

For a labeled example $(\mathbf{x}, y)$ with $y \in \{-1, +1\}$, we also want
to know whether it falls on the *correct* side. Multiplying the signed distance
by the label defines the *margin*,
$y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$, which is positive when the
classification is right and grows larger the deeper the point sits inside its
own half-space. Rescaling $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ for any
$c > 0$ leaves both the hyperplane and the margin unchanged, while multiplying
the raw score $\mathbf{w}\cdot\mathbf{x} + b$ by $c$. Any learning objective
that maximizes the raw score must therefore constrain the scale of $\mathbf{w}$.

#### The Nearest-Mean Classifier <a id="subsec_mdl-nearest-mean" name="subsec_mdl-nearest-mean"></a>

Which hyperplane should we pick to separate two classes? The simplest rule
requires no iterative training at all: assign $\mathbf{x}$ to the class whose
mean lies closer. Remarkably, this rule is itself a single hyperplane. Let
$\bar{\mathbf{x}}_0$ and $\bar{\mathbf{x}}_1$ denote the two class means.
Expanding both squared distances, the quadratic term $\|\mathbf{x}\|^2$ cancels
on both sides:

$$
\begin{aligned}
\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2
&\iff -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_1 + \|\bar{\mathbf{x}}_1\|^2
      < -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_0 + \|\bar{\mathbf{x}}_0\|^2 \\
&\iff (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0)\cdot\mathbf{x}
      - \tfrac12\bigl(\|\bar{\mathbf{x}}_1\|^2 - \|\bar{\mathbf{x}}_0\|^2\bigr) > 0.
\end{aligned}
$$

Using the identity
$\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$,
the final inequality becomes $\mathbf{w}\cdot\mathbf{x} + b > 0$ with

$$
\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0,
\qquad
b = -\mathbf{w}\cdot\tfrac12\left(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1\right).
$$

So "nearest mean" is just the perpendicular bisector hyperplane: its normal
points from one mean to the other, and it cuts directly through their midpoint.
There is no threshold to tune by hand, and the rule is invariant to uniform
pixel rescaling: multiplying every pixel by $c > 0$ sends
$\mathbf{w} \to c\mathbf{w}$ and $b \to c^2 b$, scaling every score by $c^2$
without changing a single prediction
([Exercise: Nearest means and invariance](#ex_mdl-geometry-linear-algebraic-ops-nearest-centroid) extends this
invariance to rotations and translations, and constructs a per-pixel rescaling
that *does* change predictions).

Before testing this classifier on t-shirts and trousers, let us inspect the two
class means and compute the angle between them.

<a id="geometry-linear-algebraic-ops-hyperplanes-2" name="geometry-linear-algebraic-ops-hyperplanes-2"></a>

```python
X0, X1 = X_train[y_train == 0], X_train[y_train == 1]    # t-shirts, trousers
mean_0, mean_1 = X0.mean(axis=0), X1.mean(axis=0)
d2l.show_images([mean_0.reshape(28, 28), mean_1.reshape(28, 28)], 1, 2,
                titles=['mean t-shirt', 'mean trousers'], cmap='Greys')
np.degrees(angle(mean_0, mean_1))
```

Both mean images are blurry yet immediately recognizable. They sit only about
$33^\circ$ apart (a cosine of $0.84$), far from orthogonal, because both
garments occupy the bright center of the frame. Seeing the two means so close
in angle might make us pessimistic, but the nearest-mean classifier does not
require orthogonal means; it relies only on their *difference*. Let us evaluate
it on all $2{,}000$ test images of t-shirts and trousers.

<a id="geometry-linear-algebraic-ops-hyperplanes-4" name="geometry-linear-algebraic-ops-hyperplanes-4"></a>

```python
w = mean_1 - mean_0
b = -w @ (mean_0 + mean_1) / 2
mask = (y_test == 0) | (y_test == 1)
X2, y2 = X_test[mask], y_test[mask]
predictions = X2 @ w + b > 0                              # True: trousers
np.mean(predictions == (y2 == 1))
```

The rule classifies about $92\%$ of the test images correctly, putting only
$169$ of the $2{,}000$ on the wrong side. All we did was average each class and
check which side of one hyperplane each test image falls on.

To understand where the remaining errors come from, we compress every test
image to a single number, its signed distance [Eq. 33.1.11](#eq_mdl-signed-distance)
to the boundary, and plot the histogram for each class.

<a id="geometry-linear-algebraic-ops-projection-histogram" name="geometry-linear-algebraic-ops-projection-histogram"></a>

```python
dist = (X2 @ w + b) / np.linalg.norm(w)         # signed distance to boundary
bins = np.linspace(dist.min(), dist.max(), 51)
counts = [np.histogram(dist[y2 == c], bins)[0] for c in (0, 1)]
top = max(counts[0].max(), counts[1].max())
d2l.plot([bins[:-1]] * 2 + [[0, 0]], counts + [[0, top]], 'signed distance',
         'number of images', fmts=('-', 'm--', 'k:'),
         legend=['t-shirts', 'trousers', 'boundary'], figsize=(5, 3))
```

The two classes form distinct modes whose tails cross the boundary. T-shirts
form a broad hump centered around $-4$, while trousers form a sharper peak near
$+4$ with a long tail stretching toward zero. On average, each class sits near
the signed distance of its training mean, $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$.
Let us quantify this picture by computing each class's standard deviation along
$\mathbf{w}$ and counting how many examples land on the wrong side.

<a id="mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-1" name="mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-1"></a>

```python
(dist[y2 == 0].std(), dist[y2 == 1].std(),
 int((dist[y2 == 0] > 0).sum()), int((dist[y2 == 1] < 0).sum()))
```

Along $\mathbf{w}$, t-shirts have a standard deviation of about $2.4$ and
trousers about $1.7$, with $101$ t-shirts and $68$ trousers misclassified.
Because each class center lies less than two standard deviations from the
boundary, an error rate of several percent is entirely expected. Notice the
built-in limitation of the midpoint rule: it looks only at the two class means
and has no way to account for the size or shape of either cloud. What happens
when we apply it to harder pairs that look much more alike, such as t-shirts
versus shirts or pullovers versus coats?

<a id="mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-2" name="mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-2"></a>

```python
# t-shirt/trouser, t-shirt/shirt, pullover/coat
for a, c in [(0, 1), (0, 6), (2, 4)]:
    m_a = X_train[y_train == a].mean(axis=0)
    m_c = X_train[y_train == c].mean(axis=0)
    w_ac, b_ac = m_c - m_a, -(m_c - m_a) @ (m_a + m_c) / 2
    pair = (y_test == a) | (y_test == c)
    acc = np.mean((X_test[pair] @ w_ac + b_ac > 0) == (y_test[pair] == c))
    dist_ac = (X_test[pair] @ w_ac + b_ac) / np.linalg.norm(w_ac)
    sd_a, sd_c = (dist_ac[y_test[pair] == k].std() for k in (a, c))
    names = data.text_labels([a, c])
    print(f'{names[0]:>8} vs {names[1]:<9}accuracy {acc:.3f}   '
          f'||w||/2 {np.linalg.norm(w_ac) / 2:.2f}   '
          f'std along w {sd_a:.2f}, {sd_c:.2f}')
```

Accuracy drops sharply: t-shirts versus shirts falls to about $79\%$, and
pullovers versus coats falls to about $72\%$. The remaining columns explain
why. Each training mean sits at distance $\|\mathbf{w}\|/2$ from the boundary,
and what governs overlap is that distance measured in units of each class's
standard deviation along $\mathbf{w}$. For t-shirts and trousers, the gap is
$1.4$ to $1.9$ standard deviations. For the two harder pairs, it shrinks to
just $0.6$ to $1.0$ standard deviations, so a boundary placed at the midpoint
slices straight through the bulk of both classes. The cure is to tilt
$\mathbf{w}$ away from directions along which the classes vary widely, which is
the idea behind Fisher's linear discriminant
([Exercise: Tilting the boundary](#ex_mdl-geometry-linear-algebraic-ops-fisher-direction)). Softmax
regression goes a step further by learning both the tilt and the offset
directly from data, while a deep network transforms the inputs themselves into
a representation where the classes become nearly separable by a single
hyperplane.

#### Layers as Stacked Hyperplanes <a id="layers-as-stacked-hyperplanes" name="layers-as-stacked-hyperplanes"></a>

A linear neural network layer runs many hyperplane tests in parallel. Entry $i$
of the matrix-vector product $\mathbf{A}\mathbf{x}$ is the dot product of row
$i$ of $\mathbf{A}$ with $\mathbf{x}$, a score $\mathbf{a}_i\cdot\mathbf{x}$
against the normal $\mathbf{a}_i$, and adding a bias vector turns each entry
into a hyperplane score. For instance, the ten-class softmax layer of
[Section 3.1](08_chapter_linear-classification.md#sec_softmax) on Fashion-MNIST stores ten normals
$\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ and ten offsets. Because it predicts
the class with the highest score, the decision boundary separating classes $i$
and $j$ is the hyperplane
$(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ where their
two scores tie.

To see this concretely, take our chapter's running matrix
$\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ and
the input $\mathbf{x} = (2, -1)$. Row one yields $1\cdot 2 + 2\cdot(-1) = 0$,
meaning $\mathbf{x}$ lies directly on the hyperplane through the origin with
normal $(1, 2)$. Row two yields $-2 - 3 = -5$, placing $\mathbf{x}$ on the
negative side of the hyperplane with normal $(-1, 3)$ at signed distance
$-5/\sqrt{10} \approx -1.58$. Stacking both results gives
$\mathbf{A}\mathbf{x} = (0, -5)$.

Viewing $\mathbf{A}\mathbf{x}$ row by row reveals a linear layer as a stack of
hyperplane tests, yet it leaves two essential questions unanswered: which
inputs does the transformation collapse to zero, and when can its action be
inverted? Reading the very same product column by column answers both questions
in [Section 33.2](#sec_mdl-linear-maps).

### Summary <a id="summary" name="summary"></a>

The dot product extends lengths, angles, and projections from the plane to any
dimension using the exact same formulas. Projecting onto a line or subspace
produces the unique closest point, characterized by a residual orthogonal to
the target space; from this single geometric fact follow the Cauchy–Schwarz
inequality (which makes high-dimensional angles well defined) and the normal
equations of least squares. The Gram–Schmidt process converts any spanning list
into an orthonormal basis, yielding the $\mathbf{Q}$ factor of the QR
factorization. While random directions in $\mathbb{R}^d$ are nearly orthogonal
with typical cosines of order $1/\sqrt{d}$, real image datasets are far from
isotropic, so an observed cosine is meaningful only relative to unrelated pairs
from the same distribution. Finally, the nearest-mean classifier defines a
single hyperplane bisecting the two class means: it reaches about $92\%$
accuracy on t-shirts versus trousers, but drops to $72\%$–$79\%$ on visually
similar pairs where class spread along the boundary normal matters.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_mdl-geometry-linear-algebraic-ops-random-cosines" name="ex_mdl-geometry-linear-algebraic-ops-random-cosines"></a>[code] **Cosines between random vectors.**
    1. Sample $1{,}000$ pairs of independent random unit vectors in
       $d = 10{,}000$ dimensions by normalizing standard Gaussian vectors, and
       compute the cosine of each pair. Compare the empirical standard
       deviation with the prediction $1/\sqrt{d} = 0.01$ from the
       near-orthogonality proposition, and report the largest $|\cos\theta|$
       observed.
    1. A retrieval system compares one query against $n$ keys and returns the
       key with the largest cosine. Model the query and keys as independent
       random unit vectors in $d = 256$ dimensions. Compute the maximum of the
       $n$ cosines for $n = 10$, $10^3$, and $10^5$, and compare it with
       $\sqrt{2\ln n / d}$, the leading-order estimate for the maximum of $n$
       independent Gaussian draws of variance $1/d$. How large a cosine does an
       unrelated key achieve as the top match among $10^5$ keys? How should a
       threshold for declaring two embeddings related scale with $n$ and $d$?

1. <a id="ex_mdl-geometry-linear-algebraic-ops-nearest-centroid" name="ex_mdl-geometry-linear-algebraic-ops-nearest-centroid"></a>**Nearest means and invariance.** The nearest-mean rule assigns
   $\mathbf{x}$ to class $1$ when $\mathbf{w}\cdot\mathbf{x} + b > 0$, where
   $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ and
   $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$.
    1. Suppose every training and test image undergoes the same transformation
       $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, where $c > 0$,
       $\mathbf{Q}$ is square with $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$,
       and $\mathbf{z}$ is a fixed vector, and we recompute the class means and
       $b$. Show that no prediction changes, and connect this to the rescaling
       $\mathbf{w} \to c\mathbf{w}$, $b \to c^2 b$ discussed in the text.
    1. Standardizing each pixel to unit variance replaces $\mathbf{x}$ by
       $\mathbf{D}\mathbf{x}$ for a positive diagonal matrix $\mathbf{D}$.
       Construct two class means and a test point in $\mathbb{R}^2$ whose
       predicted class flips under such a $\mathbf{D}$.
    1. With $q$ classes under the nearest-mean rule, show that the region
       assigned to class $i$ is the intersection of the $q - 1$ half-spaces
       $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$
       for $j \neq i$, and find $b_{ij}$. Compare this with the pairwise
       boundaries
       $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ of a
       softmax layer: which choice of weights and biases makes a softmax layer
       reproduce the nearest-mean classifier?

1. <a id="ex_mdl-geometry-linear-algebraic-ops-projectors" name="ex_mdl-geometry-linear-algebraic-ops-projectors"></a>**Orthogonal and oblique projectors.**
    1. Let $\mathbf{P}$ satisfy $\mathbf{P}^2 = \mathbf{P}$ and
       $\mathbf{P}^\top = \mathbf{P}$. Show that for every $\mathbf{x}$,
       $\mathbf{P}\mathbf{x}$ lies in the column space of $\mathbf{P}$ and
       $\mathbf{x} - \mathbf{P}\mathbf{x}$ is orthogonal to it. Deduce via
       Pythagoras' theorem that $\mathbf{P}\mathbf{x}$ is the closest point in
       the column space, without invoking an orthonormal basis.
    1. The matrix $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$
       satisfies $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$ but is
       not symmetric. For $\mathbf{x} = (1, 1)$, compute
       $\mathbf{P}_{\mathrm{o}}\mathbf{x}$ and the orthogonal projection of
       $\mathbf{x}$ onto the same column space (the first coordinate axis),
       along with the distance of each from $\mathbf{x}$. Along what direction
       does $\mathbf{P}_{\mathrm{o}}$ project points?
    1. Show that any matrix $\mathbf{P}$ with $\mathbf{P}^2 = \mathbf{P}$
       decomposes every $\mathbf{x}$ as
       $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, with the
       first term in the column space of $\mathbf{P}$ and the second in its
       null space $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$. Show
       that these two subspaces are orthogonal if and only if
       $\mathbf{P}^\top = \mathbf{P}$.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-fisher-direction" name="ex_mdl-geometry-linear-algebraic-ops-fisher-direction"></a>[code] **Tilting the boundary.** ● The mean-difference normal
   $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ ignores how
   the images in each class spread around their mean. Let $\mathbf{C}$ be the
   average of the two within-class covariance matrices on the training set.
   Fisher's linear discriminant (Fisher, 1936) selects the normal
   $\mathbf{w}$ maximizing

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   the squared separation between the projected class means divided by the
   within-class variance of the projections. When $\mathbf{C}$ is positive
   definite ($\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$ for all
   $\mathbf{v} \neq \mathbf{0}$), its inverse $\mathbf{C}^{-1}$ exists and the
   maximizer is $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$.
   (This problem uses the matrix inverse from [Inverses](#subsec_mdl-inverses),
   positive definiteness from [Positive Definiteness](#subsec_mdl-psd), and the condition
   number from [The Condition Number](#subsec_mdl-condition-number).)
    1. Show that $J(c\mathbf{w}) = J(\mathbf{w})$ for every $c \neq 0$. When
       $\mathbf{C} = s^2\mathbf{I}$, apply Cauchy–Schwarz to show that
       $\boldsymbol{\Delta}$ maximizes $J$.
    1. Using the arrays `X0` and `X1` of t-shirts and trousers from the text,
       compute $\mathbf{C}$ and let
       $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ be the average pixel
       variance. For these images, $\mathbf{C}$ has a condition number of about
       $10^9$ because some border pixels are nearly constant. For
       $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$, form the
       regularized normal
       $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$,
       place the boundary at the midpoint of the two means, and evaluate both
       training and test accuracy. Next, hold out $1{,}000$ training images per
       class, recompute $\mathbf{C}$ and the class means on the remaining
       images, select $\gamma$ by validation accuracy on the held-out set, and
       replot the signed-distance histogram using that $\mathbf{w}_\gamma$.
    1. Why does $\mathbf{w}_\gamma$ align with $\boldsymbol{\Delta}$ as
       $\gamma \to \infty$? Why scale the regularizer by $\bar s^2$ instead of
       adding a fixed multiple of $\mathbf{I}$?

1. <a id="ex_mdl-geometry-linear-algebraic-ops-gram-schmidt" name="ex_mdl-geometry-linear-algebraic-ops-gram-schmidt"></a>[code] **Gram–Schmidt in floating point.** ● The Gram–Schmidt process can be
   executed in two algebraically equivalent orders. Classical Gram–Schmidt
   (CGS) computes $\mathbf{q}_j$ by normalizing
   $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$, as
   in our two-vector example. Modified Gram–Schmidt (MGS) initializes
   $\mathbf{v} = \mathbf{a}_j$, updates
   $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$
   sequentially for $i = 1, \ldots, j-1$, and then normalizes $\mathbf{v}$.
    1. Show that CGS and MGS produce identical vectors in exact arithmetic.
    1. Implement both algorithms and run them on the Hilbert matrices
       $\mathbf{H}_n$ with entries $1/(i + j - 1)$ for $n = 4, 6, 8, 10, 12$,
       whose columns are nearly linearly dependent. Plot the Frobenius norm
       $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ against $n$ for CGS, MGS,
       and `np.linalg.qr`. For each method, at what $n$ does
       $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ fail to act as a projector, as
       measured by $\|\mathbf{P}^2 - \mathbf{P}\|_F$?
    1. Apply the CGS subtraction step twice to each column, running the second
       pass on the vector left by the first. How close to orthonormal are the
       resulting columns compared with a single pass of CGS and with MGS?
       Explain the improvement by comparing the size of the components along
       $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ entering the first pass versus
       those entering the second.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-packing-directions" name="ex_mdl-geometry-linear-algebraic-ops-packing-directions"></a>[extended] **Packing nearly orthogonal directions.** ●● Although
   $\mathbb{R}^d$ accommodates at most $d$ mutually orthogonal directions, it
   can pack vastly more directions whose pairwise cosines stay small.
   Elhage et al. (2022) use this geometry to explain how a layer
   of width $d$ can represent more than $d$ features in *superposition* as
   nearly orthogonal directions. Their features are *sparse*: each activates on
   only a small fraction of inputs, so only a few need to be read out at once.
   Let $\mathbf{u}_1, \ldots, \mathbf{u}_n$ be unit vectors in $\mathbb{R}^d$,
   stacked as the rows of $\mathbf{U} \in \mathbb{R}^{n \times d}$, and let
   $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ denote their worst
   pairwise interference.
    1. Expand $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$ in coordinates and
       show that it equals $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$, the
       sum of squared entries of the $d \times d$ matrix
       $\mathbf{U}^\top\mathbf{U}$. Bound this sum below using its $d$ diagonal
       terms together with Cauchy–Schwarz in the form
       $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$, noting that
       $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$. Bound the original sum
       above by $n + n(n-1)\mu^2$ to derive the *Welch bound*
       (Welch, 1974):

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       Evaluate this bound for $d = 32$ with $n = 64$ and $n = 512$.
    1. A union bound over all pairs shows that independent random directions
       keep $\mu \le \varepsilon$ for $n$ on the order of
       $e^{d\varepsilon^2/4}$ ([Section 36.9](33_chapter_mdl-probability-statistics.md#sec_mdl-concentration-generalization)).
       For $d = 32$ and $n \in \{64, 128, 256, 512\}$, compute $\mu$ for random
       unit vectors and compare it against the Welch bound.
    1. Reduce $\mu$ directly by optimization: minimize
       $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$ for an even power
       such as $p = 10$ via gradient steps on $\mathbf{U}$, renormalizing every
       row after each step. For $d \in \{16, 32, 48, 64\}$ and
       $n \in \{d, 2d, 4d, 8d, 16d\}$, plot $\mu$ against $n$ for random
       vectors, optimized vectors, and the Welch bound.
    1. Use these curves to estimate, for each $d$, the largest $n$ for which
       optimized directions keep $\mu \le 0.2$. How does this capacity grow
       with $d$ compared with the random-direction rate
       $e^{d\varepsilon^2/4}$? How would your conclusions change if some
       features were more important than others, or if many features activated
       simultaneously?

[Discussions](https://d2l.discourse.group/t/1084)

## Matrices as Linear Maps <a id="sec_mdl-linear-maps" name="sec_mdl-linear-maps"></a>

In [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops) we read a matrix--vector
product $\mathbf{A}\mathbf{x}$ one row at a time: entry $i$ is the dot product
of row $i$ with $\mathbf{x}$, a single hyperplane test. That row view tells us
what a matrix computes for one input vector, but it hides what the matrix does
to the entire input space at once. In particular, it does not tell us whether
the map preserves information or throws it away, and whether its effect can ever
be undone.

This question comes up as soon as a neural network layer is narrower than its
input. A fully connected layer mapping the 784 pixels of a Fashion-MNIST image
to 256 hidden features is a $256 \times 784$ matrix. Because its output holds
fewer numbers than its input, it must collapse space: by a count we will make
precise shortly, at least $784 - 256 = 528$ independent input directions are
sent to zero, so distinct images can produce identical features before any
nonlinearity even sees them.

Even a square matrix can lose information. Consider the running matrix of this
chapter,
$\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$.
It sends $(2, -1)$ to $(0, -5)$, and there is another matrix that sends
$(0, -5)$ right back to $(2, -1)$. In fact, that second matrix undoes
$\mathbf{A}$ on every input, so $\mathbf{A}$ loses nothing. Contrast this with
$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$,
which sends both $(1, 1)$ and $(0, 3)$ to $(3, 6)$. Given only the output
$(3, 6)$, we have no way to tell which input produced it, so no matrix can
reverse $\mathbf{B}$.

Whether a linear map can be undone determines whether a layer discards
information, whether a linear system has a unique solution, and how a
probability density rescales under a change of variables
([The One-Dimensional Rule](33_chapter_mdl-probability-statistics.md#subsec_mdl-change-of-variables)). To answer this question cleanly, we
shift from rows to columns. Column $j$ of a matrix is simply where it sends the
$j$-th coordinate axis, and those images alone fix the entire map. Counting how
many columns are linearly independent tells us how many input dimensions survive
the map, while measuring the signed volume of the transformed unit cube gives a
single number that detects whether any dimension was lost. We develop both ideas
first in two dimensions, where every statement is a picture, and then extend
them to $n$ dimensions.

Three results organize the section: the balance between surviving and collapsed
dimensions, the exact conditions under which a square matrix has an inverse, and
the rule for how volume scaling behaves when two maps are composed. The general
$n$-dimensional construction of the determinant
([The Determinant in General](#subsec_mdl-determinant-general)) is the most technical part and can
be skimmed on a first reading.

<a id="mdl-linear-maps-matrices-as-linear-maps" name="mdl-linear-maps-matrices-as-linear-maps"></a>

```python
import numpy as np
```

### Linear Maps <a id="linear-maps" name="linear-maps"></a>

#### Columns as Images of the Axes <a id="subsec_mdl-column-view" name="subsec_mdl-column-view"></a>

A matrix acts on infinitely many input vectors, yet it is stored as a finite
table of numbers. How can just four numbers fix the output for every vector in
the plane? Take a $2 \times 2$ matrix $\mathbf{A}$ with entries $p, q, r, s$
and apply it to $\mathbf{x} = (x, y)$. Collecting the terms that multiply $x$
and those that multiply $y$ gives

$$
\mathbf{A}\mathbf{x} = \begin{bmatrix}p & q \\ r & s\end{bmatrix}\begin{bmatrix}x \\ y\end{bmatrix}
 = \begin{bmatrix}px+qy\\ rx+sy\end{bmatrix}
 = x\begin{bmatrix}p \\ r\end{bmatrix} + y\begin{bmatrix}q \\s\end{bmatrix}
 = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2.
$$

Thus $\mathbf{A}\mathbf{x}$ is simply a weighted sum of the two columns of
$\mathbf{A}$, using the coordinates of $\mathbf{x}$ as weights. Because
$\mathbf{A}\mathbf{e}_1 = (p, r)$ and $\mathbf{A}\mathbf{e}_2 = (q, s)$, the
columns are the images of the standard basis vectors $\mathbf{e}_1 = (1, 0)$
and $\mathbf{e}_2 = (0, 1)$. Once we know where those two axes land, the image
of every other vector in the plane is completely determined.

For our running matrix ($p = 1$, $q = 2$, $r = -1$, $s = 3$), the two axes go
to $\mathbf{A}\mathbf{e}_1 = (1, -1)$ and $\mathbf{A}\mathbf{e}_2 = (2, 3)$.
Since the input $\mathbf{v} = (2, -1)$ is $2\mathbf{e}_1 - \mathbf{e}_2$, its
image is the exact same combination of the columns:

$$
\mathbf{A}\mathbf{v} = 2\,(1, -1) - (2, 3) = (0, -5).
$$

Checking by rows confirms the result: $(1, 2)\cdot(2, -1) = 0$ and
$(-1, 3)\cdot(2, -1) = -5$. Both views compute the same product, but the column
view lets us see what $\mathbf{A}$ does to the entire plane at once.
[Figure: The running matrix…](#fig_mdl-la-linear-map) illustrates this geometry: the unit square
spanned by $\mathbf{e}_1$ and $\mathbf{e}_2$ is carried to the parallelogram
spanned by the two columns, and the grid point $\mathbf{v}$ lands on the
corresponding point $\mathbf{A}\mathbf{v}$ of the transformed grid.

![The running matrix $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ acting on the plane. (a) The input grid, shaded unit square, basis vectors, and input $\mathbf{v} = (2, -1)$. (b) Its image: $\mathbf{e}_1$ goes to $(1, -1)$, $\mathbf{e}_2$ to $(2, 3)$, and $\mathbf{v}$ to $(0, -5)$. Lines remain lines, the origin stays fixed, and equally spaced points stay equally spaced. The shaded square maps to the shaded parallelogram, whose area leads to the determinant. Panel (b) is drawn at one-third the scale of (a).](img/mdl-la-linear-map.svg)

<a id="fig_mdl-la-linear-map" name="fig_mdl-la-linear-map"></a>

The same column picture holds in any dimension. An $m \times n$ matrix maps
vectors in $\mathbb{R}^n$ to vectors in $\mathbb{R}^m$, and it is *linear*:

$$
\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\,\mathbf{A}\mathbf{x} + \beta\,\mathbf{A}\mathbf{y}
\quad \textrm{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^n \textrm{ and } \alpha, \beta \in \mathbb{R}.
$$

In words, the image of a weighted sum is the same weighted sum of the images.
Writing any input as $\mathbf{x} = \sum_j x_j \mathbf{e}_j$ gives
$\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$, where multiplying
by $\mathbf{e}_j$ picks out column $j$. Conversely, every map
$f : \mathbb{R}^n \to \mathbb{R}^m$ that satisfies this linearity rule can be
written as a matrix whose $j$-th column is $f(\mathbf{e}_j)$, because
$f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$.
Linear maps from $\mathbb{R}^n$ to $\mathbb{R}^m$ and $m \times n$ matrices
are therefore two ways of describing the same object.

Linearity is also what keeps the grid in [Figure: The running matrix…](#fig_mdl-la-linear-map)
looking like a grid. Every line $\mathbf{p} + t\mathbf{u}$ maps to
$\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$, which is again a line (or a
single point if $\mathbf{A}\mathbf{u} = \mathbf{0}$), and the origin never
moves: $\mathbf{A}\mathbf{0} = \mathbf{0}$.

Nothing here requires the matrix to be square. A $2 \times 3$ matrix maps
$\mathbb{R}^3$ into the span of its three columns in $\mathbb{R}^2$, filling
the whole output plane as long as at least two columns are linearly
independent. Going the other way, a $3 \times 2$ matrix maps the plane into
$\mathbb{R}^3$, where its outputs form a plane through the origin, a line, or
the origin alone, depending on its two columns. Every fully connected layer in
a neural network is a rectangular map of this kind, followed by a bias shift
and a nonlinearity.

To build visual intuition, [Figure: Six ways a $2 \times 2$ matrix can transform the unit square (dashed)](#fig_mdl-la-map-gallery) displays six
$2 \times 2$ matrices through their effect on the unit square. A $90^\circ$
counter-clockwise rotation sends $\mathbf{e}_1$ to $\mathbf{e}_2$ and
$\mathbf{e}_2$ to $-\mathbf{e}_1$, so its columns are $(0, 1)$ and $(-1, 0)$.
A horizontal shear leaves $\mathbf{e}_1$ untouched and tilts $\mathbf{e}_2$ to
$(1, 1)$, sliding every horizontal line sideways in proportion to its height.
The last two panels are qualitatively different: they lose a dimension,
flattening the entire square, and with it the entire plane, onto a single line.

![Six ways a $2 \times 2$ matrix can transform the unit square (dashed). In each panel, the arrows show the columns, which are the images of $\mathbf{e}_1$ (blue) and $\mathbf{e}_2$ (orange), and the shaded region is the image of the square. Panels (e) and (f) collapse the plane onto a line; in (f) both columns are $(1, 1)$.](img/mdl-la-map-gallery.svg)

<a id="fig_mdl-la-map-gallery" name="fig_mdl-la-map-gallery"></a>

One familiar operation is noticeably absent from this gallery: a translation
$\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ with $\mathbf{c} \neq \mathbf{0}$.
Because it moves the origin, it is not linear. An affine layer
$\mathbf{W}\mathbf{x} + \mathbf{b}$ in a neural network is therefore a linear
map followed by a translation.

#### Composition <a id="subsec_mdl-composition" name="subsec_mdl-composition"></a>

Two linear layers placed back to back, with no nonlinearity between them,
collapse into a single linear map. Which matrix represents that combined map?
Let us test this on two concrete maps from [Figure: Six ways a $2 \times 2$ matrix can transform the unit square (dashed)](#fig_mdl-la-map-gallery):
the $90^\circ$ rotation $\mathbf{R}_{90}$ and the shear $\mathbf{T}$ (named
for how it tilts the vertical axis),

$$
\mathbf{R}_{90} = \begin{bmatrix}0 & -1\\ 1 & 0\end{bmatrix},
\qquad
\mathbf{T} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}.
$$

Both matrices will reappear throughout the chapter. Let us track where the
standard basis vectors go under each ordering. If we shear first, $\mathbf{e}_1$
stays at $(1, 0)$ and the rotation sends it to $(0, 1)$; meanwhile
$\mathbf{e}_2$ shears to $(1, 1)$ and rotates to $(-1, 1)$. Thus "shear, then
rotate" has columns $(0, 1)$ and $(-1, 1)$. In the opposite order, rotating
sends $\mathbf{e}_1$ to $(0, 1)$, which the shear moves to $(1, 1)$, and sends
$\mathbf{e}_2$ to $(-1, 0)$, which the shear leaves unchanged. The two
composites are therefore

$$
\textrm{shear, then rotate: }\begin{bmatrix}0 & -1\\ 1 & 1\end{bmatrix},
\qquad
\textrm{rotate, then shear: }\begin{bmatrix}1 & -1\\ 1 & 0\end{bmatrix}.
$$

They are not the same map, as [Figure: The order of composition matters](#fig_mdl-la-composition) makes clear.

![The order of composition matters. (a) Applying the shear $\mathbf{T}$ (dotted outline) followed by the rotation $\mathbf{R}_{90}$ produces $\mathbf{R}_{90}\mathbf{T}$. (b) Applying the rotation (dotted outline) followed by the shear produces $\mathbf{T}\mathbf{R}_{90}$. The labels show the final images of $\mathbf{e}_1$ (blue) and $\mathbf{e}_2$ (orange). Matrix products are always read from right to left.](img/mdl-la-composition.svg)

<a id="fig_mdl-la-composition" name="fig_mdl-la-composition"></a>

Matrix multiplication is the algebraic rule that computes such composites. For
any two matrices $\mathbf{A}$ and $\mathbf{B}$ whose dimensions match, apply
$\mathbf{B}$ to $\mathbf{v}$, then $\mathbf{A}$ to the result, and inspect
entry $i$:

$$
\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i
 = \sum_j a_{ij} (\mathbf{B}\mathbf{v})_j
 = \sum_j \sum_k a_{ij} b_{jk} v_k
 = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k
 = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i.
$$

<p align="right">(33.2.1)</p>

<a id="eq_mdl-composition" name="eq_mdl-composition"></a>

Applying the two maps in sequence is identical to applying the single matrix
$\mathbf{A}\mathbf{B}$, whose $(i, k)$ entry is the dot product of row $i$ of
$\mathbf{A}$ with column $k$ of $\mathbf{B}$. Notice the order: the product
$\mathbf{A}\mathbf{B}$ means "apply $\mathbf{B}$ first, then $\mathbf{A}$,"
read from right to left just like function composition $f(g(x))$. Setting
$\mathbf{v} = \mathbf{e}_j$ in [Eq. 33.2.1](#eq_mdl-composition) also gives a useful
column rule: column $j$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{A}\mathbf{b}_j$,
the image under $\mathbf{A}$ of column $j$ of $\mathbf{B}$. We will lean on
this fact when we study the determinant.

Seeing multiplication as composition explains its seemingly odd definition.
The row-times-column formula is not an arbitrary convention; it is simply what
composing two linear maps produces. It also makes the algebraic properties
immediate. Matrix multiplication is associative,
$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$, because
function composition is associative: both sides apply $\mathbf{C}$, then
$\mathbf{B}$, then $\mathbf{A}$. And it is not commutative in general, because
performing two geometric operations in opposite orders usually leads to
different results. In NumPy, matrix multiplication uses the `@` operator. Let
us check that it reproduces both composites of the rotation and the shear
(stored as `R90` and `S` below).

<a id="mdl-linear-maps-composition" name="mdl-linear-maps-composition"></a>

```python
R90 = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotation by 90 degrees
S = np.array([[1.0, 1.0], [0.0, 1.0]])     # shear
print(R90 @ S)
print(S @ R90)
```

Of course, some pairs of matrices do commute. Two rotations in the plane
commute, since rotating by $\phi$ and then by $\psi$ yields a rotation by
$\phi + \psi$ in either order. Two diagonal matrices commute as well, since
each scales the coordinate axes independently. Exercise
[Matrices that commute with a rotation](#ex_mdl-linear-maps-commute-rotation) characterizes every $2 \times 2$
matrix that commutes with $\mathbf{R}_{90}$.

#### Orthogonal Matrices <a id="subsec_mdl-orthogonal-matrices" name="subsec_mdl-orthogonal-matrices"></a>

Some linear maps move space rigidly, leaving every length and every angle
untouched. Which matrices have this property? Consider a counter-clockwise
rotation by an angle $\phi$ in the plane. It sends $\mathbf{e}_1$ to
$(\cos\phi, \sin\phi)$ and $\mathbf{e}_2$ to $(-\sin\phi, \cos\phi)$, so its
matrix is

$$
\mathbf{R}_\phi = \begin{bmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{bmatrix}.
$$

Its columns have unit length, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, and zero
dot product, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. They are orthonormal,
a condition we wrote in [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops) as
$\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$. Setting $\phi = 90^\circ$
recovers $\mathbf{R}_{90}$, which sends $(3, 2)$ to $(-2, 3)$; both vectors
have length $\sqrt{13}$. The reflection $\operatorname{diag}(1, -1)$ across
the $x$-axis has orthonormal columns as well.

In any dimension, a square matrix $\mathbf{Q}$ is called *orthogonal* when its
columns are orthonormal, that is,

$$
\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}.
$$

Two subtleties in this definition are worth flagging. First, columns that are
merely perpendicular are not enough: $\operatorname{diag}(1, 10)$ has
perpendicular columns of lengths $1$ and $10$, yet it bends the $90^\circ$
angle between $(1, 1)$ and $(1, -1)$ into
$\arccos(-99/101) \approx 169^\circ$
([Exercise: Maps that preserve angles](#ex_mdl-geometry-linear-algebraic-ops-angle-preserving)). Second, the
name "orthogonal" is reserved for square matrices. A tall $n \times k$ matrix
with $k < n$ orthonormal columns still preserves lengths, but it embeds
$\mathbb{R}^k$ into a larger space $\mathbb{R}^n$ and therefore has no
two-sided inverse ([Inverses](#subsec_mdl-inverses)).

An orthogonal map preserves every dot product:

$$
(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y})
 = (\mathbf{Q}\mathbf{x})^\top(\mathbf{Q}\mathbf{y})
 = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\,\mathbf{y}
 = \mathbf{x}^\top\mathbf{y}
 = \mathbf{x}\cdot\mathbf{y}.
$$

Setting $\mathbf{y} = \mathbf{x}$ gives
$\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$, so lengths are unchanged; and
because angles depend only on dot products and lengths, angles are unchanged
as well. If you rotate an entire set of embedding vectors by the same
orthogonal matrix, every pairwise cosine similarity stays identical.

The defining equation $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ says that
applying $\mathbf{Q}^\top$ *after* $\mathbf{Q}$ undoes it. For a square matrix
$\mathbf{Q}$, it turns out that $\mathbf{Q}^\top$ also undoes $\mathbf{Q}$
when applied *before* it, $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$, meaning
the rows of $\mathbf{Q}$ are orthonormal too and $\mathbf{Q}^{-1} =
\mathbf{Q}^\top$. This is not obvious from the definition alone; it follows
from a general theorem on square matrices that we prove in
[Inverses](#subsec_mdl-inverses).

In two dimensions, rotations and reflections are the only orthogonal matrices.
The first column must be a unit vector $(\cos\phi, \sin\phi)$, which leaves
only two unit vectors perpendicular to it for the second column:
$\pm(-\sin\phi, \cos\phi)$. The plus sign gives the rotation
$\mathbf{R}_\phi$. The minus sign gives
$\mathbf{R}_\phi\operatorname{diag}(1, -1)$, a reflection across the $x$-axis
followed by a rotation, which is itself a reflection across a line through the
origin. Later, the sign of the determinant will separate rotations from
reflections at a glance ([Multiplicativity](#subsec_mdl-multiplicativity)).

#### Tensors and Einstein Summation <a id="subsec_mdl-einsum" name="subsec_mdl-einsum"></a>

In a transformer, self-attention compares every query with every key, across
every attention head and every sequence in a batch. Labeling the batch by $b$,
the head by $h$, the query position by $i$, the key position by $t$, and the
feature dimension within a head by $j$, the attention scores are

$$
s_{bhit} = \sum_j q_{bhij}\, k_{bhtj},
$$

where $q_{bhij}$ and $k_{bhtj}$ are entries of the four-axis query and key
tensors ([Section 1.1](06_chapter_preliminaries.md#sec_ndarray)). Each score is a dot product along the feature
axis $j$, evaluated for every combination of the other four indices. Standard
matrix notation has no clean way to write this four-index contraction; calling
it "a batched matrix multiplication with a transpose on the last two axes"
obscures which axis is actually being summed.

Step back, and notice that every product we have met so far follows the exact
same pattern. The dot product, the matrix--vector product, the matrix product,
and the *trace* $\operatorname{tr}(\mathbf{A})$ (the sum of the diagonal
entries of a square matrix) all read

$$
\mathbf{v} \cdot \mathbf{w} = \sum_i v_i w_i,
\qquad
(\mathbf{A}\mathbf{v})_i = \sum_j a_{ij} v_j,
\qquad
(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij} b_{jk},
\qquad
\operatorname{tr}(\mathbf{A}) = \sum_i a_{ii}.
$$

The trace is new here and will return in [Section 33.3](#sec_mdl-eigendecompositions)
as the sum of a matrix's eigenvalues. Each of these four formulas multiplies
entries together and sums over an index that appears twice. *Einstein
notation* turns that pattern into a convention: drop the summation sign and
automatically sum over every repeated index. Under this rule,
$\mathbf{v}\cdot\mathbf{w} = v_i w_i$ and
$(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$.

The attention scores reveal where the classical convention falls short: the
batch and head indices $b$ and $h$ appear in both factors, yet we want to keep
them rather than sum them out. Numerical libraries solve this in `einsum` by
having you name the kept indices explicitly. You pass a string listing the
input indices, an arrow `->`, and the output indices; any index omitted from
the right-hand side is summed over. Let us express our four basic products
this way and check them on our running matrices.

<a id="geometry-linear-algebraic-ops-expressing-in-code-2" name="geometry-linear-algebraic-ops-expressing-in-code-2"></a>

```python
A = np.array([[1.0, 2.0], [-1.0, 3.0]])    # the running matrix
v = np.array([2.0, -1.0])
(np.einsum('i,i->', v, v),        # dot product: v.v
 np.einsum('ij,j->i', A, v),      # matrix-vector product: Av
 np.einsum('ij,jk->ik', R90, S),  # matrix product: R90 S
 np.einsum('ii->', A))            # trace: tr(A)
```

Every output matches our hand calculations from earlier, including
$\operatorname{tr}\mathbf{A} = 1 + 3 = 4$. The attention scores take just one
line in the same notation. Below, we compute them with `einsum`, verify that
they agree with a batched matrix product against the transposed keys, and
count the total number of multiply--adds.

<a id="mdl-linear-maps-tensors-and-einstein-summation-1" name="mdl-linear-maps-tensors-and-einstein-summation-1"></a>

```python
rng = np.random.default_rng()
queries = rng.standard_normal((2, 3, 4, 8))   # (batch, heads, queries, width)
keys = rng.standard_normal((2, 3, 5, 8))      # (batch, heads, keys, width)
scores = np.einsum('bhij,bhtj->bhit', queries, keys)
(scores.shape, np.allclose(scores, queries @ keys.swapaxes(-1, -2)),
 scores.size * queries.shape[-1])             # multiply-adds
```

The output has shape $(2, 3, 4, 5)$, giving one $4 \times 5$ score table per
sequence and head. Both expressions agree, and the contraction takes
$2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ multiply--adds, which is simply the
product of the sizes of all five indices.

Beyond code, index notation yields effortless one-line proofs. For any
$\mathbf{A} \in \mathbb{R}^{m \times n}$ and
$\mathbf{B} \in \mathbb{R}^{n \times m}$, both $\mathbf{A}\mathbf{B}$ and
$\mathbf{B}\mathbf{A}$ are square, and their traces satisfy

$$
\operatorname{tr}(\mathbf{A}\mathbf{B}) = a_{ij} b_{ji} = b_{ji} a_{ij}
 = \operatorname{tr}(\mathbf{B}\mathbf{A}).
$$

<p align="right">(33.2.2)</p>

<a id="eq_mdl-trace-cyclic" name="eq_mdl-trace-cyclic"></a>

The middle step merely swaps two scalar numbers while leaving the indices
alone. Surprisingly, the trace of a product does not depend on the order of
the two factors, even when $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$
and even when the two products do not have the same dimensions. One immediate
consequence will matter when we study eigenvalues: if $\mathbf{V}$ has an
inverse $\mathbf{V}^{-1}$ ([Inverses](#subsec_mdl-inverses)), then
$\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\operatorname{tr}(\mathbf{A})$. Because $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$
represents the same linear map $\mathbf{A}$ written in a different coordinate
system, the trace is an intrinsic property of the map rather than an artifact
of the coordinates we chose. The determinant will turn out to share this
invariance ([Multiplicativity](#subsec_mdl-multiplicativity)).

One practical warning: when an `einsum` expression combines three or more
tensors, the string specifies the mathematical result but not the order in
which pairwise contractions are carried out, and that order can make a huge
difference in speed. For $n \times n$ matrices, computing
$(\mathbf{A}\mathbf{B})\mathbf{v}$ takes roughly $n^3$ multiply--adds, whereas
computing $\mathbf{A}(\mathbf{B}\mathbf{v})$ takes only $2n^2$.

### Rank and Invertibility <a id="rank-and-invertibility" name="rank-and-invertibility"></a>

#### Column Space and Null Space <a id="subsec_mdl-column-null-space" name="subsec_mdl-column-null-space"></a>

Which outputs can a matrix actually produce, and which inputs does it erase?
To see both at once, examine our singular example

$$
\mathbf{B} = \begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix}.
$$

Its columns are $\mathbf{b}_1 = (2, 4)$ and $\mathbf{b}_2 = (1, 2)$, so one
is simply twice the other: $\mathbf{b}_1 = 2\mathbf{b}_2$. Because every
output of $\mathbf{B}$ is a weighted sum of its columns, every output
collapses to a scalar multiple of $\mathbf{b}_2$:

$$
a_1\mathbf{b}_1 + a_2\mathbf{b}_2 = (2a_1 + a_2)\,\mathbf{b}_2.
$$

Thus $\mathbf{B}$ sends the entire two-dimensional plane onto the single line
$y = 2x$ through $(1, 2)$. Inevitably, distinct inputs collide on that line:
both $(1, 1)$ and $(0, 3)$ land on $(3, 6)$. By linearity, their difference
$(1, -2)$ must map to the difference of their outputs,
$\mathbf{B}(1, -2) = \mathbf{0}$. The row view gives a second way to see why:
both rows of $\mathbf{B}$, $(2, 1)$ and $(4, 2)$, are perpendicular to
$(1, -2)$, so both hyperplane tests return zero.
[Figure: The matrix…](#fig_mdl-la-null-collapse) shows both lines side by side.

![The matrix $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ collapsing the plane. (a) In the input plane, the dashed null-space line through $(1, -2)$ is perpendicular to the row direction $(2, 1)$; three inputs are marked: $\mathbf{x}_1 = (1, 1)$, $\mathbf{x}_2 = (0, 3)$, and $\mathbf{x}_3 = (1, -2)$ on the null-space line. (b) In the output plane (same scale), every output lands on the column space, the line $y = 2x$ spanned by $\mathbf{b}_1$ and $\mathbf{b}_2$; both $\mathbf{x}_1$ and $\mathbf{x}_2$ map to $(3, 6)$, while $\mathbf{x}_3$ collapses to the origin. Because distinct inputs share the same image, no inverse can exist.](img/mdl-la-null-collapse.svg)

<a id="fig_mdl-la-null-collapse" name="fig_mdl-la-null-collapse"></a>

This example illustrates two fundamental subspaces attached to every
$m \times n$ matrix $\mathbf{A}$. The *column space*, written
$\operatorname{col}\mathbf{A}$, is the span of the columns of $\mathbf{A}$.
Since $\mathbf{A}\mathbf{x}$ is a weighted combination of the columns with
weights $x_1, \ldots, x_n$, the column space is precisely the set of all
reachable outputs. The *null space*, also called the *kernel* and written
$\ker\mathbf{A}$, is the set of all inputs that $\mathbf{A}$ sends to zero:

$$
\ker\mathbf{A} = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}.
$$

It is a subspace of $\mathbb{R}^n$: if
$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, then
$\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. For $\mathbf{B}$, the column space is
the line $y = 2x$ in the output plane, and the null space is the line through
$(1, -2)$ in the input plane. (That both live in $\mathbb{R}^2$ is just an
accident of $\mathbf{B}$ being square; in general, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ and $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$.)

Three general facts carry straight over from this example:

1. *The null space consists of all inputs perpendicular to every row.* In the
   row view, $(\mathbf{A}\mathbf{x})_i$ is the dot product of row $i$ with
   $\mathbf{x}$, so all entries of $\mathbf{A}\mathbf{x}$ vanish if and only
   if $\mathbf{x}$ is orthogonal to every row.
2. *The columns are linearly dependent if and only if the null space contains
   a nonzero vector.* A nontrivial dependence
   $\sum_j x_j\mathbf{a}_j = \mathbf{0}$ among the columns $\mathbf{a}_j$
   simply says $\mathbf{A}\mathbf{x} = \mathbf{0}$ for a nonzero vector
   $\mathbf{x}$, and reading the equation backwards gives the converse. For
   $\mathbf{B}$, the relation $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$
   yields the null vector $(1, -2)$.
3. *Two inputs produce the same output if and only if they differ by a null
   vector.* Indeed, $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ is
   equivalent to $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$. The set
   of all inputs that $\mathbf{B}$ maps to $(3, 6)$ is the shifted line
   $(1, 1) + t(1, -2)$, which passes through $(0, 3)$ at $t = -1$. Whenever
   $\ker\mathbf{A}$ contains a nonzero vector, distinct inputs collide and no
   inverse can exist.

#### Rank <a id="subsec_mdl-rank" name="subsec_mdl-rank"></a>

How many input dimensions survive a linear map? The *rank* of a matrix is the
dimension of its column space, or equivalently the maximum number of linearly
independent columns:

$$
\operatorname{rank}\mathbf{A} = \dim\operatorname{col}\mathbf{A}.
$$

Our matrix $\mathbf{B}$ has rank $1$: its two columns are dependent, and
neither is zero. For a richer example, consider the $4 \times 5$ matrix

$$
\mathbf{C} = \begin{bmatrix}
1& 3 & 0 & -1 & 0 \\
-1 & 0 & 1 & 1 & -1 \\
0 & 3 & 1 & 0 & -1 \\
2 & 3 & -1 & -2 & 1
\end{bmatrix},
$$

which has rank $2$: its first two columns are linearly independent, yet every
one of the $\binom{5}{3} = 10$ triples of columns is linearly dependent.

Remarkably, the number of dimensions that survive the map and the number of
dimensions crushed to zero always add up to the dimension of the input space.

**Proposition (rank--nullity).** *For an $m \times n$ matrix $\mathbf{A}$,*

$$
\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n.
$$

<p align="right">(33.2.3)</p>

<a id="eq_mdl-rank-nullity" name="eq_mdl-rank-nullity"></a>

**Proof.** Pick a basis $\mathbf{w}_1, \ldots, \mathbf{w}_k$ of
$\ker\mathbf{A}$ and extend it to a basis $\mathbf{w}_1, \ldots,
\mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ of $\mathbb{R}^n$.
(That any linearly independent list can be extended to a basis, and that all
bases of a subspace have the same size, are standard facts we use without
proof.) The images $\mathbf{A}\mathbf{u}_1, \ldots,
\mathbf{A}\mathbf{u}_{n-k}$ span $\operatorname{col}\mathbf{A}$, because any
input $\mathbf{x} \in \mathbb{R}^n$ is a combination of the full basis and
the $\mathbf{w}_j$ vanish under $\mathbf{A}$. They are also linearly
independent: if $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$, then
$\sum_i c_i \mathbf{u}_i$ lies in $\ker\mathbf{A}$ and can therefore be
written as a combination of $\mathbf{w}_1, \ldots, \mathbf{w}_k$. Within a
basis, that is impossible unless every $c_i = 0$. Hence
$\operatorname{col}\mathbf{A}$ has dimension $n - k$. $\blacksquare$

[Figure: The basis in the proof of rank--nullity](#fig_mdl-la-rank-nullity) shows the basis that the proof builds. Each
of its $n$ vectors either vanishes under $\mathbf{A}$ or contributes one
dimension to the column space, and no vector does both.

![The basis in the proof of rank--nullity. The $k$ vectors $\mathbf{w}_1, \ldots, \mathbf{w}_k$ span $\ker\mathbf{A}$ and are sent to $\mathbf{0}$. The $n-k$ vectors $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ complete them to a basis of $\mathbb{R}^n$, and their images form a basis of $\operatorname{col}\mathbf{A}$.](img/mdl-la-rank-nullity.svg)

<a id="fig_mdl-la-rank-nullity" name="fig_mdl-la-rank-nullity"></a>

Let us check this conservation of dimensions on our examples. For $\mathbf{B}$
we get $1 + 1 = 2$. For the $256 \times 784$ Fashion-MNIST layer from the
opening, the rank cannot exceed the $256$ output coordinates, so the null
space must have dimension at least $784 - 256 = 528$. For $\mathbf{C}$, the
null space must have dimension $5 - 2 = 3$, meaning any three linearly
independent null vectors form a basis of $\ker\mathbf{C}$. Below, we verify
that $(3, -1, 3, 0, 0)$, $(1, 0, 0, 1, 0)$, and $(0, 0, 1, 0, 1)$ all map to
zero under $\mathbf{C}$ and check the rank of the matrix `Z` holding them as
columns.

<a id="mdl-linear-maps-rank" name="mdl-linear-maps-rank"></a>

```python
B = np.array([[2.0, 1.0], [4.0, 2.0]])
C = np.array([[1, 3, 0, -1, 0], [-1, 0, 1, 1, -1],
              [0, 3, 1, 0, -1], [2, 3, -1, -2, 1]], dtype=float)
Z = np.array([[3, -1, 3, 0, 0], [1, 0, 0, 1, 0],
              [0, 0, 1, 0, 1]], dtype=float).T   # candidate null vectors
rank_C, rank_Z = np.linalg.matrix_rank(C), np.linalg.matrix_rank(Z)
np.linalg.matrix_rank(B), rank_C, np.abs(C @ Z).max(), rank_Z, rank_C + rank_Z
```

The ranks of $\mathbf{B}$ and $\mathbf{C}$ come out to $1$ and $2$, the
maximum entry of $|\mathbf{C}\mathbf{Z}|$ is zero, and the three columns of
`Z` have rank $3$, confirming $2 + 3 = 5$.

What if we read a matrix by rows instead of columns? Its *row rank*, the
maximum number of linearly independent rows, counts how many independent
hyperplane tests the matrix performs. In $\mathbf{C}$, row 3 is row 1 plus
row 2 and row 4 is row 1 minus row 2, so the row rank is $2$, matching the
column rank. That agreement is universal.

**Proposition (row rank equals column rank).** *For every matrix
$\mathbf{A}$, the largest number of linearly independent rows equals the
largest number of linearly independent columns.*

**Proof.** Let $r = \operatorname{rank}\mathbf{A}$, and place a basis of
$\operatorname{col}\mathbf{A}$ into the columns of an $m \times r$ matrix
$\mathbf{G}$. Since every column of $\mathbf{A}$ is a linear combination of
the columns of $\mathbf{G}$, storing the coefficients for column $j$ of
$\mathbf{A}$ in column $j$ of an $r \times n$ matrix $\mathbf{H}$ gives the
factorization

$$
\mathbf{A} = \mathbf{G}\mathbf{H}.
$$

<p align="right">(33.2.4)</p>

<a id="eq_mdl-row-rank" name="eq_mdl-row-rank"></a>

Now read the same product by rows. Row $i$ of $\mathbf{A}$ is
$\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$, so every row of
$\mathbf{A}$ lies in the span of the $r$ rows of $\mathbf{H}$. Thus the row
rank of $\mathbf{A}$ is at most $r$. Repeating the argument for
$\mathbf{A}^\top$, whose columns are the rows of $\mathbf{A}$, shows that the
column rank is at most the row rank, so the two must be equal. $\blacksquare$

The factorization $\mathbf{A} = \mathbf{G}\mathbf{H}$ is more than a proof
device. It reveals that any rank-$r$ matrix passes its input through a
bottleneck of width $r$: $\mathbf{H}$ compresses $\mathbf{x} \in \mathbb{R}^n$
to $r$ numbers, and $\mathbf{G}$ expands those $r$ numbers back to
$\mathbb{R}^m$. When $r$ is much smaller than $m$ and $n$, storing
$\mathbf{G}$ and $\mathbf{H}$ requires only $r(m + n)$ parameters instead of
$mn$, which is the core idea behind the low-rank updates of
[Low-Rank Updates](#subsec_mdl-low-rank-updates).

In practice, finding rank by testing subsets of columns would take
exponentially long. By hand one uses Gaussian elimination (which this chapter
does not cover). Numerical libraries like `np.linalg.matrix_rank` instead
count how many *singular values* ([Section 33.5](#sec_mdl-svd-low-rank)) exceed a
small tolerance. A tolerance is unavoidable because rank is not a continuous
function of the matrix entries: a tiny perturbation can jump the rank from
deficient to full ([Limits of the Determinant](#subsec_mdl-det-limits)).

#### Inverses <a id="subsec_mdl-inverses" name="subsec_mdl-inverses"></a>

Given an output $\mathbf{A}\mathbf{x}$, when can we reliably recover the input
$\mathbf{x}$? An *inverse* of a square matrix $\mathbf{A}$ is a matrix
$\mathbf{A}^{-1}$ that undoes $\mathbf{A}$ from both sides:

$$
\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I},
$$

so that $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ for every input
$\mathbf{x}$. For a $2 \times 2$ matrix with entries $p, q, r, s$ satisfying
$ps - qr \neq 0$, there is an explicit formula:

$$
\mathbf{A}^{-1} = \frac{1}{ps - qr}\begin{bmatrix} s & -q \\ -r & p \end{bmatrix}.
$$

<p align="right">(33.2.5)</p>

<a id="eq_mdl-inverse-2x2" name="eq_mdl-inverse-2x2"></a>

A quick multiplication confirms it: multiplying
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ by
$\mathbf{A}$ in either order yields $(ps - qr)\,\mathbf{I}$, and dividing by
$ps - qr$ leaves $\mathbf{I}$. The condition $ps - qr \neq 0$ cannot be
dropped. If $ps - qr = 0$, that product is the zero matrix; multiplying both
sides by a hypothetical inverse $\mathbf{A}^{-1}$ would force
$\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$, and hence $\mathbf{A} = \mathbf{0}$, which plainly has no
inverse. We will meet the quantity $ps - qr$ again as a signed area in
[Area of a Parallelogram](#subsec_mdl-parallelogram-area). For our running matrix,
$ps - qr = 3 + 2 = 5$, so

$$
\mathbf{A}^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -2 \\ 1 & 1 \end{bmatrix},
\qquad
\mathbf{A}^{-1}(0, -5) = \tfrac15\,(10, -5) = (2, -1).
$$

Sure enough, $\mathbf{A}^{-1}$ reverses the worked example of
[Columns as Images of the Axes](#subsec_mdl-column-view).

Whenever an inverse exists, it is unique. Even better, any left inverse and
any right inverse of the same matrix must coincide: if
$\mathbf{L}\mathbf{A} = \mathbf{I}$ and $\mathbf{A}\mathbf{X} = \mathbf{I}$,
then by associativity,

$$
\mathbf{L} = \mathbf{L}(\mathbf{A}\mathbf{X}) = (\mathbf{L}\mathbf{A})\mathbf{X} = \mathbf{X}.
$$

When does an inverse exist in general? For a square matrix, the answer
requires only the null space and rank--nullity, and the rest of this chapter
relies on it more than on any other result in this section.

**Proposition (invertible matrices).** *For an $n \times n$ matrix
$\mathbf{A}$, the following are equivalent:*
(i) *$\mathbf{A}$ is invertible;*
(ii) *the columns of $\mathbf{A}$ are linearly independent;*
(iii) *$\ker\mathbf{A} = \{\mathbf{0}\}$;*
(iv) *$\operatorname{rank}\mathbf{A} = n$.*

**Proof.** Statements (ii) and (iii) are equivalent by fact 2 of
[Column Space and Null Space](#subsec_mdl-column-null-space), and (iii) and (iv) are equivalent by
rank--nullity. If $\mathbf{A}$ is invertible and $\mathbf{A}\mathbf{x} =
\mathbf{0}$, multiplying on the left by $\mathbf{A}^{-1}$ gives
$\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, so (i)
implies (iii).

The converse takes more work because we must actually construct the inverse.
By (iv), the column space is an $n$-dimensional subspace of $\mathbb{R}^n$,
which must be all of $\mathbb{R}^n$: appending any vector outside it to a
basis of $\operatorname{col}\mathbf{A}$ would produce $n + 1$ linearly
independent vectors in $\mathbb{R}^n$, which is impossible. Thus every target
vector in $\mathbb{R}^n$ is reached. By (iii) and fact 3, no two inputs map
to the same output. We can therefore define column $j$ of a matrix
$\mathbf{X}$ to be the unique solution of $\mathbf{A}\mathbf{x} =
\mathbf{e}_j$. By construction, $\mathbf{A}\mathbf{X} = \mathbf{I}$. To see
that $\mathbf{X}$ also works on the left, take any $\mathbf{x} \in
\mathbb{R}^n$: since
$\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) =
(\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$ and no two
inputs collide, we must have $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$.
Hence $\mathbf{X}\mathbf{A} = \mathbf{I}$ as well, and $\mathbf{X} =
\mathbf{A}^{-1}$. $\blacksquare$

This immediately settles the claim left open in
[Orthogonal Matrices](#subsec_mdl-orthogonal-matrices). For a square orthogonal matrix
$\mathbf{Q}$ (satisfying $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$), if
$\mathbf{Q}\mathbf{c} = \mathbf{0}$, then
$\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$, so
$\ker\mathbf{Q} = \{\mathbf{0}\}$. By the proposition, $\mathbf{Q}$ is
invertible, its left inverse $\mathbf{Q}^\top$ must equal $\mathbf{Q}^{-1}$,
and therefore $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

A square matrix that has no inverse is called *singular*; $\mathbf{B}$ is our
standard example. Rectangular matrices never have a two-sided inverse at all.
The rank of an $m \times n$ matrix is at most $\min(m, n)$. When $m > n$, the
column space has dimension at most $n < m$, so the map is not *onto*: some
targets in $\mathbb{R}^m$ can never be hit. When $n > m$, rank--nullity
forces a null space of dimension at least $n - m > 0$, so the map is not
*one-to-one*: distinct inputs collide. Running a map backwards requires both
properties, and the beauty of the proposition above is that for a square
matrix, either one guarantees the other.

#### Solving Linear Systems in Practice <a id="subsec_mdl-numerical-issues" name="subsec_mdl-numerical-issues"></a>

The matrix inverse is an indispensable tool for algebra and proofs, yet in
numerical computation we almost never form it explicitly. When you need to
solve $\mathbf{A}\mathbf{x} = \mathbf{b}$, use `np.linalg.solve(A, b)` rather
than `np.linalg.inv(A) @ b`.

There are two main reasons: speed and accuracy. First, `solve` factors
$\mathbf{A}$ once into triangular matrices (an *LU factorization*, costing
about $n^3/3$ multiply--adds) and solves two fast triangular systems. Forming
$\mathbf{A}^{-1}$ explicitly costs roughly $n^3$ multiply--adds, three times
as much work, before you even multiply by $\mathbf{b}$. Second, `solve` is
*backward stable*: its computed solution is the exact solution to a slightly
perturbed system whose entries differ from $\mathbf{A}$ and $\mathbf{b}$ only
at the level of floating-point rounding. Consequently, its residual
$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ stays on the order of machine
precision times $\|\mathbf{A}\|\,\|\mathbf{x}\|$ (using the spectral norm of
[Norms](06_chapter_preliminaries.md#subsec_lin-algebra-norms)). Computing `inv(A) @ b` carries no such
guarantee; its residual can be larger by a factor up to the *condition number*
$\kappa(\mathbf{A})$, which measures how close $\mathbf{A}$ is to being
singular ([The Condition Number](#subsec_mdl-condition-number)).

How close a matrix sits to singularity is a property of the problem itself,
not of the algorithm. In double precision (roughly sixteen decimal digits),
both methods can lose up to about $\log_{10}\kappa(\mathbf{A})$ digits of
accuracy in the solution $\mathbf{x}$. That is a worst-case bound rather than
an exact prediction for any single right-hand side, so let us see how close a
notorious example comes to it. The *Hilbert matrix*, with entries
$h_{ij} = 1/(i + j - 1)$, is a classic test case of a nearly singular matrix.
We take $\mathbf{x}_{\textrm{true}} = \mathbf{1}$, form
$\mathbf{b} = \mathbf{H}\mathbf{1}$ for the $10 \times 10$ Hilbert matrix
$\mathbf{H}$, and attempt to recover $\mathbf{x}$ both ways.

<a id="mdl-linear-maps-solving-linear-systems-in-practice" name="mdl-linear-maps-solving-linear-systems-in-practice"></a>

```python
H = 1 / (np.arange(10)[:, None] + np.arange(10) + 1)   # Hilbert matrix
x_true = np.ones(10)
b = H @ x_true
for x in (np.linalg.solve(H, b), np.linalg.inv(H) @ b):
    print(f'residual {np.linalg.norm(H @ x - b):.1e}, '
          f'error {np.linalg.norm(x - x_true):.1e}')
np.linalg.cond(H)
```

The condition number is $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$,
warning us that up to thirteen digits can vanish. As promised, `solve` keeps
its residual near machine precision, while `inv` suffers a residual roughly
eleven orders of magnitude larger, right in line with the factor $\kappa$.
Notice, however, that a tiny residual does not guarantee an accurate
solution. Both routes lose twelve or more of the sixteen digits, approaching
the worst-case bound, with `inv` still worse by more than an order of
magnitude.

Sparse matrices add a third, decisive reason never to invert. A million-by-million
matrix with only five million nonzero entries fits comfortably in memory,
whereas its inverse is typically completely dense, requiring roughly $10^{12}$
entries.

### The Determinant <a id="the-determinant" name="the-determinant"></a>

#### Area of a Parallelogram <a id="subsec_mdl-parallelogram-area" name="subsec_mdl-parallelogram-area"></a>

By what factor does a matrix scale areas? Look back at
[Figure: The running matrix…](#fig_mdl-la-linear-map): our running matrix $\mathbf{A}$ sends the
unit square (edges $\mathbf{e}_1$ and $\mathbf{e}_2$, area $1$) to the
parallelogram with edges $\mathbf{a}_1 = (1, -1)$ and $\mathbf{a}_2 = (2, 3)$
and corners $(0, 0)$, $(1, -1)$, $(3, 2)$, and $(2, 3)$. That parallelogram
sits snugly inside the bounding box $[0, 3] \times [-1, 3]$ of area $12$. The
unused portion of the box consists of four right triangles with legs $1$ and
$1$, $2$ and $3$, $1$ and $1$, and $2$ and $3$, whose areas sum to
$\tfrac12 + 3 + \tfrac12 + 3 = 7$. Subtracting leaves an area of
$12 - 7 = 5$ ([Figure: The image of the unit square under $\mathbf{A}$ has area $5$](#fig_mdl-la-parallelogram-area), panel (a)). The matrix
$\mathbf{A}$ multiplies the area of the unit square by $5$.

![The image of the unit square under $\mathbf{A}$ has area $5$. (a) Bounding-box method: the box $[0, 3] \times [-1, 3]$ of area $12$ minus four right triangles of total area $7$. (b) Base times height: the base $\mathbf{a}_1 = (1, -1)$ has length $\sqrt{2}$, the unit normal $\mathbf{n} = (1, 1)/\sqrt{2}$ is perpendicular to it, and the height of $\mathbf{a}_2 = (2, 3)$ above the base line is $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$.](img/mdl-la-parallelogram-area.svg)

<a id="fig_mdl-la-parallelogram-area" name="fig_mdl-la-parallelogram-area"></a>

Carving out triangles works for one picture, but every new arrangement of
corners would need a new diagram. Base times height handles every case in one
stroke. Let the parallelogram have edges $\mathbf{u} = (p, r)$ and
$\mathbf{w} = (q, s)$, the two columns of a general $2 \times 2$ matrix. Its
base has length $\|\mathbf{u}\|$. Rotating $\mathbf{u}$ counter-clockwise by
$90^\circ$ gives $\mathbf{R}_{90}\mathbf{u} = (-r, p)$, so

$$
\mathbf{n} = \frac{(-r, p)}{\|\mathbf{u}\|}
$$

is a unit vector perpendicular to the base. From
[Section 33.1](#sec_mdl-geometry-linear-algebraic-ops), the signed component of
$\mathbf{w}$ along a unit vector $\mathbf{n}$ is the dot product
$\mathbf{w}\cdot\mathbf{n}$. Geometrically, this is the height of the
parallelogram above its base, equipped with a sign: positive when $\mathbf{w}$
lies on the counter-clockwise side of $\mathbf{u}$, and negative when it lies
on the clockwise side. Multiplying base by signed height gives

$$
\|\mathbf{u}\|\,(\mathbf{w}\cdot\mathbf{n})
 = \|\mathbf{u}\|\,\frac{-qr + ps}{\|\mathbf{u}\|}
 = ps - qr.
$$

Conveniently, the lengths $\|\mathbf{u}\|$ cancel out, leaving a clean
polynomial in the four matrix entries with no sign cases to split. For our
running matrix, $\|\mathbf{u}\| = \sqrt{2}$, $\mathbf{n} = (1, 1)/\sqrt{2}$,
and $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, giving a signed area of $5$
(panel (b)), positive because $\mathbf{a}_2$ lies counter-clockwise from
$\mathbf{a}_1$.

We define the *determinant* of a $2 \times 2$ matrix to be this signed area of
the image of the unit square:

$$
\det\begin{bmatrix} p & q \\ r & s \end{bmatrix} = ps - qr.
$$

<p align="right">(33.2.6)</p>

<a id="eq_mdl-det-2x2" name="eq_mdl-det-2x2"></a>

Its magnitude $|\det\mathbf{A}|$ is the factor by which the map scales area,
and its sign records whether the images of $\mathbf{e}_1$ and $\mathbf{e}_2$
preserve their counter-clockwise orientation. For $\mathbf{A}$, we get
$1 \cdot 3 - 2 \cdot (-1) = 5$. Swapping the two columns of $\mathbf{A}$
produces $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$,
which spans the exact same parallelogram with its edges listed in the reverse
order, and its determinant flips sign to $-2 - 3 = -5$. For the singular
matrix $\mathbf{B}$, we get $2 \cdot 2 - 1 \cdot 4 = 0$: the unit square
flattens onto the line segment from $\mathbf{0}$ to $(3, 6)$, which has zero
area.

[Figure: The determinant as signed area for our three $2 \times 2$ examples](#fig_mdl-la-determinant) contrasts all three regimes: a positive
determinant preserves orientation, a negative determinant reverses it, and a
zero determinant collapses the square.

![The determinant as signed area for our three $2 \times 2$ examples. The unit square (dashed) maps to the region spanned by the columns. (a) $\mathbf{A}$, with determinant $5$: the columns keep their counter-clockwise order (curved arrow). (b) $\mathbf{A}$ with its columns swapped, determinant $-5$: the same parallelogram with reversed orientation. (c) $\mathbf{B}$, determinant $0$: the square collapses onto a segment of the line $y = 2x$. Panel (c) is drawn at half the scale of (a) and (b).](img/mdl-la-determinant.svg)

<a id="fig_mdl-la-determinant" name="fig_mdl-la-determinant"></a>

Base times height gives us the plane. To move to $n$ dimensions, we need the
signed volume of an $n$-dimensional box.

#### The Determinant in General <a id="subsec_mdl-determinant-general" name="subsec_mdl-determinant-general"></a>

How do we define the signed volume of the box spanned by $n$ columns in
$\mathbb{R}^n$? Rather than trying to compute high-dimensional volumes by
chopping up shapes, we take a cleaner route: we write down the three
geometric properties any signed volume must satisfy, and let those properties
uniquely determine the formula. Viewed as a function of the columns
$\mathbf{a}_1, \ldots, \mathbf{a}_n$ of an $n \times n$ matrix, the
determinant is:

1. **Multilinear**: linear in each column separately while the other columns
   are held fixed. (Scaling one edge of a box scales its volume by the same
   factor; writing one edge as a sum splits the volume accordingly.)
2. **Alternating**: equal to zero whenever two columns are identical. (When
   two edges coincide, the box collapses into a lower-dimensional slab of zero
   volume.)
3. **Normalized**: $\det \mathbf{I} = 1$. (The unit cube has volume $1$.)

Check that our $2 \times 2$ formula $ps - qr$ satisfies all three: it is
linear in $(p, r)$ and in $(q, s)$, it vanishes whenever $(p, r) = (q, s)$,
and it equals $1$ on $\mathbf{I}$. Two powerful consequences follow
immediately from these three axioms alone: a rule for swapping columns, and an
explicit formula proving that at most one function can satisfy all three.

First, **swapping any two columns flips the sign of the determinant**. To see
why, place $\mathbf{u} + \mathbf{w}$ in two column slots and expand using
multilinearity:

$$
\begin{aligned}
0 &= \det(\ldots, \mathbf{u}+\mathbf{w}, \ldots, \mathbf{u}+\mathbf{w}, \ldots) \\
  &= \det(\ldots, \mathbf{u}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots) \\
  &\quad + \det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{w}, \ldots, \mathbf{w}, \ldots).
\end{aligned}
$$

The left-hand side, the first term, and the last term all have two identical
columns, so they vanish by the alternating property. What remains is

$$
\det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots)
 = -\det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots).
$$

Exchanging two edges of the box reverses its orientation, just as we saw in
panel (b) of [Figure: The determinant as signed area for our three $2 \times 2$ examples](#fig_mdl-la-determinant).

Second, the three properties completely determine a formula. Expand each
column in the standard basis as $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$
and apply multilinearity column by column. This turns $\det\mathbf{A}$ into a
large sum of terms
$a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, one for every choice of a row index $i_j$ in each column
$j$. Whenever two chosen row indices are equal, the term vanishes by the
alternating property. When all $n$ row indices are distinct, the list
$\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ is just a reordering of the
columns of $\mathbf{I}$, so repeated column swaps reduce
$\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ to $\pm 1$.

In the $2 \times 2$ case, with columns $\mathbf{a}_1 = p\,\mathbf{e}_1 +
r\,\mathbf{e}_2$ and $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$, the
expansion has four terms. The two with a repeated basis vector drop out,
leaving

$$
\det(\mathbf{a}_1, \mathbf{a}_2)
 = ps\,\det(\mathbf{e}_1, \mathbf{e}_2)
 + rq\,\det(\mathbf{e}_2, \mathbf{e}_1)
 = ps - qr,
$$

recovering the signed area we derived by hand. In general, $\det\mathbf{A}$ is
a signed sum over all ways of picking one entry from every row and every
column. Writing $\sigma(j)$ for the row chosen in column $j$, we obtain the
*permutation formula*:

$$
\det\mathbf{A} = \sum_{\sigma} \operatorname{sgn}(\sigma)\, a_{\sigma(1)1}\, a_{\sigma(2)2} \cdots a_{\sigma(n)n},
$$

<p align="right">(33.2.7)</p>

<a id="eq_mdl-det-permutation" name="eq_mdl-det-permutation"></a>

where $\sigma$ ranges over all $n!$ permutations of $\{1, \ldots, n\}$, and
$\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ is $+1$ if $\sigma$ requires an even number of swaps
and $-1$ if it requires an odd number. Because any function satisfying the
three axioms must equal this formula, there can be at most one determinant.

We do not prove existence in full here. The subtle point is that
$\operatorname{sgn}(\sigma)$ is well defined (no permutation can be built from
both an even and an odd number of swaps), a standard fact we take from
(Horn & Johnson, 2012). Once that parity fact is in hand, the formula
satisfies all three axioms: each term contains one entry from each column
(giving multilinearity), only the identity permutation survives for
$\mathbf{I}$ (giving normalization), and the alternating property follows
from the same parity argument (which we omit).

Notice that normalization entered only at the very end of the derivation. That
observation gives us a sharper tool that we will use in the next subsection:
if $f$ is *any* multilinear and alternating function of the columns, the same
swap rule and expansion apply, turning every factor
$f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ into
$\operatorname{sgn}(\sigma)\,f(\mathbf{I})$. Consequently,

$$
f(\mathbf{A}) = f(\mathbf{I})\,\det\mathbf{A}.
$$

In short, every multilinear alternating function of the columns is just a
scalar multiple of the determinant.

For small hand calculations, grouping the terms of
[Eq. 33.2.7](#eq_mdl-det-permutation) by the row picked in column $1$ produces the
*cofactor expansion*: each entry $a_{i1}$ multiplies the determinant of the
$(n-1) \times (n-1)$ submatrix formed by deleting row $i$ and column $1$,
weighted by the alternating sign $(-1)^{i+1}$. For the $3 \times 3$ matrix

$$
\mathbf{M} = \begin{bmatrix}
2 & 1 & 0 \\
1 & 3 & 1 \\
0 & 1 & 2
\end{bmatrix},
$$

expanding along the first column gives

$$
\begin{aligned}
\det \mathbf{M}
 &= 2 \det \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}
  - 1 \det \begin{bmatrix} 1 & 0 \\ 1 & 2 \end{bmatrix}
  + 0 \det \begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix} \\
 &= 2 \cdot 5 - 1 \cdot 2 + 0 = 8.
\end{aligned}
$$

<p align="right">(33.2.8)</p>

<a id="eq_mdl-det-3x3" name="eq_mdl-det-3x3"></a>

Thus $\mathbf{M}$ maps the unit cube in $\mathbb{R}^3$ to a box of volume $8$.

For a triangular matrix, the determinant simplifies dramatically: it is just
the product of the diagonal entries. Of all the rules for computing
determinants, this is the one to remember. Suppose $\mathbf{U}$ is upper
triangular, so $u_{ij} = 0$ whenever $i > j$. In the permutation formula, a
nonzero term must pick one entry from every column, all in distinct rows.
From column $1$, the only nonzero entry sits in row $1$. From column $2$, row
$1$ is already taken and rows $3, \ldots, n$ are zero, forcing us to pick row
$2$. Continuing across the columns, only the diagonal permutation survives,
and it requires zero swaps, so

$$
\det \mathbf{U} = u_{11} u_{22} \cdots u_{nn}.
$$

Running the same argument backwards from column $n$ covers lower triangular
matrices. Better still, it extends to blocks. Consider a *block upper
triangular* matrix $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ whose square diagonal blocks
$\mathbf{D}_1$ and $\mathbf{D}_2$ need not be triangular themselves. Any
nonzero permutation term must pick its entries in the columns of
$\mathbf{D}_1$ from the rows of $\mathbf{D}_1$, because everything underneath
is zero. That consumes all rows of $\mathbf{D}_1$, forcing the remaining
columns to pick from the rows of $\mathbf{D}_2$; the off-diagonal block $*$
never contributes at all. Every surviving permutation splits into a pair of
independent permutations on the two blocks, their signs multiply, and the sum
factors cleanly:

$$
\det\begin{bmatrix}\mathbf{D}_1 & *\\ \mathbf{0} & \mathbf{D}_2\end{bmatrix}
 = \det\mathbf{D}_1\,\det\mathbf{D}_2 .
$$

[Figure: Entries that enter the determinant](#fig_mdl-la-triangular-det) marks the entries that survive in each
case.

![Entries that enter the determinant. (a) In an upper triangular matrix, the zeros below the diagonal rule out every permutation except the diagonal one, so the determinant is the product of the diagonal entries. (b) In a block upper triangular matrix, the zero block confines every surviving permutation to the diagonal blocks $\mathbf{D}_1$ and $\mathbf{D}_2$. The entries marked $*$ never enter.](img/mdl-la-triangular-det.svg)

<a id="fig_mdl-la-triangular-det" name="fig_mdl-la-triangular-det"></a>

These two rules are essential in modern machine learning, not just in hand
calculations. A normalizing flow transforms a simple random variable through
an invertible neural network and must evaluate the log-determinant of the
network's Jacobian at every step, because a change of variables divides the
probability density by the local volume scaling factor
([The One-Dimensional Rule](33_chapter_mdl-probability-statistics.md#subsec_mdl-change-of-variables)). Flows are therefore designed so
that each layer has a triangular or block-triangular Jacobian: the
log-determinant then reduces to a sum of $n$ scalar logarithms, avoiding the
roughly $n^3/3$ multiply--adds required for a general matrix.

Another useful symmetry is that transposing leaves the determinant unchanged:
$\det\mathbf{A}^\top = \det\mathbf{A}$. In the permutation formula for
$\mathbf{A}^\top$, each term is
$\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Setting
$j = \sigma^{-1}(i)$ rewrites the product as $\prod_i a_{\sigma^{-1}(i)\, i}$,
which is the term for $\mathbf{A}$ corresponding to the inverse permutation
$\sigma^{-1}$. Since undoing a sequence of swaps takes the exact same number
of swaps, $\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$.
The two sums therefore contain the exact same terms, which means every
statement about columns of a determinant applies equally well to rows.

With $n!$ terms, the permutation formula is strictly a theoretical tool and is
never used numerically beyond tiny matrices. Libraries compute determinants by
factoring the matrix into triangular factors (as in `solve`) and multiplying
their diagonal entries, adjusting the sign for any row exchanges, at a cost
of roughly $n^3/3$ multiply--adds.

#### Multiplicativity <a id="subsec_mdl-multiplicativity" name="subsec_mdl-multiplicativity"></a>

If $\mathbf{B}$ scales areas by $\det\mathbf{B}$ and $\mathbf{A}$ scales them
by $\det\mathbf{A}$, then applying $\mathbf{B}$ followed by $\mathbf{A}$
should scale areas by the product of the two factors. Let us check two
examples. For our running matrix, $\mathbf{A}^2 =
\left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$, which has
$\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. For the composite of
[Composition](#subsec_mdl-composition), $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, matching $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$.

A simple tiling picture explains why this should hold in general. Cover any
planar region with a fine grid of tiny squares. Because a linear map acts
uniformly across space, it carries every square to a parallelogram whose area
is $|\det\mathbf{A}|$ times that of the original square. Consequently, a
linear map scales the area of *every* shape by $|\det\mathbf{A}|$. Applying
$\mathbf{B}$ to a region of area $V$ produces area $|\det\mathbf{B}|\,V$, and
applying $\mathbf{A}$ next scales it to
$|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$. Since the composite
$\mathbf{A}\mathbf{B}$ is itself a single linear map, its scaling factor must
be this product. Using the characterization from
[The Determinant in General](#subsec_mdl-determinant-general), we can turn that intuition into a
three-line proof that handles the signs as well.

**Proposition (multiplicativity of the determinant).** *For square matrices
$\mathbf{A}$ and $\mathbf{B}$ of the same size,*

$$
\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\,\det(\mathbf{B}).
$$

<p align="right">(33.2.9)</p>

<a id="eq_mdl-det-multiplicative" name="eq_mdl-det-multiplicative"></a>

**Proof.** Fix $\mathbf{A}$ and treat
$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ as a function of the columns of
$\mathbf{B}$. By [Composition](#subsec_mdl-composition), column $j$ of
$\mathbf{A}\mathbf{B}$ is $\mathbf{A}\mathbf{b}_j$. Because $\mathbf{A}$ is
linear and $\det$ is multilinear, $D$ is multilinear in the columns of
$\mathbf{B}$. If two columns of $\mathbf{B}$ coincide, the matching columns
of $\mathbf{A}\mathbf{B}$ coincide too, so $D(\mathbf{B}) = 0$ and $D$ is
alternating. Every multilinear alternating function of the columns is a
scalar multiple of the determinant ([The Determinant in General](#subsec_mdl-determinant-general)),
which gives

$$
\det(\mathbf{A}\mathbf{B}) = D(\mathbf{B}) = D(\mathbf{I})\,\det(\mathbf{B})
 = \det(\mathbf{A})\,\det(\mathbf{B}). \qquad \blacksquare
$$

Four consequences of [Eq. 33.2.9](#eq_mdl-det-multiplicative) appear repeatedly
throughout the rest of this chapter:

1. *Determinants commute even when matrices do not.* Because determinants are
   ordinary scalars, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} =
   \det(\mathbf{B}\mathbf{A})$. For our rotation and shear,
   $\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$, yet both
   products have determinant $1$.
2. *Similarity invariance.* For any invertible matrix $\mathbf{V}$, applying
   consequence 1 to the factors $\mathbf{V}\mathbf{A}$ and $\mathbf{V}^{-1}$
   gives $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
   \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$. The matrix
   $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ is simply the map $\mathbf{A}$
   written in the coordinate system whose axes are the columns of
   $\mathbf{V}^{-1}$, and changing coordinates cannot alter the volume
   scaling factor.
3. *Inverses.* If $\mathbf{A}$ is invertible, setting $\mathbf{B} =
   \mathbf{A}^{-1}$ yields $\det\mathbf{A}\,\det\mathbf{A}^{-1} =
   \det\mathbf{I} = 1$. Therefore every invertible matrix satisfies
   $\det\mathbf{A} \neq 0$ and $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$ (for
   our running matrix, $1/5 = 0.2$).
4. *Orthogonal matrices.* Combining multiplicativity with
   $\det\mathbf{Q}^\top = \det\mathbf{Q}$ on $\mathbf{Q}^\top\mathbf{Q} =
   \mathbf{I}$ gives

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   so $\det\mathbf{Q} = \pm 1$. Rigid motions never change volume, and the
   sign distinguishes orientation-preserving rotations ($\det = +1$) from
   orientation-reversing reflections ($\det = -1$) in the plane
   ([Orthogonal Matrices](#subsec_mdl-orthogonal-matrices)).

#### Invertibility and the Determinant <a id="subsec_mdl-invertibility-determinant" name="subsec_mdl-invertibility-determinant"></a>

The determinant adds a fifth equivalent condition to the invertibility
theorem of [Inverses](#subsec_mdl-inverses), and it is the only one expressed as
a single number. In two dimensions the equivalence is immediate: the signed
area $ps - qr$ vanishes if and only if the two columns lie on the same line
through the origin (or one of them is $\mathbf{0}$), which is to say, if and
only if the columns are linearly dependent. The same holds in every dimension.

**Proposition (invertibility and the determinant).** *An $n \times n$ matrix
$\mathbf{A}$ is invertible if and only if $\det\mathbf{A} \neq 0$.
Equivalently, $\det\mathbf{A} = 0$ if and only if the columns of $\mathbf{A}$
are linearly dependent.*

**Proof.** If $\mathbf{A}$ is invertible, then
$\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$ by consequence 3 of
multiplicativity, so $\det\mathbf{A} \neq 0$. Conversely, suppose
$\mathbf{A}$ is not invertible. By the proposition in
[Inverses](#subsec_mdl-inverses), its columns are linearly dependent, so some
column is a combination of the others:
$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$. Expanding column $j$ by
multilinearity gives
$\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$,
where $\mathbf{a}_i$ now appears both in slot $i$ and in slot $j$. Every term
has two identical columns and therefore vanishes by the alternating property.
$\blacksquare$

For our running matrix, $\det\mathbf{A} = 5 \neq 0$ certifies invertibility;
for $\mathbf{B}$, $\det\mathbf{B} = 0$ confirms singularity. Keep in mind,
however, what this theorem does *not* promise: a nonzero determinant
guarantees that $\mathbf{A}^{-1}$ exists mathematically, not that it is safe
to compute numerically ([Limits of the Determinant](#subsec_mdl-det-limits)).

#### Block Matrices and Low-Rank Updates <a id="subsec_mdl-block-matrices" name="subsec_mdl-block-matrices"></a>

Often we already know the inverse of a part of a matrix: of one block, or of
the matrix as it was before a small change. Can we reuse it? The answer comes
from a single step of elimination, carried out on blocks instead of numbers.
Split a square matrix $\mathbf{M}$ into four blocks $\mathbf{M}_{11}$,
$\mathbf{M}_{12}$, $\mathbf{M}_{21}$, and $\mathbf{M}_{22}$, with
$\mathbf{M}_{11}$ square and invertible. Subtracting
$\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ times the first block row from the
second clears the lower-left block, and the same step on the columns clears
the upper-right one. Written as a product, this reads

$$
\begin{bmatrix}\mathbf{M}_{11} & \mathbf{M}_{12}\\ \mathbf{M}_{21} & \mathbf{M}_{22}\end{bmatrix}
 = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix},
 \qquad \mathbf{S} = \mathbf{M}_{22} - \mathbf{M}_{21}\mathbf{M}_{11}^{-1}\mathbf{M}_{12},
$$

<p align="right">(33.2.10)</p>

<a id="eq_mdl-block-ldu" name="eq_mdl-block-ldu"></a>

as multiplying out the three factors confirms. The matrix $\mathbf{S}$ is the
*Schur complement* of $\mathbf{M}_{11}$: it is what remains of
$\mathbf{M}_{22}$ once the first block has been eliminated. For our running
matrix with $1 \times 1$ blocks, $\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2
= 5$.

Both outer factors are triangular with ones on the diagonal, so each has
determinant $1$. Multiplicativity and the block rule then give
$\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$ (in the example,
$1 \cdot 5$), and $\mathbf{M}$ is invertible if and only if $\mathbf{S}$ is.
An outer factor is inverted by flipping the sign of its off-diagonal block.
Inverting the three factors in reverse order therefore yields

$$
\mathbf{M}^{-1}
 = \begin{bmatrix}\mathbf{I} & -\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11}^{-1} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}^{-1}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}.
$$

<p align="right">(33.2.11)</p>

<a id="eq_mdl-block-inverse" name="eq_mdl-block-inverse"></a>

The lower-right block of $\mathbf{M}^{-1}$ is simply $\mathbf{S}^{-1}$, and
the upper-left block is $\mathbf{M}_{11}^{-1} +
\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$.
Nothing forces us to start in the upper-left corner, however. Eliminating
$\mathbf{M}_{22}$ first exchanges the roles of the blocks, and the upper-left
block of $\mathbf{M}^{-1}$ then appears as the inverse of the other Schur
complement, $\mathbf{M}_{11} -
\mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$. That matrix returns as
the conditional covariance of a Gaussian in
[Conditioning](33_chapter_mdl-probability-statistics.md#subsec_mdl-mvn-conditioning).

The two expressions for the upper-left block must agree, and this is
surprisingly useful. Suppose that we know $\mathbf{A}^{-1}$ for an
$n \times n$ matrix $\mathbf{A}$, and that $\mathbf{A}$ then changes by a
matrix of rank $k$, which we write as $\mathbf{U}\mathbf{W}^\top$ with
$\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$. Choose the blocks
$\mathbf{M}_{11} = \mathbf{A}$, $\mathbf{M}_{12} = -\mathbf{U}$,
$\mathbf{M}_{21} = \mathbf{W}^\top$, and $\mathbf{M}_{22} = \mathbf{I}_k$.
One Schur complement is then $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$, and the
other is the $k \times k$ matrix $\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$. Equating the two upper-left blocks
gives the *Woodbury identity*

$$
(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)^{-1}
 = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}\,
   (\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})^{-1}\,
   \mathbf{W}^\top\mathbf{A}^{-1}.
$$

<p align="right">(33.2.12)</p>

<a id="eq_mdl-woodbury" name="eq_mdl-woodbury"></a>

A change of rank $k$ in a matrix changes its inverse by a matrix of rank at
most $k$, and finding that change requires only a $k \times k$ inverse. With
$\mathbf{A}^{-1}$ in hand, the update costs on the order of $n^2k$
multiply--adds instead of the $n^3$ of a fresh inversion. When $\mathbf{A}$ is
diagonal, solving a system with $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ costs
only on the order of $nk^2$. The two eliminations also give two expressions
for $\det\mathbf{M}$, and hence $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)
= \det\mathbf{A}\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$. For $k = 1$ the inner inverse is a
division, and the identity is known as the *Sherman--Morrison formula*:

$$
(\mathbf{A} + \mathbf{u}\mathbf{w}^\top)^{-1}
 = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\,\mathbf{w}^\top\mathbf{A}^{-1}}
   {1 + \mathbf{w}^\top\mathbf{A}^{-1}\mathbf{u}}.
$$

<p align="right">(33.2.13)</p>

<a id="eq_mdl-sherman-morrison" name="eq_mdl-sherman-morrison"></a>

This formula is why a least-squares fit can absorb or drop one example at a
time: each example changes $\mathbf{X}^\top\mathbf{X}$ by a rank-one term.
Exercise [Determinant of a rank-one update](#ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update)
applies both the determinant and the inverse to a normalizing flow.

#### Limits of the Determinant <a id="subsec_mdl-det-limits" name="subsec_mdl-det-limits"></a>

Knowing that $\det\mathbf{A} \neq 0$ tells us a matrix can be inverted, but
it says nothing about how *close* the matrix is to collapsing space, or along
which directions. Two stark examples make the point from opposite extremes.
First, the scaled identity $0.1\,\mathbf{I}_{400}$ is as well-behaved as a
matrix can be, with inverse $10\,\mathbf{I}_{400}$, yet its
determinant $10^{-400}$ is so tiny that it underflows beneath the smallest
positive double-precision floating-point number. Second, the extreme shear
$\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ has
determinant $1$, yet changing its lower-left entry by just $10^{-8}$ makes it
singular ([Exercise: Determinant and near-singularity](#ex_mdl-geometry-linear-algebraic-ops-det-near-singular)).

Below, we compute both determinants (using `slogdet` for the first to obtain
its sign and log-magnitude safely) along with the singular values of the
shear. Before running the cell, guess what rank NumPy will report for the
*unchanged* shear.

<a id="mdl-linear-maps-limits-of-the-determinant" name="mdl-linear-maps-limits-of-the-determinant"></a>

```python
sign, logdet = np.linalg.slogdet(0.1 * np.eye(400))
print(np.linalg.det(0.1 * np.eye(400)), sign, logdet)
shear = np.array([[1.0, 1e8], [0.0, 1.0]])
print(np.linalg.det(shear), np.linalg.matrix_rank(shear),
      np.linalg.svd(shear, compute_uv=False))
shear[1, 0] = 1e-8
print(np.linalg.det(shear), np.linalg.matrix_rank(shear))
```

As expected, `det` on $0.1\,\mathbf{I}_{400}$ underflows to `0.0`, while
`slogdet` computes $400 \ln 0.1 \approx -921.03$ effortlessly. The unchanged
shear has determinant $1$, and the perturbed shear has determinant $0$ up to
rounding, yet `matrix_rank` reports rank $1$ for *both*. In exact arithmetic
the unchanged shear has rank $2$, but its two singular values are roughly
$10^8$ and $10^{-8}$. NumPy treats any singular value as zero once it falls
below the largest singular value times the matrix size times machine
precision, here $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot
10^{-8}$. Even though the shear's entries are stored exactly, floating-point
arithmetic with numbers of size $10^8$ introduces rounding errors around
$10^{-8}$, so numerically the shear is indistinguishable from a singular
matrix.

A single number simply cannot capture how a matrix stretches and compresses
space along different directions. To see those directions, we need eigenvalues
and singular values. For our running matrix $\mathbf{A}$, the eigenvalues are
$2 \pm i$, whose product is $5 = \det\mathbf{A}$
([Section 33.3](#sec_mdl-eigendecompositions)), and the singular values are roughly
$3.618$ and $1.382$, whose product is $5 = |\det\mathbf{A}|$
([Section 33.5](#sec_mdl-svd-low-rank)). In fact, for every square matrix, the
determinant is the product of its eigenvalues (counted with multiplicity,
including complex pairs), and $|\det\mathbf{A}|$ is the product of its
singular values. It is the *ratio* of the largest to the smallest singular
value, not the determinant, that measures how close a matrix is to collapsing
space, and finding those directional factors is our next task.

### Summary <a id="summary-2" name="summary-2"></a>

A matrix is a linear map completely determined by its columns, which record
where the standard coordinate axes land, and matrix multiplication is simply
the composition of linear maps read from right to left. Einstein notation and
`einsum` unify dot products, matrix products, traces, and multi-axis tensor
contractions such as transformer attention under a single index rule.

Every $m \times n$ matrix defines a column space of reachable outputs and a
null space of inputs sent to zero, linked by the rank--nullity theorem
$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$: a $256 \times 784$
layer necessarily erases at least $528$ input dimensions. For a square matrix,
having independent columns, trivial null space, full rank, a nonzero
determinant, and an inverse are all equivalent. The determinant measures the
signed factor by which a map scales volume; it multiplies under composition
and equals the product of the diagonal entries for any triangular matrix.
One step of block elimination produces the Schur complement, which gives the
determinant and the inverse of a block matrix and, through the Woodbury
identity, the inverse of a matrix after a low-rank change.
Still, while a nonzero determinant guarantees that an inverse exists, it
cannot tell us how close a matrix is to singularity, a question that leads
directly to eigenvalues and singular values.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_mdl-geometry-linear-algebraic-ops-angle-preserving" name="ex_mdl-geometry-linear-algebraic-ops-angle-preserving"></a>**Maps that preserve angles.** Rotating every embedding vector by the same
   orthogonal matrix leaves all cosine similarities unchanged. This problem
   finds every linear map with that property.
    1. Find the condition on the columns of a square matrix $\mathbf{A}$
       under which $\mathbf{A}\mathbf{e}_1$ and $\mathbf{A}\mathbf{e}_2$ are
       orthogonal. Show that $\mathbf{A} = \operatorname{diag}(1, 10)$
       satisfies it but changes the angle between $(1, 1)$ and $(1, -1)$.
    1. Suppose that an invertible $\mathbf{A}$ preserves the angle between
       every pair of nonzero vectors. Apply this to the pairs
       $\mathbf{e}_i, \mathbf{e}_j$ and
       $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ for
       $i \neq j$ to show that $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ for
       some $c > 0$, so that $\mathbf{A} = c\mathbf{Q}$ with $\mathbf{Q}$
       orthogonal. Conversely, show that every such matrix preserves all
       cosine similarities.
    1. Suppose instead that $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$ for
       every $\mathbf{x}$. Expand $\|\mathbf{x} + \mathbf{y}\|^2$ and
       $\|\mathbf{x} - \mathbf{y}\|^2$ to show that $\mathbf{A}$ preserves
       every dot product, and conclude that $\mathbf{A}$ is orthogonal.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-rank-of-product" name="ex_mdl-geometry-linear-algebraic-ops-rank-of-product"></a>**Rank of a product.** A linear autoencoder sends a $d$-dimensional input
   through a hidden layer of width $k < d$,
   $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ with
   $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ and
   $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Let $\mathbf{A}$ be an $m \times n$ matrix and $\mathbf{B}$ an
       $n \times p$ matrix. Show that the column space of
       $\mathbf{A}\mathbf{B}$ lies in the column space of $\mathbf{A}$, and
       that the null space of $\mathbf{B}$ lies in the null space of
       $\mathbf{A}\mathbf{B}$. Use the first fact,
       and rank--nullity with the second, to prove
       $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$.
    1. Conclude that $\mathbf{W}_2\mathbf{W}_1$ has rank at most $k$. What
       is the smallest possible dimension of its null space? What is the
       largest dimension of a subspace on which the autoencoder reconstructs
       every input exactly?
    1. Construct a $2 \times 3$ matrix and a $3 \times 2$ matrix, both of
       rank two, whose $2 \times 2$ product has rank one.

1. <a id="ex_mdl-linear-maps-commute-rotation" name="ex_mdl-linear-maps-commute-rotation"></a>**Matrices that commute with a rotation.** Matrix products do not commute
   in general. This problem finds the exceptions for $\mathbf{R}_{90}$.
    1. Find all $2 \times 2$ matrices $\mathbf{X}$ with
       $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$, and show that
       they are $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. Using $\mathbf{R}_{90}^2 = -\mathbf{I}$, show that
       $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$, so these matrices
       multiply like the complex numbers $p + qi$.
    1. For $(p, q) \neq (0, 0)$, show that $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$ for the angle $\phi$ with
       $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$, a scaled rotation.
       Compute its determinant, and conclude that it is invertible unless
       $p = q = 0$.
    1. Does the running matrix $\mathbf{A}$ commute with $\mathbf{R}_{90}$?
       Compute both products.

1. <a id="ex_mdl-linear-maps-householder" name="ex_mdl-linear-maps-householder"></a>**Householder reflections.** Let $\mathbf{u}$ be a unit vector in
   $\mathbb{R}^n$ and $\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$.
    1. Show that $\mathbf{H}$ is symmetric and orthogonal, that
       $\mathbf{H}\mathbf{u} = -\mathbf{u}$, and that $\mathbf{H}\mathbf{x} =
       \mathbf{x}$ for every $\mathbf{x}$ perpendicular to $\mathbf{u}$, so
       that $\mathbf{H}$ reflects in the hyperplane with normal $\mathbf{u}$.
    1. Write $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ with
       $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$, and explain the formula with
       the projection onto $\mathbf{u}$ from
       [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops): what does
       $\mathbf{x} - 2\mathbf{P}\mathbf{x}$ do to the component of
       $\mathbf{x}$ along $\mathbf{u}$?
    1. Prove $\det\mathbf{H} = -1$. Extend $\mathbf{u}$ to an orthonormal
       basis, the columns of an orthogonal matrix $\mathbf{Q} = [\mathbf{u}\
       \mathbf{q}_2 \cdots \mathbf{q}_n]$, compute
       $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$, and use multiplicativity.
    1. Find the unit vector $\mathbf{u}$ whose reflection sends $(3, 4)$ to
       $(5, 0)$ (hint: $\mathbf{u}$ is parallel to $(3, 4) - (5, 0)$), write
       down $\mathbf{H}$, and check $\det\mathbf{H} = -1$. Reflections of this
       kind, applied column by column, are how libraries factor a matrix into
       an orthogonal and a triangular factor.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-det-near-singular" name="ex_mdl-geometry-linear-algebraic-ops-det-near-singular"></a>[code] **Determinant and near-singularity.** A square matrix is invertible
   if and only if its determinant is nonzero. How well does the size of the
   determinant measure how close a matrix is to being singular?
    1. Use multilinearity to prove $\det(c\mathbf{A}) = c^n\det\mathbf{A}$
       for an $n \times n$ matrix $\mathbf{A}$ and a scalar $c$, and check
       the identity in code for the matrix $\mathbf{M}$ of
       [Eq. 33.2.8](#eq_mdl-det-3x3) with $c = 2$.
    1. Draw an $n \times n$ lower triangular matrix with independent standard
       Gaussian entries on and below the diagonal, for $n = 20$, $100$, and
       $1000$. Compare the logarithm that `np.linalg.slogdet` returns with
       the sum of the logarithms of the absolute diagonal entries, which the
       triangular rule makes exact up to rounding. From which $n$ on do the
       two disagree, and by how much at $n = 1000$? Compute `np.linalg.cond`
       for $n = 20$ and $n = 100$, and explain the failure. (The routine does
       not know that the matrix is triangular. It factors it with row
       exchanges, like any other matrix.)
    1. The text states that a change of $10^{-8}$ in the lower left entry
       makes the shear $\left(\begin{smallmatrix}1 & 10^8\\ 0 &
       1\end{smallmatrix}\right)$ singular. Verify it, and show that no
       smaller change of a single entry does.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update" name="ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update"></a>**Determinant of a rank-one update.** ● A *planar flow*
   (Rezende, 2015) transforms
   $\mathbf{z} \in \mathbb{R}^d$ by
   $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$
   for vectors $\mathbf{u}, \mathbf{w}$, a scalar $b$, and a scalar
   nonlinearity $h$. Computing the density of $f(\mathbf{z})$ requires the
   determinant of the Jacobian
   $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$.
    1. Use multilinearity and the alternating property to show
       $\det(\mathbf{u}\mathbf{w}^\top) = 0$ for $n \times n$ matrices with
       $n \ge 2$.
    1. Verify the two factorizations
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       Use the permutation formula [Eq. 33.2.7](#eq_mdl-det-permutation) to show
       that a matrix whose last column is $\mathbf{e}_{n+1}$ has the
       determinant of its upper-left $n \times n$ block. Deduce
       $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$
       from [Eq. 33.2.9](#eq_mdl-det-multiplicative) and the triangular rule.
    1. Write the logarithm of the absolute Jacobian determinant of a planar
       flow, and compare the cost of evaluating it with the cost of a
       general $d \times d$ determinant. For $h = \tanh$, which values of
       $\mathbf{u}\cdot\mathbf{w}$ keep the Jacobian invertible at every
       $\mathbf{z}$?
    1. Use the Sherman--Morrison formula [Eq. 33.2.13](#eq_mdl-sherman-morrison) to
       write the inverse of the Jacobian
       $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$, where
       $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$. Check that the formula
       breaks down at the same values of $c$ at which the determinant
       vanishes, and count the multiply--adds needed to apply the inverse to
       a vector. The inverse Jacobian does not invert $f$ itself: show that
       recovering $\mathbf{z}$ from $f(\mathbf{z})$ reduces to solving one
       scalar equation for $\mathbf{w}\cdot\mathbf{z}$.

1. <a id="ex_mdl-linear-maps-einsum-attention" name="ex_mdl-linear-maps-einsum-attention"></a>[code] **Einstein summation for attention.** Let the query, key and value
   tensors have the shapes $(n_b, n_h, n_q, d_h)$, $(n_b, n_h, n_k, d_h)$ and
   $(n_b, n_h, n_k, d_h)$.
    1. Write the `einsum` strings for the scores $s_{bhit} = \sum_j
       q_{bhij}k_{bhtj}$ and for the weighted sum of values $o_{bhij} =
       \sum_t p_{bhit}\,v_{bhtj}$, where $p_{bhit}$ are the attention weights,
       and check both against `@` with `swapaxes`.
    1. Count the multiply--adds of each contraction as a product of the
       sizes. Compare them with the multiply--adds of applying one
       $d_h \times d_h$ linear map to every query, and find the number of
       keys $n_k$ beyond which the scores cost more.
    1. Write $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$,
       $\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ and $\sum_{ij}
       a_{ij}^2$ as one `einsum` each for a random $3 \times 5$ matrix, and
       check that they agree. Which of the two equalities is an instance of
       [Eq. 33.2.2](#eq_mdl-trace-cyclic), and why does the other one hold?

[Discussions](https://d2l.discourse.group/t/36855)

## Eigendecompositions <a id="sec_mdl-eigendecompositions" name="sec_mdl-eigendecompositions"></a>

In [Section 33.2](#sec_mdl-linear-maps) we asked what a matrix does to space when it
is applied once. Many computations in machine learning, however, apply the same
matrix over and over. A deep linear network with identical layers computes
$\mathbf A^{50}\mathbf x$ after 50 layers, and gradient descent on a quadratic
objective multiplies its error by the same fixed matrix at every step. In each
case we want to know whether the signal grows, dies out, or settles down, and
how quickly that happens. Multiplying out the matrix powers gives us the
numbers, but it does not explain them.

A random walk between two web pages is the smallest version of this question.
Suppose a surfer on page 1 stays on page 1 or clicks to page 2 with
probability $1/2$ each; from page 2 she stays with probability $3/4$ and
returns to page 1 with probability $1/4$. Let $\mathbf p_k$ hold the
probabilities of being on each page after $k$ clicks. Each click multiplies
this vector by a fixed matrix,

$$
\mathbf p_{k+1}=\mathbf P\mathbf p_k,
\qquad
\mathbf P=\begin{pmatrix}1/2&1/4\\1/2&3/4\end{pmatrix},
$$

whose columns record the click probabilities from each page and therefore sum
to one. Starting on page 1 with $\mathbf p_0=(1,0)$, the first few
distributions are $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$, and
$(0.336,0.664)$. The changes shrink with every click, as if the walk were
settling onto a fixed distribution. Where is the surfer after 50 clicks, and
how fast does the distribution converge? PageRank asks the very same question
of the entire web.

The key is to rewrite the starting vector in the coordinates of a few special
directions, the eigenvectors, along which the matrix acts simply as
multiplication by a number. In those coordinates, each component evolves on its
own as a scalar power $\lambda^k$.

In [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra) we already met eigenvectors as the directions
that a matrix only stretches: the symmetric matrix
$\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$
stretches $(1,1)$ by 3 and $(1,-1)$ by 1, and for any symmetric matrix we had
$\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$. Here we drop the
symmetry requirement. We learn how to find the eigenvalues of an arbitrary
square matrix, see when a full set of eigenvectors exists and what replaces it
when one does not, and then prove why symmetry guarantees so much more.

Three results carry the most weight: the eigenvector expansion
[Eq. 33.3.4](#eq_mdl-eig-power-expansion) of $\mathbf A^k\mathbf x$, the spectral
theorem, and the quadratic form written as a weighted sum of squares,
[Eq. 33.3.12](#eq_mdl-quadform). A reader in a hurry can jump from
[Diagonalization](#subsec_mdl-diagonalization) straight to
[The Spectral Theorem](#subsec_mdl-spectral-theorem). We leave two practical questions to
[Section 33.4](#sec_mdl-spectra-in-practice): how to locate and compute eigenvalues
when a matrix is large, and the situations in which eigenvalues can mislead us.
Throughout this section we compute with NumPy, whose `eig` function returns
complex eigenvalues whenever a real matrix has them.

<a id="eigendecomposition-imports" name="eigendecomposition-imports"></a>

```python
import numpy as np
```

### Eigenvalues and Diagonalization <a id="eigenvalues-and-diagonalization" name="eigenvalues-and-diagonalization"></a>

#### Eigenvectors and Eigenvalues <a id="subsec_mdl-eigen-definition" name="subsec_mdl-eigen-definition"></a>

Certain input vectors are only rescaled by $\mathbf P$, as though the matrix
were a single number. Applying $\mathbf P$ to $(1,2)$ gives
$\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$, leaving it
completely unchanged, while applying $\mathbf P$ to $(1,-1)$ gives
$(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$. Along the first
direction $\mathbf P$ multiplies by $1$; along the second it multiplies by
$1/4$.

In general, a nonzero vector $\mathbf v$ is called an *eigenvector* of a square
matrix $\mathbf A$, with corresponding *eigenvalue* $\lambda$, if

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}.
$$

<p align="right">(33.3.1)</p>

<a id="eq_mdl-eigpair" name="eq_mdl-eigpair"></a>

In geometric terms, $\mathbf A$ only stretches an eigenvector by the factor
$\lambda$, reversing its direction when $\lambda<0$. For the surfer's matrix
$\mathbf P$, the eigenpairs $(\lambda,\mathbf v)$ are $(1,(1,2))$ and
$(\tfrac14,(1,-1))$. We exclude the zero vector from being an eigenvector
because it trivially satisfies [Eq. 33.3.1](#eq_mdl-eigpair) for every $\lambda$.
However, all solutions of $\mathbf A\mathbf v=\lambda\mathbf v$ for a fixed
$\lambda$, together with $\mathbf 0$, form a linear subspace called the
*eigenspace* of $\lambda$.

The eigenvalue $\lambda=0$, on the other hand, is perfectly valid. It means
that $\mathbf A\mathbf v=\mathbf 0$ for some nonzero $\mathbf v$, so a square
matrix is singular if and only if $0$ is one of its eigenvalues. Notice also
that a real matrix need not have any real eigenvectors: a rotation by
$90^\circ$ turns every nonzero direction in the plane. Its eigenvalues turn out
to be complex, a case we take up in [Complex Eigenvalues](#subsec_mdl-complex-rotation).

It is tempting to confuse eigenvectors with the axes of the ellipse produced
when an invertible $2\times2$ matrix acts on the unit circle.
[Figure: The unit circle (dashed) and its image (blue)](#fig_mdl-la-eig-ellipse) shows why the two concepts are distinct. For
the symmetric matrix $\mathbf S$, the eigenvectors do lie along the ellipse
axes. For the upper-triangular matrix
$\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, however, they do
not: its eigenvectors are $(1,0)$ with $\lambda=1$ and $(1,1)$ with
$\lambda=2$, whereas the ellipse axes point at $58^\circ$ and $-32^\circ$
([Section 33.5](#sec_mdl-svd-low-rank) shows how to compute them). The ellipse axes
mark the directions of largest and smallest stretch, while the eigenvectors
mark the directions that are not rotated at all. For symmetric matrices these
two sets of directions always coincide, as the spectral theorem of
[The Spectral Theorem](#subsec_mdl-spectral-theorem) proves; for general matrices they need
not.

![The unit circle (dashed) and its image (blue). Left: for the symmetric matrix $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, the unit eigenvectors (green) lie along the ellipse axes, and their images (red) are scaled by 3 and 1 (for $\lambda=1$ the two arrows coincide). Right: for the upper-triangular matrix $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, the eigenvectors $(1,0)$ and $(1,1)$ do not align with the ellipse axes (grey).](img/mdl-la-eig-ellipse.svg)

<a id="fig_mdl-la-eig-ellipse" name="fig_mdl-la-eig-ellipse"></a>

#### The Characteristic Polynomial <a id="subsec_mdl-finding-eigenvalues" name="subsec_mdl-finding-eigenvalues"></a>

We spotted the eigenvectors of $\mathbf P$ by inspection, which does not take
us far on larger matrices. To find the eigenvalues of any square matrix
systematically, move $\lambda\mathbf v$ to the left-hand side of
[Eq. 33.3.1](#eq_mdl-eigpair) and factor out $\mathbf v$:

$$
(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf 0.
$$

<p align="right">(33.3.2)</p>

<a id="eq_mdl-eigvalue_der" name="eq_mdl-eigvalue_der"></a>

A nonzero solution $\mathbf v$ exists if and only if
$\mathbf A-\lambda\mathbf I$ has a nontrivial null space—that is, if and only
if it is singular, so that $\det(\mathbf A-\lambda\mathbf I)=0$. Expanding
this determinant yields a polynomial of degree $n$ in $\lambda$, called the
*characteristic polynomial* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$.
Its roots are precisely the eigenvalues of $\mathbf A$. Once a root $\lambda$
is known, solving the homogeneous linear system [Eq. 33.3.2](#eq_mdl-eigvalue_der)
gives its eigenspace.

Let us run this recipe on the surfer's matrix:

$$
\det(\mathbf P-\lambda\mathbf I)
=\Bigl(\tfrac12-\lambda\Bigr)\Bigl(\tfrac34-\lambda\Bigr)-\tfrac14\cdot\tfrac12
=\lambda^2-\tfrac54\lambda+\tfrac14
=(\lambda-1)\Bigl(\lambda-\tfrac14\Bigr).
$$

The roots are $1$ and $1/4$, matching the two scaling factors we noticed
earlier. Because $\mathbf P-\lambda\mathbf I$ is singular at each root, a
single row suffices to find the eigenvector. For $\lambda=1$, the first row of
$\mathbf P-\mathbf I$ gives $-\tfrac12v_1+\tfrac14v_2=0$, so $v_2=2v_1$ and we
may choose $\mathbf v=(1,2)$. For $\lambda=\tfrac14$, the first row of
$\mathbf P-\tfrac14\mathbf I$ gives $\tfrac14v_1+\tfrac14v_2=0$, yielding
$\mathbf v=(1,-1)$. Keep in mind that every eigenvector is determined only up
to a nonzero scalar factor: if $\mathbf v$ is an eigenvector, then so is
$c\mathbf v$ for any $c\neq0$, since both sides of [Eq. 33.3.1](#eq_mdl-eigpair)
scale by $c$.

In practice we leave this algebra to a numerical library. NumPy's `eig`
returns the eigenvalues together with a matrix whose columns are the
corresponding eigenvectors; the last line below checks
[Eq. 33.3.1](#eq_mdl-eigpair) for all pairs at once.

<a id="eigendecomposition-an-example" name="eigendecomposition-an-example"></a>

```python
P = np.array([[0.5, 0.25], [0.5, 0.75]])
lam, V = np.linalg.eig(P)
print('eigenvalues:', lam)
print('eigenvectors (columns):\n', V)
print('max |P V - V diag(lam)|:', np.abs(P @ V - V * lam).max())
```

Order, scale, and sign are all at the library's discretion: here `eig` returns
the eigenvalues as $1/4$ and $1$, and the columns are unit-length vectors
parallel to $(1,-1)$ and $(1,2)$.

Numerical libraries do not actually form and solve the characteristic
polynomial. For $n\ge5$ there is no general closed-form formula for polynomial
roots in radicals, and even for moderate $n$ the roots are notoriously
sensitive to tiny rounding errors in the polynomial coefficients. Instead,
`eig` applies a sequence of orthogonal changes of basis that gradually drive
the matrix into triangular form without altering its eigenvalues. A triangular
matrix displays its eigenvalues right on its diagonal: subtracting
$\lambda\mathbf I$ keeps it triangular, and the determinant of a triangular
matrix is simply the product of its diagonal entries
([The Determinant in General](#subsec_mdl-determinant-general)). For matrices far too large to
factor at all, power iteration ([Power Iteration](#subsec_mdl-power-iteration)) extracts
dominant eigenvalues using only matrix--vector products.

#### Diagonalization <a id="subsec_mdl-diagonalization" name="subsec_mdl-diagonalization"></a>

We can now answer our opening question about $\mathbf P^{50}\mathbf p_0$.
Collect the two eigenvectors of $\mathbf P$ as the columns of a matrix
$\mathbf V$, and place their eigenvalues on the diagonal of
$\boldsymbol\Lambda$:

$$
\mathbf V=\begin{pmatrix}1&1\\2&-1\end{pmatrix},
\qquad
\boldsymbol\Lambda=\begin{pmatrix}1&0\\0&1/4\end{pmatrix}.
$$

Written side by side as columns, the two eigenvector equations
$\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ compactly read
$\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$. Because
$\det\mathbf V=-1-2=-3\neq0$, the matrix $\mathbf V$ is invertible, with
$\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$.
Multiplying on the right by $\mathbf V^{-1}$ yields

$$
\mathbf{P} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^{-1}.
$$

<p align="right">(33.3.3)</p>

<a id="eq_mdl-eig_decomp" name="eq_mdl-eig_decomp"></a>

Read this factorization from right to left as three steps: change to
eigenvector coordinates ($\mathbf V^{-1}$), scale each coordinate independently
by its eigenvalue ($\boldsymbol\Lambda$), and change back to the original
coordinates ($\mathbf V$). A square matrix $\mathbf A$ that can be written as
$\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, with $\mathbf V$
invertible and $\boldsymbol\Lambda$ diagonal, is called *diagonalizable*, and
the factorization itself is its *eigendecomposition*. Such a factorization
exists if and only if $\mathbf A$ has $n$ linearly independent eigenvectors to
fill the columns of $\mathbf V$.

Taking powers of a diagonalizable matrix now becomes effortless. In a product
of $k$ copies of $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, every adjacent
pair $\mathbf V^{-1}\mathbf V$ cancels out:

$$
\mathbf{A}^k = \overbrace{(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})\cdots(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})}^{\textrm{$k$ times}} =  \mathbf{V}\overbrace{\boldsymbol{\Lambda}\cdots\boldsymbol{\Lambda}}^{\textrm{$k$ times}}\mathbf{V}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^k \mathbf{V}^{-1}.
$$

Powers of a diagonalizable matrix thus reduce to powers of scalars. Applying
$\mathbf A^k$ to a vector $\mathbf x$, and writing
$\mathbf c=\mathbf V^{-1}\mathbf x$ for the coordinates of $\mathbf x$ in the
eigenbasis (so that $\mathbf x=\sum_i c_i\mathbf v_i$), we obtain

$$
\mathbf A^k\mathbf x=\mathbf V\boldsymbol\Lambda^k\mathbf c
=\sum_{i=1}^n c_i\lambda_i^k\mathbf v_i .
$$

<p align="right">(33.3.4)</p>

<a id="eq_mdl-eig-power-expansion" name="eq_mdl-eig-power-expansion"></a>

Each eigen-coordinate evolves independently as the geometric sequence
$c_i\lambda_i^k$. For the surfer starting on page 1,
$\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$, which
gives the closed-form distribution after any number of clicks $k$:

$$
\mathbf p_k=\mathbf P^k\mathbf p_0
=\frac13\begin{pmatrix}1\\2\end{pmatrix}
+\frac23\Bigl(\frac14\Bigr)^k\begin{pmatrix}1\\-1\end{pmatrix}.
$$

<p align="right">(33.3.5)</p>

<a id="eq_mdl-markov-closed-form" name="eq_mdl-markov-closed-form"></a>

This completely settles the opening question. As $k$ grows, the second term
vanishes and the distribution approaches $\boldsymbol\pi=(1/3,2/3)$: in the
long run, the surfer spends twice as much time on page 2 as on page 1. The
remaining error is $\tfrac23\,4^{-k}$ in each entry and always points along the
eigenvector $(1,-1)$. Every click divides that error by $4$, so after 10 clicks
it has dropped to $6\times10^{-7}$, and after 50 clicks it is below $10^{-30}$.
As a sanity check, setting $k=3$ gives
$(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$, matching
the third iterate we computed at the start.
[Figure: The surfer's distributions $\mathbf p_k$ slide along $x+y=1$ toward…](#fig_mdl-la-markov-iterates) illustrates the geometry: because the
entries of every $\mathbf p_k$ sum to one, the iterates slide along the line
$x+y=1$ toward the point where the eigenvector of $\lambda=1$ intersects it.

![The surfer's distributions $\mathbf p_k$ slide along $x+y=1$ toward $\boldsymbol\pi=(1/3,2/3)$, where the eigenvector $(1,2)$ of $\lambda=1$ meets the line. The error points along the eigenvector $(1,-1)$ of $\lambda=1/4$ and shrinks by a factor of 4 per click.](img/mdl-la-markov-iterates.svg)

<a id="fig_mdl-la-markov-iterates" name="fig_mdl-la-markov-iterates"></a>

Let us verify that fifty matrix multiplications and the two-term
eigen-expansion produce the same $\mathbf p_{50}$, and check the ratio of
consecutive errors.

<a id="mdl-eigendecomposition-diagonalization" name="mdl-eigendecomposition-diagonalization"></a>

```python
p0 = np.array([1.0, 0.0])
c = np.linalg.solve(V, p0)              # coordinates of p0 in the eigenbasis
print('P^50 p0             :', np.linalg.matrix_power(P, 50) @ p0)
print('sum c_i lam_i^50 v_i:', V @ (c * lam ** 50))
pi = np.array([1 / 3, 2 / 3])
errs = np.array([np.abs(np.linalg.matrix_power(P, k) @ p0 - pi).max()
                 for k in range(8)])
print('error ratios:', np.round(errs[1:] / errs[:-1], 4))
```

The two computations agree, and every consecutive error ratio is $0.25$. The
eigenvalue $1$ governs the part of $\mathbf p_0$ that survives, while the
eigenvalue $1/4$ governs the part that dies out.

The same recipe applies to other functions of a diagonalizable matrix. When no
eigenvalue is zero, $\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$:
simply invert each eigenvalue on the diagonal. Similarly, the matrix
exponential $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$,
which solves the linear differential equation $\dot{\mathbf x}=\mathbf A\mathbf x$,
is built by exponentiating each eigenvalue; [Section 38.1](35_chapter_mdl-dynamics.md#sec_mdl-odes-solvers)
develops it in detail.

**Similarity.** The eigendecomposition tells us that $\mathbf P$ and
$\boldsymbol\Lambda$ represent the very same linear map written in two
different bases. In general, two matrices related by
$\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ for some invertible
$\mathbf B$ are called *similar*. The next proposition confirms that changing
basis cannot alter a matrix's eigenvalues. It relies on the multiplicativity of
the determinant from [Section 33.2](#sec_mdl-linear-maps),

$$
\det(\mathbf X\mathbf Y)=\det\mathbf X\,\det\mathbf Y,
$$

which in particular gives $\det(\mathbf B^{-1})=1/\det\mathbf B$ from
$\mathbf B\mathbf B^{-1}=\mathbf I$.

**Proposition (similar matrices share the characteristic polynomial).** *For
every square $\mathbf A$ and every invertible $\mathbf B$,*

$$
\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)=\det(\mathbf A-\lambda\mathbf I).
$$

<p align="right">(33.3.6)</p>

<a id="eq_mdl-similar-charpoly" name="eq_mdl-similar-charpoly"></a>

**Proof.** Rewrite $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$
and factor out $\mathbf B$ and $\mathbf B^{-1}$:
$\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

Similar matrices therefore have the same eigenvalues with the same
multiplicities as roots, and any quantity determined by the characteristic
polynomial is a *similarity invariant*. The two most useful invariants are the
determinant and the trace. For any diagonalizable matrix,

$$
\det(\mathbf{A}) = \det(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \det(\mathbf{V})\det(\boldsymbol{\Lambda})\det(\mathbf{V}^{-1})
  = \det(\boldsymbol{\Lambda})
  = \lambda_1 \lambda_2 \cdots \lambda_n .
$$

<p align="right">(33.3.7)</p>

<a id="eq_mdl-det-eig" name="eq_mdl-det-eig"></a>

Thus the determinant is the product of the eigenvalues: whatever volume
distortion $\mathbf V$ introduces, $\mathbf V^{-1}$ undoes, leaving only the
axis scaling of $\boldsymbol\Lambda$. For the trace, we use its cyclic property
([Tensors and Einstein Summation](#subsec_mdl-einsum)),

$$
\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X),
$$

which holds for any $\mathbf X$ and $\mathbf Y$ whose products are square.
Setting $\mathbf X=\mathbf V$ and
$\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ gives

$$
\operatorname{tr}(\mathbf{A})
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \operatorname{tr}(\boldsymbol{\Lambda}\mathbf{V}^{-1}\mathbf{V})
  = \operatorname{tr}(\boldsymbol{\Lambda})
  = \lambda_1+\cdots+\lambda_n .
$$

<p align="right">(33.3.8)</p>

<a id="eq_mdl-tr-eig" name="eq_mdl-tr-eig"></a>

Thus the trace is the sum of the eigenvalues. On the surfer's matrix we can
check both identities at a glance:
$\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ and
$\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. For any $2\times2$
matrix, these two numbers fix both eigenvalues directly as the roots of
$\lambda^2-(\operatorname{tr})\lambda+\det$.

In fact, both identities hold for *every* square matrix, diagonalizable or not,
provided we count the eigenvalues over $\mathbb C$ with their multiplicities as
roots. By the *fundamental theorem of algebra* (which we take as given), every
degree-$n$ polynomial factors completely over $\mathbb C$:

$$
\det(\mathbf A-\lambda\mathbf I)=\prod_{i=1}^n(\lambda_i-\lambda).
$$

Setting $\lambda=0$ immediately yields $\det\mathbf A=\prod_i\lambda_i$. For
the trace, compare the coefficients of $\lambda^{n-1}$ on both sides. On the
right-hand side the coefficient is $(-1)^{n-1}\sum_i\lambda_i$. On the
left-hand side, only the product of the diagonal entries of
$\mathbf A-\lambda\mathbf I$ reaches degree $n-1$, giving
$(-1)^{n-1}\sum_i a_{ii}$. Hence $\operatorname{tr}\mathbf A=\sum_i\lambda_i$.
Because any non-real eigenvalues of a real matrix come in complex conjugate
pairs, both the sum and the product remain real.

Finally, the rank of a diagonalizable matrix equals its number of nonzero
eigenvalues, counted with multiplicity: multiplying by the invertible matrices
$\mathbf V$ and $\mathbf V^{-1}$ preserves dimensions, so
$\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$.
Exercise [Rank and zero eigenvalues](#ex_mdl-eigendecomposition-rank-zero-eigenvalues) examines what
happens when a matrix is not diagonalizable.

#### Algebraic and Geometric Multiplicity <a id="subsec_mdl-multiplicity" name="subsec_mdl-multiplicity"></a>

The surfer's matrix had two distinct eigenvalues and yielded two linearly
independent eigenvectors. That was no coincidence: distinct eigenvalues always
produce independent eigenvectors.

**Proposition (distinct eigenvalues give independent eigenvectors).**
*Eigenvectors belonging to distinct eigenvalues are linearly independent. In
particular, any $n\times n$ matrix with $n$ distinct eigenvalues is
diagonalizable.*

**Proof.** Suppose, for the sake of contradiction, that some eigenvectors
$\mathbf{v}_1,\ldots,\mathbf{v}_m$ with distinct eigenvalues
$\lambda_1,\ldots,\lambda_m$ are linearly dependent. Among all nontrivial
dependence relations, choose one with the fewest nonzero coefficients,
$\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$, and relabel if needed so that
$c_m\neq0$. Such a relation must have at least two nonzero coefficients, since
$c_m\mathbf{v}_m=\mathbf 0$ alone would force $\mathbf{v}_m=\mathbf 0$. Now
apply $\mathbf{A}$ to the relation and subtract $\lambda_m$ times the original
relation:

$$
\mathbf 0 = \mathbf{A}\!\sum_i c_i\mathbf{v}_i - \lambda_m\!\sum_i c_i\mathbf{v}_i
   = \sum_{i=1}^{m-1} c_i(\lambda_i-\lambda_m)\,\mathbf{v}_i .
$$

The $\mathbf{v}_m$ term drops out, leaving a shorter relation. Yet it is still
nontrivial: any other nonzero coefficient $c_i$ ($i<m$) survives as
$c_i(\lambda_i-\lambda_m)\neq0$ because the eigenvalues are distinct. This
contradicts the minimality of our chosen relation. When $\mathbf A$ has $n$
distinct eigenvalues, its $n$ independent eigenvectors form a basis of
$\mathbb C^n$ (or of $\mathbb R^n$ when all eigenvalues are real), so
$\mathbf{V}$ is invertible. $\blacksquare$

When eigenvalues repeat, we have to keep track of two different counts. The
number of times $\lambda$ appears as a root of the characteristic polynomial is
its *algebraic multiplicity* $a(\lambda)$. The dimension of its eigenspace—the
number of linearly independent eigenvectors it contributes—is its *geometric
multiplicity* $g(\lambda)$.

**Proposition.** *For every eigenvalue $\lambda$ of a square matrix,
$1\le g(\lambda)\le a(\lambda)$.*

**Proof.** Because $\mathbf A-\lambda\mathbf I$ is singular, its null space is
nontrivial, which gives $g\ge1$. For the upper bound, pick a basis
$\mathbf v_1,\ldots,\mathbf v_g$ of the eigenspace, extend it to a basis of
$\mathbb C^n$, and place these basis vectors as the columns of $\mathbf B$.
The first $g$ columns of $\mathbf A\mathbf B$ are simply
$\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$, so in this new basis the matrix
takes a block upper-triangular form:

$$
\mathbf B^{-1}\mathbf A\mathbf B=\begin{pmatrix}\lambda\mathbf I_g&\mathbf X\\\mathbf 0&\mathbf Y\end{pmatrix}.
$$

By [Eq. 33.3.6](#eq_mdl-similar-charpoly), this matrix has the same characteristic
polynomial $p$ as $\mathbf A$. Let us write the polynomial variable as $t$,
since $\lambda$ now stands for our fixed eigenvalue. Subtracting $t\mathbf I$
preserves the block upper-triangular structure, with diagonal blocks
$(\lambda-t)\mathbf I_g$ and $\mathbf Y-t\mathbf I$. Because the determinant
of a block upper-triangular matrix is the product of the determinants of its
diagonal blocks ([The Determinant in General](#subsec_mdl-determinant-general)), we get
$p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$. Thus $(\lambda-t)^g$ divides
the characteristic polynomial, which means $a\ge g$. $\blacksquare$

An eigenvalue can never supply more independent eigenvectors than its
multiplicity as a root, though it can supply fewer. Now pick a basis for each
eigenspace and pool all the chosen vectors together. They are jointly
independent: if a linear combination of them equals zero, group the terms by
eigenvalue; each group is either zero or an eigenvector, and the proposition on
distinct eigenvalues forces every group to vanish. A matrix therefore possesses
at most $\sum_\lambda g(\lambda)$ linearly independent eigenvectors. Over
$\mathbb C$, the algebraic multiplicities sum to $n$ and $g(\lambda)\le a(\lambda)$
for every $\lambda$, which gives a crisp criterion: *the eigenvectors of
$\mathbf A$ span $\mathbb C^n$ if and only if $g(\lambda)=a(\lambda)$ for every
complex eigenvalue $\lambda$*.

For a real matrix to have a basis of *real* eigenvectors, all of its
eigenvalues must also be real. The $90^\circ$ rotation
$\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$
shows why that extra requirement is essential: its eigenvalues $\pm i$ each
satisfy $g=a=1$, so it has a full complex eigenbasis, yet no real eigenvector
at all.

When eigenvalues repeat, diagonalizability can fail altogether. The simplest
counterexample is the *shear* from [Composition](#subsec_mdl-composition):

$$
\mathbf{T} = \begin{pmatrix}
1 & 1 \\
0 & 1
\end{pmatrix}.
$$

<p align="right">(33.3.9)</p>

<a id="eq_mdl-defective-shear" name="eq_mdl-defective-shear"></a>

Its characteristic polynomial is $(1-\lambda)^2$, so $\lambda=1$ has algebraic
multiplicity $2$. Yet $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ becomes
$\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$,
which forces $v_2=0$. The eigenspace is only the line spanned by $(1,0)$, so
the geometric multiplicity is $1$. There is no eigenbasis, and the shear is not
diagonalizable. Any matrix with $g(\lambda)<a(\lambda)$ for some eigenvalue is
called *defective*. [Figure: The defective shear acting on the plane](#fig_mdl-la-defective-shear) makes the shortage
visible: the shear slides every horizontal line sideways in proportion to its
height, leaving the horizontal axis as the sole line through the origin that
keeps its direction. (By contrast, a diagonalizable $2\times2$ matrix with a
repeated eigenvalue $\lambda$ would have to be $\lambda\mathbf I$, which
preserves every direction.)

![The defective shear acting on the plane. Every horizontal line slides to the right by an amount proportional to its height, tilting the grid, while the $x$-axis (green) maps to itself: $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ is the only eigendirection, with $\lambda=1$. The other basis vector picks up a horizontal component, $\mathbf{T}\mathbf{e}_2=(1,1)$, so no second direction is preserved: geometric multiplicity 1 against algebraic multiplicity 2.](img/mdl-la-defective-shear.svg)

<a id="fig_mdl-la-defective-shear" name="fig_mdl-la-defective-shear"></a>

Iterating the shear shows how defectiveness changes the behavior of matrix
powers: $\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$,
so $\mathbf T^k\mathbf e_2=(k,1)$ grows without bound even though the only
eigenvalue is $1$. No pure eigen-expansion can produce that linear factor $k$.
The next subsection explains where it comes from.

#### The Jordan Normal Form <a id="subsec_mdl-jordan" name="subsec_mdl-jordan"></a>

When geometric multiplicity falls short, no eigenbasis exists. What structure
takes its place? For what follows in this book, one consequence matters most: a
defective eigenvalue multiplies $\lambda^k$ by a polynomial in $k$. Over the
complex numbers, every square matrix is similar to a block-diagonal matrix
built from *Jordan blocks*

$$
\mathbf{J}_m(\lambda) =
\begin{pmatrix}
\lambda & 1      &        &        \\
        & \lambda& \ddots &        \\
        &        & \ddots & 1      \\
        &        &        & \lambda
\end{pmatrix},
$$

which are $m\times m$ blocks carrying a single eigenvalue $\lambda$ down the
diagonal and $1$s on the superdiagonal immediately above it. This
factorization is the *Jordan normal form* (Horn & Johnson, 2012), which we
use without proof. By [Eq. 33.3.6](#eq_mdl-similar-charpoly), it has the same
eigenvalues as the original matrix.

Each Jordan block supplies exactly one eigenvector, namely its first basis
vector. The geometric multiplicity of $\lambda$ is therefore the number of
blocks carrying $\lambda$, while its algebraic multiplicity is the sum of
their sizes. In particular, a matrix is diagonalizable if and only if every
Jordan block has size $1\times1$. The shear $\mathbf T$ of
[Eq. 33.3.9](#eq_mdl-defective-shear) is the single block $\mathbf{J}_2(1)$.

Under repeated application, a Jordan block does more than simply scale. Write
$\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$, where $\mathbf{N}$ has
$1$s just above the diagonal and zeros everywhere else. Geometrically,
$\mathbf N$ acts as a shift, sending each basis vector to the previous one, so
$\mathbf N^m=\mathbf 0$ (any matrix with a vanishing power is called
*nilpotent*). Because $\mathbf{I}$ and $\mathbf{N}$ commute, we can expand
powers with the binomial theorem. For $m=2$, every term beyond the first two
contains $\mathbf{N}^2=\mathbf 0$, leaving

$$
\mathbf{J}_2(\lambda)^k = (\lambda\mathbf{I}+\mathbf{N})^k
  = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}.
$$

In the long run, the eigenvalue still decides between growth and decay, but it
is now multiplied by a polynomial in $k$ (of degree $m-1$ for an $m\times m$
block). When $|\lambda|=1$, as in the shear, the iterates drift linearly. When
$|\lambda|$ is slightly below $1$, something more surprising happens: the
upper-right entry $k\lambda^{k-1}$ initially grows, peaks near
$k\approx-1/\log|\lambda|$, and only then decays toward zero. For
$\lambda=0.99$ this puts the peak near $k\approx100$, where the entry reaches
$100\cdot0.99^{99}\approx37$. Let us check this prediction numerically.

<a id="mdl-eigendecomposition-jordan-power" name="mdl-eigendecomposition-jordan-power"></a>

```python
J = np.array([[0.99, 1.], [0., 0.99]])   # the Jordan block J_2(0.99)
for k in [1, 50, 100, 200, 800]:
    Jk = np.linalg.matrix_power(J, k)
    pred = k * 0.99 ** (k - 1)   # predicted corner entry, k * lambda^(k-1)
    print(f'k = {k:3d}   ||J^k|| = {np.linalg.norm(Jk, 2):8.3f}   '
          f'k * 0.99^(k-1) = {pred:8.3f}')
```

Every eigenvalue of $\mathbf{J}$ is $0.99$, yet the norm of its powers climbs
to about $37$ at $k=100$ and is still $27$ at $k=200$ before the exponential
factor $0.99^k$ finally takes over. Eigenvalues alone do not warn us about this
transient growth, a phenomenon we revisit in
[Transient Growth](#subsec_mdl-transient-growth).

Jordan blocks represent one way a real matrix can lack a real eigenbasis: it
simply has too few eigenvectors. The second way is quite different in nature.
A real matrix can lack any real eigenvector in a plane because it *rotates*
that plane.

#### Complex Eigenvalues <a id="subsec_mdl-complex-rotation" name="subsec_mdl-complex-rotation"></a>

Consider the planar rotation by an angle $\theta$
([Orthogonal Matrices](#subsec_mdl-orthogonal-matrices)),

$$
\mathbf{R}_\theta = \begin{pmatrix}\cos\theta & -\sin\theta\\
                            \sin\theta & \phantom{-}\cos\theta\end{pmatrix}.
$$

Whenever $\theta$ is not a multiple of $\pi$, $\mathbf{R}_\theta$ turns every
nonzero real vector, leaving no real eigenvector. Its characteristic polynomial
$\lambda^2-2\cos\theta\,\lambda+1$ has the complex conjugate roots
$\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$. Here the modulus
$|\lambda|=1$ reflects that $\mathbf{R}_\theta$ preserves lengths, while the
argument $\pm\theta$ records the rotation angle.

Now look at the chapter's running $2\times2$ matrix, which shows no obvious
rotation in its entries:

$$
\mathbf A=\begin{pmatrix}1&2\\-1&3\end{pmatrix},
\qquad \operatorname{tr}\mathbf A=4,\quad \det\mathbf A=5 .
$$

Its characteristic polynomial is $\lambda^2-4\lambda+5$, whose roots are
$\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ with
$\theta=\arctan\tfrac12\approx26.6^\circ$. To find an eigenvector for $2+i$,
read off the second row of $\mathbf A-(2+i)\mathbf I$, which gives
$-w_1+(1-i)w_2=0$. Setting $w_2=1$ yields

$$
\mathbf w=\begin{pmatrix}1-i\\1\end{pmatrix}
=\underbrace{\begin{pmatrix}1\\1\end{pmatrix}}_{\mathbf u}
+i\underbrace{\begin{pmatrix}-1\\0\end{pmatrix}}_{\mathbf v}.
$$

Where is the rotation hiding? Take any real matrix $\mathbf{A}$ with a complex
eigenpair $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$, where $\lambda=a+ib$ and
$b\neq0$, and separate the eigenvector into its real and imaginary parts,
$\mathbf{w}=\mathbf{u}+i\mathbf{v}$. Expanding
$\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ and
equating real and imaginary parts gives

$$
\mathbf{A}\mathbf{u} = a\mathbf{u} - b\mathbf{v},
\qquad
\mathbf{A}\mathbf{v} = b\mathbf{u} + a\mathbf{v}.
$$

Both images stay inside $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$, so
this subspace is invariant under $\mathbf{A}$. Moreover, it is a genuine
two-dimensional plane. If $\mathbf u$ and $\mathbf v$ were linearly dependent,
their span would be a single line (not zero, because $\mathbf w\neq\mathbf 0$)
mapped into itself, on which $\mathbf A$ would act by multiplying by some real
scalar $\mu$. That would force $\mathbf A\mathbf w=\mu\mathbf w$, making
$\lambda=\mu$ real and contradicting $b\neq0$. Placing $\mathbf{v}$ and
$\mathbf{u}$ as the columns of $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ turns
the two identities into
$\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$,
or equivalently,

$$
\mathbf{B}^{-1}\mathbf{A}\mathbf{B}
= \begin{pmatrix} a & -b\\ b & \phantom{-}a \end{pmatrix}
= \underbrace{\sqrt{a^2+b^2}}_{r}\,
  \begin{pmatrix} \cos\theta & -\sin\theta\\ \sin\theta & \phantom{-}\cos\theta \end{pmatrix},
\qquad \theta=\arg(a+ib).
$$

<p align="right">(33.3.10)</p>

<a id="eq_mdl-rotation-scaling-block" name="eq_mdl-rotation-scaling-block"></a>

In the basis $(\mathbf v,\mathbf u)$ of its invariant plane, $\mathbf{A}$ acts
as a rotation--scaling block $r\mathbf R_\theta$: it scales by the modulus $r$
and rotates by the argument $\theta$. Because the derivation used only
$\mathbf A\mathbf w=\lambda\mathbf w$, this block is independent of how
$\mathbf w$ is scaled or rotated in phase. The connection also works in
reverse: if we identify $(x,y)\in\mathbb{R}^2$ with the complex number
$x+iy$, then the block maps $(x,y)$ to $(ax-by,\,bx+ay)$, which is simply
complex multiplication by $a+ib$.

For our running matrix $\mathbf A$, we have
$\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ and
$\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$,
which scales by $\sqrt5$ and rotates by $26.6^\circ$. One might expect every
step to lengthen a vector by the factor $\sqrt5\approx2.24$. Let us compute
the block from the eigenvector returned by `eig` and track the actual lengths
of the iterates $\mathbf A^k(1,0)$.

<a id="mdl-eigendecomposition-complex-eigenvalues-are-rotations-1" name="mdl-eigendecomposition-complex-eigenvalues-are-rotations-1"></a>

```python
A = np.array([[1., 2.], [-1., 3.]])
lam, V = np.linalg.eig(A)
j = np.argmax(lam.imag)                  # the eigenvalue a + ib with b > 0
r, theta = np.abs(lam[j]), np.angle(lam[j])
u, v = V[:, j].real, V[:, j].imag
B = np.column_stack([v, u])              # basis (v, u) of the invariant plane
print(f'lambda = {lam[j]:.4f}   r = {r:.4f}   theta = {theta:.4f}')
print('B^-1 A B =\n', np.round(np.linalg.inv(B) @ A @ B, 4))
xs = [np.array([1., 0.])]
for _ in range(8):
    xs.append(A @ xs[-1])
norms = np.linalg.norm(xs, axis=1)
print('norm ratios:', np.round(norms[1:] / norms[:-1], 2))
x20 = np.linalg.matrix_power(A, 20) @ np.array([1., 0.])
print(f'average rate ||A^20 x||^(1/20) = {np.linalg.norm(x20) ** (1 / 20):.3f}')
```

Regardless of which eigenvector `eig` chooses, the resulting block is
$\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$. Yet the vector
lengths do *not* grow by a steady factor of $2.24$ at each step. Along the
trajectory $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$, the per-step
norm ratios swing between roughly $1.4$ and $3.5$. The reason is that the
scaling is uniform only in the coordinates $(\mathbf v,\mathbf u)$, which are
not orthonormal. Back in standard coordinates, the iterates spiral outward
along stretched ellipses, completing a full turn roughly every
$2\pi/\theta\approx13.6$ steps. Only the long-run geometric average
$\|\mathbf A^k\mathbf x\|^{1/k}$ settles at $\sqrt5$ (reaching $2.25$ by
$k=20$). The motion is a rigid rotation and uniform scaling in standard
coordinates only when the matrix is *normal*, a property we define in
[Normal Matrices](#subsec_mdl-normal-matrices).

Up to a real change of basis, every real square matrix is built from the three
elementary behaviors we have now uncovered, alone or in combination: stretching
along a line, shearing within a Jordan block, and rotating with scaling in a
plane. This decomposition is known as the *real Jordan form*
(Horn & Johnson, 2012).

### Symmetric Matrices and Quadratic Forms <a id="symmetric-matrices-and-quadratic-forms" name="symmetric-matrices-and-quadratic-forms"></a>

#### The Spectral Theorem <a id="subsec_mdl-spectral-theorem" name="subsec_mdl-spectral-theorem"></a>

Which matrices guarantee a real, orthonormal eigenbasis? Symmetry eliminates
both obstacles we just encountered: it rules out complex eigenvalues as well as
shortages of eigenvectors. The symmetric matrix $\mathbf S$ from
[Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra) shows what happens. Its unit eigenvectors
$(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$ are perpendicular, giving

$$
\mathbf S=\begin{pmatrix}2&1\\1&2\end{pmatrix}
=\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V}
\begin{pmatrix}3&0\\0&1\end{pmatrix}
\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V^\top}.
$$

Because the eigenvector matrix $\mathbf V$ is orthogonal
($\mathbf V^\top\mathbf V=\mathbf I$), its inverse is simply its transpose. The
spectral theorem guarantees that this holds for *every* real symmetric matrix.
It is the central theorem of this chapter: positive definiteness, the Rayleigh
quotient, and all of [Section 33.5](#sec_mdl-svd-low-rank) rest on it.

**Theorem (spectral theorem).** *Every real symmetric matrix $\mathbf{A}$ has
real eigenvalues and an orthonormal basis of real eigenvectors. Equivalently,*

$$
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top ,
$$

<p align="right">(33.3.11)</p>

<a id="eq_mdl-spectral" name="eq_mdl-spectral"></a>

*where $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$
is real and $\mathbf{V}$ is orthogonal.*

We prove this in three steps: first, every eigenvalue is real; second,
eigenvectors for distinct eigenvalues are orthogonal; third, a full orthonormal
eigenbasis always exists. For complex vectors we use the Hermitian inner
product $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$, where
$\mathbf x^*$ is the conjugate transpose (which reduces to the ordinary dot
product on real vectors). The only external fact we borrow is that the
characteristic polynomial has at least one complex root (the fundamental
theorem of algebra), ensuring that at least one eigenpair exists over
$\mathbb{C}$. Parts (i) and (ii) take only two lines each; the real work is in
part (iii).

**Proof, part (i): the eigenvalues are real.** Suppose
$\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ with $\mathbf{v}\neq\mathbf 0$,
allowing complex entries for the moment. Because $\mathbf{A}$ is real and
symmetric, $\mathbf A^*=\mathbf A^\top=\mathbf A$, and therefore

$$
\lambda\,\mathbf{v}^*\mathbf{v}
   = \mathbf{v}^*\mathbf{A}\mathbf{v}
   = (\mathbf{A}\mathbf{v})^*\mathbf{v}
   = \bar\lambda\,\mathbf{v}^*\mathbf{v}.
$$

Since $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$, we can divide both sides by
it to obtain $\lambda=\bar\lambda$: the eigenvalue must be real. Its
eigenvector can then be chosen real as well, because it solves the real
homogeneous system $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$.
$\blacksquare$

**Proof, part (ii): eigenvectors of distinct eigenvalues are orthogonal.** Let
$\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ and
$\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ with $\lambda\neq\mu$, where both
eigenvalues and both eigenvectors are real by part (i). Using
$\mathbf{A}=\mathbf{A}^\top$ to move $\mathbf{A}$ across the inner product,

$$
\lambda\langle\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{A}\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{u},\mathbf{A}\mathbf{v}\rangle
  = \mu\langle\mathbf{u},\mathbf{v}\rangle.
$$

Thus $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$. Because
$\lambda\neq\mu$, we must have $\langle\mathbf{u},\mathbf{v}\rangle=0$.
$\blacksquare$

**Proof, part (iii): an orthonormal eigenbasis.** We argue by induction on $n$;
for $n=1$ the claim is immediate. For $n>1$, part (i) supplies a real
eigenpair $(\lambda_1,\mathbf{v}_1)$ with $\|\mathbf{v}_1\|=1$. Consider the
$(n-1)$-dimensional orthogonal complement $U=\mathbf{v}_1^{\perp}$. Symmetry
ensures that $\mathbf{A}$ maps $U$ back into itself: for any $\mathbf{x}\in U$,

$$
\langle\mathbf{A}\mathbf{x},\mathbf{v}_1\rangle
  = \langle\mathbf{x},\mathbf{A}\mathbf{v}_1\rangle
  = \lambda_1\langle\mathbf{x},\mathbf{v}_1\rangle = 0 .
$$

Choose an orthonormal basis of $U$ and assemble its vectors as the columns of
$\mathbf Q\in\mathbb R^{n\times(n-1)}$. Because every column of
$\mathbf A\mathbf Q$ lies in $U$, we can write
$\mathbf A\mathbf Q=\mathbf Q\mathbf C$ where
$\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ represents $\mathbf A$ restricted
to $U$. Notice that $\mathbf C$ is symmetric,
$\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$, and has size
$(n-1)\times(n-1)$. By the inductive hypothesis,
$\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ for an orthogonal
matrix $\mathbf V'$. Now look at the columns of $\mathbf Q\mathbf V'$: they
are orthonormal because
$(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$;
they lie in $U$, so they are orthogonal to $\mathbf v_1$; and they are
eigenvectors of $\mathbf A$, because
$\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$.
Appending them to $\mathbf v_1$ gives the orthogonal matrix
$\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$ satisfying
$\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$. $\blacksquare$

Geometrically, [Eq. 33.3.11](#eq_mdl-spectral) breaks any symmetric linear map into
three clean actions. First, $\mathbf V^\top$ aligns the orthonormal
eigenvectors with the coordinate axes—a pure rotation, possibly combined with
a reflection (for $\mathbf S$ above, $\det\mathbf V=-1$). Next,
$\boldsymbol\Lambda$ stretches each coordinate axis by its eigenvalue. Finally,
$\mathbf V$ turns the axes back. This proves what the left panel of
[Figure: The unit circle (dashed) and its image (blue)](#fig_mdl-la-eig-ellipse) illustrated for $\mathbf S$, now for every
symmetric matrix.

Every matrix $\mathbf A$, rectangular or square, produces a symmetric matrix
$\mathbf A^\top\mathbf A$. Its quadratic form
$\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ can
never be negative—a property that we name, test, and exploit next.

#### Positive Definiteness <a id="subsec_mdl-psd" name="subsec_mdl-psd"></a>

Can the quadratic form $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ever turn
negative? This single question decides whether a critical point of a loss
surface is a minimum, whether a matrix is a valid covariance, and whether a
least-squares problem has a unique solution. A symmetric matrix $\mathbf{A}$
is *positive semidefinite* (PSD), written $\mathbf{A}\succeq0$, if

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0 \quad\textrm{for all } \mathbf{x},
$$

and *positive definite* (PD), written $\mathbf{A}\succ0$, if the inequality
is strict for every nonzero $\mathbf{x}$. For instance,
$\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$
is strictly positive whenever $\mathbf x\neq\mathbf 0$, so $\mathbf S\succ0$,
whereas $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ is
neither PD nor PSD because $\mathbf e_2$ gives $-1$. Completing the square by
hand quickly becomes impractical in higher dimensions, but the eigenvalues
settle the question cleanly for any symmetric matrix.

**Proposition (definiteness from eigenvalues).** *For symmetric $\mathbf{A}$,*

$$
\mathbf{A}\succeq0 \iff \lambda_i\ge0\ \textrm{for all } i,
\qquad
\mathbf{A}\succ0 \iff \lambda_i>0\ \textrm{for all } i .
$$

**Proof.** Apply the spectral theorem to write
$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$, and switch to
eigenvector coordinates $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$—an orthogonal
change of basis that preserves lengths. Then

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x}
  = \mathbf{x}^\top\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top\mathbf{x}
  = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y}
  = \sum_{i=1}^{n}\lambda_i\,y_i^2
  = \sum_{i=1}^{n}\lambda_i\,(\mathbf{v}_i^\top\mathbf{x})^2 .
$$

<p align="right">(33.3.12)</p>

<a id="eq_mdl-quadform" name="eq_mdl-quadform"></a>

In eigenvector coordinates, the quadratic form is simply a weighted sum of
squares whose weights are the eigenvalues. If every $\lambda_i\ge0$, this sum
is clearly non-negative. Conversely, plugging in $\mathbf{x}=\mathbf{v}_j$
gives $\mathbf y=\mathbf e_j$ and
$\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$, forcing $\lambda_j\ge0$.
The positive definite case follows by the same argument with strict
inequalities, since $\mathbf y\neq\mathbf 0$ whenever $\mathbf x\neq\mathbf 0$.
$\blacksquare$

Let us check [Eq. 33.3.12](#eq_mdl-quadform) on $\mathbf S$ with $\mathbf x=\mathbf e_1$:
the eigen-coordinates are $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$,
and the weighted sum gives $3\cdot\tfrac12+1\cdot\tfrac12=2$, matching
$\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$. Three consequences account for
most appearances of positive definiteness in deep learning:

* **PD implies invertible.** If $\mathbf{A}\succ0$ and
  $\mathbf{A}\mathbf{x}=\mathbf 0$, then
  $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$, which forces $\mathbf{x}=\mathbf 0$.
* **Gram and covariance matrices are PSD.** For any matrix $\mathbf{X}$,
  $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$,
  so $\mathbf X^\top\mathbf X\succeq0$. It is strictly PD if and only if
  $\mathbf{X}$ has full column rank (so that $\mathbf{X}\mathbf{x}=\mathbf 0$
  implies $\mathbf{x}=\mathbf 0$). Because the sample covariance of centered
  data is a Gram matrix divided by the number of samples, it is always PSD.
* **A PD Hessian guarantees a strict local minimum.** Suppose $f$ is twice
  continuously differentiable with $\nabla f(\mathbf x^*)=\mathbf 0$, and its
  Hessian $\nabla^2 f(\mathbf x^*)$ (the symmetric matrix of second partial
  derivatives) is PD. For any small step $\boldsymbol\delta$, the second-order
  Taylor expansion ([The Second-Order Taylor Approximation](31_chapter_mdl-calculus.md#subsec_mdl-second-order-taylor)) reads
  $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$.
  By [Eq. 33.3.12](#eq_mdl-quadform), the quadratic term is at least
  $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$, so $\mathbf x^*$ is a
  strict local minimum. Note that this condition is sufficient rather than
  necessary: $f(x)=x^4$ has a strict minimum at $0$ even though its second
  derivative there is $0$.

Positive definiteness also admits a fast algorithmic test, the *Cholesky
factorization*: $\mathbf{A}\succ0$ if and only if
$\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ for a lower-triangular matrix
$\mathbf{L}$ with positive diagonal entries. One direction is immediate: such
an $\mathbf{L}$ is invertible, so
$\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ for
every nonzero $\mathbf{x}$. Attempting a Cholesky factorization is the standard
numerical way to test positive definiteness, and it is considerably cheaper
than computing all eigenvalues. As a bonus, the same factor $\mathbf{L}$
transforms independent standard Gaussian samples $\mathbf z$ into samples
$\mathbf L\mathbf z$ with covariance $\mathbf L\mathbf L^\top=\mathbf A$.

Geometrically, the signs of the eigenvalues govern the shape of the surface
$z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ([Figure: The quadratic-form surface $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$…](#fig_mdl-la-psd)): a bowl when
all eigenvalues are positive, a trough that is flat along any zero-eigenvalue
direction, and a saddle when signs are mixed.

![The quadratic-form surface $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ for three diagonal matrices takes its shape from the eigenvalue signs: a bowl when all $\lambda_i>0$ (positive definite), a trough when one $\lambda_i=0$ (positive semidefinite), and a saddle for mixed signs (indefinite).](img/mdl-la-psd.svg)

<a id="fig_mdl-la-psd" name="fig_mdl-la-psd"></a>

We can see the rank condition for Gram matrices directly in their eigenvalues.
Below we compare a tall matrix $\mathbf{X}$ with independent columns, whose
$\mathbf X^\top\mathbf X$ should be PD, against one whose second column is twice
the first, which should yield a PSD matrix with a zero eigenvalue.

<a id="eigendecomposition-psd-gram" name="eigendecomposition-psd-gram"></a>

```python
X_full = np.array([[1., 0.], [1., 1.], [0., 1.], [2., 1.]])  # rank 2
X_dep = np.array([[1., 2.], [1., 2.], [0., 0.], [2., 4.]])   # col 2 = 2*col 1
for X, name in [(X_full, 'full column rank'), (X_dep, 'dependent columns')]:
    eigvals = np.linalg.eigvalsh(X.T @ X).round(4)
    eigvals[np.abs(eigvals) < 1e-9] = 0.0  # clean up tiny round-off / -0.0
    print(f'{name}: eigenvalues of X^T X = {eigvals}')
```

Both eigenvalues are strictly positive in the full-rank case. In the dependent
case, one drops to zero: the quadratic form vanishes along $(2,-1)$, the very
direction that $\mathbf X$ maps to zero.

#### The Rayleigh Quotient <a id="subsec_mdl-rayleigh" name="subsec_mdl-rayleigh"></a>

Identity [Eq. 33.3.12](#eq_mdl-quadform) does more than test signs: it turns the
largest and smallest eigenvalues into the solutions of optimization problems.
For a symmetric matrix $\mathbf{A}$, define the *Rayleigh quotient*

$$
R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}},
\qquad \mathbf{x}\neq\mathbf 0 .
$$

This measures the quadratic form per unit squared length, and whenever
$\mathbf{x}$ is an eigenvector, $R(\mathbf{x})$ equals its eigenvalue.
Throughout this subsection we order the eigenvalues by their signed values,
$\lambda_1\ge\cdots\ge\lambda_n$, rather than by magnitude.

**Proposition (Rayleigh).** *For symmetric $\mathbf{A}$ with eigenvalues
$\lambda_1\ge\cdots\ge\lambda_n$,*

$$
\lambda_1 = \max_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
\qquad
\lambda_n = \min_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
$$

*with the maximum and minimum attained at the corresponding eigenvectors.*

**Proof.** Rescaling $\mathbf{x}$ leaves $R(\mathbf{x})$ unchanged, so we may
restrict attention to unit vectors. Setting $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$
preserves the norm ($\|\mathbf y\|=\|\mathbf x\|=1$) and turns
[Eq. 33.3.12](#eq_mdl-quadform) into $R(\mathbf x)=\sum_i\lambda_i y_i^2$. This is a
weighted average of the eigenvalues with non-negative weights $y_i^2$ summing
to $1$. Every average lies between its smallest and largest values, so
$\lambda_n\le R(\mathbf x)\le\lambda_1$. Putting all the weight onto a single
coordinate, at $\mathbf x=\mathbf v_1$ or $\mathbf x=\mathbf v_n$, attains the
two bounds. $\blacksquare$

For our running symmetric matrix $\mathbf S$, this tells us that $R(\mathbf x)$
ranges over $[1,3]$, peaking along the eigenvector at $45^\circ$ and reaching
its minimum along the eigenvector at $135^\circ$. Every intermediate direction
blends the eigenvalues $1$ and $3$ in proportion to its squared
eigen-coordinates.

Maximizing over subspaces recovers all intermediate eigenvalues as well: the
*Courant--Fischer theorem* states that
$\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$,
the highest guaranteed Rayleigh quotient across all $j$-dimensional subspaces
$U$ (Exercise [Accuracy of computed eigenvalues](#ex_mdl-eigendecomposition-computed-eigenvalue-accuracy)d
guides you through the proof).

Two applications of the extreme eigenvalues recur throughout this book. First,
for any matrix $\mathbf A$, the largest Rayleigh quotient of
$\mathbf A^\top\mathbf A$ is
$\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, the
square of the largest factor by which $\mathbf A$ can stretch a vector.
Second, consider gradient descent on a convex quadratic
$f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ with
$\mathbf A\succ0$, whose update is
$\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$. By
[Eq. 33.3.4](#eq_mdl-eig-power-expansion), each eigen-coordinate is multiplied by
$1-\eta\lambda_i$ at every step, so the iteration converges from every starting
point if and only if $|1-\eta\lambda_i|<1$ for all $i$—that is,
$0<\eta<2/\lambda_{\max}$. The largest eigenvalue thus caps the step size (it
is the smoothness constant $L$ of [Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization)),
and for step sizes $\eta\le1/\lambda_{\max}$ the smallest eigenvalue dictates
the slowest contraction rate, $1-\eta\lambda_{\min}$. Their ratio
$\lambda_{\max}/\lambda_{\min}$ is the condition number of $\mathbf A$, which
[The Condition Number](#subsec_mdl-condition-number) generalizes to arbitrary matrices.

#### Sample Covariance and the Marchenko--Pastur Law <a id="subsec_mdl-sample-covariance-mp" name="subsec_mdl-sample-covariance-mp"></a>

When we look for structure in high-dimensional data, we inspect the largest
eigenvalues of the sample covariance matrix. To judge which eigenvalues are
truly large, however, we first need a baseline: what do the eigenvalues
look like when the data contain no structure at all? Suppose we draw $n$
samples of pure noise in $d$ dimensions, with independent coordinates of mean
$0$ and variance $1$ (so the true covariance is $\mathbf I$), and stack them as
the rows of $\mathbf X\in\mathbb R^{n\times d}$. Do the eigenvalues of the
sample covariance $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ cluster near $1$?
For any unit vector $\mathbf w$, the Rayleigh quotient
$\mathbf w^\top\mathbf C\mathbf w$ is the sample variance of the data projected
onto $\mathbf w$. The extreme eigenvalues of $\mathbf C$ are therefore the
sample variances along the most and least variable directions—the very
quantities that principal component analysis interprets as structure
([Principal Component Analysis](#subsec_mdl-pca)).

Surprisingly, they do *not* cluster near $1$. Let $d,n\to\infty$ while holding
the *aspect ratio* $c=d/n\le1$ fixed. Then the histogram of eigenvalues of
$\mathbf C$ converges to a deterministic density supported on the interval

$$
\bigl[(1-\sqrt c)^2,\ (1+\sqrt c)^2\bigr],
$$

known as the *Marchenko--Pastur bulk* (Marchenko & Pastur, 1967), and
provided the noise has a finite fourth moment, the extreme eigenvalues converge
right to its edges. When $c>1$, the matrix $\mathbf C$ has rank at most $n<d$,
so at least $d-n$ eigenvalues are identically zero in addition to the bulk. Even
with four samples per dimension ($c=1/4$), pure-noise eigenvalues spread all
the way across $[0.25,2.25]$: the sample variance along the loudest random
direction is more than double the true variance, while along the quietest it is
only a quarter. At $n=4000$ and $d=1000$, this asymptotic limit is already
strikingly accurate. Let us test it.

<a id="mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law" name="mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law"></a>

```python
n, d = 4000, 1000                       # aspect ratio c = d / n = 1/4
X = np.random.randn(n, d)               # pure noise: true covariance I
ev = np.linalg.eigvalsh(X.T @ X / n)
c = d / n
print(f'eigenvalues of C: min {ev.min():.3f}, max {ev.max():.3f}')
print(f'Marchenko-Pastur edges: {(1 - c ** 0.5) ** 2:.3f}, '
      f'{(1 + c ** 0.5) ** 2:.3f}')
```

On every run, the smallest and largest eigenvalues land within a few
hundredths of the predicted edges $0.25$ and $2.25$. Any eigenvalue falling
inside this bulk is indistinguishable from pure noise; only an eigenvalue
clearly above the upper edge provides evidence of genuine structure. Exercise
[Spikes above the bulk](#ex_mdl-eigendecomposition-spiked-covariance) explores how strong a
signal must be before its eigenvalue escapes the bulk.

Throughout this section we took two things for granted: that we can actually
compute the eigenvalues of a matrix, and that those eigenvalues tell us what
its powers do after a handful of steps just as well as after many. For large
matrices and for matrices far from symmetric, neither assumption is safe.
[Section 33.4](#sec_mdl-spectra-in-practice) takes up both.

### Summary <a id="summary-3" name="summary-3"></a>

In eigenvector coordinates, a diagonalizable matrix acts as a list of scalars,
$\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$, explaining repeated
application in Markov chains, deep linear networks, and gradient descent on
quadratics. A full eigenbasis exists over $\mathbb C$ if and only if every
eigenvalue's geometric multiplicity matches its algebraic multiplicity;
otherwise Jordan blocks introduce polynomial factors in $k$ that can cause
transient growth, while complex conjugate pairs correspond to rotation and
scaling in an invariant plane. Real symmetric matrices avoid both pitfalls:
they always have real eigenvalues and an orthonormal eigenbasis. Their
quadratic forms become weighted sums of squares, so eigenvalue signs determine
positive definiteness and the extreme eigenvalues are the extremes of the
Rayleigh quotient. Finally, the eigenvalues of a pure-noise sample covariance
spread across the Marchenko--Pastur interval, meaning that only eigenvalues
above the upper bulk edge signal real structure.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_mdl-eigendecomposition-trace-determinant" name="ex_mdl-eigendecomposition-trace-determinant"></a>**Trace, determinant, and definiteness.** The identities
   [Eq. 33.3.7](#eq_mdl-det-eig) and [Eq. 33.3.8](#eq_mdl-tr-eig) fix both eigenvalues of
   a $2\times2$ matrix through their sum and product.
    1. Find the eigenvalues of
       $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ from its
       trace and determinant alone, without forming the characteristic
       polynomial. Then find its eigenvectors. Do the same for the surfer's
       matrix $\mathbf P$, whose trace is $5/4$ and determinant $1/4$.
    1. Show that a symmetric $2\times2$ matrix is positive definite if and
       only if its trace and its determinant are both positive. Which sign
       conditions on trace and determinant characterize positive
       semidefiniteness?
    1. Each of the matrices
       $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$,
       $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$, and
       $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ is the
       Hessian of the quadratic $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$
       at its critical point $\mathbf{0}$. Use (b) to decide for each $f$
       whether the origin is a strict minimum, a minimum that is not strict,
       or a saddle point. For the saddle point, give a direction along which
       $f$ decreases.
    1. Show that the Cholesky factor $\mathbf{L}$ of
       $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ has the
       diagonal entries $\sqrt a$ and $\sqrt{(ac-b^2)/a}$. Why do the
       conditions under which a factor with positive diagonal exists coincide
       with the test of (b)?

1. <a id="ex_mdl-eigendecomposition-rank-zero-eigenvalues" name="ex_mdl-eigendecomposition-rank-zero-eigenvalues"></a>**Rank and zero eigenvalues.** The section shows that the rank of a
   diagonalizable matrix equals the number of its nonzero eigenvalues,
   counted with multiplicity.
    1. Find the rank and the eigenvalues of
       $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$.
       Which step of the argument for diagonalizable matrices fails for
       $\mathbf{N}$?
    1. Let $g_0$ be the geometric multiplicity of the eigenvalue $0$ of an
       $n\times n$ matrix $\mathbf{A}$, with $g_0=0$ when $0$ is not an
       eigenvalue. Show that $\operatorname{rank}\mathbf{A}=n-g_0$ for every
       square matrix. Conclude that the rank is at least the number of nonzero
       eigenvalues counted with algebraic multiplicity, with equality if and
       only if the eigenvalue $0$ is not defective.
    1. The *singular values* of a matrix are
       $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, the square roots
       of the eigenvalues of the PSD matrix $\mathbf A^\top\mathbf A$. Find the
       singular values of $\mathbf{N}$ and of the Jordan block
       $\mathbf{J}_m(0)$ of [The Jordan Normal Form](#subsec_mdl-jordan). Compare the number of
       nonzero singular values with the rank and with the number of nonzero
       eigenvalues.

1. <a id="ex_mdl-eigendecomposition-centering-matrix" name="ex_mdl-eigendecomposition-centering-matrix"></a>**The centering matrix.** Let $\mathbf{1}\in\mathbb{R}^n$ be the all-ones
   vector and $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$.
    1. Show that $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ is positive
       semidefinite by writing
       $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ as a
       sum of squares of the differences $x_i-x_j$. Then find all eigenvalues
       of $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ and their eigenvectors.
    1. Show that $\mathbf{H}$ is symmetric with $\mathbf{H}^2=\mathbf{H}$, and
       deduce its eigenvalues and its rank from (a).
    1. Let the rows of $\mathbf{X}\in\mathbb{R}^{n\times d}$ be $n$ samples.
       Subtracting the sample mean from every row gives $\mathbf{H}\mathbf{X}$,
       so that the sample covariance is
       $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$.
       Show that $\mathbf{C}\succeq0$ and
       $\operatorname{rank}\mathbf{C}\le n-1$. How many zero
       eigenvalues does the sample covariance of $512$-dimensional embeddings
       computed from a minibatch of $256$ examples have at least? This is the
       case $c=d/n>1$ of [Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp). Which
       operations on $\mathbf{C}$ does it rule out?

   *Adapted from Gilbert Strang,
   [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf),
   Problems for Lecture 13, Problem 4.*

1. <a id="ex_mdl-eigendecomposition-computed-eigenvalue-accuracy" name="ex_mdl-eigendecomposition-computed-eigenvalue-accuracy"></a>[code] **Accuracy of computed eigenvalues.** ● The algorithm behind
   `np.linalg.eigvals` is backward stable: it returns the exact eigenvalues of
   a matrix $\mathbf{A}+\mathbf{E}$ with $\|\mathbf{E}\|_2$ of the order of
   $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$, where
   $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ in double precision
   (Golub & Van-Loan, 1996). A small perturbation can move a defective
   eigenvalue by a fractional power of $\varepsilon$.
    1. Let $\mathbf{e}_1,\ldots,\mathbf{e}_m$ be the standard basis vectors.
       Show that $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$,
       which places $\varepsilon$ in the lower-left corner of the Jordan
       block, has the eigenvalues $\lambda+\varepsilon^{1/m}\omega$, where
       $\omega$ ranges over the $m$-th roots of unity.
    1. For $m=1,\ldots,4$, form $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$ with
       an orthogonal $\mathbf{Q}$ taken from the QR factorization of a
       Gaussian matrix, and record the median over $20$ draws of
       $\max_i|\hat\lambda_i-2|$ for the computed eigenvalues
       $\hat\lambda_i$. Compare with $\epsilon_{\textrm{mach}}^{1/m}$. Repeat
       with the symmetric matrix $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$.
    1. Let $\mathbf{A}$ and $\mathbf{E}$ be symmetric. Use the Rayleigh
       proposition of [The Rayleigh Quotient](#subsec_mdl-rayleigh) to show that
       $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$
       and
       $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$.
       How does this explain the symmetric result of (b)?
    1. Prove the Courant--Fischer theorem
       $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$
       for symmetric $\mathbf A$ with $\lambda_1\ge\cdots\ge\lambda_n$. For the
       upper bound, intersect $U$ with
       $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$, which has
       dimension $n-j+1$, so the intersection is at least a line; for the
       lower bound take $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$.
       Deduce Weyl's inequality
       $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$
       for every $j$, which extends (c) to all eigenvalues.

1. <a id="ex_mdl-eigendecomposition-spiked-covariance" name="ex_mdl-eigendecomposition-spiked-covariance"></a>[code] **Spikes above the bulk.** ●
   [Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp) treats the Marchenko--Pastur bulk
   as the range of pure-noise eigenvalues. Suppose that the data contain one
   real direction: the $n$ samples have independent Gaussian coordinates of
   variance $1$, except the first coordinate, whose variance is $1+\beta$. For
   $n\to\infty$ with $c=d/n$ fixed, Baik & Silverstein (2006) show that
   the largest eigenvalue of $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$
   converges to

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. For $n=2000$ and $d=500$, compute the largest eigenvalue of
       $\mathbf{C}$ for $\beta\in\{0,0.3,0.5,0.7,1,2\}$, averaged over five
       draws, and compare with the prediction.
    1. Fix $d=500$ and $\beta=0.4$. Use the formula to find the sample size
       $n$ above which the largest eigenvalue leaves the bulk. Then increase
       the number of samples through $n\in\{500,1000,2000,4000,8000\}$, and
       compare the largest eigenvalue with the bulk edge, with the prediction,
       and with the largest eigenvalue for $\beta=0$ at the same $n$. Why is
       the separation hard to see at $n=4000$?
    1. A practitioner keeps the principal components whose eigenvalues exceed
       the bulk edge. How large must the variance of a direction be at
       $c=1/4$ for it to be kept? How many samples per dimension are
       needed to detect a direction whose variance exceeds the others by
       $10\%$?

[Discussions](https://d2l.discourse.group/t/1086)

## Spectra in Practice <a id="sec_mdl-spectra-in-practice" name="sec_mdl-spectra-in-practice"></a>

In [Section 33.3](#sec_mdl-eigendecompositions), our matrices were small enough to
factor by hand, and their eigenvalues delivered on every promise: the surfer's
error shrank by $1/4$ at every click, just as the second eigenvalue predicted.
Outside textbook examples, both comforts vanish. The link matrix of the web
has billions of rows, so nobody writes down its characteristic polynomial or
computes a full eigendecomposition. Even when eigenvalues are known, they
promise less than they appear to. A Jordan block whose eigenvalues are both
$0.99$ still grew to norm 37 before decaying ([The Jordan Normal Form](#subsec_mdl-jordan)),
and backpropagation through a recurrent network multiplies a gradient by fifty
*different* matrices rather than applying one matrix fifty times.

This section takes up those two problems in turn. First, what can we learn
about the eigenvalues of a matrix that is far too large to factor?
Surprisingly much: the entries alone confine all eigenvalues to a few discs in
the complex plane, and repeated matrix--vector multiplication, the one
operation that remains cheap at scale, finds the largest eigenvalue and its
eigenvector. That is how PageRank was originally computed. Second, what do
eigenvalues leave unsaid about a finite number of steps, or about a product of
changing matrices? Here the answer is sobering. Eigenvalues govern the
long-run behavior of powers of a single matrix; for anything else we need
matrix norms, and ultimately the singular values of
[Section 33.5](#sec_mdl-svd-low-rank).

Not every topic below carries the same weight in deep learning, and it helps
to know where to focus. Three ideas recur throughout the book. Power iteration
([Power Iteration](#subsec_mdl-power-iteration)) estimates the largest stretch of a
layer, which is the workhorse behind spectral normalization
([Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control)). Transient growth and products of
Jacobians ([Transient Growth](#subsec_mdl-transient-growth),
[Products of Jacobians](#subsec_mdl-jacobian-products)) supply the mathematics behind the
exploding and vanishing gradients of [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt). And the random
matrices of [Random Matrices at Initialization](#subsec_mdl-random-matrices) model the weight matrices of
[Section 4.4](09_chapter_multilayer-perceptrons.md#sec_numerical_stability) at initialization. Gershgorin's theorem and
PageRank are classical highlights that appear less often in deep learning, so
a reader in a hurry may skim both; pseudospectra
([Pseudospectra](#subsec_mdl-pseudospectra)) are a specialized diagnostic that can
likewise be skipped on a first reading. All numerical examples below use
NumPy.

<a id="mdl-spectra-in-practice-imports" name="mdl-spectra-in-practice-imports"></a>

```python
import numpy as np
```

### Locating and Computing Eigenvalues <a id="locating-and-computing-eigenvalues" name="locating-and-computing-eigenvalues"></a>

#### Gershgorin Discs <a id="subsec_mdl-gershgorin" name="subsec_mdl-gershgorin"></a>

Can we tell roughly where the eigenvalues of a matrix lie without ever
computing them? For a diagonal matrix, the eigenvalues are simply the diagonal
entries. Intuition suggests that if the off-diagonal entries are small, the
eigenvalues should stay close to those diagonal entries. The following theorem
makes that intuition exact, and its proof takes only three lines.

**Theorem (Gershgorin** (Gershgorin, 1931)**).** *Let
$\mathbf{A}=(a_{ij})$ be any $n\times n$ matrix, and for each row $i$ let
$r_i=\sum_{j\neq i}|a_{ij}|$ be the sum of the absolute values of its
off-diagonal entries. Let $\mathcal{D}_i$ be the closed disc in the complex
plane with centre $a_{ii}$ and radius $r_i$. Then every eigenvalue of
$\mathbf{A}$ lies in the union $\bigcup_i\mathcal{D}_i$.*

**Proof.** Suppose $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ with
$\mathbf{v}\neq\mathbf 0$, and pick an index $i$ where $\mathbf{v}$ has its
largest entry in magnitude, so that $|v_i|\ge|v_j|$ for all $j$ and
$v_i\neq0$. Reading off row $i$ of $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$
gives

$$
\sum_j a_{ij}v_j = \lambda v_i
\quad\Longrightarrow\quad
(\lambda - a_{ii})\,v_i = \sum_{j\neq i} a_{ij} v_j .
$$

Dividing both sides by $v_i$ and taking absolute values, we use the fact that
$|v_j/v_i|\le 1$ for every $j$:

$$
|\lambda - a_{ii}|
  = \Bigl|\sum_{j\neq i} a_{ij}\,\tfrac{v_j}{v_i}\Bigr|
  \le \sum_{j\neq i} |a_{ij}| = r_i ,
$$

which says that $\lambda\in\mathcal{D}_i$. $\blacksquare$

Notice what the proof actually tells us: each eigenvalue falls into the disc
of the row where its eigenvector is largest. Because we do not know that row
in advance, the theorem guarantees only that every eigenvalue lies somewhere
in the union of all $n$ discs. To see this in action, consider the
non-symmetric matrix

$$
\mathbf A=\begin{pmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{pmatrix}.
$$

<p align="right">(33.4.1)</p>

<a id="eq_mdl-gershgorin-example" name="eq_mdl-gershgorin-example"></a>

Its three discs have centres $4$, $4$, and $1$, with radii $1$, $1.5$, and
$0.5$. The two discs centred at $4$ overlap (in fact, one sits inside the
other), whereas the disc centred at $1$ is completely separated from them,
because $|4-1|=3>1.5+0.5$. The actual eigenvalues are $3.99\pm0.96i$ and
$1.03$: the complex conjugate pair sits inside the two discs centred at $4$,
and the real eigenvalue sits inside the isolated disc centred at $1$.
[Figure: Gershgorin discs of the $3\times3$ matrix in the text (centres at the…](#fig_mdl-la-gershgorin) displays the discs alongside the eigenvalues.

![Gershgorin discs of the $3\times3$ matrix in the text (centres at the diagonal entries, radii given by the sums of the absolute off-diagonal entries in each row) and its eigenvalues (crosses). The two overlapping discs centred at 4 together hold two eigenvalues, the complex pair; the disjoint disc centred at 1 holds the third.](img/mdl-la-gershgorin.svg)

<a id="fig_mdl-la-gershgorin" name="fig_mdl-la-gershgorin"></a>

That split, with two eigenvalues in the overlapping pair and one in the
isolated disc, is no accident. *If a union of $m$ discs is connected and disjoint from
all the remaining discs, it contains exactly $m$ eigenvalues*, counted with
multiplicity. The reason is continuity: as we scale the off-diagonal entries
from zero up to their actual values, the eigenvalues start at the diagonal
entries and move continuously, so they can never jump across the empty gap
between separated groups of discs (Horn & Johnson, 2012). Let us verify the
centres, radii, and eigenvalues numerically.

<a id="eigendecomposition-gershgorin-circle-theorem" name="eigendecomposition-gershgorin-circle-theorem"></a>

```python
A = np.array([[4.0, 1.0, 0.0],
              [-1.0, 4.0, 0.5],
              [0.5, 0.0, 1.0]])
centres = np.diag(A)
radii = np.abs(A).sum(axis=1) - np.abs(centres)
print('centres:', centres, '  radii:', radii)
for z in np.linalg.eigvals(A):
    print(f'eigenvalue {z:.3f}   distances to the centres: '
          f'{np.abs(z - centres).round(2)}')
```

Here the complex pair sits at distance $0.96$ from $4$, right near the rim of
the inner disc of radius $1$, showing that Gershgorin's bound can be nearly
tight.

One immediate corollary requires no computation at all. If $\mathbf{A}$ is
*strictly diagonally dominant* with positive diagonal entries, meaning
$a_{ii}>r_i$ for every $i$, then every disc lies strictly in the open right
half-plane. Zero cannot be an eigenvalue, so $\mathbf{A}$ is automatically
invertible. If $\mathbf{A}$ is also symmetric, its eigenvalues are real and
strictly positive, which makes it positive definite.

#### Power Iteration <a id="subsec_mdl-power-iteration" name="subsec_mdl-power-iteration"></a>

Gershgorin discs locate eigenvalues only roughly. What if we want an accurate
eigenvalue of a matrix with a billion rows? Factoring such a matrix is out of
the question, yet if it is sparse we can still multiply it by a vector cheaply.
What happens if we start with a vector $\mathbf{v}_0$ and simply multiply by
$\mathbf{A}$ over and over again?

The power expansion $\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$
of [Diagonalization](#subsec_mdl-diagonalization) gives the answer.
Suppose $\mathbf{A}$ is diagonalizable with eigenvectors $\mathbf{v}_i$,
ordered by the magnitude of their eigenvalues, and suppose the largest
eigenvalue is *strictly dominant*, meaning
$|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$. (When $\mathbf{A}$ is real,
strict dominance forces $\lambda_1$ to be real as well, because a complex
eigenvalue would share its modulus with its complex conjugate.) Expanding
$\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ and factoring out $\lambda_1^k$ yields

$$
\mathbf{A}^k\mathbf{v}_0
  = \sum_{i=1}^{n} c_i\lambda_i^k\mathbf{v}_i
  = \lambda_1^k\Bigl(c_1\mathbf{v}_1
       + \sum_{i\ge2} c_i\Bigl(\tfrac{\lambda_i}{\lambda_1}\Bigr)^{k}\mathbf{v}_i\Bigr).
$$

<p align="right">(33.4.2)</p>

<a id="eq_mdl-power-iter" name="eq_mdl-power-iter"></a>

Every ratio $|\lambda_i/\lambda_1|$ for $i\ge 2$ is strictly less than $1$,
so every trailing term vanishes as $k$ grows. Provided $c_1\neq 0$, the
bracket converges to $c_1\mathbf{v}_1$. Thus the direction of
$\mathbf{A}^k\mathbf{v}_0$ approaches the dominant eigenvector $\mathbf{v}_1$
with an error decaying like $|\lambda_2/\lambda_1|^k$, while its length
scales by a factor approaching $|\lambda_1|$ at each step. To keep the entries
from overflowing or underflowing, we normalize the vector back to unit length
after every multiplication; this simple loop is *power iteration*
(Golub & Van-Loan, 1996). When $\mathbf{A}$ is symmetric, we can do even
better for the eigenvalue itself: the Rayleigh quotient of the current iterate
converges to $\lambda_1$ at the squared rate $|\lambda_2/\lambda_1|^{2k}$.
Because the eigenvectors of a symmetric matrix are orthogonal, a directional
misalignment of size $\delta$ shifts the Rayleigh quotient only by
$O(\delta^2)$ (Exercise
[Power-iteration rates](#ex_mdl-eigendecomposition-power-iteration-rates)).

We can see both rates in a concrete $2\times 2$ example. In
[Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra), we computed the iterates of
$\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$
starting from $\mathbf{e}_1$: $(2,1)$, $(5,4)$, $(14,13)$, and in general
$\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. In terms of the unit eigenvectors
$\mathbf{v}_1=(1,1)/\sqrt2$ and $\mathbf{v}_2=(1,-1)/\sqrt2$, we have
$\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$, so

$$
\mathbf S^k\mathbf e_1=\frac{3^k\mathbf v_1+\mathbf v_2}{\sqrt2},
\qquad
\tan\angle(\mathbf S^k\mathbf e_1,\mathbf v_1)=3^{-k},
\qquad
3-R(\mathbf S^k\mathbf e_1)=\frac{2}{9^k+1}.
$$

With $|\lambda_2/\lambda_1|=1/3$, the directional error drops by a factor of
$3$ at every step: the sine of the angle to $\mathbf{v}_1$ is $0.316$,
$0.110$, and $0.037$ for $k=1,2,3$. Meanwhile the Rayleigh-quotient error
drops by a factor of $9$ per step: $0.2$, $0.024$, and $0.0027$.
[Figure: Power iteration on…](#fig_mdl-la-power-iter) plots both curves on a logarithmic scale.

![Power iteration on $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ starting from $\mathbf e_1$. The direction error drops by a factor of 3 per step, whereas the eigenvalue estimate improves by a factor of 9 per step, the squared rate that comes from orthogonal eigenvectors. Dashed lines show $3^{-k}$ and $2\cdot9^{-k}$.](img/mdl-la-power-iter.svg)

<a id="fig_mdl-la-power-iter" name="fig_mdl-la-power-iter"></a>

When can power iteration fail? Two assumptions in [Eq. 33.4.2](#eq_mdl-power-iter)
matter. First, the starting vector needs a nonzero component along
$\mathbf{v}_1$ ($c_1\neq 0$); choosing $\mathbf{v}_0$ at random guarantees
this with probability one. Second, the largest eigenvalue must be strictly
dominant. If the largest modulus is shared by a complex conjugate pair, the
dominant component of the iterate rotates indefinitely instead of settling on
a single line. The ratio of consecutive norms then oscillates forever, just as
it did for the running matrix of [Complex Eigenvalues](#subsec_mdl-complex-rotation). Even
in that case, however, the geometric average $\|\mathbf A^k\mathbf v_0\|^{1/k}$
still converges to the largest modulus.

Matrices with strictly positive entries avoid this trouble altogether: as we
will see in [PageRank](#subsec_mdl-pagerank), the Perron--Frobenius theorem
guarantees a real, simple, strictly dominant eigenvalue. Let us test this by
running 200 steps of power iteration on a random $5\times 5$ matrix with
entries drawn uniformly from $[0,1]$, starting from a random vector, and
comparing the final norm ratio with the true largest eigenvalue modulus.

<a id="eigendecomposition-power-iteration" name="eigendecomposition-power-iteration"></a>

```python
A = np.random.rand(5, 5)                 # positive entries
v = np.random.randn(5)
for _ in range(200):
    Av = A @ v
    ratio = np.linalg.norm(Av) / np.linalg.norm(v)
    v = Av / np.linalg.norm(Av)
mods = np.sort(np.abs(np.linalg.eigvals(A)))[::-1]
print(f'norm ratio after 200 steps = {ratio:.10f}')
print(f'largest |eigenvalue|       = {mods[0]:.10f}')
print(f'|lambda_2| / |lambda_1|    = {mods[1] / mods[0]:.3f}')
```

On every draw, the norm ratio matches the largest eigenvalue modulus to all
printed digits. To see how typical this fast convergence is, let us compute
the gap ratio $|\lambda_2/\lambda_1|$ across 10,000 such positive matrices.
For comparison, we also draw 10,000 matrices with standard Gaussian entries,
which have no positivity guarantee, and measure how often their dominant
eigenvalues form a complex conjugate pair.

<a id="mdl-spectra-in-practice-power-iteration-1" name="mdl-spectra-in-practice-power-iteration-1"></a>

```python
mods = np.sort(np.abs(np.linalg.eigvals(np.random.rand(10000, 5, 5))), axis=1)
print('uniform entries, gap ratio |lambda_2| / |lambda_1|, 5% and 95% quantiles:',
      np.quantile(mods[:, -2] / mods[:, -1], [0.05, 0.95]).round(2))
lam = np.linalg.eigvals(np.random.randn(10000, 5, 5))
top = lam[np.arange(10000), np.abs(lam).argmax(axis=1)]   # a dominant eigenvalue
print('Gaussian entries, fraction with a complex dominant pair:',
      np.mean(top.imag != 0).round(2))
```

For uniform positive entries, the gap ratio falls between roughly $0.14$ and
$0.37$ in nine draws out of ten, so 200 iterations drive the direction error
far below floating-point precision. For Gaussian entries, by contrast, about
four draws in ten have a complex dominant pair, and on those matrices the
norm ratio never settles.

#### PageRank <a id="subsec_mdl-pagerank" name="subsec_mdl-pagerank"></a>

For matrices with non-negative entries, the dominant eigenvector is often the
very object we care about, and power iteration is how we compute it. To state
when that eigenvector is unique and well behaved, call a non-negative matrix
*irreducible* if, in the directed graph that places an edge $j\to i$ whenever
$a_{ij}>0$, every node can reach every other node. The *Perron--Frobenius
theorem* (Horn & Johnson, 2012) guarantees that any irreducible
non-negative matrix has a real, positive eigenvalue equal to the largest
modulus among all its eigenvalues, that this eigenvalue is simple, and that
its eigenvector can be chosen with strictly positive entries. If every entry
of the matrix is strictly positive, this eigenvalue is also strictly dominant,
meaning every other eigenvalue has strictly smaller modulus.

Google's original PageRank algorithm (Brin & Page, 1998) turns web ranking
into exactly such an eigenvector problem. Consider a miniature web of three
pages with links $1\to2$, $2\to1$, and $2\to3$. A random surfer follows an
outgoing link chosen uniformly at random. Page $3$ has no outgoing links, so
we repair that dead end by letting the surfer jump from page $3$ to any page
with equal probability. The repaired transition matrix $\mathbf{P}$ is
column-stochastic, with column $j$ holding the click probabilities out of
page $j$:

$$
\mathbf P=\begin{pmatrix}0&\tfrac12&\tfrac13\\1&0&\tfrac13\\0&\tfrac12&\tfrac13\end{pmatrix}.
$$

In the long run, the fraction of time the surfer spends on each page is the
stationary distribution $\boldsymbol{\pi}$ satisfying
$\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. We can solve this by hand:
rows $1$ and $3$ both give $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$, and
substituting $\pi_1=\pi_3$ back into row $1$ gives $\pi_2=\tfrac43\pi_3$.
Normalizing the entries to sum to $1$ yields
$\boldsymbol{\pi}=(0.3,0.4,0.3)$. Page $2$ ranks first because page $1$ sends
it all of its clicks, whereas page $2$ splits its clicks between pages $1$
and $3$. The eigenvalues of $\mathbf{P}$ are $1$, $-\tfrac23$, and $0$, so
power iteration from any initial distribution converges at the rate $2/3$ per
step.

In fact, *every* column-stochastic matrix has $1$ as an eigenvalue of largest
modulus. First, because every column sums to $1$, we have
$\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, which means $1$ is an eigenvalue
of $\mathbf{P}^\top$, and therefore also of $\mathbf{P}$ (a matrix and its
transpose share the same characteristic polynomial, because
$\det\mathbf{X}^\top=\det\mathbf{X}$). Second, applying Gershgorin's theorem
to $\mathbf{P}^\top$, whose rows are the columns of $\mathbf{P}$, places
every eigenvalue inside a disc with centre $p_{ii}\ge 0$ and radius
$1-p_{ii}$; every such disc sits inside the unit disc.

The real web, however, is messier than our three-page example: it contains
link cycles and isolated pockets of pages from which a surfer cannot escape.
The repaired matrix $\mathbf{P}$ can then fail to be irreducible or can have
several eigenvalues of modulus $1$. For instance, a simple cycle of four pages
has eigenvalues $\pm 1$ and $\pm i$, so undamped power iteration on it never
settles (Exercise [Damping in PageRank](#ex_mdl-eigendecomposition-pagerank-damping)).
PageRank solves both problems at once by iterating the *damped* matrix

$$
\mathbf G=\alpha\mathbf P+(1-\alpha)\tfrac1n\mathbf 1\mathbf 1^\top,
\qquad \alpha=0.85,
$$

which describes a surfer who follows a random link with probability $0.85$
and teleports to a uniformly random page with probability $0.15$. Because
every entry of $\mathbf{G}$ is strictly positive, the Perron--Frobenius
theorem applies by construction. Better still,
Haveliwala & Kamvar (2003) show that $|\lambda_2(\mathbf{G})|\le\alpha$,
so the error of power iteration shrinks by at least a factor of $0.85$ at
every step, no matter how tangled the link graph is. That single bound made
web-scale PageRank practical: fifty sweeps cut the error by more than a
factor of $3000$ ($0.85^{50}\approx 3\times 10^{-4}$), regardless of how many
billions of pages are in the graph.

At web scale, $\mathbf{P}$ is stored sparsely as one entry per link, and the
dense matrix $\mathbf{G}$ is never formed explicitly. For any probability
vector $\mathbf{p}$ (where $\mathbf{1}^\top\mathbf{p}=1$), we can evaluate
$\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$
using just one sparse matrix--vector product plus a constant shift. The
dead-end repair for pages with no outgoing links is a rank-one term handled
in the same way.

### Iteration and Stability <a id="iteration-and-stability" name="iteration-and-stability"></a>

#### The Spectral Radius <a id="subsec_mdl-spectral-radius" name="subsec_mdl-spectral-radius"></a>

Power iteration singled out one number: the largest eigenvalue modulus. That
number is called the *spectral radius*, $\rho(\mathbf{A})=\max_i|\lambda_i|$,
and it governs the long-run growth rate of the powers of a single fixed
matrix. Gelfand's formula makes this exact: for every square matrix
$\mathbf{A}$ and every matrix norm,

$$
\lim_{k\to\infty}\|\mathbf A^k\|^{1/k}=\rho(\mathbf A).
$$

The easier half of this statement, $\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$
for every $k\ge 1$, is Exercise
[Spectral radius and norms](#ex_mdl-eigendecomposition-spectral-radius-norms).

What Gelfand's formula does *not* tell us is what happens at any fixed, finite
step $k$, and we have already met two matrices where that gap matters. The
shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ has
$\rho(\mathbf{T})=1$, yet its powers
$\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ grow
without bound, so $\rho\le 1$ does not even keep the iterates bounded. The
Jordan block $\mathbf{J}_2(0.99)$ has $\rho<1$ and must eventually decay to
zero, yet its powers climb to norm $37$ before turning downward, so $\rho<1$
does not rule out large transient growth. When, then, do the eigenvalues
control *every* step rather than only the distant limit?

#### Normal Matrices <a id="subsec_mdl-normal-matrices" name="subsec_mdl-normal-matrices"></a>

Both of our counterexamples, the shear and the Jordan block, are defective:
they lack enough eigenvectors to form a basis. Let us go straight to the
opposite extreme and consider matrices that admit an *orthonormal* basis of
eigenvectors. Such a matrix acts independently along mutually perpendicular
directions, so its eigenvalues ought to tell the whole story at every step.

A real matrix is called *normal* if it commutes with its transpose,
$\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ (for a complex matrix,
we replace the transpose by the conjugate transpose $\mathbf{A}^*$, requiring
$\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$). Symmetric matrices,
orthogonal matrices, and the rotation--scaling blocks $r\mathbf{R}_\theta$ of
[Complex Eigenvalues](#subsec_mdl-complex-rotation) are all normal. By contrast, our running
example $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$
is not normal:
$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$,
whereas
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$.
That failure to commute is the reason its iterates spiraled along ellipses
rather than circles.

The *complex spectral theorem* (Horn & Johnson, 2012) characterizes this
class completely: a matrix is normal if and only if it has an orthonormal
eigenbasis over $\mathbb{C}$, meaning
$\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ with $\mathbf{U}$
unitary ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$). The proof follows the same
inductive argument as the real spectral theorem in
[The Spectral Theorem](#subsec_mdl-spectral-theorem).

To measure the worst-case amplification in a single step, write
$\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ for the
*spectral norm* of $\mathbf{X}$, the largest factor by which $\mathbf{X}$ can
stretch a vector. Because a unitary change of basis preserves Euclidean
lengths, every power of a normal matrix satisfies

$$
\|\mathbf A^k\|_2
=\|\mathbf U\boldsymbol\Lambda^k\mathbf U^*\|_2
=\max_i|\lambda_i|^k
=\rho(\mathbf A)^k .
$$

<p align="right">(33.4.3)</p>

<a id="eq_mdl-normal-power-norm" name="eq_mdl-normal-power-norm"></a>

For a normal matrix, the eigenvalues control the worst-case amplification at
every single step $k$, not just asymptotically.

What happens when $\mathbf{A}$ is diagonalizable,
$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, but not normal?
Now the eigenvector matrix $\mathbf{V}$ is no longer orthogonal, and
submultiplicativity of the spectral norm gives only the upper bound

$$
\|\mathbf A^k\|_2
\le \underbrace{\|\mathbf V\|_2\|\mathbf V^{-1}\|_2}_{\kappa_2(\mathbf V)}
   \rho(\mathbf A)^k .
$$

<p align="right">(33.4.4)</p>

<a id="eq_mdl-nonnormal-power-bound" name="eq_mdl-nonnormal-power-bound"></a>

The prefactor $\kappa_2(\mathbf{V})$ is the condition number
([The Condition Number](#subsec_mdl-condition-number)) of the eigenvector matrix. It equals
$1$ when the eigenvectors are orthogonal, and grows arbitrarily large when
two eigenvectors point in nearly the same direction. The transient growth it
permits has a clean geometric cause: cancellation. When eigenvectors are
nearly parallel, an ordinary unit vector can only be expressed as a
combination of huge eigen-components that nearly cancel each other out. As we
apply $\mathbf{A}$ repeatedly, those components decay at different rates, the
delicate cancellation comes undone, and the iterate balloons in length before
the common exponential decay finally takes over.

#### Transient Growth <a id="subsec_mdl-transient-growth" name="subsec_mdl-transient-growth"></a>

The simplest matrix that displays this transient growth is the
upper-triangular $2\times 2$ matrix

$$
\mathbf M=\begin{pmatrix}0.9&4\\0&0.8\end{pmatrix}.
$$

<p align="right">(33.4.5)</p>

<a id="eq_mdl-nonnormal-example" name="eq_mdl-nonnormal-example"></a>

Its eigenvalues are its diagonal entries $0.9$ and $0.8$. Both lie safely
inside the unit circle, and because they are distinct, $\mathbf{M}$ is
diagonalizable. Let us compute its eigenvectors by hand and expand the unit
vector $\mathbf{e}_2=(0,1)$ in them. For $\lambda=0.9$, the second row of
$\mathbf{M}-0.9\mathbf{I}$ reads $-0.1v_2=0$, giving $\mathbf{v}_1=(1,0)$.
For $\lambda=0.8$, the first row of $\mathbf{M}-0.8\mathbf{I}$ reads
$0.1v_1+4v_2=0$, giving $\mathbf{v}_2=(-40,1)$. Notice how close these two
directions are: the angle between them is only
$\arctan(1/40)\approx 1.4^\circ$. Expanding $\mathbf{e}_2$ in this nearly
parallel basis gives $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$, and applying
the eigenvector power expansion ([Diagonalization](#subsec_mdl-diagonalization)) yields

$$
\mathbf M^k\mathbf e_2=40\cdot0.9^k\,\mathbf v_1+0.8^k\,\mathbf v_2
=\begin{pmatrix}40\,(0.9^k-0.8^k)\\0.8^k\end{pmatrix}.
$$

<p align="right">(33.4.6)</p>

<a id="eq_mdl-transient-closed-form" name="eq_mdl-transient-closed-form"></a>

At $k=0$, a vector of length $1$ is formed as the difference of two
eigen-components of length roughly $40$. Both components decay at every step,
yet because $0.8^k$ falls faster than $0.9^k$, their cancellation unravels
and the sum initially grows. The first coordinate $40(0.9^k-0.8^k)$ peaks
where its derivative with respect to $k$ vanishes, namely where
$(9/8)^k=\ln 0.8/\ln 0.9$, which occurs at $k\approx 6.4$ with a height of
about $10.8$. [Figure: Growth of $\mathbf M^k\mathbf e_2$ before decay](#fig_mdl-la-transient-cancel) illustrates the two
components at $k=0$ and at $k=6$. For comparison, the general bound
[Eq. 33.4.4](#eq_mdl-nonnormal-power-bound) with unit eigenvectors has
$\kappa_2(\mathbf{V})=80$ and predicts
$\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$. The bound holds, though it
is conservative by a factor of four compared with the true peak of $10.8$.

![Growth of $\mathbf M^k\mathbf e_2$ before decay. Left: at $k=0$, the unit vector $\mathbf e_2$ is the difference of two eigen-components of length about 40 that nearly cancel. Right: six steps later the two components have decayed by $0.9^6$ and $0.8^6$, breaking the cancellation and producing a vector more than ten times longer. The vertical axis is stretched about 30-fold; drawn to scale, $\mathbf v_1$ and $\mathbf v_2$ are only $1.4^\circ$ apart.](img/mdl-la-transient-cancel.svg)

<a id="fig_mdl-la-transient-cancel" name="fig_mdl-la-transient-cancel"></a>

Let us check this calculation numerically and compare $\mathbf{M}$ against
the diagonal matrix $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$,
which has the exact same eigenvalues but is normal.

<a id="mdl-eigendecomposition-nonnormal-transient" name="mdl-eigendecomposition-nonnormal-transient"></a>

```python
M = np.array([[0.9, 4.0], [0.0, 0.8]])
Lam = np.diag([0.9, 0.8])                   # same eigenvalues, normal
lam, V = np.linalg.eig(M)                   # unit eigenvectors as columns
print('eigenvalues:', lam)
print('coefficients of e_2 on the unit eigenvectors:',
      np.linalg.solve(V, [0., 1.]))
ks = np.arange(61)
norm_M = [np.linalg.norm(np.linalg.matrix_power(M, k), 2) for k in ks]
norm_L = [np.linalg.norm(np.linalg.matrix_power(Lam, k), 2) for k in ks]
k_peak = int(np.argmax(norm_M))
print(f'max ||M^k|| = {norm_M[k_peak]:.3f} at k = {k_peak};  '
      f'max ||Lambda^k|| = {max(norm_L):.3f}')
print(f'kappa_2(V) = {np.linalg.cond(V):.1f}')
```

Expressed in the unit eigenvectors, $\mathbf{e}_2$ carries two coefficients
of magnitude about $40$, matching the lengths of $40\mathbf{v}_1$ and
$\mathbf{v}_2$. The spectral norm $\|\mathbf{M}^k\|_2$ climbs to $10.8$ at
$k=6$, whereas $\|\boldsymbol{\Lambda}^k\|_2$ never exceeds its starting
value of $1$. Even though both matrices share the same eigenvalues, the normal
matrix contracts from the very first step while the non-normal matrix grows
more than ten-fold before decaying. The left panel of
[Figure: Left: $\|\mathbf M^k\|_2$ and $\|\boldsymbol\Lambda^k\|_2$ for the…](#fig_mdl-la-transient-growth) plots both trajectories on a logarithmic
scale; past the peak, both curves eventually descend with the same slope
$\log 0.9$, just as Gelfand's formula guarantees.

![Left: $\|\mathbf M^k\|_2$ and $\|\boldsymbol\Lambda^k\|_2$ for the same eigenvalues 0.9 and 0.8; $\mathbf M$ climbs to 10.8 at $k=6$ before both curves decay with slope $\log 0.9$. Right: the $\varepsilon$-pseudospectra for $\varepsilon=0.05,0.1,0.2,0.4$; around the normal matrix $\boldsymbol\Lambda$ they are simply discs of radius $\varepsilon$, whereas around $\mathbf M$ they bulge far past the unit circle.](img/mdl-la-transient-growth.svg)

<a id="fig_mdl-la-transient-growth" name="fig_mdl-la-transient-growth"></a>

#### Pseudospectra <a id="subsec_mdl-pseudospectra" name="subsec_mdl-pseudospectra"></a>

This subsection adds a diagnostic for non-normality rather than a new
phenomenon, and may be skipped on a first pass. Beyond transient growth, a
second symptom of non-normality is extreme sensitivity of the eigenvalues to
small perturbations. To make that sensitivity visible, the
*$\varepsilon$-pseudospectrum* collects every complex number that becomes an
eigenvalue of $\mathbf{A}+\mathbf{E}$ for some perturbation $\mathbf{E}$ of
spectral norm at most $\varepsilon$. Conveniently, the same set can be
computed directly from the *resolvent* $(z\mathbf{I}-\mathbf{A})^{-1}$:

$$
\begin{aligned}
\Lambda_\varepsilon(\mathbf A)
&=\{z\in\mathbb C:z\text{ is an eigenvalue of }\mathbf A+\mathbf E
       \text{ for some }\|\mathbf E\|_2\le\varepsilon\} \\
&=\{z\in\mathbb C:\|(z\mathbf I-\mathbf A)^{-1}\|_2\ge1/\varepsilon\},
\end{aligned}
$$

<p align="right">(33.4.7)</p>

<a id="eq_mdl-pseudospectrum" name="eq_mdl-pseudospectrum"></a>

where the resolvent norm is taken to be infinite at the eigenvalues of
$\mathbf{A}$ itself. Proving the equivalence of these two descriptions is
Exercise [Pseudospectra and transient growth](#ex_mdl-eigendecomposition-pseudospectra-transient-growth).
For a normal matrix, the resolvent norm at $z$ is simply the reciprocal of
the distance from $z$ to the nearest eigenvalue, so
$\Lambda_\varepsilon(\mathbf{A})$ is just the union of discs of radius
$\varepsilon$ around the eigenvalues. For a non-normal matrix like
$\mathbf{M}$, the resolvent norm can be vastly larger, as we can check at
$z=1$ on the unit circle.

<a id="mdl-eigendecomposition-pseudospectra" name="mdl-eigendecomposition-pseudospectra"></a>

```python
I = np.eye(2)
print(f'||(I - M)^-1||      = {np.linalg.norm(np.linalg.inv(I - M), 2):.1f}')
print(f'||(I - Lambda)^-1|| = {np.linalg.norm(np.linalg.inv(I - Lam), 2):.1f}')
```

For $\boldsymbol{\Lambda}$ the resolvent norm is $10$, the reciprocal of the
distance $0.1$ from $1$ to the eigenvalue $0.9$. For $\mathbf{M}$ it jumps to
$200.3$: a tiny perturbation of size $1/200.3\approx 0.005$ already pushes an
eigenvalue of $\mathbf{M}$ onto the unit circle, whereas $\boldsymbol{\Lambda}$
requires a perturbation twenty times larger, of size $0.1$ (right panel of
[Figure: Left: $\|\mathbf M^k\|_2$ and $\|\boldsymbol\Lambda^k\|_2$ for the…](#fig_mdl-la-transient-growth)). Because floating-point rounding acts
like a small perturbation to the matrix entries, the numerically computed
eigenvalues of a strongly non-normal matrix can be surprisingly inaccurate.
[Further Reading](#sec_mdl-linear-algebra-further-reading) follows this thread further
with the Kreiss matrix theorem.

#### Products of Jacobians <a id="subsec_mdl-jacobian-products" name="subsec_mdl-jacobian-products"></a>

So far we have multiplied a vector by the *same* matrix repeatedly. Recurrent
neural networks ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)) break even that assumption. A recurrent
layer updates its hidden state as
$\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$, using the same weight
matrix $\mathbf{W}$ at every step, yet backpropagation through time multiplies
the gradient by the sequence of per-step Jacobians
$\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$:

$$
\nabla_{\mathbf{h}_0}\mathcal{L}
   = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top
   \,\nabla_{\mathbf{h}_T}\mathcal{L}.
$$

Because the nonlinearity $\phi$ is evaluated at a different hidden state at
each time step, the Jacobians $\mathbf{D}_1,\ldots,\mathbf{D}_T$ are
different matrices, and the theory of powers of a single matrix no longer
applies.

In fact, the spectral radii of the individual factors tell us nothing at all
about their product. Consider the two $2\times 2$ matrices

$$
\mathbf D_1=\begin{pmatrix}0&2\\0&0\end{pmatrix},
\qquad
\mathbf D_2=\begin{pmatrix}0&0\\2&0\end{pmatrix},
\qquad
\mathbf D_2\mathbf D_1=\begin{pmatrix}0&0\\0&4\end{pmatrix}.
$$

Both $\mathbf{D}_1$ and $\mathbf{D}_2$ are nilpotent with $\rho=0$, so every
power of either matrix vanishes by the second step. Yet their product has
$\rho=4$: $\mathbf{D}_1$ copies the second coordinate into the first while
doubling it, and $\mathbf{D}_2$ copies it straight back while doubling it
again.

It is therefore helpful to keep three distinct quantities straight when
studying iterated linear maps. The *spectral radius* gives the asymptotic
growth rate of powers of one fixed matrix. The *spectral norm* bounds any
finite product of changing matrices, because submultiplicativity gives
$\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$ (in our
example, $4\le 2\cdot 2$). Finally, the *top Lyapunov exponent*

$$
\mu=\lim_{T\to\infty}\frac1T\log\|\mathbf D_T\cdots\mathbf D_1\mathbf x_0\|
$$

measures the average logarithmic growth rate per step along a long product of
changing matrices. When the factors are independent and identically
distributed random matrices, this limit exists with probability one under
mild conditions (Furstenberg & Kesten, 1960).

When a gradient passes backward through a sequence of Jacobians with $\mu>0$,
it grows exponentially and explodes; when $\mu<0$, it shrinks exponentially
and vanishes (Bengio, 1994; Pascanu et al., 2013). Notice
that the standard remedies in deep learning target norms and Jacobians rather
than eigenvalues. Orthogonal initialization (Saxe et al., 2014)
chooses an orthogonal weight matrix so that a linear recurrence preserves the
Euclidean length of every vector at every step, a much stronger guarantee
than $\rho=1$. Gradient clipping caps the norm of the gradient directly after
backpropagation. Gated architectures such as LSTMs and GRUs alter the
Jacobians themselves, creating pathways along which selected directions pass
through with factors close to $1$
([Remedies for Exploding and Vanishing Gradients](13_chapter_recurrent-neural-networks.md#subsec_bptt-gradient-pathologies)).

#### Random Matrices at Initialization <a id="subsec_mdl-random-matrices" name="subsec_mdl-random-matrices"></a>

How large are the spectral radius and spectral norm for the random weight
matrices of a freshly initialized neural network? Consider an $n\times n$
matrix $\mathbf{A}$ with independent standard Gaussian entries, known as the
real *Ginibre ensemble* (Ginibre, 1965). As $n\to\infty$, the
eigenvalues rescaled by $1/\sqrt{n}$ spread uniformly over the unit disc in
the complex plane. This is the *circular law*, which Tao & Vu (2010)
proved in general for independent, identically distributed entries of mean
$0$ and variance $1$. The circular law tells us where almost all eigenvalues
live, though by itself it does not rule out a few stray outliers. A separate
theorem establishes that no outlier escapes the unit circle, so
$\rho(\mathbf{A})/\sqrt{n}\to 1$ with probability one (Geman, 1986).

The spectral norm behaves quite differently:
$\|\mathbf{A}\|_2/\sqrt{n}\to 2$ (Yin et al., 1988). This is a
special case of the Marchenko--Pastur law
([Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp)) at aspect ratio $c=1$: the
largest eigenvalue of $\tfrac1n\mathbf{A}^\top\mathbf{A}$ converges to the
upper edge $(1+\sqrt{c})^2=4$, and $\|\mathbf{A}\|_2^2$ is simply $n$ times
that eigenvalue. Even at $n=1000$, a single random draw sits right next to
both asymptotic limits.

<a id="mdl-eigendecomposition-random-matrices-at-initialization" name="mdl-eigendecomposition-random-matrices-at-initialization"></a>

```python
n = 1000
A = np.random.randn(n, n)
print(f'rho(A) / sqrt(n)       = {np.abs(np.linalg.eigvals(A)).max() / n ** 0.5:.3f}')
print(f'sigma_max(A) / sqrt(n) = {np.linalg.norm(A, 2) / n ** 0.5:.3f}')
```

At large $n$, the spectral radius lands within a few percent of $\sqrt{n}$
while the largest stretch sits close to $2\sqrt{n}$: a random Gaussian matrix
stretches certain vectors twice as far as its eigenvalues would lead you to
expect. Standard initialization schemes divide random weights by
$\sqrt{\textrm{fan-in}}$ for a different reason altogether. With entries of
variance $1/n$, we get $\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$
for every fixed vector $\mathbf{x}$, so squared lengths are preserved on
average. Having a spectral radius near $1$ is merely a side effect, and as
[Products of Jacobians](#subsec_mdl-jacobian-products) showed, it does not control a product
of different matrices. Surprisingly, a long product of independent matrices
with this exact scaling *shrinks* a typical vector, giving $\mu<0$, even
though every individual factor preserves squared length on average. The
reason is the concavity of the logarithm: for a unit vector $\mathbf{x}$,
the expectation of $\log\|\mathbf{A}\mathbf{x}\|^2$ lies strictly below the
logarithm of the expectation of $\|\mathbf{A}\mathbf{x}\|^2$ (which is
$\log 1 = 0$), and it is the logarithms that add up along a deep product
(Exercise [Lyapunov exponents of random products](#ex_mdl-eigendecomposition-lyapunov-random-products)).

Both the non-normal matrix $\mathbf{M}$ and the random Gaussian matrix point
to the same conclusion: eigenvalues tell us little about how much a matrix
stretches vectors over a finite number of steps, and for rectangular matrices
eigenvalues do not even exist. To measure stretching directly, for any matrix
of any shape, we turn next to the singular values of
[Section 33.5](#sec_mdl-svd-low-rank).

### Summary <a id="summary-4" name="summary-4"></a>

Even without factoring a matrix, Gershgorin discs locate its eigenvalues
directly from its entries, and power iteration extracts the dominant
eigenpair at the geometric rate $|\lambda_2/\lambda_1|$, the mechanism behind
PageRank. The spectral radius $\rho(\mathbf{A})$ governs the long-run rate
of powers of a single fixed matrix and nothing more: a non-normal matrix can
grow dramatically before it decays, and the eigenvalues of individual factors
reveal nothing about a product of changing matrices. For products of changing
maps, the spectral norm bounds finite steps and the top Lyapunov exponent
gives the average long-run rate. A random $n\times n$ Gaussian matrix at
initialization makes the gap between eigenvalues and stretching concrete: its
spectral radius is close to $\sqrt{n}$, whereas its spectral norm is close to
$2\sqrt{n}$.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-eigendecomposition-spectral-radius-norms" name="ex_mdl-eigendecomposition-spectral-radius-norms"></a>**Spectral radius and norms.** The spectral radius bounds every power of
   a matrix from below, and for normal matrices it also bounds them from
   above.
    1. Show that $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ for every
       square matrix $\mathbf{A}$ and every $k\ge1$.
    1. The chain [Eq. 33.4.3](#eq_mdl-normal-power-norm) uses two facts without
       proof. Show that $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$
       for every unitary $\mathbf{U}$ and every square $\mathbf{X}$, and that
       the spectral norm of a diagonal matrix is the largest modulus of its
       diagonal entries.
    1. Show that the converse of [Eq. 33.4.3](#eq_mdl-normal-power-norm) fails:
       find a $3\times3$ matrix that is not normal but satisfies
       $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ for every $k\ge1$.
    1. For a given $t>0$, construct a diagonalizable $2\times2$ matrix
       with spectral radius $1/2$ and $\|\mathbf{A}\|_2>t$.

1. <a id="ex_mdl-eigendecomposition-power-iteration-rates" name="ex_mdl-eigendecomposition-power-iteration-rates"></a>[code] **Power-iteration rates.** Let $\mathbf{S}$ be the matrix
   of [Figure: Power iteration on…](#fig_mdl-la-power-iter).
    1. By [Eq. 33.4.2](#eq_mdl-power-iter), the misalignment between the iterate and
       $\mathbf{v}_1$ decays at the rate $|\lambda_2/\lambda_1|=1/3$. How many
       iterations reduce it by a factor of $100$?
    1. Let $\mathbf{A}$ be symmetric with unit eigenvector $\mathbf{v}_1$ for
       $\lambda_1$, and let $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ for a unit
       vector $\mathbf{u}$ orthogonal to $\mathbf{v}_1$. Show that the Rayleigh
       quotient of [The Rayleigh Quotient](#subsec_mdl-rayleigh) satisfies
       $R(\mathbf{x})-\lambda_1=O(\delta^2)$, with no term linear in $\delta$.
       At which rate does the Rayleigh quotient of the power iterates
       therefore approach $\lambda_1$? Where does the argument use that
       $\mathbf A$ is symmetric?
    1. Repeat the experiment of [Figure: Power iteration on…](#fig_mdl-la-power-iter) for
       $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$, which
       has the same eigenvectors as $\mathbf S$ and the eigenvalues 1.1 and
       0.9, from a random start. Plot the sine of the angle to $\mathbf v_1$
       and the error of the Rayleigh quotient on a logarithmic scale for 30
       steps. Predict both slopes and the number of steps each error needs to
       shrink by a factor of 100, and explain why this matrix converges so much
       more slowly than $\mathbf S$.

1. <a id="ex_mdl-eigendecomposition-pseudospectra-transient-growth" name="ex_mdl-eigendecomposition-pseudospectra-transient-growth"></a>[code] **Pseudospectra and transient growth.** ● Let $\mathbf{M}$ be the
   non-normal matrix [Eq. 33.4.5](#eq_mdl-nonnormal-example) and
   $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ the normal matrix with the
   same eigenvalues, as in [Transient Growth](#subsec_mdl-transient-growth).
    1. Prove the equality of the two sets in [Eq. 33.4.7](#eq_mdl-pseudospectrum).
       First show that $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$,
       where $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$.
       For one inclusion, take unit vectors $\mathbf u$, $\mathbf v$ with
       $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$,
       $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$, and show that $z$ is an
       eigenvalue of $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$. For the other,
       apply $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ to an
       eigenvector $\mathbf x$ of $\mathbf A+\mathbf E$. Using the resolvent
       norms printed in [Pseudospectra](#subsec_mdl-pseudospectra), how large a
       perturbation makes $z=1$ an eigenvalue of a perturbed $\mathbf{M}$, and
       how large for $\boldsymbol\Lambda$?
    1. Suppose that $\|\mathbf{A}^k\|_2\le K_0$ for all $k\ge0$. Show that for
       $|z|>1$ the series $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ converges to
       $(z\mathbf{I}-\mathbf{A})^{-1}$, and conclude that

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       The quantity $K(\mathbf{A})$ is called the Kreiss constant. Restate the
       bound in terms of pseudospectra: if $\Lambda_\varepsilon(\mathbf{A})$
       contains a point at distance $\delta$ outside the unit circle, how
       large must some power of $\mathbf{A}$ be?
    1. Evaluate $K(\mathbf{M})$ numerically on a grid of points $z$ with
       $|z|>1$, and compare it with the largest $\|\mathbf{M}^k\|_2$ printed
       in [Transient Growth](#subsec_mdl-transient-growth). Find $K(\boldsymbol\Lambda)$
       by hand.

1. <a id="ex_mdl-eigendecomposition-pagerank-damping" name="ex_mdl-eigendecomposition-pagerank-damping"></a>[code] **Damping in PageRank.** ● Let $\mathbf{P}$ be a column-stochastic
   $n\times n$ matrix and
   $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$
   with $0<\alpha<1$, the damped matrix of [PageRank](#subsec_mdl-pagerank).
    1. Let $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$. Show that
       $\mathbf{1}^\top\mathbf{x}=0$ whenever $\lambda\neq1$, and that
       $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ whenever
       $\mathbf{1}^\top\mathbf{x}=0$.
    1. The eigenvalue $1$ of $\mathbf{P}$ can be repeated, as it is when the
       links split into disconnected pockets. You may use that every
       column-stochastic $\mathbf P$ has a non-negative eigenvector for the
       eigenvalue 1 (a stationary distribution). Show that the vectors
       $\mathbf{x}$ of this eigenspace with $\mathbf{1}^\top\mathbf{x}=0$ form a
       subspace of dimension one less than the eigenspace. Conclude that for
       diagonalizable $\mathbf{P}$ the eigenvalues of $\mathbf{G}$ are $1$ and
       $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$, which
       gives the bound $|\lambda_2(\mathbf{G})|\le\alpha$ of
       Haveliwala & Kamvar (2003).
    1. Four pages link in a cycle, $1\to2\to3\to4\to1$. Find the eigenvalues
       of their link matrix $\mathbf{P}$. Why does undamped power iteration
       started at page $1$ never converge?
    1. With $\alpha=0.85$ and the cycle of (c), run power iteration on
       $\mathbf{G}$ from page $1$, and count the iterations until the $\ell_1$
       distance to the stationary distribution falls below $10^{-8}$. Compare
       with the prediction $0.85^k\le10^{-8}$ from (b).
    1. Check numerically on the three-page example of
       [PageRank](#subsec_mdl-pagerank) that the eigenvalues of $\mathbf G$ are
       $\alpha$ times those of $\mathbf P$, apart from the eigenvalue 1, and
       that the stationary distribution moves from $(0.3,0.4,0.3)$ to about
       $(0.303,0.394,0.303)$. Why does damping move it toward uniform?

1. <a id="ex_mdl-eigendecomposition-lyapunov-random-products" name="ex_mdl-eigendecomposition-lyapunov-random-products"></a>[code] **Lyapunov exponents of random products.** ●● Let
   $\mathbf{D}_1,\mathbf{D}_2,\ldots$ be independent $n\times n$ matrices with
   independent $\mathcal{N}(0,1/n)$ entries, a linear model of the Jacobians
   of a deep network at fan-in initialization, and let $\mathbf{x}_0$ be a
   unit vector. By [Random Matrices at Initialization](#subsec_mdl-random-matrices), each factor has
   spectral radius close to $1$ for large $n$.
   [Products of Jacobians](#subsec_mdl-jacobian-products) summarizes the growth of the
   product by its top Lyapunov exponent

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   which exists with probability one by the theorem of Furstenberg and Kesten.
    1. Show that $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ for
       every fixed $\mathbf{x}$, so that this scaling preserves squared norms
       on average.
    1. Let $\mathbf{u}_0=\mathbf{x}_0$ and
       $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ for the iterates
       $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$. Given
       $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$, what is the distribution of
       $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$? Use the answer to write
       $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ as a sum of
       independent terms. With $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$, where
       $\psi$ is the digamma function, derive the closed form of
       Cohen & Newman (1984)

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Show that $\mu<0$ for every $n$, although (a) holds. Evaluate $\mu$ in
       closed form for $n=1$, using $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$
       with Euler's constant $\gamma_{\textrm{E}}\approx0.5772$. Using
       $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, show that $\mu\approx-1/(2n)$
       for large $n$.
    1. Simulate $T=10^4$ steps with renormalization for
       $n\in\{1,2,5,50\}$, and compare the measured exponent with (b) and with
       the logarithms of the spectral radius and of the largest singular value
       of single factors. By which factor does a typical input shrink in a
       linear network of width $50$ and depth $100$ at this initialization?
       What does the comparison say about the three quantities of
       [Products of Jacobians](#subsec_mdl-jacobian-products)?

[Discussions](https://d2l.discourse.group/t/36876)

## Singular Value Decomposition and Low-Rank Approximation <a id="sec_mdl-svd-low-rank" name="sec_mdl-svd-low-rank"></a>

In [Section 33.3](#sec_mdl-eigendecompositions), we saw how the eigendecomposition
describes a square matrix in terms of the directions it merely stretches, turning
powers of a matrix into simple powers of numbers. Most matrices in deep learning,
however, are not like that. A weight matrix maps inputs of one width to outputs
of another, and a data matrix has one row per example and one column per feature.
Neither is applied repeatedly to its own output, and neither needs to be square.
Even when a matrix *is* square, eigenvalues can still let us down. The shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ is
*defective*, having only a single eigenvector direction where the plane needs
two, and in [Section 33.4](#sec_mdl-spectra-in-practice) we met a matrix whose sixth power
stretches a vector ten-fold even though both of its eigenvalues are smaller than 1. We need a
factorization that exists for *every* matrix, measures stretching directly, and
tells us how few numbers are needed to approximate a large matrix well.

A concrete photograph makes that last requirement easy to appreciate. A grayscale
picture of a cat, $400\times500$ pixels, is simply a matrix of 200,000 numbers.
Like any matrix, it can be written as a sum of rank-one pieces, each formed by
the outer product of a single column and a single row. Remarkably, just twenty
well-chosen pieces (18,020 numbers, or 9% of the original data) reproduce the
photograph with a relative error of only 8% ([Figure: Eckart--Young on a $400\times500$ photograph](#fig_mdl-la-eckart-young)).
Which twenty pieces achieve this, and could any other twenty do better? That same
question arises across deep learning: it tells us how many parameters a
fine-tuning adapter for a large model needs, and which directions in a dataset
are actually worth keeping.

The key idea is to stop asking a single basis to serve for both the inputs and
the outputs. If we allow one orthonormal basis for the input space and a separate
orthonormal basis for the output space, then *every* matrix reduces to a list of
independent non-negative stretches $\sigma_1\ge\sigma_2\ge\cdots\ge0$. From that
single list we can read off a matrix's rank, its best low-rank approximation,
principal component analysis, least-squares solutions, and how sensitive a linear
system is to measurement error. Recall that [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra)
introduced two ways to measure the size of a matrix: the Frobenius norm
$\|\mathbf{A}\|_F$ (the square root of the sum of squared entries) and the
spectral norm $\|\mathbf{A}\|_2$ (the largest factor by which $\mathbf{A}$ can
stretch a unit vector). In this section, both become simple functions of the
singular values $\sigma_i$.

Two main results anchor what follows: the existence of the singular value
decomposition for any matrix, and the Eckart--Young theorem, which guarantees
that truncating the decomposition gives the best approximation of every rank.
From there, the pseudoinverse and the condition number follow in just a few
lines. The final subsection connects these tools to modern deep learning and can
be skipped on a first reading. All numerical experiments below use NumPy;
throughout, $\mathbf{T}$ denotes the shear matrix and $\mathbf{A}$ denotes a
general matrix unless stated otherwise.

<a id="svd-imports" name="svd-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Singular Value Decomposition <a id="the-singular-value-decomposition" name="the-singular-value-decomposition"></a>

#### The Factorization and Its Geometry <a id="subsec_mdl-svd-rotate-scale-rotate" name="subsec_mdl-svd-rotate-scale-rotate"></a>

In [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra), we saw that the symmetric matrix
$\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ maps the unit
circle to an ellipse whose semi-axes lie along its eigenvectors $(1,1)$ and
$(-1,1)$, with half-lengths 3 and 1. Remarkably, a *non-symmetric* matrix also
maps the unit circle to an ellipse (or flattens it to a line segment if the
matrix is singular), as we will prove shortly. The difference is that the
orthogonal input directions landing on the axes of this ellipse are no longer the
axes themselves. Instead, there are two orthonormal frames, one for the input
space and one for the output space, and the singular value decomposition names
both.

**Theorem (singular value decomposition).** *Every real $m\times n$ matrix
$\mathbf{A}$ can be written as*

$$
\mathbf{A} = \mathbf{U}\,\boldsymbol{\Sigma}\,\mathbf{V}^\top,
$$

<p align="right">(33.5.1)</p>

<a id="eq_mdl-svd" name="eq_mdl-svd"></a>

*where $\mathbf{U}\in\mathbb{R}^{m\times m}$ and
$\mathbf{V}\in\mathbb{R}^{n\times n}$ are orthogonal
($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$)
and $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ is zero except for the
non-negative entries $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ on
its main diagonal.* The columns $\mathbf{v}_i$ of $\mathbf{V}$ are the *right
singular vectors*, the columns $\mathbf{u}_i$ of $\mathbf{U}$ are the *left
singular vectors*, and the diagonal entries $\sigma_i$ are the *singular
values*.

In geometric terms, *every* matrix, regardless of its shape, is simply an
orthogonal transformation, followed by a diagonal stretch, followed by a second
orthogonal transformation. Writing $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$
and reading off column $i$ makes the action explicit one direction at a time:

$$
\mathbf{A}\mathbf{v}_i = \sigma_i\,\mathbf{u}_i, \qquad i\le\min(m,n).
$$

<p align="right">(33.5.2)</p>

<a id="eq_mdl-svd-action" name="eq_mdl-svd-action"></a>

Each input direction $\mathbf{v}_i$ is sent to the corresponding output
direction $\mathbf{u}_i$, stretched by $\sigma_i$; when $n>m$, the extra input
directions $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ are collapsed to zero.
Reading [Eq. 33.5.1](#eq_mdl-svd) from right to left, applying $\mathbf{A}$ to a vector
$\mathbf{x}$ unfolds in three stages:

1. $\mathbf{V}^\top$ rotates the input so that each right singular vector
   $\mathbf{v}_i$ aligns with the coordinate axis $\mathbf{e}_i$;
2. $\boldsymbol{\Sigma}$ stretches axis $i$ by $\sigma_i$ and, when $m\ne n$,
   either appends zero coordinates or drops excess ones to match the output
   dimension;
3. $\mathbf{U}$ rotates the stretched axes so that axis $i$ points along
   $\mathbf{u}_i$.

Here "rotation" is convenient shorthand for an orthogonal map, which may also
include a reflection.

[Figure: The shear…](#fig_mdl-la-svd-action) illustrates these three stages for the shear
$\mathbf{T}$. Its singular values are $\sigma_1=1.618$ and $\sigma_2=0.618$; the
first right singular vector $\mathbf{v}_1$ points at $58.3^\circ$ above the
$x$-axis, while its image direction $\mathbf{u}_1$ points at $31.7^\circ$. Because
the input and output frames differ, $\mathbf{U}\ne\mathbf{V}$. We will derive
these exact numbers in [Existence](#subsec_mdl-svd-via-ata).

![The shear $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ acting on the unit circle, read left to right: $\mathbf{V}^\top$ rotates by $-58.3^\circ$, $\boldsymbol{\Sigma}$ stretches by $\varphi=1.618$ along $x$ and by $1/\varphi=0.618$ along $y$, and $\mathbf{U}$ rotates by $31.7^\circ$. The input frame $\{\mathbf{v}_i\}$ and the output frame $\{\mathbf{u}_i\}$ differ.](img/mdl-la-svd-action.svg)

<a id="fig_mdl-la-svd-action" name="fig_mdl-la-svd-action"></a>

In $n$ dimensions, the same three stages deform the unit sphere into an
ellipsoid whose semi-axes are the vectors $\sigma_i\mathbf{u}_i$. If only $r<n$
of the input directions have positive singular values, the remaining $n-r$
directions collapse to zero, and the image is a flat $r$-dimensional ellipsoid
lying inside the span of $\mathbf{u}_1,\ldots,\mathbf{u}_r$.

**Compact and thin forms.** Let $r$ be the number of positive singular values
(in [The Four Fundamental Subspaces](#subsec_mdl-svd-subspaces) we will verify that $r$ is precisely the
rank of $\mathbf{A}$). Every row and column of $\boldsymbol{\Sigma}$ beyond the
first $r$ is zero, so the singular vectors paired with them contribute nothing to
the product. Dropping those zero entries yields the *compact SVD*,
$\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$, where
$\mathbf{U}_r\in\mathbb{R}^{m\times r}$ and
$\mathbf{V}_r\in\mathbb{R}^{n\times r}$ hold the first $r$ singular vectors and
$\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$. Between
the full and compact forms sits the *thin SVD*, the default reduced form that
numerical libraries return on request, which keeps $\min(m,n)$ columns in
$\mathbf{U}$ and $\mathbf{V}$ and still records any zero singular values when
$r<\min(m,n)$. For a $3\times2$ matrix of rank 2, the full factors have shapes
$3\times3$, $3\times2$, and $2\times2$, whereas the thin factors have shapes
$3\times2$, $2\times2$, and $2\times2$ (matching the compact SVD here because the
matrix has full column rank). The full and thin forms differ
whenever the matrix is not square, and the thin and compact forms whenever it
is rank-deficient. [Figure: Shapes of the SVD factors of an $m\times n$ matrix of rank $r$, drawn…](#fig_mdl-la-svd-forms) draws a $6\times4$ matrix of
rank 3, for which all three differ.

![Shapes of the SVD factors of an $m\times n$ matrix of rank $r$, drawn to scale for $m=6$, $n=4$, and $r=3$: (a) full, (b) thin, (c) compact, and (d) the dyadic sum of $r$ rank-one terms. Filled squares on the diagonal of $\boldsymbol{\Sigma}$ are positive singular values, and the dashed square is a zero singular value. The dashed parts of $\mathbf{U}$ and $\mathbf{V}^\top$ multiply only zeros of $\boldsymbol{\Sigma}$, so each smaller form drops some of them without changing the product.](img/mdl-la-svd-forms.svg)

<a id="fig_mdl-la-svd-forms" name="fig_mdl-la-svd-forms"></a>

**The dyadic sum.** Multiplying out the compact SVD column by row expresses
$\mathbf{A}$ as a weighted sum of rank-one matrices, often called *dyads*:

$$
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top.
$$

<p align="right">(33.5.3)</p>

<a id="eq_mdl-svd-dyadic" name="eq_mdl-svd-dyadic"></a>

Each term $\mathbf{u}_i\mathbf{v}_i^\top$ is the outer product of an output
direction and an input direction, scaled by its singular value, and the terms are
already sorted from heaviest to lightest. For the shear,
$\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$,
splitting the matrix into one piece of weight $1.618$ and a second of weight
$0.618$. Keeping only the heaviest pieces is the idea behind low-rank
approximation in [Best Low-Rank Approximation](#subsec_mdl-eckart-young).

#### Existence <a id="subsec_mdl-svd-via-ata" name="subsec_mdl-svd-via-ata"></a>

Where do the $\sigma_i$, $\mathbf{v}_i$, and $\mathbf{u}_i$ come from, and why
should the output directions come out orthonormal? The spectral theorem of
[The Spectral Theorem](#subsec_mdl-spectral-theorem) guarantees that every symmetric matrix has
an orthonormal basis of eigenvectors with real eigenvalues. We can apply it to
the *Gram matrix* $\mathbf{A}^\top\mathbf{A}$, the $n\times n$ matrix of dot
products between the columns of $\mathbf{A}$. This matrix is symmetric, and it
is positive semidefinite ([Positive Definiteness](#subsec_mdl-psd)) because
$\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$
for every vector $\mathbf{x}$.

**Proof of [Eq. 33.5.1](#eq_mdl-svd) (existence).** By the spectral theorem,
$\mathbf{A}^\top\mathbf{A}$ has an orthonormal basis of eigenvectors
$\mathbf{v}_1,\ldots,\mathbf{v}_n$ with eigenvalues
$\lambda_1\ge\cdots\ge\lambda_n$. Every eigenvalue is non-negative because
$\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$.
Define

$$
\sigma_i = \sqrt{\lambda_i}, \qquad r = \#\{i : \sigma_i > 0\} .
$$

Thus the singular values are the square roots of the eigenvalues of the Gram
matrix, and $r$ counts the positive ones. For each $i\le r$, set
$\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$. The crucial check is that
these pushed-through vectors are automatically orthonormal, which follows from
$\mathbf{v}_j$ being an eigenvector of $\mathbf{A}^\top\mathbf{A}$ and the
$\mathbf{v}_i$ being orthonormal:

$$
\mathbf{u}_i^\top\mathbf{u}_j
  = \frac{1}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\,\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\delta_{ij}
  = \delta_{ij} .
$$

Orthonormality of the input frame therefore passes directly through
$\mathbf{A}^\top\mathbf{A}$ to the output frame. Next we check the dimensions.
Since the $r$ orthonormal vectors $\mathbf{u}_1,\ldots,\mathbf{u}_r$ lie in
$\mathbb{R}^m$, we have $r\le m$, and since there are $n$ eigenvalues in total,
$r\le n$; hence $r\le\min(m,n)$, and $\lambda_i=0$ for every $i>r$. Complete
$\mathbf{u}_1,\ldots,\mathbf{u}_r$ to an orthonormal basis
$\mathbf{u}_1,\ldots,\mathbf{u}_m$ of $\mathbb{R}^m$ (for example, by applying
Gram--Schmidt to any completion). For $r<i\le n$,
$\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, so $\mathbf{A}\mathbf{v}_i=\mathbf{0}$.
Comparing $\mathbf{A}\mathbf{V}$ with $\mathbf{U}\boldsymbol{\Sigma}$ column by
column, column $i$ of $\mathbf{U}\boldsymbol{\Sigma}$ is $\sigma_i\mathbf{u}_i$
for $i\le\min(m,n)$ (which vanishes when $i>r$) and $\mathbf{0}$ for $i>m$
(where $\boldsymbol{\Sigma}$ has no diagonal entry). In every case, column $i$
of $\mathbf{A}\mathbf{V}$ matches column $i$ of $\mathbf{U}\boldsymbol{\Sigma}$.
Hence $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, and
right-multiplying by $\mathbf{V}^\top=\mathbf{V}^{-1}$ yields
$\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

This proof is also a recipe: diagonalize the symmetric matrix
$\mathbf{A}^\top\mathbf{A}$, take square roots to get the singular values, and
map the eigenvectors through $\mathbf{A}$ to obtain the left singular vectors.

Let us work through the shear by hand to see every step in action. For
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, the
Gram matrix is
$\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$.
It has trace 3 and determinant 1, so its characteristic polynomial is
$\lambda^2-3\lambda+1$, giving eigenvalues $(3\pm\sqrt5)/2$. Introducing the
golden ratio $\varphi=(1+\sqrt5)/2$, which satisfies $\varphi^2=\varphi+1$,
these eigenvalues simplify neatly to $\varphi^2$ and $\varphi^{-2}$. The
singular values are therefore $\sigma_1=\varphi\approx1.618$ and
$\sigma_2=1/\varphi\approx0.618$, and their product is $1=|\det\mathbf{T}|$.

Now we find the singular vectors. For the first right singular vector $(x,y)$,
the first row of
$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ reads
$(1-\varphi^2)x+y=0$; using $\varphi^2-1=\varphi$ gives $y=\varphi x$, so
$\mathbf{v}_1\propto(1,\varphi)$. Applying $\mathbf{T}$ yields
$\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$, so
$\mathbf{u}_1\propto(\varphi,1)$. Both vectors have length
$\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, giving
$\mathbf{v}_1\approx(0.526,0.851)$ at angle $\arctan\varphi=58.3^\circ$ and
$\mathbf{u}_1\approx(0.851,0.526)$ at $31.7^\circ$. The second pair follows by
orthogonality, $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ and
$\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$, and indeed
$\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$
since $(1-\varphi)\varphi=-1$. Both $\mathbf{V}$ and $\mathbf{U}$ are
rotations
$\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$,
so the shear factors as

$$
\mathbf{T} = \begin{bmatrix} 1 & 1\\ 0 & 1\end{bmatrix}
= \mathbf{R}_{31.7^\circ}
  \begin{bmatrix} \varphi & 0\\ 0 & 1/\varphi\end{bmatrix}
  \mathbf{R}_{58.3^\circ}^\top .
$$

<p align="right">(33.5.4)</p>

<a id="eq_mdl-shear-svd" name="eq_mdl-shear-svd"></a>

Geometrically, the shear rotates the plane by $-58.3^\circ$, stretches it by
$1.618$ along the $x$-axis and $0.618$ along the $y$-axis, and rotates it back
by only $31.7^\circ$. The two angles sum to $90^\circ$ because $\mathbf{u}_1$
is simply $\mathbf{v}_1$ with its coordinates swapped, reflecting the symmetry
$\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ for the swap matrix
$\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$.

Does NumPy's `np.linalg.svd` agree with our hand calculation? Because singular
vectors are only determined up to sign ([Uniqueness and the Largest Stretch](#subsec_mdl-svd-uniqueness)),
the cell below stores the shear as `A` and first fixes signs so that
$\mathbf{u}_1$ lies in the first quadrant and $\mathbf{U}$ is a proper rotation.

<a id="svd-defective-shear" name="svd-defective-shear"></a>

```python
A = np.array([[1., 1.], [0., 1.]])
U, s, Vt = np.linalg.svd(A)
if U[0, 0] < 0:                         # joint sign choice: u_1 in the first quadrant
    U[:, 0], Vt[0] = -U[:, 0], -Vt[0]
if np.linalg.det(U) < 0:                # joint sign choice: U a rotation (then so is V)
    U[:, 1], Vt[1] = -U[:, 1], -Vt[1]
phi = (1 + np.sqrt(5)) / 2
print('singular values', s.round(4), '  phi, 1/phi', np.array([phi, 1 / phi]).round(4))
print('U =', U.round(3).tolist(), '  Vt =', Vt.round(3).tolist())
print('angles of u_1, v_1 (degrees):', np.degrees(np.arctan2(U[1, 0], U[0, 0])).round(1),
      np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0])).round(1))
print('A v_1 = sigma_1 u_1:', np.allclose(A @ Vt[0], s[0] * U[:, 0]),
      '  sigma_1 sigma_2 =', s.prod().round(6))
```

It matches: the library returns $\varphi$ and $1/\varphi$ together with the two
rotations of [Eq. 33.5.4](#eq_mdl-shear-svd).

The same construction works unchanged for a rectangular matrix. Consider the
$3\times2$ matrix with rows $(3,1)$, $(1,3)$, and $(0,2)$. Its Gram matrix is
$\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, with
eigenvalues $12\pm\sqrt{40}$. The next cell carries out the proof's three steps
directly (eigenvectors of $\mathbf{A}^\top\mathbf{A}$, square roots, and
$\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) and compares the result against
`np.linalg.svd`.

<a id="svd-verify" name="svd-verify"></a>

```python
A = np.array([[3., 1.], [1., 3.], [0., 2.]])
lam, V = np.linalg.eigh(A.T @ A)
lam, V = lam[::-1], V[:, ::-1]                     # descending order
sigma = np.sqrt(lam)
U = A @ V / sigma                                   # u_i = A v_i / sigma_i
U_lib, s_lib, Vt_lib = np.linalg.svd(A, full_matrices=False)
print('sigma from eigh:', sigma.round(5), '  from svd:', s_lib.round(5))
print('U orthonormal:', np.allclose(U.T @ U, np.eye(2)), '  same U, V up to sign:',
      np.allclose(abs(U), abs(U_lib)), np.allclose(abs(V), abs(Vt_lib.T)))
print('rebuild error:', np.linalg.norm((U * sigma) @ V.T - A).round(12))
```

Both routes yield $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ and
$\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$. As the proof promised, the
pushed-through vectors $\mathbf{u}_i$ come out orthonormal, and both $\mathbf{U}$
and $\mathbf{V}$ agree with the library's output up to sign.

#### Uniqueness and the Largest Stretch <a id="subsec_mdl-svd-uniqueness" name="subsec_mdl-svd-uniqueness"></a>

Is the SVD of a matrix unique? The singular *values* are always unique, because
they are the square roots of the eigenvalues of $\mathbf{A}^\top\mathbf{A}$,
which $\mathbf{A}$ determines completely. The singular *vectors*, by contrast,
have three kinds of freedom:

* For a simple (unrepeated) $\sigma_i>0$, the only choice is a joint sign flip
  $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$. Both vectors
  must flip together, because flipping only one side would violate
  $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$.
* For a repeated singular value $\sigma>0$ with index set $\mathcal{I}$, the
  columns $\mathbf{V}_{\mathcal I}$ may be rotated by any orthogonal matrix
  $\mathbf{Q}$ of matching size, becoming $\mathbf{V}_{\mathcal I}\mathbf{Q}$,
  provided $\mathbf{U}_{\mathcal I}$ is rotated by the *same* $\mathbf{Q}$ to
  preserve $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$.
* For $\sigma=0$, the null-space vectors $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$
  and left-null-space vectors $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ can be
  rotated completely independently, since they do not appear in the dyadic
  sum [Eq. 33.5.3](#eq_mdl-svd-dyadic).

This freedom explains why two numerical libraries, or even the same library on
two different machines, may return opposite signs for the singular vectors, and
why our code cells fix a sign convention before printing vectors.

Beyond factoring $\mathbf{A}$, the top singular value has a direct geometric
meaning: it is the largest factor by which $\mathbf{A}$ can stretch any unit
vector,

$$
\sigma_1 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \|\mathbf{A}\|_2 .
$$

<p align="right">(33.5.5)</p>

<a id="eq_mdl-sigma1-variational" name="eq_mdl-sigma1-variational"></a>

This follows immediately from the Rayleigh proposition of
[The Rayleigh Quotient](#subsec_mdl-rayleigh), which states that over unit vectors $\mathbf{x}$,
the quadratic form $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ of a symmetric matrix
$\mathbf{S}$ is maximized by its top eigenvector with value equal to its top
eigenvalue. Taking $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, we see that
$\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$
is maximized at $\mathbf{x}=\mathbf{v}_1$ with value $\lambda_1=\sigma_1^2$.
Thus $\sigma_1$ is precisely the spectral norm $\|\mathbf{A}\|_2$ from
[Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra): for the shear, no unit vector is stretched by more
than $\varphi=1.618$, and $\mathbf{v}_1$ achieves that stretch. The remaining
singular values solve the same maximization problem once the earlier right
singular vectors are ruled out, a procedure called *deflation*:
$\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$.
In fact, Exercise [Norms and the maximum stretch](#ex_mdl-svd-low-rank-norms-singular-values)a reverses
this logic and constructs the entire SVD from the maximum stretch alone, without
invoking the spectral theorem.

#### Singular Values and Eigenvalues <a id="subsec_mdl-svd-eigenvalues" name="subsec_mdl-svd-eigenvalues"></a>

How do singular values relate to eigenvalues? Substituting [Eq. 33.5.1](#eq_mdl-svd)
into the two Gram matrices and using $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ and
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ gives

$$
\mathbf{A}^\top\mathbf{A} = \mathbf{V}\,\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top,
\qquad
\mathbf{A}\mathbf{A}^\top = \mathbf{U}\,\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top\,\mathbf{U}^\top .
$$

<p align="right">(33.5.6)</p>

<a id="eq_mdl-svd-gram" name="eq_mdl-svd-gram"></a>

Both expressions are symmetric eigendecompositions: the right singular vectors
are the eigenvectors of $\mathbf{A}^\top\mathbf{A}$, the left singular vectors
are the eigenvectors of $\mathbf{A}\mathbf{A}^\top$, and the squares
$\sigma_i^2$ are the nonzero eigenvalues that the two Gram matrices share. When
$\mathbf{A}$ is symmetric positive semidefinite, its SVD and eigendecomposition
coincide, with $\mathbf{U}=\mathbf{V}$.

For any other matrix, however, the two decompositions differ, and it is a common
mistake to assume that singular values equal eigenvalue magnitudes. Consider the
chapter's running matrix
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, whose
eigenvalues are $2\pm i$, both of modulus $\sqrt5\approx2.236$
([Section 33.3](#sec_mdl-eigendecompositions)). Its Gram matrix
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$
has trace 15 and determinant 25, yielding $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ and
therefore $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$, far from $2.236$.
Still, one clean identity links the two lists for every square matrix:

$$
|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| .
$$

The first equality holds because orthogonal matrices have determinant $\pm1$,
and the second because the determinant is the product of all eigenvalues. For a
$2\times2$ matrix with a conjugate pair of eigenvalues of common modulus
$|\lambda|$, this forces $|\lambda|=\sqrt{\sigma_1\sigma_2}$; here indeed
$\sqrt{3.618\cdot1.382}=\sqrt5$. The identity also recovers the volume
interpretation of the determinant from [Section 33.2](#sec_mdl-linear-maps): rotations
preserve area, so the diagonal stretch $\boldsymbol{\Sigma}$ accounts for the
entire change of area, and our running matrix maps the unit square to a
parallelogram of area $3.618\cdot1.382=5$.

**Computing the SVD in practice.** Although our existence proof constructs the
SVD from $\mathbf{A}^\top\mathbf{A}$, numerical libraries never form that
product. Forming $\mathbf{A}^\top\mathbf{A}$ squares the condition number
([The Condition Number](#subsec_mdl-condition-number)), which can wipe out small singular
values in floating-point arithmetic. Instead, libraries apply orthogonal
transformations directly to $\mathbf{A}$ to reduce it to bidiagonal form
(Golub--Kahan bidiagonalization) and then diagonalize that bidiagonal matrix
(Golub & Van-Loan, 1996).

#### The Four Fundamental Subspaces <a id="subsec_mdl-svd-subspaces" name="subsec_mdl-svd-subspaces"></a>

Which inputs does $\mathbf{A}$ collapse to zero, and which outputs can it reach?
In [Section 33.2](#sec_mdl-linear-maps), we named these sets the null space and the
column space, and defined the rank as the number of linearly independent
columns. Because $\mathbf{U}$ and $\mathbf{V}$ are invertible, multiplying by
them leaves all dimensions unchanged, so
$\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$, which
is simply the count of nonzero diagonal entries:

$$
\operatorname{rank}\mathbf{A} = \#\{i : \sigma_i > 0\} = r .
$$

<p align="right">(33.5.7)</p>

<a id="eq_mdl-rank-sigma" name="eq_mdl-rank-sigma"></a>

In other words, the rank counts the directions that survive without collapsing.
Paired with a rounding tolerance (below), counting singular values is the most
numerically reliable way to determine rank. It costs more than Gaussian
elimination, but it is far more stable: a perturbation $\mathbf{E}$, such as
floating-point rounding error, shifts no singular value by more than
$\|\mathbf{E}\|_2$ (Weyl's inequality in [Best Low-Rank Approximation](#subsec_mdl-eckart-young)). A
clear gap between large and tiny singular values can therefore be trusted.

Even better, splitting the singular vectors at the index $r$ gives explicit
orthonormal bases for all four fundamental subspaces of $\mathbf{A}$ directly
from the dyadic sum [Eq. 33.5.3](#eq_mdl-svd-dyadic):

* The **column space** (range) of $\mathbf{A}$ is
  $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$, because every
  output
  $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$
  is a linear combination of these vectors, and each one is attained via
  $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$.
* The **null space** of $\mathbf{A}$ is
  $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$, because by the
  same formula $\mathbf{A}\mathbf{x}=\mathbf{0}$ holds if and only if
  $\mathbf{v}_i^\top\mathbf{x}=0$ for every $i\le r$ (the $\mathbf{u}_i$ are
  independent and the $\sigma_i$ are positive), meaning $\mathbf{x}$ is
  orthogonal to $\mathbf{v}_1,\ldots,\mathbf{v}_r$.
* The **row space** (column space of $\mathbf{A}^\top$) is
  $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ and the **left null
  space** (null space of $\mathbf{A}^\top$) is
  $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$, by applying the
  same two arguments to
  $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, which
  simply swaps the roles of the $\mathbf{u}_i$ and $\mathbf{v}_i$.

This gives a remarkably clean picture of any linear map. The input space splits
into two orthogonal pieces: the $r$-dimensional row space and the
$(n-r)$-dimensional null space. Likewise, the output space splits into the
$r$-dimensional column space and the $(m-r)$-dimensional left null space. On the
row space, $\mathbf{A}$ maps each $\mathbf{v}_i$ to $\sigma_i\mathbf{u}_i$, a
one-to-one bijection onto the column space; everything in the null space is sent
to zero.

To see this in the simplest nontrivial case, consider the singular matrix
$\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ from
[Section 33.2](#sec_mdl-linear-maps). Its Gram matrix
$\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ has eigenvalues
25 and 0, so $\sigma_1=5$, $\sigma_2=0$, and $r=1$. The four subspaces are the
lines spanned by

$$
\mathbf{v}_1=\tfrac{1}{\sqrt5}(2,1),\quad
\mathbf{v}_2=\tfrac{1}{\sqrt5}(-1,2),\quad
\mathbf{u}_1=\tfrac{1}{\sqrt5}(1,2),\quad
\mathbf{u}_2=\tfrac{1}{\sqrt5}(-2,1),
\qquad
\mathbf{B} = 5\,\mathbf{u}_1\mathbf{v}_1^\top .
$$

Here the column space is the line $y=2x$ along $\mathbf{u}_1$, and the left null
space is the perpendicular line along $\mathbf{u}_2$. In the input plane, the
null space is the line along $(1,-2)$, perpendicular to the row $(2,1)$ that
spans the row space. [Figure: The four fundamental subspaces](#fig_mdl-la-svd-subspaces) illustrates the general
geometry; as we will see in [The Pseudoinverse and Least Squares](#subsec_mdl-pseudoinverse), the
pseudoinverse simply runs the bijection from the row space to the column space
in reverse.

![The four fundamental subspaces. $\mathbf{A}$ maps the row space $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ one-to-one onto the column space $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ by $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$, and maps the null space to zero. The pseudoinverse $\mathbf{A}^{+}$ (dashed) runs the map backwards, $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$, and sends the left null space to zero.](img/mdl-la-svd-subspaces.svg)

<a id="fig_mdl-la-svd-subspaces" name="fig_mdl-la-svd-subspaces"></a>

**Numerical rank.** In floating-point arithmetic, a matrix that is
mathematically rank-deficient cannot be relied on to have singular values that
are literally zero; rounding error typically leaves tiny values of order
$\epsilon_{\text{mach}}\sigma_1$ instead. In practice, rank is therefore decided with a threshold. NumPy's
`np.linalg.matrix_rank` counts singular values above
$\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$, a tolerance that scales naturally
with both the largest singular value and the matrix dimensions. Let us see what
the "zero" singular values of a $4\times4$ matrix of rank 2 actually look like.

<a id="svd-numerical-rank" name="svd-numerical-rank"></a>

```python
A = np.random.standard_normal((4, 2)) @ np.random.standard_normal((2, 4))   # rank <= 2
s = np.linalg.svd(A, compute_uv=False)
tol = s[0] * max(A.shape) * np.finfo(float).eps
print('singular values:', np.array2string(s, formatter={'float_kind': '{:.1e}'.format}))
print(f'tolerance {tol:.1e};  exact zeros: {(s == 0).sum()};  '
      f'numerical rank: {np.linalg.matrix_rank(A)}')
```

Two singular values are of order one, while the remaining two are pure rounding
noise: $10^{-15}$ or smaller, well below the tolerance. Rounding may happen to
leave one of them at exactly zero, but it rarely does so for both. Counting
exact zeros would therefore misreport the rank, whereas the threshold recovers
the true rank of 2.

### Low-Rank Approximation <a id="low-rank-approximation" name="low-rank-approximation"></a>

#### Best Low-Rank Approximation <a id="subsec_mdl-eckart-young" name="subsec_mdl-eckart-young"></a>

We can now return to the cat photograph from the start of the section: which
twenty rank-one pieces should we keep? The dyadic sum [Eq. 33.5.3](#eq_mdl-svd-dyadic)
already orders the pieces of $\mathbf{A}$ from heaviest to lightest, so the
natural candidate is to keep the first $k$ terms. This gives the *truncated
SVD*,

$$
\mathbf{A}_k = \sum_{i=1}^{k}\sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top .
$$

<p align="right">(33.5.8)</p>

<a id="eq_mdl-truncated-svd" name="eq_mdl-truncated-svd"></a>

The matrix $\mathbf{A}_k$ has rank at most $k$, and storing it requires only
$k$ singular values, $k$ columns of length $m$, and $k$ columns of length $n$,
for a total of $k(m+n+1)$ numbers instead of $mn$. For our $400\times500$
photograph with $k=20$, that is 18,020 numbers out of 200,000. Two questions
immediately arise: how large is the approximation error, and could some cleverer
rank-$k$ matrix do even better?

**Matrix norms as singular values.** To measure approximation error, we need a
matrix norm. The Frobenius norm from [Section 1.3](06_chapter_preliminaries.md#sec_linear-algebra),
$\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$, sums the squared lengths of the columns
of $\mathbf{A}$, which are the diagonal entries of $\mathbf{A}^\top\mathbf{A}$;
thus $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$.
Substituting the SVD and using the cyclic property of the trace
([Section 33.2](#sec_mdl-linear-maps)) to move $\mathbf{V}$ across, we find

$$
\|\mathbf{A}\|_F^2
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \operatorname{tr}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top\mathbf{V})
  = \sum_i \sigma_i^2 .
$$

<p align="right">(33.5.9)</p>

<a id="eq_mdl-frobenius-singular" name="eq_mdl-frobenius-singular"></a>

The Frobenius norm is therefore the square root of the sum of squared singular
values, which immediately tells us that multiplying on either side by an
orthogonal matrix never changes it. For the shear,
$1+1+0+1=3=\varphi^2+\varphi^{-2}$. Meanwhile, the spectral norm is simply the
largest singular value, $\|\mathbf{A}\|_2=\sigma_1$, by
[Eq. 33.5.5](#eq_mdl-sigma1-variational).

With both norms expressed in terms of singular values, we can state the central
approximation theorem of linear algebra.

**Theorem (Eckart--Young--Mirsky).** *Let $\sigma_i=0$ for $i>r$. For every
$k\ge0$, the smallest spectral-norm error attainable by a matrix of rank at
most $k$ is*

$$
\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_2 = \sigma_{k+1},
$$

<p align="right">(33.5.10)</p>

<a id="eq_mdl-eckart-young" name="eq_mdl-eckart-young"></a>

*and the smallest squared Frobenius error is
$\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$.
Both minima are attained at the truncated SVD $\mathbf{B}=\mathbf{A}_k$.*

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
vector by at least $\sigma_2$, so $\mathbf{A}-\mathbf{B}$ must stretch some
unit vector by at least $\sigma_2$ ([Figure: The dimension count behind Eckart--Young for $n=3$, $k=1$: the plane…](#fig_mdl-la-svd-dimension-count)).
The proof below simply carries this dimension count into $n$ dimensions.

![The dimension count behind Eckart--Young for $n=3$, $k=1$: the plane $\ker\mathbf{B}$ and the plane spanned by the top two right singular vectors must meet in a line. On that line $\mathbf{B}$ vanishes while $\mathbf{A}$ still stretches by at least $\sigma_2$.](img/mdl-la-svd-dimension-count.svg)

<a id="fig_mdl-la-svd-dimension-count" name="fig_mdl-la-svd-dimension-count"></a>

**Proof (spectral norm).** *First, the truncation achieves $\sigma_{k+1}$.* The
residual
$\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ is
already in compact SVD form with largest singular value $\sigma_{k+1}$, so
$\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ by
[Eq. 33.5.5](#eq_mdl-sigma1-variational). Likewise, [Eq. 33.5.9](#eq_mdl-frobenius-singular)
gives $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

*Second, no matrix of rank at most $k$ can do better.* If $k\ge r$ the error is
zero and there is nothing to prove, so assume $k<r$ and let
$\operatorname{rank}\mathbf{B}\le k$. By rank--nullity
([Section 33.2](#sec_mdl-linear-maps)), the null space $\mathcal{K}=\ker\mathbf{B}$
has dimension at least $n-k$. Meanwhile, the span
$\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ of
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
$\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ with $\sum_i c_i^2=1$. Then
$\mathbf{B}\mathbf{x}=\mathbf{0}$, and using
$\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ together with the orthonormality
of the $\mathbf{u}_i$,

$$
\|\mathbf{A}\mathbf{x}\|^2 = \Bigl\|\sum_{i\le k+1}c_i\sigma_i\mathbf{u}_i\Bigr\|^2
   = \sum_{i\le k+1} c_i^2\sigma_i^2
   \ge \sigma_{k+1}^2 \sum_{i\le k+1} c_i^2
   = \sigma_{k+1}^2 .
$$

Hence
$\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$.
$\blacksquare$

The geometry is worth repeating in one sentence: any rank-$k$ competitor
$\mathbf{B}$ must annihilate at least one direction inside the span of the top
$k+1$ right singular vectors, and $\mathbf{A}$ stretches every direction in that
span by at least $\sigma_{k+1}$. For the shear $\mathbf{T}$ with $k=1$, the
truncation
$\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$
misses by $1/\varphi=0.618$ in both norms (the residual has rank one, so its
spectral and Frobenius norms coincide), and no rank-one matrix can get closer.

To complete the theorem for the Frobenius norm, we first harvest a general
perturbation inequality from the spectral-norm bound we just proved.

**Lemma (Weyl's inequality for singular values).** *For any two matrices
$\mathbf{X},\mathbf{Y}$ of the same shape and indices $i,j\ge1$ with
$i+j-1\le\min(m,n)$,*

$$
\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y}) .
$$

<p align="right">(33.5.11)</p>

<a id="eq_mdl-weyl-singular" name="eq_mdl-weyl-singular"></a>

**Proof.** Let $\mathbf{X}_{i-1}$ and $\mathbf{Y}_{j-1}$ be the truncated SVDs
[Eq. 33.5.8](#eq_mdl-truncated-svd) (with $\mathbf{X}_0=\mathbf{0}$). Their sum
$\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ has rank at most $i+j-2$, so applying the
spectral-norm lower bound to $\mathbf{X}+\mathbf{Y}$ with $k=i+j-2$ gives
$\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$.
By the triangle inequality and the achievability half of Eckart--Young, the
right-hand side is at most
$\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$.
$\blacksquare$

In words, adding $\mathbf{Y}$ to $\mathbf{X}$ can lift the $(i+j-1)$-th
singular value above the $i$-th singular value of $\mathbf{X}$ by at most
$\sigma_j(\mathbf{Y})$. Setting $j=1$ and applying the inequality in both
directions shows that perturbing a matrix by $\mathbf{Y}$ moves no singular
value by more than $\|\mathbf{Y}\|_2$ (Horn & Johnson, 2012); Exercise
[Weyl perturbation bound](#ex_mdl-svd-low-rank-weyl-perturbation) works out the details.

**Proof (Frobenius norm).** Apply Weyl's lemma with
$\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$, and $j=k+1$.
Because $\operatorname{rank}\mathbf{B}\le k$, we have
$\sigma_{k+1}(\mathbf{B})=0$, which yields
$\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ for every $i\ge1$.
Squaring and summing over $i$, then applying [Eq. 33.5.9](#eq_mdl-frobenius-singular),

$$
\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i\ge1}\sigma_i(\mathbf{A}-\mathbf{B})^2
  \ge\sum_{i\ge1}\sigma_{k+i}(\mathbf{A})^2=\sum_{j>k}\sigma_j(\mathbf{A})^2 ,
$$

which the truncation $\mathbf{A}_k$ attains. $\blacksquare$

**Uniqueness of the minimizer.** One subtle difference separates the two norms.
In the spectral norm, the best rank-$k$ approximation is never unique when
$k\ge1$ and $\sigma_{k+1}>0$: for $\mathbf{A}=\operatorname{diag}(3,2,1)$ and
$k=1$, every matrix $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ with $|t|\le1$
gives $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$. In the Frobenius
norm, by contrast, $\mathbf{A}_k$ is the *unique* minimizer whenever
$\sigma_k>\sigma_{k+1}$ or $\sigma_{k+1}=0$ (in which case $\mathbf{A}_k=\mathbf{A}$)
(Golub & Van-Loan, 1996). This uniqueness is one reason principal component
analysis, which we meet next, is formulated in the Frobenius norm.

Let us now test the theorem on our $400\times500$ cat photograph. Eckart--Young
fixes the spectral error of every truncation at $\sigma_{k+1}$, but it does not
tell us how quickly the singular values of a real image decay, nor how much
worse a natural rank-$k$ competitor performs. The cell below loads
`img/cat1.jpg`, converts it to grayscale using standard luminance weights for
red, green, and blue, and builds the truncations with `np.einsum` (which
multiplies its inputs and sums over every index omitted after the arrow; since
row $i$ of `Vt` is $\mathbf{v}_i^\top$, `'i,mi,in->mn'` computes the dyadic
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

The spectral error matches $\sigma_{k+1}$ at every rank, as guaranteed, and
rank 20 stores just 9% of the numbers at an 8% relative error. In
[Figure: Eckart--Young on a $400\times500$ photograph](#fig_mdl-la-eckart-young), the cat appears as a bright blur at rank 1,
a recognizable silhouette with four paws at rank 5, and unmistakably a cat lying
on its back by rank 20. The left panel reveals why so few pieces suffice: over
the first hundred indices, the singular values decay roughly as a power law,
$\sigma_i\propto i^{-1.1}$.

![Eckart--Young on a $400\times500$ photograph. Left: the singular values fall roughly as a power law (log--log axes; the shaded band marks the twenty kept in the rank-20 panel). Right: the truncations $\mathbf{A}_k$ with their relative Frobenius error and the fraction $k(m+n+1)/mn$ of the original numbers they store.](img/mdl-la-eckart-young.svg)

<a id="fig_mdl-la-eckart-young" name="fig_mdl-la-eckart-young"></a>

**The energy ratio.** The Frobenius error formula gives a practical rule for
choosing $k$. The fraction of total squared "energy" $\sum_i\sigma_i^2$
retained by the rank-$k$ truncation is

$$
\frac{\sum_{i\le k}\sigma_i^2}{\sum_{i}\sigma_i^2}
  = 1 - \frac{\|\mathbf{A}-\mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2} ,
$$

<p align="right">(33.5.12)</p>

<a id="eq_mdl-energy-ratio" name="eq_mdl-energy-ratio"></a>

meaning the relative Frobenius error is the square root of one minus the energy
ratio. Retaining 95% of the energy thus corresponds to a relative error of
$\sqrt{0.05}\approx22\%$, while retaining 99% brings the error down to 10%. One
must read this ratio with care, however. On the photograph, $\sigma_1^2$ alone
accounts for 89% of the energy because a constant image has rank one (all rows
identical) and the photograph's average brightness is large, so the first dyad
mostly captures that mean. Rank 4 already retains 95% of the energy (at 21%
relative error), whereas once we subtract the mean pixel value, reaching 95%
requires rank 8 instead of 4 (as we verify in
[Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control)). Always check whether $\sigma_1$ is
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
independent with mean zero and standard deviation $\sigma_{\text{noise}}$. By
the Marchenko--Pastur law of [Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp) applied
to $\mathbf{N}\mathbf{N}^\top/n$, the singular values of a large noise matrix
concentrate inside the interval
$[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$.
Signal components whose singular values rise well above the upper edge stand out
cleanly from the noise bulk, while weaker ones disappear into it. For square
matrices with a known noise level, Gavish and Donoho proved that the
asymptotically optimal hard threshold is
$\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$,
sitting slightly above the noise edge $2\sqrt n\,\sigma_{\text{noise}}$
(Gavish & Donoho, 2014). Exercise
[Optimal hard threshold](#ex_mdl-svd-low-rank-optimal-hard-threshold)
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
$\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$. This objective
is a convex quadratic in $\mathbf{c}$, and its gradient
$-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ vanishes at the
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
$\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$
is maximized by the top eigenvector of $\mathbf{C}$, which is the top right
singular vector $\mathbf{v}_1$ of $\tilde{\mathbf{X}}$, with maximal variance
$\sigma_1^2/n$.*

**Proof.** Projecting a centered point onto $\mathbf{w}$ yields the scalar
coordinate $\tilde{\mathbf{x}}^\top\mathbf{w}$, whose empirical variance is
$\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$.
By the Rayleigh proposition of [The Rayleigh Quotient](#subsec_mdl-rayleigh), this quadratic
form is maximized by the top eigenvector of $\mathbf{C}$, with value
$\lambda_1(\mathbf{C})$. By [Eq. 33.5.6](#eq_mdl-svd-gram),
$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$,
so the eigenvectors of $\mathbf{C}$ are the right singular vectors
$\mathbf{v}_i$ of $\tilde{\mathbf{X}}$ and its eigenvalues are $\sigma_i^2/n$.
$\blacksquare$

Among unit vectors orthogonal to $\mathbf{v}_1$, the variance is maximized by
$\mathbf{v}_2$, and continuing inductively gives the top $k$ *principal
directions* $\mathbf{v}_1,\ldots,\mathbf{v}_k$, with component $i$ explaining
variance $\sigma_i^2/n$. Now check the reconstruction error. Projecting every
centered point onto $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$
corresponds to right-multiplying $\tilde{\mathbf{X}}$ by
$\mathbf{V}_k\mathbf{V}_k^\top$. Since $\mathbf{V}^\top\mathbf{V}_k$ selects
the first $k$ columns of the identity,

$$
\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top
  = \tilde{\mathbf{X}}_k .
$$

Projecting onto the top $k$ principal directions is therefore identical to
taking the rank-$k$ truncated SVD of the centered data. By Eckart--Young in the
Frobenius norm, no other projection, and indeed no other rank-$k$ matrix at all, can
reconstruct the centered points with smaller squared error. The discarded
variance $\sum_{i>k}\sigma_i^2/n$ equals the mean squared reconstruction error,
and the explained-variance ratio is simply the energy ratio
[Eq. 33.5.12](#eq_mdl-energy-ratio) of $\tilde{\mathbf{X}}$.

[Figure: A cloud of 300 points centered at $(1,0.6)$ with standard deviations…](#fig_mdl-la-pca) shows a cloud of 300 points with standard deviations
3 and 0.8 along axes rotated by $\pi/5=36^\circ$, together with its two
principal axes. In the population, the first direction holds
$9/9.64\approx93.4\%$ of the variance and aligns with the long axis. The cell
below checks how accurately a finite sample of 300 points recovers these values.

![A cloud of 300 points centered at $(1,0.6)$ with standard deviations 3 and 0.8 along axes rotated by $36^\circ$, and its principal axes drawn from the mean, each two standard deviations $2\sigma_i/\sqrt{n}$ long. The first axis points along the direction of largest variance.](img/mdl-la-pca.svg)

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
[Centering in PCA, and Fashion-MNIST](#ex_mdl-svd-low-rank-centering-pca) quantifies this effect.

### Solving Linear Systems with the SVD <a id="solving-linear-systems-with-the-svd" name="solving-linear-systems-with-the-svd"></a>

#### The Pseudoinverse and Least Squares <a id="subsec_mdl-pseudoinverse" name="subsec_mdl-pseudoinverse"></a>

A linear system $\mathbf{A}\mathbf{x}=\mathbf{b}$ with more equations than
unknowns generally has no exact solution, while one with fewer equations than
unknowns has infinitely many. In both situations, we look for the least-squares
solution introduced in [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops) (writing
the target as $\mathbf{b}$ instead of $\mathbf{y}$),

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2 ,
$$

and whenever multiple $\mathbf{x}$ achieve the same minimum residual, we choose
the one with the smallest norm.

Consider the simplest underdetermined example first: a single equation in two
unknowns, $x_1+x_2=2$. Its solutions form an entire line, and the residual is
zero everywhere on it. Which point on the line should we pick? Here
$\mathbf{A}=(1\;\;1)$, which has one nonzero singular value $\sigma_1=\sqrt2$,
right singular vector $\mathbf{v}_1=(1,1)/\sqrt2$, and $u_1=1$. The equation
fixes the coordinate of $\mathbf{x}$ along $\mathbf{v}_1$ to $\sqrt2$, while the
coordinate along the null-space direction $\mathbf{v}_2=(1,-1)/\sqrt2$ does not
affect the residual at all. Setting that free coordinate to zero yields $(1,1)$,
the foot of the perpendicular from the origin to the line, with norm $\sqrt2$;
every other solution $(1+t,1-t)$ has strictly larger squared norm $2+2t^2$
([Figure: Least squares with one equation and two unknowns](#fig_mdl-la-min-norm)).

![Least squares with one equation and two unknowns. Every point of the line solves $x_1+x_2=2$; the pseudoinverse returns the one closest to the origin, the foot of the perpendicular.](img/mdl-la-min-norm.svg)

<a id="fig_mdl-la-min-norm" name="fig_mdl-la-min-norm"></a>

The general rule simply inverts every nonzero singular value and transposes the
orthogonal factors. The *Moore--Penrose pseudoinverse* of $\mathbf{A}$ is

$$
\mathbf{A}^{+} = \mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top,
\qquad
\boldsymbol{\Sigma}^{+}_{ii} = \begin{cases} 1/\sigma_i & \sigma_i>0,\\ 0 & \sigma_i=0,\end{cases}
$$

<p align="right">(33.5.13)</p>

<a id="eq_mdl-pseudoinverse" name="eq_mdl-pseudoinverse"></a>

where $\boldsymbol{\Sigma}^{+}$ has shape $n\times m$, the transpose shape of
$\boldsymbol{\Sigma}$. Geometrically, $\mathbf{A}^{+}$ reverses every stretch
that can be reversed and sends the left null space to zero. For the shear,
$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$;
for $\mathbf{A}=(1\;\;1)$,
$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$, so
$\mathbf{A}^{+}\cdot2=(1,1)$.

**Proposition (minimum-norm least squares).** *Among all minimizers of
$\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$, the unique one of smallest norm is
$\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

**Proof.** Change variables to the singular bases by setting
$\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ and $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$.
Because $\mathbf{U}$ is orthogonal, it preserves Euclidean norms, so

$$
\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2
   = \|\mathbf{U}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})\|^2
   = \|\boldsymbol{\Sigma}\mathbf{y}-\mathbf{c}\|^2
   = \sum_{i\le r}(\sigma_i y_i - c_i)^2 + \sum_{i> r} c_i^2 .
$$

Rotating into the singular bases decouples the system into independent scalar
equations. The first sum is minimized term by term by setting $y_i=c_i/\sigma_i$
for $i\le r$. The second sum is a fixed constant, the component of $\mathbf{b}$
outside the column space, which no choice of $\mathbf{x}$ can reduce. Meanwhile,
the coordinates $y_i$ for $i>r$ do not enter the residual at all, and since
$\|\mathbf{x}\|=\|\mathbf{y}\|$, setting them to zero gives the unique minimizer
of smallest norm. That choice is $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$,
which translates back to
$\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$.
$\blacksquare$

In the singular bases, minimizing the residual and minimizing the norm govern
completely disjoint coordinates ($i\le r$ versus $i>r$), so both goals are
achieved simultaneously. When $\mathbf{A}$ is square and invertible, every
$\sigma_i$ is positive and
$\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$.
Yet the same formula also exposes the main danger of least squares: dividing by
a tiny $\sigma_i$ multiplies any noise in $\mathbf{b}$ along $\mathbf{u}_i$ by
$1/\sigma_i$.

Two standard remedies tame these unstable directions. *Ridge regression*
minimizes $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$ for
$\lambda>0$, giving
$\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$.
The *truncated pseudoinverse* $\mathbf{x}_k$ instead keeps only the first $k$
singular terms of $\mathbf{A}^{+}\mathbf{b}$. Substituting the SVD and noting
that
$\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$,
both solutions take a transparent filter form:

$$
\mathbf{x}_\lambda = \sum_{i\le r}\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,
   \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i,
\qquad
\mathbf{x}_k = \sum_{i\le k}\frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i .
$$

<p align="right">(33.5.14)</p>

<a id="eq_mdl-ridge-filter" name="eq_mdl-ridge-filter"></a>

Both start from the unregularized pseudoinverse terms
$\mathbf{u}_i^\top\mathbf{b}/\sigma_i$. Ridge regression scales component $i$ by
the smooth filter factor $\sigma_i^2/(\sigma_i^2+\lambda)$, which stays near 1
when $\sigma_i^2\gg\lambda$ and shrinks toward 0 when $\sigma_i^2\ll\lambda$;
truncation applies a sharp step function of 1 or 0. For $\lambda=1$, singular
values $3$, $1$, and $0.3$ receive filter factors $0.9$, $0.5$, and $0.083$. For
a linear model trained with squared loss, weight decay
([Section 2.7](07_chapter_linear-regression.md#sec_weight_decay)) is precisely ridge regression, and these filter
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
system. The first fits a line $b\approx x_1+x_2 t$ to the four observations
$\mathbf{b}=(6,5,7,10)$ at $t=1,2,3,4$; the second is our single equation
$x_1+x_2=2$.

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
$\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$
and $\mathbf{b}=(2,2.0001)$. Its exact solution is $\mathbf{x}=(1,1)$. Now
nudge $b_2$ by just $10^{-4}$, to $2.0002$: the solution jumps all the way to
$(0,2)$. A perturbation of roughly three parts in $10^5$ in the data has
completely changed the answer. The singular values of $\mathbf{K}$, roughly
$2.00005$ and $5\times10^{-5}$, tell us why.

The *condition number* of a matrix $\mathbf{A}$ of rank $r$ is the ratio of its
largest to its smallest nonzero singular value,

$$
\kappa(\mathbf{A}) = \frac{\sigma_1}{\sigma_r} .
$$

<p align="right">(33.5.15)</p>

<a id="eq_mdl-condition-number" name="eq_mdl-condition-number"></a>

Geometrically, $\kappa(\mathbf{A})$ measures how unevenly $\mathbf{A}$ stretches
different directions: for $\mathbf{K}$ it is about $4\times10^4$, whereas for
the shear it is only $\varphi^2\approx2.618$. When $\mathbf{A}$ is symmetric
positive definite, its singular values coincide with its eigenvalues, so
$\kappa=\lambda_{\max}/\lambda_{\min}$, recovering the condition number for
quadratic bowls in [The Rayleigh Quotient](#subsec_mdl-rayleigh). The next proposition shows
that $\kappa(\mathbf{A})$ is the exact worst-case amplification factor for
relative errors in a linear solve.

**Proposition (error amplification).** *Let $\mathbf{A}$ be square and
invertible, $\mathbf{A}\mathbf{x}=\mathbf{b}$ with $\mathbf{b}\ne\mathbf{0}$,
and let a perturbation $\delta\mathbf{b}$ shift the solution to
$\mathbf{x}+\delta\mathbf{x}$. Then*

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|},
$$

<p align="right">(33.5.16)</p>

<a id="eq_mdl-condition-bound" name="eq_mdl-condition-bound"></a>

*and for every $\mathbf{A}$ there exist $\mathbf{b}$ and $\delta\mathbf{b}$
that attain equality.*

**Proof.** From $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ we have
$\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. The largest singular value
of $\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ is
$1/\sigma_n$, so [Eq. 33.5.5](#eq_mdl-sigma1-variational) gives
$\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$. Likewise,
$\mathbf{b}=\mathbf{A}\mathbf{x}$ gives $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$.
Combining the two inequalities yields

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \frac{\sigma_1}{\sigma_n}\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}
   = \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|} .
$$

Equality holds in both bounds simultaneously when $\mathbf{b}=\mathbf{u}_1$
(making $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ as short as possible for a unit
right-hand side) and $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ (making
$\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ as large as possible
for a perturbation of size $\varepsilon$). $\blacksquare$

The relative error in the data is therefore amplified by at most $\kappa$. With
$\kappa=10^4$, a relative error of $10^{-8}$ in $\mathbf{b}$ can grow into
$10^{-4}$ in $\mathbf{x}$, costing four digits of accuracy. In our $2\times2$
example, the relative change in $\mathbf{b}$ is
$10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$, so the bound allows a relative
change of $1.41$ in $\mathbf{x}$, and the realized change is $1.0$. The
perturbation $(0,10^{-4})$ places $1/\sqrt2$ of its length along the most
amplified direction $\mathbf{u}_2\approx(1,-1)/\sqrt2$, while $\mathbf{b}$
points almost directly along $\mathbf{u}_1$.

At the ideal extreme, an orthogonal matrix has all singular values equal to 1,
so $\kappa=1$: rotations and reflections never amplify error. That is why
computing with the orthogonal factors $\mathbf{U}$ and $\mathbf{V}$ is
numerically safe, and why an orthogonally initialized weight matrix preserves
the norm of every input vector. At the opposite extreme, forming the Gram
matrix squares the condition number,

$$
\kappa(\mathbf{A}^\top\mathbf{A})=\kappa(\mathbf{A})^2 ,
$$

because [Eq. 33.5.6](#eq_mdl-svd-gram) is the SVD of $\mathbf{A}^\top\mathbf{A}$,
with singular values $\sigma_i^2$ (for any matrix $\mathbf{A}$ of any rank). For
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
least-squares objective $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$, the
Hessian is $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, whose level sets are
ellipsoids with semi-axes proportional to $1/\sigma_i$ along the $\mathbf{v}_i$.
The contours therefore have axis ratio $\kappa(\mathbf{A})$, while the Hessian
itself has condition number $\kappa(\mathbf{A})^2$. On such a narrow valley,
gradient descent zig-zags across the steep walls and makes slow progress along
the floor ([Figure: Gradient descent on a well-conditioned quadratic bowl…](#fig_mdl-la-condition)), at a convergence rate governed by
$\kappa(\mathbf{H})$ that we derive in
[Section 35.1](32_chapter_mdl-optimization.md#sec_mdl-gradient-based-optimization).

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
$8\cdot8192=65{,}536$, or just 0.39%. As [Figure: The LoRA architecture for one layer](#fig_mdl-la-lora) illustrates,
the frozen weight and the low-rank bypass act in parallel on the same input and
add their outputs.

![The LoRA architecture for one layer. The pretrained $\mathbf{W}$ (all $mn = 16.8$M parameters for $m=n=4096$) stays frozen; a parallel bypass first compresses the input to $k=8$ dimensions with $\mathbf{A}$ and then expands back with $\mathbf{B}$, so only $k(m+n) \approx 65.5$K parameters (about $0.39\%$) are trained. The two branches add: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. After training, $\mathbf{B}\mathbf{A}$ can be merged into $\mathbf{W}$, so deployment costs nothing extra.](img/mdl-la-lora.svg)

<a id="fig_mdl-la-lora" name="fig_mdl-la-lora"></a>

What does Eckart--Young tell us here, and what does it *not* tell us? If full
fine-tuning would produce an update with singular values
$\sigma_1\ge\sigma_2\ge\cdots$, then Eckart--Young guarantees that no rank-$k$
adapter can approximate that specific update closer than $\sigma_{k+1}$ in the
spectral norm or $(\sum_{i>k}\sigma_i^2)^{1/2}$ in the Frobenius norm. It does
*not* dictate which adapter gradient descent actually learns. LoRA succeeds
whenever *some* low-rank update achieves low loss—even if it is not the closest
rank-$k$ approximation to the full fine-tuning update. That such low-rank
solutions exist for many downstream tasks is the empirical discovery behind
LoRA. Exercise [Weyl perturbation bound](#ex_mdl-svd-low-rank-weyl-perturbation) bounds how much a
rank-$k$ adapter can perturb the singular values of $\mathbf{W}$.

#### Orthogonalized Updates <a id="subsec_mdl-orthogonalized-updates" name="subsec_mdl-orthogonalized-updates"></a>

The Muon optimizer (Jordan et al., 2024) updates a weight matrix not
along its raw momentum matrix $\mathbf{M}$, but along the *polar factor* of
$\mathbf{M}$, the matrix that keeps the singular vectors of $\mathbf{M}$ while
setting every nonzero singular value to 1. [Section 9.6](15_chapter_optimization.md#sec_muon) motivates and
develops the full optimizer; here we supply the two linear-algebraic tools it
relies on: what the polar factor is, and how to compute it using only matrix
multiplications.

**The polar decomposition.** For a square matrix $\mathbf{A}$, inserting
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ into the SVD splits it into an
orthogonal factor times a symmetric stretch:

$$
\mathbf{A}
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
  = (\mathbf{U}\mathbf{V}^\top)\,(\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \mathbf{Q}\,\mathbf{P}.
$$

<p align="right">(33.5.17)</p>

<a id="eq_mdl-polar" name="eq_mdl-polar"></a>

Here $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ is orthogonal (as a product of
orthogonal matrices) and $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$
is symmetric positive semidefinite with eigenvalues $\sigma_i$. Every square
matrix thus decomposes into a symmetric stretch followed by an orthogonal map,
the matrix analogue of writing a complex number in polar form as
$z=e^{i\theta}|z|$. Note that $\mathbf{Q}$ need not be a pure rotation: when
$\mathbf{A}$ is invertible, $\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$,
so $\mathbf{Q}$ includes a reflection whenever $\det\mathbf{A}<0$. For the
shear $\mathbf{T}$, [Eq. 33.5.4](#eq_mdl-shear-svd) yields
$\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$
(since $\tan26.6^\circ=\tfrac12$) and
$\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$.
Checking the product confirms
$\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$
and $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

For a rectangular matrix $\mathbf{M}$ with thin SVD
$\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, the polar factor is
still $\mathbf{U}\mathbf{V}^\top$: it shares the singular vectors of
$\mathbf{M}$ and has all singular values equal to 1, so its columns (when
$m\ge n$) or its rows (when $m\le n$) are orthonormal. When $\mathbf{M}$ is
rank-deficient ($r<\min(m,n)$), the polar factor is not unique, and the natural
canonical choice is $\mathbf{U}_r\mathbf{V}_r^\top$ from the compact SVD.
Exercise [Polar factor and Procrustes](#ex_mdl-svd-low-rank-polar-procrustes) shows that for a square
matrix, $\mathbf{U}\mathbf{V}^\top$ is also the closest orthogonal matrix to
$\mathbf{A}$ in the Frobenius norm.

**Odd polynomials of a matrix.** Computing a full SVD of every weight matrix at
every training step would be prohibitively slow. Fortunately, we can transform
the singular values without touching the singular vectors using nothing more
than matrix multiplications.

**Proposition (odd polynomials act on singular values).** *Let
$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ be a thin SVD and
let $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ be an odd polynomial. Then*

$$
p(\mathbf{X}) := \sum_j c_j\,\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j
  = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top .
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
[Newton--Schulz basin](#ex_mdl-svd-low-rank-newton-schulz-basin)). Scaling the initial matrix
as $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ guarantees that every singular
value starts inside $(0,1]$, because $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$.
Any zero singular value stays zero (since $p(0)=0$), so a rank-deficient
$\mathbf{M}$ converges cleanly to $\mathbf{U}_r\mathbf{V}_r^\top$.

How many iterations does this take? Near 0, $p(\sigma)\approx\tfrac32\sigma$,
so a small singular value $s$ grows by a factor of $3/2$ per step and needs
roughly $\log_{3/2}(1/s)$ steps to reach order one. Near 1, expanding gives
$p(1-e)=1-\tfrac32e^2+\tfrac12e^3$: the error roughly squares at every step,
shrinking from order one to $10^{-6}$ in about four additional steps. Gluing
the two phases together predicts roughly $\log_{3/2}(1/s_{\min})+4$ steps,
governed by the smallest normalized singular value
$s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$. Let us test this rough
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
Because $s_{\min}$ varies across random draws, so does the step count; a nearly
rank-deficient $\mathbf{M}$ takes longer. In practice, Muon replaces the cubic
with a tuned quintic polynomial that trades exact convergence to 1 for speed
([Orthogonalization by Newton–Schulz](15_chapter_optimization.md#subsec_muon-newton-schulz)).

#### Measuring and Controlling the Spectrum <a id="subsec_mdl-spectrum-control" name="subsec_mdl-spectrum-control"></a>

Our third question asks how much a linear layer can stretch its input, and the
largest singular value answers it directly. More broadly, the full singular
spectrum tells us whether a matrix is truly close to low rank. Modern
training recipes therefore bound, inspect, and approximate singular values
without ever paying for a full SVD.

**Spectral normalization.** By [Eq. 33.5.5](#eq_mdl-sigma1-variational), a linear
layer $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ satisfies
$\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$,
with equality whenever $\mathbf{x}-\mathbf{x}'$ aligns with $\mathbf{v}_1$. The
smallest constant bounding how much a map can amplify input differences is its
*Lipschitz constant*, so here the Lipschitz constant is simply
$\sigma_1=\|\mathbf{W}\|_2$. Dividing $\mathbf{W}$ by $\sigma_1$ caps the
layer's stretch at 1, a technique that stabilizes the training of GAN
discriminators (Miyato et al., 2018). Rather than computing a
full SVD, $\sigma_1$ is estimated via power iteration on
$\mathbf{W}^\top\mathbf{W}$ ([Power Iteration](#subsec_mdl-power-iteration)). In
practice, one alternates $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ and
$\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$, normalizing at each half-step;
together they perform one multiplication by $\mathbf{W}^\top\mathbf{W}$, with
$\|\mathbf{W}\mathbf{v}\|$ as the estimate of $\sigma_1$. Each round pulls
$\mathbf{v}$ closer to $\mathbf{v}_1$, shrinking the error by roughly
$(\sigma_2/\sigma_1)^2$. Miyato et al. (2018) found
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
[Randomized range finder](#ex_mdl-svd-low-rank-randomized-range-finder) implements this algorithm
along with a power-iteration refinement for slowly decaying spectra, and
[Further Reading](#sec_mdl-linear-algebra-further-reading) places it in the broader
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
input basis $\{\mathbf{v}_i\}$ and an orthonormal output basis
$\{\mathbf{u}_i\}$ between which it acts as a simple list of non-negative
stretches, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ with
$\sigma_1\ge\sigma_2\ge\cdots\ge0$. The factorization follows from applying the
spectral theorem to the Gram matrix $\mathbf{A}^\top\mathbf{A}$, with
$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

From that single ordered list of singular values, five core quantities fall out
at once: the rank (the number of positive $\sigma_i$), the spectral and
Frobenius norms ($\|\mathbf{A}\|_2=\sigma_1$ and
$\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), the optimal rank-$k$ approximation
given by the truncated SVD $\mathbf{A}_k$ (Eckart--Young, which becomes
principal component analysis on centered data), the Moore--Penrose
pseudoinverse $\mathbf{A}^{+}$ that returns the minimum-norm least-squares
solution, and the condition number $\kappa=\sigma_1/\sigma_r$ that bounds
relative error amplification. In deep learning, the same singular spectrum sizes
low-rank fine-tuning adapters, defines the polar factor used by Muon, and gives
the Lipschitz constant controlled by spectral normalization.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_mdl-svd-low-rank-norms-singular-values" name="ex_mdl-svd-low-rank-norms-singular-values"></a>**Norms and the maximum stretch.** The text obtained
   [Eq. 33.5.5](#eq_mdl-sigma1-variational) from the spectral theorem. The maximum
   stretch can also build the SVD on its own.
    1. Let $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$, assume
       $\sigma_1>0$, and build an SVD without the spectral theorem. (i) Show
       that the maximum is attained at some unit $\mathbf{v}_1$, and set
       $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$. (ii) For a unit
       $\mathbf{w}\perp\mathbf{v}_1$, the function
       $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ has a
       maximum at $t=0$, so its derivative there vanishes. Deduce
       $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$: $\mathbf{A}$ maps
       $\mathbf{v}_1^\perp$ into $\mathbf{u}_1^\perp$. (iii) Recurse on the
       restriction of $\mathbf{A}$ to $\mathbf{v}_1^\perp$. Where did
       compactness of the unit sphere enter?
    1. Show that
       $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$
       with $r = \operatorname{rank}\mathbf{A}$. Which matrices attain
       equality on each side?
    1. The ratio $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ is called the *stable
       rank* of $\mathbf{A}$; by (b) it lies between 1 and
       $\operatorname{rank}\mathbf{A}$. Compute it in closed form for the
       decaying spectrum $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ (a geometric
       series), and show that rank 18 is needed to hold 95% of the energy of
       this spectrum. Then estimate the stable rank of the $400\times500$ Gaussian
       matrix of [Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control) from
       $\|\mathbf{G}\|_F^2\approx mn$ and $\sigma_1\approx\sqrt m+\sqrt n$,
       and compare it with the rank of about 270 that holds 95% of its
       energy. Why can the stable rank be far below the rank?

1. <a id="ex_mdl-svd-low-rank-weyl-perturbation" name="ex_mdl-svd-low-rank-weyl-perturbation"></a>**Weyl perturbation bound.** An update $\boldsymbol{\Delta}$, for instance
   a rank-$k$ LoRA update $\mathbf{B}\mathbf{A}$ (the paper's letters),
   changes the singular values of a weight matrix $\mathbf{W}$. The Weyl
   inequality [Eq. 33.5.11](#eq_mdl-weyl-singular), proved in
   [Best Low-Rank Approximation](#subsec_mdl-eckart-young), limits how far they move.
    1. Set $j = 1$ in [Eq. 33.5.11](#eq_mdl-weyl-singular) and apply the inequality
       in both directions to derive
       $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$
       for every $i$.
    1. Take $\mathbf{W} = \operatorname{diag}(1, 2)$ and
       $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$. Compute the
       singular values of $\mathbf{W}+\boldsymbol{\Delta}$ and compare each
       change with $\sigma_1(\boldsymbol{\Delta})$.
    1. Now let $\operatorname{rank}\boldsymbol{\Delta}\le k$. The Frobenius
       proof in [Best Low-Rank Approximation](#subsec_mdl-eckart-young) applies
       [Eq. 33.5.11](#eq_mdl-weyl-singular) with $j = k+1$ to a matrix of rank at
       most $k$. Apply the same step to $\boldsymbol{\Delta}$ to obtain the
       interlacing inequalities
       $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ and
       $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$.
       Use them to show that the ranks of $\mathbf{W}+\boldsymbol{\Delta}$ and
       $\mathbf{W}$ differ by at most $k$, and that at most $k$ singular values
       of $\mathbf{W}+\boldsymbol{\Delta}$ exceed $\sigma_1(\mathbf{W})$,
       however large $\sigma_1(\boldsymbol{\Delta})$ is. Why does the bound of
       (a) not give these conclusions?

1. <a id="ex_mdl-svd-low-rank-centering-pca" name="ex_mdl-svd-low-rank-centering-pca"></a>[code] **Centering in PCA, and Fashion-MNIST.** Let the rows of
   $\mathbf{X}\in\mathbb{R}^{n\times d}$ be data points with mean row
   $\bar{\mathbf{x}}$ and covariance $\mathbf{C}$ as in the principal
   component analysis of [Principal Component Analysis](#subsec_mdl-pca).
    1. Show that
       $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Generate a cloud like the one of [Principal Component Analysis](#subsec_mdl-pca) (300 points
       with standard deviations 3 and 0.8 along axes rotated by $\pi/5$) and
       shift every point by $c\,(1,-1)/\sqrt2$ for $c\in\{0, 1, 3, 10, 30\}$.
       For each $c$, compute the top right singular vector of the
       *uncentered* data, its angle to the principal axis
       $(\cos\frac\pi5, \sin\frac\pi5)$, and the ratio
       $\sigma_1^2/\sum_i\sigma_i^2$.
    1. Use (a) to predict, from the eigenvalues of $\mathbf{C}$, the offset at
       which the top singular vector turns from the principal axis toward the
       mean.
    1. Use (a) again to approximate the ratio $\sigma_1^2/\sum_i\sigma_i^2$
       for large $c$, and find its limit as $c\to\infty$. At $c = 10$ the
       ratio is close to the centered explained-variance ratio. Does this
       agreement reflect the data or the chosen offset?
    1. Load the Fashion-MNIST test images of t-shirts and trousers through
       `d2l.FashionMNIST`, as in
       [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops), flatten them to
       vectors of length 784, center them, and compute the top two right
       singular vectors. Plot the two classes in the plane of the first two
       principal components. What fraction of the variance do these two
       directions hold? Compute the angle between $\mathbf{v}_1$ and the
       difference of the class means
       $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$,
       and explain why the two directions are close but not equal. Finally,
       reconstruct one t-shirt from its first 5, 20 and 50 components and
       report the relative error of each.

1. <a id="ex_mdl-svd-low-rank-ridgeless-gradient-descent" name="ex_mdl-svd-low-rank-ridgeless-gradient-descent"></a>[code] **Ridgeless limit and gradient descent.** An overparameterized
   linear model has more parameters than equations, so least squares has
   infinitely many minimizers. Part (a) holds for every shape and rank;
   (b) and (c) use $\mathbf{A}\in\mathbb{R}^{m\times n}$ with $m < n$.
    1. Use the filter form [Eq. 33.5.14](#eq_mdl-ridge-filter) to show that
       $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$
       as $\lambda\to0^{+}$, for a matrix $\mathbf{A}$ of any shape and
       rank. Why does $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ not
       exist when $m<n$?
    1. Gradient descent on $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$
       with step size $0 < \eta < 2/\sigma_1^2$ updates
       $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$.
       Show that $\mathbf{x}_t-\mathbf{x}_0$ stays in the row space of
       $\mathbf{A}$ and that $\mathbf{x}_t$ converges to
       $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$.
       Which solution does the initialization $\mathbf{x}_0 = \mathbf{0}$
       select?
    1. Check (a) and (b) for a $20\times50$ Gaussian $\mathbf{A}$ and a
       Gaussian $\mathbf{b}$: run gradient descent from $\mathbf{x}_0 = \mathbf{0}$
       and from a random $\mathbf{x}_0$, and compare both limits and their
       norms with $\mathbf{A}^{+}\mathbf{b}$.

1. <a id="ex_mdl-svd-low-rank-newton-schulz-basin" name="ex_mdl-svd-low-rank-newton-schulz-basin"></a>[code] **Newton--Schulz basin.** The Newton--Schulz iteration
   $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
   of [Orthogonalized Updates](#subsec_mdl-orthogonalized-updates) starts from
   $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$.
    1. Let $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ be a
       thin SVD. Show directly, without [Eq. 33.5.18](#eq_mdl-odd-polynomial), that
       one step produces $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$
       with $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ applied to every diagonal
       entry.
    1. Show that $(0,\sqrt3)$ is the immediate basin of 1: $p$ maps it into
       $(0, 1]$, and the iterates $p(p(\cdots p(\sigma_0)))$ converge to 1
       for every $\sigma_0\in(0,\sqrt3)$. Show that some starting values
       beyond $\sqrt3$ also reach 1 (try $2.15$) and others do not (try 2).
       Expand $p(1-e)$ in powers of $e$. How fast does the distance to 1
       shrink once it is small?
    1. For a $6\times4$ Gaussian $\mathbf{M}$, count the steps until
       $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ when the
       iteration starts from $\mathbf{M}/c$ with $c = \|\mathbf{M}\|_F$ and
       with $c = \sigma_1(\mathbf{M})$. Compare both counts with
       $\log_{3/2}(1/s_{\min})+4$, where $s_{\min}$ is the smallest singular
       value after scaling. Why does Muon divide by $\|\mathbf{M}\|_F$
       although $\sigma_1(\mathbf{M})$ saves a step?
    1. Start the iteration from $\mathbf{M}/c$ with
       $c = \sigma_1(\mathbf{M})/2$ and with $c = \sigma_1(\mathbf{M})/2.5$.
       What does it converge to in each case? Explain both outcomes with the
       polynomial $p$ of (b).

1. <a id="ex_mdl-svd-low-rank-polar-procrustes" name="ex_mdl-svd-low-rank-polar-procrustes"></a>[code] **Polar factor and Procrustes.** ● The polar decomposition
   [Eq. 33.5.17](#eq_mdl-polar) writes a square matrix as
   $\mathbf{A} = \mathbf{Q}\mathbf{P}$ with $\mathbf{Q}$ orthogonal and
   $\mathbf{P}$ symmetric positive semidefinite.
    1. Show that $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ is
       determined by $\mathbf{A}$, and that $\mathbf{Q}$ is determined by
       $\mathbf{A}$ when $\mathbf{A}$ is invertible. Give two different polar
       decompositions of $\operatorname{diag}(1, 0)$.
    1. Show that $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ is an orthogonal
       matrix closest to $\mathbf{A}$ in the Frobenius norm. Reduce the
       problem to maximizing $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$
       over orthogonal $\mathbf{R}$.
    1. Two embedding spaces that differ by a rotation can be aligned from
       paired points $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ by
       minimizing $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ over orthogonal
       $\mathbf{R}$. Use (b) to show that the minimizer is the polar factor of
       $\mathbf{Y}\mathbf{X}^\top$. Test it with $d = 50$, $N = 1000$, a random
       orthogonal $\mathbf{R}$ (the $\mathbf{Q}$ factor of a QR decomposition
       of a Gaussian matrix), Gaussian $\mathbf{X}$, and
       $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, where $\mathbf{E}$ has
       i.i.d. $\mathcal{N}(0, s^2)$ entries for $s\in\{0, 0.1, 1, 3\}$.
       Compare $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$ for this estimate
       and for the unconstrained least-squares estimate
       $\mathbf{Y}\mathbf{X}^{+}$.

1. <a id="ex_mdl-svd-low-rank-randomized-range-finder" name="ex_mdl-svd-low-rank-randomized-range-finder"></a>[code] **Randomized range finder.** ● The randomized SVD of
   [Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control) multiplies $\mathbf{A}$ by a Gaussian
   $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, orthonormalizes
   $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ into $\mathbf{Q}$, and
   truncates the SVD of $\mathbf{Q}^\top\mathbf{A}$ to rank $k$.
    1. Implement it. Build $\mathbf{A}\in\mathbb{R}^{1000\times500}$ as
       $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$
       with random orthonormal $\mathbf{U}$ and $\mathbf{V}$, once with the
       fast decay $\sigma_i = e^{-i/5}$ and once with the slow decay
       $\sigma_i = 1/i$. For $k = 20$ and $p\in\{0, 5, 10\}$, divide the
       spectral-norm error of the rank-$k$ result by $\sigma_{k+1}$, the
       minimum of [Eq. 33.5.10](#eq_mdl-eckart-young), and average over 10 draws of
       $\boldsymbol\Omega$. Why does oversampling alone suffice for one
       spectrum but not for the other?
    1. Replace $\mathbf{Y}$ by
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ for
       $q\in\{1, 2\}$. How do the ratios change for each spectrum? Explain
       the effect of $q$ with the singular values of
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. How many products with
       $\mathbf{A}$ or $\mathbf{A}^\top$ does each variant cost?

1. <a id="ex_mdl-svd-low-rank-optimal-hard-threshold" name="ex_mdl-svd-low-rank-optimal-hard-threshold"></a>[code] **Optimal hard threshold.** ●● The threshold
   $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ of
   Gavish & Donoho (2014) follows from the behavior of a single signal
   component. Let $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$
   be $n\times n$, with unit vectors $\mathbf{u},\mathbf{v}$, $\theta > 0$,
   and $\mathbf{N}$ with i.i.d. Gaussian entries
   $\mathcal{N}(0, \sigma_{\text{noise}}^2)$. Write $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$
   and let $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ be the top singular
   triple of $\mathbf{A}$, with the sign of the pair chosen so that
   $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. As $n\to\infty$,
   Benaych-Georges & Nadakuditi (2012) show that $\sigma_1$ tends to the
   bulk edge $2\sqrt n\,\sigma_{\text{noise}}$ and the singular vectors become
   orthogonal to $\mathbf{u}$ and $\mathbf{v}$ when $x\le1$, and that for
   $x > 1$

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   The transition at $x = 1$ is the singular-value counterpart of the
   eigenvalue transition at $\beta = \sqrt c$ in exercise
   [Spikes above the bulk](#ex_mdl-eigendecomposition-spiked-covariance)
   of [Section 33.3](#sec_mdl-eigendecompositions).

    1. Two estimates of the signal $\theta\,\mathbf{u}\mathbf{v}^\top$ are
       the rank-one truncation $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$
       and the zero matrix. Express the squared Frobenius error of each in
       terms of $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ and
       $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. Use the limits to show that the truncation has the smaller asymptotic
       error exactly when $x > \sqrt3$, and that the singular value at
       $x = \sqrt3$ is $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$. Which
       signal strengths produce a singular value above the noise edge that
       should nevertheless be discarded?
    1. Check (a) and (b) for $n = 500$ and $\sigma_{\text{noise}} = 1/\sqrt n$,
       with $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ and 10 draws each: compare
       $\sigma_1$, the squared cosines, and both errors with their limits.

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

The nearest-mean rule of [The Nearest-Mean Classifier](#subsec_mdl-nearest-mean) classifies a test
image by comparing it with two class averages through a single dot product,
which forces the decision boundary to be a flat hyperplane. That simplicity
breaks down whenever a class is curved or split into clusters, as happens when
distinguishing t-shirts from shirts. Kernel methods keep the exact same
geometric rule and change only the inner product: we replace
$\mathbf{x}\cdot\mathbf{x}_i$ by a similarity function
$k(\mathbf{x},\mathbf{x}_i)$ that corresponds to a genuine inner product in
some other, possibly infinite-dimensional, feature space. The class average
becomes a mean in that hidden space, every training example votes with weight
$k(\mathbf{x},\mathbf{x}_i)$, and the resulting boundary can bend freely in the
original input space. Asking which training points actually need nonzero
weights leads directly to the support vector machine.
Scholkopf & Smola (2002) open their book with this very classifier and
build the full theory of kernel methods from it.

#### Random Projections <a id="random-projections" name="random-projections"></a>

In [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops), we saw that random
directions in high-dimensional space $\mathbb{R}^d$ are almost orthogonal to
one another. Surprisingly, that geometric quirk lets us shrink the dimension of
a dataset without looking at the data at all. The Johnson--Lindenstrauss lemma
(Johnson & Lindenstrauss, 1984) guarantees that for any collection of $n$
points, multiplying by a suitably scaled random Gaussian matrix into $k$
dimensions of order $\varepsilon^{-2}\log n$ preserves all $\binom{n}{2}$
pairwise distances within a factor of $1\pm\varepsilon$, with high probability.
Unlike principal component analysis ([Principal Component Analysis](#subsec_mdl-pca)), a random
projection is completely data-independent, and its target dimension $k$ does
not even depend on the ambient dimension $d$. The trick therefore pays off most
when $d$ is vastly larger than $\varepsilon^{-2}\log n$.
Dasgupta & Gupta (2003) give a remarkably short proof with explicit
constants, while Vershynin (2018) situates the lemma inside the broader
theory of concentration for random vectors.

#### Solving Linear Systems at Scale <a id="solving-linear-systems-at-scale" name="solving-linear-systems-at-scale"></a>

In [Solving Linear Systems in Practice](#subsec_mdl-numerical-issues), we solved linear systems via LU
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
([Power Iteration](#subsec_mdl-power-iteration)). When $\mathbf{A}$ is symmetric positive
definite, the conjugate gradient method of Hestenes & Stiefel (1952)
shrinks the error after $k$ steps by at least a factor of
$2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$ in the norm induced by
$\mathbf{A}$, where $\kappa$ is the condition number from
[The Condition Number](#subsec_mdl-condition-number). Golub & Van-Loan (1996) treat
conjugate gradient and its relatives in full detail.

#### Contraction Order and Tensor Decompositions <a id="contraction-order-and-tensor-decompositions" name="contraction-order-and-tensor-decompositions"></a>

The `einsum` notation of [Tensors and Einstein Summation](#subsec_mdl-einsum) specifies the mathematical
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
$\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$ (the CP decomposition), as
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
[The Characteristic Polynomial](#subsec_mdl-finding-eigenvalues), because the roots of a polynomial can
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

In [Pseudospectra](#subsec_mdl-pseudospectra), we saw that for a non-normal matrix,
eigenvalues inside the unit disc do not prevent large transient growth in
$\|\mathbf{A}^k\|_2$. The Kreiss matrix theorem turns the visual intuition of
pseudospectra into a quantitative bound. Defining the Kreiss constant as
$K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$, the
theorem brackets the worst-case power norm for any $n\times n$ matrix:
$K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$. You can
prove the lower bound in an exercise in [Section 33.4](#sec_mdl-spectra-in-practice);
the upper bound guarantees that a matrix whose pseudospectra hug the unit disc
closely cannot experience unbounded transient growth.
Trefethen & Embree (2005) develop this theory thoroughly, including its
classic application to fluid flows that transition to turbulence even when
every linearized eigenvalue is strictly stable.

#### Mixing Times and the Spectral Gap <a id="mixing-times-and-the-spectral-gap" name="mixing-times-and-the-spectral-gap"></a>

In the two-page Markov chain of [Section 33.3](#sec_mdl-eigendecompositions), the
distance to the stationary distribution shrinks by a factor of 4 at every click
because the second eigenvalue is $1/4$. How many steps does a general Markov
chain need to mix? For a reversible chain, let $\lambda_\star$ be the largest
modulus among all eigenvalues other than $1$. The number of steps required to
come within total variation distance $\varepsilon$ of the stationary
distribution is bounded both above and below by multiples of
$1/(1-\lambda_\star)$, where the constants depend on $\varepsilon$ and on the
smallest stationary probability. For a lazy chain—one that stays at its current
state with probability at least $1/2$—all eigenvalues are nonnegative, so
$\lambda_\star$ is simply the second eigenvalue $\lambda_2$. Cheeger's
inequality then links the spectral gap $1-\lambda_2$ from both sides to the
chain's *conductance*, the smallest probability flow leaving any subset
relative to its stationary mass. In other words, you can read the convergence
rate directly from the bottlenecks of the graph. Levin & Peres (2017)
present this theory with great clarity, alongside the convergence results that
[PageRank](#subsec_mdl-pagerank) cites from Horn & Johnson (2012).

#### Random Matrices and Trainable Depth <a id="random-matrices-and-trainable-depth" name="random-matrices-and-trainable-depth"></a>

In [Products of Jacobians](#subsec_mdl-jacobian-products), we observed that the spectral radii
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

The Marchenko--Pastur law of [Sample Covariance and the Marchenko--Pastur Law](#subsec_mdl-sample-covariance-mp)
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
whereas the Eckart--Young theorem ([Best Low-Rank Approximation](#subsec_mdl-eckart-young)) requires
knowing the entire matrix up front. Matrix completion bridges this gap by
minimizing the *nuclear norm* $\|\mathbf{Z}\|_*=\sum_i\sigma_i$, which serves
as a convex stand-in for matrix rank in the same way that the $\ell_1$ norm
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
a small core matrix $\mathbf{U}$. In [Best Low-Rank Approximation](#subsec_mdl-eckart-young), we saw
that the naive strategy of picking the columns with the largest norms loses
badly to the truncated SVD. Mahoney & Drineas (2009) show how to fix this:
sampling columns and rows according to their *leverage scores*, the squared
lengths of their projections onto the top singular vectors, gets within a small
constant factor of the Eckart--Young error with high probability.

More broadly, the randomized range finder of
[Measuring and Controlling the Spectrum](#subsec_mdl-spectrum-control) (Halko et al., 2011) is
one example of *sketching*: multiply a large matrix by a thin random matrix and
solve the problem on the much smaller sketch. Woodruff (2014) surveys
how this same idea accelerates least squares and regression, returning a
solution within a $1+\varepsilon$ factor of optimal from a sketch with far
fewer rows than the original dataset.

#### Adapter Variants <a id="adapter-variants" name="adapter-variants"></a>

LoRA ([Low-Rank Updates](#subsec_mdl-low-rank-updates)) initializes its low-rank update
$\mathbf{B}\mathbf{A}$ with $\mathbf{B}=\mathbf{0}$ and a random
$\mathbf{A}$, which means the earliest gradient steps see the input only
through a random $k$-dimensional subspace unrelated to the pretrained weight.
Several variants change this initialization or parameterization in simple ways.
PiSSA (Meng et al., 2024) initializes $\mathbf{B}\mathbf{A}$ to the
rank-$k$ truncated SVD of the pretrained weight and freezes the residual, so
fine-tuning immediately adapts the principal directions of the original matrix.
DoRA (Liu et al., 2024) decomposes each weight column into a scalar
magnitude and a unit direction, trains the magnitudes directly, and applies the
low-rank update only to the directions.

#### Low Rank in Attention <a id="low-rank-in-attention" name="low-rank-in-attention"></a>

Self-attention over a sequence of $n$ tokens forms an $n\times n$ score matrix,
and several efficient architectures in the attention chapters replace either
that matrix or its key--value cache with a low-rank factorization. Linear
attention ([Section 10.6](16_chapter_attention.md#sec_windowed-linear-attention)) expresses the attention
scores as feature dot products $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$,
capping the rank of the score matrix at the feature dimension. Multi-head
latent attention ([Axis 2: Low-Rank Key--Value Projections](17_chapter_transformers.md#subsec_kv-cache-low-rank)) (DeepSeek-AI, 2024) compresses
the cache by storing a single low-dimensional latent vector per token instead
of separate keys and values for every head. Linformer
(Wang et al., 2020) starts from the empirical observation that
trained attention matrices have rapidly decaying singular values, and projects
the keys and values along the sequence dimension down to a fixed length.

#### Steepest Descent under Other Norms <a id="steepest-descent-under-other-norms" name="steepest-descent-under-other-norms"></a>

In [Orthogonalized Updates](#subsec_mdl-orthogonalized-updates), we computed the polar factor
$\mathbf{U}\mathbf{V}^\top$ of a gradient matrix. Geometrically, this matrix is
the steepest-descent direction when step sizes are measured in the spectral
norm rather than the Euclidean norm. Bernstein & Newhouse (2024) turn that
observation into a unifying lens for deep-learning optimizers: with their
moving averages turned off, Adam reduces to sign descent (steepest descent
under the $\ell_\infty$ norm), while Shampoo reduces to steepest descent under
the spectral norm. From this viewpoint, choosing the right norm for each layer
is the core design decision, and the update rule follows automatically. The
spectral-norm optimizer built on this idea is developed in [Section 9.6](15_chapter_optimization.md#sec_muon).

### Books, Courses, and Notes <a id="books-courses-and-notes" name="books-courses-and-notes"></a>

**Books**

- [Mathematics for Machine Learning](https://mml-book.github.io/) by Deisenroth, Faisal, and Ong: a free textbook whose Chapters 2 (Linear Algebra), 3 (Analytic Geometry), and 4 (Matrix Decompositions) cover the material of this chapter from a machine-learning perspective.
- [Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares](https://web.stanford.edu/~boyd/vmls/) by Boyd and Vandenberghe: a free book with slides and code organized around least squares and data, pairing well with [Section 33.1](#sec_mdl-geometry-linear-algebraic-ops) and [Section 33.5](#sec_mdl-svd-low-rank).
- [Introduction to Linear Algebra, 6th ed.](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) and [Linear Algebra and Learning from Data](https://math.mit.edu/~gs/learningfromdata/) by Gilbert Strang: the classic introduction built around the column picture and the four fundamental subspaces, and its SVD-centered companion for data analysis and optimization.
- [Linear Algebra Done Right, 4th ed.](https://linear.axler.net/) by Sheldon Axler: a free, determinant-free treatment of eigenvalues, operators, and the spectral theorem ([Section 33.3](#sec_mdl-eigendecompositions)).
- [Numerical Linear Algebra](https://people.maths.ox.ac.uk/trefethen/text.html) by Trefethen and Bau: an accessible treatment of conditioning, stability, QR, and the floating-point algorithms behind `solve`, `eig`, and `svd`.

**Courses and Tutorials**

- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) and [MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) by Gilbert Strang: complete lecture courses with notes and problem sets.
- [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) by 3Blue1Brown and [Singular Value Decomposition](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) by Steve Brunton: visual lectures on linear maps, determinants, eigenvectors, and the SVD.
- [Linear Algebra Review and Reference](https://cs229.stanford.edu/section/cs229-linalg.pdf) by Kolter and Do (Stanford CS229) and [Immersive Linear Algebra](http://immersivemath.com/ila/index.html) by Ström, Åström, and Akenine-Möller.

[Discussions](https://d2l.discourse.group/t/36856)
