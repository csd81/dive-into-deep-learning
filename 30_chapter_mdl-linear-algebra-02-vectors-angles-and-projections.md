# Linear Algebra — Part 2 of 7

Part 2 of 7 of [Linear Algebra](30_chapter_mdl-linear-algebra.md).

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
   $\mathbf{x}$ to class $1$ when $\mathbf{w}\cdot\mathbf{x} + b \gt  0$, where
   $\mathbf{w} = \bar{\mathbf{x}}\_1 - \bar{\mathbf{x}}\_0$ and
   $b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}\_0 + \bar{\mathbf{x}}\_1)$.
    1. Suppose every training and test image undergoes the same transformation
       $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$, where $c \gt  0$,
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
       $(\bar{\mathbf{x}}\_i - \bar{\mathbf{x}}\_j)\cdot\mathbf{x} + b\_{ij} \gt  0$
       for $j \neq i$, and find $b\_{ij}$. Compare this with the pairwise
       boundaries
       $(\mathbf{w}\_i - \mathbf{w}\_j)\cdot\mathbf{x} + (b\_i - b\_j) = 0$ of a
       softmax layer: which choice of weights and biases makes a softmax layer
       reproduce the nearest-mean classifier?

1. <a id="ex_mdl-geometry-linear-algebraic-ops-projectors" name="ex_mdl-geometry-linear-algebraic-ops-projectors"></a>**Orthogonal and oblique projectors.**
    1. Let $\mathbf{P}$ satisfy $\mathbf{P}^2 = \mathbf{P}$ and
       $\mathbf{P}^\top = \mathbf{P}$. Show that for every $\mathbf{x}$,
       $\mathbf{P}\mathbf{x}$ lies in the column space of $\mathbf{P}$ and
       $\mathbf{x} - \mathbf{P}\mathbf{x}$ is orthogonal to it. Deduce via
       Pythagoras' theorem that $\mathbf{P}\mathbf{x}$ is the closest point in
       the column space, without invoking an orthonormal basis.
    1. The matrix $\mathbf{P}\_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\\\0&0\end{smallmatrix}\right)$
       satisfies $\mathbf{P}\_{\mathrm{o}}^2 = \mathbf{P}\_{\mathrm{o}}$ but is
       not symmetric. For $\mathbf{x} = (1, 1)$, compute
       $\mathbf{P}\_{\mathrm{o}}\mathbf{x}$ and the orthogonal projection of
       $\mathbf{x}$ onto the same column space (the first coordinate axis),
       along with the distance of each from $\mathbf{x}$. Along what direction
       does $\mathbf{P}\_{\mathrm{o}}$ project points?
    1. Show that any matrix $\mathbf{P}$ with $\mathbf{P}^2 = \mathbf{P}$
       decomposes every $\mathbf{x}$ as
       $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$, with the
       first term in the column space of $\mathbf{P}$ and the second in its
       null space $\\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\\}$. Show
       that these two subspaces are orthogonal if and only if
       $\mathbf{P}^\top = \mathbf{P}$.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-fisher-direction" name="ex_mdl-geometry-linear-algebraic-ops-fisher-direction"></a>[code] **Tilting the boundary.** ● The mean-difference normal
   $\boldsymbol{\Delta} = \bar{\mathbf{x}}\_1 - \bar{\mathbf{x}}\_0$ ignores how
   the images in each class spread around their mean. Let $\mathbf{C}$ be the
   average of the two within-class covariance matrices on the training set.
   Fisher's linear discriminant (Fisher, 1936) selects the normal
   $\mathbf{w}$ maximizing

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   the squared separation between the projected class means divided by the
   within-class variance of the projections. When $\mathbf{C}$ is positive
   definite ($\mathbf{v}^\top\mathbf{C}\mathbf{v} \gt  0$ for all
   $\mathbf{v} \neq \mathbf{0}$), its inverse $\mathbf{C}^{-1}$ exists and the
   maximizer is $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$.
   (This problem uses the matrix inverse from [Inverses](#subsec_mdl-inverses),
   positive definiteness from [Positive Definiteness](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd), and the condition
   number from [The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number).)
    1. Show that $J(c\mathbf{w}) = J(\mathbf{w})$ for every $c \neq 0$. When
       $\mathbf{C} = s^2\mathbf{I}$, apply Cauchy–Schwarz to show that
       $\boldsymbol{\Delta}$ maximizes $J$.
    1. Using the arrays `X0` and `X1` of t-shirts and trousers from the text,
       compute $\mathbf{C}$ and let
       $\bar s^2 = \mathrm{tr}(\mathbf{C})/784$ be the average pixel
       variance. For these images, $\mathbf{C}$ has a condition number of about
       $10^9$ because some border pixels are nearly constant. For
       $\gamma \in \\{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\\}$, form the
       regularized normal
       $\mathbf{w}\_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$,
       place the boundary at the midpoint of the two means, and evaluate both
       training and test accuracy. Next, hold out $1{,}000$ training images per
       class, recompute $\mathbf{C}$ and the class means on the remaining
       images, select $\gamma$ by validation accuracy on the held-out set, and
       replot the signed-distance histogram using that $\mathbf{w}\_\gamma$.
    1. Why does $\mathbf{w}\_\gamma$ align with $\boldsymbol{\Delta}$ as
       $\gamma \to \infty$? Why scale the regularizer by $\bar s^2$ instead of
       adding a fixed multiple of $\mathbf{I}$?

1. <a id="ex_mdl-geometry-linear-algebraic-ops-gram-schmidt" name="ex_mdl-geometry-linear-algebraic-ops-gram-schmidt"></a>[code] **Gram–Schmidt in floating point.** ● The Gram–Schmidt process can be
   executed in two algebraically equivalent orders. Classical Gram–Schmidt
   (CGS) computes $\mathbf{q}\_j$ by normalizing
   $\mathbf{a}\_j - \sum\_{i\lt j}(\mathbf{q}\_i\cdot\mathbf{a}\_j)\\,\mathbf{q}\_i$, as
   in our two-vector example. Modified Gram–Schmidt (MGS) initializes
   $\mathbf{v} = \mathbf{a}\_j$, updates
   $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}\_i\cdot\mathbf{v})\\,\mathbf{q}\_i$
   sequentially for $i = 1, \ldots, j-1$, and then normalizes $\mathbf{v}$.
    1. Show that CGS and MGS produce identical vectors in exact arithmetic.
    1. Implement both algorithms and run them on the Hilbert matrices
       $\mathbf{H}\_n$ with entries $1/(i + j - 1)$ for $n = 4, 6, 8, 10, 12$,
       whose columns are nearly linearly dependent. Plot the Frobenius norm
       $\\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\\|\_F$ against $n$ for CGS, MGS,
       and `np.linalg.qr`. For each method, at what $n$ does
       $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ fail to act as a projector, as
       measured by $\\|\mathbf{P}^2 - \mathbf{P}\\|\_F$?
    1. Apply the CGS subtraction step twice to each column, running the second
       pass on the vector left by the first. How close to orthonormal are the
       resulting columns compared with a single pass of CGS and with MGS?
       Explain the improvement by comparing the size of the components along
       $\mathbf{q}\_1, \ldots, \mathbf{q}\_{j-1}$ entering the first pass versus
       those entering the second.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-packing-directions" name="ex_mdl-geometry-linear-algebraic-ops-packing-directions"></a>[extended] **Packing nearly orthogonal directions.** ●● Although
   $\mathbb{R}^d$ accommodates at most $d$ mutually orthogonal directions, it
   can pack vastly more directions whose pairwise cosines stay small.
   Elhage et al. (2022) use this geometry to explain how a layer
   of width $d$ can represent more than $d$ features in *superposition* as
   nearly orthogonal directions. Their features are *sparse*: each activates on
   only a small fraction of inputs, so only a few need to be read out at once.
   Let $\mathbf{u}\_1, \ldots, \mathbf{u}\_n$ be unit vectors in $\mathbb{R}^d$,
   stacked as the rows of $\mathbf{U} \in \mathbb{R}^{n \times d}$, and let
   $\mu = \max\_{i \neq j}|\mathbf{u}\_i\cdot\mathbf{u}\_j|$ denote their worst
   pairwise interference.
    1. Expand $\sum\_{i,j}(\mathbf{u}\_i\cdot\mathbf{u}\_j)^2$ in coordinates and
       show that it equals $\sum\_{k,l}\bigl(\sum\_i u\_{ik}u\_{il}\bigr)^2$, the
       sum of squared entries of the $d \times d$ matrix
       $\mathbf{U}^\top\mathbf{U}$. Bound this sum below using its $d$ diagonal
       terms together with Cauchy–Schwarz in the form
       $\sum\_{k=1}^d a\_k^2 \ge \bigl(\sum\_k a\_k\bigr)^2/d$, noting that
       $\sum\_k (\mathbf{U}^\top\mathbf{U})\_{kk} = n$. Bound the original sum
       above by $n + n(n-1)\mu^2$ to derive the *Welch bound*
       (Welch, 1974):

       $$
       \mu^2 \ge \frac{n - d}{d\\,(n - 1)}.
       $$

       Evaluate this bound for $d = 32$ with $n = 64$ and $n = 512$.
    1. A union bound over all pairs shows that independent random directions
       keep $\mu \le \varepsilon$ for $n$ on the order of
       $e^{d\varepsilon^2/4}$ ([Section 36.9](33_chapter_mdl-probability-statistics-08-concentration-inequalities.md#sec_mdl-concentration-generalization)).
       For $d = 32$ and $n \in \\{64, 128, 256, 512\\}$, compute $\mu$ for random
       unit vectors and compare it against the Welch bound.
    1. Reduce $\mu$ directly by optimization: minimize
       $\sum\_{i \neq j}(\mathbf{u}\_i\cdot\mathbf{u}\_j)^{p}$ for an even power
       such as $p = 10$ via gradient steps on $\mathbf{U}$, renormalizing every
       row after each step. For $d \in \\{16, 32, 48, 64\\}$ and
       $n \in \\{d, 2d, 4d, 8d, 16d\\}$, plot $\mu$ against $n$ for random
       vectors, optimized vectors, and the Welch bound.
    1. Use these curves to estimate, for each $d$, the largest $n$ for which
       optimized directions keep $\mu \le 0.2$. How does this capacity grow
       with $d$ compared with the random-direction rate
       $e^{d\varepsilon^2/4}$? How would your conclusions change if some
       features were more important than others, or if many features activated
       simultaneously?

[Discussions](https://d2l.discourse.group/t/1084)

## Matrices as Linear Maps <a id="sec_mdl-linear-maps" name="sec_mdl-linear-maps"></a>

In [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops) we read a matrix--vector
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
$\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\\\ -1 & 3\end{smallmatrix}\right)$.
It sends $(2, -1)$ to $(0, -5)$, and there is another matrix that sends
$(0, -5)$ right back to $(2, -1)$. In fact, that second matrix undoes
$\mathbf{A}$ on every input, so $\mathbf{A}$ loses nothing. Contrast this with
$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\\\ 4 & 2\end{smallmatrix}\right)$,
which sends both $(1, 1)$ and $(0, 3)$ to $(3, 6)$. Given only the output
$(3, 6)$, we have no way to tell which input produced it, so no matrix can
reverse $\mathbf{B}$.

Whether a linear map can be undone determines whether a layer discards
information, whether a linear system has a unique solution, and how a
probability density rescales under a change of variables
([The One-Dimensional Rule](33_chapter_mdl-probability-statistics-02-joint-distributions-and-transformations.md#subsec_mdl-change-of-variables)). To answer this question cleanly, we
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
([The Determinant in General](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-determinant-general)) is the most technical part and can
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
\mathbf{A}\mathbf{x} = \begin{bmatrix}p & q \\\\ r & s\end{bmatrix}\begin{bmatrix}x \\\\ y\end{bmatrix}
 = \begin{bmatrix}px+qy\\\\ rx+sy\end{bmatrix}
 = x\begin{bmatrix}p \\\\ r\end{bmatrix} + y\begin{bmatrix}q \\\\s\end{bmatrix}
 = x\\,\mathbf{A}\mathbf{e}\_1 + y\\,\mathbf{A}\mathbf{e}\_2.
$$

Thus $\mathbf{A}\mathbf{x}$ is simply a weighted sum of the two columns of
$\mathbf{A}$, using the coordinates of $\mathbf{x}$ as weights. Because
$\mathbf{A}\mathbf{e}\_1 = (p, r)$ and $\mathbf{A}\mathbf{e}\_2 = (q, s)$, the
columns are the images of the standard basis vectors $\mathbf{e}\_1 = (1, 0)$
and $\mathbf{e}\_2 = (0, 1)$. Once we know where those two axes land, the image
of every other vector in the plane is completely determined.

For our running matrix ($p = 1$, $q = 2$, $r = -1$, $s = 3$), the two axes go
to $\mathbf{A}\mathbf{e}\_1 = (1, -1)$ and $\mathbf{A}\mathbf{e}\_2 = (2, 3)$.
Since the input $\mathbf{v} = (2, -1)$ is $2\mathbf{e}\_1 - \mathbf{e}\_2$, its
image is the exact same combination of the columns:

$$
\mathbf{A}\mathbf{v} = 2\\,(1, -1) - (2, 3) = (0, -5).
$$

Checking by rows confirms the result: $(1, 2)\cdot(2, -1) = 0$ and
$(-1, 3)\cdot(2, -1) = -5$. Both views compute the same product, but the column
view lets us see what $\mathbf{A}$ does to the entire plane at once.
Figure: The running matrix… illustrates this geometry: the unit square
spanned by $\mathbf{e}\_1$ and $\mathbf{e}\_2$ is carried to the parallelogram
spanned by the two columns, and the grid point $\mathbf{v}$ lands on the
corresponding point $\mathbf{A}\mathbf{v}$ of the transformed grid.

![The running matrix $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\\\ -1 & 3\end{smallmatrix}\right)$ acting on the plane. (a) The input grid, shaded unit square, basis vectors, and input $\mathbf{v} = (2, -1)$. (b) Its image: $\mathbf{e}\_1$ goes to $(1, -1)$, $\mathbf{e}\_2$ to $(2, 3)$, and $\mathbf{v}$ to $(0, -5)$. Lines remain lines, the origin stays fixed, and equally spaced points stay equally spaced. The shaded square maps to the shaded parallelogram, whose area leads to the determinant. Panel (b) is drawn at one-third the scale of (a).](img/mdl-la-linear-map.svg)

<a id="fig_mdl-la-linear-map" name="fig_mdl-la-linear-map"></a>

The same column picture holds in any dimension. An $m \times n$ matrix maps
vectors in $\mathbb{R}^n$ to vectors in $\mathbb{R}^m$, and it is *linear*:

$$
\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\\,\mathbf{A}\mathbf{x} + \beta\\,\mathbf{A}\mathbf{y}
\quad \textrm{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^n \textrm{ and } \alpha, \beta \in \mathbb{R}.
$$

In words, the image of a weighted sum is the same weighted sum of the images.
Writing any input as $\mathbf{x} = \sum\_j x\_j \mathbf{e}\_j$ gives
$\mathbf{A}\mathbf{x} = \sum\_j x\_j\\,\mathbf{A}\mathbf{e}\_j$, where multiplying
by $\mathbf{e}\_j$ picks out column $j$. Conversely, every map
$f : \mathbb{R}^n \to \mathbb{R}^m$ that satisfies this linearity rule can be
written as a matrix whose $j$-th column is $f(\mathbf{e}\_j)$, because
$f(\mathbf{x}) = f(\sum\_j x\_j\mathbf{e}\_j) = \sum\_j x\_j f(\mathbf{e}\_j)$.
Linear maps from $\mathbb{R}^n$ to $\mathbb{R}^m$ and $m \times n$ matrices
are therefore two ways of describing the same object.

Linearity is also what keeps the grid in Figure: The running matrix…
looking like a grid. Every line $\mathbf{p} + t\mathbf{u}$ maps to
$\mathbf{A}\mathbf{p} + t\\,\mathbf{A}\mathbf{u}$, which is again a line (or a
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

To build visual intuition, Figure: Six ways a $2 \times 2$ matrix can transform the unit square (dashed) displays six
$2 \times 2$ matrices through their effect on the unit square. A $90^\circ$
counter-clockwise rotation sends $\mathbf{e}\_1$ to $\mathbf{e}\_2$ and
$\mathbf{e}\_2$ to $-\mathbf{e}\_1$, so its columns are $(0, 1)$ and $(-1, 0)$.
A horizontal shear leaves $\mathbf{e}\_1$ untouched and tilts $\mathbf{e}\_2$ to
$(1, 1)$, sliding every horizontal line sideways in proportion to its height.
The last two panels are qualitatively different: they lose a dimension,
flattening the entire square, and with it the entire plane, onto a single line.

![Six ways a $2 \times 2$ matrix can transform the unit square (dashed). In each panel, the arrows show the columns, which are the images of $\mathbf{e}\_1$ (blue) and $\mathbf{e}\_2$ (orange), and the shaded region is the image of the square. Panels (e) and (f) collapse the plane onto a line; in (f) both columns are $(1, 1)$.](img/mdl-la-map-gallery.svg)

<a id="fig_mdl-la-map-gallery" name="fig_mdl-la-map-gallery"></a>

One familiar operation is noticeably absent from this gallery: a translation
$\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$ with $\mathbf{c} \neq \mathbf{0}$.
Because it moves the origin, it is not linear. An affine layer
$\mathbf{W}\mathbf{x} + \mathbf{b}$ in a neural network is therefore a linear
map followed by a translation.

#### Composition <a id="subsec_mdl-composition" name="subsec_mdl-composition"></a>

Two linear layers placed back to back, with no nonlinearity between them,
collapse into a single linear map. Which matrix represents that combined map?
Let us test this on two concrete maps from Figure: Six ways a $2 \times 2$ matrix can transform the unit square (dashed):
the $90^\circ$ rotation $\mathbf{R}\_{90}$ and the shear $\mathbf{T}$ (named
for how it tilts the vertical axis),

$$
\mathbf{R}\_{90} = \begin{bmatrix}0 & -1\\\\ 1 & 0\end{bmatrix},
\qquad
\mathbf{T} = \begin{bmatrix}1 & 1\\\\ 0 & 1\end{bmatrix}.
$$

Both matrices will reappear throughout the chapter. Let us track where the
standard basis vectors go under each ordering. If we shear first, $\mathbf{e}\_1$
stays at $(1, 0)$ and the rotation sends it to $(0, 1)$; meanwhile
$\mathbf{e}\_2$ shears to $(1, 1)$ and rotates to $(-1, 1)$. Thus "shear, then
rotate" has columns $(0, 1)$ and $(-1, 1)$. In the opposite order, rotating
sends $\mathbf{e}\_1$ to $(0, 1)$, which the shear moves to $(1, 1)$, and sends
$\mathbf{e}\_2$ to $(-1, 0)$, which the shear leaves unchanged. The two
composites are therefore

$$
\textrm{shear, then rotate: }\begin{bmatrix}0 & -1\\\\ 1 & 1\end{bmatrix},
\qquad
\textrm{rotate, then shear: }\begin{bmatrix}1 & -1\\\\ 1 & 0\end{bmatrix}.
$$

They are not the same map, as Figure: The order of composition matters makes clear.

![The order of composition matters. (a) Applying the shear $\mathbf{T}$ (dotted outline) followed by the rotation $\mathbf{R}\_{90}$ produces $\mathbf{R}\_{90}\mathbf{T}$. (b) Applying the rotation (dotted outline) followed by the shear produces $\mathbf{T}\mathbf{R}\_{90}$. The labels show the final images of $\mathbf{e}\_1$ (blue) and $\mathbf{e}\_2$ (orange). Matrix products are always read from right to left.](img/mdl-la-composition.svg)

<a id="fig_mdl-la-composition" name="fig_mdl-la-composition"></a>

Matrix multiplication is the algebraic rule that computes such composites. For
any two matrices $\mathbf{A}$ and $\mathbf{B}$ whose dimensions match, apply
$\mathbf{B}$ to $\mathbf{v}$, then $\mathbf{A}$ to the result, and inspect
entry $i$:

$$
\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)\_i
 = \sum\_j a\_{ij} (\mathbf{B}\mathbf{v})\_j
 = \sum\_j \sum\_k a\_{ij} b\_{jk} v\_k
 = \sum\_k \Bigl(\sum\_j a\_{ij} b\_{jk}\Bigr) v\_k
 = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)\_i.
$$

<p align="right">(33.2.1)</p>

<a id="eq_mdl-composition" name="eq_mdl-composition"></a>

Applying the two maps in sequence is identical to applying the single matrix
$\mathbf{A}\mathbf{B}$, whose $(i, k)$ entry is the dot product of row $i$ of
$\mathbf{A}$ with column $k$ of $\mathbf{B}$. Notice the order: the product
$\mathbf{A}\mathbf{B}$ means "apply $\mathbf{B}$ first, then $\mathbf{A}$,"
read from right to left just like function composition $f(g(x))$. Setting
$\mathbf{v} = \mathbf{e}\_j$ in [Eq. 33.2.1](#eq_mdl-composition) also gives a useful
column rule: column $j$ of $\mathbf{A}\mathbf{B}$ is $\mathbf{A}\mathbf{b}\_j$,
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
[Matrices that commute with a rotation](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#ex_mdl-linear-maps-commute-rotation) characterizes every $2 \times 2$
matrix that commutes with $\mathbf{R}\_{90}$.

#### Orthogonal Matrices <a id="subsec_mdl-orthogonal-matrices" name="subsec_mdl-orthogonal-matrices"></a>

Some linear maps move space rigidly, leaving every length and every angle
untouched. Which matrices have this property? Consider a counter-clockwise
rotation by an angle $\phi$ in the plane. It sends $\mathbf{e}\_1$ to
$(\cos\phi, \sin\phi)$ and $\mathbf{e}\_2$ to $(-\sin\phi, \cos\phi)$, so its
matrix is

$$
\mathbf{R}\_\phi = \begin{bmatrix}\cos\phi & -\sin\phi\\\\ \sin\phi & \cos\phi\end{bmatrix}.
$$

Its columns have unit length, $\sqrt{\cos^2\phi + \sin^2\phi} = 1$, and zero
dot product, $-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$. They are orthonormal,
a condition we wrote in [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops) as
$\mathbf{R}\_\phi^\top\mathbf{R}\_\phi = \mathbf{I}$. Setting $\phi = 90^\circ$
recovers $\mathbf{R}\_{90}$, which sends $(3, 2)$ to $(-2, 3)$; both vectors
have length $\sqrt{13}$. The reflection $\mathrm{diag}(1, -1)$ across
the $x$-axis has orthonormal columns as well.

In any dimension, a square matrix $\mathbf{Q}$ is called *orthogonal* when its
columns are orthonormal, that is,

$$
\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}.
$$

Two subtleties in this definition are worth flagging. First, columns that are
merely perpendicular are not enough: $\mathrm{diag}(1, 10)$ has
perpendicular columns of lengths $1$ and $10$, yet it bends the $90^\circ$
angle between $(1, 1)$ and $(1, -1)$ into
$\arccos(-99/101) \approx 169^\circ$
([Exercise: Maps that preserve angles](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#ex_mdl-geometry-linear-algebraic-ops-angle-preserving)). Second, the
name "orthogonal" is reserved for square matrices. A tall $n \times k$ matrix
with $k \lt  n$ orthonormal columns still preserves lengths, but it embeds
$\mathbb{R}^k$ into a larger space $\mathbb{R}^n$ and therefore has no
two-sided inverse ([Inverses](#subsec_mdl-inverses)).

An orthogonal map preserves every dot product:

$$
(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y})
 = (\mathbf{Q}\mathbf{x})^\top(\mathbf{Q}\mathbf{y})
 = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\\,\mathbf{y}
 = \mathbf{x}^\top\mathbf{y}
 = \mathbf{x}\cdot\mathbf{y}.
$$

Setting $\mathbf{y} = \mathbf{x}$ gives
$\\|\mathbf{Q}\mathbf{x}\\| = \\|\mathbf{x}\\|$, so lengths are unchanged; and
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
$\mathbf{R}\_\phi$. The minus sign gives
$\mathbf{R}\_\phi\mathrm{diag}(1, -1)$, a reflection across the $x$-axis
followed by a rotation, which is itself a reflection across a line through the
origin. Later, the sign of the determinant will separate rotations from
reflections at a glance ([Multiplicativity](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-multiplicativity)).

#### Tensors and Einstein Summation <a id="subsec_mdl-einsum" name="subsec_mdl-einsum"></a>

In a transformer, self-attention compares every query with every key, across
every attention head and every sequence in a batch. Labeling the batch by $b$,
the head by $h$, the query position by $i$, the key position by $t$, and the
feature dimension within a head by $j$, the attention scores are

$$
s\_{bhit} = \sum\_j q\_{bhij}\\, k\_{bhtj},
$$

where $q\_{bhij}$ and $k\_{bhtj}$ are entries of the four-axis query and key
tensors ([Section 1.1](06_chapter_preliminaries-01-data-manipulation.md#sec_ndarray)). Each score is a dot product along the feature
axis $j$, evaluated for every combination of the other four indices. Standard
matrix notation has no clean way to write this four-index contraction; calling
it "a batched matrix multiplication with a transpose on the last two axes"
obscures which axis is actually being summed.

Step back, and notice that every product we have met so far follows the exact
same pattern. The dot product, the matrix--vector product, the matrix product,
and the *trace* $\mathrm{tr}(\mathbf{A})$ (the sum of the diagonal
entries of a square matrix) all read

$$
\mathbf{v} \cdot \mathbf{w} = \sum\_i v\_i w\_i,
\qquad
(\mathbf{A}\mathbf{v})\_i = \sum\_j a\_{ij} v\_j,
\qquad
(\mathbf{A}\mathbf{B})\_{ik} = \sum\_j a\_{ij} b\_{jk},
\qquad
\mathrm{tr}(\mathbf{A}) = \sum\_i a\_{ii}.
$$

The trace is new here and will return in [Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)
as the sum of a matrix's eigenvalues. Each of these four formulas multiplies
entries together and sums over an index that appears twice. *Einstein
notation* turns that pattern into a convention: drop the summation sign and
automatically sum over every repeated index. Under this rule,
$\mathbf{v}\cdot\mathbf{w} = v\_i w\_i$ and
$(\mathbf{A}\mathbf{B})\_{ik} = a\_{ij}b\_{jk}$.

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
$\mathrm{tr}\mathbf{A} = 1 + 3 = 4$. The attention scores take just one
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
\mathrm{tr}(\mathbf{A}\mathbf{B}) = a\_{ij} b\_{ji} = b\_{ji} a\_{ij}
 = \mathrm{tr}(\mathbf{B}\mathbf{A}).
$$

<p align="right">(33.2.2)</p>

<a id="eq_mdl-trace-cyclic" name="eq_mdl-trace-cyclic"></a>

The middle step merely swaps two scalar numbers while leaving the indices
alone. Surprisingly, the trace of a product does not depend on the order of
the two factors, even when $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$
and even when the two products do not have the same dimensions. One immediate
consequence will matter when we study eigenvalues: if $\mathbf{V}$ has an
inverse $\mathbf{V}^{-1}$ ([Inverses](#subsec_mdl-inverses)), then
$\mathrm{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) =
\mathrm{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) =
\mathrm{tr}(\mathbf{A})$. Because $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$
represents the same linear map $\mathbf{A}$ written in a different coordinate
system, the trace is an intrinsic property of the map rather than an artifact
of the coordinates we chose. The determinant will turn out to share this
invariance ([Multiplicativity](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-multiplicativity)).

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
\mathbf{B} = \begin{bmatrix} 2 & 1 \\\\ 4 & 2 \end{bmatrix}.
$$

Its columns are $\mathbf{b}\_1 = (2, 4)$ and $\mathbf{b}\_2 = (1, 2)$, so one
is simply twice the other: $\mathbf{b}\_1 = 2\mathbf{b}\_2$. Because every
output of $\mathbf{B}$ is a weighted sum of its columns, every output
collapses to a scalar multiple of $\mathbf{b}\_2$:

$$
a\_1\mathbf{b}\_1 + a\_2\mathbf{b}\_2 = (2a\_1 + a\_2)\\,\mathbf{b}\_2.
$$

Thus $\mathbf{B}$ sends the entire two-dimensional plane onto the single line
$y = 2x$ through $(1, 2)$. Inevitably, distinct inputs collide on that line:
both $(1, 1)$ and $(0, 3)$ land on $(3, 6)$. By linearity, their difference
$(1, -2)$ must map to the difference of their outputs,
$\mathbf{B}(1, -2) = \mathbf{0}$. The row view gives a second way to see why:
both rows of $\mathbf{B}$, $(2, 1)$ and $(4, 2)$, are perpendicular to
$(1, -2)$, so both hyperplane tests return zero.
Figure: The matrix… shows both lines side by side.

![The matrix $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\\\ 4 & 2\end{smallmatrix}\right)$ collapsing the plane. (a) In the input plane, the dashed null-space line through $(1, -2)$ is perpendicular to the row direction $(2, 1)$; three inputs are marked: $\mathbf{x}\_1 = (1, 1)$, $\mathbf{x}\_2 = (0, 3)$, and $\mathbf{x}\_3 = (1, -2)$ on the null-space line. (b) In the output plane (same scale), every output lands on the column space, the line $y = 2x$ spanned by $\mathbf{b}\_1$ and $\mathbf{b}\_2$; both $\mathbf{x}\_1$ and $\mathbf{x}\_2$ map to $(3, 6)$, while $\mathbf{x}\_3$ collapses to the origin. Because distinct inputs share the same image, no inverse can exist.](img/mdl-la-null-collapse.svg)

<a id="fig_mdl-la-null-collapse" name="fig_mdl-la-null-collapse"></a>

This example illustrates two fundamental subspaces attached to every
$m \times n$ matrix $\mathbf{A}$. The *column space*, written
$\mathrm{col}\mathbf{A}$, is the span of the columns of $\mathbf{A}$.
Since $\mathbf{A}\mathbf{x}$ is a weighted combination of the columns with
weights $x\_1, \ldots, x\_n$, the column space is precisely the set of all
reachable outputs. The *null space*, also called the *kernel* and written
$\ker\mathbf{A}$, is the set of all inputs that $\mathbf{A}$ sends to zero:

$$
\ker\mathbf{A} = \\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\\}.
$$

It is a subspace of $\mathbb{R}^n$: if
$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$, then
$\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} +
\beta\mathbf{A}\mathbf{y} = \mathbf{0}$. For $\mathbf{B}$, the column space is
the line $y = 2x$ in the output plane, and the null space is the line through
$(1, -2)$ in the input plane. (That both live in $\mathbb{R}^2$ is just an
accident of $\mathbf{B}$ being square; in general, $\ker\mathbf{A} \subseteq
\mathbb{R}^n$ and $\mathrm{col}\mathbf{A} \subseteq \mathbb{R}^m$.)

Three general facts carry straight over from this example:

1. *The null space consists of all inputs perpendicular to every row.* In the
   row view, $(\mathbf{A}\mathbf{x})\_i$ is the dot product of row $i$ with
   $\mathbf{x}$, so all entries of $\mathbf{A}\mathbf{x}$ vanish if and only
   if $\mathbf{x}$ is orthogonal to every row.
2. *The columns are linearly dependent if and only if the null space contains
   a nonzero vector.* A nontrivial dependence
   $\sum\_j x\_j\mathbf{a}\_j = \mathbf{0}$ among the columns $\mathbf{a}\_j$
   simply says $\mathbf{A}\mathbf{x} = \mathbf{0}$ for a nonzero vector
   $\mathbf{x}$, and reading the equation backwards gives the converse. For
   $\mathbf{B}$, the relation $\mathbf{b}\_1 - 2\mathbf{b}\_2 = \mathbf{0}$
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
\mathrm{rank}\mathbf{A} = \dim\mathrm{col}\mathbf{A}.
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
\mathrm{rank}\mathbf{A} + \dim\ker\mathbf{A} = n.
$$

<p align="right">(33.2.3)</p>

<a id="eq_mdl-rank-nullity" name="eq_mdl-rank-nullity"></a>

**Proof.** Pick a basis $\mathbf{w}\_1, \ldots, \mathbf{w}\_k$ of
$\ker\mathbf{A}$ and extend it to a basis $\mathbf{w}\_1, \ldots,
\mathbf{w}\_k, \mathbf{u}\_1, \ldots, \mathbf{u}\_{n-k}$ of $\mathbb{R}^n$.
(That any linearly independent list can be extended to a basis, and that all
bases of a subspace have the same size, are standard facts we use without
proof.) The images $\mathbf{A}\mathbf{u}\_1, \ldots,
\mathbf{A}\mathbf{u}\_{n-k}$ span $\mathrm{col}\mathbf{A}$, because any
input $\mathbf{x} \in \mathbb{R}^n$ is a combination of the full basis and
the $\mathbf{w}\_j$ vanish under $\mathbf{A}$. They are also linearly
independent: if $\sum\_i c\_i \mathbf{A}\mathbf{u}\_i = \mathbf{0}$, then
$\sum\_i c\_i \mathbf{u}\_i$ lies in $\ker\mathbf{A}$ and can therefore be
written as a combination of $\mathbf{w}\_1, \ldots, \mathbf{w}\_k$. Within a
basis, that is impossible unless every $c\_i = 0$. Hence
$\mathrm{col}\mathbf{A}$ has dimension $n - k$. $\blacksquare$

Figure: The basis in the proof of rank--nullity shows the basis that the proof builds. Each
of its $n$ vectors either vanishes under $\mathbf{A}$ or contributes one
dimension to the column space, and no vector does both.

![The basis in the proof of rank--nullity. The $k$ vectors $\mathbf{w}\_1, \ldots, \mathbf{w}\_k$ span $\ker\mathbf{A}$ and are sent to $\mathbf{0}$. The $n-k$ vectors $\mathbf{u}\_1, \ldots, \mathbf{u}\_{n-k}$ complete them to a basis of $\mathbb{R}^n$, and their images form a basis of $\mathrm{col}\mathbf{A}$.](img/mdl-la-rank-nullity.svg)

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

**Proof.** Let $r = \mathrm{rank}\mathbf{A}$, and place a basis of
$\mathrm{col}\mathbf{A}$ into the columns of an $m \times r$ matrix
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
$\sum\_k g\_{ik}\\,(\textrm{row } k \textrm{ of } \mathbf{H})$, so every row of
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
[Low-Rank Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates).

In practice, finding rank by testing subsets of columns would take
exponentially long. By hand one uses Gaussian elimination (which this chapter
does not cover). Numerical libraries like `np.linalg.matrix_rank` instead
count how many *singular values* ([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)) exceed a
small tolerance. A tolerance is unavoidable because rank is not a continuous
function of the matrix entries: a tiny perturbation can jump the rank from
deficient to full ([Limits of the Determinant](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-det-limits)).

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
\mathbf{A}^{-1} = \frac{1}{ps - qr}\begin{bmatrix} s & -q \\\\ -r & p \end{bmatrix}.
$$

<p align="right">(33.2.5)</p>

<a id="eq_mdl-inverse-2x2" name="eq_mdl-inverse-2x2"></a>

A quick multiplication confirms it: multiplying
$\left(\begin{smallmatrix}s & -q\\\\ -r & p\end{smallmatrix}\right)$ by
$\mathbf{A}$ in either order yields $(ps - qr)\\,\mathbf{I}$, and dividing by
$ps - qr$ leaves $\mathbf{I}$. The condition $ps - qr \neq 0$ cannot be
dropped. If $ps - qr = 0$, that product is the zero matrix; multiplying both
sides by a hypothetical inverse $\mathbf{A}^{-1}$ would force
$\left(\begin{smallmatrix}s & -q\\\\ -r & p\end{smallmatrix}\right) =
\mathbf{0}$, and hence $\mathbf{A} = \mathbf{0}$, which plainly has no
inverse. We will meet the quantity $ps - qr$ again as a signed area in
[Area of a Parallelogram](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-parallelogram-area). For our running matrix,
$ps - qr = 3 + 2 = 5$, so

$$
\mathbf{A}^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -2 \\\\ 1 & 1 \end{bmatrix},
\qquad
\mathbf{A}^{-1}(0, -5) = \tfrac15\\,(10, -5) = (2, -1).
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
(iii) *$\ker\mathbf{A} = \\{\mathbf{0}\\}$;*
(iv) *$\mathrm{rank}\mathbf{A} = n$.*

**Proof.** Statements (ii) and (iii) are equivalent by fact 2 of
[Column Space and Null Space](#subsec_mdl-column-null-space), and (iii) and (iv) are equivalent by
rank--nullity. If $\mathbf{A}$ is invertible and $\mathbf{A}\mathbf{x} =
\mathbf{0}$, multiplying on the left by $\mathbf{A}^{-1}$ gives
$\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$, so (i)
implies (iii).

The converse takes more work because we must actually construct the inverse.
By (iv), the column space is an $n$-dimensional subspace of $\mathbb{R}^n$,
which must be all of $\mathbb{R}^n$: appending any vector outside it to a
basis of $\mathrm{col}\mathbf{A}$ would produce $n + 1$ linearly
independent vectors in $\mathbb{R}^n$, which is impossible. Thus every target
vector in $\mathbb{R}^n$ is reached. By (iii) and fact 3, no two inputs map
to the same output. We can therefore define column $j$ of a matrix
$\mathbf{X}$ to be the unique solution of $\mathbf{A}\mathbf{x} =
\mathbf{e}\_j$. By construction, $\mathbf{A}\mathbf{X} = \mathbf{I}$. To see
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
$\ker\mathbf{Q} = \\{\mathbf{0}\\}$. By the proposition, $\mathbf{Q}$ is
invertible, its left inverse $\mathbf{Q}^\top$ must equal $\mathbf{Q}^{-1}$,
and therefore $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$.

A square matrix that has no inverse is called *singular*; $\mathbf{B}$ is our
standard example. Rectangular matrices never have a two-sided inverse at all.
The rank of an $m \times n$ matrix is at most $\min(m, n)$. When $m \gt  n$, the
column space has dimension at most $n \lt  m$, so the map is not *onto*: some
targets in $\mathbb{R}^m$ can never be hit. When $n \gt  m$, rank--nullity
forces a null space of dimension at least $n - m \gt  0$, so the map is not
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
$\\|\mathbf{A}\mathbf{x} - \mathbf{b}\\|$ stays on the order of machine
precision times $\\|\mathbf{A}\\|\\,\\|\mathbf{x}\\|$ (using the spectral norm of
[Norms](06_chapter_preliminaries-01-data-manipulation.md#subsec_lin-algebra-norms)). Computing `inv(A) @ b` carries no such
guarantee; its residual can be larger by a factor up to the *condition number*
$\kappa(\mathbf{A})$, which measures how close $\mathbf{A}$ is to being
singular ([The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number)).

How close a matrix sits to singularity is a property of the problem itself,
not of the algorithm. In double precision (roughly sixteen decimal digits),
both methods can lose up to about $\log\_{10}\kappa(\mathbf{A})$ digits of
accuracy in the solution $\mathbf{x}$. That is a worst-case bound rather than
an exact prediction for any single right-hand side, so let us see how close a
notorious example comes to it. The *Hilbert matrix*, with entries
$h\_{ij} = 1/(i + j - 1)$, is a classic test case of a nearly singular matrix.
We take $\mathbf{x}\_{\textrm{true}} = \mathbf{1}$, form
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

