# Linear Algebra <a id="chap_mdl-linear-algebra" name="chap_mdl-linear-algebra"></a>

## Table of Contents

- [Vectors, Angles, and Projections](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops)
  - [Vectors and Their Geometry](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#vectors-and-their-geometry)
    - [Points and Directions](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#points-and-directions)
    - [Projection onto a Line](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#projection-onto-a-line)
    - [Cauchy–Schwarz and the Angle](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#cauchyschwarz-and-the-angle)
  - [Subspaces and Least Squares](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#subspaces-and-least-squares)
    - [Span, Bases, and Subspaces](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#span-bases-and-subspaces)
    - [Projection onto a Subspace](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#projection-onto-a-subspace)
    - [Gram–Schmidt and QR](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#subsec_mdl-gram-schmidt)
  - [Similarity in High Dimensions](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#similarity-in-high-dimensions)
    - [Cosine Similarity](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#cosine-similarity)
    - [Near-Orthogonality of Random Directions](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#near-orthogonality-of-random-directions)
    - [The Scale of Attention Scores](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#the-scale-of-attention-scores)
  - [Hyperplanes and Decision Boundaries](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#hyperplanes-and-decision-boundaries)
    - [Hyperplanes and Signed Distance](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#hyperplanes-and-signed-distance)
    - [The Nearest-Mean Classifier](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#subsec_mdl-nearest-mean)
    - [Layers as Stacked Hyperplanes](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#layers-as-stacked-hyperplanes)
  - [Summary](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#summary)
  - [Exercises](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#exercises)
- [Matrices as Linear Maps](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps)
  - [Linear Maps](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#linear-maps)
    - [Columns as Images of the Axes](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-column-view)
    - [Composition](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-composition)
    - [Orthogonal Matrices](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-orthogonal-matrices)
    - [Tensors and Einstein Summation](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-einsum)
  - [Rank and Invertibility](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#rank-and-invertibility)
    - [Column Space and Null Space](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-column-null-space)
    - [Rank](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-rank)
    - [Inverses](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-inverses)
    - [Solving Linear Systems in Practice](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-numerical-issues)
  - [The Determinant](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#the-determinant)
    - [Area of a Parallelogram](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-parallelogram-area)
    - [The Determinant in General](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-determinant-general)
    - [Multiplicativity](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-multiplicativity)
    - [Invertibility and the Determinant](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-invertibility-determinant)
    - [Block Matrices and Low-Rank Updates](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-block-matrices)
    - [Limits of the Determinant](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#subsec_mdl-det-limits)
  - [Summary](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#summary-2)
  - [Exercises](30_chapter_mdl-linear-algebra-03-matrices-as-linear-maps.md#exercises-2)
- [Eigendecompositions](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)
  - [Eigenvalues and Diagonalization](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#eigenvalues-and-diagonalization)
    - [Eigenvectors and Eigenvalues](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-eigen-definition)
    - [The Characteristic Polynomial](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-finding-eigenvalues)
    - [Diagonalization](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-diagonalization)
    - [Algebraic and Geometric Multiplicity](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-multiplicity)
    - [The Jordan Normal Form](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-jordan)
    - [Complex Eigenvalues](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-complex-rotation)
  - [Symmetric Matrices and Quadratic Forms](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#symmetric-matrices-and-quadratic-forms)
    - [The Spectral Theorem](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-spectral-theorem)
    - [Positive Definiteness](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd)
    - [The Rayleigh Quotient](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-rayleigh)
    - [Sample Covariance and the Marchenko--Pastur Law](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-sample-covariance-mp)
  - [Summary](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#summary-3)
  - [Exercises](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#exercises-3)
- [Spectra in Practice](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-spectra-in-practice)
  - [Locating and Computing Eigenvalues](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#locating-and-computing-eigenvalues)
    - [Gershgorin Discs](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-gershgorin)
    - [Power Iteration](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-power-iteration)
    - [PageRank](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-pagerank)
  - [Iteration and Stability](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#iteration-and-stability)
    - [The Spectral Radius](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-spectral-radius)
    - [Normal Matrices](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-normal-matrices)
    - [Transient Growth](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-transient-growth)
    - [Pseudospectra](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-pseudospectra)
    - [Products of Jacobians](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-jacobian-products)
    - [Random Matrices at Initialization](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-random-matrices)
  - [Summary](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#summary-4)
  - [Exercises](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#exercises-4)
- [Singular Value Decomposition and Low-Rank Approximation](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)
  - [The Singular Value Decomposition](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#the-singular-value-decomposition)
    - [The Factorization and Its Geometry](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-svd-rotate-scale-rotate)
    - [Existence](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-svd-via-ata)
    - [Uniqueness and the Largest Stretch](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-svd-uniqueness)
    - [Singular Values and Eigenvalues](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-svd-eigenvalues)
    - [The Four Fundamental Subspaces](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-svd-subspaces)
  - [Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#low-rank-approximation)
    - [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young)
    - [Principal Component Analysis](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pca)
  - [Solving Linear Systems with the SVD](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#solving-linear-systems-with-the-svd)
    - [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pseudoinverse)
    - [The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number)
  - [The SVD in Deep Learning](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#sec_mdl-svd-modern-dl)
    - [Low-Rank Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-low-rank-updates)
    - [Orthogonalized Updates](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-orthogonalized-updates)
    - [Measuring and Controlling the Spectrum](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-spectrum-control)
  - [Summary](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#summary-5)
  - [Exercises](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#exercises-5)
- [Further Reading](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#sec_mdl-linear-algebra-further-reading)
  - [Geometry and Linear Maps](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#geometry-and-linear-maps)
    - [Other Inner Products: Kernel Methods](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#other-inner-products-kernel-methods)
    - [Random Projections](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#random-projections)
    - [Solving Linear Systems at Scale](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#solving-linear-systems-at-scale)
    - [Contraction Order and Tensor Decompositions](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#contraction-order-and-tensor-decompositions)
  - [Eigenvalues and Spectra](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#eigenvalues-and-spectra)
    - [Computing Eigenvalues in Practice](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#computing-eigenvalues-in-practice)
    - [Pseudospectra and the Kreiss Matrix Theorem](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#pseudospectra-and-the-kreiss-matrix-theorem)
    - [Mixing Times and the Spectral Gap](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#mixing-times-and-the-spectral-gap)
    - [Random Matrices and Trainable Depth](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#random-matrices-and-trainable-depth)
    - [Spectra of Trained Weights](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#spectra-of-trained-weights)
  - [Low Rank Beyond the Truncated SVD](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#low-rank-beyond-the-truncated-svd)
    - [Matrix Completion and the Nuclear Norm](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#matrix-completion-and-the-nuclear-norm)
    - [CUR Decompositions and Sketching](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#cur-decompositions-and-sketching)
    - [Adapter Variants](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#adapter-variants)
    - [Low Rank in Attention](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#low-rank-in-attention)
    - [Steepest Descent under Other Norms](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#steepest-descent-under-other-norms)
  - [Books, Courses, and Notes](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#books-courses-and-notes)

Every neural network in this book is built out of matrix products: a linear
layer multiplies its input by a weight matrix, attention multiplies queries by
keys, and a recurrent network multiplies its hidden state by the same matrix at
every step. In [Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra), we computed these products without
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
$\sqrt{d}$ ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions)), when recurrent
gradients explode ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)), and what a low-rank adapter can
represent.

The chapter moves in two stages. First, we apply a matrix once:
[Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops) extends lengths, angles, and
orthogonal projections (giving the closest point in a subspace), while
[Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps) tracks which directions collapse to zero and when
a map is invertible. Next, we choose coordinates tailored to the matrix:
eigenvectors and the spectral theorem for symmetric matrices
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)), non-normal behavior that eigenvalues
alone miss ([Section 33.4](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-spectra-in-practice)), and singular vectors with
optimal low-rank truncation for any shape ([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)). Two
small matrices keep us honest throughout:
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\\\-1&3\end{smallmatrix}\right)$, with
complex eigenvalues, and the shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\0&1\end{smallmatrix}\right)$, whose
eigenvectors fail to span the plane.

On a first reading, feel free to skim $n$-dimensional determinants and the
discussions of Gershgorin discs, PageRank, and pseudospectra in
[Section 33.4](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-spectra-in-practice). Numerical eigensolvers and linear
solvers are surveyed in [Further Reading](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#sec_mdl-linear-algebra-further-reading).

