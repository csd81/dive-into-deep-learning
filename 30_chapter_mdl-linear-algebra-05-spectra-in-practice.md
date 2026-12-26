# Linear Algebra — Part 5 of 7

Part 5 of 7 of [Linear Algebra](30_chapter_mdl-linear-algebra.md).

## Spectra in Practice <a id="sec_mdl-spectra-in-practice" name="sec_mdl-spectra-in-practice"></a>

In [Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions), our matrices were small enough to
factor by hand, and their eigenvalues delivered on every promise: the surfer's
error shrank by $1/4$ at every click, just as the second eigenvalue predicted.
Outside textbook examples, both comforts vanish. The link matrix of the web
has billions of rows, so nobody writes down its characteristic polynomial or
computes a full eigendecomposition. Even when eigenvalues are known, they
promise less than they appear to. A Jordan block whose eigenvalues are both
$0.99$ still grew to norm 37 before decaying ([The Jordan Normal Form](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-jordan)),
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
([Measuring and Controlling the Spectrum](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-spectrum-control)). Transient growth and products of
Jacobians ([Transient Growth](#subsec_mdl-transient-growth),
[Products of Jacobians](#subsec_mdl-jacobian-products)) supply the mathematics behind the
exploding and vanishing gradients of [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt). And the random
matrices of [Random Matrices at Initialization](#subsec_mdl-random-matrices) model the weight matrices of
[Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability) at initialization. Gershgorin's theorem and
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
$\mathbf{A}=(a\_{ij})$ be any $n\times n$ matrix, and for each row $i$ let
$r\_i=\sum\_{j\neq i}|a\_{ij}|$ be the sum of the absolute values of its
off-diagonal entries. Let $\mathcal{D}\_i$ be the closed disc in the complex
plane with centre $a\_{ii}$ and radius $r\_i$. Then every eigenvalue of
$\mathbf{A}$ lies in the union $\bigcup\_i\mathcal{D}\_i$.*

**Proof.** Suppose $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ with
$\mathbf{v}\neq\mathbf 0$, and pick an index $i$ where $\mathbf{v}$ has its
largest entry in magnitude, so that $|v\_i|\ge|v\_j|$ for all $j$ and
$v\_i\neq0$. Reading off row $i$ of $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$
gives

$$
\sum\_j a\_{ij}v\_j = \lambda v\_i
\quad\Longrightarrow\quad
(\lambda - a\_{ii})\\,v\_i = \sum\_{j\neq i} a\_{ij} v\_j .
$$

Dividing both sides by $v\_i$ and taking absolute values, we use the fact that
$|v\_j/v\_i|\le 1$ for every $j$:

$$
|\lambda - a\_{ii}|
  = \Bigl|\sum\_{j\neq i} a\_{ij}\\,\tfrac{v\_j}{v\_i}\Bigr|
  \le \sum\_{j\neq i} |a\_{ij}| = r\_i ,
$$

which says that $\lambda\in\mathcal{D}\_i$. $\blacksquare$

Notice what the proof actually tells us: each eigenvalue falls into the disc
of the row where its eigenvector is largest. Because we do not know that row
in advance, the theorem guarantees only that every eigenvalue lies somewhere
in the union of all $n$ discs. To see this in action, consider the
non-symmetric matrix

$$
\mathbf A=\begin{pmatrix}4&1&0\\\\-1&4&0.5\\\\0.5&0&1\end{pmatrix}.
$$

<p align="right">(33.4.1)</p>

<a id="eq_mdl-gershgorin-example" name="eq_mdl-gershgorin-example"></a>

Its three discs have centres $4$, $4$, and $1$, with radii $1$, $1.5$, and
$0.5$. The two discs centred at $4$ overlap (in fact, one sits inside the
other), whereas the disc centred at $1$ is completely separated from them,
because $|4-1|=3\gt 1.5+0.5$. The actual eigenvalues are $3.99\pm0.96i$ and
$1.03$: the complex conjugate pair sits inside the two discs centred at $4$,
and the real eigenvalue sits inside the isolated disc centred at $1$.
Figure: Gershgorin discs of the $3\times3$ matrix in the text (centres at the… displays the discs alongside the eigenvalues.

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
$a\_{ii}\gt r\_i$ for every $i$, then every disc lies strictly in the open right
half-plane. Zero cannot be an eigenvalue, so $\mathbf{A}$ is automatically
invertible. If $\mathbf{A}$ is also symmetric, its eigenvalues are real and
strictly positive, which makes it positive definite.

#### Power Iteration <a id="subsec_mdl-power-iteration" name="subsec_mdl-power-iteration"></a>

Gershgorin discs locate eigenvalues only roughly. What if we want an accurate
eigenvalue of a matrix with a billion rows? Factoring such a matrix is out of
the question, yet if it is sparse we can still multiply it by a vector cheaply.
What happens if we start with a vector $\mathbf{v}\_0$ and simply multiply by
$\mathbf{A}$ over and over again?

The power expansion $\mathbf{A}^k\mathbf{x} = \sum\_i c\_i\lambda\_i^k\mathbf{v}\_i$
of [Diagonalization](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-diagonalization) gives the answer.
Suppose $\mathbf{A}$ is diagonalizable with eigenvectors $\mathbf{v}\_i$,
ordered by the magnitude of their eigenvalues, and suppose the largest
eigenvalue is *strictly dominant*, meaning
$|\lambda\_1|\gt |\lambda\_2|\ge\cdots\ge|\lambda\_n|$. (When $\mathbf{A}$ is real,
strict dominance forces $\lambda\_1$ to be real as well, because a complex
eigenvalue would share its modulus with its complex conjugate.) Expanding
$\mathbf{v}\_0=\sum\_i c\_i\mathbf{v}\_i$ and factoring out $\lambda\_1^k$ yields

$$
\mathbf{A}^k\mathbf{v}\_0
  = \sum\_{i=1}^{n} c\_i\lambda\_i^k\mathbf{v}\_i
  = \lambda\_1^k\Bigl(c\_1\mathbf{v}\_1
       + \sum\_{i\ge2} c\_i\Bigl(\tfrac{\lambda\_i}{\lambda\_1}\Bigr)^{k}\mathbf{v}\_i\Bigr).
$$

<p align="right">(33.4.2)</p>

<a id="eq_mdl-power-iter" name="eq_mdl-power-iter"></a>

Every ratio $|\lambda\_i/\lambda\_1|$ for $i\ge 2$ is strictly less than $1$,
so every trailing term vanishes as $k$ grows. Provided $c\_1\neq 0$, the
bracket converges to $c\_1\mathbf{v}\_1$. Thus the direction of
$\mathbf{A}^k\mathbf{v}\_0$ approaches the dominant eigenvector $\mathbf{v}\_1$
with an error decaying like $|\lambda\_2/\lambda\_1|^k$, while its length
scales by a factor approaching $|\lambda\_1|$ at each step. To keep the entries
from overflowing or underflowing, we normalize the vector back to unit length
after every multiplication; this simple loop is *power iteration*
(Golub & Van-Loan, 1996). When $\mathbf{A}$ is symmetric, we can do even
better for the eigenvalue itself: the Rayleigh quotient of the current iterate
converges to $\lambda\_1$ at the squared rate $|\lambda\_2/\lambda\_1|^{2k}$.
Because the eigenvectors of a symmetric matrix are orthogonal, a directional
misalignment of size $\delta$ shifts the Rayleigh quotient only by
$O(\delta^2)$ (Exercise
[Power-iteration rates](#ex_mdl-eigendecomposition-power-iteration-rates)).

We can see both rates in a concrete $2\times 2$ example. In
[Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra), we computed the iterates of
$\mathbf{S}=\left(\begin{smallmatrix}2&1\\\\1&2\end{smallmatrix}\right)$
starting from $\mathbf{e}\_1$: $(2,1)$, $(5,4)$, $(14,13)$, and in general
$\bigl((3^k+1)/2,\\,(3^k-1)/2\bigr)$. In terms of the unit eigenvectors
$\mathbf{v}\_1=(1,1)/\sqrt2$ and $\mathbf{v}\_2=(1,-1)/\sqrt2$, we have
$\mathbf{e}\_1=(\mathbf{v}\_1+\mathbf{v}\_2)/\sqrt2$, so

$$
\mathbf S^k\mathbf e\_1=\frac{3^k\mathbf v\_1+\mathbf v\_2}{\sqrt2},
\qquad
\tan\angle(\mathbf S^k\mathbf e\_1,\mathbf v\_1)=3^{-k},
\qquad
3-R(\mathbf S^k\mathbf e\_1)=\frac{2}{9^k+1}.
$$

With $|\lambda\_2/\lambda\_1|=1/3$, the directional error drops by a factor of
$3$ at every step: the sine of the angle to $\mathbf{v}\_1$ is $0.316$,
$0.110$, and $0.037$ for $k=1,2,3$. Meanwhile the Rayleigh-quotient error
drops by a factor of $9$ per step: $0.2$, $0.024$, and $0.0027$.
Figure: Power iteration on… plots both curves on a logarithmic scale.

![Power iteration on $\mathbf S=\left(\begin{smallmatrix}2&1\\\\1&2\end{smallmatrix}\right)$ starting from $\mathbf e\_1$. The direction error drops by a factor of 3 per step, whereas the eigenvalue estimate improves by a factor of 9 per step, the squared rate that comes from orthogonal eigenvectors. Dashed lines show $3^{-k}$ and $2\cdot9^{-k}$.](img/mdl-la-power-iter.svg)

<a id="fig_mdl-la-power-iter" name="fig_mdl-la-power-iter"></a>

When can power iteration fail? Two assumptions in [Eq. 33.4.2](#eq_mdl-power-iter)
matter. First, the starting vector needs a nonzero component along
$\mathbf{v}\_1$ ($c\_1\neq 0$); choosing $\mathbf{v}\_0$ at random guarantees
this with probability one. Second, the largest eigenvalue must be strictly
dominant. If the largest modulus is shared by a complex conjugate pair, the
dominant component of the iterate rotates indefinitely instead of settling on
a single line. The ratio of consecutive norms then oscillates forever, just as
it did for the running matrix of [Complex Eigenvalues](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-complex-rotation). Even
in that case, however, the geometric average $\\|\mathbf A^k\mathbf v\_0\\|^{1/k}$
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
the gap ratio $|\lambda\_2/\lambda\_1|$ across 10,000 such positive matrices.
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
$a\_{ij}\gt 0$, every node can reach every other node. The *Perron--Frobenius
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
\mathbf P=\begin{pmatrix}0&\tfrac12&\tfrac13\\\\1&0&\tfrac13\\\\0&\tfrac12&\tfrac13\end{pmatrix}.
$$

In the long run, the fraction of time the surfer spends on each page is the
stationary distribution $\boldsymbol{\pi}$ satisfying
$\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. We can solve this by hand:
rows $1$ and $3$ both give $\pi\_1=\tfrac12\pi\_2+\tfrac13\pi\_3=\pi\_3$, and
substituting $\pi\_1=\pi\_3$ back into row $1$ gives $\pi\_2=\tfrac43\pi\_3$.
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
every eigenvalue inside a disc with centre $p\_{ii}\ge 0$ and radius
$1-p\_{ii}$; every such disc sits inside the unit disc.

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
Haveliwala & Kamvar (2003) show that $|\lambda\_2(\mathbf{G})|\le\alpha$,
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
number is called the *spectral radius*, $\rho(\mathbf{A})=\max\_i|\lambda\_i|$,
and it governs the long-run growth rate of the powers of a single fixed
matrix. Gelfand's formula makes this exact: for every square matrix
$\mathbf{A}$ and every matrix norm,

$$
\lim\_{k\to\infty}\\|\mathbf A^k\\|^{1/k}=\rho(\mathbf A).
$$

The easier half of this statement, $\rho(\mathbf{A})\le\\|\mathbf{A}^k\\|^{1/k}$
for every $k\ge 1$, is Exercise
[Spectral radius and norms](#ex_mdl-eigendecomposition-spectral-radius-norms).

What Gelfand's formula does *not* tell us is what happens at any fixed, finite
step $k$, and we have already met two matrices where that gap matters. The
shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\0&1\end{smallmatrix}\right)$ has
$\rho(\mathbf{T})=1$, yet its powers
$\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\\\0&1\end{smallmatrix}\right)$ grow
without bound, so $\rho\le 1$ does not even keep the iterates bounded. The
Jordan block $\mathbf{J}\_2(0.99)$ has $\rho\lt 1$ and must eventually decay to
zero, yet its powers climb to norm $37$ before turning downward, so $\rho\lt 1$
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
we replace the transpose by the conjugate transpose $\mathbf{A}^\ast$, requiring
$\mathbf{A}^\ast\mathbf{A}=\mathbf{A}\mathbf{A}^\ast$). Symmetric matrices,
orthogonal matrices, and the rotation--scaling blocks $r\mathbf{R}\_\theta$ of
[Complex Eigenvalues](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-complex-rotation) are all normal. By contrast, our running
example $\mathbf{A}=\left(\begin{smallmatrix}1&2\\\\-1&3\end{smallmatrix}\right)$
is not normal:
$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\\\5&10\end{smallmatrix}\right)$,
whereas
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\\\-1&13\end{smallmatrix}\right)$.
That failure to commute is the reason its iterates spiraled along ellipses
rather than circles.

The *complex spectral theorem* (Horn & Johnson, 2012) characterizes this
class completely: a matrix is normal if and only if it has an orthonormal
eigenbasis over $\mathbb{C}$, meaning
$\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\ast$ with $\mathbf{U}$
unitary ($\mathbf{U}^\ast\mathbf{U}=\mathbf{I}$). The proof follows the same
inductive argument as the real spectral theorem in
[The Spectral Theorem](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-spectral-theorem).

To measure the worst-case amplification in a single step, write
$\\|\mathbf{X}\\|\_2=\max\_{\\|\mathbf{x}\\|=1}\\|\mathbf{X}\mathbf{x}\\|$ for the
*spectral norm* of $\mathbf{X}$, the largest factor by which $\mathbf{X}$ can
stretch a vector. Because a unitary change of basis preserves Euclidean
lengths, every power of a normal matrix satisfies

$$
\\|\mathbf A^k\\|\_2
=\\|\mathbf U\boldsymbol\Lambda^k\mathbf U^\ast\\|\_2
=\max\_i|\lambda\_i|^k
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
\\|\mathbf A^k\\|\_2
\le \underbrace{\\|\mathbf V\\|\_2\\|\mathbf V^{-1}\\|\_2}\_{\kappa\_2(\mathbf V)}
   \rho(\mathbf A)^k .
$$

<p align="right">(33.4.4)</p>

<a id="eq_mdl-nonnormal-power-bound" name="eq_mdl-nonnormal-power-bound"></a>

The prefactor $\kappa\_2(\mathbf{V})$ is the condition number
([The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number)) of the eigenvector matrix. It equals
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
\mathbf M=\begin{pmatrix}0.9&4\\\\0&0.8\end{pmatrix}.
$$

<p align="right">(33.4.5)</p>

<a id="eq_mdl-nonnormal-example" name="eq_mdl-nonnormal-example"></a>

Its eigenvalues are its diagonal entries $0.9$ and $0.8$. Both lie safely
inside the unit circle, and because they are distinct, $\mathbf{M}$ is
diagonalizable. Let us compute its eigenvectors by hand and expand the unit
vector $\mathbf{e}\_2=(0,1)$ in them. For $\lambda=0.9$, the second row of
$\mathbf{M}-0.9\mathbf{I}$ reads $-0.1v\_2=0$, giving $\mathbf{v}\_1=(1,0)$.
For $\lambda=0.8$, the first row of $\mathbf{M}-0.8\mathbf{I}$ reads
$0.1v\_1+4v\_2=0$, giving $\mathbf{v}\_2=(-40,1)$. Notice how close these two
directions are: the angle between them is only
$\arctan(1/40)\approx 1.4^\circ$. Expanding $\mathbf{e}\_2$ in this nearly
parallel basis gives $\mathbf{e}\_2=40\mathbf{v}\_1+\mathbf{v}\_2$, and applying
the eigenvector power expansion ([Diagonalization](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-diagonalization)) yields

$$
\mathbf M^k\mathbf e\_2=40\cdot0.9^k\\,\mathbf v\_1+0.8^k\\,\mathbf v\_2
=\begin{pmatrix}40\\,(0.9^k-0.8^k)\\\\0.8^k\end{pmatrix}.
$$

<p align="right">(33.4.6)</p>

<a id="eq_mdl-transient-closed-form" name="eq_mdl-transient-closed-form"></a>

At $k=0$, a vector of length $1$ is formed as the difference of two
eigen-components of length roughly $40$. Both components decay at every step,
yet because $0.8^k$ falls faster than $0.9^k$, their cancellation unravels
and the sum initially grows. The first coordinate $40(0.9^k-0.8^k)$ peaks
where its derivative with respect to $k$ vanishes, namely where
$(9/8)^k=\ln 0.8/\ln 0.9$, which occurs at $k\approx 6.4$ with a height of
about $10.8$. Figure: Growth of $\mathbf M^k\mathbf e\_2$ before decay illustrates the two
components at $k=0$ and at $k=6$. For comparison, the general bound
[Eq. 33.4.4](#eq_mdl-nonnormal-power-bound) with unit eigenvectors has
$\kappa\_2(\mathbf{V})=80$ and predicts
$\\|\mathbf{M}^6\\|\_2\le 80\cdot 0.9^6\approx 42.5$. The bound holds, though it
is conservative by a factor of four compared with the true peak of $10.8$.

![Growth of $\mathbf M^k\mathbf e\_2$ before decay. Left: at $k=0$, the unit vector $\mathbf e\_2$ is the difference of two eigen-components of length about 40 that nearly cancel. Right: six steps later the two components have decayed by $0.9^6$ and $0.8^6$, breaking the cancellation and producing a vector more than ten times longer. The vertical axis is stretched about 30-fold; drawn to scale, $\mathbf v\_1$ and $\mathbf v\_2$ are only $1.4^\circ$ apart.](img/mdl-la-transient-cancel.svg)

<a id="fig_mdl-la-transient-cancel" name="fig_mdl-la-transient-cancel"></a>

Let us check this calculation numerically and compare $\mathbf{M}$ against
the diagonal matrix $\boldsymbol{\Lambda}=\mathrm{diag}(0.9,0.8)$,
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

Expressed in the unit eigenvectors, $\mathbf{e}\_2$ carries two coefficients
of magnitude about $40$, matching the lengths of $40\mathbf{v}\_1$ and
$\mathbf{v}\_2$. The spectral norm $\\|\mathbf{M}^k\\|\_2$ climbs to $10.8$ at
$k=6$, whereas $\\|\boldsymbol{\Lambda}^k\\|\_2$ never exceeds its starting
value of $1$. Even though both matrices share the same eigenvalues, the normal
matrix contracts from the very first step while the non-normal matrix grows
more than ten-fold before decaying. The left panel of
Figure: Left: $\\|\mathbf M^k\\|\_2$ and $\\|\boldsymbol\Lambda^k\\|\_2$ for the… plots both trajectories on a logarithmic
scale; past the peak, both curves eventually descend with the same slope
$\log 0.9$, just as Gelfand's formula guarantees.

![Left: $\\|\mathbf M^k\\|\_2$ and $\\|\boldsymbol\Lambda^k\\|\_2$ for the same eigenvalues 0.9 and 0.8; $\mathbf M$ climbs to 10.8 at $k=6$ before both curves decay with slope $\log 0.9$. Right: the $\varepsilon$-pseudospectra for $\varepsilon=0.05,0.1,0.2,0.4$; around the normal matrix $\boldsymbol\Lambda$ they are simply discs of radius $\varepsilon$, whereas around $\mathbf M$ they bulge far past the unit circle.](img/mdl-la-transient-growth.svg)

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
\Lambda\_\varepsilon(\mathbf A)
&=\\{z\in\mathbb C:z\text{ is an eigenvalue of }\mathbf A+\mathbf E
       \text{ for some }\\|\mathbf E\\|\_2\le\varepsilon\\} \\
&=\\{z\in\mathbb C:\\|(z\mathbf I-\mathbf A)^{-1}\\|\_2\ge1/\varepsilon\\},
\end{aligned}
$$

<p align="right">(33.4.7)</p>

<a id="eq_mdl-pseudospectrum" name="eq_mdl-pseudospectrum"></a>

where the resolvent norm is taken to be infinite at the eigenvalues of
$\mathbf{A}$ itself. Proving the equivalence of these two descriptions is
Exercise [Pseudospectra and transient growth](#ex_mdl-eigendecomposition-pseudospectra-transient-growth).
For a normal matrix, the resolvent norm at $z$ is simply the reciprocal of
the distance from $z$ to the nearest eigenvalue, so
$\Lambda\_\varepsilon(\mathbf{A})$ is just the union of discs of radius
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
Figure: Left: $\\|\mathbf M^k\\|\_2$ and $\\|\boldsymbol\Lambda^k\\|\_2$ for the…). Because floating-point rounding acts
like a small perturbation to the matrix entries, the numerically computed
eigenvalues of a strongly non-normal matrix can be surprisingly inaccurate.
[Further Reading](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#sec_mdl-linear-algebra-further-reading) follows this thread further
with the Kreiss matrix theorem.

#### Products of Jacobians <a id="subsec_mdl-jacobian-products" name="subsec_mdl-jacobian-products"></a>

So far we have multiplied a vector by the *same* matrix repeatedly. Recurrent
neural networks ([Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)) break even that assumption. A recurrent
layer updates its hidden state as
$\mathbf{h}\_t=\phi(\mathbf{W}\mathbf{h}\_{t-1}+\cdots)$, using the same weight
matrix $\mathbf{W}$ at every step, yet backpropagation through time multiplies
the gradient by the sequence of per-step Jacobians
$\mathbf{D}\_t=\partial\mathbf{h}\_t/\partial\mathbf{h}\_{t-1}$:

$$
\nabla\_{\mathbf{h}\_0}\mathcal{L}
   = \mathbf{D}\_1^\top\mathbf{D}\_2^\top\cdots\mathbf{D}\_T^\top
   \\,\nabla\_{\mathbf{h}\_T}\mathcal{L}.
$$

Because the nonlinearity $\phi$ is evaluated at a different hidden state at
each time step, the Jacobians $\mathbf{D}\_1,\ldots,\mathbf{D}\_T$ are
different matrices, and the theory of powers of a single matrix no longer
applies.

In fact, the spectral radii of the individual factors tell us nothing at all
about their product. Consider the two $2\times 2$ matrices

$$
\mathbf D\_1=\begin{pmatrix}0&2\\\\0&0\end{pmatrix},
\qquad
\mathbf D\_2=\begin{pmatrix}0&0\\\\2&0\end{pmatrix},
\qquad
\mathbf D\_2\mathbf D\_1=\begin{pmatrix}0&0\\\\0&4\end{pmatrix}.
$$

Both $\mathbf{D}\_1$ and $\mathbf{D}\_2$ are nilpotent with $\rho=0$, so every
power of either matrix vanishes by the second step. Yet their product has
$\rho=4$: $\mathbf{D}\_1$ copies the second coordinate into the first while
doubling it, and $\mathbf{D}\_2$ copies it straight back while doubling it
again.

It is therefore helpful to keep three distinct quantities straight when
studying iterated linear maps. The *spectral radius* gives the asymptotic
growth rate of powers of one fixed matrix. The *spectral norm* bounds any
finite product of changing matrices, because submultiplicativity gives
$\\|\mathbf{D}\_T\cdots\mathbf{D}\_1\\|\_2\le\prod\_t\\|\mathbf{D}\_t\\|\_2$ (in our
example, $4\le 2\cdot 2$). Finally, the *top Lyapunov exponent*

$$
\mu=\lim\_{T\to\infty}\frac1T\log\\|\mathbf D\_T\cdots\mathbf D\_1\mathbf x\_0\\|
$$

measures the average logarithmic growth rate per step along a long product of
changing matrices. When the factors are independent and identically
distributed random matrices, this limit exists with probability one under
mild conditions (Furstenberg & Kesten, 1960).

When a gradient passes backward through a sequence of Jacobians with $\mu\gt 0$,
it grows exponentially and explodes; when $\mu\lt 0$, it shrinks exponentially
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
$\\|\mathbf{A}\\|\_2/\sqrt{n}\to 2$ (Yin et al., 1988). This is a
special case of the Marchenko--Pastur law
([Sample Covariance and the Marchenko--Pastur Law](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-sample-covariance-mp)) at aspect ratio $c=1$: the
largest eigenvalue of $\tfrac1n\mathbf{A}^\top\mathbf{A}$ converges to the
upper edge $(1+\sqrt{c})^2=4$, and $\\|\mathbf{A}\\|\_2^2$ is simply $n$ times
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
variance $1/n$, we get $\mathbb{E}\\|\mathbf{A}\mathbf{x}\\|^2=\\|\mathbf{x}\\|^2$
for every fixed vector $\mathbf{x}$, so squared lengths are preserved on
average. Having a spectral radius near $1$ is merely a side effect, and as
[Products of Jacobians](#subsec_mdl-jacobian-products) showed, it does not control a product
of different matrices. Surprisingly, a long product of independent matrices
with this exact scaling *shrinks* a typical vector, giving $\mu\lt 0$, even
though every individual factor preserves squared length on average. The
reason is the concavity of the logarithm: for a unit vector $\mathbf{x}$,
the expectation of $\log\\|\mathbf{A}\mathbf{x}\\|^2$ lies strictly below the
logarithm of the expectation of $\\|\mathbf{A}\mathbf{x}\\|^2$ (which is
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
eigenpair at the geometric rate $|\lambda\_2/\lambda\_1|$, the mechanism behind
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
    1. Show that $\rho(\mathbf{A})\le\\|\mathbf{A}^k\\|\_2^{1/k}$ for every
       square matrix $\mathbf{A}$ and every $k\ge1$.
    1. The chain [Eq. 33.4.3](#eq_mdl-normal-power-norm) uses two facts without
       proof. Show that $\\|\mathbf{U}\mathbf{X}\mathbf{U}^\ast\\|\_2=\\|\mathbf{X}\\|\_2$
       for every unitary $\mathbf{U}$ and every square $\mathbf{X}$, and that
       the spectral norm of a diagonal matrix is the largest modulus of its
       diagonal entries.
    1. Show that the converse of [Eq. 33.4.3](#eq_mdl-normal-power-norm) fails:
       find a $3\times3$ matrix that is not normal but satisfies
       $\\|\mathbf{A}^k\\|\_2=\rho(\mathbf{A})^k$ for every $k\ge1$.
    1. For a given $t\gt 0$, construct a diagonalizable $2\times2$ matrix
       with spectral radius $1/2$ and $\\|\mathbf{A}\\|\_2\gt t$.

1. <a id="ex_mdl-eigendecomposition-power-iteration-rates" name="ex_mdl-eigendecomposition-power-iteration-rates"></a>[code] **Power-iteration rates.** Let $\mathbf{S}$ be the matrix
   of Figure: Power iteration on….
    1. By [Eq. 33.4.2](#eq_mdl-power-iter), the misalignment between the iterate and
       $\mathbf{v}\_1$ decays at the rate $|\lambda\_2/\lambda\_1|=1/3$. How many
       iterations reduce it by a factor of $100$?
    1. Let $\mathbf{A}$ be symmetric with unit eigenvector $\mathbf{v}\_1$ for
       $\lambda\_1$, and let $\mathbf{x}=\mathbf{v}\_1+\delta\mathbf{u}$ for a unit
       vector $\mathbf{u}$ orthogonal to $\mathbf{v}\_1$. Show that the Rayleigh
       quotient of [The Rayleigh Quotient](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-rayleigh) satisfies
       $R(\mathbf{x})-\lambda\_1=O(\delta^2)$, with no term linear in $\delta$.
       At which rate does the Rayleigh quotient of the power iterates
       therefore approach $\lambda\_1$? Where does the argument use that
       $\mathbf A$ is symmetric?
    1. Repeat the experiment of Figure: Power iteration on… for
       $\left(\begin{smallmatrix}1&0.1\\\\0.1&1\end{smallmatrix}\right)$, which
       has the same eigenvectors as $\mathbf S$ and the eigenvalues 1.1 and
       0.9, from a random start. Plot the sine of the angle to $\mathbf v\_1$
       and the error of the Rayleigh quotient on a logarithmic scale for 30
       steps. Predict both slopes and the number of steps each error needs to
       shrink by a factor of 100, and explain why this matrix converges so much
       more slowly than $\mathbf S$.

1. <a id="ex_mdl-eigendecomposition-pseudospectra-transient-growth" name="ex_mdl-eigendecomposition-pseudospectra-transient-growth"></a>[code] **Pseudospectra and transient growth.** ● Let $\mathbf{M}$ be the
   non-normal matrix [Eq. 33.4.5](#eq_mdl-nonnormal-example) and
   $\boldsymbol\Lambda=\mathrm{diag}(0.9,0.8)$ the normal matrix with the
   same eigenvalues, as in [Transient Growth](#subsec_mdl-transient-growth).
    1. Prove the equality of the two sets in [Eq. 33.4.7](#eq_mdl-pseudospectrum).
       First show that $\\|(z\mathbf I-\mathbf A)^{-1}\\|\_2=1/\sigma\_{\min}(z\mathbf I-\mathbf A)$,
       where $\sigma\_{\min}(\mathbf X)=\min\_{\\|\mathbf x\\|=1}\\|\mathbf X\mathbf x\\|$.
       For one inclusion, take unit vectors $\mathbf u$, $\mathbf v$ with
       $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$,
       $\sigma=\sigma\_{\min}(z\mathbf I-\mathbf A)$, and show that $z$ is an
       eigenvalue of $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^\ast$. For the other,
       apply $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ to an
       eigenvector $\mathbf x$ of $\mathbf A+\mathbf E$. Using the resolvent
       norms printed in [Pseudospectra](#subsec_mdl-pseudospectra), how large a
       perturbation makes $z=1$ an eigenvalue of a perturbed $\mathbf{M}$, and
       how large for $\boldsymbol\Lambda$?
    1. Suppose that $\\|\mathbf{A}^k\\|\_2\le K\_0$ for all $k\ge0$. Show that for
       $|z|\gt 1$ the series $\sum\_{k\ge0}\mathbf{A}^k/z^{k+1}$ converges to
       $(z\mathbf{I}-\mathbf{A})^{-1}$, and conclude that

       $$
       \sup\_{k\ge0}\\|\mathbf{A}^k\\|\_2\\;\ge\\;K(\mathbf{A})=\sup\_{|z|\gt 1}\\,(|z|-1)\\,\\|(z\mathbf{I}-\mathbf{A})^{-1}\\|\_2 .
       $$

       The quantity $K(\mathbf{A})$ is called the Kreiss constant. Restate the
       bound in terms of pseudospectra: if $\Lambda\_\varepsilon(\mathbf{A})$
       contains a point at distance $\delta$ outside the unit circle, how
       large must some power of $\mathbf{A}$ be?
    1. Evaluate $K(\mathbf{M})$ numerically on a grid of points $z$ with
       $|z|\gt 1$, and compare it with the largest $\\|\mathbf{M}^k\\|\_2$ printed
       in [Transient Growth](#subsec_mdl-transient-growth). Find $K(\boldsymbol\Lambda)$
       by hand.

1. <a id="ex_mdl-eigendecomposition-pagerank-damping" name="ex_mdl-eigendecomposition-pagerank-damping"></a>[code] **Damping in PageRank.** ● Let $\mathbf{P}$ be a column-stochastic
   $n\times n$ matrix and
   $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$
   with $0\lt \alpha\lt 1$, the damped matrix of [PageRank](#subsec_mdl-pagerank).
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
       $\alpha\lambda\_2(\mathbf{P}),\ldots,\alpha\lambda\_n(\mathbf{P})$, which
       gives the bound $|\lambda\_2(\mathbf{G})|\le\alpha$ of
       Haveliwala & Kamvar (2003).
    1. Four pages link in a cycle, $1\to2\to3\to4\to1$. Find the eigenvalues
       of their link matrix $\mathbf{P}$. Why does undamped power iteration
       started at page $1$ never converge?
    1. With $\alpha=0.85$ and the cycle of (c), run power iteration on
       $\mathbf{G}$ from page $1$, and count the iterations until the $\ell\_1$
       distance to the stationary distribution falls below $10^{-8}$. Compare
       with the prediction $0.85^k\le10^{-8}$ from (b).
    1. Check numerically on the three-page example of
       [PageRank](#subsec_mdl-pagerank) that the eigenvalues of $\mathbf G$ are
       $\alpha$ times those of $\mathbf P$, apart from the eigenvalue 1, and
       that the stationary distribution moves from $(0.3,0.4,0.3)$ to about
       $(0.303,0.394,0.303)$. Why does damping move it toward uniform?

1. <a id="ex_mdl-eigendecomposition-lyapunov-random-products" name="ex_mdl-eigendecomposition-lyapunov-random-products"></a>[code] **Lyapunov exponents of random products.** ●● Let
   $\mathbf{D}\_1,\mathbf{D}\_2,\ldots$ be independent $n\times n$ matrices with
   independent $\mathcal{N}(0,1/n)$ entries, a linear model of the Jacobians
   of a deep network at fan-in initialization, and let $\mathbf{x}\_0$ be a
   unit vector. By [Random Matrices at Initialization](#subsec_mdl-random-matrices), each factor has
   spectral radius close to $1$ for large $n$.
   [Products of Jacobians](#subsec_mdl-jacobian-products) summarizes the growth of the
   product by its top Lyapunov exponent

   $$
   \mu=\lim\_{T\to\infty}\frac1T\log\\|\mathbf{D}\_T\cdots\mathbf{D}\_1\mathbf{x}\_0\\|,
   $$

   which exists with probability one by the theorem of Furstenberg and Kesten.
    1. Show that $\mathbb{E}\\|\mathbf{D}\mathbf{x}\\|^2=\\|\mathbf{x}\\|^2$ for
       every fixed $\mathbf{x}$, so that this scaling preserves squared norms
       on average.
    1. Let $\mathbf{u}\_0=\mathbf{x}\_0$ and
       $\mathbf{u}\_t=\mathbf{x}\_t/\\|\mathbf{x}\_t\\|$ for the iterates
       $\mathbf{x}\_t=\mathbf{D}\_t\cdots\mathbf{D}\_1\mathbf{x}\_0$. Given
       $\mathbf{D}\_1,\ldots,\mathbf{D}\_{t-1}$, what is the distribution of
       $n\\|\mathbf{D}\_t\mathbf{u}\_{t-1}\\|^2$? Use the answer to write
       $\log\\|\mathbf{D}\_T\cdots\mathbf{D}\_1\mathbf{x}\_0\\|$ as a sum of
       independent terms. With $\mathbb{E}\log\chi^2\_n=\psi(n/2)+\log2$, where
       $\psi$ is the digamma function, derive the closed form of
       Cohen & Newman (1984)

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Show that $\mu\lt 0$ for every $n$, although (a) holds. Evaluate $\mu$ in
       closed form for $n=1$, using $\psi(1/2)=-\gamma\_{\textrm{E}}-2\log2$
       with Euler's constant $\gamma\_{\textrm{E}}\approx0.5772$. Using
       $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, show that $\mu\approx-1/(2n)$
       for large $n$.
    1. Simulate $T=10^4$ steps with renormalization for
       $n\in\\{1,2,5,50\\}$, and compare the measured exponent with (b) and with
       the logarithms of the spectral radius and of the largest singular value
       of single factors. By which factor does a typical input shrink in a
       linear network of width $50$ and depth $100$ at this initialization?
       What does the comparison say about the three quantities of
       [Products of Jacobians](#subsec_mdl-jacobian-products)?

[Discussions](https://d2l.discourse.group/t/36876)

## Singular Value Decomposition and Low-Rank Approximation <a id="sec_mdl-svd-low-rank" name="sec_mdl-svd-low-rank"></a>

In [Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions), we saw how the eigendecomposition
describes a square matrix in terms of the directions it merely stretches, turning
powers of a matrix into simple powers of numbers. Most matrices in deep learning,
however, are not like that. A weight matrix maps inputs of one width to outputs
of another, and a data matrix has one row per example and one column per feature.
Neither is applied repeatedly to its own output, and neither needs to be square.
Even when a matrix *is* square, eigenvalues can still let us down. The shear
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\0&1\end{smallmatrix}\right)$ is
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
photograph with a relative error of only 8% (Figure: Eckart--Young on a $400\times500$ photograph).
Which twenty pieces achieve this, and could any other twenty do better? That same
question arises across deep learning: it tells us how many parameters a
fine-tuning adapter for a large model needs, and which directions in a dataset
are actually worth keeping.

The key idea is to stop asking a single basis to serve for both the inputs and
the outputs. If we allow one orthonormal basis for the input space and a separate
orthonormal basis for the output space, then *every* matrix reduces to a list of
independent non-negative stretches $\sigma\_1\ge\sigma\_2\ge\cdots\ge0$. From that
single list we can read off a matrix's rank, its best low-rank approximation,
principal component analysis, least-squares solutions, and how sensitive a linear
system is to measurement error. Recall that [Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra)
introduced two ways to measure the size of a matrix: the Frobenius norm
$\\|\mathbf{A}\\|\_F$ (the square root of the sum of squared entries) and the
spectral norm $\\|\mathbf{A}\\|\_2$ (the largest factor by which $\mathbf{A}$ can
stretch a unit vector). In this section, both become simple functions of the
singular values $\sigma\_i$.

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

In [Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra), we saw that the symmetric matrix
$\left(\begin{smallmatrix}2&1\\\\1&2\end{smallmatrix}\right)$ maps the unit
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
\mathbf{A} = \mathbf{U}\\,\boldsymbol{\Sigma}\\,\mathbf{V}^\top,
$$

<p align="right">(33.5.1)</p>

<a id="eq_mdl-svd" name="eq_mdl-svd"></a>

*where $\mathbf{U}\in\mathbb{R}^{m\times m}$ and
$\mathbf{V}\in\mathbb{R}^{n\times n}$ are orthogonal
($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$)
and $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ is zero except for the
non-negative entries $\sigma\_1\ge\sigma\_2\ge\cdots\ge\sigma\_{\min(m,n)}\ge0$ on
its main diagonal.* The columns $\mathbf{v}\_i$ of $\mathbf{V}$ are the *right
singular vectors*, the columns $\mathbf{u}\_i$ of $\mathbf{U}$ are the *left
singular vectors*, and the diagonal entries $\sigma\_i$ are the *singular
values*.

In geometric terms, *every* matrix, regardless of its shape, is simply an
orthogonal transformation, followed by a diagonal stretch, followed by a second
orthogonal transformation. Writing $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$
and reading off column $i$ makes the action explicit one direction at a time:

$$
\mathbf{A}\mathbf{v}\_i = \sigma\_i\\,\mathbf{u}\_i, \qquad i\le\min(m,n).
$$

<p align="right">(33.5.2)</p>

<a id="eq_mdl-svd-action" name="eq_mdl-svd-action"></a>

Each input direction $\mathbf{v}\_i$ is sent to the corresponding output
direction $\mathbf{u}\_i$, stretched by $\sigma\_i$; when $n\gt m$, the extra input
directions $\mathbf{v}\_{m+1},\ldots,\mathbf{v}\_n$ are collapsed to zero.
Reading [Eq. 33.5.1](#eq_mdl-svd) from right to left, applying $\mathbf{A}$ to a vector
$\mathbf{x}$ unfolds in three stages:

1. $\mathbf{V}^\top$ rotates the input so that each right singular vector
   $\mathbf{v}\_i$ aligns with the coordinate axis $\mathbf{e}\_i$;
2. $\boldsymbol{\Sigma}$ stretches axis $i$ by $\sigma\_i$ and, when $m\ne n$,
   either appends zero coordinates or drops excess ones to match the output
   dimension;
3. $\mathbf{U}$ rotates the stretched axes so that axis $i$ points along
   $\mathbf{u}\_i$.

Here "rotation" is convenient shorthand for an orthogonal map, which may also
include a reflection.

Figure: The shear… illustrates these three stages for the shear
$\mathbf{T}$. Its singular values are $\sigma\_1=1.618$ and $\sigma\_2=0.618$; the
first right singular vector $\mathbf{v}\_1$ points at $58.3^\circ$ above the
$x$-axis, while its image direction $\mathbf{u}\_1$ points at $31.7^\circ$. Because
the input and output frames differ, $\mathbf{U}\ne\mathbf{V}$. We will derive
these exact numbers in [Existence](#subsec_mdl-svd-via-ata).

![The shear $\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ acting on the unit circle, read left to right: $\mathbf{V}^\top$ rotates by $-58.3^\circ$, $\boldsymbol{\Sigma}$ stretches by $\varphi=1.618$ along $x$ and by $1/\varphi=0.618$ along $y$, and $\mathbf{U}$ rotates by $31.7^\circ$. The input frame $\\{\mathbf{v}\_i\\}$ and the output frame $\\{\mathbf{u}\_i\\}$ differ.](img/mdl-la-svd-action.svg)

<a id="fig_mdl-la-svd-action" name="fig_mdl-la-svd-action"></a>

In $n$ dimensions, the same three stages deform the unit sphere into an
ellipsoid whose semi-axes are the vectors $\sigma\_i\mathbf{u}\_i$. If only $r\lt n$
of the input directions have positive singular values, the remaining $n-r$
directions collapse to zero, and the image is a flat $r$-dimensional ellipsoid
lying inside the span of $\mathbf{u}\_1,\ldots,\mathbf{u}\_r$.

**Compact and thin forms.** Let $r$ be the number of positive singular values
(in [The Four Fundamental Subspaces](#subsec_mdl-svd-subspaces) we will verify that $r$ is precisely the
rank of $\mathbf{A}$). Every row and column of $\boldsymbol{\Sigma}$ beyond the
first $r$ is zero, so the singular vectors paired with them contribute nothing to
the product. Dropping those zero entries yields the *compact SVD*,
$\mathbf{A}=\mathbf{U}\_r\boldsymbol{\Sigma}\_r\mathbf{V}\_r^\top$, where
$\mathbf{U}\_r\in\mathbb{R}^{m\times r}$ and
$\mathbf{V}\_r\in\mathbb{R}^{n\times r}$ hold the first $r$ singular vectors and
$\boldsymbol{\Sigma}\_r=\mathrm{diag}(\sigma\_1,\ldots,\sigma\_r)$. Between
the full and compact forms sits the *thin SVD*, the default reduced form that
numerical libraries return on request, which keeps $\min(m,n)$ columns in
$\mathbf{U}$ and $\mathbf{V}$ and still records any zero singular values when
$r\lt \min(m,n)$. For a $3\times2$ matrix of rank 2, the full factors have shapes
$3\times3$, $3\times2$, and $2\times2$, whereas the thin factors have shapes
$3\times2$, $2\times2$, and $2\times2$ (matching the compact SVD here because the
matrix has full column rank). The full and thin forms differ
whenever the matrix is not square, and the thin and compact forms whenever it
is rank-deficient. Figure: Shapes of the SVD factors of an $m\times n$ matrix of rank $r$, drawn… draws a $6\times4$ matrix of
rank 3, for which all three differ.

![Shapes of the SVD factors of an $m\times n$ matrix of rank $r$, drawn to scale for $m=6$, $n=4$, and $r=3$: (a) full, (b) thin, (c) compact, and (d) the dyadic sum of $r$ rank-one terms. Filled squares on the diagonal of $\boldsymbol{\Sigma}$ are positive singular values, and the dashed square is a zero singular value. The dashed parts of $\mathbf{U}$ and $\mathbf{V}^\top$ multiply only zeros of $\boldsymbol{\Sigma}$, so each smaller form drops some of them without changing the product.](img/mdl-la-svd-forms.svg)

<a id="fig_mdl-la-svd-forms" name="fig_mdl-la-svd-forms"></a>

**The dyadic sum.** Multiplying out the compact SVD column by row expresses
$\mathbf{A}$ as a weighted sum of rank-one matrices, often called *dyads*:

$$
\mathbf{A} = \sum\_{i=1}^{r} \sigma\_i\\,\mathbf{u}\_i\mathbf{v}\_i^\top.
$$

<p align="right">(33.5.3)</p>

<a id="eq_mdl-svd-dyadic" name="eq_mdl-svd-dyadic"></a>

Each term $\mathbf{u}\_i\mathbf{v}\_i^\top$ is the outer product of an output
direction and an input direction, scaled by its singular value, and the terms are
already sorted from heaviest to lightest. For the shear,
$\mathbf{T}=\varphi\\,\mathbf{u}\_1\mathbf{v}\_1^\top+\varphi^{-1}\\,\mathbf{u}\_2\mathbf{v}\_2^\top$,
splitting the matrix into one piece of weight $1.618$ and a second of weight
$0.618$. Keeping only the heaviest pieces is the idea behind low-rank
approximation in [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young).

#### Existence <a id="subsec_mdl-svd-via-ata" name="subsec_mdl-svd-via-ata"></a>

Where do the $\sigma\_i$, $\mathbf{v}\_i$, and $\mathbf{u}\_i$ come from, and why
should the output directions come out orthonormal? The spectral theorem of
[The Spectral Theorem](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-spectral-theorem) guarantees that every symmetric matrix has
an orthonormal basis of eigenvectors with real eigenvalues. We can apply it to
the *Gram matrix* $\mathbf{A}^\top\mathbf{A}$, the $n\times n$ matrix of dot
products between the columns of $\mathbf{A}$. This matrix is symmetric, and it
is positive semidefinite ([Positive Definiteness](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-psd)) because
$\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\\|\mathbf{A}\mathbf{x}\\|^2\ge0$
for every vector $\mathbf{x}$.

**Proof of [Eq. 33.5.1](#eq_mdl-svd) (existence).** By the spectral theorem,
$\mathbf{A}^\top\mathbf{A}$ has an orthonormal basis of eigenvectors
$\mathbf{v}\_1,\ldots,\mathbf{v}\_n$ with eigenvalues
$\lambda\_1\ge\cdots\ge\lambda\_n$. Every eigenvalue is non-negative because
$\lambda\_i=\mathbf{v}\_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}\_i=\\|\mathbf{A}\mathbf{v}\_i\\|^2$.
Define

$$
\sigma\_i = \sqrt{\lambda\_i}, \qquad r = \\#\\{i : \sigma\_i \gt  0\\} .
$$

Thus the singular values are the square roots of the eigenvalues of the Gram
matrix, and $r$ counts the positive ones. For each $i\le r$, set
$\mathbf{u}\_i = \mathbf{A}\mathbf{v}\_i/\sigma\_i$. The crucial check is that
these pushed-through vectors are automatically orthonormal, which follows from
$\mathbf{v}\_j$ being an eigenvector of $\mathbf{A}^\top\mathbf{A}$ and the
$\mathbf{v}\_i$ being orthonormal:

$$
\mathbf{u}\_i^\top\mathbf{u}\_j
  = \frac{1}{\sigma\_i\sigma\_j}\\,\mathbf{v}\_i^\top\mathbf{A}^\top\mathbf{A}\\,\mathbf{v}\_j
  = \frac{\lambda\_j}{\sigma\_i\sigma\_j}\\,\mathbf{v}\_i^\top\mathbf{v}\_j
  = \frac{\lambda\_j}{\sigma\_i\sigma\_j}\\,\delta\_{ij}
  = \delta\_{ij} .
$$

Orthonormality of the input frame therefore passes directly through
$\mathbf{A}^\top\mathbf{A}$ to the output frame. Next we check the dimensions.
Since the $r$ orthonormal vectors $\mathbf{u}\_1,\ldots,\mathbf{u}\_r$ lie in
$\mathbb{R}^m$, we have $r\le m$, and since there are $n$ eigenvalues in total,
$r\le n$; hence $r\le\min(m,n)$, and $\lambda\_i=0$ for every $i\gt r$. Complete
$\mathbf{u}\_1,\ldots,\mathbf{u}\_r$ to an orthonormal basis
$\mathbf{u}\_1,\ldots,\mathbf{u}\_m$ of $\mathbb{R}^m$ (for example, by applying
Gram--Schmidt to any completion). For $r\lt i\le n$,
$\\|\mathbf{A}\mathbf{v}\_i\\|^2=\lambda\_i=0$, so $\mathbf{A}\mathbf{v}\_i=\mathbf{0}$.
Comparing $\mathbf{A}\mathbf{V}$ with $\mathbf{U}\boldsymbol{\Sigma}$ column by
column, column $i$ of $\mathbf{U}\boldsymbol{\Sigma}$ is $\sigma\_i\mathbf{u}\_i$
for $i\le\min(m,n)$ (which vanishes when $i\gt r$) and $\mathbf{0}$ for $i\gt m$
(where $\boldsymbol{\Sigma}$ has no diagonal entry). In every case, column $i$
of $\mathbf{A}\mathbf{V}$ matches column $i$ of $\mathbf{U}\boldsymbol{\Sigma}$.
Hence $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, and
right-multiplying by $\mathbf{V}^\top=\mathbf{V}^{-1}$ yields
$\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

This proof is also a recipe: diagonalize the symmetric matrix
$\mathbf{A}^\top\mathbf{A}$, take square roots to get the singular values, and
map the eigenvectors through $\mathbf{A}$ to obtain the left singular vectors.

Let us work through the shear by hand to see every step in action. For
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\0&1\end{smallmatrix}\right)$, the
Gram matrix is
$\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\\\1&2\end{smallmatrix}\right)$.
It has trace 3 and determinant 1, so its characteristic polynomial is
$\lambda^2-3\lambda+1$, giving eigenvalues $(3\pm\sqrt5)/2$. Introducing the
golden ratio $\varphi=(1+\sqrt5)/2$, which satisfies $\varphi^2=\varphi+1$,
these eigenvalues simplify neatly to $\varphi^2$ and $\varphi^{-2}$. The
singular values are therefore $\sigma\_1=\varphi\approx1.618$ and
$\sigma\_2=1/\varphi\approx0.618$, and their product is $1=|\det\mathbf{T}|$.

Now we find the singular vectors. For the first right singular vector $(x,y)$,
the first row of
$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ reads
$(1-\varphi^2)x+y=0$; using $\varphi^2-1=\varphi$ gives $y=\varphi x$, so
$\mathbf{v}\_1\propto(1,\varphi)$. Applying $\mathbf{T}$ yields
$\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\\,(\varphi,1)$, so
$\mathbf{u}\_1\propto(\varphi,1)$. Both vectors have length
$\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, giving
$\mathbf{v}\_1\approx(0.526,0.851)$ at angle $\arctan\varphi=58.3^\circ$ and
$\mathbf{u}\_1\approx(0.851,0.526)$ at $31.7^\circ$. The second pair follows by
orthogonality, $\mathbf{v}\_2=(-\varphi,1)/\sqrt{\varphi+2}$ and
$\mathbf{u}\_2=(-1,\varphi)/\sqrt{\varphi+2}$, and indeed
$\mathbf{T}\mathbf{v}\_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}\_2$
since $(1-\varphi)\varphi=-1$. Both $\mathbf{V}$ and $\mathbf{U}$ are
rotations
$\mathbf{R}\_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\\\\sin\theta&\cos\theta\end{smallmatrix}\right)$,
so the shear factors as

$$
\mathbf{T} = \begin{bmatrix} 1 & 1\\\\ 0 & 1\end{bmatrix}
= \mathbf{R}\_{31.7^\circ}
  \begin{bmatrix} \varphi & 0\\\\ 0 & 1/\varphi\end{bmatrix}
  \mathbf{R}\_{58.3^\circ}^\top .
$$

<p align="right">(33.5.4)</p>

<a id="eq_mdl-shear-svd" name="eq_mdl-shear-svd"></a>

Geometrically, the shear rotates the plane by $-58.3^\circ$, stretches it by
$1.618$ along the $x$-axis and $0.618$ along the $y$-axis, and rotates it back
by only $31.7^\circ$. The two angles sum to $90^\circ$ because $\mathbf{u}\_1$
is simply $\mathbf{v}\_1$ with its coordinates swapped, reflecting the symmetry
$\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ for the swap matrix
$\mathbf{J}=\left(\begin{smallmatrix}0&1\\\\1&0\end{smallmatrix}\right)$.

Does NumPy's `np.linalg.svd` agree with our hand calculation? Because singular
vectors are only determined up to sign ([Uniqueness and the Largest Stretch](#subsec_mdl-svd-uniqueness)),
the cell below stores the shear as `A` and first fixes signs so that
$\mathbf{u}\_1$ lies in the first quadrant and $\mathbf{U}$ is a proper rotation.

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
$\left(\begin{smallmatrix}10&6\\\\6&14\end{smallmatrix}\right)$, with
eigenvalues $12\pm\sqrt{40}$. The next cell carries out the proof's three steps
directly (eigenvectors of $\mathbf{A}^\top\mathbf{A}$, square roots, and
$\mathbf{u}\_i=\mathbf{A}\mathbf{v}\_i/\sigma\_i$) and compares the result against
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

Both routes yield $\sigma\_1=\sqrt{12+\sqrt{40}}\approx4.281$ and
$\sigma\_2=\sqrt{12-\sqrt{40}}\approx2.382$. As the proof promised, the
pushed-through vectors $\mathbf{u}\_i$ come out orthonormal, and both $\mathbf{U}$
and $\mathbf{V}$ agree with the library's output up to sign.

#### Uniqueness and the Largest Stretch <a id="subsec_mdl-svd-uniqueness" name="subsec_mdl-svd-uniqueness"></a>

Is the SVD of a matrix unique? The singular *values* are always unique, because
they are the square roots of the eigenvalues of $\mathbf{A}^\top\mathbf{A}$,
which $\mathbf{A}$ determines completely. The singular *vectors*, by contrast,
have three kinds of freedom:

* For a simple (unrepeated) $\sigma\_i\gt 0$, the only choice is a joint sign flip
  $(\mathbf{u}\_i,\mathbf{v}\_i)\to(-\mathbf{u}\_i,-\mathbf{v}\_i)$. Both vectors
  must flip together, because flipping only one side would violate
  $\mathbf{A}\mathbf{v}\_i=\sigma\_i\mathbf{u}\_i$.
* For a repeated singular value $\sigma\gt 0$ with index set $\mathcal{I}$, the
  columns $\mathbf{V}\_{\mathcal I}$ may be rotated by any orthogonal matrix
  $\mathbf{Q}$ of matching size, becoming $\mathbf{V}\_{\mathcal I}\mathbf{Q}$,
  provided $\mathbf{U}\_{\mathcal I}$ is rotated by the *same* $\mathbf{Q}$ to
  preserve $\mathbf{U}\_{\mathcal I}=\mathbf{A}\mathbf{V}\_{\mathcal I}/\sigma$.
* For $\sigma=0$, the null-space vectors $\mathbf{v}\_{r+1},\ldots,\mathbf{v}\_n$
  and left-null-space vectors $\mathbf{u}\_{r+1},\ldots,\mathbf{u}\_m$ can be
  rotated completely independently, since they do not appear in the dyadic
  sum [Eq. 33.5.3](#eq_mdl-svd-dyadic).

This freedom explains why two numerical libraries, or even the same library on
two different machines, may return opposite signs for the singular vectors, and
why our code cells fix a sign convention before printing vectors.

Beyond factoring $\mathbf{A}$, the top singular value has a direct geometric
meaning: it is the largest factor by which $\mathbf{A}$ can stretch any unit
vector,

$$
\sigma\_1 = \max\_{\\|\mathbf{x}\\|=1}\\|\mathbf{A}\mathbf{x}\\| = \\|\mathbf{A}\\|\_2 .
$$

<p align="right">(33.5.5)</p>

<a id="eq_mdl-sigma1-variational" name="eq_mdl-sigma1-variational"></a>

This follows immediately from the Rayleigh proposition of
[The Rayleigh Quotient](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#subsec_mdl-rayleigh), which states that over unit vectors $\mathbf{x}$,
the quadratic form $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ of a symmetric matrix
$\mathbf{S}$ is maximized by its top eigenvector with value equal to its top
eigenvalue. Taking $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, we see that
$\\|\mathbf{A}\mathbf{x}\\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$
is maximized at $\mathbf{x}=\mathbf{v}\_1$ with value $\lambda\_1=\sigma\_1^2$.
Thus $\sigma\_1$ is precisely the spectral norm $\\|\mathbf{A}\\|\_2$ from
[Section 1.3](06_chapter_preliminaries-01-data-manipulation.md#sec_linear-algebra): for the shear, no unit vector is stretched by more
than $\varphi=1.618$, and $\mathbf{v}\_1$ achieves that stretch. The remaining
singular values solve the same maximization problem once the earlier right
singular vectors are ruled out, a procedure called *deflation*:
$\sigma\_k=\max\\{\\|\mathbf{A}\mathbf{x}\\| : \\|\mathbf{x}\\|=1,\ \mathbf{x}\perp\mathbf{v}\_1,\ldots,\mathbf{v}\_{k-1}\\}$.
In fact, Exercise [Norms and the maximum stretch](30_chapter_mdl-linear-algebra-07-singular-value-decomposition-and-low-rank-approx.md#ex_mdl-svd-low-rank-norms-singular-values)a reverses
this logic and constructs the entire SVD from the maximum stretch alone, without
invoking the spectral theorem.

#### Singular Values and Eigenvalues <a id="subsec_mdl-svd-eigenvalues" name="subsec_mdl-svd-eigenvalues"></a>

How do singular values relate to eigenvalues? Substituting [Eq. 33.5.1](#eq_mdl-svd)
into the two Gram matrices and using $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ and
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ gives

$$
\mathbf{A}^\top\mathbf{A} = \mathbf{V}\\,\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\\,\mathbf{V}^\top,
\qquad
\mathbf{A}\mathbf{A}^\top = \mathbf{U}\\,\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top\\,\mathbf{U}^\top .
$$

<p align="right">(33.5.6)</p>

<a id="eq_mdl-svd-gram" name="eq_mdl-svd-gram"></a>

Both expressions are symmetric eigendecompositions: the right singular vectors
are the eigenvectors of $\mathbf{A}^\top\mathbf{A}$, the left singular vectors
are the eigenvectors of $\mathbf{A}\mathbf{A}^\top$, and the squares
$\sigma\_i^2$ are the nonzero eigenvalues that the two Gram matrices share. When
$\mathbf{A}$ is symmetric positive semidefinite, its SVD and eigendecomposition
coincide, with $\mathbf{U}=\mathbf{V}$.

For any other matrix, however, the two decompositions differ, and it is a common
mistake to assume that singular values equal eigenvalue magnitudes. Consider the
chapter's running matrix
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\\\-1&3\end{smallmatrix}\right)$, whose
eigenvalues are $2\pm i$, both of modulus $\sqrt5\approx2.236$
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)). Its Gram matrix
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\\\-1&13\end{smallmatrix}\right)$
has trace 15 and determinant 25, yielding $\sigma\_{1,2}^2=(15\pm5\sqrt5)/2$ and
therefore $\sigma\_{1,2}=(5\pm\sqrt5)/2\approx3.618,\\,1.382$, far from $2.236$.
Still, one clean identity links the two lists for every square matrix:

$$
|\det\mathbf{A}| = \prod\_i \sigma\_i = \prod\_i |\lambda\_i| .
$$

The first equality holds because orthogonal matrices have determinant $\pm1$,
and the second because the determinant is the product of all eigenvalues. For a
$2\times2$ matrix with a conjugate pair of eigenvalues of common modulus
$|\lambda|$, this forces $|\lambda|=\sqrt{\sigma\_1\sigma\_2}$; here indeed
$\sqrt{3.618\cdot1.382}=\sqrt5$. The identity also recovers the volume
interpretation of the determinant from [Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps): rotations
preserve area, so the diagonal stretch $\boldsymbol{\Sigma}$ accounts for the
entire change of area, and our running matrix maps the unit square to a
parallelogram of area $3.618\cdot1.382=5$.

**Computing the SVD in practice.** Although our existence proof constructs the
SVD from $\mathbf{A}^\top\mathbf{A}$, numerical libraries never form that
product. Forming $\mathbf{A}^\top\mathbf{A}$ squares the condition number
([The Condition Number](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-condition-number)), which can wipe out small singular
values in floating-point arithmetic. Instead, libraries apply orthogonal
transformations directly to $\mathbf{A}$ to reduce it to bidiagonal form
(Golub--Kahan bidiagonalization) and then diagonalize that bidiagonal matrix
(Golub & Van-Loan, 1996).

#### The Four Fundamental Subspaces <a id="subsec_mdl-svd-subspaces" name="subsec_mdl-svd-subspaces"></a>

Which inputs does $\mathbf{A}$ collapse to zero, and which outputs can it reach?
In [Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps), we named these sets the null space and the
column space, and defined the rank as the number of linearly independent
columns. Because $\mathbf{U}$ and $\mathbf{V}$ are invertible, multiplying by
them leaves all dimensions unchanged, so
$\mathrm{rank}\mathbf{A}=\mathrm{rank}\boldsymbol{\Sigma}$, which
is simply the count of nonzero diagonal entries:

$$
\mathrm{rank}\mathbf{A} = \\#\\{i : \sigma\_i \gt  0\\} = r .
$$

<p align="right">(33.5.7)</p>

<a id="eq_mdl-rank-sigma" name="eq_mdl-rank-sigma"></a>

In other words, the rank counts the directions that survive without collapsing.
Paired with a rounding tolerance (below), counting singular values is the most
numerically reliable way to determine rank. It costs more than Gaussian
elimination, but it is far more stable: a perturbation $\mathbf{E}$, such as
floating-point rounding error, shifts no singular value by more than
$\\|\mathbf{E}\\|\_2$ (Weyl's inequality in [Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young)). A
clear gap between large and tiny singular values can therefore be trusted.

Even better, splitting the singular vectors at the index $r$ gives explicit
orthonormal bases for all four fundamental subspaces of $\mathbf{A}$ directly
from the dyadic sum [Eq. 33.5.3](#eq_mdl-svd-dyadic):

* The **column space** (range) of $\mathbf{A}$ is
  $\mathrm{span}\\{\mathbf{u}\_1,\ldots,\mathbf{u}\_r\\}$, because every
  output
  $\mathbf{A}\mathbf{x}=\sum\_{i\le r}\sigma\_i(\mathbf{v}\_i^\top\mathbf{x})\mathbf{u}\_i$
  is a linear combination of these vectors, and each one is attained via
  $\mathbf{u}\_i=\mathbf{A}(\mathbf{v}\_i/\sigma\_i)$.
* The **null space** of $\mathbf{A}$ is
  $\mathrm{span}\\{\mathbf{v}\_{r+1},\ldots,\mathbf{v}\_n\\}$, because by the
  same formula $\mathbf{A}\mathbf{x}=\mathbf{0}$ holds if and only if
  $\mathbf{v}\_i^\top\mathbf{x}=0$ for every $i\le r$ (the $\mathbf{u}\_i$ are
  independent and the $\sigma\_i$ are positive), meaning $\mathbf{x}$ is
  orthogonal to $\mathbf{v}\_1,\ldots,\mathbf{v}\_r$.
* The **row space** (column space of $\mathbf{A}^\top$) is
  $\mathrm{span}\\{\mathbf{v}\_1,\ldots,\mathbf{v}\_r\\}$ and the **left null
  space** (null space of $\mathbf{A}^\top$) is
  $\mathrm{span}\\{\mathbf{u}\_{r+1},\ldots,\mathbf{u}\_m\\}$, by applying the
  same two arguments to
  $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, which
  simply swaps the roles of the $\mathbf{u}\_i$ and $\mathbf{v}\_i$.

This gives a remarkably clean picture of any linear map. The input space splits
into two orthogonal pieces: the $r$-dimensional row space and the
$(n-r)$-dimensional null space. Likewise, the output space splits into the
$r$-dimensional column space and the $(m-r)$-dimensional left null space. On the
row space, $\mathbf{A}$ maps each $\mathbf{v}\_i$ to $\sigma\_i\mathbf{u}\_i$, a
one-to-one bijection onto the column space; everything in the null space is sent
to zero.

To see this in the simplest nontrivial case, consider the singular matrix
$\mathbf{B}=\left(\begin{smallmatrix}2&1\\\\4&2\end{smallmatrix}\right)$ from
[Section 33.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#sec_mdl-linear-maps). Its Gram matrix
$\left(\begin{smallmatrix}20&10\\\\10&5\end{smallmatrix}\right)$ has eigenvalues
25 and 0, so $\sigma\_1=5$, $\sigma\_2=0$, and $r=1$. The four subspaces are the
lines spanned by

$$
\mathbf{v}\_1=\tfrac{1}{\sqrt5}(2,1),\quad
\mathbf{v}\_2=\tfrac{1}{\sqrt5}(-1,2),\quad
\mathbf{u}\_1=\tfrac{1}{\sqrt5}(1,2),\quad
\mathbf{u}\_2=\tfrac{1}{\sqrt5}(-2,1),
\qquad
\mathbf{B} = 5\\,\mathbf{u}\_1\mathbf{v}\_1^\top .
$$

Here the column space is the line $y=2x$ along $\mathbf{u}\_1$, and the left null
space is the perpendicular line along $\mathbf{u}\_2$. In the input plane, the
null space is the line along $(1,-2)$, perpendicular to the row $(2,1)$ that
spans the row space. Figure: The four fundamental subspaces illustrates the general
geometry; as we will see in [The Pseudoinverse and Least Squares](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-pseudoinverse), the
pseudoinverse simply runs the bijection from the row space to the column space
in reverse.

![The four fundamental subspaces. $\mathbf{A}$ maps the row space $\mathrm{span}\\{\mathbf{v}\_1,\dots,\mathbf{v}\_r\\}$ one-to-one onto the column space $\mathrm{span}\\{\mathbf{u}\_1,\dots,\mathbf{u}\_r\\}$ by $\mathbf{v}\_i\mapsto\sigma\_i\mathbf{u}\_i$, and maps the null space to zero. The pseudoinverse $\mathbf{A}^{+}$ (dashed) runs the map backwards, $\sigma\_i\mathbf{u}\_i\mapsto\mathbf{v}\_i$, and sends the left null space to zero.](img/mdl-la-svd-subspaces.svg)

<a id="fig_mdl-la-svd-subspaces" name="fig_mdl-la-svd-subspaces"></a>

**Numerical rank.** In floating-point arithmetic, a matrix that is
mathematically rank-deficient cannot be relied on to have singular values that
are literally zero; rounding error typically leaves tiny values of order
$\epsilon\_{\text{mach}}\sigma\_1$ instead. In practice, rank is therefore decided with a threshold. NumPy's
`np.linalg.matrix_rank` counts singular values above
$\sigma\_1\max(m,n)\\,\epsilon\_{\text{mach}}$, a tolerance that scales naturally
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

