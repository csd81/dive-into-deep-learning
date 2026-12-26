# Linear Algebra — Part 3 of 7

Part 3 of 7 of [Linear Algebra](30_chapter_mdl-linear-algebra.md).

### The Determinant <a id="the-determinant" name="the-determinant"></a>

#### Area of a Parallelogram <a id="subsec_mdl-parallelogram-area" name="subsec_mdl-parallelogram-area"></a>

By what factor does a matrix scale areas? Look back at
[Figure: The running matrix…](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#fig_mdl-la-linear-map): our running matrix $\mathbf{A}$ sends the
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
base has length $\\|\mathbf{u}\\|$. Rotating $\mathbf{u}$ counter-clockwise by
$90^\circ$ gives $\mathbf{R}_{90}\mathbf{u} = (-r, p)$, so

$$
\mathbf{n} = \frac{(-r, p)}{\\|\mathbf{u}\\|}
$$

is a unit vector perpendicular to the base. From
[Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops), the signed component of
$\mathbf{w}$ along a unit vector $\mathbf{n}$ is the dot product
$\mathbf{w}\cdot\mathbf{n}$. Geometrically, this is the height of the
parallelogram above its base, equipped with a sign: positive when $\mathbf{w}$
lies on the counter-clockwise side of $\mathbf{u}$, and negative when it lies
on the clockwise side. Multiplying base by signed height gives

$$
\\|\mathbf{u}\\|\\,(\mathbf{w}\cdot\mathbf{n})
 = \\|\mathbf{u}\\|\\,\frac{-qr + ps}{\\|\mathbf{u}\\|}
 = ps - qr.
$$

Conveniently, the lengths $\\|\mathbf{u}\\|$ cancel out, leaving a clean
polynomial in the four matrix entries with no sign cases to split. For our
running matrix, $\\|\mathbf{u}\\| = \sqrt{2}$, $\mathbf{n} = (1, 1)/\sqrt{2}$,
and $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$, giving a signed area of $5$
(panel (b)), positive because $\mathbf{a}_2$ lies counter-clockwise from
$\mathbf{a}_1$.

We define the *determinant* of a $2 \times 2$ matrix to be this signed area of
the image of the unit square:

$$
\det\begin{bmatrix} p & q \\\\ r & s \end{bmatrix} = ps - qr.
$$

<p align="right">(33.2.6)</p>

<a id="eq_mdl-det-2x2" name="eq_mdl-det-2x2"></a>

Its magnitude $|\det\mathbf{A}|$ is the factor by which the map scales area,
and its sign records whether the images of $\mathbf{e}_1$ and $\mathbf{e}_2$
preserve their counter-clockwise orientation. For $\mathbf{A}$, we get
$1 \cdot 3 - 2 \cdot (-1) = 5$. Swapping the two columns of $\mathbf{A}$
produces $\left(\begin{smallmatrix}2 & 1\\\\ 3 & -1\end{smallmatrix}\right)$,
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
column in the standard basis as $\mathbf{a}_j = \sum_i a_{ij}\\,\mathbf{e}_i$
and apply multilinearity column by column. This turns $\det\mathbf{A}$ into a
large sum of terms
$a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\\, \det(\mathbf{e}_{i_1}, \ldots,
\mathbf{e}_{i_n})$, one for every choice of a row index $i_j$ in each column
$j$. Whenever two chosen row indices are equal, the term vanishes by the
alternating property. When all $n$ row indices are distinct, the list
$\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ is just a reordering of the
columns of $\mathbf{I}$, so repeated column swaps reduce
$\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ to $\pm 1$.

In the $2 \times 2$ case, with columns $\mathbf{a}_1 = p\\,\mathbf{e}_1 +
r\\,\mathbf{e}_2$ and $\mathbf{a}_2 = q\\,\mathbf{e}_1 + s\\,\mathbf{e}_2$, the
expansion has four terms. The two with a repeated basis vector drop out,
leaving

$$
\det(\mathbf{a}_1, \mathbf{a}_2)
 = ps\\,\det(\mathbf{e}_1, \mathbf{e}_2)
 + rq\\,\det(\mathbf{e}_2, \mathbf{e}_1)
 = ps - qr,
$$

recovering the signed area we derived by hand. In general, $\det\mathbf{A}$ is
a signed sum over all ways of picking one entry from every row and every
column. Writing $\sigma(j)$ for the row chosen in column $j$, we obtain the
*permutation formula*:

$$
\det\mathbf{A} = \sum_{\sigma} \mathrm{sgn}(\sigma)\\, a_{\sigma(1)1}\\, a_{\sigma(2)2} \cdots a_{\sigma(n)n},
$$

<p align="right">(33.2.7)</p>

<a id="eq_mdl-det-permutation" name="eq_mdl-det-permutation"></a>

where $\sigma$ ranges over all $n!$ permutations of $\\{1, \ldots, n\\}$, and
$\mathrm{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots,
\mathbf{e}_{\sigma(n)})$ is $+1$ if $\sigma$ requires an even number of swaps
and $-1$ if it requires an odd number. Because any function satisfying the
three axioms must equal this formula, there can be at most one determinant.

We do not prove existence in full here. The subtle point is that
$\mathrm{sgn}(\sigma)$ is well defined (no permutation can be built from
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
$\mathrm{sgn}(\sigma)\\,f(\mathbf{I})$. Consequently,

$$
f(\mathbf{A}) = f(\mathbf{I})\\,\det\mathbf{A}.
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
 &= 2 \det \begin{bmatrix} 3 & 1 \\\\ 1 & 2 \end{bmatrix}
  - 1 \det \begin{bmatrix} 1 & 0 \\\\ 1 & 2 \end{bmatrix}
  + 0 \det \begin{bmatrix} 1 & 0 \\\\ 3 & 1 \end{bmatrix} \\
 &= 2 \cdot 5 - 1 \cdot 2 + 0 = 8.
\end{aligned}
$$

<p align="right">(33.2.8)</p>

<a id="eq_mdl-det-3x3" name="eq_mdl-det-3x3"></a>

Thus $\mathbf{M}$ maps the unit cube in $\mathbb{R}^3$ to a box of volume $8$.

For a triangular matrix, the determinant simplifies dramatically: it is just
the product of the diagonal entries. Of all the rules for computing
determinants, this is the one to remember. Suppose $\mathbf{U}$ is upper
triangular, so $u_{ij} = 0$ whenever $i \gt  j$. In the permutation formula, a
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
triangular* matrix $\left(\begin{smallmatrix}\mathbf{D}_1 & \ast\\\\ \mathbf{0} &
\mathbf{D}_2\end{smallmatrix}\right)$ whose square diagonal blocks
$\mathbf{D}_1$ and $\mathbf{D}_2$ need not be triangular themselves. Any
nonzero permutation term must pick its entries in the columns of
$\mathbf{D}_1$ from the rows of $\mathbf{D}_1$, because everything underneath
is zero. That consumes all rows of $\mathbf{D}_1$, forcing the remaining
columns to pick from the rows of $\mathbf{D}_2$; the off-diagonal block $\ast$
never contributes at all. Every surviving permutation splits into a pair of
independent permutations on the two blocks, their signs multiply, and the sum
factors cleanly:

$$
\det\begin{bmatrix}\mathbf{D}_1 & \ast\\\\ \mathbf{0} & \mathbf{D}_2\end{bmatrix}
 = \det\mathbf{D}_1\\,\det\mathbf{D}_2 .
$$

[Figure: Entries that enter the determinant](#fig_mdl-la-triangular-det) marks the entries that survive in each
case.

![Entries that enter the determinant. (a) In an upper triangular matrix, the zeros below the diagonal rule out every permutation except the diagonal one, so the determinant is the product of the diagonal entries. (b) In a block upper triangular matrix, the zero block confines every surviving permutation to the diagonal blocks $\mathbf{D}_1$ and $\mathbf{D}_2$. The entries marked $\ast$ never enter.](img/mdl-la-triangular-det.svg)

<a id="fig_mdl-la-triangular-det" name="fig_mdl-la-triangular-det"></a>

These two rules are essential in modern machine learning, not just in hand
calculations. A normalizing flow transforms a simple random variable through
an invertible neural network and must evaluate the log-determinant of the
network's Jacobian at every step, because a change of variables divides the
probability density by the local volume scaling factor
([The One-Dimensional Rule](33_chapter_mdl-probability-statistics-02-joint-distributions-and-transformations.md#subsec_mdl-change-of-variables)). Flows are therefore designed so
that each layer has a triangular or block-triangular Jacobian: the
log-determinant then reduces to a sum of $n$ scalar logarithms, avoiding the
roughly $n^3/3$ multiply--adds required for a general matrix.

Another useful symmetry is that transposing leaves the determinant unchanged:
$\det\mathbf{A}^\top = \det\mathbf{A}$. In the permutation formula for
$\mathbf{A}^\top$, each term is
$\mathrm{sgn}(\sigma)\prod_j a_{j\sigma(j)}$. Setting
$j = \sigma^{-1}(i)$ rewrites the product as $\prod_i a_{\sigma^{-1}(i)\\, i}$,
which is the term for $\mathbf{A}$ corresponding to the inverse permutation
$\sigma^{-1}$. Since undoing a sequence of swaps takes the exact same number
of swaps, $\mathrm{sgn}(\sigma^{-1}) = \mathrm{sgn}(\sigma)$.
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
\left(\begin{smallmatrix}-1 & 8\\\\ -4 & 7\end{smallmatrix}\right)$, which has
$\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$. For the composite of
[Composition](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-composition), $\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot
1 - (-1) \cdot 1 = 1$, matching $\det\mathbf{R}_{90} \cdot \det\mathbf{T} =
1 \cdot 1$.

A simple tiling picture explains why this should hold in general. Cover any
planar region with a fine grid of tiny squares. Because a linear map acts
uniformly across space, it carries every square to a parallelogram whose area
is $|\det\mathbf{A}|$ times that of the original square. Consequently, a
linear map scales the area of *every* shape by $|\det\mathbf{A}|$. Applying
$\mathbf{B}$ to a region of area $V$ produces area $|\det\mathbf{B}|\\,V$, and
applying $\mathbf{A}$ next scales it to
$|\det\mathbf{A}|\\,|\det\mathbf{B}|\\,V$. Since the composite
$\mathbf{A}\mathbf{B}$ is itself a single linear map, its scaling factor must
be this product. Using the characterization from
[The Determinant in General](#subsec_mdl-determinant-general), we can turn that intuition into a
three-line proof that handles the signs as well.

**Proposition (multiplicativity of the determinant).** *For square matrices
$\mathbf{A}$ and $\mathbf{B}$ of the same size,*

$$
\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\\,\det(\mathbf{B}).
$$

<p align="right">(33.2.9)</p>

<a id="eq_mdl-det-multiplicative" name="eq_mdl-det-multiplicative"></a>

**Proof.** Fix $\mathbf{A}$ and treat
$D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ as a function of the columns of
$\mathbf{B}$. By [Composition](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-composition), column $j$ of
$\mathbf{A}\mathbf{B}$ is $\mathbf{A}\mathbf{b}_j$. Because $\mathbf{A}$ is
linear and $\det$ is multilinear, $D$ is multilinear in the columns of
$\mathbf{B}$. If two columns of $\mathbf{B}$ coincide, the matching columns
of $\mathbf{A}\mathbf{B}$ coincide too, so $D(\mathbf{B}) = 0$ and $D$ is
alternating. Every multilinear alternating function of the columns is a
scalar multiple of the determinant ([The Determinant in General](#subsec_mdl-determinant-general)),
which gives

$$
\det(\mathbf{A}\mathbf{B}) = D(\mathbf{B}) = D(\mathbf{I})\\,\det(\mathbf{B})
 = \det(\mathbf{A})\\,\det(\mathbf{B}). \qquad \blacksquare
$$

Four consequences of [Eq. 33.2.9](#eq_mdl-det-multiplicative) appear repeatedly
throughout the rest of this chapter:

1. *Determinants commute even when matrices do not.* Because determinants are
   ordinary scalars, $\det(\mathbf{A}\mathbf{B}) =
   \det\mathbf{A}\\,\det\mathbf{B} = \det\mathbf{B}\\,\det\mathbf{A} =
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
   \mathbf{A}^{-1}$ yields $\det\mathbf{A}\\,\det\mathbf{A}^{-1} =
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
   ([Orthogonal Matrices](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-orthogonal-matrices)).

#### Invertibility and the Determinant <a id="subsec_mdl-invertibility-determinant" name="subsec_mdl-invertibility-determinant"></a>

The determinant adds a fifth equivalent condition to the invertibility
theorem of [Inverses](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-inverses), and it is the only one expressed as
a single number. In two dimensions the equivalence is immediate: the signed
area $ps - qr$ vanishes if and only if the two columns lie on the same line
through the origin (or one of them is $\mathbf{0}$), which is to say, if and
only if the columns are linearly dependent. The same holds in every dimension.

**Proposition (invertibility and the determinant).** *An $n \times n$ matrix
$\mathbf{A}$ is invertible if and only if $\det\mathbf{A} \neq 0$.
Equivalently, $\det\mathbf{A} = 0$ if and only if the columns of $\mathbf{A}$
are linearly dependent.*

**Proof.** If $\mathbf{A}$ is invertible, then
$\det\mathbf{A}\\,\det\mathbf{A}^{-1} = 1$ by consequence 3 of
multiplicativity, so $\det\mathbf{A} \neq 0$. Conversely, suppose
$\mathbf{A}$ is not invertible. By the proposition in
[Inverses](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-inverses), its columns are linearly dependent, so some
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
\begin{bmatrix}\mathbf{M}_{11} & \mathbf{M}_{12}\\\\ \mathbf{M}_{21} & \mathbf{M}_{22}\end{bmatrix}
 = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\\\ \mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11} & \mathbf{0}\\\\ \mathbf{0} & \mathbf{S}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\\\ \mathbf{0} & \mathbf{I}\end{bmatrix},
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
$\det\mathbf{M} = \det\mathbf{M}_{11}\\,\det\mathbf{S}$ (in the example,
$1 \cdot 5$), and $\mathbf{M}$ is invertible if and only if $\mathbf{S}$ is.
An outer factor is inverted by flipping the sign of its off-diagonal block.
Inverting the three factors in reverse order therefore yields

$$
\mathbf{M}^{-1}
 = \begin{bmatrix}\mathbf{I} & -\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\\\ \mathbf{0} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11}^{-1} & \mathbf{0}\\\\ \mathbf{0} & \mathbf{S}^{-1}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{0}\\\\ -\mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}.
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
[Conditioning](33_chapter_mdl-probability-statistics-03-distributions.md#subsec_mdl-mvn-conditioning).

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
 = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}\\,
   (\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})^{-1}\\,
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
= \det\mathbf{A}\\,\det(\mathbf{I}_k +
\mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$. For $k = 1$ the inner inverse is a
division, and the identity is known as the *Sherman--Morrison formula*:

$$
(\mathbf{A} + \mathbf{u}\mathbf{w}^\top)^{-1}
 = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\\,\mathbf{w}^\top\mathbf{A}^{-1}}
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
First, the scaled identity $0.1\\,\mathbf{I}_{400}$ is as well-behaved as a
matrix can be, with inverse $10\\,\mathbf{I}_{400}$, yet its
determinant $10^{-400}$ is so tiny that it underflows beneath the smallest
positive double-precision floating-point number. Second, the extreme shear
$\left(\begin{smallmatrix}1 & 10^8\\\\ 0 & 1\end{smallmatrix}\right)$ has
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

As expected, `det` on $0.1\\,\mathbf{I}_{400}$ underflows to `0.0`, while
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
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)), and the singular values are roughly
$3.618$ and $1.382$, whose product is $5 = |\det\mathbf{A}|$
([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)). In fact, for every square matrix, the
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
$\mathrm{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$: a $256 \times 784$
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
       orthogonal. Show that $\mathbf{A} = \mathrm{diag}(1, 10)$
       satisfies it but changes the angle between $(1, 1)$ and $(1, -1)$.
    1. Suppose that an invertible $\mathbf{A}$ preserves the angle between
       every pair of nonzero vectors. Apply this to the pairs
       $\mathbf{e}_i, \mathbf{e}_j$ and
       $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$ for
       $i \neq j$ to show that $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$ for
       some $c \gt  0$, so that $\mathbf{A} = c\mathbf{Q}$ with $\mathbf{Q}$
       orthogonal. Conversely, show that every such matrix preserves all
       cosine similarities.
    1. Suppose instead that $\\|\mathbf{A}\mathbf{x}\\| = \\|\mathbf{x}\\|$ for
       every $\mathbf{x}$. Expand $\\|\mathbf{x} + \mathbf{y}\\|^2$ and
       $\\|\mathbf{x} - \mathbf{y}\\|^2$ to show that $\mathbf{A}$ preserves
       every dot product, and conclude that $\mathbf{A}$ is orthogonal.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-rank-of-product" name="ex_mdl-geometry-linear-algebraic-ops-rank-of-product"></a>**Rank of a product.** A linear autoencoder sends a $d$-dimensional input
   through a hidden layer of width $k \lt  d$,
   $\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ with
   $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$ and
   $\mathbf{W}_2 \in \mathbb{R}^{d \times k}$.
    1. Let $\mathbf{A}$ be an $m \times n$ matrix and $\mathbf{B}$ an
       $n \times p$ matrix. Show that the column space of
       $\mathbf{A}\mathbf{B}$ lies in the column space of $\mathbf{A}$, and
       that the null space of $\mathbf{B}$ lies in the null space of
       $\mathbf{A}\mathbf{B}$. Use the first fact,
       and rank--nullity with the second, to prove
       $\mathrm{rank}(\mathbf{A}\mathbf{B}) \le
       \min(\mathrm{rank}\mathbf{A}, \mathrm{rank}\mathbf{B})$.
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
       they are $\left(\begin{smallmatrix}p & -q\\\\ q & p\end{smallmatrix}\right)
       = p\mathbf{I} + q\mathbf{R}_{90}$.
    1. Using $\mathbf{R}_{90}^2 = -\mathbf{I}$, show that
       $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) =
       (pr - qs)\\,\mathbf{I} + (ps + qr)\\,\mathbf{R}_{90}$, so these matrices
       multiply like the complex numbers $p + qi$.
    1. For $(p, q) \neq (0, 0)$, show that $p\mathbf{I} + q\mathbf{R}_{90} =
       \sqrt{p^2 + q^2}\\,\mathbf{R}_\phi$ for the angle $\phi$ with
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
       [Section 33.1](30_chapter_mdl-linear-algebra-01-vectors-angles-and-projections.md#sec_mdl-geometry-linear-algebraic-ops): what does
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
       makes the shear $\left(\begin{smallmatrix}1 & 10^8\\\\ 0 &
       1\end{smallmatrix}\right)$ singular. Verify it, and show that no
       smaller change of a single entry does.

1. <a id="ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update" name="ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update"></a>**Determinant of a rank-one update.** ● A *planar flow*
   (Rezende, 2015) transforms
   $\mathbf{z} \in \mathbb{R}^d$ by
   $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\\,h(\mathbf{w}\cdot\mathbf{z} + b)$
   for vectors $\mathbf{u}, \mathbf{w}$, a scalar $b$, and a scalar
   nonlinearity $h$. Computing the density of $f(\mathbf{z})$ requires the
   determinant of the Jacobian
   $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\\,\mathbf{u}\mathbf{w}^\top$.
    1. Use multilinearity and the alternating property to show
       $\det(\mathbf{u}\mathbf{w}^\top) = 0$ for $n \times n$ matrices with
       $n \ge 2$.
    1. Verify the two factorizations
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\\\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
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
       $\mathbf{I} + c\\,\mathbf{u}\mathbf{w}^\top$, where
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
       \sum_t p_{bhit}\\,v_{bhtj}$, where $p_{bhit}$ are the attention weights,
       and check both against `@` with `swapaxes`.
    1. Count the multiply--adds of each contraction as a product of the
       sizes. Compare them with the multiply--adds of applying one
       $d_h \times d_h$ linear map to every query, and find the number of
       keys $n_k$ beyond which the scores cost more.
    1. Write $\mathrm{tr}(\mathbf{A}^\top\mathbf{A})$,
       $\mathrm{tr}(\mathbf{A}\mathbf{A}^\top)$ and $\sum_{ij}
       a_{ij}^2$ as one `einsum` each for a random $3 \times 5$ matrix, and
       check that they agree. Which of the two equalities is an instance of
       [Eq. 33.2.2](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#eq_mdl-trace-cyclic), and why does the other one hold?

[Discussions](https://d2l.discourse.group/t/36855)

