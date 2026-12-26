# Calculus and Automatic Differentiation — Part 3 of 4

Part 3 of 4 of [Calculus and Automatic Differentiation](31_chapter_mdl-calculus.md).

## Matrix Calculus <a id="sec_mdl-matrix-calculus" name="sec_mdl-matrix-calculus"></a>

In the last two sections we treated a loss as a function of scalar variables.
In [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus) we assembled its gradient as a
column of partial derivatives, and in [Section 34.3](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-chain-rule-graphs) we
computed that column by a backward pass through a graph with one number per
node. A neural network, however, is not written in scalars: each layer maps a
vector to a vector, and its weights form a matrix. What is the derivative of a
loss with respect to a vector or a matrix, and how do we compute it for a whole
layer at once?

A network small enough to work by hand shows what is needed. Consider a network
with two inputs, two ReLU hidden units, and one output,

$$
g(\mathbf x)=\mathbf w\_2^\top\boldsymbol\varphi(\mathbf W\_1\mathbf x+\mathbf b),\qquad
\mathbf W\_1=\begin{pmatrix}1&2\\\\3&-1\end{pmatrix},\quad
\mathbf b=\begin{pmatrix}0\\\\-4\end{pmatrix},\quad
\mathbf w\_2=\begin{pmatrix}2\\\\-1\end{pmatrix},
$$

where $\boldsymbol\varphi$ applies $\max(0,\cdot)$ to each entry. At
$\mathbf x=(1,1)$ the pre-activations are $\mathbf W\_1\mathbf x+\mathbf b=(3,-2)$,
so the second hidden unit is off, the hidden vector is $(3,0)$, and the output
is $g=6$. A training step raises three questions about this output. First, if
the input moves by a small $\boldsymbol\delta$, the output changes by
$2\delta\_1+4\delta\_2$, a row of two numbers that is the transpose of the column
gradient. Second, if the weight matrix moves by $\Delta\mathbf W\_1$, the output
changes by $2\\,\Delta W\_{11}+2\\,\Delta W\_{12}$ and not at all through the
second row, so the derivative with respect to a matrix is itself a matrix,
$\left(\begin{smallmatrix}2&2\\\\0&0\end{smallmatrix}\right)$. Third, the hidden
layer $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W\_1\mathbf x+\mathbf b)$ maps
a vector to a vector. Neither a scalar slope nor a gradient vector describes
its derivative, yet the output depends on $\mathbf W\_1$ only through that layer.

Derivatives like these are surprisingly easy to get wrong by hand. If you drop
a transpose on a square weight matrix, the dimensions still match, no error is
raised, and training simply goes astray. Reference tables of matrix derivatives
run to hundreds of entries, yet looking up formulas does little to protect
against that kind of slip.

This section answers all three questions with a single object and a single
principle. The derivative of a vector-valued map is a matrix, the *Jacobian*,
defined as the map's best linear approximation. Composing maps multiplies their
Jacobians, so the derivative of a network becomes a product of matrices, one
per layer. Every gradient a layer needs (linear and quadratic forms, least
squares, matrix products, and softmax) then follows from one method: write down
the first-order change of the function and read off the gradient as its
coefficient. That same method produces the backward pass of each layer used in
[Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop), as well as $\mathbf p-\mathbf y$, the classifier
gradient of [The Gradient](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax_and_derivatives).

Three results are worth remembering: the product of Jacobians
[Eq. 34.4.6](#eq_mdl-jacobian-product), the rule that a gradient always has the shape
of its variable, and the backward rule [Eq. 34.4.9](#eq_mdl-matmul-vjp) for a matrix
product. You can skip the proof of the chain rule on a first reading, but not
the differential method ([The Differential Method](#subsec_mdl-differential-method)), since
everything that follows relies on it.

We use the following imports throughout this section.

<a id="mdl-matrix-calculus-matrix-calculus" name="mdl-matrix-calculus-matrix-calculus"></a>

```python
import numpy as np
import torch
```

### The Jacobian <a id="subsec_mdl-jacobian" name="subsec_mdl-jacobian"></a>

#### The Best Linear Approximation <a id="the-best-linear-approximation" name="the-best-linear-approximation"></a>

Near $\mathbf x=(1,1)$ the hidden layer of our network is affine, so its
linear approximation is exact there and leaves no error to study. Let us
therefore begin with a curved map that we will reuse as a running example here
and in the next section, returning to the network once the definition is in
place:

$$
\mathbf f(x,y)=\begin{pmatrix}x+\sin y\\\\ y+x^2/2\end{pmatrix},\qquad
\mathbf x\_0=(0.5,\ 0.5).
$$

At $\mathbf x\_0$, the map evaluates to $\mathbf f(\mathbf x\_0)=(0.9794,\ 0.6250)$.
Each of the two outputs has two partial derivatives:
$\partial f\_1/\partial x=1$, $\partial f\_1/\partial y=\cos y=0.8776$,
$\partial f\_2/\partial x=x=0.5$, and $\partial f\_2/\partial y=1$. We arrange
these four numbers in a matrix with one row per output and one column per
input,

$$
\mathbf J(\mathbf x\_0)=\begin{pmatrix}1&\cos 0.5\\\\0.5&1\end{pmatrix}
=\begin{pmatrix}1&0.8776\\\\0.5&1\end{pmatrix}.
$$

Column $j$ records how both outputs respond when input $j$ moves. This matrix
is the derivative of $\mathbf f$ at $\mathbf x\_0$, in the sense that
$\mathbf f(\mathbf x\_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x\_0)+\mathbf J\boldsymbol\delta$
for small $\boldsymbol\delta$, and no other matrix approximates $\mathbf f$ as
closely.

In one variable, the derivative is the slope of the best straight-line fit,
$f(x+\delta)\approx f(x)+f'(x)\\,\delta$. The vector-valued generalization rests
on the same local approximation. We say that $\mathbf f:\mathbb R^n\to\mathbb R^m$
is *differentiable* at $\mathbf x$ if there is a matrix
$\mathbf J\in\mathbb R^{m\times n}$ such that

$$
\mathbf f(\mathbf x+\boldsymbol\delta)
   = \mathbf f(\mathbf x) + \mathbf J\\,\boldsymbol\delta + o(\\|\boldsymbol\delta\\|),
$$

<p align="right">(34.4.1)</p>

<a id="eq_mdl-jacobian-linearization" name="eq_mdl-jacobian-linearization"></a>

meaning that the error of the linear model $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$
divided by $\\|\boldsymbol\delta\\|$ tends to zero as $\boldsymbol\delta\to\mathbf 0$.
Whenever such a matrix exists, it is unique. We call it the *Jacobian*
$\mathbf J\_{\mathbf f}(\mathbf x)$, and its entries are simply the partial
derivatives:

$$
[\mathbf J\_{\mathbf f}]\_{ij} = \frac{\partial f\_i}{\partial x\_j}.
$$

<p align="right">(34.4.2)</p>

<a id="eq_mdl-jacobian-entries" name="eq_mdl-jacobian-entries"></a>

To see why, substitute the perturbation $\boldsymbol\delta=t\\,\mathbf e\_j$ (a
small step along coordinate axis $j$) into [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
and look at component $i$. Dividing by $t$ and letting $t\to0$ leaves
$\partial f\_i/\partial x\_j$ in the $(i,j)$ slot, regardless of which matrix
$\mathbf J$ we started with. The partial derivatives therefore supply the
entries of $\mathbf J$, while the linear approximation is what defines it.

The existence of partial derivatives alone does not guarantee
differentiability. Consider the function $f(x,y)=2xy/(x^2+y^2)$ with
$f(0,0)=0$ from [Differentiability and the Gradient](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-gradient): both partials are $0$ at the
origin, yet $f$ equals $1$ everywhere along the diagonal $x=y$. The only
candidate Jacobian is the zero row vector, whose approximation error along the
diagonal remains $1$ no matter how small $\boldsymbol\delta$ is, so $f$ has no
Jacobian at the origin. Continuity of the partial derivatives is sufficient to
rule out such behavior: if every partial $\partial f\_i/\partial x\_j$ exists in
a neighborhood of $\mathbf x$ and is continuous at $\mathbf x$, then $\mathbf f$
is differentiable at $\mathbf x$ (Rudin, 1976).

Figure: A differentiable map is locally its Jacobian illustrates the definition geometrically:
near $\mathbf x\_0$, the map acts like its Jacobian. A circle of radius $r$
around $\mathbf x\_0$ maps nearly onto the ellipse
$\mathbf f(\mathbf x\_0)+\mathbf J\boldsymbol\delta$ ($\\|\boldsymbol\delta\\|=r$),
whose semi-axes are $r$ times the singular values of $\mathbf J$ (as shown in
[Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank), any matrix maps the unit circle to an ellipse
with these semi-axes). Here the singular values are $1.706$ and $0.329$, so the
circle of radius $0.35$ becomes an ellipse with semi-axes $0.60$ and $0.12$.
The largest gap between the true image and the ellipse is $0.061$ at $r=0.35$
and $0.015$ at $r=0.175$: halving the radius cuts the gap fourfold.

![A differentiable map is locally its Jacobian. Two circles of radius $0.35$ and $0.175$ around $\mathbf x\_0=(0.5,0.5)$ (left) and their images under $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (right, blue) against the ellipses $\mathbf f(\mathbf x\_0)+\mathbf J(\mathbf x\_0)\boldsymbol\delta$ (orange, dashed). The semi-axes of each ellipse are the radius times the singular values $1.71$ and $0.33$ of $\mathbf J$. Halving the radius cuts the largest gap between image and ellipse from $0.061$ to $0.015$, the $o(\\|\boldsymbol\delta\\|)$ remainder.](img/mdl-cal-jacobian-ellipse.svg)

<a id="fig_mdl-cal-jacobian-ellipse" name="fig_mdl-cal-jacobian-ellipse"></a>

The definition guarantees that the error of the linear model divided by
$\\|\boldsymbol\delta\\|$ tends to zero, but it does not say how fast. Let us
shrink a perturbation tenfold at a time and inspect that ratio.

<a id="matrix-calculus-autodiff-jacobian-finite-diff" name="matrix-calculus-autodiff-jacobian-finite-diff"></a>

```python
def f(v):                                   # the running map, R^2 -> R^2
    x, y = v
    return np.array([x + np.sin(y), y + x**2 / 2])

def J(v):                                   # its Jacobian, entry by entry
    x, y = v
    return np.array([[1.0, np.cos(y)], [x, 1.0]])

x0 = np.array([0.5, 0.5])
for s in [1, 0.1, 0.01, 0.001]:
    delta = s * np.array([0.2, 0.1])
    err = np.linalg.norm(f(x0 + delta) - f(x0) - J(x0) @ delta)
    print(f'|delta| = {np.linalg.norm(delta):.1e}   '
          f'error / |delta| = {err / np.linalg.norm(delta):.1e}')
```

The ratio drops from $0.09$ to $0.009$, $0.0009$, and $0.00009$. It tends to
zero, confirming the $o(\\|\boldsymbol\delta\\|)$ remainder in the definition.
Notice that it also falls tenfold for every tenfold reduction in
$\\|\boldsymbol\delta\\|$, which means the error itself falls a hundredfold and
is $O(\\|\boldsymbol\delta\\|^2)$. The definition promises only the first
property; the faster quadratic decay holds because $\mathbf f$ has continuous
second derivatives.

#### Gradients, Hessians, and the Shape of a Derivative <a id="gradients-hessians-and-the-shape-of-a-derivative" name="gradients-hessians-and-the-shape-of-a-derivative"></a>

Both the gradient and the Hessian from [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)
are special cases of the Jacobian. Viewing them this way settles a shape
question that arises in every hand derivation: whether a derivative is a row or
a column, and how a derivative with respect to a matrix should be arranged.

For a scalar-valued function $f:\mathbb R^n\to\mathbb R$ ($m=1$), the Jacobian
is a single row, $\partial f/\partial\mathbf x=[\partial f/\partial x\_1,\ldots,\partial f/\partial x\_n]$,
and [Eq. 34.4.1](#eq_mdl-jacobian-linearization) becomes the first-order expansion
$f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\\,\boldsymbol\delta$.
In [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus) we wrote the gradient as a column
vector. The two are simply transposes of each other,

$$
\nabla\_{\mathbf x} f = \Bigl(\frac{\partial f}{\partial\mathbf x}\Bigr)^{\\!\top},
$$

<p align="right">(34.4.3)</p>

<a id="eq_mdl-grad-is-jacobian-transpose" name="eq_mdl-grad-is-jacobian-transpose"></a>

and we use both in this book, each for its own purpose. Jacobians of
vector-valued maps are $m\times n$, with one row per output, so that the chain
rule below composes cleanly without transposes. Gradients of scalars are column
vectors, $\nabla\_{\mathbf x}f$, matching the shape of $\mathbf x$ so an
optimizer can subtract them directly. For our opening network,
$\partial g/\partial\mathbf x=(2,\ 4)$ is a $1\times2$ Jacobian, while
$\nabla\_{\mathbf x}g=(2,4)^\top$ is the column gradient.

A scalar function of a matrix $\mathbf W\in\mathbb R^{p\times q}$ needs one
more convention. We define its gradient $\nabla\_{\mathbf W}f$ as the
$p\times q$ matrix with entries $\partial f/\partial W\_{ij}$, matching the
shape of $\mathbf W$. The first-order expansion then reads

$$
f(\mathbf W+\mathbf E)=f(\mathbf W)+\langle\nabla\_{\mathbf W}f,\ \mathbf E\rangle+o(\\|\mathbf E\\|),
\qquad
\langle\mathbf A,\mathbf B\rangle=\mathrm{tr}(\mathbf A^\top\mathbf B)=\sum\_{ij}A\_{ij}B\_{ij},
$$

<p align="right">(34.4.4)</p>

<a id="eq_mdl-matrix-gradient" name="eq_mdl-matrix-gradient"></a>

where the inner product $\langle\cdot,\cdot\rangle$ multiplies two matrices of
the same shape entry by entry and sums the products, just like the ordinary dot
product of the matrices flattened into vectors. In words, the first-order
change in $f$ is the sum over all entries of "sensitivity times nudge". In our
opening example, $\nabla\_{\mathbf W\_1}g$ is the $2\times2$ matrix
$\left(\begin{smallmatrix}2&2\\\\0&0\end{smallmatrix}\right)$, and
$\langle\nabla\_{\mathbf W\_1}g,\Delta\mathbf W\_1\rangle=2\\,\Delta W\_{11}+2\\,\Delta W\_{12}$
recovers the change we found earlier. This gives a single sanity check for
every formula in the section: a gradient always has the shape of its variable.
If a derived gradient does not, a transpose is missing.

Differentiating once more brings in the Hessian. The gradient field
$\nabla f:\mathbb R^n\to\mathbb R^n$ is itself a vector-valued map, and its
Jacobian is the matrix of second partials, the Hessian $\mathbf H\_f$, whose
entries are $[\mathbf H\_f]\_{ij}=\partial^2 f/\partial x\_i\partial x\_j$. Strictly
speaking, $[\mathbf J\_{\nabla f}]\_{ij}=\partial^2 f/\partial x\_j\partial x\_i$
takes the two derivatives in the opposite order, but the two agree, and
$\mathbf H\_f$ is symmetric, whenever the mixed partials are continuous (the
Clairaut–Schwarz theorem of [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)).

### The Chain Rule for Jacobians <a id="the-chain-rule-for-jacobians" name="the-chain-rule-for-jacobians"></a>

A neural network is a composition of layers. On a graph of scalars, the chain
rule summed the product of derivatives over every path from an input to an
output ([The Chain Rule as a Sum over Paths](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-chain-rule-paths)). When the layers are vector-valued
maps, that sum over paths becomes a matrix product.

#### Composition as a Matrix Product <a id="composition-as-a-matrix-product" name="composition-as-a-matrix-product"></a>

**Proposition (chain rule).** *If $\mathbf f:\mathbb R^n\to\mathbb R^p$ is
differentiable at $\mathbf x$ and $\mathbf g:\mathbb R^p\to\mathbb R^m$ is
differentiable at $\mathbf f(\mathbf x)$, then $\mathbf g\circ\mathbf f$ is
differentiable at $\mathbf x$ and*

$$
\mathbf J\_{\mathbf g\circ\mathbf f}(\mathbf x)
   = \mathbf J\_{\mathbf g}\\!\bigl(\mathbf f(\mathbf x)\bigr)\\,\mathbf J\_{\mathbf f}(\mathbf x).
$$

<p align="right">(34.4.5)</p>

<a id="eq_mdl-jacobian-chain" name="eq_mdl-jacobian-chain"></a>

**Proof.** Write $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J\_{\mathbf f}(\mathbf x)$, and $\mathbf B=\mathbf J\_{\mathbf g}(\mathbf y)$.
The idea is simply to substitute the linear model for $\mathbf f$ into the
linear model for $\mathbf g$. By [Eq. 34.4.1](#eq_mdl-jacobian-linearization),
$\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\\|\boldsymbol\delta\\|)$. Calling that displacement
$\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\\|\boldsymbol\delta\\|)$ and
passing it to $\mathbf g$ gives

$$
\mathbf g\bigl(\mathbf f(\mathbf x+\boldsymbol\delta)\bigr)
   = \mathbf g(\mathbf y) + \mathbf B\\,\boldsymbol\eta + o(\\|\boldsymbol\eta\\|)
   = \mathbf g(\mathbf y) + \mathbf B\mathbf A\\,\boldsymbol\delta + o(\\|\boldsymbol\delta\\|).
$$

The second equality relies on two facts. First, multiplying an
$o(\\|\boldsymbol\delta\\|)$ remainder by the fixed matrix $\mathbf B$ leaves it
$o(\\|\boldsymbol\delta\\|)$. Second, because
$\\|\boldsymbol\eta\\|\le\\|\mathbf A\\|\\,\\|\boldsymbol\delta\\|+o(\\|\boldsymbol\delta\\|)$
is bounded by a constant multiple of $\\|\boldsymbol\delta\\|$, the remainder
$o(\\|\boldsymbol\eta\\|)$ from $\mathbf g$ is also $o(\\|\boldsymbol\delta\\|)$;
this is the one step that is not purely algebraic. The coefficient of
$\boldsymbol\delta$ is therefore a matrix satisfying
[Eq. 34.4.1](#eq_mdl-jacobian-linearization), and by uniqueness it is the Jacobian of
the composite: $\mathbf J\_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$.
$\blacksquare$

Looking at a single entry of the product recovers the scalar sum over paths:
$[\mathbf B\mathbf A]\_{ik}=\sum\_j (\partial g\_i/\partial y\_j)(\partial f\_j/\partial x\_k)$
sums, over all intermediate variables $y\_j$, the product of derivatives along
each path from $x\_k$ to $g\_i$.

#### The Jacobian of a Network <a id="the-jacobian-of-a-network" name="the-jacobian-of-a-network"></a>

Returning to our opening network, we can view it as a composition of three
maps: the affine transformation $\mathbf a=\mathbf W\_1\mathbf x+\mathbf b$, the
ReLU activation $\mathbf h=\boldsymbol\varphi(\mathbf a)$, and the linear
output $g=\mathbf w\_2^\top\mathbf h$. The first map is already affine, so its
Jacobian is $\mathbf W\_1$; the bias shifts the value without changing the
slope. The ReLU acts on each entry independently, with slope $1$ where $a\_i\gt 0$
and $0$ where $a\_i\lt 0$, so its Jacobian is the diagonal matrix
$\mathrm{diag}(\mathbf m)$ formed from the *mask* $\mathbf m$ of these
slopes. Finally, the output map has Jacobian $\mathbf w\_2^\top$. At
$\mathbf x=(1,1)$, where $\mathbf a=(3,-2)$ and $\mathbf m=(1,0)$, the chain
rule multiplies the three factors:

$$
\mathbf J\_g(\mathbf x)=\mathbf w\_2^\top\mathrm{diag}(\mathbf m)\\,\mathbf W\_1
=\begin{pmatrix}2&-1\end{pmatrix}\begin{pmatrix}1&0\\\\0&0\end{pmatrix}\begin{pmatrix}1&2\\\\3&-1\end{pmatrix}
=\begin{pmatrix}2&0\end{pmatrix}\begin{pmatrix}1&2\\\\3&-1\end{pmatrix}
=\begin{pmatrix}2&4\end{pmatrix}.
$$

The mask zeroes out the second entry of $\mathbf w\_2^\top$, so the second row
of $\mathbf W\_1$ never reaches the output: the weights of an inactive unit
contribute nothing to the derivative (Figure: The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the…).
The resulting row $(2,4)$ matches the change $2\delta\_1+4\delta\_2$ from the
opening. At a different input, the mask changes and so does the Jacobian. For
instance, at $\mathbf x=(2,-3)$ the pre-activations are $(-4,5)$, the mask
flips to $(0,1)$, and $\mathbf J\_g=(0,\ -1)\\,\mathbf W\_1=(-3,\ 1)$. Because
ReLU is piecewise linear, a finite difference along each axis reproduces these
entries exactly for any step small enough to keep the mask fixed (exercise
[Jacobian of a ReLU network](#ex_mdl-matrix-calculus-relu-jacobian)).

![The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the product of three matrices. The second unit's pre-activation is $-2$, so its mask entry is $0$ and the second row of $\mathbf W\_1$ never reaches the output: $\mathbf J\_g=\mathbf w\_2^\top\mathrm{diag}(1,0)\\,\mathbf W\_1=(2,\ 4)$.](img/mdl-cal-relu-net-jacobian.svg)

<a id="fig_mdl-cal-relu-net-jacobian" name="fig_mdl-cal-relu-net-jacobian"></a>

Every multilayer perceptron is built from the same two kinds of factors. A
dense layer $\mathbf x\mapsto\mathbf W\mathbf x$ has Jacobian $\mathbf W$. An
elementwise activation $\boldsymbol\varphi(\mathbf x)=(\varphi(x\_1),\ldots,\varphi(x\_n))$
does not couple distinct coordinates, so its Jacobian is diagonal:
$\mathbf J\_{\boldsymbol\varphi}(\mathbf x)=\mathrm{diag}\bigl(\varphi'(x\_1),\ldots,\varphi'(x\_n)\bigr)$.
This assumes that $\varphi$ is differentiable at every $x\_i$; ReLU has no
derivative at $0$, where frameworks supply a fixed value by convention
([Nondifferentiable Points](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-tangent-fails)). A network of depth $K$ is a composition
$\mathbf f=\mathbf f\_K\circ\cdots\circ\mathbf f\_1$, and iterating
[Eq. 34.4.5](#eq_mdl-jacobian-chain) turns its derivative into a single product,

$$
\mathbf J = \mathbf J\_K\\,\mathbf J\_{K-1}\cdots\mathbf J\_1,
$$

<p align="right">(34.4.6)</p>

<a id="eq_mdl-jacobian-product" name="eq_mdl-jacobian-product"></a>

with each factor evaluated at the input of its own layer. For alternating dense
layers and activations, this becomes
$\mathbf J=\mathrm{diag}(\boldsymbol\varphi\_K')\\,\mathbf W\_K\cdots
\mathrm{diag}(\boldsymbol\varphi\_1')\\,\mathbf W\_1$: weight matrices
interleaved with diagonal matrices. Because multiplying a vector by a diagonal
matrix simply scales each entry, each activation factor costs $O(n)$
operations rather than $O(n^2)$.

Let us now define the 2-2-1 network in code, which we will reuse later in the
section, and compare the product $\mathbf w\_2^\top\mathrm{diag}(\mathbf m)\mathbf W\_1$
against the gradient returned by automatic differentiation.

<a id="mdl-matrix-calculus-the-jacobian-of-a-network" name="mdl-matrix-calculus-the-jacobian-of-a-network"></a>

```python
W1, b = torch.tensor([[1.0, 2.0], [3.0, -1.0]]), torch.tensor([0.0, -4.0])
w2, x = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ torch.relu(W1 @ x + b)

m = (W1 @ x + b > 0).float()                 # the ReLU mask
print('by hand    :', (w2 @ torch.diag(m) @ W1).numpy())
print('by autograd:', torch.func.grad(g)(x, W1, b, w2).numpy())
```

Both lines print $(2,4)$, as expected.

The product [Eq. 34.4.6](#eq_mdl-jacobian-product) also tells us how large or small a
derivative can grow through a deep network. When every factor is the same
matrix $\mathbf W$ (as in a recurrent network applying one weight matrix at
every step, ignoring the activations), the product simplifies to $\mathbf W^K$.
For a diagonalizable matrix $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$
we have $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, so for large
$K$ its norm grows or shrinks like $|\lambda\_{\max}|^K$, where $\lambda\_{\max}$
is the eigenvalue of largest magnitude: $0.9^{50}\approx0.005$, whereas
$1.1^{50}\approx117$. This exponential scaling is the vanishing and exploding
gradient problem of deep and recurrent networks
([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability), [Section 8.5](13_chapter_recurrent-neural-networks.md#sec_bptt)). Keep in mind that
$|\lambda\_{\max}|^K$ describes only the long-run rate. When the eigenvectors in
$\mathbf V$ are far from orthogonal, the product can grow for many steps before
eventually decaying ([Transient Growth](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-transient-growth)), and a product of
distinct factors is governed by singular values rather than eigenvalues
([Products of Jacobians](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#subsec_mdl-jacobian-products)).

Notice, however, an important limitation of [Eq. 34.4.6](#eq_mdl-jacobian-product)
for training: it gives the derivative with respect to the *input*. The weight
matrices $\mathbf W\_k$ appear in it as fixed factors rather than variables, so
it does not yet tell us how the output changes when a weight changes. Computing
weight gradients requires one more rule per layer, which
[Backward Rules of a Layer](#subsec_mdl-layer-vjp) derives and applies to this same network.

#### The Order of Multiplication <a id="the-order-of-multiplication" name="the-order-of-multiplication"></a>

Because matrix multiplication is associative, we may bracket the product
[Eq. 34.4.6](#eq_mdl-jacobian-product) in any order and obtain the exact same matrix.
Yet different bracketings differ enormously in cost, by a factor that grows
with the width of the network. In training we want the gradient of a scalar
loss $\ell$, so the chain starts on the left with a row vector: the $1\times h$
Jacobian $\mathbf u^\top=\partial\ell/\partial\mathbf h\_K$ of the loss with
respect to the last layer's output $\mathbf h\_K$. Multiplying from the left
keeps every intermediate result a row vector, so every step is a matrix–vector
product. Multiplying from the right instead forms expensive matrix–matrix
products all the way across until the row vector finally arrives at the end.
The cheap order is the one that keeps every step a matrix–vector product.

A quick operation count makes the gap concrete. Consider
$\mathbf u^\top\mathbf J\_3\mathbf J\_2\mathbf J\_1$ with shapes $1\times h$,
$h\times h$, $h\times h$, and $h\times n$, taking $h=n=1000$ and recalling that
multiplying a $p\times q$ matrix by a $q\times r$ matrix costs $pqr$
multiplications. From the left, we perform three matrix–vector products for a
total of $h^2+h^2+hn=3\times10^6$ multiplications. From the right, forming
$\mathbf J\_2\mathbf J\_1$ and then $\mathbf J\_3(\mathbf J\_2\mathbf J\_1)$ costs
$h^2n=10^9$ multiplications each, and the final product with $\mathbf u^\top$
adds $hn=10^6$, totaling $2.001\times10^9$. Three million against two billion
is a factor of about $670$, or $2h/3$
(Figure: Two orders for $\mathbf u^\top\mathbf J\_3\mathbf J\_2\mathbf J\_1$ with…).

![Two orders for $\mathbf u^\top\mathbf J\_3\mathbf J\_2\mathbf J\_1$ with $h=n=1000$. From the left every intermediate is a $1\times h$ row and every step is a matrix–vector product: $3\times10^6$ multiplications. From the right the first two steps are matrix–matrix products of $10^9$ multiplications each. The shapes, not the depth, decide the cost.](img/mdl-cal-jacobian-chain-order.svg)

<a id="fig_mdl-cal-jacobian-chain-order" name="fig_mdl-cal-jacobian-chain-order"></a>

These two orders correspond to two directions through the network. Multiplying
from the left propagates the sensitivity of the output backward through the
layers, at the cost of one matrix–vector product per layer. Multiplying from
the right is the cheap order when a column vector $\mathbf v$ stands at the
right end of the chain: it propagates a single input direction forward and
yields $\mathbf J\mathbf v$. Algorithms that automate these two orders are
called reverse-mode and forward-mode automatic differentiation
([Section 34.5](#sec_mdl-matrix-calculus-autodiff)).

The count above assumed layers of equal width. When the factors have varying
shapes, neither end-to-end order need be optimal. For a chain, the cheapest
parenthesization can be found by dynamic programming (exercise
[Cheapest chain order](#ex_mdl-matrix-calculus-chain-order)); for a general computation graph,
the problem is NP-complete (Naumann, 2008).

### Derivatives with Respect to Vectors and Matrices <a id="subsec_mdl-matrix-identities" name="subsec_mdl-matrix-identities"></a>

Training a layer requires the gradient of a scalar loss with respect to vectors
and matrices alike: its input, its weights, and its bias. In this section we
derive every gradient we need with a single method, one that automatically
returns each result in the shape of its variable.

#### The Differential Method <a id="subsec_mdl-differential-method" name="subsec_mdl-differential-method"></a>

Write $d\mathbf x$ for a small perturbation of the variable and $df$ for the
part of the resulting change in $f$ that is linear in $d\mathbf x$—simply the
term $\mathbf J\boldsymbol\delta$ of [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
with $\boldsymbol\delta$ renamed $d\mathbf x$. By
[Eq. 34.4.1](#eq_mdl-jacobian-linearization) and [Eq. 34.4.4](#eq_mdl-matrix-gradient),
this linear part is an inner product with the gradient,

$$
df=\langle\nabla f,\ d\mathbf x\rangle,
$$

<p align="right">(34.4.7)</p>

<a id="eq_mdl-differential-rule" name="eq_mdl-differential-rule"></a>

for both vector variables ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$)
and matrix variables. We can read [Eq. 34.4.7](#eq_mdl-differential-rule) in two
ways. Given the gradient, it tells us how $f$ responds to a nudge. Given $f$,
it gives a direct recipe for the gradient: compute $df$ using the ordinary
rules of differentiation, rearrange it into the form
$\langle\mathbf M,\\,d\mathbf x\rangle$, and read off $\nabla f=\mathbf M$.
This reading is unambiguous because a linear function of $d\mathbf x$ can be
written as $\langle\mathbf M,d\mathbf x\rangle$ for only one $\mathbf M$:
setting $d\mathbf x$ to the matrix with a single $1$ in position $(i,j)$ and
zeros elsewhere isolates $M\_{ij}$.

Four familiar rules suffice to compute $df$. First, the differential is linear.
Second, it obeys the product rule
$d(\mathbf A\mathbf B)=d\mathbf A\\,\mathbf B+\mathbf A\\,d\mathbf B$, because
expanding $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ differs from
$\mathbf A\mathbf B+d\mathbf A\\,\mathbf B+\mathbf A\\,d\mathbf B$ only by the
second-order term $d\mathbf A\\,d\mathbf B$. Third, it commutes with
transposition, $d(\mathbf A^\top)=(d\mathbf A)^\top$. Fourth, a scalar function
applied entry by entry obeys the scalar chain rule in every entry,
$d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, where $\odot$
denotes elementwise multiplication.

To rearrange $df$ into the form $\langle\mathbf M,d\mathbf x\rangle$, we need
just one more tool. The *move rule* shifts a factor standing next to
$d\mathbf x$ across to the other side of the inner product:

$$
\langle\mathbf A,\ \mathbf B\mathbf C\rangle
=\langle\mathbf B^\top\mathbf A,\ \mathbf C\rangle
=\langle\mathbf A\mathbf C^\top,\ \mathbf B\rangle,
$$

which follows directly from the cyclic property of the trace,
$\mathrm{tr}(\mathbf X\mathbf Y)=\mathrm{tr}(\mathbf Y\mathbf X)$:
$\mathrm{tr}(\mathbf A^\top\mathbf B\mathbf C)=\mathrm{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\mathrm{tr}(\mathbf C\mathbf A^\top\mathbf B)=\mathrm{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$.
In words, a factor to the left of the variable moves across as its transpose on
the left, while a factor to the right moves across as its transpose on the
right. An elementwise factor moves across unchanged,
$\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$,
since both sides equal $\sum\_{ij}A\_{ij}B\_{ij}C\_{ij}$.

The two simplest cases take one line each. For a linear form,
$d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$,
so $\nabla\_{\mathbf x}\\,\mathbf a^\top\mathbf x=\mathbf a$. For a quadratic
form, the product rule hits both copies of $\mathbf x$:

$$
\begin{aligned}
d(\mathbf x^\top\mathbf A\mathbf x)
&=d\mathbf x^\top\mathbf A\mathbf x+\mathbf x^\top\mathbf A\\,d\mathbf x
=\mathbf x^\top\mathbf A^\top d\mathbf x+\mathbf x^\top\mathbf A\\,d\mathbf x \\
&=\bigl\langle(\mathbf A+\mathbf A^\top)\mathbf x,\ d\mathbf x\bigr\rangle.
\end{aligned}
$$

In the second equality we transposed a $1\times1$ matrix:
$d\mathbf x^\top\mathbf A\mathbf x$ is a scalar, so it equals its own
transpose $\mathbf x^\top\mathbf A^\top d\mathbf x$. Reading off the
coefficient yields
$\nabla\_{\mathbf x}\\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$,
which simplifies to $2\mathbf A\mathbf x$ whenever $\mathbf A$ is symmetric.

Writing out indices offers a second route. Entry by entry, the same derivative
is
$\partial\bigl(\sum\_{ij}x\_iA\_{ij}x\_j\bigr)/\partial x\_k=\sum\_jA\_{kj}x\_j+\sum\_ix\_iA\_{ik}$,
recovering the $k$-th entry of $(\mathbf A+\mathbf A^\top)\mathbf x$. Index
derivations are longer, but they leave no doubt about transposes;
[Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop) uses them to derive the matrix-product rule.

A fast sanity check on any matrix identity is to set every matrix to
$1\times1$, in which case the formula must reduce to the familiar scalar rule.
Our quadratic-form gradient passes, since $\frac{d}{dx}(ax^2)=2ax=(a+a)x$.
This *$1\times1$ check* reliably catches a wrong coefficient or a missing term,
but it is blind to transposes and factor order because $1\times1$ matrices
commute and equal their own transposes. The shape rule catches most transpose
errors, though unfortunately not when the factor is square—the exact pitfall we
warned about at the start of the section. For square factors, only a numerical
check will catch the mistake. Take
$\mathbf A=\left(\begin{smallmatrix}0&1\\\\0&0\end{smallmatrix}\right)$ and
$\mathbf x=(1,2)$. Then $\mathbf x^\top\mathbf A\mathbf x=x\_1x\_2$, whose true
gradient $(x\_2,x\_1)=(2,1)$ equals $(\mathbf A+\mathbf A^\top)\mathbf x$. The
naive guess $2\mathbf A\mathbf x=(4,0)$, suggested by the scalar rule $2ax$,
passes the $1\times1$ check, has the right shape, and is still wrong.

The differential method handles matrix variables with no extra effort. For the
least-squares loss $\ell=\\|\mathbf W\mathbf x-\mathbf y\\|^2$ with residual
$\mathbf r=\mathbf W\mathbf x-\mathbf y$, varying $\mathbf W$ gives
$d\mathbf r=d\mathbf W\\,\mathbf x$, and the move rule shifts $\mathbf x$ to the
other side:
$d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Therefore,

$$
\nabla\_{\mathbf W}\\|\mathbf W\mathbf x-\mathbf y\\|^2 = 2\\,(\mathbf W\mathbf x-\mathbf y)\\,\mathbf x^\top,
$$

<p align="right">(34.4.8)</p>

<a id="eq_mdl-lstsq-grad" name="eq_mdl-lstsq-grad"></a>

a rank-one outer product of the residual with the input, automatically in the
shape of $\mathbf W$. When $\mathbf x$ varies instead,
$d\mathbf r=\mathbf W\\,d\mathbf x$ and
$\nabla\_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. In both cases, the gradient
is twice the residual multiplied by the transpose of whichever factor
multiplies the variable.

#### Backward Rules of a Layer <a id="subsec_mdl-layer-vjp" name="subsec_mdl-layer-vjp"></a>

Inside a network, a layer $\mathbf Y=\mathbf F(\mathbf X)$ is one step in a
long computation ending in a scalar loss $\ell$. Forming its full Jacobian is
out of the question: a $1000\times1000$ weight matrix applied to a minibatch of
$1000$ examples produces $10^6$ outputs from $10^6$ weights, so the Jacobian of
outputs with respect to weights would have $10^{12}$ entries. Fortunately,
backpropagation needs far less. All a layer must do is turn the gradient of the
loss with respect to its output into the gradients with respect to its inputs
and weights. Following [Backpropagation](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-backpropagation), we write
$\bar{\mathbf Y}=\nabla\_{\mathbf Y}\ell$ for the adjoint of $\mathbf Y$—now a
matrix of the same shape as $\mathbf Y$ holding the total derivative of the
loss with respect to each entry of $\mathbf Y$.

**Proposition (backward rule of a layer).** *Let $\mathbf Y=\mathbf F(\mathbf X)$
be differentiable at $\mathbf X$ and let $\ell$ be a differentiable scalar
function of $\mathbf Y$. Then the adjoint $\bar{\mathbf X}$ of the composite
$\ell(\mathbf F(\mathbf X))$ is the unique matrix satisfying*

$$
\langle\bar{\mathbf X},\ d\mathbf X\rangle=\langle\bar{\mathbf Y},\ d\mathbf Y\rangle
\quad\textit{for every } d\mathbf X,
$$

*where $d\mathbf Y$ is the first-order change of $\mathbf F$ caused by
$d\mathbf X$.*

**Proof.** By the chain rule [Eq. 34.4.5](#eq_mdl-jacobian-chain) (viewing matrices
as flattened vectors), the linear part of the composite is the linear part of
$\ell$ applied to the linear part of $\mathbf F$:
$d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Because $d\mathbf Y$ is
linear in $d\mathbf X$, so is $d\ell$, which means it can be written as
$\langle\mathbf M,d\mathbf X\rangle$ for a unique matrix $\mathbf M$. By
[Eq. 34.4.7](#eq_mdl-differential-rule), $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

In practice, applying this proposition comes down to applying the move rule.
For a vector layer with $d\mathbf y=\mathbf J\\,d\mathbf x$, it gives
$\langle\bar{\mathbf y},\mathbf J\\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$,
so $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$: the backward rule of a
layer is simply the transpose of its linearization. The transpose of a linear
map is also called its adjoint, which is where the name comes from. Written as
$\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, this is just one step of
the left-to-right order in [Eq. 34.4.6](#eq_mdl-jacobian-product). A row vector times
a Jacobian is called a *vector–Jacobian product*. The proposition lets us
compute it for matrix variables without ever forming the Jacobian.

The single most frequent derivative in deep learning is that of a matrix
product. Depending on whether we process a minibatch or a single vector, the
weights stand on the right or the left of the data, so let us derive both
layouts together. A minibatch $\mathbf X\in\mathbb R^{n\times d}$ with one
example per row (the convention throughout the main text) multiplies the weight
matrix $\mathbf W\in\mathbb R^{d\times q}$ to produce
$\mathbf Y=\mathbf X\mathbf W$. The product rule gives
$d\mathbf Y=d\mathbf X\\,\mathbf W+\mathbf X\\,d\mathbf W$, and the move rule
splits the inner product into one term per variable:
$\langle\bar{\mathbf Y},d\mathbf X\\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$.
Reading off both coefficients gives

$$
\bar{\mathbf X}=\bar{\mathbf Y}\\,\mathbf W^\top,\qquad
\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}.
$$

<p align="right">(34.4.9)</p>

<a id="eq_mdl-matmul-vjp" name="eq_mdl-matmul-vjp"></a>

For a single example written as a column vector, $\mathbf y=\mathbf W\mathbf x$,
the exact same calculation yields

$$
\bar{\mathbf W}=\bar{\mathbf y}\\,\mathbf x^\top,\qquad
\bar{\mathbf x}=\mathbf W^\top\bar{\mathbf y},
$$

matching the pattern of [Eq. 34.4.8](#eq_mdl-lstsq-grad): the weight gradient is the
outer product of the output adjoint with the input. The two layouts are simply
transposes of each other. If $\mathbf x\_i^\top$ and $\bar{\mathbf y}\_i^\top$
are the rows of $\mathbf X$ and $\bar{\mathbf Y}$, the minibatch formula
$\mathbf X^\top\bar{\mathbf Y}=\sum\_i\mathbf x\_i\bar{\mathbf y}\_i^\top$ sums
one such outer product per example.

The backward pass of a linear layer therefore consists of two matrix products,
each the same size as the forward product: the forward pass costs $ndq$
multiplications and the backward pass costs $2ndq$. Checking shapes confirms
both transposes: $\bar{\mathbf Y}\mathbf W^\top$ is $n\times d$ like
$\mathbf X$, and $\mathbf X^\top\bar{\mathbf Y}$ is $d\times q$ like
$\mathbf W$. Backward rules for more elaborate matrix operations (inverses,
determinants, and decompositions) follow from the very same method
(Giles, 2008b).

Two more layers complete a multilayer perceptron. An elementwise activation
$\mathbf Y=\boldsymbol\varphi(\mathbf X)$ has
$d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, so moving $\varphi'(\mathbf X)$
across the inner product gives
$\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$—the diagonal Jacobian
from earlier, applied directly as a mask. A bias addition
$\mathbf y=\mathbf z+\mathbf b$ has $d\mathbf y=d\mathbf b$, so
$\bar{\mathbf b}=\bar{\mathbf y}$. For a minibatch, the bias is broadcast
across rows via $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, which
is just another matrix product and gives
$\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, summing the adjoint over all
examples. These three local rules are the building blocks from which
[Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop) assembles the full backward pass of a multilayer
perceptron.

They also let us derive the weight-gradient matrix from the opening. Running
the network of Figure: The Jacobian of the 2-2-1 ReLU network at $\mathbf x=(1,1)$ is the… backward from
$\bar g=1$, one layer at a time, at $\mathbf x=(1,1)$:

1. The output $g=\mathbf w\_2^\top\mathbf h$ gives $\bar{\mathbf h}=\mathbf w\_2=(2,-1)$
   and $\bar{\mathbf w}\_2=\mathbf h=(3,0)$.
2. The ReLU gives $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, and the
   bias gives $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.
3. The affine map $\mathbf a=\mathbf W\_1\mathbf x+\mathbf b$ gives
   $\bar{\mathbf W}\_1=\bar{\mathbf a}\\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\\\0&0\end{smallmatrix}\right)$
   and $\bar{\mathbf x}=\mathbf W\_1^\top\bar{\mathbf a}=(2,4)$.

Notice that $\bar{\mathbf x}$ is the transpose of the Jacobian row $(2,4)$ we
found earlier, and $\bar{\mathbf W}\_1$ is the matrix we obtained in the opening
by nudging the weights. Differentiating `g` with respect to $\mathbf W\_1$,
$\mathbf b$, and $\mathbf w\_2$ in code confirms all three arrays.

<a id="mdl-matrix-calculus-backward-rules-of-a-layer-1" name="mdl-matrix-calculus-backward-rules-of-a-layer-1"></a>

```python
gW1, gb, gw2 = torch.func.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = torch.relu(W1 @ x + b)
show = lambda t: (t.numpy() + 0.0).tolist()     # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(torch.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

It is worth noting where the zeros land. The inactive hidden unit leaves three
zeros behind: a zero row in $\bar{\mathbf W}\_1$, a zero in $\bar{\mathbf b}$,
and a zero in $\bar{\mathbf w}\_2$ (because its output $h\_2=0$ is what $w\_{2,2}$
multiplies). A training step on this input leaves all four of that unit's
parameters untouched.

We still owe the numerical test that catches a misplaced transpose on a square
factor. A test that cannot fail proves nothing, so we design this one to expose
the mistake: every factor below is a random square (and hence nonsymmetric)
matrix, and we print each correct rule beside a plausible wrong guess of the
same shape. We test both the quadratic form and the matrix product. For the
product, we differentiate the scalar $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$
for a random $\bar{\mathbf Y}$; by our backward-rule proposition, its gradients
with respect to $\mathbf X$ and $\mathbf W$ are precisely $\bar{\mathbf X}$ and
$\bar{\mathbf W}$.

<a id="mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1" name="mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1"></a>

```python
A, x = torch.tensor(np.random.randn(3, 3)), torch.tensor(np.random.randn(3))
X, W, Ybar = (torch.tensor(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: torch.allclose(u, v, atol=1e-5)
grad = torch.func.grad
gx = grad(lambda x: x @ A @ x)(x)
gX, gW = grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

The derived rules print `True` and the wrong guesses print `False`. Here the
design of the test matters even more than its outcome. With rectangular
factors, say $\mathbf X$ of shape $3\times4$ and $\mathbf W$ of shape
$4\times2$, the two wrong guesses for the product would not even execute: a
misplaced transpose would trigger a shape error before any number is compared,
which is the shape rule doing its job. Likewise, with a symmetric $\mathbf A$,
the wrong guess $2\mathbf A\mathbf x$ would have matched the true gradient and
slipped past the test. The treacherous case is a square, nonsymmetric factor,
so that is what a numerical check must draw.

The matrix-product rule handles losses in which both factors of a product are
unknown just as easily, such as the matrix-factorization loss
$\\|\mathbf X-\mathbf U\mathbf V\\|\_F^2$ in exercise
[Backward rules of a matrix product](#ex_mdl-matrix-calculus-matmul-rules). In every case, the backward rule
multiplies the incoming adjoint by the transposes of whatever multiplied the
variable on the forward pass. Notice also which forward values each rule
requires: $\mathbf X$ and $\mathbf W$ for the matrix product,
$\varphi'(\mathbf X)$ for the activation, and nothing at all for the bias. A
backward pass must retain those intermediate values from the forward pass, a
memory cost that [Section 34.5](#sec_mdl-matrix-calculus-autodiff) measures directly.

#### Softmax and Cross-Entropy <a id="softmax-and-cross-entropy" name="softmax-and-cross-entropy"></a>

The derivative a classifier evaluates most often is that of softmax composed
with cross-entropy loss. Softmax converts a vector of scores $\mathbf z$, the
*logits*, into a probability vector: setting $S=\sum\_k e^{z\_k}$, we have
$p\_i=e^{z\_i}/S$. The same quotient rule that gave the log-sum-exp Hessian in [Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)
for two logits yields the softmax Jacobian for any number of classes. Writing
$\delta\_{ij}=1$ if $i=j$ and $0$ otherwise,

$$
\frac{\partial p\_i}{\partial z\_j}
=\frac{\delta\_{ij}e^{z\_i}S-e^{z\_i}e^{z\_j}}{S^2}
=p\_i(\delta\_{ij}-p\_j),
\qquad
\mathbf J\_{\mathrm{softmax}} = \mathrm{diag}(\mathbf p) - \mathbf p\mathbf p^\top.
$$

<p align="right">(34.4.10)</p>

<a id="eq_mdl-softmax-jacobian" name="eq_mdl-softmax-jacobian"></a>

In words, increasing logit $i$ raises $p\_i$ at rate $p\_i(1-p\_i)$ and lowers
every other probability $p\_j$ at rate $p\_ip\_j$. As a quick check,
$\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$
because the probabilities sum to one. This must hold, since adding the same
constant to every logit leaves $\mathbf p$ unchanged; consequently, the
softmax Jacobian is always singular.

Notice that $\mathbf J\_{\mathrm{softmax}}$ is also symmetric, a property
an arbitrary Jacobian need not have. The reason is that it is actually a
Hessian: softmax is the gradient of the log-sum-exp function
$\mathrm{LSE}(\mathbf z)=\log\sum\_k e^{z\_k}$, our chapter's running
example, because $\partial\mathrm{LSE}/\partial z\_i=e^{z\_i}/S=p\_i$, and
the Jacobian of a gradient is its Hessian. What [Eq. 34.4.10](#eq_mdl-softmax-jacobian)
adds to that two-logit formula is a clean statistical reading of the
matrix. It is the covariance matrix of a one-hot vector drawn with
probabilities $\mathbf p$, so for every $\mathbf z$ and every vector
$\mathbf v$ the quadratic form
$\mathbf v^\top\mathbf J\mathbf v=\sum\_ip\_iv\_i^2-\bigl(\sum\_ip\_iv\_i\bigr)^2$
is the variance of the entries of $\mathbf v$ under the distribution
$\mathbf p$. Because a variance is never negative, this Hessian is positive
semidefinite everywhere, proving that log-sum-exp is convex. A constant vector
$\mathbf v$ has zero variance, recovering the null vector $\mathbf 1$ once
again.

Now compose softmax with the cross-entropy loss $\ell=-\sum\_i y\_i\log p\_i$
against a target distribution $\mathbf y$. The chain rule multiplies the row
$\partial\ell/\partial\mathbf p=(-y\_i/p\_i)\_i$ by
[Eq. 34.4.10](#eq_mdl-softmax-jacobian), and the algebra collapses dramatically:

$$
\frac{\partial\ell}{\partial z\_j}
   = -\sum\_i \frac{y\_i}{p\_i}\\,p\_i(\delta\_{ij}-p\_j)
   = -y\_j + p\_j\sum\_i y\_i
   = p\_j - y\_j,
\qquad\text{that is,}\qquad
\nabla\_{\mathbf z}\ell=\mathbf p-\mathbf y.
$$

<p align="right">(34.4.11)</p>

<a id="eq_mdl-softmax-ce-grad" name="eq_mdl-softmax-ce-grad"></a>

The gradient with respect to the logits is simply predicted probability minus
target, the formula written as $\hat{\mathbf y}-\mathbf y$ in
[The Gradient](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax_and_derivatives). Because the final step used only
$\sum\_iy\_i=1$, the result holds for any probability vector $\mathbf y$, not
just one-hot labels—so label smoothing and distillation targets obey the exact
same formula. For a target that does not sum to one, the gradient is instead
$(\sum\_iy\_i)\\,\mathbf p-\mathbf y$. At $\mathbf z=(1,-0.5,2)$, for example, we
have $\mathbf p=(0.254,\ 0.057,\ 0.690)$; with the second class as the target,
the gradient is $(0.254,\ -0.943,\ 0.690)$.

In practice, libraries fuse softmax and cross-entropy into a single primitive
for numerical stability ([A Stable Cross-Entropy Loss](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax-implementation-revisited),
[Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-stable-softmax)). Below, we compute the softmax Jacobian at
$\mathbf z$ by automatic differentiation and print its eigenvalues, which our
variance argument predicts must be nonnegative with one zero. We then
differentiate the fused loss for both the one-hot target above and the two-hot
target $\mathbf y=(1,1,0)$, whose entries do not sum to one.

<a id="matrix-calculus-autodiff-softmax-jacobian" name="matrix-calculus-autodiff-softmax-jacobian"></a>

```python
z = torch.tensor([1.0, -0.5, 2.0])
p = torch.softmax(z, 0)
J = torch.func.jacrev(lambda z: torch.softmax(z, 0))(z)   # the Jacobian, by autograd
print('eigenvalues of J:', torch.linalg.eigvalsh(J).numpy().round(3) + 0.0)
loss = lambda z, y: -(y * torch.log_softmax(z, 0)).sum()
for y in [torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])]:
    print(f'y = {y.numpy()}: d loss / d z = {torch.func.grad(loss)(z, y).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

The eigenvalues are $0$, $0.079$, and $0.378$: one zero, corresponding to the
direction $\mathbf 1$, and two positive values. For the one-hot target, the
gradient of the fused loss is
$\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, matching our hand calculation.
For the two-hot target, however, it returns $(-0.4926,-0.8868,1.3793)$, which
is $2\mathbf p-\mathbf y$ rather than the $\mathbf p-\mathbf y$ printed beside
it. "Prediction minus target" is a property of targets that sum to one, not of
the loss alone.

Here we multiplied $\mathbf J\_K\cdots\mathbf J\_1$ by hand for a simple
three-layer chain. In practice, a program must handle arbitrary computation
graphs that branch and merge, retain the forward values that each backward rule
needs, and compute all gradients at a cost that stays a small constant multiple
of evaluating the network, no matter how many parameters it has. That program
is automatic differentiation, the subject of
[Section 34.5](#sec_mdl-matrix-calculus-autodiff).

### Summary <a id="summary-4" name="summary-4"></a>

The Jacobian of a map $\mathbf f:\mathbb R^n\to\mathbb R^m$ is the $m\times n$
matrix of its best linear approximation, with entries
$[\mathbf J\_{\mathbf f}]\_{ij}=\partial f\_i/\partial x\_j$; both the gradient
(a single row, written as a column) and the Hessian (the Jacobian of the
gradient) are special cases of it. A network's derivative with respect to its
input is the product of its layers' Jacobians, $\mathbf J\_K\cdots\mathbf J\_1$,
and the order of multiplication governs the cost: three million versus two
billion multiplications for three layers of width $1000$. The differential rule
$df=\langle\nabla f,d\mathbf x\rangle$ derives every gradient a layer needs
automatically in the shape of its variable, including the matrix-product
backward rules $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ and
$\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, as well as the collapse of
softmax with cross-entropy to $\mathbf p-\mathbf y$. While the shape rule and
the $1\times1$ check catch most slips in a hand derivation, a misplaced
transpose on a square factor escapes both and requires a numerical test on a
nonsymmetric matrix.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_mdl-matrix-calculus-relu-jacobian" name="ex_mdl-matrix-calculus-relu-jacobian"></a>**Jacobian of a ReLU network.** Let
   $\mathbf g(\mathbf x)=\mathbf W\_2\\,\boldsymbol\varphi(\mathbf W\_1\mathbf x+\mathbf b)$
   with $\mathbf W\_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$,
   $\mathbf W\_2\in\mathbb R^{m\times h}$, and the elementwise ReLU
   $\boldsymbol\varphi$. Assume that no entry of the pre-activation
   $\mathbf W\_1\mathbf x+\mathbf b$ is zero. By
   [Eq. 34.4.5](#eq_mdl-jacobian-chain),
   $\mathbf J\_{\mathbf g}(\mathbf x)=\mathbf W\_2\mathbf M(\mathbf x)\mathbf W\_1$,
   where the diagonal matrix $\mathbf M(\mathbf x)$ has the entry $1$ for
   each active hidden unit and $0$ for each inactive one.
    1. Show that
       $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J\_{\mathbf g}(\mathbf x)\\,\boldsymbol\delta$
       holds exactly for every sufficiently small $\boldsymbol\delta$, so
       that the remainder in [Eq. 34.4.1](#eq_mdl-jacobian-linearization)
       vanishes identically. For the 2-2-1 network of this section at
       $\mathbf x=(1,1)$, find the largest $r$ such that this holds for all
       $\boldsymbol\delta$ with $\\|\boldsymbol\delta\\|\_\infty\lt r$. For $n=m=2$,
       how does the image of a small circle under $\mathbf g$ differ from the
       one in Figure: A differentiable map is locally its Jacobian?
    1. Let $k$ hidden units be active at $\mathbf x$. Show that
       $\mathrm{rank}\mathbf J\_{\mathbf g}(\mathbf x)\le k$. For
       $n=m=2$ and $k=1$, what is the image of a small circle around
       $\mathbf x$?
    1. Describe the set of inputs at which some pre-activation is zero.
       What happens to $\mathbf J\_{\mathbf g}$ when $\mathbf x$ crosses
       this set?

1. <a id="ex_mdl-matrix-calculus-chain-order" name="ex_mdl-matrix-calculus-chain-order"></a>[code] **Cheapest chain order.** ● By [Eq. 34.4.6](#eq_mdl-jacobian-product)
   the Jacobian of a chain of $K$ maps is $\mathbf J\_K\cdots\mathbf J\_1$
   with $\mathbf J\_k\in\mathbb R^{d\_k\times d\_{k-1}}$. Multiplying a
   $p\times q$ matrix by a $q\times r$ matrix costs $pqr$ multiplications.
    1. Give the costs of the forward order, which multiplies from the
       right, and of the reverse order, which multiplies from the left, as
       functions of $d\_0,\ldots,d\_K$. Evaluate both for
       $(d\_0,\ldots,d\_4)=(1000,10,1000,10,1000)$, a map whose layers
       alternate between wide and narrow, and compare with the section's
       count for $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Write a dynamic program over the sub-chains
       $\mathbf J\_j\cdots\mathbf J\_i$ that finds the cheapest
       parenthesization, and run it on the dimensions of (a). Which order
       does it choose, and how much cheaper is it than the better of the
       two orders of (a)?
    1. For a scalar output, $d\_K=1$, compare the optimum with the reverse
       order on a few thousand random dimension vectors, with $K$ between
       $2$ and $6$ and each of $d\_0,\ldots,d\_{K-1}$ drawn uniformly from
       $\\{1,\ldots,10\\}$. Characterize the vectors for which some other
       order is cheaper.

3. <a id="ex_mdl-matrix-calculus-matmul-rules" name="ex_mdl-matrix-calculus-matmul-rules"></a>[code] **Backward rules of a matrix product.**
    1. For $\mathbf Y=\mathbf X\mathbf W$, derive
       [Eq. 34.4.9](#eq_mdl-matmul-vjp) by the differential method, then derive it
       again by indices to confirm the transposes.
    1. Verify both rules with the vector–Jacobian product
       `torch.func.vjp` on
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       and a random adjoint $\bar{\mathbf Y}$. Count the multiplications of the
       forward product and of the two backward products.
    1. For the factorization loss $\\|\mathbf X-\mathbf U\mathbf V\\|\_F^2$ with
       $\mathbf R=\mathbf X-\mathbf U\mathbf V$, check
       $\nabla\_{\mathbf U}=-2\mathbf R\mathbf V^\top$ and
       $\nabla\_{\mathbf V}=-2\mathbf U^\top\mathbf R$ numerically. Then write
       the alternating least-squares step that sets one gradient to zero with
       the other factor fixed, and show that each step is one linear solve.

4. **Softmax vector–Jacobian product.** A backward pass never forms the
   softmax Jacobian [Eq. 34.4.10](#eq_mdl-softmax-jacobian). It maps the adjoint
   $\mathbf u=\bar{\mathbf p}$ of the probabilities to the adjoint
   $\bar{\mathbf z}=\mathbf J\_{\mathrm{softmax}}^\top\mathbf u$ of the
   logits.
    1. Show that
       $\mathbf J\_{\mathrm{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\\,\mathbf 1\bigr)$,
       where $\odot$ is the elementwise product. For $n$ classes, count
       the operations of this formula and those of forming
       $\mathbf J\_{\mathrm{softmax}}$ and multiplying it by
       $\mathbf u$.
    1. Self-attention applies softmax to each row of an $n\times n$ score
       matrix $\mathbf S$ and produces the weights $\mathbf P$. How many
       entries does the Jacobian of $\mathbf P$ with respect to
       $\mathbf S$ have, and how many of them can be nonzero? For
       $n=4096$ tokens in float32, compare the memory of the full
       Jacobian, of its nonzero entries, and of the adjoint of
       $\mathbf S$ that the formula of (a), applied row by row, returns.

1. [code] **The LayerNorm Jacobian.** Layer normalization
   (Ba et al., 2016) maps $\mathbf x\in\mathbb R^n$ to
   $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$ with
   $\mu=\frac1n\sum\_ix\_i$ and $\sigma^2=\frac1n\sum\_i(x\_i-\mu)^2\gt 0$ (no
   learned scale and no $\epsilon$).
    1. Show by the differential method that
       $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$.
       *Hint:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ and
       $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Show that $\mathbf 1$ and $\hat{\mathbf x}$ are orthogonal and that
       $\\|\hat{\mathbf x}\\|^2=n$. Conclude that $\sigma\mathbf J$ is the
       orthogonal projection onto the complement of
       $\mathrm{span}\\{\mathbf 1,\hat{\mathbf x}\\}$ and that
       $\mathrm{rank}\mathbf J=n-2$ for $n\ge2$. Which two changes of
       the input can LayerNorm not see, and why?
    1. Check (a) and the two null vectors against the Jacobian computed by
       automatic differentiation for a random $\mathbf x\in\mathbb R^5$, and print the eigenvalues of
       $\mathbf J$.

1. **Log-determinant gradient.** ● A normalizing flow
   (Rezende, 2015) passes a random vector $\mathbf X$
   through invertible layers. For one layer $\mathbf Y=\mathbf g(\mathbf X)$,
   the log-density of $\mathbf Y$ at $\mathbf g(\mathbf x)$ is
   $\log p\_{\mathbf X}(\mathbf x)-\log|\det\mathbf J\_{\mathbf g}(\mathbf x)|$,
   by the change-of-variables formula for densities.
   For a linear layer $\mathbf x\mapsto\mathbf A\mathbf x$ the correction is
   $-\log|\det\mathbf A|$, so maximum-likelihood training differentiates
   $\log|\det\mathbf A|$ with respect to $\mathbf A$.
    1. Expand $\det(\mathbf I+t\mathbf M)$ to first order in $t$ and use
       $\det(\mathbf A+d\mathbf A)=\det\mathbf A\\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$
       to derive Jacobi's formula
       $d\det\mathbf A=\det\mathbf A\\,\mathrm{tr}(\mathbf A^{-1}d\mathbf A)$
       for invertible $\mathbf A$. Conclude with
       [Eq. 34.4.7](#eq_mdl-differential-rule) that
       $\nabla\_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. Why does the
       sign of $\det\mathbf A$ not matter?
    1. Check the identity on a random invertible $3\times3$ matrix by
       central differences of `np.linalg.slogdet`.
    1. How does the norm of the gradient behave as $\mathbf A$ approaches
       a singular matrix? What does this imply for a flow layer whose
       weight matrix is nearly singular?

1. **Gradient of the spectral norm.** ● Spectral normalization
   (Miyato et al., 2018) divides each weight matrix
   $\mathbf W$ of a network by its largest singular value
   $\sigma\_1(\mathbf W)$, so training differentiates $\sigma\_1$.
    1. Let $\mathbf S$ be a real symmetric matrix with a simple eigenvalue
       $\lambda$ and unit eigenvector $\mathbf q$, and perturb it to
       $\mathbf S+t\mathbf E$ with $\mathbf E$ symmetric. Take as given that
       $\lambda(t)$ and $\mathbf q(t)$, defined by
       $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ and
       $\mathbf q^\top\mathbf q=1$, are differentiable near $t=0$ (the
       implicit function theorem gives this because $\lambda$ is simple).
       Differentiate both equations at $t=0$ to show the Hellmann--Feynman
       theorem
       $\lambda'(0)=\mathbf q^\top\mathbf E\\,\mathbf q$, and give
       $\nabla\_{\mathbf S}\lambda$ for the inner product
       $\mathrm{tr}(\mathbf A^\top\mathbf B)$.
    1. Apply (a) to
       $\sigma\_1(\mathbf W)^2=\lambda\_{\max}(\mathbf W^\top\mathbf W)$ to
       show that $\nabla\_{\mathbf W}\sigma\_1=\mathbf u\_1\mathbf v\_1^\top$
       when $\sigma\_1\gt 0$ is simple, where $\mathbf u\_1$ and $\mathbf v\_1$
       are the top left and right singular vectors. Why is $\sigma\_1\gt 0$
       needed? Consider $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ near
       $\mathbf w=\mathbf 0$. Check the formula by central differences on
       a random $5\times3$ matrix in NumPy.
    1. Compute $\sigma\_1(\mathbf I+t\mathrm{diag}(1,-1))$ for small
       $t$ of both signs. Is $\sigma\_1$ differentiable at the $2\times2$
       identity, and which hypothesis of (a) fails there?

    *Adapted from Alan Edelman and Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 3.*

[Discussions](https://d2l.discourse.group/t/36857)

## Automatic Differentiation <a id="sec_mdl-matrix-calculus-autodiff" name="sec_mdl-matrix-calculus-autodiff"></a>

Throughout the Basics part of this book, every gradient came from a single call
to the framework's automatic differentiation engine. The previous section showed
what that call computes mathematically: the derivative of a network is a product
of Jacobians, one per layer, and the order in which we multiply those matrices
determines the cost. A real program, however, is not a neat list of matrices; it
is a sequence of additions, multiplications, and function calls. How does a
framework extract those factors from ordinary code, and how does it multiply
them in the cheap order?

How much the cheap order saves becomes unmistakable on a modern network. Consider a model
with $10^8$ parameters that outputs a single scalar loss $\ell$. Every training
step needs the derivative of $\ell$ with respect to all $10^8$ parameters. The
direct finite-difference approach nudges one parameter at a time, reruns the
network, and divides the change in $\ell$ by the nudge. That requires $10^8$
runs per step. At 10 ms per run, computing a single gradient would take $10^6$ s,
nearly twelve days, and the choice of step size would still introduce truncation
and rounding errors. Backpropagation returns all $10^8$ derivatives, exact up to
floating-point rounding, for roughly the cost of three forward runs, about
30 ms. This section explains where that factor of $10^8$ goes.

The core idea is surprisingly simple: a product of Jacobians can be evaluated
from either end. Starting from the input end, each pass propagates one input
direction forward, so $10^8$ inputs demand $10^8$ passes. Starting from the loss
end, each pass propagates one output direction backward, and a scalar loss has
only a single output.

In [Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd), we saw how to invoke both modes in a deep learning
framework. Here we open the hood. We will build forward mode and reverse mode
from scratch in a few dozen lines of Python, prove that they return true
derivatives, trace a backward pass by hand, and measure the cost of each mode.
We will then compose the two modes to compute second-order curvature along a
direction and to differentiate the solution of an equation without
differentiating through the solver itself. Two takeaways stand above the rest:
evaluating a program on *dual numbers* yields derivatives automatically (the
section's one proposition), and every sweep costs only a small multiple of one
program evaluation, with forward mode needing one sweep per input direction and
reverse mode one per output direction. Readers on a first pass may save
[Composing Jacobian Products](#subsec_mdl-composing-products) for a second reading.

Three small running examples will anchor the discussion: the chapter's
log-sum-exp $\ell(\mathbf x)=\log\sum\_j e^{x\_j}$, whose gradient is the softmax;
the plane map $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ from the previous section;
and the polynomial expression $y=(uv+u)^2$, which is small enough to trace
completely by hand.

We use the following imports throughout this section.

<a id="matrix-calculus-autodiff-imports" name="matrix-calculus-autodiff-imports"></a>

```python
import numpy as np
import torch
```

### Forward Mode and Dual Numbers <a id="subsec_mdl-forward-mode" name="subsec_mdl-forward-mode"></a>

#### Dual Numbers <a id="dual-numbers" name="dual-numbers"></a>

We want both the value of a program and its derivative from a single run, with
no step size to tune and no symbolic formula for $f'$ written down in advance.
The trick is a remarkably small extension of the real numbers. We adjoin a new
symbol $\varepsilon$ that is nonzero, yet whose square vanishes:

$$
\varepsilon^2 = 0, \qquad \varepsilon\neq0.
$$

<p align="right">(34.5.1)</p>

<a id="eq_mdl-dual-rule" name="eq_mdl-dual-rule"></a>

With this single rule in place, we compute with expressions of the form
$a+b\varepsilon$, called *dual numbers*, using the ordinary rules of algebra.
Every differentiation rule in [Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus) works
by discarding second-order terms, and setting $\varepsilon^2=0$ builds that
discard directly into the arithmetic.

Let us see what happens when we apply this rule to $3+\varepsilon$. Squaring
and cubing it yields

$$
(3+\varepsilon)^2=9+6\varepsilon+\varepsilon^2=9+6\varepsilon,
\qquad
(3+\varepsilon)^3=(9+6\varepsilon)(3+\varepsilon)=27+27\varepsilon .
$$

Look at the coefficients of $\varepsilon$: $6$ and $27$ are the derivatives of
$x^2$ and $x^3$ at $x=3$. We did not invoke any differentiation rule; the
derivatives fell straight out of multiplication. The same holds for any product.
Multiplying two dual numbers and dropping the $\varepsilon^2$ term gives

$$
(a+b\varepsilon)(c+d\varepsilon) = ac + (ad+bc)\\,\varepsilon.
$$

<p align="right">(34.5.2)</p>

<a id="eq_mdl-dual-mul" name="eq_mdl-dual-mul"></a>

If $b$ and $d$ are the derivatives of two quantities whose values are $a$ and
$c$, then $ad+bc$ is the derivative of their product. Multiplication of dual
numbers simply is the product rule.

A skeptical reader may object that no number can be nonzero and still have a
zero square. No real number can, of course, but a matrix easily can. Take
$\varepsilon=\left(\begin{smallmatrix}0&1\\\\0&0\end{smallmatrix}\right)$. Then
$\varepsilon^2=\mathbf 0$, the dual number $a+b\varepsilon$ becomes the
$2\times2$ matrix
$\left(\begin{smallmatrix}a&b\\\\0&a\end{smallmatrix}\right)$, and ordinary
matrix multiplication
$\left(\begin{smallmatrix}a&b\\\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\\\0&ac\end{smallmatrix}\right)$
reproduces [Eq. 34.5.2](#eq_mdl-dual-mul). Dual numbers are just as concrete as
$2\times2$ matrices, much as complex numbers are as concrete as rotations and
scalings of the plane.

Real programs also call elementary functions such as $\sin$, $\exp$, and $\log$.
For a function $\varphi$ given by its Taylor series around $a$, substituting
$a+b\varepsilon$ into the series kills every term from $(b\varepsilon)^2$
onward, leaving only the linear approximation:

$$
\varphi(a+b\varepsilon)=\varphi(a)+\varphi'(a)\\,b\\,\varepsilon .
$$

Thus $e^{a+b\varepsilon}=e^a+e^a b\\,\varepsilon$ and
$\sin(a+b\varepsilon)=\sin a+(\cos a)\\,b\\,\varepsilon$ are forced by the
algebra itself. For a primitive that is merely differentiable at $a$ rather than
analytic, we adopt the formula above as the definition of its action on dual
numbers. In either case, the $\varepsilon$-part obeys the chain rule: the
incoming derivative $b$ of the argument is multiplied by the local derivative
$\varphi'(a)$.

**Proposition (dual numbers compute derivatives).** *Let $f$ be an expression
built from constants, the identity, sums, products, and primitives $\varphi$
(such as $\sin$, $\exp$, $\log$). Suppose each primitive is differentiable at
the argument it receives when $f$ is evaluated at $x$ (for $\log$, a positive
argument). Then evaluating the same expression on the dual number
$x+\varepsilon$ gives*

$$
f(x + \varepsilon) = f(x) + f'(x)\\,\varepsilon.
$$

<p align="right">(34.5.3)</p>

<a id="eq_mdl-dual-eval" name="eq_mdl-dual-eval"></a>

**Proof.** We proceed by structural induction on the expression. A constant $c$
is represented as $c+0\varepsilon$ and the identity as $x+1\varepsilon$, so
their $\varepsilon$-parts are their derivatives, $0$ and $1$. Now suppose two
subexpressions satisfy $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ and
$h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Their sum has $\varepsilon$-part
$g'+h'=(g+h)'$. By [Eq. 34.5.2](#eq_mdl-dual-mul), their product has
$\varepsilon$-part $g'h+gh'=(gh)'$. Finally, applying a primitive $\varphi$ to
$g$ produces, by the rule above with $a=g(x)$ and $b=g'(x)$, the
$\varepsilon$-part $\varphi'(g(x))\\,g'(x)=(\varphi\circ g)'(x)$. Every way of
combining subexpressions preserves the property, so the full expression
satisfies [Eq. 34.5.3](#eq_mdl-dual-eval). $\blacksquare$

To differentiate a program, we therefore run it on $x+\varepsilon$ and read off
the $\varepsilon$-part of the output. Programs with loops and branches are
handled automatically as well: for any fixed input, the program executes a
single concrete sequence of elementary operations, which is an expression of
this exact form, and the dual-number run differentiates that execution path
([Control Flow](06_chapter_preliminaries-02-calculus.md#subsec_autograd_control_flow) demonstrates this in the frameworks).
Note, however, that the result is the derivative of the executed path, which
equals $f'(x)$ only if all nearby inputs take the same branches. A program that
returns `x` if `x != 0` and `0.0` otherwise computes the identity, yet at $x=0$
it executes the constant branch, and the dual-number run reports slope $0$.
This is the failure we met with $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ in
[Kinks in a Network](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-nonsmooth-training).
The input's $\varepsilon$-part, here $1$, is called the *seed*. No symbolic
expression for $f'$ is ever constructed and no step size is chosen; the only
error is floating-point rounding.

#### A Forward-Mode Engine <a id="a-forward-mode-engine" name="a-forward-mode-engine"></a>

Operator overloading turns this algebra directly into code. The `Dual` class
below stores a value $a$ together with its derivative part $b$, which we call
the *tangent* and write as $\dot v$ for a quantity $v$. It implements
[Eq. 34.5.2](#eq_mdl-dual-mul) for `*` and equips `sin`, `exp`, and `log` with the
primitive rule. A class counter `ops` tallies how many primitive operations have
executed, which we will use to measure cost in
[Cost of the Two Modes](#subsec_mdl-cost-asymmetry).

<a id="matrix-calculus-autodiff-dual-numbers" name="matrix-calculus-autodiff-dual-numbers"></a>

```python
class Dual:
    """A dual number a + b*eps with eps^2 = 0; b carries the derivative."""
    ops = 0                                         # primitive operations run
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b                       # value, tangent
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)   # product rule
    __rmul__ = __mul__
    def sin(self):
        Dual.ops += 1
        return Dual(np.sin(self.a), np.cos(self.a) * self.b)     # chain rule
    def exp(self):
        Dual.ops += 1
        return Dual(np.exp(self.a), np.exp(self.a) * self.b)
    def log(self):
        Dual.ops += 1
        return Dual(np.log(self.a), self.b / self.a)
    def __repr__(self):
        return f'{np.round(self.a, 6)} + {np.round(self.b, 6)} eps'
```

Let us test `Dual` on $f(x)=\sin(x^2)+e^x$ at $x=1.3$ by passing in
$1.3+\varepsilon$, and compare its $\varepsilon$-part against the hand-derived
derivative $f'(x)=2x\cos(x^2)+e^x$:

<a id="matrix-calculus-autodiff-dual-eval" name="matrix-calculus-autodiff-dual-eval"></a>

```python
def f(x):
    return (x * x).sin() + x.exp()                  # sin(x^2) + e^x, in dual algebra

x0 = 1.3
out = f(Dual(x0, 1.0))                              # seed the derivative with 1
exact = 2 * x0 * np.cos(x0**2) + np.exp(x0)         # f'(x) by hand
print('dual result :', out)
print('value f(x)  :', np.sin(x0**2) + np.exp(x0))
print("derivative  : dual %.6f  vs  exact %.6f" % (out.b, exact))
```

A single run returns both the function value $4.6622$ and the derivative
$3.360101$, matching the analytic formula to every printed digit.

A single-variable example, however, hides the main limitation of forward mode.
Consider log-sum-exp at the three-dimensional input $\mathbf x=(1,-0.5,2)$,
whose gradient is the softmax
$\partial\ell/\partial x\_j=e^{x\_j}/\sum\_k e^{x\_k}=p\_j$. How many passes does
forward mode need to obtain this full gradient? Seeding input $j$ with $1$ and
all other inputs with $0$ yields the single partial derivative
$\partial\ell/\partial x\_j$ in the output's $\varepsilon$-part, and nothing
else.

<a id="mdl-matrix-calculus-autodiff-a-forward-mode-engine-1" name="mdl-matrix-calculus-autodiff-a-forward-mode-engine-1"></a>

```python
def lse_dual(xs):                                   # log-sum-exp, in dual algebra
    total = 0.0
    for x in xs:
        total = total + x.exp()
    return total.log()

x_lse = [1.0, -0.5, 2.0]
p = np.exp(x_lse) / np.exp(x_lse).sum()             # softmax, the known gradient
for j in range(3):                                  # one pass per input direction
    out = lse_dual([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(x_lse)])
    print(f'seed e{j + 1}: value {out.a:.6f}, partial {out.b:.6f}, '
          f'softmax {p[j]:.6f}')
```

It takes three passes. Each pass recomputes the same value $2.371539$ and
recovers just one softmax entry: $0.253716$, $0.056612$, or $0.689672$. More
generally, a gradient over $n$ inputs requires $n$ passes. For the
$10^8$-parameter network from the opening, that puts us right back at $10^8$
runs of the program. Forward mode eliminates the finite-difference step size,
but not the number of runs.

#### Vector Tangents and Jacobian Columns <a id="vector-tangents-and-jacobian-columns" name="vector-tangents-and-jacobian-columns"></a>

Now consider a vector-valued map $\mathbf f:\mathbb R^n\to\mathbb R^m$ with
$m\times n$ Jacobian $\mathbf J$. What does a single forward pass compute?
Suppose we seed the inputs with an arbitrary direction $\mathbf v$, setting
input $j$ to $x\_j+v\_j\varepsilon$. Applying our proposition to the
one-dimensional slice $t\mapsto f\_i(\mathbf x+t\mathbf v)$ shows that output $i$
emerges as $f\_i(\mathbf x)+(\nabla f\_i\cdot\mathbf v)\\,\varepsilon$. Collecting
the $\varepsilon$-parts across all $m$ outputs therefore produces the vector
$\mathbf J\mathbf v$, known as the *Jacobian--vector product* (JVP). When
$\mathbf v$ is the $j$-th standard basis vector $\mathbf e\_j$, the JVP picks out
column $j$ of $\mathbf J$. One forward pass carries one input direction through
the entire map.

Let us verify this on the plane map $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ at
$(0.5,0.5)$. Its Jacobian, whose row $i$ holds the partial derivatives of
output $i$, is

$$
\mathbf J=\begin{pmatrix}1&\cos y\\\\ x&1\end{pmatrix}
=\begin{pmatrix}1&0.877583\\\\0.5&1\end{pmatrix}.
$$

Two forward passes, seeded first with $\mathbf e\_1$ and then with $\mathbf e\_2$,
recover its two columns.

<a id="matrix-calculus-autodiff-forward-jvp" name="matrix-calculus-autodiff-forward-jvp"></a>

```python
def plane_dual(x, y):
    return [x + y.sin(), y + 0.5 * (x * x)]         # (x + sin y, y + x^2/2)

z0 = (0.5, 0.5)
cols = []
for seed in ((1.0, 0.0), (0.0, 1.0)):               # e1, then e2
    out = plane_dual(Dual(z0[0], seed[0]), Dual(z0[1], seed[1]))
    cols.append([out[0].b, out[1].b])               # tangent = J @ seed, a column
J_fwd = np.array(cols).T                            # columns side by side
J_exact = np.array([[1.0, np.cos(0.5)], [0.5, 1.0]])
print('forward-mode J:\n', J_fwd.round(6))
print('matches the analytic Jacobian:', np.allclose(J_fwd, J_exact))
```

Notice that nothing in `Dual` forces the tangent to be a scalar. If we give $x$
the vector tangent $(1,0)$ and $y$ the vector tangent $(0,1)$, every operation
propagates both input directions simultaneously, and the tangent of output $i$
becomes row $i$ of $\mathbf J$. Can a single pass recover the entire matrix?

<a id="mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1" name="mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1"></a>

```python
out = plane_dual(Dual(z0[0], np.array([1.0, 0.0])),     # identity seed:
                 Dual(z0[1], np.array([0.0, 1.0])))     # both directions at once
J_one = np.array([out[0].b, out[1].b])                  # row i = tangent of f_i
print('one-pass J:\n', J_one.round(6))
print('matches the analytic Jacobian:', np.allclose(J_one, J_exact))
```

It can, though the savings are illusory. Every tangent operation now acts on
arrays of length $n$, so that single pass performs roughly $n$ times as much
arithmetic as a scalar pass. Counting passes and counting arithmetic are not
the same thing, and we will measure arithmetic directly in
[Cost of the Two Modes](#subsec_mdl-cost-asymmetry). For a scalar loss with $10^8$ inputs,
forward mode demands either $10^8$ scalar passes or one pass carrying tangents
of length $10^8$. Either way, its total work scales with $n$ runs of the
program.

### Reverse Mode and the Tape <a id="subsec_mdl-reverse-mode" name="subsec_mdl-reverse-mode"></a>

#### Two Orders of One Product <a id="two-orders-of-one-product" name="two-orders-of-one-product"></a>

To eliminate the factor of $n$, we must multiply the chain of derivatives in
the opposite order. In [Section 34.4](#sec_mdl-matrix-calculus), we saw that the
Jacobian of a $K$-step program $\mathbf f=\mathbf f\_K\circ\cdots\circ\mathbf f\_1$
is the product of the step Jacobians,

$$
\mathbf J = \mathbf J\_K\\,\mathbf J\_{K-1}\cdots\mathbf J\_1,
$$

<p align="right">(34.5.4)</p>

<a id="eq_mdl-ad-jacobian-product" name="eq_mdl-ad-jacobian-product"></a>

and that the parenthesization of this product governs its cost: for three layers
of width $1000$ multiplied by a row vector on the left, associating from the
left takes $3\times10^6$ multiplications, whereas associating from the right
takes $2\times10^9$ (Figure: Two orders for $\mathbf u^\top\mathbf J\_3\mathbf J\_2\mathbf J\_1$ with…). An automatic
differentiation engine never materializes these Jacobian matrices explicitly.
Instead, it propagates a seed vector through one step after another. Forward
mode multiplies a column direction $\mathbf v$ in from the right; reverse mode
multiplies a row vector $\mathbf u^\top$ in from the left:

$$
\mathbf J\mathbf v=\mathbf J\_K\Bigl(\cdots\bigl(\mathbf J\_2(\mathbf J\_1\mathbf v)\bigr)\Bigr),
\qquad
\mathbf u^\top\mathbf J=\Bigl(\bigl((\mathbf u^\top\mathbf J\_K)\mathbf J\_{K-1}\bigr)\cdots\Bigr)\mathbf J\_1.
$$

<p align="right">(34.5.5)</p>

<a id="eq_mdl-ad-two-orders" name="eq_mdl-ad-two-orders"></a>

Because a seed vector is present from the start, every step is a matrix--vector
product and never a matrix--matrix product. On the left, an input direction
travels forward to produce the JVP $\mathbf J\mathbf v$. On the right, an output
direction travels backward to produce the *vector--Jacobian product* (VJP)
$\mathbf u^\top\mathbf J$, a linear combination of the rows of $\mathbf J$
weighted by $\mathbf u$. Setting $\mathbf u=\mathbf e\_i$ extracts row $i$ of
$\mathbf J$.

From this symmetry comes the fundamental cost rule of automatic
differentiation. Forward mode requires one sweep per input direction, while
reverse mode requires one sweep per output direction, and each sweep costs only
a small constant multiple of evaluating the program once. For programs built
from $+,-,\times,\div$, Baur and Strassen proved that computing all partial
derivatives together takes at most a fixed multiple of the program's own
operation count, between three and five depending on which operations are
counted (Baur & Strassen, 1983). A scalar loss has a $1\times n$ Jacobian, a
single row, so one reverse sweep seeded with $1$ returns the entire gradient at
once. Figure: The shape of the Jacobian decides the cheaper mode illustrates this rule in terms of
matrix shapes.

![The shape of the Jacobian decides the cheaper mode. A scalar loss has a $1\times n$ Jacobian: one row, one VJP, one backward pass. A map with one input has an $m\times 1$ Jacobian: one column, one JVP, one forward pass. A full $m\times n$ Jacobian costs $\min(m,n)$ passes with the cheaper mode.](img/mdl-cal-jacobian-shapes.svg)

<a id="fig_mdl-cal-jacobian-shapes" name="fig_mdl-cal-jacobian-shapes"></a>

The two modes evaluate the exact same matrix product from opposite ends. Which
end wins depends solely on the shape of $\mathbf J$: the cheaper mode is the one
whose number of seeds matches the shorter side. A neural network loss, with one
scalar output and millions or billions of parameters, has the most lopsided
Jacobian imaginable.

#### The Tape <a id="the-tape" name="the-tape"></a>

Forward mode and reverse mode propagate fundamentally different quantities. In a
program taking input $x$ to output $y$, the tangent $\dot v$ of an intermediate
variable $v$ measures how fast $v$ changes when the input moves in the direction
$\dot x$. By contrast, the *adjoint* $\bar v$ introduced in
[Section 34.3](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-chain-rule-graphs) is the total derivative of the final output
$y$ with respect to $v$, summed over all paths from $v$ to $y$. A tangent
depends only on the steps *before* $v$, whereas an adjoint depends on the steps
*after* $v$. In $y=v^2$ with $v=3x$, for example, we have $\dot v=3\dot x$
coming from below and $\bar v=2v$ coming from above.

This asymmetry dictates how each mode executes
(Figure: Forward and reverse mode on a chain $x\to a\to b\to\ell$). Because tangents move in the same direction
as the values, forward mode finishes in a single pass alongside the program
itself; `Dual` never needs to remember past intermediates. Adjoints, however,
travel against the flow of execution: computing the adjoint of a node requires
the adjoints of every node that consumes it, and those exist only after the
program has reached its output. Reverse mode therefore runs in two phases. First
it executes the program forward while recording every elementary operation; then
it replays that record in reverse. The record is called the *tape*, or Wengert
list, after the list of elementary operations that Wengert (1964)
introduced for forward mode; reversing the list yields reverse mode, introduced
by Linnainmaa (1970).

![Forward and reverse mode on a chain $x\to a\to b\to\ell$. Both evaluate the chain from left to right (gray). Forward mode (top) carries the tangents $\dot v$ along with the values, one input direction per sweep. Reverse mode (bottom) runs the chain first and then carries the adjoints $\bar v$, the total derivatives of $\ell$ with respect to $v$, back from the seed $\bar\ell=1$, one output direction per sweep, which for a scalar loss is the whole gradient.](img/mdl-cal-fwd-vs-rev.svg)

<a id="fig_mdl-cal-fwd-vs-rev" name="fig_mdl-cal-fwd-vs-rev"></a>

We can build a working reverse-mode engine in about forty lines of Python. Each
node on the tape stores its forward value, its parent nodes, and a small
backward closure. Given the node's own adjoint $g$, that closure adds the
node's contribution to each parent's adjoint: for $c=a+b$ it adds $g$ to both
parents, while for $c=ab$ it adds $b\\,g$ to $\bar a$ and $a\\,g$ to $\bar b$.
The function `backprop` topologically sorts the graph so that every node appears
after its parents, seeds the output adjoint with $1$, and invokes the closures
in reverse order. Just like `Dual`, the class maintains an `ops` counter across
both forward and backward steps.

<a id="matrix-calculus-autodiff-tape" name="matrix-calculus-autodiff-tape"></a>

```python
class Var:
    """A scalar node on the autodiff tape; .grad accumulates the adjoint."""
    ops = 0                                         # recorded ops + backward steps
    def __init__(self, value, parents=(), backward=lambda g: None):
        self.value = value
        self.grad = 0.0
        self._parents = parents                     # nodes this one depends on
        self._backward = backward                   # pushes adjoint to parents
    def __add__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value + o.value, (self, o))
        def back(g):                                # d(a+b) = 1*g to each parent
            Var.ops += 1
            self.grad += g; o.grad += g
        out._backward = back
        return out
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value * o.value, (self, o))
        def back(g):                                # product rule, reversed
            Var.ops += 1
            self.grad += o.value * g; o.grad += self.value * g
        out._backward = back
        return out
    __rmul__ = __mul__

def backprop(node):
    """Topologically sort the tape and replay it backward from `node`."""
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for p in v._parents:
                visit(p)
            order.append(v)
    visit(node)
    node.grad = 1.0                                 # seed the output adjoint
    for v in reversed(order):
        v._backward(v.grad)
```

Although `Var` implements only `+` and `*`, that is already enough for our
third running example, $y=(uv+u)^2$. Before running the code, let us trace the
entire backward sweep by hand at $u=2$, $v=-3$. The forward pass records three
elementary operations: $t=uv=-6$, then $r=t+u=-4$, and finally
$y=r\cdot r=16$. The backward sweep visits nodes in a reverse topological order
such as $y,r,t,u,v$, ensuring that every node is processed only after all nodes
that depend on it (`backprop` happens to visit $v$ before $u$, which is equally
valid). Each adjoint is the sum of contributions arriving along its outgoing
edges, where each contribution multiplies the consumer's adjoint by the local
derivative:

| node | outgoing edges and their contributions | adjoint |
|----|----|----|
| $y$ | none: the seed | $\bar y=1$ |
| $r$ | both arguments of $y=r\cdot r$: $\bar y\\,r+\bar y\\,r$ | $\bar r=-8$ |
| $t$ | $r=t+u$: $\bar r\cdot1$ | $\bar t=-8$ |
| $u$ | $r=t+u$ and $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |
| $v$ | $t=uv$: $\bar t\cdot u$ | $\bar v=-16$ |

Direct differentiation of $y=(uv+u)^2$ confirms both answers:
$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ and
$\partial y/\partial v=2(uv+u)\\,u=2(-4)(2)=-16$. Notice how crucial
accumulation is at two places in the graph: $r$ feeds both arguments of the
final product, and $u$ feeds both $t$ and $r$ (Figure: The tape of $y=(uv+u)^2$ at $u=2$, $v=-3$).
Overwriting instead of adding would leave $\bar r=-4$, and even with $\bar r$
fixed it would leave $\bar u$ as either $-8$ or $24$, depending on which
closure happened to run last. Because an adjoint sums over all outgoing edges
(the chain rule's sum over paths), every backward closure must accumulate with
`+=`.

![The tape of $y=(uv+u)^2$ at $u=2$, $v=-3$. Each box shows the forward value of its node; the orange label shows its adjoint, the derivative of $y$ with respect to that node. The graph is a diamond, not a chain: $u$ feeds both $t=uv$ and $r=t+u$, and $r$ feeds both arguments of $y=r\cdot r$, so the adjoints of $r$ and $u$ are sums of two contributions.](img/mdl-cal-tape-dag.svg)

<a id="fig_mdl-cal-tape-dag" name="fig_mdl-cal-tape-dag"></a>

Recording the same expression with `Var` and running a single backward sweep
gives:

<a id="mdl-matrix-calculus-autodiff-the-tape-1" name="mdl-matrix-calculus-autodiff-the-tape-1"></a>

```python
u, v = Var(2.0), Var(-3.0)
r = u * v + u                                       # t = uv, then r = t + u
y = r * r                                           # r feeds both arguments
backprop(y)
print('our tape  : dy/du = %.4f  dy/dv = %.4f' % (u.grad, v.grad))
```

These match $\bar u$ and $\bar v$ from our hand trace. A production deep
learning framework runs the exact same algorithm at tensor scale and produces
the same two derivatives:

<a id="matrix-calculus-autodiff-tape-check" name="matrix-calculus-autodiff-tape-check"></a>

```python
ut = torch.tensor(2.0, requires_grad=True)
vt = torch.tensor(-3.0, requires_grad=True)
rt = ut * vt + ut
(rt * rt).backward()                                # framework autograd
print('torch     : dy/du = %.4f  dy/dv = %.4f' % (ut.grad, vt.grad))
```

A production framework differs from our toy `Var` engine in three practical
respects, none of which alters the underlying algorithm. First, its nodes hold
entire tensors rather than scalars, so each backward closure implements the VJP
of a whole tensor operation, such as $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ and $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ ([Backward Rules of a Layer](#subsec_mdl-layer-vjp)) for matrix
multiplication. Second, its library of primitives is much larger, each paired
with a hand-tuned VJP rule. Third, frameworks construct the computation graph in
one of two ways. An *eager tape* records operations dynamically as the program
executes, just as `Var` does. A *tracer*, by contrast, runs the program once on
abstract placeholder inputs to capture its sequence of operations, builds the
linearized forward-mode rule for each step, and then transposes and reverses the
sequence. Both routes produce the exact same backward sweep. Applied to a neural
network, this reverse-mode sweep is what deep learning calls *backpropagation*
(Rumelhart et al., 1988).

PyTorch records eagerly: every operation on a tensor with
`requires_grad=True` appends a node to the graph, and `backward()` replays
those nodes in reverse.

The frameworks also inherit the hypothesis of the dual-number proposition: each
primitive must be differentiable at the argument it receives. Masking is where
this hypothesis fails most often in practice. Suppose that we sum $\log x\_i$
over the real entries of a padded vector, and that a `where` sets the padded
entries to zero. A `where` chooses between two values that have both been
computed, so $\log$ still runs on the padding, here $x\_2=0$. The forward pass
is unharmed: the $-\infty$ is discarded and the loss is $\log 2\approx0.6931$.
On the backward sweep, however, `where` sends the adjoint $0$ into the
discarded branch, and the VJP of $\log$ multiplies it by the local derivative
$1/0=\infty$. In floating-point arithmetic $0\cdot\infty$ is not $0$ but NaN.

<a id="mdl-matrix-calculus-autodiff-the-tape-2" name="mdl-matrix-calculus-autodiff-the-tape-2"></a>

```python
x = torch.tensor([2.0, 0.0], requires_grad=True)    # x[1] is padding
mask = torch.tensor([True, False])
loss = torch.where(mask, torch.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % loss.item(), x.grad.numpy())
x.grad = None
safe = torch.where(mask, x, 1.0)                    # padding never reaches log
loss = torch.where(mask, torch.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % loss.item(), x.grad.numpy())
```

The first line reports the gradient $(0.5, \textrm{NaN})$, although the loss
does not depend on the padded entry at all and the true derivative there is
$0$. A single NaN is not a local blemish: every parameter upstream of $x\_2$
receives it. The second line shows the standard remedy, the *double where*. An
inner `where` replaces the masked entries by a harmless value, here $1$, before
the primitive sees them, so that no infinite local derivative is ever formed
and the gradient is $(0.5, 0)$. Clamping the argument away from the edge of the
domain serves the same purpose. The same trap awaits $\sqrt{x}$ at $0$, and
with it a norm computed as $\sqrt{\sum\_i x\_i^2}$ at $\mathbf x=\mathbf 0$.

#### Parameter Gradients <a id="subsec_mdl-param-gradients" name="subsec_mdl-param-gradients"></a>

So far, the Jacobian product [Eq. 34.5.4](#eq_mdl-ad-jacobian-product) has tracked
derivatives with respect to the network's input, whereas training needs
derivatives with respect to its weights. Fortunately, the weight gradients drop
out of the very same backward sweep via the layer VJP rule
([Backward Rules of a Layer](#subsec_mdl-layer-vjp)). For a linear layer
$\mathbf h\_k=\mathbf W\_k\mathbf h\_{k-1}$ with weight matrix $\mathbf W\_k$ of
shape $d\_k\times d\_{k-1}$, that rule reads

$$
\nabla\_{\mathbf W\_k}\ell=\bar{\mathbf h}\_k\\,\mathbf h\_{k-1}^\top,
$$

<p align="right">(34.5.6)</p>

<a id="eq_mdl-ad-param-grad" name="eq_mdl-ad-param-grad"></a>

the outer product of the adjoint arriving from above and the activation stored
from below. Intuitively, a weight matters in proportion to both how strongly its
output affects the loss and how large its input activation was. What matters for
our cost analysis is how much arithmetic this rule takes.

Forming the outer product $\bar{\mathbf h}\_k\\,\mathbf h\_{k-1}^\top$ takes
$d\_kd\_{k-1}$ multiplications, the same count as the forward matrix--vector
product $\mathbf W\_k\mathbf h\_{k-1}$. Passing the adjoint down to the previous
layer, $\bar{\mathbf h}\_{k-1}^\top=\bar{\mathbf h}\_k^\top\mathbf W\_k$, takes
another $d\_kd\_{k-1}$ multiplications. Measured in multiplications, the backward
sweep therefore costs roughly twice a forward pass, so a forward pass plus a
backward sweep costs about three forward passes, matching the 30 ms figure from
the opening. Forward mode, by contrast, would have to treat every individual
weight as its own input direction, requiring $d\_kd\_{k-1}$ passes for a single
layer alone. That is why no framework trains neural networks in forward mode.

#### Cost of the Two Modes <a id="subsec_mdl-cost-asymmetry" name="subsec_mdl-cost-asymmetry"></a>

Because we built both engines ourselves, we can measure their operation counts
directly instead of relying on asymptotic arguments. Take
$f(\mathbf x)=(\sum\_j x\_j^2)^2$ on $n=200$ inputs $x\_j=0.01\\,j$ for
$j=1,\ldots,200$. We choose a polynomial built solely from $+$ and $\times$ so
that `Var` can record it without adding `exp` and `log` closures (which would
mirror the methods of `Dual`). Its gradient is
$\nabla f=4\bigl(\sum\_jx\_j^2\bigr)\mathbf x$, and one plain evaluation runs
$2n+1=401$ primitive operations: $n$ squares, $n$ additions, and one final
square. Forward mode will clearly need $200$ passes of $401$ operations each.
Before reading the output below, pause and guess how many operations reverse
mode will take.

<a id="mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured" name="mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured"></a>

```python
n = 200
def f(xs):                       # f: R^n -> R, from + and * alone
    total = 0.0
    for x in xs:
        total = total + x * x
    return total * total         # (sum of squares)^2

xs0 = [0.01 * (j + 1) for j in range(n)]
Dual.ops = 0
grad_fwd = [f([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(xs0)]).b
            for j in range(n)]   # forward mode: one pass per input direction
Var.ops = 0
xs = [Var(x) for x in xs0]       # reverse mode: one recorded pass...
backprop(f(xs))                  # ...and one backward sweep for all n partials
grad_rev = [x.grad for x in xs]

gap = max(abs(a - b) for a, b in zip(grad_fwd, grad_rev))
print(f'forward mode: {Dual.ops:,} operations ({n} passes of {2 * n + 1})')
print(f'reverse mode: {Var.ops:,} operations (one recorded pass, one sweep)')
print(f'ratio {Dual.ops / Var.ops:.1f}, largest gradient difference {gap:.1e}')
```

Forward mode executed $80{,}200=n(2n+1)$ operations, whereas reverse mode
executed only $802=2(2n+1)$: $401$ recorded during the forward pass and $401$
backward closures during the sweep. The ratio is $100=n/2$, and the two
gradients agree to every printed digit. For these engines, pass counts differ by
a factor of $n$ and operation counts by $n/2$; at $n=10^8$, that recovers the
factor from the opening up to the same small constant.

At first glance, the measured factor of two might seem to contradict the factor
of three we quoted earlier. It does not: `Var.ops` counts each backward closure
as a single operation, even though the closure for multiplication performs two
multiplications of its own. Counting scalar multiplications directly gives $402$
on the backward sweep against $201$ on the forward pass, so computing the value
and gradient together costs three times the value alone, just as it did for the
linear layer. Including the additions that accumulate adjoints brings the
backward sweep to $1204$ operations and the total factor to four, still well
within the Baur--Strassen bound.

Reverse mode trades memory for this speed. The tape must retain all $401$
recorded intermediate values until the backward sweep consumes them, whereas
forward mode, like the original program, holds only the current values alongside
their tangents.

#### Gradient Checkpointing <a id="subsec_mdl-checkpointing" name="subsec_mdl-checkpointing"></a>

A computation of $T$ recorded steps keeps $T$ intermediate values alive in
memory until the backward sweep reaches them. In a deep neural network, those
values are the activations of every layer for every example in the batch, and
activation memory, rather than arithmetic, is often what caps the batch size or
depth.

The simplest remedy divides the tape into segments of $s$ steps. During the
forward pass, we save only every $s$-th value, the $T/s$ *checkpoints*, and
discard everything in between. When the backward sweep arrives at a segment, it
recomputes that segment's $s$ steps from its saved checkpoint onto a temporary
tape, sweeps that short tape backward, and immediately frees it. At any instant,
memory holds only the $T/s$ checkpoints plus one active segment of length $s$.
Choosing $s$ to balance these two terms minimizes peak memory:

$$
M(s)=\frac{T}{s}+s,
\qquad
\min\_s M(s)=M(\sqrt T)=2\sqrt T.
$$

<p align="right">(34.5.7)</p>

<a id="eq_mdl-ad-checkpoint-memory" name="eq_mdl-ad-checkpoint-memory"></a>

The minimum follows either from setting $M'(s)=1-T/s^2=0$ or directly from the
AM--GM inequality $T/s+s\ge2\sqrt T$. Peak memory now grows only as the square
root of the computation length rather than linearly. Because each step is
recomputed once, the extra compute is just one additional forward pass. For
$T=400$, segment lengths $s=1,5,10,20,100,400$ yield peak memory
$M=401,85,50,40,104,401$, with the minimum at $s=20=\sqrt{400}$. At $T=10^4$,
segments of length $s=100$ store just $200$ values instead of $10{,}000$
(Chen et al., 2016). Figure: Gradient checkpointing on a tape of $T$ steps illustrates
this schedule.

![Gradient checkpointing on a tape of $T$ steps. Plain reverse mode (top) keeps all $T$ values until the backward sweep uses them. Checkpointing (bottom) keeps every $s$-th value; when the backward sweep reaches a segment, the segment is recomputed from its checkpoint and then swept. The memory is $T/s+s$, which is $2\sqrt T$ at $s=\sqrt T$, for one extra forward pass.](img/mdl-cal-checkpointing.svg)

<a id="fig_mdl-cal-checkpointing" name="fig_mdl-cal-checkpointing"></a>

Importantly, checkpointing alters time and memory without changing the gradient
at all, provided the recomputation is deterministic: the recomputed
intermediates are then identical, so the resulting derivatives match plain
reverse mode bit for bit. Deep learning frameworks expose this trade-off at the
level of network blocks, storing only a checkpointed block's input and rerunning
the block during backpropagation. There the proviso needs care. A rerun block
draws a fresh dropout mask unless the state of the random number generator is
restored, batch normalization updates its running statistics a second time, and
nondeterministic GPU kernels need not reproduce the first run's bits. Applying the same idea
recursively inside each segment pushes memory all the way down to $O(\log T)$ at
the cost of $O(T\log T)$ recomputation.

### Composing Jacobian Products <a id="subsec_mdl-composing-products" name="subsec_mdl-composing-products"></a>

Automatic differentiation offers both linear operators our toy engines just built: the
forward-mode JVP $\mathbf J\mathbf v$ and the reverse-mode VJP
$\mathbf u^\top\mathbf J$. Once both are available as composable primitives, we
can compute directional curvature, differentiate through numerical solvers, or
assemble full Jacobians when needed.

#### Jacobian--Vector and Vector--Jacobian Products <a id="subsec_mdl-jvp-vjp" name="subsec_mdl-jvp-vjp"></a>

In [Forward and Reverse Mode](06_chapter_preliminaries-02-calculus.md#subsec_autograd_fwd_rev), we met the framework APIs for both
products. Let us evaluate them on the plane map at $(0.5,0.5)$ with
$\mathbf v=\mathbf u=(1,2)$. Using the Jacobian we computed earlier with `Dual`,
we expect $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ and
$\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, and the
framework calls match these values directly.

<a id="mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products" name="mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products"></a>

```python
def plane(z):                                       # (x + sin y, y + x^2/2)
    return torch.stack([z[0] + torch.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = torch.tensor([0.5, 0.5])
v, u = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])
_, Jv = torch.func.jvp(plane, (z0,), (v,))          # forward mode: J v
_, vjp_fn = torch.func.vjp(plane, z0)               # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = torch.func.jacrev(plane)(z0)                    # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

Both a JVP and a VJP cost a single sweep and propagate only a vector of
derivative information, though the VJP must also hold the forward intermediates
on its tape. Assembling a dense $m\times n$ Jacobian takes $\min(m,n)$ sweeps in
the cheaper mode plus $mn$ numbers of storage. Materializing the full matrix is
the right choice when $n$ is small, as in this $2\times2$ example, or when an
algorithm needs its determinant, as in normalizing flows that transform
probability densities by $|\det\mathbf J|$.

#### Hessian--Vector Products <a id="subsec_mdl-hvp" name="subsec_mdl-hvp"></a>

For a model with $n=10^6$ parameters, the Hessian has $10^{12}$ entries, which
would occupy 4 TB in float32. Yet second-order optimization methods rarely need
the matrix itself. Newton's method uses the Hessian only to solve
$\mathbf H\mathbf d=-\nabla\ell$ for the update step $\mathbf d$, and
Newton--CG (or truncated Newton) solves that linear system by conjugate
gradients, an iterative solver that accesses $\mathbf H$ solely through
matrix--vector products $\mathbf H\mathbf v$
(Nocedal & Wright, 2006; Martens, 2010). Can we compute $\mathbf H\mathbf v$
without ever forming $\mathbf H$?

We can, by composing reverse mode and forward mode. Because the Hessian is the
Jacobian of the gradient map $\nabla\ell$, the product $\mathbf H\mathbf v$ is
simply a JVP of the gradient, measuring how fast the gradient changes along
$\mathbf v$:

$$
\mathbf H\mathbf v
   = \mathbf J\_{\nabla \ell}\\,\mathbf v
   = \left.\frac{d}{dt}\right|\_{t=0}\nabla \ell(\mathbf x + t\mathbf v).
$$

<p align="right">(34.5.8)</p>

<a id="eq_mdl-hvp" name="eq_mdl-hvp"></a>

A reverse sweep evaluates $\nabla\ell$, and a forward-mode pass through that
gradient computation, seeded with tangent $\mathbf v$, differentiates it along
$\mathbf v$. This composition is called *forward over reverse*
(Pearlmutter, 1994). Regardless of the dimension $n$, its cost is only a
small constant multiple of computing a single gradient.

Log-sum-exp gives us a clean test with a closed-form answer. Its gradient is the
softmax $\mathbf p$, so its Hessian is the softmax Jacobian
([Section 34.4](#sec_mdl-matrix-calculus), equivalently the covariance matrix of a
one-hot vector $\mathbf e\_J$ with $J$ drawn from $\mathbf p$). Therefore,

$$
\mathbf H=\mathrm{diag}(\mathbf p)-\mathbf p\mathbf p^\top,
\qquad
\mathbf H\mathbf v=\mathbf p\odot\mathbf v-\mathbf p\\,(\mathbf p^\top\mathbf v),
$$

<p align="right">(34.5.9)</p>

<a id="eq_mdl-ad-lse-hessian" name="eq_mdl-ad-lse-hessian"></a>

where $\odot$ denotes entrywise multiplication. Evaluating the right-hand side
requires just $3n$ multiplications and never builds an $n\times n$ matrix. At
$\mathbf x=(1,-0.5,2)$ and $\mathbf v=(1,0.5,-1)$, we have
$\mathbf p=(0.2537,0.0566,0.6897)$ and $\mathbf p^\top\mathbf v=-0.4077$, which
gives

$$
\mathbf H\mathbf v=(0.3571,\ 0.0514,\ -0.4085).
$$

Notice that this is a genuine check, unlike testing on a quadratic
$\tfrac12\mathbf x^\top\mathbf A\mathbf x$. For a quadratic, the gradient at
$\mathbf v$ happens to equal $\mathbf H\mathbf v$, so a buggy implementation
could still pass; for log-sum-exp, $\mathbf H$ varies with $\mathbf x$, and the
gradient at $\mathbf v$, $\mathrm{softmax}(\mathbf v)=(0.574,0.348,0.078)$,
is nowhere near $\mathbf H\mathbf v$.

With both modes available, forward over reverse takes a single line
of code.

<a id="mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up" name="mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up"></a>

```python
x = torch.tensor([1.0, -0.5, 2.0])
v = torch.tensor([1.0, 0.5, -1.0])
lse = lambda x: torch.logsumexp(x, 0)
_, Hv = torch.func.jvp(torch.func.grad(lse), (x,), (v,))  # forward over reverse
p = torch.softmax(x, 0)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * (p @ v)).numpy().round(4))
```

The computed products match [Eq. 34.5.9](#eq_mdl-ad-lse-hessian) to full printed
precision, without ever forming the $3\times3$ Hessian matrix. In
Exercise [Hessian--vector product](#ex_mdl-matrix-calculus-autodiff-hessian-vector-product), you
will build the same product directly from our `Dual` and `Var` classes and
compare forward-over-reverse with reverse-over-reverse.

#### Implicit Differentiation <a id="subsec_mdl-implicit-diff" name="subsec_mdl-implicit-diff"></a>

Not every quantity of interest comes from an explicit formula. Many are defined
implicitly as the solution to an equation and computed by an iterative solver:
the fixed point of a recurrence, the equilibrium of a physical system, or the
minimizer of an inner optimization problem. Recording twenty Newton iterations
on a tape and backpropagating through all of them does work, but it stores
every intermediate iterate and differentiates the particular trajectory the
solver happened to follow. Can we obtain the derivative from the defining
equation alone?

Start with the simplest possible case: a single equation in one unknown,
$g(x,\theta)=x^2-\theta=0$, whose solution is $x^\star=\sqrt\theta$. Instead of
differentiating the closed form, differentiate the identity
$x^\star(\theta)^2-\theta\equiv0$ directly with respect to $\theta$. That gives
$2x^\star\\,dx^\star/d\theta-1=0$, and solving for the derivative yields

$$
\frac{dx^\star}{d\theta}=\frac{1}{2x^\star}=\frac{1}{2\sqrt\theta},
$$

which is indeed the derivative of $\sqrt\theta$ (equal to $0.25$ at $\theta=4$).
Crucially, we never used an explicit formula for $x^\star$, only the equation
$g(x,\theta)=0$ and the value of the solution itself.

The general result is the *implicit function theorem* (Rudin, 1976), which
we state without proof. Let $\mathbf g(\mathbf x,\boldsymbol\theta)$ map
$\mathbb R^d\times\mathbb R^p$ to $\mathbb R^d$, suppose $\mathbf g$ is
continuously differentiable near a solution $(\mathbf x^\star,\boldsymbol\theta)$
of $\mathbf g=\mathbf 0$, and suppose the Jacobian
$\partial\mathbf g/\partial\mathbf x$ is invertible there. Then, in a
neighborhood of $\boldsymbol\theta$, the solution is a differentiable function
$\mathbf x^\star(\boldsymbol\theta)$. Applying the chain rule to the identity
$\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$
gives
$\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$, and therefore

$$
\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
   = -\Bigl(\frac{\partial\mathbf g}{\partial\mathbf x}\Bigr)^{\\!-1}
     \frac{\partial\mathbf g}{\partial\boldsymbol\theta}.
$$

<p align="right">(34.5.10)</p>

<a id="eq_mdl-implicit-grad" name="eq_mdl-implicit-grad"></a>

Both Jacobians on the right are evaluated solely at the solution
$(\mathbf x^\star,\boldsymbol\theta)$. Computing the full derivative matrix
costs one linear solve with $\partial\mathbf g/\partial\mathbf x$ per parameter,
regardless of how many iterations the solver took. Even better, in VJP form it
takes just a single linear solve for all parameters combined:
$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, where the adjoint
vector $\mathbf a$ solves
$(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

This same principle powers several major techniques in machine learning: the
adjoint method for differentiating through ODE solvers
([The Adjoint Method](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-adjoint-method)), deep equilibrium models
(Bai et al., 2019) that define an entire layer as a fixed point
$\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ and train it
via [Eq. 34.5.10](#eq_mdl-implicit-grad), and gradient-based hyperparameter tuning
through an inner minimization.

Let us test [Eq. 34.5.10](#eq_mdl-implicit-grad) on a nonlinear $2\times2$ system,
$g\_1=x\_1^2+\theta x\_2-2=0$ and $g\_2=x\_1x\_2+\theta-1=0$, solved with twenty
Newton steps, and check the implicit gradient against a central difference of
the solver's output.

<a id="mdl-matrix-calculus-autodiff-differentiating-through-equations" name="mdl-matrix-calculus-autodiff-differentiating-through-equations"></a>

```python
# Implicit gradient dx*/dtheta = -(dg/dx)^{-1} dg/dtheta on a 2x2 system,
# checked against a finite difference of the solver output
def g(x, th):                        # g(x, theta) = 0 defines x*(theta)
    return np.array([x[0]**2 + th * x[1] - 2, x[0] * x[1] + th - 1])

def dg_dx(x, th):                    # Jacobian in x, evaluated at (x, th)
    return np.array([[2 * x[0], th], [x[1], x[0]]])

def solve(th):                       # Newton iteration, from a fixed start
    x = np.array([1.0, 1.0])
    for _ in range(20):
        x = x - np.linalg.solve(dg_dx(x, th), g(x, th))
    return x

th, h = 0.3, 1e-6
xs = solve(th)
dg_dth = np.array([xs[1], 1.0])      # dg/dtheta at the solution
implicit = -np.linalg.solve(dg_dx(xs, th), dg_dth)
fd = (solve(th + h) - solve(th - h)) / (2 * h)
print('implicit-function gradient:', implicit.round(8))
print('finite-difference check   :', fd.round(8))
```

The two vectors agree to the full precision of the finite difference, and none
of the twenty Newton iterations ever appeared in the implicit formula. Because
the derivative depends only on $\mathbf g$ and the solution $\mathbf x^\star$,
any solver that converges to the same root produces the same gradient.

Like any theorem, the implicit function theorem has two clear boundaries, and
both are easy to observe in practice. First, $\partial\mathbf g/\partial\mathbf x$
must be invertible at the solution. In our scalar example $x^2=\theta$, at
$\theta=0$ we have $\partial g/\partial x=2x^\star=0$, so the formula divides by
zero, reflecting the vertical tangent of $\sqrt\theta$ at the origin. Second,
the formula assumes the solver has actually converged. To see what goes wrong
when it has not, let us run Newton's method on $x^2=4$ starting from $x=1$ and
stop early after $k=1,2,3$ steps, comparing the implicit formula $1/(2\tilde x\_k)$
evaluated at the unconverged iterate $\tilde x\_k$ with the derivative of the
$k$-step unrolled solver itself (estimated by a central difference in $\theta$).

<a id="mdl-matrix-calculus-autodiff-implicit-differentiation-1" name="mdl-matrix-calculus-autodiff-implicit-differentiation-1"></a>

```python
def newton(theta, k, x=1.0):                        # k Newton steps on x^2 = theta
    for _ in range(k):
        x = x - (x * x - theta) / (2 * x)
    return x

theta, h = 4.0, 1e-6
for k in (1, 2, 3):
    x_k = newton(theta, k)
    unrolled = (newton(theta + h, k) - newton(theta - h, k)) / (2 * h)
    print(f'k={k}: x = {x_k:.5f}, formula {1 / (2 * x_k):.4f}, '
          f'unrolled {unrolled:.4f}, exact 0.25')
```

After one, two, and three steps, Newton's method reaches $2.5$, $2.05$, and
$2.00061$. Against the true derivative $0.25$, the implicit formula returns
$0.2000$, $0.2439$, and $0.2499$, while the unrolled derivative gives $0.5000$,
$0.2900$, and $0.2509$. Both are inaccurate before convergence: the implicit
formula inherits the solver's residual error, and the unrolled derivative, which
differentiates the truncated iteration path, is even further off here. The
remedy is straightforward: let the solver converge first.

One fundamental problem remains open. Automatic differentiation computes the
product $\mathbf J\_K\cdots\mathbf J\_1$ accurately up to floating-point rounding,
but it cannot alter the value of that product. Across many layers, a long
product of Jacobians can still shrink or explode geometrically
([Section 34.4](#sec_mdl-matrix-calculus)), and an exact gradient of $10^{-20}$ is no
more useful for training than zero. Controlling vanishing and exploding
gradients requires careful initialization and architectural choices, which we
take up starting in [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability).

### Summary <a id="summary-5" name="summary-5"></a>

The derivative of a program is the product of the Jacobians of its elementary
steps, and automatic differentiation evaluates that product against a seed
vector so that every step is a matrix--vector product rather than a
matrix--matrix product. Forward mode runs the program on dual numbers to compute
one Jacobian--vector product (one input direction) per pass; reverse mode
records a tape during the forward pass and replays it backward to compute one
vector--Jacobian product (one output direction) per pass. The shape of the
Jacobian determines which mode is cheaper. Because a scalar loss has a single
output, one reverse sweep yields all parameter gradients at roughly three times
the cost of evaluating the loss. On $(\sum\_j x\_j^2)^2$ with $n=200$ inputs,
reverse mode took $802$ operations against $80{,}200$ for forward mode. The
tape's memory grows linearly with the computation length $T$, and gradient
checkpointing lowers peak memory to $2\sqrt T$ for one extra forward pass.
Finally, composing forward mode over reverse mode computes Hessian--vector
products at a small constant multiple of one gradient evaluation, and the
implicit function theorem differentiates a solver's output with a single linear
solve at the converged solution.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. [code] **Dual and complex steps.** Take
   $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ at $\mathbf x\_0=(0.5,0.5)$ and the
   second column $\mathbf J\mathbf e\_2=(\cos0.5,\ 1)$ of its Jacobian. The
   central difference
   $(\mathbf f(\mathbf x\_0+t\mathbf e\_2)-\mathbf f(\mathbf x\_0-t\mathbf e\_2))/(2t)$
   has an error of order $t^2$ from truncation plus an error of order $u/t$
   from rounding, where $u\approx10^{-16}$ is the float64 unit roundoff.
    1. Predict the best step and the smallest error, then check the prediction
       for $t=10^{-1},10^{-2},\ldots,10^{-12}$ (you should find about
       $2\times10^{-11}$ near $t=10^{-5}$). Compare with one pass of `Dual`
       seeded with $\mathbf e\_2$. Why does no step size enter the dual
       computation?
    1. Repeat (a) for the first column $\mathbf J\mathbf e\_1$, and explain why
       the central difference is exact there for every $t$, up to rounding.
       (Hint: $\mathbf f$ is a polynomial of degree two in $x$.)
    1. Replacing $\varepsilon$ by the imaginary unit $i$ gives the complex-step
       estimate $\mathrm{Im}\mathbf f(\mathbf x\_0+it\mathbf e\_2)/t$
       (Squire & Trapp, 1998), valid for an $\mathbf f$ that extends
       analytically to complex arguments, as this one does. Expand
       $\mathbf f(\mathbf x\_0+it\mathbf e\_2)$ to third order in $t$ and show that
       the error of the estimate is $O(t^2)$. Why does the estimate subtract no
       nearly equal numbers?
    1. Evaluate the complex-step estimate with NumPy's complex arithmetic for
       $t=10^{-1},10^{-2},\ldots,10^{-20}$ and compare its errors with those of
       (a). Which difference between $\varepsilon^2=0$ and $i^2=-1$ causes the
       $O(t^2)$ error of the complex step?

1. [code] **Hyperparameter gradient.** Ridge regression with one penalty
   $\lambda\_j\gt 0$ per feature fits

   $$\mathbf w^\star(\boldsymbol\lambda)=\mathop{\mathrm{argmin}}\_{\mathbf w}\ \\|\mathbf X\mathbf w-\mathbf y\\|^2+\sum\_{j=1}^d\lambda\_jw\_j^2$$

   on training data $(\mathbf X,\mathbf y)$, and its validation loss on
   data $(\mathbf X\_{\text{v}},\mathbf y\_{\text{v}})$ is
   $V(\boldsymbol\lambda)=\\|\mathbf X\_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y\_{\text{v}}\\|^2$.
    1. Show that $\mathbf w^\star$ solves
       $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\mathrm{diag}(\boldsymbol\lambda))\\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$,
       and use [Eq. 34.5.10](#eq_mdl-implicit-grad) to derive
       $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Show that $\nabla\_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$,
       where $\mathbf a$ solves one linear system with the matrix
       $\mathbf X^\top\mathbf X+\mathrm{diag}(\boldsymbol\lambda)$,
       and give its right-hand side. How many linear solves does the
       forward route through $\partial\mathbf w^\star/\partial\boldsymbol\lambda$
       need for $d$ penalties, and how many does this adjoint route need?
    1. Implement $V$ and the adjoint gradient in NumPy for random data
       with $50$ training examples, $50$ validation examples, and $d=10$
       features. Check the gradient against central differences of $V$.

    *Adapted from Alan Edelman and Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, Problem 1.*

1. <a id="ex_mdl-matrix-calculus-autodiff-hessian-vector-product" name="ex_mdl-matrix-calculus-autodiff-hessian-vector-product"></a>[code] **Hessian--vector product.** ● The function
   $f(\mathbf x)=\bigl(\sum\_j x\_j^2\bigr)^2$ of
   [Cost of the Two Modes](#subsec_mdl-cost-asymmetry), evaluated at the inputs `xs0` with
   $n=200$, is built from addition and multiplication alone, so both
   `Dual` and `Var` can evaluate it.
    1. Derive $\nabla f$ and the Hessian $\mathbf H$ of $f$, and write
       $\mathbf H\mathbf v$ in a form that never builds $\mathbf H$.
    1. Draw a random direction $\mathbf v$, wrap each input $x\_j$ as
       `Var(Dual(x_j, v_j))`, and run `backprop`. Show that the value
       parts of the resulting adjoints form $\nabla f$ and that their
       $\varepsilon$-parts form $\mathbf H\mathbf v$, and compare both with
       (a) and with the Hessian--vector product of [Hessian--Vector Products](#subsec_mdl-hvp)
       applied to the same $f$. Which operations of the backward closures run in dual
       arithmetic, and why does this make the computation
       forward over reverse in the sense of [Eq. 34.5.8](#eq_mdl-hvp)?
    1. Nest the tape in itself instead. Wrap each input as
       `Var(Var(x_j))` and run `backprop`; the adjoints are now `Var`
       objects. Form $\sum\_j(\nabla f)\_jv\_j$ from them and run `backprop`
       on it to obtain $\mathbf H\mathbf v$ by reverse over reverse.
       Count the `Var` objects that each method creates, for example with
       a counter in `Var.__init__`, and compare both counts with that of
       one plain gradient. Which method records the backward pass, and
       what does that cost in memory?

1. [code] **Checkpointing on the tape.** ● Let
   $x\_k=x\_{k-1}-0.01\\,x\_{k-1}^2$ for $k=1,\ldots,T$ with $T=400$ and
   $x\_0=1$, and differentiate $x\_T$ with respect to $x\_0$. `Var` has no
   subtraction, so record each step as `x + (-0.01) * x * x`.
    1. Record the chain on the tape with plain `backprop` and count the
       nodes that the tape holds when the backward sweep starts.
    1. `backprop` seeds the output adjoint with $1$. Generalize it to
       accept any seed. Show that recording a segment
       $x\_i\mapsto x\_j$ from a fresh leaf for $x\_i$ and running the
       generalized `backprop` from $x\_j$ with the seed
       $\partial x\_T/\partial x\_j$ returns $\partial x\_T/\partial x\_i$ in
       the adjoint of the leaf.
    1. Implement the schedule of Figure: Gradient checkpointing on a tape of $T$ steps with
       segments of $s$ steps: a forward pass in plain floats that stores
       $x\_0,x\_s,x\_{2s},\ldots$, followed by a backward pass that re-records
       one segment at a time, from the last to the first, and applies (b).
       Check that the result equals the gradient of (a).
    1. For $s\in\\{1,5,10,20,100,400\\}$, report the number of stored
       checkpoints, the largest tape in steps, and the number of evaluations of the
       step $x\mapsto x-0.01x^2$, the first forward pass included. Confirm
       the memory $T/s+s$ of [Eq. 34.5.7](#eq_mdl-ad-checkpoint-memory), that is
       $401,85,50,40,104,401$, and its minimizer $s=\sqrt T=20$. Repeat the
       sweep for $T=100$ and $T=1600$ over the divisors $s\le800$ of $T$ (a
       single segment of $1600$ steps exceeds Python's default recursion
       limit in `backprop`). How does the minimizing $s$ scale with $T$, and
       how many step evaluations does the best schedule need?

1. [extended] **Equilibrium layer.** ●● A deep equilibrium layer
   (Bai et al., 2019) outputs the fixed point

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   where $\mathbf c$ depends on the layer's input. Let the loss be
   $\ell=\tfrac12\\|\mathbf z^\star-\mathbf y\\|^2$, and write
   $\mathbf D=\mathrm{diag}\bigl(1-(z^\star\_1)^2,\ldots,1-(z^\star\_d)^2\bigr)$
   for the derivative of $\tanh$ at the fixed point.
    1. Show that the map $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$
       is a contraction when $\\|\mathbf W\\|\_2\lt 1$, so that the fixed point
       exists and is unique, and that $\mathbf I-\mathbf D\mathbf W$ is
       then invertible. Use [Eq. 34.5.10](#eq_mdl-implicit-grad) to derive
       $\nabla\_{\mathbf W}\ell$, and show that it equals
       $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ for the adjoint
       $\mathbf a$ that solves
       $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Take $d=20$, a standard normal $\mathbf G\in\mathbb R^{d\times d}$,
       $\mathbf S=\mathbf G+\mathbf G^\top$, and
       $\mathbf W=\rho\\,\mathbf S/\\|\mathbf S\\|\_2$ for
       $\rho\in\\{0.5,0.9,0.99\\}$, and draw the entries of $\mathbf c$ and
       $\mathbf y$ independently from $\mathcal N(0,0.1^2)$. In NumPy,
       compute $\mathbf z^\star$ by fixed-point iteration and the gradient
       of (a) with one linear solve. Check a few of its entries against
       central differences of $\ell$.
    1. Unrolled differentiation runs $K$ iterations from
       $\mathbf z\_0=\mathbf 0$ and backpropagates through all of them.
       Implement this backward sweep by hand, one VJP per iteration. Plot
       against $K$ the error of the unrolled gradient relative to the
       gradient of (b), together with the forward error
       $\\|\mathbf z\_K-\mathbf z^\star\\|$. Compare the decay rate of both
       errors with the spectral radius of $\mathbf D\mathbf W$. How does
       the ratio of the two errors behave as $K$ grows, and why? How does
       the memory of each gradient scale with $K$?
    1. Replace the linear solve by $m$ steps of the iteration
       $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$
       from $\mathbf a=\mathbf 0$, a truncated Neumann series that
       Geng et al. (2021) use as a *phantom gradient*. Show
       that this truncated adjoint gives the same gradient as
       backpropagation through $m$ iterations started at
       $\mathbf z^\star$. Plot the cosine between the truncated and the
       exact gradient against $m$ for each $\rho$. The gradient for $m=1$
       needs no linear solve and is the Jacobian-free backpropagation of
       Fung et al. (2022). Is it still a descent direction
       for $\ell$?

1. [code] **Second derivatives in one forward pass.** Adjoin $\varepsilon$
   with $\varepsilon^3=0$ (but $\varepsilon^2\neq0$), and write
   $a+b\varepsilon+c\varepsilon^2$ as a triple $(a,b,c)$.
    1. Derive the product
       $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$, and show that for an
       analytic $\varphi$,
       $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\\,b\\,\varepsilon+\bigl(\varphi'(a)\\,c+\tfrac12\varphi''(a)\\,b^2\bigr)\varepsilon^2$.
    1. Implement `Dual2` with `__add__`, `__mul__`, `sin`, and `exp`, and
       evaluate $f(x)=\sin(x^2)+e^x$ on $(1.3,1,0)$. Show that the result is
       $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$, and check
       $f''(1.3)\approx-3.2806$ against the hand formula
       $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. For $\ell:\mathbb R^n\to\mathbb R$ with inputs seeded by a direction
       $\mathbf v$, what does the $\varepsilon^2$-part return? (Answer:
       $\tfrac12\mathbf v^\top\mathbf H\mathbf v$, a number.) How many such
       passes give the vector $\mathbf H\mathbf v$ by polarization, against one
       forward-over-reverse pass?
    1. Write $\varepsilon$ as a $3\times3$ matrix with $\varepsilon^3=\mathbf 0$
       and verify the product of (a) by matrix multiplication.

[Discussions](https://d2l.discourse.group/t/36827)

