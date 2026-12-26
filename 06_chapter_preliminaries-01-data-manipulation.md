# Preliminaries — Part 1 of 2

Part 1 of 2 of [Preliminaries](06_chapter_preliminaries.md).

## Data Manipulation <a id="sec_ndarray" name="sec_ndarray"></a>

To get anything done in machine learning, we need a way to store and manipulate data efficiently in memory. We start with $n$-dimensional arrays, which in deep learning are called *tensors*.

To see why specialized array containers are indispensable, consider a single *minibatch* of $256$ grayscale photographs of resolution $28 \times 28$ pixels, containing $256 \times 28 \times 28 = 200{,}704$ numbers. Image files store each pixel as an integer in $\\{0, \ldots, 255\\}$, which we rescale to $[0, 1]$ by dividing by $255$. In plain Python, three nested loops would execute $200{,}704$ separate scalar divisions in the interpreter. In a tensor library, the single expression `images / 255` dispatches to compiled C++ or CUDA kernels that divide all $200{,}704$ numbers in parallel on a CPU or GPU. Throughout deep learning, we operate on whole tensors at once rather than iterating over individual scalar elements in Python loops.

Across all modern deep learning frameworks, the tensor class closely mirrors NumPy's `ndarray` (Harris et al., 2020), with two crucial additions:

1. **Hardware acceleration:** framework tensors execute across GPUs and specialized AI accelerators, whereas NumPy runs on CPUs.
2. **Automatic differentiation:** frameworks track computations on tensors and compute gradients automatically via backpropagation ([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)).

In PyTorch the tensor class is `torch.Tensor`. We import PyTorch (`torch`).

<a id="ndarray-getting-started-1" name="ndarray-getting-started-1"></a>

```python
import torch
```

### Tensor Creation <a id="tensor-creation" name="tensor-creation"></a>

#### Shape <a id="shape" name="shape"></a>

A tensor arranges numerical values along one or more *axes*. A tensor with one axis is a *vector*, with two axes a *matrix*, and with $k \gt  2$ axes a $k^\textrm{th}$-*order tensor* (its number of axes is its *order*, exposed in code as `ndim`). Our running minibatch of grayscale images is a $4^\textrm{th}$-order tensor of shape $(256, 1, 28, 28)$: axis $0$ indexes the image in the batch, axis $1$ the color channel ($1$ for grayscale, $3$ for RGB), axis $2$ the vertical pixel row, and axis $3$ the horizontal pixel column.

Calling `arange(n)` creates a 1D vector of evenly spaced values from $0$ (included) to $n$ (excluded). Newly created tensors reside in main memory for CPU computation by default; here we request 32-bit floating-point values (`float32`):

<a id="ndarray-getting-started-2" name="ndarray-getting-started-2"></a>

```python
x = torch.arange(12, dtype=torch.float32)
x
```

Each value in a tensor is an *element*. We can query the total number of elements in `x` (its *size*):

In PyTorch, the total element count is returned by `numel()`.

<a id="ndarray-getting-started-3" name="ndarray-getting-started-3"></a>

```python
x.numel()
```

Next, we inspect the tensor's *shape* tuple via `x.shape`, which lists its length along each axis (here a 1-tuple `(12,)` for our 12-element vector):

<a id="ndarray-getting-started-4" name="ndarray-getting-started-4"></a>

```python
x.shape
```

[Figure: Tensors with zero, one, two, and three axes](#fig_ndarray_shapes) illustrates tensors of orders $0$ through $3$. A single number (*scalar*) is a $0^\textrm{th}$-order tensor with empty shape `()`. For any tensor, the size equals the product of the lengths in its shape tuple ($256 \times 1 \times 28 \times 28 = 200{,}704$ for our image minibatch).

![Tensors with zero, one, two, and three axes. The shape lists the length of each axis, and the size is the product of these lengths: 1, 4, 12, and 24 elements.](img/ndarray-rank-ladder.svg)

<a id="fig_ndarray_shapes" name="fig_ndarray_shapes"></a>

#### Data Types <a id="data-types" name="data-types"></a>

Every tensor carries a *data type* (`dtype`) specifying the binary representation of each element. Deep learning models perform most arithmetic in 32-bit floating point (`float32`, $4$ bytes per element, $\approx 7$ decimal digits of precision) or 16-bit formats (`float16` / `bfloat16`, $2$ bytes per element; see [Section 5.5](10_chapter_builders-guide.md#sec_numerics)). Raw image pixels are typically stored as 8-bit unsigned integers (`uint8`, $1$ byte per pixel for $\\{0, \ldots, 255\\}$), so our $200{,}704$-pixel minibatch occupies $0.2\textrm{ MB}$ as `uint8` and $0.8\textrm{ MB}$ as `float32`.

`torch.arange` defaults to `int64` on integer arguments; cast with `x.to(torch.int32)`.

#### Initial Values <a id="initial-values" name="initial-values"></a>

The functions `zeros` and `ones` construct a tensor of any shape filled with $0$s or $1$s (used for biases or buffers):

<a id="ndarray-getting-started-6" name="ndarray-getting-started-6"></a>

```python
torch.zeros((2, 3, 4))
```

Neural network weights are typically initialized by sampling elements independently from a probability distribution ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)). Below, we draw a $3 \times 4$ matrix from a standard Gaussian distribution (mean $0$, standard deviation $1$):

<a id="ndarray-getting-started-8" name="ndarray-getting-started-8"></a>

```python
torch.randn(3, 4)
```

Computer-generated random numbers are *pseudorandom*: a deterministic algorithm computes them from an integer *seed*, so starting again from the same seed reproduces the exact same sequence (`a` and `c` below match, whereas `b` does not):

PyTorch resets its global generator via `torch.manual_seed`.

<a id="ndarray-initial-values-1" name="ndarray-initial-values-1"></a>

```python
torch.manual_seed(42)
a = torch.randn(3)
b = torch.randn(3)  # The generator has moved on
torch.manual_seed(42)
c = torch.randn(3)  # Same seed: c repeats a
a, b, c
```

When we know the exact entries of a small tensor ahead of time, we can construct it directly from nested Python lists (here creating a $3 \times 4$ matrix where the outer list gives the three rows and each inner list supplies four columns):

<a id="ndarray-getting-started-9" name="ndarray-getting-started-9"></a>

```python
torch.tensor([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

Finally, we construct our running synthetic minibatch `images` of shape `(256, 1, 28, 28)` and type `uint8`, filled with random integers in $\\{0, \ldots, 255\\}$:

<a id="ndarray-initial-values-2" name="ndarray-initial-values-2"></a>

```python
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
images = torch.randint(0, 256, (256, 1, 28, 28), dtype=torch.uint8)
images.shape, images.dtype
```

### Reshaping and Indexing <a id="reshaping-and-indexing" name="reshaping-and-indexing"></a>

#### Reshaping <a id="reshaping" name="reshaping"></a>

Calling `reshape` reconfigures a tensor's axes while preserving its element count and row-major order in memory ([Figure: Reshaping a vector of 12 elements into a $3 \times 4$ matrix](#fig_ndarray_reshape)). Here we reshape our 12-element vector `x` into a $3 \times 4$ matrix `X`:

![Reshaping a vector of 12 elements into a $3 \times 4$ matrix. The elements keep their order and fill the matrix one row at a time.](img/ndarray-reshape.svg)

<a id="fig_ndarray_reshape" name="fig_ndarray_reshape"></a>

<a id="ndarray-getting-started-5" name="ndarray-getting-started-5"></a>

```python
X = x.reshape(3, 4)
X
```

Because the total size is fixed, passing `-1` for one dimension lets the framework infer its length automatically; for example, we can flatten our $(256, 1, 28, 28)$ image minibatch into a $(256, 784)$ matrix with one image per row:

<a id="ndarray-reshaping-1" name="ndarray-reshaping-1"></a>

```python
images.reshape(256, -1).shape
```

Indexing with `None` inserts a new singleton axis of length $1$ at that position, while `squeeze` removes an axis of length $1$:

In PyTorch, `image.unsqueeze(0)` also inserts a singleton axis at position `0`.

<a id="ndarray-reshaping-2" name="ndarray-reshaping-2"></a>

```python
image = images[0]
image[None].shape, image.squeeze(0).shape
```

A reshape keeps the elements in their order and only regroups them, so it can never exchange two axes. Some libraries expect an image minibatch with the channel axis last, as $(256, 28, 28, 1)$. Getting there from our $(256, 1, 28, 28)$ minibatch means moving axis $1$ to the end. This is a *transpose*: we list the old axes in their new order, here $(0, 2, 3, 1)$. A matrix has only one such reordering, the exchange of rows and columns, written `X.T`. We compare it with a reshape to the same shape:

In PyTorch, the method that reorders all axes is called `permute`; `transpose(i, j)` exchanges only the two axes `i` and `j`.

<a id="ndarray-reshaping-3" name="ndarray-reshaping-3"></a>

```python
images.permute(0, 2, 3, 1).shape, X.reshape(4, 3), X.T
```

Both matrices are $4 \times 3$, but the reshape still reads $0, 1, 2, \ldots$ along its rows, whereas the transpose has turned the rows of `X` into columns. Since the shapes agree, a reshape written where a transpose was meant raises no error. It only hands the next layer the right numbers in the wrong places.

#### Indexing and Slicing <a id="indexing-and-slicing" name="indexing-and-slicing"></a>

Elements and sub-tensors are accessed via $0$-based integer indexing (negative indices count backward from the end) and half-open slices `start:stop` (including `start`, excluding `stop`), separated by commas across axes:

<a id="ndarray-indexing-and-slicing-1" name="ndarray-indexing-and-slicing-1"></a>

```python
X[-1], X[1:3]
```

Notice the shape difference ([Figure: Indexing a $3 \times 4$ matrix](#fig_ndarray_index)): an integer index (`X[-1]`) collapses that axis to return a vector of shape `(4,)`, whereas a slice (`X[1:3]`) preserves the axis to return a matrix of shape `(2, 4)`.

![Indexing a $3 \times 4$ matrix. The integer index `X[-1]` selects the last row and removes axis 0, leaving shape $(4,)$. The slice `X[1:3]` selects rows 1 and 2 and keeps axis 0, leaving shape $(2, 4)$.](img/ndarray-index-read.svg)

<a id="fig_ndarray_index" name="fig_ndarray_index"></a>

On our image minibatch of shape $(256, 1, 28, 28)$, `images[0]` extracts the first image $(1, 28, 28)$, `images[:32]` slices the first $32$ images $(32, 1, 28, 28)$, and `images[:, 0, 14, 14]` extracts the center pixel across all $256$ images $(256,)$:

<a id="ndarray-indexing-and-slicing-4" name="ndarray-indexing-and-slicing-4"></a>

```python
images[0].shape, images[:32].shape, images[:, 0, 14, 14].shape
```

We can also index a tensor using *integer index tensors* (*gather*): passing two 1D integer tensors `rows = (0, 1, 2)` and `cols = (3, 0, 2)` selects entries `(0, 3)`, `(1, 0)`, and `(2, 2)`:

<a id="ndarray-indexing-and-slicing-5" name="ndarray-indexing-and-slicing-5"></a>

```python
rows, cols = torch.arange(3), torch.tensor([3, 0, 2])
X[rows, cols]
```

Similarly, an elementwise comparison produces a *Boolean mask* of `True`/`False` values (combinable with `&`, `|`, `~`). Indexing `X[mask]` extracts all entries where `mask` is `True` into a flattened 1D vector:

<a id="ndarray-indexing-and-slicing-6" name="ndarray-indexing-and-slicing-6"></a>

```python
mask = (X > 2) & (X < 8)
X[mask]
```

When we instead want to preserve the $3 \times 4$ shape of `X`, `where(mask, X, 0)` selects from `X` wherever `mask` is `True` and fills all remaining positions with `0`:

<a id="ndarray-indexing-and-slicing-7" name="ndarray-indexing-and-slicing-7"></a>

```python
torch.where(mask, X, 0)
```

[Figure: Selecting entries of the $3 \times 4$ matrix `X`](#fig_ndarray_gather_mask) sets the three selections side by side. They differ in the shape they return: index tensors give one entry per row, a mask gives a vector whose length depends on the data, and `where` gives a tensor shaped like `X`.

![Selecting entries of the $3 \times 4$ matrix `X`. (a) The index tensors `rows = (0, 1, 2)` and `cols = (3, 0, 2)` select one entry from each row. (b) The mask `(X > 2) & (X < 8)` extracts the five entries between $2$ and $8$ as a vector, whereas `where` keeps the shape of `X` and writes $0$ everywhere else.](img/ndarray-gather-mask.svg)

<a id="fig_ndarray_gather_mask" name="fig_ndarray_gather_mask"></a>

#### Writing Elements <a id="writing-elements" name="writing-elements"></a>

Whether a tensor can be overwritten in place depends on the framework's design:

PyTorch tensors are *mutable*: `X[i, j] = val` overwrites memory in place. Moreover, `reshape` returned a zero-copy *view* sharing the original buffer, so mutating `X` also mutates `x`. We assign `17` to `X[1, 2]` (flat index $6$) and inspect both `X` and `x`:

<a id="ndarray-indexing-and-slicing-2" name="ndarray-indexing-and-slicing-2"></a>

```python
X[1, 2] = 17
X, x
```

In PyTorch, `x[6]` changed to `17.` because `reshape` returned a view sharing storage with `x`.

Slicing on the left-hand side assigns to an entire block at once:

<a id="ndarray-indexing-and-slicing-3" name="ndarray-indexing-and-slicing-3"></a>

```python
X[:2, :] = 12
X
```

### Operations <a id="operations" name="operations"></a>

#### Elementwise Operations <a id="elementwise-operations" name="elementwise-operations"></a>

Standard binary arithmetic operators (`+`, `-`, `*`, `/`, `**`) lift scalar arithmetic to act independently on every pair of corresponding elements of two identically shaped tensors `x` and `y`:

<a id="ndarray-operations-2" name="ndarray-operations-2"></a>

```python
x = torch.tensor([1.0, 2, 4, 8])
y = torch.tensor([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

Unary mathematical functions such as `exp` likewise apply elementwise, computing $e^{x_i}$ for each entry of `x`:

<a id="ndarray-operations-1" name="ndarray-operations-1"></a>

```python
torch.exp(x)
```

Dividing our `uint8` minibatch `images` by `255` rescales all $200{,}704$ pixels at once and promotes the result to `float32`:

<a id="ndarray-elementwise-operations-1" name="ndarray-elementwise-operations-1"></a>

```python
scaled = images / 255
print(scaled.dtype, images[0, 0, 0, :4], scaled[0, 0, 0, :4], sep='\n')
```

Relational operators such as `x == y` also act elementwise, returning a Boolean tensor with `True` at positions where `x` and `y` agree (here only index $1$, where both equal `2.0`):

<a id="ndarray-operations-4" name="ndarray-operations-4"></a>

```python
x == y
```

Summing a tensor via `sum()` collapses all its entries into a single scalar ($1 + 2 + 4 + 8 = 15$ for `x`); because `True` counts as $1$ and `False` as $0$, summing the Boolean mask `(x == y).sum()` counts how many entries match:

<a id="ndarray-operations-5" name="ndarray-operations-5"></a>

```python
x.sum(), (x == y).sum()
```

#### Broadcasting <a id="subsec_broadcasting" name="subsec_broadcasting"></a>

Often we combine tensors of *different* shapes, such as adding a 4-element bias vector `v` to every row of a $3 \times 4$ matrix `X`:

<a id="ndarray-broadcasting-4" name="ndarray-broadcasting-4"></a>

```python
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
v = torch.tensor([100.0, 200, 300, 400])
X + v
```

Rather than materializing physical copies, tensor libraries apply a two-step *broadcasting* rule:

1. **Align shapes from the right:** Prepend $1$s on the left of the lower-order tensor's shape tuple until both shapes have the same length. Two aligned dimensions are compatible if they are equal or if one of them is $1$.
2. **Stretch singleton axes:** Virtually replicate any length-$1$ axis to match the other tensor's length $k \gt  1$ without copying memory, then apply the elementwise operation.

To watch both tensors stretch simultaneously ([Figure: Broadcasting stretches axes of length 1](#fig_ndarray_broadcasting)), let us construct a $3 \times 1$ column vector `a` and a $1 \times 2$ row vector `b`:

![Broadcasting stretches axes of length 1. The column `a` of shape $(3, 1)$ and the row `b` of shape $(1, 2)$ are both expanded to shape $(3, 2)$ (dashed: virtual copies) before the elementwise addition.](img/ndarray-broadcasting.svg)

<a id="fig_ndarray_broadcasting" name="fig_ndarray_broadcasting"></a>

<a id="ndarray-broadcasting-1" name="ndarray-broadcasting-1"></a>

```python
a = torch.arange(3).reshape(3, 1)
b = torch.arange(2).reshape(1, 2)
a, b
```

Adding `a + b` virtually replicates `a` across two columns and `b` across three rows to produce the $3 \times 2$ matrix of all pairwise sums $a_{i0} + b_{0j}$:

<a id="ndarray-broadcasting-2" name="ndarray-broadcasting-2"></a>

```python
a + b
```

If any pair of aligned dimensions differs and neither is $1$ (such as `(3, 2)` and `(2, 3)`), broadcasting raises an error:

<a id="ndarray-broadcasting-3" name="ndarray-broadcasting-3"></a>

```python
try:
    torch.ones((3, 2)) + torch.ones((2, 3))
except Exception as e:
    print(e)
```

Thus, subtracting a $(28, 28)$ mean image from `images` of shape $(256, 1, 28, 28)$ broadcasts cleanly as $(1, 1, 28, 28)$, whereas adding a per-image vector of shape $(256,)$ to flattened images $(256, 784)$ fails unless reshaped to a column $(256, 1)$.

An error message is the lucky outcome. Subtracting labels of shape $(3,)$ from predictions of shape $(3, 1)$ is legal under the same rules, and it returns a $3 \times 3$ matrix of all pairwise differences where we wanted three errors ([Figure: Broadcasting without an error message](#fig_ndarray_broadcast_bug)). A loss averaged over that matrix is still a single number, so nothing looks wrong until the model fails to learn.

![Broadcasting without an error message. (a) Predictions `y_hat` of shape $(3, 1)$ minus labels `y` of shape $(3,)$ give all nine pairwise differences; only the diagonal (solid) holds the three errors we wanted. (b) Once `y` is reshaped to $(3, 1)$, the same subtraction returns those three errors and nothing else.](img/ndarray-broadcast-bug.svg)

<a id="fig_ndarray_broadcast_bug" name="fig_ndarray_broadcast_bug"></a>

#### Concatenation <a id="concatenation" name="concatenation"></a>

`concatenate` (or `cat` / `concat`) joins tensors end to end along an *existing* axis (all other axes must have matching lengths): joining two $3 \times 4$ matrices `X` and `Y` along `axis=0` stacks their rows into shape `(6, 4)`, whereas `axis=1` joins their columns into shape `(3, 8)`:

<a id="ndarray-operations-3" name="ndarray-operations-3"></a>

```python
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
Y = torch.tensor([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
torch.cat((X, Y), dim=0), torch.cat((X, Y), dim=1)
```

By contrast, `stack` joins identically shaped tensors along a *new* axis, bundling `X` and `Y` into a $3^\textrm{rd}$-order tensor of shape `(2, 3, 4)` by default (`axis=0`) or `(3, 4, 2)` when stacked along `axis=2`:

<a id="ndarray-concatenation-1" name="ndarray-concatenation-1"></a>

```python
torch.stack((X, Y)).shape, torch.stack((X, Y), dim=2).shape
```

### Memory and Conversion <a id="memory-and-conversion" name="memory-and-conversion"></a>

#### Allocation and In-Place Updates <a id="subsec_saving_memory" name="subsec_saving_memory"></a>

Standard expressions like `Y = Y + X` allocate a new buffer and rebind `Y` to the new address, as verified with Python's `id()`:

<a id="ndarray-saving-memory-1" name="ndarray-saving-memory-1"></a>

```python
before = id(Y)
Y = Y + X
id(Y) == before
```

For models with gigabytes of parameters, unnecessary allocations waste memory bandwidth and can leave other references pointing to stale buffers (though inside forward passes, you must not overwrite activations still needed by automatic differentiation; see [Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)).

In MXNet and PyTorch, slice assignment `Z[:] = X + Y` writes the result into an existing preallocated buffer `Z` so `id(Z)` never changes:

<a id="ndarray-saving-memory-2" name="ndarray-saving-memory-2"></a>

```python
Z = torch.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
id(Z) == before
```

When the old value of `X` is no longer needed, augmented assignment `X += Y` asks for the sum to be written into `X` itself; `id(X)` shows whether the framework could do so:

<a id="ndarray-saving-memory-3" name="ndarray-saving-memory-3"></a>

```python
before = id(X)
X += Y
id(X) == before
```

`id(X) == before` is `True`: `X` was updated in place.

#### Conversion to Other Python Objects <a id="conversion-to-other-python-objects" name="conversion-to-other-python-objects"></a>

Converting between framework tensors and NumPy arrays is routine at the boundary with plotting or data libraries, but frameworks differ in whether conversion shares memory or copies:

On the CPU, `X.numpy()` and `torch.from_numpy(A)` **share the exact same underlying memory buffer**, so mutating one in place immediately modifies the other: after the write below, both `X[0, 0]` and `B[0, 0]` change to `100.0`.

<a id="ndarray-conversion-to-other-python-objects-1" name="ndarray-conversion-to-other-python-objects-1"></a>

```python
A = X.numpy()
B = torch.from_numpy(A)
type(A), type(B)
```

We can verify whether `A`, `B`, and `X` share memory by overwriting `A[0, 0] = 100` in the NumPy array and inspecting `X[0, 0]` and `B[0, 0]`:

<a id="ndarray-conversion-to-other-python-objects-3" name="ndarray-conversion-to-other-python-objects-3"></a>

```python
A[0, 0] = 100  # Write to the NumPy array
X[0, 0], B[0, 0]
```

To extract a single-element ($0^\textrm{th}$-order) tensor into a Python `float` or `int` (for example, when logging the scalar loss), call `.item()`, `float()`, or `int()`, noting that doing so forces the CPU to synchronize with any pending GPU kernels:

<a id="ndarray-conversion-to-other-python-objects-2" name="ndarray-conversion-to-other-python-objects-2"></a>

```python
a = torch.tensor(3.5)
a, a.item(), float(a), int(a)
```

> **Tip: Exploring Framework APIs.** Whenever you encounter an unfamiliar module or function, use `dir(obj)` (or Tab completion) to list available attributes, `help(fn)` or `fn?` in Jupyter to inspect its signature and docstring (and `fn??` to view its Python source), and verify your understanding with a tiny test input whose expected output you can predict by hand.

### Summary <a id="summary" name="summary"></a>

Tensors store inputs, parameters, activations, and gradients as $n$-dimensional arrays characterized by a `shape` and a `dtype`. Deep learning code expresses computations over whole tensors at once, rescaling all $200{,}704$ pixels of a minibatch in a single compiled operation (`images / 255`). We reconfigure axes with `reshape`, extract or modify subsets with integer indices, slices, and Boolean masks (`where`), join tensors with `concatenate` and `stack`, and combine differently shaped tensors via *broadcasting* (aligning shapes from the right and stretching singleton axes). Finally, where tensors are mutable, in-place updates (`Z[:] = ...`, `X += Y`) reuse memory; otherwise mutable containers or the compiler take over that role.

### Exercises <a id="exercises" name="exercises"></a>

1. [code] **Inferred reshape axes.** Suppose a minibatch of $n$ grayscale images of resolution $28 \times 28$ arrives as a tensor of shape $(n, 1, 28, 28)$, and each image must be flattened into a row vector of $784$ pixel values. Verify each prediction below in code:
    1. Predict the output shape of reshaping the minibatch to `(-1, 784)` versus `(256, -1)`, first for a full minibatch of $n = 256$ images and then for the final, smaller minibatch of an epoch with $n = 100$ images. Which of the two target shapes works reliably for *any* batch size $n$?
    1. Suppose the images were accidentally loaded in 3-channel RGB format of shape $(n, 3, 28, 28)$. What happens when you reshape that tensor to `(-1, 784)`? Does `reshape(-1, 784)` catch the channel-count mistake, or does it silently scramble the batch dimension?

2. [code] **Broadcasting shapes and silent bugs.** Broadcasting aligns two shape tuples from the right.
    1. Construct two $3^\textrm{rd}$-order tensors `a` and `b` whose shapes differ along every single axis yet are broadcast-compatible. Predict the shape of `a + b` by hand, then run the code to verify your prediction.
    1. A regression model outputs a column of predictions `y_hat` of shape $(5, 1)$ for five examples whose ground-truth targets `y` are stored as a 1D vector of shape $(5,)$. Predict the shape of the residual `y_hat - y`. Next, let `y` hold `[0.0, 1.0, 2.0, 3.0, 4.0]` and set `y_hat = y.reshape(5, 1)` so that every prediction equals its true label identically. Compute the mean of the squared entries of `y_hat - y`, explain why this "mean squared error" is nonzero even though the predictions are perfect, and show how to reshape `y` (or `y_hat`) so that each prediction is compared only against its own label.

3. [code] **Arithmetic limits of data types.** Raw pixels in `images` are stored as 8-bit unsigned integers (`uint8`), whereas neural network layers compute in floating point (`float32`).
    1. Predict the numerical result of adding `100` to a `uint8` tensor entry holding the value `200`, and verify your prediction in code. Explain why this wrap-around occurs, and show how to brighten the first image of `images` by $100$ intensity levels (clamped or promoted) without integer overflow.
    1. An IEEE 754 `float32` number allocates $24$ bits of significand (mantissa) precision. Explain why `float32` can represent every consecutive integer up to $2^{24} = 16{,}777{,}216$ exactly, and verify in code that evaluating `float32(2**24) + float32(1)` leaves the number unchanged at $16{,}777{,}216$. If a training loop accumulates the total number of examples or tokens processed in a `float32` scalar counter (incrementing by $1$ each time), after how many examples will the counter freeze completely, and what data type should be used instead?

4. [code] **In-place composition.** ● Evaluate `(A + B) * (-A / 2)` for two identically shaped `float32` tensors `A` and `B` *without allocating any intermediate tensor*, using only PyTorch's in-place methods (`add_`, `div_`, `neg_`, `mul_`) or `out=` keyword arguments. Confirm that `A.data_ptr()` and `B.data_ptr()` remain unchanged and that the final result matches the out-of-place expression `(A + B) * (-A / 2)`. Explain why writing `A[:] = A + B` would *not* satisfy the zero-temporary-allocation requirement.

    *Adapted from Nicolas P. Rougier, [100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md), problem 35.*

5. [code] **Python loops versus broadcasting.** ● Given a 1D vector `a` of $200$ elements and a 1D vector `b` of $300$ elements, we want to compute the $200 \times 300$ pairwise absolute-difference matrix $D$ with entries $d_{ij} = |a_i - b_j|$.
    1. Compute $D$ first using two nested Python `for` loops, and then using a single broadcasted subtraction after reshaping `a` to `(200, 1)` and `b` to `(1, 300)`. Verify that both matrices agree numerically, measure the wall-clock execution time of each method, and report the speedup factor.
    1. Even though broadcasting avoids copying the inputs `a` and `b`, the output matrix $D$ must still be materialized in memory. How many megabytes does $D$ occupy in `float32` if `a` and `b` each contain $10{,}000$ elements? What lesson does this teach about the peak memory footprint of broadcasted outer operations?

[Discussions](https://d2l.discourse.group/t/27)

## Data Preprocessing <a id="sec_pandas" name="sec_pandas"></a>

So far, we have been working with synthetic data that arrived in ready-made tensors of whatever shape and data type we asked for. To apply deep learning in the wild, however, we must extract messy data stored in arbitrary file formats and preprocess it into clean numerical tensors. Turning a raw table of records into model-ready tensors involves more statistical judgment than the humble word *preprocessing* suggests.

Consider our running example for this section: a small table of ten residential home sales recording the number of rooms (`NumRooms`), roof material (`RoofType`), floor area in square feet (`Area`), and sale price in dollars (`Price`). Small as it is, this table exhibits the three obstacles that prevent feeding raw tabular data straight into a neural network:

1. **Missing values:** three of the ten homes are missing a room count, and four are missing a roof type.
2. **Categorical text fields:** the roof type is recorded as a word (`Slate` or `Tile`), whereas neural networks compute exclusively with numbers.
3. **Incommensurate scales:** floor area in square feet is roughly $500$ times larger numerically than the room count.

Each obstacle demands a statistical choice: discarding incomplete rows would throw away most of the table, encoding unordered roof types as `0, 1, 2` would invent a false ordering, and leaving square footage unscaled would let it dominate distances and gradients. The [pandas](https://pandas.pydata.org/) library (McKinney, 2010) is Python's standard tool for tabular data; below we walk through the preprocessing pipeline in [Figure: From a file to tensors. `read_csv` loads the text file into a…](#fig_pandas_pipeline), taking a raw CSV file to `float32` feature and target tensors.

![From a file to tensors. `read_csv` loads the text file into a DataFrame with gaps and text columns; imputation, encoding, and scaling make every entry a number; `to_numpy` hands the result to the framework as the tensors `X` and `y`.](img/pandas-pipeline.svg)

<a id="fig_pandas_pipeline" name="fig_pandas_pipeline"></a>

We begin by importing `pandas` under its customary alias `pd`, Python's `os` module for file-path handling, and our deep learning framework (needed at the final step when we convert the cleaned table into tensors).

<a id="pandas-data-preprocessing" name="pandas-data-preprocessing"></a>

```python
import os
import pandas as pd
import torch
```

### Loading and Inspecting <a id="loading-and-inspecting" name="loading-and-inspecting"></a>

#### CSV Files <a id="csv-files" name="csv-files"></a>

*Comma-separated values* (CSV) files store tabular data in plain text, with column headers on the first line and one comma-delimited record per subsequent line. We write our ten-home dataset to `../data/house_tiny.csv`, where empty fields between consecutive commas (such as `,Tile,2100,290000`) denote unrecorded values:

<a id="pandas-reading-the-dataset-1" name="pandas-reading-the-dataset-1"></a>

```python
os.makedirs(os.path.join('..', 'data'), exist_ok=True)
data_file = os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('''NumRooms,RoofType,Area,Price
3,Slate,1500,210000
,Tile,2100,290000
2,,850,127500
4,Slate,1940,258000
,,1200,168000
3,Tile,1650,225000
5,Slate,2600,375000
2,,900,142000
,Tile,1750,240000
4,,2050,295000''')
```

Calling `pd.read_csv` parses the file into a pandas *DataFrame*, a two-dimensional table of named, typed columns with a row index ($0$ through $9$) along the left margin:

<a id="pandas-reading-the-dataset-2" name="pandas-reading-the-dataset-2"></a>

```python
data = pd.read_csv(data_file)
data
```

Notice that `pandas` automatically replaced every empty field (as well as standard tokens like `NA`) with `NaN` (*not a number*), its sentinel for a *missing value*.

#### Data Types and Summaries <a id="data-types-and-summaries" name="data-types-and-summaries"></a>

Before modifying a newly loaded dataset, inspect its row and column counts, non-missing entries, and inferred types with `data.info()`:

<a id="pandas-knowing-your-data-1" name="pandas-knowing-your-data-1"></a>

```python
data.info()
```

Of the $10$ rows, `Area` and `Price` are complete (`int64`), `NumRooms` has $7$ observed entries (`float64`), and `RoofType` has $6$ (`str`, or `object` in older pandas releases). Notice that `NumRooms` counts whole rooms yet was promoted to `float64`: under IEEE 754, `NaN` is a floating-point bit pattern, so standard integer arrays cannot represent missing entries.

For the numerical columns, `data.describe()` reports the count, mean, sample standard deviation (`std`), minimum, quartiles, and maximum across observed entries:

<a id="pandas-knowing-your-data-2" name="pandas-knowing-your-data-2"></a>

```python
data.describe()
```

`NumRooms` ranges from $2$ to $5$ (mean $3.29$), whereas `Area` ranges from $850$ to $2{,}600$ square feet (mean $1{,}654$) and `Price` from $\\$127{,}500$ to $\\$375{,}000$.

#### Separating Inputs and Targets <a id="separating-inputs-and-targets" name="separating-inputs-and-targets"></a>

In supervised learning, we predict a designated *target* (or *label*) column, here `Price`, from the remaining *input* (*feature*) columns (`NumRooms`, `RoofType`, `Area`). Separating features from the target up front prevents subsequent feature transformations from touching or leaking the target. Using $0$-based positional slicing via `.iloc`, `data.iloc[:, :3]` selects the first three columns and `data.iloc[:, 3]` selects the fourth:

<a id="pandas-separating-inputs-and-targets-1" name="pandas-separating-inputs-and-targets-1"></a>

```python
inputs, targets = data.iloc[:, :3], data.iloc[:, 3]
list(inputs.columns), targets.name
```

Positional slicing is compact, but in production pipelines an inserted or reordered CSV column would cause `data.iloc[:, 3]` to grab the wrong target silently; selecting by name (`targets = data['Price']` and `inputs = data.drop(columns='Price')`) avoids this risk (Exercise 1).

### Cleaning and Encoding <a id="cleaning-and-encoding" name="cleaning-and-encoding"></a>

#### Missing Values <a id="missing-values" name="missing-values"></a>

Missing values arise routinely when sensors drop out, survey respondents skip questions, or historical records go unrecorded. Chaining `.isna()` with `.sum()` counts the missing entries in each column (`True` counts as $1$):

<a id="pandas-handling-missing-values-1" name="pandas-handling-missing-values-1"></a>

```python
inputs.isna().sum()
```

Three strategies are standard, each with a distinct statistical trade-off ([Figure: Three treatments of a missing room count, on the first four rows of…](#fig_pandas_missing)):

* **Deletion** discards every row (or column) containing a missing value. It is effortless to implement, but it sacrifices data and biases the surviving sample whenever values are not missing completely at random (for instance, if studio apartments disproportionately omit room counts).
* **Imputation** replaces each `NaN` with an estimate such as the column mean or median, preserving every row at the cost of substituting approximations that reduce the column's apparent spread.
* **Missingness indicators** pair imputation with an extra binary ($0/1$) column recording *whether* each entry was originally missing, allowing the model to exploit informative missingness (for example, if unreported room counts occur mainly on luxury estates) at the cost of one extra feature per imputed column.

![Three treatments of a missing room count, on the first four rows of `NumRooms`. Deletion drops the row. Imputation fills in the mean of the seven observed counts, $23/7 \approx 3.29$. A missingness indicator fills in the same mean and adds a column that records where the gap was.](img/pandas-missing.svg)

<a id="fig_pandas_missing" name="fig_pandas_missing"></a>

On our ten-home table, row deletion (`inputs.dropna()`) leaves very little data:

<a id="pandas-handling-missing-values-2" name="pandas-handling-missing-values-2"></a>

```python
len(inputs.dropna()), len(inputs)
```

Dropping incomplete rows discards $6$ of our $10$ homes ($60\\%$ of the dataset), so we impute instead. Calling `inputs.fillna(inputs.mean(numeric_only=True))` replaces each numerical `NaN` with the mean of that column's observed entries (the median is preferable when outliers skew the mean), while leaving the text column `RoofType` for the categorical step next:

<a id="pandas-handling-missing-values-3" name="pandas-handling-missing-values-3"></a>

```python
inputs = inputs.fillna(inputs.mean(numeric_only=True))
inputs
```

Rows $1$, $4$, and $8$ now hold $23/7 \approx 3.285714$, the average of the seven observed room counts. No physical house has $3.29$ rooms; the imputed mean serves as a neutral statistical placeholder.

#### Categorical Features <a id="categorical-features" name="categorical-features"></a>

Including missing entries as a distinct state, `RoofType` falls into three unordered categories: `Slate`, `Tile`, or `NaN`. Assigning single integer codes such as $\textrm{Slate} = 0$, $\textrm{Tile} = 1$, and $\textrm{missing} = 2$ would force any linear combination of features to treat `Tile` as halfway between `Slate` and an unrecorded roof, imposing an artificial metric and ordering.

*One-hot encoding* (*dummy variable encoding*) avoids this trap by replacing a $k$-category column with $k$ binary ($0/1$) indicator columns, setting the active category's entry to $1.0$ and the other $k - 1$ entries to $0.0$. In `pandas`, `pd.get_dummies` encodes all string/categorical columns while leaving numerical columns intact; `dummy_na=True` adds an explicit `RoofType_nan` missingness indicator, and `dtype=float` stores $0.0/1.0$ floats rather than Booleans:

<a id="pandas-encoding-categorical-features-1" name="pandas-encoding-categorical-features-1"></a>

```python
inputs = pd.get_dummies(inputs, dummy_na=True, dtype=float)
inputs
```

In every row, `RoofType_Slate`, `RoofType_Tile`, and `RoofType_nan` sum to $1.0$ (making one column redundant alongside an intercept bias; likewise, a two-state column with no missing values needs only one $0/1$ indicator). One-hot encoding suits modest category counts, whereas columns with tens of thousands of categories (such as postal codes, user IDs, or vocabulary words) are mapped instead to compact learnable *embeddings* ([Section 8.4](13_chapter_recurrent-neural-networks.md#sec_rnn)).

### Scaling and Converting <a id="scaling-and-converting" name="scaling-and-converting"></a>

#### Standardization <a id="standardization" name="standardization"></a>

Although every column in `inputs` is now numerical, `NumRooms` and `Area` live on incompatible measurement scales: in raw units, a difference of $2$ rooms is numerically smaller than $3$ square feet. Unscaled square footage would dominate Euclidean distances and weight penalties, and as we will see in [Section 2.3](07_chapter_linear-regression-01-linear-regression.md#sec_linear_scratch) and [Chapter 9](15_chapter_optimization.md#chap_optimization), multi-order scale gaps stretch the loss surface into narrow valleys that slow gradient descent.

*Standardization* (*z-score normalization*) puts continuous features on a common scale by mapping each entry $x$ to

$$\frac{x - \mu}{\sigma},$$

where $\mu$ is the column's sample mean and $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ is its sample standard deviation (Bessel's $n - 1$ denominator is derived in [Section 1.6](06_chapter_preliminaries-02-calculus.md#sec_prob)). Every standardized column has mean $0$ and standard deviation $1$, measuring observations in unitless standard deviations regardless of whether area was recorded in square feet or square meters. Because our one-hot indicators already lie in $\\{0, 1\\}$, we standardize only `['NumRooms', 'Area']`:

<a id="pandas-numerical-features-1" name="pandas-numerical-features-1"></a>

```python
numerical = ['NumRooms', 'Area']
mu, sigma = inputs[numerical].mean(), inputs[numerical].std()
inputs[numerical] = (inputs[numerical] - mu) / sigma
inputs
```

Row $6$ ($5$ rooms, $2{,}600$ square feet) now reads $(1.89, 1.70)$, about $1.7$ to $1.9$ standard deviations above average on both dimensions, while the three mean-imputed room counts in rows $1$, $4$, and $8$ sit at $0.0$. Notice the side effect shown in [Figure: The room counts before and after mean imputation](#fig_pandas_imputation_spread): placing three imputed rows at $\mu$ adds zero to the numerator of $\sigma$ while raising $n$ from $7$ to $10$, shrinking the room-count standard deviation from $1.11$ to $0.91$ and inflating the observed $z$-scores (from $1.54$ to $1.89$ on row $6$).

![The room counts before and after mean imputation. The three imputed counts (orange) all land on the mean $\mu$ of the seven observed ones, so the column is less spread out than the data it came from: its standard deviation falls from $1.11$ to $0.91$.](img/pandas-imputation-spread.svg)

<a id="fig_pandas_imputation_spread" name="fig_pandas_imputation_spread"></a>

One methodological rule is paramount whenever a dataset is split into a *training set* and a *test set*: **all preprocessing statistics, including imputation means or medians, category vocabularies, and standardization $(\mu, \sigma)$, must be fitted exclusively on the training set** and applied unchanged to the test set ([Figure: The order of fitting and splitting](#fig_pandas_leakage)). Fitting statistics on the combined dataset leaks information from the held-out test split into training (*data leakage*) and inflates test scores; we enforce this rule on a full real-estate benchmark in [Section 4.7](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_kaggle_house) (see also Exercise 4).

![The order of fitting and splitting. (a) Statistics fitted on all rows have already seen the test set, so the test score comes out too optimistic. (b) Statistics fitted on the training split alone are applied unchanged to both splits, and the test set stays unseen.](img/pandas-leakage-split.svg)

<a id="fig_pandas_leakage" name="fig_pandas_leakage"></a>

#### Conversion to Tensors <a id="conversion-to-tensors" name="conversion-to-tensors"></a>

Finally, `.to_numpy(dtype='float32')` extracts the cleaned columns as contiguous 32-bit floating-point NumPy arrays (downcasting from pandas' default `float64`), ready for our framework's tensor constructor ([Section 1.1](#sec_ndarray)):

<a id="pandas-conversion-to-tensor-format" name="pandas-conversion-to-tensor-format"></a>

```python
X = torch.tensor(inputs.to_numpy(dtype='float32'))
y = torch.tensor(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

The feature matrix `X` has shape `(10, 5)` ($10$ homes by $2$ standardized numerical features plus $3$ roof-type indicators) and the target vector `y` has shape `(10,)`, both in `float32`. Production pipelines often join multiple relational tables and screen for corrupted records or sentinel codes (such as `-9999` for an unknown coordinate) before reaching this stage; once assembled into a design matrix $\mathbf{X}$, data flow into the linear-algebraic operations of the next section.

### Summary <a id="summary-2" name="summary-2"></a>

Real-world tabular datasets almost always arrive with missing values, categorical text fields, and numerical columns measured on wildly different scales, whereas neural networks require clean `float32` tensors. Using `pandas`, we load CSV files into a DataFrame with `read_csv`, inspect column types, missing-value counts, and value distributions with `info()` and `describe()`, and separate the target column from the input features right at the outset. Missing values can be handled via deletion, imputation (such as filling numerical gaps with the training-set mean or median), or missingness indicator columns. Unordered categorical columns are converted into binary ($0/1$) indicator columns via one-hot encoding (`get_dummies`) to avoid fabricating a numerical order, and continuous numerical columns are standardized to zero mean and unit variance ($x \mapsto (x - \mu)/\sigma$) using statistics computed solely on the training split. Finally, `.to_numpy(dtype='float32')` bridges the cleaned DataFrame directly to deep learning framework tensors.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. [code] **Selecting columns by name versus position.** In this section, we split `data` into features and targets by integer position using `data.iloc[:, :3]` and `data.iloc[:, 3]`. Suppose an updated version of `house_tiny.csv` inserts a new column `YearBuilt` between `Area` and `Price`.
    1. What will the positional split `data.iloc[:, :3]` and `data.iloc[:, 3]` place into `inputs` and `targets` on the updated file? Will any subsequent line of code in this section raise an exception, or will the pipeline train a model to predict the wrong target silently?
    1. Rewrite the feature/target split using column names (for example, via `data['Price']` and `data.drop(...)`) so that `targets` always extracts `Price` and `inputs` retains all other columns, regardless of column order or newly added features. Consult the pandas user guide on [indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html) for details.

1. [code] **Comparing imputation strategies.** Impute the missing entries in `NumRooms` under three different schemes: (i) mean imputation, (ii) median imputation, and (iii) mean imputation augmented with a binary `NumRooms_isna` indicator column.
    1. For both mean imputation and median imputation, compute the sample mean and sample standard deviation of the filled `NumRooms` column, compare them against the mean and standard deviation of the $7$ originally observed values, and explain why the standard deviation changes in the direction it does.
    1. Suppose that in a larger real-estate dataset, `NumRooms` goes unreported primarily for luxury mansions. What room count does a model see for those mansions under mean imputation alone? Explain how a linear model (which predicts price as a weighted sum of the input columns plus a bias) can use the extra `NumRooms_isna` indicator column to compensate for that systematic understatement.
    1. State clearly what statistical assumption each of the three treatments (deletion, mean imputation alone, and imputation with an indicator) makes about the mechanism causing values to go missing.

    *Adapted from Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercise 2.*

1. **High-cardinality categorical features.** One-hot encoding expands a categorical column with $k$ distinct categories into $k$ binary columns (or $k + 1$ with `dummy_na=True`).
    1. Suppose a table of $n = 10^6$ homes contains a `ZipCode` column with $k = 10^4$ distinct postal codes and no missing values. Calculate how many gigabytes the resulting one-hot encoded matrix occupies if stored densely in 64-bit floating point (`float64`), and state what fraction of its entries are nonzero.
    1. Suppose the table also includes a `ListingID` column containing a unique identifier string for every single row. Compare three possible ways of handling `ListingID`: (i) one-hot encoding, (ii) mapping each ID to a learnable embedding vector, and (iii) dropping the column entirely. Under each treatment, what can a model learn from `ListingID` that generalizes to a newly listed house whose `ListingID` never appeared in the training set? Which treatment should you choose?

    *Adapted from Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), Exercise 3.*

1. [code] **Quantifying data leakage.** In the main text, we imputed missing `NumRooms` entries and standardized `NumRooms` and `Area` using the sample mean and standard deviation computed across all $10$ rows. Now partition `data` into a training set consisting of the first $8$ rows (`data.iloc[:8]`) and a test set consisting of the final $2$ rows (`data.iloc[8:]`).
    1. Re-run the preprocessing pipeline so that the imputation mean and the standardization parameters ($\mu$ and $\sigma$) are computed *exclusively on the $8$ training rows*, and then use those training parameters unchanged to impute and standardize both the training split and the test split. Compare the resulting standardized test rows against the values obtained when $\mu$ and $\sigma$ were computed from all $10$ rows.
    1. Explain precisely what information about the held-out test homes leaked into the training features under the whole-table recipe.
    1. Suppose a categorical or numerical feature happens to take a constant value across all training rows (so its training standard deviation is $\sigma = 0$), but varies on the test rows. What does the training-only standardization formula $(x - \mu)/\sigma$ produce on the training and test splits, and how should a robust preprocessing pipeline handle zero-variance features?

[Discussions](https://d2l.discourse.group/t/29)

## Linear Algebra <a id="sec_linear-algebra" name="sec_linear-algebra"></a>

Dividing an image minibatch by $255$ rescales each pixel in isolation, whereas a predictive model must combine hundreds or thousands of input features into a decision. *Linear algebra* is the mathematical language of such weighted combinations, allowing us to express the forward pass of an entire layer across a minibatch in one compact equation and read off its output shape and floating-point cost ahead of time.

Consider a linear image classifier sorting $28 \times 28$ grayscale clothing images ([Chapter 3](08_chapter_linear-classification.md#chap_classification)) into $10$ categories. Flattening each photograph yields $28 \times 28 = 784$ pixels. Stacking a minibatch of $256$ flattened images as the rows of a data matrix $\mathbf{X} \in \mathbb{R}^{256 \times 784}$, arranging the $784$ weights for each of the $10$ categories as the columns of $\mathbf{W} \in \mathbb{R}^{784 \times 10}$, and collecting the $10$ category offsets into $\mathbf{b} \in \mathbb{R}^{10}$ ($7{,}850$ parameters in all), all $256 \times 10 = 2{,}560$ category scores across the minibatch are given by

$$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b},$$

where $\mathbf{b}$ is added to every row via broadcasting ([Figure: The scores of a linear classifier for a minibatch of 256 images and…](#fig_la_matmul)).

![The scores of a linear classifier for a minibatch of 256 images and 10 categories. Row $i$ of $\mathbf{X}$ holds image $i$, column $j$ of $\mathbf{W}$ holds the weights of category $j$, and the two meet in the score $o_{ij}$.](img/linear-algebra-matmul.svg)

<a id="fig_la_matmul" name="fig_la_matmul"></a>

In this section, we build up to $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ starting from scalars, vectors, matrices, and tensors, through reductions, dot products, and matrix products, and conclude with *norms* and *eigenvalues* (notational conventions are summarized in [Notation](03_chapter_notation.md#chap_notation)).

<a id="linear-algebra" name="linear-algebra"></a>

```python
import torch
```

### Scalars, Vectors, Matrices, and Tensors <a id="scalars-vectors-matrices-and-tensors" name="scalars-vectors-matrices-and-tensors"></a>

We already created and reshaped $0^\textrm{th}$-, $1^\textrm{st}$-, $2^\textrm{nd}$-, and $4^\textrm{th}$-order arrays in [Section 1.1](#sec_ndarray); here we pair each order (`ndim` in code) with its standard mathematical name and notation.

#### Scalars <a id="scalars" name="scalars"></a>

Single numbers are called *scalars*, denoted by ordinary lowercase italic letters ($x, y, z$). Writing $x \in \mathbb{R}$ states that $x$ is a real number. In code, a scalar is a $0^\textrm{th}$-order tensor with empty shape `()`:

<a id="linear-algebra-scalars" name="linear-algebra-scalars"></a>

```python
x = torch.tensor(3.0)
x, x.shape
```

#### Vectors <a id="vectors" name="vectors"></a>

A *vector* is a fixed-length 1D array of scalars (its *elements* or *components*), denoted by bold lowercase letters ($\mathbf{x}, \mathbf{y}, \mathbf{w}$). We write $\mathbf{x} \in \mathbb{R}^n$ for an $n$-dimensional real vector, treated by default as a *column vector*:

$$\mathbf{x} =\begin{bmatrix}x_{1} \\\\ \vdots \\\\ x_{n}\end{bmatrix},$$

<p align="right">(1.3.1)</p>

<a id="eq_vec_def" name="eq_vec_def"></a>

or written inline as $\mathbf{x} = (x_1, \ldots, x_n)$. In code, a vector is a $1^\textrm{st}$-order tensor:

<a id="linear-algebra-vectors-1" name="linear-algebra-vectors-1"></a>

```python
x = torch.arange(3, dtype=torch.float32)
x
```

Whereas mathematical notation uses 1-based indexing ($x_1, \ldots, x_n$), Python uses 0-based indexing, so the third component $x_3$ is accessed via `x[2]`:

<a id="linear-algebra-vectors-2" name="linear-algebra-vectors-2"></a>

```python
x[2]
```

A vector's *dimensionality* $n$ (its number of components) is returned by Python's built-in `len(x)` or as the sole entry in its 1-tuple shape `x.shape`:

<a id="linear-algebra-vectors-4" name="linear-algebra-vectors-4"></a>

```python
len(x), x.shape
```

To prevent confusion when "dimension" is used informally, we reserve *order* (`ndim`) for the number of axes of a tensor and *dimensionality* for the number of components of a vector.

#### Matrices <a id="matrices" name="matrices"></a>

*Matrices* are $2^\textrm{nd}$-order tensors, denoted by bold uppercase letters ($\mathbf{A}, \mathbf{X}, \mathbf{W}$). Writing $\mathbf{A} \in \mathbb{R}^{m \times n}$ indicates $m$ rows and $n$ columns (when $m = n$, $\mathbf{A}$ is *square*), with entry $a_{ij}$ in row $i$ and column $j$:

$$\mathbf{A}=\begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\\\ a_{21} & a_{22} & \cdots & a_{2n} \\\\ \vdots & \vdots & \ddots & \vdots \\\\ a_{m1} & a_{m2} & \cdots & a_{mn} \\\\ \end{bmatrix}.$$

<p align="right">(1.3.2)</p>

<a id="eq_matrix_def" name="eq_matrix_def"></a>

Tabular and flattened minibatch matrices $\mathbf{X} \in \mathbb{R}^{n \times d}$ store one example per row and one feature per column. Below, we construct a $2 \times 3$ matrix `A`:

<a id="linear-algebra-matrices-1" name="linear-algebra-matrices-1"></a>

```python
A = torch.arange(6, dtype=torch.float32).reshape(2, 3)
A
```

Exchanging a matrix's rows and columns yields its *transpose* $\mathbf{A}^\top \in \mathbb{R}^{n \times m}$, with $[\mathbf{A}^\top]_{ij} = a_{ji}$, accessed in code via `.T`:

<a id="linear-algebra-matrices-2" name="linear-algebra-matrices-2"></a>

```python
A.T
```

A square matrix is *symmetric* if $\mathbf{S} = \mathbf{S}^\top$ ($s_{ij} = s_{ji}$ for all $i, j$):

<a id="linear-algebra-matrices-3" name="linear-algebra-matrices-3"></a>

```python
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

#### Higher-Order Tensors <a id="higher-order-tensors" name="higher-order-tensors"></a>

Tensors with three or more axes are denoted by sans-serif uppercase letters ($\mathsf{X}, \mathsf{Y}, \mathsf{Z}$). Below, we generate a synthetic 4D image minibatch `images` of shape $(256, 1, 28, 28)$ with entries in $[0, 1]$ and flatten each image to form the 2D matrix $\mathbf{X} \in \mathbb{R}^{256 \times 784}$:

<a id="linear-algebra-tensors" name="linear-algebra-tensors"></a>

```python
images = torch.rand(256, 1, 28, 28)
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

### Elementwise Operations and Reductions <a id="elementwise-operations-and-reductions" name="elementwise-operations-and-reductions"></a>

#### Elementwise Operations and the Hadamard Product <a id="elementwise-operations-and-the-hadamard-product" name="elementwise-operations-and-the-hadamard-product"></a>

The elementwise product of two identically shaped matrices $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$ is their *Hadamard product* $\mathbf{A} \odot \mathbf{B}$, with entries $[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$, computed in code with `*`:

<a id="linear-algebra-basic-properties-of-tensor-arithmetic-1" name="linear-algebra-basic-properties-of-tensor-arithmetic-1"></a>

```python
A * A
```

#### Reductions Along Axes <a id="subsec_lin-alg-reduction" name="subsec_lin-alg-reduction"></a>

Passing `axis=0` to `.sum()` sums over rows to produce a vector of column sums ($\sum_{i=1}^m a_{ij}$), whereas `axis=1` sums over columns to produce a vector of row sums ($\sum_{j=1}^n a_{ij}$); omitting `axis` sums all entries ([Figure: Reductions of a $2 \times 3$ matrix](#fig_la_reduce)):

![Reductions of a $2 \times 3$ matrix. Summing over axis 0 leaves one sum per column, and summing over axis 1 leaves one sum per row; the reduced axis disappears from the shape. With `keepdims=True`, the row sums keep the shape $(2, 1)$, so broadcasting stretches them across the three columns and the division `A / sum_A` scales every row to sum to 1.](img/linear-algebra-reduce-axes.svg)

<a id="fig_la_reduce" name="fig_la_reduce"></a>

<a id="linear-algebra-reduction-2" name="linear-algebra-reduction-2"></a>

```python
A.sum(), A.sum(axis=0), A.sum(axis=1)
```

#### Keeping the Reduced Axis for Broadcasting <a id="subsec_lin-alg-non-reduction" name="subsec_lin-alg-non-reduction"></a>

To normalize each row of `A` (shape `(2, 3)`) by its row sum, `A.sum(axis=1)` (shape `(2,)`) cannot broadcast against `(2, 3)` because trailing dimensions $2$ and $3$ clash. Passing `keepdims=True` retains the reduced axis with length $1$ so `sum_A` has shape `(2, 1)`:

<a id="linear-algebra-non-reduction-sum-1" name="linear-algebra-non-reduction-sum-1"></a>

```python
sum_A = A.sum(axis=1, keepdims=True)
sum_A, sum_A.shape
```

PyTorch accepts both `dim`/`keepdim` and the NumPy aliases `axis`/`keepdims`.

Because `sum_A` has shape `(2, 1)`, dividing `A / sum_A` broadcasts each row sum across all three columns so that every row of the resulting $2 \times 3$ matrix sums to $1$:

<a id="linear-algebra-non-reduction-sum-2" name="linear-algebra-non-reduction-sum-2"></a>

```python
A / sum_A
```

On our $256 \times 784$ minibatch $\mathbf{X}$, subtracting per-pixel column means (`axis=0`, shape `(784,)`) broadcasts directly, whereas subtracting per-image row means (`axis=1`) requires `keepdims=True` (shape `(256, 1)`):

<a id="linear-algebra-keeping-reduced-axes-1" name="linear-algebra-keeping-reduced-axes-1"></a>

```python
col_means = X.mean(axis=0)
row_means = X.mean(axis=1, keepdims=True)
col_means.shape, row_means.shape, (X - row_means).shape
```

Beware: if $\mathbf{X}$ happens to be square ($784 \times 784$), omitting `keepdims=True` in `X - X.mean(axis=1)` raises no error and silently subtracts image $j$'s mean from column $j$ of every image (Exercise [Predicting reduction and broadcasting shapes](#ex_linear-algebra-shape-prediction)).

### Products <a id="products" name="products"></a>

#### Dot Products <a id="dot-products" name="dot-products"></a>

Given two vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, their *dot product* (or *inner product*) $\mathbf{x}^\top \mathbf{y}$ (also written $\langle \mathbf{x}, \mathbf{y} \rangle$) sums the products of corresponding entries:

$$\mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i.$$

In code, we compute the dot product of two 1D vectors `x` and `y` directly with the framework's `dot` function:

<a id="linear-algebra-dot-products-1" name="linear-algebra-dot-products-1"></a>

```python
y = torch.ones(3)
x, y, torch.dot(x, y)
```

Equivalently, we can multiply `x * y` elementwise and sum the resulting products with `sum` (returning $\sum_i x_i = 0 + 1 + 2 = 3$ when $\mathbf{y} = \mathbf{1}$):

<a id="linear-algebra-dot-products-2" name="linear-algebra-dot-products-2"></a>

```python
torch.sum(x * y)
```

#### Matrix--Vector Products <a id="matrix-vector-products" name="matrix-vector-products"></a>

Partitioning $\mathbf{A} \in \mathbb{R}^{m \times n}$ into its $m$ row vectors $\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$, the *matrix--vector product* $\mathbf{A}\mathbf{x}$ with $\mathbf{x} \in \mathbb{R}^n$ is the $m$-vector of row dot products ([Figure: The matrix--vector product $\mathbf{A}\mathbf{x}$ takes one dot…](#fig_la_matvec)):

$$
\mathbf{A}\mathbf{x}
= \begin{bmatrix}
\mathbf{a}^\top_{1} \\
\vdots \\
\mathbf{a}^\top_m \\
\end{bmatrix}\mathbf{x}
= \begin{bmatrix}
 \mathbf{a}^\top_{1} \mathbf{x}  \\
\vdots\\
 \mathbf{a}^\top_{m} \mathbf{x}\\
\end{bmatrix} \in \mathbb{R}^m.
$$

![The matrix--vector product $\mathbf{A}\mathbf{x}$ takes one dot product per row of $\mathbf{A}$, so a $2\times3$ matrix maps a vector of length 3 to a vector of length 2. The first row gives $0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$.](img/linear-algebra-matvec.svg)

<a id="fig_la_matvec" name="fig_la_matvec"></a>

In Python, the infix operator `@` computes both matrix--vector and matrix--matrix products:

<a id="linear-algebra-matrix-vector-products" name="linear-algebra-matrix-vector-products"></a>

```python
A.shape, x.shape, A @ x
```

Viewed column by column, $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$ is a linear combination of the columns of $\mathbf{A}$, where the $j^\textrm{th}$ column $\mathbf{A}\mathbf{e}_j$ is the image of the $j^\textrm{th}$ standard basis vector $\mathbf{e}_j$. In $\mathbb{R}^2$, a $2 \times 2$ matrix maps the unit square spanned by $\mathbf{e}_1, \mathbf{e}_2$ onto the parallelogram spanned by its columns ([Figure: A $2 \times 2$ matrix maps the unit square (dashed) to the…](#fig_la_maps)).

![A $2 \times 2$ matrix maps the unit square (dashed) to the parallelogram spanned by its columns $\mathbf{A}\mathbf{e}_1$ and $\mathbf{A}\mathbf{e}_2$. From left to right: a rotation by $90^\circ$, a scaling by 2 along $\mathbf{e}_1$ and by $1/2$ along $\mathbf{e}_2$, and a shear.](img/mdl-prelim-linear-maps.svg)

<a id="fig_la_maps" name="fig_la_maps"></a>

#### Matrix--Matrix Products <a id="matrix-matrix-products" name="matrix-matrix-products"></a>

Given $\mathbf{A} \in \mathbb{R}^{m \times k}$ and $\mathbf{B} \in \mathbb{R}^{k \times n}$, their matrix product $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$ has $(i, j)$ entry equal to the dot product of row $i$ of $\mathbf{A}$ with column $j$ of $\mathbf{B}$:

$$c_{ij} = \sum_{l=1}^{k} a_{il}\\, b_{lj}.$$

<p align="right">(1.3.3)</p>

<a id="eq_matmul" name="eq_matmul"></a>

<a id="linear-algebra-matrix-matrix-multiplication" name="linear-algebra-matrix-matrix-multiplication"></a>

```python
B = torch.ones(3, 4)
A @ B
```

We can now evaluate our 10-class linear classifier $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ on the $256 \times 784$ minibatch `X` and pick each image's highest-scoring category via `argmax` along axis $1$:

<a id="linear-algebra-matrix-matrix-products-1" name="linear-algebra-matrix-matrix-products-1"></a>

```python
W = 0.01 * torch.randn(784, 10)  # Column j: category j
b = torch.zeros(10)              # Entry j: category j
O = X @ W + b                    # Row i: image i
O.shape, O.argmax(dim=1).shape
```

Multiplying an $m \times k$ matrix by a $k \times n$ matrix computes $mn$ dot products of length $k$, costing $\approx 2mkn$ FLOPs ($2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$ FLOPs for `X @ W`, or $2n^3$ FLOPs against only $3n^2$ memory entries for two $n \times n$ matrices; see [Chapter 13](19_chapter_computational-performance.md#chap_performance)). Two special square matrices recur throughout linear algebra: the *identity matrix* $\mathbf{I} \in \mathbb{R}^{n \times n}$ ($1$s on the main diagonal and $0$s elsewhere), which leaves every vector unchanged ($\mathbf{I}\mathbf{x} = \mathbf{x}$), and the *inverse* $\mathbf{A}^{-1}$ of an invertible matrix $\mathbf{A}$, defined by $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$ ([Inverses](30_chapter_mdl-linear-algebra-02-vectors-angles-and-projections.md#subsec_mdl-inverses)).

Later models multiply a whole stack of matrices at once, one for each example in the minibatch. The `@` operator does this without a loop: on tensors with more than two axes it multiplies along the last two and broadcasts over the leading ones ([Broadcasting](#subsec_broadcasting)). Where `@` does not fit, `einsum` lets us write the sum in [Eq. 1.3.3](#eq_matmul) out index by index. The string `'bil,lj->bij'` names the axes of each factor and of the result, and an index that is missing from the result, here `l`, is summed over. We stack three multiples of `A` and multiply them all by `B`:

<a id="linear-algebra-matrix-matrix-products-2" name="linear-algebra-matrix-matrix-products-2"></a>

```python
As = torch.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                           # B is broadcast across the batch
C.shape, (torch.einsum('bil,lj->bij', As, B) == C).all()
```

The result holds three $2 \times 4$ products, one per matrix in the stack, and `einsum` agrees with `@` in every entry.

### Norms <a id="subsec_lin-algebra-norms" name="subsec_lin-algebra-norms"></a>

*Norms* measure the magnitude of a vector or matrix, serving in machine learning both as *loss functions* (measuring prediction error $\hat{\mathbf{y}} - \mathbf{y}$) and as *regularization penalties* (constraining weight magnitude).

#### Euclidean Length and Angle <a id="euclidean-length-and-angle" name="euclidean-length-and-angle"></a>

The *$\ell_2$ norm* (or *Euclidean norm*) of $\mathbf{x} \in \mathbb{R}^n$ is

$$\\|\mathbf{x}\\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}} = \sqrt{\sum_{i=1}^n x_i^2},$$

often abbreviated $\\|\mathbf{x}\\|$. For two planar vectors $\mathbf{x}, \mathbf{y}$ separated by angle $\theta$, equating the law of cosines $\\|\mathbf{x} - \mathbf{y}\\|^2 = \\|\mathbf{x}\\|^2 + \\|\mathbf{y}\\|^2 - 2\\|\mathbf{x}\\|\\|\mathbf{y}\\|\cos\theta$ with the bilinear expansion $(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \\|\mathbf{x}\\|^2 - 2\mathbf{x}^\top\mathbf{y} + \\|\mathbf{y}\\|^2$ yields ([Figure: The dot product…](#fig_la_dot))

$$\mathbf{x}^\top \mathbf{y} = \\|\mathbf{x}\\| \\|\mathbf{y}\\| \cos\theta.$$

<p align="right">(1.3.4)</p>

<a id="eq_dot_cos" name="eq_dot_cos"></a>

In arbitrary dimension $d$, we read [Eq. 1.3.4](#eq_dot_cos) in reverse to define the *cosine similarity* between nonzero vectors:

$$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\\|\mathbf{x}\\| \\|\mathbf{y}\\|},$$

<p align="right">(1.3.5)</p>

<a id="eq_cos_sim" name="eq_cos_sim"></a>

which depends only on direction and ranges from $+1$ (aligned) through $0$ (orthogonal) to $-1$ (opposed) ([Figure: Two unit vectors at angle $\theta$: their dot product equals…](#fig_la_cosine)).

![The dot product $\mathbf{x}^\top\mathbf{y} = \\|\mathbf{x}\\|\\|\mathbf{y}\\|\cos\theta$ is the length of $\mathbf{x}$ times the signed length $\\|\mathbf{y}\\|\cos\theta$ of the projection of $\mathbf{y}$ onto the line through $\mathbf{x}$.](img/linear-algebra-dot.svg)

<a id="fig_la_dot" name="fig_la_dot"></a>

![Two unit vectors at angle $\theta$: their dot product equals $\cos\theta$, ranging from $1$ (aligned) through $0$ (perpendicular) to $-1$ (opposed).](img/mdl-prelim-cosine.svg)

<a id="fig_la_cosine" name="fig_la_cosine"></a>

The *Cauchy--Schwarz inequality* guarantees that $|\mathbf{x}^\top\mathbf{y}| \leq \\|\mathbf{x}\\|\\|\mathbf{y}\\|$ (so $\cos\theta \in [-1, 1]$): for unit vectors $\mathbf{u} = \mathbf{x}/\\|\mathbf{x}\\|$ and $\mathbf{v} = \mathbf{y}/\\|\mathbf{y}\\|$, expanding $0 \leq \\|\mathbf{u} \mp \mathbf{v}\\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$ gives $|\mathbf{u}^\top\mathbf{v}| \leq 1$.

<a id="linear-algebra-dot-products-3" name="linear-algebra-dot-products-3"></a>

```python
def cosine(x, y):
    return torch.dot(x, y) / (torch.linalg.vector_norm(x) *
                              torch.linalg.vector_norm(y))

x, y = torch.tensor([1.0, 1, 1, 1]), torch.tensor([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), torch.acos(cosine(x, y))
```

#### The $\ell_1$, $\ell_p$, and Frobenius Norms <a id="the-1-p-and-frobenius-norms" name="the-1-p-and-frobenius-norms"></a>

The *$\ell_1$ norm* (or *Manhattan distance*) sums the absolute values of the components ([Figure: The $\ell_2$ norm of $\mathbf{x}$ is the length of the straight path…](#fig_la_norms)):

$$\\|\mathbf{x}\\|_1 = \sum_{i=1}^n |x_i|.$$

![The $\ell_2$ norm of $\mathbf{x}$ is the length of the straight path to $\mathbf{x}$; the $\ell_1$ norm is the length of the path along the grid.](img/linear-algebra-norms.svg)

<a id="fig_la_norms" name="fig_la_norms"></a>

<a id="linear-algebra-norms-2" name="linear-algebra-norms-2"></a>

```python
x = torch.tensor([3.0, -4.0])
torch.linalg.vector_norm(x), torch.abs(x).sum()
```

Because $\ell_2$ squares components while $\ell_1$ does not, $\ell_1$ loss is more robust to large outlier errors, and $\ell_1$ weight penalties drive weights to exact zero (sparsity). Both belong to the family of *$\ell_p$ norms* $\\|\mathbf{x}\\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$ ($p \geq 1$), with $\\|\mathbf{x}\\|_\infty = \max_i |x_i|$ as $p \to \infty$. Any valid norm satisfies (i) absolute homogeneity $\\|\alpha\mathbf{x}\\| = |\alpha|\\|\mathbf{x}\\|$, (ii) the triangle inequality $\\|\mathbf{x} + \mathbf{y}\\| \leq \\|\mathbf{x}\\| + \\|\mathbf{y}\\|$, and (iii) positive definiteness ($\\|\mathbf{x}\\| \gt  0$ for $\mathbf{x} \neq \mathbf{0}$).

For an $m \times n$ matrix $\mathbf{A}$, the *Frobenius norm* computes the $\ell_2$ norm of its $mn$ entries:

$$\\|\mathbf{A}\\|_\textrm{F} = \sqrt{\sum_{i=1}^m \sum_{j=1}^n a_{ij}^2}.$$

<a id="linear-algebra-norms-3" name="linear-algebra-norms-3"></a>

```python
torch.linalg.matrix_norm(torch.ones(4, 9))
```

PyTorch separates `torch.linalg.vector_norm` from `torch.linalg.matrix_norm`; the latter treats a 3D tensor as a batch of 2D matrices.

### Eigenvectors and Eigenvalues <a id="subsec_lin-alg-eigenvalues" name="subsec_lin-alg-eigenvalues"></a>

What happens when a 50-layer network multiplies an input vector $\mathbf{x}$ by matrices repeatedly? A nonzero vector $\mathbf{v} \neq \mathbf{0}$ is an *eigenvector* of $\mathbf{A} \in \mathbb{R}^{n \times n}$ with scalar *eigenvalue* $\lambda$ if multiplying by $\mathbf{A}$ simply scales $\mathbf{v}$ without rotating it:

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \quad \Longrightarrow \quad \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}.$$

For our symmetric matrix $\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\\\ 1 & 2 \end{smallmatrix}\right]$, $(1, 1)$ is an eigenvector with $\lambda = 3$ and $(-1, 1)$ is an eigenvector with $\lambda = 1$ ([Figure: Left: $\mathbf{S}$ maps the unit circle (dashed) to an ellipse whose…](#fig_la_eigen)).

![Left: $\mathbf{S}$ maps the unit circle (dashed) to an ellipse whose axes are its eigenvectors, stretched by $\lambda = 3$ and $\lambda = 1$, while $\mathbf{e}_1$ is turned to $\mathbf{S}\mathbf{e}_1 = (2, 1)$. Right: the directions of $\mathbf{S}^k\mathbf{e}_1$ for $k = 0, \ldots, 4$ approach the eigenvector $(1, 1)$ of the largest eigenvalue.](img/mdl-prelim-eigen.svg)

<a id="fig_la_eigen" name="fig_la_eigen"></a>

We compute eigenvalues and unit eigenvectors of a real symmetric matrix using `linalg.eigh`:

<a id="linear-algebra-eigenvalues-1" name="linear-algebra-eigenvalues-1"></a>

```python
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = torch.linalg.eigh(S)
eigenvalues, eigenvectors
```

By the *spectral theorem* ([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)), every real symmetric $n \times n$ matrix $\mathbf{A}$ has $n$ real eigenvalues and a complete orthonormal basis of eigenvectors $\mathbf{v}_1, \ldots, \mathbf{v}_n$. Expanding any vector $\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$ (with $c_i = \mathbf{v}_i^\top \mathbf{x}$) gives

$$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i.$$

<p align="right">(1.3.6)</p>

<a id="eq_matrix_power" name="eq_matrix_power"></a>

As $k$ grows, the term with the largest $|\lambda_i|$ dominates: $\mathbf{A}^k\mathbf{x}$ aligns with the dominant eigenvector and grows by $\max_i |\lambda_i|$ per step (*power iteration*). For a symmetric matrix this growth rate is also the largest factor by which the matrix can stretch any vector, its *spectral norm* $\\|\mathbf{A}\\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \\|\mathbf{A}\mathbf{x}\\|/\\|\mathbf{x}\\|$.

<a id="linear-algebra-eigenvalues-2" name="linear-algebra-eigenvalues-2"></a>

```python
norm = torch.linalg.vector_norm
v = torch.tensor([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = norm(v) / norm(v_prev)
growth, v / norm(v)
```

Returning to our 50-layer thought experiment: for $\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\\\ 0.1 & 1 \end{smallmatrix}\right]$, whose eigenvalues $\lambda_1 = 1.1$ and $\lambda_2 = 0.9$ differ from $1$ by just $10\\%$, multiplying its two unit eigenvectors by $\mathbf{M}$ $50$ times amplifies the first by $1.1^{50} \approx 117.4$ and shrinks the second to $0.9^{50} \approx 0.0052$:

<a id="linear-algebra-powers-of-a-matrix-1" name="linear-algebra-powers-of-a-matrix-1"></a>

```python
M = torch.tensor([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
torch.linalg.vector_norm(V, dim=0)
```

The weight matrices of a network are not symmetric, and most are not even square. Do eigenvalues still tell us how far such a matrix stretches a vector? They do not. Both eigenvalues of $\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\\\ 0 & 0 \end{smallmatrix}\right]$ are $0$, and $\mathbf{A}^2 = \mathbf{0}$, yet $\mathbf{A}$ maps $\mathbf{e}_2$ to $2\mathbf{e}_1$ and so doubles its length. Since $\\|\mathbf{A}\mathbf{x}\\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$, stretching is governed by the symmetric matrix $\mathbf{A}^\top\mathbf{A}$. The square roots of its eigenvalues, $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, are the *singular values* of $\mathbf{A}$, and they exist for every matrix, square or not. We compute them for $\mathbf{S}$ and for $\mathbf{A}$:

<a id="linear-algebra-eigenvectors-and-eigenvalues-1" name="linear-algebra-eigenvectors-and-eigenvalues-1"></a>

```python
A = torch.tensor([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = torch.linalg.svdvals
(svdvals(S), svdvals(A), torch.linalg.eigvalsh(A.T @ A).sqrt(),
 torch.linalg.matrix_rank(A))
```

For the symmetric $\mathbf{S}$ the singular values are $3$ and $1$ (up to rounding), the magnitudes of its eigenvalues: for a symmetric matrix the two notions agree. For $\mathbf{A}$ they are $2$ and $0$, and the eigenvalues of $\mathbf{A}^\top\mathbf{A}$ return the same two numbers in ascending order. The largest singular value is the spectral norm of any matrix. The number of nonzero singular values is its *rank*, the number of independent directions that survive the multiplication, which is one for $\mathbf{A}$. Both facts follow from the singular value decomposition ([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)).

Unless each layer's weight matrix keeps vector lengths close to $1$ on average, activations and gradients *explode* or *vanish* exponentially with depth ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)).

### Summary <a id="summary-3" name="summary-3"></a>

Linear algebra expresses whole-minibatch models compactly: stacking $256$ flattened images as $\mathbf{X} \in \mathbb{R}^{256 \times 784}$ computes all $2{,}560$ category scores via $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$. Reductions aggregate along specified axes (`keepdims=True` retains the axis as length $1$ for broadcasting). Dot products $\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$ build matrix--vector products $\mathbf{A}\mathbf{x}$ and matrix--matrix products $\mathbf{A}\mathbf{B}$ (costing $\approx 2mkn$ FLOPs). Norms ($\ell_2$, $\ell_1$, $\ell_p$, Frobenius, and spectral) measure vector and matrix magnitudes, normalized dot products give cosine similarity $\cos\theta = \mathbf{x}^\top\mathbf{y}/(\\|\mathbf{x}\\|\\|\mathbf{y}\\|)$, and eigenvectors ($\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$) explain why repeated matrix multiplication scales components as $\lambda^k$. For a matrix that is not symmetric, the singular values measure the stretching, and the largest of them is the spectral norm.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **Transposes and matrix products.** Prove the following algebraic identities:
    1. Show that the transpose of a matrix product reverses the order of the factors: $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ whenever $\mathbf{A}\mathbf{B}$ is defined. (Write out the $(i, j)$ entry of both sides using [Eq. 1.3.3](#eq_matmul).)
    1. Show that for *any* rectangular matrix $\mathbf{X} \in \mathbb{R}^{m \times n}$, the product $\mathbf{X}\mathbf{X}^\top$ is always square and symmetric (and likewise for $\mathbf{X}^\top\mathbf{X}$). For our $256 \times 784$ image minibatch $\mathbf{X}$, what is the shape of $\mathbf{X}\mathbf{X}^\top$, and what does its $(i, j)$ entry measure?

2. <a id="ex_linear-algebra-shape-prediction" name="ex_linear-algebra-shape-prediction"></a>[code] **Predicting reduction and broadcasting shapes.** Without running any code, predict the shape (or error) of each expression below for `images` of shape $(256, 1, 28, 28)$ and `X` of shape $(256, 784)$, then verify your answers in code:
    1. What does `len(images)` return? What are the shapes of `images.sum(axis=(2, 3))` with `keepdims=False` versus `keepdims=True`? Which of the two can divide `images` directly via broadcasting, and what does `images / images.sum(axis=(2, 3), keepdims=True)` compute?
    1. What happens when you evaluate `X - X.mean(axis=1)` on our $256 \times 784$ matrix `X`, and how does `keepdims=True` fix it?
    1. Now suppose your minibatch happens to contain $n = 784$ images, so that `X` is a square $784 \times 784$ matrix. Show that `X - X.mean(axis=1)` executes *without raising any error*. Write out what entry $(i, j)$ of `X - X.mean(axis=1)` actually computes in terms of the entries of `X`, and explain why a silent broadcasting bug on a square matrix is far more dangerous than a shape error.

3. **How mutually obtuse can a set of vectors be?** The following questions explore how negative all pairwise dot products among $k$ vectors can simultaneously be.
    1. Can three vectors $\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$ in the plane satisfy $\mathbf{u}^\top\mathbf{v} \lt  0$, $\mathbf{v}^\top\mathbf{w} \lt  0$, and $\mathbf{u}^\top\mathbf{w} \lt  0$ simultaneously? Provide a concrete numerical example, or prove that none exists.
    1. Suppose $k \geq 2$ unit vectors $\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$ ($d \geq k - 1$) are arranged symmetrically so that every distinct pair has the exact same dot product $\mathbf{u}_i^\top\mathbf{u}_j = c$ for all $i \neq j$. By expanding $0 \leq \\|\mathbf{u}_1 + \cdots + \mathbf{u}_k\\|_2^2$, prove that $c \geq -\frac{1}{k - 1}$. What does this bound imply about the pairwise cosine similarity of $10$ unit-length class templates in a 10-class classifier when all $10$ templates are separated by equal angles?

    *Adapted from MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Section 1.2, Problem 28.*

1. [code] **Norms across multiple parameter tensors.** The vector-norm routines introduced in this section can also be applied to higher-order tensors.
    1. Evaluate the vector norm with default arguments on a 3D tensor of shape $(2, 3, 4)$, state in words what mathematical formula it computes, and confirm your answer by squaring, summing, and taking the square root of the entries manually.
    1. A deep neural network stores its learnable parameters across a list of weight and bias tensors of varying orders and shapes. When monitoring training or clipping gradients ([An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch)), we often need the single global $\ell_2$ norm of all parameters concatenated into one giant vector. Express this global $\ell_2$ norm in terms of the individual tensor norms without flattening or concatenating the tensors, and verify your formula in code on three tensors of shapes $(3, 4)$, $(4,)$, and $(2, 3, 5)$.

1. **Associativity of matrix multiplication and computational cost.** Although matrix multiplication is associative, meaning $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ mathematically, the order in which you parenthesize a chain of matrix products can change its computational cost by orders of magnitude. Given $\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$, $\mathbf{B} \in \mathbb{R}^{50000 \times 20}$, and $\mathbf{C} \in \mathbb{R}^{20 \times 10000}$, calculate the total FLOP count and the number of entries in the intermediate product matrix under both $(\mathbf{A}\mathbf{B})\mathbf{C}$ and $\mathbf{A}(\mathbf{B}\mathbf{C})$. By what factors do the two evaluation orders differ in arithmetic work and intermediate memory?

1. [code] **All-pairs Euclidean distance matrix without loops.** ● Given two collections of $50$ vectors in $\mathbb{R}^8$ stacked as the rows of $\mathbf{X} \in \mathbb{R}^{50 \times 8}$ and $\mathbf{Y} \in \mathbb{R}^{50 \times 8}$, we want to compute the $50 \times 50$ matrix $\mathbf{D}$ of squared Euclidean distances $D_{ij} = \\|\mathbf{x}_i - \mathbf{y}_j\\|_2^2$ without Python loops:
    1. Compute $\mathbf{D}$ first via 3D broadcasting: reshape $\mathbf{X}$ to $(50, 1, 8)$ and $\mathbf{Y}$ to $(1, 50, 8)$, subtract, square, and sum along the last axis. Second, compute $\mathbf{D}$ via the quadratic expansion $\\|\mathbf{x}_i - \mathbf{y}_j\\|_2^2 = \\|\mathbf{x}_i\\|_2^2 + \\|\mathbf{y}_j\\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$, which requires only row-norm reductions, 2D broadcasting, and a single matrix multiplication $\mathbf{X}\mathbf{Y}^\top$. Verify that both results match to floating-point precision.
    1. When $\mathbf{X}$ and $\mathbf{Y}$ each contain $10{,}000$ vectors in $\mathbb{R}^{128}$, how many intermediate floating-point numbers must the 3D-broadcasting method allocate compared with the matrix-product method? Which method should you use at scale?
    1. Explain why floating-point rounding in $\\|\mathbf{x}_i\\|_2^2 + \\|\mathbf{y}_j\\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$ can occasionally produce tiny negative numbers (such as $-10^{-7}$) when $\mathbf{x}_i = \mathbf{y}_j$, and show how to clamp the output before taking a square root.

    *Adapted from Stanford CS231n, [Assignment 1](https://cs231n.github.io/assignments2026/assignment1/) ($k$-nearest-neighbor distances), and fast.ai, [Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md), Lesson 8.*

1. [code] **Power iteration and convergence rate.** ● Implement normalized power iteration, repeatedly updating $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \\|\mathbf{A}\mathbf{v}_k\\|_2$ from a random unit vector $\mathbf{v}_0$, on the $3 \times 3$ symmetric matrix

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\\\ 2 & 0 & 4 \\\\ 3 & 4 & 5 \end{bmatrix}.$$

    1. Record the first iteration $k$ at which the absolute cosine similarity $|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$ between consecutive iterates exceeds $0.999$. Compare your converged vector $\mathbf{v}_k$ against the dominant eigenvector returned by `eigh(A)`, and explain why the two vectors may differ by an overall sign $\pm 1$.
    1. At each step, measure the sine of the angle between $\mathbf{v}_k$ and the true dominant eigenvector $\mathbf{u}_{\max}$, $\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$, and compute the per-step shrinkage ratio $\sin\theta_{k+1} / \sin\theta_k$. Express this asymptotic ratio in terms of the eigenvalues of $\mathbf{A}$ using [Eq. 1.3.6](#eq_matrix_power), and use it to explain why power iteration converged in so few steps.
    1. Now run power iteration on the shifted matrix $\mathbf{B} = \mathbf{A} - 9\mathbf{I}$. Which eigenvalue and eigenvector of $\mathbf{A}$ does power iteration converge to now, what happens to the sign of consecutive iterates $\mathbf{v}_k$ and $\mathbf{v}_{k+1}$, and why?

    *Adapted from MIT 18.06, [Problem Set 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf), Section 2.1, Problems 29–30.*

[Discussions](https://d2l.discourse.group/t/31)

