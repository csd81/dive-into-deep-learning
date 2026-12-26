# Convolutional Neural Networks <a id="chap_cnn" name="chap_cnn"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [From Fully Connected Layers to Convolutions](#sec_why-conv)
  - [Equivariance and Invariance](#equivariance-and-invariance)
  - [Constraints on the Fully Connected Layer](#constraints-on-the-fully-connected-layer)
    - [Translation Equivariance](#translation-equivariance)
    - [Locality](#locality)
  - [Convolution and Cross-Correlation](#convolution-and-cross-correlation)
  - [Channels](#subsec_why-conv-channels)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Convolutions for Images](#sec_conv_layer)
  - [Cross-Correlation](#cross-correlation)
    - [The Operation](#the-operation)
    - [Implementation](#implementation)
  - [Convolutional Layers](#convolutional-layers)
    - [The Layer](#the-layer)
    - [Edge Detection](#subsec_edge_detection)
    - [Learning a Kernel](#subsec_learning_kernel)
  - [Convolution as Matrix Multiplication](#subsec_conv_matmul)
  - [Feature Maps and Receptive Fields](#feature-maps-and-receptive-fields)
    - [Stacked Layers](#stacked-layers)
    - [Effective Receptive Fields](#effective-receptive-fields)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Padding, Stride, and Dilation](#sec_padding)
  - [Padding](#padding)
    - [Boundary Pixels](#boundary-pixels)
    - [Zero Padding](#zero-padding)
    - [Padding Values](#subsec_padding_values)
  - [Stride](#stride)
    - [Strided Convolution](#strided-convolution)
    - [Stride and the Receptive Field](#subsec_stride_rf)
  - [Dilation](#sec_dilation)
    - [Dilated Convolution](#dilated-convolution)
    - [Dilation and the Receptive Field](#dilation-and-the-receptive-field)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Multiple Input and Multiple Output Channels](#sec_channels)
  - [Multiple Input Channels](#multiple-input-channels)
  - [Multiple Output Channels](#subsec_multi-output-channels)
    - [Parameters and Cost](#parameters-and-cost)
  - [The $1\times 1$ Convolution](#subsec_1x1)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Pooling](#sec_pooling)
  - [Maximum Pooling and Average Pooling](#maximum-pooling-and-average-pooling)
  - [Tolerance to Small Shifts](#tolerance-to-small-shifts)
  - [Global Pooling](#global-pooling)
  - [Padding and Stride](#padding-and-stride)
  - [Multiple Channels](#multiple-channels)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [LeNet](#sec_lenet)
  - [The LeNet Architecture](#the-lenet-architecture)
  - [Layer Shapes](#layer-shapes)
  - [Parameters and Multiply-Adds](#parameters-and-multiply-adds)
  - [Training](#training)
    - [The Learned Features](#the-learned-features)
    - [Shuffled Pixels](#shuffled-pixels)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

Every image classifier we have built so far has ignored the spatial geometry of
images, flattening a two-dimensional pixel grid into a one-dimensional vector.
The MLP in [Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons) treats a $28 \times 28$ Fashion-MNIST
photo as an unordered list of 784 numbers: if we applied the same fixed random
permutation to the pixels of every image and retrained, the MLP would reach the
exact same accuracy—even though the scrambled images would look like pure static
to human eyes. Humans recognize a sneaker by its outline and textures, which
are patterns formed by *neighboring* pixels, and an outline carries the same
meaning wherever in the frame it appears.

Neuroscience offered an early clue. In classic experiments on cats and monkeys,
Hubel and Wiesel discovered that neurons in the early visual cortex respond to
oriented edges and bars within localized patches of the visual field—each
neuron's *receptive field*
(Hubel & Wiesel, 1959; Hubel & Wiesel, 1962; Hubel & Wiesel, 1968). Later,
Field (1987) modeled these responses on natural images using a small bank
of local filters swept across every image location ([Figure: Six receptive-field filters and their responses to a natural image…](#field_visual)).

![Six receptive-field filters and their responses to a natural image, adapted from Field (1987). The left panel shows the filters, the middle panel the input image, and the right panel the filtered responses sampled at intervals proportional to each filter's size. Different filters respond to different local edge patterns.](img/field-visual.png)

<a id="field_visual" name="field_visual"></a>

Inspired by these findings, Fukushima's Neocognitron (Fukushima, 1980)
organized local detectors into hierarchical layers repeated across space, and
LeCun and collaborators showed how to train such architectures end to end via
backpropagation to recognize handwritten ZIP codes
(LeCun et al., 1989; LeCun et al., 1995). Deeper layers of
trained vision networks even exhibit representational parallels with higher
stages of the primate visual pathway (Kuzovkin et al., 2018), though
biology served as architectural inspiration rather than a blueprint for silicon
computation.

At the heart of these architectures lies the *convolutional layer*, which slides
a small shared kernel of weights across every neighborhood of an image. Each
output unit depends only on nearby pixels, and shifting the input simply shifts
the output, building locality and translation equivariance directly into the
network while slashing parameter counts by orders of magnitude. These
*convolutional neural networks* (CNNs) drove the watershed breakthrough on
ImageNet (Deng et al., 2009; Krizhevsky et al., 2012) and
remain a cornerstone of computer vision alongside vision transformers
([Chapter 11](17_chapter_transformers.md#chap_transformers)).

This chapter derives and builds CNNs from first principles in three steps. We
begin by showing that enforcing locality and translation equivariance on a dense
layer leaves convolution as the unique linear choice ([Section 6.1](#sec_why-conv)),
then implement two-dimensional cross-correlation, learn an edge-detecting kernel
by gradient descent, recast convolution as matrix multiplication (*im2col*), and
trace how stacked layers widen receptive fields ([Section 6.2](#sec_conv_layer)). Next,
we control spatial resolution, field of view, and feature capacity through
padding, stride, and dilation ([Section 6.3](#sec_padding)), multi-channel filter
banks and $1 \times 1$ bottlenecks ([Section 6.4](#sec_channels)), and local and
global pooling ([Section 6.5](#sec_pooling)). Finally, we assemble these pieces into
LeNet ([Section 6.6](#sec_lenet)), compare it against our MLP on Fashion-MNIST,
inspect its learned first-layer filters, and retrain LeNet on pixel-shuffled
images, which by symmetry leave the MLP's accuracy unchanged, to isolate the
contribution of spatial inductive bias. Modern deep
convolutional architectures follow in [Chapter 7](12_chapter_convolutional-modern.md#chap_modern_cnn).

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter; each names the
section it goes with. All are freely accessible online except where noted.

**Books**

- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/): free HTML; Chapter 9 develops sparse interactions, parameter sharing, and equivariance in detail ([Section 6.1](#sec_why-conv), [Section 6.5](#sec_pooling)).
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): free PDF; Chapter 10 covers convolutions, stride, dilation, and receptive fields with clear geometric figures ([Section 6.2](#sec_conv_layer), [Section 6.3](#sec_padding)).
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): free online; Chapter 6 introduces convolutional layers, shared weights, and pooling from first principles ([Section 6.2](#sec_conv_layer), [Section 6.5](#sec_pooling)).

**Courses and video lectures**

- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): free notes; the "Convolutional Networks" module (layer arithmetic, parameter counting, layer patterns) is a widely used online companion to this chapter ([Section 6.3](#sec_padding), [Section 6.4](#sec_channels)).
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): free lecture videos working through convolution and pooling arithmetic at this chapter's pace ([Section 6.2](#sec_conv_layer), [Section 6.5](#sec_pooling)).

**Tutorials, notes, and interactive**

- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): free, with companion [animations](https://github.com/vdumoulin/conv_arithmetic); visual reference for padding, stride, dilation, and transposed convolutions ([Section 6.3](#sec_padding)).
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): interactive browser convnet for inspecting activations, kernels, and receptive fields ([Section 6.4](#sec_channels), [Section 6.6](#sec_lenet)).
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): derives the closed-form receptive-field arithmetic introduced in [Section 6.2](#sec_conv_layer), including strided and multi-path cases.
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): short classic building intuition for convolution as structured weight sharing ([Section 6.1](#sec_why-conv)).
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): interactive tool for sliding hand-designed kernels over an image, complementing [Section 6.2](#sec_conv_layer).
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): visual exploration of what convnet units respond to, accompanying [Section 6.6](#sec_lenet).

**Foundational papers**

- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): free PDF; the LeNet-5 paper behind [Section 6.6](#sec_lenet).
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): the first convnet trained end to end with backpropagation (paywalled) ([Section 6.6](#sec_lenet)).
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): the pre-backpropagation ancestor of alternating convolution and pooling stages (paywalled) ([Section 6.5](#sec_pooling)).
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): free (PMC); the biological root of local receptive fields and hierarchical feature detection ([Section 6.1](#sec_why-conv)).

## From Fully Connected Layers to Convolutions <a id="sec_why-conv" name="sec_why-conv"></a>

The multilayer perceptrons of [Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons) flatten every image
into an unordered vector of numbers: appropriate for tabular data, but wasteful
for images because flattening discards which pixels sit next to one another.
On a one-megapixel ($1000 \times 1000$) grayscale photograph, even a modest
1,000-unit hidden layer demands $10^6 \times 10^3 = 10^9$ weights (4 GB in
fp32), and a full-resolution $1000 \times 1000$ hidden map demands $10^{12}$
weights. Yet natural images are nothing like arbitrary million-dimensional
vectors: neighboring pixels are strongly correlated (*locality*), and a visual
feature such as a whisker carries the same meaning wherever it appears in the
frame (*translation equivariance*).

What happens if we impose those two geometric principles directly on a dense
layer mapping a 2D pixel grid to a 2D hidden grid? Translation equivariance
alone slashes $10^{12}$ weights down to roughly $4 \times 10^6$, and restricting
each hidden unit to a small local neighborhood cuts them further to a few
hundred. What survives both constraints is a *convolutional layer*.

### Equivariance and Invariance <a id="equivariance-and-invariance" name="equivariance-and-invariance"></a>

The children's game "Where's Waldo" ([Figure: Can you find Waldo (image courtesy of William Murphy (Infomatique))](#img_waldo)) captures the exact
challenge of visual perception. Each busy scene teems with distractions, with
Waldo hiding somewhere unexpected, yet *what Waldo looks like* does not depend on
*where he stands*. We can therefore sweep a single Waldo detector across the
image, scoring every patch by how strongly it matches Waldo using the exact same
rule at every position. Modern object detection
(Girshick et al., 2014) and semantic segmentation
(Long et al., 2015) pipelines build directly on this idea.

![Can you find Waldo (image courtesy of William Murphy (Infomatique))?](img/waldo-football.jpg)

<a id="img_waldo" name="img_waldo"></a>

This intuition points to two guiding principles for the early layers of a vision
network:

1. They should respond identically to the same local patch regardless of where
   it appears, so shifting the input shifts the output by the same amount.
1. They should attend only to small local neighborhoods without worrying about
   distant parts of the image—the *locality* principle.

Subsequent layers can then compose these local responses into progressively
larger, more abstract patterns, culminating in a whole-image prediction.

To formalize the first principle, let $T_v$ denote the shift operator that
translates an image by an offset $v = (v_1, v_2)$, moving pixel $(i, j)$ to
$(i + v_1, j + v_2)$ so that
$[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$. An image-to-image
mapping $f$ is *translation equivariant* if shifting its input shifts its output
by the exact same vector, whereas an image-to-label mapping is *translation
invariant* if shifting its input leaves its output completely unchanged:

$$
\begin{aligned} f(T_v \mathbf{X}) &= T_v f(\mathbf{X}) && \textrm{(equivariance)},\\\\ f(T_v \mathbf{X}) &= f(\mathbf{X}) && \textrm{(invariance)}.\end{aligned}
$$

<p align="right">(6.1.1)</p>

<a id="eq_equivariance_invariance" name="eq_equivariance_invariance"></a>

[Figure: Translation equivariance](#fig_why_conv_equivariance) illustrates translation equivariance as a
commuting diagram. Here $f$ matches a small template against every window of the
image—the exact operation we are about to derive. Shifting first and matching
second produces the identical map as matching first and shifting second.

![Translation equivariance. The input holds a $2\times 2$ patch of ones, and $f$ compares every $2\times 2$ window with that patch, so the response is 4 where a window covers the whole patch. Shifting the input by $v = (3, 2)$ and then applying $f$ (bottom row) gives the same map as applying $f$ and then shifting the response (right column).](img/why-conv-equivariance.svg)

<a id="fig_why_conv_equivariance" name="fig_why_conv_equivariance"></a>

Notice the clean division of labor: *equivariance* preserves *where* a pattern
appears, whereas *invariance* discards location. A Waldo detector should be
equivariant so its score map tracks Waldo across the scene; answering the
yes-or-no question "is Waldo in this picture?" should be invariant, achieved at
the end by aggregating the equivariant map across space (for instance, taking
its maximum).

### Constraints on the Fully Connected Layer <a id="constraints-on-the-fully-connected-layer" name="constraints-on-the-fully-connected-layer"></a>

Both constraints become crystal clear in one dimension, where we can draw the
entire weight matrix. Consider an eight-sample signal $x_0, \ldots, x_7$ mapped
by a fully connected layer to eight hidden units,
$h_i = u_i + \sum_k W_{i,k} x_k$. Its $8 \times 8$ weight matrix has 64
independent entries, shown in panel (a) of [Figure: Weights of a linear layer that maps a one-dimensional signal of 8…](#fig_why_conv_weight_sharing).

![Weights of a linear layer that maps a one-dimensional signal of 8 samples (columns) to 8 hidden units (rows). Equal colors are equal weights; white is zero. (a) Fully connected: every weight is free. (b) Translation equivariant: a weight depends only on the offset between input and output, so the matrix is constant along each diagonal. (c) Equivariant and local: only the offsets $-1$, $0$, and $1$ have nonzero weights.](img/why-conv-weight-sharing.svg)

<a id="fig_why_conv_weight_sharing" name="fig_why_conv_weight_sharing"></a>

What does translation equivariance impose on $\mathbf{W}$? Ignoring biases for a
moment (our proof below shows all biases must coincide), feed in a unit impulse
with a single 1 at sample $k$: the layer outputs column $k$ of $\mathbf{W}$.
Shift that impulse to $k + 1$, and the layer outputs column $k + 1$.
Equivariance insists that column $k + 1$ must equal column $k$ shifted down by
one row, i.e., $W_{i+1, k+1} = W_{i, k}$. Consequently, $\mathbf{W}$ must be
constant along every diagonal (a *Toeplitz* matrix), as in panel (b). Each
diagonal corresponds to a single relative offset $a = k - i$, collapsing 64 free
weights down to just 15 (offsets $-7$ through $7$).

Locality prunes almost all of those remaining 15 weights. Restricting each
hidden unit to look only at neighbors within distance 1 zeroes out every offset
outside $\\{-1, 0, 1\\}$, leaving just 3 shared weights repeated across every row
in panel (c). The layer now sweeps one tiny 3-weight template across the entire
signal. That is the entire derivation in miniature; moving to 2D images simply
adds a second spatial index.

For images, both the input $\mathbf{X}$ and the hidden representation
$\mathbf{H}$ are two-dimensional grids, with input pixel $[\mathbf{X}]_{k,l}$ at
$(k, l)$ and hidden unit $[\mathbf{H}]_{i,j}$ at $(i, j)$. Connecting every
hidden unit to every pixel turns the weights into a fourth-order tensor
$\mathsf{W}$ alongside a bias matrix $\mathbf{U}$:

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_k \sum_l [\mathsf{W}]_{i, j, k, l}  [\mathbf{X}]_{k, l}.$$

Because both constraints depend on where a pixel sits *relative* to hidden unit
$(i, j)$, we re-index by offsets $a = k - i$ and $b = l - j$, defining
$[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$:

$$[\mathbf{H}]_{i, j} = [\mathbf{U}]_{i, j} + \sum_a \sum_b [\mathsf{V}]_{i, j, a, b}  [\mathbf{X}]_{i+a, j+b}.$$

<p align="right">(6.1.2)</p>

<a id="eq_mlp_fourth_order" name="eq_mlp_fourth_order"></a>

Here $a$ and $b$ span both positive and negative offsets. This re-indexing is
purely cosmetic: we are simply reading $\mathsf{W}$ along its diagonals without
reducing parameters yet. On a $1000 \times 1000$ image mapped to a
$1000 \times 1000$ hidden grid, this single layer still demands
$10^6 \times 10^6 = 10^{12}$ weights.

#### Translation Equivariance <a id="translation-equivariance" name="translation-equivariance"></a>

Just as in one dimension, a layer of the form [Eq. 6.1.2](#eq_mlp_fourth_order) is
translation equivariant if and only if its weights and bias are independent of
location $(i, j)$. Checking that shared weights yield equivariance takes one
line; the converse is what makes convolution unavoidable, since equivariance leaves no
other linear option.

To handle boundaries cleanly (where a shift pushes pixels off the edge of a
finite frame), we embed the image on an infinite grid padded with zeros outside
its support so no information ever leaves the grid. On finite images,
equivariance holds strictly away from borders, a detail we address in
[Section 6.3](#sec_padding).

**Proposition.** Let the input (with finitely many nonzero pixels) and the
hidden representation live on the infinite grid. The layer
[Eq. 6.1.2](#eq_mlp_fourth_order) is translation equivariant for every shift $v$ if
and only if there exist a scalar $u$ and a matrix $\mathbf{K}$ such that
$[\mathbf{U}]_{i,j} = u$ and $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ for
all $i, j, a, b$.

**Proof.** If neither weights nor bias depend on $(i, j)$, then shifting the
input by $v$ directly shifts the output by $v$:

$$
\begin{aligned}
[f(T_v \mathbf{X})]_{i,j} &= u + \sum_a \sum_b [\mathbf{K}]_{a,b} [\mathbf{X}]_{i - v_1 + a, j - v_2 + b} \\
&= [f(\mathbf{X})]_{i - v_1, j - v_2} = [T_v f(\mathbf{X})]_{i,j}.
\end{aligned}
$$

Conversely, assume the layer is equivariant. The all-zero image is invariant
under every shift and maps to $\mathbf{U}$, forcing $\mathbf{U} = T_v \mathbf{U}$
for all $v$, so the bias must be a constant $u$. Subtracting $u$ from both sides
shows that the linear part alone is also equivariant. Feed in an image with a
single 1 at $(k, l)$ and zeros elsewhere: its response at $(i, j)$ is
$[\mathsf{W}]_{i,j,k,l}$. Shifting that impulse by $v$ moves it to
$(k + v_1, l + v_2)$, and equivariance requires
$[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$.
Setting $(k, l) = (a, b)$ and $v = (i, j)$ yields
$[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$,
which is independent of $(i, j)$. $\blacksquare$

In short, probing the layer with a single bright pixel forces every location to
share the exact same weights, collapsing the layer to

$$[\mathbf{H}]_{i, j} = u + \sum_a\sum_b [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$

Every hidden unit now applies the same pattern $\mathbf{K}$ centered at its own
coordinates. On a $1000 \times 1000$ zero-padded image, only offsets
$a, b \in [-999, 999]$ ever touch a nonzero pixel, slashing $10^{12}$ weights
down to $1999^2 \approx 4 \times 10^6$.

#### Locality <a id="locality" name="locality"></a>

Four million weights for a single filter is still far too many, and most of
those weights link a hidden unit to pixels clear across the image. Enforcing
*locality* (requiring $[\mathbf{H}]_{i,j}$ to depend only on pixels within
distance $\Delta$ along each axis) sets $[\mathbf{K}]_{a, b} = 0$ whenever
$|a| \gt  \Delta$ or $|b| \gt  \Delta$, giving

$$[\mathbf{H}]_{i, j} = u + \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b}.$$

<p align="right">(6.1.3)</p>

<a id="eq_conv-layer" name="eq_conv-layer"></a>

Each hidden unit now computes a weighted sum over a
$(2\Delta+1) \times (2\Delta+1)$ local window centered at $(i, j)$, using just
$(2\Delta+1)^2$ shared weights and one bias: 9 weights for $\Delta = 1$ (a
$3 \times 3$ window), or 121 for $\Delta = 5$. Because $\Delta$ is typically
well below 10, a few dozen or hundred weights replace $4 \times 10^6$ while
preserving the full spatial resolution of the hidden map.

Equation [Eq. 6.1.3](#eq_conv-layer) defines a *convolutional layer*, the building
block of *convolutional neural networks* (CNNs). The shared matrix $\mathbf{K}$
is called the *convolution kernel* or *filter*. Early pioneers of spatial and
temporal weight sharing included time-delay neural networks for speech
recognition (Waibel et al., 1989) and the shift-invariant
networks of Zhang (1988).

Crucially, the parameter count shrank from $10^{12}$ to $(2\Delta + 1)^2$ by
restricting the hypothesis class to local, translation-equivariant mappings.
This built-in *inductive bias* ([Section 4.5](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_generalization_deep)) dramatically
improves sample efficiency whenever features are local and position-independent
(such as edges and textures), though a single layer cannot distinguish identical
patches by absolute position alone (e.g., an eye near the top of a passport
photo versus a nostril lower down). Stacking multiple layers with nonlinearities
allows deeper units to integrate context across progressively wider regions.

### Convolution and Cross-Correlation <a id="convolution-and-cross-correlation" name="convolution-and-cross-correlation"></a>

Strictly speaking, the name "convolution" in deep learning is a slight misnomer.
In mathematics, the discrete *convolution* of two 1D functions is
$(f \ast g)(i) = \sum_a f(a) g(i-a)$ (with an integral on $\mathbb{R}^d$),
measuring the overlap between $f$ and a *flipped*, shifted copy of $g$. In two
dimensions,

$$(f \ast g)(i, j) = \sum_a\sum_b f(a, b) g(i-a, j-b).$$

<p align="right">(6.1.4)</p>

<a id="eq_2d-conv-discrete" name="eq_2d-conv-discrete"></a>

Compare this with [Eq. 6.1.3](#eq_conv-layer), which indexes $\mathbf{X}$ at
$(i + a, j + b)$ rather than $(i - a, j - b)$. Substituting $-a$ for $a$ and
$-b$ for $b$ reveals that [Eq. 6.1.3](#eq_conv-layer) is the mathematical
convolution of $\mathbf{X}$ with the flipped kernel
$[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$:

$$\sum_{a}\sum_{b} [\mathbf{K}]_{a, b}  [\mathbf{X}]_{i+a, j+b} = \sum_{a}\sum_{b} [\mathbf{K}']_{a, b}  [\mathbf{X}]_{i-a, j-b} = (\mathbf{K}' \ast \mathbf{X})(i, j).$$

Flipping reverses the kernel along both axes, so that its top-left weight
becomes the bottom-right one ([Figure: A $3 \times 3$ kernel $\mathbf{K}$ and its flipped copy…](#fig_conv_flipped_kernel)).

![A $3 \times 3$ kernel $\mathbf{K}$ and its flipped copy $\mathbf{K}'$, with rows and columns indexed by the offsets $a$ and $b$. The flip reverses both axes: the two shaded weights move from offsets $(-1, -1)$ and $(-1, 0)$ to $(1, 1)$ and $(1, 0)$. Cross-correlation with $\mathbf{K}$ is convolution with $\mathbf{K}'$.](img/conv-flipped-kernel.svg)

<a id="fig_conv_flipped_kernel" name="fig_conv_flipped_kernel"></a>

The unflipped operation is properly called *cross-correlation*. Because CNN
kernels are learned from data, the distinction has no effect on expressive
power: a layer that cross-correlates with $\mathbf{K}$ learns the exact same
family of functions as one that convolves with $\mathbf{K}'$. Deep learning
frameworks compute cross-correlation and call it convolution, and we follow
that standard convention throughout this book.

### Channels <a id="subsec_why-conv-channels" name="subsec_why-conv-channels"></a>

So far we treated both inputs and hidden maps as single grayscale grids. Real
color photographs have three intensity values per pixel (red, green, and blue), so
an image is a third-order tensor $\mathsf{X}$ of shape
$3 \times \textrm{height} \times \textrm{width}$ with entries
$[\mathsf{X}]_{c,i,j}$. The leading *channel* axis attaches a feature vector to
every spatial pixel, and a kernel sums over both the local spatial window and
all input channels.

Just as importantly, a single kernel produces only a single response map (like
the Waldo score map in [Figure: A Waldo detector: the response of a kernel that matches Waldo peaks…](#fig_waldo_mask)), capturing just one visual
pattern. Rich visual representations require detecting many patterns in
parallel (oriented edges, corners, color contrasts, textures), so the hidden
representation $\mathsf{H}$ also becomes a third-order tensor stacked along an
*output channel* axis. Each output channel $o$ has its own learned kernel slice
and bias $u_o$, turning $\mathsf{K}$ into a fourth-order tensor:

$$[\mathsf{H}]_{o,i,j} = u_o + \sum_c \sum_{a = -\Delta}^{\Delta} \sum_{b = -\Delta}^{\Delta} [\mathsf{K}]_{o, c, a, b} [\mathsf{X}]_{c, i+a, j+b}.$$

<p align="right">(6.1.5)</p>

<a id="eq_conv-layer-channels" name="eq_conv-layer-channels"></a>

Here $c$ indexes input channels and $o$ indexes output channels; we keep this
output-before-input channel convention throughout the chapter. Because each
output channel maps where a particular learned feature occurs across the grid,
hidden channels are also called *feature maps*, and the entire stack feeds into
the next layer. With $c_\textrm{i}$ input channels and $c_\textrm{o}$ output
channels, the layer requires $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ weights
and $c_\textrm{o}$ biases. A $3 \times 3$ layer mapping an RGB image to 64
feature maps therefore has just $9 \cdot 3 \cdot 64 + 64 = 1{,}792$
parameters, completely independent of the image's resolution.

![A Waldo detector: the response of a kernel that matches Waldo peaks at his location (image courtesy of William Murphy (Infomatique)).](img/waldo-mask.jpg)

<a id="fig_waldo_mask" name="fig_waldo_mask"></a>

Nothing in this derivation is tied to two dimensions: the exact same logic
yields 1D convolutions sliding across audio samples or text tokens, and 3D
convolutions sliding across video frames or volumetric medical scans.

Equation [Eq. 6.1.5](#eq_conv-layer-channels) is the foundation for the rest of this
chapter. Because we derived it on an idealized infinite grid, three practical
issues remain: handling finite image borders, expanding how much of the image
deeper units can see, and aggregating spatial feature maps into a single
image-level decision (like whether Waldo appears *anywhere* in the scene).
First, however, we bring [Eq. 6.1.3](#eq_conv-layer) to life in code.

### Summary <a id="summary" name="summary"></a>

Flattening an image into an unstructured vector makes dense layers intractably
large ($10^{12}$ weights to map a megapixel image to an equal-sized hidden grid).
Two natural assumptions about images collapse that count to a few hundred:
*translation equivariance* forces every spatial position to share one kernel
(as proved on the infinite grid), and *locality* restricts that kernel to a
small window. The resulting layer computes cross-correlation (universally called
convolution in deep learning), and stacking multiple input and output channels
lets a single layer detect many visual patterns simultaneously while keeping
parameter counts independent of image size. Those gains stem directly from
inductive bias: a convolutional layer trades away arbitrary position-dependent
mappings for strong generalization on spatially structured data.

### Exercises <a id="exercises" name="exercises"></a>

1. **Weight sharing on a ring.** Repeat the argument of
   [Figure: Weights of a linear layer that maps a one-dimensional signal of 8…](#fig_why_conv_weight_sharing) for a signal of four samples on a
   periodic grid, where the sample after the last one is the first one
   again, so that a shift loses nothing.
    1. Feed the layer a single 1 at each sample in turn and write down the
       $4 \times 4$ weight matrix of a translation-equivariant layer. How
       many free weights does it have? Compare with the
       $2 \cdot 4 - 1 = 7$ offsets of four samples surrounded by zeros.
    1. Impose locality with offsets $-1$, $0$, and $1$. Which entries of
       the matrix are nonzero, and which of them have no counterpart in
       panel (c) of the figure?
2. **Commutativity of convolution.**
    1. Prove that the convolution of [Eq. 6.1.4](#eq_2d-conv-discrete) is
       commutative, i.e., $f \ast g = g \ast f$.
    1. Define the cross-correlation
       $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\\, g(a, b)$, the
       operation of [Eq. 6.1.3](#eq_conv-layer) with input $f$ and kernel $g$. Express $(g \star f)(i, j)$
       through values of $f \star g$, and decide from this expression
       whether cross-correlation is commutative.
3. **Convolutions for audio.** Audio data is often represented as a
   one-dimensional sequence of samples.
    1. Derive the one-dimensional analog of [Eq. 6.1.3](#eq_conv-layer).
    1. Name one audio task for which a layer that is local and
       translation equivariant in time is a good fit, and one for which
       it is not. Justify each choice.
    1. A spectrogram represents a recording as a two-dimensional array
       whose axes are time and frequency, with frequency on a linear
       scale in hertz. For each axis, state whether translation
       equivariance is a reasonable assumption, and justify your answer
       from what a shift along that axis does to the sound. Then answer
       the same question for a frequency axis on a logarithmic scale.
4. **Equivariance versus invariance.** A convolutional classifier computes
   feature maps $h(\mathsf{X})$ with stacked layers of
   [Eq. 6.1.5](#eq_conv-layer-channels) and nonlinearities in between, and then
   a prediction $g(h(\mathsf{X}))$ with a head $g$.
    1. Assume a periodic grid, which wraps around so that the column after
       the last one is the first one again; on it, $h$ is translation
       equivariant by the argument of the proposition. Let $g$ average each channel of $h(\mathsf{X})$ over all locations.
       Using [Eq. 6.1.1](#eq_equivariance_invariance), show that the prediction
       is translation invariant.
    1. An image shows a single digit in one of the nine cells of a
       $3 \times 3$ grid, and the task is to name the cell. Explain why
       the classifier of the first part cannot solve this task. Describe
       a head $g$ that solves it from the same feature maps
       $h(\mathsf{X})$.
5. **Rotation equivariance.** ● The proposition of this section derived
   weight sharing from equivariance to shifts. Ask the same of rotations.
   On the infinite grid of the proposition, let $R$ rotate an image by
   $90^\circ$ about the origin,
   $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. Show that the convolutional layer [Eq. 6.1.3](#eq_conv-layer) satisfies
       $f(R\mathbf{X}) = R f(\mathbf{X})$ for every image $\mathbf{X}$ if
       and only if $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ for all
       offsets $(a, b)$.
    1. For $\Delta = 1$, how many free weights does such a kernel have?
       Show that its response to an image does not change when the image
       is rotated by $90^\circ$ about the pixel being evaluated, so that it
       cannot tell a vertical edge from a horizontal one.
    1. Instead of constraining one kernel, use four output channels whose
       kernels are copies of one unconstrained kernel $\mathbf{K}$, rotated
       by $0^\circ$, $90^\circ$, $180^\circ$, and $270^\circ$. Show that
       rotating the input rotates every output map and permutes the four
       channels cyclically. What does this layer keep that the constrained
       kernel of the first part loses?

[Discussions](https://d2l.discourse.group/t/64)

## Convolutions for Images <a id="sec_conv_layer" name="sec_conv_layer"></a>

In [Section 6.1](#sec_why-conv), we derived the convolutional layer on paper from two
geometric principles: translation equivariance and locality. Now we see what
that formula actually computes on an image, and whether gradient descent can
discover useful kernels automatically from data.

Consider locating vertical edges where a bright region meets a dark one.
Subtracting each pixel's right-hand neighbor ($[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$)
yields zero inside uniform regions, $+1$ where white transitions to black, and
$-1$ where black returns to white. Sweeping the two-weight detector $(1, -1)$
across every valid image location produces an *edge map*. In this section, we
implement two-dimensional cross-correlation, test our hand-crafted edge
detector, let gradient descent *learn* $(1, -1)$ directly from data, show how
a convolution becomes a single matrix multiplication (*im2col*), and
derive how stacking layers widens a unit's receptive field.
<a id="conv-layer-convolutions-for-images" name="conv-layer-convolutions-for-images"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Cross-Correlation <a id="cross-correlation" name="cross-correlation"></a>

#### The Operation <a id="the-operation" name="the-operation"></a>

Leaving channels aside for the moment, let the input $\mathbf{X}$ be an
$n_\textrm{h} \times n_\textrm{w}$ matrix and the kernel $\mathbf{K}$ be a
$k_\textrm{h} \times k_\textrm{w}$ matrix. The kernel defines a sliding
*window* of shape $k_\textrm{h} \times k_\textrm{w}$. Placing the window's
upper-left corner at $(i, j)$, we multiply the covered input patch elementwise
with $\mathbf{K}$ and sum the products to produce the output entry at $(i, j)$:

$$[\mathbf{Y}]_{i, j} = \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{K}]_{a, b}\\, [\mathbf{X}]_{i+a, j+b}.$$

<p align="right">(6.2.1)</p>

<a id="eq_corr2d" name="eq_corr2d"></a>

This is the *two-dimensional cross-correlation* of $\mathbf{X}$ with
$\mathbf{K}$, written $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ with
zero-based indices matching code. Whereas [Section 6.1](#sec_why-conv) centered
offsets symmetrically from $-\Delta$ to $\Delta$, anchoring at the upper-left
corner differs only by a fixed shift of $\Delta$ while naturally handling
even-sized kernels (such as a $2 \times 2$ kernel or our $1 \times 2$ edge
detector) that have no center pixel.

![Two-dimensional cross-correlation. The shaded portions are the first output element and the input and kernel elements used to compute it: $0\times0+1\times1+3\times2+4\times3=19$.](img/correlation.svg)

<a id="fig_correlation" name="fig_correlation"></a>

In [Figure: Two-dimensional cross-correlation](#fig_correlation), we slide a $2 \times 2$ kernel across a
$3 \times 3$ input one pixel at a time, left to right and top to bottom. The
window fits cleanly at four positions, yielding the $2 \times 2$ output:

$$
\begin{aligned}
0\times0+1\times1+3\times2+4\times3 &= 19,\\
1\times0+2\times1+4\times2+5\times3 &= 25,\\
3\times0+4\times1+6\times2+7\times3 &= 37,\\
4\times0+5\times1+7\times2+8\times3 &= 43.
\end{aligned}
$$

Notice that the output shrinks slightly along each axis because the kernel must
stay wholly inside the input. Fitting a width-$k$ window into length $n$ leaves
$n - k + 1$ valid positions, so the output shape is

$$(n_\textrm{h}-k_\textrm{h}+1) \times (n_\textrm{w}-k_\textrm{w}+1).$$

Thus a $3 \times 3$ input with a $2 \times 2$ kernel yields $2 \times 2$, a
$6 \times 8$ image with a $1 \times 2$ kernel yields $6 \times 7$, and a
$28 \times 28$ Fashion-MNIST image with a $5 \times 5$ kernel yields
$24 \times 24$. Whenever we want to preserve spatial dimensions, we surround the
input with a border of zeros (*padding*), which we examine alongside strides and
dilation in [Section 6.3](#sec_padding).

#### Implementation <a id="implementation" name="implementation"></a>

We implement [Eq. 6.2.1](#eq_corr2d) directly in `corr2d` using a pair of loops over
every output coordinate.

<a id="conv-layer-the-cross-correlation-operation-1" name="conv-layer-the-cross-correlation-operation-1"></a>

```python
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = d2l.reduce_sum((X[i: i + h, j: j + w] * K))
    return Y
```

To verify `corr2d` against our hand calculation in [Figure: Two-dimensional cross-correlation](#fig_correlation),
we construct the $3 \times 3$ input tensor `X` and $2 \times 2$ kernel `K` and
evaluate `corr2d(X, K)`.

<a id="conv-layer-the-cross-correlation-operation-2" name="conv-layer-the-cross-correlation-operation-2"></a>

```python
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
corr2d(X, K)
```

The output reproduces [Figure: Two-dimensional cross-correlation](#fig_correlation) entry for entry (and as shown in
[Section 6.1](#sec_why-conv), strict mathematical convolution with a flipped kernel
$\mathbf{K}'$ learns the exact same family of layers, so we follow standard
deep learning terminology and call cross-correlation "convolution").

### Convolutional Layers <a id="convolutional-layers" name="convolutional-layers"></a>

#### The Layer <a id="the-layer" name="the-layer"></a>

A two-dimensional convolutional layer cross-correlates its input with a learned
kernel and adds a scalar bias. Just like our MLP weights in
[Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons), we initialize the kernel from
$\mathcal{N}(0, 0.01^2)$ and the bias to zero. Below, `Conv2D` registers both
parameters and invokes `corr2d` in its forward pass; a layer with a kernel of
height $h$ and width $w$ is called an $h \times w$ convolutional layer.

<a id="conv-layer-convolutional-layers" name="conv-layer-convolutional-layers"></a>

```python
class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(0.01 * torch.randn(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias
```

Unlike a dense layer, a convolutional layer is not locked to a fixed input
resolution because its parameters depend only on the kernel size. The exact same
$2 \times 2$ layer (5 parameters total) processes both our $3 \times 3$ tensor
`X` and a $6 \times 8$ image, returning outputs of shapes $2 \times 2$ and
$5 \times 7$:

<a id="conv-layer-the-layer-1" name="conv-layer-the-layer-1"></a>

```python
layer = Conv2D((2, 2))
layer(X).shape, layer(d2l.ones((6, 8))).shape
```

#### Edge Detection <a id="subsec_edge_detection" name="subsec_edge_detection"></a>

We now test the vertical edge detector from the introduction on a
$6 \times 8$ synthetic image whose middle four columns are black (`0`) and outer
columns are white (`1`).

<a id="conv-layer-object-edge-detection-in-images-1" name="conv-layer-object-edge-detection-in-images-1"></a>

```python
X = d2l.ones((6, 8))
X[:, 2:6] = 0
X
```

We define the $1 \times 2$ kernel

$$\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}.$$

<p align="right">(6.2.2)</p>

<a id="eq_edge_kernel" name="eq_edge_kernel"></a>

At every position $(i, j)$, this computes the horizontal *finite difference*
$[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$, a discrete approximation (up to sign)
of the horizontal derivative of brightness, which vanishes across flat regions
and spikes wherever intensity jumps.

<a id="conv-layer-object-edge-detection-in-images-2" name="conv-layer-object-edge-detection-in-images-2"></a>

```python
K = d2l.tensor([[1.0, -1.0]])
```

Cross-correlating the $6 \times 8$ stripe image `X` with the $1 \times 2$
horizontal-difference kernel `K` via `corr2d(X, K)` produces the $6 \times 7$
edge map `Y`:

<a id="conv-layer-object-edge-detection-in-images-3" name="conv-layer-object-edge-detection-in-images-3"></a>

```python
Y = corr2d(X, K)
Y
```

Sure enough, `Y` fires `+1` along the white-to-black boundary, `-1` along the
black-to-white boundary, and `0` everywhere else. Applying the exact same kernel
to the transposed image (turning the vertical stripe into a horizontal one)
yields all zeros:

<a id="conv-layer-object-edge-detection-in-images-4" name="conv-layer-object-edge-detection-in-images-4"></a>

```python
corr2d(d2l.transpose(X), K)
```

Clearly `[1, -1]` responds strictly to vertical edges. Detecting horizontal
edges, diagonals, corners, or textures requires different kernels altogether.

#### Learning a Kernel <a id="subsec_learning_kernel" name="subsec_learning_kernel"></a>

Hand-crafting `[1, -1]` is easy when we know the exact feature we want, yet no
engineer can specify thousands of intermediate filters across a deep network by
hand. Can gradient descent recover the kernel `[1, -1]` from the input–output
pair `(X, Y)` alone? We test this using each framework's built-in 2D
convolutional layer (with bias omitted and weights initialized from
$\mathcal{N}(0, 0.01^2)$), minimizing squared error summed across all 42 output
entries over 10 gradient steps at learning rate $0.03$. Because built-in layers
expect 4D tensors including batch and channel axes ([Section 6.4](#sec_channels)), we
reshape `X` and `Y` accordingly.

<a id="conv-layer-learning-a-kernel-1" name="conv-layer-learning-a-kernel-1"></a>

```python
conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
nn.init.normal_(conv2d.weight, std=0.01)
# Layers take (example, channel, height, width): one example, one channel
X = X.reshape((1, 1, 6, 8))
Y = Y.reshape((1, 1, 6, 7))
lr = 3e-2  # Learning rate

for i in range(10):
    l = ((conv2d(X) - Y) ** 2).sum()
    conv2d.zero_grad()
    l.backward()
    with torch.no_grad():
        conv2d.weight -= lr * conv2d.weight.grad
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

Initially the loss sits near 12 (the near-zero random kernel misses all 12
$\pm 1$ edge pixels by roughly 1), and within just nine steps it drops below
0.01. Inspecting the learned kernel confirms what it found:

<a id="conv-layer-learning-a-kernel-2" name="conv-layer-learning-a-kernel-2"></a>

```python
d2l.reshape(conv2d.weight.data, (1, 2))
```

Both entries land within roughly 0.02 of `[1, -1]`. Nothing in this loop knew
anything about edges: given a loss signal, gradient descent discovered the
filter on its own. Here we supervised the single layer directly with `Y`; in a
deep CNN, backpropagation learns every layer's kernels end to end from the final
task loss alone.

### Convolution as Matrix Multiplication <a id="subsec_conv_matmul" name="subsec_conv_matmul"></a>

While the nested loops in `corr2d` make the math transparent, visiting one
output pixel at a time in Python is far too slow for real workloads. A classic
remedy, and still one of the algorithms that libraries choose from, is to recast
cross-correlation as a single large matrix multiplication, the exact operation
GPUs execute at peak speed. Notice that every
output entry in [Figure: Two-dimensional cross-correlation](#fig_correlation) is simply the dot product of the
flattened $k_\textrm{h} k_\textrm{w}$-element kernel with the corresponding
flattened input window. Extracting all
$(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ windows and
stacking them as rows yields a patch matrix; multiplying it by the flattened
kernel computes the entire cross-correlation in one shot. This standard layout
transformation is called *im2col* ("image to columns", or rows here).
[Figure: The cross-correlation of Figure: Two-dimensional cross-correlation as…](#fig_conv_im2col) carries it out on the example of
[Figure: Two-dimensional cross-correlation](#fig_correlation).

![The cross-correlation of Figure: Two-dimensional cross-correlation as one matrix product. Each of the four $2 \times 2$ windows of the input becomes a row of the patch matrix, and multiplying by the flattened kernel gives the flattened output. The shaded cells follow the first window to its row and to the output 19. The center pixel 4 lies in all four windows, so it appears in every row.](img/conv-im2col.svg)

<a id="fig_conv_im2col" name="fig_conv_im2col"></a>

The trade-off is extra workspace memory, since each interior pixel is duplicated
into up to $k_\textrm{h} k_\textrm{w}$ patches. Below we verify on
[Figure: Two-dimensional cross-correlation](#fig_correlation) that this single matrix multiply matches `corr2d`
exactly:

<a id="conv-layer-convolution-as-matrix-multiplication-1" name="conv-layer-convolution-as-matrix-multiplication-1"></a>

```python
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
h, w = K.shape
h_o, w_o = X.shape[0] - h + 1, X.shape[1] - w + 1
patches = d2l.stack([d2l.reshape(X[i:i + h, j:j + w], (-1,))
                     for i in range(h_o) for j in range(w_o)])
Y_mat = d2l.reshape(d2l.matmul(patches, d2l.reshape(K, (-1, 1))), (h_o, w_o))
Y_mat, d2l.reduce_sum(d2l.abs(Y_mat - corr2d(X, K)))
```

The discrepancy is identically zero: one matrix product reproduces `corr2d`
perfectly.

Equivalently, we can unroll the *kernel* instead of the input into a sparse
banded matrix $\mathbf{W}$ multiplying the flattened image—the exact 2D analog
of panel (c) in [Figure: Weights of a linear layer that maps a one-dimensional signal of 8…](#fig_why_conv_weight_sharing), where every row repeats
the same handful of kernel weights. Seeing a convolution as a structured dense
layer brings us full circle to the derivation of [Section 6.1](#sec_why-conv) (and the
exercises build $\mathbf{W}$ explicitly).

### Feature Maps and Receptive Fields <a id="feature-maps-and-receptive-fields" name="feature-maps-and-receptive-fields"></a>

A single convolutional layer sees only a patch the size of its kernel, whereas
recognizing whole objects demands integrating context across much wider areas.
Recall from [Channels](#subsec_why-conv-channels) that a convolutional layer's
output is called a *feature map* (like our vertical edge map `Y`). For any
element $x$ in a feature map, its *receptive field* is the region of the input
image (or of an earlier layer) whose values can influence $x$ during forward
propagation—borrowing the neurophysiology term from [Figure: Six receptive-field filters and their responses to a natural image…](#field_visual).

#### Stacked Layers <a id="stacked-layers" name="stacked-layers"></a>

In [Figure: Two-dimensional cross-correlation](#fig_correlation), the shaded output `19` has a $2 \times 2$ receptive
field covering the top-left four pixels of $\mathbf{X}$. Now stack a *second*
$2 \times 2$ convolutional layer on top of the $2 \times 2$ output $\mathbf{Y}$
to produce a single scalar $z$: $z$ depends on all four elements of $\mathbf{Y}$,
which together depend on all nine elements of $\mathbf{X}$. Stacking layers
expands the receptive field smoothly with depth.

How quickly does it grow? Each $k \times k$ convolutional layer reaches $k - 1$
pixels farther than a single element of its input, so stacking $L$ layers with
kernel sizes $k_1, \ldots, k_L$ yields a receptive field of side length

$$r = 1 + \sum_{i=1}^{L} (k_i - 1).$$

For a stack of $L$ consecutive $3 \times 3$ layers, each layer adds 2 pixels,
covering $(2L + 1) \times (2L + 1)$ inputs: $5 \times 5$ after two layers and
$7 \times 7$ after three ([Figure: Receptive field of one unit after three one-dimensional layers with…](#fig_conv_receptive_field)). This linear
growth is actually a blessing rather than a reason to reach for huge kernels:
three stacked $3 \times 3$ layers achieve the same $7 \times 7$ receptive field
as a single $7 \times 7$ layer using far fewer parameters ($3 \times 9 = 27$
weights vs. 49 per channel pair) while interleaving three nonlinearities instead
of one.

![Receptive field of one unit after three one-dimensional layers with kernel size 3. Shaded cells are the units that the top unit depends on, and the lines connect each of them to its inputs. Each layer widens the receptive field by 2, to 7 inputs.](img/conv-receptive-field.svg)

<a id="fig_conv_receptive_field" name="fig_conv_receptive_field"></a>

#### Effective Receptive Fields <a id="effective-receptive-fields" name="effective-receptive-fields"></a>

Keep in mind that $r$ measures the *theoretical* receptive field (every input
pixel with *any* path to an output unit) without saying how strongly each pixel
actually contributes. Measuring input gradients directly,
Luo et al. (2016) showed that the *effective* receptive field
decays sharply away from the center in a roughly Gaussian bell curve, in both
untrained and trained networks. Deep units can theoretically see far across the
image, but their sensitivity concentrates heavily near the center.

Counting paths explains the bell shape. An input at the edge of the receptive
field reaches the output unit along a single chain of connections, whereas the
center input can take many routes through the layers in between.
[Figure: Number of paths from each unit to the top unit of Figure: Receptive…](#fig_conv_rf_paths) counts them for the tower of
[Figure: Receptive field of one unit after three one-dimensional layers with…](#fig_conv_receptive_field): the center input has seven paths to the top
unit and each edge input has one. If all weights have a similar magnitude, the
influence of an input grows with its number of paths.

![Number of paths from each unit to the top unit of Figure: Receptive field of one unit after three one-dimensional layers with… (three one-dimensional layers with kernel size 3). Each count is the sum of the counts of the units that the cell feeds. Darker cells have more paths than the other cells of their layer, and the bars repeat the counts of the input row: 1, 3, 6, 7, 6, 3, 1.](img/conv-rf-paths.svg)

<a id="fig_conv_rf_paths" name="fig_conv_rf_paths"></a>

Two practical gaps remain in our basic layer: every unpadded convolution shrinks
spatial dimensions while under-sampling border pixels, and a single kernel
detects only one pattern. We address spatial sizing and borders next in
[Section 6.3](#sec_padding), and multi-channel feature maps in [Section 6.4](#sec_channels).

### Summary <a id="summary-2" name="summary-2"></a>

A convolutional layer applies two-dimensional cross-correlation with a learned
kernel plus a scalar bias, sliding the kernel across every valid window of the
input. A simple $1 \times 2$ finite-difference kernel `[1, -1]` detects vertical
edges anywhere in an image, and gradient descent recovers those exact weights
from input–output data alone, just as deep CNNs learn entire hierarchies of
filters end to end. Mathematical convolution flips the kernel, making no
difference once kernels are learned. A convolution can be evaluated as a single
matrix multiplication (*im2col*), and stacking $L$ convolutional
layers widens each unit's receptive field linearly by $k_i - 1$ per layer.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. [code] **Hand-designed kernels.** Design some kernels manually.
    1. Given a directional vector $\mathbf{v} = (v_1, v_2)$, derive an
       edge-detection kernel that detects edges orthogonal to $\mathbf{v}$,
       i.e., edges in the direction $(v_2, -v_1)$.
    1. Derive a finite difference operator for the second derivative.
       Which structures in images respond most strongly to it?
    1. What is the minimum size of a kernel to obtain a derivative of
       order $d$?
    1. How would you design a blur kernel? Why might you want to use such
       a kernel?
    1. Load a photograph, convert it to one channel, and downsample it to
       about $100 \times 100$ pixels (`corr2d` loops in Python). Apply the
       edge detector, the blur kernel, and the sharpening kernel "twice
       the identity minus the blur", and display each result next to the
       original. What does the edge map of a photograph show that the
       edge map of the black band could not?

    *Adapted from Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks notebook.*

2. [code] **Convolution as a banded matrix.** The patch matrix of
   [Convolution as Matrix Multiplication](#subsec_conv_matmul) unfolds the input. The opposite
   construction unrolls the kernel. Let $\mathbf{X}$ be a $4 \times 4$
   input, $\mathbf{K}$ a $3 \times 3$ kernel, and $\textrm{vec}(\cdot)$
   the row-by-row flattening.
    1. Construct the $4 \times 16$ matrix $\mathbf{W}$ with
       $\mathbf{W}\\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$,
       where $\mathbf{Y}$ is the cross-correlation of $\mathbf{X}$ with
       $\mathbf{K}$. How many nonzero entries does each row have, and how
       many distinct values appear in $\mathbf{W}$?
    1. Build $\mathbf{W}$ in code from `K` and confirm that the product
       reproduces `corr2d(X, K)`.
    1. For an $n \times n$ input and a $k \times k$ kernel, count the
       entries of $\mathbf{W}$ stored as a dense array, the nonzero
       entries of $\mathbf{W}$, and the entries of the patch matrix. How
       does each count grow with $n$?
    1. Keep the sparsity pattern of $\mathbf{W}$ but give every row its
       own $k^2$ values. The result is a locally connected layer: the
       fourth-order tensor $\mathsf{V}$ of [Section 6.1](#sec_why-conv) in
       $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$,
       restricted to a $k \times k$ window of offsets $(a, b)$ before
       translation equivariance ties the weights. For an $n \times n$
       input, count the parameters of this layer, of a fully connected
       layer with the same input and output shapes, and of the
       convolution.

    *Adapted from CMU 11-785,
    [Homework 2 Part 1](https://deeplearning.cs.cmu.edu/S21/index.html).*

3. [code] **Effective receptive field.** ● The theoretical receptive
   field $r$ of this section bounds which inputs *can* influence an
   output; the effective receptive field measures how much
   they actually do (Luo et al., 2016). Build a stack of $L$
   single-channel $3 \times 3$ convolutional layers with no
   padding, no bias, and no nonlinearity on a $32 \times 32$ input, using
   the built-in layer of [Learning a Kernel](#subsec_learning_kernel). Draw every
   kernel entry independently from a standard normal distribution.
    1. For $L = 3$ and a single draw of the kernels, backpropagate a unit
       gradient from an output unit near the center of the last layer to
       the input and plot the magnitude of the input gradient. Compare its
       support with the $7 \times 7$ theoretical receptive field, and say
       where the magnitude is largest.
    1. Average the squared input gradient over 500 draws of the kernels,
       for $L = 3$ and for $L = 10$. Sum each averaged map over its rows
       and normalize the resulting column profile to sum to one. How does
       the ratio of the profile's standard deviation to the theoretical
       side length $2L + 1$ change with depth?
    1. [Figure: Number of paths from each unit to the top unit of Figure: Receptive…](#fig_conv_rf_paths) counts the paths for $L = 3$ in one
       dimension. Show that for general $L$ the expected squared input
       gradient, summed over rows, is proportional to the convolution of
       $L$ copies of the vector $(1, 1, 1)$. Derive how the standard
       deviation of the normalized profile grows with $L$.

4. [code] **Backward pass of a convolution.** ● Let $\mathbf{Y}$ be the
   single-channel cross-correlation of an input $\mathbf{X}$ with a kernel
   $\mathbf{K}$, as computed by `corr2d`, and let $\ell$ be a scalar loss
   that depends on $\mathbf{X}$ and $\mathbf{K}$ only through $\mathbf{Y}$.
    1. Derive $\partial \ell/\partial \mathbf{K}$ and
       $\partial \ell/\partial \mathbf{X}$ in terms of
       $\partial \ell/\partial \mathbf{Y}$, in the style of the
       backpropagation equations of [Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop).
    1. Implement your expression for $\partial \ell/\partial \mathbf{K}$
       without automatic differentiation for the loss
       $\ell = \sum_{i,j} G_{ij} Y_{ij}$, where $\mathbf{G}$ is a fixed
       random matrix of the shape of $\mathbf{Y}$. Compare it with a
       centered finite-difference gradient with step size $10^{-2}$ on a
       small random `X` and `K`, and report the largest relative error.
    1. Check your expression for $\partial \ell/\partial \mathbf{K}$
       against the kernel gradient that automatic differentiation
       computes in the experiment of [Learning a Kernel](#subsec_learning_kernel).

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6, and Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks notebook.*

[Discussions](https://d2l.discourse.group/t/66)

## Padding, Stride, and Dilation <a id="sec_padding" name="sec_padding"></a>

An unpadded $k \times k$ convolution shrinks its input by $k - 1$ pixels along
each axis ([Section 6.2](#sec_conv_layer)). Across ten $5 \times 5$ layers, a
$240 \times 240$ image shrinks to $200 \times 200$, discarding 30% of its area
along the borders. Yet keeping every layer at full resolution with stride 1 has
the opposite problem: each $3 \times 3$ layer widens a unit's receptive field by
only two pixels, requiring over a hundred layers to span a $224 \times 224$
image. And in dense prediction tasks like semantic segmentation, we want *both*
a wide field of view and full spatial resolution without the quadratic cost of
huge kernels.

Three geometric controls navigate these trade-offs: *padding* surrounds the
input with a border so kernels can center on edge pixels and preserve spatial
dimensions; *stride* steps the window by more than one pixel to downsample
feature maps and accelerate receptive-field growth; and *dilation* spaces kernel
weights apart so a small kernel spans a wider footprint at full resolution.
<a id="padding-and-strides-padding-and-stride" name="padding-and-strides-padding-and-stride"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Padding <a id="padding" name="padding"></a>

#### Boundary Pixels <a id="boundary-pixels" name="boundary-pixels"></a>

Even before successive layers trim away the perimeter of an image, pixels near
the border are heavily underutilized. [Figure: Number of windows that contain each pixel when a $1\times 1$…](#img_conv_reuse) counts how many
sliding windows cover each pixel for an unpadded convolution. With a
$k\times k$ kernel, any interior pixel at least $k-1$ steps from every border
participates in $k^2$ windows, whereas an edge pixel appears in at most $k$
windows and a corner pixel in only one. For a $5\times 5$ kernel, an interior
pixel contributes to 25 output locations while a corner pixel contributes to
just one, meaning that an object near the corner barely registers in the next
layer. Without intervention, each layer draws disproportionately from the
center of its input.

![Number of windows that contain each pixel when a $1\times 1$, $2\times 2$, or $3\times 3$ kernel slides over a large input without padding. Interior pixels are covered $k^2$ times, corner pixels once. Each stretched cell stands for all pixels at that distance from the border, however many there are.](img/conv-reuse.svg)

<a id="img_conv_reuse" name="img_conv_reuse"></a>

#### Zero Padding <a id="zero-padding" name="zero-padding"></a>

The simplest remedy is to surround the input with a border of extra filler
pixels (typically zeros) before sliding the kernel across it, a technique known
as *padding*. In [Figure: Two-dimensional cross-correlation with one pixel of zero padding on…](#img_conv_pad), adding one row of zeros to the top
and bottom and one column to the left and right expands a $3\times 3$ input
into a $5\times 5$ grid, allowing a $2\times 2$ kernel to produce a
$4\times 4$ output rather than a $2\times 2$ one. The shaded upper-left output
element combines three padded zeros with the corner of the original input:
$0\times0+0\times1+0\times2+0\times3=0$.

![Two-dimensional cross-correlation with one pixel of zero padding on every side.](img/conv-pad.svg)

<a id="img_conv_pad" name="img_conv_pad"></a>

Following the convention used in deep learning frameworks, we count padding
per side: $p_\textrm{h}$ rows added above and $p_\textrm{h}$ below the input,
and $p_\textrm{w}$ columns added to the left and to the right. The padded
input then has shape
$(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$, yielding
an output of shape

$$(n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}+1).$$

Each row of padding on either side adds one row to the output, and each column
adds one column. Because the kernel removes $k_\textrm{h}-1$ rows and
$k_\textrm{w}-1$ columns, setting $p_\textrm{h}=(k_\textrm{h}-1)/2$ and
$p_\textrm{w}=(k_\textrm{w}-1)/2$ preserves the exact input height and width.
This is by far the most common choice in practice: a stack of shape-preserving
layers maintains the same spatial resolution at every depth, making network
architectures much easier to design and reason about.

Notice that dividing $k-1$ by two explains why CNNs almost always use odd
kernel sizes, such as 1, 3, 5, or 7, paired with paddings of 0, 1, 2, or 3.
An odd kernel has a well-defined center pixel, so symmetric padding places the
window computing output `Y[i, j]` directly centered on input pixel `X[i, j]`,
keeping the input and output grids aligned. For an even kernel, $k_\textrm{h}-1$
is odd, so preserving the spatial dimensions requires asymmetric padding (one
extra row on one side compared to the other) and shifts the output grid by
half a pixel relative to the input.

To verify these output-shape formulas in code, we first define a small helper.
Because built-in convolutional layers expect four-dimensional inputs carrying
batch and channel axes, `comp_conv2d` inserts two singleton dimensions around
a 2D input, applies the layer, and strips those extra dimensions from the
result.

<a id="padding-and-strides-zero-padding-1" name="padding-and-strides-zero-padding-1"></a>

```python
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(X.reshape((1, 1) + X.shape))  # input (1, 1, h, w)
    return Y.reshape(Y.shape[2:])
```

For a $3\times 3$ kernel, shape-preserving padding requires $p = (3-1)/2 = 1$
(`padding=1` in code). Applying this layer to an $8\times 8$ input should
leave the spatial shape unchanged at $8\times 8$.

<a id="padding-and-strides-padding-1" name="padding-and-strides-padding-1"></a>

```python
X = torch.rand(size=(8, 8))
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1)
comp_conv2d(conv2d, X).shape
```

#### Padding Values <a id="subsec_padding_values" name="subsec_padding_values"></a>

Zero padding implicitly assumes that the image is surrounded by black pixels
outside its frame. More formally, padding specifies a *boundary condition*: a
rule for supplying values beyond the image border where no measurement exists.
To see how zero padding affects the output, let us pad a uniform $5\times 5$
image of all ones with one pixel of zeros on each side and cross-correlate it
with a $3\times 3$ kernel of all ones using `corr2d` from
[Section 6.2](#sec_conv_layer). Each output entry then counts how many true image
pixels fall inside its window.

<a id="padding-and-strides-padding-values" name="padding-and-strides-padding-values"></a>

```python
img = d2l.ones((5, 5))
d2l.corr2d(F.pad(img, (1, 1, 1, 1)), d2l.ones((3, 3)))
```

The interior outputs equal 9, edge outputs drop to 6, and corner outputs drop
to 4: even though the original image is completely uniform, the layer sees a
dark frame around it. That artificial frame propagates inward through
subsequent layers, which can learn to use it as an implicit positional cue; at
the same time, boundary artifacts can create blind spots near the edges where
the network responds weakly (Alsallakh et al., 2020). Two
common alternatives avoid introducing zeros: *reflect padding* mirrors pixels
across the border, while *replicate padding* repeats the border values
outward. Both map a constant image to a constant output, making them popular
in image-generation and restoration networks where border darkening would
appear directly in the generated pixels. In classification networks, however,
zero padding remains the standard choice because it is simple and can be
applied implicitly by fast kernels without allocating a larger padded tensor.

### Stride <a id="stride" name="stride"></a>

#### Strided Convolution <a id="strided-convolution" name="strided-convolution"></a>

Keeping a $224\times 224$ image at full resolution throughout a network is
both expensive and slow to aggregate global context: every channel contains
50,176 spatial positions per layer, and since each $3\times 3$ convolution
expands a unit's view by only two pixels, more than 100 layers would be needed
before a single unit could see the entire image. Stepping the convolution
window across the input in larger increments solves both problems at once,
reducing the spatial resolution and shrinking the depth needed for global
context.

Until now, our sliding window has advanced one pixel at a time across each
row and down each column. We call the step size along the height and width the
*stride*. With vertical stride $s_\textrm{h}$ and horizontal stride
$s_\textrm{w}$, the layer evaluates the kernel only at every $s_\textrm{h}$-th
row and every $s_\textrm{w}$-th column, cutting the number of output elements
by roughly a factor of $s_\textrm{h} s_\textrm{w}$. [Figure: Cross-correlation with strides of 3 and 2 for height and width…](#img_conv_stride)
illustrates a vertical stride of 3 and a horizontal stride of 2 on the padded
input from [Figure: Two-dimensional cross-correlation with one pixel of zero padding on…](#img_conv_pad) (an asymmetric choice that makes the two
axes easy to distinguish). Each shaded output matches the color of the window
that produced it: the blue entry equals
$0\times0+0\times1+1\times2+2\times3=8$ from a window shifted two columns to
the right of the first, and the orange entry equals
$0\times0+6\times1+0\times2+0\times3=6$ from a window shifted three rows down.
Stepping two more columns to the right would push the window past the right
edge of the padded input, leaving two outputs per row.

![Cross-correlation with strides of 3 and 2 for height and width, respectively. Each shaded output has the color of the window that produces it.](img/conv-stride.svg)

<a id="img_conv_stride" name="img_conv_stride"></a>

To determine the output height in general, note that the window starts at row 0
of the padded input and must fit entirely within the
$n_\textrm{h}+2p_\textrm{h}$ padded rows. Its valid starting rows are
$0, s_\textrm{h}, 2s_\textrm{h}, \ldots$ up to
$n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$. Applying the same reasoning to
the width gives an output shape of

$$\left(\left\lfloor\frac{n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}}{s_\textrm{h}}\right\rfloor+1\right)\times\left(\left\lfloor\frac{n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}}{s_\textrm{w}}\right\rfloor+1\right).$$

Here the floor term counts how many full steps the window can take after its
initial placement, and the $+1$ accounts for that starting position. Checking
[Figure: Cross-correlation with strides of 3 and 2 for height and width…](#img_conv_stride) yields $\lfloor 3/3\rfloor+1=2$ rows and
$\lfloor 3/2\rfloor+1=2$ columns, and setting $s_\textrm{h}=s_\textrm{w}=1$
recovers our earlier padding formula. When we pair stride with
shape-preserving padding ($2p_\textrm{h}=k_\textrm{h}-1$), the output height
simplifies to
$\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$:
a stride of $s$ divides the spatial resolution by $s$, rounding up.

A very common downsampling layer, used throughout the ResNet family
([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)), is a $3\times 3$ convolution with padding 1 and
stride 2. Applied to our $8\times 8$ input, it halves both spatial dimensions
to $4\times 4$.

<a id="padding-and-strides-stride-1" name="padding-and-strides-stride-1"></a>

```python
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1, stride=2)
comp_conv2d(conv2d, X).shape
```

Height and width need not share the same kernel size, padding, or stride; the
output-shape formula applies independently to each axis.

An important special case occurs when the stride equals the kernel size and
padding is zero: the windows then partition the input into non-overlapping
tiles. For instance, a $16\times 16$ convolution with stride 16 splits a
$224\times 224$ image into a $14\times 14$ grid of patches and projects each
patch to a vector of channel outputs. This *patchify* stem is how vision
transformers convert images into sequences of tokens, and several modern CNNs
open with the same operation.

When height and width share the same settings, we drop the subscripts and
simply write $p$ and $s$. Unless specified otherwise, a convolutional layer
defaults to stride 1 and zero padding ($p=0$).

#### Stride and the Receptive Field <a id="subsec_stride_rf" name="subsec_stride_rf"></a>

In [Section 6.2](#sec_conv_layer), we saw that at stride 1 each $k\times k$ layer
expands the receptive field by $k-1$ pixels per axis, producing only linear
growth with depth. Stride accelerates this growth dramatically. After a layer
with stride 2, adjacent entries in its output correspond to locations two
pixels apart in the original image; consequently, a subsequent $3\times 3$
kernel widens the receptive field by $(3-1)\cdot 2=4$ input pixels rather than
2. More generally, a single step in the input to layer $i$ spans
$\prod_{j\lt i} s_j$ pixels of the original image, so a unit at the top of an
$L$-layer stack with kernel sizes $k_i$ and strides $s_i$ has a receptive
field of width

$$r = 1 + \sum_{i=1}^{L} (k_i - 1) \prod_{j=1}^{i-1} s_j,$$

<p align="right">(6.3.1)</p>

<a id="eq_receptive_field" name="eq_receptive_field"></a>

where the empty product for $i = 1$ is defined as 1. Each layer contributes
the span of its kernel measured in original image pixels; setting all strides
to 1 reduces every term to $k_i-1$, recovering the linear count from
[Section 6.2](#sec_conv_layer). Notice that padding does not enter the formula:
padding determines which output locations exist, not how wide a patch each
unit observes. Comparing two three-layer stacks of $3\times 3$ convolutions,
strides $(1, 1, 1)$ give $r = 1+2+2+2 = 7$, whereas strides $(2, 2, 1)$ more
than double the reach to $r = 1+2+4+8 = 15$.

Because each stride multiplies the effective reach of every layer above it,
the receptive field grows geometrically whenever downsampling continues. After
five stride-2 stages (typical in image classifiers operating on
$224\times 224$ inputs), a single step in the feature map spans 32 input
pixels, enabling top-level units to view the entire image in only a handful of
layers.

### Dilation <a id="sec_dilation" name="sec_dilation"></a>

#### Dilated Convolution <a id="dilated-convolution" name="dilated-convolution"></a>

Strided convolutions buy a wide receptive field at the expense of spatial
resolution. For some tasks, however, we want both a wide context and an output
at every input pixel. Simply enlarging the kernel would give a wider view, but
its parameter count and compute cost grow quadratically with kernel size.
Whereas padding and stride control *where* the kernel is placed, dilation
modifies the *spacing of the kernel itself*: a *dilated convolution*
(Yu, 2016) inserts gaps between adjacent weights so that they are
evaluated $d$ pixels apart, where $d$ is the *dilation* rate. A $k\times k$
kernel with dilation $d$ still contains only $k^2$ learnable weights, yet
spans an *effective kernel size* of

$$k' = k + (k-1)(d-1) = d(k-1)+1$$

pixels along each axis, skipping $d-1$ pixels between consecutive taps. Setting
$d=1$ recovers the ordinary dense convolution. [Figure: A $3\times 3$ kernel at dilation 1 and dilation 2](#fig_conv_dilation)
contrasts a $3\times 3$ kernel at $d=1$ and $d=2$: at dilation 2, the same
nine weights cover a $5\times 5$ footprint by sampling every other pixel,
while still requiring only nine multiplications per output location.

![A $3\times 3$ kernel at dilation 1 and dilation 2. At dilation 2 its nine weights span a $5\times 5$ footprint.](img/arch-conv-dilation.svg)

<a id="fig_conv_dilation" name="fig_conv_dilation"></a>

As far as output dimensions are concerned, a dilated kernel behaves identically
to a dense kernel of size $k'$. Replacing $k$ with $k' = d(k-1)+1$ in our
strided formula yields a single unified expression for the output size along
an axis with arbitrary padding, stride, and dilation:

$$\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1,$$

<p align="right">(6.3.2)</p>

<a id="eq_conv_output_shape" name="eq_conv_output_shape"></a>

which applies independently to height and width with their respective
parameters $n$, $k$, $p$, $s$, and $d$. Setting $d=1$ reproduces the strided
formula, and setting $s=1$ and $p=0$ brings us all the way back to $n-k+1$.
On our $8\times 8$ input, a $3\times 3$ kernel with dilation 2 should therefore
produce the same $4\times 4$ output shape as a dense $5\times 5$ kernel.

<a id="padding-and-strides-dilation" name="padding-and-strides-dilation"></a>

```python
conv2d = nn.LazyConv2d(1, kernel_size=3, dilation=2)
conv5 = nn.LazyConv2d(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

#### Dilation and the Receptive Field <a id="dilation-and-the-receptive-field" name="dilation-and-the-receptive-field"></a>

At stride 1, a dilated layer widens the receptive field by $k'-1 = d(k-1)$
pixels, so [Eq. 6.3.1](#eq_receptive_field) still holds once each $k_i$ is replaced
by its effective size $k'_i$. If we double the dilation rate at each layer,
$d_i = 1, 2, 4, \ldots, 2^{L-1}$, a stack of $L$ layers with $3\times 3$
kernels attains a receptive field of width
$1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$. Just like a strided stack, its
receptive field grows exponentially with depth, yet every layer retains the
full spatial resolution of the input.

[Figure: Receptive field of the top unit of three stacked layers with kernel…](#fig_conv_rf_towers) illustrates these two strategies side by side.
Panel (a) shows our strided stack with strides $(2, 2, 1)$: the three layers
add $2$, $4$, and $8$ pixels to the top unit's view, reaching 15 input pixels
in total. Panel (b) achieves the exact same 15-pixel receptive field using
stride 1 and dilations $(1, 2, 4)$, wiring the top unit to the input through
the identical pattern of connections. The sole difference is spatial density:
the strided stack retains only every fourth spatial position, whereas the
dilated stack evaluates all of them. Indeed, without padding and with shared
weights, the strided stack's output is simply every fourth entry of the
dilated stack's output, even when elementwise nonlinearities are applied after
every layer. That makes dilated convolutions especially valuable for *dense
prediction* tasks such as semantic segmentation, where we must assign a class
label to every pixel while still drawing on broad surrounding context
(Yu, 2016). The tradeoff is computation and memory, because every
layer must process full-resolution feature maps; an alternative is to
downsample with strides and later recover spatial resolution using learned
upsampling layers such as the transposed convolution of
[Transposed Convolution](28_chapter_computer-vision.md#sec_transposed_conv).

![Receptive field of the top unit of three stacked layers with kernel size 3, in one dimension. Cells are the positions each layer computes, shaded cells those the top unit depends on, and lines the kernel's taps. (a) Strides 2, 2, 1: layer 1 keeps every second position, layers 2 and 3 every fourth. (b) Stride 1 with dilations 1, 2, 4: every layer keeps all positions. Both top units see the same 15 input pixels.](img/conv-rf-towers.svg)

<a id="fig_conv_rf_towers" name="fig_conv_rf_towers"></a>

So far, every example in this section has operated on a single-channel input
with a single kernel. Real-world images contain multiple color channels, and
useful hidden layers detect dozens or hundreds of distinct patterns at once.
We lift both restrictions in [Section 6.4](#sec_channels).

### Summary <a id="summary-3" name="summary-3"></a>

Without padding, a convolution shrinks its input by $k-1$ pixels along each
axis and samples border pixels in far fewer windows than interior ones. Adding
$(k-1)/2$ pixels of padding to each side of an odd kernel preserves the input
shape and keeps each output centered on its corresponding input pixel, though
zero padding introduces a boundary condition that deep layers can detect.
Using a stride $s \gt  1$ evaluates only every $s$-th window position, reducing
spatial resolution and computation by roughly a factor of $s$ per axis while
causing the receptive field of higher layers to grow geometrically. Finally,
dilation $d$ spaces a kernel's weights across an effective footprint of
$d(k-1)+1$, expanding the receptive field exponentially at full resolution
without adding parameters. All three mechanisms are captured by a single
output-shape formula, [Eq. 6.3.2](#eq_conv_output_shape).

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. [code] **Mirror padding.** Mirror padding, also called reflect padding,
   extends a tensor by reflecting its entries about the border without
   repeating the border entry: padding the vector $(1, 2, 3)$ by one entry
   on each side gives $(2, 1, 2, 3, 2)$.
    1. Implement mirror padding by one entry on every side of a
       two-dimensional tensor, and check the result by hand on a
       $3 \times 3$ tensor with distinct entries.
    1. Repeat the computation of [Padding Values](#subsec_padding_values) with
       mirror padding instead of zero padding, and explain the result.
    1. Take the $5\times 5$ ramp $x_{ij} = j$ and the $3\times 3$ kernel
       whose entries all equal $\frac{1}{9}$. Show that in the interior the
       output equals the input. Compute the outputs in the first and last
       columns under zero padding and under mirror padding, and find a way
       to pad that reproduces the ramp exactly.

2. **Dilation and gridding.** A network stacks four $3 \times 3$
   convolutions with stride 1. The doubling dilation schedule
   $(1, 2, 4, 8)$ gives one output element a receptive field of side $31$.
   Compare it with the constant schedule $(4, 4, 4, 4)$.
    1. Use [Eq. 6.3.1](#eq_receptive_field), with each kernel replaced by its
       effective size, to compute the receptive field of the constant
       schedule.
    1. For each schedule, determine which pixels inside the receptive
       field the output actually depends on, and count them. A schedule
       whose output depends only on a sparse lattice within its receptive
       field is said to exhibit *gridding*.
    1. Give one reason gridding is harmful for dense prediction tasks such
       as segmentation.
    1. ● State a condition on the dilations $d_1, \ldots, d_L$ of a stack
       of $3 \times 3$ convolutions with stride 1 that guarantees that the
       output depends on every pixel of its receptive field, and show that
       the condition suffices.

3. **Strides versus dilations.** Consider the two one-dimensional stacks of
   [Figure: Receptive field of the top unit of three stacked layers with kernel…](#fig_conv_rf_towers), without padding, with kernels
   $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$ of size 3 shared by both
   stacks and an elementwise nonlinearity after every layer.
    1. Write the output of each stack at position $i$ as a function of the
       input, and show that the output of the strided stack at position $i$
       equals the output of the dilated stack at position $4i$.
    1. For an input of length $n$, count the multiplications each stack
       performs, ignoring the border.
    1. Generalize the first part: which dilations reproduce a stack with
       strides $s_1, \ldots, s_L$?

4. **Shapes through a stem.** A $224\times 224$ image passes through four
   layers: a $7\times 7$ convolution with padding 3 and stride 2, a
   $3\times 3$ convolution with padding 1 and stride 2, and two
   $3\times 3$ convolutions with padding 1 and stride 1.
    1. Give the height of the output of every layer.
    1. Use [Eq. 6.3.1](#eq_receptive_field) to compute the receptive field of a
       unit of the last layer. What fraction of the image's width does it
       see?
    1. Replace the first two layers by a single $4\times 4$ convolution
       with stride 4 and no padding, the patchify layer of this section.
       Give the output height and the receptive field again. Do neighboring
       windows of the first layer still overlap?

[Discussions](https://d2l.discourse.group/t/68)

## Multiple Input and Multiple Output Channels <a id="sec_channels" name="sec_channels"></a>

So far our convolutions have mapped a single 2D grid to a single 2D grid. Real
images and hidden representations have multiple *channels* on both sides: an RGB
photograph is a $3 \times h \times w$ tensor (requiring cross-channel comparisons
to detect a red-on-green boundary of equal luminance), and a hidden layer
extracts dozens or hundreds of distinct feature maps in parallel.

As derived in [Section 6.1](#sec_why-conv), a layer
with $c_\textrm{i}$ input channels and $c_\textrm{o}$ output channels maintains
one $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ kernel per output
channel, cross-correlating across all input channels and summing the results. In
this section, we implement multi-channel convolutions, account for their
parameter, FLOP, and activation-memory costs (governed by the product
$c_\textrm{i} c_\textrm{o}$), and introduce $1 \times 1$ bottleneck convolutions.
<a id="channels-multiple-input-and-multiple-output-channels" name="channels-multiple-input-and-multiple-output-channels"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Multiple Input Channels <a id="multiple-input-channels" name="multiple-input-channels"></a>

Let us begin with the input side. When the input contains $c_\textrm{i}$
channels, the kernel must supply one $k_\textrm{h}\times k_\textrm{w}$ filter
for each input channel, giving a third-order kernel tensor of shape
$c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. We cross-correlate
every input channel $\mathbf{X}_c$ with its corresponding kernel slice
$\mathbf{K}_c$ using two-dimensional cross-correlation ([Section 6.2](#sec_conv_layer),
computed by `corr2d`) and sum the $c_\textrm{i}$ intermediate grids:

$$\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c.$$

Each entry of the resulting two-dimensional output is therefore a weighted sum
over the same spatial window across all input channels, combining
$c_\textrm{i} k_\textrm{h} k_\textrm{w}$ scalar products.
[Figure: Cross-correlation with two input channels: one cross-correlation per…](#fig_conv_multi_in) illustrates this calculation for two input
channels, where the shaded upper-left output entry equals
$(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$.

![Cross-correlation with two input channels: one cross-correlation per channel, then a sum.](img/conv-multi-in.svg)

<a id="fig_conv_multi_in" name="fig_conv_multi_in"></a>

Summing across channels is precisely what allows a kernel to compare
information carried by different channels, such as color. Consider a
$1\times 1$ kernel with weight $+1$ on the red channel and $-1$ on the green
channel: at every pixel it computes red minus green, producing positive values
in red regions, negative values in green regions, and zero in neutral gray
regions regardless of brightness. Wherever its sign flips between adjacent
pixels, a red region meets a green one, even if both regions have identical
luminance, in which case a grayscale brightness filter would see no edge at
all.

Implementing multi-input cross-correlation translates the formula directly
into Python: we call `corr2d` once per channel and sum the results.

<a id="channels-multiple-input-channels-1" name="channels-multiple-input-channels-1"></a>

```python
def corr2d_multi_in(X, K):
    """Cross-correlate each channel of X with its channel of K and add."""
    return sum(d2l.corr2d(x, k) for x, k in zip(X, K))
```

Let us verify the implementation on the input and kernel tensors from
[Figure: Cross-correlation with two input channels: one cross-correlation per…](#fig_conv_multi_in); the upper-left output entry should be 56.

<a id="channels-multiple-input-channels-2" name="channels-multiple-input-channels-2"></a>

```python
X = d2l.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
               [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
K = d2l.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])

corr2d_multi_in(X, K)
```

### Multiple Output Channels <a id="subsec_multi-output-channels" name="subsec_multi-output-channels"></a>

No matter how many input channels it reads, a single multi-input kernel
produces just one two-dimensional *feature map*
([Channels](#subsec_why-conv-channels)). To extract $c_\textrm{o}$ distinct
feature maps simultaneously, a convolutional layer maintains $c_\textrm{o}$
such kernels, each of shape
$c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$. Stacking them along a
new axis yields a fourth-order kernel tensor of shape
$c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$,
where output channel $o$ is given by

$$\mathbf{Y}_o = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}, \quad o = 1, \ldots, c_\textrm{o}.$$

Notice that every output channel connects to *every* input channel through its
own $k_\textrm{h}\times k_\textrm{w}$ slice $\mathbf{K}_{o,c}$; this dense
all-to-all channel wiring is the primary driver of the layer's computational
cost. Adding a scalar bias $u_o$ per output channel recovers the multi-channel
convolutional layer derived in [Section 6.1](#sec_why-conv). In typical CNN architectures, the number of
channels grows as spatial resolution shrinks via strides or pooling, trading
fine-grained spatial layout for richer, jointly learned feature descriptions
at each location.

PyTorch stores kernels channels-first as $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$.
To implement multi-channel output cross-correlation, we iterate over the
output kernels, apply `corr2d_multi_in` to each, and stack the resulting
feature maps along axis 0.

<a id="channels-multiple-output-channels-1" name="channels-multiple-output-channels-1"></a>

```python
def corr2d_multi_in_out(X, K):
    """Apply corr2d_multi_in once per output channel of K and stack."""
    return d2l.stack([corr2d_multi_in(X, k) for k in K], 0)
```

Let us test this function by stacking `K`, `K + 1`, and `K + 2` into a kernel
tensor with three output channels.

<a id="channels-multiple-output-channels-2" name="channels-multiple-output-channels-2"></a>

```python
K = d2l.stack((K, K + 1, K + 2), 0)
K.shape
```

Applying `corr2d_multi_in_out` to our two-channel input `X` and the stacked
$3 \times 2 \times 2 \times 2$ kernel `K` produces a three-channel output
tensor of shape $(3, 2, 2)$.

<a id="channels-multiple-output-channels-3" name="channels-multiple-output-channels-3"></a>

```python
corr2d_multi_in_out(X, K)
```

The first output channel matches our earlier result because its kernel is the
original `K`. We can verify the second channel by mental arithmetic: adding 1
to every kernel weight increases each output entry by the sum of all elements
in its receptive window across both input channels. For the upper-left window
that sum is 20, so the second channel begins at $56 + 20 = 76$.

#### Parameters and Cost <a id="parameters-and-cost" name="parameters-and-cost"></a>

Adding channels gives a network expressive power, but it also scales up memory
and computation rapidly. Including one scalar bias per output channel, a
convolutional layer contains

$$c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$$

learnable parameters. Near the input of a network, this number is modest: the
$3\times 3$ layer mapping 3 RGB channels to 64 channels in
[Section 6.1](#sec_why-conv) has only 1,792 parameters. Deeper inside the network,
however, channel counts grow large: a $3\times 3$ layer mapping 256 channels
to 256 channels requires 589,824 weights plus 256 biases.

Turning to computational cost, each output element requires one multiply-add
for every weight in its output channel ($c_\textrm{i} k_\textrm{h} k_\textrm{w}$
in all). Across an output feature map of spatial size
$h_\textrm{o}\times w_\textrm{o}$ and $c_\textrm{o}$ output channels, the
layer performs

$$h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$$

multiply-adds. Applied to a $56\times 56$ feature map, our 256-to-256 layer
executes $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ multiply-adds for a
single image. Both parameter count and arithmetic cost scale with the product
$c_\textrm{i} c_\textrm{o}$, meaning that doubling the width of every layer
quadruples both. Because the same weights are reused at every spatial
location, arithmetic cost also scales directly with the output area
$h_\textrm{o} w_\textrm{o}$.

A third resource cost is just as important during training yet easily
overlooked: *activation memory*. To compute gradients in the backward pass,
the framework must retain each layer's output activations, storing
$h_\textrm{o} w_\textrm{o} c_\textrm{o}$ numbers per training example
([Memory During Training](10_chapter_builders-guide.md#subsec_memory_during_training)). Unlike parameter memory, activation
memory is largest in the *earliest* layers, where spatial resolution is
highest even though parameter counts are tiny. For example, a 3-to-64 layer
producing a $224\times 224$ output must cache
$224^2\cdot 64 \approx 3.2\times 10^6$ activations per example, nearly two
thousand times more numbers than its 1,792 parameters.

### The $1\times 1$ Convolution <a id="subsec_1x1" name="subsec_1x1"></a>

At first glance, a $1\times 1$ convolution ($k_\textrm{h} = k_\textrm{w} = 1$)
might look pointless: because its spatial window covers only a single pixel,
it cannot detect edges, corners, or any other pattern spanning neighboring
locations. When multiple channels are present, however, it performs a very
useful operation, just as our red-minus-green color filter did earlier. At
every spatial coordinate $(i, j)$, a $1\times 1$ convolution multiplies the
$c_\textrm{i}$-dimensional channel vector by a shared
$c_\textrm{o}\times c_\textrm{i}$ weight matrix to produce a
$c_\textrm{o}$-dimensional output vector. In other words, it acts as a fully
connected layer applied independently at every pixel with weights tied across
all spatial positions. [Figure: A $1\times 1$ convolution with three input channels and two output…](#fig_conv_1x1) depicts a $1\times 1$
convolution mapping 3 input channels to 2 output channels while leaving height
and width intact.

![A $1\times 1$ convolution with three input channels and two output channels. Each output element is a linear combination of the input elements at the same position.](img/conv-1x1.svg)

<a id="fig_conv_1x1" name="fig_conv_1x1"></a>

Because the exact same linear map is applied at every pixel, we can compute
the entire $1\times 1$ convolution with a single matrix multiplication: we
reshape the input into a $c_\textrm{i}\times hw$ matrix, left-multiply by the
$c_\textrm{o}\times c_\textrm{i}$ kernel matrix, and reshape the output back
to $(c_\textrm{o}, h, w)$.

<a id="channels-1-times-1-convolutional-layer-1" name="channels-1-times-1-convolutional-layer-1"></a>

```python
def corr2d_multi_in_out_1x1(X, K):
    """A 1x1 convolution as one matrix product."""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    Y = d2l.matmul(d2l.reshape(K, (c_o, c_i)), d2l.reshape(X, (c_i, h * w)))
    return d2l.reshape(Y, (c_o, h, w))
```

Let us verify on random inputs that this matrix-multiplication formulation
agrees with `corr2d_multi_in_out`.

<a id="channels-1-times-1-convolutional-layer-2" name="channels-1-times-1-convolutional-layer-2"></a>

```python
X = d2l.normal(0, 1, (3, 3, 3))
K = d2l.normal(0, 1, (2, 3, 1, 1))
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

As expected, the two results match up to floating-point rounding error.

Why are $1\times 1$ convolutions so ubiquitous in modern architectures? Their
main strength is adjusting channel dimensionality cheaply so that expensive
spatial convolutions can operate on narrower representations. Return to our
256-to-256 $3\times 3$ layer. Instead of applying $3\times 3$ kernels directly
to all 256 channels, we can use a $1\times 1$ convolution to project 256
channels down to 64, apply the $3\times 3$ convolution across those 64
channels, and use a second $1\times 1$ convolution to expand back to 256.
Together, the three layers use only
$16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ weights instead of $589{,}824$, a
reduction of roughly $8.5\times$ in both parameters and multiply-adds. Such a
*bottleneck* restricts intermediate spatial mixing to a 64-channel subspace, a
tradeoff that architectures such as ResNet ([Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) happily make
in exchange for much greater depth. Placing an activation function after a
$1\times 1$ convolution turns it into a tiny nonlinear MLP evaluated at every
pixel (Lin et al., 2013); without a nonlinearity, consecutive linear
convolutions would simply collapse into a single linear map.

Two other architectural mechanisms reduce the $c_\textrm{i} c_\textrm{o}$
factor by restricting which input channels feed into each output channel:
*grouped convolutions*, popularized by ResNeXt ([ResNeXt](12_chapter_convolutional-modern.md#subsec_resnext)), and
*depthwise-separable convolutions*, which underpin lightweight mobile models
([Depthwise-Separable Convolutions](12_chapter_convolutional-modern.md#sec_depthwise_separable)). We will introduce each in the next
chapter as we build the architectures that rely on them.

Notice that channels alone leave one basic property unchanged: convolutional
outputs still shift pixel-for-pixel whenever the input shifts. In
[Section 6.5](#sec_pooling), we introduce pooling layers to summarize local
neighborhoods and build tolerance to small spatial shifts.

### Summary <a id="summary-4" name="summary-4"></a>

To handle multi-channel inputs, a convolutional layer cross-correlates each
input channel with its own spatial kernel and sums the results, allowing a
single filter to integrate cues across channels such as color. To produce
$c_\textrm{o}$ output feature maps, the layer stacks $c_\textrm{o}$ such
multi-input kernels into a tensor of shape
$c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$,
incurring $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$
parameters and
$h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$
multiply-adds (both proportional to $c_\textrm{i} c_\textrm{o}$), while
training must also store $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ activations
per example. A $1\times 1$ convolution acts as a shared fully connected layer
at every pixel, letting architectures mix channels and construct parameter-
and compute-efficient bottlenecks.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **Composition of convolutions.** Two convolutional layers with stride
   1, no padding, and no nonlinearity in between have kernels of shape
   $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ and
   $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$.
    1. Prove that their composition is a single convolution, and give the
       shape of its kernel.
    1. Compare the number of weights of the pair with that of the single
       convolution. For which intermediate width $c_\textrm{m}$ is the
       pair cheaper?
    1. As [Section 6.2](#sec_conv_layer) showed, three stacked single-channel
       $3 \times 3$ kernels have a $7 \times 7$ receptive field. Decide
       whether every single-channel $7 \times 7$ kernel is the composition
       of three $3 \times 3$ kernels, and justify the answer.

1. **Three costs, three layers.** A network for $224\times 224$ RGB
   images begins with four $3\times 3$ convolutions with padding 1: from 3
   to 64 channels at stride 1, from 64 to 128 at stride 2, from 128 to 128
   at stride 1, and from 128 to 256 at stride 2.
    1. For each layer give the output shape, the number of weights, the
       number of multiply-adds per image, and the number of output values
       that training must keep for the backward pass.
    1. Which layer has the most weights, which performs the most
       multiply-adds, and which keeps the most output values? Explain why
       these are three different layers.
    1. The images are replaced by $448\times 448$ ones. Which of the three
       costs change, and by what factor?

1. [code] **Multi-channel im2col.** Extend the patch matrix of
   [Convolution as Matrix Multiplication](#subsec_conv_matmul) to several input and output channels.
   Rebuild the two-channel `X` of [Figure: Cross-correlation with two input channels: one cross-correlation per…](#fig_conv_multi_in) and the
   three-output-channel `K` of [Multiple Output Channels](#subsec_multi-output-channels),
   since later cells of this section overwrite both. Build the patch
   matrix, whose rows are input patches of shape
   $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ flattened in
   that order, and arrange `K` into a
   $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ kernel
   matrix whose rows follow the same order. Confirm that their product,
   rearranged into the shape of the output, reproduces
   `corr2d_multi_in_out(X, K)`.

    *Adapted from Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    Problems 10.6 and 10.7.*

[Discussions](https://d2l.discourse.group/t/70)

## Pooling <a id="sec_pooling" name="sec_pooling"></a>

Convolutional layers answer local questions (whether an edge sits at pixel
$(i, j)$), whereas a classifier must answer a global question about the whole
image. Bridging from local feature maps to a global prediction requires both
wide spatial reach ([Stride and the Receptive Field](#subsec_stride_rf)) and robustness to tiny spatial
shifts so a one-pixel camera jitter does not alter the prediction.

A *pooling layer* serves both goals without adding learnable parameters: it
slides a window across each channel independently and summarizes every patch by
its *maximum* or *average*. Because the maximum over a small block stays unchanged
as long as the peak response remains inside that block, local pooling provides
*tolerance* to small shifts, while *global pooling* across the entire feature map
collapses spatial coordinates into a single channel-wise vector.
<a id="pooling" name="pooling"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Maximum Pooling and Average Pooling <a id="maximum-pooling-and-average-pooling" name="maximum-pooling-and-average-pooling"></a>

Like a convolutional layer, a pooling operator slides a fixed-shape window (the
*pooling window*) across its input and computes a single scalar output at
each position. Unlike a convolution, however, a pooling layer has no
learnable kernel weights: it applies a fixed deterministic reduction to the
elements inside the window. *Maximum pooling* (*max-pooling* for short)
returns the largest entry in the window, whereas *average pooling* returns
their arithmetic mean.

![Max-pooling with a pooling window shape of $2\times 2$. The shaded portions are the first output element as well as the input tensor elements used for the output computation: $\max(0, 1, 3, 4)=4$.](img/pooling.svg)

<a id="fig_pooling" name="fig_pooling"></a>

In [Figure: Max-pooling with a pooling window shape of $2\times 2$](#fig_pooling), a $2\times2$ window slides across a $3\times3$ input
with stride 1, moving from left to right and top to bottom. Because the window
fits in two positions along each axis, the output has shape $2\times2$, with
entries given by the maximum of each window:

$$
\begin{aligned}
\max(0, 1, 3, 4) &= 4,\\
\max(1, 2, 4, 5) &= 5,\\
\max(3, 4, 6, 7) &= 7,\\
\max(4, 5, 7, 8) &= 8.
\end{aligned}
$$

Notice that five of the nine input entries (0, 1, 2, 3, and 6) are never the
maximum of any window. Perturbing them slightly leaves the output completely
unchanged, because max-pooling depends only on the winning element in each
window. The same sliding-window construction generalizes immediately to any
$k_\textrm{h} \times k_\textrm{w}$ pooling window.

Below we implement forward propagation for two-dimensional pooling in
`pool2d`. Its nested loop mirrors `corr2d` from [Section 6.2](#sec_conv_layer),
replacing the weighted inner product with either `max` or `mean`. We also
include a `stride` argument so we can examine downsampling next.

<a id="pooling-maximum-pooling-and-average-pooling-1" name="pooling-maximum-pooling-and-average-pooling-1"></a>

```python
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    Y = d2l.zeros(((X.shape[0] - k_h) // stride + 1,
                   (X.shape[1] - k_w) // stride + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i * stride: i * stride + k_h,
                       j * stride: j * stride + k_w]
            Y[i, j] = window.max() if mode == 'max' else window.mean()
    return Y
```

Testing `pool2d` on the $3\times3$ tensor from [Figure: Max-pooling with a pooling window shape of $2\times 2$](#fig_pooling) confirms
that max-pooling yields 4, 5, 7, and 8.

<a id="pooling-maximum-pooling-and-average-pooling-2" name="pooling-maximum-pooling-and-average-pooling-2"></a>

```python
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
pool2d(X, (2, 2))
```

Switching to average pooling on the same input returns the four window means:
2, 3, 5, and 6.

<a id="pooling-maximum-pooling-and-average-pooling-3" name="pooling-maximum-pooling-and-average-pooling-3"></a>

```python
pool2d(X, (2, 2), 'avg')
```

### Tolerance to Small Shifts <a id="tolerance-to-small-shifts" name="tolerance-to-small-shifts"></a>

Just how much spatial shift can pooling absorb? Let us test the simplest
possible setting. A $2\times2$ pooling layer with stride 2 partitions its
input into non-overlapping $2\times2$ blocks and summarizes each block by a
single value. Imagine a $4\times4$ feature map containing a single nonzero
response of 1 (like an edge detector firing at an isolated edge), and slide
that response one pixel at a time across row 1. Below we compare the
max-pooled and average-pooled outputs across three consecutive column
positions.

<a id="pooling-tolerance-to-small-shifts" name="pooling-tolerance-to-small-shifts"></a>

```python
def single_response(i, j, n=4):
    """An n x n feature map that is 1 at (i, j) and 0 elsewhere."""
    return d2l.tensor([[float(r == i and c == j) for c in range(n)]
                       for r in range(n)])

for j in range(3):
    Z = single_response(1, j)
    print(f'response at (1, {j}): max',
          d2l.numpy(pool2d(Z, (2, 2), stride=2)).tolist(),
          'avg', d2l.numpy(pool2d(Z, (2, 2), 'avg', stride=2)).tolist())
```

Shifting the response from column 0 to column 1 leaves both pooled outputs
completely unchanged because both locations fall inside the same $2\times2$
block. Shifting it one pixel further to column 2 crosses a block boundary,
causing the pooled response to jump to the adjacent output cell. Thus, a
one-pixel horizontal shift is absorbed whenever the response remains within
its block (half of all starting columns) and shifts the output by one
position otherwise. Local pooling therefore makes a representation *tolerant*
to certain small shifts, not strictly invariant to them.
[Figure: A single response moved through the four columns of a $4\times4$…](#fig_pooling_shift) illustrates the max-pooled outputs across all
four column positions.

![A single response moved through the four columns of a $4\times4$ feature map (top), its $2\times2$ max-pooled map with stride 2 (middle), and its global maximum (bottom). Heavy lines mark the pooling blocks. The pooled response stays put while the response stays inside its block and jumps when it crosses into the next one; the global maximum never moves.](img/pooling-shift.svg)

<a id="fig_pooling_shift" name="fig_pooling_shift"></a>

Notice also how max-pooling and average pooling summarize the block
differently. Max-pooling preserves the full strength of the activation (1)
anywhere inside the block, effectively asking whether the feature appears
somewhere in that neighborhood. Average pooling outputs 0.25 because the
feature occupies only one of the four cells, measuring the feature's spatial
coverage and diluting a strong isolated response with its zero neighbors.

Subsampling with stride 2 also introduces a subtle signal-processing hazard
whenever a feature crosses a sampling boundary. In the extreme case, taking
every second sample of a high-frequency alternating signal $1, 0, 1, 0, \ldots$
produces either all ones or all zeros depending on a single-pixel shift. This
distortion, occurring whenever a signal varies faster than the sampling rate
can resolve, is called *aliasing*, and it affects every stride-2 downsampler,
whether pooled or convolutional. Applying a small smoothing filter before
subsampling mitigates aliasing (Zhang, 2019), a technique explored
in the exercises below.

Historically, shift tolerance was the primary motivation behind pooling.
Fukushima's Neocognitron (Fukushima, 1980) paired each layer of
feature-detecting cells with pooling-like cells that fired whenever a feature
appeared anywhere in a local neighborhood. An early version of max-pooling
appeared in speech recognition (Yamaguchi et al., 1990), and
max-pooling was subsequently proposed in computational neuroscience as a model
of hierarchical evidence aggregation in the visual cortex
(Riesenhuber & Poggio, 1999).

### Global Pooling <a id="global-pooling" name="global-pooling"></a>

What about the full translation invariance we desired in [Section 6.1](#sec_why-conv)
when asking whether Waldo appears *anywhere* in an image? As we just saw, a
small fixed window cannot guarantee it. Expanding the pooling window to cover
the *entire* spatial extent of each feature map can: the maximum or mean over
all spatial positions yields the exact same scalar regardless of where the
response sits (bottom row of [Figure: A single response moved through the four columns of a $4\times4$…](#fig_pooling_shift)). This operation is
called *global pooling*, and it collapses each channel to a single number.

Inside a full CNN, however, global pooling sits atop zero-padded convolutional
layers, which are strictly shift-equivariant only away from the image borders
([Section 6.1](#sec_why-conv)). As we saw in [Padding Values](#subsec_padding_values), an
interior pixel participates in all nine windows of a $3 \times 3$ kernel whereas
a border pixel participates in only six (and a corner pixel in four), so while a
global maximum over an isolated response stays constant across columns, a global
average drops when a feature moves onto the padded border. Stride-1
convolutional stacks ending in global pooling are therefore strictly invariant
to shifts that keep salient content away from the boundaries, and approximately
invariant otherwise. Strided layers weaken this guarantee: because of the
aliasing we met above, the invariance is then exact only for shifts by a
multiple of the product of the strides.

In the modern architectures of [Chapter 7](12_chapter_convolutional-modern.md#chap_modern_cnn), the two roles of
pooling are frequently separated. Intermediate spatial downsampling is often
handled by stride-2 convolutions, which learn how to weight each window rather
than committing to a fixed maximum or average, while the network terminates in
*global average pooling* (Lin et al., 2013) before the final linear
classifier. LeNet, the classic architecture we build in the next section,
predates both conventions.

### Padding and Stride <a id="padding-and-stride" name="padding-and-stride"></a>

Because pooling slides a window over spatial grids in exactly the same way as
convolution, deep learning frameworks parameterize pooling layers with the
same window shape, padding, and stride arguments, and the output shape obeys
the identical formula from [Section 6.3](#sec_padding): padding $p$ pixels on each
side of an axis of length $n$ with window size $k$ and stride $s$ yields
$\lfloor(n+2p-k)/s\rfloor+1$ outputs along that axis. The one subtle
difference is what *value* fills the padded border. To demonstrate these
behaviors with built-in pooling layers, we first construct a four-dimensional
tensor holding a single $4\times4$ feature map with entries 0 through 15.

<a id="pooling-padding-and-stride-1" name="pooling-padding-and-stride-1"></a>

```python
# (example, channel, height, width)
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (1, 1, 4, 4))
X
```

Because pooling is usually used to summarize non-overlapping regions, most
frameworks default to setting the stride equal to the pooling window size so
the windows tile the input without overlap. On our $4\times4$ input, a
$3\times3$ window with stride 3 fits only once, returning the maximum of the
upper-left $3\times3$ block (10). Since pooling has no learnable weights, the
layer requires no parameter initialization.

<a id="pooling-padding-and-stride-2" name="pooling-padding-and-stride-2"></a>

```python
pool = nn.MaxPool2d(3)  # The stride defaults to the window shape
pool(X)
```

We can override these defaults whenever we want overlapping windows or
explicit padding. Setting padding to 1 and stride to 2 produces an output of
size $\lfloor(4+2-3)/2\rfloor+1 = 2$ along both height and width.

<a id="pooling-padding-and-stride-3" name="pooling-padding-and-stride-3"></a>

```python
pool = nn.MaxPool2d(3, padding=1, stride=2)
pool(X)
```

What value should fill the padded border of a pooling layer? In a convolution,
zero is the natural neutral element because multiplying by zero contributes
nothing to a weighted sum. For max-pooling, however, the neutral element is
$-\infty$: padded cells can never beat a real activation, ensuring every
output equals the maximum over the genuine input entries inside its window. In
our example above, the windows cover real rows and columns $\\{0, 1\\}$ and
$\\{1, 2, 3\\}$, yielding 5, 7, 13, and 15. Padding with $-\infty$ also
preserves shift equivariance in *value*: adding a constant to every input
entry shifts every pooled output by the exact same constant. We can verify
this on `X - 16`, whose entries are all strictly negative.

<a id="pooling-padding-and-stride-5" name="pooling-padding-and-stride-5"></a>

```python
pool(X - 16)
```

Every output decreases by exactly 16, as expected. Had the layer padded with
zeros instead, the three windows touching the border would have returned 0,
corrupting the result simply because 0 happens to be larger than all negative
inputs.

Average pooling has no analogous neutral constant. Including padded zeros in
the denominator biases border averages toward 0; the cleaner alternative is to
divide only by the count of real input entries falling inside each window.

Average pooling here counts the padded zeros by default
(`count_include_pad=True`); `count_include_pad=False` averages only the real
entries.

### Multiple Channels <a id="multiple-channels" name="multiple-channels"></a>

Whereas a convolutional layer mixes information across all input channels by
summing over them ([Section 6.4](#sec_channels)), a pooling layer operates
independently on each channel. Consequently, the output always has the exact
same number of channels as the input. To verify this behavior, we concatenate
`X` and `X + 1` along the channel axis to create a two-channel tensor.

<a id="pooling-multiple-channels-1" name="pooling-multiple-channels-1"></a>

```python
X = d2l.concat((X, X + 1), 1)
X
```

Applying our earlier pooling operation (padding 1, stride 2) yields two output
channels: the first reproduces 5, 7, 13, and 15, while the second returns the
same values incremented by 1.

<a id="pooling-multiple-channels-2" name="pooling-multiple-channels-2"></a>

```python
pool(X)
```

Because pooling has no learnable weights, it discovers no patterns on its
own; it can only summarize the features detected by preceding convolutional
layers. With convolutions, padding, stride, dilation, multi-channel feature
maps, and pooling all in hand, we now have every building block needed to
assemble and train a complete convolutional neural network and compare it
directly against our earlier MLPs.

### Summary <a id="summary-5" name="summary-5"></a>

Pooling layers summarize each spatial window of an input feature map by its
maximum or average. They introduce zero learnable parameters, process each
channel independently, and follow the exact same padding and stride output-shape
rules as convolutions; max-pooling pads borders with $-\infty$ so that padded
positions never affect the maximum. A $2\times2$ pooling layer with stride 2
halves spatial resolution along each axis and absorbs small shifts that stay
within a block, while still jumping when a response crosses a block boundary.
Max-pooling preserves the peak activation in a neighborhood, whereas average
pooling dilutes isolated peaks across the window. Finally, global pooling
collapses each entire feature map to a single scalar. On top of stride-1
layers this yields full translation invariance for interior patterns (and
approximate invariance near padded borders); with strided layers the
invariance is exact only for shifts by a multiple of the product of the
strides.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **Pooling alternatives.**
    1. Do we need a separate minimum-pooling layer, or can it be expressed
       through an operation already in this section?
    1. *Softmax pooling* with temperature $\tau \gt  0$ replaces the window
       entries $x_1, \ldots, x_m$ by their softmax-weighted average
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       Find its limits as $\tau \to 0$ and as $\tau \to \infty$. Give one
       cost that softmax pooling adds relative to max-pooling.

2. **Aliasing and blur-pool.** Naive stride-2 downsampling keeps
   every second entry of its input. Measure frequency in cycles per input
   sample, so that the one-dimensional signals $(1, 0, 1, 0, 1, 0)$ and
   $(0, 1, 0, 1, 0, 1)$ both have frequency $\tfrac{1}{2}$.
    1. Apply naive stride-2 downsampling to both signals, which differ by
       a shift of one position, and compare the two outputs. Why is this
       behavior called *aliasing*?
    1. Which input frequencies can a stride-2 subsampler represent
       faithfully?
    1. Blur-pool (Zhang, 2019) counteracts aliasing by applying
       a small averaging filter before subsampling. Work out what
       blur-pool with a two-tap box filter
       $(\tfrac{1}{2}, \tfrac{1}{2})$ computes on the two signals above.
       Which pooling operation from this section does it coincide with?

3. [code] **Backward pass of max-pooling.** Derive the gradient of
   two-dimensional max-pooling with respect to its input, for a
   $k_\textrm{h} \times k_\textrm{w}$ window and stride equal to the
   window size, and implement it without automatic differentiation.
   Verify against the gradient that automatic differentiation computes
   through the built-in max-pooling operation of this section on a small
   random tensor, to a relative error below $10^{-4}$.

    *Adapted from Stanford CS231n,
    [Assignment 2](https://cs231n.github.io/assignments2024/assignment2/),
    ConvolutionalNetworks, naive max-pooling backward pass.*

4. **Max-pooling via ReLU.** ● A convolution is linear, so it cannot
   compute a maximum by itself.
    1. Express $\max(a, b)$ using only affine operations and
       $\textrm{ReLU}(x) = \max(0, x)$.
    1. Use this to implement max-pooling as a stack of convolutions and
       ReLU layers.
    1. Count the channels per layer and the ReLU layers that your
       construction uses for a $2 \times 2$ window and for a
       $3 \times 3$ window. How does the number of ReLU layers grow with
       the number of entries in the window?

[Discussions](https://d2l.discourse.group/t/72)

## LeNet <a id="sec_lenet" name="sec_lenet"></a>

We now have all the building blocks of a convolutional neural network in hand:
convolutional layers ([Section 6.2](#sec_conv_layer)), padding and stride
([Section 6.3](#sec_padding)), multiple channels ([Section 6.4](#sec_channels)), and
pooling ([Section 6.5](#sec_pooling)). It is time to assemble them into a complete
image classifier and put our earlier arguments to the test: does respecting
two-dimensional spatial structure actually outperform a standard MLP?

Our baseline is the MLP from [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), which reaches
roughly 87% validation accuracy on Fashion-MNIST after 30 epochs. Whereas the
MLP flattens each image into 784 unordered numbers ([Section 6.1](#sec_why-conv)),
a CNN preserves the pixel grid and applies shared local kernels across every
spatial position. To compare the two architectures fairly, we train our CNN
with the same cross-entropy loss, SGD optimizer, and 30-epoch budget. Because
a single accuracy number never tells the whole story, we will also inspect
the filters learned by the first convolutional layer and run a controlled
experiment on pixel-shuffled images to verify where the CNN's advantage
originates.

The architecture we implement is *LeNet*, named after Yann LeCun, who
developed it with colleagues at AT&T Bell Labs to recognize handwritten digits
(LeCun et al., 1998). It marked the culmination of a decade of
research that began with one of the earliest end-to-end convolutional networks
trained by backpropagation (LeCun et al., 1989). By 1998,
LeNet-5 achieved error rates below 1% on handwritten digits, rivaling the
support vector machines that dominated machine learning at the time, and
variants of it were deployed commercially to read handwritten amounts on bank
checks and ATM deposits. LeNet provided early, compelling proof that an
end-to-end learned network could replace carefully hand-engineered vision
pipelines.

<a id="lenet-convolutional-neural-networks-lenet" name="lenet-convolutional-neural-networks-lenet"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The LeNet Architecture <a id="the-lenet-architecture" name="the-lenet-architecture"></a>

At a high level, LeNet divides cleanly into two stages, illustrated in
[Figure: Data flow in LeNet on one $28\times28$ Fashion-MNIST image, with the…](#img_lenet): a *convolutional encoder* built from two convolutional
blocks, followed by a *dense classification head* consisting of three fully
connected layers.

![Data flow in LeNet on one $28\times28$ Fashion-MNIST image, with the feature maps drawn to scale. Each shaded window produces the dark unit it points to in the next layer. The three fully connected layers have 120, 84, and 10 outputs.](img/lenet.svg)

<a id="img_lenet" name="img_lenet"></a>

Each convolutional block pairs a $5\times5$ convolutional layer and a sigmoid
activation with a $2\times2$ average-pooling layer of stride 2. The first
convolutional layer outputs 6 channels and the second outputs 16.

The encoder output has channels-first shape `(batch_size, channels, height, width)`.
To connect the convolutional encoder to the dense block, we flatten each
example's spatial feature maps into a single vector, producing a
two-dimensional matrix with one row per minibatch example. Three fully
connected layers then project this vector through 120 and 84 hidden units to
10 output logits, one per class, just as in softmax regression.

Note that this is the standard pedagogical version of LeNet-5 rather than a
bit-for-bit historical replica. It preserves the 1998 network's alternating
convolutions and pooling as well as its layer widths (6, 16, 120, and 84),
while simplifying legacy details that are rarely used today (such as a scaled
$\tanh$ activation, learnable pooling scales and biases, sparse channel wiring
between the two convolutions, and radial-basis-function output units). One
historical detail does remain visible in our code: the original LeNet-5 took
$32\times32$ inputs. MNIST digits are $28\times28$, and the 1998 paper
surrounded them with two background pixels on every side so that strokes near
the edge of a digit fall inside the receptive fields of the top feature
detectors. Two pixels of padding in our first convolutional layer do the same
job, and the first $5\times5$ convolution again produces a $28\times28$
output.

Before defining the network, we write `init_cnn` to initialize all
convolutional and linear weights with Xavier uniform initialization
([Xavier Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_xavier)).

<a id="lenet-1" name="lenet-1"></a>

```python
def init_cnn(module):  #@save
    """Initialize weights for CNNs."""
    if type(module) == nn.Linear or type(module) == nn.Conv2d:
        nn.init.xavier_uniform_(module.weight)
```

With modern deep learning frameworks, assembling `LeNet` requires only a single
`Sequential` block `self.net` that chains the two convolutional--pooling stages
with the three fully connected layers, setting all biases to zero.

<a id="lenet-2" name="lenet-2"></a>

```python
class LeNet(d2l.Classifier):  #@save
    """The layout of LeNet-5, with sigmoid activations and average pooling."""
    def __init__(self, lr=0.1, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120), nn.Sigmoid(),
            nn.LazyLinear(84), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        init_cnn(module)  # Xavier-uniform weights
        if type(module) in (nn.Linear, nn.Conv2d) and module.bias is not None:
            nn.init.zeros_(module.bias)
```

### Layer Shapes <a id="layer-shapes" name="layer-shapes"></a>

Because a single mismatched padding value or a forgotten flatten layer shifts
every downstream tensor shape, it is good practice to verify intermediate
shapes before starting training. [Figure: Compressed notation for LeNet](#img_lenet_vert) diagrams LeNet in
compressed notation alongside the expected tensor shape at each boundary. To
check that our implementation matches this diagram, we pass a single-channel
$28 \times 28$ dummy tensor through the model and print the output shape after
each layer. We package this diagnostic as a `layer_summary` method on
`d2l.Classifier` so that we can reuse it for deeper architectures in the next
chapter.

![Compressed notation for LeNet. Beside each arrow is the shape of the tensor it carries, as channels@height×width.](img/lenet-vert.svg)

<a id="img_lenet_vert" name="img_lenet_vert"></a>

<a id="lenet-3" name="lenet-3"></a>

```python
@d2l.add_to_class(d2l.Classifier)  #@save
def layer_summary(self, X_shape):
    X = d2l.randn(*X_shape)
    for layer in self.net:
        X = layer(X)
        name = getattr(layer, '__name__', type(layer).__name__)
        print(f'{name:<22} {tuple(X.shape)}')

model = LeNet()
model.layer_summary((1, 1, 28, 28))
```

The printed shapes match [Figure: Compressed notation for LeNet](#img_lenet_vert) exactly and follow our
output-shape rules from [Section 6.3](#sec_padding). An unpadded $5\times5$ kernel
reduces height and width by 4: our first convolutional layer adds 2 pixels of
padding per side to preserve the $28\times28$ resolution, whereas the second
uses no padding and shrinks $14\times14$ to $10\times10$. Each $2\times2$
average-pooling layer halves both spatial dimensions ($28 \to 14$ and
$10 \to 5$). Meanwhile, channel depth expands from 1 to 6 to 16 as the encoder
trades spatial resolution for richer feature representations. Flattening the
final $16 \times 5 \times 5$ tensor yields a 400-dimensional vector, which the
dense block progressively compresses down to 10 class logits.

### Parameters and Multiply-Adds <a id="parameters-and-multiply-adds" name="parameters-and-multiply-adds"></a>

With every layer's output shape verified, we can tally both parameter memory
and arithmetic cost. Recall from [Multiple Output Channels](#subsec_multi-output-channels) that a
convolutional layer with $c_\textrm{i}$ input channels, $c_\textrm{o}$ output
channels, and a $k\times k$ kernel stores $c_\textrm{i} c_\textrm{o} k^2$
weights plus $c_\textrm{o}$ biases, and reuses every weight once per output
spatial location. By contrast, a fully connected layer uses each weight only
once per example. [Table: Parameters and multiply-adds per example of the layers of LeNet](#tab_lenet_cost) breaks down these figures across
LeNet.

Parameters and multiply-adds per example of the layers of LeNet. Pooling and activation layers have no parameters.

<a id="tab_lenet_cost" name="tab_lenet_cost"></a>

| layer | output | parameters | multiply-adds |
|:--|:--|--:|--:|
| $5\times5$ convolution, 1 to 6 channels | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |
| $5\times5$ convolution, 6 to 16 channels | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |
| fully connected, 400 to 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |
| fully connected, 120 to 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |
| fully connected, 84 to 10 | 10 | $840 + 10 = 850$ | $840$ |
| total | | $61{,}706$ | $416{,}520$ |

The breakdown highlights a striking division between memory and computation
that recurs throughout CNN design. The two convolutional layers account for
just 4% of LeNet's parameters yet perform 86% of its multiply-adds, because
every kernel weight is evaluated across an entire spatial grid. Conversely,
the first fully connected layer alone holds 78% of the parameters while
contributing only 12% of the arithmetic. Compared with our earlier Fashion-MNIST
MLP (203,530 parameters and roughly 203,000 multiply-adds per image), LeNet
uses fewer than a third as many parameters while performing roughly twice as
much computation.

### Training <a id="training" name="training"></a>

Just as with the MLP, we train LeNet by minimizing cross-entropy loss with
minibatch SGD for 30 epochs, using a minibatch size of 128 (half the MLP's
256). One hyperparameter, however, must change substantially: the learning
rate. Because the derivative of the sigmoid activation never exceeds $1/4$
([Activation Functions](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_activation-functions)), gradients flowing back to the first
convolutional layer are attenuated by four successive sigmoids. At the MLP's
learning rate of 0.1, training crawls: validation accuracy lingers near chance
for the first two to four epochs and climbs only to about 73% after 10 epochs.
We therefore raise the learning rate to 2.0 (an empirically tuned factor of
twenty, reflecting the smaller gradient scale).

As in [Device-Aware Trainer](10_chapter_builders-guide.md#subsec_device_aware_trainer), `d2l.Trainer` automatically
dispatches training to a GPU when one is available.

<a id="lenet-training" name="lenet-training"></a>

```python
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
data = d2l.FashionMNIST(batch_size=128)
model = LeNet(lr=2.0)
trainer.fit(model, data)
```

After 30 epochs, LeNet achieves roughly 88--90% validation accuracy,
improving on the MLP's ~87% despite having less than a third as many
parameters.

Look closely at the beginning of the training curve, too. Depending purely on
the random initialization, accuracy sometimes climbs immediately, while in
other runs it hovers at chance (10%) with the loss pinned near
$\ln 10 \approx 2.3$ for a few epochs before suddenly taking off. During that
initial plateau, the network predicts nearly identical uniform probabilities
for every image: after passing through four sigmoid layers, input-dependent
variations in the logits are initially too tiny to separate the classes. We
quantify this vanishing-signal effect in an exercise below, and we will see
the same plateau resurface in our pixel-shuffling experiment.

#### The Learned Features <a id="the-learned-features" name="the-learned-features"></a>

For softmax regression, we could visualize each class's weights directly as a
$28\times28$ template image ([Section 3.3](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_scratch)), and similarly
each hidden unit of an MLP weighted fixed pixel locations
([Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation)). A convolutional kernel, by contrast, is
not tied to any particular pixel: it is just a $5\times5$ patch of weights that
is hard to interpret in isolation. To understand what the first convolutional
layer has discovered, we first pull one sneaker (class 7) and one shirt
(class 6) from a validation minibatch into a two-image tensor `X`.

<a id="lenet-the-learned-features-1" name="lenet-the-learned-features-1"></a>

```python
X, y = trainer.prepare_batch(next(iter(data.val_dataloader())))
labels = d2l.numpy(y)
X = d2l.stack([X[int(np.argmax(labels == c))] for c in (7, 6)], 0)
```

Next, we pass `X` through the first convolutional layer and its sigmoid
activation to extract the six $28 \times 28$ feature `maps` alongside the
learned $5 \times 5$ `kernels`.

<a id="lenet-the-learned-features-2" name="lenet-the-learned-features-2"></a>

```python
maps = model.net[1](model.net[0](X))  # The first convolution and its sigmoid
images, maps = d2l.numpy(X[:, 0]), d2l.numpy(maps)
kernels = d2l.numpy(model.net[0].weight[:, 0])  # Six 5x5 kernels
```

We can now display the six `kernels` on the top row above the input `images`
and their six post-sigmoid feature `maps`, scaling each panel independently
from its minimum (black) to its maximum (white).

<a id="lenet-the-learned-features-3" name="lenet-the-learned-features-3"></a>

```python
names = data.text_labels([7, 6])
axes = d2l.show_images(
    [kernels[0], *kernels, images[0], *maps[0], images[1], *maps[1]], 3, 7,
    titles=['', *[f'channel {c}' for c in range(1, 7)],
            names[0], *[''] * 6, names[1], *[''] * 6], cmap='gray')
axes[0].set_visible(False)  # No kernel above the input images
```

Across training runs, two distinct families of feature maps consistently
emerge. Some channels act as local brightness or foreground detectors,
reproducing the filled silhouette of the garment (either bright on dark or
inverted). The remaining channels light up selectively along the garment's
contours, especially its left or right boundaries. Examining their $5\times5$
kernels reveals how they do it: bright columns paired beside dark columns,
forming learned, multi-row relatives of the hand-crafted $(1, -1)$ vertical
edge kernel from [Edge Detection](#subsec_edge_detection). Earlier, we had to supply
an explicit target edge map for gradient descent to learn an edge filter; here,
given nothing but raw garment pixels and class labels, LeNet discovers on its
own that edges and silhouettes are useful building blocks for visual
classification. (The exact assignment of roles across the six channels varies
from run to run.)

#### Shuffled Pixels <a id="shuffled-pixels" name="shuffled-pixels"></a>

How much weight should we put on a 1--3 percentage point gain over the MLP?
Taken alone, that margin could be noisy: the MLP's validation accuracy
fluctuates by roughly a point from epoch to epoch
([Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation)), and LeNet also differs in depth,
activation function, and learning rate. A cleaner controlled experiment
strips away the single piece of information that only convolutions exploit:
spatial adjacency. Returning to the thought experiment from the chapter
introduction, we draw one fixed random permutation of the 784 pixel positions
and apply that exact same reordering to every training and validation image.

<a id="lenet-shuffled-pixels-1" name="lenet-shuffled-pixels-1"></a>

```python
perm = np.random.permutation(28 * 28)  # One fixed order for every image

def shuffle_pixels(images):
    """Rearrange the 784 pixels of every image into the order perm."""
    return images.reshape(len(images), -1)[:, perm].reshape(images.shape)
```

We now apply `shuffle_pixels` with this shared permutation `perm` to every
image in the training and validation splits of `data_shuffled`.

<a id="lenet-shuffled-pixels-2" name="lenet-shuffled-pixels-2"></a>

```python
data_shuffled = d2l.FashionMNIST(batch_size=128)
for split in (data_shuffled.train, data_shuffled.val):
    split.data = shuffle_pixels(split.data)  # The stored 8-bit images
```

Visualizing a validation minibatch from `data_shuffled` confirms that permuting
the 784 pixel coordinates destroys all recognizable garment contours, leaving
patterns that look like pure static to human eyes.

<a id="lenet-shuffled-pixels-3" name="lenet-shuffled-pixels-3"></a>

```python
data_shuffled.visualize(next(iter(data_shuffled.val_dataloader())))
```

An MLP is completely blind to this permutation, and we do not even need to
retrain it to prove why: permuting the input coordinates merely reorders the
rows of its first weight matrix $\mathbf{W}^{(1)}$. Since every weight is
initialized identically and independently, training on shuffled pixels is
statistically identical to training on the original images, yielding the same
~87% accuracy. For LeNet, however, shuffling destroys spatial locality: every
$5\times5$ kernel now reads 25 pixels scattered randomly across the original
garment. Let us retrain LeNet with the exact same settings on the shuffled
dataset and plot both validation curves side by side.

<a id="lenet-shuffled-pixels-4" name="lenet-shuffled-pixels-4"></a>

```python
curves = {'pixels in place': trainer.history['val_acc']}
trainer.board.display = False
trainer.fit(LeNet(lr=2.0), data_shuffled)
curves['pixels shuffled'] = trainer.history['val_acc']
d2l.plot(list(range(1, trainer.max_epochs + 1)), list(curves.values()),
         'epoch', 'validation accuracy', legend=list(curves))
for name, acc in curves.items():  # A single epoch can land a point low
    print(f'{name}: {sum(acc[-5:]) / 5:.3f} averaged over the last 5 epochs')
```

On shuffled pixels, LeNet drops several percentage points to around 85--86% in
a typical run, at or slightly below the MLP. Once spatial neighborhood
structure is destroyed, LeNet's advantage vanishes, confirming that its edge
over the MLP comes directly from its convolutional inductive bias.

Notice that the initial chance-level plateau can reappear here as well, and
just as unpredictably. While it rarely exceeds a few epochs on ordered images,
on shuffled images an unlucky initialization can occasionally leave the model
stuck near chance for much of the 30-epoch run, depressing final accuracy even
further. That instability stems from stacking four sigmoid activations rather
than from the pixel ordering itself; even in runs that escape the plateau
immediately, LeNet on shuffled pixels never surpasses the MLP.

Finally, let us connect LeNet back to the symmetry principles of
[Section 6.1](#sec_why-conv). Idealized image classifiers would have strictly
translation-equivariant feature layers and a strictly translation-invariant
output, yet LeNet achieves neither exactly: padded convolutions break
equivariance near borders, pooling absorbs only shifts that stay within a
pooling block ([Section 6.5](#sec_pooling)), and flattening the final $5\times5$
maps assigns distinct dense weights to every spatial cell. LeNet's shift
tolerance is therefore only partial: sufficient for Fashion-MNIST, where every
garment is neatly centered, though inadequate for unconstrained scenes.

Taken together, our two experiments demonstrate that a CNN can match and
outperform an MLP using less than a third as many parameters, precisely
because weight sharing lets each kernel learn a local visual pattern once and
detect it anywhere on the grid. On tiny $28\times28$ images, that efficiency
is a modest bonus; on the megapixel photographs discussed in
[Section 6.1](#sec_why-conv), where a single dense layer demands a billion weights,
the same principle determines whether a model can be built at all. Making deep
convolutional networks *easy to train* at scale is the next challenge, and the
sluggish, erratic convergence of LeNet's four sigmoid layers already hints at
why modern architectures had to evolve far beyond 1998.

### Summary <a id="summary-6" name="summary-6"></a>

LeNet pairs a convolutional encoder (which progressively trades spatial
resolution for deeper channel representations) with a three-layer fully
connected classifier head. Its convolutional layers hold just 4% of the
parameters yet perform 86% of the multiply-adds, whereas the first dense layer
alone accounts for 78% of the parameters. Trained under the same 30-epoch SGD
setup as the MLP of [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation), LeNet reaches ~88--90%
validation accuracy on Fashion-MNIST (versus ~87% for the MLP) with fewer than
a third of the parameters, automatically learning silhouette and vertical-edge
filters from class labels alone. Shuffling pixel positions erases that gain,
isolating spatial locality as its source. At the same time, propagating
gradients through four sigmoid layers forces a much larger learning rate (2.0
rather than 0.1) and causes unpredictable early training plateaus.

While the overall encoder-plus-head blueprint remains foundational, almost
every individual component of LeNet has since been modernized: ReLUs replaced
sigmoids, max-pooling and strided convolutions replaced average pooling,
global average pooling followed by a single linear layer replaced heavy dense
heads, and normalization layers stabilized deep training. In the next chapter,
beginning with AlexNet ([Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet)), we trace these architectural
advances one by one as networks scale up in depth, width, and resolution.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_lenet-modern-components" name="ex_lenet-modern-components"></a>[code] **Modern components.** Retrain `LeNet` with the changes below,
   using the training settings of this section, and compare the
   validation accuracy of each variant after 30 epochs with that of
   `LeNet`.
    1. Replace average pooling with max-pooling.
    1. Replace the sigmoid activations with ReLU. If the loss diverges or
       the accuracy stays at chance, lower the learning rate until training
       succeeds, and report the learning rate you used.
    1. Make both changes together, and call the result the modernized
       LeNet. Which of the two changes accounts for most of the difference
       in accuracy?
    1. ● With the weights the model has at the start of training, measure
       for `LeNet` and for the modernized LeNet the norm of the gradient of
       the loss with respect to the first convolutional kernel, and the
       standard deviation of the logits across a minibatch. The derivation
       of Xavier initialization in [Xavier Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_xavier) assumes inputs
       with zero mean and no nonlinearity. Use the mean of the sigmoid's
       output and its slope
       $\sigma'(0) = 1/4$ to explain your measurements, the learning
       rate that `LeNet` needs, and the epochs at chance at the start of
       its training.

2. [code] **Original MNIST.** Write an `MNIST` data class by adapting
   `d2l.FashionMNIST`, and train both `LeNet` and the MLP of
   [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation) on it, with the settings that each
   uses for Fashion-MNIST. LeCun et al. (1998) report a
   test error rate below 1% for LeNet-5 on MNIST.
    1. Compare the validation error rate of `LeNet` with this figure. The
       two are measured on the same images: as for Fashion-MNIST, our
       validation set is the dataset's official test set.
    1. For each dataset, compute the difference and the ratio of the
       validation error rates of the two networks. [Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist) states
       that MNIST makes differences among model classes less visible. Does
       each of the two measures support this statement?

3. [code] **Deeper feature maps.** The text drew the feature maps of the
   first convolutional layer.
    1. Display the 16 feature maps of the second convolutional layer of
       the trained `LeNet`, after its sigmoid, for validation images of
       two classes that are easily confused, for example pullovers and
       coats. Can you still say what a channel responds to? Which channels
       differ most between the two classes?
    1. Train the modernized LeNet of problem
       [Modern components](#ex_lenet-modern-components) and measure the maximum
       activation of each of its two convolutional layers, taken after the
       ReLU, on Fashion-MNIST validation images, on out-of-distribution
       photos such as a cat or a car, and on uniform random noise. Convert
       each photo to a $28 \times 28$ grayscale image, and keep every
       input in $[0, 1]$, the pixel range of `d2l.FashionMNIST`. Do the
       maxima for photos and noise fall inside or clearly outside the
       range observed on the validation images?

4. [code] **Shifted garments.** The text argued that `LeNet` is only
   partly tolerant to shifts.
    1. Shift every validation image by one, two, and four pixels to the
       right, filling the vacated columns with zeros, and measure the
       validation accuracy of the trained `LeNet` on each shifted set.
       Which shifts does the network tolerate? Relate what you find to
       the two pooling layers and to the dense head.
    1. Explain why training `LeNet` on translated copies of its training
       images can improve the accuracy on shifted validation images even
       though its convolutional layers share weights across all
       locations.

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

5. [code] **The dense head.** ● [Table: Parameters and multiply-adds per example of the layers of LeNet](#tab_lenet_cost) shows that the
   first fully connected layer holds 78% of LeNet's parameters.
    1. Replace the entire dense head, from the flatten through the output
       layer, by global average pooling followed by a single linear layer
       from 16 to 10 units. How many parameters does the network now
       have? Before training, predict whether the validation accuracy
       changes by more than one percentage point relative to `LeNet`; then
       retrain and compare.
    1. Instead connect the flattened 400-dimensional convolutional output
       directly to a ten-way linear output layer. How many parameters does
       this network have? Retrain, and compare the accuracy of the two
       reduced heads with each other and with your prediction. What does
       the comparison say about where LeNet's capacity is used?

    *Adapted from Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html),
    Chapter 6.*

[Discussions](https://d2l.discourse.group/t/74)
