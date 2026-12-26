# Modern Convolutional Neural Networks <a id="chap_modern_cnn" name="chap_modern_cnn"></a>

## Table of Contents

- [AlexNet and Learned Image Representations](#sec_alexnet)
  - [Learned Features, Data, and Hardware](#learned-features-data-and-hardware)
    - [Data and Hardware](#data-and-hardware)
  - [The AlexNet Architecture](#the-alexnet-architecture)
    - [Depth, Width, ReLU, and Dropout](#depth-width-relu-and-dropout)
    - [Parameters and Multiply-Adds](#parameters-and-multiply-adds)
  - [Training on Fashion-MNIST](#training-on-fashion-mnist)
    - [Learning-Rate Schedule](#learning-rate-schedule)
    - [Comparison with LeNet](#comparison-with-lenet)
    - [The Learned First Layer](#the-learned-first-layer)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet](#sec_blocks)
  - [VGG: Blocks as the Unit of Design](#sec_vgg)
    - [Stacks of $3 \times 3$ Convolutions](#subsec_vgg-blocks)
    - [The VGG Network](#subsec_vgg-network)
    - [Training](#training)
  - [NiN: $1 \times 1$ Convolutions and Global Average Pooling](#sec_nin)
    - [NiN Blocks](#nin-blocks)
    - [Global Average Pooling](#global-average-pooling)
    - [Training NiN](#training-nin)
    - [A Pooled Head for VGG](#a-pooled-head-for-vgg)
  - [GoogLeNet: Multi-Branch Blocks](#sec_googlenet)
    - [The Inception Block](#the-inception-block)
    - [Stem, Body, and Head](#stem-body-and-head)
  - [Comparing the Networks](#comparing-the-networks)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Normalization Layers](#sec_batch_norm)
  - [Batch Normalization](#batch-normalization)
    - [Standardizing over a Minibatch](#standardizing-over-a-minibatch)
    - [Scale Invariance](#scale-invariance)
    - [Fully Connected and Convolutional Layers](#fully-connected-and-convolutional-layers)
    - [Training and Prediction](#training-and-prediction)
  - [Implementation from Scratch](#implementation-from-scratch)
  - [LeNet with Batch Normalization](#lenet-with-batch-normalization)
  - [Normalization without Batch Statistics](#subsec_beyond_bn)
    - [Layer Normalization](#subsec_layer-normalization-in-bn)
    - [Group and Instance Normalization](#group-and-instance-normalization)
    - [Normalizer-Free Networks](#normalizer-free-networks)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Residual Networks](#sec_resnet)
  - [Function Classes and Depth](#function-classes-and-depth)
  - [Residual Blocks](#subsec_residual-blks)
  - [Plain and Residual Networks Compared](#subsec_plain_residual)
  - [ResNet-18](#resnet-18)
    - [Stem, Stages, and Head](#stem-stages-and-head)
    - [Training](#training-2)
  - [ResNeXt and DenseNet](#resnext-and-densenet)
    - [ResNeXt](#subsec_resnext)
    - [DenseNet](#sec_densenet)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Efficient Convnets](#sec_efficient_cnns)
  - [Depthwise-Separable Networks](#depthwise-separable-networks)
    - [Depthwise-Separable Convolutions](#sec_depthwise_separable)
    - [MobileNet](#mobilenet)
    - [The Inverted Bottleneck](#the-inverted-bottleneck)
    - [A Mini-MobileNet](#a-mini-mobilenet)
    - [Arithmetic, Accuracy, and Time](#arithmetic-accuracy-and-time)
  - [Scaling and Searching](#scaling-and-searching)
    - [Compound Scaling](#compound-scaling)
    - [Architecture Search](#architecture-search)
    - [Squeeze-and-Excitation Gates](#subsec_se)
  - [Structural Re-parameterization](#structural-re-parameterization)
    - [The RepVGG Block](#the-repvgg-block)
    - [Fusing the Branches](#fusing-the-branches)
    - [Quantization after Fusion](#quantization-after-fusion)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Modern Training Recipes for Convnets](#sec_training_recipes)
  - [Training Recipes from 2015 to 2022](#training-recipes-from-2015-to-2022)
  - [Implementing the Ingredients](#implementing-the-ingredients)
    - [Label Smoothing](#label-smoothing)
    - [Cosine Schedules with Warmup](#cosine-schedules-with-warmup)
    - [Mixup](#mixup)
    - [Stochastic Depth](#stochastic-depth)
    - [Averaging Weights](#averaging-weights)
  - [Two Recipes on One Network](#two-recipes-on-one-network)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [ConvNeXt: Modernizing a ResNet Step by Step](#sec_convnext)
  - [The Modernization Roadmap](#the-modernization-roadmap)
    - [Macro Design](#macro-design)
    - [Depthwise Convolutions and the Inverted Bottleneck](#depthwise-convolutions-and-the-inverted-bottleneck)
    - [Micro Design](#micro-design)
  - [Implementation](#implementation)
    - [The ConvNeXt Block](#the-convnext-block)
    - [The Full Network](#the-full-network)
  - [A Small Roadmap on Fashion-MNIST](#a-small-roadmap-on-fashion-mnist)
  - [Limits and Open Problems](#limits-and-open-problems)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Convolutional Network Design Spaces](#sec_cnn-design)
  - [The AnyNet Design Space](#subsec_the-anynet-design-space)
    - [Stage Parameters of Hand-Designed Networks](#stage-parameters-of-hand-designed-networks)
    - [Implementing AnyNet](#implementing-anynet)
  - [Comparing Design Spaces](#subsec_design_space_distributions)
  - [RegNet](#subsec_regnet)
    - [Design Principles](#design-principles)
    - [RegNetX32 on Fashion-MNIST](#regnetx32-on-fashion-mnist)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)

With the mechanics of convolutional layers and LeNet in hand ([Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn)), we now trace a decade of convolutional architecture design, from AlexNet's 2012 ImageNet breakthrough to the early-2020s dialogue between convolutional networks and Vision Transformers. Rather than treating each landmark model as an isolated artifact, we ask what bottleneck prompted each design step and carry a cumulative toolkit forward across the chapter.

The opening sections move from hand-wired layers to modular building blocks. AlexNet ([Section 7.1](#sec_alexnet)) demonstrates how end-to-end feature learning overtook hand-engineered vision pipelines once large labeled datasets and GPUs converged, introducing ReLU activations, dropout, data augmentation, and a warmup-and-cosine learning-rate schedule reused throughout the chapter, while exposing a stark imbalance between convolutional compute and dense-head parameter count. VGG, Network in Network (NiN), and GoogLeNet ([Section 7.2](#sec_blocks)) address that imbalance by organizing networks into repeatable $3 \times 3$ blocks, mixing channels per pixel with $1 \times 1$ convolutions, replacing massive dense heads with global average pooling, and combining parallel multi-scale branches inside a stem--body--head layout.

The middle sections scale depth and hardware efficiency. Normalization layers ([Section 7.3](#sec_batch_norm)) standardize intermediate activations across the minibatch or within individual examples, rendering hidden layers insensitive to weight scale and widening usable learning rates by orders of magnitude. Residual networks ([Section 7.4](#sec_resnet)) resolve the optimization degradation of deep plain stacks through additive shortcuts $\mathbf{x} + g(\mathbf{x})$ that keep the identity mapping at $g = 0$, before extending the block via grouped convolutions (ResNeXt) and feature concatenation (DenseNet). Efficient convnets ([Section 7.5](#sec_efficient_cnns)) elevate latency, memory, and energy alongside accuracy through depthwise-separable factorization, inverted bottlenecks, compound scaling, squeeze-and-excitation gates, and structural re-parameterization, while showing why operation counts often diverge from GPU wall-clock time.

The closing sections disentangle training methodology from architecture. Modern training recipes ([Section 7.6](#sec_training_recipes)) show that contemporary optimization and regularization—AdamW, cosine warmup, label smoothing, Mixup, CutMix, stochastic depth, and weight averaging—account for several percentage points of ImageNet accuracy on an unchanged ResNet. Holding such a recipe fixed, ConvNeXt ([Section 7.7](#sec_convnext)) modernizes a ResNet step by step to match hierarchical Vision Transformers without attention, and convolutional design spaces ([Section 7.8](#sec_cnn-design)) compare empirical error distributions across sampled populations to distill the simple structural rules of the RegNet family.

## AlexNet and Learned Image Representations <a id="sec_alexnet" name="sec_alexnet"></a>

In [Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), LeNet trained every stage of its pipeline, from convolutional filters to the final classifier, end to end from raw pixels. Yet for two decades after LeCun's 1989 results, mainstream computer vision split feature extraction from classification: hand-engineered descriptors such as SIFT (Lowe, 2004), SURF (Bay et al., 2006), HOG (Dalal & Triggs, 2005), and bags of visual words (Sivic & Zisserman, 2003) mapped pixels into fixed feature vectors that fed a linear or kernel classifier. Because the training loss updated only the classifier and never the features, progress relied on human feature engineering.

The watershed came at the 2012 ImageNet challenge (1,000 object categories evaluated by *top-5 error*, the fraction of validation images whose true label falls outside the model's top five predictions). *AlexNet* (Krizhevsky et al., 2012) trained an eight-layer convolutional network end to end on raw pixels. Its competition entry, an ensemble of seven such networks, cut top-5 error from 26.2% (for the best hand-engineered pipeline) to 15.3% in a single leap, and one network alone already reached about 18%. Architecturally, AlexNet is LeNet scaled up, so its sudden triumph points straight to three catalysts that converged in 2012: a million-image labeled dataset (ImageNet), GPUs fast enough to train tens of millions of weights in days rather than months, and key modeling practices (ReLU activations, dropout, and data augmentation) that made deep networks trainable and resistant to memorization.

<a id="alexnet-deep-convolutional-neural-networks-alexnet" name="alexnet-deep-convolutional-neural-networks-alexnet"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Learned Features, Data, and Hardware <a id="learned-features-data-and-hardware" name="learned-features-data-and-hardware"></a>

What did backpropagation discover on ImageNet that hand-crafted descriptors missed? [Figure: The 96 kernels of the first convolutional layer of AlexNet, learned…](#fig_filters) shows the 96 learned $11 \times 11$ kernels of AlexNet's first convolutional layer: oriented edge and frequency detectors alongside color-opponent blobs, found purely by minimizing classification loss and composed by deeper layers into textures, parts, and object categories.

![The 96 kernels of the first convolutional layer of AlexNet, learned on ImageNet. Reproduction courtesy of Krizhevsky et al. (2012).](img/filters.png)

<a id="fig_filters" name="fig_filters"></a>

#### Data and Hardware <a id="data-and-hardware" name="data-and-hardware"></a>

Models with 60 million parameters quickly memorize small benchmarks such as PASCAL VOC (~$10^4$ images). The 2012 ImageNet training split (Deng et al., 2009; Russakovsky, 2015) supplied 1.2 million labeled photographs across 1,000 categories, and AlexNet multiplied effective sample diversity via data augmentation—extracting random $224 \times 224$ crops and horizontal reflections from $256 \times 256$ images (up to $32 \cdot 32 \cdot 2 = 2{,}048$ views per photograph).

Hardware supplied the second half of the breakthrough. Convolving a filter across every spatial location and channel executes millions of independent multiply-adds—the exact workload graphics processing units (GPUs) were built to run across hundreds of parallel cores connected to high-bandwidth memory. Each of the two NVIDIA GTX 580 GPUs used for AlexNet delivered ~1.6 TFLOPS and 192 GB/s of memory bandwidth, versus ~0.2 TFLOPS and 20 GB/s for a contemporary quad-core CPU. One forward pass of AlexNet on a $224 \times 224$ RGB image costs ~$10^9$ multiply-adds; counting a backward pass at twice the forward pass and 2 FLOPs per multiply-add, 90 epochs over 1.2 million images require

$$10^9 \cdot 3 \cdot 2 \cdot 1.2 \times 10^6 \cdot 90 \approx 6.5 \times 10^{17} \text{ FLOPs}$$

—five to six days on two GTX 580s using Krizhevsky's custom CUDA kernels ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)), compared with well over a month on a CPU.

### The AlexNet Architecture <a id="the-alexnet-architecture" name="the-alexnet-architecture"></a>

[Figure: LeNet as built in Section 6.6 (left) and AlexNet as built in this…](#fig_alexnet) compares LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)) side by side with
the AlexNet variant we train on Fashion-MNIST below. Both follow the same
high-level design, a stack of convolutional stages feeding into a dense
classification head, but AlexNet scales up every dimension and modernizes three
critical components: the activation function, pooling, and regularization.

![LeNet as built in Section 6.6 (left) and AlexNet as built in this section (right), both for single-channel Fashion-MNIST images and ten classes; the input is at the bottom. AlexNet is deeper and wider, uses ReLU activations and max-pooling, and regularizes its dense layers with dropout.](img/arch-alexnet.svg)

<a id="fig_alexnet" name="fig_alexnet"></a>

#### Depth, Width, ReLU, and Dropout <a id="depth-width-relu-and-dropout" name="depth-width-relu-and-dropout"></a>

AlexNet expands LeNet from five parameterized layers to eight—five convolutions and three dense layers ([Figure: LeNet as built in Section 6.6 (left) and AlexNet as built in this…](#fig_alexnet)). Because $224 \times 224$ inputs are eight times wider than $28 \times 28$ thumbnails, layer 1 uses an $11 \times 11$ kernel with stride 4, layer 2 uses a $5 \times 5$ kernel, and layers 3--5 use $3 \times 3$ kernels, with overlapping $3 \times 3$ stride-2 max-pooling after the first, second, and fifth convolutions. Channel widths grow from 96 to 384 (vs. 6 and 16 in LeNet), and the two hidden dense layers widen to 4096 units each (vs. 120 and 84). Our implementation omits two historical 2012 artifacts: splitting layers across two 3 GB GPUs and local response normalization (superseded by batch normalization in [Section 7.3](#sec_batch_norm)).

Three modeling choices make this larger network effective. The first two are AlexNet's own; the third is our update of it:

1. **ReLU activations:** Replacing saturating sigmoids (whose derivative $\le 1/4$ attenuates deep gradients by $4^{-K}$) with $\textrm{ReLU}(x) = \max(x, 0)$ keeps derivatives at 1 on active units, reaching 25% CIFAR-10 training error six times faster than $\tanh$ (Krizhevsky et al., 2012).
2. **Dropout:** Applying dropout ($p = 0.5$, [Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout)) after both 4096-unit dense layers prevents the classifier head from memorizing the training set.
3. **He initialization:** AlexNet drew its weights from a Gaussian with a fixed standard deviation of 0.01. We replace it by the initialization that He et al. (2015) derived for ReLU networks three years later. Because ReLU zeroes out roughly half its inputs, we draw weights from $\mathcal{N}(0, 2/n_{\textrm{in}})$ ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init), with $n_{\textrm{in}} = c_{\textrm{i}} k^2$ for convolutions) and initialize biases to zero.

The lazy layers have no weights until the first minibatch fixes their shapes.
As for LeNet, the `Trainer` then calls the model's `weight_init` on every
layer.

<a id="alexnet-capacity-control-and-preprocessing-1" name="alexnet-capacity-control-and-preprocessing-1"></a>

```python
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(96, kernel_size=11, stride=4), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(256, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2), nn.Flatten(),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

To verify that our code matches [Figure: LeNet as built in Section 6.6 (left) and AlexNet as built in this…](#fig_alexnet), we feed a single-channel
$224 \times 224$ dummy image through `layer_summary` and inspect each output
tensor shape.

<a id="alexnet-capacity-control-and-preprocessing-2" name="alexnet-capacity-control-and-preprocessing-2"></a>

```python
AlexNet().layer_summary((1, 1, 224, 224))
```

Every dimension matches the formulas of [Section 6.3](11_chapter_convolutional-neural-networks.md#sec_padding). The initial
stride-4 convolution maps 224 to $\lfloor (224 - 11)/4 \rfloor + 1 = 54$, and
each overlapping $3 \times 3$ max-pooling layer with stride 2 maps $n$ to
$\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Because the
intermediate padded convolutions preserve spatial dimensions, the final
convolutional stage flattens into a $256 \times 5 \times 5 = 6400$-element
vector for the dense classifier head.

#### Parameters and Multiply-Adds <a id="parameters-and-multiply-adds" name="parameters-and-multiply-adds"></a>

With the layer shapes confirmed, we can tally parameters and arithmetic cost
just as we did for LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)): a convolutional layer reuses
each of its $c_\textrm{i} c_\textrm{o} k^2$ weights at every spatial output
position, whereas a fully connected layer multiplies each weight once per
example. [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost) summarizes the results for our
single-channel, ten-class AlexNet.

Parameters and multiply-adds per example of the layers of AlexNet, for one single-channel $224 \times 224$ image and ten classes. Pooling, activation, and dropout layers have no parameters.

<a id="tab_alexnet_cost" name="tab_alexnet_cost"></a>

| layer | output | parameters | multiply-adds |
|:--|:--|--:|--:|
| $11\times11$ convolution, 1 to 96, stride 4 | 96@54×54 | $11{,}712$ | $33.9$M |
| $5\times5$ convolution, 96 to 256 | 256@26×26 | $614{,}656$ | $415.3$M |
| $3\times3$ convolution, 256 to 384 | 384@12×12 | $885{,}120$ | $127.4$M |
| $3\times3$ convolution, 384 to 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |
| $3\times3$ convolution, 384 to 256 | 256@12×12 | $884{,}992$ | $127.4$M |
| fully connected, 6400 to 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |
| fully connected, 4096 to 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |
| fully connected, 4096 to 10 | 10 | $40{,}970$ | $0.04$M |
| total | | $46{,}764{,}746$ | $938.1$M |

The split between parameters and computation is even more lopsided than in
LeNet. The five convolutional layers account for only 8% of AlexNet's 47
million parameters yet execute 95% of its multiply-adds. Meanwhile, the three
fully connected layers consume 92% of the parameters (roughly 170 MB in 32-bit
floating point) while performing just 5% of the arithmetic. Compared with
LeNet's 61,706 parameters and 416,520 multiply-adds per image, AlexNet scales
parameters up by roughly $760\times$ and arithmetic by $2{,}250\times$. On
ImageNet (3 RGB channels and 1000 classes), the full model reaches roughly 60
million parameters, still heavily concentrated in the same dense layers.

### Training on Fashion-MNIST <a id="training-on-fashion-mnist" name="training-on-fashion-mnist"></a>

Training AlexNet on ImageNet takes hours on a modern GPU, and it needs a
dataset of about 150 GB and a fast input pipeline to keep that GPU fed. We therefore
train it on Fashion-MNIST to keep experiments interactive. Since Fashion-MNIST's
native $28 \times 28$ images are too small to survive an $11 \times 11$
stride-4 first layer and three pooling stages, we upsample them to
$224 \times 224$ via the `resize` argument of `d2l.FashionMNIST`. In real
applications, upsampling 64-fold adds zero visual information while
multiplying compute; here we accept that overhead solely so we can run the
unmodified AlexNet architecture.

We train with minibatch SGD for 10 epochs (a third of LeNet's 30) using a
batch size of 128. Thanks to ReLU activations, gradients flow without sigmoid
attenuation, so a much smaller learning rate than LeNet's 2.0 works cleanly.

#### Learning-Rate Schedule <a id="learning-rate-schedule" name="learning-rate-schedule"></a>

A fixed learning rate is rarely optimal at both ends of training. Early on,
when weights are random, an overly aggressive step can destabilize
optimization; near the end, a large step keeps the parameters bouncing around
a minimum rather than settling into it. AlexNet's original authors handled
decay manually, dividing the learning rate by 10 whenever validation error
plateaued. Instead, we adopt a smooth, hands-free schedule that has become a
modern standard—and we reuse this exact schedule throughout the rest of the
chapter so all models can be compared cleanly. Specifically, a linear *warmup*
ramps the learning rate from 0 to its peak $\eta_0$ over the first
$t_\textrm{w}$ steps, followed by a half-cosine decay back to 0 at the final
step $T$:

$$
\eta_t = \frac{\eta_0}{2} \left(1 + \cos \frac{\pi (t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)
\quad \textrm{for } t \geq t_{\textrm{w}}.
$$

<p align="right">(7.1.1)</p>

<a id="eq_cosine_warmup" name="eq_cosine_warmup"></a>

At $t = t_\textrm{w}$, the cosine term equals 1 and $\eta_t = \eta_0$; halfway
through the decay it drops to $\eta_0/2$; and at $t = T$ it reaches 0.
Warming up gently allows us to use a higher peak learning rate than would be
safe from step 1. Here we train AlexNet with peak rate $\eta_0 = 0.03$ (each
architecture in [Section 7.2](#sec_blocks) likewise uses the highest peak rate at
which it trains reliably). Below, `cosine_warmup` computes the multiplicative
schedule factor at step $t$; we save it in `d2l` for reuse across the chapter
and study learning-rate schedules systematically in [Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler).
[Figure: The learning-rate schedule used throughout this chapter](#fig_cosine_warmup) shows the shape of the schedule.

![The learning-rate schedule used throughout this chapter. A linear warmup raises the rate from 0 to its peak $\eta_0$ over the first $t_\textrm{w}$ steps, here a tenth of training. The half-cosine of Eq. 7.1.1 then lowers it to 0 at the final step $T$, passing $\eta_0/2$ halfway through the decay.](img/arch-cosine-warmup.svg)

<a id="fig_cosine_warmup" name="fig_cosine_warmup"></a>

<a id="alexnet-training-on-fashion-mnist-1" name="alexnet-training-on-fashion-mnist-1"></a>

```python
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    if t < warmup_steps:
        return t / warmup_steps
    progress = min((t - warmup_steps) / (num_steps - warmup_steps), 1)
    return 0.5 * (1 + math.cos(math.pi * progress))
```

`AlexNet` updates this schedule after every minibatch: `num_steps` specifies
the total step count $T$ across the run, and warmup spans the first tenth of
training (one epoch out of ten).

<a id="alexnet-training-on-fashion-mnist-2" name="alexnet-training-on-fashion-mnist-2"></a>

```python
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

#### Comparison with LeNet <a id="comparison-with-lenet" name="comparison-with-lenet"></a>

Before running the training loop, it helps to calibrate expectations.
Fashion-MNIST has neither the dataset scale nor the visual complexity needed
to exercise AlexNet's 47 million parameters, so we should expect only a modest
accuracy gain over LeNet—the point here is to verify the implementation,
inspect its compute profile, and examine what the first layer learns. To make
that inspection possible, we snapshot the initial 96 first-layer kernels
before training begins so we can measure exactly how optimization modifies
them.

<a id="alexnet-comparison-with-lenet-1" name="alexnet-comparison-with-lenet-1"></a>

```python
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    return d2l.numpy(model.net[0].weight)[:, 0]

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model.apply_init([next(iter(data.train_dataloader()))[0][:1]],
                 model.weight_init)  # Create the weights now
K0 = first_kernels(model)
```

With the initial $11 \times 11$ kernels recorded in `K0`, we now fit `AlexNet`
on the resized Fashion-MNIST dataset `data` for 10 epochs.

<a id="alexnet-training" name="alexnet-training"></a>

```python
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

After 10 epochs, AlexNet reaches roughly 91% validation accuracy, with a
training loss near 0.22 and a validation loss near 0.25. Because the cosine
schedule anneals the learning rate toward zero over the final epochs, accuracy
fluctuates by less than a percentage point at the end, making the final epoch
a reliable summary of the run. Compared with LeNet's ~88--90% after 30 epochs,
AlexNet edges ahead by one or two percentage points in a third as many epochs,
at the price of $2{,}250\times$ more arithmetic per image—and even that modest
gain reflects its ReLU activations, He initialization, and learning-rate
schedule as much as its larger capacity.

#### The Learned First Layer <a id="the-learned-first-layer" name="the-learned-first-layer"></a>

Whereas LeNet's $5 \times 5$ kernels were too tiny to read visually
([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)), AlexNet's 96 kernels of size $11 \times 11$ are large
enough to interpret directly as small images, as we saw on ImageNet in
[Figure: The 96 kernels of the first convolutional layer of AlexNet, learned…](#fig_filters). To see what our model learned on Fashion-MNIST, we
subtract the initial random weights `K0` from the trained first-layer kernels
and plot each weight difference on its own grayscale range.

<a id="alexnet-what-the-first-layer-learned-1" name="alexnet-what-the-first-layer-learned-1"></a>

```python
change = first_kernels(model) - K0
d2l.show_images(change, 6, 16, scale=0.6, cmap='gray')
print(f'mean size of the change: {np.abs(change).mean() / np.abs(K0).mean():.3f}'
      ' of the mean size of the initial weights')
```

Ten epochs shift the first-layer weights by only about 4% of their initial
magnitude, so plotting the raw trained kernels would still look mostly like
initial random noise. The *weight updates* themselves, however, are distinctly
structured: smooth brightness gradients and broad oriented bars—low-frequency
counterparts of the crisp ImageNet edge filters in [Figure: The 96 kernels of the first convolutional layer of AlexNet, learned…](#fig_filters). Both
missing ingredients (fine high-frequency edges and color blobs) follow
directly from the input data: our images are grayscale, and eightfold
upsampling leaves no genuine detail finer than roughly eight pixels, which an
$11 \times 11$ kernel perceives as a gentle gradient. In short, the first
layer adapts faithfully to the spatial statistics of its dataset.

Finally, recall from [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost) that 92% of AlexNet's
parameters reside in its massive fully connected head, which contributes
little arithmetic yet requires heavy dropout to curb memorization. In the next
section, we ask how to build deep architectures systematically from reusable
blocks—and whether that giant dense head is needed at all.

### Summary <a id="summary" name="summary"></a>

End-to-end learned visual representations surpassed hand-crafted feature
pipelines when three factors aligned in 2012: large-scale labeled datasets
(ImageNet), massively parallel GPUs capable of training tens of millions of
parameters in days, and modern training components (ReLU activations, dropout,
and data augmentation). Scaling up LeNet's basic template with these tools,
AlexNet's competition entry slashed ImageNet top-5 error from 26.2% to 15.3%.
Accounting for its
layers reveals a stark asymmetry: the convolutional trunk executes 95% of the
arithmetic while the dense head holds 92% of the parameters. On Fashion-MNIST,
which cannot utilize such vast capacity, AlexNet surpasses LeNet by one to two
percentage points in a third of the epochs, at roughly $2{,}250\times$ the
arithmetic per image.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_alexnet-memory-compute-ledger" name="ex_alexnet-memory-compute-ledger"></a>**Memory and compute ledger.** Extend [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost) to the memory that `AlexNet` needs in 32-bit floating point.
    1. Compute the number of activations that the forward pass of one $224 \times 224$ image stores, layer by layer, counting the output of every convolutional, pooling, and fully connected layer. Where is activation memory concentrated, and where is parameter memory concentrated?
    1. During training, parameters, their gradients, and stored activations for a whole minibatch must fit in memory. At what batch size does activation memory exceed the memory for parameters and gradients?
    1. Repeat the parameter count of [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost) for the ImageNet version (3 input channels, 1000 classes, $227 \times 227$ inputs so the final convolutional stage is $6 \times 6$ instead of $5 \times 5$), and compare your total against the 60 million parameters reported by Krizhevsky et al. (2012).

1. **Receptive fields of the early layers.** A stack of layers with kernel sizes $k_i$ and strides $s_i$ gives its top unit a receptive field of side $r = 1 + \sum_{i} (k_i - 1) \prod_{j\lt i} s_j$ ([Section 6.3](11_chapter_convolutional-neural-networks.md#sec_padding)). Counting each max-pooling layer with its own kernel size and stride, compute the receptive field of one unit after each of the five convolutional layers of `AlexNet`. What fraction of the $224 \times 224$ input side does each receptive field span, and does a unit of any convolutional layer see the entire image?

1. **Arithmetic intensity.** ● The *arithmetic intensity* of a layer is the number of multiply-adds it performs per byte of parameters read from memory. Using [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost):
    1. Compute the arithmetic intensity of every layer of `AlexNet` for a batch of 1 image and for a batch of 128 images (assuming each parameter is read once per batch).
    1. Consider an accelerator that performs 10 multiply-adds in the time it reads one byte from memory, where each layer takes the maximum of its compute time and parameter-read time. Does doubling compute throughput or doubling memory bandwidth speed up single-image inference ($B = 1$) more? Which speeds up training at $B = 128$ more?

1. [code] **Batch size, throughput, and memory.** ● Train `AlexNet` as in this section while varying only the batch size.
    1. Using problem [Memory and compute ledger](#ex_alexnet-memory-compute-ledger), predict the largest training batch size that fits in your GPU's memory.
    1. Starting from batch size 32 and doubling, find the largest batch size that trains without running out of memory and explain the main source of any gap against your prediction.
    1. Measure training throughput (images/second) across at least four batch sizes up to that limit. Beyond which batch size does throughput plateau, and why?

[Discussions](https://d2l.discourse.group/t/76)

## Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet <a id="sec_blocks" name="sec_blocks"></a>

AlexNet ([Section 7.1](#sec_alexnet)) was crafted layer by layer: an $11 \times 11$
kernel here, 384 channels there, and max-pooling after the first, second, and
fifth convolutions. Hand-tuning every layer is manageable for an eight-layer
model, but scaling to twenty or more layers calls for systematic design rules.
Equally striking, AlexNet concentrates 92% of its 47 million parameters inside
its fully connected classification head—where they contribute only 5% of the
arithmetic and rely on heavy dropout to avoid memorizing the training set.
Between 2013 and 2014, three landmark architectures tackled these bottlenecks
in turn. Even though practitioners rarely deploy these exact models today, the
structural ideas they introduced appear in virtually every modern convnet.

First, *VGG* (Simonyan & Zisserman, 2014) shifted design from individual
layers to repeatable *blocks* of small $3 \times 3$ convolutions
followed by pooling, turning an entire architecture into a compact list of
block specifications. Second, *Network in Network* (NiN)
(Lin et al., 2013) eliminated the bloated fully connected head
altogether, mixing channels at every pixel via $1 \times 1$ convolutions and
reducing the final feature maps directly to class scores with global average
pooling. Third, *GoogLeNet* (Szegedy et al., 2015) avoided committing
to a single kernel size by running multiple filter sizes in parallel inside
each block, keeping the larger convolutions affordable through $1 \times 1$
channel-reduction bottlenecks. Below we build all three architectures, count
their parameters and multiply-adds just as we did for AlexNet, and train them
on Fashion-MNIST under the same cosine schedule so we can compare them side by
side.

<a id="blocks-imports" name="blocks-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### VGG: Blocks as the Unit of Design <a id="sec_vgg" name="sec_vgg"></a>

#### Stacks of $3 \times 3$ Convolutions <a id="subsec_vgg-blocks" name="subsec_vgg-blocks"></a>

If every convolutional layer were followed by stride-2 pooling, an input of width $d$ could support at most $\lfloor\log_2 d\rfloor$ layers before collapsing to $1 \times 1$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Going deeper requires stacking several stride-1, shape-preserving convolutions at each spatial resolution before downsampling.

VGG (Simonyan & Zisserman, 2014) standardized on $3 \times 3$ kernels—the smallest symmetric filter that captures left/right and up/down neighbors. Two stacked $3 \times 3$ layers cover the same $5 \times 5$ receptive field as one $5 \times 5$ layer using $2 \cdot 9c^2 = 18c^2$ weights instead of $25c^2$; three stacked $3 \times 3$ layers cover a $7 \times 7$ window with $27c^2$ weights instead of $49c^2$ while inserting three ReLU nonlinearities instead of one. A *VGG block* stacks `num_convs` padded $3 \times 3$ convolutions with ReLU, followed by $2 \times 2$ stride-2 max-pooling:

<a id="vgg-vgg-blocks" name="vgg-vgg-blocks"></a>

```python
def vgg_block(num_convs, out_channels):
    layers = []
    for _ in range(num_convs):
        layers.append(nn.LazyConv2d(out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)
```

#### The VGG Network <a id="subsec_vgg-network" name="subsec_vgg-network"></a>

A complete VGG network chains a sequence of these blocks together and attaches
AlexNet's dense classification head—two 4096-unit hidden layers with dropout
followed by the output layer. [Figure: AlexNet (left) and VGG-11 (right) for single-channel $224 \times 224$…](#fig_vgg) contrasts VGG-11 with AlexNet.
Five pooling stages halve a $224 \times 224$ input down to $7 \times 7$, while
channel width doubles from stage to stage until reaching 512.

![AlexNet (left) and VGG-11 (right) for single-channel $224 \times 224$ images and ten classes; the input is at the bottom. AlexNet's layers are chosen one by one; VGG repeats one block, several $3 \times 3$ convolutions followed by max-pooling, at growing channel counts.](img/arch-vgg.svg)

<a id="fig_vgg" name="fig_vgg"></a>

Because every VGG block is completely specified by two integers (its number of
convolutions and its output channel count), the entire convolutional trunk can
be passed in as a list of `(num_convs, out_channels)` tuples (`arch`). Rather
than defining one rigid architecture, VGG defines a *parameterized family*:
VGG-11, VGG-16, and VGG-19 share the exact same class and differ only in
`arch`. Treating network topology as modular data rather than hand-wired code
is VGG's most enduring legacy. As in [Section 7.1](#sec_alexnet), we initialize all
networks in this section with He-normal weights and zero biases.

As for AlexNet, the `Trainer` calls `weight_init` on every layer once the
first minibatch has fixed the shapes of the lazy layers.

<a id="vgg-vgg-network-1" name="vgg-vgg-network-1"></a>

```python
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        conv_blks = [vgg_block(num_convs, out_channels)
                     for (num_convs, out_channels) in arch]
        self.net = nn.Sequential(*conv_blks, *self.head())

    def head(self):  # AlexNet's fully connected head
        return [nn.Flatten(),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(self.num_classes)]

    def weight_init(self, module):  # He-normal weights, zero biases
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

VGG-11, the smallest variant in the original paper, stacks five blocks with
(1, 1, 2, 2, 2) convolutional layers and (64, 128, 256, 512, 512) channels—eight
convolutional layers plus three dense layers, totaling 11 parameterized
layers. Let us inspect the intermediate tensor shapes on a single
$224 \times 224$ image.

<a id="vgg-vgg-network-2" name="vgg-vgg-network-2"></a>

```python
VGG(arch=((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))).layer_summary(
    (1, 1, 224, 224))
```

The final convolutional block outputs a $512 \times 7 \times 7$ tensor,
flattening to 25,088 features entering the dense head. Tallying the layers as
in AlexNet shows that VGG-11 contains 128.8 million parameters and performs
7.5 billion multiply-adds per image—eight times AlexNet's compute. Once again,
parameters and computation live in completely different places: the dense head
holds 93% of all weights, with its first $25{,}088 \times 4096$ matrix alone
accounting for 103 million parameters.

#### Training <a id="training" name="training"></a>

Since running eight times AlexNet's compute is unnecessarily heavy for a
Fashion-MNIST demonstration, we train a quarter-width VGG-11 with channel
counts 16, 32, 64, 128, and 128, which executes 512 million multiply-adds per
image—roughly half of AlexNet's 938 million. All other training settings match
[Section 7.1](#sec_alexnet): $224 \times 224$ upsampled images, batch size 128, and
10 epochs of SGD with the warmup-and-cosine schedule of [Section 7.1](#sec_alexnet),
reusing AlexNet's `configure_optimizers`.

The only hyperparameter that varies across networks in this section is the
peak learning rate. At a peak of 0.1, several of the unnormalized architectures
below sit dangerously close to instability, occasionally diverging or stalling
at chance; those models are trained at 0.03 instead. Our quarter-width VGG
trains smoothly at 0.1 and gains 1.5 to 2 percentage points over 0.03, so
we run it at 0.1.

<a id="blocks-training-1" name="blocks-training-1"></a>

```python
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

With the cosine warmup schedule attached, we train our quarter-width `VGG` on
$224 \times 224$ Fashion-MNIST for 10 epochs and store its validation trajectory
in `val_acc['VGG']`.

<a id="vgg-training" name="vgg-training"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = VGG(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)), lr=0.1,
            num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc = {'VGG': trainer.history['val_acc']}  # for the comparison below
```

Our quarter-width VGG reaches roughly 93% validation accuracy, two percentage
points ahead of AlexNet with roughly half the arithmetic. To be fair, much of
that lead reflects the higher learning rate: at AlexNet's peak of 0.03, the
same VGG finishes just under 92%, as we verify shortly. Notice, however, what
narrowing the convolutional trunk failed to fix: although the convolutions
shrank to just 0.6 million parameters, the dense head still maps
$128 \times 7 \times 7 = 6272$ activations to 4096 hidden units, accounting
for 42.5 million of the model's 43.1 million parameters—an astonishing 99%.
Blocks regularized the body of the network, leaving the head as bloated as
ever.

### NiN: $1 \times 1$ Convolutions and Global Average Pooling <a id="sec_nin" name="sec_nin"></a>

A dense classification head consumes tens of millions of parameters because it
assigns a separate weight linking every spatial coordinate of every channel to
every hidden unit. All of that capacity serves a single task: summarizing the
final feature maps into class logits. *Network in Network* (NiN) asks whether
we can dispense with that dense head entirely, while simultaneously enriching
the nonlinearity within each convolutional block. Recall that a standard
convolution followed by a ReLU applies only a thresholded linear filter to
each local patch. To compute a richer nonlinear function of the same spatial
window without enlarging the kernel, we can stack per-pixel channel-mixing
layers—precisely the $1 \times 1$ convolutions introduced in
[The $1\times 1$ Convolution](11_chapter_convolutional-neural-networks.md#subsec_1x1).

#### NiN Blocks <a id="nin-blocks" name="nin-blocks"></a>

Because a $1 \times 1$ convolution applies the same fully connected layer
independently at every pixel, following a spatial convolution with two
$1 \times 1$ convolutions (each paired with ReLU) places a miniature
one-hidden-layer MLP at every spatial location—hence the name *network in
network*. [Figure: The head of VGG (left) and the end of NiN (right), both for ten…](#fig_nin) contrasts VGG's dense head with the end of NiN.

![The head of VGG (left) and the end of NiN (right), both for ten classes; the input is at the bottom. VGG flattens its last feature map into fully connected layers. After dropout, NiN's last block, a $3 \times 3$ convolution and two $1 \times 1$ convolutions with no ReLU after the last one, emits one channel per class, and global average pooling turns each channel into one score.](img/arch-nin.svg)

<a id="fig_nin" name="fig_nin"></a>

<a id="nin-nin-blocks" name="nin-nin-blocks"></a>

```python
def nin_block(out_channels, kernel_size, strides, padding, num_classes=None):
    layers = [
        nn.LazyConv2d(out_channels, kernel_size, strides, padding), nn.ReLU(),
        nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    if num_classes is None:
        layers += [nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(nn.LazyConv2d(num_classes, kernel_size=1))
    return nn.Sequential(*layers)
```

#### Global Average Pooling <a id="global-average-pooling" name="global-average-pooling"></a>

For its backbone, NiN mirrors AlexNet's early kernel sizes and channel counts:
blocks starting with $11 \times 11$, $5 \times 5$, and $3 \times 3$
convolutions of widths 96, 256, and 384, each followed by $3 \times 3$
max-pooling with stride 2. At the top of the network, however, NiN breaks
decisively with AlexNet and VGG. After dropout, a fourth 384-channel NiN block
terminates in a $1 \times 1$ convolution whose output channel count equals the
number of classes (10 for Fashion-MNIST), and *global average pooling*
averages each of those ten feature maps across all spatial coordinates to
produce the ten class logits directly. With zero parameters in the pooling
head, the final block itself must learn to produce high average spatial
responses in the channel corresponding to the true class.

Notice an important implementation detail: when `num_classes` is passed to
`nin_block`, that final $1 \times 1$ convolution omits the ReLU activation
because its outputs are raw class logits. Placing a ReLU on the logits would
risk permanently killing a class: if every spatial position of a class channel
ever became negative across the dataset, its logit and gradient would vanish
identically, preventing SGD from ever reviving it.

Global average pooling brings a second conceptual advantage alongside its
parameter savings. Because convolutions are translation-equivariant and
averaging over all spatial coordinates is invariant to permutations, the
resulting class scores do not depend on *where* an object appears in the image
(up to border and striding effects). By contrast, a flattened dense head
assigns distinct weights to each spatial cell and must relearn every object at
every position.

<a id="nin-nin-model-1" name="nin-nin-model-1"></a>

```python
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nin_block(96, kernel_size=11, strides=4, padding=0),
            nn.MaxPool2d(3, stride=2),
            nin_block(256, kernel_size=5, strides=1, padding=2),
            nn.MaxPool2d(3, stride=2),
            nin_block(384, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2d(3, stride=2),
            nn.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding=1,
                      num_classes=num_classes),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten())

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

Let us trace the tensor shapes on a single $224 \times 224$ input.

<a id="nin-nin-model-2" name="nin-nin-model-2"></a>

```python
NiN().layer_summary((1, 1, 224, 224))
```

Just as in AlexNet, the spatial dimensions step down from 224 to 54, 26, 12,
and 5, after which the final NiN block emits ten $5 \times 5$ score maps that
global average pooling collapses to ten logits. Eliminating the dense head
slashes the parameter count to just 3.4 million (only 7% of AlexNet's
footprint), while total arithmetic stays comparable at 798 million multiply-adds
per image (versus 938 million for AlexNet), because the added $1 \times 1$
convolutions shift computation into the convolutional body.

#### Training NiN <a id="training-nin" name="training-nin"></a>

We train NiN with the same optimizer schedule as VGG, using a peak learning
rate of 0.03 because runs at 0.1 occasionally diverge.

<a id="nin-training" name="nin-training"></a>

```python
NiN.configure_optimizers = VGG.configure_optimizers  # AlexNet's schedule
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = NiN(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['NiN'] = trainer.history['val_acc']
```

After 10 epochs, NiN reaches roughly 89% validation accuracy—about two points
below AlexNet and four below our quarter-width VGG. Its training loss finishes
near 0.30 (compared with ~0.22 for AlexNet) with its validation loss tracking
closely, indicating that in 10 epochs NiN underfits slightly without
overfitting. As an architecture on its own, NiN is modest for its arithmetic
cost; its lasting impact comes from the two reusable primitives it
popularized: $1 \times 1$ channel-mixing convolutions and global average
pooling heads.

#### A Pooled Head for VGG <a id="a-pooled-head-for-vgg" name="a-pooled-head-for-vgg"></a>

Because NiN alters both the convolutional body and the classifier head
simultaneously, its score alone does not tell us how much the dense head was
actually contributing. To isolate the head cleanly, we keep the exact same
quarter-width VGG body and override only `VGG.head`. In `PooledVGG`, global
average pooling summarizes the 128 output channels of the final block, and a
single linear layer maps those 128 features directly to the ten classes—cutting
away 42.5 million of the network's 43.1 million parameters (and the same
number of multiply-adds).

<a id="nin-training-2" name="nin-training-2"></a>

```python
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.LazyLinear(self.num_classes)]
```

Because `PooledVGG`, like `NiN`, can diverge or collapse at 0.1, we train both
`VGG` and `PooledVGG` at the matched peak learning rate `lr=0.03` and store
their final validation accuracies in `heads`.

<a id="nin-training-3" name="nin-training-3"></a>

```python
heads = {}  # Both heads at peak 0.03, the rate the pooled head tolerates
for net in (VGG, PooledVGG):
    model = net(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)),
                lr=0.03, num_steps=10 * len(data.train_dataloader()))
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    heads[net.__name__] = round(trainer.history['val_acc'][-1], 3)
val_acc['PooledVGG'] = trainer.history['val_acc']
heads
```

`PooledVGG` finishes at 89--90% validation accuracy, roughly two percentage
points behind the dense-headed `VGG` (91--92% at the same 0.03 peak), with a
higher training loss (~0.25 vs. ~0.20). Thus, for this narrow convolutional
body trained for 10 epochs on Fashion-MNIST, the extra capacity of the dense
head is worth roughly two accuracy points—at the expense of 99% of the model's
parameters.

### GoogLeNet: Multi-Branch Blocks <a id="sec_googlenet" name="sec_googlenet"></a>

Every architecture so far has forced the designer to pick a single kernel size
at each layer: $1 \times 1$ mixes channels locally, $3 \times 3$ captures fine
textures, and $5 \times 5$ spans broader neighborhoods, yet objects in real
photographs appear at every scale. GoogLeNet sidesteps that choice altogether:
its *Inception block* processes the same input through multiple kernel sizes
in parallel and concatenates their outputs along the channel axis. Running
multiple filter sizes at once would naively explode both parameters and
computation, so GoogLeNet borrows NiN's $1 \times 1$ convolution as a
dimensionality-reduction bottleneck ahead of every expensive spatial filter.

#### The Inception Block <a id="the-inception-block" name="the-inception-block"></a>

As shown in [Figure: The Inception block; the input is at the bottom](#fig_inception), each Inception block splits its input
across four parallel branches: (1) a $1 \times 1$ convolution; (2) a
$1 \times 1$ channel reduction followed by a $3 \times 3$ convolution; (3) a
$1 \times 1$ channel reduction followed by a $5 \times 5$ convolution; and
(4) a $3 \times 3$ stride-1 max-pooling layer followed by a $1 \times 1$
convolution. Every branch pads its input to preserve spatial height and width
so the four outputs can be concatenated cleanly along the channel dimension.
The per-branch channel counts act as tuning knobs allocating capacity across
spatial scales. (The block's name playfully nods to the film *Inception* and
the deep-learning meme "we need to go deeper.")

![The Inception block; the input is at the bottom. Four parallel branches read the same input with different kernel sizes; $1 \times 1$ convolutions reduce the number of channels before the $3 \times 3$ and $5 \times 5$ convolutions; the branch outputs are concatenated along the channel dimension. The shapes are those of the first Inception block of GoogLeNet on a $224 \times 224$ input.](img/arch-inception-block.svg)

<a id="fig_inception" name="fig_inception"></a>

<a id="googlenet-inception-blocks" name="googlenet-inception-blocks"></a>

```python
class Inception(nn.Module):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        self.b1_1 = nn.LazyConv2d(c1, kernel_size=1)
        self.b2_1 = nn.LazyConv2d(c2[0], kernel_size=1)
        self.b2_2 = nn.LazyConv2d(c2[1], kernel_size=3, padding=1)
        self.b3_1 = nn.LazyConv2d(c3[0], kernel_size=1)
        self.b3_2 = nn.LazyConv2d(c3[1], kernel_size=5, padding=2)
        self.b4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.b4_2 = nn.LazyConv2d(c4, kernel_size=1)

    def forward(self, x):
        b1 = F.relu(self.b1_1(x))
        b2 = F.relu(self.b2_2(F.relu(self.b2_1(x))))
        b3 = F.relu(self.b3_2(F.relu(self.b3_1(x))))
        b4 = F.relu(self.b4_2(self.b4_1(x)))
        return torch.cat((b1, b2, b3, b4), dim=1)
```

GoogLeNet's first Inception block vividly illustrates the savings of $1 \times 1$
channel reduction. On a $224 \times 224$ input, it receives 192 channels at
$28 \times 28$ resolution ([Figure: The Inception block; the input is at the bottom](#fig_inception)). With branch widths
$c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$, and $c_4 = 32$, it outputs
$64 + 128 + 32 + 32 = 256$ channels at the same $28 \times 28$ resolution.
Applying a $5 \times 5$ convolution directly from 192 channels to 32 would
require $25 \cdot 192 \cdot 32 = 153{,}600$ weights. Projecting 192 channels
down to 16 first costs only $192 \cdot 16 = 3{,}072$ weights for the
$1 \times 1$ reduction plus $25 \cdot 16 \cdot 32 = 12{,}800$ for the
$5 \times 5$ filter—15,872 weights in all, a nearly tenfold reduction in both
parameters and multiply-adds. Placing a narrow $1 \times 1$ projection ahead
of an expensive spatial convolution is called a *bottleneck*, and it became
one of the most widely adopted primitives in deep vision, reappearing in
[ResNeXt](#subsec_resnext) and [Section 7.5](#sec_efficient_cnns).

#### Stem, Body, and Head <a id="stem-body-and-head" name="stem-body-and-head"></a>

At a macro level, GoogLeNet established the three-part *stem--body--head*
blueprint shared by almost all modern vision backbones. The *stem* ingests
raw pixels through a short stack of standard convolutions and pooling layers
(here three convolutions and two max-poolings), rapidly reducing spatial
resolution eightfold while expanding to 192 channels. The *body* chains nine
Inception blocks arranged in three stages of two, five, and two blocks,
separated by stride-2 max-pooling. Finally, the *head* adopts NiN's compact
design: global average pooling followed by a single linear classifier layer.

The per-branch widths of the nine Inception blocks were hand-tuned in the
original paper rather than derived from a simple formula. Just as in VGG, we
encode the entire schedule as structured data—a tuple of stages, each holding
one configuration tuple per Inception block:

<a id="blocks-stem-body-and-head-1" name="blocks-stem-body-and-head-1"></a>

```python
googlenet_arch = (
    ((64, (96, 128), (16, 32), 32), (128, (128, 192), (32, 96), 64)),
    ((192, (96, 208), (16, 48), 64), (160, (112, 224), (24, 64), 64),
     (128, (128, 256), (24, 64), 64), (112, (144, 288), (32, 64), 64),
     (256, (160, 320), (32, 128), 128)),
    ((256, (160, 320), (32, 128), 128), (384, (192, 384), (48, 128), 128)))
```

Passing `arch` into `GoogLeNet` assembles the stem, the three Inception stages
separated by max-pooling, and the global-pooling head.

<a id="blocks-stem-body-and-head-2" name="blocks-stem-body-and-head-2"></a>

```python
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        pool = lambda: nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        stem = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            pool(),
            nn.LazyConv2d(64, kernel_size=1), nn.ReLU(),
            nn.LazyConv2d(192, kernel_size=3, padding=1), nn.ReLU(), pool())
        body = [nn.Sequential(*[Inception(*c) for c in group])
                for group in arch]
        head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                             nn.LazyLinear(num_classes))
        self.net = nn.Sequential(stem, body[0], pool(), body[1], pool(),
                                 body[2], head)

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

With five stride-2 downsampling operations in total, three inside the stem
(the initial $7 \times 7$ convolution plus two max-poolings) and two between
the Inception stages, GoogLeNet shrinks spatial resolution by a factor of 32.
To keep Fashion-MNIST training brisk, we resize inputs to $96 \times 96$, so
the three Inception stages operate at $12 \times 12$, $6 \times 6$, and
$3 \times 3$ while channel depth climbs from 192 after the stem to 480, 832,
and 1024.

<a id="googlenet-googlenet-model-7" name="googlenet-googlenet-model-7"></a>

```python
GoogLeNet().layer_summary((1, 1, 96, 96))
```

GoogLeNet is by far the deepest architecture in this section, spanning 22
parameterized layers along its longest path (three in the stem, two per
Inception block across nine blocks, and the linear head). As with NiN, we
train it at a peak learning rate of 0.03 because occasional runs at 0.1 stall
at chance. Keep one experimental detail in mind for the comparison below:
because we train on $96 \times 96$ rather than $224 \times 224$ inputs,
GoogLeNet's 6.0 million parameters require only 276 million multiply-adds per
image.

<a id="blocks-stem-body-and-head-3" name="blocks-stem-body-and-head-3"></a>

```python
GoogLeNet.configure_optimizers = VGG.configure_optimizers
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = GoogLeNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['GoogLeNet'] = trainer.history['val_acc']
```

After 10 epochs, GoogLeNet finishes near 91% validation accuracy, matching
AlexNet at the same peak learning rate, with a slightly lower training loss
(just below 0.20) and a matching validation loss (~0.25).

### Comparing the Networks <a id="comparing-the-networks" name="comparing-the-networks"></a>

Because the cosine schedule decays the learning rate smoothly to zero, final-epoch
validation accuracy is stable across all four models and lets us compare them
directly:

<a id="blocks-comparing-the-networks" name="blocks-comparing-the-networks"></a>

```python
{name: round(acc[-1], 3) for name, acc in val_acc.items()}  # After 10 epochs
```

[Table: Parameters, multiply-adds, and Fashion-MNIST validation accuracy of…](#tab_blocks_scoreboard) brings together LeNet, AlexNet, and all four
architectures from this section, listing input resolution, parameter count,
multiply-adds per image, peak learning rate, and Fashion-MNIST validation
accuracy.

Parameters, multiply-adds, and Fashion-MNIST validation accuracy of the networks of [Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), [Section 7.1](#sec_alexnet), and this section. Multiply-adds are per image at the training input size. Accuracies are after 10 epochs at the peak learning rate given, as ranges over repeated runs; a single value means that the runs agree to within half a point. LeNet's are after 30 epochs at a constant learning rate.

<a id="tab_blocks_scoreboard" name="tab_blocks_scoreboard"></a>

| network | input | parameters | multiply-adds | peak rate | validation accuracy |
|:--|:--|--:|--:|--:|:--|
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88–90% (30 epochs) |
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91% |
| VGG, quarter width | $224 \times 224$ | 43.1M | 512M | 0.1 | 93% |
| VGG, quarter width | $224 \times 224$ | 43.1M | 512M | 0.03 | 91–92% |
| VGG, quarter width, pooled head | $224 \times 224$ | 0.6M | 470M | 0.03 | 89–90% |
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89% |
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91% |

Three lessons stand out from [Table: Parameters, multiply-adds, and Fashion-MNIST validation accuracy of…](#tab_blocks_scoreboard):

1. **Raw arithmetic does not dictate accuracy:** Quarter-width VGG achieves the highest accuracy at half of AlexNet's multiply-adds, whereas NiN spends nearly as much compute as AlexNet yet finishes two points lower.
2. **Bottlenecks and stem downsampling slash parameter and pixel budgets:** GoogLeNet matches AlexNet's 91% accuracy with $8\times$ fewer parameters (6.0M vs. 46.8M) and $96 \times 96$ inputs (276M multiply-adds, though at $224 \times 224$ GoogLeNet performs ~1.5B multiply-adds).
3. **Global average pooling trades a small accuracy margin on narrow trunks for massive parameter savings:** Swapping `VGG`'s dense head for global average pooling (`PooledVGG`) removes 99% of its parameters (43.1M $\to$ 0.6M) at a cost of ~2 percentage points on Fashion-MNIST, while on ImageNet GoogLeNet's deeper body with a pooled head decisively beat 144M-parameter VGG models.

Notice also a shared ceiling across all four networks: none normalizes intermediate activations, none exceeds ~22 layers without auxiliary heads or staged pretraining, and NiN, `PooledVGG`, and GoogLeNet all become unstable when the peak learning rate rises from 0.03 to 0.1. In [Section 7.3](#sec_batch_norm), we fix this scale fragility directly.

### Summary <a id="summary-2" name="summary-2"></a>

After AlexNet, deep vision shifted from hand-designing individual layers to
composing modular blocks. VGG introduced repeatable stacks of padded
$3 \times 3$ convolutions and pooling, showing that small stacked kernels
capture wide receptive fields with fewer weights and more nonlinearities while
turning network topology into data. NiN introduced $1 \times 1$ per-pixel
channel mixing and replaced massive dense classifier heads (which hold over
90% of the weights in AlexNet and VGG) with parameter-free global average
pooling. GoogLeNet combined multi-scale parallel branches with $1 \times 1$
bottlenecks inside a clean stem--body--head layout. On Fashion-MNIST under a
shared cosine warmup schedule, quarter-width VGG leads in accuracy, GoogLeNet
matches AlexNet with an eighth of its parameters, and swapping VGG's dense
head for global average pooling saves 99% of its parameters at a cost of
roughly two percentage points.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **VGG-16 from its configuration.** VGG-16 stacks 13 convolutional layers in five blocks with `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))` and three fully connected layers of 4096, 4096, and 1000 units on $224 \times 224$ RGB images.
    1. Count its parameters and multiply-adds by hand, separately for the convolutional body and the fully connected head, and verify your total against the 138 million parameters reported by Simonyan & Zisserman (2014).
    1. Which single layer holds the most parameters? Which layers perform the most multiply-adds, and why do several convolutional layers tie?

1. [code] **Native resolution.** Fashion-MNIST images are $28 \times 28$, so upsampling to $224 \times 224$ spends compute without adding information.
    1. Train quarter-width `VGG` (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) on images resized to $56 \times 56$ and $84 \times 84$. State the spatial size of the feature map entering the dense head at each resolution, and compare validation accuracy and epoch time against the $224 \times 224$ run.
    1. `GoogLeNet` accepts a $28 \times 28$ input as written because every stride-2 step pads to halve resolution (rounding up). Compute the spatial resolution at which each of the three Inception stages operates on a $28 \times 28$ input. What do the $3 \times 3$ and $5 \times 5$ branches compute at the final stage?

1. **Where the savings come from.** ● Using the layer counts of this section and [Table: Parameters and multiply-adds per example of the layers of AlexNet…](#tab_alexnet_cost):
    1. For VGG-11, `NiN`, and `GoogLeNet` on a single-channel $224 \times 224$ image with 10 classes, split the parameters and multiply-adds between the convolutional layers and the classification head.
    1. Relative to VGG-11, does `NiN` save more parameters in its body or in its head? What about `GoogLeNet`? Answer the same questions for multiply-adds and name the design choice responsible for each saving.

1. [code] **Single-branch Inception ablation.** ● Build a variant of `GoogLeNet` whose Inception blocks keep only the $3 \times 3$ branch with its $1 \times 1$ reduction: let the $3 \times 3$ convolution emit as many channels as the full four-branch block, and choose the $1 \times 1$ reduction width so each block's parameter count stays within 10% of the original. Train both networks on $96 \times 96$ Fashion-MNIST and compare validation accuracy. What does the result say about mixing kernel sizes within a block?

[Discussions](https://d2l.discourse.group/t/78)

## Normalization Layers <a id="sec_batch_norm" name="sec_batch_norm"></a>

When we trained LeNet in [Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), the learning rate that worked
smoothly for an MLP broke down: at 0.1, validation accuracy lingered at chance
for several epochs and reached only about 73% after ten, forcing us to boost
the learning rate twentyfold to 2.0 and train for 30 epochs to reach ~89%. We
encountered the same fragility in [Section 7.2](#sec_blocks), where a peak learning
rate of 0.1 trained VGG cleanly yet caused NiN and GoogLeNet to stall or
diverge. A five-layer network ought not to be this sensitive to its step size.
Why does the usable learning rate depend so delicately on architecture, and
can we insert a layer inside the network to eliminate that fragility?

The root cause is how signal and gradient scales drift as they propagate
through depth. Each of LeNet's four sigmoid layers shrinks backpropagated
gradients by at least a factor of $1/4$, leaving early layers with tiny
updates compared with later ones so that no single learning rate fits the
whole network. Adding depth compounds the issue because every layer rescales
the activations entering the next. Although ReLU activations and careful
initialization ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)) balance activation variance at step
zero, nothing keeps those scales aligned once gradient updates begin moving
the weights.

*Batch normalization* (Ioffe & Szegedy, 2015) solves this dynamically
throughout training. Placed right before a layer's nonlinearity, it
standardizes each feature using the mean and variance of the current
minibatch, then applies a learned scale and shift. That simple transformation
stabilizes both forward activations and backward gradients while rendering
each normalized layer invariant to weight rescaling. As we will observe below,
adding batch normalization lets LeNet train cleanly not just at the MLP's
learning rate, but across a 300-fold range of step sizes. Alongside the
residual connections of the next section, batch normalization unlocked
networks over a hundred layers deep—even though researchers still debate the
exact mechanisms behind its full empirical power. Because batch normalization
couples examples within a minibatch, however, it degrades when minibatches are
very small; in the second half of this section we introduce *layer
normalization* and *group normalization*, which normalize each example on its
own.

<a id="batch-norm-batch-normalization" name="batch-norm-batch-normalization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Batch Normalization <a id="batch-normalization" name="batch-normalization"></a>

#### Standardizing over a Minibatch <a id="standardizing-over-a-minibatch" name="standardizing-over-a-minibatch"></a>

Consider a single pre-activation feature computed by a fully connected layer
across a minibatch $\mathcal{B}$ of $m$ examples, producing scalar values
$x_1, \ldots, x_m$. Batch normalization computes their sample mean and sample
variance across the minibatch,

$$
\begin{aligned}
\hat{\mu}_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m x_i, \\
\hat{\sigma}^2_\mathcal{B} &= \frac{1}{m} \sum_{i=1}^m (x_i - \hat{\mu}_\mathcal{B})^2,
\end{aligned}
$$

and transforms each value via

$$
\textrm{BN}(x_i) = \gamma \\, \frac{x_i - \hat{\mu}_\mathcal{B}}
{\sqrt{\hat{\sigma}^2_\mathcal{B} + \epsilon}} + \beta.
$$

<p align="right">(7.3.1)</p>

<a id="eq_batchnorm" name="eq_batchnorm"></a>

The fraction standardizes the feature across the minibatch to zero mean and
variance $\hat{\sigma}^2_\mathcal{B} / (\hat{\sigma}^2_\mathcal{B} +
\epsilon)$, just shy of 1. The tiny constant $\epsilon \gt  0$ (typically
$10^{-5}$) guards against division by zero whenever all entries in the
minibatch coincide. In a layer with multiple features, each feature is
normalized independently using its own minibatch mean and variance.

As a concrete check, the four values $(2, 4, 6, 8)$ have mean 5 and variance
$(9 + 1 + 1 + 9)/4 = 5$, standardizing (up to $\epsilon$) to
$(x_i - 5)/\sqrt{5} \approx (-1.34, -0.45, 0.45, 1.34)$. Notice that
$(20, 40, 60, 80)$ and $(102, 104, 106, 108)$ map to the exact same four
numbers: standardization strips away both the arbitrary scale and the offset
of the incoming feature.

Zero mean and unit variance, however, are not necessarily ideal for every
downstream activation function—a sigmoid, for example, behaves nearly linearly
over unit-variance inputs. To restore full representational freedom,
[Eq. 7.3.1](#eq_batchnorm) introduces a learnable *scale* $\gamma$ and *shift*
$\beta$ for each feature, initialized to $\gamma = 1$ and $\beta = 0$ and
trained alongside the network weights. Because setting $\gamma$ and $\beta$
to the dataset's true standard deviation and mean recovers the original
unnormalized feature (up to minibatch sampling fluctuations), batch
normalization does not reduce the expressive power of the network.

#### Scale Invariance <a id="scale-invariance" name="scale-invariance"></a>

Stripping away feature scale produces two powerful effects on optimization.
The first is immediate and directly explains how batch normalization rescues
LeNet: whenever a feature varies very little across a minibatch (for instance,
after passing through saturating sigmoids clustered near $1/2$), dividing by
its tiny standard deviation $\hat{\sigma}_\mathcal{B}$ restores unit variance
on the forward pass, and by the chain rule amplifies its backpropagated
gradient by the same factor $1/\hat{\sigma}_\mathcal{B}$. Vanishing signals
and vanishing gradients are both automatically rescaled.

The second effect is subtler and acts on the layer weights themselves. Write
$x_i = \mathbf{w}^\top \mathbf{h}_i + b$ for the pre-activation of example
$i$. Scaling $\mathbf{w}$ and $b$ by any positive constant $a \gt  0$ scales
every $x_i$, their mean, and their standard deviation by $a$, leaving the
normalized output unchanged (ignoring $\epsilon$):

$$\textrm{BN}(a \mathbf{w}^\top \mathbf{h}_i + a b) =
\textrm{BN}(\mathbf{w}^\top \mathbf{h}_i + b).$$

Consequently, the loss depends only on the *direction* of $\mathbf{w}$, not
its Euclidean norm. Differentiating both sides with respect to $\mathbf{w}$
reveals that the gradient at $a \mathbf{w}$ equals $1/a$ times the gradient
at $\mathbf{w}$ (Ioffe & Szegedy, 2015): small weights receive larger
gradients while large weights receive smaller ones.

Consider what happens if we choose an overly aggressive learning rate $\eta$.
Because the loss is constant along the radial ray of $\mathbf{w}$, the
gradient $\mathbf{g}$ is orthogonal to $\mathbf{w}$, so every SGD step
strictly increases the weight norm:
$\\|\mathbf{w} - \eta \mathbf{g}\\|^2 = \\|\mathbf{w}\\|^2 + \eta^2 \\|\mathbf{g}\\|^2$.
An excessively large step inflates $\\|\mathbf{w}\\|$ rapidly, which in turn
shrinks all subsequent gradients by the same factor—creating a built-in
self-stabilizing feedback loop for large learning rates
(Arora et al., 2019).

Keep the caveats of this analysis in mind. Strictly speaking, it assumes
plain SGD without weight decay (under weight decay, weight norms reach an
equilibrium where outward gradient growth balances inward decay); it applies
only to layers immediately followed by normalization (not the final output
layer of a classifier); and it cannot stop divergence during the very first
few steps before weight norms grow. Even with those caveats, scale invariance
provides our clearest explanation for why normalized networks tolerate vastly
wider learning-rate ranges.

#### Fully Connected and Convolutional Layers <a id="fully-connected-and-convolutional-layers" name="fully-connected-and-convolutional-layers"></a>

For a fully connected layer with weights $\mathbf{W}$, bias $\mathbf{b}$, and
nonlinearity $\phi$, batch normalization is placed between the affine
transformation and the activation function, as proposed in
Ioffe & Szegedy (2015):

$$\mathbf{h} = \phi(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b})).$$

Here each output unit is treated as a separate feature with its own minibatch
mean, variance, $\gamma_j$, and $\beta_j$.

For a convolutional layer, batch normalization respects translation
equivariance by treating each output *channel* as one feature, computing a
single mean and variance across both the $m$ minibatch examples *and* all
$p \times q$ spatial locations ($m \cdot p \cdot q$ values per channel). In
LeNet's first convolutional layer (6 channels of $28 \times 28$ with batch
size 128), each channel's statistics pool $128 \cdot 28 \cdot 28 = 100{,}352$
entries—far more stable than the 128 entries per unit in a dense layer. Each
channel likewise shares a single scalar $\gamma$ and $\beta$ across all
spatial coordinates so that the normalized layer remains shift-equivariant.

#### Training and Prediction <a id="training-and-prediction" name="training-and-prediction"></a>

At inference time, a deployed model often scores one image at a time, and its
prediction for a given input must be deterministic rather than dependent on
whatever other images happen to share its minibatch. Batch normalization
therefore operates in two distinct modes. In *training mode*, it normalizes
using the current minibatch's statistics as in [Eq. 7.3.1](#eq_batchnorm), while
updating exponential moving averages $\hat{\mu}$ and $\hat{\sigma}^2$
(initialized to 0 and 1) after every step:

$$
\begin{aligned}
\hat{\mu} &\leftarrow \rho \\, \hat{\mu} + (1 - \rho) \\, \hat{\mu}_\mathcal{B}, \\
\hat{\sigma}^2 &\leftarrow \rho \\, \hat{\sigma}^2 + (1 - \rho) \\, \hat{\sigma}^2_\mathcal{B}.
\end{aligned}
$$

<p align="right">(7.3.2)</p>

<a id="eq_bn_running" name="eq_bn_running"></a>

The *decay* $\rho$ governs the effective window of these running statistics: a
minibatch from $k$ steps ago carries weight $(1 - \rho)\rho^k$. At
$\rho = 0.9$, weights halve roughly every seven steps, averaging over roughly
the most recent $1/(1 - \rho) = 10$ minibatches (out of 469 minibatches of
size 128 per Fashion-MNIST epoch). In *prediction mode*, the layer freezes
these running estimates and normalizes every input with them, reducing batch
normalization to a fixed, deterministic affine transformation. Like dropout
([Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout)), batch normalization thus behaves differently during
training and evaluation.

Watch out for a notorious API inconsistency across libraries: some frameworks
name the parameter $\rho$ `momentum`, whereas others name $1 - \rho$
`momentum`—and neither has anything to do with optimization momentum.
Throughout this chapter we standardize on $\rho = 0.9$ and $\epsilon = 10^{-5}$,
passing them explicitly wherever a framework's defaults differ.

### Implementation from Scratch <a id="implementation-from-scratch" name="implementation-from-scratch"></a>

Below, `batch_norm` implements both [Eq. 7.3.1](#eq_batchnorm) and
[Eq. 7.3.2](#eq_bn_running) across training and prediction modes for both fully
connected (2D) and convolutional (4D) inputs.

Images are stored as (examples, channels, height, width), so the channel
axis is 1.

<a id="batch-norm-implementation-from-scratch-1" name="batch-norm-implementation-from-scratch-1"></a>

```python
def batch_norm(X, gamma, beta, moving_mean, moving_var, eps, momentum,
               training):
    if not training:
        # Prediction mode: normalize with the running estimates
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert len(X.shape) in (2, 4)
        # Fully connected: average over examples. Convolutional: over
        # examples and positions, one mean and variance per channel
        dims = 0 if len(X.shape) == 2 else (0, 2, 3)
        mean = X.mean(dim=dims, keepdim=True)
        var = ((X - mean) ** 2).mean(dim=dims, keepdim=True)
        X_hat = (X - mean) / torch.sqrt(var + eps)
        # Update the running estimates; `momentum` is the decay rho
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    Y = gamma * X_hat + beta  # Scale and shift
    return Y, moving_mean.detach(), moving_var.detach()
```

Wrapping `batch_norm` in a `BatchNorm` layer requires tracking two distinct
kinds of state: learnable parameters (`gamma` and `beta`) updated by the
optimizer, and non-trainable buffers (`moving_mean` and `moving_var`) that
the optimizer ignores yet the module still saves to disk and transfers to GPUs
alongside its weights.

<a id="batch-norm-implementation-from-scratch-2" name="batch-norm-implementation-from-scratch-2"></a>

```python
class BatchNorm(nn.Module):
    # `num_features`: outputs of a fully connected layer or channels of a
    # convolutional layer. `num_dims`: 2 or 4, the number of input axes
    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        # Scale and shift, learned, start at 1 and 0
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        # Running estimates, not learned, start at 0 and 1
        self.register_buffer('moving_mean', torch.zeros(shape))
        self.register_buffer('moving_var', torch.ones(shape))

    def forward(self, X):
        Y, moving_mean, moving_var = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_var,
            eps=1e-5, momentum=0.9, training=self.training)
        self.moving_mean.copy_(moving_mean)
        self.moving_var.copy_(moving_var)
        return Y
```

`register_buffer` registers a tensor that `model.to(device)` moves and
`state_dict()` saves, but that `parameters()` does not return. The
attribute `self.training` is set by `model.train()` and `model.eval()`,
which the Trainer calls before training and validation.

To verify our from-scratch implementation, we run both `BatchNorm` and the
framework's built-in layer (each with $\rho = 0.9$ and $\epsilon = 10^{-5}$)
on an identical minibatch of 128 six-channel $28 \times 28$ feature maps
drawn with mean 2 and standard deviation 3. Below we check that every output
channel has mean 0 and variance 1, that our output matches the framework's
built-in layer, and that the running means update properly after one step.

<a id="batch-norm-implementation-from-scratch-3" name="batch-norm-implementation-from-scratch-3"></a>

```python
X = 2 + 3 * torch.randn(128, 6, 28, 28)
bn, bn_ref = BatchNorm(6, num_dims=4), nn.BatchNorm2d(6)  # rho 0.9, eps 1e-5
with torch.no_grad():
    Y, Y_ref = bn(X), bn_ref(X)  # New layers are in training mode
{'largest channel mean': float(Y.mean(dim=(0, 2, 3)).abs().max()),
 'average channel variance': float(Y.var(dim=(0, 2, 3),
                                         unbiased=False).mean()),
 'largest difference': float((Y - Y_ref).abs().max()),
 'running means': bn.moving_mean.reshape(-1)}
```

Every channel now has zero mean and unit variance up to single-precision
roundoff, and our implementation matches the built-in layer to within
$10^{-6}$. After a single minibatch, the running means have moved a fraction
$1 - \rho = 0.1$ of the way from 0 toward the minibatch mean of 2.

`nn.BatchNorm2d(6)` uses PyTorch's default `momentum=0.1`, which is our
$\rho = 0.9$.

### LeNet with Batch Normalization <a id="lenet-with-batch-normalization" name="lenet-with-batch-normalization"></a>

Let us now return to LeNet ([Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet)) and put batch normalization
to the test. Keeping the exact same Xavier initialization, `BNLeNet` inserts
a built-in batch normalization layer after each of LeNet's four hidden layers
(the 6- and 16-channel convolutions and the 120- and 84-unit dense layers)
right before each sigmoid activation. Notice that we disable biases on those
four layers: subtracting the minibatch mean completely cancels any additive
bias immediately preceding batch normalization, while $\beta$ takes over its
role. Across all $6 + 16 + 120 + 84 = 226$ normalized features, trading 226
biases for 226 $(\gamma, \beta)$ pairs adds just 226 trainable parameters to
LeNet's 61,706.

<a id="batch-norm-concise-implementation-1" name="batch-norm-concise-implementation-1"></a>

```python
class BNLeNet(d2l.Classifier):
    """LeNet with batch normalization before each hidden sigmoid."""
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(  # No biases before batch normalization
            nn.LazyConv2d(6, kernel_size=5, padding=2, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.LazyConv2d(16, kernel_size=5, bias=False),
            nn.LazyBatchNorm2d(), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.LazyLinear(120, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(84, bias=False), nn.LazyBatchNorm1d(), nn.Sigmoid(),
            nn.LazyLinear(num_classes))

    weight_init = d2l.LeNet.weight_init  # Xavier weights, zero biases
```

`LazyBatchNorm2d` normalizes each channel of a four-axis input and
`LazyBatchNorm1d` each feature of a two-axis one. Their defaults,
`momentum=0.1` and `eps=1e-5`, are our $\rho = 0.9$ and $\epsilon$.
`BNLeNet` reuses LeNet's `weight_init`; only the output layer has a bias
for it to set to zero.

Before training, notice a subtle interaction between prediction mode and the
learning rate. Because the running averages lag behind by roughly ten
minibatches, whenever the network weights are still changing rapidly those
averages describe a slightly stale snapshot of the network. This is not merely
theoretical: under a constant learning rate of 0.1, `BNLeNet`'s
prediction-mode validation accuracy can suddenly dip by 10 percentage points
or more on individual epochs, including the final one. Decaying the learning
rate smoothly to zero fixes this cleanly: as the step size shrinks, the
weights settle and the running averages lock onto the final network. We
therefore reuse the warmup-and-cosine schedule from
[Section 7.1](#sec_alexnet) (studied further in [Chapter 9](15_chapter_optimization.md#chap_optimization)), warming
up over the first tenth of `num_steps`, and wrap `d2l.LeNet` in a subclass
`CosineLeNet` so both models share the exact same schedule.

<a id="batch-norm-cosine-sgd" name="batch-norm-cosine-sgd"></a>

```python
@d2l.add_to_class(BNLeNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch

class CosineLeNet(d2l.LeNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(lr, num_classes)
        self.num_steps = num_steps

    configure_optimizers = BNLeNet.configure_optimizers
```

Let us train both `CosineLeNet` and `BNLeNet` under identical settings (peak
learning rate 0.1, batch size 128, and 10 epochs) and track
validation accuracy epoch by epoch.

<a id="batch-norm-concise-implementation-2" name="batch-norm-concise-implementation-2"></a>

```python
data = d2l.FashionMNIST(batch_size=128)
num_steps = 10 * len(data.train_dataloader())
curves = {}
for model in (CosineLeNet(0.1, num_steps), BNLeNet(0.1, num_steps)):
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.board.display = False  # We plot the accuracies ourselves
    trainer.fit(model, data)
    curves[type(model).__name__] = trainer.history['val_acc']
```

Plotting the epoch-by-epoch validation accuracy trajectories stored in `curves`
contrasts the convergence speed of `CosineLeNet` and `BNLeNet` directly.

<a id="batch-norm-lenet-with-batch-normalization-5" name="batch-norm-lenet-with-batch-normalization-5"></a>

```python
d2l.plot(list(range(1, 11)), list(curves.values()), 'epoch',
         'validation accuracy', legend=list(curves))
```

We also print the final 10-epoch validation accuracy `acc[-1]` from `curves`
for both models to compare their endpoint performance.

<a id="batch-norm-lenet-with-batch-normalization-6" name="batch-norm-lenet-with-batch-normalization-6"></a>

```python
{name: round(acc[-1], 3) for name, acc in curves.items()}  # After 10 epochs
```

Without batch normalization, LeNet stalls at chance (10%) for the first two to
five epochs and reaches only around 60% after ten (lower than the 73% in
[Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), plausibly because the cosine decay halves the average
step size). With batch normalization, the exact same architecture clears 70%
in its very first epoch and climbs to ~88% after ten—nearly matching the
88--90% that unnormalized LeNet required twenty times the learning rate and
three times as many epochs to attain. Notice also how smoothly the curve
flattens over the final epochs as the learning rate anneals to zero. Adding
just 226 parameters did not expand the network's representational capacity; it
simply brought every layer's activations and gradients onto a healthy scale.

Comparing at a single learning rate, however, leaves open an important
question: did batch normalization merely shift the sweet spot to a different
step size, or does it truly widen the range of workable learning rates? To
find out, we sweep peak learning rates across a 300-fold span from 0.03 to 10
and plot final 10-epoch validation accuracy for both models.

<a id="batch-norm-lenet-with-batch-normalization-7" name="batch-norm-lenet-with-batch-normalization-7"></a>

```python
lrs = (0.03, 0.1, 0.3, 1, 3, 10)
final = {'CosineLeNet': [], 'BNLeNet': []}
for lr in lrs:
    for cls in (CosineLeNet, BNLeNet):
        trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
        trainer.board.display = False
        trainer.fit(cls(lr, num_steps), data)
        final[cls.__name__].append(trainer.history['val_acc'][-1])
d2l.plot(list(lrs), list(final.values()), 'peak learning rate',
         'validation accuracy', legend=list(final), xscale='log')
```

The sweep gives a decisive answer. Plain LeNet succeeds only in a narrow band
around 1 to 3 (reaching 84--87%): below that window it learns too slowly in
10 epochs, and at 10 it becomes erratic, sometimes stalling at chance. By
contrast, `BNLeNet` clears ~85% at *every* learning rate from 0.03 to 10, and
reaches ~91% at rates of 1 and above (three full points higher than at 0.1).
Where the unnormalized network must be tuned within a factor of three, the
normalized network works smoothly across a factor of 300—just as our
scale-invariance analysis predicted (though the ceiling cannot extend forever,
since the final output layer remains unnormalized).

Why batch normalization helps deep networks so dramatically goes beyond internal covariate shift (Ioffe & Szegedy, 2015): subsequent studies showed that it smooths the loss landscape and gradients (Santurkar et al., 2018), keeps activation and gradient scales balanced across depth, renders hidden weights scale-invariant so large learning rates self-stabilize, and injects mild minibatch noise that regularizes like dropout (Luo et al., 2018; Brock, 2021).

### Normalization without Batch Statistics <a id="subsec_beyond_bn" name="subsec_beyond_bn"></a>

Coupling an example's output to the other examples in its minibatch is an
unusual property for a neural network layer, and it introduces two practical
weaknesses. First, minibatch statistics deteriorate as batch size shrinks. In
the extreme case of a fully connected layer with a minibatch of one example,
every entry equals its own mean, forcing every standardized activation to 0 so
the layer outputs a constant $\beta$ regardless of the input. Memory-heavy
tasks such as object detection and semantic segmentation often fit only one or
two high-resolution images per GPU, precisely where batch statistics are
noisiest. Second, batch normalization computes two different functions in
training and prediction modes; whenever running estimates drift out of sync
with test-time inputs (for instance, after fine-tuning across domains),
accuracy can degrade silently in ways that are notoriously hard to debug.

Both limitations vanish if we compute normalization statistics *within each
example independently*. [Figure: Normalization methods for activations with examples $N$, channels…](#fig_norm_axes) compares the resulting family
of normalization layers on a convolutional activation tensor with batch axis
$N$, channel axis $C$, and spatial axes $H \cdot W$: every variant uses the
exact same standardization formula and differs solely in which entries are
grouped together to share a mean and variance.

![Normalization methods for activations with examples $N$, channels $C$, and spatial positions $H\cdot W$. The shaded numbers share one mean and one variance. Batch normalization averages each channel over the minibatch and all positions; layer normalization averages each example over all channels and positions; group normalization over a group of channels and all positions; instance normalization over a single channel. The layer normalization of transformers and ConvNeXt averages over the channels at one position.](img/arch-norm-axes.svg)

<a id="fig_norm_axes" name="fig_norm_axes"></a>

#### Layer Normalization <a id="subsec_layer-normalization-in-bn" name="subsec_layer-normalization-in-bn"></a>

*Layer normalization* (Ba et al., 2016) standardizes all $n$
features $\mathbf{x} = (x_1, \ldots, x_n)$ of a single example independently:

$$
\begin{aligned}
\textrm{LN}(\mathbf{x})_j &= \gamma_j \\, \frac{x_j - \hat{\mu}}{\sqrt{\hat{\sigma}^2 + \epsilon}} + \beta_j, \\
\textrm{with} \quad \hat{\mu} &= \frac{1}{n} \sum_{j=1}^n x_j \quad \textrm{and} \quad \hat{\sigma}^2 = \frac{1}{n} \sum_{j=1}^n (x_j - \hat{\mu})^2.
\end{aligned}
$$

This is [Eq. 7.3.1](#eq_batchnorm) transposed: instead of averaging one feature
across examples, we average one example across its features while keeping the
learnable scale $\gamma_j$ and shift $\beta_j$ per feature. Because no other
example enters the computation, layer normalization behaves identically at
every batch size and in both training and prediction modes, requiring no
running statistics at all. Note that in practice the exact axes pooled by
"layer normalization" depend on the architecture: in convolutional tensors it
may pool across all channels and spatial positions of an example (second panel
of [Figure: Normalization methods for activations with examples $N$, channels…](#fig_norm_axes)), whereas Transformers normalize each token's
feature vector independently and ConvNeXt ([Section 7.7](#sec_convnext)) similarly
normalizes the channel vector at each individual pixel without pooling across
space (rightmost panel).

#### Group and Instance Normalization <a id="group-and-instance-normalization" name="group-and-instance-normalization"></a>

Tailored specifically to convolutional layers, *group normalization*
(Wu, 2018) partitions the $c$ channels into $G$ groups of $c/G$
channels and standardizes each example over each group's
$(c/G) \cdot p \cdot q$ entries, followed by a per-channel learned scale and
shift. It smoothly interpolates between two extremes: $G = 1$ pools across
every channel and position (spatial layer normalization in
[Figure: Normalization methods for activations with examples $N$, channels…](#fig_norm_axes)), whereas $G = c$ normalizes each channel of each
example on its own, known as *instance normalization*. Intermediate choices
(typically $G = 32$) provide enough elements per group for reliable statistics
without forcing unrelated feature channels to share a single mean and
variance. Below we verify on a batch of 32 tensors (16 channels, 4 groups)
that every `(example, group)` slice is standardized to zero mean and unit
variance and that normalizing the first example alone produces the exact same
output as normalizing it inside the full batch.

<a id="batch-norm-group-normalization" name="batch-norm-group-normalization"></a>

```python
X = torch.randn(32, 16, 8, 8)
gn = nn.GroupNorm(4, 16).requires_grad_(False)  # 4 groups of 4 channels
Y = gn(X)
G = Y.reshape(32, 4, -1)  # Collect each (example, group) pair's numbers
(G.mean(dim=2).abs().max(), G.var(dim=2, unbiased=False).mean(),
 (gn(X[:1]) - Y[:1]).abs().max())
```

As expected, every group achieves zero mean and unit variance up to roundoff,
and the first example's output is strictly independent of the rest of the
batch. Does this independence carry an accuracy tradeoff? At large batch sizes,
only a tiny one: on ImageNet with ResNet-50 and 32 images per GPU,
Wu (2018) report 23.6% top-1 error for batch normalization
versus 24.1% for group normalization. Drop to 2 images per GPU, however, and
batch normalization's error spikes to 34.7% while group normalization holds
steady at 24.1%—making group normalization the standard choice for detection
and segmentation models trained with small per-GPU batches.

#### Normalizer-Free Networks <a id="normalizer-free-networks" name="normalizer-free-networks"></a>

Activation normalization is not the only way to keep signal scales well
behaved in deep convnets. *Normalizer-free networks* (NFNets)
(Brock, 2021) trained deep ResNet-style architectures without a single
normalization layer to state-of-the-art ImageNet accuracy (among models
trained solely on ImageNet). Rather than normalizing activations, NFNets
standardize each convolutional kernel's weights directly, preserving throughout
training the variance balance that initialization ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init))
establishes only at step zero, and pair this with adaptive gradient clipping
relative to each weight tensor's norm. Although we will not implement NFNets
here, their success offers illuminating evidence: the fact that deep convnets
train just as well when signal scale is controlled through weights instead of
activations strongly supports the view that scale control is the core job of a
normalization layer.

### Summary <a id="summary-3" name="summary-3"></a>

Batch normalization standardizes each feature of a dense layer, or each channel
of a convolutional layer, using the mean and variance of the current minibatch,
followed by a learned scale and shift. By keeping forward signals and backward
gradients properly scaled and making normalized layers invariant to weight
norms, it lets LeNet train smoothly across peak learning rates spanning 0.03
to 10 (a 300-fold band compared with a 3-fold band without it), even though
the full theoretical explanation for its deep-network benefits remains open.
At inference time, batch normalization switches to frozen exponential moving
averages of the training statistics. Because coupling across examples breaks
down at tiny batch sizes, layer normalization and group normalization compute
their statistics strictly within each example, eliminating both batch-size
sensitivity and the train--test mode split. In the next section, we combine
batch normalization with residual connections to push network depth past a
hundred layers.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **Bias before batch norm.** `BNLeNet` builds its four normalized layers without a bias. Show from [Eq. 7.3.1](#eq_batchnorm) that adding a bias $\mathbf{b}$ before batch normalization changes neither the training-mode output nor the weight gradients, and that $\partial L / \partial \mathbf{b} = \mathbf{0}$. What happens to such a bias in prediction mode?

1. [code] **Learning-rate ceiling.** In the sweep of this section, `BNLeNet` trained cleanly at every peak rate up to 10.
    1. Extend the sweep for `BNLeNet` to peak rates of 30, 100, and 300. Where does training break down?
    1. The output linear layer is the only weight layer not followed by batch normalization. Test whether it sets the ceiling by fixing the output layer's learning rate at 0.1 while sweeping the normalized layers' peak rate across 30, 100, and 300.
    1. Replace the sigmoids in both `CosineLeNet` and `BNLeNet` with ReLUs (using He initialization) and repeat the learning-rate sweep. How does the workable band of the unnormalized network change, and why?

1. [code] **Running averages and recomputed statistics.** The decay $\rho$ in [Eq. 7.3.2](#eq_bn_running) determines how many recent minibatches the running statistics average over.
    1. After how many steps does a minibatch's weight in the running mean fall below 1% of the newest minibatch's weight for $\rho = 0.9$ and $\rho = 0.99$? Compare both horizons against the 469 steps of one Fashion-MNIST epoch.
    1. Train `BNLeNet` for 10 epochs at a constant learning rate of 0.1 (`d2l.Classifier.configure_optimizers`). After every epoch, evaluate the model twice: once in prediction mode using its running averages, and once after recomputing fresh statistics over 100 training minibatches with weights frozen. Plot both validation curves alongside the cosine-schedule curve and explain the gap.

1. [code] **Minibatch coupling.** Because batch normalization couples examples within a minibatch, evaluate a trained `BNLeNet` on the validation set in three ways (measuring prediction mode first so training-mode passes do not overwrite the running statistics): (i) prediction mode, (ii) training mode with validation batch size 128, and (iii) training mode with validation batch size 2 (or 1). Explain the three resulting accuracies.

1. [code] **Small-batch training: BatchNorm vs. GroupNorm/LayerNorm.** ● Build a variant of `BNLeNet` that replaces `BatchNorm` with group normalization (2 groups) after the two convolutional layers and layer normalization ([Layer Normalization](#subsec_layer-normalization-in-bn)) after the two hidden dense layers. Train both `BNLeNet` and this variant for 2 epochs at batch size 4 and at batch size 128. How does each model's validation accuracy change when the batch size drops from 128 to 4, and why?

1. [code] **Backward pass of batch norm.** ● Because $\hat{\mu}_\mathcal{B}$ and $\hat{\sigma}^2_\mathcal{B}$ in [Eq. 7.3.1](#eq_batchnorm) depend on every element of the minibatch, the backward pass of batch normalization couples all $m$ examples.
    1. Derive by hand the gradient $\partial L / \partial x_i$ of a scalar loss $L$ with respect to each input $x_i$ of a 1D batch-norm layer, and show from your formula that $\sum_{i=1}^m \partial L / \partial x_i = 0$ identically.
    1. Implement your backward formula and verify that it matches automatic differentiation to machine precision.

[Discussions](https://d2l.discourse.group/t/84)

## Residual Networks <a id="sec_resnet" name="sec_resnet"></a>

Up to this point on ImageNet, deeper networks consistently meant higher
accuracy, from AlexNet's 8 layers to GoogLeNet's 22, and batch normalization
([Section 7.3](#sec_batch_norm)) seemed to clear the remaining barrier to scaling
depth even further. Naturally, one would expect stacking still more layers to
keep lowering training error, at worst until overfitting sets in. Yet when
He et al. (2016) tested this intuition by training *plain*
VGG-style stacks of convolutions with batch normalization and ReLU at
increasing depths, they discovered the exact opposite. On CIFAR-10, a
56-layer plain network finished with a substantially higher *training* error
than a 20-layer network. Because it fits even the training set worse, this
*degradation problem* is not overfitting; it is an optimization failure. The
puzzle is acute: in principle, the 56-layer network could simply copy the
20-layer solution and act as the identity mapping across its remaining 36
layers, guaranteeing a training loss at least as low. Why does SGD fail to
find such a solution, and how can we redesign the building block so it does?

*Residual networks* (ResNets) resolve the paradox with a deceptively simple
reparameterization. Instead of asking each block to learn a full output
transformation from scratch, a residual block adds a learned correction to its
input—so driving the correction to zero immediately recovers the identity
mapping. That single shortcut unlocked unprecedented depth: on ImageNet, where
a 34-layer plain network trailed an 18-layer one, a 34-layer ResNet beat its
18-layer counterpart by nearly three percentage points, and 152-layer ResNets
won the 2015 ImageNet competition.

In this section, we first frame depth through nested function classes and
design the residual block. Next, we reproduce the degradation phenomenon
directly on Fashion-MNIST by training 20- and 56-layer plain and residual
networks side by side, watching degradation appear and vanish before our eyes.
We then assemble and train ResNet-18, and conclude with two influential
descendants: *ResNeXt*, which uses grouped convolutions to widen blocks at
matched cost, and *DenseNet*, which concatenates feature maps rather than
adding them.

<a id="resnet-residual-networks-resnet-and-resnext" name="resnet-residual-networks-resnet-and-resnext"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Function Classes and Depth <a id="function-classes-and-depth" name="function-classes-and-depth"></a>

Consider the *function class* $\mathcal{F}$ of an architecture—the set of input--output mappings achievable as its parameters vary. When is a larger architecture $\mathcal{F}'$ guaranteed to contain a solution with training loss at least as low as the best in $\mathcal{F}$? Whenever the classes are *nested*, $\mathcal{F} \subseteq \mathcal{F}'$ ([Figure: Function classes of increasing size](#fig_functionclasses)). If $\mathcal{F} \not\subseteq \mathcal{F}'$, a larger class can drift away from the target $f^\ast$.

![Function classes of increasing size. On the left the classes are not nested: a larger class need not contain the functions of a smaller one, and need not come closer to the target $f^\ast$. On the right each class contains the previous ones, so the best function available can only improve as the class grows.](img/functionclasses.svg)

<a id="fig_functionclasses" name="fig_functionclasses"></a>

Adding a layer nests the function classes whenever the added layer can represent the identity mapping $f(\mathbf{x}) = \mathbf{x}$. A plain block $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *can* represent the identity on nonnegative inputs, so plain networks already lie in the nested right-hand panel of [Figure: Function classes of increasing size](#fig_functionclasses)—their degradation is not a capacity failure, but an optimization failure: SGD struggles to approximate the identity across dozens of nonlinear layers. A residual block reparameterizes the layer so the identity sits at the origin $g(\mathbf{x}) = 0$ where the residual branch weights vanish.

### Residual Blocks <a id="subsec_residual-blks" name="subsec_residual-blks"></a>

Instead of learning a target mapping $f(\mathbf{x})$ directly, a residual block ([Figure: A regular block (left) must learn the mapping $f(\mathbf{x})$ directly](#fig_residual_block)) learns the *residual* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ and adds the input back through a *shortcut* (or *skip*) connection, outputting $\mathbf{x} + g(\mathbf{x})$. Driving the block to the identity requires only zeroing out the final layer of $g$.

![A regular block (left) must learn the mapping $f(\mathbf{x})$ directly. A residual block (right) learns the residual mapping $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ and adds the input back, so the identity mapping $f(\mathbf{x}) = \mathbf{x}$ corresponds to $g(\mathbf{x}) = 0$.](img/arch-residual-concept.svg)

<a id="fig_residual_block" name="fig_residual_block"></a>

Shortcuts also change how gradients travel. For two stacked blocks $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ and $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$, the Jacobian $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ expands into the identity matrix $\mathbf{I}$ plus branch terms, so loss gradients reach early blocks without multiplying through every intermediate weight matrix. (From a continuous-time viewpoint, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ is a unit-step Euler discretization of an ODE $\dot{\mathbf{x}} = g(\mathbf{x}, t)$, [Section 38.3](35_chapter_mdl-dynamics-03-neural-odes-adjoints-and-continuous-flows.md#sec_mdl-neural-odes-cnf).)

It is tempting to conclude that plain networks degrade because their gradients vanish. They do not: He et al. (2016) verified that batch-normalized plain networks maintain healthy gradient norms at every depth. What fails is subtler, and later studies give two complementary accounts. In a deep plain network the gradients at nearby inputs decorrelate as depth grows until they resemble white noise, which leaves SGD without a consistent direction to follow, whereas with shortcuts the correlation decays far more slowly (Balduzzi et al., 2017). Seen from the weights, the loss surface of a deep plain network is rough and chaotic, while shortcuts keep it smooth around the minimizer (Li et al., 2018). The Jacobian above suggests why. Expanded over $L$ blocks, the product of factors $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ is a sum over $2^L$ paths, and most of the gradient flows along the short ones, so a ResNet trains like an ensemble of fairly shallow networks (Veit et al., 2016). Removing a single block from such an ensemble does little harm, a fact that the stochastic depth of [Section 7.6](#sec_training_recipes) turns into a regularizer.

Concretely, ResNet's basic `Residual` block stacks two bias-free $3 \times 3$ convolutions with batch normalization and an intermediate ReLU, adds the shortcut input $\mathbf{x}$ to the second batch norm's output, and applies a final ReLU. Setting the second batch norm's $\gamma = \beta = 0$ zeroes out the branch and recovers $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ on nonnegative inputs. Large-scale recipes use this as an initialization: they start the last $\gamma$ of every residual branch at 0, so that each block is the identity at the first step and a deep network begins training as a shallow one whose branches grow in gradually (Goyal et al., 2017; He et al., 2019). Our networks are shallow enough to train with the default $\gamma = 1$, which we keep. Whenever `use_1x1conv=True` or `strides != 1` changes channel width or spatial resolution, the shortcut applies a stride-matched $1 \times 1$ convolution and batch normalization so the addition is well defined.

<a id="resnet-residual-blocks-1" name="resnet-residual-blocks-1"></a>

```python
class Residual(nn.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   stride=strides, bias=False)
        self.conv2 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn3 = nn.LazyBatchNorm2d()
        else:
            self.conv3 = None
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return F.relu(Y)
```

[Figure: The two variants of the ResNet block: with an identity shortcut when…](#fig_resnet_block) diagrams both configurations; passing
`use_1x1conv=True` or setting a stride greater than 1 activates the projection
shortcut on the right.

![The two variants of the ResNet block: with an identity shortcut when input and output shapes match (left), and with a $1 \times 1$ convolution and batch normalization on the shortcut that adjust channels and resolution so that the addition is defined (right).](img/arch-resnet-block.svg)

<a id="fig_resnet_block" name="fig_resnet_block"></a>

Let us verify the output shapes. With matching input and output channel counts
and stride 1, the block preserves the `(4, 3, 6, 6)` tensor shape.

<a id="resnet-residual-blocks-2" name="resnet-residual-blocks-2"></a>

```python
blk = Residual(3)
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

Setting `num_channels=6`, `use_1x1conv=True`, and `strides=2` doubles the
channels while halving both height and width—the exact downsampling block that
opens stages 2, 3, and 4 of ResNet below.

<a id="resnet-residual-blocks-3" name="resnet-residual-blocks-3"></a>

```python
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

### Plain and Residual Networks Compared <a id="subsec_plain_residual" name="subsec_plain_residual"></a>

Can we reproduce the degradation problem directly on Fashion-MNIST and watch
residual shortcuts eliminate it? To run a clean controlled test, we construct
two network families that differ *solely* in the presence or absence of
shortcut connections. Adapting the CIFAR-10 design of
He et al. (2016) to Fashion-MNIST's native $28 \times 28$ images
keeps deep training fast. A *plain block* mirrors `Residual` layer for layer
without the bypass addition: two $3 \times 3$ convolutions, each followed by
batch normalization and ReLU.

<a id="resnet-plain-and-residual-networks-compared-1" name="resnet-plain-and-residual-networks-compared-1"></a>

```python
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    return nn.Sequential(
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, stride=strides,
                      bias=False), nn.LazyBatchNorm2d(), nn.ReLU(),
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, bias=False),
        nn.LazyBatchNorm2d(), nn.ReLU())
```

Each network begins with a 16-channel $3 \times 3$ convolution, batch
normalization, and ReLU, followed by three stages of $n$ blocks with 16, 32,
and 64 channels (where the first block of stages 2 and 3 downsamples with
stride 2), and terminates in global average pooling and a linear classifier.
Counting the stem, two convolutions per block, and the linear head yields
$6n + 2$ layers in total: 20 layers for $n = 3$ and 56 layers for $n = 9$.
Passing either `plain_block` or `Residual` as `block` builds the matched pair.
As before, we initialize all weights with He initialization
([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)) and train using `d2l.cosine_warmup`
([Section 7.1](#sec_alexnet)) with peak learning rate 0.1—a rate that destabilized
unnormalized networks in [Section 7.2](#sec_blocks) but trains smoothly here thanks
to batch normalization after every convolution ([Section 7.3](#sec_batch_norm)).

<a id="resnet-plain-and-residual-networks-compared-2" name="resnet-plain-and-residual-networks-compared-2"></a>

```python
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        layers = [nn.LazyConv2d(16, kernel_size=3, padding=1, bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU()]
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
        return optim, schedule  # The Trainer steps it after every minibatch
```

As for LeNet in [Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet), the Trainer calls the model's
`weight_init` once the first minibatch has fixed the shapes of the lazy
layers. It applies He initialization (`kaiming_normal_`) to every
convolutional and fully connected layer, including those inside the
`Residual` blocks.

We train all four configurations (plain vs. residual at 20 and 56 layers) for
five epochs with batch size 128 and record their full training histories.

<a id="resnet-plain-and-residual-networks-compared-3" name="resnet-plain-and-residual-networks-compared-3"></a>

```python
data = d2l.FashionMNIST(batch_size=128)
num_steps = 5 * len(data.train_dataloader())
history = {}
for name, block in (('plain', plain_block), ('residual', Residual)):
    for n in (3, 9):
        model = DeepNet(block, n, lr=0.1, num_steps=num_steps)
        trainer = d2l.Trainer(max_epochs=5, num_gpus=1)
        trainer.board.display = False  # We plot the losses ourselves
        trainer.fit(model, data)
        history[f'{name}, {6 * n + 2} layers'] = trainer.history
```

Let us overlay all four training loss curves on a logarithmic y-axis (blue for
20 layers, red for 56 layers; dashed for plain networks, solid for residual
networks).

<a id="resnet-plain-and-residual-networks-compared-4" name="resnet-plain-and-residual-networks-compared-4"></a>

```python
d2l.plot(list(range(1, 6)), [h['train_loss'] for h in history.values()],
         'epoch', 'training loss', legend=list(history), yscale='log',
         fmts=('b--', 'r--', 'b-', 'r-'))
```

We also inspect the final epoch's `train_loss` and `val_acc` recorded in
`history` for all four 20- and 56-layer configurations.

<a id="resnet-plain-and-residual-networks-compared-5" name="resnet-plain-and-residual-networks-compared-5"></a>

```python
{name: (round(h['train_loss'][-1], 3), round(h['val_acc'][-1], 3))
 for name, h in history.items()}  # Training loss, validation accuracy
```

The degradation phenomenon appears unmistakably in the plain networks. The
56-layer plain network finishes with a training loss around 0.25--0.30, higher
than the 20-layer plain network's ~0.20, and sits strictly *above* the
shallower curve at every single epoch. Because its training loss is worse,
overfitting is ruled out. Turning on residual shortcuts flips the ordering
completely: the 56-layer residual network drops to roughly 0.15--0.17,
outperforming both 20-layer networks (which end near 0.19 with or without
shortcuts). At 20 layers, shortcuts barely register; at 56 layers, they
determine whether 36 additional layers hinder optimization or improve it.
Since these four runs vary only depth and shortcut connections, the shortcut
is unambiguously responsible. Validation accuracy mirrors the pattern more
gently: the 56-layer plain network trails at 88--90%, while the other three
cluster tightly around 90.5--91.5% after five epochs.

### ResNet-18 <a id="resnet-18" name="resnet-18"></a>

#### Stem, Stages, and Head <a id="stem-stages-and-head" name="stem-stages-and-head"></a>

At full ImageNet scale, ResNet adopts the stem--body--head architecture
established by GoogLeNet ([GoogLeNet: Multi-Branch Blocks](#sec_googlenet)). Its *stem* opens with a
64-channel $7 \times 7$ convolution of stride 2, batch normalization, ReLU,
and $3 \times 3$ max-pooling of stride 2, cutting spatial dimensions fourfold
right away. Below, `ResNet.stem` builds this entry module.

<a id="resnet-resnet-model-1" name="resnet-resnet-model-1"></a>

```python
class ResNet(d2l.Classifier):
    def stem(self):
        return nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    weight_init = DeepNet.weight_init  # He initialization
```

The *body* consists of four *stages*, each stacking `num_residuals` residual
blocks at a fixed channel width. Because the stem has already downsampled the
input fourfold, stage 1 keeps its resolution and 64 channels intact; every
subsequent stage opens with a stride-2 projection block that halves height and
width while doubling channel count. The `stage` method constructs one such
stage.

<a id="resnet-resnet-model-2" name="resnet-resnet-model-2"></a>

```python
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels))
    return nn.Sequential(*blk)
```

Rounding out the model, the *head* follows NiN and GoogLeNet: global average
pooling followed by a single linear classifier layer. Just like `VGG`, the
`arch` argument specifies `(num_residuals, num_channels)` for each stage, all
convolutional and linear weights use He initialization, and the lone bias in
the output layer starts at zero.

<a id="resnet-resnet-model-3" name="resnet-resnet-model-3"></a>

```python
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem())
    for i, b in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*b, first_block=(i==0)))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))
```

Placing two residual blocks in each of the four stages yields *ResNet-18*:
four stages $\times$ four $3 \times 3$ convolutions (excluding the $1 \times 1$
shortcut projections) plus the $7 \times 7$ stem convolution and the final
linear layer add up to 18 parameterized layers. ResNet-34 uses `(3, 4, 6, 3)`
blocks per stage, while deeper members (ResNet-50, -101, and -152) swap in
three-layer *bottleneck* blocks ($1 \times 1 \to 3 \times 3 \to 1 \times 1$),
which coincide with the single-group case of the ResNeXt block introduced
below. [Figure: ResNet-18: a $7\times 7$ convolutional stem, four stages of two…](#fig_resnet18) diagrams ResNet-18 end to end.

![ResNet-18: a $7\times 7$ convolutional stem, four stages of two residual blocks each, where the first block of stages 2, 3, and 4 halves the resolution and doubles the channels, and a head of global average pooling and one fully connected layer. Shapes are those of a $96 \times 96$ input.](img/arch-resnet18.svg)

<a id="fig_resnet18" name="fig_resnet18"></a>

<a id="resnet-resnet-model-4" name="resnet-resnet-model-4"></a>

```python
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes)
```

Let us trace the tensor shapes of a single-channel $96 \times 96$ image
through ResNet-18 as resolution steps down and channel width expands toward
global average pooling.

<a id="resnet-resnet-model-5" name="resnet-resnet-model-5"></a>

```python
ResNet18().layer_summary((1, 1, 96, 96))
```

#### Training <a id="training-2" name="training-2"></a>

To train `ResNet18`, we first attach `DeepNet`'s cosine warmup SGD schedule via
`configure_optimizers`.

<a id="resnet-training-schedule" name="resnet-training-schedule"></a>

```python
ResNet.configure_optimizers = DeepNet.configure_optimizers  # Same schedule
```

We now fit `ResNet18` on Fashion-MNIST resized to $96 \times 96$ for 10 epochs
with batch size 128 and peak learning rate `lr=0.1`.

<a id="resnet-training" name="resnet-training"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

Reading the final entry of `trainer.history['val_acc']` gives the validation
accuracy at the end of the 10-epoch cosine schedule.

<a id="resnet-training-readout" name="resnet-training-readout"></a>

```python
round(trainer.history['val_acc'][-1], 3)  # Validation accuracy after 10 epochs
```

After 10 epochs, ResNet-18 reaches roughly 93% validation accuracy (varying by
less than a point across the final three epochs)—matching the quarter-width
VGG from [Section 7.2](#sec_blocks) with only a quarter as many parameters and at
$96 \times 96$ instead of $224 \times 224$ pixels. As always, we should be
careful not to over-interpret a single cross-family comparison where
architecture, normalization, and input resolution all changed together; the
clean proof of the residual connection's value lives in the paired 20- vs.
56-layer experiment of [Plain and Residual Networks Compared](#subsec_plain_residual).

Notice also a classic sign of overfitting: ResNet-18 drives training loss
below 0.01 while validation loss plateaus around 0.27 after the first few
epochs. With 11.2 million parameters trained on 60,000 grayscale garments,
memorizing the training set is easy; closing that generalization gap requires
stronger data augmentation and regularization, which we tackle systematically
in [Section 7.6](#sec_training_recipes).

### ResNeXt and DenseNet <a id="resnext-and-densenet" name="resnext-and-densenet"></a>

Residual connections specify *how* a block forwards its input—by adding it to
the block's learned transformation. Two prominent successors preserve the
spirit of shortcut wiring while modifying the block itself: *ResNeXt*
redesigns the block's internal convolutions to increase channel width without
raising compute, while *DenseNet* replaces additive shortcuts with channel
concatenation. We will revisit the ResNeXt block when exploring systematic
network design spaces in [Section 7.8](#sec_cnn-design).

#### ResNeXt <a id="subsec_resnext" name="subsec_resnext"></a>

Wider layers learn richer representations, yet the cost of a standard
convolution mapping $c_\textrm{i}$ channels to $c_\textrm{o}$ channels grows
with $c_\textrm{i} c_\textrm{o}$ ([Section 6.4](11_chapter_convolutional-neural-networks.md#sec_channels)), so doubling width
quadruples both weights and arithmetic. *ResNeXt*
(Xie et al., 2017) adapts GoogLeNet's multi-branch Inception
idea ([GoogLeNet: Multi-Branch Blocks](#sec_googlenet)) into a completely uniform structure where every
branch has the exact same topology.

Specifically, a *grouped convolution* divides the $c_\textrm{i}$ input
channels into $g$ disjoint groups of $c_\textrm{i}/g$ channels and convolves
each group independently into $c_\textrm{o}/g$ output channels (assuming $g$
divides both $c_\textrm{i}$ and $c_\textrm{o}$). Each group requires a kernel
of size $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$, reducing
total parameters and multiply-adds across all $g$ groups by a factor of $g$,
from $c_\textrm{i} c_\textrm{o} k^2$ down to $c_\textrm{i} c_\textrm{o} k^2 / g$.
(In practice, wall-clock speedup is typically less than $g$ because memory
traffic does not shrink at the same rate as arithmetic, a distinction we
examine in [Section 7.5](#sec_efficient_cnns).) Historically, grouped convolutions
made their debut in AlexNet (Krizhevsky et al., 2012), which
partitioned three of its five convolutional layers into two groups to fit
across two GPUs.

Because independent groups cannot exchange information on their own, the
ResNeXt block ([Figure: The ResNeXt block: a grouped $3 \times 3$ convolution with…](#fig_resnext_block)) sandwiches a grouped $3 \times 3$
convolution between two dense $1 \times 1$ convolutions: the first projects
$c$ input channels to $b$ *bottleneck* channels, and the second projects back
to $c$ channels, mixing across all groups. The two $1 \times 1$ layers use
$2cb$ weights and the grouped $3 \times 3$ layer uses $9b^2/g$. When
downsampling, the stride-2 step sits on the $3 \times 3$ convolution rather
than the first $1 \times 1$ projection, and the shortcut matches `Residual`.

To see what "wider at matched cost" looks like numerically, compare a standard
ResNet-50 bottleneck block ($c = 256$, $b = 64$, $g = 1$), which uses
$2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ weights, against the ResNeXt
block in [Figure: The ResNeXt block: a grouped $3 \times 3$ convolution with…](#fig_resnext_block) ($b = 128$, $g = 32$), which uses
$2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ weights—doubling the
internal bottleneck width for less than 1% extra weights. On ImageNet, this
simple trade drops ResNet-50's top-1 error from 23.9% to 22.2%
(Xie et al., 2017).

![The ResNeXt block: a grouped $3 \times 3$ convolution with $\mathit{g}$ groups between two $1 \times 1$ convolutions that mix information across the groups. The block shown has $\mathit{c} = 256$ channels, $\mathit{b} = 128$ bottleneck channels, and $\mathit{g} = 32$ groups of four channels.](img/arch-resnext-block.svg)

<a id="fig_resnext_block" name="fig_resnext_block"></a>

Below, `ResNeXtBlock` accepts the output width `num_channels` ($c$), the group
count `groups` ($g$), and the bottleneck ratio `bot_mul` ($b/c$). Just as in
`Residual`, passing `strides=2` halves height and width and automatically
enables the $1 \times 1$ shortcut projection.

<a id="resnet-resnext-1" name="resnet-resnext-1"></a>

```python
class ResNeXtBlock(nn.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(bot_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.conv2 = nn.LazyConv2d(bot_channels, kernel_size=3,
                                   stride=strides, padding=1,
                                   groups=groups, bias=False)
        self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()
        self.bn3 = nn.LazyBatchNorm2d()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn4 = nn.LazyBatchNorm2d()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = F.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return F.relu(Y + X)
```

Let us check that a 32-channel block with 16 groups and `bot_mul=1` preserves
its input tensor shape.

<a id="resnet-resnext-2" name="resnet-resnext-2"></a>

```python
blk = ResNeXtBlock(32, 16, 1)
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

#### DenseNet <a id="sec_densenet" name="sec_densenet"></a>

Whereas a residual block sums its output into its input
($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), keeping channel
width fixed and blending old and new features together, *DenseNet* (dense
convolutional network) (Huang et al., 2017) instead
*concatenates* each layer's output onto its input along the channel dimension:

$$
\mathbf{x}_k = \left[\mathbf{x}_{k-1}, f_k(\mathbf{x}_{k-1})\right],
$$

where $[\cdot, \cdot]$ denotes channel-wise concatenation. Nothing is ever
overwritten: $\mathbf{x}_k$ preserves the original block input together with
the outputs of all $k$ preceding layers, directly connecting every layer to
every earlier layer in the block. [Figure: A dense block with two layers and growth rate 32](#fig_densenet_block) illustrates a
two-layer dense block.

![A dense block with two layers and growth rate 32. Each layer appends its 32 output channels to its input, so a 64-channel input grows to 96 and then 128 channels, and every layer sees the outputs of all layers before it.](img/arch-densenet-block.svg)

<a id="fig_densenet_block" name="fig_densenet_block"></a>

Inside a dense block, each convolution adopts the pre-activation ordering
(batch normalization $\to$ ReLU $\to$ bias-free convolution), explored for
ResNet in the exercises below. The number of new channels appended by each
layer (32 in [Figure: A dense block with two layers and growth rate 32](#fig_densenet_block)) is called the *growth rate*.
Because channel width grows linearly inside every dense block, DenseNet
inserts a *transition layer* between consecutive blocks—applying a
$1 \times 1$ convolution to compress channel count and stride-2 average
pooling to halve height and width. A complete DenseNet stacks four dense
blocks separated by transition layers, mirroring ResNet-18's four stages
(problem [DenseNet](#ex_resnet-densenet) walks through building and training one).

DenseNet matched ResNet's ImageNet accuracy using fewer parameters, a win its
authors credited to extensive feature reuse. Its practical drawback, however,
is activation memory. Even though the number of *distinct* feature maps grows
linearly with block depth, a straightforward implementation allocates a fresh,
wider concatenated tensor (and its normalized copy) at every layer and caches
them for backpropagation, causing memory usage to scale *quadratically* with
depth unless specialized implementations recompute intermediate tensors during
the backward pass (Pleiss, 2017). Additive residual shortcuts avoid
this memory overhead entirely—one key reason why additive skip connections
became the universal default across deep learning.

Concatenative skip connections nonetheless remain central in one major
architectural family: the *U-Net* (Ronneberger et al., 2015) for
image segmentation, which downsamples an image stage by stage and then
upsamples back to full resolution, concatenating each upsampled feature map
with the matching high-resolution map from the encoder path. Because
concatenation happens only once per spatial scale rather than at every layer,
memory stays modest; the same U-Net backbone later powered modern image
diffusion models ([Section 17.4](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-images)).

### Summary <a id="summary-4" name="summary-4"></a>

Surprisingly, stacking more layers in a plain batch-normalized network can
*increase* training loss relative to a shallower model, even though the deeper
architecture's function class strictly contains the shallower one. Residual
blocks resolve this degradation problem by learning an additive correction
$\mathbf{x} + g(\mathbf{x})$: the identity mapping now sits at $g = 0$, and
the shortcut keeps gradients coherent and the loss surface smooth as depth
grows. On Fashion-MNIST,
a 56-layer plain network trains worse than a 20-layer one, whereas with
residual shortcuts the 56-layer model trains better. Arranged into four stages
with batch normalization, residual blocks yield ResNet-18 (~93% validation
accuracy on Fashion-MNIST in 10 epochs) and scale cleanly past 150 layers.
ResNeXt widens bottleneck blocks at matched cost via grouped convolutions,
while DenseNet trades additive shortcuts for feature concatenation at higher
memory cost. Residual connections have since become an indispensable backbone
of nearly every modern architecture, including the Transformers of
[Chapter 11](17_chapter_transformers.md#chap_transformers).

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **Inception versus residual blocks.** In GoogLeNet's `arch` ([GoogLeNet: Multi-Branch Blocks](#sec_googlenet)), the second block of the middle stage has branch widths $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$, and $c_4 = 64$, mapping 512 input channels to 512 output channels. Compare it with a 512-channel `Residual` block with an identity shortcut:
    1. Count the convolutional weights and multiply-adds per output pixel of both blocks (ignoring biases and batch-norm parameters).
    1. A `Residual` block whose branch outputs zero computes the identity on nonnegative inputs (which hold whenever the block follows a ReLU); check what `bn2` outputs in training and prediction modes when `conv2` is zeroed, and state which `bn2` parameters make the block the exact identity in both modes. Can any choice of parameters make the four-branch Inception block compute the identity on nonnegative inputs?

1. **Pre-activation ordering.** He et al. (2016) moved batch normalization and ReLU *in front* of each convolution ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) and removed the post-addition ReLU, so each block computes $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ with an untouched identity highway (the same ordering used inside DenseNet blocks in [DenseNet](#sec_densenet)).
    1. For $K$ stacked pre-activation blocks, express $\mathbf{x}_K$ in terms of $\mathbf{x}_0$ and the branch outputs, and show that the Jacobian $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ contains the exact identity matrix $\mathbf{I}$ as an additive term.
    1. For $K$ standard post-activation `Residual` blocks (each applying a ReLU after the addition), what factor replaces $\mathbf{I}$ in $\partial \mathbf{x}_K / \partial \mathbf{x}_0$?

1. [code] **Gradients of plain networks.** ● He et al. (2016) noted that batch-normalized plain networks do not suffer from vanishing gradients despite degrading with depth. Verify this on the four 20- and 56-layer networks of [Plain and Residual Networks Compared](#subsec_plain_residual):
    1. At initialization and after 1 epoch of training, compute the loss gradient on one minibatch and plot the Frobenius norm of each convolutional layer's weight gradient against its layer index for all four networks. Do the 56-layer plain network's gradients vanish toward the input?
    1. Train the 56-layer plain network for 20 epochs instead of 5. Does its training loss catch up with the 20-layer plain network?

1. [code] **ResNet-34 and ResNet-50 bottlenecks.** ● Table 1 of He et al. (2016) defines ResNet-18 through ResNet-152 by stage depths and block type.
    1. Build ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) using `ResNet` and compare its parameter count with `ResNet18`.
    1. ResNet-50 replaces the two-layer `Residual` block with a three-layer bottleneck block ($1 \times 1$ reducing width $4\times$, $3 \times 3$, and $1 \times 1$ restoring width—implemented by `ResNeXtBlock` with `groups=1, bot_mul=0.25`) at $4\times$ wider stage outputs `(256, 512, 1024, 2048)`. Compare the parameter count and multiply-adds of one ResNet-50 bottleneck block of width $4c$ against one ResNet-34 `Residual` block of width $c$, then override `stage` in a subclass of `ResNet` to build ResNet-50 and verify its total parameter count.

1. [code] **ResNet-D downsampling shortcut.** In a stride-2 `Residual` block, the $1 \times 1$ stride-2 shortcut convolution samples only one of every four spatial positions, discarding the other three. He et al. (2019) replace it with $2 \times 2$ stride-2 average pooling followed by a stride-1 $1 \times 1$ convolution and batch normalization. Implement this ResNet-D shortcut in a subclass of `Residual`, confirm that it leaves output shapes and parameter counts unchanged, and compare its 10-epoch Fashion-MNIST validation accuracy against `ResNet18` across several runs.

1. [code] **Pre-activation ResNet-18.** ● Implement the pre-activation block of He et al. (2016) as a variant of `Residual`, override `stage` in a subclass of `ResNet` to stack it, and compare its training curve against `ResNet18`.

1. <a id="ex_resnet-densenet" name="ex_resnet-densenet"></a>[code] **DenseNet.** ● Build and train the DenseNet of [DenseNet](#sec_densenet), then account for its parameters and activation memory.
    1. Implement a `DenseBlock` that applies `num_convs` units of $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ and concatenates each output of `growth_rate` channels to its input along the channel axis, together with a transition layer $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Check on a 3-channel input that a dense block with 2 convolutions and growth rate 10 returns $3 + 10 + 10 = 23$ channels, and a transition layer with 10 channels reduces them to 10 while halving height and width.
    1. Assemble a DenseNet from `ResNet`'s stem, four dense blocks of 4 convolutions each with growth rate 32, transition layers that halve channels between consecutive dense blocks, and $\textrm{BN} \to \textrm{ReLU}$ before `ResNet`'s head. Train it on $96 \times 96$ Fashion-MNIST and compare its parameter count, validation accuracy, and time per epoch with `ResNet18`.
    1. Consider a dense block whose $n$ convolutions each emit $r$ channels on a $c$-channel input, versus $n$ `Residual` blocks of constant width $c$. In a naive implementation that keeps every concatenated input tensor for the backward pass, how many channels does the $i$-th convolution consume, and what is their sum over $i = 1, \ldots, n$? Compare this sum with the $2nc$ channels kept by $n$ residual blocks and the $c + nr$ distinct channels stored by Pleiss (2017) for $c = 64, r = 32, n = 6$.

[Discussions](https://d2l.discourse.group/t/86)

## Efficient Convnets <a id="sec_efficient_cnns" name="sec_efficient_cnns"></a>

The architectures we studied so far were engineered to top academic accuracy
leaderboards using datacenter GPUs. In real-world deployment, however, vast
numbers of convolutional networks run on smartphones, smart cameras,
autonomous vehicles, and embedded boards where latency, memory footprint, and
battery draw are hard budgets: a model that busts its budget simply cannot
ship, regardless of its benchmark accuracy. Consider a phone classifying
frames from its camera in real time. VGG-16 requires 15.3 billion
multiply-adds for a single $224 \times 224$ frame, which at 30 frames per
second translates to 460 billion multiply-adds every second, while its 138
million single-precision parameters consume 550 MB of RAM alongside every
other app on the device. How can we shrink a convolutional network's cost by
an order of magnitude, and what accuracy tradeoff does that entail?

In this section, we explore three major ideas behind efficient convnet design.
*Factorization* decomposes each dense convolution into a lightweight
per-channel spatial filter paired with a $1 \times 1$ channel mixer. *Scaling
and search* fix a strong building block and optimize stage depths, widths, and
input resolution systematically. *Structural re-parameterization* trains a
multi-branch architecture for easy optimization and then algebraically merges
those branches into a single fast convolution for deployment. Along the way,
we benchmark factorization directly in both accuracy and wall-clock time—and
uncover a sobering lesson: theoretical multiply-add counts rarely tell the
whole speed story, and whether factorization beats simply narrowing a dense
model depends strongly on the scale of the task.

<a id="efficient-convnets-imports" name="efficient-convnets-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="efficient-convnets-1" name="efficient-convnets-1"></a>

```python
import time
```

### Depthwise-Separable Networks <a id="depthwise-separable-networks" name="depthwise-separable-networks"></a>

Because dense spatial convolutions consume the lion's share of a convnet's
arithmetic, the most direct path to efficiency is factorizing the convolution
layer itself.

#### Depthwise-Separable Convolutions <a id="sec_depthwise_separable" name="sec_depthwise_separable"></a>

A standard dense convolution scales with $c_\textrm{i} c_\textrm{o}$ because
every output channel reads every input channel through its own spatial filter.
In [ResNeXt](#subsec_resnext), ResNeXt's grouped convolution broke that
all-to-all coupling by partitioning channels into $g$ disjoint groups,
restricting each output group to its matching input group and dividing both
weights and multiply-adds by $g$. As [Figure: Input channels read by each output channel, for 8 input and 8 output…](#fig_conv_groups) illustrates,
grouping turns the dense channel-connectivity matrix into a block-diagonal
pattern.

![Input channels read by each output channel, for 8 input and 8 output channels. Each shaded cell is one $k_\textrm{h}\times k_\textrm{w}$ kernel; $g$ groups keep $1/g$ of them.](img/conv-groups.svg)

<a id="fig_conv_groups" name="fig_conv_groups"></a>

Now push grouping all the way to its limit: $g = c_\textrm{i} = c_\textrm{o}$,
so every group contains a single channel. This *depthwise convolution* applies
one $k\times k$ spatial filter independently to each input channel with zero
cross-channel mixing—the exact complement of a $1\times 1$ convolution
([The $1\times 1$ Convolution](11_chapter_convolutional-neural-networks.md#subsec_1x1)), which mixes all channels at each pixel with zero
spatial interaction. Chaining a depthwise $k\times k$ convolution and a
*pointwise* $1\times 1$ convolution recovers both spatial filtering and
channel mixing in two cheap steps, yielding a *depthwise-separable
convolution* (Chollet, 2017; Howard, 2017).
[Figure: Three input and three output channels with $3\times 3$ kernels](#fig_conv_depthwise) contrasts this two-stage factorization against
the dense convolution it replaces.

![Three input and three output channels with $3\times 3$ kernels. Top: a dense convolution, in which every output channel reads every input channel through a kernel stack of its own. Bottom: a depthwise convolution filters each channel separately, once for all output channels, and a pointwise convolution mixes the channels with one $1\times 1$ kernel stack per output channel.](img/arch-conv-depthwise.svg)

<a id="fig_conv_depthwise" name="fig_conv_depthwise"></a>

Let us quantify the savings. For an $h\times w$ output and a $k\times k$
kernel, a dense convolution requires $hw\cdot c_\textrm{i} c_\textrm{o} k^2$
multiply-adds, whereas the depthwise-separable pair requires
$hw\cdot c_\textrm{i} k^2$ for spatial filtering plus
$hw\cdot c_\textrm{i} c_\textrm{o}$ for pointwise mixing. Their ratio is

$$
\frac{h w \cdot c_\textrm{i} k^2 + h w \cdot c_\textrm{i} c_\textrm{o}}{h w \cdot c_\textrm{i} c_\textrm{o} k^2}
= \frac{1}{c_\textrm{o}} + \frac{1}{k^2},
$$

<p align="right">(7.5.1)</p>

<a id="eq_depthwise_sep_ratio" name="eq_depthwise_sep_ratio"></a>

and the exact same ratio holds for parameter counts. In
[Figure: Three input and three output channels with $3\times 3$ kernels](#fig_conv_depthwise) ($c_\textrm{i} = c_\textrm{o} = k = 3$), the
dense layer uses $3 \cdot 27 = 81$ weights versus $27 + 9 = 36$ for the
separable pair (ratio $1/3 + 1/9 = 4/9$). Adding one more output channel costs
27 new weights in the dense layer versus only 3 in the separable layer. Once
$c_\textrm{o}$ is large and $k = 3$, the ratio approaches $1/9$: nearly a
ninefold reduction in both weights and arithmetic.

Naturally, these savings are not free—they come from a structural constraint
on the effective filter tensor. Because the separable pair applies a single
spatial filter $\mathbf{D}_c$ to input channel $c$ and then linearly combines
those filtered maps with scalar pointwise weights $P_{o,c}$, it is equivalent
to a dense convolution whose kernels are forced into the factored form
$\mathbf{K}_{o,c} = P_{o,c}\\,\mathbf{D}_c$. Every output channel must share
the same spatial filter on input channel $c$ (up to a scalar multiple),
whereas a dense convolution can learn an arbitrary independent $k\times k$
filter for every $(o, c)$ pair. Efficient networks accept this rank-1
restriction and reinvest the freed budget into deeper or wider stages.

Let us verify the parameter ratio in code for a bias-free $3\times 3$ layer
mapping 128 channels to 128 channels, where [Eq. 7.5.1](#eq_depthwise_sep_ratio)
predicts a reduction factor of $(1/128 + 1/9)^{-1} \approx 8.4$.

<a id="channels-grouped-depthwise-and-depthwise-separable-convolutions" name="channels-grouped-depthwise-and-depthwise-separable-convolutions"></a>

```python
c_i, c_o, k = 128, 128, 3
X = d2l.normal(0, 1, (1, c_i, 32, 32))
dense = nn.LazyConv2d(c_o, kernel_size=k, padding=1, bias=False)
depthwise = nn.LazyConv2d(c_i, kernel_size=k, padding=1, groups=c_i,
                          bias=False)
pointwise = nn.LazyConv2d(c_o, kernel_size=1, bias=False)
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.weight.numel()
p_sep = depthwise.weight.numel() + pointwise.weight.numel()
p_dense, p_sep, p_dense / p_sep
```

The dense layer uses 147,456 weights versus 17,536 for the separable pair—an
exact $8.4\times$ reduction.

In PyTorch, `groups=c_i` turns `nn.Conv2d` into a depthwise convolution;
any `groups` that divides both channel counts gives a grouped convolution.

#### MobileNet <a id="mobilenet" name="mobilenet"></a>

*MobileNet* (Howard, 2017) scaled depthwise-separable
convolutions into a complete mobile-grade backbone. After a single dense stem
convolution, every layer uses the block in [Figure: A depthwise-separable block from $c_\textrm{i}$ to $c_\textrm{o}$…](#fig_dws_block): a
depthwise $3 \times 3$ convolution followed by a pointwise $1 \times 1$
convolution, each paired with batch normalization and ReLU. Spatial
downsampling is handled directly by stride-2 depthwise convolutions (avoiding
separate pooling layers), and the model ends with NiN's global average pooling
and a single linear layer ([NiN: $1 \times 1$ Convolutions and Global Average Pooling](#sec_nin)). The ImageNet payoff was
striking: MobileNet came within one percentage point of VGG-16 (70.6% vs.
71.5% top-1 accuracy) using only 0.57 billion multiply-adds and 4.2 million
parameters—$27\times$ less arithmetic and $33\times$ fewer parameters.

![A depthwise-separable block from $c_\textrm{i}$ to $c_\textrm{o}$ channels. The depthwise $3 \times 3$ convolution filters each input channel separately; the pointwise $1 \times 1$ convolution mixes the channels at each position; batch normalization and a ReLU follow each convolution.](img/arch-dws-block.svg)

<a id="fig_dws_block" name="fig_dws_block"></a>

#### The Inverted Bottleneck <a id="the-inverted-bottleneck" name="the-inverted-bottleneck"></a>

Recall that a classic ResNet or ResNeXt bottleneck ([ResNeXt](#subsec_resnext))
*compresses* channels before its spatial filter: a $1 \times 1$ layer squeezes
a wide representation into a narrow subspace so that the expensive dense
$3 \times 3$ convolution stays affordable, and a second $1 \times 1$ layer
expands back out. When the $3 \times 3$ layer is *depthwise*, however, that
logic flips completely. A depthwise convolution is inexpensive even on wide
feature maps, and because it learns only one spatial filter per channel, it
actually benefits from running at high width.

*MobileNetV2* (Sandler, 2018) therefore *inverts* the
bottleneck. The residual highway stays narrow (say, 24 channels); inside the
block, a $1 \times 1$ expansion lifts it sixfold to 144 channels, a depthwise
$3 \times 3$ convolution filters that expanded space, and a linear
$1 \times 1$ projection compresses back down to 24 channels. Crucially, the
final projection omits ReLU: applying a ReLU to a very thin bottleneck zeroes
out negative coordinates and permanently discards information that later
layers cannot recover. [Figure: A ResNet bottleneck block (left) and a MobileNetV2 inverted…](#fig_inverted_bottleneck) places the standard
and inverted bottlenecks side by side.

![A ResNet bottleneck block (left) and a MobileNetV2 inverted bottleneck (right); the input is at the bottom. The bottleneck narrows 256 channels to 64 for a dense $3 \times 3$ convolution and widens them again. The inverted bottleneck widens 24 channels to 144 for a depthwise $3 \times 3$ convolution, which learns one filter per channel, and projects back to 24 without a ReLU; the residual connection joins the thin ends.](img/arch-inverted-bottleneck.svg)

<a id="fig_inverted_bottleneck" name="fig_inverted_bottleneck"></a>

Because the residual shortcut connects the thin ends rather than the wide
interiors, only compact tensors persist in memory between blocks—a major win
on mobile processors where activation RAM is often tighter than flash storage
for weights. We will encounter this exact inverted-bottleneck geometry again
(with a larger $7 \times 7$ depthwise kernel moved to the front) in ConvNeXt
([Section 7.7](#sec_convnext)).

#### A Mini-MobileNet <a id="a-mini-mobilenet" name="a-mini-mobilenet"></a>

To test depthwise-separable factorization firsthand on Fashion-MNIST, we build
a compact MobileNetV1-style network using the clean block of
[Figure: A depthwise-separable block from $c_\textrm{i}$ to $c_\textrm{o}$…](#fig_dws_block) so the factorization itself stays front and center.
Because every convolution is followed by batch normalization, all convolutions
omit biases, and all convolutional and linear weights use He initialization
([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)).

<a id="efficient-convnets-a-mini-mobilenet-1" name="efficient-convnets-a-mini-mobilenet-1"></a>

```python
def dws_block(in_channels, out_channels, stride=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                  padding=1, groups=in_channels, bias=False),
        nn.BatchNorm2d(in_channels), nn.ReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU())

def he_init(module):
    """Normal weights with variance 2/n_in and zero biases."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

As in VGG ([VGG: Blocks as the Unit of Design](#sec_vgg)), the architecture is specified cleanly as a list
of `(out_channels, stride)` pairs. A stride-2 $3 \times 3$ stem lifts the
single-channel input to 32 channels at half resolution; seven
depthwise-separable blocks then double the channels and halve spatial
resolution three times; and global average pooling plus a linear head emit the
ten class logits.

Here we also upgrade the optimizer to SGD with momentum 0.9, which accumulates
an exponentially weighted moving average of past gradients so effective step
sizes can reach up to ten times a plain SGD step at the same learning rate
([Section 9.4](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum)). Because of this change in optimizer, do not compare
the raw accuracies here directly with the plain-SGD ResNet-18 runs of
[Section 7.4](#sec_resnet). As before, the learning rate anneals smoothly to zero
along a half-cosine ([Section 7.1](#sec_alexnet)) over the `num_steps` training
steps (4,690 minibatches for 10 epochs), here using each framework's built-in
cosine scheduler without warmup.

<a id="efficient-convnets-a-mini-mobilenet-2" name="efficient-convnets-a-mini-mobilenet-2"></a>

```python
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1,
                            bias=False),
                  nn.BatchNorm2d(32), nn.ReLU()]
        c = 32
        for c_out, stride in arch:
            layers.append(dws_block(c, c_out, stride))
            c = c_out
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

Let us count `MiniMobileNet`'s trainable parameters and compare against a
dense counterpart; we save `num_params` in `d2l` for reuse in later sections.

<a id="efficient-convnets-a-mini-mobilenet-3" name="efficient-convnets-a-mini-mobilenet-3"></a>

```python
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

model = MiniMobileNet()
assert model(torch.zeros(1, 1, 96, 96)).shape == (1, 10)
num_params(model)
```

`MiniMobileNet` contains 542,474 trainable parameters. Replacing each
separable block with an ordinary dense $3 \times 3$ convolution between the
same widths would require
$9 \sum_l c_{\textrm{i},l}\\, c_{\textrm{o},l} = 4{,}663{,}296$ weights in the
seven blocks alone—$8.8\times$ the 530,528 weights of our separable layers,
approaching the asymptotic $9\times$ ceiling as channel width reaches 512.

#### Arithmetic, Accuracy, and Time <a id="arithmetic-accuracy-and-time" name="arithmetic-accuracy-and-time"></a>

How much accuracy does factorization trade away, and how much wall-clock speed
does it actually buy? To find out, we first build `VGGSmall`, a dense
VGG-style network ([VGG: Blocks as the Unit of Design](#sec_vgg)) matched to `MiniMobileNet`'s *parameter
count*. Because each dense $3 \times 3$ layer uses roughly nine times as many
weights as a separable block, matching the parameter budget caps `VGGSmall` at
128 channels where `MiniMobileNet` reaches 512. Both models share batch
normalization, He initialization, a global-average-pooling head, and the exact
same training schedule. Keep in mind that matching parameters lets both the
layer type and channel width vary together.

<a id="efficient-convnets-training-and-comparison-1" name="efficient-convnets-training-and-comparison-1"></a>

```python
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers, c = [], 1
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                layers += [nn.Conv2d(c, c_out, kernel_size=3, padding=1,
                                     bias=False),
                           nn.BatchNorm2d(c_out), nn.ReLU()]
                c = c_out
            layers.append(nn.MaxPool2d(2))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

Before launching training, let us tally the exact multiply-add counts on
$96 \times 96$ inputs. With "same" padding and stride $s$, an $h \times h$
input maps to side $\lceil h/s \rceil$, and a grouped $k \times k$ convolution
with $g$ groups costs $k^2 c_\textrm{i} / g$ multiply-adds per output element.

<a id="efficient-convnets-arithmetic-accuracy-and-time-1" name="efficient-convnets-arithmetic-accuracy-and-time-1"></a>

```python
def conv_macs(h, c_in, c_out, k=3, stride=1, groups=1):
    """Output side and multiply-adds of a k x k convolution, 'same' padding."""
    h = -(-h // stride)  # ceil(h / stride)
    return h, h * h * k * k * c_in * c_out // groups

def mobilenet_macs(arch, h=96, num_classes=10):
    h, total = conv_macs(h, 1, 32, stride=2)  # The stem
    c = 32
    for c_out, stride in arch:
        h, depthwise = conv_macs(h, c, c, stride=stride, groups=c)
        h, pointwise = conv_macs(h, c, c_out, k=1)
        total, c = total + depthwise + pointwise, c_out
    return total + c * num_classes

def vgg_macs(arch, h=96, num_classes=10):
    total, c = 0, 1
    for num_convs, c_out in arch:
        for _ in range(num_convs):
            h, macs = conv_macs(h, c, c_out)
            total, c = total + macs, c_out
        h //= 2  # 2 x 2 max-pooling
    return total + c * num_classes

narrow = ((2, 11), (2, 23), (2, 46), (2, 46))  # VGGSmall's widths / 2.8
macs = {'Mini-MobileNet': mobilenet_macs(MiniMobileNet().arch),
        'VGG-style': vgg_macs(VGGSmall().arch),
        'VGG-style, narrow': vgg_macs(narrow)}
macs, macs['VGG-style'] / macs['Mini-MobileNet']
```

Despite matching in parameter count, `VGGSmall` executes 385 million
multiply-adds per image while `MiniMobileNet` needs only 50 million—$7.7\times$
less arithmetic. That gap reflects *where* each model places its weights:
`VGGSmall` applies dense filters across high-resolution $96 \times 96$ to
$24 \times 24$ feature maps, whereas nearly three-quarters of `MiniMobileNet`'s
weights sit in its final two pointwise layers acting on tiny $6 \times 6$
grids.

On edge hardware, however, the decisive comparison is at *equal arithmetic*.
To bring `VGGSmall` down to `MiniMobileNet`'s 50 million multiply-adds, we
shrink every channel count by a factor of ~2.8 to `(11, 23, 46, 46)` (`narrow`
above), leaving just 76,000 parameters—one-seventh of `MiniMobileNet`'s
weight count. Let us train all three models for 10 epochs on $96 \times 96$
Fashion-MNIST.

<a id="efficient-convnets-training-and-comparison-2" name="efficient-convnets-training-and-comparison-2"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # 10 epochs of 469 steps
models = {'Mini-MobileNet': MiniMobileNet(lr=0.05, num_steps=num_steps),
          'VGG-style': VGGSmall(lr=0.05, num_steps=num_steps),
          'VGG-style, narrow': VGGSmall(narrow, lr=0.05, num_steps=num_steps)}
accuracy = {}
for name, model in models.items():
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    accuracy[name] = trainer.history['val_acc'][-1]
```

Operation counts measure arithmetic, not elapsed time. To see how multiply-adds
translate to real latency, we benchmark inference forward passes on batches of
128 images on the GPU—warming up once and synchronizing the device before
reading the wall clock ([The Execution Queue](10_chapter_builders-guide.md#subsec_async_dispatch)).

<a id="efficient-convnets-training-and-comparison-4" name="efficient-convnets-training-and-comparison-4"></a>

```python
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = torch.randn(128, 1, 96, 96, device=d2l.try_gpu())
    model.eval()
    with torch.inference_mode():
        sync = torch.cuda.synchronize if X.is_cuda else lambda: None
        model(X)
        sync()  # Warm up and wait
        start = time.perf_counter()
        for _ in range(num_reps):
            model(X)
        sync()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

[Table: Mini-MobileNet against a dense VGG-style network with about the same…](#tab_dws_vs_dense) summarizes all three models across repeated runs,
reporting validation accuracy alongside each model's forward-pass latency
normalized to `MiniMobileNet`.

Mini-MobileNet against a dense VGG-style network with about the same number
of parameters and a narrow one with about the same number of multiply-adds
(Fashion-MNIST at $96 \times 96$, 10 epochs; validation accuracy and
forward-pass time ratio over repeated runs).

<a id="tab_dws_vs_dense" name="tab_dws_vs_dense"></a>

| Model | Parameters | Multiply-adds | Validation accuracy | Forward time |
|---|---:|---:|---:|---:|
| Mini-MobileNet | 542,474 | 50.3 million | 91–92% | 1 |
| VGG-style | 583,594 | 384.9 million | 93.5–94% | 2–3.5 |
| VGG-style, narrow | 75,854 | 49.1 million | 93% | 0.5–0.8 |

Three lessons jump out of [Table: Mini-MobileNet against a dense VGG-style network with about the same…](#tab_dws_vs_dense):

1. **Matching parameters is not matching compute:** At ~550K parameters, `VGGSmall` beats `MiniMobileNet` by ~2 percentage points while performing $7.7\times$ more multiply-adds (keeping full $96 \times 96$ resolution in its opening stage and learning unrestricted dense kernels).
2. **At matched arithmetic on a small dataset, narrowing beats factorizing:** Shrinking `VGGSmall` to 50M multiply-adds (`VGG-style, narrow`, 76K parameters) beats `MiniMobileNet` by ~1 point *and* runs faster. By [Eq. 7.5.1](#eq_depthwise_sep_ratio), depthwise factorization pays off most at wide channel counts (saving $5\times$ at $c = 11$ vs. nearly $9\times$ at $c = 512$); 10-class Fashion-MNIST fits comfortably inside narrow dense layers, whereas 1,000-class ImageNet requires wide stages where narrowing a dense convnet starves capacity.
3. **Multiply-adds are a weak proxy for GPU wall-clock latency:** A $7.7\times$ arithmetic reduction yields only a $2\text{--}3.5\times$ speedup because a dense $3 \times 3$ layer performs $9c_\textrm{o}$ multiply-adds per input read (high arithmetic intensity), whereas a depthwise $3 \times 3$ layer performs only 9 multiply-adds per input read, leaving the GPU memory-bandwidth bound.

### Scaling and Searching <a id="scaling-and-searching" name="scaling-and-searching"></a>

MobileNet fixes an efficient building block and selects stage widths by hand.
Two natural questions follow: how should we scale a base architecture up when
more compute becomes available, and can automated optimization choose the
stage widths, depths, and resolutions better than human trial and error?

#### Compound Scaling <a id="compound-scaling" name="compound-scaling"></a>

Counting compute clarifies the scaling question immediately: a convnet's
arithmetic grows linearly with depth, quadratically with channel width (via
$c_\textrm{i} c_\textrm{o}$), and quadratically with input resolution (via
$hw$). Pushing any single dimension alone quickly hits diminishing returns—a
very deep model on tiny thumbnails lacks fine detail to analyze, while
high-resolution images require more layers so receptive fields can span large
objects. *Compound scaling* (Tan, 2019) scales all three
dimensions in lockstep: each scaling step multiplies depth by 1.2, width by
1.1, and resolution by 1.15, roughly doubling total compute
($1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). A single integer knob now
generates an entire family: three steps produce a network $1.7\times$ deeper
and $1.3\times$ wider on $1.5\times$ larger images at roughly $7\times$ the
compute.

#### Architecture Search <a id="architecture-search" name="architecture-search"></a>

To design the base network itself, EfficientNet used *neural architecture
search* (NAS) over stacks of inverted-bottleneck blocks, optimizing an
objective balancing accuracy against multiply-add counts. As our GPU timing
benchmark just demonstrated, optimizing theoretical multiply-adds can mislead
real hardware. *EfficientNetV2* (Tan, 2021) replaced
multiply-adds with measured training speed and parameter count in its search
objective; notably, the search automatically swapped out depthwise blocks in
early high-resolution stages for standard dense $3 \times 3$ convolutions,
which run faster on accelerators despite performing more arithmetic. In both
generations, human engineering designed the core primitives while automated
search allocated widths, depths, and resolutions across stages.

#### Squeeze-and-Excitation Gates <a id="subsec_se" name="subsec_se"></a>

The inverted-bottleneck blocks searched by EfficientNet include one extra
lightweight module right after the depthwise convolution: a
*squeeze-and-excitation* (SE) gate (Hu et al., 2018). Whereas a
convolution aggregates information only over a local spatial window, an SE
gate lets the network dynamically reweight entire feature channels using
global image context. It *squeezes* each of the $c$ channels to a single
scalar via global average pooling, passes that $c$-dimensional summary through
a tiny two-layer bottleneck MLP (hidden width $c/r$ with ReLU, output width
$c$ with sigmoid, the *excitation*), and scales every channel of the feature
map by its predicted gate in $(0, 1)$. With reduction ratio $r$, the MLP adds
only ~$2c^2/r$ parameters and operates on a single vector per image rather
than every pixel, making its arithmetic cost negligible. Conceptually, SE
acts as a simple channel-wise attention mechanism—foreshadowing the general
attention layers of [Chapter 10](16_chapter_attention.md#chap_attention).

Because SE gates deliver consistent accuracy gains at almost zero compute
cost, they appear throughout MobileNetV3 and RegNetY ([Section 7.8](#sec_cnn-design),
where problem [RegNetY (adding Squeeze-and-Excitation)](#ex_cnn-design-regnety) adds SE to RegNet). Implementing
an SE block takes only a handful of lines: global pool, two linear layers, and
channel-wise rescaling.

<a id="cnn-design-squeeze-and-excitation-gates" name="cnn-design-squeeze-and-excitation-gates"></a>

```python
class SE(nn.Module):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LazyLinear(num_channels // ratio), nn.ReLU(),
            nn.LazyLinear(num_channels), nn.Sigmoid())

    def forward(self, X):
        s = self.fc(X.mean(dim=(2, 3)))
        return X * s[:, :, None, None]

SE(32)(d2l.randn(2, 32, 16, 16)).shape
```

With $c = 32$ and $r = 4$, the SE module adds just $2 \cdot 32^2 / 4 = 512$
weights and 40 biases while preserving the exact tensor shape, allowing it to
drop into any block seamlessly.

### Structural Re-parameterization <a id="structural-re-parameterization" name="structural-re-parameterization"></a>

#### The RepVGG Block <a id="the-repvgg-block" name="the-repvgg-block"></a>

ResNet ([Section 7.4](#sec_resnet)) established that multi-branch blocks with
shortcut paths are dramatically easier to optimize than plain sequential
stacks. At inference time, however, parallel branches carry real systems
overhead: every branch must be launched separately and kept alive in memory
until the summation point, lowering hardware utilization. A plain sequential
stack of $3 \times 3$ convolutions, by contrast, is ideal for accelerators—one
dense, highly optimized kernel per layer and a single live activation buffer.
*RepVGG* (Ding, 2021) achieves the best of both worlds by decoupling
training topology from inference topology. During training, every layer sums
three parallel branches before the ReLU: a $3 \times 3$ convolution, a
$1 \times 1$ convolution, and an identity path, each with its own batch
normalization ([Figure: Structural re-parameterization](#fig_repvgg_reparam)). Once training finishes, every
branch is purely linear in its input, so all three are algebraically *fused
into a single $3 \times 3$ convolution* that computes the exact same function.
We train a multi-branch residual network and deploy a fast plain VGG stack.

![Structural re-parameterization. At training time each RepVGG layer sums three branches, a $3 \times 3$ convolution, a $1 \times 1$ convolution, and an identity, each with batch normalization. For inference the branches are folded into one $3 \times 3$ convolution with a bias; the two networks compute the same function.](img/arch-repvgg-reparam.svg)

<a id="fig_repvgg_reparam" name="fig_repvgg_reparam"></a>

<a id="efficient-convnets-the-repvgg-block" name="efficient-convnets-the-repvgg-block"></a>

```python
class RepVGGBlock(nn.Module):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=3,
                               padding=1, bias=False)
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=1,
                               bias=False)
        self.bn3, self.bn1, self.bn0 = (nn.BatchNorm2d(num_channels)
                                        for _ in range(3))

    def forward(self, X):
        return F.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                      + self.bn0(X))
```

#### Fusing the Branches <a id="fusing-the-branches" name="fusing-the-branches"></a>

Collapsing all three branches into one convolution requires three simple steps
of linear algebra. First, in inference mode batch normalization is a fixed
per-channel affine map—subtracting the running mean $\mu_o$, dividing by
$\sqrt{\sigma_o^2 + \epsilon}$, multiplying by $\gamma_o$, and adding
$\beta_o$. Absorbing this affine map directly into a preceding convolution
with kernel $\mathbf{W}$ and bias $b_o$ (indexed by output channel $o$) gives
an equivalent fused kernel and bias:

$$
\begin{aligned}
\hat{\mathbf{W}}_o &= \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\\, \mathbf{W}_o, \\
\hat{b}_o &= \beta_o + \frac{\gamma_o(b_o-\mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}.
\end{aligned}
$$

<p align="right">(7.5.2)</p>

<a id="eq_bn_fold" name="eq_bn_fold"></a>

Each output channel's kernel simply scales by its normalization factor while
the fused bias absorbs all input-independent offsets (for instance,
$\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$, and
$b_o = 0$ give $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ and
$\hat{b}_o = 1 - 0.5 = 0.5$). Since `RepVGGBlock`'s convolutions carry no
biases, `fuse_bn` below implements the $b_o = 0$ case. Note that BN folding is
completely general and is routinely applied by inference compilers to any
`Conv + BN` pair.

Second, we express the remaining two branches as $3 \times 3$ convolutions: a
$1 \times 1$ kernel is simply a $3 \times 3$ kernel zero-padded by one pixel
around its center, and the identity mapping is a $3 \times 3$ convolution
whose kernel $\mathbf{W}^{\textrm{id}}_{o,i}$ equals 1 at the center tap when
$i = o$ and 0 everywhere else. Third, by linearity of convolution, summing the
outputs of three parallel convolutions on the same input is identical to a
single convolution whose kernel is the sum of the three folded kernels and
whose bias is the sum of the three folded biases ([Figure: The kernels of one output channel $o$ applied to the input channel…](#fig_repvgg_kernels)).

![The kernels of one output channel $o$ applied to the input channel $i = o$, after batch normalization has been folded into each branch (illustrative values; after folding, the identity's center entry is $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ rather than 1). The padded $1 \times 1$ kernel and the identity kernel are nonzero only at the center, so the fused kernel differs from the $3 \times 3$ branch only there. For $i \neq o$ the identity kernel is zero.](img/arch-repvgg-kernels.svg)

<a id="fig_repvgg_kernels" name="fig_repvgg_kernels"></a>

<a id="efficient-convnets-fusing-the-branches-1" name="efficient-convnets-fusing-the-branches-1"></a>

```python
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return W * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

@torch.no_grad()
def fuse_block(blk):
    c = blk.conv3.weight.shape[0]
    W3, b3 = fuse_bn(blk.conv3.weight, blk.bn3)
    W1, b1 = fuse_bn(F.pad(blk.conv1.weight, (1, 1, 1, 1)), blk.bn1)
    I = torch.zeros_like(W3)  # On the device of the block
    I[torch.arange(c), torch.arange(c), 1, 1] = 1.0
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nn.Conv2d(c, c, kernel_size=3, padding=1, device=W3.device)
    fused.weight.copy_(W3 + W1 + W0)
    fused.bias.copy_(b3 + b1 + b0)
    return fused
```

Because fusion relies on inference-mode running statistics, we test `fuse_block`
rigorously: we first pass several training batches (mean 1, standard deviation
2) through `RepVGGBlock` so its running statistics depart from 0 and 1,
randomize $\gamma_o$ and $\beta_o$ so every term in [Eq. 7.5.2](#eq_bn_fold) is
exercised, and then compare the maximum absolute discrepancy between the
multi-branch block in inference mode and the single fused convolution on fresh
data.

<a id="efficient-convnets-fusing-the-branches-2" name="efficient-convnets-fusing-the-branches-2"></a>

```python
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    blk(2 * torch.randn(32, 8, 16, 16) + 1)
with torch.no_grad():  # Nontrivial scales and shifts
    for bn in (blk.bn3, blk.bn1, blk.bn0):
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.normal_()
blk.eval()
fused = fuse_block(blk)
X = 2 * torch.randn(32, 8, 16, 16) + 1
with torch.no_grad():
    error = (blk(X) - F.relu(fused(X))).abs().max()
float(error)
```

The maximum discrepancy is on the order of $10^{-6}$ (pure single-precision
floating-point roundoff), confirming exact functional equivalence. While weight
count drops by only a tenth (from $10c^2$ to $9c^2$), the runtime execution
simplifies dramatically: one dense convolution and one live activation tensor
replace two convolutions, three normalizations, two additions, and three
concurrent feature buffers.

#### Quantization after Fusion <a id="quantization-after-fusion" name="quantization-after-fusion"></a>

Real-world deployment introduces one subtle caveat that exact floating-point
algebra misses. To save energy and memory bandwidth, edge accelerators widely
quantize weights and activations down to 8-bit integers, mapping each tensor's
dynamic range onto just 256 uniformly spaced levels. Because RepVGG's fused
kernel sums three independently batch-normalized branches whose post-folding
scales can differ by orders of magnitude, the fused weights and activations
often develop heavy-tailed dynamic ranges that 256 discrete bins represent
poorly. The impact can be catastrophic: naive post-training 8-bit quantization
drops a fused RepVGG-B0 from 75.1% down to 40.2% ImageNet top-1 accuracy,
whereas a standard ResNet loses only a fraction of a point
(Chu, 2024). Regularizing branch scales during training resolves
the issue, leaving an important engineering lesson: exact algebraic
equivalence in FP32 does not guarantee equivalence under low-precision
quantization.

### Summary <a id="summary-5" name="summary-5"></a>

Efficient convnets elevate latency, memory, and energy to first-class design
objectives alongside accuracy. Depthwise-separable convolutions factor spatial
filtering from channel mixing, trimming layer cost to $1/c_\textrm{o} + 1/k^2$
of a dense convolution, while MobileNetV2's inverted bottleneck keeps the
residual highway narrow to minimize peak activation memory. On Fashion-MNIST,
`MiniMobileNet` trails a parameter-matched dense network by roughly two points
while performing $7.7\times$ fewer multiply-adds, yet runs only $2\text{--}3.5\times$
faster because low-intensity depthwise layers are bottlenecked by memory
bandwidth; moreover, narrowing the dense network to the same arithmetic budget
beats `MiniMobileNet` in both accuracy and speed on this small task. Beyond
layer factorization, compound scaling and latency-aware architecture search
allocate depth, width, and resolution across stages, squeeze-and-excitation
gates add global channel reweighting at negligible arithmetic cost, and
structural re-parameterization trains multi-branch blocks that fold into fast
plain convolutions at inference time (with care required for post-fusion
quantization). Having examined efficiency by hand and by single-model search,
we turn next to training recipes, systematic ResNet modernization, and
population-level architecture design spaces.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **Channel permutation between groups (ShuffleNet).** ● Grouped convolutions can be mixed without dense $1 \times 1$ weights (Zhang et al., 2018). Follow a grouped $k \times k$ convolution ($c_\textrm{i} \to c_\textrm{o}$ channels, $g$ groups) with a fixed permutation of the $c_\textrm{o}$ intermediate channels and a second grouped convolution ($c_\textrm{o} \to c_\textrm{o}$, $g$ groups). Find the condition on $g$ and $c_\textrm{o}$ under which a permutation allows every output channel of the second layer to depend on all $c_\textrm{i}$ input channels, and construct that permutation explicitly.

1. <a id="ex_efficient-convnets-width-multiplier" name="ex_efficient-convnets-width-multiplier"></a>[code] **Width multiplier.** Add a width multiplier $m$ to `MiniMobileNet` that scales every stage's channel count by $m$ (Howard, 2017). Predict how the parameter count and multiply-adds scale with $m$, and verify your prediction at $m = 0.5$ using `num_params` and `mobilenet_macs`.

1. [code] **Folding batch normalization with bias.** Extend `fuse_bn` to a preceding convolution that carries a nonzero bias $b_o$ using [Eq. 7.5.2](#eq_bn_fold), and verify numerically that the `Conv + BN` pair in inference mode agrees with the single folded convolution to within $10^{-6}$. Why can no fixed kernel and bias reproduce the output of `Conv + BN` when batch normalization runs in *training* mode?

1. [code] **The MobileNetV2 inverted bottleneck.** ● MobileNetV2 (Sandler, 2018) replaces the block of [Figure: A depthwise-separable block from $c_\textrm{i}$ to $c_\textrm{o}$…](#fig_dws_block) with an inverted bottleneck: a $1 \times 1$ expansion by factor $t = 6$, a depthwise $3 \times 3$ convolution, a *linear* $1 \times 1$ projection (no ReLU), and a residual shortcut whenever input and output shapes match.
    1. Implement the inverted-bottleneck block with $t = 6$ and replace the blocks of `MiniMobileNet` with it, choosing stage widths so the total parameter count stays near 542,474. Train it under the setup of [Table: Mini-MobileNet against a dense VGG-style network with about the same…](#tab_dws_vs_dense) and compare validation accuracy and forward latency against `MiniMobileNet`.
    1. Add a ReLU after the final $1 \times 1$ projection, train both the linear and ReLU variants three times each, and check whether the linear projection outperforms the ReLU projection at this scale.
    1. For a $96 \times 96$ input, tabulate the number of elements in each block's input, output, and expanded interior tensor. Explain why an inference engine that fuses or tiles the expansion and depthwise filtering channel-by-channel never needs to materialize the full expanded tensor in RAM.

1. [code] **Arithmetic intensity and batch size.** ● `MiniMobileNet` performs $7.7\times$ fewer multiply-adds than `VGGSmall`, yet its GPU forward pass in [Table: Mini-MobileNet against a dense VGG-style network with about the same…](#tab_dws_vs_dense) is only $2\text{--}3.5\times$ faster.
    1. Define the arithmetic intensity of a layer as its multiply-adds divided by the total number of tensor elements it reads and writes (weights + input activations + output activations). Compute the arithmetic intensity of the depthwise convolution, the pointwise convolution, and an equivalent dense $3 \times 3$ convolution for every stage of `MiniMobileNet`. In which stages is the depthwise arithmetic intensity lowest, and how does this explain why EfficientNetV2 (Tan, 2021) replaces early depthwise stages with dense convolutions?
    1. Measure `forward_ms` for `MiniMobileNet` and `VGGSmall` across batch sizes $B \in \\{1, 16, 128, 512\\}$ and plot latency per image versus $B$. How does their speed ratio change with $B$, and why?

1. [code] **Training and quantizing RepVGG blocks.** ● Why train a three-branch `RepVGGBlock` if it fuses into a single $3 \times 3$ convolution at inference time?
    1. Extend `RepVGGBlock` and `fuse_block` to support stride-2 downsampling blocks that change channel width (keeping only the $3 \times 3$ and $1 \times 1$ branches when input and output shapes differ (Ding, 2021)). Build a small convnet from `RepVGGBlock`s and a matched plain convnet that keeps only the single $3 \times 3$ branch during training. Train both on Fashion-MNIST, compare their convergence, and verify that fusing the trained RepVGG network leaves its validation accuracy unchanged.
    1. Fold the batch normalizations of the plain network with `fuse_bn`, then quantize the weights of both deployed networks to 8-bit integers using symmetric per-tensor scaling ($\hat{w} = s \cdot \mathrm{round}(w / s)$ with $s = \max |w| / 127$). Compare the accuracy drop of the fused RepVGG network against the plain network and relate it to the weight-distribution analysis of Chu (2024).

[Discussions](https://d2l.discourse.group/t/36760)

## Modern Training Recipes for Convnets <a id="sec_training_recipes" name="sec_training_recipes"></a>

Throughout this chapter we have worked hard to hold the training procedure
constant within each section so that accuracy differences could be attributed
to architecture. Even under those controlled conditions, simply changing the
peak learning rate shifted VGG's accuracy by 1.5 percentage points
([Section 7.2](#sec_blocks)). Published benchmarks are often far less controlled: a
newly proposed network is trained with the latest optimization and
regularization tricks, then compared against a classic baseline whose accuracy
is copied from a paper written years earlier. How much of a reported
breakthrough actually comes from the *training recipe* (the optimizer,
learning-rate schedule, data augmentation, regularization, and training
duration) rather than from the architecture itself?

ResNet-50, the deeper sibling of the ResNet-18 we built in
[Section 7.4](#sec_resnet), supplies a striking answer. Without altering a single
layer of the 2015 architecture, Wightman (2021) retrained
ResNet-50 using early-2020s training practices and lifted its ImageNet top-1
accuracy from 76.1% to 80.4%—a 4.3-point jump driven purely by the training
recipe. That gain rivals or exceeds the improvements claimed by many novel
architectures published over the intervening years. Consequently, whenever a
paper claims a two-point win over a baseline trained with an outdated recipe,
we cannot tell whether the architecture or the recipe deserves the credit.

In this section, we examine what changed between 2015 and 2022, implement
each core ingredient in a few lines of code, and train an identical ResNet-18
under both a classic and a modern recipe to observe the difference directly.
None of these techniques is tied to convolutions: the exact same toolkit powers
modern Transformer training, making this a general foundation for modern deep
learning practice.

<a id="training-recipes-training-recipes-matter" name="training-recipes-training-recipes-matter"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="training-recipes-modern-training-recipes-for-convnets-1" name="training-recipes-modern-training-recipes-for-convnets-1"></a>

```python
import random
```

### Training Recipes from 2015 to 2022 <a id="training-recipes-from-2015-to-2022" name="training-recipes-from-2015-to-2022"></a>

The original 2015 ResNet recipe was already thoughtfully tuned: SGD with
momentum ([Section 7.5](#sec_efficient_cnns)), weight decay, step-wise learning-rate
decay (dividing by 10 twice), and random cropping with horizontal flips
(He et al., 2016). Over the next several years, researchers
revisited every single piece of that pipeline—first individually and then in
large-scale systematic combinations
(He et al., 2019; Wightman, 2021).
[Table: A 2015 ImageNet recipe and a representative high-accuracy recipe from…](#tab_recipe_2015_2022) contrasts the 2015 baseline with a
representative early-2020s recipe; we unpack and implement each new component
immediately below.

A 2015 ImageNet recipe and a representative high-accuracy recipe from the
early 2020s. The later column is not a universal standard; strong recipes still
vary by model and compute budget.

<a id="tab_recipe_2015_2022" name="tab_recipe_2015_2022"></a>

| Ingredient | 2015 recipe | 2022 recipe |
|:--|:--|:--|
| Optimizer | SGD with momentum | AdamW or LAMB; tuned SGD remains competitive |
| Schedule | step decay (divide by 10 twice) | cosine decay with linear warmup |
| Augmentation | random crops, horizontal flips | RandAugment, Mixup, CutMix, random erasing |
| Regularization | weight decay | + label smoothing, stochastic depth |
| Duration | 90 epochs | 300 to 600 epochs |
| Evaluated weights | final weights | exponential moving average of the weights |

Two observations are essential when reading [Table: A 2015 ImageNet recipe and a representative high-accuracy recipe from…](#tab_recipe_2015_2022).
First, its rows interact tightly rather than acting in isolation. Stronger
data augmentation and regularization make the training objective harder to
fit, which in turn demands far more training epochs—explaining why training
schedules grew from 90 epochs to 300--600. Regularization strength and
training duration must scale together: piling heavy augmentation onto a short
run frequently *hurts* accuracy compared with a lighter recipe.

Second, the optimizer row reflects an expanded set of options rather than a
one-size-fits-all mandate. Adaptive optimizers such as Adam (covered in full
in [Chapter 9](15_chapter_optimization.md#chap_optimization)) normalize each parameter's gradient by a
running estimate of its magnitude so every coordinate updates at roughly the
learning rate's scale. Classic implementations folded weight decay into the
gradient before this rescaling, inadvertently distorting the penalty. *AdamW*
(Loshchilov & Hutter, 2019) decouples weight decay from the adaptive
gradient step, shrinking every weight directly by a fraction equal to
learning rate times decay—a clean fix that made adaptive optimizers
competitive with well-tuned SGD across vision benchmarks. (LAMB is a
large-batch cousin of AdamW. The 80.4% ResNet-50 above was trained with it,
for 600 epochs, with a binary cross-entropy loss and without weight
averaging. We will not need it here.)

### Implementing the Ingredients <a id="implementing-the-ingredients" name="implementing-the-ingredients"></a>

Each modern ingredient takes only a few lines of code. Below we implement
label smoothing, cosine warmup schedules, Mixup, stochastic depth, and
exponential weight averaging. (We omit RandAugment (Cubuk, 2020),
which applies random sequences of standard image transforms at a tuned
intensity, since in practice it is invoked as a preprocessing library call
whose value lies in tuning rather than implementation.)

#### Label Smoothing <a id="label-smoothing" name="label-smoothing"></a>

Under standard cross-entropy with one-hot targets, the loss on a correctly
classified example keeps falling without bound as the true class's logit
grows toward $+\infty$. Because no finite logits minimize the objective, the
network is continually pushed toward extreme, poorly calibrated confidence.
*Label smoothing* (Szegedy et al., 2016) curbs this by
replacing the hard one-hot target with a softened distribution that places
weight $1-\epsilon$ on the true class $y$ and spreads $\epsilon$ uniformly
across all $K$ classes. Writing $p_k$ for the predicted softmax probabilities,
the per-example loss becomes

$$
l_\epsilon = -(1-\epsilon) \log p_y - \frac{\epsilon}{K} \sum_{k=1}^K \log p_k.
$$

<p align="right">(7.6.1)</p>

<a id="eq_label_smoothing" name="eq_label_smoothing"></a>

The first term is ordinary cross-entropy scaled by $1-\epsilon$, while the
second penalizes pushing any class probability toward zero. The loss achieves
its minimum at $p_y = 1-\epsilon+\epsilon/K$ and $p_k = \epsilon/K$ for
$k \neq y$, which corresponds to a clean, finite margin between logits. Look
at what happens to an already confident, correct prediction under unsmoothed
versus smoothed cross-entropy:

<a id="training-recipes-label-smoothing" name="training-recipes-label-smoothing"></a>

```python
logits, y = d2l.tensor([[10.0, 0.0, 0.0]]), d2l.tensor([0])
for epsilon in (0.0, 0.1):
    loss = F.cross_entropy(logits, y, label_smoothing=epsilon)
    print(f'epsilon={epsilon}: loss={float(loss):.4f}')
```

With $\epsilon = 0.1$, the loss jumps from 0.0001 to 0.67. For three classes,
the minimum possible smoothed loss is roughly 0.29, attained when the winning
logit leads the others by about 3.3. A margin of 10 is therefore penalized as
overconfident, reversing the gradient so it pulls extreme logits back toward
a moderate gap rather than pushing them further apart.

#### Cosine Schedules with Warmup <a id="cosine-schedules-with-warmup" name="cosine-schedules-with-warmup"></a>

Traditional step schedules hold the learning rate constant for dozens of
epochs and then drop it abruptly by a factor of 10—introducing the drop epochs
as extra hyperparameters to tune. The modern default
(Loshchilov & Hutter, 2016) is already familiar from AlexNet onward
([Section 7.1](#sec_alexnet)): a linear *warmup* from 0 to the peak rate $\eta_0$
over $t_\textrm{w}$ steps, followed by a smooth half-cosine *decay*
down to 0 at step $T$. Beyond preventing early
divergence, warmup gives running batch-normalization statistics and adaptive
optimizer moments time to settle before full-size steps begin, while cosine
decay removes abrupt drop thresholds altogether. Below we plot `step_decay`
(30 epochs, with a two-epoch warmup) alongside `d2l.cosine_warmup` (45 epochs,
three-epoch warmup) at 79 minibatches per epoch, matching the exact horizons used in
our experiment later in this section.

<a id="training-recipes-cosine-schedules-with-warmup" name="training-recipes-cosine-schedules-with-warmup"></a>

```python
def step_decay(t, num_steps, warmup_steps):
    """Recipe A: linear warmup, then divide by 10 at 60% and 85% of steps."""
    warmup = min((t + 1) / warmup_steps, 1)
    return warmup * 0.1 ** sum(t >= int(f * num_steps) for f in (0.6, 0.85))

steps_per_epoch = 79
steps_a = list(range(30 * steps_per_epoch))  # Recipe A: 30 epochs
steps_b = list(range(45 * steps_per_epoch))  # Recipe B: 45 epochs
d2l.plot([[t / steps_per_epoch for t in steps_a],
          [t / steps_per_epoch for t in steps_b]],
         [[step_decay(t, len(steps_a), 2 * steps_per_epoch) for t in steps_a],
          [float(d2l.cosine_warmup(t, len(steps_b), 3 * steps_per_epoch))
           for t in steps_b]],
         xlabel='epoch', ylabel='learning rate / base rate',
         legend=['step decay (30 epochs)', 'cosine decay (45 epochs)'])
```

#### Mixup <a id="mixup" name="mixup"></a>

*Mixup* (Zhang, 2018) regularizes a classifier by training on convex
combinations of pairs of training examples. For each minibatch, it samples a
mixing coefficient $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$ and pairs
each example $i$ with a randomly shuffled partner $j$, constructing

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \lambda \mathbf{x}_i + (1-\lambda) \mathbf{x}_j, \\
\tilde{\mathbf{y}} &= \lambda \mathbf{y}_i + (1-\lambda) \mathbf{y}_j,
\end{aligned}
$$

<p align="right">(7.6.2)</p>

<a id="eq_mixup" name="eq_mixup"></a>

where $\mathbf{y}_i$ and $\mathbf{y}_j$ are one-hot class vectors so
$\tilde{\mathbf{y}}$ is a soft target distribution. Because cross-entropy is
linear in its target distribution, the loss on $\tilde{\mathbf{y}}$ equals
the $\lambda$-weighted sum of the cross-entropies against $y_i$ and $y_j$,
which is simpler and faster to compute. Encouraging predictions to interpolate
linearly between training pairs discourages sharp memorization around
individual points. With typical small values ($\alpha \in [0.1, 0.2]$), the
Beta distribution concentrates near 0 and 1, leaving most minibatches lightly
perturbed while strongly blending a few. Below we implement `mixup` using one
shared $\lambda$ per minibatch and save it to `d2l` for reuse in
[Section 7.7](#sec_convnext).

<a id="training-recipes-mixup-1" name="training-recipes-mixup-1"></a>

```python
def mixup(X, y, alpha):  #@save
    """Mix a minibatch with a shuffled copy; return both label sets."""
    lam = random.betavariate(alpha, alpha)
    perm = torch.randperm(X.shape[0], device=X.device)
    return lam * X + (1 - lam) * X[perm], y, y[perm], lam
```

To visualize the effect clearly, we mix a minibatch of Fashion-MNIST garments
with $\alpha = 2$, which concentrates $\lambda$ near 0.5 (training uses a much
smaller $\alpha$). The top row shows the original images and the bottom row
shows their superposed mixtures.

<a id="training-recipes-mixup-2" name="training-recipes-mixup-2"></a>

```python
data = d2l.FashionMNIST(batch_size=8)
X, y = next(iter(data.train_dataloader()))
X_mix, y_a, y_b, lam = mixup(X, y, alpha=2.0)
d2l.show_images(torch.cat([X, X_mix]).squeeze(1), 2, 8)
print(f'lambda = {lam:.2f}')
```

Because Mixup creates ghostly double exposures that never occur in real
photographs, *CutMix* (Yun, 2019) blends spatially instead: it cuts
a rectangular patch from one image, pastes it onto another, and mixes the
labels in proportion to the patch's area, keeping every pixel locally
realistic. Many modern vision recipes randomly alternate between Mixup and
CutMix from minibatch to minibatch (see the exercises below).

#### Stochastic Depth <a id="stochastic-depth" name="stochastic-depth"></a>

While dropout ([Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout)) randomly zeroes out individual
activations during training, *stochastic depth*
(Huang, 2016) drops entire residual branches at random:
with probability $p$, a block's residual branch is bypassed so the block
passes its input straight through, effectively training an ensemble of
shallower subnetworks. Residual connections make this safe because the
identity shortcut always keeps the signal flowing. For a block computing
$\mathbf{x} + f(\mathbf{x})$, stochastic depth replaces the branch with

$$
\mathbf{x} + \frac{b}{1 - p} f(\mathbf{x}), \qquad b \sim \mathrm{Bernoulli}(1-p).
$$

<p align="right">(7.6.3)</p>

<a id="eq_stochastic_depth" name="eq_stochastic_depth"></a>

Just as in inverted dropout, scaling by $1/(1-p)$ keeps the expected branch
output unchanged during training so no rescaling is needed at evaluation time.
Modern implementations sample $b$ independently for every example in the
minibatch (`drop_path` below, saved to `d2l` for ConvNeXt). Subclassing
`d2l.Residual` ([Section 7.4](#sec_resnet)), we drop the residual branch right
before adding the shortcut; passing 1,000 random inputs through the block in
training mode with $p = 0.5$, roughly half of all outputs should match
$\mathrm{ReLU}(\mathbf{x})$ identically.

<a id="training-recipes-stochastic-depth" name="training-recipes-stochastic-depth"></a>

```python
def drop_path(Y, p, training):  #@save
    """Zero each example of Y with probability p, rescale the rest."""
    if not training or p == 0:
        return Y
    shape = (Y.shape[0],) + (1,) * (Y.ndim - 1)  # One draw per example
    keep = torch.rand(shape, device=Y.device) > p
    return Y * keep / (1 - p)

class StochasticResidual(d2l.Residual):
    """A residual block whose branch is dropped with probability p."""
    def __init__(self, num_channels, p):
        super().__init__(num_channels)
        self.p = p

    def forward(self, X):
        Y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(X)))))
        return F.relu(X + drop_path(Y, self.p, self.training))

blk, X = StochasticResidual(3, p=0.5), torch.randn(1000, 3, 8, 8)
Y = blk(X)  # A module is in training mode until .eval() is called
dropped = (Y == F.relu(X)).flatten(1).all(1).float().mean()
print(f'fraction of examples with a dropped branch: {float(dropped):.3f}')
```

In deep architectures, the drop probability $p$ typically ramps linearly from
0 in the earliest block to a peak of 0.1--0.5 in the deepest block. Notice
that per-example masking still evaluates every branch before zeroing out
dropped examples, so it regularizes without speeding up training; the original
per-minibatch formulation draws a single $b$ per block and can skip dropped
branches completely to save compute.

#### Averaging Weights <a id="averaging-weights" name="averaging-weights"></a>

The final row of [Table: A 2015 ImageNet recipe and a representative high-accuracy recipe from…](#tab_recipe_2015_2022) delivers cleaner generalization
at virtually zero extra cost. Near the end of training, minibatch noise causes
parameters to bounce around the floor of a low-loss basin, so averaging recent
iterates lands closer to the basin's center than any single checkpoint.
Whereas *stochastic weight averaging* (SWA)
(Izmailov et al., 2018) averages snapshots uniformly late
in training, modern vision recipes commonly maintain an *exponential moving
average* (EMA), the exact same recursion batch normalization uses for its
running statistics ([Section 7.3](#sec_batch_norm)). After every optimizer step, a
*shadow copy* $\bar{\theta}$ of the trainable parameters blends in the latest
weights $\theta$ with decay $\rho$:

$$
\bar{\theta} \leftarrow \rho \bar{\theta} + (1-\rho) \theta.
$$

<p align="right">(7.6.4)</p>

<a id="eq_ema" name="eq_ema"></a>

Parameters from $k$ steps ago carry weight $(1-\rho)\rho^k$, giving an
effective averaging horizon of roughly $1/(1-\rho)$ steps (100 steps for
$\rho = 0.99$). Optimization continues updating $\theta$ as usual, while
evaluation swaps in $\bar{\theta}$. (Because batch-normalization running
statistics are buffers rather than trainable weights, an exercise below
examines how best to pair them with EMA weights.) To see the tradeoff in
$\rho$, let us track a single synthetic weight that climbs from 0 to 1 over
50 steps and then oscillates noisily around 1.

<a id="training-recipes-averaging-weights" name="training-recipes-averaging-weights"></a>

```python
class EMA:
    """A shadow copy of a model's parameters, updated after each step."""
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow = {k: p.detach().clone()
                       for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for k, p in model.named_parameters():
            self.shadow[k].lerp_(p, 1 - self.decay)  # beta*avg + (1-beta)*p

net = nn.Linear(1, 1, bias=False)
nn.init.zeros_(net.weight)  # Training starts at 0
emas = {decay: EMA(net, decay) for decay in (0.9, 0.99)}
raw, avg = [], {decay: [] for decay in emas}
for t in range(200):  # Iterates rise to 1 over 50 steps, then stay noisy
    with torch.no_grad():
        net.weight.copy_(min(t / 50, 1) + 0.3 * torch.randn(1, 1))
    raw.append(float(net.weight.detach()))
    for decay, ema in emas.items():
        ema.update(net)
        avg[decay].append(float(ema.shadow['weight']))
d2l.plot(list(range(200)), [raw, *avg.values()], xlabel='step',
         ylabel='weight', legend=['raw iterates', 'EMA, 0.9', 'EMA, 0.99'])
```

At $\rho = 0.9$ (horizon ~10 steps), the shadow weight trails the ramp by
about 10 steps and then dramatically damps out the noise. At $\rho = 0.99$
(horizon ~100 steps), it is smoother still, yet lags so far behind that it
still sits roughly 20% below 1 after 200 steps. That illustrates the main
pitfall of EMA: whenever $1/(1-\rho)$ is large compared with the run length,
the shadow copy lags behind improving weights and underperforms the final
checkpoint. Very large decays like 0.999 or 0.9999 therefore belong only in
long training runs.

### Two Recipes on One Network <a id="two-recipes-on-one-network" name="two-recipes-on-one-network"></a>

Now let us assemble these pieces and run a head-to-head test on a single
fixed architecture: the ResNet-18 of [Section 7.4](#sec_resnet), rebuilt from
`d2l.Residual` with He initialization ([Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability)). We
train on a random subset of 10,000 Fashion-MNIST images resized to
$96 \times 96$ (shared by both recipes within each run): using fewer training
examples amplifies the role of regularization while keeping repeated
experiments fast. Both recipes compute their step schedules directly from
`lr` and `num_steps`.

<a id="training-recipes-one-network-two-recipes-1" name="training-recipes-one-network-two-recipes-1"></a>

```python
class FashionMNIST10k(d2l.FashionMNIST):
    """Fashion-MNIST with a random subset of num_train training images."""
    def __init__(self, batch_size=128, resize=(96, 96), num_train=10000):
        super().__init__(batch_size, resize)
        idx = torch.randperm(len(self.train))[:num_train]
        self.train.data = self.train.data[idx]  # get_dataloader reads these
        self.train.targets = self.train.targets[idx]

class ResNet18(d2l.Classifier):
    """The ResNet-18 of the residual-networks section, from d2l.Residual."""
    def __init__(self, lr, num_steps, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((64, 128, 256, 512)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):  # The Trainer applies it after a dry run
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight)  # Variance 2/n_in
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

Both models share the exact same architecture and training split while
changing the optimization and regularization recipe completely. *Recipe A*
mirrors 2015 practice: SGD with momentum 0.9, coupled weight decay
$5 \times 10^{-4}$, a peak learning rate of 0.05 with two epochs of linear
warmup followed by 10-fold drops at 60% and 85% of training, plain
cross-entropy loss, and 30 epochs. (The short two-epoch warmup is a minor
modern stabilization, introduced for large-minibatch SGD by
Goyal et al. (2017): without it, batch-normalized SGD at
0.05 diverged in epoch 1 in roughly a third of our runs.)
Our *compact modern recipe* uses AdamW with weight decay 0.05, peak learning
rate 0.002 with three epochs of warmup and cosine decay, label smoothing
($\epsilon = 0.1$), Mixup ($\alpha = 0.2$), and 45 epochs (reflecting the
longer horizon modern regularization requires). To keep runtime manageable, it
omits RandAugment, CutMix, stochastic depth, and EMA, testing a lean subset of
the full menu.

Do not be misled by the 100-fold gap between the two weight-decay numbers
(0.05 vs. $5 \times 10^{-4}$). The actual fractional shrinkage per step is
learning rate times weight decay: at peak rate, that equals
$0.002 \times 0.05 = 10^{-4}$ for AdamW versus
$0.05 \times 5 \times 10^{-4} = 2.5 \times 10^{-5}$ for SGD—which momentum
amplifies up to tenfold, making SGD's effective decay actually stronger.
Finally, both recipes evaluate validation loss using plain cross-entropy on
unmixed validation images; label smoothing and Mixup modify only the training
objective.

<a id="training-recipes-one-network-two-recipes-2" name="training-recipes-one-network-two-recipes-2"></a>

```python
class ClassicRecipe(ResNet18):
    """Recipe A: SGD with momentum, weight decay, warmup, step decay."""
    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                                weight_decay=5e-4)
        warmup = 2 * self.num_steps // 30  # Two of the 30 epochs
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: step_decay(t, self.num_steps, warmup))

class ModernRecipe(ResNet18):
    """Compact modern recipe: AdamW, warmup and cosine, smoothing, Mixup."""
    def configure_optimizers(self):
        warmup = 3 * self.num_steps // 45  # Three of the 45 epochs
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        return optim, torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))

    def training_step(self, batch):
        X, y_a, y_b, lam = mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        smooth = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * smooth(y_a) + (1 - lam) * smooth(y_b)
```

First we train Recipe A for 30 epochs and evaluate on the full 10,000-image
validation split.

<a id="training-recipes-one-network-two-recipes-4" name="training-recipes-one-network-two-recipes-4"></a>

```python
data = FashionMNIST10k()
steps_per_epoch = len(data.train_dataloader())  # 79 minibatches of <= 128
model = ClassicRecipe(lr=0.05, num_steps=30 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=30, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

Next we train the exact same architecture on the exact same training subset
for 45 epochs using the compact modern recipe.

<a id="training-recipes-one-network-two-recipes-5" name="training-recipes-one-network-two-recipes-5"></a>

```python
model = ModernRecipe(lr=2e-3, num_steps=45 * steps_per_epoch)
trainer = d2l.Trainer(max_epochs=45, num_gpus=1)
trainer.fit(model, data)
trainer.history['val_acc'][-1]
```

[Table: The same ResNet-18 under both recipes (10,000 Fashion-MNIST training…](#tab_recipe_results) reports the validation accuracy range across
repeated runs (each drawing a fresh 10,000-image subset, initialization, and
minibatch order).

The same ResNet-18 under both recipes (10,000 Fashion-MNIST training images at
$96 \times 96$; validation accuracy, range over repeated runs).

<a id="tab_recipe_results" name="tab_recipe_results"></a>

| Recipe | Epochs | Validation accuracy |
|:--|--:|--:|
| A (2015): SGD, warmup, step decay | 30 | 89–90.5% |
| Compact modern: AdamW, cosine, smoothing, Mixup | 45 | 90.5–91% |

In every paired run on the same 10,000-image subset, `ModernRecipe` beats `ClassicRecipe` by 0.5--1.5 percentage points (even while omitting RandAugment, CutMix, stochastic depth, and EMA). Three practical lessons accompany this comparison:

1. **Bundled comparisons vs. ablations:** Because optimizer, schedule, loss, augmentation, and epoch budget changed together, only a one-at-a-time ablation (Exercise [One-at-a-time recipe ablation](#ex_training-recipes-ablation)) can isolate which ingredient contributed most—and because optimal learning rates differ $25\times$ between AdamW ($0.002$) and SGD ($0.05$), any optimizer swap must retune the learning rate.
2. **Never compare raw training losses across recipes:** Under `ClassicRecipe`, training loss plunges toward zero while validation loss rebounds to 0.4--0.5 as logits grow overconfident; under `ModernRecipe`, validation loss drops below 0.4 while training loss stays *higher* than validation loss because Mixup and label smoothing evaluate a soft, blended training objective.
3. **Reading published leaderboards:** Because training recipes alone move a fixed ResNet-50 by $\gt 4$ ImageNet points (Wightman, 2021), a 1-point claim over a baseline copied from an older paper confounds recipe with architecture. Even under matched recipes, test-set noise and multi-object ambiguity on ImageNet (Recht et al., 2019; Beyer, 2020) mean that transfer to detection or segmentation is often a sharper test of backbone quality than sub-point ImageNet top-1 deltas.

### Summary <a id="summary-6" name="summary-6"></a>

Between 2015 and the early 2020s, convnet training recipes evolved across every axis: adaptive optimizers with decoupled weight decay (AdamW, LAMB), cosine warmup schedules, RandAugment/Mixup/CutMix, label smoothing, stochastic depth, longer training horizons, and EMA weight averaging. One such recipe (LAMB, a cosine schedule, RandAugment with Mixup and CutMix, stochastic depth, 600 epochs, and no weight averaging) lifted an unchanged ResNet-50 from 76.1% to 80.4% on ImageNet. Each ingredient takes only a few lines of code, and a compact subset reliably improves ResNet-18 on `FashionMNIST10k`. Next, [Section 7.7](#sec_convnext) holds the modern recipe fixed and modernizes the ResNet architecture itself one step at a time.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Binary cross-entropy and Mixup.** Wightman (2021) train ImageNet classifiers with binary cross-entropy (treating each of the $K$ classes as an independent sigmoid binary classification task) rather than $K$-way softmax cross-entropy. Explain why independent sigmoid outputs pair naturally with Mixup and CutMix when a blended image contains objects from two distinct classes at once.

1. [code] **CutMix.** CutMix (Yun, 2019) samples $\lambda \sim \mathrm{Beta}(1, 1) = \mathrm{Uniform}(0, 1)$ and pastes a random rectangular patch from a shuffled partner image covering a target area fraction $1 - \lambda$. Implement `cutmix` as a drop-in variant of `mixup`, mixing the one-hot labels using the *exact* fraction of pixels kept after clipping the rectangle to the image borders. Train `ModernRecipe` on `FashionMNIST10k` once with CutMix in place of Mixup and once alternating randomly between Mixup and CutMix each minibatch, and compare validation accuracy against [Table: The same ResNet-18 under both recipes (10,000 Fashion-MNIST training…](#tab_recipe_results).

1. [code] **Weight averaging horizon (EMA).** Integrate the `EMA` class into `ModernRecipe` by updating the shadow weights after every optimizer step and evaluating validation accuracy with the shadow parameters. Sweep the decay $\rho \in \\{0.9, 0.99, 0.999\\}$ in [Eq. 7.6.4](#eq_ema). Relate the best-performing $\rho$ to the effective horizon $1/(1-\rho)$ and the total number of steps ($45 \times 79 = 3{,}555$), and explain how batch-normalization running statistics should be handled when evaluating EMA weights.

1. <a id="ex_training-recipes-ablation" name="ex_training-recipes-ablation"></a>[code] **One-at-a-time recipe ablation.** ● In [Table: The same ResNet-18 under both recipes (10,000 Fashion-MNIST training…](#tab_recipe_results), `ModernRecipe` beats `ClassicRecipe` by 0.5--1.5 percentage points when all five ingredients change at once.
    1. Run both `ClassicRecipe` and `ModernRecipe` five times on `FashionMNIST10k` to estimate the run-to-run standard deviation of validation accuracy.
    1. Starting from `ModernRecipe`, revert one ingredient at a time to its `ClassicRecipe` counterpart: (i) remove Mixup, (ii) remove label smoothing, (iii) replace cosine warmup with `step_decay`, (iv) replace AdamW with momentum SGD (retuning the peak learning rate to $0.05$), and (v) shorten training from 45 to 30 epochs. Which individual changes exceed the run-to-run noise floor?
    1. Complete the $2 \times 2$ table of optimizer (SGD vs. AdamW) $\times$ schedule (`step_decay` vs. `cosine_warmup`) with Mixup and label smoothing enabled. Do the optimizer and schedule interact?

1. [code] **Stochastic depth in the recipe.** ● Our compact modern recipe omitted stochastic depth. Add it back to `ResNet18`:
    1. Extend `StochasticResidual` to support stride-2 downsampling blocks with $1 \times 1$ shortcuts, and build `ResNet18` with drop probabilities growing linearly from $0$ in block 1 to $p_{\max}$ in block 8. What is the expected number of active residual branches per forward pass as a function of $p_{\max}$?
    1. Sweep $p_{\max} \in \\{0.1, 0.2, 0.5\\}$ under `ModernRecipe` on `FashionMNIST10k` (compared against $p_{\max} = 0$). Why does a shallow 8-block network benefit less from large $p_{\max}$ than a 50- or 100-block network?
    1. Implement the per-minibatch variant of Huang (2016), which draws a single Bernoulli variable $b$ per block and skips evaluating the residual branch altogether when $b = 0$. At $p_{\max} = 0.5$, compare the theoretical fraction of skipped branches against the measured reduction in wall-clock training time.

[Discussions](https://d2l.discourse.group/t/36761)

## ConvNeXt: Modernizing a ResNet Step by Step <a id="sec_convnext" name="sec_convnext"></a>

Every architecture in this chapter so far has been convolutional, and until
2020 convnets sat atop every major image-classification leaderboard. Then
architectures built around *attention*, without a single overlapping spatial
convolution, took the lead. The first vision transformer did so in late 2020
with the help of a pre-training set far larger than ImageNet. In 2021 the
*Swin Transformer* (Liu, 2021) needed no such help: trained on
ImageNet alone, it achieved 81.3% top-1 accuracy, compared with 76.1% for
a similarly sized ResNet-50. Did attention itself cause that five-point leap—and
if so, were convolutional networks obsolete?

A brief sketch of vision transformers suffices here (we develop them fully in
[Chapter 11](17_chapter_transformers.md#chap_transformers)). A *vision transformer*
(Dosovitskiy et al., 2021) partitions an image into a grid
of patches, embeds each patch as a feature vector, and processes the sequence
through a stack of identical blocks. Each block has two sublayers: an
*attention* layer that lets every patch compute a data-dependent weighted
average of other patches, followed by a pointwise MLP applied independently
to each patch vector. Swin restores hierarchical convnet structure by
computing attention inside local $7 \times 7$ windows and downsampling
between stages.

After [Section 7.6](#sec_training_recipes), we should immediately be skeptical of
crediting a five-point gap to attention alone. Swin differs from a 2015 ResNet
in at least a dozen ways beyond attention: it trains with a 300-epoch modern
recipe, slices images with a patch stem, allocates depth differently across
stages, and adopts different activations and normalizations. To disentangle
these factors, Liu (2022) ran a landmark controlled experiment:
starting from a standard ResNet-50, they introduced Swin-inspired
modernizations one at a time, measuring ImageNet top-1 accuracy after every
change without ever adding attention. The resulting pure convnet, *ConvNeXt*,
reaches 82.0%—edging past Swin-T using primitives we have already built in
this chapter: modern training recipes ([Section 7.6](#sec_training_recipes)),
depthwise convolutions and inverted bottlenecks ([Section 7.5](#sec_efficient_cnns)),
and layer normalization ([Section 7.3](#sec_batch_norm)). Because each row of their
ablation requires a full ImageNet run, we walk through their published roadmap
step by step, implement ConvNeXt from scratch, and then conduct a compact
three-step modernization roadmap of our own on Fashion-MNIST starting from a
parameter-matched ResNet-18.

<a id="convnext-imports" name="convnext-imports"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Modernization Roadmap <a id="the-modernization-roadmap" name="the-modernization-roadmap"></a>

[Table: The ConvNeXt modernization roadmap (Liu, 2022)](#tab_convnext_roadmap) walks through the exact sequence of changes
tested by Liu (2022). Each row accumulates every modification
above it while keeping compute anchored near Swin-T's budget of roughly 4.5
billion multiply-adds per image (reported as 4.5 GFLOPs in the paper).

The ConvNeXt modernization roadmap (Liu, 2022). ImageNet top-1 accuracy of a ResNet-50 as design changes accumulate; each row includes all rows above it, at roughly constant cost. Swin-T, a transformer of similar cost, reaches 81.3%.

<a id="tab_convnext_roadmap" name="tab_convnext_roadmap"></a>

| Change | What it means | Top-1 |
|:--|:--|:--|
| (starting point) | ResNet-50 with its 2015 recipe | 76.1% |
| Modern training recipe | 300 epochs, AdamW, Mixup, label smoothing, stochastic depth ([Section 7.6](#sec_training_recipes)) | 78.8% |
| Stage ratio | blocks per stage $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4% |
| Patchify stem | $7 \times 7$ stride-2 convolution plus pooling $\to$ one $4 \times 4$ stride-4 convolution | 79.5% |
| Depthwise convolutions | the $3 \times 3$ convolution becomes depthwise; width grows from 64 to 96 channels | 80.5% |
| Inverted bottleneck | expand $4\times$ inside the block instead of compressing | 80.6% |
| Large kernels | depthwise convolution moved to the front and enlarged to $7 \times 7$ | 80.6% |
| ReLU $\to$ GELU | a smooth activation, as in transformers | 80.6% |
| Fewer activations | one activation per block instead of three | 81.3% |
| Fewer normalizations | one normalization per block instead of three | 81.4% |
| BN $\to$ LN | layer normalization over channels at each position | 81.5% |
| Separate downsampling | an LN plus $2 \times 2$ stride-2 convolution between stages | 82.0% |

Immediately, the very first row delivers the largest single jump—without
touching a single layer of the network. Echoing [Section 7.6](#sec_training_recipes),
upgrading the training recipe alone lifts an untouched ResNet-50 by 2.7
percentage points. Of the 5.9-point total gain separating 2015 ResNet-50 from
ConvNeXt, 2.7 points come from training and 3.2 from architecture (in this
ordering), confirming that pitting a modern transformer against a 2015-recipe
ResNet confounded recipes with architectures.

#### Macro Design <a id="macro-design" name="macro-design"></a>

The next two rows reshape the network's macro structure. Swin-T allocates its
blocks across four stages in a $1{:}1{:}3{:}1$ ratio, concentrating depth in
stage 3 where feature maps are compact and compute is cheap; shifting
ResNet-50's $(3, 4, 6, 3)$ layout to $(3, 3, 9, 3)$ adds 0.6 points. Next
comes the stem. Whereas ResNet opens with an overlapping $7 \times 7$ stride-2
convolution followed by max-pooling to downsample fourfold, a vision
transformer chops the image into disjoint patches and projects each patch
through a shared linear layer—which is algebraically identical to a
non-overlapping $4 \times 4$ convolution with stride 4 ([Section 6.3](11_chapter_convolutional-neural-networks.md#sec_padding)).
Swapping in this *patchify* stem preserves accuracy (79.5%) while producing
one token vector per $4 \times 4$ patch, just like a transformer.

#### Depthwise Convolutions and the Inverted Bottleneck <a id="depthwise-convolutions-and-the-inverted-bottleneck" name="depthwise-convolutions-and-the-inverted-bottleneck"></a>

A transformer block cleanly factors computation into two stages: attention
mixes information *across spatial positions*, and the MLP mixes information
*across channels* at each position. As we saw in
[Depthwise-Separable Convolutions](#sec_depthwise_separable), a convnet can perform the exact same
factorization: a *depthwise* convolution mixes across space within each
channel, and $1 \times 1$ convolutions mix across channels at each pixel.
Replacing the dense $3 \times 3$ layer in ResNet's bottleneck with a depthwise
convolution slashes compute enough to widen stage 1 from 64 to 96 channels
(matching Swin-T), jumping accuracy to 80.5%.

Once the spatial convolution is depthwise rather than dense, its cost scales
linearly rather than quadratically with width, removing the rationale for
compressing channels before filtering. ConvNeXt therefore adopts MobileNetV2's
*inverted bottleneck* ([Section 7.5](#sec_efficient_cnns)), maintaining a thin
residual stream and expanding $4\times$ inside the block (the same
$1\times \to 4\times \to 1\times$ geometry as a transformer MLP), nudging
accuracy to 80.6%.

With spatial filtering now lightweight, kernel size also becomes easy to
enlarge. First, moving the depthwise convolution to the front of the block so
it acts on $c$ channels instead of $4c$ drops accuracy by 0.7 points (to
79.9%—the sole dip on the roadmap); expanding its kernel from $3 \times 3$ to
$7 \times 7$ immediately recovers that ground. A $7 \times 7$ filter matches
the receptive field of three stacked $3 \times 3$ layers
([Section 6.3](11_chapter_convolutional-neural-networks.md#sec_padding)). If both cover the same window, why should the single
large kernel help? The stack covers its window unevenly: far more paths lead
from a central pixel to the output than from a pixel at the border, so the
*effective* receptive field of a stack is roughly Gaussian and much smaller
than the nominal one (Luo et al., 2016). A single $7 \times 7$
kernel can give every position in the window whatever weight it learns, in one
layer. Back in VGG ([VGG: Blocks as the Unit of Design](#sec_vgg)), dense $7 \times 7$
kernels were prohibitively expensive ($k^2 c_\textrm{i} c_\textrm{o}$); for a
depthwise kernel ($k^2 c$), growing from $3 \times 3$ to $7 \times 7$ only
scales a tiny fraction of block compute by $49/9 \approx 5$. Accuracy
saturates right at $7 \times 7$, matching the exact window size of Swin's local
attention.

#### Micro Design <a id="micro-design" name="micro-design"></a>

The final group of edits refines individual layers inside the block. Swapping
ReLU for *GELU* (Hendrycks & Gimpel, 2016), the smooth activation favored by
transformers, leaves accuracy unchanged on its own (80.6%). What *does* move
the needle is trimming the *number* of activations and normalizations. A
classic ResNet bottleneck puts a normalization and an activation after all
three convolutions, whereas a transformer block uses only a single activation
inside its MLP and fewer normalizations. Removing two of the three GELUs, keeping
only the one between the two $1 \times 1$ layers, jumps accuracy by 0.7 points,
the biggest micro-design gain on the table. (There is still no crisp
theoretical proof for why removing two nonlinearities improves accuracy; it is
best viewed as a clean empirical finding.) Trimming three normalizations down
to one adds 0.1 points, and switching that lone normalization from batch
normalization to per-position *layer normalization* across channels
([Layer Normalization](#subsec_layer-normalization-in-bn)) adds another 0.1 points (81.5%).
[Figure: The ResNet-50 bottleneck block and the ConvNeXt block that the…](#fig_resnet_vs_convnext_block) compares the original ResNet bottleneck
against the resulting ConvNeXt block (including the learnable per-channel
layer scale $\boldsymbol{\gamma}$ described below).

![The ResNet-50 bottleneck block and the ConvNeXt block that the roadmap turns it into. Three normalizations and three activations become one of each; the compress-process-expand bottleneck becomes an inverted bottleneck led by a $7 \times 7$ depthwise convolution, and a learnable per-channel layer scale $\boldsymbol{\gamma}$ multiplies the branch before the addition.](img/arch-resnet-vs-convnext-block.svg)

<a id="fig_resnet_vs_convnext_block" name="fig_resnet_vs_convnext_block"></a>

Finally, whereas ResNet downsamples inside the opening block of each stage
with a stride-2 convolution, Swin inserts dedicated patch-merging layers
between stages. Adopting separate downsampling layers (a layer normalization
followed by a $2 \times 2$ stride-2 convolution between stages, plus
normalizations after the stem and before the linear head to stabilize
training) completes the roadmap at 82.0%. [Figure: ConvNeXt-T](#fig_convnext) shows the
assembled ConvNeXt-T backbone, stacking $(3, 3, 9, 3)$ blocks of widths
$(96, 192, 384, 768)$ in the classic stem--body--head layout
([GoogLeNet: Multi-Branch Blocks](#sec_googlenet)).

![ConvNeXt-T. A patchify stem replaces convolution-plus-pooling; stages of 3, 3, 9, and 3 blocks are joined by separate LN plus $2 \times 2$ stride-2 downsampling layers; there is no pooling anywhere in the body.](img/arch-convnext.svg)

<a id="fig_convnext" name="fig_convnext"></a>

At matched compute, ConvNeXt-T surpasses Swin-T without a single attention
layer. The takeaway is not that convolutions are inherently superior to
attention, but that the 2021 accuracy gap came from training recipes and
architectural design hygiene rather than attention alone—under matched tuning,
both paradigms scale comparably.

### Implementation <a id="implementation" name="implementation"></a>

Because the modernization roadmap stripped away more layers than it added, the
ConvNeXt block is remarkably clean to implement.

#### The ConvNeXt Block <a id="the-convnext-block" name="the-convnext-block"></a>

Each block applies a $7 \times 7$ depthwise convolution, per-position layer
normalization, a $1 \times 1$ expansion ($c \to 4c$), GELU, and a $1 \times 1$
projection ($4c \to c$), then adds the residual input. Two training
stabilizers from the paper accompany the block. *Layer scale*
(Touvron, 2021) multiplies the residual branch by a learnable
per-channel vector $\boldsymbol{\gamma}$ initialized to $10^{-6}$ (distinct
from batch-norm scale), ensuring every block starts nearly as the identity so
deep optimization begins smoothly. It does for a layer-normalized block what
starting the last batch-norm scale of a residual branch at zero does for a
ResNet ([Residual Blocks](#subsec_residual-blks)). *Stochastic depth* randomly drops entire
residual branches during training via `d2l.drop_path`
([Section 7.6](#sec_training_recipes)).

Because layer normalization operates across the channel vector at each spatial
location, in a channels-last tensor `(batch, height, width, channels)` it is
standard `LayerNorm` over the final axis, and the two $1 \times 1$
convolutions are ordinary linear layers over that same axis. Following
Liu (2022), we initialize all convolutional and linear weights
from $\mathcal{N}(0, 0.02^2)$ with zero biases.

Images are stored channels-first, so `LayerNorm2d` permutes to channels-last
for the normalization and back, and the block does the same around its two
linear layers.

<a id="convnext-block" name="convnext-block"></a>

```python
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel axis of an NCHW tensor."""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__(num_channels, eps=eps)

    def forward(self, X):
        return super().forward(X.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtBlock(nn.Module):
    """Depthwise 7x7, norm, 1x1 expand, GELU, 1x1 project, scaled residual."""
    def __init__(self, dim, drop_prob=0.0, layer_scale=1e-6,
                 norm=LayerNorm2d):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3,
                                groups=dim)
        self.norm = norm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1 conv in channels-last
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))
        self.drop_prob = drop_prob

    def forward(self, X):
        Y = self.norm(self.dwconv(X)).permute(0, 2, 3, 1)  # to channels-last
        Y = self.pwconv2(F.gelu(self.pwconv1(Y)))
        Y = (self.gamma * Y).permute(0, 3, 1, 2)  # back to channels-first
        return X + d2l.drop_path(Y, self.drop_prob, self.training)
```

#### The Full Network <a id="the-full-network" name="the-full-network"></a>

As in VGG ([VGG: Blocks as the Unit of Design](#sec_vgg)), the complete architecture iterates over a tuple
of `(depth, channels)` stage specifications, opening with the patchify stem
plus layer normalization and inserting dedicated downsampling layers between
stages with no spatial pooling anywhere in the body. Stochastic-depth drop
probabilities ramp linearly from 0 in the first block to `drop_path_max` in
the last. For Fashion-MNIST we adopt the compact *ConvNeXt-atto* profile, with widths
$(40, 80, 160, 320)$ and stage depths $(2, 2, 6, 2)$, keeping the third stage
deepest just like ConvNeXt-T. Exposing `norm` as an argument and `stem` as a
method makes swapping them trivial in our ablation below.

<a id="convnext-model" name="convnext-model"></a>

```python
class ConvNeXt(d2l.Classifier):
    def __init__(self, arch=((2, 40), (2, 80), (6, 160), (2, 320)),
                 lr=2e-3, num_classes=10, drop_path_max=0.1,
                 norm=LayerNorm2d):
        super().__init__()
        self.save_hyperparameters()
        depths = [d for d, c in arch]
        rates = torch.linspace(0, drop_path_max, sum(depths)).tolist()
        layers = self.stem(arch[0][1], norm)
        c_prev, b = arch[0][1], 0
        for i, (depth, c) in enumerate(arch):
            if i > 0:  # Separate downsampling layer between stages
                layers += [norm(c_prev),
                           nn.Conv2d(c_prev, c, kernel_size=2, stride=2)]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(c, rates[b], norm=norm))
                b += 1
            c_prev = c
        layers += [nn.AdaptiveAvgPool2d((1, 1)), norm(c_prev), nn.Flatten(),
                   nn.Linear(c_prev, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(self.weight_init)

    def stem(self, c, norm):  # Patchify: a 4x4 convolution with stride 4
        return [nn.Conv2d(1, c, kernel_size=4, stride=4), norm(c)]

    def weight_init(self, module):
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
```

On $64 \times 64$ Fashion-MNIST inputs, the patchify stem produces a
$16 \times 16$ grid, and the three downsampling layers step resolution down to
$8 \times 8$, $4 \times 4$, and $2 \times 2$ before global average pooling.
Let us check the output shape and count trainable parameters.

<a id="convnext-params" name="convnext-params"></a>

```python
model = ConvNeXt()
assert model(torch.randn(1, 1, 64, 64)).shape == (1, 10)
d2l.num_params(model)
```

Our ConvNeXt-atto model contains exactly 3,376,450 parameters—roughly a third
of ResNet-18's 11.2 million ([Section 7.4](#sec_resnet)). Because any misconfigured
width or kernel size immediately shifts this exact number, matching the
parameter count is a reliable sanity check for any reimplementation.

### A Small Roadmap on Fashion-MNIST <a id="a-small-roadmap-on-fashion-mnist" name="a-small-roadmap-on-fashion-mnist"></a>

Every choice in [Table: The ConvNeXt modernization roadmap (Liu, 2022)](#tab_convnext_roadmap) was validated on 1.3 million
$224 \times 224$ ImageNet photos. Do those same architectural decisions carry
over to small $64 \times 64$ grayscale garments? To find out, we run a compact
cumulative roadmap of our own: starting from a parameter-matched control, a
ResNet-18 narrowed from base width 64 to 35 channels (3.35M parameters), we
apply ConvNeXt's modifications in three cumulative steps. Every model trains
for 20 epochs on full Fashion-MNIST under the compact modern recipe from
[Section 7.6](#sec_training_recipes) (AdamW with decoupled weight decay, 10% linear
warmup plus cosine decay, label smoothing, and Mixup; [Chapter 9](15_chapter_optimization.md#chap_optimization)
covers AdamW in detail). To isolate architecture cleanly, we set ConvNeXt's
stochastic-depth rate to 0 so both families share identical regularization.

Packaging the training procedure as a `ModernRecipe` mixin lets every model in
the roadmap inherit the exact same optimizer, schedule, and mixed training
step while keeping validation loss as plain cross-entropy.

<a id="convnext-recipe" name="convnext-recipe"></a>

```python
class ModernRecipe:
    """AdamW, linear warmup then cosine decay, label smoothing, Mixup."""
    def configure_optimizers(self):
        optim = torch.optim.AdamW(self.parameters(), lr=self.lr,
                                  weight_decay=0.05)
        warmup = self.num_steps // 10
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
        return optim, schedule  # The Trainer steps it after every minibatch

    def training_step(self, batch):
        X, y_a, y_b, lam = d2l.mixup(*batch, alpha=0.2)
        Y_hat = self(X)
        loss = lambda y: F.cross_entropy(Y_hat, y, label_smoothing=0.1)
        return lam * loss(y_a) + (1 - lam) * loss(y_b)

class ModernConvNeXt(ModernRecipe, ConvNeXt):
    def __init__(self, num_steps, lr=2e-3, norm=LayerNorm2d):
        super().__init__(lr=lr, drop_path_max=0.0, norm=norm)
        self.num_steps = num_steps
```

Our baseline `CompactResNet18` stacks `d2l.Residual` blocks
([Section 7.4](#sec_resnet)) across widths 35, 70, 140, and 280 behind ResNet's
standard $7 \times 7$ stride-2 stem and max-pooling.

<a id="convnext-recipe-2" name="convnext-recipe-2"></a>

```python
class CompactResNet18(ModernRecipe, d2l.Classifier):
    """ResNet-18 with base width 35 instead of 64, trained by the recipe."""
    def __init__(self, num_steps, lr=2e-3, num_classes=10, base=35):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.LazyConv2d(base, kernel_size=7, stride=2, padding=3,
                                bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU(),
                  nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]
        for i, c in enumerate((base, 2 * base, 4 * base, 8 * base)):
            for j in range(2):
                down = i > 0 and j == 0
                layers.append(d2l.Residual(c, use_1x1conv=down,
                                           strides=2 if down else 1))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Conv2d, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
```

We bundle the paper's changes into three clean steps by architectural region:
(1) replace ResNet's blocks and stages with ConvNeXt's $7 \times 7$ inverted
bottlenecks, $(2, 2, 6, 2)$ stage ratio, single GELU/norm, layer scale, and
separate downsampling while keeping ResNet's stem and batch normalization
(covering eight rows of [Table: The ConvNeXt modernization roadmap (Liu, 2022)](#tab_convnext_roadmap)); (2) swap batch
normalization for layer normalization; and (3) replace ResNet's stem with the
$4 \times 4$ patchify stem to arrive at full ConvNeXt. (Although the original
paper swapped the stem earlier, the final architecture is order-independent,
even if individual step attributions can vary slightly.) Overriding `stem` in
`ResNetStemConvNeXt` and toggling `norm` implements all four models cleanly.

<a id="convnext-roadmap-1" name="convnext-roadmap-1"></a>

```python
class ResNetStemConvNeXt(ModernConvNeXt):
    """ConvNeXt with the stem of ResNet-18 instead of the patchify stem."""
    def stem(self, c, norm):  # 7x7 convolution with stride 2, max-pooling
        return [nn.Conv2d(1, c, kernel_size=7, stride=2, padding=3), norm(c),
                nn.ReLU(), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]

roadmap = {'compact ResNet-18': CompactResNet18,
           'ConvNeXt blocks and stages, BN': (
               lambda num_steps: ResNetStemConvNeXt(num_steps,
                                                    norm=nn.BatchNorm2d)),
           '+ BN -> LN': ResNetStemConvNeXt,
           '+ patchify stem = ConvNeXt': ModernConvNeXt}
```

Let us train all four models in sequence and record their parameter counts and
final validation accuracies.

<a id="convnext-train" name="convnext-train"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(64, 64))
num_steps = 20 * len(data.train_dataloader())
results = {}
for name, make_model in roadmap.items():
    model = make_model(num_steps)
    trainer = d2l.Trainer(max_epochs=20, num_gpus=1)
    trainer.board.display = False  # Four runs; we tabulate the results
    trainer.fit(model, data)
    results[name] = (d2l.num_params(model), trainer.history['val_acc'][-1])
```

We now iterate through `results` to display the parameter count and 20-epoch
validation accuracy for each step along the `roadmap`.

<a id="convnext-eval" name="convnext-eval"></a>

```python
for name, (params, accuracy) in results.items():
    print(f'{name:34s} {params:>9,} parameters, '
          f'validation accuracy {accuracy:.3f}')
```

Our roadmap on Fashion-MNIST beside the paper's. The last column is the validation accuracy after 20 epochs of the modern recipe at $64 \times 64$, rounded to the stability of repeated runs; the paper's column adds up the ImageNet top-1 gains of the rows of [Table: The ConvNeXt modernization roadmap (Liu, 2022)](#tab_convnext_roadmap) that each step covers.

<a id="tab_convnext_local" name="tab_convnext_local"></a>

| Step | Rows of the paper | Gain on ImageNet | Parameters | Validation accuracy |
|:--|:--|--:|--:|--:|
| Compact ResNet-18 | (ResNet-50 with the modern recipe) | | 3.35M | ≈ 94% |
| ConvNeXt blocks and stages, BN | stage ratio to fewer normalizations, separate downsampling | +3.0 | 3.38M | ≈ 94% |
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94% |
| Patchify stem (our ConvNeXt) | patchify stem | +0.1 | 3.38M | ≈ 92% |

The results in [Table: Our roadmap on Fashion-MNIST beside the paper's](#tab_convnext_local) pinpoint what transfers to $64 \times 64$ Fashion-MNIST and what does not. Keeping ResNet's overlapping stem, ConvNeXt's modernized blocks, stage ratio, and layer normalization tie with our parameter-matched `CompactResNet18` (~94%, within ~43--46M multiply-adds per image). The entire ~2-point drop to ~92% comes from the single step that was neutral on $224 \times 224$ ImageNet: the non-overlapping $4 \times 4$ stride-4 patchify stem, which jumps straight to a coarse $16 \times 16$ grid in one linear projection. Architectural choices tuned at ImageNet resolution do not transfer blindly to low-resolution domains, and a cumulative ablation immediately identifies which component to adapt.

### Limits and Open Problems <a id="limits-and-open-problems" name="limits-and-open-problems"></a>

While ConvNeXt showed that pure convnets match hierarchical Vision Transformers in supervised classification under matched recipes, two active frontiers remain:

1. **Masked self-supervised pretraining:** Dropping random image patches as in masked autoencoders (He, 2022) is natural for a sequence of patch tokens, whereas dense sliding convolutions bleed across masked holes. *ConvNeXt V2* (Woo, 2023) bridges this gap with sparse convolutions and Global Response Normalization (Exercise [Global Response Normalization (ConvNeXt V2)](#ex_convnext-global-response-normalization)).
2. **Global context:** Even a $7 \times 7$ depthwise filter is local, leaving open how ultra-large depthwise kernels (Ding, 2022), deformable convolutions, and hybrid conv--attention stacks compare at frontier scale.

### Summary <a id="summary-7" name="summary-7"></a>

Starting from a standard ResNet-50, ConvNeXt applied Swin-inspired upgrades one at a time: a 300-epoch modern recipe (+2.7 points), a $1{:}1{:}3{:}1$ stage ratio, a $4 \times 4$ stride-4 patchify stem, a $7 \times 7$ depthwise convolution leading a $4\times$ inverted bottleneck, a single GELU and LayerNorm per block, layer scale, and separate $2 \times 2$ stride-2 downsampling layers. Together these changes reach 82.0% on ImageNet without attention. On $64 \times 64$ Fashion-MNIST, ConvNeXt's body and LayerNorm match a parameter-matched ResNet-18 (~94%), while the coarse $4 \times 4$ patchify stem costs ~2 points.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. **Arithmetic of the depthwise move and kernel enlargement.** In [Table: The ConvNeXt modernization roadmap (Liu, 2022)](#tab_convnext_roadmap), just before the "Large kernels" row, each block expands $c \to 4c$ with a $1 \times 1$ convolution, filters the $4c$ channels with a $3 \times 3$ depthwise convolution, and projects $4c \to c$ with a second $1 \times 1$ convolution. The "Large kernels" step first moves the depthwise convolution to the *front* of the block (where it acts on $c$ channels instead of $4c$) and then enlarges its kernel to $7 \times 7$.
    1. Count the multiply-adds per spatial pixel of the depthwise layer before the move ($3 \times 3$ on $4c$), after the move ($3 \times 3$ on $c$), and after enlarging to $7 \times 7$ on $c$. Compare the net change against what enlarging to $7 \times 7$ *in place* on $4c$ channels would have cost.
    1. What fraction of the full `ConvNeXtBlock`'s multiply-adds per pixel ($49c + 8c^2$) does the $7 \times 7$ depthwise convolution account for at $c = 96$ and at $c = 384$?

1. **Where the parameters live in ConvNeXt.**
    1. For the `ConvNeXt` model of this section ($3{,}376{,}450$ parameters), compute the exact fraction of parameters in (i) the $7 \times 7$ depthwise convolutions, (ii) the $1 \times 1$ expansion and projection layers, (iii) the normalization and layer-scale vectors inside the blocks, (iv) the downsampling layers, and (v) the stem and head.
    1. Express the parameter count of a `ConvNeXtBlock` and a two-layer `Residual` block ([Section 7.4](#sec_resnet), without a $1 \times 1$ shortcut) as functions of width $c$. By what asymptotic factor is `ConvNeXtBlock` more parameter-efficient for large $c$, and which design choice accounts for that factor?

1. [code] **Layer scale versus stochastic depth.** Under the roadmap recipe of [Table: Our roadmap on Fashion-MNIST beside the paper's](#tab_convnext_local), train `ConvNeXt` with layer-scale initialization $\gamma_0 = 10^{-6}$ (default), with $\gamma_0 = 1$, and with layer scale removed altogether, and compare their training curves. Both layer scale at $10^{-6}$ and stochastic depth ([Section 7.6](#sec_training_recipes)) make a deep network effectively shallower at the start of training: contrast how each mechanism works, when during training it is active, and whether it alters the evaluation-time network.

1. <a id="ex_convnext-global-response-normalization" name="ex_convnext-global-response-normalization"></a>[code] **Global Response Normalization (ConvNeXt V2).** ConvNeXt V2 (Woo, 2023) removes layer scale and inserts Global Response Normalization (GRN) right after the GELU inside each block. For a feature map $\mathbf{X}$ with $C$ channels, let $g_c = \\|\mathbf{X}_c\\|_2$ be the spatial $\ell_2$ norm of channel $c$ and $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$. GRN rescales each channel by its relative response with a learnable affine transform and residual:
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   where $\epsilon = 10^{-6}$ and $\boldsymbol{\gamma}, \boldsymbol{\beta}$ are initialized to zero so GRN begins as the identity. Implement GRN in a few lines of code, insert it into `ConvNeXtBlock` in place of layer scale, and compare validation accuracy under the roadmap recipe of [Table: Our roadmap on Fashion-MNIST beside the paper's](#tab_convnext_local).

1. [code] **Depthwise kernel size sweep.** ● Under the recipe of [Table: Our roadmap on Fashion-MNIST beside the paper's](#tab_convnext_local), train `ConvNeXt` with $3 \times 3$, $7 \times 7$, and $11 \times 11$ depthwise kernels (padding 1, 3, and 5) and compare parameter counts, multiply-adds, wall-clock time per epoch, and validation accuracy. Why does the wall-clock time per epoch grow much faster from $7 \times 7$ to $11 \times 11$ than the total multiply-add count would suggest?

1. [code] **2×2 architecture-by-recipe ablation.** ● The first and last rows of [Table: Our roadmap on Fashion-MNIST beside the paper's](#tab_convnext_local) compare `CompactResNet18` and `ModernConvNeXt` under the modern AdamW/Mixup/smoothing recipe. Complete the $2 \times 2$ ablation square by training both architectures under Recipe A of [Section 7.6](#sec_training_recipes) (momentum SGD, step decay, no Mixup or label smoothing, retuning the peak learning rate). Does the modern training recipe boost both architectures equally?

[Discussions](https://d2l.discourse.group/t/36762)

## Convolutional Network Design Spaces <a id="sec_cnn-design" name="sec_cnn-design"></a>

Most of the networks we built in this chapter were designed by hand, fixing a
small set of structural hyperparameters at every stage: how many blocks to
stack, how many channels each stage emits, and which block topology to use.
Where do those numbers come from, and are there general principles governing
them? Looking back across our models offers surprisingly little guidance:
ResNet-18 uses $(2, 2, 2, 2)$ blocks per stage, ResNet-50 uses $(3, 4, 6, 3)$,
and ConvNeXt-T uses $(3, 3, 9, 3)$—borrowed from Swin and validated once.
Worse, these parameters interact tightly: under a fixed compute budget, making
a stage deeper forces it to be narrower, and grouped convolutions free up
compute for wider channels. Exhaustive search is out of the question: with
four numbers per stage across four stages, even two choices per number yield
$2^{16} = 65{,}536$ distinct networks, each requiring its own training run.
And even if brute force unearthed one winning network, a single point estimate
cannot reveal *which* design choices mattered or how to adapt them to a new
compute budget or building block.

*Neural architecture search* (NAS) (Zoph, 2016; Liu, 2018), which
produced EfficientNet ([Section 7.5](#sec_efficient_cnns)), automates single-model
selection, yet like manual engineering it returns one point solution rather
than reusable scientific rules. Radosavovic et al. (2020)
took a fundamentally different path: comparing entire *design spaces*—that is,
populations of networks generated by a shared template and a small set of
constraints. By sampling networks from a design space, training them briefly,
and checking whether a proposed constraint improves the *error distribution*
of the entire population, they distilled simple, generalizable design rules
that define the *RegNet* family. Below we implement their AnyNet template,
walk through their ImageNet population evidence (500 models per space), test
their strongest rule ourselves on two small Fashion-MNIST populations, and
train a compact RegNet head to head against ResNet-18.

<a id="cnn-design-designing-convolutional-network-architectures" name="cnn-design-designing-convolutional-network-architectures"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The AnyNet Design Space <a id="subsec_the-anynet-design-space" name="subsec_the-anynet-design-space"></a>

Across this chapter, modern convnets converged on the three-part
stem--body--head template introduced in [GoogLeNet: Multi-Branch Blocks](#sec_googlenet). The *stem*
processes raw pixels with one or a few convolutions and usually downsamples
immediately; the *body* performs the bulk of the computation through a
sequence of *stages*, each repeating a uniform *block* at a fixed resolution
while halving spatial dimensions and widening channels at every stage
boundary; and the *head* maps the final feature tensor to class logits via
global average pooling and a linear layer. ResNet's four stages emit features
at $1/4$, $1/8$, $1/16$, and $1/32$ of the input resolution—a multi-scale
pyramid that endured all the way to ConvNeXt largely because downstream object
detectors and segmentation heads tap all four scales simultaneously
([Multiscale Object Detection](28_chapter_computer-vision.md#sec_multiscale-object-detection)).

#### Stage Parameters of Hand-Designed Networks <a id="stage-parameters-of-hand-designed-networks" name="stage-parameters-of-hand-designed-networks"></a>

[Table: Stage depths and widths of four hand-designed networks (ImageNet…](#tab_hand_designed_stages) compares four landmark architectures from
this chapter side by side. Notice that while channel widths cleanly double
from stage to stage in every row, stage depths follow no obvious rule.

Stage depths and widths of four hand-designed networks (ImageNet versions).

<a id="tab_hand_designed_stages" name="tab_hand_designed_stages"></a>

| Network | Blocks per stage | Output channels per stage | Block |
|:--|:--|:--|:--|
| ResNet-18 ([Section 7.4](#sec_resnet)) | 2, 2, 2, 2 | 64, 128, 256, 512 | two $3 \times 3$ convolutions |
| ResNet-50 (He et al., 2016) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | $1 \times 1$, $3 \times 3$, $1 \times 1$ bottleneck |
| ResNeXt-50 ([ResNeXt](#subsec_resnext)) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | bottleneck with 32 groups |
| ConvNeXt-T ([Section 7.7](#sec_convnext)) | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ depthwise, inverted bottleneck |

The *AnyNet* design space of Radosavovic et al. (2020)
locks in this macro template while leaving stage hyperparameters free
([Figure: The AnyNet design space: a stem, a body of four stages, and a head](#fig_anynet_full)). Its stem is a single stride-2 $3 \times 3$
convolution emitting $c_0 = 32$ channels, followed by batch normalization and
ReLU (reading RGB images on ImageNet and a single grayscale channel on
Fashion-MNIST). Its body comprises four stages, where stage $i$ stacks $d_i$
ResNeXt blocks ([Figure: The ResNeXt block: a grouped $3 \times 3$ convolution with…](#fig_resnext_block)): a $1 \times 1$ convolution
projects $c_i$ channels to $c_i / b_i$, a grouped $3 \times 3$ convolution
processes groups of $g_i$ channels, and a second $1 \times 1$ convolution
restores $c_i$ channels, with batch normalization after every convolution and
a residual shortcut. (Note the paper's notation: $b_i$ is the *bottleneck
ratio*, so the bottleneck width that [ResNeXt](#subsec_resnext) denoted $b$ is
$c_i / b_i$ here.) The opening block of each stage halves spatial resolution
with stride 2 and projects the shortcut via a stride-2 $1 \times 1$
convolution. Global average pooling and a linear classifier form the head.

![The AnyNet design space: a stem, a body of four stages, and a head. Stage $\mathit{i}$ repeats a ResNeXt block $\mathit{d_i}$ times; the first block of each stage halves the resolution. The annotations give the number of channels and the resolution after each part for an $\mathit{r} \times \mathit{r}$ input; the head outputs $\mathit{n}$ class scores. The free choices per stage are the depth $\mathit{d_i}$, the width $\mathit{c_i}$, the group width $\mathit{g_i}$, and the bottleneck ratio $\mathit{b_i}$.](img/arch-anynet.svg)

<a id="fig_anynet_full" name="fig_anynet_full"></a>

Each stage therefore exposes four degrees of freedom: depth $d_i$, output
width $c_i$, bottleneck ratio $b_i \geq 1$, and *group width* $g_i$ (the
number of channels per group; do not confuse this with the *group
count* $g$ in [ResNeXt](#subsec_resnext), which remains the meaning of the
`groups` argument in `d2l.ResNeXtBlock`). Across four stages, these 16 free
numbers (sampling depths up to 16, widths up to 1024 in steps of 8, bottleneck
ratios in $\\{1, 2, 4\\}$, and power-of-two group widths up to 32) span roughly
$(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ candidate
architectures: impossible to enumerate, yet trivial to sample randomly. On
$224 \times 224$ ImageNet inputs, the stem and four stages perform five
spatial halvings, ending at $224 / 2^5 = 7 \times 7$.

#### Implementing AnyNet <a id="implementing-anynet" name="implementing-anynet"></a>

To explore this space in code, we build a general `AnyNet` constructor driven
by stage tuples, starting with its three-layer stem.

<a id="cnn-design-the-anynet-design-space-1" name="cnn-design-the-anynet-design-space-1"></a>

```python
class AnyNet(d2l.Classifier):
    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=3, stride=2, padding=1,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU())
```

Each stage stacks `depth` instances of `d2l.ResNeXtBlock`
([ResNeXt](#subsec_resnext)) parameterized by output width $c_i$, number of
groups, and `bot_mul` $= 1/b_i$ (so group width equals $(c_i/b_i)/\text{groups}$),
with stride 2 applied only to the opening block.

<a id="cnn-design-the-anynet-design-space-2" name="cnn-design-the-anynet-design-space-2"></a>

```python
@d2l.add_to_class(AnyNet)
def stage(self, depth, num_channels, groups, bot_mul):
    blk = []
    for i in range(depth):
        if i == 0:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul,
                use_1x1conv=True, strides=2))
        else:
            blk.append(d2l.ResNeXtBlock(num_channels, groups, bot_mul))
    return nn.Sequential(*blk)
```

Assembling the stem, one stage per `(depth, num_channels, groups, bot_mul)`
entry in `arch`, and the global-pooling head completes `AnyNet`. As in
[Section 7.4](#sec_resnet), all convolutional and linear weights use He
initialization ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)), and convolutions omit biases before
batch normalization.

<a id="cnn-design-the-anynet-design-space-3" name="cnn-design-the-anynet-design-space-3"></a>

```python
@d2l.add_to_class(AnyNet)
def __init__(self, arch, stem_channels, lr=0.1, num_classes=10):
    super(AnyNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem(stem_channels))
    for i, s in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*s))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))

@d2l.add_to_class(AnyNet)
def weight_init(self, module):
    # The Trainer calls this after the first minibatch fixed the shapes
    if type(module) in (nn.Linear, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

Because every sampled model in a design space must be judged under the exact
same training protocol, we attach the optimizer directly to `AnyNet`—matching
the protocol used by Radosavovic et al. (2020) (and
Recipe A in [Section 7.6](#sec_training_recipes)): SGD with momentum 0.9
([Section 7.5](#sec_efficient_cnns), [Chapter 9](15_chapter_optimization.md#chap_optimization)), coupled weight
decay ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)), and our chapter-wide `d2l.cosine_warmup`
schedule ([Section 7.1](#sec_alexnet), warming up over the first 10% of `num_steps`
to `lr` and decaying along a half-cosine to zero). Whereas the paper sets
weight decay to $5 \times 10^{-5}$ for 100 ImageNet epochs, for our shorter
Fashion-MNIST runs we use $10^{-3}$, which tuned best for `RegNetX32`
([RegNet](#subsec_regnet)) while performing equally well for `ResNet18`.

<a id="cnn-design-training-1" name="cnn-design-training-1"></a>

```python
@d2l.add_to_class(AnyNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9,
                            weight_decay=1e-3)  # Decay added to the gradient
    warmup = self.num_steps // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda t: d2l.cosine_warmup(t, self.num_steps, warmup))
    return optim, schedule  # The Trainer steps it after every minibatch
```

### Comparing Design Spaces <a id="subsec_design_space_distributions" name="subsec_design_space_distributions"></a>

How can we compare two massive design spaces without ever finding the single
best architecture in either? Radosavovic (2019) rely on four
working assumptions so that a modestly sized sample of briefly trained models
can faithfully represent an entire space:

1. **Good principles are abundant.** Many networks satisfying sound design
   rules perform well (there are many good needles in the haystack), so
   optimizing a *distribution* over architectures is meaningful.
1. **Short-run ranking transfers.** Validation accuracy after a brief training
   run correlates well with final converged accuracy (enabling 10-epoch
   ImageNet runs in the paper and 1-epoch Fashion-MNIST runs below).
1. **Small-scale findings extrapolate.** Rules discovered at low compute
   budgets continue to hold when scaled up to large models (verified at scale
   at the end).
1. **Design factors roughly decouple.** Individual structural constraints can
   be evaluated sequentially without severe hidden interactions.

None of these four assumptions is guaranteed a priori (the second and third are
especially strong), and the exercises below test them directly at small scale.

Accepting these assumptions, we draw $n$ random networks from a space, train
each briefly, and record their validation errors $e_1, \ldots, e_n$. The
*empirical cumulative distribution function* (CDF) gives, at every error
threshold $e$, the fraction of sampled models achieving error at most $e$:

$$\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \leq e).$$

<p align="right">(7.8.1)</p>

<a id="eq_edf" name="eq_edf"></a>

The higher and farther left a CDF curve rises, the richer the space is in
accurate networks. When one space's CDF lies uniformly above another's, a
randomly drawn model from the first space beats any error threshold with
higher probability—even if the single best model in both spaces happens to
coincide.

Using this lens, Radosavovic et al. (2020) sampled 500
networks per space at ~400 million multiply-adds (400 MFLOPs), trained each
for 10 ImageNet epochs, and plotted the resulting CDFs in
[Figure: Error CDFs of design spaces, reproduced from Radosavovic et al](#fig_regnet-fig), tightening the unconstrained AnyNetX$_A$ space one
rule at a time. Sharing a single bottleneck ratio $b$ across all four stages
(AnyNetX$_B$) and then sharing a single group width $g$ (AnyNetX$_C$) leaves
the error distribution untouched (mean error ~49%)—a major win in its own
right, eliminating 6 of the 16 free hyperparameters without accuracy loss. The dramatic
breakthrough comes from constraining *stage widths*: requiring nondecreasing
widths ($c_{i+1} \geq c_i$) slashes mean population error by six full points
to ~43%, whereas constant or shrinking widths degrade mean error to 56% and
63%. Requiring nondecreasing depths ($d_{i+1} \geq d_i$) trims another half
point while constant or shrinking depths fall behind.

![Error CDFs of design spaces, reproduced from Radosavovic et al. (2020): 500 networks sampled from each space, each trained for 10 epochs on ImageNet at about 400 million multiply-adds. Legends give the minimum and mean top-1 error in percent; $w_i$ is the paper's symbol for the width $c_i$. Top: one bottleneck ratio for all stages (AnyNetX$_B$) against none (AnyNetX$_A$), then one group width as well (AnyNetX$_C$). Bottom: widths that increase, stay equal, or decrease across stages; then depths that do the same in the space with increasing widths (AnyNetX$_D$).](img/regnet-fig.png)

<a id="fig_regnet-fig" name="fig_regnet-fig"></a>

Because empirical rules depend on the dataset, compute budget, and block type,
it is instructive to apply the exact same population methodology to
Fashion-MNIST for the single strongest rule: growing versus shrinking widths.
We define two two-stage spaces using a 32-channel stem and ResNeXt blocks
($b = 1$, group width 16), drawing stage depths $d_i \in \\{1, \ldots, 8\\}$ and
widths $c_i \in \\{16, 32, \ldots, 256\\}$ subject to $c_1 \lt  c_2$ in one space
and $c_1 \gt  c_2$ in the other. Just as in the paper, we match compute budgets
by tallying multiply-adds across the stem, every block, and all projection
shortcuts ([Section 7.1](#sec_alexnet)).

<a id="cnn-design-comparing-design-spaces-1" name="cnn-design-comparing-design-spaces-1"></a>

```python
def mult_adds(arch, r, stem_channels=32, group_width=16, num_classes=10):
    """Multiply-adds of an AnyNet with k = 1 for one r x r image; arch holds
    (depth, width) for each stage."""
    r //= 2  # The stem halves the resolution
    total, c_in = r * r * 9 * stem_channels, stem_channels  # Grayscale input
    for d, c in arch:
        total += r * r * c_in * c  # First 1 x 1 convolution, before the stride
        r //= 2
        total += r * r * c_in * c  # 1 x 1 convolution of the shortcut
        total += r * r * c * c * (2 * d - 1)  # The other 1 x 1 convolutions
        total += r * r * 9 * group_width * c * d  # Grouped 3 x 3 convolutions
        c_in = c
    return total + c_in * num_classes  # Linear head
```

To draw a candidate model, we sample two depths and two distinct widths, sort
the widths according to the space's constraint, and accept the draw only if
its multiply-adds fall within 20% of our 112M budget per $96 \times 96$ image
(matching the `RegNetX32` model we train in [RegNet](#subsec_regnet)).

<a id="cnn-design-comparing-design-spaces-2" name="cnn-design-comparing-design-spaces-2"></a>

```python
def sample_arch(rng, increasing, r=96, budget=112e6):
    """Depths and widths of two stages at about `budget` multiply-adds."""
    while True:
        depths = rng.integers(1, 9, size=2).tolist()
        widths = sorted(rng.choice(np.arange(16, 257, 16), 2, replace=False)
                        .tolist(), reverse=not increasing)
        arch = tuple(zip(depths, widths))
        if abs(mult_adds(arch, r) / budget - 1) <= 0.2:
            return arch

rng = np.random.default_rng()
for increasing in (True, False):
    arch = sample_arch(rng, increasing)
    print(arch, f'{mult_adds(arch, 96) / 1e6:.0f} million multiply-adds')
```

At matched compute, models with decreasing widths spend their channels on
high-resolution early maps and narrow down at the top. Below we train each
sampled architecture for one epoch (one-tenth of our full runs in
[RegNet](#subsec_regnet)) using `AnyNet`'s optimizer and record its validation
error.

<a id="cnn-design-comparing-design-spaces-3" name="cnn-design-comparing-design-spaces-3"></a>

```python
def population_errors(rng, increasing, data, n, num_epochs=1):
    """Validation errors of n networks sampled from one design space."""
    errors = []
    for _ in range(n):
        arch = sample_arch(rng, increasing)
        model = AnyNet(tuple((d, c, c // 16, 1) for d, c in arch), 32)
        model.num_steps = num_epochs * len(data.train_dataloader())
        trainer = d2l.Trainer(max_epochs=num_epochs, num_gpus=1)
        trainer.board.display = False  # We plot the errors ourselves
        trainer.fit(model, data)
        errors.append(1 - float(trainer.history['val_acc'][-1]))
    return np.array(errors)
```

We draw and train 12 models per space (24 single-epoch runs in all).

<a id="cnn-design-comparing-design-spaces-4" name="cnn-design-comparing-design-spaces-4"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
spaces = {'increasing widths': True, 'decreasing widths': False}
errors = {name: population_errors(rng, increasing, data, 12)
          for name, increasing in spaces.items()}
```

Plotting the empirical CDF [Eq. 7.8.1](#eq_edf) produces a step function jumping by
$1/n$ at each sorted validation error.

<a id="cnn-design-comparing-design-spaces-5" name="cnn-design-comparing-design-spaces-5"></a>

```python
def ecdf(e):
    """Corners of the step function of the empirical CDF of e."""
    e = np.sort(e)
    return np.repeat(e, 2), np.repeat(np.arange(len(e) + 1) / len(e), 2)[1:-1]

X, Y = zip(*(ecdf(e) for e in errors.values()))
d2l.plot(list(X), list(Y), xlabel='validation error',
         ylabel='fraction of networks', legend=list(errors),
         legend_loc='outside', figsize=(5, 2.5))
for name, e in errors.items():
    print(f'{name}: mean error {e.mean():.3f}, minimum {e.min():.3f}')
```

Here, the two CDFs largely overlap: across repeated draws, mean errors hover
near 12% and differ by less than a single percentage point (usually nudging in
favor of increasing widths), while the best models in both spaces land around
11%. A constraint worth twenty full points of mean error on ImageNet shrinks
to under a point on Fashion-MNIST—too small for 12 samples per space to
separate cleanly. That is a sobering yet illuminating finding: on an easy
ten-class dataset where almost any reasonable convnet hits ~88% in a single
epoch, architectural constraints have little room to separate populations.
Design rules are never universal laws; their magnitude depends directly on the
complexity of the task they were discovered on.

### RegNet <a id="subsec_regnet" name="subsec_regnet"></a>

#### Design Principles <a id="design-principles" name="design-principles"></a>

Combining the surviving constraints from ImageNet defines the compact
AnyNetX$_E$ design space:

* a single shared bottleneck ratio $b$ across all stages;
* a single shared group width $g$ across all stages;
* nondecreasing stage widths, $c_{i} \leq c_{i+1}$;
* nondecreasing stage depths, $d_{i} \leq d_{i+1}$.

Inspecting the top-performing networks inside AnyNetX$_E$ reveals one further
striking pattern. Indexing blocks sequentially as $j = 0, 1, \ldots$ from
bottom to top, optimal block widths follow a simple linear ramp,

$$u_j = u_0 + a j,$$

parameterized by an initial width $u_0$ and slope $a \gt  0$. Because every block
inside a stage shares one width, RegNet quantizes each $u_j$ onto a geometric
grid, much like the doubling widths of hand-crafted networks in
[Table: Stage depths and widths of four hand-designed networks (ImageNet…](#tab_hand_designed_stages), grouping consecutive blocks that snap to
the same quantized width into a single stage to form a clean staircase.
[Figure: Quantized linear widths for RegNetX-200MF, a network of 13 blocks](#fig_regnet_staircase) shows the staircase of one RegNet, and problem
[Quantized linear widths](#ex_cnn-design-quantized-widths) asks you to work out another.
Surprisingly, the authors also found that $b = 1$ (no internal
bottleneck compression at all) consistently outperforms the $b = 4$
bottlenecks of ResNet-50 and ResNeXt-50. Combining quantized linear widths
with $b = 1$ defines the *RegNetX* family, collapsing 16 arbitrary stage
numbers down to just a few interpretable parameters per compute budget.

![Quantized linear widths for RegNetX-200MF, a network of 13 blocks. The width of each block on the linear ramp $u_j = u_0 + a j$ (dots) snaps to the nearest level of the geometric grid $u_0, u_0 m, u_0 m^2, \ldots$ (dashed lines), and consecutive blocks at the same level form a stage. With $u_0 = 24$, $a = 36.44$, and $m = 2.49$ this gives four stages of depths 1, 1, 4, and 7, whose widths are 24, 56, 152, and 368 channels after rounding to multiples of 8.](img/arch-regnet-staircase.svg)

<a id="fig_regnet_staircase" name="fig_regnet_staircase"></a>

#### RegNetX32 on Fashion-MNIST <a id="regnetx32-on-fashion-mnist" name="regnetx32-on-fashion-mnist"></a>

Let us now construct a compact RegNet-style network obeying these rules and
compare it directly with ResNet-18. Because upsampled $96 \times 96$
Fashion-MNIST images originate from $28 \times 28$ thumbnails, running four
stages (five halvings) would shrink the final stages to tiny $6 \times 6$ and
$3 \times 3$ grids; we therefore use two stages operating at $24 \times 24$
and $12 \times 12$ (problem [Four stages at matched budget](#ex_cnn-design-four-stages) tests four
stages). Behind a 32-channel stem, we hand-pick increasing depths and widths
(stage 1 with $d_1 = 4$, $c_1 = 64$ and stage 2 with $d_2 = 6$, $c_2 = 160$)
together with $b = 1$ and shared group width $g = 16$ (giving $64/16 = 4$ and
$160/16 = 10$ groups). One stem convolution, ten three-layer blocks, and one
linear classifier total 32 layers, giving `RegNetX32`.

<a id="cnn-design-regnet-1" name="cnn-design-regnet-1"></a>

```python
class RegNetX32(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        stem_channels, group_width, bot_mul = 32, 16, 1
        depths, channels = (4, 6), (64, 160)
        super().__init__(  # The number of groups is c_i / g
            tuple((d, c, c // group_width, bot_mul)
                  for d, c in zip(depths, channels)),
            stem_channels, lr, num_classes)
        self.num_steps = num_steps  # Length of the learning-rate schedule
```

Inspecting `layer_summary` confirms that spatial resolution steps down cleanly
from $96 \to 48 \to 24 \to 12$ as channel depth grows.

<a id="cnn-design-regnet-2" name="cnn-design-regnet-2"></a>

```python
RegNetX32().layer_summary((1, 1, 96, 96))
```

Tallying arithmetic as in [Section 7.1](#sec_alexnet), `RegNetX32` executes 112
million multiply-adds per $96 \times 96$ image—nearly three times fewer than
ResNet-18's 319 million.

Let us train `RegNetX32` on $96 \times 96$ Fashion-MNIST for 10 epochs with
batch size 128 using `AnyNet`'s momentum-SGD optimizer at peak rate 0.1 (with
one epoch of warmup).

<a id="cnn-design-training" name="cnn-design-training"></a>

```python
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = RegNetX32(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

Once the 10-epoch training run finishes, we call `d2l.num_params(model)` to
report `RegNetX32`'s total parameter count alongside its final validation
accuracy `trainer.history["val_acc"][-1]`.

<a id="cnn-design-training-2" name="cnn-design-training-2"></a>

```python
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```

To keep the comparison strictly controlled, we train ResNet-18 under the exact
same `AnyNet` optimizer. Because ResNet-18 shares the same stem--body--head
structure, we simply subclass `AnyNet` and override `stem` and `stage` using
`d2l.Residual` ([Section 7.4](#sec_resnet)), passing `(depth, width, stride)` for
each stage.

<a id="cnn-design-regnetx32-on-fashion-mnist-1" name="cnn-design-regnetx32-on-fashion-mnist-1"></a>

```python
class ResNet18(AnyNet):
    def __init__(self, lr=0.1, num_classes=10, num_steps=None):
        super().__init__(((2, 64, 1), (2, 128, 2), (2, 256, 2), (2, 512, 2)),
                         64, lr, num_classes)
        self.num_steps = num_steps

    def stem(self, num_channels):
        return nn.Sequential(
            nn.LazyConv2d(num_channels, kernel_size=7, stride=2, padding=3,
                          bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    def stage(self, depth, num_channels, stride):
        blk = [d2l.Residual(num_channels, use_1x1conv=stride > 1,
                            strides=stride)]
        blk += [d2l.Residual(num_channels) for _ in range(depth - 1)]
        return nn.Sequential(*blk)
```

Now we train `ResNet18` on the exact same data for 10 epochs.

<a id="cnn-design-regnetx32-on-fashion-mnist-2" name="cnn-design-regnetx32-on-fashion-mnist-2"></a>

```python
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

As before, we print `d2l.num_params(model)` and the final validation accuracy
`trainer.history["val_acc"][-1]` so we can compare `ResNet18` directly against
`RegNetX32`.

<a id="cnn-design-regnetx32-on-fashion-mnist-3" name="cnn-design-regnetx32-on-fashion-mnist-3"></a>

```python
print(f'{d2l.num_params(model):,} parameters, validation accuracy '
      f'{trainer.history["val_acc"][-1]:.3f}')
```

Both architectures finish near 94% validation accuracy (93.7--94.2% across runs), yet `RegNetX32` uses only 519,658 parameters compared with ResNet-18's 11,175,370—under 5% of the weights and a third of the multiply-adds (112M vs. 319M). Three nuances frame this result:

1. **Architecture--optimizer coupling:** Under plain SGD without momentum or weight decay ([Section 7.4](#sec_resnet)), `RegNetX32` drops to ~91% while ResNet-18 reaches ~93%; `RegNetX32` pulls even only under the momentum-and-weight-decay protocol on which the RegNet space was calibrated.
2. **Dataset ceiling:** Scaling up to four-stage RegNets (RegNetX-400MF, -800MF, -1.6GF; 4.8--8.3M parameters) plateaus at the same 93--94% ceiling on Fashion-MNIST.
3. **Arithmetic vs. GPU latency:** An epoch of `RegNetX32` takes roughly $1.5\times$ as long as one of ResNet-18, despite a third of the multiply-adds. Multiply-adds count arithmetic, not time ([Section 7.5](#sec_efficient_cnns)): `RegNetX32` is nearly twice as deep, and its many narrow, grouped layers write about $2.5\times$ as many activations per image, so memory traffic rather than arithmetic sets the pace. The RegNet authors found the same on ImageNet (Radosavovic et al., 2020): GPU runtime tracks activations more closely than multiply-adds, RegNetX models train and run about as fast as ResNets with equal activation counts, and at comparable multiply-adds RegNets run up to $5\times$ faster than EfficientNets, whose activations grow linearly with multiply-adds.

### Summary <a id="summary-8" name="summary-8"></a>

Comparing *design spaces* shifts architectural analysis from single point estimates to error distributions over populations sampled from a parameterized template (`AnyNet`). Across 500 briefly trained ImageNet samples per space, tying a single bottleneck ratio $b$ and group width $g$ across stages costs nothing while enforcing nondecreasing stage widths ($u_j = u_0 + a j$ quantized to a staircase) and depths cuts mean population error from 49% to 43%, yielding the RegNetX family. On Fashion-MNIST, `RegNetX32` matches ResNet-18's ~94% accuracy with under 5% of its parameters and a third of its multiply-adds. Across the entire chapter, a small core of structural primitives (repeatable blocks, activation normalization, and residual shortcuts) and the discipline of separating architectural gains from training-recipe gains form the foundation of modern vision backbones.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. <a id="ex_cnn-design-four-stages" name="ex_cnn-design-four-stages"></a>[code] **Four stages at matched budget.** `RegNetX32` uses two stages on $96 \times 96$ Fashion-MNIST. Extend it to the four stages of [Figure: The AnyNet design space: a stem, a body of four stages, and a head](#fig_anynet_full), keeping widths and depths nondecreasing across stages and the total parameter count within 10% of `RegNetX32`. Compare validation accuracy and time per epoch against `RegNetX32`, and state the spatial feature-map resolution at which each of the four stages operates.

1. <a id="ex_cnn-design-quantized-widths" name="ex_cnn-design-quantized-widths"></a>**Quantized linear widths.** Radosavovic et al. (2020) parameterize the block widths of a $d$-block network via the linear ramp $u_j = u_0 + a\\, j$ ($j = 0, \ldots, d-1$) of [RegNet](#subsec_regnet), then snap each block to a geometric grid with ratio $m$:
   $$s_j = \mathrm{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\\, m^{s_j},$$
   grouping blocks with equal $\tilde{u}_j$ into a single stage.
    1. [Figure: Quantized linear widths for RegNetX-200MF, a network of 13 blocks](#fig_regnet_staircase) shows the result for RegNetX-200MF. Repeat the computation for RegNetX-400MF, which has $d = 22$, $u_0 = 24$, $a = 24.48$, and $m = 2.54$ (the paper's $w_0, w_a, w_m$): compute the number of stages, the depth $d_i$ of each stage, and the stage widths rounded to the nearest multiple of 8.
    1. How do the number of stages and the staircase approximation $\tilde{u}_j \approx u_j$ behave as $m \to 1$ versus as $m$ becomes large?
    1. Which of your rounded stage widths from (a) are not divisible by a shared group width of $g = 16$, and how should they be adjusted?

1. <a id="ex_cnn-design-regnety" name="ex_cnn-design-regnety"></a>[code] **RegNetY (adding Squeeze-and-Excitation).** RegNetY inserts the squeeze-and-excitation gate `SE` ([Squeeze-and-Excitation Gates](#subsec_se), with reduction ratio $r = 4$) into every `ResNeXtBlock` right after its grouped $3 \times 3$ convolution (Radosavovic et al., 2020).
    1. Build `RegNetY32` with the stage configuration of `RegNetX32`. Predict the added parameter count using the $2c^2/r$ formula and verify it against `d2l.num_params`.
    1. Train `RegNetY32` on $96 \times 96$ Fashion-MNIST and compare its validation accuracy and time per epoch against `RegNetX32`. Why does `SE` add measurable wall-clock time despite adding almost zero multiply-adds?

1. <a id="ex_cnn-design-vionet" name="ex_cnn-design-vionet"></a>[code] **Breaking the RegNet rules.** ● Implement three variants of `RegNetX32` at roughly matched parameter counts that each violate one AnyNetX$_E$ rule ([RegNet](#subsec_regnet)): (i) decreasing stage depths ($d_1 \gt  d_2$), (ii) unequal group widths across stages, and (iii) bottleneck compression $b_i \gt  1$ that differs across stages. Train each variant three times on Fashion-MNIST, compare against `RegNetX32`, and contrast your findings with the population CDFs in [Figure: Error CDFs of design spaces, reproduced from Radosavovic et al](#fig_regnet-fig). Why does testing a single hand-picked network per violation provide weaker evidence than comparing two empirical CDFs?

1. <a id="ex_cnn-design-convnext-space" name="ex_cnn-design-convnext-space"></a>[extended] **A ConvNeXt design space.** ● Build a two-stage AnyNet design space using `ConvNeXtBlock` ([Section 7.7](#sec_convnext), adding the expansion ratio $t \in \\{2, 4\\}$ as an argument) together with `ConvNeXt`'s stem and downsampling layers, sampling stage depths $d_i \in \\{1, 2, 4\\}$ and widths $c_i \in \\{32, 64, 128\\}$.
    1. Which of AnyNet's four per-stage degrees of freedom ($d_i, c_i, g_i, b_i$) have a direct counterpart in `ConvNeXtBlock`, and which are fixed by depthwise separability?
    1. Sample 16 networks from the unconstrained space, 16 with a shared expansion ratio $t_1 = t_2$, and 16 enforcing $c_1 \le c_2$ and $d_1 \le d_2$. Train each for 2 epochs on $96 \times 96$ Fashion-MNIST, plot the three empirical error CDFs [Eq. 7.8.1](#eq_edf), and check which RegNet principles carry over to ConvNeXt blocks.

[Discussions](https://d2l.discourse.group/t/7463)
