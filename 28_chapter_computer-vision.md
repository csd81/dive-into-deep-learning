# Computer Vision <a id="chap_cv" name="chap_cv"></a>

## Table of Contents

- [Image Augmentation](#sec_image_augmentation)
  - [Common Image Augmentation Methods](#common-image-augmentation-methods)
    - [Flipping and Cropping](#flipping-and-cropping)
    - [Changing Colors](#changing-colors)
    - [Combining Multiple Image Augmentation Methods](#combining-multiple-image-augmentation-methods)
  - [Training with Image Augmentation](#training-with-image-augmentation)
    - [Training on the Available Devices](#training-on-the-available-devices)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Fine-Tuning](#sec_fine_tuning)
  - [Steps](#steps)
  - [Hot Dog Recognition](#hot-dog-recognition)
    - [Reading the Dataset](#reading-the-dataset)
    - [Defining and Initializing the Model](#defining-and-initializing-the-model)
    - [Fine-Tuning the Model](#fine-tuning-the-model)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Object Detection and Bounding Boxes](#sec_bbox)
  - [Bounding Boxes](#bounding-boxes)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Anchor Boxes](#sec_anchor)
  - [Generating Multiple Anchor Boxes](#generating-multiple-anchor-boxes)
  - [Intersection over Union (IoU)](#intersection-over-union-iou)
  - [Labeling Anchor Boxes in Training Data](#subsec_labeling-anchor-boxes)
    - [Assigning Ground-Truth Bounding Boxes to Anchor Boxes](#assigning-ground-truth-bounding-boxes-to-anchor-boxes)
    - [Labeling Classes and Offsets](#labeling-classes-and-offsets)
    - [An Example](#an-example)
  - [Predicting Bounding Boxes with Non-Maximum Suppression](#subsec_predicting-bounding-boxes-nms)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Multiscale Object Detection](#sec_multiscale-object-detection)
  - [Multiscale Anchor Boxes](#subsec_multiscale-anchor-boxes)
  - [Multiscale Detection](#multiscale-detection)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [The Object Detection Dataset](#sec_object-detection-dataset)
  - [Downloading the Dataset](#downloading-the-dataset)
  - [Reading the Dataset](#reading-the-dataset-2)
  - [Demonstration](#demonstration)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Single Shot Multibox Detection](#sec_ssd)
  - [Model](#model)
    - [Class Prediction Layer](#class-prediction-layer)
    - [Bounding Box Prediction Layer](#bounding-box-prediction-layer)
    - [Concatenating Predictions for Multiple Scales](#concatenating-predictions-for-multiple-scales)
    - [Downsampling Block](#downsampling-block)
    - [Base Network Block](#base-network-block)
    - [The Complete Model](#the-complete-model)
  - [Training](#training)
    - [Reading the Dataset and Initializing the Model](#reading-the-dataset-and-initializing-the-model)
    - [Defining Loss and Evaluation Functions](#defining-loss-and-evaluation-functions)
    - [Training the Model](#training-the-model)
  - [Prediction](#prediction)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Region-based CNNs (R-CNNs)](#sec_rcnn)
  - [R-CNNs](#r-cnns)
  - [Fast R-CNN](#fast-r-cnn)
  - [Faster R-CNN](#faster-r-cnn)
  - [Mask R-CNN](#mask-r-cnn)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Semantic Segmentation and the Dataset](#sec_semantic_segmentation)
  - [Image Segmentation and Instance Segmentation](#image-segmentation-and-instance-segmentation)
  - [The Pascal VOC2012 Semantic Segmentation Dataset](#the-pascal-voc2012-semantic-segmentation-dataset)
    - [Data Preprocessing](#data-preprocessing)
    - [Custom Semantic Segmentation Dataset Class](#custom-semantic-segmentation-dataset-class)
    - [Reading the Dataset](#reading-the-dataset-3)
    - [Putting It All Together](#putting-it-all-together)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Transposed Convolution](#sec_transposed_conv)
  - [Basic Operation](#basic-operation)
  - [Padding, Strides, and Multiple Channels](#padding-strides-and-multiple-channels)
  - [Connection to Matrix Transposition](#subsec-connection-to-mat-transposition)
  - [Summary](#summary-10)
  - [Exercises](#exercises-10)
- [Fully Convolutional Networks](#sec_fcn)
  - [The Model](#the-model)
  - [Initializing Transposed Convolutional Layers](#initializing-transposed-convolutional-layers)
  - [Reading the Dataset](#reading-the-dataset-4)
  - [Training](#training-2)
  - [Prediction](#prediction-2)
  - [Summary](#summary-11)
  - [Exercises](#exercises-11)
- [Neural Style Transfer](#sec_neural_style)
  - [Method](#method)
  - [Reading the Content and Style Images](#reading-the-content-and-style-images)
  - [Preprocessing and Postprocessing](#preprocessing-and-postprocessing)
  - [Extracting Features](#extracting-features)
  - [Defining the Loss Function](#defining-the-loss-function)
    - [Content Loss](#content-loss)
    - [Style Loss](#style-loss)
    - [Total Variation Loss](#total-variation-loss)
    - [Loss Function](#loss-function)
  - [Initializing the Synthesized Image](#initializing-the-synthesized-image)
  - [Training](#training-3)
  - [Summary](#summary-12)
  - [Exercises](#exercises-12)
- [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10)
  - [Obtaining and Organizing the Dataset](#obtaining-and-organizing-the-dataset)
    - [Downloading the Dataset](#downloading-the-dataset-2)
    - [Organizing the Dataset](#organizing-the-dataset)
  - [Image Augmentation](#image-augmentation-3)
  - [Reading the Dataset](#reading-the-dataset-5)
  - [Defining the Model](#defining-the-model)
  - [Defining the Training Function](#defining-the-training-function)
  - [Training and Validating the Model](#training-and-validating-the-model)
  - [Classifying the Testing Set and Submitting Results on Kaggle](#classifying-the-testing-set-and-submitting-results-on-kaggle)
  - [Summary](#summary-13)
  - [Exercises](#exercises-13)
- [Dog Breed Identification (ImageNet Dogs) on Kaggle](#sec_kaggle_dog)
  - [Obtaining and Organizing the Dataset](#obtaining-and-organizing-the-dataset-2)
    - [Downloading the Dataset](#downloading-the-dataset-3)
    - [Organizing the Dataset](#organizing-the-dataset-2)
  - [Image Augmentation](#image-augmentation-4)
  - [Reading the Dataset](#reading-the-dataset-6)
  - [Fine-Tuning a Pretrained Model](#fine-tuning-a-pretrained-model)
  - [Defining the Training Function](#defining-the-training-function-2)
  - [Training and Validating the Model](#training-and-validating-the-model-2)
  - [Classifying the Testing Set and Submitting Results on Kaggle](#classifying-the-testing-set-and-submitting-results-on-kaggle-2)
  - [Summary](#summary-14)
  - [Exercises](#exercises-14)

Whether it is medical diagnosis, self-driving vehicles, camera monitoring, or smart filters, many applications in the field of computer vision are closely related to our current and future lives. 
In recent years, deep learning has been
a transformative force in advancing the performance of computer vision systems.
It can be said that the most advanced computer vision applications are almost inseparable from deep learning.
In view of this, this chapter will focus on the field of computer vision, and investigate methods and applications that have recently been influential in academia and industry.

In [Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn) and [Chapter 7](12_chapter_convolutional-modern.md#chap_modern_cnn), we studied various convolutional neural networks that are
commonly used in computer vision, and applied them
to simple image classification tasks. 
At the beginning of this chapter, we will describe
two methods that 
may improve model generalization, namely *image augmentation* and *fine-tuning*,
and apply them to image classification. 
Since deep neural networks can effectively represent images in multiple levels, 
such layerwise representations have been successfully 
used in various computer vision tasks such as *object detection*, *semantic segmentation*, and *style transfer*. 
Following the key idea of leveraging layerwise representations in computer vision,
we will begin with major components and techniques for object detection. Next, we will show how to use *fully convolutional networks* for semantic segmentation of images. Then we will explain how to use style transfer techniques to generate images like the cover of this book.
In the end, we conclude this chapter
by applying the materials of this chapter and several previous chapters on two popular computer vision benchmark datasets.

## Image Augmentation <a id="sec_image_augmentation" name="sec_image_augmentation"></a>

In [Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet), 
we mentioned that large datasets 
are a prerequisite
for the success of
deep neural networks
in various applications.
*Image augmentation* 
generates similar but distinct training examples
after a series of random changes to the training images, thereby expanding the size of the training set.
Alternatively,
image augmentation can be motivated
by the fact that 
random tweaks of training examples 
allow models to rely less on
certain attributes, thereby improving their generalization ability.
For example, we can crop an image in different ways to make the object of interest appear in different positions, thereby reducing the dependence of a model on the position of the object. 
We can also adjust factors such as brightness and color to reduce a model's sensitivity to color.
It is probably true
that image augmentation was indispensable
for the success of AlexNet at that time.
In this section we will discuss this widely used technique in computer vision.

<a id="image-augmentation" name="image-augmentation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="image-augmentation-1" name="image-augmentation-1"></a>

```python
import torchvision
import warnings
```

<a id="image-augmentation-2" name="image-augmentation-2"></a>

```python
warnings.filterwarnings('ignore', message='.*dtype.*align.*',
                        category=np.exceptions.VisibleDeprecationWarning)
```

### Common Image Augmentation Methods <a id="common-image-augmentation-methods" name="common-image-augmentation-methods"></a>

In our investigation of common image augmentation methods, we will use the following $400\times 500$ image as an example.

<a id="image-augmentation-common-image-augmentation-methods-1" name="image-augmentation-common-image-augmentation-methods-1"></a>

```python
d2l.set_figsize()
img = d2l.Image.open('../img/cat1.jpg')
d2l.plt.imshow(img);
```

Most image augmentation methods have a certain degree of randomness. To make it easier for us to observe the effect of image augmentation, next we define an auxiliary function `apply`. This function runs the image augmentation method `aug` multiple times on the input image `img` and shows all the results.

<a id="image-augmentation-common-image-augmentation-methods-2" name="image-augmentation-common-image-augmentation-methods-2"></a>

```python
def apply(img, aug, num_rows=2, num_cols=4, scale=1.5):
    Y = [aug(img) for _ in range(num_rows * num_cols)]
    d2l.show_images(Y, num_rows, num_cols, scale=scale)
```

#### Flipping and Cropping <a id="flipping-and-cropping" name="flipping-and-cropping"></a>

Flipping the image left and right usually does not change the category of the object. 
This is one of the earliest and most widely used methods of image augmentation.
Next, we use the `transforms` module to create the `RandomHorizontalFlip` instance, which flips
an image left and right with a 50% chance.

<a id="image-augmentation-flipping-and-cropping-1" name="image-augmentation-flipping-and-cropping-1"></a>

```python
apply(img, torchvision.transforms.RandomHorizontalFlip())
```

Flipping up and down is not as common as flipping left and right. But at least for this example image, flipping up and down does not hinder recognition.
Next, we create a `RandomVerticalFlip` instance to flip
an image up and down with a 50% chance.

<a id="image-augmentation-flipping-and-cropping-2" name="image-augmentation-flipping-and-cropping-2"></a>

```python
apply(img, torchvision.transforms.RandomVerticalFlip())
```

In the example image we used, the cat is in the middle of the image, but this may not be the case in general. 
In [Section 6.5](11_chapter_convolutional-neural-networks.md#sec_pooling), we explained that the pooling layer can reduce the sensitivity of a convolutional layer to the target position.
In addition, we can also randomly crop the image to make objects appear in different positions in the image at different scales, which can also reduce the sensitivity of a model to the target position.

In the code below, we randomly crop an area with an area of $10\\% \sim 100\\%$ of the original area each time, and the ratio of width to height of this area is randomly selected from $0.5 \sim 2$. Then, the width and height of the region are both scaled to 200 pixels.
Unless otherwise specified, the random number between $a$ and $b$ in this section refers to a continuous value obtained by random and uniform sampling from the interval $[a, b]$.

<a id="image-augmentation-flipping-and-cropping-3" name="image-augmentation-flipping-and-cropping-3"></a>

```python
shape_aug = torchvision.transforms.RandomResizedCrop(
    (200, 200), scale=(0.1, 1), ratio=(0.5, 2))
apply(img, shape_aug)
```

#### Changing Colors <a id="changing-colors" name="changing-colors"></a>

Another augmentation method is changing colors. We can change four aspects of the image color: brightness, contrast, saturation, and hue. In the example below, we randomly change the brightness of the image by up to 0.5.

The brightness is scaled to a random value between 50% ($1-0.5$) and 150% ($1+0.5$) of the original image.

<a id="image-augmentation-changing-colors-1" name="image-augmentation-changing-colors-1"></a>

```python
apply(img, torchvision.transforms.ColorJitter(
    brightness=0.5, contrast=0, saturation=0, hue=0))
```

Similarly, we can randomly change the hue of the image.

<a id="image-augmentation-changing-colors-2" name="image-augmentation-changing-colors-2"></a>

```python
apply(img, torchvision.transforms.ColorJitter(
    brightness=0, contrast=0, saturation=0, hue=0.5))
```

We can also create a color-jitter transform and set how to randomly change the `brightness`, `contrast`, `saturation`, and `hue` of the image at the same time.

<a id="image-augmentation-changing-colors-3" name="image-augmentation-changing-colors-3"></a>

```python
color_aug = torchvision.transforms.ColorJitter(
    brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5)
apply(img, color_aug)
```

#### Combining Multiple Image Augmentation Methods <a id="combining-multiple-image-augmentation-methods" name="combining-multiple-image-augmentation-methods"></a>

In practice, we will combine multiple image augmentation methods. 
For example,
we can combine the different image augmentation methods defined above and apply them to each image via a `Compose` instance.

<a id="image-augmentation-combining-multiple-image-augmentation-methods" name="image-augmentation-combining-multiple-image-augmentation-methods"></a>

```python
augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(), color_aug, shape_aug])
apply(img, augs)
```

### Training with Image Augmentation <a id="training-with-image-augmentation" name="training-with-image-augmentation"></a>

Let's train a model with image augmentation.
Here we use the CIFAR-10 dataset instead of the Fashion-MNIST dataset that we used before. 
This is because the position and size of the objects in the Fashion-MNIST dataset have been normalized, while the color and size of the objects in the CIFAR-10 dataset have more significant differences. 
The first 32 training images in the CIFAR-10 dataset are shown below.

<a id="image-augmentation-training-with-image-augmentation-1" name="image-augmentation-training-with-image-augmentation-1"></a>

```python
all_images = torchvision.datasets.CIFAR10(train=True, root="../data",
                                          download=True)
d2l.show_images([all_images[i][0] for i in range(32)], 4, 8, scale=0.8);
```

In order to obtain definitive results during prediction, we usually only apply image augmentation to training examples, and do not use image augmentation with random operations during prediction. 
Here we only use the simplest random left-right flipping method. In addition, we convert a minibatch of images into the format required by the deep learning framework, i.e., 
32-bit floating point numbers between 0 and 1.

A `ToTensor` instance does this conversion and also gives the shape (batch size, number of channels, height, width).

<a id="image-augmentation-training-with-image-augmentation-2" name="image-augmentation-training-with-image-augmentation-2"></a>

```python
train_augs = torchvision.transforms.Compose([
     torchvision.transforms.RandomHorizontalFlip(),
     torchvision.transforms.ToTensor()])

test_augs = torchvision.transforms.Compose([
     torchvision.transforms.ToTensor()])
```

Next, we define an auxiliary function to facilitate reading the image and
applying image augmentation. 
The `transform` argument provided by PyTorch's
dataset applies augmentation to transform the images.
For
a detailed introduction to `DataLoader`, please refer to [Section 3.2](08_chapter_linear-classification-01-softmax-regression.md#sec_fashion_mnist).

<a id="image-augmentation-training-with-image-augmentation-3" name="image-augmentation-training-with-image-augmentation-3"></a>

```python
def load_cifar10(is_train, augs, batch_size):
    dataset = torchvision.datasets.CIFAR10(root="../data", train=is_train,
                                           transform=augs, download=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                    shuffle=is_train, num_workers=d2l.get_dataloader_workers())
    return dataloader
```

#### Training on the Available Devices <a id="training-on-the-available-devices" name="training-on-the-available-devices"></a>

We train the ResNet-18 model from
[Section 7.4](12_chapter_convolutional-modern.md#sec_resnet) on the
CIFAR-10 dataset.
Recall the introduction to
multi-GPU training in [Section 13.6](19_chapter_computational-performance.md#sec_multi_gpu_concise).
In the following,
we define a function to train and evaluate the model on the available devices.

The network is wrapped in `nn.DataParallel`, which splits each minibatch across all available GPUs.

<a id="image-augmentation-multi-gpu-training-1" name="image-augmentation-multi-gpu-training-1"></a>

```python
#@save
def train_batch_ch13(net, X, y, loss, trainer, devices):
    """Train for a minibatch with multiple GPUs (defined in Chapter 13)."""
    if isinstance(X, list):
        # Required for BERT fine-tuning (to be covered later)
        X = [x.to(devices[0]) for x in X]
    else:
        X = X.to(devices[0])
    y = y.to(devices[0])
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.sum().backward()
    trainer.step()
    train_loss_sum = l.sum() if l.numel() > 1 else l * y.numel()
    train_acc_sum = d2l.accuracy(pred, y)
    return train_loss_sum, train_acc_sum
```

<a id="image-augmentation-multi-gpu-training-2" name="image-augmentation-multi-gpu-training-2"></a>

```python
#@save
def train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices=d2l.try_all_gpus()):
    """Train a model with multiple GPUs (defined in Chapter 13)."""
    timer, num_batches = d2l.Timer(), len(train_iter)
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['train loss', 'train acc', 'test acc'])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    for epoch in range(num_epochs):
        # Sum of training loss, sum of training accuracy, no. of examples,
        # no. of examples
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = train_batch_ch13(
                net, features, labels, loss, trainer, devices)
            metric.add(l, acc, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[3],
                              None))
        test_acc = d2l.evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(f'loss {metric[0] / metric[2]:.3f}, train acc '
          f'{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec on '
          f'{str(devices)}')
```

Now we can define the `train_with_data_aug` function to train the model with image augmentation.
This function uses Adam as the optimization algorithm,
applies image augmentation to the training dataset,
and finally calls the `train_ch13` function just defined to train and evaluate the model.

The cell also collects all available GPUs with `d2l.try_all_gpus()` and passes them to `train_ch13`.

<a id="image-augmentation-multi-gpu-training-3" name="image-augmentation-multi-gpu-training-3"></a>

```python
batch_size, devices, net = 256, d2l.try_all_gpus(), d2l.resnet18(10, 3)

def train_with_data_aug(train_augs, test_augs, net, lr=0.001):
    train_iter = load_cifar10(True, train_augs, batch_size)
    test_iter = load_cifar10(False, test_augs, batch_size)
    loss = nn.CrossEntropyLoss(reduction="none")
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    train_ch13(net, train_iter, test_iter, loss, trainer, 10, devices)
```

Let's train the model using image augmentation based on random left-right flipping.

<a id="image-augmentation-multi-gpu-training-4" name="image-augmentation-multi-gpu-training-4"></a>

```python
train_with_data_aug(train_augs, test_augs, net)
```

### Summary <a id="summary" name="summary"></a>

* Image augmentation generates random images based on existing training data to improve the generalization ability of models.
* In order to obtain definitive results during prediction, we usually only apply image augmentation to training examples, and do not use image augmentation with random operations during prediction.
* Deep learning frameworks provide many different image augmentation methods, which can be applied simultaneously.

### Exercises <a id="exercises" name="exercises"></a>

1. Train the model without using image augmentation: `train_with_data_aug(test_augs, test_augs, net)`. Compare training and testing accuracy when using and not using image augmentation. Can this comparative experiment support the argument that image augmentation can mitigate overfitting? Why?
1. Combine multiple different image augmentation methods in model training on the CIFAR-10 dataset. Does it improve test accuracy? 
1. Refer to the online documentation of the deep learning framework. What other image augmentation methods does it also provide?
1. Augmentation changes the objective that training minimizes. Consider a linear model $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$ trained on augmented inputs.
    1. For additive noise $\mathbf{x}' = \mathbf{x} + \boldsymbol{\epsilon}$ with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$ and squared loss, show that $\mathbb{E}_{\boldsymbol{\epsilon}}[(f(\mathbf{x}') - y)^2] = (f(\mathbf{x}) - y)^2 + \sigma^2 \\|\mathbf{w}\\|^2$. Training with noise is therefore weight decay ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)) with coefficient $\sigma^2$ (Bishop, 1995).
    1. Let $\mathbf{P}$ be the permutation matrix that flips an image left to right, and let $L(\mathbf{w})$, the loss averaged over every training image and its mirror image, be convex in $\mathbf{w}$. Show that if $\mathbf{w}^\ast$ minimizes $L$, then so do $\mathbf{P}\mathbf{w}^\ast$ and $(\mathbf{w}^\ast + \mathbf{P}\mathbf{w}^\ast)/2$. What does the last minimizer predict for an image and its mirror image?
1. Augmentation teaches a network only the invariances that it is shown. Use the network trained above with random left-right flips and the network trained without augmentation in problem 1.
    1. Evaluate both networks on the CIFAR-10 test set with every image flipped left to right, with every image flipped upside down, with random brightness changes (`brightness=0.5`), and with random hue changes (`hue=0.5`). Report a table of the five test accuracies of each network, including the unmodified test set. Which accuracy drops does flip augmentation reduce, and which does it leave unchanged?
    1. For the network trained with flips, average the softmax outputs on each test image and on its mirror image (*test-time augmentation*) and report the test accuracy. Explain why this classifier is invariant to left-right flips by construction.

[Discussions](https://d2l.discourse.group/t/1404)

## Fine-Tuning <a id="sec_fine_tuning" name="sec_fine_tuning"></a>

In earlier chapters, we discussed how to train models on the Fashion-MNIST training dataset with only 60000 images. We also described ImageNet, the most widely used large-scale image dataset in academia, which has more than 10 million images and 1000 objects. However, the size of the dataset that we usually encounter is between those of the two datasets.

Suppose that we want to recognize different types of chairs from images, and then recommend purchase links to users. 
One possible method is to first identify
100 common chairs,
take 1000 images of different angles for each chair, 
and then train a classification model on the collected image dataset.
Although this chair dataset may be larger than the Fashion-MNIST dataset,
the number of examples is still less than one-tenth of 
that in ImageNet.
This may lead to overfitting of complicated models 
that are suitable for ImageNet on this chair dataset.
Besides, due to the limited amount of training examples,
the accuracy of the trained model
may not meet practical requirements.

In order to address the above problems,
an obvious solution is to collect more data.
However, collecting and labeling data can take a lot of time and money.
For example, in order to collect the ImageNet dataset, researchers have spent millions of dollars from research funding.
Although the current data collection cost has been significantly reduced, this cost still cannot be ignored.

Another solution is to apply *transfer learning* to transfer the knowledge learned from the *source dataset* to the *target dataset*.
For example, although most of the images in the ImageNet dataset have nothing to do with chairs, the model trained on this dataset may extract more general image features, which can help identify edges, textures, shapes, and object composition.
These similar features may
also be effective for recognizing chairs.

### Steps <a id="steps" name="steps"></a>

In this section, we will introduce a common technique in transfer learning: *fine-tuning*. As shown in [Figure: Fine tuning](#fig_finetune), fine-tuning consists of the following four steps:

1. Pretrain a neural network model, i.e., the *source model*, on a source dataset (e.g., the ImageNet dataset).
1. Create a new neural network model, i.e., the *target model*. This copies all model designs and their parameters on the source model except the output layer. We assume that these model parameters contain the knowledge learned from the source dataset and this knowledge will also be applicable to the target dataset. We also assume that the output layer of the source model is closely related to the labels of the source dataset; thus it is not used in the target model.
1. Add an output layer to the target model, whose number of outputs is the number of categories in the target dataset. Then randomly initialize the model parameters of this layer.
1. Train the target model on the target dataset, such as a chair dataset. The output layer will be trained from scratch, while the parameters of all the other layers are fine-tuned based on the parameters of the source model.

![Fine tuning.](img/finetune.svg)

<a id="fig_finetune" name="fig_finetune"></a>

When target datasets are much smaller than source datasets, fine-tuning helps to improve models' generalization ability.

### Hot Dog Recognition <a id="hot-dog-recognition" name="hot-dog-recognition"></a>

Let's demonstrate fine-tuning via a concrete case:
hot dog recognition. 
We will fine-tune a ResNet model on a small dataset,
which was pretrained on the ImageNet dataset.
This small dataset consists of
thousands of images with and without hot dogs.
We will use the fine-tuned model to recognize 
hot dogs from images.

<a id="fine-tuning-hot-dog-recognition" name="fine-tuning-hot-dog-recognition"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="fine-tuning-hot-dog-recognition-1" name="fine-tuning-hot-dog-recognition-1"></a>

```python
import os
import torchvision
```

#### Reading the Dataset <a id="reading-the-dataset" name="reading-the-dataset"></a>

The hot dog dataset we use was taken from online images.
This dataset consists of
1400 positive-class images containing hot dogs,
and as many negative-class images containing other foods.
1000 images of both classes are used for training and the rest are for testing.

After unzipping the downloaded dataset,
we obtain two folders `hotdog/train` and `hotdog/test`. Both folders have `hotdog` and `not-hotdog` subfolders, either of which contains images of
the corresponding class.

<a id="fine-tuning-reading-the-dataset-1" name="fine-tuning-reading-the-dataset-1"></a>

```python
#@save
d2l.DATA_HUB['hotdog'] = (d2l.DATA_URL + 'hotdog.zip', 
                         'fba480ffa8aa7e0febbb511d181409f899b9baa5')

data_dir = d2l.download_extract('hotdog')
```

We create two instances to read all the image files in the training and testing datasets, respectively.

<a id="fine-tuning-reading-the-dataset-2" name="fine-tuning-reading-the-dataset-2"></a>

```python
train_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'train'))
test_imgs = torchvision.datasets.ImageFolder(os.path.join(data_dir, 'test'))
```

The first 8 positive examples and the last 8 negative images are shown below. As you can see, the images vary in size and aspect ratio.

<a id="fine-tuning-reading-the-dataset-3" name="fine-tuning-reading-the-dataset-3"></a>

```python
hotdogs = [train_imgs[i][0] for i in range(8)]
not_hotdogs = [train_imgs[-i - 1][0] for i in range(8)]
d2l.show_images(hotdogs + not_hotdogs, 2, 8, scale=1.4);
```

During training, we first crop a random area of random size and random aspect ratio from the image,
and then scale this area
to a $224 \times 224$ input image. 
During testing, we scale both the height and width of an image to 256 pixels, and then crop a central $224 \times 224$ area as input.
In addition, 
for the three RGB (red, green, and blue) color channels
we *standardize* their values channel by channel.
Concretely,
the mean value of a channel is subtracted from each value of that channel and then the result is divided by the standard deviation of that channel.

<a id="fine-tuning-reading-the-dataset-4" name="fine-tuning-reading-the-dataset-4"></a>

```python
# Specify the means and standard deviations of the three RGB channels to
# standardize each channel
normalize = torchvision.transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_augs = torchvision.transforms.Compose([
    torchvision.transforms.RandomResizedCrop(224),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    normalize])

test_augs = torchvision.transforms.Compose([
    torchvision.transforms.Resize([256, 256]),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    normalize])
```

#### Defining and Initializing the Model <a id="defining-and-initializing-the-model" name="defining-and-initializing-the-model"></a>

We use ResNet-18, which was pretrained on the ImageNet dataset, as the source model. Here, we specify `pretrained=True` to automatically download the pretrained model parameters.
If this model is used for the first time,
Internet connection is required for download.

<a id="fine-tuning-defining-and-initializing-the-model-1" name="fine-tuning-defining-and-initializing-the-model-1"></a>

```python
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
```

The pretrained source model instance contains a number of feature layers and an output layer `fc`.
The main purpose of this division is to facilitate the fine-tuning of model parameters of all layers but the output layer. The member variable `fc` of source model is given below.

<a id="fine-tuning-defining-and-initializing-the-model-2" name="fine-tuning-defining-and-initializing-the-model-2"></a>

```python
pretrained_net.fc
```

As a fully connected layer, it transforms ResNet's final global average pooling outputs into 1000 class outputs of the ImageNet dataset.
We then construct a new neural network as the target model. It is defined in the same way as the pretrained source model except that
its number of outputs in the final layer
is set to
the number of classes in the target dataset (rather than 1000).

In the code below, the model parameters before the output layer of the target model instance `finetune_net` are initialized to model parameters of the corresponding layers from the source model.
Since these model parameters were obtained via pretraining on ImageNet, 
they are effective.
Therefore, we can only use 
a small learning rate to *fine-tune* such pretrained parameters.
In contrast, model parameters in the output layer are randomly initialized and generally require a larger learning rate to be learned from scratch.
Letting the base learning rate be $\eta$, a learning rate of $10\eta$ will be used to iterate the model parameters in the output layer.

<a id="fine-tuning-defining-and-initializing-the-model-3" name="fine-tuning-defining-and-initializing-the-model-3"></a>

```python
finetune_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
finetune_net.fc = nn.Linear(finetune_net.fc.in_features, 2)
nn.init.xavier_uniform_(finetune_net.fc.weight);
```

#### Fine-Tuning the Model <a id="fine-tuning-the-model" name="fine-tuning-the-model"></a>

First, we define a training function `train_fine_tuning` that uses fine-tuning so it can be called multiple times.

<a id="fine-tuning-fine-tuning-the-model-1" name="fine-tuning-fine-tuning-the-model-1"></a>

```python
# If `param_group=True`, the model parameters in the output layer will be
# updated using a learning rate ten times greater
def train_fine_tuning(net, learning_rate, batch_size=128, num_epochs=5,
                      param_group=True):
    train_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=train_augs),
        batch_size=batch_size, shuffle=True)
    test_iter = torch.utils.data.DataLoader(torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'test'), transform=test_augs),
        batch_size=batch_size)
    devices = d2l.try_all_gpus()
    loss = nn.CrossEntropyLoss(reduction="none")
    if param_group:
        params_1x = [param for name, param in net.named_parameters()
             if name not in ["fc.weight", "fc.bias"]]
        trainer = torch.optim.SGD([{'params': params_1x},
                                   {'params': net.fc.parameters(),
                                    'lr': learning_rate * 10}],
                                lr=learning_rate, weight_decay=0.001)
    else:
        trainer = torch.optim.SGD(net.parameters(), lr=learning_rate,
                                  weight_decay=0.001)    
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
                   devices)
```

We set the base learning rate to a small value
in order to *fine-tune* the model parameters obtained via pretraining. Based on the previous settings, we will train the output layer parameters of the target model from scratch using a learning rate ten times greater.

<a id="fine-tuning-fine-tuning-the-model-2" name="fine-tuning-fine-tuning-the-model-2"></a>

```python
train_fine_tuning(finetune_net, 5e-5)
```

For comparison, we define an identical model, but initialize all of its model parameters to random values. Since the entire model needs to be trained from scratch, we can use a larger learning rate.

<a id="fine-tuning-fine-tuning-the-model-3" name="fine-tuning-fine-tuning-the-model-3"></a>

```python
scratch_net = torchvision.models.resnet18()
scratch_net.fc = nn.Linear(scratch_net.fc.in_features, 2)
train_fine_tuning(scratch_net, 5e-4, param_group=False)
```

As we can see, the fine-tuned model reaches high accuracy in fewer epochs
because its initial parameter values already encode useful visual features.

### Summary <a id="summary-2" name="summary-2"></a>

* Transfer learning transfers knowledge learned from the source dataset to the target dataset. Fine-tuning is a common technique for transfer learning.
* The target model copies all model designs with their parameters from the source model except the output layer, and fine-tunes these parameters based on the target dataset. In contrast, the output layer of the target model needs to be trained from scratch.
* Generally, fine-tuning parameters uses a smaller learning rate, while training the output layer from scratch can use a larger learning rate.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. Keep increasing the learning rate of `finetune_net`. How does the accuracy of the model change?
2. Further adjust hyperparameters of `finetune_net` and `scratch_net` in the comparative experiment. Do they still differ in accuracy?
3. Set the parameters before the output layer of `finetune_net` to those of the source model and do *not* update them during training. How does the accuracy of the model change? You can use the following code.

<a id="fine-tuning-exercises-1" name="fine-tuning-exercises-1"></a>

```python
for param in finetune_net.parameters():
    param.requires_grad = False
```

4. In fact, there is a "hotdog" class in the `ImageNet` dataset. Its corresponding weight parameter in the output layer can be obtained via the following code. How can we leverage this weight parameter?

<a id="fine-tuning-exercises-2" name="fine-tuning-exercises-2"></a>

```python
weight = pretrained_net.fc.weight
hotdog_w = torch.split(weight.data, 1, dim=0)[934]
hotdog_w.shape
```

5. `train_augs` applies `RandomResizedCrop(224)`, which by default draws the crop area as a fraction $s$ of the image area uniformly from $[0.08, 1]$ and resizes the crop to $224 \times 224$ pixels, while `test_augs` resizes the image to $256 \times 256$ pixels and keeps the central $224 \times 224$ pixels. Ignore the random aspect ratio of the crop and let the image be a square of side $L$.
    1. Show that an object of side $\ell$ in the original image appears with side $224\ell/(\sqrt{s}L)$ during training and with side $256\ell/L$ during testing.
    1. Compute the expected ratio of the training-time to the test-time object size, $\mathbb{E}_s[224/(256\sqrt{s})]$. Do objects look larger or smaller to the network during training, and by what factor?
    1. To what side $R$ would you resize the test images to remove this mismatch on average? Explain why ResNet accepts the larger input without any change to the network.
    1. Suppose `train_augs` instead cropped a random $224 \times 224$ window from the image resized to $256 \times 256$ pixels. Would it have the same mismatch? What would it give up in exchange?

6. Fine-tuning should help most when the target dataset is small. Train a fresh copy of `finetune_net` and of `scratch_net` on class-balanced random subsets of 100, 250, 500, and 1000 training images per class, with the test set unchanged. For the smaller subsets, increase `num_epochs` so that every run makes about as many minibatch updates as the run on the full training set. Plot the test accuracy of both models against the number of training images on a logarithmic axis. How many images per class does `scratch_net` need to reach the accuracy that `finetune_net` reaches with 100 images per class, if it reaches it at all in this range?

[Discussions](https://d2l.discourse.group/t/1439)

## Object Detection and Bounding Boxes <a id="sec_bbox" name="sec_bbox"></a>

In earlier sections (e.g., [Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet)--[GoogLeNet: Multi-Branch Blocks](12_chapter_convolutional-modern.md#sec_googlenet)),
we introduced various models for image classification.
In image classification tasks,
we assume that there is only *one*
major object
in the image and we only focus on how to 
recognize its category.
However, there are often *multiple* objects
in the image of interest.
We not only want to know their categories, but also their specific positions in the image.
In computer vision, we refer to such tasks as *object detection* (or *object recognition*).

Object detection has been
widely applied in many fields.
For example, self-driving needs to plan 
traveling routes
by detecting the positions
of vehicles, pedestrians, roads, and obstacles in the captured video images.
Besides,
robots may use this technique
to detect and localize objects of interest
throughout its navigation of an environment.
Moreover,
security systems
may need to detect abnormal objects, such as intruders or bombs.

In the next few sections, we will introduce 
several deep learning methods for object detection.
We will begin with an introduction
to *positions* (or *locations*) of objects.

<a id="bounding-box-object-detection-and-bounding-boxes-1" name="bounding-box-object-detection-and-bounding-boxes-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

We will load the sample image to be used in this section. We can see that there is a dog on the left side of the image and a cat on the right.
They are the two major objects in this image.

<a id="bounding-box-object-detection-and-bounding-boxes-2" name="bounding-box-object-detection-and-bounding-boxes-2"></a>

```python
d2l.set_figsize()
img = d2l.plt.imread('../img/catdog.jpg')
d2l.plt.imshow(img);
```

### Bounding Boxes <a id="bounding-boxes" name="bounding-boxes"></a>

In object detection,
we usually use a *bounding box* to describe the spatial location of an object.
The bounding box is rectangular, which is determined by the $x$ and $y$ coordinates of the upper-left corner of the rectangle and the such coordinates of the lower-right corner. 
Another commonly used bounding box representation is the $(x, y)$-axis
coordinates of the bounding box center, and the width and height of the box.

Here we define functions to convert between these two
representations:
`box_corner_to_center` converts from the two-corner
representation to the center-width-height representation,
and `box_center_to_corner` vice versa.
The input argument `boxes` should be a two-dimensional tensor of
shape ($n$, 4), where $n$ is the number of bounding boxes.

<a id="bounding-box-bounding-boxes-1" name="bounding-box-bounding-boxes-1"></a>

```python
#@save
def box_corner_to_center(boxes):
    """Convert from (upper-left, lower-right) to (center, width, height)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    boxes = d2l.stack((cx, cy, w, h), axis=-1)
    return boxes

#@save
def box_center_to_corner(boxes):
    """Convert from (center, width, height) to (upper-left, lower-right)."""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    boxes = d2l.stack((x1, y1, x2, y2), axis=-1)
    return boxes
```

We will define the bounding boxes of the dog and the cat in the image based
on the coordinate information.
The origin of the coordinates in the image
is the upper-left corner of the image, and to the right and down are the
positive directions of the $x$ and $y$ axes, respectively.

<a id="bounding-box-bounding-boxes-2" name="bounding-box-bounding-boxes-2"></a>

```python
# Here `bbox` is the abbreviation for bounding box
dog_bbox, cat_bbox = [60.0, 45.0, 378.0, 516.0], [400.0, 112.0, 655.0, 493.0]
```

We can verify the correctness of the two
bounding box conversion functions by converting twice.

<a id="bounding-box-bounding-boxes-3" name="bounding-box-bounding-boxes-3"></a>

```python
boxes = d2l.tensor((dog_bbox, cat_bbox))
box_center_to_corner(box_corner_to_center(boxes)) == boxes
```

Let's draw the bounding boxes in the image to check if they are accurate.
Before drawing, we will define a helper function `bbox_to_rect`. It represents the bounding box in the bounding box format of the  `matplotlib` package.

<a id="bounding-box-bounding-boxes-4" name="bounding-box-bounding-boxes-4"></a>

```python
#@save
def bbox_to_rect(bbox, color):
    """Convert bounding box to matplotlib format."""
    # Convert the bounding box (upper-left x, upper-left y, lower-right x,
    # lower-right y) format to the matplotlib format: ((upper-left x,
    # upper-left y), width, height)
    return d2l.plt.Rectangle(
        xy=(bbox[0], bbox[1]), width=bbox[2]-bbox[0], height=bbox[3]-bbox[1],
        fill=False, edgecolor=color, linewidth=2)
```

After adding the bounding boxes on the image,
we can see that the main outline of the two objects is basically inside the two boxes.

<a id="bounding-box-bounding-boxes-5" name="bounding-box-bounding-boxes-5"></a>

```python
fig = d2l.plt.imshow(img)
fig.axes.add_patch(bbox_to_rect(dog_bbox, 'blue'))
fig.axes.add_patch(bbox_to_rect(cat_bbox, 'red'));
```

### Summary <a id="summary-3" name="summary-3"></a>

* Object detection not only recognizes all the objects of interest in the image, but also their positions. The position is generally represented by a rectangular bounding box.
* We can convert between two commonly used bounding box representations.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. Find another image and try to label a bounding box that contains the object. Compare labeling bounding boxes and categories: which usually takes longer?
1. Why is the innermost dimension of the input argument `boxes` of `box_corner_to_center` and `box_center_to_corner` always 4?
1. Data augmentation for object detection must transform the boxes together with the image. Let the image have width $W$ and height $H$.
    1. Show that flipping the image left to right maps the box $(x_1, y_1, x_2, y_2)$ to $(W - x_2, y_1, W - x_1, y_2)$, and that rotating it by 90 degrees counterclockwise maps the box to $(y_1, W - x_2, y_2, W - x_1)$ in an image of width $H$ and height $W$. Why do the corners have to be reordered?
    1. Implement both maps for a tensor `boxes` of shape ($n$, 4). Apply them to `dog_bbox` and `cat_bbox`, and draw the results with `bbox_to_rect` on the flipped image `img[:, ::-1]` and on the rotated image `img.transpose(1, 0, 2)[::-1]` to check them.
1. Suppose that an annotator places each of the four corner coordinates $x_1, y_1, x_2, y_2$ with an independent error of standard deviation $\sigma$ pixels. Write `box_corner_to_center` as a $4 \times 4$ matrix acting on $(x_1, y_1, x_2, y_2)^\top$, and use it to show that the center coordinates have standard deviation $\sigma/\sqrt{2}$, the width and height have standard deviation $\sqrt{2}\sigma$, and the center is uncorrelated with the width and height. For the cat box and $\sigma = 5$ pixels, estimate to first order the relative standard deviation of the box area.
1. An axis-aligned box describes a rotated object only loosely. Show that a rectangular object of width $a$ and height $b$, rotated by an angle $\theta \in [0, \pi/2]$, has a bounding box of width $a\cos\theta + b\sin\theta$ and height $a\sin\theta + b\cos\theta$. Show that the fraction of the box area covered by the object is smallest at $\theta = \pi/4$, where it equals $2ab/(a+b)^2$. Evaluate this for an elongated object such as a pen with $a = 4b$: what fraction of its box is background?

[Discussions](https://d2l.discourse.group/t/1527)

## Anchor Boxes <a id="sec_anchor" name="sec_anchor"></a>

Object detection algorithms usually
sample a large number of regions in the input image, determine whether these regions contain
objects of interest, and adjust the boundaries
of the regions so as to predict the
*ground-truth bounding boxes*
of the objects more accurately.
Different models may adopt
different region sampling schemes. 
Here we introduce one such method:
it generates multiple bounding boxes with varying scales and aspect ratios centered on each pixel. 
These bounding boxes are called *anchor boxes*.
We will design an object detection model
based on anchor boxes in [Single Shot Multibox Detection](#sec_ssd).

First, let's modify the printing accuracy
just for more concise outputs.

<a id="anchor-anchor-boxes" name="anchor-anchor-boxes"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="anchor-anchor-boxes-1" name="anchor-anchor-boxes-1"></a>

```python
torch.set_printoptions(2)  # Simplify printing accuracy
```

### Generating Multiple Anchor Boxes <a id="generating-multiple-anchor-boxes" name="generating-multiple-anchor-boxes"></a>

Suppose that the input image has a height of $h$ and width of $w$. 
We generate anchor boxes with different shapes centered on each pixel of the image.
Let the *scale* be $s\in (0, 1]$ and
the *aspect ratio* (ratio of width to height) is $r \gt  0$.
Then the width and height of the anchor box are $ws\sqrt{r}$ and $hs/\sqrt{r}$, respectively.
Note that when the center position is given, an anchor box with known width and height is determined.

To generate multiple anchor boxes with different shapes,
let's set a series of scales
$s_1,\ldots, s_n$ and 
a series of aspect ratios $r_1,\ldots, r_m$.
When using all the combinations of these scales and aspect ratios with each pixel as the center,
the input image will have a total of $whnm$ anchor boxes. Although these anchor boxes may cover all the
ground-truth bounding boxes, the computational complexity is easily too high.
In practice,
we can only consider those combinations
containing $s_1$ or $r_1$:

$$(s_1, r_1), (s_1, r_2), \ldots, (s_1, r_m), (s_2, r_1), (s_3, r_1), \ldots, (s_n, r_1).$$

That is to say, the number of anchor boxes centered on the same pixel is $n+m-1$. For the entire input image, we will generate a total of $wh(n+m-1)$ anchor boxes.

The above method of generating anchor boxes is implemented in the following `multibox_prior` function. We specify the input image, a list of scales, and a list of aspect ratios, then this function will return all the anchor boxes.

<a id="anchor-generating-multiple-anchor-boxes-1" name="anchor-generating-multiple-anchor-boxes-1"></a>

```python
#@save
def multibox_prior(data, sizes, ratios):
    """Generate anchor boxes with different shapes centered on each pixel."""
    in_height, in_width = data.shape[-2:]
    device, num_sizes, num_ratios = data.device, len(sizes), len(ratios)
    boxes_per_pixel = (num_sizes + num_ratios - 1)
    size_tensor = d2l.tensor(sizes, device=device)
    ratio_tensor = d2l.tensor(ratios, device=device)
    # Offsets are required to move the anchor to the center of a pixel. Since
    # a pixel has height=1 and width=1, we choose to offset our centers by 0.5
    offset_h, offset_w = 0.5, 0.5
    steps_h = 1.0 / in_height  # Scaled steps in y axis
    steps_w = 1.0 / in_width  # Scaled steps in x axis

    # Generate all center points for the anchor boxes
    center_h = (torch.arange(in_height, device=device) + offset_h) * steps_h
    center_w = (torch.arange(in_width, device=device) + offset_w) * steps_w
    shift_y, shift_x = torch.meshgrid(center_h, center_w, indexing='ij')
    shift_y, shift_x = shift_y.reshape(-1), shift_x.reshape(-1)

    # Generate `boxes_per_pixel` number of heights and widths that are later
    # used to create anchor box corner coordinates (xmin, xmax, ymin, ymax)
    w = torch.cat((size_tensor * torch.sqrt(ratio_tensor[0]),
                   sizes[0] * torch.sqrt(ratio_tensor[1:])))\
                   * in_height / in_width  # Handle rectangular inputs
    h = torch.cat((size_tensor / torch.sqrt(ratio_tensor[0]),
                   sizes[0] / torch.sqrt(ratio_tensor[1:])))
    # Divide by 2 to get half height and half width
    anchor_manipulations = torch.stack((-w, -h, w, h)).T.repeat(
                                        in_height * in_width, 1) / 2

    # Each center point will have `boxes_per_pixel` number of anchor boxes, so
    # generate a grid of all anchor box centers with `boxes_per_pixel` repeats
    out_grid = torch.stack([shift_x, shift_y, shift_x, shift_y],
                dim=1).repeat_interleave(boxes_per_pixel, dim=0)
    output = out_grid + anchor_manipulations
    return output.unsqueeze(0)
```

We can see that the shape of the returned anchor box variable `Y` is
(batch size, number of anchor boxes, 4).

<a id="anchor-generating-multiple-anchor-boxes-2" name="anchor-generating-multiple-anchor-boxes-2"></a>

```python
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]

print(h, w)
X = torch.rand(size=(1, 3, h, w))  # Construct input data
Y = multibox_prior(X, sizes=[0.75, 0.5, 0.25], ratios=[1, 2, 0.5])
Y.shape
```

After changing the shape of the anchor box variable `Y` to (image height, image width, number of anchor boxes centered on the same pixel, 4),
we can obtain all the anchor boxes centered on a specified pixel position.
In the following,
we access the first anchor box centered on (250, 250). It has four elements: the $(x, y)$-axis coordinates at the upper-left corner and the $(x, y)$-axis coordinates at the lower-right corner of the anchor box.
The coordinate values of both axes
are divided by the width and height of the image, respectively.

<a id="anchor-generating-multiple-anchor-boxes-3" name="anchor-generating-multiple-anchor-boxes-3"></a>

```python
boxes = Y.reshape(h, w, 5, 4)
boxes[250, 250, 0, :]
```

In order to show all the anchor boxes centered on one pixel in the image,
we define the following `show_bboxes` function to draw multiple bounding boxes on the image.

<a id="anchor-generating-multiple-anchor-boxes-4" name="anchor-generating-multiple-anchor-boxes-4"></a>

```python
#@save
def show_bboxes(axes, bboxes, labels=None, colors=None):
    """Show bounding boxes."""

    def make_list(obj, default_values=None):
        if obj is None:
            obj = default_values
        elif not isinstance(obj, (list, tuple)):
            obj = [obj]
        return obj

    labels = make_list(labels)
    colors = make_list(colors, ['b', 'g', 'r', 'm', 'c'])
    for i, bbox in enumerate(bboxes):
        color = colors[i % len(colors)]
        rect = d2l.bbox_to_rect(d2l.numpy(bbox), color)
        axes.add_patch(rect)
        if labels and len(labels) > i:
            text_color = 'k' if color == 'w' else 'w'
            axes.text(rect.xy[0], rect.xy[1], labels[i],
                      va='center', ha='center', fontsize=9, color=text_color,
                      bbox=dict(facecolor=color, lw=0))
```

As we just saw, the coordinate values of the $x$ and $y$ axes in the variable `boxes` have been divided by the width and height of the image, respectively.
When drawing anchor boxes,
we need to restore their original coordinate values;
thus, we define variable `bbox_scale` below. 
Now, we can draw all the anchor boxes centered on (250, 250) in the image.
As you can see, the blue anchor box with a scale of 0.75 and an aspect ratio of 1 well
surrounds the dog in the image.

<a id="anchor-generating-multiple-anchor-boxes-5" name="anchor-generating-multiple-anchor-boxes-5"></a>

```python
d2l.set_figsize()
bbox_scale = d2l.tensor((w, h, w, h))
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, boxes[250, 250, :, :] * bbox_scale,
            ['s=0.75, r=1', 's=0.5, r=1', 's=0.25, r=1', 's=0.75, r=2',
             's=0.75, r=0.5'])
```

### Intersection over Union (IoU) <a id="intersection-over-union-iou" name="intersection-over-union-iou"></a>

We just mentioned that an anchor box "well" surrounds the dog in the image.
If the ground-truth bounding box of the object is known, how can "well" here be quantified?
Intuitively, we can measure the similarity between
the anchor box and the ground-truth bounding box.
We know that the *Jaccard index* can measure the similarity between two sets. Given sets $\mathcal{A}$ and $\mathcal{B}$, their Jaccard index is the size of their intersection divided by the size of their union:

$$J(\mathcal{A},\mathcal{B}) = \frac{\left|\mathcal{A} \cap \mathcal{B}\right|}{\left| \mathcal{A} \cup \mathcal{B}\right|}.$$

In fact, we can consider the pixel area of any bounding box as a set of pixels. 
In this way, we can measure the similarity of the two bounding boxes by the Jaccard index of their pixel sets. For two bounding boxes, we usually refer their Jaccard index as *intersection over union* (*IoU*), which is the ratio of their intersection area to their union area, as shown in [Figure: IoU is the ratio of the intersection area to the union area of two…](#fig_iou).
The range of an IoU is between 0 and 1:
0 means that two bounding boxes do not overlap at all,
while 1 indicates that the two bounding boxes are equal.

![IoU is the ratio of the intersection area to the union area of two bounding boxes.](img/iou.svg)

<a id="fig_iou" name="fig_iou"></a>

For the remainder of this section, we will use IoU to measure the similarity between anchor boxes and ground-truth bounding boxes, and between different anchor boxes.
Given two lists of anchor or bounding boxes,
the following `box_iou` computes their pairwise IoU
across these two lists.

<a id="anchor-intersection-over-union-iou" name="anchor-intersection-over-union-iou"></a>

```python
#@save
def box_iou(boxes1, boxes2):
    """Compute pairwise IoU across two lists of anchor or bounding boxes."""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # Shape of `boxes1`, `boxes2`, `areas1`, `areas2`: (no. of boxes1, 4),
    # (no. of boxes2, 4), (no. of boxes1,), (no. of boxes2,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # Shape of `inter_upperlefts`, `inter_lowerrights`, `inters`: (no. of
    # boxes1, no. of boxes2, 2)
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    # Shape of `inter_areas` and `union_areas`: (no. of boxes1, no. of boxes2)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas
```

### Labeling Anchor Boxes in Training Data <a id="subsec_labeling-anchor-boxes" name="subsec_labeling-anchor-boxes"></a>

In a training dataset,
we consider each anchor box as a training example.
In order to train an object detection model,
we need *class* and *offset* labels for each anchor box,
where the former is
the class of the object relevant to the anchor box
and the latter is the offset
of the ground-truth bounding box relative to the anchor box.
During the prediction,
for each image
we generate multiple anchor boxes,
predict classes and offsets for all the anchor boxes,
adjust their positions according to the predicted offsets to obtain the predicted bounding boxes,
and finally only output those 
predicted bounding boxes that satisfy certain criteria.

As we know, an object detection training set
comes with labels for
locations of *ground-truth bounding boxes*
and classes of their surrounded objects.
To label any generated *anchor box*,
we refer to the labeled
location and class of its *assigned* ground-truth bounding box that is closest to the anchor box.
In the following,
we describe an algorithm for assigning
closest ground-truth bounding boxes to anchor boxes. 

#### Assigning Ground-Truth Bounding Boxes to Anchor Boxes <a id="assigning-ground-truth-bounding-boxes-to-anchor-boxes" name="assigning-ground-truth-bounding-boxes-to-anchor-boxes"></a>

Given an image,
suppose that the anchor boxes are $A_1, A_2, \ldots, A_{n_a}$ and the ground-truth bounding boxes are $B_1, B_2, \ldots, B_{n_b}$, where $n_a \geq n_b$.
Let's define a matrix $\mathbf{X} \in \mathbb{R}^{n_a \times n_b}$, whose element $x_{ij}$ in the $i^\textrm{th}$ row and $j^\textrm{th}$ column is the IoU of the anchor box $A_i$ and the ground-truth bounding box $B_j$. The algorithm consists of the following steps:

1. Find the largest element in matrix $\mathbf{X}$ and denote its row and column indices as $i_1$ and $j_1$, respectively. Then the ground-truth bounding box $B_{j_1}$ is assigned to the anchor box $A_{i_1}$. This is quite intuitive because $A_{i_1}$ and $B_{j_1}$ are the closest among all the pairs of anchor boxes and ground-truth bounding boxes. After the first assignment, discard all the elements in the ${i_1}^\textrm{th}$ row and the ${j_1}^\textrm{th}$ column in matrix $\mathbf{X}$. 
1. Find the largest of the remaining elements in matrix $\mathbf{X}$ and denote its row and column indices as $i_2$ and $j_2$, respectively. We assign ground-truth bounding box $B_{j_2}$ to anchor box $A_{i_2}$ and discard all the elements in the ${i_2}^\textrm{th}$ row and the ${j_2}^\textrm{th}$ column in matrix $\mathbf{X}$.
1. At this point, elements in two rows and two columns in  matrix $\mathbf{X}$ have been discarded. We proceed until all elements in $n_b$ columns in matrix $\mathbf{X}$ are discarded. At this time, we have assigned a ground-truth bounding box to each of $n_b$ anchor boxes.
1. Only traverse through the remaining $n_a - n_b$ anchor boxes. For example, given any anchor box $A_i$, find the ground-truth bounding box $B_j$ with the largest IoU with $A_i$ throughout the $i^\textrm{th}$ row of matrix $\mathbf{X}$, and assign $B_j$ to $A_i$ only if this IoU is greater than a predefined threshold.

Let's illustrate the above algorithm using a concrete
example.
As shown in [Figure: Assigning ground-truth bounding boxes to anchor boxes](#fig_anchor_label) (left), assuming that the maximum value in matrix $\mathbf{X}$ is $x_{23}$, we assign the ground-truth bounding box $B_3$ to the anchor box $A_2$.
Then, we discard all the elements in row 2 and column 3 of the matrix, find the largest $x_{71}$ in the remaining  elements (shaded area), and assign the ground-truth bounding box $B_1$ to the anchor box $A_7$. 
Next, as shown in [Figure: Assigning ground-truth bounding boxes to anchor boxes](#fig_anchor_label) (middle), discard all the elements in row 7 and column 1 of the matrix, find the largest $x_{54}$ in the remaining  elements (shaded area), and assign the ground-truth bounding box $B_4$ to the anchor box $A_5$. 
Finally, as shown in [Figure: Assigning ground-truth bounding boxes to anchor boxes](#fig_anchor_label) (right), discard all the elements in row 5 and column 4 of the matrix, find the largest $x_{92}$ in the remaining elements (shaded area), and assign the ground-truth bounding box $B_2$ to the anchor box $A_9$.
After that, we only need to traverse through
the remaining anchor boxes $A_1, A_3, A_4, A_6, A_8$ and determine whether to assign them ground-truth bounding boxes according to the threshold.

![Assigning ground-truth bounding boxes to anchor boxes.](img/anchor-label.svg)

<a id="fig_anchor_label" name="fig_anchor_label"></a>

This algorithm is implemented in the following `assign_anchor_to_bbox` function. Note that this routine and the `nms` function below are written as explicit per-box Python loops to mirror the algorithm step by step for teaching; production code should instead use a vectorized/library routine, since each in-loop `argmax` forces a device-to-host synchronization on every iteration.

PyTorch provides such a routine for non-maximum suppression as `torchvision.ops.batched_nms`.

<a id="anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes" name="anchor-assigning-ground-truth-bounding-boxes-to-anchor-boxes"></a>

```python
#@save
def assign_anchor_to_bbox(ground_truth, anchors, device, iou_threshold=0.5):
    """Assign closest ground-truth bounding boxes to anchor boxes."""
    num_anchors, num_gt_boxes = anchors.shape[0], ground_truth.shape[0]
    # Element x_ij in the i-th row and j-th column is the IoU of the anchor
    # box i and the ground-truth bounding box j
    jaccard = box_iou(anchors, ground_truth)
    # Initialize the tensor to hold the assigned ground-truth bounding box for
    # each anchor
    anchors_bbox_map = torch.full((num_anchors,), -1, dtype=torch.long,
                                  device=device)
    # Assign ground-truth bounding boxes according to the threshold
    max_ious, indices = torch.max(jaccard, dim=1)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = torch.full((num_anchors,), -1)
    row_discard = torch.full((num_gt_boxes,), -1)
    for _ in range(num_gt_boxes):
        max_idx = torch.argmax(jaccard)  # Find the largest IoU
        box_idx = (max_idx % num_gt_boxes).long()
        anc_idx = torch.div(max_idx, num_gt_boxes, rounding_mode='floor')
        anchors_bbox_map[anc_idx] = box_idx
        jaccard[:, box_idx] = col_discard
        jaccard[anc_idx, :] = row_discard
    return anchors_bbox_map
```

#### Labeling Classes and Offsets <a id="labeling-classes-and-offsets" name="labeling-classes-and-offsets"></a>

Now we can label the class and offset for each anchor box. Suppose that an anchor box $A$ is assigned
a ground-truth bounding box $B$. 
On the one hand,
the class of the anchor box $A$ will be
labeled as that of $B$.
On the other hand,
the offset of the anchor box $A$ 
will be labeled according to the 
relative position between
the central coordinates of $B$ and $A$
together with the relative size between
these two boxes.
Given varying
positions and sizes of different boxes in the dataset,
we can apply transformations
to those relative positions and sizes
that may lead to 
more uniformly distributed offsets
that are easier to fit.
Here we describe a common transformation.
Given the central coordinates of $A$ and $B$ as $(x_a, y_a)$ and $(x_b, y_b)$, 
their widths as $w_a$ and $w_b$, 
and their heights as $h_a$ and $h_b$, respectively. 
We may label the offset of $A$ as

$$\left( \frac{ \frac{x_b - x_a}{w_a} - \mu_x }{\sigma_x},
\frac{ \frac{y_b - y_a}{h_a} - \mu_y }{\sigma_y},
\frac{ \log \frac{w_b}{w_a} - \mu_w }{\sigma_w},
\frac{ \log \frac{h_b}{h_a} - \mu_h }{\sigma_h}\right),$$

where default values of the constants are $\mu_x = \mu_y = \mu_w = \mu_h = 0, \sigma_x=\sigma_y=0.1$, and $\sigma_w=\sigma_h=0.2$.
This transformation is implemented below in the `offset_boxes` function.

<a id="anchor-labeling-classes-and-offsets-1" name="anchor-labeling-classes-and-offsets-1"></a>

```python
#@save
def offset_boxes(anchors, assigned_bb, eps=1e-6):
    """Transform for anchor box offsets."""
    c_anc = d2l.box_corner_to_center(anchors)
    c_assigned_bb = d2l.box_corner_to_center(assigned_bb)
    offset_xy = 10 * (c_assigned_bb[:, :2] - c_anc[:, :2]) / c_anc[:, 2:]
    offset_wh = 5 * d2l.log(eps + c_assigned_bb[:, 2:] / c_anc[:, 2:])
    offset = d2l.concat([offset_xy, offset_wh], axis=1)
    return offset
```

If an anchor box is not assigned a ground-truth bounding box, we just label the class of the anchor box as "background".
Anchor boxes whose classes are background are often referred to as *negative* anchor boxes,
and the rest are called *positive* anchor boxes.
We implement the following `multibox_target` function
to label classes and offsets for anchor boxes (the `anchors` argument) using ground-truth bounding boxes (the `labels` argument).
This function sets the background class to zero and increments the integer index of a new class by one.

<a id="anchor-labeling-classes-and-offsets-2" name="anchor-labeling-classes-and-offsets-2"></a>

```python
#@save
def multibox_target(anchors, labels):
    """Label anchor boxes using ground-truth bounding boxes."""
    batch_size, anchors = labels.shape[0], anchors.squeeze(0)
    batch_offset, batch_mask, batch_class_labels = [], [], []
    device, num_anchors = anchors.device, anchors.shape[0]
    for i in range(batch_size):
        label = labels[i, :, :]
        anchors_bbox_map = assign_anchor_to_bbox(
            label[:, 1:], anchors, device)
        bbox_mask = ((anchors_bbox_map >= 0).float().unsqueeze(-1)).repeat(
            1, 4)
        # Initialize class labels and assigned bounding box coordinates with
        # zeros
        class_labels = torch.zeros(num_anchors, dtype=torch.long,
                                   device=device)
        assigned_bb = torch.zeros((num_anchors, 4), dtype=torch.float32,
                                  device=device)
        # Label classes of anchor boxes using their assigned ground-truth
        # bounding boxes. If an anchor box is not assigned any, we label its
        # class as background (the value remains zero)
        indices_true = torch.nonzero(anchors_bbox_map >= 0)
        bb_idx = anchors_bbox_map[indices_true]
        class_labels[indices_true] = label[bb_idx, 0].long() + 1
        assigned_bb[indices_true] = label[bb_idx, 1:]
        # Offset transformation
        offset = offset_boxes(anchors, assigned_bb) * bbox_mask
        batch_offset.append(offset.reshape(-1))
        batch_mask.append(bbox_mask.reshape(-1))
        batch_class_labels.append(class_labels)
    bbox_offset = torch.stack(batch_offset)
    bbox_mask = torch.stack(batch_mask)
    class_labels = torch.stack(batch_class_labels)
    return (bbox_offset, bbox_mask, class_labels)
```

#### An Example <a id="an-example" name="an-example"></a>

Let's illustrate anchor box labeling
via a concrete example.
We define ground-truth bounding boxes for the dog and cat in the loaded image,
where the first element is the class (0 for dog and 1 for cat) and the remaining four elements are the
$(x, y)$-axis coordinates
at the upper-left corner and the lower-right corner
(range is between 0 and 1). 
We also construct five anchor boxes to be labeled
using the coordinates of
the upper-left corner and the lower-right corner:
$A_0, \ldots, A_4$ (the index starts from 0).
Then we plot these ground-truth bounding boxes 
and anchor boxes 
in the image.

<a id="anchor-an-example-1" name="anchor-an-example-1"></a>

```python
ground_truth = d2l.tensor([[0, 0.1, 0.08, 0.52, 0.92],
                         [1, 0.55, 0.2, 0.9, 0.88]])
anchors = d2l.tensor([[0, 0.1, 0.2, 0.3], [0.15, 0.2, 0.4, 0.4],
                    [0.63, 0.05, 0.88, 0.98], [0.66, 0.45, 0.8, 0.8],
                    [0.57, 0.3, 0.92, 0.9]])

fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, ground_truth[:, 1:] * bbox_scale, ['dog', 'cat'], 'k')
show_bboxes(fig.axes, anchors * bbox_scale, ['0', '1', '2', '3', '4']);
```

Using the `multibox_target` function defined above,
we can label classes and offsets
of these anchor boxes based on
the ground-truth bounding boxes for the dog and cat.
In this example, indices of
the background, dog, and cat classes
are 0, 1, and 2, respectively. 
Below we add a dimension for examples of anchor boxes and ground-truth bounding boxes.

<a id="anchor-an-example-2" name="anchor-an-example-2"></a>

```python
labels = multibox_target(anchors.unsqueeze(dim=0),
                         ground_truth.unsqueeze(dim=0))
```

There are three items in the returned result, all of which are in the tensor format.
The third item contains the labeled classes of the input anchor boxes.

Let's analyze the returned class labels below based on
anchor box and ground-truth bounding box positions in the image.
First, among all the pairs of anchor boxes
and ground-truth bounding boxes,
the IoU of the anchor box $A_4$ and the ground-truth bounding box of the cat is the largest. 
Thus, the class of $A_4$ is labeled as the cat.
Taking out 
pairs containing $A_4$ or the ground-truth bounding box of the cat, among the rest 
the pair of the anchor box $A_1$ and the ground-truth bounding box of the dog has the largest IoU.
So the class of $A_1$ is labeled as the dog.
Next, we need to traverse through the remaining three unlabeled anchor boxes: $A_0$, $A_2$, and $A_3$.
For $A_0$,
the class of the ground-truth bounding box with the largest IoU is the dog,
but the IoU is below the predefined threshold (0.5),
so the class is labeled as background;
for $A_2$,
the class of the ground-truth bounding box with the largest IoU is the cat and the IoU exceeds the threshold, so the class is labeled as the cat;
for $A_3$,
the class of the ground-truth bounding box with the largest IoU is the cat, but the value is below the threshold, so the class is labeled as background.

<a id="anchor-an-example-3" name="anchor-an-example-3"></a>

```python
labels[2]
```

The second returned item is a mask variable of the shape (batch size, four times the number of anchor boxes).
Every four elements in the mask variable 
correspond to the four offset values of each anchor box.
Since we do not care about background detection,
offsets of this negative class should not affect the objective function.
Through elementwise multiplications, zeros in the mask variable will filter out negative class offsets before calculating the objective function.

<a id="anchor-an-example-4" name="anchor-an-example-4"></a>

```python
labels[1]
```

The first returned item contains the four offset values labeled for each anchor box.
Note that the offsets of negative-class anchor boxes are labeled as zeros.

<a id="anchor-an-example-5" name="anchor-an-example-5"></a>

```python
labels[0]
```

### Predicting Bounding Boxes with Non-Maximum Suppression <a id="subsec_predicting-bounding-boxes-nms" name="subsec_predicting-bounding-boxes-nms"></a>

During prediction,
we generate multiple anchor boxes for the image and predict classes and offsets for each of them.
A *predicted bounding box*
is thus obtained according to 
an anchor box with its predicted offset.
Below we implement the `offset_inverse` function
that takes in anchors and
offset predictions as inputs and applies inverse offset transformations to
return the predicted bounding box coordinates.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-1" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-1"></a>

```python
#@save
def offset_inverse(anchors, offset_preds):
    """Predict bounding boxes based on anchor boxes with predicted offsets."""
    anc = d2l.box_corner_to_center(anchors)
    pred_bbox_xy = (offset_preds[:, :2] * anc[:, 2:] / 10) + anc[:, :2]
    pred_bbox_wh = d2l.exp(offset_preds[:, 2:] / 5) * anc[:, 2:]
    pred_bbox = d2l.concat((pred_bbox_xy, pred_bbox_wh), axis=1)
    predicted_bbox = d2l.box_center_to_corner(pred_bbox)
    return predicted_bbox
```

When there are many anchor boxes,
many similar (with significant overlap)
predicted bounding boxes 
can be potentially output for surrounding the same object.
To simplify the output,
we can merge similar predicted bounding boxes
that belong to the same object
by using *non-maximum suppression* (NMS).

Here is how non-maximum suppression works.
For a predicted bounding box $B$,
the object detection model calculates the predicted likelihood
for each class.
Denoting by $p$ the largest predicted likelihood,
the class corresponding to this probability is the predicted class for $B$.
Specifically, we refer to $p$ as the *confidence* (score) of the predicted bounding box $B$.
On the same image,
all the predicted non-background bounding boxes 
are sorted by confidence in descending order
to generate a list $L$.
Then we manipulate the sorted list $L$ in the following steps:

1. Select the predicted bounding box $B_1$ with the highest confidence from $L$ as a basis and remove all non-basis predicted bounding boxes whose IoU with $B_1$ exceeds a predefined threshold $\epsilon$ from $L$. At this point, $L$ keeps the predicted bounding box with the highest confidence but drops others that are too similar to it. In a nutshell, those with *non-maximum* confidence scores are *suppressed*.
1. Select the predicted bounding box $B_2$ with the second highest confidence from $L$ as another basis and remove all non-basis predicted bounding boxes whose IoU with $B_2$ exceeds $\epsilon$ from $L$.
1. Repeat the above process until all the predicted bounding boxes in $L$ have been used as a basis. At this time, the IoU of any pair of predicted bounding boxes in $L$ is below the threshold $\epsilon$; thus, no pair is too similar with each other. 
1. Output all the predicted bounding boxes in the list $L$.

The following `nms` function sorts confidence scores in descending order and returns their indices.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-2" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-2"></a>

```python
#@save
def nms(boxes, scores, iou_threshold):
    """Sort confidence scores of predicted bounding boxes."""
    B = torch.argsort(scores, dim=-1, descending=True)
    keep = []  # Indices of predicted bounding boxes that will be kept
    while B.numel() > 0:
        i = B[0]
        keep.append(i)
        if B.numel() == 1: break
        iou = box_iou(boxes[i, :].reshape(-1, 4),
                      boxes[B[1:], :].reshape(-1, 4)).reshape(-1)
        inds = torch.nonzero(iou <= iou_threshold).reshape(-1)
        B = B[inds + 1]
    return d2l.tensor(keep, device=boxes.device)
```

We define the following `multibox_detection`
to apply non-maximum suppression
to predicting bounding boxes.
Do not worry if you find the implementation
a bit complicated: we will show how it works
with a concrete example right after the implementation.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-3" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-3"></a>

```python
#@save
def multibox_detection(cls_probs, offset_preds, anchors, nms_threshold=0.5,
                       pos_threshold=0.009999999):
    """Predict bounding boxes using non-maximum suppression."""
    device, batch_size = cls_probs.device, cls_probs.shape[0]
    anchors = anchors.squeeze(0)
    num_classes, num_anchors = cls_probs.shape[1], cls_probs.shape[2]
    out = []
    for i in range(batch_size):
        cls_prob, offset_pred = cls_probs[i], offset_preds[i].reshape(-1, 4)
        conf, class_id = torch.max(cls_prob[1:], 0)
        predicted_bb = offset_inverse(anchors, offset_pred)
        keep = nms(predicted_bb, conf, nms_threshold)
        # Find all non-`keep` indices and set the class to background
        all_idx = torch.arange(num_anchors, dtype=torch.long, device=device)
        combined = torch.cat((keep, all_idx))
        uniques, counts = combined.unique(return_counts=True)
        non_keep = uniques[counts == 1]
        all_id_sorted = torch.cat((keep, non_keep))
        class_id[non_keep] = -1
        class_id = class_id[all_id_sorted]
        conf, predicted_bb = conf[all_id_sorted], predicted_bb[all_id_sorted]
        # Here `pos_threshold` is a threshold for positive (non-background)
        # predictions
        below_min_idx = (conf < pos_threshold)
        class_id[below_min_idx] = -1
        conf[below_min_idx] = 1 - conf[below_min_idx]
        pred_info = torch.cat((class_id.unsqueeze(1),
                               conf.unsqueeze(1),
                               predicted_bb), dim=1)
        out.append(pred_info)
    return d2l.stack(out)
```

Now let's apply the above implementations
to a concrete example with four anchor boxes.
For simplicity, we assume that the
predicted offsets are all zeros.
This means that the predicted bounding boxes are anchor boxes. 
For each class among the background, dog, and cat,
we also define its predicted likelihood.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-4" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-4"></a>

```python
anchors = d2l.tensor([[0.1, 0.08, 0.52, 0.92], [0.08, 0.2, 0.56, 0.95],
                      [0.15, 0.3, 0.62, 0.91], [0.55, 0.2, 0.9, 0.88]])
offset_preds = d2l.tensor([0] * d2l.size(anchors))
cls_probs = d2l.tensor([[0] * 4,  # Predicted background likelihood 
                      [0.9, 0.8, 0.7, 0.1],  # Predicted dog likelihood 
                      [0.1, 0.2, 0.3, 0.9]])  # Predicted cat likelihood
```

We can plot these predicted bounding boxes with their confidence on the image.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-5" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-5"></a>

```python
fig = d2l.plt.imshow(img)
show_bboxes(fig.axes, anchors * bbox_scale,
            ['dog=0.9', 'dog=0.8', 'dog=0.7', 'cat=0.9'])
```

Now we can invoke the `multibox_detection` function
to perform non-maximum suppression,
where the threshold is set to 0.5.
Note that we add
a dimension for examples in the tensor input.

We can see that the shape of the returned result is
(batch size, number of anchor boxes, 6).
The six elements in the innermost dimension
gives the output information for the same predicted bounding box.
The first element is the predicted class index, which starts from 0 (0 is dog and 1 is cat). The value -1 indicates background or removal in non-maximum suppression.
The second element is the confidence of the predicted bounding box.
The remaining four elements are the $(x, y)$-axis coordinates of the upper-left corner and 
the lower-right corner of the predicted bounding box, respectively (range is between 0 and 1).

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-6" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-6"></a>

```python
output = multibox_detection(cls_probs.unsqueeze(dim=0),
                            offset_preds.unsqueeze(dim=0),
                            anchors.unsqueeze(dim=0),
                            nms_threshold=0.5)
output
```

After removing those predicted bounding boxes
of class -1, 
we can output the final predicted bounding box
kept by non-maximum suppression.

<a id="anchor-predicting-bounding-boxes-with-non-maximum-suppression-7" name="anchor-predicting-bounding-boxes-with-non-maximum-suppression-7"></a>

```python
fig = d2l.plt.imshow(img)
for i in d2l.numpy(output[0]):
    if i[0] == -1:
        continue
    label = ('dog=', 'cat=')[int(i[0])] + str(i[1])
    show_bboxes(fig.axes, [d2l.tensor(i[2:]) * bbox_scale], label)
```

In practice, we can remove predicted bounding boxes with lower confidence even before performing non-maximum suppression, thereby reducing computation in this algorithm.
We may also post-process the output of non-maximum suppression, for example, by only keeping
results with higher confidence
in the final output.

### Summary <a id="summary-4" name="summary-4"></a>

* We generate anchor boxes with different shapes centered on each pixel of the image.
* Intersection over union (IoU), also known as Jaccard index, measures the similarity of two bounding boxes. It is the ratio of their intersection area to their union area.
* In a training set, we need two types of labels for each anchor box. One is the class of the object relevant to the anchor box and the other is the offset of the ground-truth bounding box relative to the anchor box.
* During prediction, we can use non-maximum suppression (NMS) to remove similar predicted bounding boxes, thereby simplifying the output.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. Change values of `sizes` and `ratios` in the `multibox_prior` function. What are the changes to the generated anchor boxes?
1. Construct and visualize two bounding boxes with an IoU of 0.5. How do they overlap with each other?
1. Modify the variable `anchors` in [Labeling Anchor Boxes in Training Data](#subsec_labeling-anchor-boxes) and [Predicting Bounding Boxes with Non-Maximum Suppression](#subsec_predicting-bounding-boxes-nms). How do the results change?
1. Non-maximum suppression is a greedy algorithm that suppresses predicted bounding boxes by *removing* them. Is it possible that some of these removed ones are actually useful? How can this algorithm be modified to suppress *softly*? You may refer to Soft-NMS (Bodla et al., 2017).
1. Rather than being hand-crafted, can non-maximum suppression be learned?

[Discussions](https://d2l.discourse.group/t/1603)

## Multiscale Object Detection <a id="sec_multiscale-object-detection" name="sec_multiscale-object-detection"></a>

In [Anchor Boxes](#sec_anchor),
we generated multiple anchor boxes centered on each pixel of an input image. 
Essentially these anchor boxes 
represent samples of
different regions of the image.
However, 
we may end up with too many anchor boxes to compute
if they are generated for *every* pixel.
Think of a $561 \times 728$ input image.
If five anchor boxes 
with varying shapes
are generated for each pixel as their center,
over two million anchor boxes ($561 \times 728 \times 5$) need to be labeled and predicted on the image.

### Multiscale Anchor Boxes <a id="subsec_multiscale-anchor-boxes" name="subsec_multiscale-anchor-boxes"></a>

You may realize that
it is not difficult to reduce anchor boxes on an image.
For instance, we can just 
uniformly sample a small portion of pixels
from the input image
to generate anchor boxes centered on them.
In addition, 
at different scales
we can generate different numbers of anchor boxes
of different sizes.
Intuitively,
smaller objects are more likely
to appear on an image than larger ones.
As an example,
$1 \times 1$, $1 \times 2$, and $2 \times 2$ objects 
can appear on a $2 \times 2$ image
in 4, 2, and 1 possible ways, respectively.
Therefore, when using smaller anchor boxes to detect smaller objects, we can sample more regions,
while for larger objects we can sample fewer regions.

To demonstrate how to generate anchor boxes
at multiple scales, let's read an image.
Its height and width are 561 and 728 pixels, respectively.

<a id="multiscale-object-detection-multiscale-anchor-boxes-1" name="multiscale-object-detection-multiscale-anchor-boxes-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="multiscale-object-detection-multiscale-anchor-boxes-7" name="multiscale-object-detection-multiscale-anchor-boxes-7"></a>

```python
img = d2l.plt.imread('../img/catdog.jpg')
h, w = img.shape[:2]
h, w
```

Recall that in [Section 6.2](11_chapter_convolutional-neural-networks.md#sec_conv_layer)
we call a two-dimensional array output of 
a convolutional layer a feature map.
By defining the feature map shape,
we can determine centers of uniformly sampled anchor boxes  on any image.

The `display_anchors` function is defined below.
We generate anchor boxes (`anchors`) on the feature map (`fmap`) with each unit (pixel) as the anchor box center.
Since the $(x, y)$-axis coordinate values
in the anchor boxes (`anchors`) have been divided by the width and height of the feature map (`fmap`),
these values are between 0 and 1,
which indicate the relative positions of
anchor boxes in the feature map.

Since centers of the anchor boxes (`anchors`)
are spread over all units on the feature map (`fmap`),
these centers must be *uniformly* distributed
on any input image
in terms of their relative spatial positions.
More concretely,
given the width and height of the feature map `fmap_w` and `fmap_h`, respectively,
the following function will *uniformly* sample
pixels in `fmap_h` rows and `fmap_w` columns
on any input image.
Centered on these uniformly sampled pixels,
anchor boxes of scale `s` (assuming the length of the list `s` is 1) and different aspect ratios (`ratios`)
will be generated.

<a id="multiscale-object-detection-multiscale-anchor-boxes-2" name="multiscale-object-detection-multiscale-anchor-boxes-2"></a>

```python
def display_anchors(fmap_w, fmap_h, s):
    d2l.set_figsize()
    # Values on the first two dimensions do not affect the output
    fmap = d2l.zeros((1, 10, fmap_h, fmap_w))
    anchors = d2l.multibox_prior(fmap, sizes=s, ratios=[1, 2, 0.5])
    bbox_scale = d2l.tensor((w, h, w, h))
    d2l.show_bboxes(d2l.plt.imshow(img).axes,
                    anchors[0] * bbox_scale)
```

First, let's consider
detection of small objects.
In order to make it easier to distinguish when displayed, the anchor boxes with different centers here do not overlap:
the anchor box scale is set to 0.15
and the height and width of the feature map are set to 4. We can see
that the centers of the anchor boxes in 4 rows and 4 columns on the image are uniformly distributed.

<a id="multiscale-object-detection-multiscale-anchor-boxes-3" name="multiscale-object-detection-multiscale-anchor-boxes-3"></a>

```python
display_anchors(fmap_w=4, fmap_h=4, s=[0.15])
```

We move on to reduce the height and width of the feature map by half and use larger anchor boxes to detect larger objects. When the scale is set to 0.4, 
some anchor boxes will overlap with each other.

<a id="multiscale-object-detection-multiscale-anchor-boxes-4" name="multiscale-object-detection-multiscale-anchor-boxes-4"></a>

```python
display_anchors(fmap_w=2, fmap_h=2, s=[0.4])
```

Finally, we further reduce the height and width of the feature map by half and increase the anchor box scale to 0.8. Now the center of the anchor box is the center of the image.

<a id="multiscale-object-detection-multiscale-anchor-boxes-5" name="multiscale-object-detection-multiscale-anchor-boxes-5"></a>

```python
display_anchors(fmap_w=1, fmap_h=1, s=[0.8])
```

### Multiscale Detection <a id="multiscale-detection" name="multiscale-detection"></a>

Since we have generated multiscale anchor boxes,
we will use them to detect objects of various sizes
at different scales.
In the following
we introduce a CNN-based multiscale object detection
method that we will implement
in [Single Shot Multibox Detection](#sec_ssd).

At some scale,
say that we have $c$ feature maps of shape $h \times w$.
Using the method in [Multiscale Anchor Boxes](#subsec_multiscale-anchor-boxes),
we generate $hw$ sets of anchor boxes,
where each set has $a$ anchor boxes with the same center.
For example, 
at the first scale in the experiments in [Multiscale Anchor Boxes](#subsec_multiscale-anchor-boxes),
given ten (number of channels) $4 \times 4$ feature maps,
we generated 16 sets of anchor boxes,
where each set contains 3 anchor boxes with the same center.
Next, each anchor box is labeled with
the class and offset based on ground-truth bounding boxes. At the current scale, the object detection model needs to predict the classes and offsets of $hw$ sets of anchor boxes on the input image, where different sets have different centers.

Assume that the $c$ feature maps here
are the intermediate outputs obtained
by the CNN forward propagation based on the input image. Since there are $hw$ different spatial positions on each feature map,
the same spatial position can be 
thought of as having $c$ units.
According to the
definition of receptive field in [Section 6.2](11_chapter_convolutional-neural-networks.md#sec_conv_layer),
these $c$ units at the same spatial position
of the feature maps
have the same receptive field on the input image:
they represent the input image information
in the same receptive field.
Therefore, we can transform the $c$ units
of the feature maps at the same spatial position
into the
classes and offsets of the $a$ anchor boxes
generated using this spatial position.
In essence,
we use the information of the input image in a certain receptive field
to predict the classes and offsets of the anchor boxes
that are
close to that receptive field
on the input image.

When the feature maps at different layers
have varying-size receptive fields on the input image, they can be used to detect objects of different sizes.
For example, we can design a neural network where
units of feature maps that are closer to the output layer
have wider receptive fields,
so they can detect larger objects from the input image.

In a nutshell, we can leverage
layerwise representations of images at multiple levels
by deep neural networks
for multiscale object detection.
We will show how this works through a concrete example
in [Single Shot Multibox Detection](#sec_ssd).

### Summary <a id="summary-5" name="summary-5"></a>

* At multiple scales, we can generate anchor boxes with different sizes to detect objects with different sizes.
* By defining the shape of feature maps, we can determine centers of uniformly sampled anchor boxes on any image.
* We use the information of the input image in a certain receptive field to predict the classes and offsets of the anchor boxes that are close to that receptive field on the input image.
* Through deep learning, we can leverage its layerwise representations of images at multiple levels for multiscale object detection.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. According to our discussions in [Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet), deep neural networks learn hierarchical features with increasing levels of abstraction for images. In multiscale object detection, do feature maps at different scales correspond to different levels of abstraction? Why or why not?
1. At the first scale (`fmap_w=4, fmap_h=4`) in the experiments in [Multiscale Anchor Boxes](#subsec_multiscale-anchor-boxes), generate uniformly distributed anchor boxes that may overlap.
1. Given a feature map variable with shape $1 \times c \times h \times w$, where $c$, $h$, and $w$ are the number of channels, height, and width of the feature maps, respectively. How can you transform this variable into the classes and offsets of anchor boxes? What is the shape of the output?
1. Anchors on a coarse grid can miss an object even when their size matches it. Consider square anchors of side $s$ in normalized coordinates, centered on an $f \times f$ grid as `display_anchors` generates them for ratio 1, and a square object of the same side whose center may lie anywhere.
    1. Show that the smallest possible IoU between the object and its nearest anchor is $u^2/(2 - u^2)$ with $u = \max(0, 1 - 1/(2fs))$.
    1. Evaluate this for the three settings $(f, s) = (4, 0.15)$, $(2, 0.4)$, and $(1, 0.8)$ of [Multiscale Anchor Boxes](#subsec_multiscale-anchor-boxes). For $f = 1$, use the fact that the object has to lie inside the image.
    1. How large must $fs$, the anchor side measured in grid steps, be for every such object to have an anchor with IoU at least 0.5, the threshold of `assign_anchor_to_bbox`?
1. Normalize `dog_bbox` and `cat_bbox` from [Object Detection and Bounding Boxes](#sec_bbox) by the width and height of the image. For each of the three settings used with `display_anchors` in this section, compute with `d2l.box_iou` the largest IoU between each animal and the anchors, and report the six values in a table. Which setting fits each animal best? Then pool the 63 anchors of all three settings and label them with `d2l.multibox_target`. How many positive anchors does each animal get, and which step of the assignment algorithm in [Labeling Anchor Boxes in Training Data](#subsec_labeling-anchor-boxes) produces them?

[Discussions](https://d2l.discourse.group/t/1607)

## The Object Detection Dataset <a id="sec_object-detection-dataset" name="sec_object-detection-dataset"></a>

There is no small dataset such as MNIST and Fashion-MNIST in the field of object detection.
In order to quickly demonstrate object detection models,
we collected and labeled a small dataset.
First, we took photos of free bananas from our office
and generated
1000 banana images with different rotations and sizes.
Then we placed each banana image
at a random position on some background image.
In the end, we labeled bounding boxes for those bananas on the images.

### Downloading the Dataset <a id="downloading-the-dataset" name="downloading-the-dataset"></a>

The banana detection dataset with all the image and
csv label files can be downloaded directly from the Internet.

<a id="object-detection-dataset-downloading-the-dataset-1" name="object-detection-dataset-downloading-the-dataset-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="object-detection-dataset-downloading-the-dataset-3" name="object-detection-dataset-downloading-the-dataset-3"></a>

```python
import os
import pandas as pd
import torchvision
```

<a id="object-detection-dataset-downloading-the-dataset-2" name="object-detection-dataset-downloading-the-dataset-2"></a>

```python
#@save
d2l.DATA_HUB['banana-detection'] = (
    d2l.DATA_URL + 'banana-detection.zip',
    '5de26c8fce5ccdea9f91267273464dc968d20d72')
```

### Reading the Dataset <a id="reading-the-dataset-2" name="reading-the-dataset-2"></a>

We are going to read the banana detection dataset in the `read_data_bananas`
function below.
The dataset includes a csv file for
object class labels and
ground-truth bounding box coordinates
at the upper-left and lower-right corners.

<a id="object-detection-dataset-reading-the-dataset-1" name="object-detection-dataset-reading-the-dataset-1"></a>

```python
#@save
def read_data_bananas(is_train=True):
    """Read the banana detection dataset images and labels."""
    data_dir = d2l.download_extract('banana-detection')
    csv_fname = os.path.join(data_dir, 'bananas_train' if is_train
                             else 'bananas_val', 'label.csv')
    csv_data = pd.read_csv(csv_fname)
    csv_data = csv_data.set_index('img_name')
    images, targets = [], []
    for img_name, target in csv_data.iterrows():
        images.append(torchvision.io.read_image(
            os.path.join(data_dir, 'bananas_train' if is_train else
                         'bananas_val', 'images', f'{img_name}')))
        # Here `target` contains (class, upper-left x, upper-left y,
        # lower-right x, lower-right y), where all the images have the same
        # banana class (index 0)
        targets.append(list(target))
    return images, torch.tensor(targets).unsqueeze(1) / 256
```

By using the `read_data_bananas` function to read images and labels,
the following `BananasDataset` class
will allow us to create a customized dataset class
for loading the banana detection dataset.

<a id="object-detection-dataset-reading-the-dataset-2" name="object-detection-dataset-reading-the-dataset-2"></a>

```python
#@save
class BananasDataset(torch.utils.data.Dataset):
    """A customized dataset to load the banana detection dataset."""
    def __init__(self, is_train):
        self.features, self.labels = read_data_bananas(is_train)
        print('read ' + str(len(self.features)) + (f' training examples' if
              is_train else f' validation examples'))

    def __getitem__(self, idx):
        return (self.features[idx].float(), self.labels[idx])

    def __len__(self):
        return len(self.features)
```

Finally, we define
the `load_data_bananas` function to return two
data iterator instances for both the training and test sets.
For the test dataset,
there is no need to read it in random order.

<a id="object-detection-dataset-reading-the-dataset-3" name="object-detection-dataset-reading-the-dataset-3"></a>

```python
#@save
def load_data_bananas(batch_size):
    """Load the banana detection dataset."""
    train_iter = torch.utils.data.DataLoader(BananasDataset(is_train=True),
                                             batch_size, shuffle=True)
    val_iter = torch.utils.data.DataLoader(BananasDataset(is_train=False),
                                           batch_size)
    return train_iter, val_iter
```

Let's read a minibatch and print the shapes of
both images and labels in this minibatch.
The shape of the image minibatch
looks familiar:
it is the same as in our earlier image classification tasks.
The shape of the label minibatch is
(batch size, $m$, 5),
where $m$ is the largest possible number of bounding boxes
that any image has in the dataset.

The image minibatch has the shape (batch size, number of channels, height, width).

Although computation in minibatches is more efficient,
it requires that all the image examples
contain the same number of bounding boxes to form a minibatch via concatenation.
In general,
images may have a varying number of bounding boxes;
thus,
images with fewer than $m$ bounding boxes
will be padded with illegal bounding boxes
until $m$ is reached.
Then
the label of each bounding box is represented by an array of length 5.
The first element in the array is the class of the object in the bounding box,
where -1 indicates an illegal bounding box for padding.
The remaining four elements of the array are
the ($x$, $y$)-coordinate values
of the upper-left corner and the lower-right corner
of the bounding box (the range is between 0 and 1).
For the banana dataset,
since there is only one bounding box on each image,
we have $m=1$.

<a id="object-detection-dataset-reading-the-dataset-4" name="object-detection-dataset-reading-the-dataset-4"></a>

```python
batch_size, edge_size = 32, 256
train_iter, _ = load_data_bananas(batch_size)
batch = next(iter(train_iter))
batch[0].shape, batch[1].shape
```

### Demonstration <a id="demonstration" name="demonstration"></a>

Let's demonstrate ten images with their labeled ground-truth bounding boxes.
We can see that the rotations, sizes, and positions of bananas vary across all these images.
Of course, this is just a simple artificial dataset.
In practice, real-world datasets are usually much more complicated.

<a id="object-detection-dataset-demonstration" name="object-detection-dataset-demonstration"></a>

```python
imgs = (batch[0][:10].permute(0, 2, 3, 1)) / 255
axes = d2l.show_images(imgs, 2, 5, scale=2)
for ax, label in zip(axes, batch[1][:10]):
    d2l.show_bboxes(ax, [label[0][1:5] * edge_size], colors=['w'])
```

### Summary <a id="summary-6" name="summary-6"></a>

* The banana detection dataset we collected can be used to demonstrate object detection models.
* The data loading for object detection is similar to that for image classification. However, in object detection the labels also contain information of ground-truth bounding boxes, which is missing in image classification.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. Demonstrate other images with ground-truth bounding boxes in the banana detection dataset. How do they differ with respect to bounding boxes and objects?
1. Say that we want to apply data augmentation, such as random cropping, to object detection. How can it be different from that in image classification? Hint: what if a cropped image only contains a small portion of an object?
1. Compute the width, height, aspect ratio (width divided by height), and area of every training box returned by `read_data_bananas`, in units of the image size. Plot their histograms and report the minimum, median, and maximum of each. Then generate one anchor per position (size 0.2, ratio 1) with `d2l.multibox_prior` on feature maps of size $4 \times 4$, $8 \times 8$, $16 \times 16$, and $32 \times 32$, and use `d2l.box_iou` to report for each the fraction of training boxes whose best anchor has IoU at least 0.5. What is the coarsest feature map that covers at least 99% of the boxes? On the $8 \times 8$ map, how much does adding the sizes and ratios of your choice raise the fraction, compared with halving the grid step?
1. Implement the random crop of problem 2 for the banana dataset: crop a random $192 \times 192$ window from each $256 \times 256$ training image, resize the window back to $256 \times 256$, and shift, clip, and rescale the box label accordingly. Plot a few augmented images with their boxes to check the labels. Report the fraction of training images in which less than half of the banana's area remains inside the window. What label would you give such an image?
1. Images with fewer than $m$ boxes are padded with illegal boxes of class $-1$. Check what the implementation of `multibox_target` in [Anchor Boxes](#sec_anchor) does with such a box: append the row `[-1, 0, 0, 0, 0]` to the dog and cat labels of the example in [Labeling Anchor Boxes in Training Data](#subsec_labeling-anchor-boxes), and compare the returned class labels, masks, and offsets with and without it.
    1. Which anchor does the loop in `assign_anchor_to_bbox` assign to the padding box, and why that one?
    1. What class label, mask, and offset label does that anchor receive, and how would they affect the loss of a detector trained on these labels?
    1. Modify `multibox_target` so that it ignores padding boxes, and check that its output then matches the unpadded case.

[Discussions](https://d2l.discourse.group/t/1608)

## Single Shot Multibox Detection <a id="sec_ssd" name="sec_ssd"></a>

In [Object Detection and Bounding Boxes](#sec_bbox)--[The Object Detection Dataset](#sec_object-detection-dataset),
we introduced bounding boxes, anchor boxes,
multiscale object detection, and the dataset for object detection.
Now we are ready to use such background
knowledge to design an object detection model:
single shot multibox detection
(SSD) (Liu et al., 2016).
This model is simple, fast, and widely used.
Although this is just one of vast amounts of
object detection models,
some of the design principles
and implementation details in this section
are also applicable to other models.

### Model <a id="model" name="model"></a>

[Figure: As a multiscale object detection model, single-shot multibox…](#fig_ssd) provides an overview of
the design of single-shot multibox detection.
This model mainly consists of
a base network
followed by
several multiscale feature map blocks.
The base network
is for extracting features from the input image,
so it can use a deep CNN.
For example,
the original single-shot multibox detection paper
adopts a VGG network truncated before the
classification layer (Liu et al., 2016),
while ResNet has also been commonly used.
Through our design
we can make the base network output
larger feature maps
so as to generate more anchor boxes
for detecting smaller objects.
Subsequently,
each multiscale feature map block
reduces (e.g., by half)
the height and width of the feature maps
from the previous block,
and enables each unit
of the feature maps
to increase its receptive field on the input image.

Recall the design
of multiscale object detection
through layerwise representations of images by
deep neural networks
in [Multiscale Object Detection](#sec_multiscale-object-detection).
Since
multiscale feature maps closer to the top of [Figure: As a multiscale object detection model, single-shot multibox…](#fig_ssd)
are smaller but have larger receptive fields,
they are suitable for detecting
fewer but larger objects.

In a nutshell,
via its base network and several multiscale feature map blocks,
single-shot multibox detection
generates a varying number of anchor boxes with different sizes,
and detects varying-size objects
by predicting classes and offsets
of these anchor boxes (thus the bounding boxes);
this is therefore a multiscale object detection model.

![As a multiscale object detection model, single-shot multibox detection mainly consists of a base network followed by several multiscale feature map blocks.](img/ssd.svg)

<a id="fig_ssd" name="fig_ssd"></a>

In the following,
we will describe the implementation details
of different blocks in [Figure: As a multiscale object detection model, single-shot multibox…](#fig_ssd). To begin with, we discuss how to implement
the class and bounding box prediction.

#### Class Prediction Layer <a id="class-prediction-layer" name="class-prediction-layer"></a>

Let the number of object classes be $q$.
Then anchor boxes have $q+1$ classes,
where class 0 is background.
At some scale,
suppose that the height and width of feature maps
are $h$ and $w$, respectively.
When $a$ anchor boxes
are generated with
each spatial position of these feature maps as their center,
a total of $hwa$ anchor boxes need to be classified.
This often makes classification with fully connected layers infeasible due to likely
heavy parametrization costs.
Recall how we used channels of
convolutional layers
to predict classes in [NiN: $1 \times 1$ Convolutions and Global Average Pooling](12_chapter_convolutional-modern.md#sec_nin).
Single-shot multibox detection uses the
same technique to reduce model complexity.

Specifically,
the class prediction layer uses a convolutional layer
without altering width or height of feature maps.
In this way,
there can be a one-to-one correspondence
between outputs and inputs
at the same spatial dimensions (width and height)
of feature maps.
More concretely,
channels of the output feature maps
at any spatial position ($x$, $y$)
represent class predictions
for all the anchor boxes centered on
($x$, $y$) of the input feature maps.
To produce valid predictions,
there must be $a(q+1)$ output channels,
where for the same spatial position
the output channel with index $i(q+1) + j$
represents the prediction of
the class $j$ ($0 \leq j \leq q$)
for the anchor box $i$ ($0 \leq i \lt  a$).

Below we define such a class prediction layer,
specifying $a$ and $q$ via arguments `num_anchors` and `num_classes`, respectively.
This layer uses a $3\times3$ convolutional layer with a
padding of 1.
The width and height of the input and output of this
convolutional layer remain unchanged.

<a id="ssd-class-prediction-layer" name="ssd-class-prediction-layer"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="ssd-class-prediction-layer-1" name="ssd-class-prediction-layer-1"></a>

```python
import torchvision
```

<a id="ssd-class-prediction-layer-2" name="ssd-class-prediction-layer-2"></a>

```python
def cls_predictor(num_inputs, num_anchors, num_classes):
    return nn.Conv2d(num_inputs, num_anchors * (num_classes + 1),
                     kernel_size=3, padding=1)
```

#### Bounding Box Prediction Layer <a id="bounding-box-prediction-layer" name="bounding-box-prediction-layer"></a>

The design of the bounding box prediction layer is similar to that of the class prediction layer.
The only difference lies in the number of outputs for each anchor box:
here we need to predict four offsets rather than $q+1$ classes.

<a id="ssd-bounding-box-prediction-layer" name="ssd-bounding-box-prediction-layer"></a>

```python
def bbox_predictor(num_inputs, num_anchors):
    return nn.Conv2d(num_inputs, num_anchors * 4, kernel_size=3, padding=1)
```

#### Concatenating Predictions for Multiple Scales <a id="concatenating-predictions-for-multiple-scales" name="concatenating-predictions-for-multiple-scales"></a>

As we mentioned, single-shot multibox detection
uses multiscale feature maps to generate anchor boxes and predict their classes and offsets.
At different scales,
the shapes of feature maps
or the numbers of anchor boxes centered on the same unit
may vary.
Therefore,
shapes of the prediction outputs
at different scales may vary.

In the following example,
we construct feature maps at two different scales,
`Y1` and `Y2`,
for the same minibatch,
where the height and width of `Y2`
are half of those of `Y1`.
Let's take class prediction as an example.
Suppose that
5 and 3 anchor boxes
are generated for every unit in `Y1` and `Y2`, respectively.
Suppose further that
the number of object classes is 10.
For feature maps `Y1` and `Y2`
the numbers of channels in the class prediction outputs
are $5\times(10+1)=55$ and $3\times(10+1)=33$, respectively.

Either output shape is (batch size, number of channels, height, width).

<a id="ssd-concatenating-predictions-for-multiple-scales-1" name="ssd-concatenating-predictions-for-multiple-scales-1"></a>

```python
def forward(x, block):
    return block(x)

Y1 = forward(torch.zeros((2, 8, 20, 20)), cls_predictor(8, 5, 10))
Y2 = forward(torch.zeros((2, 16, 10, 10)), cls_predictor(16, 3, 10))
Y1.shape, Y2.shape
```

As we can see, except for the batch size dimension,
the other three dimensions all have different sizes.
To concatenate these two prediction outputs for more efficient computation,
we will transform these tensors into a more consistent format.

Note that
the channel dimension holds the predictions for
anchor boxes with the same center.

We first move this dimension to the innermost.

Since the batch size remains the same for different scales,
we can transform the prediction output
into a two-dimensional tensor
with shape (batch size, height $\times$ width $\times$ number of channels).
Then we can concatenate
such outputs at different scales
along dimension 1.

<a id="ssd-concatenating-predictions-for-multiple-scales-2" name="ssd-concatenating-predictions-for-multiple-scales-2"></a>

```python
def flatten_pred(pred):
    return torch.flatten(pred.permute(0, 2, 3, 1), start_dim=1)

def concat_preds(preds):
    return torch.cat([flatten_pred(p) for p in preds], dim=1)
```

In this way,
even though `Y1` and `Y2` have different sizes
in channels, heights, and widths,
we can still concatenate these two prediction outputs at two different scales for the same minibatch.

<a id="ssd-concatenating-predictions-for-multiple-scales-3" name="ssd-concatenating-predictions-for-multiple-scales-3"></a>

```python
concat_preds([Y1, Y2]).shape
```

#### Downsampling Block <a id="downsampling-block" name="downsampling-block"></a>

In order to detect objects at multiple scales,
we define the following downsampling block that
halves the height and width of input feature maps.
In fact,
this block applies the design of VGG blocks
in [Stacks of $3 \times 3$ Convolutions](12_chapter_convolutional-modern.md#subsec_vgg-blocks).
More concretely,
each downsampling block consists of
two $3\times3$ convolutional layers with padding of 1
followed by a $2\times2$ max-pooling layer with stride of 2.
As we know, $3\times3$ convolutional layers with padding of 1 do not change the shape of feature maps.
However, the subsequent $2\times2$ max-pooling  reduces the height and width of input feature maps by half.
For both input and output feature maps of this downsampling block,
because $1\times 2+(3-1)+(3-1)=6$,
each unit in the output
has a $6\times6$ receptive field on the input.
Therefore, the downsampling block enlarges the receptive field of each unit in its output feature maps.

<a id="ssd-downsampling-block-1" name="ssd-downsampling-block-1"></a>

```python
def down_sample_blk(in_channels, out_channels):
    blk = []
    for _ in range(2):
        blk.append(nn.Conv2d(in_channels, out_channels,
                             kernel_size=3, padding=1))
        blk.append(nn.BatchNorm2d(out_channels))
        blk.append(nn.ReLU())
        in_channels = out_channels
    blk.append(nn.MaxPool2d(2))
    return nn.Sequential(*blk)
```

In the following example, our constructed downsampling block changes the number of input channels and halves the height and width of the input feature maps.

<a id="ssd-downsampling-block-2" name="ssd-downsampling-block-2"></a>

```python
forward(torch.zeros((2, 3, 20, 20)), down_sample_blk(3, 10)).shape
```

#### Base Network Block <a id="base-network-block" name="base-network-block"></a>

The base network block is used to extract features from input images.
For simplicity,
we construct a small base network
consisting of three downsampling blocks
that double the number of channels at each block.
Given a $256\times256$ input image,
this base network block outputs $32 \times 32$ feature maps ($256/2^3=32$).

<a id="ssd-base-network-block" name="ssd-base-network-block"></a>

```python
def base_net():
    blk = []
    num_filters = [3, 16, 32, 64]
    for i in range(len(num_filters) - 1):
        blk.append(down_sample_blk(num_filters[i], num_filters[i+1]))
    return nn.Sequential(*blk)

forward(torch.zeros((2, 3, 256, 256)), base_net()).shape
```

#### The Complete Model <a id="the-complete-model" name="the-complete-model"></a>

The complete
single shot multibox detection model
consists of five blocks.
The feature maps produced by each block
are used for both
(i) generating anchor boxes
and (ii) predicting classes and offsets of these anchor boxes.
Among these five blocks,
the first one
is the base network block,
the second to the fourth are
downsampling blocks,
and the last block
uses global max-pooling
to reduce both the height and width to 1.
Technically,
the second to the fifth blocks
are all
those
multiscale feature map blocks
in [Figure: As a multiscale object detection model, single-shot multibox…](#fig_ssd).

<a id="ssd-the-complete-model-1" name="ssd-the-complete-model-1"></a>

```python
def get_blk(i):
    if i == 0:
        blk = base_net()
    elif i == 1:
        blk = down_sample_blk(64, 128)
    elif i == 4:
        blk = nn.AdaptiveMaxPool2d((1,1))
    else:
        blk = down_sample_blk(128, 128)
    return blk
```

Now we define the forward propagation
for each block.
Different from
in image classification tasks,
outputs here include
(i) CNN feature maps `Y`,
(ii) anchor boxes generated using `Y` at the current scale,
and (iii) classes and offsets predicted (based on `Y`)
for these anchor boxes.

<a id="ssd-the-complete-model-2" name="ssd-the-complete-model-2"></a>

```python
def blk_forward(X, blk, size, ratio, cls_predictor, bbox_predictor):
    Y = blk(X)
    anchors = d2l.multibox_prior(Y, sizes=size, ratios=ratio)
    cls_preds = cls_predictor(Y)
    bbox_preds = bbox_predictor(Y)
    return (Y, anchors, cls_preds, bbox_preds)
```

Recall that
in [Figure: As a multiscale object detection model, single-shot multibox…](#fig_ssd)
a multiscale feature map block
that is closer to the top
is for detecting larger objects;
thus, it needs to generate larger anchor boxes.
In the above forward propagation,
at each multiscale feature map block
we pass in a list of two scale values
via the `sizes` argument
of the invoked `multibox_prior` function (described in [Anchor Boxes](#sec_anchor)).
In the following,
the interval between 0.2 and 1.05
is split evenly
into five sections to determine the
smaller scale values at the five blocks: 0.2, 0.37, 0.54, 0.71, and 0.88.
Then their larger scale values
are given by
$\sqrt{0.2 \times 0.37} = 0.272$, $\sqrt{0.37 \times 0.54} = 0.447$, and so on.

<a id="ssd-the-complete-model-3" name="ssd-the-complete-model-3"></a>

```python
sizes = [[0.2, 0.272], [0.37, 0.447], [0.54, 0.619], [0.71, 0.79],
         [0.88, 0.961]]
ratios = [[1, 2, 0.5]] * 5
num_anchors = len(sizes[0]) + len(ratios[0]) - 1
```

Now we can define the complete model `TinySSD` as follows.

<a id="ssd-the-complete-model-4" name="ssd-the-complete-model-4"></a>

```python
class TinySSD(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super(TinySSD, self).__init__(**kwargs)
        self.num_classes = num_classes
        idx_to_in_channels = [64, 128, 128, 128, 128]
        for i in range(5):
            # Equivalent to the assignment statement `self.blk_i = get_blk(i)`
            setattr(self, f'blk_{i}', get_blk(i))
            setattr(self, f'cls_{i}', cls_predictor(idx_to_in_channels[i],
                                                    num_anchors, num_classes))
            setattr(self, f'bbox_{i}', bbox_predictor(idx_to_in_channels[i],
                                                      num_anchors))

    def forward(self, X):
        anchors, cls_preds, bbox_preds = [None] * 5, [None] * 5, [None] * 5
        for i in range(5):
            # Here `getattr(self, 'blk_%d' % i)` accesses `self.blk_i`
            X, anchors[i], cls_preds[i], bbox_preds[i] = blk_forward(
                X, getattr(self, f'blk_{i}'), sizes[i], ratios[i],
                getattr(self, f'cls_{i}'), getattr(self, f'bbox_{i}'))
        anchors = torch.cat(anchors, dim=1)
        cls_preds = concat_preds(cls_preds)
        cls_preds = cls_preds.reshape(
            cls_preds.shape[0], -1, self.num_classes + 1)
        bbox_preds = concat_preds(bbox_preds)
        return anchors, cls_preds, bbox_preds
```

We create a model instance
and use it to perform forward propagation
on a minibatch of $256 \times 256$ images `X`.

As shown earlier in this section,
the first block outputs $32 \times 32$ feature maps.
Recall that
the second to fourth downsampling blocks
halve the height and width
and the fifth block uses global pooling.
Since 4 anchor boxes
are generated for each unit along spatial dimensions
of feature maps,
at all the five scales
a total of $(32^2 + 16^2 + 8^2 + 4^2 + 1)\times 4 = 5444$ anchor boxes are generated for each image.

<a id="ssd-the-complete-model-5" name="ssd-the-complete-model-5"></a>

```python
net = TinySSD(num_classes=1)
X = torch.zeros((32, 3, 256, 256))
anchors, cls_preds, bbox_preds = net(X)

print('output anchors:', anchors.shape)
print('output class preds:', cls_preds.shape)
print('output bbox preds:', bbox_preds.shape)
```

### Training <a id="training" name="training"></a>

Now we will explain
how to train the single shot multibox detection model
for object detection.

#### Reading the Dataset and Initializing the Model <a id="reading-the-dataset-and-initializing-the-model" name="reading-the-dataset-and-initializing-the-model"></a>

To begin with,
let's read
the banana detection dataset
described in [The Object Detection Dataset](#sec_object-detection-dataset).

<a id="ssd-reading-the-dataset-and-initializing-the-model-1" name="ssd-reading-the-dataset-and-initializing-the-model-1"></a>

```python
batch_size = 32
train_iter, _ = d2l.load_data_bananas(batch_size)
```

There is only one class in the banana detection dataset. After defining the model,
we need to initialize its parameters and define
the optimization algorithm.

<a id="ssd-reading-the-dataset-and-initializing-the-model-2" name="ssd-reading-the-dataset-and-initializing-the-model-2"></a>

```python
device, net = d2l.try_gpu(), TinySSD(num_classes=1)
trainer = torch.optim.SGD(net.parameters(), lr=0.2, weight_decay=5e-4)
```

#### Defining Loss and Evaluation Functions <a id="defining-loss-and-evaluation-functions" name="defining-loss-and-evaluation-functions"></a>

Object detection has two types of losses.
The first loss concerns classes of anchor boxes:
its computation
can simply reuse
the cross-entropy loss function
that we used for image classification.
The second loss
concerns offsets of positive (non-background) anchor boxes:
this is a regression problem.
For this regression problem,
however,
here we do not use the squared loss
described in [Squared Loss and Gaussian Noise](07_chapter_linear-regression-01-linear-regression.md#subsec_normal_distribution_and_squared_loss).
Instead,
we use the $\ell_1$ norm loss,
the absolute value of the difference between
the prediction and the ground-truth.
The mask variable `bbox_masks` filters out
negative anchor boxes and illegal (padded)
anchor boxes in the loss calculation.
In the end, we sum up
the anchor box class loss
and the anchor box offset loss
to obtain the loss function for the model.

<a id="ssd-defining-loss-and-evaluation-functions-1" name="ssd-defining-loss-and-evaluation-functions-1"></a>

```python
cls_loss = nn.CrossEntropyLoss(reduction='none')
bbox_loss = nn.L1Loss(reduction='none')

def calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels, bbox_masks):
    batch_size, num_classes = cls_preds.shape[0], cls_preds.shape[2]
    cls = cls_loss(cls_preds.reshape(-1, num_classes),
                   cls_labels.reshape(-1)).reshape(batch_size, -1).mean(dim=1)
    bbox = bbox_loss(bbox_preds * bbox_masks,
                     bbox_labels * bbox_masks).mean(dim=1)
    return cls + bbox
```

We can use accuracy to evaluate the classification results.
Due to the used $\ell_1$ norm loss for the offsets,
we use the *mean absolute error* to evaluate the
predicted bounding boxes.
These prediction results are obtained
from the generated anchor boxes and the
predicted offsets for them.

<a id="ssd-defining-loss-and-evaluation-functions-2" name="ssd-defining-loss-and-evaluation-functions-2"></a>

```python
def cls_eval(cls_preds, cls_labels):
    # Because the class prediction results are on the final dimension,
    # `argmax` needs to specify this dimension
    return float((cls_preds.argmax(dim=-1).type(
        cls_labels.dtype) == cls_labels).sum())

def bbox_eval(bbox_preds, bbox_labels, bbox_masks):
    return float((torch.abs((bbox_labels - bbox_preds) * bbox_masks)).sum())
```

#### Training the Model <a id="training-the-model" name="training-the-model"></a>

When training the model,
we need to generate multiscale anchor boxes (`anchors`)
and predict their classes (`cls_preds`) and offsets (`bbox_preds`) in the forward propagation.
Then we label the classes (`cls_labels`) and offsets (`bbox_labels`) of such generated anchor boxes
based on the label information `Y`.
Finally, we calculate the loss function
using the predicted and labeled values
of the classes and offsets.
For concise implementations,
evaluation of the test dataset is omitted here.

<a id="ssd-training-the-model" name="ssd-training-the-model"></a>

```python
num_epochs, timer = 20, d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                        legend=['class error', 'bbox mae'])
net = net.to(device)
for epoch in range(num_epochs):
    # Sum of training accuracy, no. of examples in sum of training accuracy,
    # Sum of absolute error, no. of examples in sum of absolute error
    metric = d2l.Accumulator(4)
    net.train()
    for features, target in train_iter:
        timer.start()
        trainer.zero_grad()
        X, Y = features.to(device), target.to(device)
        # Generate multiscale anchor boxes and predict their classes and
        # offsets
        anchors, cls_preds, bbox_preds = net(X)
        # Label the classes and offsets of these anchor boxes
        bbox_labels, bbox_masks, cls_labels = d2l.multibox_target(anchors, Y)
        # Calculate the loss function using the predicted and labeled values
        # of the classes and offsets
        l = calc_loss(cls_preds, cls_labels, bbox_preds, bbox_labels,
                      bbox_masks)
        l.mean().backward()
        trainer.step()
        metric.add(cls_eval(cls_preds, cls_labels), cls_labels.numel(),
                   bbox_eval(bbox_preds, bbox_labels, bbox_masks),
                   bbox_labels.numel())
    cls_err, bbox_mae = 1 - metric[0] / metric[1], metric[2] / metric[3]
    animator.add(epoch + 1, (cls_err, bbox_mae))
print(f'class err {cls_err:.2e}, bbox mae {bbox_mae:.2e}')
print(f'{len(train_iter.dataset) / timer.stop():.1f} examples/sec on '
      f'{str(device)}')
```

### Prediction <a id="prediction" name="prediction"></a>

During prediction,
the goal is to detect all the objects of interest
on the image.
Below
we read and resize a test image,
converting it to
a four-dimensional tensor that is
required by convolutional layers.

<a id="ssd-prediction-1" name="ssd-prediction-1"></a>

```python
X = torchvision.io.read_image('../img/banana.jpg').unsqueeze(0).float()
img = X.squeeze(0).permute(1, 2, 0).long()
```

Using the `multibox_detection` function below,
the predicted bounding boxes
are obtained
from the anchor boxes and their predicted offsets.
Then non-maximum suppression is used
to remove similar predicted bounding boxes.

<a id="ssd-prediction-2" name="ssd-prediction-2"></a>

```python
def predict(X):
    net.eval()
    anchors, cls_preds, bbox_preds = net(X.to(device))
    cls_probs = F.softmax(cls_preds, dim=2).permute(0, 2, 1)
    output = d2l.multibox_detection(cls_probs, bbox_preds, anchors)
    idx = [i for i, row in enumerate(output[0]) if row[0] != -1]
    return output[0, idx]

output = predict(X)
```

Finally, we display
all the predicted bounding boxes with
confidence 0.9 or above
as output.

<a id="ssd-prediction-3" name="ssd-prediction-3"></a>

```python
def display(img, output, threshold):
    d2l.set_figsize((5, 5))
    fig = d2l.plt.imshow(img)
    for row in output:
        score = float(row[1])
        if score < threshold:
            continue
        h, w = img.shape[:2]
        bbox = [row[2:6] * torch.tensor((w, h, w, h), device=row.device)]
        d2l.show_bboxes(fig.axes, bbox, '%.2f' % score, 'w')

display(img, output.cpu(), threshold=0.9)
```

### Summary <a id="summary-7" name="summary-7"></a>

* Single shot multibox detection is a multiscale object detection model. Via its base network and several multiscale feature map blocks, single-shot multibox detection generates a varying number of anchor boxes with different sizes, and detects varying-size objects by predicting classes and offsets of these anchor boxes (thus the bounding boxes).
* When training the single-shot multibox detection model, the loss function is calculated based on the predicted and labeled values of the anchor box classes and offsets.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. Can you improve the single-shot multibox detection by improving the loss function? For example, replace $\ell_1$ norm loss with smooth $\ell_1$ norm loss for the predicted offsets. This loss function uses a square function around zero for smoothness, which is controlled by the hyperparameter $\sigma$:

$$
f(x) =
    \begin{cases}
    (\sigma x)^2/2,& \textrm{if }|x| \lt  1/\sigma^2\\
    |x|-0.5/\sigma^2,& \textrm{otherwise}
    \end{cases}
$$

When $\sigma$ is very large, this loss is similar to the $\ell_1$ norm loss. When its value is smaller, the loss function is smoother.

<a id="ssd-exercises-1" name="ssd-exercises-1"></a>

```python
def smooth_l1(data, scalar):
    out = []
    for i in data:
        if abs(i) < 1 / (scalar ** 2):
            out.append(((scalar * i) ** 2) / 2)
        else:
            out.append(abs(i) - 0.5 / (scalar ** 2))
    return torch.tensor(out)

sigmas = [10, 1, 0.5]
lines = ['-', '--', '-.']
x = torch.arange(-2, 2, 0.1)
d2l.set_figsize()

for l, s in zip(lines, sigmas):
    y = smooth_l1(x, scalar=s)
    d2l.plt.plot(x, y, l, label='sigma=%.1f' % s)
d2l.plt.legend();
```

Besides, in the experiment we used cross-entropy loss for class prediction:
denoting by $p_j$ the predicted probability for the ground-truth class $j$, the cross-entropy loss is $-\log p_j$. We can also use the focal loss
(Lin et al., 2017): given hyperparameters $\gamma \gt  0$
and $\alpha \gt  0$, this loss is defined as:

$$ - \alpha (1-p_j)^{\gamma} \log p_j.$$

As we can see, increasing $\gamma$
can effectively reduce the relative loss
for well-classified examples (e.g., $p_j \gt  0.5$)
so the training
can focus more on those difficult examples that are misclassified.

<a id="ssd-exercises-2" name="ssd-exercises-2"></a>

```python
def focal_loss(gamma, x):
    return -(1 - x) ** gamma * torch.log(x)

x = torch.arange(0.01, 1, 0.01)
for l, gamma in zip(lines, [0, 1, 5]):
    y = d2l.plt.plot(x, focal_loss(gamma, x), l, label='gamma=%.1f' % gamma)
d2l.plt.legend();
```

2. Due to space limitations, we have omitted some implementation details of the single shot multibox detection model in this section. Can you further improve the model in the following aspects:
    1. When an object is much smaller compared with the image, the model could resize the input image bigger.
    1. There are typically a vast number of negative anchor boxes. To make the class distribution more balanced, we could downsample negative anchor boxes.
    1. In the loss function, assign different weight hyperparameters to the class loss and the offset loss.
    1. Use other methods to evaluate the object detection model, such as those in the single shot multibox detection paper (Liu et al., 2016).
1. Apply `d2l.multibox_target` to the anchors returned by `net` and to one minibatch of labels from `train_iter`, and count the positive (non-background) anchors of each image. What fraction of the 5444 anchors is positive? Compute the class error of a trivial model that labels every anchor as background, and compare it with the class error printed after training. What does the comparison say about class error as a measure of detection quality?
1. The text shows that one downsampling block gives each output unit a $6 \times 6$ receptive field. Extend the calculation to `TinySSD` with a $256 \times 256$ input, where `blk_0` consists of three downsampling blocks. A layer with kernel size $k$ and stride $s$ enlarges the receptive field by $k-1$ times the accumulated stride $j$ of its input and multiplies $j$ by $s$. For the outputs of `blk_0` to `blk_3`, compute the stride $j$ in input pixels and the receptive field of one unit of the $3 \times 3$ prediction layers applied to them. Compare each receptive field with the anchor sizes at that scale ($256$ times the entries of `sizes`). At which scales is the receptive field smaller than the largest anchor it has to classify? Why does `blk_4` need no such calculation?
1. The training loop omits evaluation. `d2l.load_data_bananas` also returns an iterator over the 100 validation images, each of which contains one banana. For each validation image, take the box with the highest confidence among the outputs of `predict` and compute its IoU with the ground-truth box using `d2l.box_iou`. Report the mean IoU and the fraction of images whose IoU is at least 0.5, and draw the three images with the lowest IoU together with both boxes. What do these failures have in common?

[Discussions](https://d2l.discourse.group/t/1604)

## Region-based CNNs (R-CNNs) <a id="sec_rcnn" name="sec_rcnn"></a>

Besides single shot multibox detection
described in [Single Shot Multibox Detection](#sec_ssd),
region-based CNNs or regions with CNN features (R-CNNs)
are also among many pioneering
approaches of
applying
deep learning to object detection
(Girshick et al., 2014).
In this section, we will introduce
the R-CNN and its series of improvements: the fast R-CNN
(Girshick, 2015), the faster R-CNN (Ren et al., 2015), and the mask R-CNN
(He et al., 2017).
Due to limited space, we will only
focus on the design of these models.

### R-CNNs <a id="r-cnns" name="r-cnns"></a>

The *R-CNN* first extracts
many (e.g., 2000) *region proposals*
from the input image
(e.g., anchor boxes can also be considered
as region proposals),
labeling their classes and bounding boxes (e.g., offsets).
(Girshick et al., 2014)
Then a CNN is used to
perform forward propagation on each region proposal
to extract its features.
Next, features of each region proposal
are used for
predicting the class and bounding box
of this region proposal.

![The R-CNN model.](img/r-cnn.svg)

<a id="fig_r-cnn" name="fig_r-cnn"></a>

[Figure: The R-CNN model](#fig_r-cnn) shows the R-CNN model. More concretely, the R-CNN consists of the following four steps:

1. Perform *selective search* to extract multiple high-quality region proposals on the input image (Uijlings et al., 2013). These proposed regions are usually selected at multiple scales with different shapes and sizes. Each region proposal will be labeled with a class and a ground-truth bounding box.
1. Choose a pretrained CNN and truncate it before the output layer. Resize each region proposal to the input size required by the network, and output the extracted features for the region proposal through forward propagation.
1. Take the extracted features and labeled class of each region proposal as an example. Train multiple support vector machines to classify objects, where each support vector machine individually determines whether the example contains a specific class.
1. Take the extracted features and labeled bounding box of each region proposal as an example. Train a linear regression model to predict the ground-truth bounding box.

Although the R-CNN model uses pretrained CNNs to effectively extract image features,
it is slow.
Imagine that we select
thousands of region proposals from a single input image:
this requires thousands of
CNN forward propagations to perform object detection.
This massive
computing load makes it infeasible to
widely use R-CNNs in real-world applications.

### Fast R-CNN <a id="fast-r-cnn" name="fast-r-cnn"></a>

The main performance bottleneck of
an R-CNN lies in
the independent CNN forward propagation
for each region proposal,
without sharing computation.
Since these regions usually have
overlaps,
independent feature extractions lead to
much repeated computation.
One of the major improvements of
the *fast R-CNN* from the
R-CNN is that
the CNN forward propagation
is only performed on
the entire image (Girshick, 2015).

![The fast R-CNN model.](img/fast-rcnn.svg)

<a id="fig_fast_r-cnn" name="fig_fast_r-cnn"></a>

[Figure: The fast R-CNN model](#fig_fast_r-cnn) describes the fast R-CNN model. Its major computations are as follows:

1. Compared with the R-CNN, in the fast R-CNN the input of the CNN for feature extraction is the entire image, rather than individual region proposals. Moreover, this CNN is trainable. Given an input image, let the shape of the CNN output be $1 \times c \times h_1 \times w_1$.
1. Suppose that selective search generates $n$ region proposals. These region proposals (of different shapes) mark regions of interest (of different shapes) on the CNN output. Then these regions of interest further extract features of the same shape (say height $h_2$ and width $w_2$ are specified) in order to be easily concatenated. To achieve this, the fast R-CNN introduces the *region of interest (RoI) pooling* layer: the CNN output and region proposals are input into this layer, outputting concatenated features of shape $n \times c \times h_2 \times w_2$ that are further extracted for all the region proposals.
1. Using a fully connected layer, transform the concatenated features into an output of shape $n \times d$, where $d$ depends on the model design.
1. Predict the class and bounding box for each of the $n$ region proposals. More concretely, in class and bounding box prediction, transform the fully connected layer output into an output of shape $n \times q$ ($q$ is the number of classes) and an output of shape $n \times 4$, respectively. The class prediction uses softmax regression.

The region of interest pooling layer proposed in the fast R-CNN is different from the pooling layer introduced in [Section 6.5](11_chapter_convolutional-neural-networks.md#sec_pooling).
In the pooling layer,
we indirectly control the output shape
by specifying sizes of
the pooling window, padding, and stride.
In contrast,
we can directly specify the output shape
in the region of interest pooling layer.

For example, let's specify
the output height and width
for each region as $h_2$ and $w_2$, respectively.
For any region of interest window
of shape $h \times w$,
this window is divided into a $h_2 \times w_2$ grid
of subwindows,
where the shape of each subwindow is approximately
$(h/h_2) \times (w/w_2)$.
In practice,
the height and width of any subwindow shall be rounded up, and the largest element shall be used as output of the subwindow.
Therefore, the region of interest pooling layer can extract features of the same shape
even when regions of interest have different shapes.

As an illustrative example,
in [Figure: A $2\times 2$ region of interest pooling layer](#fig_roi),
the upper-left $3\times 3$ region of interest
is selected on a $4 \times 4$ input.
For this region of interest,
we use a $2\times 2$ region of interest pooling layer to obtain
a $2\times 2$ output.
Note that
each of the four divided subwindows
contains elements
0, 1, 4, and 5 (5 is the maximum);
2 and 6 (6 is the maximum);
8 and 9 (9 is the maximum);
and 10.

![A $2\times 2$ region of interest pooling layer.](img/roi.svg)

<a id="fig_roi" name="fig_roi"></a>

Below we demonstrate the computation of the region of interest pooling layer. Suppose that the height and width of the CNN-extracted features `X` are both 4, and there is only a single channel.

<a id="rcnn-fast-r-cnn-1" name="rcnn-fast-r-cnn-1"></a>

```python
import torch
import torchvision

X = torch.arange(16.).reshape(1, 1, 4, 4)
X
```

Let's further suppose
that  the height and width of the input image are both 40 pixels and that selective search generates two region proposals on this image.
Each region proposal
is expressed as five elements:
its object class followed by the $(x, y)$-coordinates of its upper-left and lower-right corners.

<a id="rcnn-fast-r-cnn-2" name="rcnn-fast-r-cnn-2"></a>

```python
rois = torch.Tensor([[0, 0, 0, 20, 20], [0, 0, 10, 30, 30]])
```

Because the height and width of `X` are $1/10$ of the height and width of the input image,
the coordinates of the two region proposals
are multiplied by 0.1 according to the specified `spatial_scale` argument.
Then the two regions of interest are marked on `X` as `X[:, :, 0:3, 0:3]` and `X[:, :, 1:4, 0:4]`, respectively.
Finally in the $2\times 2$ region of interest pooling,
each region of interest is divided
into a grid of sub-windows to
further extract features of the same shape $2\times 2$.

<a id="rcnn-fast-r-cnn-3" name="rcnn-fast-r-cnn-3"></a>

```python
torchvision.ops.roi_pool(X, rois, output_size=(2, 2), spatial_scale=0.1)
```

### Faster R-CNN <a id="faster-r-cnn" name="faster-r-cnn"></a>

To be more accurate in object detection,
the fast R-CNN model
usually has to generate
a lot of region proposals in selective search.
To reduce region proposals
without loss of accuracy,
the *faster R-CNN*
proposes to replace selective search with a *region proposal network* (Ren et al., 2015).

![The faster R-CNN model.](img/faster-rcnn.svg)

<a id="fig_faster_r-cnn" name="fig_faster_r-cnn"></a>

[Figure: The faster R-CNN model](#fig_faster_r-cnn) shows the faster R-CNN model. Compared with the fast R-CNN,
the faster R-CNN only changes
the region proposal method
from selective search to a region proposal network.
The rest of the model remains
unchanged.
The region proposal network
works in the following steps:

1. Use a $3\times 3$ convolutional layer with padding of 1 to transform the CNN output to a new output with $c$ channels. In this way, each unit along the spatial dimensions of the CNN-extracted feature maps gets a new feature vector of length $c$.
1. Centered on each pixel of the feature maps, generate multiple anchor boxes of different scales and aspect ratios and label them.
1. Using the length-$c$ feature vector at the center of each anchor box, predict the binary class (background or objects) and bounding box for this anchor box.
1. Consider those predicted bounding boxes whose  predicted classes are objects. Remove overlapped results using non-maximum suppression. The remaining  predicted bounding boxes for objects are the region proposals required by the region of interest pooling layer.

It is worth noting that,
as part of the faster R-CNN model,
the region
proposal network is jointly trained
with the rest of the model.
In other words, the objective function of
the faster R-CNN includes
not only the class and bounding box prediction
in object detection,
but also the binary class and bounding box prediction
of anchor boxes in the region proposal network.
As a result of the end-to-end training,
the region proposal network learns
how to generate high-quality region proposals,
so as to stay accurate in object detection
with a reduced number of region proposals
that are learned from data.

### Mask R-CNN <a id="mask-r-cnn" name="mask-r-cnn"></a>

In the training dataset,
if pixel-level positions of object
are also labeled on images,
the *mask R-CNN* can effectively leverage
such detailed labels
to further improve the accuracy of object detection (He et al., 2017).

![The mask R-CNN model.](img/mask-rcnn.svg)

<a id="fig_mask_r-cnn" name="fig_mask_r-cnn"></a>

As shown in [Figure: The mask R-CNN model](#fig_mask_r-cnn),
the mask R-CNN
is modified based on the faster R-CNN.
Specifically,
the mask R-CNN replaces the
region of interest pooling layer with the
*region of interest (RoI) alignment* layer.
This region of interest alignment layer
uses bilinear interpolation
to preserve the spatial information on the feature maps, which is more suitable for pixel-level prediction.
The output of this layer
contains feature maps of the same shape
for all the regions of interest.
They are used
to predict
not only the class and bounding box for each region of interest,
but also the pixel-level position of the object through an additional fully convolutional network.
More details on using a fully convolutional network to predict pixel-level semantics of an image
will be provided
in subsequent sections of this chapter.

### Summary <a id="summary-8" name="summary-8"></a>

* The R-CNN extracts many region proposals from the input image, uses a CNN to perform forward propagation on each region proposal to extract its features, then uses these features to predict the class and bounding box of this region proposal.
* One of the major improvements of  the fast R-CNN from the R-CNN is that the CNN forward propagation is only performed on  the entire image. It also introduces the region of interest pooling layer, so that features of the same shape can be further extracted for regions of interest that have different shapes.
* The faster R-CNN replaces the selective search used in the fast R-CNN with a jointly trained region proposal network, so that the former can stay accurate in object detection with a reduced number of region proposals.
* Based on the faster R-CNN, the mask R-CNN additionally introduces a fully convolutional network, so as to leverage pixel-level labels to further improve the accuracy of object detection.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. Work through region of interest pooling by hand for the two regions `X[:, :, 0:3, 0:3]` and `X[:, :, 1:4, 0:4]` named in the text.
    1. Using the rule that subwindow heights and widths are rounded up, list the elements of the four subwindows of each region and write down the two $2\times 2$ outputs. Compare them with the output of the section's code.
    1. Let $L$ be the sum of the eight pooled values. List the entries of `X` whose partial derivative $\partial L/\partial x_{ij}$ is nonzero, together with the values of these derivatives. Explain why one entry receives a derivative of 2, and check your answer with automatic differentiation.
1. Estimate the cost of the R-CNN family on one $600\times 1000$ image with 2000 region proposals. Assume that the backbone CNN costs about 300 multiply-adds per input pixel, regardless of the image size (roughly the cost of VGG-16), that the R-CNN resizes every proposal to $224\times 224$ before running the backbone on it, and that the fast R-CNN pools each region to a $512\times 7\times 7$ feature and then applies two fully connected layers with 4096 outputs each, as in the VGG networks of [VGG: Blocks as the Unit of Design](12_chapter_convolutional-modern.md#sec_vgg).
    1. Compute the ratio of the backbone cost of the R-CNN to that of the fast R-CNN.
    1. Count the multiply-adds of the two fully connected layers for one region and for all 2000 regions, and compare the total with the backbone cost of the fast R-CNN.
    1. The faster R-CNN keeps about 300 proposals from its region proposal network. Compute its total cost under the same assumptions and state which part of the computation the smaller number of proposals reduces.
1. Can we frame object detection as a single regression problem, such as predicting bounding boxes and class probabilities? You may refer to the design of the YOLO model (Redmon et al., 2016).
1. Compare single shot multibox detection with the methods introduced in this section. What are their major differences? You may refer to Figure 2 of Zhao et al. (2019).
1. The region of interest alignment layer of the mask R-CNN does not round coordinates. Implement a function `roi_align(X, rois, pooled_size, spatial_scale)` that scales each region to real-valued coordinates on the feature map, divides it into a grid of equal subwindows, and outputs the bilinear interpolation of `X` at the center of each subwindow, treating `X[0, 0, i, j]` as the value at the point $(x, y) = (j, i)$.
    1. Apply it to `X` and `rois` of this section and report the two $2\times 2$ outputs. The entries of `X` satisfy $x_{ij} = 4i + j$; check that each output equals $4y + x$ at the center $(x, y)$ of its subwindow, and explain why bilinear interpolation gives this value exactly.
    1. Shift the first region proposal to the right by 2, 4, 6, and 8 pixels in the input image, that is, by 0.2 to 0.8 cells of `X`. Tabulate the outputs of region of interest pooling and of your `roi_align` for each shift. State which of the two changes continuously with the shift, and explain why this matters for predicting pixel-level masks.

[Discussions](https://d2l.discourse.group/t/1409)

## Semantic Segmentation and the Dataset <a id="sec_semantic_segmentation" name="sec_semantic_segmentation"></a>

When discussing object detection tasks
in [Object Detection and Bounding Boxes](#sec_bbox)--[Region-based CNNs (R-CNNs)](#sec_rcnn),
rectangular bounding boxes
are used to label and predict objects in images.
This section will discuss the problem of *semantic segmentation*,
which focuses on how to divide an image into regions belonging to different semantic classes.
Different from object detection,
semantic segmentation
recognizes and understands
what are in images in pixel level:
its labeling and prediction of semantic regions are
in pixel level.
[Figure: Labels of the dog, cat, and background of the image in semantic…](#fig_segmentation) shows the labels
of the dog, cat, and background of the image in semantic segmentation.
Compared with in object detection,
the pixel-level borders labeled
in semantic segmentation are obviously more fine-grained.

![Labels of the dog, cat, and background of the image in semantic segmentation.](img/segmentation.svg)

<a id="fig_segmentation" name="fig_segmentation"></a>

### Image Segmentation and Instance Segmentation <a id="image-segmentation-and-instance-segmentation" name="image-segmentation-and-instance-segmentation"></a>

There are also two important tasks
in the field of computer vision that are similar to semantic segmentation,
namely image segmentation and instance segmentation.
We will briefly
distinguish them from semantic segmentation as follows.

* *Image segmentation* divides an image into several constituent regions. The methods for this type of problem usually make use of the correlation between pixels in the image. It does not need label information about image pixels during training, and it cannot guarantee that the segmented regions will have the semantics that we hope to obtain during prediction. Taking the image in [Figure: Labels of the dog, cat, and background of the image in semantic…](#fig_segmentation) as input, image segmentation may divide the dog into two regions: one covers the mouth and eyes which are mainly black, and the other covers the rest of the body which is mainly yellow.
* *Instance segmentation* is also called *simultaneous detection and segmentation*. It studies how to recognize the pixel-level regions of each object instance in an image. Different from semantic segmentation, instance segmentation needs to distinguish not only semantics, but also different object instances. For example, if there are two dogs in the image, instance segmentation needs to distinguish which of the two dogs a pixel belongs to.

### The Pascal VOC2012 Semantic Segmentation Dataset <a id="the-pascal-voc2012-semantic-segmentation-dataset" name="the-pascal-voc2012-semantic-segmentation-dataset"></a>

One of the most important semantic segmentation dataset
is [Pascal VOC2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).
In the following,
we will take a look at this dataset.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-8"></a>

```python
import os
import torchvision
```

The tar file of the dataset is about 2 GB,
so it may take a while to download the file.
The extracted dataset is located at `../data/VOCdevkit/VOC2012`.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-2"></a>

```python
#@save
d2l.DATA_HUB['voc2012'] = (d2l.DATA_URL + 'VOCtrainval_11-May-2012.tar',
                           '4e443f8a2eca6b1dac8a6c57641b67dd40621a49')

voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
```

After entering the path `../data/VOCdevkit/VOC2012`,
we can see the different components of the dataset.
The `ImageSets/Segmentation` path contains text files
that specify training and test samples,
while the `JPEGImages` and `SegmentationClass` paths
store the input image and label for each example, respectively.
The label here is also in the image format,
with the same size
as its labeled input image.
Besides,
pixels with the same color in any label image belong to the same semantic class.
The following defines the `read_voc_images` function to read all the input images and labels into the memory.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-3"></a>

```python
#@save
def read_voc_images(voc_dir, is_train=True):
    """Read all VOC feature and label images."""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    mode = torchvision.io.image.ImageReadMode.RGB
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'SegmentationClass' ,f'{fname}.png'), mode))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

We draw the first five input images and their labels.
In the label images, white and black represent borders and  background, respectively, while the other colors correspond to different classes.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-4"></a>

```python
n = 5
imgs = train_features[:n] + train_labels[:n]
imgs = [img.permute(1,2,0) for img in imgs]
d2l.show_images(imgs, 2, n);
```

Next, we enumerate
the RGB color values and class names
for all the labels in this dataset.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-5"></a>

```python
#@save
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]

#@save
VOC_CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person',
               'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']
```

With the two constants defined above,
we can conveniently
find the class index for each pixel in a label.
We define the `voc_colormap2label` function
to build the mapping from the above RGB color values
to class indices,
and the `voc_label_indices` function
to map any RGB values to their class indices in this Pascal VOC2012 dataset.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-6"></a>

```python
#@save
def voc_colormap2label():
    """Build the mapping from RGB to class indices for VOC labels."""
    colormap2label = torch.zeros(256 ** 3, dtype=torch.long)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """Map any RGB values in VOC labels to their class indices."""
    colormap = colormap.permute(1, 2, 0).numpy().astype('int32')
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

For example, in the first example image,
the class index for the front part of the airplane is 1,
while the background index is 0.

<a id="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7" name="semantic-segmentation-and-dataset-the-pascal-voc2012-semantic-segmentation-dataset-7"></a>

```python
y = voc_label_indices(train_labels[0], voc_colormap2label())
y[105:115, 130:140], VOC_CLASSES[1]
```

#### Data Preprocessing <a id="data-preprocessing" name="data-preprocessing"></a>

In previous experiments
such as in [Section 7.1](12_chapter_convolutional-modern.md#sec_alexnet)--[GoogLeNet: Multi-Branch Blocks](12_chapter_convolutional-modern.md#sec_googlenet),
images are rescaled
to fit the model's required input shape.
However, in semantic segmentation,
doing so
requires rescaling the predicted pixel classes
back to the original shape of the input image.
Such rescaling may be inaccurate,
especially for segmented regions with different classes. To avoid this issue,
we crop the image to a *fixed* shape instead of rescaling. Specifically, using random cropping from image augmentation, we crop the same area of
the input image and the label.

<a id="semantic-segmentation-and-dataset-data-preprocessing-1" name="semantic-segmentation-and-dataset-data-preprocessing-1"></a>

```python
#@save
def voc_rand_crop(feature, label, height, width):
    """Randomly crop both feature and label images."""
    rect = torchvision.transforms.RandomCrop.get_params(
        feature, (height, width))
    feature = torchvision.transforms.functional.crop(feature, *rect)
    label = torchvision.transforms.functional.crop(label, *rect)
    return feature, label
```

<a id="semantic-segmentation-and-dataset-data-preprocessing-2" name="semantic-segmentation-and-dataset-data-preprocessing-2"></a>

```python
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)

imgs = [img.permute(1, 2, 0) for img in imgs]
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

#### Custom Semantic Segmentation Dataset Class <a id="custom-semantic-segmentation-dataset-class" name="custom-semantic-segmentation-dataset-class"></a>

We define a custom semantic segmentation dataset class `VOCSegDataset` by inheriting the `Dataset` class provided by high-level APIs.
By implementing the `__getitem__` function,
we can arbitrarily access the input image indexed as `idx` in the dataset and the class index of each pixel in this image.
Since some images in the dataset
have a smaller size
than the output size of random cropping,
these examples are filtered out
by a custom `filter` function.
In addition, we also
define the `normalize_image` function to
standardize the values of the three RGB channels of input images.

<a id="semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class" name="semantic-segmentation-and-dataset-custom-semantic-segmentation-dataset-class"></a>

```python
#@save
class VOCSegDataset(torch.utils.data.Dataset):
    """A customized dataset to load the VOC dataset."""

    def __init__(self, is_train, crop_size, voc_dir):
        self.transform = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return self.transform(img.float() / 255)

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and
            img.shape[2] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature, voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

#### Reading the Dataset <a id="reading-the-dataset-3" name="reading-the-dataset-3"></a>

We use the custom `VOCSegDataset` class to
create instances of the training set and test set, respectively.
Suppose that
we specify that the output shape of randomly cropped images is $320\times 480$.
Below we can view the number of examples
that are retained in the training set and test set.

<a id="semantic-segmentation-and-dataset-reading-the-dataset-1" name="semantic-segmentation-and-dataset-reading-the-dataset-1"></a>

```python
crop_size = (320, 480)
voc_train = VOCSegDataset(True, crop_size, voc_dir)
voc_test = VOCSegDataset(False, crop_size, voc_dir)
```

Setting the batch size to 64,
we define the data iterator for the training set.
Let's print the shape of the first minibatch.
Different from in image classification or object detection, labels here are three-dimensional tensors.

<a id="semantic-segmentation-and-dataset-reading-the-dataset-2" name="semantic-segmentation-and-dataset-reading-the-dataset-2"></a>

```python
batch_size = 64
train_iter = torch.utils.data.DataLoader(voc_train, batch_size, shuffle=True,
                                    drop_last=True,
                                    num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

#### Putting It All Together <a id="putting-it-all-together" name="putting-it-all-together"></a>

Finally, we define the following `load_data_voc` function
to download and read the Pascal VOC2012 semantic segmentation dataset.
It returns data iterators for both the training and test datasets.

<a id="semantic-segmentation-and-dataset-putting-it-all-together" name="semantic-segmentation-and-dataset-putting-it-all-together"></a>

```python
#@save
def load_data_voc(batch_size, crop_size):
    """Load the VOC semantic segmentation dataset."""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = torch.utils.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, drop_last=True, num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        drop_last=True, num_workers=num_workers)
    return train_iter, test_iter
```

### Summary <a id="summary-9" name="summary-9"></a>

* Semantic segmentation recognizes and understands what are in an image in pixel level by dividing the image into regions belonging to different semantic classes.
* One of the most important semantic segmentation dataset is Pascal VOC2012.
* In semantic segmentation, since the input image and  label correspond one-to-one on the pixel, the input image is randomly cropped to a fixed shape rather than rescaled.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. How can semantic segmentation be applied in autonomous vehicles and medical image diagnostics? Can you think of other applications?
1. Recall the descriptions of data augmentation in [Image Augmentation](#sec_image_augmentation). Which of the image augmentation methods used in image classification would be infeasible to be applied in semantic segmentation?
1. Use `voc_label_indices` to compute, over all training labels returned by `read_voc_images`, the fraction of pixels in each of the 21 classes and the number of images in which each class occurs. Report the background fraction and the class with the fewest pixels. Which pixel accuracy does a model attain that predicts background everywhere? The intersection over union (IoU) of class $c$ is the number of pixels both predicted and labeled as $c$, divided by the number predicted or labeled as $c$. Compute this model's IoU for every class and the mean over the 21 classes, and explain why the mean IoU separates this model from a useful one while the pixel accuracy does not.
1. The text crops images instead of rescaling them because rescaling a label image is inaccurate.
    1. Two neighboring label pixels belong to the classes cat (index 8) and dog (index 12). Interpolating the class indices linearly halfway between them gives which index, and which class does it name? Interpolating their colors from `VOC_COLORMAP` instead gives which color, and which index does `voc_label_indices` return for it?
    1. Implement a random-scale augmentation that resizes the input image with bilinear interpolation and the label image with nearest-neighbor interpolation, by a common factor drawn uniformly from $[1, 2]$, before calling `voc_rand_crop`. Check that every pixel of the resulting labels has a color in `VOC_COLORMAP`, and count the pixels that fail this check when the label image is resized with bilinear interpolation instead.
1. In the label images, object borders and regions that are hard to label are drawn in the color $(224, 224, 192)$, which is not in `VOC_COLORMAP`.
    1. From the way `voc_colormap2label` builds its lookup table, determine the class index that `voc_label_indices` assigns to these pixels. Compute the fraction of such pixels in the training labels.
    1. Change `voc_colormap2label` so that this color maps to the index 255, and state how the per-pixel cross-entropy loss and the pixel accuracy must treat pixels with this index.
    1. With such an index available, `VOCSegDataset` no longer needs to discard the training images that are smaller than `crop_size`. Modify it to pad the image and the label instead, state the label value of the padded pixels, and report the number of training examples the dataset then contains for `crop_size = (320, 480)`.

[Discussions](https://d2l.discourse.group/t/1480)

## Transposed Convolution <a id="sec_transposed_conv" name="sec_transposed_conv"></a>

The CNN layers we have seen so far,
such as convolutional layers ([Section 6.2](11_chapter_convolutional-neural-networks.md#sec_conv_layer)) and pooling layers ([Section 6.5](11_chapter_convolutional-neural-networks.md#sec_pooling)),
typically reduce (downsample) the spatial dimensions (height and width) of the input,
or keep them unchanged.
In semantic segmentation
that classifies at pixel-level,
it will be convenient if
the spatial dimensions of the
input and output are the same.
For example,
the channel dimension at one output pixel 
can hold the classification results
for the input pixel at the same spatial position.

To achieve this, especially after 
the spatial dimensions are reduced by CNN layers,
we can use another type
of CNN layers
that can increase (upsample) the spatial dimensions
of intermediate feature maps.
In this section,
we will introduce 
*transposed convolution*, which is also called *fractionally-strided convolution* (Dumoulin & Visin, 2016), 
for reversing downsampling operations
by the convolution.

<a id="transposed-conv-transposed-convolution" name="transposed-conv-transposed-convolution"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Basic Operation <a id="basic-operation" name="basic-operation"></a>

Ignoring channels for now,
let's begin with
the basic transposed convolution operation
with stride of 1 and no padding.
Suppose that
we are given a 
$n_h \times n_w$ input tensor
and a $k_h \times k_w$ kernel.
Sliding the kernel window with stride of 1
for $n_w$ times in each row
and $n_h$ times in each column
yields 
a total of $n_h n_w$ intermediate results.
Each intermediate result is
a $(n_h + k_h - 1) \times (n_w + k_w - 1)$
tensor that are initialized as zeros.
To compute each intermediate tensor,
each element in the input tensor
is multiplied by the kernel
so that the resulting $k_h \times k_w$ tensor
replaces a portion in
each intermediate tensor.
Note that
the position of the replaced portion in each
intermediate tensor corresponds to the position of the element
in the input tensor used for the computation.
In the end, all the intermediate results
are summed over to produce the output.

As an example,
[Figure: Transposed convolution with a $2\times 2$ kernel](#fig_trans_conv) illustrates
how transposed convolution with a $2\times 2$ kernel is computed for a $2\times 2$ input tensor.

![Transposed convolution with a $2\times 2$ kernel. The shaded portions are a portion of an intermediate tensor as well as the input and kernel tensor elements used for the  computation.](img/trans_conv.svg)

<a id="fig_trans_conv" name="fig_trans_conv"></a>

We can implement this basic transposed convolution operation `trans_conv` for a input matrix `X` and a kernel matrix `K`.

<a id="transposed-conv-basic-operation-1" name="transposed-conv-basic-operation-1"></a>

```python
def trans_conv(X, K):
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] + h - 1, X.shape[1] + w - 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y[i: i + h, j: j + w] += X[i, j] * K
    return Y
```

In contrast to the regular convolution (in [Section 6.2](11_chapter_convolutional-neural-networks.md#sec_conv_layer)) that *reduces* input elements
via the kernel,
the transposed convolution
*broadcasts* input elements 
via the kernel, thereby
producing an output
that is larger than the input.
We can construct the input tensor `X` and the kernel tensor `K` from [Figure: Transposed convolution with a $2\times 2$ kernel](#fig_trans_conv) to validate the output of the above implementation of the basic two-dimensional transposed convolution operation.

<a id="transposed-conv-basic-operation-2" name="transposed-conv-basic-operation-2"></a>

```python
X = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
trans_conv(X, K)
```

Alternatively,
when the input `X` and kernel `K` are both
four-dimensional tensors,
we can use high-level APIs to obtain the same results.

<a id="transposed-conv-basic-operation-3" name="transposed-conv-basic-operation-3"></a>

```python
X, K = X.reshape(1, 1, 2, 2), K.reshape(1, 1, 2, 2)
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, bias=False)
tconv.weight.data = K
tconv(X)
```

### Padding, Strides, and Multiple Channels <a id="padding-strides-and-multiple-channels" name="padding-strides-and-multiple-channels"></a>

Different from in the regular convolution
where padding is applied to input,
it is applied to output
in the transposed convolution.
For example,
when specifying the padding number
on either side of the height and width 
as 1,
the first and last rows and columns
will be removed from the transposed convolution output.

<a id="transposed-conv-padding-strides-and-multiple-channels-1" name="transposed-conv-padding-strides-and-multiple-channels-1"></a>

```python
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, padding=1, bias=False)
tconv.weight.data = K
tconv(X)
```

In the transposed convolution,
strides are specified for intermediate results (thus output), not for input.
Using the same input and kernel tensors
from [Figure: Transposed convolution with a $2\times 2$ kernel](#fig_trans_conv),
changing the stride from 1 to 2
increases both the height and width
of intermediate tensors, hence the output tensor
in [Figure: Transposed convolution with a $2\times 2$ kernel with stride of 2](#fig_trans_conv_stride2).

![Transposed convolution with a $2\times 2$ kernel with stride of 2. The shaded portions are a portion of an intermediate tensor as well as the input and kernel tensor elements used for the  computation.](img/trans_conv_stride2.svg)

<a id="fig_trans_conv_stride2" name="fig_trans_conv_stride2"></a>

The following code snippet can validate the transposed convolution output for stride of 2 in [Figure: Transposed convolution with a $2\times 2$ kernel with stride of 2](#fig_trans_conv_stride2).

<a id="transposed-conv-padding-strides-and-multiple-channels-2" name="transposed-conv-padding-strides-and-multiple-channels-2"></a>

```python
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2, bias=False)
tconv.weight.data = K
tconv(X)
```

For multiple input and output channels,
the transposed convolution
works in the same way as the regular convolution.
Suppose that
the input has $c_i$ channels,
and that the transposed convolution
assigns a $k_h\times k_w$ kernel tensor
to each input channel.
When multiple output channels 
are specified,
we will have a $c_i\times k_h\times k_w$ kernel for each output channel.

As in all, if we feed $\mathsf{X}$ into a convolutional layer $f$ to output $\mathsf{Y}=f(\mathsf{X})$ and create a transposed convolutional layer $g$ with the same hyperparameters as $f$ except 
for the number of output channels 
being the number of channels in $\mathsf{X}$,
then $g(Y)$ will have the same shape as $\mathsf{X}$.
This can be illustrated in the following example.
Note that when the stride is greater than 1, multiple input shapes can map to the same output shape under convolution, so the shape match is not guaranteed in general. In such cases, an additional output padding can be used to resolve the ambiguity.

`nn.ConvTranspose2d` takes it as the `output_padding` argument.

<a id="transposed-conv-padding-strides-and-multiple-channels-3" name="transposed-conv-padding-strides-and-multiple-channels-3"></a>

```python
X = torch.rand(size=(1, 10, 16, 16))
conv = nn.Conv2d(10, 20, kernel_size=5, padding=2, stride=3)
tconv = nn.ConvTranspose2d(20, 10, kernel_size=5, padding=2, stride=3)
tconv(conv(X)).shape == X.shape
```

### Connection to Matrix Transposition <a id="subsec-connection-to-mat-transposition" name="subsec-connection-to-mat-transposition"></a>

The transposed convolution is named after
the matrix transposition.
To explain,
let's first
see how to implement convolutions
using matrix multiplications.
In the example below, we define a $3\times 3$ input `X` and a $2\times 2$ convolution kernel `K`, and then use the `corr2d` function to compute the convolution output `Y`.

<a id="transposed-conv-connection-to-matrix-transposition-1" name="transposed-conv-connection-to-matrix-transposition-1"></a>

```python
X = d2l.reshape(d2l.arange(9.0), (3, 3))
K = d2l.tensor([[1.0, 2.0], [3.0, 4.0]])
Y = d2l.corr2d(X, K)
Y
```

Next, we rewrite the convolution kernel `K` as
a sparse weight matrix `W`
containing a lot of zeros. 
The shape of the weight matrix is ($4$, $9$),
where the non-zero elements come from
the convolution kernel `K`.

<a id="transposed-conv-connection-to-matrix-transposition-2" name="transposed-conv-connection-to-matrix-transposition-2"></a>

```python
def kernel2matrix(K):
    k, W = d2l.zeros(5), d2l.zeros((4, 9))
    k[:2], k[3:5] = K[0, :], K[1, :]
    W[0, :5], W[1, 1:6], W[2, 3:8], W[3, 4:] = k, k, k, k
    return W

W = kernel2matrix(K)
W
```

Concatenate the input `X` row by row to get a vector of length 9. Then the matrix multiplication of `W` and the vectorized `X` gives a vector of length 4.
After reshaping it, we can obtain the same result `Y`
from the original convolution operation above:
we just implemented convolutions using matrix multiplications.

<a id="transposed-conv-connection-to-matrix-transposition-3" name="transposed-conv-connection-to-matrix-transposition-3"></a>

```python
Y == d2l.reshape(d2l.matmul(W, d2l.reshape(X, (-1, 1))), (2, 2))
```

Likewise, we can implement transposed convolutions using
matrix multiplications.
In the following example,
we take the $2 \times 2$ output `Y` from the above
regular convolution
as input to the transposed convolution.
To implement this operation by multiplying matrices,
we only need to transpose the weight matrix `W`
with the new shape $(9, 4)$.

<a id="transposed-conv-connection-to-matrix-transposition-4" name="transposed-conv-connection-to-matrix-transposition-4"></a>

```python
Z = trans_conv(Y, K)
Z == d2l.reshape(d2l.matmul(d2l.transpose(W), d2l.reshape(Y, (-1, 1))), (3, 3))
```

Consider implementing the convolution
by multiplying matrices.
Given an input vector $\mathbf{x}$
and a weight matrix $\mathbf{W}$,
the forward propagation function of the convolution
can be implemented
by multiplying its input with the weight matrix
and outputting a vector 
$\mathbf{y}=\mathbf{W}\mathbf{x}$.
Since backpropagation
follows the chain rule
and $\nabla_{\mathbf{x}}\mathbf{y}=\mathbf{W}^\top$,
the backpropagation function of the convolution
can be implemented
by multiplying its input with the 
transposed weight matrix $\mathbf{W}^\top$.
Therefore, 
the transposed convolutional layer
can just exchange the forward propagation function
and the backpropagation function of the convolutional layer:
its forward propagation 
and backpropagation functions
multiply their input vector with 
$\mathbf{W}^\top$ and $\mathbf{W}$, respectively.

### Summary <a id="summary-10" name="summary-10"></a>

* In contrast to the regular convolution that reduces input elements via the kernel, the transposed convolution broadcasts input elements via the kernel, thereby producing an output that is larger than the input.
* If we feed $\mathsf{X}$ into a convolutional layer $f$ to output $\mathsf{Y}=f(\mathsf{X})$ and create a transposed convolutional layer $g$ with the same hyperparameters as $f$ except for the number of output channels being the number of channels in $\mathsf{X}$, then $g(Y)$ will have the same shape as $\mathsf{X}$. This holds when the stride is 1; for stride > 1, an additional `output_padding` may be needed since multiple input shapes can share the same convolution output shape.
* We can implement convolutions using matrix multiplications. The transposed convolutional layer can just exchange the forward propagation function and the backpropagation function of the convolutional layer.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. In [Connection to Matrix Transposition](#subsec-connection-to-mat-transposition), the convolution input `X` and the transposed convolution output `Z` have the same shape. Do they have the same value? Why?
1. Is it efficient to use matrix multiplications to implement convolutions? Why?
1. Derive the output height of a transposed convolution with input height $n$, kernel height $k$, padding $p$, and stride $s$ from the description in this section: the intermediate results are placed $s$ rows apart, and padding removes $p$ rows at each border. Check the formula on `conv` and `tconv` of this section (kernel 5, padding 2, stride 3): compute the height of `conv(X)` for the $16\times 16$ input, then the height of `tconv(conv(X))`. List all input heights that `conv` maps to the same output height, and give the number of extra rows (the `output_padding`) that `tconv` needs to restore each of them.
1. Apply a transposed convolution with a $3\times 3$ kernel of ones and stride 2, without padding, to a $4\times 4$ input of ones, and report the $9\times 9$ output. Explain its checkerboard pattern by counting, for each output position, the input elements that contribute to it. Prove that for stride $s$ the interior of the output is constant if and only if $s$ divides the kernel size $k$, and check which of the kernel sizes 2, 3, and 4 give a constant interior for stride 2.
1. Extend `trans_conv` with a `stride` argument and check it against the output in [Figure: Transposed convolution with a $2\times 2$ kernel with stride of 2](#fig_trans_conv_stride2). Then show that the same output results from three steps: insert $s-1$ zeros between neighboring input elements along rows and columns, pad the result with $k-1$ zeros on every side, and apply `d2l.corr2d` with the kernel rotated by 180 degrees. Prove the equivalence, verify it numerically for random inputs and kernels, and explain from it the name *fractionally-strided convolution*.

[Discussions](https://d2l.discourse.group/t/1450)

## Fully Convolutional Networks <a id="sec_fcn" name="sec_fcn"></a>

As discussed in [Semantic Segmentation and the Dataset](#sec_semantic_segmentation),
semantic segmentation
classifies images in pixel level.
A fully convolutional network (FCN)
uses a convolutional neural network to
transform image pixels to pixel classes (Long et al., 2015).
Unlike the CNNs that we encountered earlier
for image classification 
or object detection,
a fully convolutional network
transforms 
the height and width of intermediate feature maps
back to those of the input image:
this is achieved by
the transposed convolutional layer
introduced in [Transposed Convolution](#sec_transposed_conv).
As a result,
the classification output
and the input image 
have a one-to-one correspondence 
in pixel level:
the channel dimension at any output pixel 
holds the classification results
for the input pixel at the same spatial position.

<a id="fcn-fully-convolutional-networks" name="fcn-fully-convolutional-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="fcn-fully-convolutional-networks-1" name="fcn-fully-convolutional-networks-1"></a>

```python
import torchvision
```

### The Model <a id="the-model" name="the-model"></a>

Here we describe the basic design of the fully convolutional network model. 
As shown in [Figure: Fully convolutional network](#fig_fcn),
this model first uses a CNN to extract image features,
then transforms the number of channels into
the number of classes
via a $1\times 1$ convolutional layer,
and finally transforms the height and width of
the feature maps
to those
of the input image via
the transposed convolution introduced in [Transposed Convolution](#sec_transposed_conv). 
As a result,
the model output has the same height and width as the input image,
where the output channel contains the predicted classes
for the input pixel at the same spatial position.

![Fully convolutional network.](img/fcn.svg)

<a id="fig_fcn" name="fig_fcn"></a>

Below, we use a ResNet model pretrained on the ImageNet dataset to extract image features
and denote the model instance as `pretrained_net`.
The last few layers of this model
include a global average pooling layer
and a fully connected layer:
they are not needed
in the fully convolutional network.

<a id="fcn-the-model-1" name="fcn-the-model-1"></a>

```python
pretrained_net = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT)
list(pretrained_net.children())[-3:]
```

Next, we create the fully convolutional network instance `net`.
It copies all the pretrained convolutional layers in the ResNet
except for the final global average pooling layer
and the fully connected layer that are closest
to the output.

<a id="fcn-the-model-2" name="fcn-the-model-2"></a>

```python
net = nn.Sequential(*list(pretrained_net.children())[:-2])
```

Given an input with height and width of 320 and 480 respectively,
the forward propagation of `net`
reduces the input height and width to 1/32 of the original, namely 10 and 15.

<a id="fcn-the-model-3" name="fcn-the-model-3"></a>

```python
X = torch.rand(size=(1, 3, 320, 480))
net(X).shape
```

Next, we use a $1\times 1$ convolutional layer to transform the number of output channels into the number of classes (21) of the Pascal VOC2012 dataset.
Finally, we need to increase the height and width of the feature maps by 32 times to change them back to the height and width of the input image. 
Recall how to calculate 
the output shape of a convolutional layer in [Section 6.3](11_chapter_convolutional-neural-networks.md#sec_padding). 
Since $(320-64+16\times2+32)/32=10$ and $(480-64+16\times2+32)/32=15$, we construct a transposed convolutional layer with stride of $32$, 
setting
the height and width of the kernel
to $64$, the padding to $16$.
In general,
we can see that
for stride $s$,
padding $s/2$ (assuming $s/2$ is an integer),
and the height and width of the kernel $2s$, 
the transposed convolution will increase
the height and width of the input by $s$ times.

<a id="fcn-the-model-4" name="fcn-the-model-4"></a>

```python
num_classes = 21
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))
net.add_module('transpose_conv', nn.ConvTranspose2d(num_classes, num_classes,
                                    kernel_size=64, padding=16, stride=32))
```

### Initializing Transposed Convolutional Layers <a id="initializing-transposed-convolutional-layers" name="initializing-transposed-convolutional-layers"></a>

We already know that
transposed convolutional layers can increase
the height and width of
feature maps.
In image processing, we may need to scale up
an image, i.e., *upsampling*.
*Bilinear interpolation*
is one of the commonly used upsampling techniques.
It is also often used for initializing transposed convolutional layers.

To explain bilinear interpolation,
say that 
given an input image
we want to 
calculate each pixel 
of the upsampled output image.
In order to calculate the pixel of the output image
at coordinate $(x, y)$, 
first map $(x, y)$ to coordinate $(x', y')$ on the input image, for example, according to the ratio of the input size to the output size. 
Note that the mapped $x'$ and $y'$ are real numbers. 
Then, find the four pixels closest to coordinate
$(x', y')$ on the input image. 
Finally, the pixel of the output image at coordinate $(x, y)$ is calculated based on these four closest pixels
on the input image and their relative distance from $(x', y')$. 

Upsampling of bilinear interpolation
can be implemented by the transposed convolutional layer 
with the kernel constructed by the following `bilinear_kernel` function. 
Due to space limitations, we only provide the implementation of the `bilinear_kernel` function below
without discussions on its algorithm design.

<a id="fcn-initializing-transposed-convolutional-layers-1" name="fcn-initializing-transposed-convolutional-layers-1"></a>

```python
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight
```

Let's experiment with upsampling of bilinear interpolation 
that is implemented by a transposed convolutional layer. 
We construct a transposed convolutional layer that 
doubles the height and weight,
and initialize its kernel with the `bilinear_kernel` function.

<a id="fcn-initializing-transposed-convolutional-layers-2" name="fcn-initializing-transposed-convolutional-layers-2"></a>

```python
conv_trans = nn.ConvTranspose2d(3, 3, kernel_size=4, padding=1, stride=2,
                                bias=False)
with torch.no_grad():
    conv_trans.weight.copy_(bilinear_kernel(3, 3, 4));
```

Read the image `X` and assign the upsampling output to `Y`.

In order to print the image, we need to adjust the position of the channel dimension.

<a id="fcn-initializing-transposed-convolutional-layers-3" name="fcn-initializing-transposed-convolutional-layers-3"></a>

```python
img = torchvision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
X = img.unsqueeze(0)
Y = conv_trans(X)
out_img = Y[0].permute(1, 2, 0).detach()
```

As we can see, the transposed convolutional layer increases both the height and width of the image by a factor of two.
Except for the different scales in coordinates,
the image scaled up by bilinear interpolation and the original image printed in [Object Detection and Bounding Boxes](#sec_bbox) look the same.

<a id="fcn-initializing-transposed-convolutional-layers-4" name="fcn-initializing-transposed-convolutional-layers-4"></a>

```python
d2l.set_figsize()
print('input image shape:', img.permute(1, 2, 0).shape)
d2l.plt.imshow(img.permute(1, 2, 0));
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

In a fully convolutional network, we initialize the transposed convolutional layer with upsampling of bilinear interpolation. For the $1\times 1$ convolutional layer, we use Xavier initialization.

<a id="fcn-initializing-transposed-convolutional-layers-5" name="fcn-initializing-transposed-convolutional-layers-5"></a>

```python
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W);
```

### Reading the Dataset <a id="reading-the-dataset-4" name="reading-the-dataset-4"></a>

We read
the semantic segmentation dataset
as introduced in [Semantic Segmentation and the Dataset](#sec_semantic_segmentation). 
The output image shape of random cropping is
specified as $320\times 480$: both the height and width are divisible by $32$.

<a id="fcn-reading-the-dataset" name="fcn-reading-the-dataset"></a>

```python
batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

### Training <a id="training-2" name="training-2"></a>

Now we can train our constructed
fully convolutional network. 
The loss function and accuracy calculation here
are not essentially different from those in image classification of earlier chapters. 
Because we use the output channel of the
transposed convolutional layer to
predict the class for each pixel,
the channel dimension is specified in the loss calculation.
In addition, the accuracy is calculated
based on correctness
of the predicted class for all the pixels.

<a id="fcn-training" name="fcn-training"></a>

```python
def loss(inputs, targets):
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)

num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=wd)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

### Prediction <a id="prediction-2" name="prediction-2"></a>

When predicting, we need to standardize the input image
in each channel and transform the image into the four-dimensional input format required by the CNN.

<a id="fcn-prediction-1" name="fcn-prediction-1"></a>

```python
def predict(img):
    net.eval()
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)
    with torch.no_grad():
        pred = net(X.to(devices[0])).argmax(dim=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

To visualize the predicted class of each pixel, we map the predicted class back to its label color in the dataset.

<a id="fcn-prediction-2" name="fcn-prediction-2"></a>

```python
def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, device=devices[0])
    X = pred.long()
    return colormap[X, :]
```

Images in the test dataset vary in size and shape.
Since the model uses a transposed convolutional layer with stride of 32,
when the height or width of an input image is indivisible by 32,
the output height or width of the
transposed convolutional layer will deviate from the shape of the input image.
In order to address this issue,
we can crop multiple rectangular areas with height and width that are integer multiples of 32 in the image,
and perform forward propagation
on the pixels in these areas separately.
Note that
the union of these rectangular areas needs to completely cover the input image.
When a pixel is covered by multiple rectangular areas,
the average of the transposed convolution outputs
in separate areas for this same pixel
can be input to
the softmax operation
to predict the class.

For simplicity, we only read a few larger test images,
and crop a $320\times480$ area for prediction starting from the upper-left corner of an image.
For these test images, we
print their cropped areas,
prediction results,
and ground-truth row by row.

<a id="fcn-prediction-3" name="fcn-prediction-3"></a>

```python
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = torchvision.transforms.functional.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.permute(1,2,0), pred.cpu(),
             torchvision.transforms.functional.crop(
                 test_labels[i], *crop_rect).permute(1,2,0)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

### Summary <a id="summary-11" name="summary-11"></a>

* The fully convolutional network first uses a CNN to extract image features, then transforms the number of channels into the number of classes via a $1\times 1$ convolutional layer, and finally transforms the height and width of the feature maps to those of the input image via the transposed convolution.
* In a fully convolutional network, we can use upsampling of bilinear interpolation to initialize the transposed convolutional layer.

### Exercises <a id="exercises-11" name="exercises-11"></a>

1. If we use Xavier initialization for the transposed convolutional layer in the experiment, how does the result change?
1. The text uses `bilinear_kernel` without deriving it. Work it out for `bilinear_kernel(1, 1, 4)`, the kernel of the layer `conv_trans` with stride 2 and an output twice the size of its input.
    1. Show that the $4\times 4$ kernel is the outer product of a vector with itself, and give the vector.
    1. In one dimension, compute the six outputs of this transposed convolution for the input $(a, b, c)$. Show that the four interior outputs are the linear interpolations of the input at $1/4$ and $3/4$ of the way between neighboring input pixels, and find the factor by which the first and the last output differ from the neighboring input pixel.
    1. Predict the ratio between the upper-left pixel of the two-dimensional output and the upper-left pixel of the input, and check it for each of the three color channels by applying `conv_trans` to the cat-and-dog image of this section.
1. Can you further improve the accuracy of the model by tuning the hyperparameters?
1. Predict the classes of all pixels in test images.
1. Pixel accuracy is dominated by the background class. For the trained network, compute the intersection over union (IoU) of every class on the test crops of `test_iter`: the number of pixels that are both predicted and labeled as class $c$, divided by the number of pixels that are predicted or labeled as $c$, with both counts accumulated over the whole test set. Report the mean IoU over the 21 classes next to the test pixel accuracy, list the five classes with the lowest IoU, and describe what these classes have in common.
1. The original fully convolutional network paper also uses outputs of some intermediate CNN layers (Long et al., 2015). Try to implement this idea.

[Discussions](https://d2l.discourse.group/t/1582)

## Neural Style Transfer <a id="sec_neural_style" name="sec_neural_style"></a>

If you are a photography enthusiast,
you may be familiar with filters.
It can change the color style of photos
so that landscape photos become sharper
or portrait photos have whitened skins.
However,
one filter usually only changes
one aspect of the photo.
To apply an ideal style
to a photo,
you probably need to
try many different filter combinations.
This process is
as complex as tuning the hyperparameters of a model.

In this section, we will
leverage layerwise representations of a CNN
to automatically apply the style of one image
to another image, i.e., *style transfer* (Gatys et al., 2016).
This task needs two input images:
one is the *content image* and
the other is the *style image*.
We will use neural networks
to modify the content image
to make it close to the style image in style.
For example,
the content image in [Figure: Given content and style images, style transfer outputs a synthesized…](#fig_style_transfer) is a landscape photo taken by us
in Mount Rainier National Park in the suburbs of Seattle, while the style image is an oil painting
with the theme of autumn oak trees.
In the output synthesized image,
the oil brush strokes of the style image
are applied, leading to more vivid colors,
while preserving the main shape of the objects
in the content image.

![Given content and style images, style transfer outputs a synthesized image.](img/style-transfer.svg)

<a id="fig_style_transfer" name="fig_style_transfer"></a>

### Method <a id="method" name="method"></a>

[Figure: CNN-based style transfer process](#fig_style_transfer_model) illustrates
the CNN-based style transfer method with a simplified example.
First, we initialize the synthesized image,
for example, into the content image.
This synthesized image is the only variable that needs to be updated during the style transfer process,
i.e., the model parameters to be updated during training.
Then we choose a pretrained CNN
to extract image features and freeze its
model parameters during training.
This deep CNN uses multiple layers
to extract
hierarchical features for images.
We can choose the output of some of these layers as content features or style features.
Take [Figure: CNN-based style transfer process](#fig_style_transfer_model) as an example.
The pretrained neural network here has 3 convolutional layers,
where the second layer outputs the content features,
and the first and third layers output the style features.

![CNN-based style transfer process. Solid lines show the direction of forward propagation and dotted lines show backward propagation. ](img/neural-style.svg)

<a id="fig_style_transfer_model" name="fig_style_transfer_model"></a>

Next, we calculate the loss function of style transfer through forward propagation (direction of solid arrows), and update the model parameters (the synthesized image for output) through backpropagation (direction of dashed arrows).
The loss function commonly used in style transfer consists of three parts:
(i) *content loss* makes the synthesized image and the content image close in content features;
(ii) *style loss* makes the synthesized image and style image close in style features;
and (iii) *total variation loss* helps to reduce the noise in the synthesized image.
Finally, when the model training is over, we output the model parameters of the style transfer to generate
the final synthesized image.

In the following,
we will explain the technical details of style transfer via a concrete experiment.

### Reading the Content and Style Images <a id="reading-the-content-and-style-images" name="reading-the-content-and-style-images"></a>

First, we read the content and style images.
From their printed coordinate axes,
we can tell that these images have different sizes.

<a id="neural-style-reading-the-content-and-style-images-1" name="neural-style-reading-the-content-and-style-images-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="neural-style-reading-the-content-and-style-images-3" name="neural-style-reading-the-content-and-style-images-3"></a>

```python
import torchvision
```

<a id="neural-style-reading-the-content-and-style-images-4" name="neural-style-reading-the-content-and-style-images-4"></a>

```python
d2l.set_figsize()
content_img = d2l.Image.open('../img/rainier.jpg')
d2l.plt.imshow(content_img);
```

<a id="neural-style-reading-the-content-and-style-images-2" name="neural-style-reading-the-content-and-style-images-2"></a>

```python
style_img = d2l.Image.open('../img/autumn-oak.jpg')
d2l.plt.imshow(style_img);
```

### Preprocessing and Postprocessing <a id="preprocessing-and-postprocessing" name="preprocessing-and-postprocessing"></a>

Below, we define two functions for preprocessing and postprocessing images.
The `preprocess` function standardizes
each of the three RGB channels of the input image and transforms the results into the CNN input format.
The `postprocess` function restores the pixel values in the output image to their original values before standardization.
Since the image printing function requires that each pixel has a floating point value from 0 to 1,
we replace any value smaller than 0 or greater than 1 with 0 or 1, respectively.

<a id="neural-style-preprocessing-and-postprocessing" name="neural-style-preprocessing-and-postprocessing"></a>

```python
rgb_mean = torch.tensor([0.485, 0.456, 0.406])
rgb_std = torch.tensor([0.229, 0.224, 0.225])

def preprocess(img, image_shape):
    transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize(image_shape),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=rgb_mean, std=rgb_std)])
    return transforms(img).unsqueeze(0)

def postprocess(img):
    img = img[0].to(rgb_std.device)
    img = torch.clamp(img.permute(1, 2, 0) * rgb_std + rgb_mean, 0, 1)
    return torchvision.transforms.ToPILImage()(img.permute(2, 0, 1))
```

### Extracting Features <a id="extracting-features" name="extracting-features"></a>

We use the VGG-19 model pretrained on the ImageNet dataset to extract image features (Gatys et al., 2016).

<a id="neural-style-extracting-features-1" name="neural-style-extracting-features-1"></a>

```python
pretrained_net = torchvision.models.vgg19(
    weights=torchvision.models.VGG19_Weights.DEFAULT)
```

In order to extract the content features and style features of the image, we can select the output of certain layers in the VGG network.
Generally speaking, the closer to the input layer, the easier to extract details of the image, and vice versa, the easier to extract the global information of the image. In order to avoid excessively
retaining the details of the content image in the synthesized image,
we choose a VGG layer that is closer to the output as the *content layer* to output the content features of the image.
We also select the output of different VGG layers for extracting local and global style features.
These layers are also called *style layers*.
As mentioned in [VGG: Blocks as the Unit of Design](12_chapter_convolutional-modern.md#sec_vgg),
the VGG network uses 5 convolutional blocks.
In the experiment, we choose the last convolutional layer of the fourth convolutional block as the content layer, and the first convolutional layer of each convolutional block as the style layer.
The indices of these layers can be obtained by printing the `pretrained_net` instance.

<a id="neural-style-extracting-features-2" name="neural-style-extracting-features-2"></a>

```python
style_layers, content_layers = [0, 5, 10, 19, 28], [25]
```

When extracting features using VGG layers,
we only need to use all those
from the input layer to the content layer or style layer that is closest to the output layer.
Let's construct a new network instance `net`, which only retains all the VGG layers to be
used for feature extraction.

<a id="neural-style-extracting-features-3" name="neural-style-extracting-features-3"></a>

```python
net = nn.Sequential(*[pretrained_net.features[i] for i in
                      range(max(content_layers + style_layers) + 1)])
```

Given the input `X`, if we simply invoke
the forward propagation `net(X)`, we can only get the output of the last layer.
Since we also need the outputs of intermediate layers,
we need to perform layer-by-layer computation and keep
the content and style layer outputs.

<a id="neural-style-extracting-features-4" name="neural-style-extracting-features-4"></a>

```python
def extract_features(X, content_layers, style_layers):
    contents = []
    styles = []
    for i in range(len(net)):
        X = net[i](X)
        if i in style_layers:
            styles.append(X)
        if i in content_layers:
            contents.append(X)
    return contents, styles
```

Two functions are defined below:
the `get_contents` function extracts content features from the content image,
and the `get_styles` function extracts style features from the style image.
Since there is no need to update the model parameters of the pretrained network during training,
we can extract the content and the style features
even before the training starts.
Since the synthesized image
is a set of model parameters to be updated
for style transfer,
we can only extract the content and style features of the synthesized image by calling the `extract_features` function during training.

<a id="neural-style-extracting-features-5" name="neural-style-extracting-features-5"></a>

```python
def get_contents(image_shape, device):
    content_X = preprocess(content_img, image_shape).to(device)
    contents_Y, _ = extract_features(content_X, content_layers, style_layers)
    return content_X, contents_Y

def get_styles(image_shape, device):
    style_X = preprocess(style_img, image_shape).to(device)
    _, styles_Y = extract_features(style_X, content_layers, style_layers)
    return style_X, styles_Y
```

### Defining the Loss Function <a id="defining-the-loss-function" name="defining-the-loss-function"></a>

Now we will describe the loss function for style transfer. The loss function consists of
the content loss, style loss, and total variation loss.

#### Content Loss <a id="content-loss" name="content-loss"></a>

Similar to the loss function in linear regression,
the content loss measures the difference
in content features
between the synthesized image and the content image via
the squared loss function.
The two inputs of the squared loss function
are both
outputs of the content layer computed by the `extract_features` function.

<a id="neural-style-content-loss" name="neural-style-content-loss"></a>

```python
def content_loss(Y_hat, Y):
    # We detach the target content from the tree used to dynamically compute
    # the gradient: this is a stated value, not a variable. Otherwise the loss
    # will throw an error.
    return torch.square(Y_hat - Y.detach()).mean()
```

#### Style Loss <a id="style-loss" name="style-loss"></a>

Style loss, similar to content loss,
also uses the squared loss function to measure the difference in style between the synthesized image and the style image.
To express the style output of any style layer,
we first use the `extract_features` function to
compute the style layer output.
Suppose that the output has
1 example, $c$ channels,
height $h$, and width $w$,
we can transform this output into
matrix $\mathbf{X}$ with $c$ rows and $hw$ columns.
This matrix can be thought of as
the concatenation of
$c$ vectors $\mathbf{x}_1, \ldots, \mathbf{x}_c$,
each of which has a length of $hw$.
Here, vector $\mathbf{x}_i$ represents the style feature of channel $i$.

In the *Gram matrix* of these vectors $\mathbf{X}\mathbf{X}^\top \in \mathbb{R}^{c \times c}$, element $x_{ij}$ in row $i$ and column $j$ is the dot product of vectors $\mathbf{x}_i$ and $\mathbf{x}_j$.
It represents the correlation of the style features of channels $i$ and $j$.
We use this Gram matrix to represent the style output of any style layer.
Note that when the value of $hw$ is larger,
it likely leads to larger values in the Gram matrix.
Note also that the height and width of the Gram matrix are both the number of channels $c$.
To allow style loss not to be affected
by these values,
the `gram` function below divides
the Gram matrix by the number of its elements, i.e., $chw$.

<a id="neural-style-style-loss-1" name="neural-style-style-loss-1"></a>

```python
def gram(X):
    num_channels, n = X.shape[1], d2l.size(X) // X.shape[1]
    X = d2l.reshape(X, (num_channels, n))
    return d2l.matmul(X, d2l.transpose(X)) / (num_channels * n)
```

Obviously,
the two Gram matrix inputs of the squared loss function for style loss are based on
the style layer outputs for
the synthesized image and the style image.
It is assumed here that the Gram matrix `gram_Y` based on the style image has been precomputed.

<a id="neural-style-style-loss-2" name="neural-style-style-loss-2"></a>

```python
def style_loss(Y_hat, gram_Y):
    return torch.square(gram(Y_hat) - gram_Y.detach()).mean()
```

#### Total Variation Loss <a id="total-variation-loss" name="total-variation-loss"></a>

Sometimes, the learned synthesized image
has a lot of high-frequency noise,
i.e., particularly bright or dark pixels.
One common noise reduction method is
*total variation denoising*.
Denote by $x_{i, j}$ the pixel value at coordinate $(i, j)$.
Reducing total variation loss

$$\sum_{i, j} \left|x_{i, j} - x_{i+1, j}\right| + \left|x_{i, j} - x_{i, j+1}\right|$$

makes values of neighboring pixels on the synthesized image closer.

<a id="neural-style-total-variation-loss" name="neural-style-total-variation-loss"></a>

```python
def tv_loss(Y_hat):
    return 0.5 * (d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, 1:, :] - Y_hat[:, :, :-1, :])) +
                  d2l.reduce_mean(
        d2l.abs(Y_hat[:, :, :, 1:] - Y_hat[:, :, :, :-1])))
```

#### Loss Function <a id="loss-function" name="loss-function"></a>

The loss function of style transfer is the weighted sum of content loss, style loss, and total variation loss.
By adjusting these weight hyperparameters,
we can balance among
content retention,
style transfer,
and noise reduction on the synthesized image.

<a id="neural-style-loss-function" name="neural-style-loss-function"></a>

```python
content_weight, style_weight, tv_weight = 1, 1e4, 10

def compute_loss(X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram):
    # Calculate the content, style, and total variance losses respectively
    contents_l = [content_loss(Y_hat, Y) * content_weight for Y_hat, Y in zip(
        contents_Y_hat, contents_Y)]
    styles_l = [style_loss(Y_hat, Y) * style_weight for Y_hat, Y in zip(
        styles_Y_hat, styles_Y_gram)]
    tv_l = tv_loss(X) * tv_weight
    # Add up all the losses
    l = sum(styles_l + contents_l + [tv_l])
    return contents_l, styles_l, tv_l, l
```

### Initializing the Synthesized Image <a id="initializing-the-synthesized-image" name="initializing-the-synthesized-image"></a>

In style transfer,
the synthesized image is the only variable that needs to be updated during training.
Thus, we can treat the synthesized image as the model parameters.

We define a simple model, `SynthesizedImage`, whose forward propagation just returns the model parameters.

<a id="neural-style-initializing-the-synthesized-image-1" name="neural-style-initializing-the-synthesized-image-1"></a>

```python
class SynthesizedImage(nn.Module):
    def __init__(self, img_shape, **kwargs):
        super(SynthesizedImage, self).__init__(**kwargs)
        self.weight = nn.Parameter(torch.rand(*img_shape))

    def forward(self):
        return self.weight
```

Next, we define the `get_inits` function.
This function creates the synthesized image and initializes it to the image `X`.
Gram matrices for the style image at various style layers, `styles_Y_gram`, are computed prior to training.

<a id="neural-style-initializing-the-synthesized-image-2" name="neural-style-initializing-the-synthesized-image-2"></a>

```python
def get_inits(X, device, lr, styles_Y):
    gen_img = SynthesizedImage(X.shape).to(device)
    gen_img.weight.data.copy_(X.data)
    trainer = torch.optim.Adam(gen_img.parameters(), lr=lr)
    styles_Y_gram = [gram(Y) for Y in styles_Y]
    return gen_img(), styles_Y_gram, trainer
```

### Training <a id="training-3" name="training-3"></a>

When training the model for style transfer,
we continuously extract
content features and style features of the synthesized image, and calculate the loss function.
Below defines the training loop.

<a id="neural-style-training-1" name="neural-style-training-1"></a>

```python
def train(X, contents_Y, styles_Y, device, lr, num_epochs, lr_decay_epoch):
    X, styles_Y_gram, trainer = get_inits(X, device, lr, styles_Y)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_decay_epoch, 0.8)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[10, num_epochs],
                            legend=['content', 'style', 'TV'],
                            ncols=2, figsize=(7, 2.5))
    for epoch in range(num_epochs):
        trainer.zero_grad()
        contents_Y_hat, styles_Y_hat = extract_features(
            X, content_layers, style_layers)
        contents_l, styles_l, tv_l, l = compute_loss(
            X, contents_Y_hat, styles_Y_hat, contents_Y, styles_Y_gram)
        l.backward()
        trainer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            animator.axes[1].imshow(postprocess(X))
            animator.add(epoch + 1, [float(sum(contents_l)),
                                     float(sum(styles_l)), float(tv_l)])
    return X
```

Now we start to train the model.
We rescale the height and width of the content and style images to 300 by 450 pixels.
We use the content image to initialize the synthesized image.

<a id="neural-style-training-2" name="neural-style-training-2"></a>

```python
device, image_shape = d2l.try_gpu(), (300, 450)  # PIL Image (h, w)
net = net.to(device)
content_X, contents_Y = get_contents(image_shape, device)
_, styles_Y = get_styles(image_shape, device)
output = train(content_X, contents_Y, styles_Y, device, 0.3, 500, 50)
```

We can see that the synthesized image
retains the scenery and objects of the content image,
and transfers the color of the style image
at the same time.
For example,
the synthesized image has blocks of color like
those in the style image.
Some of these blocks even have the subtle texture of brush strokes.

### Summary <a id="summary-12" name="summary-12"></a>

* The loss function commonly used in style transfer consists of three parts: (i) content loss makes the synthesized image and the content image close in content features; (ii) style loss makes the synthesized image and style image close in style features; and (iii) total variation loss helps to reduce the noise in the synthesized image.
* We can use a pretrained CNN to extract image features and minimize the loss function to continuously update the synthesized image as model parameters during training.
* We use Gram matrices to represent the style outputs from the style layers.

### Exercises <a id="exercises-12" name="exercises-12"></a>

1. How does the output change when you select different content and style layers?
1. Adjust the weight hyperparameters in the loss function. Does the output retain more content or have less noise?
1. Use different content and style images. Can you create more interesting synthesized images?
1. Evaluate `tv_loss` by hand for three single-channel $h\times w$ images: a constant image, a checkerboard with values $\pm 1$, and an image that steps from 0 to 1 between two neighboring columns. Then take an image that ramps linearly from 0 to 1 over $m$ columns. Show that `tv_loss` takes the same value for the step and for every ramp, while a penalty on squared differences of neighboring pixels decreases as $1/m$ for the ramp. Based on these results, state which of the two penalties removes isolated noisy pixels while keeping sharp edges, and why.
1. The style loss compares Gram matrices.
    1. Show that `gram(Y)` does not change when the $hw$ spatial positions of a feature map `Y` are permuted, and verify this numerically for the style features `styles_Y` at one style layer.
    1. Set `content_weight` to 0, initialize the synthesized image with random noise instead of the content image, and train. Describe the output. Using the first part, explain which properties of the style image it reproduces and which it does not.
1. Can we apply style transfer for text? Hint: you may refer to the survey paper by 10.1145/3544903.3544906.

[Discussions](https://d2l.discourse.group/t/1476)

## Image Classification (CIFAR-10) on Kaggle <a id="sec_kaggle_cifar10" name="sec_kaggle_cifar10"></a>

So far, we have been using high-level APIs of deep learning frameworks to directly obtain image datasets in tensor format.
However, custom image datasets
often come in the form of image files.
In this section, we will start from
raw image files,
and organize, read, then transform them
into tensor format step by step.

We experimented with the CIFAR-10 dataset in [Image Augmentation](#sec_image_augmentation),
which is an important dataset in computer vision.
In this section,
we will apply the knowledge we learned
in previous sections
to practice the Kaggle competition of
CIFAR-10 image classification.
The web address of the competition is https://www.kaggle.com/c/cifar-10

[Figure: CIFAR-10 image classification competition webpage information](#fig_kaggle_cifar10) shows the information on the competition's webpage.
In order to submit the results,
you need to register a Kaggle account.

![CIFAR-10 image classification competition webpage information. The competition dataset can be obtained by clicking the "Data" tab.](img/kaggle-cifar10.png)

<a id="fig_kaggle_cifar10" name="fig_kaggle_cifar10"></a>

<a id="kaggle-cifar10-image-classification-cifar-10-on-kaggle" name="kaggle-cifar10-image-classification-cifar-10-on-kaggle"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="kaggle-cifar10-image-classification-cifar-10-on-kaggle-1" name="kaggle-cifar10-image-classification-cifar-10-on-kaggle-1"></a>

```python
import collections
import os
import pandas as pd
import shutil
import torchvision
```

### Obtaining and Organizing the Dataset <a id="obtaining-and-organizing-the-dataset" name="obtaining-and-organizing-the-dataset"></a>

The competition dataset is divided into
a training set and a test set,
which contain 50000 and 300000 images, respectively.
In the test set,
10000 images will be used for evaluation,
while the remaining 290000 images will not
be evaluated:
they are included just
to make it hard
to cheat with
*manually* labeled results of the test set.
The images in this dataset
are all png color (RGB channels) image files,
whose height and width are both 32 pixels.
The images cover a total of 10 categories, namely airplanes, cars, birds, cats, deer, dogs, frogs, horses, boats, and trucks.
The upper-left corner of [Figure: CIFAR-10 image classification competition webpage information](#fig_kaggle_cifar10) shows some images of airplanes, cars, and birds in the dataset.

#### Downloading the Dataset <a id="downloading-the-dataset-2" name="downloading-the-dataset-2"></a>

After logging in to Kaggle, we can click the "Data" tab on the CIFAR-10 image classification competition webpage shown in [Figure: CIFAR-10 image classification competition webpage information](#fig_kaggle_cifar10) and download the dataset by clicking the "Download All" button.
After unzipping the downloaded file in `../data`, and unzipping `train.7z` and `test.7z` inside it, you will find the entire dataset in the following paths:

* `../data/cifar-10/train/[1-50000].png`
* `../data/cifar-10/test/[1-300000].png`
* `../data/cifar-10/trainLabels.csv`
* `../data/cifar-10/sampleSubmission.csv`

where the `train` and `test` directories contain the training and testing images, respectively, `trainLabels.csv` provides labels for the training images, and `sampleSubmission.csv` is a sample submission file.

To make it easier to get started, we provide a small-scale sample of the dataset that
contains the first 1000 training images and 5 random testing images.
To use the full dataset of the Kaggle competition, you need to set the following `demo` variable to `False`.

<a id="kaggle-cifar10-downloading-the-dataset" name="kaggle-cifar10-downloading-the-dataset"></a>

```python
#@save
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                                '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# If you use the full dataset downloaded for the Kaggle competition, set
# `demo` to False
demo = True

if demo:
    data_dir = d2l.download_extract('cifar10_tiny')
else:
    data_dir = '../data/cifar-10/'
```

#### Organizing the Dataset <a id="organizing-the-dataset" name="organizing-the-dataset"></a>

We need to organize datasets to facilitate model training and testing.
Let's first read the labels from the csv file.
The following function returns a dictionary that maps
the non-extension part of the filename to its label.

<a id="kaggle-cifar10-organizing-the-dataset-1" name="kaggle-cifar10-organizing-the-dataset-1"></a>

```python
#@save
def read_csv_labels(fname):
    """Read `fname` to return a filename to label dictionary."""
    with open(fname, 'r') as f:
        # Skip the file header line (column name)
        lines = f.readlines()[1:]
    tokens = [l.rstrip().split(',') for l in lines]
    return dict(((name, label) for name, label in tokens))

labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
print('# training examples:', len(labels))
print('# classes:', len(set(labels.values())))
```

Next, we define the `reorg_train_valid` function to split the validation set out of the original training set.
The argument `valid_ratio` in this function is the ratio of the number of examples in the validation set to the number of examples in the original training set.
More concretely,
let $n$ be the number of images of the class with the least examples, and $r$ be the ratio.
The validation set will split out
$\max(\lfloor nr\rfloor,1)$ images for each class.
Let's use `valid_ratio=0.1` as an example. Since the original training set has 50000 images,
there will be 45000 images used for training in the path `train_valid_test/train`,
while the other 5000 images will be split out
as validation set in the path `train_valid_test/valid`. After organizing the dataset, images of the same class will be placed under the same folder.

<a id="kaggle-cifar10-organizing-the-dataset-2" name="kaggle-cifar10-organizing-the-dataset-2"></a>

```python
#@save
def copyfile(filename, target_dir):
    """Copy a file into a target directory."""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)

#@save
def reorg_train_valid(data_dir, labels, valid_ratio):
    """Split the validation set out of the original training set."""
    # The number of examples of the class that has the fewest examples in the
    # training dataset
    n = collections.Counter(labels.values()).most_common()[-1][1]
    # The number of examples per class for the validation set
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label
```

The `reorg_test` function below organizes the testing set for data loading during prediction.

<a id="kaggle-cifar10-organizing-the-dataset-3" name="kaggle-cifar10-organizing-the-dataset-3"></a>

```python
#@save
def reorg_test(data_dir):
    """Organize the testing set for data loading during prediction."""
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))
```

Finally, we use a function to invoke
the `read_csv_labels`, `reorg_train_valid`, and `reorg_test` functions defined above.

<a id="kaggle-cifar10-organizing-the-dataset-4" name="kaggle-cifar10-organizing-the-dataset-4"></a>

```python
def reorg_cifar10_data(data_dir, valid_ratio):
    labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
    reorg_train_valid(data_dir, labels, valid_ratio)
    reorg_test(data_dir)
```

Here we only set the batch size to 32 for the small-scale sample of the dataset.
When training and testing
the complete dataset of the Kaggle competition,
`batch_size` should be set to a larger integer, such as 128.
We split out 10% of the training examples as the validation set for tuning hyperparameters.

<a id="kaggle-cifar10-organizing-the-dataset-5" name="kaggle-cifar10-organizing-the-dataset-5"></a>

```python
batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_cifar10_data(data_dir, valid_ratio)
```

### Image Augmentation <a id="image-augmentation-3" name="image-augmentation-3"></a>

We use image augmentation to address overfitting.
For example, images can be flipped horizontally at random during training.
We can also perform standardization for the three RGB channels of color images. Below lists some of these operations that you can tweak.

<a id="kaggle-cifar10-image-augmentation-1" name="kaggle-cifar10-image-augmentation-1"></a>

```python
transform_train = torchvision.transforms.Compose([
    # Scale the image up to a square of 40 pixels in both height and width
    torchvision.transforms.Resize(40),
    # Randomly crop a square image of 40 pixels in both height and width to
    # produce a small square of 0.64 to 1 times the area of the original
    # image, and then scale it to a square of 32 pixels in both height and
    # width
    torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                                   ratio=(1.0, 1.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    # Standardize each channel of the image
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

During testing,
we only perform standardization on images
so as to
remove randomness in the evaluation results.

<a id="kaggle-cifar10-image-augmentation-2" name="kaggle-cifar10-image-augmentation-2"></a>

```python
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])
```

### Reading the Dataset <a id="reading-the-dataset-5" name="reading-the-dataset-5"></a>

Next, we read the organized dataset consisting of raw image files. Each example includes an image and a label.

<a id="kaggle-cifar10-reading-the-dataset-1" name="kaggle-cifar10-reading-the-dataset-1"></a>

```python
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]
```

During training,
we need to specify all the image augmentation operations defined above.
When the validation set
is used for model evaluation during hyperparameter tuning,
no randomness from image augmentation should be introduced.
Before final prediction,
we train the model on the combined training set and validation set to make full use of all the labeled data.

<a id="kaggle-cifar10-reading-the-dataset-2" name="kaggle-cifar10-reading-the-dataset-2"></a>

```python
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False)
```

### Defining the Model <a id="defining-the-model" name="defining-the-model"></a>

We use the ResNet-18 model `d2l.resnet18` with a three-channel input. Its
weights start from He initialization ([He Initialization](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#subsec_he_init)), which
suits networks with ReLU activations.

<a id="kaggle-cifar10-defining-the-model-3" name="kaggle-cifar10-defining-the-model-3"></a>

```python
def get_net():
    return d2l.resnet18(10, 3)

loss = nn.CrossEntropyLoss(reduction="none")
```

### Defining the Training Function <a id="defining-the-training-function" name="defining-the-training-function"></a>

We will select models and tune hyperparameters according to the model's performance on the validation set.
In the following, we define the model training function `train`.

<a id="kaggle-cifar10-defining-the-training-function" name="kaggle-cifar10-defining-the-training-function"></a>

```python
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9,
                              weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    best_valid_acc = None
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(net, features, labels,
                                          loss, trainer, devices)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
            best_valid_acc = valid_acc if best_valid_acc is None else max(
                best_valid_acc, valid_acc)
            animator.add(epoch + 1, (None, None, valid_acc))
        scheduler.step()
    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', best valid acc {best_valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

### Training and Validating the Model <a id="training-and-validating-the-model" name="training-and-validating-the-model"></a>

Now, we can train and validate the model.
All the following hyperparameters can be tuned.
For example, we can increase the number of epochs.
When `lr_period` and `lr_decay` are set to 4 and 0.9, respectively, the learning rate of the optimization algorithm will be multiplied by 0.9 after every 4 epochs. Just for ease of demonstration,
we only train 20 epochs here.
When `demo=True`, the tiny sample has only a few validation images per class,
so the validation accuracy is a noisy smoke test of the pipeline rather than
a meaningful competition score. Use the full dataset (`demo=False`) and the
longer recipe in the exercises to assess model quality.

<a id="kaggle-cifar10-training-and-validating-the-model" name="kaggle-cifar10-training-and-validating-the-model"></a>

```python
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 20, 0.001, 5e-4
lr_period, lr_decay, net = 4, 0.9, get_net()
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

### Classifying the Testing Set and Submitting Results on Kaggle <a id="classifying-the-testing-set-and-submitting-results-on-kaggle" name="classifying-the-testing-set-and-submitting-results-on-kaggle"></a>

After obtaining a promising model with hyperparameters,
we use all the labeled data (including the validation set) to retrain the model and classify the testing set.

<a id="kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle" name="kaggle-cifar10-classifying-the-testing-set-and-submitting-results-on-kaggle"></a>

```python
net, preds = get_net(), []
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

for X, _ in test_iter:
    y_hat = net(X.to(devices[0]))
    preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
df.to_csv('submission.csv', index=False)
```

The above code
will generate a `submission.csv` file,
whose format
meets the requirement of the Kaggle competition.
The method
for submitting results to Kaggle
is similar to that in [Section 4.7](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_kaggle_house).

### Summary <a id="summary-13" name="summary-13"></a>

* We can read datasets containing raw image files after organizing them into the required format.

* We can use convolutional neural networks and image augmentation in an image classification competition.

### Exercises <a id="exercises-13" name="exercises-13"></a>

1. `reorg_train_valid` puts $\max(\lfloor nr\rfloor,1)$ images of each class into the validation set. Compute the size of the validation set for the demo data (find $n$ from `labels`) and for the full dataset, both with `valid_ratio = 0.1`. Treat each validation image as an independent Bernoulli trial and compute the standard error of the validation accuracy at an accuracy of 50% for the demo split and of 90% for the full split. Taking twice the standard error of the difference of two independent estimates as the threshold, decide which of the differences of 0.5, 2, and 10 percentage points between two runs each split can distinguish from noise.
1. Before writing `submission.csv`, the code sorts the test ids as strings. Explain why by determining the order in which the test images are read from `train_valid_test/test/unknown`, and write down the first eight ids of the full test set of 300000 images in that order. If the ids were left in numeric order, what score would a classifier with perfect predictions receive, approximately, and why?
1. Use the complete CIFAR-10 dataset for this Kaggle competition. Set hyperparameters as `batch_size = 128`, `num_epochs = 100`, `lr = 0.1`, `lr_period = 50`, and `lr_decay = 0.1`.  See what accuracy and ranking you can achieve in this competition. Can you further improve them?
1. What accuracy can you get when not using image augmentation?
1. The ResNet-18 of this section starts with a $3\times 3$ convolution of stride 1 and has no max-pooling layer, whereas the ResNet-18 for ImageNet in [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet) starts with a $7\times 7$ convolution of stride 2 followed by $3\times 3$ max-pooling of stride 2. For $32\times 32$ inputs, compute the height and width of the feature maps after each of the four residual stages in both networks. Then replace the stem of the section's network by the ImageNet stem, train both networks on the full dataset with the same schedule, and compare their validation accuracies. Explain the result from the feature-map sizes.
1. Test-time augmentation averages the predictions for several transformed copies of each test image. For a network trained on the full dataset, average the softmax outputs for each validation image and its horizontal flip, and compare the resulting validation accuracy with that of the unflipped images alone. Using the standard error of the validation accuracy, state whether the difference exceeds the noise of the validation set, and explain why horizontal flips are a suitable transformation for this purpose while vertical flips are not.

[Discussions](https://d2l.discourse.group/t/1479)

## Dog Breed Identification (ImageNet Dogs) on Kaggle <a id="sec_kaggle_dog" name="sec_kaggle_dog"></a>

In this section, we will practice
the dog breed identification problem on
Kaggle. The web address of this competition is https://www.kaggle.com/c/dog-breed-identification

In this competition,
120 different breeds of dogs will be recognized.
In fact,
the dataset for this competition is
a subset of the ImageNet dataset.
Unlike the images in the CIFAR-10 dataset in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10),
the images in the ImageNet dataset are both higher and wider in varying dimensions.
[Figure: The dog breed identification competition website](#fig_kaggle_dog) shows the information on the competition's webpage. You need a Kaggle account
to submit your results.

![The dog breed identification competition website. The competition dataset can be obtained by clicking the "Data" tab.](img/kaggle-dog.jpg)

<a id="fig_kaggle_dog" name="fig_kaggle_dog"></a>

<a id="kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle" name="kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1" name="kaggle-dog-dog-breed-identification-imagenet-dogs-on-kaggle-1"></a>

```python
import os
import torchvision
```

### Obtaining and Organizing the Dataset <a id="obtaining-and-organizing-the-dataset-2" name="obtaining-and-organizing-the-dataset-2"></a>

The competition dataset is divided into a training set and a test set, which contain 10222 and 10357 JPEG images
of three RGB (color) channels, respectively.
Among the training dataset,
there are 120 breeds of dogs
such as Labradors, Poodles, Dachshunds, Samoyeds, Huskies, Chihuahuas, and Yorkshire Terriers.

#### Downloading the Dataset <a id="downloading-the-dataset-3" name="downloading-the-dataset-3"></a>

After logging into Kaggle,
you can click on the "Data" tab on the
competition webpage shown in [Figure: The dog breed identification competition website](#fig_kaggle_dog) and download the dataset by clicking the "Download All" button.
After unzipping the downloaded file in `../data`, you will find the entire dataset in the following paths:

* ../data/dog-breed-identification/labels.csv
* ../data/dog-breed-identification/sample_submission.csv
* ../data/dog-breed-identification/train
* ../data/dog-breed-identification/test

You may have noticed that the above structure is
similar to that of the CIFAR-10 competition in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10), where folders `train/` and `test/` contain training and testing dog images, respectively, and `labels.csv` contains
the labels for the training images.
Similarly, to make it easier to get started, we provide a small sample of the dataset mentioned above: `train_valid_test_tiny.zip`.
If you are going to use the full dataset for the Kaggle competition, you need to change the `demo` variable below to `False`.

<a id="kaggle-dog-downloading-the-dataset" name="kaggle-dog-downloading-the-dataset"></a>

```python
#@save
d2l.DATA_HUB['dog_tiny'] = (d2l.DATA_URL + 'kaggle_dog_tiny.zip',
                            '0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d')

# If you use the full dataset downloaded for the Kaggle competition, change
# the variable below to `False`
demo = True
if demo:
    data_dir = d2l.download_extract('dog_tiny')
else:
    data_dir = os.path.join('..', 'data', 'dog-breed-identification')
```

#### Organizing the Dataset <a id="organizing-the-dataset-2" name="organizing-the-dataset-2"></a>

We can organize the dataset similarly to what we did in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10), namely splitting out
a validation set from the original training set, and moving images into subfolders grouped by labels.

The `reorg_dog_data` function below reads
the training data labels, splits out the validation set, and organizes the training set.

<a id="kaggle-dog-organizing-the-dataset" name="kaggle-dog-organizing-the-dataset"></a>

```python
def reorg_dog_data(data_dir, valid_ratio):
    labels = d2l.read_csv_labels(os.path.join(data_dir, 'labels.csv'))
    d2l.reorg_train_valid(data_dir, labels, valid_ratio)
    d2l.reorg_test(data_dir)

batch_size = 32 if demo else 128
valid_ratio = 0.1
reorg_dog_data(data_dir, valid_ratio)
```

### Image Augmentation <a id="image-augmentation-4" name="image-augmentation-4"></a>

Recall that this dog breed dataset
is a subset of the ImageNet dataset,
whose images
are larger than those of the CIFAR-10 dataset
in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10).
The following
lists a few image augmentation operations
that might be useful for relatively larger images.

<a id="kaggle-dog-image-augmentation-1" name="kaggle-dog-image-augmentation-1"></a>

```python
transform_train = torchvision.transforms.Compose([
    # Randomly crop the image to obtain an image with an area of 0.08 to 1 of
    # the original area and height-to-width ratio between 3/4 and 4/3. Then,
    # scale the image to create a new 224 x 224 image
    torchvision.transforms.RandomResizedCrop(224, scale=(0.08, 1.0),
                                             ratio=(3.0/4.0, 4.0/3.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    # Randomly change the brightness, contrast, and saturation
    torchvision.transforms.ColorJitter(brightness=0.4,
                                       contrast=0.4,
                                       saturation=0.4),
    # Add random noise
    torchvision.transforms.ToTensor(),
    # Standardize each channel of the image
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
```

During prediction,
we only use image preprocessing operations
without randomness.

<a id="kaggle-dog-image-augmentation-2" name="kaggle-dog-image-augmentation-2"></a>

```python
transform_test = torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    # Crop a 224 x 224 square area from the center of the image
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])
```

### Reading the Dataset <a id="reading-the-dataset-6" name="reading-the-dataset-6"></a>

As in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10),
we can read the organized dataset
consisting of raw image files.

<a id="kaggle-dog-reading-the-dataset-1" name="kaggle-dog-reading-the-dataset-1"></a>

```python
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]
```

Below we create data iterator instances
the same way
as in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10).

<a id="kaggle-dog-reading-the-dataset-2" name="kaggle-dog-reading-the-dataset-2"></a>

```python
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True, drop_last=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False,
                                         drop_last=True)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False,
                                        drop_last=False)
```

### Fine-Tuning a Pretrained Model <a id="fine-tuning-a-pretrained-model" name="fine-tuning-a-pretrained-model"></a>

Again,
the dataset for this competition is a subset of the ImageNet dataset.
Therefore, we can use the approach discussed in
[Fine-Tuning](#sec_fine_tuning)
to select a model pretrained on the
full ImageNet dataset and use it to extract image features to be fed into a
custom small-scale output network.
High-level APIs of deep learning frameworks
provide a wide range of models
pretrained on the ImageNet dataset.
Here, we choose
a pretrained ResNet-34 model,
where we simply reuse
the input of this model's output layer
(i.e., the extracted
features).
Then we can replace the original output layer with a small custom
output network that can be trained,
such as stacking two
fully connected layers.
Different from the experiment in
[Fine-Tuning](#sec_fine_tuning),
the following does
not retrain the pretrained model used for feature
extraction. This reduces training time and
memory for storing gradients.

Recall that we
standardized images using
the means and standard deviations of the three RGB channels for the full ImageNet dataset.
In fact,
this is also consistent with the standardization operation
by the pretrained model on ImageNet.

<a id="kaggle-dog-fine-tuning-a-pretrained-model-1" name="kaggle-dog-fine-tuning-a-pretrained-model-1"></a>

```python
def get_net(devices):
    finetune_net = nn.Sequential()
    finetune_net.features = torchvision.models.resnet34(
        weights=torchvision.models.ResNet34_Weights.DEFAULT)
    # Remove the ImageNet output layer to expose the 512 pooled features
    finetune_net.features.fc = nn.Identity()
    # Define a new output network (there are 120 output categories)
    finetune_net.output_new = nn.Sequential(nn.Linear(512, 256),
                                            nn.ReLU(),
                                            nn.Linear(256, 120))
    # Move the model to devices
    finetune_net = finetune_net.to(devices[0])
    # Freeze parameters of feature layers
    for param in finetune_net.features.parameters():
        param.requires_grad = False
    # Keep the pretrained batch normalization statistics frozen as well
    finetune_net.features.eval()
    return finetune_net
```

Before calculating the loss,
we first obtain the input of the pretrained model's output layer, i.e., the extracted feature.
Then we use this feature as input for our small custom output network to calculate the loss.

<a id="kaggle-dog-fine-tuning-a-pretrained-model-2" name="kaggle-dog-fine-tuning-a-pretrained-model-2"></a>

```python
loss = nn.CrossEntropyLoss(reduction='none')

def evaluate_loss(data_iter, net, devices):
    l_sum, n = 0.0, 0
    for features, labels in data_iter:
        features, labels = features.to(devices[0]), labels.to(devices[0])
        outputs = net(features)
        l = loss(outputs, labels)
        l_sum += l.sum()
        n += labels.numel()
    return l_sum / n
```

### Defining the Training Function <a id="defining-the-training-function-2" name="defining-the-training-function-2"></a>

We will select the model and tune hyperparameters according to the model's performance on the validation set. The model training function `train` only
iterates parameters of the small custom output network.

<a id="kaggle-dog-defining-the-training-function" name="kaggle-dog-defining-the-training-function"></a>

```python
def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    # Only train the small custom output network
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    trainer = torch.optim.SGD((param for param in net.parameters()
                               if param.requires_grad), lr=lr,
                              momentum=0.9, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(2)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            features, labels = features.to(devices[0]), labels.to(devices[0])
            trainer.zero_grad()
            output = net(features)
            l = loss(output, labels).sum()
            l.backward()
            trainer.step()
            metric.add(l, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1], None))
        measures = f'train loss {metric[0] / metric[1]:.3f}'
        if valid_iter is not None:
            valid_loss = evaluate_loss(valid_iter, net, devices)
            animator.add(epoch + 1, (None, valid_loss.detach().cpu()))
        scheduler.step()
    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[1] * num_epochs / timer.sum():.1f}'
          f' examples/sec on {str(devices)}')
```

### Training and Validating the Model <a id="training-and-validating-the-model-2" name="training-and-validating-the-model-2"></a>

Now we can train and validate the model.
The following hyperparameters are all tunable.
For example, the number of epochs can be increased. Because `lr_period` and `lr_decay` are set to 2 and 0.9, respectively, the learning rate of the optimization algorithm will be multiplied by 0.9 after every 2 epochs.

<a id="kaggle-dog-training-and-validating-the-model" name="kaggle-dog-training-and-validating-the-model"></a>

```python
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 10, 1e-3, 1e-4
lr_period, lr_decay, net = 2, 0.9, get_net(devices)
train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
      lr_decay)
```

### Classifying the Testing Set and Submitting Results on Kaggle <a id="classifying-the-testing-set-and-submitting-results-on-kaggle-2" name="classifying-the-testing-set-and-submitting-results-on-kaggle-2"></a>

Similar to the final step in [Image Classification (CIFAR-10) on Kaggle](#sec_kaggle_cifar10),
in the end all the labeled data (including the validation set) are used for training the model and classifying the testing set.
We will use the trained custom output network
for classification.

<a id="kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle" name="kaggle-dog-classifying-the-testing-set-and-submitting-results-on-kaggle"></a>

```python
net = get_net(devices)
train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

preds = []
for data, label in test_iter:
    output = torch.nn.functional.softmax(net(data.to(devices[0])), dim=1)
    preds.extend(output.cpu().detach().numpy())
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(train_valid_ds.classes) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')
```

The above code
will generate a `submission.csv` file
to be submitted
to Kaggle in the same way described in [Section 4.7](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_kaggle_house).

### Summary <a id="summary-14" name="summary-14"></a>

* Images in the ImageNet dataset are larger (with varying dimensions) than CIFAR-10 images. We may modify image augmentation operations for tasks on a different dataset.
* To classify a subset of the ImageNet dataset, we can leverage pre-trained models on the full ImageNet dataset to extract features and only train a custom small-scale output network. This will lead to less computational time and memory cost.

### Exercises <a id="exercises-14" name="exercises-14"></a>

1. The competition scores a submission by the average cross-entropy of the predicted probabilities of the true breeds, so the code submits softmax outputs and reports the validation loss rather than the accuracy.
    1. Compute the score of a submission that assigns probability $1/120$ to every breed.
    1. A submission puts probability 1 on its predicted breed and 0 on all others, and the scorer clips every probability to the interval $[10^{-15}, 1 - 10^{-15}]$. Compute its score when 10% of its predictions are wrong, and compare it with the uniform submission.
    1. Divide the logits of the trained output network by a temperature $T \gt  0$, and choose $T$ by minimizing the validation loss over a grid of values. Report the best $T$ and the validation loss before and after the change, and explain why the validation accuracy does not change.
1. When using the full Kaggle competition dataset, what results can you achieve when you increase `batch_size` (batch size) and `num_epochs` (number of epochs) while setting some other hyperparameters as `lr = 0.01`, `lr_period = 10`, and `lr_decay = 0.1`?
1. Do you get better results if you use a deeper pretrained model? How do you tune hyperparameters? Can you further improve the results?
1. The output network takes the pooled features that enter the pretrained model's output layer. Feed it instead the 1000 ImageNet class scores that this layer produces, and compare the validation loss after the same 10 epochs on the full dataset. Explain the result using the fact that the 1000 ImageNet classes include more than a hundred dog breeds.
1. The pretrained network is frozen, so the features of the training images could be computed once and cached, which rules out random augmentation. Count the forward passes through the pretrained network over 10 epochs of the section's training, with and without a cache. Implement training on cached features of the training images under the test transform (resize and center crop), and compare the time per epoch and the validation loss on the full dataset with those of the section's training. State whether augmentation still lowers the validation loss when only the output network is trained.

[Discussions](https://d2l.discourse.group/t/1481)
