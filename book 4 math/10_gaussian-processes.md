# Gaussian Processes <a id="chap_gp" name="chap_gp"></a>

## Table of Contents

- [Introduction to Gaussian Processes](#introduction-to-gaussian-processes)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Gaussian Process Priors](#gaussian-process-priors)
  - [Definition](#definition)
  - [A Simple Gaussian Process](#a-simple-gaussian-process)
  - [From Weight Space to Function Space](#from-weight-space-to-function-space)
  - [The Radial Basis Function (RBF) Kernel](#the-radial-basis-function-rbf-kernel)
  - [The Neural Network Kernel](#the-neural-network-kernel)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Gaussian Process Inference](#gaussian-process-inference)
  - [Posterior Inference for Regression](#posterior-inference-for-regression)
  - [Equations for Making Predictions and Learning Kernel Hyperparameters in GP Regression](#equations-for-making-predictions-and-learning-kernel-hyperparameters-in-gp-regression)
  - [Interpreting Equations for Learning and Predictions](#interpreting-equations-for-learning-and-predictions)
  - [Worked Example from Scratch](#worked-example-from-scratch)
  - [Making Life Easy with GPyTorch](#making-life-easy-with-gpytorch)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)

**Andrew Gordon Wilson** (*New York University and Amazon*)

Gaussian processes (GPs) are ubiquitous. You have already encountered many examples of GPs without realizing it. Any model that is linear in its parameters with a Gaussian distribution over the parameters is a Gaussian process. This class spans discrete models, including random walks, and autoregressive processes, as well as continuous models, including Bayesian linear regression models, polynomials, Fourier series, radial basis functions, and even neural networks with an infinite number of hidden units. There is a running joke that "everything is a special case of a Gaussian process".

Learning about Gaussian processes is important for three reasons: (1) they provide a _function space_ perspective of modelling, which makes understanding a variety of model classes, including deep neural networks, much more approachable; (2) they have an extraordinary range of applications where they are state-of-the-art, including active learning, hyperparameter learning, auto-ML, and spatiotemporal regression; (3) over the last few years, algorithmic advances have made Gaussian processes increasingly scalable and relevant, harmonizing with deep learning through frameworks such as [GPyTorch](https://gpytorch.ai) (Gardner et al., 2018). Indeed, GPs and deep neural networks are not competing approaches, but highly complementary, and can be combined to great effect. These algorithmic advances are not just relevant to Gaussian processes, but provide a foundation in numerical methods that is broadly useful in deep learning.

In this chapter, we introduce Gaussian processes. In the introductory notebook, we start by reasoning intuitively about what Gaussian processes are and how they directly model functions. In the priors notebook, we focus on how to specify Gaussian process priors. We directly connect the traditional weight-space approach to modelling to function space, which will help us reason about constructing and understanding machine learning models, including deep neural networks. We then introduce popular covariance functions, also known as _kernels_, which control the generalization properties of a Gaussian process. A GP with a given kernel defines a prior over functions. In the inference notebook, we will show how to use data to infer a _posterior_, in order to make predictions. This notebook contains from-scratch code for making predictions with a Gaussian process, as well as an introduction to GPyTorch. In upcoming notebooks, we will introduce the numerics behind Gaussian processes, which is useful for scaling Gaussian processes but also a powerful general foundation for deep learning, and advanced use-cases such as hyperparameter tuning in deep learning. Our examples will make use of GPyTorch, which makes Gaussian processes scale, and is closely integrated with deep learning functionality and PyTorch.

## Introduction to Gaussian Processes <a id="introduction-to-gaussian-processes" name="introduction-to-gaussian-processes"></a>

In many cases, machine learning amounts to estimating parameters from data. These parameters are often numerous and relatively uninterpretable --- such as the weights of a neural network. Gaussian processes, by contrast, provide a mechanism for directly reasoning about the high-level properties of functions that could fit our data. For example, we may have a sense of whether these functions are quickly varying, periodic, involve conditional independencies, or translation invariance. Gaussian processes enable us to easily incorporate these properties into our model, by directly specifying a Gaussian distribution over the function values that could fit our data. 

Let's get a feel for how Gaussian processes operate, by starting with some examples.

Suppose we observe the following dataset, of regression targets (outputs), $y$, indexed by inputs, $x$. As an example, the targets could be changes in carbon dioxide concentrations, and the inputs could be the times at which these targets have been recorded. What are some features of the data? How quickly does it seem to vary? Do we have data points collected at regular intervals, or are there missing inputs? How would you imagine filling in the missing regions, or forecasting up until $x=25$?

![Observed data.](img/gp-observed-data.svg)

In order to fit the data with a Gaussian process, we start by specifying a prior distribution over what types of functions we might believe to be reasonable. Here we show several sample functions from a Gaussian process. Does this prior look reasonable? Note here we are not looking for functions that fit our dataset, but instead for specifying reasonable high-level properties of the solutions, such as how quickly they vary with inputs. Note that we will see code for reproducing all of the plots in this notebook, in the next notebooks on priors and inference.

![Sample prior functions that we may want to represent with our model.](img/gp-sample-prior-functions.svg)

Once we condition on data, we can use this prior to infer a posterior distribution over functions that could fit the data. Here we show sample posterior functions.

![Sample posterior functions, once we have observed the data.](img/gp-sample-posterior-functions.svg)

We see that each of these functions is entirely consistent with our data, perfectly running through each observation. In order to use these posterior samples to make predictions, we can average the values of every possible sample function from the posterior, to create the curve below, in thick blue. Note that we do not actually have to take an infinite number of samples to compute this expectation; as we will see later, we can compute the expectation in closed form. 

![Posterior samples, alongside posterior mean, which can be used for point predictions, in blue.](img/gp-posterior-samples.svg)

We may also want a representation of uncertainty, so we know how confident we should be in our predictions. Intuitively, we should have more uncertainty where there is more variability in the sample posterior functions, as this tells us there are many more possible values the true function could take. This type of uncertainty is called _epistemic uncertainty_, which is the _reducible uncertainty_ associated with lack of information. As we acquire more data, this type of uncertainty disappears, as there will be increasingly fewer solutions consistent with what we observe. Like with the posterior mean, we can compute the posterior variance (the variability of these functions in the posterior) in closed form. With shade, we show two times the posterior standard deviation on either side of the mean, creating a _credible interval_ that has a 95% probability of containing the true value of the function for any input $x$.

![Posterior samples, including 95% credible set.](img/gp-posterior-samples-95.svg)

The plot looks somewhat cleaner if we remove the posterior samples, simply visualizing the data, posterior mean, and 95% credible set. Notice how the uncertainty grows away from the data, a property of epistemic uncertainty. 

![Point predictions, and credible set.](img/gp-point-predictions.svg)

The properties of the Gaussian process that we used to fit the data are strongly controlled by what's called a _covariance function_, also known as a _kernel_. The covariance function we used is called the _RBF (Radial Basis Function) kernel_, which has the form

$$ k\_{\textrm{RBF}}(x,x') = \textrm{Cov}(f(x),f(x')) = a^2 \exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right) $$

The _hyperparameters_ of this kernel are interpretable. The _amplitude_ parameter $a$ controls the vertical scale over which the function is varying, and the _length-scale_ parameter
$\ell$
controls the rate of variation (the wiggliness) of the function. Larger $a$ means larger function values, and larger 
$\ell$ 
means more slowly varying functions. Let's see what happens to our sample prior and posterior functions as we vary $a$ and 
$\ell$. 

The _length-scale_ has a particularly pronounced effect on the predictions and uncertainty of a GP. At 
$||x-x'|| = \ell$
, the covariance between a pair of function values is $a^2\exp(-0.5)$. At larger distances than 
$\ell$
, the values of the function values become nearly uncorrelated. This means that if we want to make a prediction at a point $x\_\ast$, then function values with inputs $x$ such that
$||x-x'||\gt \ell$
will not have a strong effect on our predictions. 

Let's see how changing the lengthscale affects sample prior and posterior functions, and credible sets. The above fits use a length-scale of $2$. Let's now consider 
$\ell = 0.1, 0.5, 2, 5, 10$
. A length-scale of $0.1$ is very small relative to the range of the input domain we are considering, $25$. For example, the values of the function at $x=5$ and $x=10$ will have essentially no correlation at such a length-scale. On the other hand, for a length-scale of $10$, the function values at these inputs will be highly correlated. Note that the vertical scale changes in the following figures.

![priorpoint1](img/gp-priorpoint1.svg)
![postpoint1](img/gp-postpoint1.svg)

![priorpoint5](img/gp-priorpoint5.svg)
![postpoint5](img/gp-postpoint5.svg)

![prior2](img/gp-prior2.svg)
![post2](img/gp-post2.svg)

![prior5](img/gp-prior5.svg)
![post5](img/gp-post5.svg)

Notice as the length-scale increases the 'wiggliness' of the functions decrease, and our uncertainty decreases. If the length-scale is small, the uncertainty will quickly increase as we move away from the data, as the datapoints become less informative about the function values. 

Now, let's vary the amplitude parameter, holding the length-scale fixed at $2$. Note the vertical scale is held fixed for the prior samples, and varies for the posterior samples, so you can clearly see both the increasing scale of the function, and the fits to the data.

![priorap1](img/gp-priorap1.svg)
![postapoint1](img/gp-postapoint1.svg)

![priora2](img/gp-priora2.svg)
![posta2](img/gp-posta2.svg)

![priora8](img/gp-priora8.svg)
![posta8](img/gp-posta8.svg)

We see the amplitude parameter affects the scale of the function, but not the rate of variation. At this point, we also have the sense that the generalization performance of our procedure will depend on having reasonable values for these hyperparameters. Values of $\ell=2$ and $a=1$ appeared to provide reasonable fits, while some of the other values did not. Fortunately, there is a robust and automatic way to specify these hyperparameters, using what is called the _marginal likelihood_, which we will return to in the notebook on inference. 

So what is a GP, really? As we started, a GP simply says that any collection of function values 
$f(x\_1),\dots,f(x\_n)$,
indexed by any collection of inputs 
$x\_1,\dots,x\_n$
has a joint multivariate Gaussian distribution. The mean vector $\mu$ of this distribution is given by a _mean function_, which is typically taken to be a constant or zero. The covariance matrix of this distribution is given by the _kernel_ evaluated at all pairs of the inputs $x$. 

$$\begin{bmatrix}f(x) \\\\f(x\_1) \\\\ \vdots \\\\ f(x\_n) \end{bmatrix}\sim \mathcal{N}\left(\mu, \begin{bmatrix}k(x,x) & k(x, x\_1) & \dots & k(x,x\_n) \\\\ k(x\_1,x) & k(x\_1,x\_1) & \dots & k(x\_1,x\_n) \\\\ \vdots & \vdots & \ddots & \vdots \\\\ k(x\_n, x) & k(x\_n, x\_1) & \dots & k(x\_n,x\_n) \end{bmatrix}\right)$$

<p align="right">(1)</p>

<a id="eq_gp_prior" name="eq_gp_prior"></a>

Equation [Eq. 1](#eq_gp_prior) specifies a GP prior. We can compute the conditional distribution of $f(x)$ for any $x$ given $f(x\_1), \dots, f(x\_n)$, the function values we have observed. This conditional distribution is called the _posterior_, and it is what we use to make predictions.

In particular, 

$$f(x) | f(x\_1), \dots, f(x\_n) \sim \mathcal{N}(m,s^2)$$

where

$$m = k(x,x\_{1:n}) k(x\_{1:n},x\_{1:n})^{-1} f(x\_{1:n})$$

$$s^2 = k(x,x) - k(x,x\_{1:n})k(x\_{1:n},x\_{1:n})^{-1}k(x,x\_{1:n})$$

where $k(x,x\_{1:n})$ is a $1 \times n$ vector formed by evaluating $k(x,x\_{i})$ for $i=1,\dots,n$ and $k(x\_{1:n},x\_{1:n})$ is an $n \times n$ matrix formed by evaluating $k(x\_i,x\_j)$ for $i,j = 1,\dots,n$. $m$ is what we can use as a point predictor for any $x$, and $s^2$ is what we use for uncertainty: if we want to create an interval with a 95% probability that $f(x)$ is in the interval, we would use $m \pm 2s$. The predictive means and uncertainties for all the above figures were created using these equations. The observed data points were given by
$f(x\_1), \dots, f(x\_n)$
and chose a fine-grained set of $x$ points to make predictions.

Let's suppose we observe a single datapoint, $f(x\_1)$, and we want to determine the value of $f(x)$ at some $x$. Because $f(x)$ is described by a Gaussian process, we know the joint distribution over
$(f(x), f(x\_1))$
is Gaussian: 

$$
\begin{bmatrix}
f(x) \\\\ 
f(x\_1) \\
\end{bmatrix}
\sim
\mathcal{N}\left(\mu, 
\begin{bmatrix}
k(x,x) & k(x, x\_1) \\
k(x\_1,x) & k(x\_1,x\_1)
\end{bmatrix}
\right)
$$

The off-diagonal expression $k(x,x\_1) = k(x\_1,x)$
tells us how correlated the function values will be --- how strongly determined $f(x)$
will be from $f(x\_1)$.
We have seen already that if we use a large length-scale, relative to the distance between $x$ and $x\_1$,
$||x-x\_1||$, then the function values will be highly correlated. We can visualize the process of determining $f(x)$ from $f(x\_1)$ both in the space of functions, and in the joint distribution over $f(x\_1), f(x)$. Let's initially consider an $x$ such that $k(x,x\_1) = 0.9$, and $k(x,x)=1$, meaning that the value of $f(x)$ is moderately correlated with the value of $f(x\_1)$. In the joint distribution, the contours of constant probability will be relatively narrow ellipses.

Suppose we observe $f(x\_1) = 1.2$.
To condition on this value of $f(x\_1)$,
we can draw a horizontal line at $1.2$ on our plot of the density, and see that the value of $f(x)$ 
is mostly constrained to $[0.64,1.52]$. We have also drawn this plot in function space, showing the observed
point $f(x\_1)$ in orange, and 1 standard deviation of the Gaussian process predictive distribution for $f(x)$
in blue, about the mean value of $1.08$.

![Contours of constant probability of a bivariate Gaussian density over $f(x\_1)$ and $f(x)$ with $k(x,x\_1) = 0.9$.](https://user-images.githubusercontent.com/6753639/206867364-b4707db5-0c2e-4ae4-a412-8292bca4d08d.svg)
![Gaussian process predictive distribution in function space at $f(x)$, with $k(x,x\_1) = 0.9$.](https://user-images.githubusercontent.com/6753639/206867367-3815720c-93c8-4b4b-80e7-296db1d3553b.svg)

Now suppose we have a stronger correlation, $k(x,x\_1) = 0.95$.
Now the ellipses have narrowed further, and the value of $f(x)$ 
is even more strongly determined by $f(x\_1)$. Drawing a horizontal line at $1.2$, we see the contours for $f(x)$
support values mostly within $[0.83, 1.45]$. Again, we also show the plot in function space, with one standard 
deviation about the mean predictive value of $1.14$.

![Contours of constant probability of a bivariate Gaussian density over $f(x\_1)$ and $f(x)$ with $k(x,x\_1) = 0.95$.](https://user-images.githubusercontent.com/6753639/206867797-20e42783-31de-4c50-8103-e9441ba6d0a9.svg)
![Gaussian process predictive distribution in function space at $f(x)$, with $k(x,x\_1)$ = 0.95.](https://user-images.githubusercontent.com/6753639/206867800-d9fc7add-649d-492c-8848-cab07c8fb83e.svg)

We see that the posterior mean predictor of our Gaussian process is closer to $1.2$, because there is now a stronger correlation. We also see that our uncertainty (the error bars) have somewhat decreased. Despite the strong correlation between these function values, our uncertainty is still rightly quite large, because we have only observed a single data point! 

This procedure can give us a posterior on $f(x)$ for any $x$, for any number of points we have observed. Suppose we observe $f(x\_1), f(x\_2), f(x\_3)$. We now visualize the posterior for $f(x)$ at a particular $x=x'$ in function space. The exact distribution for $f(x)$ is given by the above equations. $f(x)$ is Gaussian distributed, with mean

$$m = k(x,x\_{1:3}) k(x\_{1:3},x\_{1:3})^{-1} f(x\_{1:3})$$

and variance 

$$s^2 = k(x,x) - k(x,x\_{1:3})k(x\_{1:3},x\_{1:3})^{-1}k(x,x\_{1:3})$$

In this introductory notebook, we have been considering _noise free_ observations. As we will see, it is easy to include observation noise. If we assume that the data are generated from a latent noise free function $f(x)$ plus iid Gaussian noise 
$\epsilon(x) \sim \mathcal{N}(0,\sigma^2)$
with variance $\sigma^2$, then our covariance function simply becomes 
$k(x\_i,x\_j) \to k(x\_i,x\_j) + \delta\_{ij}\sigma^2$,
where $\delta\_{ij} = 1$ if $i=j$ and $0$ otherwise.

We have already started getting some intuition about how we can use a Gaussian process to specify a prior and posterior over solutions, and how the kernel function affects the properties of these solutions. In the following notebooks, we will precisely show how to specify a Gaussian process prior, introduce and derive various kernel functions, and then go through the mechanics of how to automatically learn kernel hyperparameters, and form a Gaussian process posterior to make predictions. While it takes time and practice to get used to concepts such as a "distributions over functions", the actual mechanics of finding the GP predictive equations is actually quite simple --- making it easy to get practice to form an intuitive understanding of these concepts.

### Summary <a id="summary" name="summary"></a>

In typical machine learning, we specify a function with some free parameters (such as a neural network and its weights), and we focus on estimating those parameters, which may not be interpretable. With a Gaussian process, we instead reason about distributions over functions directly, which enables us to reason about the high-level properties of the solutions. These properties are controlled by a covariance function (kernel), which often has a few highly interpretable hyperparameters. These hyperparameters include the _length-scale_, which controls how rapidly (how wiggly) the functions are. Another hyperparameter is the amplitude, which controls the vertical scale over which our functions are varying. 
Representing many different functions that can fit the data, and combining them all together into a predictive distribution, is a distinctive feature of Bayesian methods. Because there is a greater amount of variability between possible solutions far away from the data, our uncertainty intuitively grows as we move from the data. 

A Gaussian process represents a distribution over functions by specifying a multivariate normal (Gaussian) distribution over all possible function values. It is possible to easily manipulate Gaussian distributions to find the distribution of one function value based on the values of any set of other values. In other words, if we observe a set of points, then we can condition on these points and infer a distribution over what the value of the function might look like at any other input. How we model the correlations between these points is determined by the covariance function and is what defines the generalization properties of the Gaussian process. While it takes time to get used to Gaussian processes, they are easy to work with, have many applications, and help us understand and develop other model classes, like neural networks.

### Exercises <a id="exercises" name="exercises"></a>

1. What is the difference between epistemic uncertainty versus observation uncertainty?
2. Besides rate of variation and amplitude, what other properties of functions might we want to consider, and what would be real-world examples of functions that have those properties?
3. The RBF covariance function we considered says that covariances (and correlations) between observations decrease with their distance in the input space (times, spatial locations, etc.). Is this a reasonable assumption? Why or why not?
4. Is a sum of two Gaussian variables Gaussian? Is a product of two Gaussian variables Gaussian? If (a,b) have a joint Gaussian distribution, is a|b (a given b) Gaussian? Is a Gaussian?
5. Repeat the exercise where we observe a data point at $f(x\_1) = 1.2$, but now suppose we additionally observe $f(x\_2) = 1.4$. Let $k(x,x\_1) = 0.9$, and $k(x,x\_2) = 0.8$. Will we be more or less certain about the value of $f(x)$, than when we had only observed $f(x\_1)$? What is the mean and 95\% credible set for our value of $f(x)$ now?
6. Do you think increasing our estimate of observation noise would increase or decrease our estimate of the length-scale of the ground truth function?
7. As we move away from the data, suppose the uncertainty in our predictive distribution increases to a point, then stops increasing. Why might that happen?

[Discussions](https://d2l.discourse.group/t/12115)

## Gaussian Process Priors <a id="gaussian-process-priors" name="gaussian-process-priors"></a>

Understanding Gaussian processes (GPs) is important for reasoning about model construction and generalization, and for achieving state-of-the-art performance in a variety of applications, including active learning, and hyperparameter tuning in deep learning. GPs are everywhere, and it is in our interests to know what they are and how we can use them.

In this section, we introduce Gaussian process _priors_ over functions. In the next notebook, we show how to use these priors to do _posterior inference_ and make predictions. The next section can be viewed as "GPs in a nutshell", quickly giving what you need to apply Gaussian processes in practice.

<a id="gp-priors-gaussian-process-priors" name="gp-priors-gaussian-process-priors"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="gp-priors-gaussian-process-priors-1" name="gp-priors-gaussian-process-priors-1"></a>

```python
from scipy.spatial import distance_matrix
```

<a id="gp-priors-gaussian-process-priors-2" name="gp-priors-gaussian-process-priors-2"></a>

```python
d2l.set_figsize()
```

### Definition <a id="definition" name="definition"></a>

A Gaussian process is defined as _a collection of random variables, any finite number of which have a joint Gaussian distribution_. If a function $f(x)$ is a Gaussian process, with _mean function_ $m(x)$ and _covariance function_ or _kernel_ $k(x,x')$, $f(x) \sim \mathcal{GP}(m, k)$, then any collection of function values queried at any collection of input points $x$ (times, spatial locations, image pixels, etc.), has a joint multivariate Gaussian distribution with mean vector $\mu$ and covariance matrix $K$: $f(x\_1),\dots,f(x\_n) \sim \mathcal{N}(\mu, K)$, where $\mu\_i = \mathbb{E}[f(x\_i)] = m(x\_i)$ and $K\_{ij} = \textrm{Cov}(f(x\_i),f(x\_j)) = k(x\_i,x\_j)$.

This definition may seem abstract and inaccessible, but Gaussian processes are in fact very simple objects. Any function

$$f(x) = w^{\top} \phi(x) = \langle w, \phi(x) \rangle,$$

<p align="right">(2)</p>

<a id="eq_gp-function" name="eq_gp-function"></a>

with $w$ drawn from a Gaussian (normal) distribution, and $\phi$ being any vector of basis functions, for example $\phi(x) = (1, x, x^2, ..., x^d)^{\top}$,
is a Gaussian process. Moreover, any Gaussian process $f(x)$ can be expressed in the form of equation [Eq. 2](#eq_gp-function). Let's consider a few concrete examples, to begin getting acquainted with Gaussian processes, after which we can appreciate how simple and useful they really are.

### A Simple Gaussian Process <a id="a-simple-gaussian-process" name="a-simple-gaussian-process"></a>

Suppose $f(x) = w\_0 + w\_1 x$, and $w\_0, w\_1 \sim \mathcal{N}(0,1)$, with $w\_0, w\_1, x$ all in one dimension. We can equivalently write this function as the inner product $f(x) = (w\_0, w\_1)(1, x)^{\top}$. In [Eq. 2](#eq_gp-function) above, $w = (w\_0, w\_1)^{\top}$ and $\phi(x) = (1,x)^{\top}$.

For any $x$, $f(x)$ is a sum of two Gaussian random variables. Since Gaussians are closed under addition, $f(x)$ is also a Gaussian random variable for any $x$. In fact, we can compute for any particular $x$ that $f(x)$ is $\mathcal{N}(0,1+x^2)$. Similarly, the joint distribution for any collection of function values, $(f(x\_1),\dots,f(x\_n))$, for any collection of inputs $x\_1,\dots,x\_n$, is a multivariate Gaussian distribution. Therefore $f(x)$ is a Gaussian process.

In short, $f(x)$ is a _random function_, or a _distribution over functions_. We can gain some insights into this distribution by repeatedly sampling values for $w\_0, w\_1$, and visualizing the corresponding functions $f(x)$, which are straight lines with slopes and different intercepts, as follows:

<a id="gp-priors-a-simple-gaussian-process" name="gp-priors-a-simple-gaussian-process"></a>

```python
def lin_func(x, n_sample):
    preds = np.zeros((n_sample, x.shape[0]))
    for ii in range(n_sample):
        w = np.random.normal(0, 1, 2)
        y = w[0] + w[1] * x
        preds[ii, :] = y
    return preds

x_points = np.linspace(-5, 5, 50)
outs = lin_func(x_points, 10)
lw_bd = -2 * np.sqrt((1 + x_points ** 2))
up_bd = 2 * np.sqrt((1 + x_points ** 2))

d2l.plt.fill_between(x_points, lw_bd, up_bd, alpha=0.25)
d2l.plt.plot(x_points, np.zeros(len(x_points)), linewidth=4, color='black')
d2l.plt.plot(x_points, outs.T)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("f(x)", fontsize=20)
d2l.plt.show()
```

If $w\_0$ and $w\_1$ are instead drawn from $\mathcal{N}(0,\alpha^2)$, how do you imagine varying $\alpha$ affects the distribution over functions?

### From Weight Space to Function Space <a id="from-weight-space-to-function-space" name="from-weight-space-to-function-space"></a>

In the plot above, we saw how a distribution over parameters in a model induces a distribution over functions. While we often have ideas about the functions we want to model --- whether they're smooth, periodic, quickly varying, etc. --- it is relatively tedious to reason about the parameters, which are largely uninterpretable. Fortunately, Gaussian processes provide an easy mechanism to reason _directly_ about functions. Since a Gaussian distribution is entirely defined by its first two moments, its mean and covariance matrix, a Gaussian process by extension is defined by its mean function and covariance function.

In the above example, the mean function

$$m(x) = \mathbb{E}[f(x)] = \mathbb{E}[w\_0 + w\_1x] = \mathbb{E}[w\_0] + \mathbb{E}[w\_1]x = 0+0 = 0.$$

Similarly, the covariance function is

$$
\begin{aligned}
k(x,x') &= \textrm{Cov}(f(x),f(x')) = \mathbb{E}[f(x)f(x')]-\mathbb{E}[f(x)]\mathbb{E}[f(x')] \\
&= \mathbb{E}[w\_0^2 + w\_0w\_1x' + w\_1w\_0x + w\_1^2xx'] = 1 + xx'.
\end{aligned}
$$

Our distribution over functions can now be directly specified and sampled from, without needing to sample from the distribution over parameters. For example, to draw from $f(x)$, we can simply form our multivariate Gaussian distribution associated with any collection of $x$ we want to query, and sample from it directly. We will begin to see just how advantageous this formulation will be.

First, we note that essentially the same derivation for the simple straight line model above can be applied to find the mean and covariance function for _any_ model of the form $f(x) = w^{\top} \phi(x)$, with $w \sim \mathcal{N}(u,S)$. In this case, the mean function $m(x) = u^{\top}\phi(x)$, and the covariance function $k(x,x') = \phi(x)^{\top}S\phi(x')$. Since $\phi(x)$ can represent a vector of any non-linear basis functions, we are considering a very general model class, including models with even an _infinite_ number of parameters.

### The Radial Basis Function (RBF) Kernel <a id="the-radial-basis-function-rbf-kernel" name="the-radial-basis-function-rbf-kernel"></a>

The _radial basis function_ (RBF) kernel is the most popular covariance function for Gaussian processes, and kernel machines in general.
This kernel has the form $k\_{\textrm{RBF}}(x,x') = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$, where $a$ is an amplitude parameter, and $\ell$ is a _lengthscale_ hyperparameter.

Let's derive this kernel starting from weight space. Consider the function

$$f(x) = \sum\_{i=1}^J w\_i \phi\_i(x), w\_i  \sim \mathcal{N}\left(0,\frac{\sigma^2}{J}\right), \phi\_i(x) = \exp\left(-\frac{(x-c\_i)^2}{2\ell^2 }\right).$$

$f(x)$ is a sum of radial basis functions, with width $\ell$, centred at the points $c\_i$, as shown in the following figure.

<a id="gp-priors-rbf-basis-figure" name="gp-priors-rbf-basis-figure"></a>

```python
# Plot a handful of radial basis functions phi_i(x) centred at points c_i,
# and a sample f(x) = sum_i w_i phi_i(x) with w_i ~ N(0, sigma^2/J).
ell = 0.4
centres = np.linspace(-2, 2, 9)
xs = np.linspace(-3, 3, 400)
basis = np.exp(-((xs[:, None] - centres[None, :]) ** 2) / (2 * ell ** 2))

rng = np.random.default_rng(0)
w = rng.normal(0., 1. / np.sqrt(len(centres)), size=len(centres))
f = basis @ w

fig, ax = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].plot(xs, basis, alpha=0.7)
ax[0].set_title(r"Basis functions $\phi_i(x)$")
ax[0].set_xlabel("x")
ax[1].plot(xs, f, color="C3")
ax[1].set_title(r"$f(x) = \sum_i w_i \phi_i(x)$")
ax[1].set_xlabel("x")
d2l.plt.tight_layout()
d2l.plt.show()
```

We can recognize $f(x)$ as having the form $w^{\top} \phi(x)$, where $w = (w\_1,\dots,w\_J)^{\top}$ and $\phi(x)$ is a vector containing each of the radial basis functions. The covariance function of this Gaussian process is then

$$k(x,x') = \frac{\sigma^2}{J} \sum\_{i=1}^{J} \phi\_i(x)\phi\_i(x').$$

Now let's consider what happens as we take the number of parameters (and basis functions) to infinity. Let $c\_J = \log J$, $c\_1 = -\log J$, and $c\_{i+1}-c\_{i} = \Delta c = 2\frac{\log J}{J}$, and $J \to \infty$. The covariance function becomes the Riemann sum:

$$k(x,x') = \lim\_{J \to \infty} \frac{\sigma^2}{J} \sum\_{i=1}^{J} \phi\_i(x)\phi\_i(x') = \int\_{c\_0}^{c\_\infty} \phi\_c(x)\phi\_c(x') dc.$$

By setting $c\_0 = -\infty$ and $c\_\infty = \infty$, we spread the infinitely many basis functions across the whole real line, each
a distance $\Delta c \to 0$ apart:

$$
\begin{aligned}
k(x,x') &= \int\_{-\infty}^{\infty} \exp(-\frac{(x-c)^2}{2\ell^2}) \exp(-\frac{(x'-c)^2}{2\ell^2 }) dc \\
&= \sqrt{\pi}\ell \sigma^2 \exp(-\frac{(x-x')^2}{2(\sqrt{2} \ell)^2}) \propto k\_{\textrm{RBF}}(x,x').
\end{aligned}
$$

It is worth taking a moment to absorb what we have done here. By moving into the function space representation, we have derived how to represent a model with an _infinite_ number of parameters, using a finite amount of computation. A Gaussian process with an RBF kernel is a _universal approximator_, capable of representing any continuous function to arbitrary precision. We can intuitively see why from the above derivation. We can collapse each radial basis function to a point mass taking $\ell \to 0$, and give each point mass any height we wish.

So a Gaussian process with an RBF kernel is a model with an infinite number of parameters and much more flexibility than any finite neural network. Perhaps all the fuss about _overparametrized_ neural networks is misplaced. As we will see, GPs with RBF kernels do not overfit, and in fact provide especially compelling generalization performance on small datasets. Moreover, the examples in (Zhang, 2021), such as the ability to fit images with random labels perfectly but still generalize well on structured problems, can be perfectly reproduced using Gaussian processes (Wilson, 2020). Neural networks are not as distinct as we make them out to be.

We can build further intuition about Gaussian processes with RBF kernels, and hyperparameters such as _length-scale_, by sampling directly from the distribution over functions. As before, this involves a simple procedure:

1. Choose the input $x$ points we want to query the GP: $x\_1,\dots,x\_n$.
2. Evaluate $m(x\_i)$, $i = 1,\dots,n$, and $k(x\_i,x\_j)$ for $i,j = 1,\dots,n$ to respectively form the mean vector and covariance matrix $\mu$ and $K$, where $(f(x\_1),\dots,f(x\_n)) \sim \mathcal{N}(\mu, K)$.
3. Sample from this multivariate Gaussian distribution to obtain the sample function values.
4. Sample more times to visualize more sample functions queried at those points.

We illustrate this process in the figure below.

<a id="gp-priors-the-radial-basis-function-rbf-kernel" name="gp-priors-the-radial-basis-function-rbf-kernel"></a>

```python
def rbfkernel(x1, x2, ls=4.):  #@save
    dist = distance_matrix(np.expand_dims(x1, 1), np.expand_dims(x2, 1))
    return np.exp(-(1. / ls**2 / 2) * (dist ** 2))

x_points = np.linspace(0, 5, 50)
meanvec = np.zeros(len(x_points))
covmat = rbfkernel(x_points,x_points, 1)

prior_samples= np.random.multivariate_normal(meanvec, covmat, size=5);
d2l.plt.plot(x_points, prior_samples.T, alpha=0.5)
d2l.plt.show()
```

### The Neural Network Kernel <a id="the-neural-network-kernel" name="the-neural-network-kernel"></a>

Research on Gaussian processes in machine learning was triggered by research on neural networks. Radford Neal was pursuing ever larger Bayesian neural networks, ultimately showing in 1994 (later published in 1996, as it was one of the most infamous NeurIPS rejections) that such networks with an infinite number of hidden units become Gaussian processes with particular kernel functions (Neal, 1996). Interest in this derivation has re-surfaced, with ideas like the neural tangent kernel being used to investigate the generalization properties of neural networks (Matthews, 2018) (Novak, 2018). We can derive the neural network kernel as follows.

Consider a neural network function $f(x)$ with one hidden layer:

$$f(x) = b + \sum\_{i=1}^{J} v\_i h(x; u\_i).$$

$b$ is a bias, $v\_i$ are the hidden to output weights, $h$ is any bounded hidden unit transfer function, $u\_i$ are the input to hidden weights, and $J$ is the number of hidden units. Let $b$ and $v\_i$ be independent with zero mean and variances $\sigma\_b^2$ and $\sigma\_v^2/J$, respectively, and let the $u\_i$ have independent identical distributions. We can then use the central limit theorem to show that any collection of function values $f(x\_1),\dots,f(x\_n)$ has a joint multivariate Gaussian distribution.

The mean and covariance function of the corresponding Gaussian process are:

$$m(x) = \mathbb{E}[f(x)] = 0$$

$$k(x,x') = \textrm{Cov}[f(x),f(x')] = \mathbb{E}[f(x)f(x')] = \sigma\_b^2 + \frac{1}{J} \sum\_{i=1}^{J} \sigma\_v^2 \mathbb{E}[h\_i(x; u\_i)h\_i(x'; u\_i)]$$

In some cases, we can essentially evaluate this covariance function in closed form. Let $h(x; u) = \textrm{erf}(u\_0 + \sum\_{j=1}^{P} u\_j x\_j)$, where $\textrm{erf}(z) = \frac{2}{\sqrt{\pi}} \int\_{0}^{z} e^{-t^2} dt$, and $u \sim \mathcal{N}(0,\Sigma)$. Let $\tilde{x} = (1, x\_1, \dots, x\_P)^{\top}$ denote the input $x$ augmented with a leading $1$ to absorb the bias $u\_0$. Then

$$k(x,x') = \frac{2}{\pi} \arcsin\left(\frac{2 \tilde{x}^{\top} \Sigma \tilde{x}'}{\sqrt{(1 + 2 \tilde{x}^{\top} \Sigma \tilde{x})(1 + 2 \tilde{x}'^{\top} \Sigma \tilde{x}')}}\right).$$

The RBF kernel is _stationary_, meaning that it is _translation invariant_, and therefore can be written as a function of $\tau = x-x'$. Intuitively, stationarity means that the high-level properties of the function, such as rate of variation, do not change as we move in input space. The neural network kernel, however, is _non-stationary_. Below, we show sample functions from a Gaussian process with this kernel. We can see that the function looks qualitatively different near the origin.

### Summary <a id="summary-2" name="summary-2"></a>

The first step in performing Bayesian inference involves specifying a prior. Gaussian processes can be used to specify a whole prior over functions. Starting from a traditional "weight space" view of modelling, we can induce a prior over functions by starting with the functional form of a model, and introducing a distribution over its parameters. We can alternatively specify a prior distribution directly in function space, with properties controlled by a kernel. The function-space approach has many advantages. We can build models that actually correspond to an infinite number of parameters, but use a finite amount of computation! Moreover, while these models have a great amount of flexibility, they also make strong assumptions about what types of functions are a priori likely, leading to relatively good generalization on small datasets.

The assumptions of models in function space are intuitively controlled by kernels, which often encode higher level properties of functions, such as smoothness and periodicity. Many kernels are stationary, meaning that they are translation invariant. Functions drawn from a Gaussian process with a stationary kernel have roughly the same high-level properties (such as rate of variation) regardless of where we look in the input space.

Gaussian processes are a relatively general model class, containing many examples of models we are already familiar with, including polynomials, Fourier series, and so on, as long as we have a Gaussian prior over the parameters. They also include neural networks with an infinite number of parameters, even without Gaussian distributions over the parameters. This connection, discovered by Radford Neal, triggered machine learning researchers to move away from neural networks, and towards Gaussian processes.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. Draw sample prior functions from a GP with an Ornstein-Uhlenbeck (OU) kernel, $k\_{\textrm{OU}}(x,x') = \exp\left(-\frac{|x - x'|}{\ell}\right)$. If you fix the lengthscale $\ell$ to be the same, how do these functions look different than sample functions from a GP with an RBF kernel?

2. How does changing the _amplitude_ $a^2$ of the RBF kernel affect the distribution over functions?

3. Suppose we form $u(x) = f(x) + 2g(x)$, where $f(x) \sim \mathcal{GP}(m\_1,k\_1)$ and $g(x) \sim \mathcal{GP}(m\_2,k\_2)$. Is $u(x)$ a Gaussian process, and if so, what is its mean and covariance function?

4. Suppose we form $g(x) = a(x)f(x)$, where $f(x) \sim \mathcal{GP}(0,k)$ and $a(x) = x^2$. Is $g(x)$ a Gaussian process, and if so, what is its mean and covariance function? What is the effect of $a(x)$? What do sample functions drawn from $g(x)$ look like?

5. Suppose we form $u(x) = f(x)g(x)$, where $f(x) \sim \mathcal{GP}(m\_1,k\_1)$ and $g(x) \sim \mathcal{GP}(m\_2,k\_2)$. Is $u(x)$ a Gaussian process, and if so, what is its mean and covariance function?

[Discussions](https://d2l.discourse.group/t/12116)

## Gaussian Process Inference <a id="gaussian-process-inference" name="gaussian-process-inference"></a>

In this section, we will show how to perform posterior inference and make predictions using the GP priors we introduced in the last section. We will start with regression, where we can perform inference in _closed form_. This is a "GPs in a nutshell" section to quickly get up and running with Gaussian processes in practice. We'll start coding all the basic operations from scratch, and then introduce [GPyTorch](https://gpytorch.ai/), which will make working with state-of-the-art Gaussian processes and integration with deep neural networks much more convenient. We will consider these more advanced topics in depth in the next section. In that section, we will also consider settings where approximate inference is required --- classification, point processes, or any non-Gaussian likelihoods. 

### Posterior Inference for Regression <a id="posterior-inference-for-regression" name="posterior-inference-for-regression"></a>

An _observation_ model relates the function we want to learn, $f(x)$, to our observations $y(x)$, both indexed by some input $x$. In classification, $x$ could be the pixels of an image, and $y$ could be the associated class label. In regression, $y$ typically represents a continuous output, such as a land surface temperature, a sea-level, a $CO\_2$ concentration, etc.

In regression, we often assume the outputs are given by a latent noise-free function $f(x)$ plus i.i.d. Gaussian noise $\epsilon(x)$: 

$$y(x) = f(x) + \epsilon(x),$$

<p align="right">(3)</p>

<a id="eq_gp-regression" name="eq_gp-regression"></a>

with $\epsilon(x) \sim \mathcal{N}(0,\sigma^2)$. Let $\mathbf{y} = y(X) = (y(x\_1),\dots,y(x\_n))^{\top}$ be a vector of our training observations, and $\mathbf{f} = (f(x\_1),\dots,f(x\_n))^{\top}$ be a vector of the latent noise-free function values, queried at the training inputs $X = {x\_1, \dots, x\_n}$.

We will assume $f(x) \sim \mathcal{GP}(m,k)$, which means that any collection of function values $\mathbf{f}$ has a joint multivariate Gaussian distribution, with mean vector $\mu\_i = m(x\_i)$ and covariance matrix $K\_{ij} = k(x\_i,x\_j)$. The RBF kernel $k(x\_i,x\_j) = a^2 \exp\left(-\frac{1}{2\ell^2}||x\_i-x\_j||^2\right)$ would be a standard choice of covariance function. For notational simplicity, we will assume the mean function $m(x)=0$; our derivations can easily be generalized later on.

Suppose we want to make predictions at a set of inputs $$X\_\ast = x\_{\ast1},x\_{\ast2},\dots,x\_{\ast m}.$$ Then we want to find $p(\mathbf{f}\_\ast | \mathbf{y}, X)$. In the regression setting, we can conveniently find this distribution by using Gaussian identities, after finding the joint distribution over $\mathbf{f}\_\ast = f(X\_\ast)$ and $\mathbf{y}$.

If we evaluate equation [Eq. 3](#eq_gp-regression) at the training inputs $X$, we have $\mathbf{y} = \mathbf{f} + \mathbf{\epsilon}$. By the definition of a Gaussian process (see last section), $\mathbf{f} \sim \mathcal{N}(0,K(X,X))$ where $K(X,X)$ is an $n \times n$ matrix formed by evaluating our covariance function (aka _kernel_) at all possible pairs of inputs $x\_i, x\_j \in X$. $\mathbf{\epsilon}$ is simply a vector comprised of iid samples from $\mathcal{N}(0,\sigma^2)$ and thus has distribution $\mathcal{N}(0,\sigma^2I)$. $\mathbf{y}$ is therefore a sum of two independent multivariate Gaussian variables, and thus has distribution $\mathcal{N}(0, K(X,X) + \sigma^2I)$. One can also show that $\textrm{Cov}(\mathbf{f}\_\ast, \mathbf{y}) = \textrm{Cov}(\mathbf{y},\mathbf{f}\_\ast)^{\top} = K(X\_\ast,X)$ where $K(X\_\ast,X)$ is an $m \times n$ matrix formed by evaluating the kernel at all pairs of test and training inputs.

$$
\begin{bmatrix}
\mathbf{y} \\
\mathbf{f}\_\ast
\end{bmatrix}
\sim
\mathcal{N}\left(0, 
\mathbf{A} = \begin{bmatrix}
K(X,X)+\sigma^2I & K(X,X\_\ast) \\
K(X\_\ast,X) & K(X\_\ast,X\_\ast)
\end{bmatrix}
\right)
$$

We can then use standard Gaussian identities to find the conditional distribution from the joint distribution (see, e.g., Bishop Chapter 2), 
$\mathbf{f}\_\ast | \mathbf{y}, X, X\_\ast \sim \mathcal{N}(m\_\ast,S)$, where

$$
\begin{aligned}
m\_\ast &= K(X\_\ast,X)[K(X,X)+\sigma^2I]^{-1}\mathbf{y}, \\
S &= K(X\_\ast,X\_\ast) - K(X\_\ast,X)[K(X,X)+\sigma^2I]^{-1}K(X,X\_\ast).
\end{aligned}
$$

Typically, we do not need to make use of the full predictive covariance matrix $S$, and instead use the diagonal of $S$ for uncertainty about each prediction. Often for this reason we write the predictive distribution for a single test point $x\_\ast$, rather than a collection of test points.

The kernel matrix has parameters $\theta$ that we also wish to estimate, such the amplitude $a$ and lengthscale $\ell$ of the RBF kernel above. For these purposes we use the _marginal likelihood_, $p(\mathbf{y} | \theta, X)$, which we already derived in working out the marginal distributions to find the joint distribution over $\mathbf{y},\mathbf{f}\_\ast$. As we will see, the marginal likelihood compartmentalizes into model fit and model complexity terms, and automatically encodes a notion of Occam's razor for learning hyperparameters. For a full discussion, see MacKay Ch. 28 (Mackay, 2003), and Rasmussen and Williams Ch. 5 (Rasmussen, 2006).

<a id="gp-inference-posterior-inference-for-regression" name="gp-inference-posterior-inference-for-regression"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="gp-inference-posterior-inference-for-regression-1" name="gp-inference-posterior-inference-for-regression-1"></a>

```python
import gpytorch
import matplotlib.pyplot as plt
import os
from scipy import optimize
from scipy.spatial import distance_matrix
```

<a id="gp-inference-posterior-inference-for-regression-2" name="gp-inference-posterior-inference-for-regression-2"></a>

```python
# Seed RNGs so the from-scratch fit and the GPyTorch optimization land
# at reproducible values for the prose numbers below.
np.random.seed(2)
torch.manual_seed(2)

d2l.set_figsize()
```

### Equations for Making Predictions and Learning Kernel Hyperparameters in GP Regression <a id="equations-for-making-predictions-and-learning-kernel-hyperparameters-in-gp-regression" name="equations-for-making-predictions-and-learning-kernel-hyperparameters-in-gp-regression"></a>

We list here the equations you will use for learning hyperparameters and making predictions in Gaussian process regression. Again, we assume a vector of regression targets $\mathbf{y}$, indexed by inputs $X = \\{x\_1,\dots,x\_n\\}$, and we wish to make a prediction at a test input $x\_\ast$. We assume i.i.d. additive zero-mean Gaussian noise with variance $\sigma^2$. We use a Gaussian process prior $f(x) \sim \mathcal{GP}(m,k)$ for the latent noise-free function, with mean function $m$ and kernel function $k$. The kernel itself has parameters $\theta$ that we want to learn. For example, if we use an RBF kernel, $k(x\_i,x\_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right)$, we want to learn $\theta = \\{a^2, \ell^2\\}$. Let $K(X,X)$ represent an $n \times n$ matrix corresponding to evaluating the kernel for all possible pairs of $n$ training inputs. Let $K(x\_\ast,X)$ represent a $1 \times n$ vector formed by evaluating $k(x\_\ast, x\_i)$, $i=1,\dots,n$. Let $\mu$ be a mean vector formed by evaluating the mean function $m(x)$ at every training point $x$.

Typically in working with Gaussian processes, we follow a two-step procedure. 

1. Learn kernel hyperparameters $\hat{\theta}$ by maximizing the marginal likelihood with respect to these hyperparameters.
2. Use the predictive mean as a point predictor, and 2 times the predictive standard deviation to form a 95\% credible set, conditioning on these learned hyperparameters $\hat{\theta}$.

The log marginal likelihood is simply a log Gaussian density, which has the form:

$$\log p(\mathbf{y} | \theta, X) = -\frac{1}{2}\mathbf{y}^{\top}[K\_{\theta}(X,X) + \sigma^2I]^{-1}\mathbf{y} - \frac{1}{2}\log|K\_{\theta}(X,X) + \sigma^2I| + c$$

The predictive distribution has the form:

$$p(y\_\ast | x\_\ast, \mathbf{y}, \theta) = \mathcal{N}(a\_\ast,v\_\ast)$$


$$a\_\ast = K\_{\theta}(x\_\ast,X)[K\_{\theta}(X,X)+\sigma^2I]^{-1}(\mathbf{y}-\mu) + \mu$$


$$v\_\ast = k\_{\theta}(x\_\ast,x\_\ast) - K\_{\theta}(x\_\ast,X)[K\_{\theta}(X,X)+\sigma^2I]^{-1}K\_{\theta}(X,x\_\ast)$$

### Interpreting Equations for Learning and Predictions <a id="interpreting-equations-for-learning-and-predictions" name="interpreting-equations-for-learning-and-predictions"></a>

There are some key points to note about the predictive distributions for Gaussian processes:

* Despite the flexibility of the model class, it is possible to do _exact_ Bayesian inference for GP regression in _closed form_. Aside from learning the kernel hyperparameters, there is no _training_. We can write down exactly what equations we want to use to make predictions. Gaussian processes are relatively exceptional in this respect, and it has greatly contributed to their convenience, versatility, and continued popularity. 

* The predictive mean $a\_\ast$ is a linear combination of the training targets $\mathbf{y}$, weighted by the kernel $K\_{\theta}(x\_\ast,X)[K\_{\theta}(X,X)+\sigma^2I]^{-1}$. As we will see, the kernel (and its hyperparameters) thus plays a crucial role in the generalization properties of the model.

* The predictive mean explicitly depends on the target values $\mathbf{y}$ but the predictive variance does not. The predictive uncertainty instead grows as the test input $x\_\ast$ moves away from the target locations $X$, as governed by the kernel function. However, uncertainty will implicitly depend on the values of the targets $\mathbf{y}$ through the kernel hyperparameters $\theta$, which are learned from the data.

* The marginal likelihood compartmentalizes into model fit and model complexity (log determinant) terms. The marginal likelihood tends to select for hyperparameters that provide the simplest fits that are still consistent with the data. 

* The key computational bottlenecks come from solving a linear system and computing a log determinant over an $n \times n$ symmetric positive definite matrix $K(X,X)$ for $n$ training points. Naively, these operations each incur $O(n^3)$ computations, as well as $O(n^2)$ storage for each entry of the kernel (covariance) matrix, often starting with a Cholesky decomposition. Historically, these bottlenecks have limited GPs to problems with fewer than about 10,000 training points, and have given GPs a reputation for "being slow" that has been inaccurate now for almost a decade. In advanced topics, we will discuss how GPs can be scaled to problems with millions of points.

* For popular choices of kernel functions, $K(X,X)$ is often close to singular, which can cause numerical issues when performing Cholesky decompositions or other operations intended to solve linear systems. Fortunately, in regression we are often working with $K\_{\theta}(X,X)+\sigma^2I$, such that the noise variance $\sigma^2$ gets added to the diagonal of $K(X,X)$, significantly improving its conditioning. If the noise variance is small, or we are doing noise free regression, it is common practice to add a small amount of "jitter" to the diagonal, on the order of $10^{-6}$, to improve conditioning.

### Worked Example from Scratch <a id="worked-example-from-scratch" name="worked-example-from-scratch"></a>

Let's create some regression data, and then fit the data with a GP, implementing every step from scratch. 
We'll sample data from

$$y(x) = \sin(x) + \frac{1}{2}\sin(4x) + \epsilon,$$

with $\epsilon \sim \mathcal{N}(0,\sigma^2)$. The noise free function we wish to find is $f(x) = \sin(x) + \frac{1}{2}\sin(4x)$. We'll start by using a noise standard deviation $\sigma = 0.25$.

<a id="gp-inference-worked-example-from-scratch-1" name="gp-inference-worked-example-from-scratch-1"></a>

```python
def data_maker1(x, sig):
    return np.sin(x) + 0.5 * np.sin(4 * x) + np.random.randn(x.shape[0]) * sig

sig = 0.25
train_x, test_x = np.linspace(0, 5, 50), np.linspace(0, 5, 500)
train_y, test_y = data_maker1(train_x, sig=sig), data_maker1(test_x, sig=0.)

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y)
d2l.plt.xlabel("x", fontsize=20)
d2l.plt.ylabel("Observations y", fontsize=20)
d2l.plt.show()
```

Here we see the noisy observations as circles, and the noise-free function in blue that we wish to find. 

Now, let's specify a GP prior over the latent noise-free function, $f(x)\sim \mathcal{GP}(m,k)$. We'll use a mean function $m(x) = 0$, and an RBF covariance function (kernel)

$$k(x\_i,x\_j) = a^2\exp\left(-\frac{1}{2\ell^2}||x-x'||^2\right).$$

<a id="gp-inference-worked-example-from-scratch-2" name="gp-inference-worked-example-from-scratch-2"></a>

```python
mean = np.zeros(test_x.shape[0])
cov = d2l.rbfkernel(test_x, test_x, ls=0.2)
```

We have started with a length-scale of 0.2. Before we fit the data, it is important to consider whether we have specified a reasonable prior. Let's visualize some sample functions from this prior, as well as the 95\% credible set (we believe there's a 95\% chance that the true function is within this region).

<a id="gp-inference-worked-example-from-scratch-3" name="gp-inference-worked-example-from-scratch-3"></a>

```python
prior_samples = np.random.multivariate_normal(mean=mean, cov=cov, size=5)
d2l.plt.plot(test_x, prior_samples.T, color='black', alpha=0.5)
d2l.plt.plot(test_x, mean, linewidth=2.)
d2l.plt.fill_between(test_x, mean - 2 * np.sqrt(np.diag(cov)),
                 mean + 2 * np.sqrt(np.diag(cov)), alpha=0.25)
d2l.plt.show()
```

Do these samples look reasonable? Are the high-level properties of the functions aligned with the type of data we are trying to model?

Now let's form the mean and variance of the posterior predictive distribution at any arbitrary test point $x\_\ast$.

$$
\bar{f}\_{\ast} = K(x, x\_\ast)^T (K(x, x) + \sigma^2 I)^{-1}y
$$

$$
V(f\_{\ast}) = K(x\_\ast, x\_\ast) - K(x, x\_\ast)^T (K(x, x) + \sigma^2 I)^{-1}K(x, x\_\ast)
$$

Before we make predictions, we should learn our kernel hyperparameters $\theta$ and noise variance $\sigma^2$. To do so, we will maximize the marginal likelihood with respect to these parameters.

$$
\log p(y | X) = \log \int p(y | f, X)p(f | X)df
$$


$$
\log p(y | X) = -\frac{1}{2}y^T(K(x, x) + \sigma^2 I)^{-1}y - \frac{1}{2}\log |K(x, x) + \sigma^2 I| - \frac{n}{2}\log 2\pi
$$

Perhaps our prior functions were too quickly varying. Let's guess a length-scale of 0.4. We'll also guess a noise standard deviation of 0.75. These are simply hyperparameter initializations --- we will learn these parameters from the marginal likelihood.

<a id="gp-inference-worked-example-from-scratch-4" name="gp-inference-worked-example-from-scratch-4"></a>

```python
ell_est = 0.4
post_sig_est = 0.5

def neg_MLL(pars):
    K = d2l.rbfkernel(train_x, train_x, ls=pars[0])
    # Solve (K + sigma^2 I) z = y rather than inverting the matrix; this is
    # numerically more stable and a bit cheaper.
    A = K + pars[1] ** 2 * np.eye(train_x.shape[0])
    alpha = np.linalg.solve(A, train_y)
    kernel_term = -0.5 * train_y @ alpha
    sign, logabsdet = np.linalg.slogdet(A)
    logdet = -0.5 * logabsdet
    const = -train_x.shape[0] / 2. * np.log(2 * np.pi)

    return -(kernel_term + logdet + const)

learned_hypers = optimize.minimize(neg_MLL, x0=np.array([ell_est,post_sig_est]), 
                                   bounds=((0.01, 10.), (0.01, 10.)))
ell = learned_hypers.x[0]
post_sig_est = learned_hypers.x[1]
```

In this instance, we learn a length-scale of 0.325, and a noise standard deviation of 0.275. Note that the learned noise is reasonably close to the true noise (0.25), which helps indicate that our GP is well-specified to this problem. 

In general, it is crucial to put careful thought into selecting the kernel and initializing the hyperparameters. While marginal likelihood optimization can be relatively robust to initialization, it is not immune to poor initializations. Try running the above script with a variety of initializations and see what results you find.

Now, let's make predictions with these learned hypers.

<a id="gp-inference-worked-example-from-scratch-5" name="gp-inference-worked-example-from-scratch-5"></a>

```python
K_x_xstar = d2l.rbfkernel(train_x, test_x, ls=ell)
K_x_x = d2l.rbfkernel(train_x, train_x, ls=ell)
K_xstar_xstar = d2l.rbfkernel(test_x, test_x, ls=ell)

# Solve against (K_x_x + sigma^2 I) once rather than inverting the matrix:
# `np.linalg.solve` is numerically more stable and a bit cheaper.
A = K_x_x + post_sig_est ** 2 * np.eye(train_x.shape[0])
post_mean = K_x_xstar.T @ np.linalg.solve(A, train_y)
post_cov = K_xstar_xstar - K_x_xstar.T @ np.linalg.solve(A, K_x_xstar)

lw_bd = post_mean - 2 * np.sqrt(np.diag(post_cov))
up_bd = post_mean + 2 * np.sqrt(np.diag(post_cov))

d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Set on True Func'])
d2l.plt.show()
```

We see the posterior mean in orange almost perfectly matches the true noise free function! Note that the 95\% credible set we are showing is for the latent _noise free_ (true) function, and not the data points. We see that this credible set entirely contains the true function, and does not seem overly wide or narrow. We would not want nor expect it to contain the data points. If we wish to have a credible set for the observations, we should compute

<a id="gp-inference-worked-example-from-scratch-6" name="gp-inference-worked-example-from-scratch-6"></a>

```python
lw_bd_observed = post_mean - 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
up_bd_observed = post_mean + 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
```

There are two sources of uncertainty, _epistemic_ uncertainty, representing _reducible_ uncertainty, and _aleatoric_ or _irreducible_ uncertainty. The _epistemic_ uncertainty here represents uncertainty about the true values of the noise free function. This uncertainty should grow as we move away from the data points, as away from the data there are a greater variety of function values consistent with our data. As we observe more and more data, our beliefs about the true function become more confident, and the epistemic uncertainty disappears. The _aleatoric_ uncertainty in this instance is the observation noise, since the data are given to us with this noise, and it cannot be reduced.

The _epistemic_ uncertainty in the data is captured by variance of the latent noise free function `np.diag(post_cov)`. The _aleatoric_ uncertainty is captured by the noise variance `post_sig_est**2`. 

Unfortunately, people are often careless about how they represent uncertainty, with many papers showing error bars that are completely undefined, no clear sense of whether we are visualizing epistemic or aleatoric uncertainty or both, and confusing noise variances with noise standard deviations, standard deviations with standard errors, confidence intervals with credible sets, and so on. Without being precise about what the uncertainty represents, it is essentially meaningless. 

In the spirit of playing close attention to what our uncertainty represents, it is crucial to note that we are taking _two times_ the _square root_ of our variance estimate for the noise free function. Since our predictive distribution is Gaussian, this quantity enables us to form a 95\% credible set, representing our beliefs about the interval which is 95\% likely to contain the ground truth function. The noise _variance_ is living on a completely different scale, and is much less interpretable. 

Finally, let's take a look at 20 posterior samples. These samples tell us what types of functions we believe might fit our data, a posteriori.

<a id="gp-inference-worked-example-from-scratch-7" name="gp-inference-worked-example-from-scratch-7"></a>

```python
post_samples = np.random.multivariate_normal(post_mean, post_cov, size=20)
d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
d2l.plt.plot(test_x, post_samples.T, color='gray', alpha=0.25)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', 'Posterior Samples'])
d2l.plt.show()
```

In basic regression applications, it is most common to use the posterior predictive mean and standard deviation as a point predictor and metric for uncertainty, respectively. In more advanced applications, such as Bayesian optimization with Monte Carlo acquisition functions, or Gaussian processes for model-based RL, it is often necessary to take posterior samples. However, even if not strictly required in the basic applications, these samples give us more intuition about the fit we have for the data, and are often useful to include in visualizations. 

### Making Life Easy with GPyTorch <a id="making-life-easy-with-gpytorch" name="making-life-easy-with-gpytorch"></a>

As we have seen, it is actually pretty easy to implement basic Gaussian process regression entirely from scratch. However, as soon as we want to explore a variety of kernel choices, consider approximate inference (which is needed even for classification), combine GPs with neural networks, or even have a dataset larger than about 10,000 points, then an implementation from scratch becomes unwieldy and cumbersome. Some of the most effective methods for scalable GP inference, such as SKI (also known as KISS-GP), can require hundreds of lines of code implementing advanced numerical linear algebra routines. 

In these cases, the _GPyTorch_ library will make our lives a lot easier. We'll be discussing GPyTorch more in future notebooks on Gaussian process numerics, and advanced methods. The GPyTorch library contains [many examples](https://github.com/cornellius-gp/gpytorch/tree/master/examples). To get a feel for the package, we will walk through the [simple regression example](https://github.com/cornellius-gp/gpytorch/blob/master/examples/01_Exact_GPs/Simple_GP_Regression.ipynb), showing how it can be adapted to reproduce our above results using GPyTorch. This may seem like a lot of code to simply reproduce the basic regression above, and in a sense, it is. But we can immediately use a variety of kernels, scalable inference techniques, and approximate inference, by only changing a few lines of code from below, instead of writing potentially thousands of lines of new code.

<a id="gp-inference-making-life-easy-with-gpytorch-1" name="gp-inference-making-life-easy-with-gpytorch-1"></a>

```python
# First let's convert our data into tensors for use with PyTorch
train_x = torch.from_numpy(np.asarray(train_x)).float()
train_y = torch.from_numpy(np.asarray(train_y)).float()
test_y = torch.from_numpy(np.asarray(test_y)).float()

# We are using exact GP inference with a zero mean and RBF kernel
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel())
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
```

This code block puts the data in the right format for GPyTorch, and specifies that we are using exact inference, as well
the mean function (zero) and kernel function (RBF) that we want to use. We can use any other kernel very easily, by 
calling, for instance, `gpytorch.kernels.MaternKernel()`, or `gpytorch.kernels.SpectralMixtureKernel()`. So far, we have
only discussed exact inference, where it is possible to infer a predictive distribution without making any approximations.
For Gaussian processes, we can only perform exact inference when we have a Gaussian likelihood; more specifically, when we
assume that our observations are generated as a noise-free function represented by a Gaussian process, plus Gaussian noise.
In future notebooks, we will consider other settings, such as classification, where we cannot make these assumptions.

<a id="gp-inference-making-life-easy-with-gpytorch-2" name="gp-inference-making-life-easy-with-gpytorch-2"></a>

```python
# Initialize Gaussian likelihood
likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExactGPModel(train_x, train_y, likelihood)
training_iter = 50
# Find optimal model hyperparameters
model.train()
likelihood.train()
# Use the adam optimizer, includes GaussianLikelihood parameters
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)  
# Set our loss as the negative log GP marginal likelihood
mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
```

Here, we explicitly specify the likelihood we want to use (Gaussian), the objective we will use for training kernel hyperparameters (here, the marginal likelihood), and the procedure we want to use for optimizing that objective (in this case, Adam). We note that while we are using Adam, which is a "stochastic" optimizer, in this case, it is full-batch Adam. Because the marginal likelihood does not factorize over data instances, we cannot use an optimizer over "mini-batches" of data and be guaranteed convergence. Other optimizers, such as L-BFGS, are also supported by GPyTorch. Unlike in standard deep learning, doing a good job of optimizing the marginal likelihood corresponds strongly with good generalization, which often inclines us towards powerful optimizers like L-BFGS, assuming they are not prohibitively expensive.

<a id="gp-inference-making-life-easy-with-gpytorch-3" name="gp-inference-making-life-easy-with-gpytorch-3"></a>

```python
for i in range(training_iter):
    # Zero gradients from previous iteration
    optimizer.zero_grad()
    # Output from model
    output = model(train_x)
    # Calc loss and backprop gradients
    loss = -mll(output, train_y)
    loss.backward()
    if i % 10 == 0:
        print(f'Iter {i+1:d}/{training_iter:d} - Loss: {loss.item():.3f} '
              f'squared lengthscale: '
              f'{model.covar_module.base_kernel.lengthscale.item():.3f} '
              f'noise variance: {model.likelihood.noise.item():.3f}')
    optimizer.step()
```

Here we actually run the optimization procedure, outputting the values of the loss every 10 iterations.

<a id="gp-inference-making-life-easy-with-gpytorch-4" name="gp-inference-making-life-easy-with-gpytorch-4"></a>

```python
# Get into evaluation (predictive posterior) mode
test_x = torch.from_numpy(np.asarray(test_x)).float()
model.eval()
likelihood.eval()
observed_pred = likelihood(model(test_x)) 
```

The above codeblock enables us to make predictions on our test inputs.

<a id="gp-inference-making-life-easy-with-gpytorch-5" name="gp-inference-making-life-easy-with-gpytorch-5"></a>

```python
with torch.no_grad():
    # Initialize plot
    f, ax = d2l.plt.subplots(1, 1, figsize=(4, 3))
    # Get upper and lower bounds for 95\% credible set (in this case, in
    # observation space)
    lower, upper = observed_pred.confidence_region()
    ax.scatter(train_x.numpy(), train_y.numpy())
    ax.plot(test_x.numpy(), test_y.numpy(), linewidth=2.)
    ax.plot(test_x.numpy(), observed_pred.mean.numpy(), linewidth=2.)
    ax.fill_between(test_x.numpy(), lower.numpy(), upper.numpy(), alpha=0.25)
    ax.set_ylim([-1.5, 1.5])
    ax.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Credible Set'])
```

Finally, we plot the fit.

We see the fits are virtually identical. A few things to note: GPyTorch is working with _squared_ length-scales and observation noise. For example, our learned noise standard deviation in the from-scratch code is about 0.275. The noise variance found by GPyTorch is $0.078 \approx 0.279^2$. In the GPyTorch plot, we also show the credible set in the _observation space_ rather than the latent function space, to demonstrate that they indeed cover the observed datapoints.

### Summary <a id="summary-3" name="summary-3"></a>

We can combine a Gaussian process prior with data to form a posterior, which we use to make predictions. We can also form a marginal likelihood, which is useful for automatic learning of kernel hyperparameters, which control properties such as the rate of variation of the Gaussian process. The mechanics of forming the posterior and learning kernel hyperparameters for regression are simple, involving about a dozen lines of code. This notebook is a good reference for any reader wanting to quickly get "up and running" with Gaussian processes. We also introduced the GPyTorch library. Although the GPyTorch code for basic regression is relatively long, it can be trivially modified for other kernel functions, or more advanced functionality we will discuss in future notebooks, such as scalable inference, or non-Gaussian likelihoods for classification.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. We have emphasized the importance of _learning_ kernel hyperparameters, and the effect of hyperparameters and kernels on the generalization properties of Gaussian processes. Try skipping the step where we learn hypers, and instead guess a variety of length-scales and noise variances, and check their effect on predictions. What happens when you use a large length-scale? A small length-scale? A large noise variance? A small noise variance?
2. We have said that the marginal likelihood is not a convex objective, but that hyperparameters like length-scale and noise variance can be reliably estimated in GP regression. This is generally true --- in fact, the marginal likelihood is _much_ better at learning length-scale hyperparameters than conventional approaches in spatial statistics, which involve fitting empirical autocorrelation functions ("covariograms"). Arguably, the biggest contribution from machine learning to Gaussian process research, at least before recent work on scalable inference, was the introduction of the marginal likelihood for hyperparameter learning. 

   *However*, different pairings of even these parameters provide interpretably different plausible explanations for many datasets, leading to local optima in our objective. If we use a large length-scale, then we assume the true underlying function is slowly varying. If the observed data _are_ varying significantly, then the only way we can plausibly have a large length-scale is with a large noise-variance. If we use a small length-scale, on the  other hand, our fit will be very sensitive to the variations in the data, leaving little room to explain variations with noise (aleatoric uncertainty). 

   Try seeing if you can find these local optima: initialize with very large length-scale with large noise, and small length-scales with small noise. Do you converge to different solutions?

3. We have said that a fundamental advantage of Bayesian methods is in naturally representing _epistemic_ uncertainty. In the above example, we cannot fully see the effects of epistemic uncertainty. Try instead to predict with `test_x = np.linspace(0, 10, 1000)`. What happens to the 95\% credible set as your predictions move beyond the data? Does it cover the true function in that interval? What happens if you only visualize aleatoric uncertainty in that region? 

4. Try running the above example, but instead with 10,000, 20,000 and 40,000 training points, and measure the runtimes. How does the training time scale? Alternatively, how do the runtimes scale with the number of test points? Is it different for the predictive mean and the predictive variance? Answer this question both by theoretically working out the training and testing time complexities, and by running the code above with a different number of points.

5. Try running the GPyTorch example with different covariance functions, such as the Matern kernel. How do the results change? How about the spectral mixture kernel, found in the GPyTorch library? Are some easier to train the marginal likelihood than others? Are some more valuable for long-range versus short-range predictions?

6. In our GPyTorch example, we plotted the predictive distribution including observation noise, while in our "from scratch" example, we only included epistemic uncertainty. Re-do the GPyTorch example, but this time only plotting epistemic uncertainty, and compare to the from-scratch results. Do the predictive distributions now look the same?  (They should.)

[Discussions](https://d2l.discourse.group/t/12117)
