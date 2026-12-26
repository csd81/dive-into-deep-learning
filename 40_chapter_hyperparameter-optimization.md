# Hyperparameter Optimization <a id="chap_hyperopt" name="chap_hyperopt"></a>

## Table of Contents

- [What Is Hyperparameter Optimization?](#sec_what_is_hpo)
  - [The Optimization Problem](#sec_definition_hpo)
    - [The Objective Function](#the-objective-function)
    - [The Configuration Space](#sec_intro_config_spaces)
  - [Random Search](#sec_rs)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Hyperparameter Optimization API](#sec_api_hpo)
  - [Searcher](#searcher)
  - [Scheduler](#scheduler)
  - [Tuner](#tuner)
  - [Bookkeeping the Performance of HPO Algorithms](#bookkeeping-the-performance-of-hpo-algorithms)
  - [Example: Optimizing the Hyperparameters of a Convolutional Neural Network](#example-optimizing-the-hyperparameters-of-a-convolutional-neural-network)
  - [Comparing HPO Algorithms](#comparing-hpo-algorithms)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Asynchronous Random Search](#sec_rs_async)
  - [Objective Function](#objective-function)
  - [Asynchronous Scheduler](#asynchronous-scheduler)
  - [Visualize the Asynchronous Optimization Process](#visualize-the-asynchronous-optimization-process)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Multi-Fidelity Hyperparameter Optimization](#sec_mf_hpo)
  - [Successive Halving](#sec_mf_hpo_sh)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Asynchronous Successive Halving](#sec_sh_async)
  - [Objective Function](#objective-function-2)
  - [Asynchronous Scheduler](#asynchronous-scheduler-2)
  - [Visualize the Optimization Process](#visualize-the-optimization-process)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)

**Aaron Klein** (*Amazon*), **Matthias Seeger** (*Amazon*), and **Cedric Archambeau** (*Amazon*)

The performance of every machine learning model depends on its hyperparameters.
They control the learning algorithm or the structure of the underlying
statistical model. However, there is no general way to choose hyperparameters
in practice. Instead, hyperparameters are often set in a trial-and-error manner
or sometimes left to their default values by practitioners, leading to
suboptimal generalization.

Hyperparameter optimization provides a systematic approach to this problem, by
casting it as an optimization problem: a good set of hyperparameters should (at
least) minimize a validation error. Compared to most other optimization problems
arising in machine learning, hyperparameter optimization is a nested one, where
each iteration requires training and validating a machine learning model.

In this chapter, we will first introduce the basics of hyperparameter
optimization. We will also present some recent advancements that improve the
overall efficiency of hyperparameter optimization by exploiting cheap-to-evaluate
proxies of the original objective function. At the end of this chapter, you
should be able to apply state-of-the-art hyperparameter optimization techniques
to optimize the hyperparameter of your own machine learning algorithm.

## What Is Hyperparameter Optimization? <a id="sec_what_is_hpo" name="sec_what_is_hpo"></a>

As we have seen in the previous chapters, deep neural networks come with a
large number of parameters or weights that are learned during training. On
top of these, every neural network has additional *hyperparameters* that need
to be configured by the user. For example, to ensure that stochastic gradient
descent converges to a local optimum of the training loss
(see [Chapter 9](15_chapter_optimization.md#chap_optimization)), we have to adjust the learning rate and batch
size. To avoid overfitting on the training dataset,
we might have to set regularization parameters, such as weight decay
(see [Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)) or dropout (see [Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout)). We can
define the capacity and inductive bias of the model by setting the number of
layers and number of units or filters per layer (i.e., the effective number
of weights).

Unfortunately, we cannot simply adjust these hyperparameters by minimizing the
training loss, because this would lead to overfitting on the training data. For
example, setting regularization parameters, such as dropout or weight decay
to zero leads to a small training loss, but might hurt the generalization
performance.

![Typical workflow in machine learning that consists of training the model multiple times with different hyperparameters.](img/ml_workflow.svg)

<a id="ml_workflow" name="ml_workflow"></a>

Without a different form of automation, hyperparameters have to be set manually
in a trial-and-error fashion, in what amounts to a time-consuming and difficult
part of machine learning workflows. For example, consider training
a ResNet (see [Section 7.4](12_chapter_convolutional-modern.md#sec_resnet)) on CIFAR-10, which requires more than 2 hours
on an Amazon Elastic Cloud Compute (EC2) `g4dn.xlarge` instance. Even just
trying ten hyperparameter configurations in sequence would already take us
roughly one day. To make matters worse, hyperparameters are usually not directly
transferable across architectures and datasets
(Feurer, 2022; Wistuba, 2018; Bardenet, 2013), and need to be re-optimized
for every new task. Also, for most hyperparameters, there are no rules of thumb,
and expert knowledge is required to find sensible values.

*Hyperparameter optimization (HPO)* algorithms are designed to tackle this
problem in a principled and automated fashion (Feurer, 2018), by
framing it as a global optimization problem. The default objective is the error
on a hold-out validation dataset, but could in principle be any other business
metric. It can be combined with or constrained by secondary objectives, such as
training time, inference time, or model complexity. 

Recently, hyperparameter optimization has been extended to *neural architecture
search (NAS)* (Elsken, 2018; Wistuba, 2019), where the goal is to find
entirely new neural network architectures. Compared to classical HPO, NAS is even
more expensive in terms of computation and requires additional efforts to remain
feasible in practice. Both HPO and NAS can be considered as sub-fields of 
AutoML (Hutter, 2019), which aims to automate the entire ML pipeline.

In this section we will introduce HPO and show how we can automatically find
the best hyperparameters of the logistic regression example introduced in
[Concise Implementation](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_concise).

### The Optimization Problem <a id="sec_definition_hpo" name="sec_definition_hpo"></a>

We will start with a simple toy problem: searching for the learning rate of the
multi-class logistic regression model `SoftmaxRegression` from
[Concise Implementation](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax_concise) to minimize the validation error on the Fashion
MNIST dataset. While other hyperparameters like batch size or number of epochs
are also worth tuning, we focus on learning rate alone for simplicity.

<a id="hyperopt-intro-the-optimization-problem" name="hyperopt-intro-the-optimization-problem"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="hyperopt-intro-the-optimization-problem-1" name="hyperopt-intro-the-optimization-problem-1"></a>

```python
from scipy import stats
```

Before we can run HPO, we first need to define two ingredients: the objective
function and the configuration space.

#### The Objective Function <a id="the-objective-function" name="the-objective-function"></a>

The performance of a learning algorithm can be seen as a function
$f: \mathcal{X} \rightarrow \mathbb{R}$ that maps from the hyperparameter space
$\mathbf{x} \in \mathcal{X}$ to the validation loss. For every evaluation of
$f(\mathbf{x})$, we have to train and validate our machine learning model, which
can be time and compute intensive in the case of deep neural networks trained on
large datasets. Given our criterion $f(\mathbf{x})$ our goal is to find
$\mathbf{x}_{\star} \in \mathrm{argmin}_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$. 

There is no simple way to compute gradients of $f$ with respect to $\mathbf{x}$,
because it would require propagating the gradient through the entire training
process. While there is recent work (Maclaurin, 2015; Franceschi, 2017)
to drive HPO by approximate "hypergradients", none of the existing approaches
are competitive with the state-of-the-art yet, and we will not discuss them
here. Furthermore, the computational burden of evaluating $f$ requires HPO
algorithms to approach the global optimum with as few samples as possible.

The training of neural networks is stochastic (e.g., weights are randomly
initialized, mini-batches are randomly sampled), so that our observations will
be noisy: $y \sim f(\mathbf{x}) + \epsilon$, where we usually assume that the
$\epsilon \sim \mathcal{N}(0, \sigma^2)$ observation noise is Gaussian distributed.

Faced with all these challenges, we usually try to identify a small set of well
performing hyperparameter configurations quickly, instead of hitting the global
optima exactly. However, due to large computational demands of most neural
network models, even this can take days or weeks of compute. We will explore
in [Multi-Fidelity Hyperparameter Optimization](#sec_mf_hpo) how we can speed-up the optimization process by either
distributing the search or using cheaper-to-evaluate approximations of the
objective function.

We begin with a method for computing the validation error of a model.

<a id="hyperopt-intro-the-objective-function-1" name="hyperopt-intro-the-objective-function-1"></a>

```python
class HPOTrainer(d2l.Trainer):  #@save
    def validation_error(self):
        return 1 - self.validate()['acc']
```

We optimize validation error with respect to the hyperparameter configuration
`config`, consisting of the `learning_rate`. For each evaluation, we train our
model for `max_epochs` epochs, then compute and return its validation error:

<a id="hyperopt-intro-the-objective-function-2" name="hyperopt-intro-the-objective-function-2"></a>

```python
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=256)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return trainer.validation_error()
```

#### The Configuration Space <a id="sec_intro_config_spaces" name="sec_intro_config_spaces"></a>

Along with the objective function $f(\mathbf{x})$, we also need to define the
feasible set $\mathbf{x} \in \mathcal{X}$ to optimize over, known as
*configuration space* or *search space*. For our logistic regression example,
we will use:

<a id="hyperopt-intro-the-configuration-space" name="hyperopt-intro-the-configuration-space"></a>

```python
config_space = {"learning_rate": stats.loguniform(1e-4, 1)}
```

Here we use the `loguniform` object from SciPy, which represents a
uniform distribution between -4 and 0 in the $\log_{10}$ space (so values
between $10^{-4}$ and $10^{0}=1$). This object allows us to sample random
variables from this distribution.

Each hyperparameter has a data type, such as `float` for `learning_rate`, as
well as a closed bounded range (i.e., lower and upper bounds). We usually assign
a prior distribution (e.g, uniform or log-uniform) to each hyperparameter to
sample from. Some positive parameters, such as `learning_rate`, are best
represented on a logarithmic scale as optimal values can differ by several
orders of magnitude, while others, such as momentum, come with linear scale.

Below we show a simple example of a configuration space consisting of typical
hyperparameters of a multi-layer perceptron including their type and standard
ranges.

Example configuration space of a multi-layer perceptron.

<a id="tab_example_configspace" name="tab_example_configspace"></a>

| Name                | Type        |Hyperparameter Ranges           | log-scale |
|:-----------:|:---------:|:---------------------:|:-------:|
| learning rate       | float       |      $[10^{-6},10^{-1}]$       |    yes    |
| batch size          | integer     |           $[8,256]$            |    yes    |
| momentum            | float       |           $[0,0.99]$           |    no     |
| activation function | categorical | $\\{\textrm{tanh}, \textrm{relu}\\}$ |     -     |
| number of units     | integer     |          $[32, 1024]$          |    yes    |
| number of layers    | integer     |            $[1, 6]$            |    no     |

In general, the structure of the configuration space $\mathcal{X}$ can be complex
and it can be quite different from $\mathbb{R}^d$. In practice, some
hyperparameters may depend on the value of others. For example, assume we try
to tune the number of layers for a multi-layer perceptron, and for each layer
the number of units. The number of units of the $l\textrm{-th}$ layer is
relevant only if the network has at least $l+1$ layers. These advanced HPO
problems are beyond the scope of this chapter. We refer the interested reader
to (Hutter, 2011; Jenatton, 2017; Baptista, 2018).

The configuration space plays an important role for hyperparameter optimization,
since no algorithms can find something that is not included in the configuration
space. On the other hand, if the ranges are too large, the computation budget
to find well performing configurations might become infeasible.

### Random Search <a id="sec_rs" name="sec_rs"></a>

*Random search* (Bergstra, 2012) is the first hyperparameter optimization algorithm we will
consider. The main idea of random search is to independently sample from the
configuration space until a predefined budget (e.g maximum
number of iterations) is exhausted, and to return the best observed
configuration. All evaluations can be executed independently in parallel (see
[Asynchronous Random Search](#sec_rs_async)), but here we use a sequential loop for simplicity.

<a id="hyperopt-intro-random-search-1" name="hyperopt-intro-random-search-1"></a>

```python
errors, values = [], []
num_iterations = 5

for i in range(num_iterations):
    learning_rate = config_space["learning_rate"].rvs()
    print(f"Trial {i}: learning_rate = {learning_rate}")
    y = hpo_objective_softmax_classification({"learning_rate": learning_rate})
    print(f"    validation_error = {y}")
    values.append(learning_rate)
    errors.append(y)
```

The best learning rate is then simply the one with the lowest validation error.

<a id="hyperopt-intro-random-search-2" name="hyperopt-intro-random-search-2"></a>

```python
best_idx = np.argmin(errors)
print(f"optimal learning rate = {values[best_idx]}")
```

Due to its simplicity and generality, random search is one of the most frequently
used HPO algorithms. It does not require any sophisticated implementation and
can be applied to any configuration space as long as we can define some
probability distribution for each hyperparameter.

Unfortunately random search also comes with a few shortcomings. First, it does
not adapt the sampling distribution based on the previous observations it
collected so far. Hence, it is equally likely to sample a poorly performing
configuration than a better performing configuration. Second, the same amount
of resources are spent for all configurations, even though some may show poor
initial performance and are less likely to outperform previously seen
configurations.

In the next sections we will look at more sample efficient hyperparameter
optimization algorithms that overcome the shortcomings of random search by
using a model to guide the search. We will also look at algorithms that
automatically stop the evaluation process of poorly performing configurations
to speed up the optimization process.

### Summary <a id="summary" name="summary"></a>

In this section we introduced hyperparameter optimization (HPO) and how we can
phrase it as a global optimization by defining a configuration space and an
objective function. We also implemented our first HPO algorithm, random search,
and applied it on a simple softmax classification problem.

While random search is very simple, it is the better alternative to grid
search, which simply evaluates a fixed set of hyperparameters. Random search
somewhat mitigates the curse of dimensionality (Bellman, 1966), and
can be far more efficient than grid search if the criterion most strongly
depends on a small subset of the hyperparameters (Bergstra, 2012).

### Exercises <a id="exercises" name="exercises"></a>

1. In this chapter, we optimize the validation error of a model after training on a disjoint training set. For simplicity, our code uses `Trainer.val_dataloader`, which maps to a loader around `FashionMNIST.val`.
    1. Convince yourself (by looking at the code) that this means we use the original FashionMNIST training set (60000 examples) for training, and the original *test set* (10000 examples) for validation.
    2. Why could this practice be problematic? Hint: Re-read [Section 2.6](07_chapter_linear-regression-02-generalization.md#sec_generalization_basics), especially about *model selection*.
    3. What should we have done instead?
2. Random search draws $n$ configurations independently from the configuration space. Let $F$ be the cumulative distribution function of the validation error of a single random configuration, and assume that $F$ is continuous.
    1. Show that, with probability $1-(1-q)^n$, the best of the $n$ configurations has an error below $F^{-1}(q)$, that is, it lies in the best fraction $q$ of the configuration space as measured by the sampling distribution. How many trials does random search need to find a configuration in the best 5% with probability 0.95?
    2. Let $y_1, \ldots, y_n$ be the $n$ validation errors. Show that $F(\min_i y_i)$ has expectation $1/(n+1)$. How many trials are needed for this expectation to drop to 0.01?
    3. Now let the evaluations be noisy, $y_i = f(\mathbf{x}_i) + \epsilon_i$ as in [The Optimization Problem](#sec_definition_hpo), and suppose that all $n$ configurations have the same value $f(\mathbf{x}_i) = f_0$. Show that $\mathbb{E}[\min_i y_i] \lt  f_0$ for $n \geq 2$. What does this imply for the validation error that random search reports for its best configuration? How would you obtain an unbiased estimate of the error of that configuration?
3. Evaluate `hpo_objective_softmax_classification` at the nine learning rates `np.logspace(-4, 0, 9)` and plot the validation error against the learning rate on a logarithmic axis (`d2l.plot` takes the argument `xscale='log'`).
    1. Report the range of learning rates, at the resolution of your grid, whose validation error lies within 0.01 of the smallest error you observed.
    2. Compute the probability that one draw from `config_space["learning_rate"]` falls in this range, and the same probability under a uniform distribution on $[10^{-4}, 1]$. For each of the two distributions, how many trials of random search are needed to sample at least one learning rate in this range with probability 0.95?
    3. Which of the two distributions suits this problem better? Which would you have chosen before seeing the plot, and why?
4. We stated above that hyperparameter optimization by gradient descent is very hard to do. Consider a small problem, such as training a two-layer perceptron on the FashionMNIST dataset ([Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation)) with a batch size of 256. We would like to tune the learning rate of SGD in order to minimize a validation metric after one epoch of training.
    1. Why cannot we use validation *error* for this purpose? What metric on the validation set would you use?
    2. Sketch (roughly) the computational graph of the validation metric after training for one epoch. You may assume that initial weights and hyperparameters (such as learning rate) are input nodes to this graph. Hint: Re-read about computational graphs in [Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop).
    3. Give a rough estimate of the number of floating point values you need to store during a forward pass on this graph. Hint: FashionMNIST has 60000 cases. Assume the required memory is dominated by the activations after each layer, and look up the layer widths in [Section 4.2](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp-implementation).
    4. Apart from the sheer amount of compute and storage required, what other issues would gradient-based hyperparameter optimization run into? Hint: Re-read about vanishing and exploding gradients in [Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability).
    5. *Advanced*: Read (Maclaurin, 2015) for an elegant (yet still somewhat unpractical) approach to gradient-based HPO.
5. Grid search is another HPO baseline, where we define an equispaced grid for each hyperparameter, then iterate over the (combinatorial) Cartesian product in order to suggest configurations.
    1. We stated above that random search can be much more efficient than grid search for HPO on a sizable number of hyperparameters, if the criterion most strongly depends on a small subset of the hyperparameters. Why is this? Hint: Read Bergstra (2012).

[Discussions](https://d2l.discourse.group/t/12090)

## Hyperparameter Optimization API <a id="sec_api_hpo" name="sec_api_hpo"></a>

Before we dive into the methodology, we will first discuss a basic code
structure that allows us to efficiently implement various HPO algorithms. In
general, all HPO algorithms considered here need to implement two decision
making primitives, *searching* and *scheduling*. First, they need to sample new
hyperparameter configurations, which often involves some kind of search over the
configuration space. Second, for each configuration, an HPO algorithm needs to
schedule its evaluation and decide how many resources to allocate for it. Once
we start to evaluate a configuration, we will refer to it as a *trial*. We map
these decisions to two classes, `HPOSearcher` and `HPOScheduler`. On top of that,
we also provide a `HPOTuner` class that executes the optimization process.

This concept of scheduler and searcher is also implemented in popular HPO
libraries, such as Syne Tune (Salinas, 2022), Ray Tune
(Liaw, 2018) or Optuna (Akiba, 2019).

<a id="hyperopt-api-hyperparameter-optimization-api" name="hyperopt-api-hyperparameter-optimization-api"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="hyperopt-api-hyperparameter-optimization-api-1" name="hyperopt-api-hyperparameter-optimization-api-1"></a>

```python
import time
from scipy import stats
```

### Searcher <a id="searcher" name="searcher"></a>

Below we define a base class for searchers, which provides a new candidate
configuration through the `sample_configuration` function. A simple way to
implement this function would be to sample configurations uniformly at random,
as we did for random search in [What Is Hyperparameter Optimization?](#sec_what_is_hpo). More sophisticated
algorithms, such as Bayesian optimization, will make these
decisions based on the performance of previous trials. As a result, these
algorithms are able to sample more promising candidates over time. We add the
`update` function in order to update the history of previous trials, which can
then be exploited to improve our sampling distribution.

<a id="hyperopt-api-searcher-1" name="hyperopt-api-searcher-1"></a>

```python
class HPOSearcher(d2l.HyperParameters):  #@save
    def sample_configuration(self) -> dict:
        raise NotImplementedError

    def update(self, config: dict, error: float, additional_info=None):
        pass
```

The following code shows how to implement our random search optimizer from the
previous section in this API. As a slight extension, we allow the user to
prescribe the first configuration to be evaluated via `initial_config`, while
subsequent ones are drawn at random.

<a id="hyperopt-api-searcher-2" name="hyperopt-api-searcher-2"></a>

```python
class RandomSearcher(HPOSearcher):  #@save
    def __init__(self, config_space: dict, initial_config=None):
        self.save_hyperparameters()

    def sample_configuration(self) -> dict:
        if self.initial_config is not None:
            result = self.initial_config
            self.initial_config = None
        else:
            result = {
                name: domain.rvs()
                for name, domain in self.config_space.items()
            }
        return result
```

### Scheduler <a id="scheduler" name="scheduler"></a>

Beyond sampling configurations for new trials, we also need to decide when and
for how long to run a trial. In practice, all these decisions are done by the
`HPOScheduler`, which delegates the choice of new configurations to a
`HPOSearcher`. The `suggest` method is called whenever some resource for training
becomes available. Apart from invoking `sample_configuration` of a searcher, it
may also decide upon parameters like `max_epochs` (i.e., how long to train the
model for). The `update` method is called whenever a trial returns a new
observation.

<a id="hyperopt-api-scheduler-1" name="hyperopt-api-scheduler-1"></a>

```python
class HPOScheduler(d2l.HyperParameters):  #@save
    def suggest(self) -> dict:
        raise NotImplementedError
    
    def update(self, config: dict, error: float, info=None):
        raise NotImplementedError
```

To implement random search, but also other HPO algorithms, we only need a basic
scheduler that schedules a new configuration every time new resources become
available.

<a id="hyperopt-api-scheduler-2" name="hyperopt-api-scheduler-2"></a>

```python
class BasicScheduler(HPOScheduler):  #@save
    def __init__(self, searcher: HPOSearcher):
        self.save_hyperparameters()

    def suggest(self) -> dict:
        return self.searcher.sample_configuration()

    def update(self, config: dict, error: float, info=None):
        self.searcher.update(config, error, additional_info=info)
```

### Tuner <a id="tuner" name="tuner"></a>

Finally, we need a component that runs the scheduler/searcher and does some
book-keeping of the results. The following code implements a sequential
execution of the HPO trials that evaluates one training job after the next and
will serve as a basic example. We will later use *Syne Tune* for more scalable
distributed HPO cases.

<a id="hyperopt-api-tuner" name="hyperopt-api-tuner"></a>

```python
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

### Bookkeeping the Performance of HPO Algorithms <a id="bookkeeping-the-performance-of-hpo-algorithms" name="bookkeeping-the-performance-of-hpo-algorithms"></a>

With any HPO algorithm, we are mostly interested in the best performing
configuration (called *incumbent*) and its validation error after a given 
wall-clock time. This is why we track `runtime` per iteration, which includes
both the time to run an evaluation (call of `objective`) and the time to
make a decision (call of `scheduler.suggest`). In the sequel, we will plot
`cumulative_runtime` against `incumbent_trajectory` in  order to visualize the
*any-time performance* of the HPO algorithm defined in  terms of `scheduler`
(and `searcher`). This allows us to quantify not only how well the configuration
found by an optimizer works, but also how quickly an optimizer is able to find it.

<a id="hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms" name="hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms"></a>

```python
@d2l.add_to_class(HPOTuner)  #@save
def bookkeeping(self, config: dict, error: float, runtime: float):
    self.records.append({"config": config, "error": error, "runtime": runtime})
    # Check if the last hyperparameter configuration performs better 
    # than the incumbent
    if self.incumbent is None or self.incumbent_error > error:
        self.incumbent = config
        self.incumbent_error = error
    # Add current best observed performance to the optimization trajectory
    self.incumbent_trajectory.append(self.incumbent_error)
    # Update runtime
    self.current_runtime += runtime
    self.cumulative_runtime.append(self.current_runtime)
```

### Example: Optimizing the Hyperparameters of a Convolutional Neural Network <a id="example-optimizing-the-hyperparameters-of-a-convolutional-neural-network" name="example-optimizing-the-hyperparameters-of-a-convolutional-neural-network"></a>

We now use our new implementation of random search to optimize the
*batch size* and *learning rate* of the `LeNet` convolutional neural network
from [Section 6.6](11_chapter_convolutional-neural-networks.md#sec_lenet). We begin by defining the objective function, which
will once more be validation error.

<a id="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1" name="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1"></a>

```python
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error
```

We also need to define the configuration space. The first configuration to
be evaluated is a common default for SGD, a learning rate of 0.1 and
minibatches of 128.

<a id="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2" name="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2"></a>

```python
config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

Now we can start our random search:

<a id="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3" name="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3"></a>

```python
searcher = RandomSearcher(config_space, initial_config=initial_config)
scheduler = BasicScheduler(searcher=searcher)
tuner = HPOTuner(scheduler=scheduler, objective=hpo_objective_lenet)
tuner.run(number_of_trials=5)
```

Below we plot the optimization trajectory of the incumbent to get the any-time
performance of random search:

<a id="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4" name="hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4"></a>

```python
board = d2l.ProgressBoard(xlabel="time", ylabel="error")
for time_stamp, error in zip(
    tuner.cumulative_runtime, tuner.incumbent_trajectory
):
    board.draw(time_stamp, error, "random search")
board.show()
```

### Comparing HPO Algorithms <a id="comparing-hpo-algorithms" name="comparing-hpo-algorithms"></a>

Just as with training algorithms or model architectures, it is important to
understand how to best compare different HPO algorithms. Each HPO run depends
on two major sources of randomness: the random effects of the training process,
such as random weight initialization or mini-batch ordering, and the intrinsic
randomness of the HPO algorithm itself, such as the random sampling of random
search. Hence, when comparing different algorithms, it is crucial to run each
experiment several times and report statistics, such as mean or median, across
a population of multiple repetitions of an algorithm based on different seeds
of the random number generator.

To illustrate this, we compare random search (see [Random Search](#sec_rs)) and Bayesian
optimization (Snoek, 2012) on tuning the hyperparameters of a feed-forward
neural network. Each algorithm was evaluated
$50$ times with a different random seed. The solid line indicates the average
performance of the incumbent across these $50$ repetitions and the dashed line
the standard deviation. We can see that random search and Bayesian optimization
perform roughly the same up to ~1000 seconds, but Bayesian optimization can
make use of the past observation to identify better configurations and thus
quickly outperforms random search afterwards.

![Example any-time performance plot to compare two algorithms A and B.](img/example_anytime_performance.svg)

<a id="fig_example_anytime_performance" name="fig_example_anytime_performance"></a>

### Summary <a id="summary-2" name="summary-2"></a>

This section laid out a simple, yet flexible interface to implement various HPO
algorithms that we will look at in this chapter. Similar interfaces can be found
in popular open-source HPO frameworks. We also looked at how we can compare HPO
algorithms, and potential pitfalls one needs to be aware of. 

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. The goal of this exercise is to implement the objective function for a slightly more challenging HPO problem, and to run more realistic experiments. We will use the two hidden layer MLP `DropoutMLP` implemented in [Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout).
    1. Code up the objective function, which should depend on all hyperparameters of the model and `batch_size`. Use `max_epochs=50`. GPUs do not help here, so `num_gpus=0`. Hint: Modify `hpo_objective_lenet`.
    2. Choose a sensible search space, where `num_hiddens_1`, `num_hiddens_2` are integers in $[8, 1024]$, and dropout values lie in $[0, 0.95]$, while `batch_size` lies in $[16, 384]$. Provide code for `config_space`, using sensible distributions from `scipy.stats`.
    3. Run random search on this example with `number_of_trials=20` and plot the results. Make sure to first evaluate the default configuration of [Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout), which is `initial_config = {'num_hiddens_1': 256, 'num_hiddens_2': 256, 'dropout_1': 0.5, 'dropout_2': 0.5, 'lr': 0.1, 'batch_size': 256}`.
2. In this exercise, you will implement a new searcher (subclass of `HPOSearcher`) which makes decisions based on past data. It depends on parameters `probab_local`, `num_init_random`. Its `sample_configuration` method works as follows. For the first `num_init_random` calls, do the same as `RandomSearcher.sample_configuration`. Otherwise, with probability `1 - probab_local`, do the same as `RandomSearcher.sample_configuration`. Otherwise, pick the configuration which attained the smallest validation error so far, select one of its hyperparameters at random, and sample its value randomly like in `RandomSearcher.sample_configuration`, but leave all other values the same. Return this configuration, which is identical to the best configuration so far, except in this one hyperparameter.
    1. Code up this new `LocalSearcher`. Hint: Your searcher requires `config_space` as argument at construction. Feel free to use a member of type `RandomSearcher`. You will also have to implement the `update` method.
    2. Re-run the experiment from the previous exercise, but using your new searcher instead of `RandomSearcher`. Experiment with different values for `probab_local`, `num_init_random`. However, note that a proper comparison between different HPO methods requires repeating experiments several times, and ideally considering a number of benchmark tasks.
3. `HPOTuner` passes a configuration to `objective` and receives a single validation error once training has finished. Consider the *median stopping rule*: stop a trial after epoch $r$ if its validation error at epoch $r$ is larger than the median of the errors that earlier trials had at epoch $r$.
    1. Which decisions in this rule belong to the searcher and which to the scheduler?
    2. Explain why the rule cannot be implemented with `HPOTuner`, `HPOScheduler` and `hpo_objective_lenet` as written. List the changes to the interface that would make it possible: what the objective must report and when, which method of the scheduler the tuner must call and when, and how the tuner learns that a trial is to be stopped.
    3. A stopped trial never reports an error at `max_epochs`. Should `bookkeeping` allow such a trial to become the incumbent? Sketch two learning curves for which the answer matters.
4. `HPOTuner` records the runtime of every trial in `tuner.records`. Run the LeNet example for 10 trials with `functools.partial(hpo_objective_lenet, max_epochs=3)` as the objective.
    1. Plot the runtime of each trial against its batch size $B$, fit $\textrm{runtime} \approx a + b/B$ by least squares, and report $a$ and $b$. Which parts of a trial do the two terms account for? Why can the first trial be an outlier?
    2. [Figure: Example any-time performance plot to compare two algorithms A and B](#fig_example_anytime_performance) measures cost in wall-clock time rather than in number of trials. Suppose two searchers find configurations of the same quality, but one of them prefers small batch sizes. How do their any-time curves differ? When is wall-clock time the better measure of cost for comparing searchers, and when is the number of trials?
5. The section asks for repeated runs with different random seeds before HPO algorithms are compared. To keep the runs short, use `functools.partial(hpo_objective_lenet, max_epochs=3)` as the objective.
    1. Run random search with `HPOTuner` three times for 5 trials each, seeding NumPy's global random number generator, which `scipy.stats` uses for sampling, differently each time. The three runs record their incumbent errors at different values of `cumulative_runtime`. Write a function that evaluates each `incumbent_trajectory` as a step function on a common grid of times and returns the mean and the standard deviation across runs, and plot both as in [Figure: Example any-time performance plot to compare two algorithms A and B](#fig_example_anytime_performance).
    2. The spread across runs has two sources: the configurations that the searcher samples and the randomness of training. Design an experiment with the same code that measures the second source alone, run it, and report which of the two sources dominates the spread of the final incumbent error.
    3. Let $\sigma$ be the standard deviation of the final incumbent error that you measured. How many runs per algorithm are needed before a difference of 0.005 between the mean final errors of two algorithms is twice the standard error of that difference?

[Discussions](https://d2l.discourse.group/t/12092)

## Asynchronous Random Search <a id="sec_rs_async" name="sec_rs_async"></a>

As we have seen in the previous [Hyperparameter Optimization API](#sec_api_hpo), we might have to wait
hours or even days before random search returns a good hyperparameter
configuration, because of the expensive evaluation of hyperparameter
configurations. In practice, we have often access to a pool of resources such as
multiple GPUs on the same machine or multiple machines with a single GPU. This
begs the question: *How do we efficiently distribute random search?*

In general, we distinguish between synchronous and asynchronous parallel
hyperparameter optimization (see [Figure: Distributing the hyperparameter optimization process either…](#distributed_scheduling)). In the
synchronous setting, we wait for all concurrently running trials to finish,
before we start the next batch. Consider configuration spaces that contain
hyperparameters such as the number of filters or number of layers of a deep
neural network. Hyperparameter configurations that contain a larger number of 
layers of filters will naturally take more time to finish, and all other trials
in the same batch will have to wait at synchronization points (grey area in
[Figure: Distributing the hyperparameter optimization process either…](#distributed_scheduling)) before we can continue the optimization
process.

In the asynchronous setting we immediately schedule a new trial as soon as resources
become available. This will optimally exploit our resources, since we can avoid any
synchronization overhead. For random search, each new hyperparameter configuration
is chosen independently of all others, and in particular without exploiting
observations from any prior evaluation. This means we can trivially parallelize random
search asynchronously. This is not straightforward with more sophisticated methods
that make decision based on previous observations (see [Asynchronous Successive Halving](#sec_sh_async)).
While we need access to more resources than in the sequential setting, asynchronous
random search exhibits a linear speed-up, in that a certain performance is reached
$K$ times faster if $K$ trials can be run in parallel. 

![Distributing the hyperparameter optimization process either synchronously or asynchronously. Compared to the sequential setting, we can reduce the overall wall-clock time while keep the total compute constant. Synchronous scheduling might lead to idling workers in the case of stragglers.](img/distributed_scheduling.svg)

<a id="distributed_scheduling" name="distributed_scheduling"></a>

In this section, we will look at asynchronous random search where trials are
executed in multiple python processes on the same machine. Distributed job scheduling
and execution is difficult to implement from scratch. We will use *Syne Tune*
(Salinas, 2022), which provides us with a simple interface for asynchronous
HPO. Syne Tune is designed to be run with different execution back-ends, and the
interested reader is invited to study its simple APIs in order to learn more about
distributed HPO.

<a id="rs-async-asynchronous-random-search" name="rs-async-asynchronous-random-search"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="rs-async-asynchronous-random-search-1" name="rs-async-asynchronous-random-search-1"></a>

```python
import contextlib
import io
import logging
```

<a id="rs-async-asynchronous-random-search-2" name="rs-async-asynchronous-random-search-2"></a>

```python
# Use INFO level so the periodic Syne Tune tuning-status table appears,
# but use a clean format that drops the "INFO:syne_tune.tuner:" prefix.
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
# Silence Syne Tune's import-time chatter about optional AWS dependencies
# (sagemaker, s3fs) and Ray Tune. We use the local PythonBackend, so those
# are not needed. Suppress both print() and logging.info() during imports.
_root = logging.getLogger()
_prev_level = _root.level
_root.setLevel(logging.WARNING)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        from syne_tune.config_space import loguniform, randint
        from syne_tune.backend.python_backend.python_backend import PythonBackend
        from syne_tune.optimizer.baselines import RandomSearch
        from syne_tune import Tuner, StoppingCriterion
        from syne_tune.experiments import load_experiment
finally:
    _root.setLevel(_prev_level)

# Silence the per-trial subprocess-command spam from local_backend and
# drop the per-trial scheduling / completion lines from the tuner logger.
# Keep the periodic "tuning status (last metric is reported)" updates so
# the reader can still see progress over time.
class _DropPerTrialNoise(logging.Filter):
    _DROP = (
        "results of trials will be saved",
        "scheduled ",
        "Trial trial_id ",
    )
    def filter(self, record):
        msg = record.getMessage()
        return not any(s in msg for s in self._DROP)

logging.getLogger("syne_tune.backend.local_backend").setLevel(logging.WARNING)
logging.getLogger("syne_tune.tuner").addFilter(_DropPerTrialNoise())
```

### Objective Function <a id="objective-function" name="objective-function"></a>

First, we have to define a new objective function such that it now returns the
performance back to Syne Tune via the `report` callback.

<a id="rs-async-objective-function" name="rs-async-objective-function"></a>

```python
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l    
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter() 
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data) 
        else:
            trainer.fit_epoch()
        validation_error = trainer.validation_error()
        report(epoch=epoch, validation_error=validation_error)
```

Note that the `PythonBackend` of Syne Tune requires dependencies to be imported
inside the function definition.

### Asynchronous Scheduler <a id="asynchronous-scheduler" name="asynchronous-scheduler"></a>

First, we define the number of workers that evaluate trials concurrently. We
also need to specify how long we want to run random search, by defining an
upper limit on the total wall-clock time.

<a id="rs-async-asynchronous-scheduler-1" name="rs-async-asynchronous-scheduler-1"></a>

```python
# Each LeNet trial fits in well under 7 GB of GPU memory, so we can pack
# multiple trials per device. `PythonBackend(rotate_gpus=True)` (the
# default) round-robins trials across detected GPUs and falls back to
# sharing when `n_workers > num_gpus`. Allocate 7 GB per slot — this
# yields 3 slots on a 24 GB card and 4 slots on a 32 GB card after
# driver overhead, e.g. 4×24 GB → 12 slots; 2×32 GB → 8.
import torch
_GB = 1024 ** 3
n_workers = sum(
    torch.cuda.get_device_properties(i).total_memory // (7 * _GB)
    for i in range(torch.cuda.device_count())
) or 1

max_wallclock_time = 15 * 60  # 15 minutes
```

Next, we state which metric we want to optimize and whether we want to minimize or
maximize this metric. Namely, `metric` needs to correspond to the argument name
passed to the `report` callback.

<a id="rs-async-asynchronous-scheduler-2" name="rs-async-asynchronous-scheduler-2"></a>

```python
mode = "min"
metric = "validation_error"
```

We use the configuration space from our previous example. In Syne Tune, this
dictionary can also be used to pass constant attributes to the training script.
We make use of this feature in order to pass `max_epochs`. Moreover, we specify
the first configuration to be evaluated in `initial_config`.

<a id="rs-async-asynchronous-scheduler-3" name="rs-async-asynchronous-scheduler-3"></a>

```python
config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": 10,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

Next, we need to specify the back-end for job executions. Here we just consider
the distribution on a local machine where parallel jobs are executed as
sub-processes. However, for large scale HPO, we could run this also on a cluster
or cloud environment, where each trial consumes a full instance.

<a id="rs-async-asynchronous-scheduler-4" name="rs-async-asynchronous-scheduler-4"></a>

```python
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)
```

We can now create the scheduler for asynchronous random search, which is similar
in behaviour to our `BasicScheduler` from [Hyperparameter Optimization API](#sec_api_hpo).

<a id="rs-async-asynchronous-scheduler-5" name="rs-async-asynchronous-scheduler-5"></a>

```python
scheduler = RandomSearch(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
)
```

Syne Tune also features a `Tuner`, where the main experiment loop and
bookkeeping is centralized, and interactions between scheduler and back-end are
mediated.

<a id="rs-async-asynchronous-scheduler-6" name="rs-async-asynchronous-scheduler-6"></a>

```python
stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)

tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler, 
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
```

Let us run our distributed HPO experiment. According to our stopping criterion,
it will run for about 15 minutes.

<a id="rs-async-asynchronous-scheduler-7" name="rs-async-asynchronous-scheduler-7"></a>

```python
tuner.run()
```

The logs of all evaluated hyperparameter configurations are stored for further
analysis. At any time during the tuning job, we can easily get the results
obtained so far and plot the incumbent trajectory.

<a id="rs-async-asynchronous-scheduler-8" name="rs-async-asynchronous-scheduler-8"></a>

```python
d2l.set_figsize()
tuning_experiment = load_experiment(tuner.name)
tuning_experiment.plot()
```

### Visualize the Asynchronous Optimization Process <a id="visualize-the-asynchronous-optimization-process" name="visualize-the-asynchronous-optimization-process"></a>

Below we visualize how the learning curves of every trial (each color in the plot represents a trial) evolve during the
asynchronous optimization process. At any point in time, there are as many trials
running concurrently as we have workers. Once a trial finishes, we immediately
start the next trial, without waiting for the other trials to finish. Idle time
of workers is reduced to a minimum with asynchronous scheduling.

<a id="rs-async-visualize-the-asynchronous-optimization-process" name="rs-async-visualize-the-asynchronous-optimization-process"></a>

```python
d2l.set_figsize([6, 2.5])
results = tuning_experiment.results

for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
    
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("objective function")
```

### Summary <a id="summary-3" name="summary-3"></a>

We can reduce the waiting time for random search substantially by distributing
trials across parallel resources. In general, we distinguish between synchronous
scheduling and asynchronous scheduling. Synchronous scheduling means that we
sample a new batch of hyperparameter configurations once the previous batch
finished. If we have stragglers - trials that take more time to finish than
other trials - our workers need to wait at synchronization points. Asynchronous
scheduling evaluates new hyperparameter configurations as soon as resources
become available, and, hence, ensures that all workers are busy at any point in
time. While random search is easy to distribute asynchronously and does not
require any change of the actual algorithm, other methods require some additional
modifications.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. Suppose that $K$ workers run trials whose durations are independent of the configuration and of each other.
    1. Synchronous scheduling starts $K$ trials together and waits for the slowest one. Show that if the durations are exponentially distributed with mean $\mu$, a batch takes $\mu H_K$ in expectation, where $H_K = 1 + 1/2 + \cdots + 1/K$, so that the workers are busy for a fraction $1/H_K$ of the time. Evaluate this fraction for $K = 4$ and $K = 12$.
    2. Repeat the calculation for durations that are uniformly distributed on $[T, 2T]$. Why does the busy fraction of synchronous scheduling go to zero as $K$ grows in the first case but not in the second?
2. Measure how well the run in this section used its workers, using `tuning_experiment.results`.
    1. For each trial, take the last reported value of `st_worker_time`, the number of seconds since the trial created its `Reporter`. Divide the sum of these values by `n_workers * max_wallclock_time` and report the result. Find the work that `hpo_objective_lenet_synetune` does before it creates the `Reporter`, and name the other overheads that keep this fraction below 1.
    2. Measure the runtime of one 10-epoch trial with batch size 128 under the sequential `HPOTuner` of [Hyperparameter Optimization API](#sec_api_hpo), and compare it with `st_worker_time` of trials with similar batch sizes in this run. What speed-up over sequential random search did the `n_workers` workers achieve? Why is it smaller than `n_workers` when several workers share one GPU?
3. A searcher that learns from earlier results, such as Bayesian optimization, faces a problem under asynchronous scheduling that random search does not: when a worker becomes free, other trials are still running. Suppose that the searcher fits a Gaussian process regression model ([Gaussian Processes](39_chapter_gaussian-processes.md#chap_gp)) to the validation errors observed so far, and proposes the configuration that minimizes an acquisition function.
    1. If the acquisition function is the posterior mean $\mu(\mathbf{x})$, explain why several workers that become free before any new result arrives all receive the same configuration.
    2. A common remedy treats every pending configuration $\mathbf{x}_p$ as if it had been observed with value $\mu(\mathbf{x}_p)$. Show, using the posterior update for one additional observation, that this leaves the posterior mean unchanged everywhere and reduces the posterior variance near $\mathbf{x}_p$.
    3. Does the remedy help a searcher that minimizes $\mu(\mathbf{x})$? Does it help one that minimizes $\mu(\mathbf{x}) - \kappa \sigma(\mathbf{x})$ for some $\kappa \gt  0$, where $\sigma(\mathbf{x})$ is the posterior standard deviation?
4. Consider the `DropoutMLP` model implemented in [Section 4.6](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_dropout), and used in Exercise 1 of [Hyperparameter Optimization API](#sec_api_hpo).
    1. Implement an objective function `hpo_objective_dropoutmlp_synetune` to be used with Syne Tune. Make sure that your function reports the validation error after every epoch.
    2. Using the setup of Exercise 1 in [Hyperparameter Optimization API](#sec_api_hpo), compare random search to Bayesian optimization. If you use SageMaker, feel free to use Syne Tune's benchmarking facilities in order to run experiments in parallel. Hint: Bayesian optimization is provided as `syne_tune.optimizer.baselines.BayesianOptimization`.
    3. For this exercise, you need to run on an instance with at least 4 CPU cores. For one of the methods used above (random search, Bayesian optimization), run experiments with `n_workers=1`, `n_workers=2`, `n_workers=4`, and compare results (incumbent trajectories). At least for random search, you should observe linear scaling with respect to the number of workers. Hint: For robust results, you may have to average over several repetitions each.
5. *Advanced*. The goal of this exercise is to implement a new scheduler in Syne Tune.
    1. Create a virtual environment containing both the [d2lbook](https://github.com/d2l-ai/d2l-en/blob/master/INFO.md#installation-for-developers) and [syne-tune](https://syne-tune.readthedocs.io/en/latest/getting_started.html) sources.
    2. Implement the `LocalSearcher` from Exercise 2 in [Hyperparameter Optimization API](#sec_api_hpo) as a new searcher in Syne Tune. Hint: Read [this tutorial](https://syne-tune.readthedocs.io/en/latest/tutorials/developer/README.html). Alternatively, you may follow this [example](https://syne-tune.readthedocs.io/en/latest/examples.html#launch-hpo-experiment-with-home-made-scheduler).
    3. Compare your new `LocalSearcher` with `RandomSearch` on the `DropoutMLP` benchmark.

[Discussions](https://d2l.discourse.group/t/12093)

## Multi-Fidelity Hyperparameter Optimization <a id="sec_mf_hpo" name="sec_mf_hpo"></a>

Training neural networks can be expensive even on moderate size datasets.
Depending on the configuration space ([The Configuration Space](#sec_intro_config_spaces)),
hyperparameter optimization requires tens to hundreds of function evaluations
to find a well-performing hyperparameter configuration. As we have seen in
[Asynchronous Random Search](#sec_rs_async), we can significantly speed up the overall wall-clock
time of HPO by exploiting parallel resources, but this does not reduce the total
amount of compute required.

In this section, we will show how the evaluation of hyperparameter configurations
can be sped up. Methods such as random search allocate the same amount of
resources (e.g., number of epochs, training data points) to each hyperparameter
evaluation. [Figure: Learning curves of random hyperparameter configurations](#img_samples_lc) depicts learning curves of a set of neural
networks trained with different hyperparameter configurations. After a few epochs we are
already able to visually distinguish between well-performing and suboptimal
configurations. However, the learning curves are noisy, and we might still require
the full amount of 100 epochs to identify the best performing one.

![Learning curves of random hyperparameter configurations](img/samples_lc.svg)

<a id="img_samples_lc" name="img_samples_lc"></a>

Multi-fidelity hyperparameter optimization allocates more resources
to promising configurations and stops evaluations of poorly performing ones early.
This speeds up the optimization process, since we can try a larger number of
configurations for the same total amount of resources.

More formally, we expand our definition in [The Optimization Problem](#sec_definition_hpo),
such that our objective function $f(\mathbf{x}, r)$ gets an additional input
$r \in [r_{\mathrm{min}}, r_{\mathrm{max}}]$, specifying the amount of resources that we are
willing to spend for the evaluation of configuration $\mathbf{x}$. We assume that
the error $f(\mathbf{x}, r)$ decreases with $r$, whereas the computational
cost $c(\mathbf{x}, r)$ increases. Typically, $r$ represents the number of
epochs for training the neural network, but it could also be the training
subset size or the number of cross-validation folds.

<a id="sh-intro-multi-fidelity-hyperparameter-optimization" name="sh-intro-multi-fidelity-hyperparameter-optimization"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sh-intro-multi-fidelity-hyperparameter-optimization-1" name="sh-intro-multi-fidelity-hyperparameter-optimization-1"></a>

```python
from collections import defaultdict
from scipy import stats
```

<a id="sh-intro-multi-fidelity-hyperparameter-optimization-2" name="sh-intro-multi-fidelity-hyperparameter-optimization-2"></a>

```python
d2l.set_figsize()
```

### Successive Halving <a id="sec_mf_hpo_sh" name="sec_mf_hpo_sh"></a>

One of the simplest ways to adapt random search to the multi-fidelity setting is
*successive halving* (Jamieson, 2016; Karnin, 2013). The basic
idea is to start with $N$ configurations, for example randomly sampled from the
configuration space, and to train each of them for $r_{\mathrm{min}}$ epochs only. We
then discard a fraction of the worst performing trials and train the remaining
ones for longer. Iterating this process, fewer trials run for longer, until at
least one trial reaches $r_{\mathrm{max}}$ epochs.

More formally, consider a minimum budget $r_{\mathrm{min}}$ (for example 1 epoch), a maximum
budget $r_{\mathrm{max}}$, for example `max_epochs` in our previous example, and a halving
constant $\eta\in\\{2, 3, \dots\\}$. For simplicity, assume that
$r_{\mathrm{max}} = r_{\mathrm{min}} \eta^K$, with $K \in \mathbb{N}$. The number of initial
configurations is then $N = \eta^K$. Let us define the set of rungs
$\mathcal{R} = \\{ r_{\mathrm{min}}, r_{\mathrm{min}}\eta, r_{\mathrm{min}}\eta^2, \dots, r_{\mathrm{max}} \\}$.

One round of successive halving proceeds as follows. We start with running $N$
trials until the first rung $r_{\mathrm{min}}$. Sorting the validation errors, we keep
the top $1 / \eta$ fraction (which amounts to $\eta^{K-1}$ configurations) and
discard all the rest. The surviving trials are trained for the next rung
($r_{\mathrm{min}}\eta$ epochs), and the process is repeated. At each rung, a
$1 / \eta$ fraction of trials survives and their training continues with a
$\eta$ times larger budget. With this particular choice of $N$, only a single
trial will be trained to the full budget $r_{\mathrm{max}}$. Once such a round of
successive halving is done, we start the next one with a new set of initial
configurations, iterating until the total budget is spent.

![Learning curves of random hyperparameter configurations.](img/sh.svg)

<a id="fig_sh_learning_curves" name="fig_sh_learning_curves"></a>

We subclass the `HPOScheduler` base class from [Hyperparameter Optimization API](#sec_api_hpo) in order to
implement successive halving, allowing for a generic `HPOSearcher` object to
sample configurations (which, in our example below, will be a `RandomSearcher`).
Additionally, the user has to pass the minimum resource $r_{\mathrm{min}}$, the maximum
resource $r_{\mathrm{max}}$ and $\eta$ as input. Inside our scheduler, we maintain a
queue of configurations that still need to be evaluated for the current rung
$r_i$. We update the queue every time we jump to the next rung.

<a id="sh-intro-successive-halving-1" name="sh-intro-successive-halving-1"></a>

```python
class SuccessiveHalvingScheduler(d2l.HPOScheduler):  #@save
    def __init__(self, searcher, eta, r_min, r_max, prefact=1):
        self.save_hyperparameters()
        # Compute K, which is later used to determine the number of configurations
        self.K = int(np.log(r_max / r_min) / np.log(eta))
        # Define the rungs
        self.rung_levels = [r_min * eta ** k for k in range(self.K + 1)]
        if r_max not in self.rung_levels:
            # The final rung should be r_max
            self.rung_levels.append(r_max)
            self.K += 1
        # Bookkeeping
        self.observed_error_at_rungs = defaultdict(list)
        self.all_observed_error_at_rungs = defaultdict(list)
        # Our processing queue
        self.queue = []
```

In the beginning our queue is empty, and we fill it with
$n = \textrm{prefact} \cdot \eta^{K}$ configurations, which are first evaluated on
the smallest rung $r_{\mathrm{min}}$. Here, $\textrm{prefact}$ allows us to reuse our
code in a different context. For the purpose of this section, we fix
$\textrm{prefact} = 1$. Every time resources become available and the `HPOTuner`
object queries the `suggest` function, we return an element from the queue. Once
we finish one round of successive halving, which means that we evaluated all
surviving configurations on the highest resource level $r_{\mathrm{max}}$ and our queue
is empty, we start the entire process again with a new, randomly sampled set
of configurations.

<a id="sh-intro-successive-halving-2" name="sh-intro-successive-halving-2"></a>

```python
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def suggest(self):
    if len(self.queue) == 0:
        # Start a new round of successive halving
        # Number of configurations for the first rung:
        n0 = int(self.prefact * self.eta ** self.K)
        for _ in range(n0):
            config = self.searcher.sample_configuration()
            config["max_epochs"] = self.r_min  # Set r = r_min
            self.queue.append(config)
    # Return an element from the queue
    return self.queue.pop()
```

When we collected a new data point, we first update the searcher module.
Afterwards we check if we have already collected all data points on the current rung.
If so, we sort all configurations and push the top $\frac{1}{\eta}$
configurations into the queue.

<a id="sh-intro-successive-halving-3" name="sh-intro-successive-halving-3"></a>

```python
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def update(self, config: dict, error: float, info=None):
    ri = int(config["max_epochs"])  # Rung r_i
    # Update our searcher, e.g if we use Bayesian optimization later
    self.searcher.update(config, error, additional_info=info)
    self.all_observed_error_at_rungs[ri].append((config, error))
    if ri < self.r_max:
        # Bookkeeping
        self.observed_error_at_rungs[ri].append((config, error))
        # Determine how many configurations should be evaluated on this rung
        ki = self.K - self.rung_levels.index(ri)
        ni = int(self.prefact * self.eta ** ki)
        # If we observed all configuration on this rung r_i, we estimate the
        # top 1 / eta configuration, add them to queue and promote them for
        # the next rung r_{i+1}
        if len(self.observed_error_at_rungs[ri]) >= ni:
            kiplus1 = ki - 1
            niplus1 = int(self.prefact * self.eta ** kiplus1)
            best_performing_configurations = self.get_top_n_configurations(
                rung_level=ri, n=niplus1
            )
            riplus1 = self.rung_levels[self.K - kiplus1]  # r_{i+1}
            # Queue may not be empty: insert new entries at the beginning
            self.queue = [
                dict(config, max_epochs=riplus1)
                for config in best_performing_configurations
            ] + self.queue
            self.observed_error_at_rungs[ri] = []  # Reset
```

Configurations are sorted based on their observed performance on the current
rung.

<a id="sh-intro-successive-halving-4" name="sh-intro-successive-halving-4"></a>

```python

@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def get_top_n_configurations(self, rung_level, n):
    rung = self.observed_error_at_rungs[rung_level]
    if not rung:
        return []
    sorted_rung = sorted(rung, key=lambda x: x[1])
    return [x[0] for x in sorted_rung[:n]]
```

Let us see how successive halving is doing on our neural network example. We
will use $r_{\mathrm{min}} = 2$, $\eta = 2$, $r_{\mathrm{max}} = 10$, so that rung levels are
$2, 4, 8, 10$.

<a id="sh-intro-successive-halving-5" name="sh-intro-successive-halving-5"></a>

```python
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2
num_gpus=1

config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

We just replace the scheduler with our new `SuccessiveHalvingScheduler`.

<a id="sh-intro-successive-halving-6" name="sh-intro-successive-halving-6"></a>

```python
searcher = d2l.RandomSearcher(config_space, initial_config=initial_config)
scheduler = SuccessiveHalvingScheduler(
    searcher=searcher,
    eta=eta,
    r_min=min_number_of_epochs,
    r_max=max_number_of_epochs,
)
tuner = d2l.HPOTuner(
    scheduler=scheduler,
    objective=d2l.hpo_objective_lenet,
)
tuner.run(number_of_trials=30)
```

We can visualize the learning curves of all configurations that we evaluated.
Most of the configurations are stopped early and only the better performing
configurations survive until $r_{\mathrm{max}}$. Compare this to vanilla random search,
which would allocate $r_{\mathrm{max}}$ to every configuration.

<a id="sh-intro-successive-halving-7" name="sh-intro-successive-halving-7"></a>

```python
for rung_index, rung in scheduler.all_observed_error_at_rungs.items():
    errors = [xi[1] for xi in rung]
    d2l.plt.scatter([rung_index] * len(errors), errors)
d2l.plt.xlim(min_number_of_epochs - 0.5, max_number_of_epochs + 0.5)
d2l.plt.xticks(
    np.arange(min_number_of_epochs, max_number_of_epochs + 1),
    np.arange(min_number_of_epochs, max_number_of_epochs + 1)
)
d2l.plt.ylabel("validation error")
d2l.plt.xlabel("epochs")
```

Finally, note some slight complexity in our implementation of
`SuccessiveHalvingScheduler`. Say that a worker is free to run a job, and
`suggest` is called when the current rung has almost been completely filled, but
another worker is still busy with an evaluation. Since we lack the metric value
from this worker, we cannot determine the top $1 / \eta$ fraction to open up
the next rung. On the other hand, we want to assign a job to our free worker,
so it does not remain idle. Our solution is to start a new round of successive
halving and assign our worker to the first trial there. However, once a rung is
completed in `update`, we make sure to insert new configurations at the
beginning of the queue, so they take precedence over configurations from the
next round.

### Summary <a id="summary-4" name="summary-4"></a>

In this section, we introduced the concept of multi-fidelity hyperparameter
optimization, where we assume to have access to cheap-to-evaluate approximations
of the objective function, such as validation error after a certain number of
epochs of training as proxy to validation error after the full number of epochs.
Multi-fidelity hyperparameter optimization allows to reduce the overall
computation of the HPO instead of just reducing the wall-clock time.

We implemented and evaluated successive halving, a simple yet efficient
multi-fidelity HPO algorithm.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. Consider one round of successive halving with $N = \eta^K$ configurations and $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$, in which every trial is trained from scratch, as `hpo_objective_lenet` does.
    1. Show that every rung trains for $r_{\mathrm{max}}$ epochs in total, so that one round trains for $(K+1)r_{\mathrm{max}}$ epochs. How many configurations could random search train to $r_{\mathrm{max}}$ with the same number of epochs?
    2. For the experiment in this section, work out the values of `rung_levels` and `K` that the constructor of `SuccessiveHalvingScheduler` computes for $r_{\mathrm{min}} = 2$, $\eta = 2$ and $r_{\mathrm{max}} = 10$, the number of trials at each rung, and the numbers of trials and epochs in one round. How many rounds does `tuner.run(number_of_trials=30)` complete, and how many epochs would 30 trials of random search with `max_epochs=10` train?
2. The last paragraph of [Successive Halving](#sec_mf_hpo_sh) describes what happens when `suggest` is called while a rung still waits for a result, and states that promoted configurations are inserted at the beginning of `self.queue` so that they take precedence over the configurations of the next round. Take the settings of the experiment in this section and two workers that share one `SuccessiveHalvingScheduler`. Seven of the eight results at rung $r_{\mathrm{min}}$ have arrived, the eighth trial is still running, the queue is empty, and the free worker calls `suggest`.
    1. Write down the contents of `self.queue` after this call to `suggest`, after the call to `update` with the eighth result, and after each of the next two calls to `suggest`. Which configurations do the next two calls return?
    2. Does this agree with the description in the text? If it does not, change one line of `suggest` or `update` so that promoted configurations are returned first. Check your change by driving the scheduler for two simulated workers with an objective that returns a random number instead of training a model.
3. Successive halving can discard the best configuration when noise makes it look worse than others at a low rung. Model the observed validation error of configuration $i$ at rung $r$ as $f_i + \epsilon_i$ with independent $\epsilon_i \sim \mathcal{N}(0, \sigma_r^2)$, and suppose that the best configuration is better than each of the other $n - 1$ configurations at the rung by at least $\Delta \gt  0$.
    1. Let $M$ be the number of other configurations whose observed error is smaller than that of the best one. Show that $\mathbb{E}[M] \leq (n-1)\\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$, where $\Phi$ is the cumulative distribution function of the standard normal distribution.
    2. The best configuration is discarded only if $M \geq n/\eta$. Use Markov's inequality to show that the probability of this event is at most $\eta\\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$. This argument follows the analysis of successive halving by Karnin (2013).
    3. Suppose that $\sigma_r = \sigma/\sqrt{r}$. Which rung contributes most to the probability of losing the best configuration during one round? What does this imply for the choice of $r_{\mathrm{min}}$?
4. Successive halving needs a choice of $r_{\mathrm{min}}$: a small value lets us try many configurations but ranks them by unreliable early errors, while a large value ranks them reliably but tries few. *Hyperband* (Li, 2017) runs successive halving in several brackets. With $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$, bracket $s \in \\{K, K-1, \ldots, 0\\}$ starts $\lceil (K+1)\eta^s/(s+1) \rceil$ configurations at resource $r_{\mathrm{max}}\eta^{-s}$.
    1. Show that `SuccessiveHalvingScheduler` with `r_min` set to $r_{\mathrm{max}}\eta^{-s}$ and `prefact` set to $(K+1)/(s+1)$ starts bracket $s$ with this number of configurations, up to rounding.
    2. For $\eta = 3$, $r_{\mathrm{min}} = 1$ and $r_{\mathrm{max}} = 27$, list for every bracket its starting resource, its number of configurations at each rung, and the total number of epochs it trains when every trial starts from scratch. What do you observe about the totals?
    3. Which bracket do you expect to return the best configuration when the ranking after one epoch already predicts the ranking after 27 epochs, and which when it does not?
5. Compare successive halving with random search at an equal number of epochs. With $\eta = 3$, $r_{\mathrm{min}} = 1$ and $r_{\mathrm{max}} = 9$, one round of successive halving evaluates 13 trials and trains for 27 epochs, as many as three trials of random search with `max_epochs=9`.
    1. Run one round of `SuccessiveHalvingScheduler`, and three trials of random search with `BasicScheduler` and the objective `functools.partial(d2l.hpo_objective_lenet, max_epochs=9)`. Repeat both three times with different random seeds, and report the validation error after 9 epochs of the configuration that each method returns, averaged over the three repetitions.
    2. What fraction of the configurations that successive halving evaluates after one epoch have an error above 0.85, close to the chance level of 0.9? Use this fraction to explain the outcome of the comparison. Which value of $r_{\mathrm{min}}$ would you choose for this model?

[Discussions](https://d2l.discourse.group/t/12094)

## Asynchronous Successive Halving <a id="sec_sh_async" name="sec_sh_async"></a>

As we have seen in [Asynchronous Random Search](#sec_rs_async), we can accelerate HPO by
distributing the evaluation of hyperparameter configurations across either
multiple instances or multiple CPUs / GPUs on a single instance. However,
compared to random search, it is not straightforward to run
successive halving (SH) asynchronously in a distributed setting. Before we can
decide which configuration to run next, we first have to collect all
observations at the current rung level. This requires to
synchronize workers at each rung level. For example, for the lowest rung level
$r_{\mathrm{min}}$, we first have to evaluate all $N = \eta^K$ configurations, before we
can promote the $\frac{1}{\eta}$ of them to the next rung level.

In any distributed system, synchronization typically implies idle time for workers.
First, we often observe high variations in training time across hyperparameter
configurations. For example, assuming the number of filters per layer is a
hyperparameter, then networks with less filters finish training faster than
networks with more filters, which implies idle worker time due to stragglers.
Moreover, the number of slots in a rung level is not always a multiple of the number
of workers, in which case some workers may even sit idle for a full batch.

Figure [Figure: Synchronous successive halving with two workers](#synchronous_sh) shows the scheduling of synchronous SH with $\eta=2$
for four different trials with two workers. We start with evaluating Trial-0 and
Trial-1 for one epoch and immediately continue with the next two trials once they
are finished. We first have to wait until Trial-2 finishes, which takes
substantially more time than the other trials, before we can promote the best two
trials, i.e., Trial-0 and Trial-3 to the next rung level. This causes idle time for
Worker-1. Then, we continue with Rung 1. Also, here Trial-3 takes longer than Trial-0,
which leads to an additional idling time of Worker-0. Once we reach Rung-2, only
the best trial, Trial-0, remains which occupies only one worker. To avoid that
Worker-1 idles during that time, most implementations of SH continue already with
the next round, and start evaluating new trials (e.g Trial-4) on the first rung.

![Synchronous successive halving with two workers.](img/sync_sh.svg)

<a id="synchronous_sh" name="synchronous_sh"></a>

Asynchronous successive halving (ASHA) (Li, 2018) adapts SH to the asynchronous
parallel scenario. The main idea of ASHA is to promote configurations to the next rung
level as soon as we collected at least $\eta$ observations on the current rung level.
This decision rule may lead to suboptimal promotions: configurations can be promoted to the
next rung level, which in hindsight do not compare favourably against most others
at the same rung level. On the other hand, we get rid of all synchronization points
this way. In practice, such suboptimal initial promotions have only a modest impact on
performance, not only because the ranking of hyperparameter configurations is often
fairly consistent across rung levels, but also because rungs grow over time and
reflect the distribution of metric values at this level better and better. If a
worker is free, but no configuration can be promoted, we start a new configuration
with $r = r_{\mathrm{min}}$, i.e the first rung level.

[Figure: Asynchronous successive halving (ASHA) with two workers](#asha) shows the scheduling of the same configurations for ASHA. Once Trial-1
finishes, we collect the results of two trials (i.e Trial-0 and Trial-1) and
immediately promote the better of them (Trial-0) to the next rung level. After Trial-0
finishes on rung 1, there are too few trials there in order to support a further
promotion. Hence, we continue with rung 0 and evaluate Trial-3. Once Trial-3 finishes,
Trial-2 is still pending. At this point we have 3 trials evaluated on rung 0 and one
trial evaluated already on rung 1. Since Trial-3 performs worse than Trial-0 at rung 0,
and $\eta=2$, we cannot promote any new trial yet, and Worker-1 starts Trial-4 from
scratch instead. However, once Trial-2 finishes and
scores worse than Trial-3, the latter is promoted towards rung 1. Afterwards, we
collected 2 evaluations on rung 1, which means we can now promote Trial-0 towards
rung 2. At the same time, Worker-1 continues with evaluating new trials (i.e.,
Trial-5) on rung 0.

![Asynchronous successive halving (ASHA) with two workers.](img/asha.svg)

<a id="asha" name="asha"></a>

<a id="sh-async-asynchronous-successive-halving" name="sh-async-asynchronous-successive-halving"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sh-async-asynchronous-successive-halving-1" name="sh-async-asynchronous-successive-halving-1"></a>

```python
import contextlib
import io
import logging
import matplotlib.pyplot as plt
```

<a id="sh-async-asynchronous-successive-halving-2" name="sh-async-asynchronous-successive-halving-2"></a>

```python
# Use INFO level so the periodic Syne Tune tuning-status table appears,
# but use a clean format that drops the "INFO:syne_tune.tuner:" prefix.
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
# Silence Syne Tune's import-time chatter about optional AWS dependencies
# (sagemaker, s3fs) and Ray Tune. We use the local PythonBackend, so those
# are not needed. Suppress both print() and logging.info() during imports.
_root = logging.getLogger()
_prev_level = _root.level
_root.setLevel(logging.WARNING)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        from syne_tune.config_space import loguniform, randint
        from syne_tune.backend.python_backend.python_backend import PythonBackend
        from syne_tune.optimizer.baselines import ASHA
        from syne_tune import Tuner, StoppingCriterion
        from syne_tune.experiments import load_experiment
finally:
    _root.setLevel(_prev_level)

# Silence the per-trial subprocess-command spam from local_backend and
# drop the per-trial scheduling / completion lines from the tuner logger.
# Keep the periodic "tuning status (last metric is reported)" updates so
# the reader can still see progress over time.
class _DropPerTrialNoise(logging.Filter):
    _DROP = (
        "results of trials will be saved",
        "scheduled ",
        "Trial trial_id ",
    )
    def filter(self, record):
        msg = record.getMessage()
        return not any(s in msg for s in self._DROP)

logging.getLogger("syne_tune.backend.local_backend").setLevel(logging.WARNING)
logging.getLogger("syne_tune.tuner").addFilter(_DropPerTrialNoise())
```

### Objective Function <a id="objective-function-2" name="objective-function-2"></a>

We use *Syne Tune* with the objective function of [Asynchronous Random Search](#sec_rs_async),
changed in one respect: after every epoch it reports the validation loss as
well as the validation error, and ASHA decides on the loss. At each rung,
Syne Tune stops a trial whose metric exceeds a quantile of the values
recorded there so far (the median at the first rung) and lets every other
trial continue, including one whose metric equals the quantile. The error is
a poor basis for this rule because it ties. After two epochs, a LeNet with a
small learning rate has often not started to learn: it predicts the same
class for every image, and since each class makes up a tenth of the
validation set, its error is exactly 0.9. When more than half of the trials
at the first rung share this value, the median is 0.9 as well, and none of
them is stopped. The cross-entropy loss is continuous and does not tie, so
the rule stops the intended fraction of the trials at every rung.

<a id="sh-async-objective-function-1" name="sh-async-objective-function-1"></a>

```python
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.Trainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter()
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data)
        else:
            trainer.fit_epoch()
        metrics = trainer.validate()
        report(epoch=epoch, validation_loss=metrics['loss'],
               validation_error=1 - metrics['acc'])
```

We will also use the same configuration space as before:

<a id="sh-async-objective-function-2" name="sh-async-objective-function-2"></a>

```python
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2

config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": max_number_of_epochs,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

### Asynchronous Scheduler <a id="asynchronous-scheduler-2" name="asynchronous-scheduler-2"></a>

First, we define the number of workers that evaluate trials concurrently. We
also need to specify how long we want to run random search, by defining an
upper limit on the total wall-clock time.

<a id="sh-async-asynchronous-scheduler-1" name="sh-async-asynchronous-scheduler-1"></a>

```python
# Each LeNet trial fits in well under 7 GB of GPU memory, so we can pack
# multiple trials per device. `PythonBackend(rotate_gpus=True)` (the
# default) round-robins trials across detected GPUs and falls back to
# sharing when `n_workers > num_gpus`. Allocate 7 GB per slot — this
# yields 3 slots on a 24 GB card and 4 slots on a 32 GB card after
# driver overhead, e.g. 4×24 GB → 12 slots; 2×32 GB → 8.
import torch
_GB = 1024 ** 3
n_workers = sum(
    torch.cuda.get_device_properties(i).total_memory // (7 * _GB)
    for i in range(torch.cuda.device_count())
) or 1
max_wallclock_time = 15 * 60  # 15 minutes
```

The code for running ASHA is a simple variation of what we did for asynchronous
random search.

<a id="sh-async-asynchronous-scheduler-2" name="sh-async-asynchronous-scheduler-2"></a>

```python
mode = "min"
metric = "validation_loss"
resource_attr = "epoch"

scheduler = ASHA(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
    max_resource_attr="max_epochs",
    resource_attr=resource_attr,
    grace_period=min_number_of_epochs,
    reduction_factor=eta,
)
```

Here, `metric` and `resource_attr` specify the key names used with the `report`
callback, and `max_resource_attr` denotes which input to the objective function
corresponds to $r_{\mathrm{max}}$. Moreover, `grace_period` provides $r_{\mathrm{min}}$, and
`reduction_factor` is $\eta$. We can run Syne Tune as before (this will
take about 15 minutes):

<a id="sh-async-asynchronous-scheduler-3" name="sh-async-asynchronous-scheduler-3"></a>

```python
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)

stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)
tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler,
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
tuner.run()
```

Note that we are running a variant of ASHA where underperforming trials are
stopped early. This is different to our implementation in
[Successive Halving](#sec_mf_hpo_sh), where each training job is started with a fixed
`max_epochs`. In the latter case, a well-performing trial which reaches the
full 10 epochs, first needs to train 1, then 2, then 4, then 8 epochs, each
time starting from scratch. This type of pause-and-resume scheduling can be
implemented efficiently by checkpointing the training state after each epoch,
but we avoid this extra complexity here. After the experiment has finished,
we can retrieve the results and plot the best validation loss found so far
against wall-clock time.

<a id="sh-async-asynchronous-scheduler-4" name="sh-async-asynchronous-scheduler-4"></a>

```python
d2l.set_figsize()
e = load_experiment(tuner.name)
e.plot()
```

### Visualize the Optimization Process <a id="visualize-the-optimization-process" name="visualize-the-optimization-process"></a>

Once more, we visualize the learning curves of every trial, in terms of the validation error (each color in the plot represents a trial). Compare this to
asynchronous random search in [Asynchronous Random Search](#sec_rs_async). As we have seen for
successive halving in [Multi-Fidelity Hyperparameter Optimization](#sec_mf_hpo), many of the trials are stopped
early, at or shortly after a rung level ($r_{\mathrm{min}}$, $\eta r_{\mathrm{min}}$, $\ldots$). However, trials do not stop
at the same point, because they require different amount of time per epoch. If
we ran standard successive halving instead of ASHA, we would need to synchronize
our workers, before we can promote configurations to the next rung level.

<a id="sh-async-visualize-the-optimization-process" name="sh-async-visualize-the-optimization-process"></a>

```python
d2l.set_figsize([6, 2.5])
results = e.results
for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("validation error")
```

### Summary <a id="summary-5" name="summary-5"></a>

Compared to random search, successive halving is not quite as trivial to run in
an asynchronous distributed setting. To avoid synchronization points, we promote
configurations as quickly as possible to the next rung level, even if this means
promoting some wrong ones. In practice, this usually does not hurt much, and the
gains of asynchronous versus synchronous scheduling are usually much higher
than the loss of the suboptimal decision making.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. One round of synchronous successive halving with $N = \eta^K$ configurations and $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$ trains for $(K+1)r_{\mathrm{max}}$ epochs when every promoted trial restarts from scratch, as in [Successive Halving](#sec_mf_hpo_sh).
    1. Show that the round trains for $r_{\mathrm{max}}(1 + K(1 - 1/\eta))$ epochs if promoted trials resume from a checkpoint instead, and that restarting costs at most a factor $\eta/(\eta - 1)$ more.
    2. In the stopping variant that the code in this section runs, every trial starts with `max_epochs` equal to $r_{\mathrm{max}}$, and at rung $r_j$ Syne Tune lets the best fraction $r_j/r_{j+1}$ of the trials continue, where $r_{j+1}$ is the next rung level or $r_{\mathrm{max}}$. Assume that exactly these fractions continue. Show that a fraction $r_{\mathrm{min}}/r_j$ of all trials reaches $r_j$, and compute the expected number of epochs per trial for the rung levels 2, 4 and 8 and $r_{\mathrm{max}} = 10$.
    3. How many times as many trials should ASHA then start in 15 minutes as asynchronous random search in [Asynchronous Random Search](#sec_rs_async), which trains every trial for 10 epochs? Compare with the numbers of trials in the two runs, and name a cost that the count of epochs leaves out.
2. In the promotion variant of ASHA described at the start of this section, a trial at a rung is promoted once it is among the best $\lfloor m/\eta \rfloor$ of the $m$ results at that rung and has not been promoted before. Let $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$.
    1. Show that at least $\eta^K$ trials must finish at rung $r_{\mathrm{min}}$ before any trial reaches $r_{\mathrm{max}}$, as in synchronous successive halving.
    2. In the stopping variant that the code runs, the first trial to reach a rung always continues, since a single recorded value does not determine a cutoff. How many trials must finish at $r_{\mathrm{min}}$ before the first trial can reach $r_{\mathrm{max}}$?
    3. What do the two answers imply for the incumbent trajectory early in a run?
3. Asynchronous decisions are based on the results that have arrived so far. Assume that the metric values of the trials at a rung are independent draws from a continuous distribution, as the validation losses are, and arrive in random order.
    1. In the promotion variant, the first promotion from a rung promotes the best of the first $\eta$ results. Show that, for a large rung, this trial belongs to the best fraction $1/\eta$ of all trials at the rung with probability $1-(1-1/\eta)^\eta$. Evaluate this probability for $\eta = 2, 3, 4$ and find its limit as $\eta \to \infty$.
    2. In the stopping variant, the $k$-th trial to reach rung $r_j$ continues if its validation loss is at most `np.quantile(values, q)`, where `values` holds the $k$ losses recorded at the rung so far, its own included, and $q = r_j/r_{j+1}$. Show that it continues with probability $(\lfloor (k-1)q \rfloor + 1)/k$, and evaluate this for $q = 1/2$ and $k = 1, \ldots, 5$. Which trials of a run benefit from this?
    3. From `e.results`, compute for each of the rung levels 2, 4 and 8 the fraction of the trials that reached the rung and were not stopped there, leaving out trials that were still running when the time limit was reached. Count a trial as stopped at rung $r_j$ if its last reported epoch lies between $r_j$ and the next rung level, since a stop decision can arrive an epoch late. Compare the fractions with $r_j/r_{j+1}$.
4. The text argues that the early decisions of ASHA do little harm because the ranking of configurations is often consistent across rung levels. Test this claim with the learning curves of asynchronous random search in [Asynchronous Random Search](#sec_rs_async), where every trial was trained for 10 epochs and reported its validation error after every epoch. Load these results with `load_experiment` and the name of that tuning run.
    1. For the trials that completed 10 epochs, compute the Spearman rank correlation (`scipy.stats.spearmanr`) between the errors after 2 and after 10 epochs, and between the errors after 4 and after 10 epochs.
    2. Replay these trials, in the order in which they reached each rung, through the stopping rule of this section's run, applied to the validation error, the only metric that run recorded: rung levels 2, 4 and 8, continuation fractions $1/2$, $1/2$ and $4/5$, the first trial at a rung always continues, and a trial whose error equals the cutoff continues. Ignore that stopping a trial would have changed the timing of later trials. How many of the trials whose error after 10 epochs lies within 0.02 of the best would have been stopped, and at which rungs?
    3. Repeat the replay with `grace_period=4`, which gives the rung levels 4 and 8 with continuation fractions $1/2$ and $4/5$. Report the number of epochs that each replay trains and whether the best trial survives.
5. Implement the promotion variant of ASHA in the API of [Hyperparameter Optimization API](#sec_api_hpo), as a subclass `ASHAScheduler` of `d2l.HPOScheduler` with the arguments `searcher`, `eta`, `r_min` and `r_max` and the rung levels of `d2l.SuccessiveHalvingScheduler`. Its `update` records each result at its rung. Its `suggest` scans the rungs from the top down and returns the first configuration that is among the best $\lfloor m/\eta \rfloor$ of the $m$ results at its rung and has not been promoted yet, with `max_epochs` set to the next rung level. If there is no such configuration, it returns a new one at $r_{\mathrm{min}}$.
    1. Test the scheduler with `d2l.HPOTuner`, `d2l.RandomSearcher` and the configuration space of [Successive Halving](#sec_mf_hpo_sh), on a synthetic objective that returns at once: an error that depends on `learning_rate`, decreases with `max_epochs`, and carries a little noise.
    2. Run `ASHAScheduler` and `d2l.SuccessiveHalvingScheduler` for 60 trials each on this objective, with $r_{\mathrm{min}} = 2$, $\eta = 2$ and $r_{\mathrm{max}} = 10$. Report the number of trials that each scheduler evaluates at every rung, the trial at which each first evaluates a configuration at $r_{\mathrm{max}}$, and the noise-free error of the best configuration that each evaluates at $r_{\mathrm{max}}$.

[Discussions](https://d2l.discourse.group/t/12101)
