# Linear Classification <a id="chap_classification" name="chap_classification"></a>

## Table of Contents

- [Softmax Regression](#sec_softmax)
  - [The Model](#the-model)
    - [Class Labels](#subsec_classification-problem)
    - [Linear Scores](#linear-scores)
    - [The Softmax](#subsec_softmax_operation)
    - [Minibatches](#subsec_softmax_vectorization)
    - [Decision Regions](#decision-regions)
  - [The Cross-Entropy Loss](#subsec_softmax-regression-loss-func)
    - [Maximum Likelihood](#maximum-likelihood)
    - [The Gradient](#subsec_softmax_and_derivatives)
    - [Entropy and Cross-Entropy](#subsec_info_theory_basics)
  - [Accuracy and Confidence](#accuracy-and-confidence)
    - [The Error Rate](#the-error-rate)
    - [Calibration and Temperature](#calibration-and-temperature)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Image Classification Data](#sec_fashion_mnist)
  - [Loading the Dataset](#loading-the-dataset)
  - [Reading Minibatches](#reading-minibatches)
  - [Inspecting the Images](#inspecting-the-images)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Softmax Regression Implementation](#sec_softmax_scratch)
  - [The Softmax](#the-softmax)
    - [Normalizing Each Row](#normalizing-each-row)
    - [Overflow](#overflow)
  - [Loss and Accuracy](#loss-and-accuracy)
    - [Two Uses of the Logits](#two-uses-of-the-logits)
    - [The `Classifier` Class](#subsec_classifier-class)
  - [The Model and the Loss](#the-model-and-the-loss)
    - [The Parameters and Forward Pass](#the-parameters-and-forward-pass)
    - [The Cross-Entropy Loss](#the-cross-entropy-loss)
  - [Training and Evaluation](#training-and-evaluation)
    - [The Training Run](#the-training-run)
    - [Misclassified Images](#misclassified-images)
    - [The Confusion Matrix](#the-confusion-matrix)
    - [The Learned Templates](#the-learned-templates)
  - [Concise Implementation](#sec_softmax_concise)
    - [Defining the Model](#defining-the-model)
    - [A Stable Cross-Entropy Loss](#subsec_softmax-implementation-revisited)
    - [Training](#training)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Measuring Classifiers](#sec_classification)
  - [The Limits of Accuracy](#subsec_beyond-accuracy)
    - [Class Imbalance](#class-imbalance)
    - [Asymmetric Costs](#asymmetric-costs)
  - [Calibration](#calibration)
    - [Reliability Diagrams](#reliability-diagrams)
    - [Temperature Scaling](#temperature-scaling)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Generalization in Classification](#chap_classification_generalization)
  - [The Test Set](#the-test-set)
    - [Empirical and Population Error](#empirical-and-population-error)
    - [Confidence Intervals and Hoeffding's Inequality](#confidence-intervals-and-hoeffding-s-inequality)
  - [Test Set Reuse](#test-set-reuse)
    - [Selection Among Many Classifiers](#selection-among-many-classifiers)
    - [Adaptive Overfitting](#adaptive-overfitting)
  - [Statistical Learning Theory](#statistical-learning-theory)
    - [Uniform Convergence](#uniform-convergence)
    - [The VC Dimension and the VC Bound](#the-vc-dimension-and-the-vc-bound)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Environment and Distribution Shift](#sec_environment-and-distribution-shift)
  - [Types of Distribution Shift](#types-of-distribution-shift)
    - [Covariate Shift, Label Shift, and Concept Shift](#covariate-shift-label-shift-and-concept-shift)
  - [Covariate Shift Correction](#subsec_covariate-shift-correction)
    - [Importance Weights](#importance-weights)
    - [Estimating Weights with a Domain Classifier](#estimating-weights-with-a-domain-classifier)
    - [A Two-Dimensional Example](#a-two-dimensional-example)
  - [Label Shift Correction](#subsec_label-shift-correction)
    - [Estimating Target Proportions via the Confusion Matrix](#estimating-target-proportions-via-the-confusion-matrix)
  - [Concept Shift and Feedback](#concept-shift-and-feedback)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

In [Chapter 2](07_chapter_linear-regression.md#chap_regression), our goal was to predict a continuous quantity such as the sale price of a house. Many tasks ask for a discrete category instead: an online catalog photo depicts a shirt, a coat, or a sandal, never "5.5" of anything. Simply numbering the categories 1 through 10 and running linear regression fails badly, because it imposes an arbitrary ordering as though a pullover lay halfway between a pair of trousers and a dress, while leaving the model unable to express calibrated uncertainty ("most likely a shirt, possibly a pullover").

Happily, almost all of our regression training machinery—minibatch data loaders, vectorized forward passes, automatic differentiation, and minibatch SGD—carries straight over to *classification*. Only three ingredients change: we represent unordered categories via *one-hot vectors*, compute one linear score (*logit*) per category and normalize them via the *softmax* function into a probability distribution, and replace squared error with the *cross-entropy loss* (derived from maximum likelihood under a categorical label model, just as squared error arose from Gaussian noise). Nearly every neural classifier in this book, right up to large language models, ends in this softmax layer and trains under this loss.

We first formulate softmax regression and the cross-entropy loss, derive its residual gradient $\hat{\mathbf{y}} - \mathbf{y}$, and connect it to Shannon's information theory ([Section 3.1](#sec_softmax)). We then build a reusable `FashionMNIST` image pipeline ([Section 3.2](#sec_fashion_mnist)) and implement softmax regression both from scratch and concisely ([Section 3.3](#sec_softmax_scratch)), diagnosing errors with confusion matrices and learned $28 \times 28$ templates while curing floating-point overflow and underflow with a fused log-sum-exp loss.

Where classification departs sharply from regression is in *evaluation* and *deployment*, which occupy the second half of the chapter. Raw accuracy misleads whenever positive examples are rare or mistakes carry unequal costs, motivating precision, recall, cost-sensitive thresholds, and calibration diagnostics ([Section 3.4](#sec_classification)). Even on balanced classes, a finite test set carries statistical error bars that erode under repeated reuse, leading us to Hoeffding bounds, adaptive overfitting, and Vapnik--Chervonenkis (VC) theory ([Section 3.5](#chap_classification_generalization)). Finally, [Section 3.6](#sec_environment-and-distribution-shift) asks what happens when deployment data drift away from the training distribution, developing importance-weighted covariate-shift correction, confusion-matrix label-shift estimation, and defenses against runaway feedback loops.

## Softmax Regression <a id="sec_softmax" name="sec_softmax"></a>

Regression is the tool we reach for when answering *how much?* or *how many?* questions. Many supervised learning problems, however, ask *which category?* instead: a spam filter sorts email into two classes, a clinical tool chooses among candidate diagnoses, and a language model predicts the next token from a vocabulary of tens of thousands of words.

Suppose an online retailer wants to sort product photos into ten apparel categories: T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, and ankle boot. Why not number those categories $1$ through $10$ and apply linear regression directly? Because integer codes for unordered categories are arbitrary names, not numerical quantities: a prediction of $5.5$ would place a photo halfway between a coat and a sandal, and squared error would penalize mistaking a T-shirt ($1$) for an ankle boot ($10$) $81$ times more heavily than mistaking it for a trouser ($2$). Moreover, even when we ultimately need a *hard assignment* (picking a single category), we almost always want a model that outputs *soft assignments* (a calibrated probability for every candidate class) so downstream decisions can weigh confidence against the cost of a mistake.

*Softmax regression* (also called *multinomial logistic regression*) solves both problems cleanly: it computes one affine score per class and maps those scores into a valid probability distribution via the softmax operator. Following the maximum-likelihood recipe of [Section 2.1](07_chapter_linear-regression.md#sec_linear_regression), minimizing the negative log-likelihood of the observed categories yields the *cross-entropy loss*.

### The Model <a id="the-model" name="the-model"></a>

#### Class Labels <a id="subsec_classification-problem" name="subsec_classification-problem"></a>

Let us start with a concrete $2 \times 2$ grayscale image classification problem with four scalar pixel features $x_1, x_2, x_3, x_4$ and three categories: cat ($1$), chicken ($2$), and dog ($3$). In general, with $q$ classes, an example's label is an integer $y \in \{1, \ldots, q\}$.

To represent unordered categories without imposing a false numerical ordering, statisticians use a *one-hot encoding*: a vector $\mathbf{y} \in \{0, 1\}^q$ with a $1$ in the coordinate of the true class ($y_y = 1$) and $0$ everywhere else. In our three-class example, a cat is $(1, 0, 0)$, a chicken is $(0, 1, 0)$, and a dog is $(0, 0, 1)$. Every pair of distinct classes now sits at the same Euclidean distance $\sqrt{2}$, and $\mathbf{y}$ is itself a valid probability distribution—the degenerate distribution placing all of its mass on the true class—which we can compare directly against our model's predicted distribution $\hat{\mathbf{y}}$. (In equations we use $1$-based class index $y$ and one-hot vector $\mathbf{y}$; in Python code we store the $0$-based integer index directly.)

#### Linear Scores <a id="linear-scores" name="linear-scores"></a>

To score all $q$ classes simultaneously, softmax regression assigns each class $j \in \{1, \ldots, q\}$ its own affine function of the input features. Writing $w_{kj}$ for the weight connecting feature $k$ to class $j$ and $b_j$ for class $j$'s bias, our $2 \times 2$ image classifier computes three unnormalized scores (*logits*):

$$
\begin{aligned}
o_1 &= x_1 w_{11} + x_2 w_{21} + x_3 w_{31} + x_4 w_{41} + b_1,\\
o_2 &= x_1 w_{12} + x_2 w_{22} + x_3 w_{32} + x_4 w_{42} + b_2,\\
o_3 &= x_1 w_{13} + x_2 w_{23} + x_3 w_{33} + x_4 w_{43} + b_3.
\end{aligned}
$$

Viewed as a neural network ([Figure: Softmax regression as a single-layer fully connected neural network](#fig_softmaxreg)), softmax regression is a single-layer fully connected network with $d$ inputs and $q$ output units ($d \cdot q$ weights and $q$ biases).

![Softmax regression as a single-layer fully connected neural network. Each input $x_k$ connects to each output logit $o_j$ through weight $w_{kj}$.](img/softmaxreg.svg)

<a id="fig_softmaxreg" name="fig_softmaxreg"></a>

Collecting the weights into a matrix $\mathbf{W} \in \mathbb{R}^{d \times q}$ (one row per feature, one column $\mathbf{w}_j \in \mathbb{R}^d$ per class) and the biases into $\mathbf{b} \in \mathbb{R}^q$, the logit vector for an input $\mathbf{x} \in \mathbb{R}^d$ is compactly written

$$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b},$$

where $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$. On the $28 \times 28$ Fashion-MNIST clothing images we classify in [Section 3.2](#sec_fashion_mnist), $d = 784$ and $q = 10$, giving $7{,}840$ weights and $10$ biases.

#### The Softmax <a id="subsec_softmax_operation" name="subsec_softmax_operation"></a>

Suppose our linear layer outputs the logits $\mathbf{o} = (1.0, 2.2, 0.3)$ for cat, chicken, and dog. The chicken has the highest score, yet raw logits are not probabilities: they sum to $3.5$ rather than $1$, and nothing stops an affine score from turning negative or exceeding $1$. To convert any real vector $\mathbf{o} \in \mathbb{R}^q$ into a valid probability distribution $\hat{\mathbf{y}}$ ($q$ positive numbers summing to $1$) while preserving the ranking of the scores, the *softmax* function exponentiates each logit and divides by their sum:

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o}) \quad \textrm{where} \quad \hat{y}_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}.$$

<p align="right">(3.1.1)</p>

<a id="eq_softmax_y_and_o" name="eq_softmax_y_and_o"></a>

For $\mathbf{o} = (1.0, 2.2, 0.3)$, the exponentials are $(2.72, 9.03, 1.35)$ with sum $13.09$, giving $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$: a $69\%$ predicted probability for chicken. Because $\exp$ is strictly increasing, softmax preserves the order of the logits, so the most probable class is always the class with the largest logit:

$$\operatorname*{argmax}_j \hat{y}_j = \operatorname*{argmax}_j o_j.$$

At inference time, if we only need the top predicted category, we can skip the exponentials altogether and take $\operatorname{argmax}_j o_j$.

Why use the exponential rather than some other positive increasing function? Because exponentials turn addition into multiplication, endowing the softmax with three foundational properties:

1. **Shift invariance (only differences between logits matter):** Adding any scalar constant $c$ to every entry of $\mathbf{o}$ multiplies both numerator and denominator of [Eq. 3.1.1](#eq_softmax_y_and_o) by $\exp(c)$, leaving the probabilities unchanged: $\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$. Equivalently, the difference between any two logits is the log-odds ratio of their predicted probabilities:
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   In our example, $o_2 - o_1 = 1.2$, so chicken is $e^{1.2} \approx 3.3$ times as probable as cat ($0.69 / 0.21$). This shift invariance also gives us a critical numerical safeguard ([Section 3.3](#sec_softmax_scratch)): subtracting $o_{\max} = \max_k o_k$ before exponentiating prevents floating-point overflow without changing the result.
2. **Reduction to logistic regression for $q = 2$:** With two classes, the probabilities depend solely on the single difference $o = o_1 - o_2$:
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$

   <p align="right">(3.1.2)</p>

<a id="eq_softmax_to_sigmoid" name="eq_softmax_to_sigmoid"></a>

   where $\sigma(o)$ is the *logistic sigmoid*. Two-class softmax regression is thus identical to classic *logistic regression*, and $o = \log(\hat{y}_1 / \hat{y}_2)$ is the log-odds—the historical origin of the word *logit*.
3. **Clean gradients under maximum likelihood:** As we show below, the exponential in the softmax pairs with the logarithm in the likelihood so that the gradient of the loss collapses to the residual $\hat{\mathbf{y}} - \mathbf{y}$.

#### Minibatches <a id="subsec_softmax_vectorization" name="subsec_softmax_vectorization"></a>

To vectorize over a minibatch of $n$ examples with $d$ features, we stack the inputs into $\mathbf{X} \in \mathbb{R}^{n \times d}$, weights into $\mathbf{W} \in \mathbb{R}^{d \times q}$, and biases into $\mathbf{b} \in \mathbb{R}^{1 \times q}$:

$$
\begin{aligned}
\mathbf{O} &= \mathbf{X} \mathbf{W} + \mathbf{b},\\
\hat{\mathbf{Y}} &= \mathrm{softmax}(\mathbf{O}),
\end{aligned}
$$

<p align="right">(3.1.3)</p>

<a id="eq_minibatch_softmax_reg" name="eq_minibatch_softmax_reg"></a>

where $\mathbf{b}$ broadcasts across the $n$ rows of $\mathbf{O} \in \mathbb{R}^{n \times q}$ and $\mathrm{softmax}$ is applied *rowwise* (exponentiating $\mathbf{O}$ and dividing each row by its own row sum).

#### Decision Regions <a id="decision-regions" name="decision-regions"></a>

Because softmax preserves the ordering of the affine logits $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$, softmax regression partitions the input space $\mathbb{R}^d$ into flat-sided convex polyhedra ([Figure: Decision regions of softmax regression in $\mathbb{R}^2$](#fig_mdl-clf-decision-regions)). Class $j$ wins wherever $o_j \geq o_k$ for all $k \neq j$, which is the intersection of $q - 1$ halfspaces $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$, and neighboring classes meet along the hyperplane where their two logits tie. Just as in linear regression, boundaries between classes are always *flat* hyperplanes; carving curved or non-convex decision regions requires hidden layers ([Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons)).

![Decision regions of softmax regression in $\mathbb{R}^2$. Left: with three classes, the plane splits into three convex regions meeting along the lines where pairs of logits tie. Right: with two classes, contours of constant probability $\hat{y}_1 = \sigma(o)$ are parallel lines perpendicular to $\mathbf{w}_1 - \mathbf{w}_2$, with the decision boundary at $\hat{y}_1 = 1/2$.](img/mdl-clf-decision-regions.svg)

<a id="fig_mdl-clf-decision-regions" name="fig_mdl-clf-decision-regions"></a>

Keep in mind our core structural assumption: each example belongs to *exactly one* class from an *unordered* set. When multiple tags can apply to the same input simultaneously (*multi-label classification*), one uses an independent binary sigmoid per tag rather than a competing softmax (Tsoumakas & Katakis, 2007); when classes follow a natural rank order (*ordinal regression*), specialized threshold models exploit that ordering (Moon et al., 2010).

### The Cross-Entropy Loss <a id="subsec_softmax-regression-loss-func" name="subsec_softmax-regression-loss-func"></a>

#### Maximum Likelihood <a id="maximum-likelihood" name="maximum-likelihood"></a>

How should we measure the discrepancy between our predicted probability distribution $\hat{\mathbf{y}}$ and the observed label $y$? Following the maximum-likelihood principle of [Section 2.1](07_chapter_linear-regression.md#sec_linear_regression), we interpret $\hat{y}_j = P(y = j \mid \mathbf{x})$ as the conditional probability of class $j$. Using the one-hot vector $\mathbf{y} \in \{0, 1\}^q$, we can write the probability assigned to the observed class $y$ as

$$P(y \mid \mathbf{x}) = \hat{y}_y = \prod_{j=1}^q \hat{y}_j^{y_j}.$$

Across $n$ independent training examples, the negative log-likelihood is the sum of per-example losses:

$$
\begin{aligned}
-\log \prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)}) &= \sum_{i=1}^n l(\mathbf{y}^{(i)}, \hat{\mathbf{y}}^{(i)}), \\
\textrm{where} \quad l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y.
\end{aligned}
$$

<p align="right">(3.1.4)</p>

<a id="eq_l_cross_entropy" name="eq_l_cross_entropy"></a>

This objective is the *cross-entropy loss*. Notice how it behaves:

- Because $\hat{y}_y \in (0, 1)$, $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$ always. It approaches $0$ as $\hat{y}_y \to 1$ and diverges to $+\infty$ as $\hat{y}_y \to 0$ (heavily penalizing confident mistakes).
- On our image with logits $(1.0, 2.2, 0.3)$ and probabilities $(0.21, 0.69, 0.10)$, if the true label is chicken ($y = 2$), the loss is $-\log 0.69 \approx 0.37$ nats; if the image is actually a dog ($y = 3$), the loss jumps sixfold to $-\log 0.10 \approx 2.30$ nats.

#### The Gradient <a id="subsec_softmax_and_derivatives" name="subsec_softmax_and_derivatives"></a>

Let us differentiate the cross-entropy loss with respect to the logits $\mathbf{o}$. Substituting [Eq. 3.1.1](#eq_softmax_y_and_o) into [Eq. 3.1.4](#eq_l_cross_entropy) and using $\sum_{j=1}^q y_j = 1$ expresses the loss directly in terms of $\mathbf{o}$:

$$
\begin{aligned}
l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} \\
&= \sum_{j=1}^q y_j \log \sum_{k=1}^q \exp(o_k) - \sum_{j=1}^q y_j o_j \\
&= \log \sum_{k=1}^q \exp(o_k) - o_y.
\end{aligned}
$$

The first term, $\log \sum_{k=1}^q \exp(o_k)$, is the *log-sum-exp* function—a smooth convex upper bound on $\max_k o_k$ that exceeds $\max_k o_k$ by at most $\log q$ (Exercise [Log-sum-exp](#ex_softmax-regression-realsoftmax)). Differentiating with respect to $o_j$ gives

$$
\begin{aligned}
\frac{\partial l}{\partial o_j} &= \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} - y_j = \mathrm{softmax}(\mathbf{o})_j - y_j, \\
\textrm{or} \quad \nabla_{\mathbf{o}}\, l &= \hat{\mathbf{y}} - \mathbf{y}.
\end{aligned}
$$

Just as in linear regression under squared loss, **the gradient with respect to the natural parameters $\mathbf{o}$ is simply prediction minus observation, $\hat{\mathbf{y}} - \mathbf{y}$** (a universal property of exponential-family generalized linear models; see [Generalized Linear Models](33_chapter_mdl-probability-statistics.md#subsec_mdl-glm)). On our chicken image ($\mathbf{y} = (0, 1, 0)$), $\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$: one gradient descent step boosts the chicken's logit while pushing down the cat and dog logits in exact proportion to the probability mass each rival wrongly claimed. By the chain rule through $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$, the minibatch gradient with respect to $\mathbf{W}$ is $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$, and the loss is globally *convex* in $(\mathbf{W}, \mathbf{b})$ (its Hessian with respect to $\mathbf{o}$ is the covariance matrix of a categorical draw from $\hat{\mathbf{y}}$; see Exercise [Softmax Hessian](#ex_softmax-regression-hessian)).

| | Linear regression | Softmax regression |
|:--|--|--|
| **Target** | continuous $y \in \mathbb{R}$ | class $y \in \{1, \ldots, q\}$, one-hot $\mathbf{y}$ |
| **Prediction** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |
| **Probabilistic model** | Gaussian $\mathcal{N}(\hat{y}, \sigma^2)$ | categorical $\mathrm{Cat}(\hat{\mathbf{y}})$ |
| **Loss (NLL)** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |
| **Gradient** | $\hat{y} - y$ (w.r.t. $\hat{y}$) | $\hat{\mathbf{y}} - \mathbf{y}$ (w.r.t. $\mathbf{o}$) |

#### Entropy and Cross-Entropy <a id="subsec_info_theory_basics" name="subsec_info_theory_basics"></a>

The name *cross-entropy* comes from Claude Shannon's information theory ([Section 37.1](34_chapter_mdl-information-theory.md#sec_mdl-information_theory)). When an outcome with probability $p$ occurs, Shannon defined its *surprisal* (information content) as $-\log p$ (measured in *nats* when using natural logarithms, or *bits* when using $\log_2$, with $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$). For a true distribution $\mathbf{p} = (p_1, \ldots, p_q)$ over $q$ classes, the expected surprisal is its *entropy*:

$$H(\mathbf{p}) = -\sum_{j=1}^q p_j \log p_j,$$

which ranges from $0$ (when one outcome is certain) to $\log q$ (when all $q$ outcomes are equally likely). If an observer instead encodes outcomes drawn from $\mathbf{p}$ using a code optimized for a model distribution $\hat{\mathbf{p}}$, their average code length (expected surprisal) is the *cross-entropy*:

$$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j.$$

By *Gibbs' inequality*, $H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$ with equality if and only if $\hat{\mathbf{p}} = \mathbf{p}$ (their gap is the Kullback--Leibler divergence $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$). Comparing $H(\mathbf{p}, \hat{\mathbf{p}})$ with [Eq. 3.1.4](#eq_l_cross_entropy), our per-example loss $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ is literally the cross-entropy between the empirical label distribution $\mathbf{y}$ and the predicted distribution $\hat{\mathbf{y}}$. Better still, when an input is inherently ambiguous, say a blurry photo that is $60\%$ likely to be a shirt and $40\%$ likely to be a T-shirt, Gibbs' inequality guarantees that the expected cross-entropy loss is uniquely minimized when the model reports the true calibrated probabilities $(0.6, 0.4)$ rather than an overconfident guess.

### Accuracy and Confidence <a id="accuracy-and-confidence" name="accuracy-and-confidence"></a>

#### The Error Rate <a id="the-error-rate" name="the-error-rate"></a>

Although we evaluate classifiers by *accuracy* (or *error rate* $= 1 - \textrm{accuracy}$), we cannot train by differentiating the zero-one error directly. Define the *margin* of an example as its true class's logit minus the highest competing logit:

$$m = o_y - \max_{j \neq y} o_j.$$

The classifier makes an error ($m < 0$) or a correct prediction ($m > 0$) according to a discontinuous step function of $m$ ([Figure: Zero-one classification error and two-class cross-entropy loss (in…](#fig_mdl-clf-margin-losses)) whose derivative is zero everywhere it exists, starving gradient descent of any learning signal. Cross-entropy replaces that flat step with a smooth, strictly decreasing convex surrogate ($\log(1 + e^{-m})$ for $q = 2$) that upper-bounds the zero-one error (when measured in bits by dividing by $\log 2$) and supplies a nonzero gradient for every example.

![Zero-one classification error and two-class cross-entropy loss (in bits, $\log_2(1 + e^{-m})$) as functions of the margin $m = o_y - \max_{j \neq y} o_j$.](img/mdl-clf-margin-losses.svg)

<a id="fig_mdl-clf-margin-losses" name="fig_mdl-clf-margin-losses"></a>

#### Calibration and Temperature <a id="calibration-and-temperature" name="calibration-and-temperature"></a>

Notice one consequence of the smooth curve in [Figure: Zero-one classification error and two-class cross-entropy loss (in…](#fig_mdl-clf-margin-losses): cross-entropy keeps decreasing even after $m > 0$ and the classification decision is already correct. If a training dataset is *linearly separable*, meaning some $(\mathbf{W}, \mathbf{b})$ classifies every training example correctly ($m^{(i)} > 0$ for all $i$), then multiplying $(\mathbf{W}, \mathbf{b})$ by any scale factor $c > 1$ multiplies every margin by $c$ and drives the training loss toward zero without bound (Exercise [Separable data](#ex_softmax-regression-separable)), pushing all predicted probabilities toward $0$ and $1$ without moving the decision boundary at all.

More generally, scaling all logits by the inverse of a positive *temperature* $T > 0$ before applying the softmax,

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o} / T),$$

sharpens the distribution toward a one-hot argmax as $T \to 0$ and flattens it toward the uniform distribution $(1/q, \ldots, 1/q)$ as $T \to \infty$ ([Figure: Softmax probabilities for logits $\mathbf{o} = (1.0, 2.2, 0.3)$ at…](#fig_mdl-clf-temperature)), while leaving the ranking of the logits (and therefore the classifier's accuracy) unchanged. Whether a trained model's predicted probabilities match true empirical accuracy (*calibration*) is an empirical question we test on held-out data in [Section 3.4](#sec_classification).

![Softmax probabilities for logits $\mathbf{o} = (1.0, 2.2, 0.3)$ at three temperatures: $T = 0.25$ (peaked), $T = 1$ (standard softmax), and $T = 4$ (nearly uniform).](img/mdl-clf-temperature.svg)

<a id="fig_mdl-clf-temperature" name="fig_mdl-clf-temperature"></a>

### Summary <a id="summary" name="summary"></a>

Softmax regression predicts unordered discrete categories by computing one affine logit per class, $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$, and normalizing them into probabilities $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$, partitioning input space into convex polyhedral decision regions bounded by hyperplanes. Because the softmax operator depends only on pairwise logit differences $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$, it is invariant to uniform shifts of $\mathbf{o}$ and reduces to binary logistic regression when $q = 2$. Maximizing the categorical likelihood of one-hot targets $\mathbf{y}$ yields the convex cross-entropy loss $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$, a smooth upper bound on zero-one classification error whose gradient with respect to the logits collapses to the residual $\hat{\mathbf{y}} - \mathbf{y}$. Dividing the logits by a temperature $T > 0$ tunes prediction confidence between a deterministic argmax and a uniform distribution without altering class rankings or accuracy.

### Exercises <a id="exercises" name="exercises"></a>

1. **Softmax and sigmoid.** By [Eq. 3.1.2](#eq_softmax_to_sigmoid), logistic
   regression is softmax regression with two classes and one redundant
   logit removed. A colleague hands you a fitted logistic model
   $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$ with
   $\hat\beta_0 = 2$ and $\hat\beta_1 = -1$.
    1. Characterize all two-class softmax coefficients $(w_1, b_1)$ and
       $(w_2, b_2)$ whose predictions coincide with the logistic model for
       every $x$, and identify the pair with $o_2 \equiv 0$.
    1. Show that gradient descent on the cross-entropy loss of the
       two-class softmax model never changes $w_1 + w_2$ or $b_1 + b_2$.
       Suppose that gradient descent starts from
       $w_1 = w_2 = b_1 = b_2 = 0$ on the colleague's training data and
       converges to coefficients that reproduce the logistic model.
       Determine which pair it reaches.

    *Adapted from James, Witten, Hastie, and Tibshirani,
    [An Introduction to Statistical Learning](https://www.statlearning.com/),
    Exercise 4.12.*

1. <a id="ex_softmax-regression-hessian" name="ex_softmax-regression-hessian"></a>**Softmax Hessian.** As in [The Gradient](#subsec_softmax_and_derivatives),
   write the cross-entropy loss as a function of the logits,
   $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$
   with $g(\mathbf{o}) = \log \sum_k \exp(o_k)$.
    1. Compute the Hessian $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$
       and show that it does not depend on $\mathbf{y}$.
    1. Let $\mathbf{e}_Y$ be the one-hot vector of a class $Y$ drawn from
       $\mathrm{softmax}(\mathbf{o})$. Compute the covariance matrix of
       $\mathbf{e}_Y$ and show that it equals the Hessian from the previous
       step.
    1. Conclude that $g$ is convex and that the cross-entropy loss is convex
       in the logits.

1. **Bradley--Terry model.** The
   [Bradley--Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model)
   (Bradley & Terry, 1952) uses a logistic model to capture preferences.
   A user who chooses between apples and oranges picks each item with the
   probability given by the softmax of two scores, $o_{\textrm{apple}}$ and
   $o_{\textrm{orange}}$. Now add a default option of choosing neither,
   with a fixed score $o_{\textrm{none}} = 0$.
    1. Determine whether adding the same constant to $o_{\textrm{apple}}$
       and $o_{\textrm{orange}}$ changes the choice probabilities, first
       without and then with the default option. Conclude which scores the
       observed choices can determine in each model.
    1. Compare the ratio $P(\textrm{apple}) / P(\textrm{orange})$ with and
       without the default option. Describe a choice situation in which
       real users would not keep this ratio fixed.

1. <a id="ex_softmax-regression-realsoftmax" name="ex_softmax-regression-realsoftmax"></a>**Log-sum-exp.** The function $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$
   is the log-sum-exp of [The Gradient](#subsec_softmax_and_derivatives) with two
   arguments, so its gradient is the softmax of $(a, b)$.
    1. Prove that
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       with equality on the right exactly when $a = b$, and show that the
       gap to $\max(a, b)$ can be made arbitrarily small. Hint: without
       loss of generality set $b = 0$ and $a \geq 0$.
    1. Prove that for every $\lambda > 0$
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       and conclude that
       $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$
       as $\lambda \to \infty$.
    1. Construct an analogous smooth minimum.
    1. Extend the definition and both bounds to $q$ numbers, showing that
       the gap to $\max_i a_i$ is at most $\log q$.

1. <a id="ex_softmax-regression-temperature" name="ex_softmax-regression-temperature"></a>**Temperature.** Let $P = \mathrm{softmax}(\mathbf{o})$, and let the
   distribution at temperature $T$ be $\mathrm{softmax}(\mathbf{o}/T)$.
   Suppose we pick another distribution $Q$ with $Q(i) \propto P(i)^\alpha$
   for $\alpha > 0$.
    1. Which choice of $\alpha$ corresponds to doubling the temperature?
       Which choice corresponds to halving it?
    1. Suppose that exactly $s$ of the $q$ logits attain the largest value.
       Find the limit of $\mathrm{softmax}(\mathbf{o}/T)$ as $T \to 0$.
    1. Let $\bar{o} = \frac{1}{q}\sum_j o_j$ be the mean logit. Show that
       for large $T$
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. Temperature scaling fits a single $T$ by minimizing the
       cross-entropy on a held-out set with the logits of the classifier
       held fixed. Show that this cross-entropy is a convex function of
       $\beta = 1/T$, so that the fit is a one-dimensional convex problem.
       Hint: use the convexity of $g$ from
       exercise [Softmax Hessian](#ex_softmax-regression-hessian).

1. <a id="ex_softmax-regression-separable" name="ex_softmax-regression-separable"></a>**Separable data.** ● Suppose that some parameters
   $(\mathbf{W}, \mathbf{b})$ classify every training example correctly and
   without ties: on each example, the logit of the true class strictly
   exceeds every other logit. Consider the scaled parameters
   $(c\mathbf{W}, c\mathbf{b})$ for $c > 0$.
    1. Show that the cross-entropy loss of every training example strictly
       decreases as $c$ grows and tends to $0$ as $c \to \infty$.
    1. Conclude that the training loss has no minimizer and that every
       sequence of parameters whose training loss tends to $0$ has
       unbounded norm.
    1. Add the weight decay penalty of [Section 2.7](07_chapter_linear-regression.md#sec_weight_decay), applied
       to both weights and biases,
       $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$ with
       $\lambda > 0$, to the training loss. Show that the penalized loss
       has a minimizer.

1. **Squared error on probabilities.** Instead of cross-entropy, we could
   fit the predicted probabilities to the one-hot label with the squared
   loss $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$.
    1. Show that the derivatives of the softmax are
       $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$,
       and use them to compute the gradient of the squared loss with
       respect to the logits.
    1. For two classes, write both losses as functions of the margin $m$
       and compute their derivatives with respect to $m$. Show that as
       $m \to -\infty$, that is, for a confident mistake, the derivative of
       the squared loss tends to 0 while that of the cross-entropy tends to
       $-1$.
    1. Explain what this difference means for a model that starts training
       with confident wrong predictions.

1. <a id="ex_softmax-regression-gumbel-max-trick" name="ex_softmax-regression-gumbel-max-trick"></a>[code] **Gumbel-max trick.** ● Suppose that a label is generated by
   perturbing every logit with independent noise and reporting the class
   with the largest perturbed score,
   $y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$. Gaussian noise gives
   the probit model, whose class probabilities have no closed form; one
   other noise distribution reproduces the softmax probabilities exactly.
   Let $\gamma_1, \ldots, \gamma_q$ be i.i.d. draws from the standard
   [Gumbel distribution](https://en.wikipedia.org/wiki/Gumbel_distribution),
   whose CDF is $P(\gamma \leq z) = \exp(-\exp(-z))$.
    1. Show that $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$.
    1. Show that
       $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$.
       Hint: condition on the value of $o_k + \gamma_k$ and use the
       substitution $u = \exp(-z)$.
    1. Conclude that scaling the noise, $\gamma_i \mapsto T\gamma_i$,
       samples from $\mathrm{softmax}(\mathbf{o}/T)$.
    1. Verify your result numerically: for $\mathbf{o} = (1.0, 2.2, 0.3)$
       and $T \in \{0.25, 1, 4\}$, draw $10^5$ samples of
       $\operatorname{argmax}_i (o_i + T\gamma_i)$ and confirm that the
       label frequencies match $\mathrm{softmax}(\mathbf{o}/T)$ up to Monte
       Carlo error.

[Discussions](https://d2l.discourse.group/t/46)

## Image Classification Data <a id="sec_fashion_mnist" name="sec_fashion_mnist"></a>

To train and test softmax regression, we need an image classification benchmark that is rich enough to separate weak models from strong ones yet compact enough to train in seconds inside an interactive notebook. Classic [MNIST](https://en.wikipedia.org/wiki/MNIST_database) handwritten digits (LeCun et al., 1998) ($70{,}000$ grayscale $28 \times 28$ images across 10 digit classes) was a landmark benchmark in the 1990s, but today even trivial models clear $97\%$ accuracy and convolutional networks exceed $99\%$, leaving almost no headroom to see architectural improvements work. At the opposite extreme, ImageNet (Deng et al., 2009) ($1.2$ million color photos across $1{,}000$ categories) requires hours of GPU compute per run.

*Fashion-MNIST* (Xiao et al., 2017) hits the sweet spot: it keeps MNIST's footprint ($60{,}000$ training and $10{,}000$ test grayscale images of size $28 \times 28$ across $10$ balanced classes) while replacing digits with articles of clothing (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, and ankle boot). On Fashion-MNIST, linear softmax regression reaches roughly $83\%$ accuracy while convolutional networks climb past $90\%$. In this section, we build the `FashionMNIST(d2l.DataModule)` class that feeds our image classifiers across the next several chapters.

<a id="image-classification-dataset-the-image-classification-dataset" name="image-classification-dataset-the-image-classification-dataset"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="image-classification-dataset-image-classification-data-1" name="image-classification-dataset-image-classification-data-1"></a>

```python
import time
import torchvision
from torchvision import transforms
```

<a id="image-classification-dataset-image-classification-data-2" name="image-classification-dataset-image-classification-data-2"></a>

```python
d2l.use_svg_display()
```

### Loading the Dataset <a id="loading-the-dataset" name="loading-the-dataset"></a>

Fashion-MNIST contains $6{,}000$ training images and $1{,}000$ test images for each of its $10$ garment categories ($60{,}000$ and $10{,}000$ in total), stored as 8-bit unsigned integers in $[0, 255]$ ($0$ = dark background). Following our object-oriented design ([Section 2.4](07_chapter_linear-regression.md#sec_oo-design)), `FashionMNIST` subclasses `d2l.DataModule` and accepts `batch_size` and an optional spatial `resize` tuple (defaulting to $(28, 28)$):

`torchvision.datasets.FashionMNIST` downloads the dataset and keeps all images of a split in one `uint8` tensor. The data loader that we define below reads this tensor and converts whole minibatches at a time. The `transforms.Compose` pipeline resizes one image and scales its pixel intensities to a float32 tensor in $[0, 1]$. It applies whenever we index the dataset directly, as in `data.train[i]`, or pass `data.train` to a loader of our own.

<a id="image-classification-dataset-loading-the-dataset-1" name="image-classification-dataset-loading-the-dataset-1"></a>

```python
class FashionMNIST(d2l.DataModule):  #@save
    """The Fashion-MNIST dataset."""
    def __init__(self, batch_size=64, resize=(28, 28)):
        super().__init__()
        self.save_hyperparameters()
        trans = transforms.Compose([transforms.Resize(resize),
                                    transforms.ToTensor()])
        self.train = torchvision.datasets.FashionMNIST(
            root=self.root, train=True, transform=trans, download=True)
        self.val = torchvision.datasets.FashionMNIST(
            root=self.root, train=False, transform=trans, download=True)
```

Let us instantiate the dataset and verify the size of each split.

<a id="image-classification-dataset-loading-the-dataset-2" name="image-classification-dataset-loading-the-dataset-2"></a>

```python
data = FashionMNIST()
len(data.train), len(data.val)
```

Because Fashion-MNIST ships with only two splits, we use the $10{,}000$-image test split as our validation set during training (we analyze the statistical effect of repeated test-set evaluation in [Section 3.5](#chap_classification_generalization)). Let us also attach `text_labels` to translate integer class indices $0, \ldots, 9$ into human-readable garment names:

<a id="image-classification-dataset-loading-the-dataset-4" name="image-classification-dataset-loading-the-dataset-4"></a>

```python
@d2l.add_to_class(FashionMNIST)  #@save
def text_labels(self, indices):
    """Return text labels."""
    labels = ['T-shirt', 'trouser', 'pullover', 'dress', 'coat',
              'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [labels[int(i)] for i in indices]
```

### Reading Minibatches <a id="reading-minibatches" name="reading-minibatches"></a>

In deep learning frameworks, each image in a minibatch of size $n$ with $c$ channels ($c = 1$ for grayscale, $c = 3$ for RGB color), height $h$, and width $w$ is stored either in *channel-first* layout $(n, c, h, w)$ or *channel-last* layout $(n, h, w, c)$, depending on the framework.

PyTorch stores images in channel-first layout $(n, c, h, w)$.

Now we attach `get_dataloader(self, train)` to `FashionMNIST`, wrapping the framework's native data loader so it reshuffles the training split on every epoch and retains the final partial minibatch ($60{,}000 = 937 \times 64 + 32$) so every image is visited once per epoch:

A `batchify` helper scales each minibatch to float32 in $[0, 1]$ and resizes it as the loader reads it. One operation on a whole minibatch is much cheaper than a separate operation for each image, which is why the loader does not go through the per-image transform.

<a id="image-classification-dataset-reading-a-minibatch-1" name="image-classification-dataset-reading-a-minibatch-1"></a>

```python
@d2l.add_to_class(FashionMNIST)  #@save
def get_dataloader(self, train):
    data = self.train if train else self.val
    # Serve the 8-bit image tensor directly, not one PIL image at a time
    X = data.data.unsqueeze(1)  # Add the channel axis
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, data.targets), self.batch_size,
        shuffle=train, collate_fn=self.batchify)

@d2l.add_to_class(FashionMNIST)  #@save
def batchify(self, examples):
    """Stack examples into a minibatch, scale to [0, 1], resize if asked."""
    X, y = torch.utils.data.default_collate(examples)
    X = X.float() / 255
    if X.shape[2:] != tuple(self.resize):
        X = F.interpolate(X, size=self.resize, mode='bilinear', antialias=True)
    return X, y
```

Let us fetch one minibatch `(X, y)` from `train_dataloader()` and inspect both the single-image layout and the full minibatch tensor shapes and dtypes:

<a id="image-classification-dataset-loading-the-dataset-3" name="image-classification-dataset-loading-the-dataset-3"></a>

```python
X, y = next(iter(data.train_dataloader()))
X[0].shape  # Channel-first: (channels, height, width)
```

Stacking examples into a minibatch prepends a leading batch axis to the
images, while the labels arrive as a one-dimensional vector with one entry
per image.

<a id="image-classification-dataset-reading-a-minibatch-2" name="image-classification-dataset-reading-a-minibatch-2"></a>

```python
print(X.shape, X.dtype, y.shape, y.dtype)
```

At $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ per minibatch (and $\sim 190\textrm{ MB}$ for all $60{,}000$ float32 training images), the entire dataset fits comfortably in RAM. Still, benchmarking the data loader by itself—timing one complete pass over `train_dataloader()` with no model attached—is a vital habit, because no training epoch can run faster than its data pipeline.

<a id="image-classification-dataset-reading-a-minibatch-3" name="image-classification-dataset-reading-a-minibatch-3"></a>

```python
tic = time.time()
for X, y in data.train_dataloader():
    continue
f'{time.time() - tic:.2f} sec'
```

### Inspecting the Images <a id="inspecting-the-images" name="inspecting-the-images"></a>

Always inspect a sample of labeled images by eye before training any model: misaligned labels, inverted intensities, or a scrambled reshape will ruin training without raising a runtime error. We attach a `visualize` method to `FashionMNIST` that drops the singleton channel axis and plots a grid of grayscale images titled with their text labels:

<a id="image-classification-dataset-visualization-2" name="image-classification-dataset-visualization-2"></a>

```python
@d2l.add_to_class(FashionMNIST)  #@save
def visualize(self, batch, nrows=1, ncols=8, labels=None):
    """Show the images of a batch in grayscale, titled by their labels."""
    X, y = batch
    if labels is None:
        labels = self.text_labels(y)
    X = d2l.reshape(X, (-1, *self.resize))  # Drop the channel axis
    d2l.show_images(X, nrows, ncols, titles=labels, cmap='gray')
```

Let us display the first three validation images of every class, one column
per category, taking advantage of the fact that the validation loader always
returns images in deterministic order:

<a id="image-classification-dataset-inspecting-the-images-1" name="image-classification-dataset-inspecting-the-images-1"></a>

```python
X, y = next(iter(data.val_dataloader()))
labels = d2l.numpy(y)
idx = [int(np.flatnonzero(labels == c)[r]) for r in range(3) for c in range(10)]
titles = data.text_labels(range(10)) + [''] * 20
data.visualize([d2l.stack([X[i] for i in idx]), None], nrows=3, ncols=10,
               labels=titles)
```

Even a quick visual scan previews what our linear classifier is up against: trousers and bags have unmistakable silhouettes, sandals/sneakers/ankle boots form a distinct footwear cluster, and the four upper-body garments (T-shirt, pullover, coat, and shirt) share almost the same boxy torso outline, differing only in subtle collar, sleeve, and button details that $28 \times 28$ resolution barely resolves.

### Summary <a id="summary-2" name="summary-2"></a>

Fashion-MNIST provides $60{,}000$ training and $10{,}000$ test grayscale $28 \times 28$ images across $10$ balanced clothing categories, making it rich enough to separate linear models ($\sim 83\%$) from convolutional networks ($>90\%$) while small enough to train in seconds. Our `FashionMNIST(d2l.DataModule)` pipeline rescales raw `uint8` pixels to `float32` in $[0, 1]$, supports optional spatial resizing, and delivers reshuffled minibatches alongside integer labels in each framework's native channel layout. Benchmarking the standalone loader sets a lower bound on epoch time, and inspecting a labeled gallery catches silent shape or label mismatches before training starts.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. [code] **Class means.** Compute the mean image of each class over the
   training set, and show the ten means as a grid of images.
    1. Compute the Euclidean distance between every pair of class means and
       present the distances as a $10 \times 10$ table. Which pairs are
       closest, and which class is farthest from all others?
    1. Predict from the table which classes a linear classifier will confuse
       most often and which it will almost never confuse. Keep your
       prediction; [Section 3.3](#sec_softmax_scratch) computes the answer.
    1. Name a pair of classes that a person tells apart easily although
       their means are close, and say which pixels carry the difference.

2. [code] **Loader throughput.** The time of one pass over the training
   set depends on the minibatch size and on the size of the images that
   the loader delivers.
    1. Time one full pass of `train_dataloader` for `FashionMNIST`
       constructed with `batch_size` of 1, 16, 64, 256, and 1024, and plot
       the throughput in images per second against `batch_size`. Explain
       the shape of the curve in terms of per-batch overhead and per-image
       work.
    1. `batchify` resizes each minibatch as the loader reads it. Time one
       pass of `train_dataloader` for `FashionMNIST(resize=(s, s))` with
       $s$ = 28, 56, 112, and 224, and plot the time against the number of
       pixels per image. Which part of the time grows with the number of
       pixels, and which does not?

3. [code] **Upsampling and linear models.** ● Treat the resizing from
   $28 \times 28$ to $32 \times 32$ as a linear map
   $\mathbf{x}' = \mathbf{A}\mathbf{x}$ from the 784 original pixels to the
   1024 resized ones, where the columns of
   $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ are linearly independent.
    1. Show that softmax regression on $\mathbf{x}'$ can represent exactly
       the classifiers that softmax regression on $\mathbf{x}$ can.
    1. After [Section 3.3](#sec_softmax_scratch), train `SoftmaxRegressionScratch`
       on data from `FashionMNIST()` and from
       `FashionMNIST(resize=(32, 32))`, with `num_inputs` set to the number
       of pixels per image. Compare the validation accuracies and explain
       any difference in light of the previous part.

[Discussions](https://d2l.discourse.group/t/49)

## Softmax Regression Implementation <a id="sec_softmax_scratch" name="sec_softmax_scratch"></a>

Just as we implemented linear regression both from scratch and concisely in [Chapter 2](07_chapter_linear-regression.md#chap_regression), we now build softmax regression on Fashion-MNIST both ways. We start from raw tensors—implementing the rowwise softmax, vectorized cross-entropy loss, and `SoftmaxRegressionScratch` parameters ($\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$) alongside the reusable `Classifier(d2l.Module)` base class—train to roughly $83\%$ validation accuracy, and inspect what the linear model learned through its $10 \times 10$ confusion matrix and $28 \times 28$ weight templates. In [Concise Implementation](#sec_softmax_concise), we then replace manual tensors and probability clamping with a built-in linear layer and a shifted *log-sum-exp* cross-entropy loss computed directly from raw logits, eliminating floating-point overflow and underflow at once.

<a id="softmax-regression-scratch-softmax-regression-implementation-from-scratch" name="softmax-regression-scratch-softmax-regression-implementation-from-scratch"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Softmax <a id="the-softmax" name="the-softmax"></a>

#### Normalizing Each Row <a id="normalizing-each-row" name="normalizing-each-row"></a>

For a minibatch of $n$ examples, the logits form an $n \times q$ matrix $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ ([Minibatches](#subsec_softmax_vectorization)). Softmax normalizes each row independently:

$$\mathrm{softmax}(\mathbf{O})_{ij} = \frac{\exp(O_{ij})}{\sum_{k=1}^q \exp(O_{ik})}.$$

In code, we exponentiate `O`, sum across columns (`axis=1`) with `keepdims=True` so the row sums keep shape `(n, 1)`, and divide via broadcasting:

<a id="softmax-regression-scratch-the-softmax-2" name="softmax-regression-scratch-the-softmax-2"></a>

```python
def softmax(O):
    O_exp = d2l.exp(O)
    return O_exp / d2l.reduce_sum(O_exp, 1, keepdims=True)  # Broadcast
```

Let us sanity-check `softmax` on two rows: the cat/chicken/dog logits
$(1.0, 2.2, 0.3)$ from [Section 3.1](#sec_softmax), and a row of three identical
zeros.

<a id="softmax-regression-scratch-the-softmax-3" name="softmax-regression-scratch-the-softmax-3"></a>

```python
O = d2l.tensor([[1.0, 2.2, 0.3], [0.0, 0.0, 0.0]])
Y_hat = softmax(O)
Y_hat, d2l.reduce_sum(Y_hat, 1)
```

#### Overflow <a id="overflow" name="overflow"></a>

Why should you never deploy this three-line `softmax` formula in production? Because in 32-bit floating point (`float32`), numbers top out near $3.4 \times 10^{38}$, so $\exp(o)$ overflows to `inf` as soon as $o > 88.7$. Feed `softmax` the logits $(1000, 0, 0)$ and $\infty / \infty$ evaluates to `NaN`, even though the true probability distribution is $(1, 0, 0)$ to machine precision.

As we proved in [Section 3.1](#sec_softmax), softmax is invariant to shifting every logit in a row by the same constant. Subtracting the row maximum $o_{\max} = \max_k o_k$ before exponentiating ensures every exponent $o_j - o_{\max}$ is $\leq 0$ (and the largest is $0$), making overflow impossible. Every framework's built-in softmax applies this shift internally:

<a id="softmax-regression-scratch-the-softmax-overflow" name="softmax-regression-scratch-the-softmax-overflow"></a>

```python
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.amax(dim=1, keepdim=True)
softmax(O), softmax(O - O_max), torch.softmax(O, dim=1)
```

For our Fashion-MNIST scratch run below, pixel values lie in $[0, 1]$ and weights stay small, so `softmax` does not overflow during training; however, shifting alone still leaves very negative logits vulnerable to *underflow* ($\exp(-200) = 0.0$ in float32, turning $\log 0$ into $-\infty$). In [Concise Implementation](#sec_softmax_concise) below, we eliminate both hazards permanently by fusing softmax and the logarithm in log space.

### Loss and Accuracy <a id="loss-and-accuracy" name="loss-and-accuracy"></a>

#### Two Uses of the Logits <a id="two-uses-of-the-logits" name="two-uses-of-the-logits"></a>

While gradient descent optimizes the smooth cross-entropy loss, humans judge a classifier by its *accuracy*—the fraction of examples where the top-scoring class matches the true label $y^{(i)}$:

$$\textrm{accuracy} = \frac{1}{n} \sum_{i=1}^n \mathbf{1}\!\Big(\mathop{\mathrm{argmax}}_j o^{(i)}_j = y^{(i)}\Big).$$

<p align="right">(3.3.1)</p>

<a id="eq_accuracy" name="eq_accuracy"></a>

Both metrics flow from the exact same logit vector ([Figure: Training (top) maps logits through softmax to the smooth…](#fig_mdl-clf-loss-accuracy)), and tracking both during validation is essential: if a model becomes overconfident on a few mistakes, its validation cross-entropy loss can rise even while its validation accuracy is still climbing.

![Training (top) maps logits through softmax to the smooth cross-entropy loss; evaluation (bottom) compares $\operatorname{argmax}_j o_j$ against the label $y$ to compute discrete accuracy.](img/mdl-clf-loss-accuracy.svg)

<a id="fig_mdl-clf-loss-accuracy" name="fig_mdl-clf-loss-accuracy"></a>

#### The `Classifier` Class <a id="subsec_classifier-class" name="subsec_classifier-class"></a>

We package this dual-metric validation behavior into `Classifier(d2l.Module)`, the base class for every classification model in the book, starting with `validation_step` returning both `'loss'` and `'acc'` on each validation minibatch:

<a id="classification-the-classifier-class-1" name="classification-the-classifier-class-1"></a>

```python
class Classifier(d2l.Module):  #@save
    """The base class of classification models."""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1])
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}
```

Next, we attach `accuracy(self, Y_hat, Y, averaged=True)` to `Classifier`: it flattens `Y_hat` to one row of class scores per example, finds the predicted class index via `argmax` along `axis=1`, casts it to `Y.dtype`, and returns either the mean or per-example float32 equality mask `preds == Y`:

<a id="classification-accuracy-1" name="classification-accuracy-1"></a>

```python
@d2l.add_to_class(Classifier)  #@save
def accuracy(self, Y_hat, Y, averaged=True):
    """Compute the fraction of correct predictions."""
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    preds = d2l.astype(d2l.argmax(Y_hat, axis=1), Y.dtype)
    compare = d2l.astype(preds == d2l.reshape(Y, (-1,)), d2l.float32)
    return d2l.reduce_mean(compare) if averaged else compare
```

Finally, we install plain minibatch SGD at learning rate `self.lr` as the default `configure_optimizers` method on `d2l.Module` so every classifier inherits a working optimizer out of the box:

<a id="classification-the-classifier-class-2" name="classification-the-classifier-class-2"></a>

```python
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), lr=self.lr)
```

### The Model and the Loss <a id="the-model-and-the-loss" name="the-model-and-the-loss"></a>

#### The Parameters and Forward Pass <a id="the-parameters-and-forward-pass" name="the-parameters-and-forward-pass"></a>

Flattening each $28 \times 28$ Fashion-MNIST image yields $d = 784$ input features for $q = 10$ classes, so `SoftmaxRegressionScratch` allocates $\mathbf{W} \in \mathbb{R}^{784 \times 10}$ (initialized from $\mathcal{N}(0, 0.01^2)$) and $\mathbf{b} \in \mathbb{R}^{10}$ (initialized to $0$), totaling $7{,}850$ parameters. Notice a quick sanity check: near-zero initial weights produce near-zero logits, so the untrained model starts close to a uniform prediction ($\hat{y}_j \approx 0.1$) with initial cross-entropy loss near $-\log(0.1) = \log 10 \approx 2.30$:

<a id="softmax-regression-scratch-the-model-1" name="softmax-regression-scratch-the-model-1"></a>

```python
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = nn.Parameter(d2l.normal(0, std, (num_inputs, num_outputs)))
        self.b = nn.Parameter(d2l.zeros(num_outputs))
```

In `forward(self, X)`, we flatten each image in the minibatch into a row vector of length `self.num_inputs` ($784$) via `d2l.reshape(X, (-1, self.num_inputs))` and map the affine logits $\mathbf{X}\mathbf{W} + \mathbf{b}$ through `softmax`:

<a id="softmax-regression-scratch-the-model-2" name="softmax-regression-scratch-the-model-2"></a>

```python
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return softmax(d2l.matmul(X, self.W) + self.b)
```

#### The Cross-Entropy Loss <a id="the-cross-entropy-loss" name="the-cross-entropy-loss"></a>

Recall from [The Cross-Entropy Loss](#subsec_softmax-regression-loss-func) that $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$. Instead of materializing one-hot matrices and taking inner products, we pluck out the true-class probability $\hat{y}^{(i)}_{y^{(i)}}$ for every row $i$ in one vectorized indexing step:

<a id="softmax-regression-scratch-the-cross-entropy-loss-1" name="softmax-regression-scratch-the-cross-entropy-loss-1"></a>

```python
y = d2l.tensor([0, 2])
y_hat = d2l.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y_hat[[0, 1], y]
```

That extracts 0.1 for the first example and 0.5 for the second. Wrapping
this in `cross_entropy`, we average the negative logarithms across the
minibatch. Notice the one defensive clamp to $10^{-12}$ before taking the
logarithm: it stops an underflowed zero probability from turning into
$-\infty$, capping the per-example loss at $27.6$, though clamping also
zeroes out the gradient whenever it triggers. Later in this section
([Concise Implementation](#sec_softmax_concise)), we replace this stopgap with a fused loss computed directly
from logits.

<a id="softmax-regression-scratch-the-cross-entropy-loss-2" name="softmax-regression-scratch-the-cross-entropy-loss-2"></a>

```python
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = y_hat[list(range(len(y_hat))), y].clamp(min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

That yields the mean of $-\log 0.1 \approx 2.30$ and $-\log 0.5 \approx 0.69$,
or roughly 1.50. Let us attach it as the model's `loss` method:

<a id="softmax-regression-scratch-the-cross-entropy-loss-3" name="softmax-regression-scratch-the-cross-entropy-loss-3"></a>

```python
@d2l.add_to_class(SoftmaxRegressionScratch)
def loss(self, y_hat, y):
    return cross_entropy(y_hat, y)
```

### Training and Evaluation <a id="training-and-evaluation" name="training-and-evaluation"></a>

#### The Training Run <a id="the-training-run" name="the-training-run"></a>

Let us train `SoftmaxRegressionScratch` on Fashion-MNIST for $10$ epochs with minibatch size $256$ and learning rate $\eta = 0.1$:

<a id="softmax-regression-scratch-training" name="softmax-regression-scratch-training"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegressionScratch(num_inputs=784, num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```

To score a trained model on an entire dataset split whenever we want, we attach an `evaluate(self, model, data, train=False)` helper to `d2l.Trainer` that binds `self.val_dataloader` to either the validation or training loader and runs `self.validate()`:

<a id="softmax-regression-scratch-the-training-run-1" name="softmax-regression-scratch-the-training-run-1"></a>

```python
@d2l.add_to_class(d2l.Trainer)  #@save
def evaluate(self, model, data, train=False):
    """Metrics of `model` on the validation data of `data` (on its training
    data if `train`), averaged over examples."""
    self.train_dataloader = None
    self.val_dataloader = (data.train_dataloader() if train
                           else data.val_dataloader())
    self.prepare_model(model)
    return self.validate()
```

Averaged across all 10,000 validation images, these metrics match the final
points recorded in `trainer.history['val_loss'][-1]` and
`trainer.history['val_acc'][-1]`.

<a id="softmax-regression-scratch-prediction-accuracy" name="softmax-regression-scratch-prediction-accuracy"></a>

```python
trainer.evaluate(model, data)
```

Our classifier gets roughly $83\%$ of the validation images right; passing `train=True` evaluates the exact same weights across all $60{,}000$ training images:

<a id="softmax-regression-scratch-the-training-run-2" name="softmax-regression-scratch-the-training-run-2"></a>

```python
trainer.evaluate(model, data, train=True)
```

After 10 epochs, validation accuracy settles near $83\%$ (varying by $\pm 1\%$ across random seeds) and training accuracy sits near $84\%$. That tiny $1\%$ generalization gap reflects the restricted capacity of a linear classifier: $7{,}850$ parameters cannot memorize $60{,}000$ images ([Section 3.5](#chap_classification_generalization)).

#### Misclassified Images <a id="misclassified-images" name="misclassified-images"></a>

To see *how* the model errs, let us pull the first validation minibatch of $256$ images and count the mistakes:

<a id="softmax-regression-scratch-prediction-1" name="softmax-regression-scratch-prediction-1"></a>

```python
X, y = next(iter(data.val_dataloader()))
preds = d2l.astype(d2l.argmax(model(X), axis=1), y.dtype)
wrong = preds != y
print(f'{int(d2l.reduce_sum(d2l.astype(wrong, d2l.int32)))} of {len(y)} wrong')
```

Let us display the first eight misclassified images, showing the true label
above the model's prediction (`true → pred`):

<a id="softmax-regression-scratch-prediction-2" name="softmax-regression-scratch-prediction-2"></a>

```python
labels = [f'{true}\n→ {pred}' for true, pred in zip(
    data.text_labels(y[wrong]), data.text_labels(preds[wrong]))]
data.visualize([X[wrong], y[wrong]], labels=labels)
```

#### The Confusion Matrix <a id="the-confusion-matrix" name="the-confusion-matrix"></a>

To summarize the error pattern across all $10{,}000$ validation images, we tally the $10 \times 10$ *confusion matrix* $\mathbf{N} \in \mathbb{R}^{q \times q}$, where rows index the predicted class $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$ and columns index the true class $y^{(m)}$:

$$N_{ij} = \sum_{m=1}^n \mathbf{1}\big(\hat{c}^{(m)} = i\big)\, \mathbf{1}\big(y^{(m)} = j\big).$$

<p align="right">(3.3.2)</p>

<a id="eq_confusion-matrix" name="eq_confusion-matrix"></a>

(Placing true classes in the columns and predicted classes in the rows makes column-normalized conditional probabilities multiply cleanly as $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$ when we study label shift in [Section 3.6](#sec_environment-and-distribution-shift).) Using one-hot matrices $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ for a minibatch's predicted and true classes, the product $\mathbf{P}^\top\mathbf{Y}$ accumulates all $100$ counts in a single matrix multiplication per minibatch:

<a id="softmax-regression-scratch-the-confusion-matrix-1" name="softmax-regression-scratch-the-confusion-matrix-1"></a>

```python
def one_hot(y, q):
    """Rows of the q x q identity matrix, one per class index in y."""
    return d2l.astype(d2l.reshape(y, (-1, 1)) == d2l.arange(q, dtype=y.dtype),
                      d2l.float32)

N = d2l.zeros((10, 10))
for X, y in data.val_dataloader():
    P = one_hot(d2l.argmax(model(X), axis=1), 10)
    N += d2l.matmul(d2l.transpose(P), one_hot(y, 10))
int(d2l.reduce_sum(N))
```

All 10,000 validation images are accounted for. Because raw counts depend
on class frequency, we normalize each column of $\mathbf{N}$ by its sum to
obtain $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$, an empirical estimate of the
conditional probability $P(\hat{c} = i \mid y = j)$. Each column shows
where examples of true class $j$ land, while the diagonal gives per-class
recognition rates. Let us render $\mathbf{C}$ as a heatmap via
`d2l.show_heatmaps`.

<a id="softmax-regression-scratch-prediction-confusion" name="softmax-regression-scratch-prediction-confusion"></a>

```python
C = N / d2l.reduce_sum(N, 0, keepdims=True)  # Each column sums to 1
names = data.text_labels(range(10))
d2l.show_heatmaps(d2l.reshape(C, (1, 1, 10, 10)), xlabel='true class',
                  ylabel='predicted class', figsize=(4, 4), cmap='Blues',
                  xticklabels=names, yticklabels=names)
```

Let us also print the five largest off-diagonal entries to spotlight the
most frequent confusions:

<a id="softmax-regression-scratch-the-confusion-matrix-2" name="softmax-regression-scratch-the-confusion-matrix-2"></a>

```python
mistakes = d2l.numpy(N) * (1 - np.eye(10))  # Zero the diagonal
for k in np.argsort(mistakes, axis=None)[::-1][:5]:
    i, j = divmod(int(k), 10)
    print(f'{names[j]} taken for {names[i]}: {int(mistakes[i, j])}')
```

The confusion matrix confirms what our visual inspection in [Section 3.2](#sec_fashion_mnist) predicted: trousers, bags, and footwear are recognized $\sim 90\%$ of the time or better, whereas the five largest off-diagonal confusions all occur among the four look-alike upper-body tops (T-shirt, pullover, coat, and shirt)—with shirts recognized only about half the time or less because their silhouette sits right in the middle of the other three.

#### The Learned Templates <a id="the-learned-templates" name="the-learned-templates"></a>

Because each logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ is an inner product between the flattened image $\mathbf{x}$ and column $j$ of $\mathbf{W}$, reshaping each 784-element column $\mathbf{w}_j$ back to $28 \times 28$ lets us view the entire classifier as ten visual *templates* (red = positive weights, blue = negative weights):

<a id="softmax-regression-scratch-what-the-model-learned" name="softmax-regression-scratch-what-the-model-learned"></a>

```python
W = d2l.numpy(model.W)
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```

Each template is a recognizable ghostly silhouette of its garment—notice the blue negative channel between the trouser legs that penalizes dresses, and the similar torso shapes of the four tops that differ mainly around the collar and sleeves. Because a linear layer can only take a single fixed global dot product per class, subtle local features like collars or buttons cannot overcome overall silhouette overlap; breaking past $\sim 83\%$ requires nonlinear hidden layers ([Chapter 4](09_chapter_multilayer-perceptrons.md#chap_perceptrons)) and spatial convolutions ([Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn)).

### Concise Implementation <a id="sec_softmax_concise" name="sec_softmax_concise"></a>

Now let us see how deep learning frameworks simplify softmax regression while permanently curing the overflow and underflow hazards of our naive `softmax` and clamped `cross_entropy`.

#### Defining the Model <a id="defining-the-model" name="defining-the-model"></a>

In `SoftmaxRegression(d2l.Classifier)`, a flattening step and a single built-in fully connected layer with $10$ outputs compute the logits $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ (initialized with $\mathcal{N}(0, 0.01^2)$ weights and zero biases to match our scratch baseline). Crucially, **`forward` returns the raw logits $\mathbf{O}$ directly, without applying softmax**:

<a id="softmax-regression-concise-defining-the-model" name="softmax-regression-concise-defining-the-model"></a>

```python
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        # The Trainer calls this after the lazy layer has learned its shape
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)

    def forward(self, X):
        return self.net(X)
```

#### A Stable Cross-Entropy Loss <a id="subsec_softmax-implementation-revisited" name="subsec_softmax-implementation-revisited"></a>

Why does `SoftmaxRegression.forward` stop at the logits instead of returning probabilities? Recall the twin floating-point hazards of computing $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$ first and $-\log \hat{y}_y$ second in `float32`:

1. **Overflow:** $\exp(o)$ overflows to `inf` for $o > 88.7$. Subtracting $o_{\max} = \max_k o_k$ from every logit fixes overflow because every shifted exponent $o_k - o_{\max}$ is $\leq 0$.
2. **Underflow:** Even after shifting by $o_{\max}$, any class whose logit sits more than $104$ below $o_{\max}$ (such as the second class, label 1 in code, in $\mathbf{o} = (0, -200, 0)$) has $\exp(o_y - o_{\max})$ underflow to exact `0.0` in float32. Taking $\log(0.0)$ then produces `-inf` (or, with our scratch `1e-12` clamp, caps the loss at $27.6$ and **zeroes out the gradient**, leaving the model unable to learn from a confident blunder).

We avoid both overflow and underflow by *never materializing intermediate probabilities at all*. Combining the logarithm and the shifted softmax algebraically via the *LogSumExp trick* turns the division into a subtraction:

$$l(y, \mathbf{o}) = \log \sum_{k=1}^q \exp(o_k) - o_y = o_{\max} + \log \sum_{k=1}^q \exp(o_k - o_{\max}) - o_y.$$

<p align="right">(3.3.3)</p>

<a id="eq_softmax-concise-lse-loss" name="eq_softmax-concise-lse-loss"></a>

Because every shifted exponent $o_k - o_{\max}$ is $\leq 0$ and at least one equals $0$, the sum inside the logarithm lies in $[1, q]$, and its logarithm in $[0, \log q]$. Neither overflow nor $\log 0$ can occur, and automatic differentiation yields the finite gradient $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$.

Every framework provides this fused log-sum-exp cross-entropy. We install it once on `d2l.Classifier.loss` so every classifier in the rest of the book inherits it:

<a id="softmax-regression-concise-softmax-revisited" name="softmax-regression-concise-softmax-revisited"></a>

```python
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    return F.cross_entropy(
        Y_hat, Y, reduction='mean' if averaged else 'none')
```

Testing `SoftmaxRegression.loss` on the extreme logits `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` with true labels `y = [0, 1]` confirms that the fused LogSumExp implementation returns the exact per-example losses `[0., 1000.]` without overflow or underflow:

<a id="softmax-regression-concise-the-framework-loss" name="softmax-regression-concise-the-framework-loss"></a>

```python
O = d2l.tensor([[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])
y = d2l.tensor([0, 1])
SoftmaxRegression(num_outputs=3, lr=0.1).loss(O, y, averaged=False)
```

(Watch out for one classic pitfall: because `Classifier.loss` expects raw logits and applies log-softmax internally, accidentally placing a softmax at the end of `forward` applies softmax *twice*, trapping the training loss above a positive floor; see Exercise [Double softmax](#ex_softmax-double-softmax) below.)

#### Training <a id="training" name="training"></a>

Training `SoftmaxRegression` with `d2l.Trainer` takes four lines and reproduces our $\sim 83\%$ validation accuracy with rock-solid numerical stability:

<a id="softmax-regression-concise-training" name="softmax-regression-concise-training"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```

### Summary <a id="summary-3" name="summary-3"></a>

Implementing softmax regression from scratch introduces the reusable `Classifier` base class, which pairs smooth cross-entropy optimization during training with discrete $\operatorname{argmax}$ accuracy during validation, reaching roughly $83\%$ validation accuracy on Fashion-MNIST in ten epochs. Accumulating one-hot products $\mathbf{P}^\top\mathbf{Y}$ builds the $10 \times 10$ confusion matrix and reveals that linear errors concentrate among the four upper-body garments whose learned $28 \times 28$ weight templates overlap strongly. Because computing `softmax` and `log` separately overflows for large positive logits and underflows to $\log 0$ for large negative logits, our concise implementation returns raw logits from `forward` and evaluates the shifted log-sum-exp cross-entropy $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$, guaranteeing finite values and intact gradients across all logit magnitudes.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. [code] **Cross-entropy from one-hot labels.** The `cross_entropy` of this
   section selects the correct-class probability by indexing. Implement an
   alternative that follows the definition $-\sum_j y_j \log \hat{y}_j$
   literally, by converting `y` to a one-hot matrix and taking row-wise
   inner products.
    1. Use it as the `loss` of `SoftmaxRegressionScratch` and confirm that
       training is unchanged.
    1. Time both versions on random probability matrices with $256$ rows
       and $q \in \{10, 10^3, 10^5\}$ columns, and state how the memory
       that each version allocates grows with $q$.
    1. Describe a setting in which the inner-product form applies but the
       indexing form does not.

1. **Large vocabularies.** Suppose that softmax regression predicts the
   next word from a feature vector of dimension $d = 1024$. The vocabulary
   has $V = 10^6$ words, and each minibatch holds $n = 256$ examples.
   List the operations of `forward` and `cross_entropy` whose cost grows
   with $V$. Compute the multiply-adds of the matrix product, the float32
   memory of `W`, and the float32 memory of the $n \times V$ matrix of
   probabilities, and compare each number with the Fashion-MNIST model of
   this section.

1. [code] **Templates and class means.** The templates are what minibatch
   SGD made of the pixels it saw.
    1. Train `SoftmaxRegressionScratch` again with `std=0`, so that every
       weight starts at 0 and every class starts with the same logit.
       Explain why training works all the same, and compare the accuracy
       and the templates with those of the text.
    1. Show that after one SGD step from zero weights, column $j$ of
       $\mathbf{W}$ is proportional to
       $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$ over
       the first minibatch: the sum of the images of class $j$ minus a
       tenth of the sum of all images.
    1. Compute the mean image of each class over the training set and
       compare it with the trained template of that class, by eye and by
       the correlation of their pixels. Where do they agree, and where does
       a template depart from the mean? Explain why a template that merely
       copied the class mean would confuse the tops even more.

1. <a id="ex_softmax-double-softmax" name="ex_softmax-double-softmax"></a>[code] **Double softmax.** The `loss` of this section expects logits.
   Suppose that a model's `forward` mistakenly ends with a softmax. The
   loss then receives a probability vector $\mathbf{p}$ in place of the
   logits and evaluates $-\log \mathrm{softmax}(\mathbf{p})_y$.
    1. Find the smallest value this loss can take over all probability
       vectors $\mathbf{p}$ and labels $y$, as a function of the number of
       classes $q$. Evaluate it for $q = 10$.
    1. Use the from-scratch `softmax` defined earlier in this section,
       which is not part of the `d2l` package. Subclass
       `SoftmaxRegression` so that `forward` applies this `softmax` to the
       logits. Train it with `lr=0.1`, `d2l.FashionMNIST(batch_size=256)`,
       and `d2l.Trainer(max_epochs=10)`. Compare its training loss and
       validation accuracy with those of `SoftmaxRegression`, and relate
       the final training loss to the value from the previous step.

1. [code] **Stable softplus.** For two classes with logits $(x, 0)$, the
   first term of the loss is $\log(1 + e^x)$, the *softplus* of $x$.
    1. Plot $\log(1 + e^x)$ and $\max(x, 0)$ on $[-5, 5]$. Show that the
       first exceeds the second by at most $\log 2$, at $x = 0$, and
       explain in one sentence why log-sum-exp is called a smooth maximum.
    1. Show that $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$.
    1. In single precision, evaluate the naive expression
       `log(1 + exp(x))`, the rewritten expression, and the rewritten
       expression with `log1p` in place of `log(1 + ...)`, for
       $x \in \{-100, -20, -5, 0, 5, 20, 100\}$. Compare each value with a
       double-precision reference, and report where each version
       overflows and where it loses all relative accuracy.
    1. Compute the derivative of the naive expression at $x = -20$ by
       automatic differentiation. Explain why it is accurate although the
       value of the expression is not, and what this implies for training
       and for reporting the loss of confidently classified examples.

1. [code] **The gradient survives.** For the logits $(0, -200, 0)$ with true label 1, the shifted softmax probability of class 1 underflows to $0$ in float32, so the clamped scratch loss `cross_entropy(softmax(O - O_max), y)` hits its `1e-12` floor and has zero gradient with respect to the logits. Pass the same logits and label to the fused `loss` of `SoftmaxRegression` and compute the gradient with respect to the logits by automatic differentiation. Compare it with $\hat{\mathbf{y}} - \mathbf{y}$ from [Section 3.1](#sec_softmax), and explain why the fused loss moves the logit of class 1 while the clamped scratch loss does not.

1. **Number formats.** Half-precision formats store a number in 16 bits:
   FP16 has 5 exponent bits and 10 mantissa bits, BFLOAT16 has 8 and 7, and
   FP32 has 8 and 23. Determine for each format the largest logit $o$ for
   which $\exp(o)$ does not overflow. Then explain why a network whose
   logits reach 20 can be trained in BFLOAT16 but not in FP16 unless its
   softmax is computed in FP32. Finally, consider the shifted sum of
   [Eq. 3.3.3](#eq_softmax-concise-lse-loss) for $q = 10^5$ classes, each term
   at most 1, accumulated in FP16: what goes wrong once the running sum
   exceeds 2,048, and what does the 10-bit mantissa have to do with it?

[Discussions](https://d2l.discourse.group/t/53)

## Measuring Classifiers <a id="sec_classification" name="sec_classification"></a>

Our Fashion-MNIST softmax regression model classifies roughly $83\%$ of validation images correctly. Does higher accuracy always mean a better classifier? Only when every class is equally important and every type of error carries the exact same cost. In real deployments, three everyday conditions break that symmetry:

1. **Class imbalance:** When the positive class of interest is rare (say, $1\%$ of patients have a disease or $0.1\%$ of transactions are fraudulent), a useless classifier that always predicts the majority class scores $99\%$ or $99.9\%$ accuracy while catching zero positives.
2. **Asymmetric error costs:** Missing a life-threatening illness (a false negative) is vastly costlier than ordering a follow-up test (a false positive).
3. **Probability-driven decisions:** Downstream decision rules act directly on the numerical predicted probabilities $\hat{\mathbf{y}}$, which are trustworthy only if the classifier is *calibrated*.

In this section, we develop the metrics and diagnostics for all three: *precision* and *recall*, *cost-sensitive decision thresholds*, *reliability diagrams* and *expected calibration error* (ECE), and post-hoc *temperature scaling*.

<a id="classification-the-base-classification-model" name="classification-the-base-classification-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Limits of Accuracy <a id="subsec_beyond-accuracy" name="subsec_beyond-accuracy"></a>

#### Class Imbalance <a id="class-imbalance" name="class-imbalance"></a>

Suppose we screen $100{,}000$ people for a disease with $1\%$ prevalence ($1{,}000$ sick and $99{,}000$ healthy). A trivial rule that ignores every test result and always predicts *healthy* achieves $99\%$ accuracy while detecting not a single sick patient. Now compare it against a real screening test that detects $90\%$ of sick patients while falsely flagging $5\%$ of healthy ones:

| | sick (positive) | healthy (negative) |
|:--|--:|--:|
| **predicted sick** | $900$ (TP) | $4{,}950$ (FP) |
| **predicted healthy** | $100$ (FN) | $94{,}050$ (TN) |

In this $2 \times 2$ binary confusion matrix, the four cells are *true positives* ($\textrm{TP} = 900$), *false positives* ($\textrm{FP} = 4{,}950$), *false negatives* ($\textrm{FN} = 100$), and *true negatives* ($\textrm{TN} = 94{,}050$). Summing the diagonal gives $94{,}950 / 100{,}000 = 95\%$ accuracy, so raw accuracy ranks the useless "always-healthy" rule ($99\%$) ahead of a lifesaving test ($95\%$).

To evaluate performance on the positive class specifically, we pair two ratios: *recall* (or *sensitivity* / *true-positive rate*), the fraction of true positives caught, and *precision* (or *positive predictive value*), the fraction of positive flags that are truly positive:

$$\textrm{recall} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FN}}, \qquad \textrm{precision} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FP}}.$$

Reading down the first column gives $\textrm{recall} = 900 / 1{,}000 = 0.90$ (versus $0$ for "always healthy"). Reading across the first row gives $\textrm{precision} = 900 / 5{,}850 \approx 0.15$: only $15\%$ of flagged people are actually sick, because $5\%$ false alarms from the huge healthy majority ($4{,}950$) outnumber the $900$ true positives (the Bayes' theorem effect from [Example: Diagnostic Testing](06_chapter_preliminaries.md#subsec_probability_hiv_app)). In two-stage clinical screening, $90\%$ recall with $15\%$ precision is ideal: the cheap first test catches almost every sick patient and sends only the $5{,}850$ flagged patients to a definitive follow-up test.

Let us hold our test's intrinsic recall ($0.90$) and false-alarm rate ($0.05$) fixed while sweeping the disease prevalence across $\{0.1\%, 1\%, 10\%, 50\%\}$:

<a id="classification-beyond-accuracy" name="classification-beyond-accuracy"></a>

```python
recall, false_alarms = 0.9, 0.05  # Properties of the test
for prevalence in [0.001, 0.01, 0.1, 0.5]:
    tp, fp = recall * prevalence, false_alarms * (1 - prevalence)
    accuracy = tp + (1 - false_alarms) * (1 - prevalence)
    print(f'{prevalence:5.1%} sick: accuracy {accuracy:.3f}, '
          f'recall {recall:.2f}, precision {tp / (tp + fp):.3f}')
```

Notice what changes and what stays fixed: recall and false-alarm rate are properties of the *classifier alone*, whereas precision depends heavily on the *population prevalence*.

#### Asymmetric Costs <a id="asymmetric-costs" name="asymmetric-costs"></a>

Suppose missing a sick patient costs $\kappa_{\textrm{FN}} = 100$ whereas a false alarm costs $\kappa_{\textrm{FP}} = 1$ (and correct calls cost $0$). Weighted by these penalties, the "always-healthy" rule incurs an expected cost of $100 \times 1{,}000 / 100{,}000 = 1.00$ per person, whereas our screening test costs $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$ per person, nearly seven times lower.

More generally, if a classifier estimates probability $p = P(\textrm{sick} \mid \mathbf{x})$ for an individual, predicting *healthy* has expected cost $p\,\kappa_{\textrm{FN}}$ and predicting *sick* has expected cost $(1 - p)\,\kappa_{\textrm{FP}}$. Predicting *sick* minimizes expected cost whenever

$$p \, \kappa_\textrm{FN} > (1 - p)\, \kappa_\textrm{FP}, \quad \textrm{that is,} \quad p > \frac{\kappa_\textrm{FP}}{\kappa_\textrm{FP} + \kappa_\textrm{FN}}.$$

<p align="right">(3.4.1)</p>

<a id="eq_cost-threshold" name="eq_cost-threshold"></a>

Equal costs ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$) recover the familiar $1/2$ threshold (argmax classification). With $\kappa_{\textrm{FN}} = 100$ and $\kappa_{\textrm{FP}} = 1$, however, the optimal threshold drops to $1/101 \approx 0.01$: even a $2\%$ predicted risk warrants flagging the patient. Lowering the threshold raises recall at the expense of precision (when costs are unspecified, practitioners often summarize the trade-off via the harmonic mean of precision and recall, the *F1 score* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$, or sweep all thresholds via ROC and precision--recall curves; see Exercises [ROC curves](#ex_classification-roc-curves) and [Exercise: AUC as ranking probability](#ex_classification-auc-ranking-probability)).

### Calibration <a id="calibration" name="calibration"></a>

#### Reliability Diagrams <a id="reliability-diagrams" name="reliability-diagrams"></a>

Cost-sensitive decision rules like [Eq. 3.4.1](#eq_cost-threshold) act directly on the numerical value of $p$, which means they rely on the classifier being *calibrated*: among all examples where the classifier predicts confidence $\hat{p} \approx 0.80$, roughly $80\%$ should actually be correct.

In a $q$-class problem, we check top-class calibration by recording each validation prediction's *confidence* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ and correctness indicator $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$, partitioning the examples into confidence bins $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$, and comparing each bin's mean confidence $\bar{p}_b$ against its empirical accuracy $a_b$. Plotting $a_b$ against $\bar{p}_b$ gives a *reliability diagram* (where a perfectly calibrated model lies along the diagonal $a_b = \bar{p}_b$), and their sample-weighted average gap defines the *expected calibration error* (ECE):

$$\textrm{ECE} = \sum_b \frac{n_b}{n} \left| a_b - \bar{p}_b \right|.$$

Let us train our concise `SoftmaxRegression` model on Fashion-MNIST, collect its validation logits `O` and labels `y`, and compute its per-bin reliability statistics, ECE, and reliability diagram:

<a id="classification-calibration-1" name="classification-calibration-1"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
print(f'validation accuracy {(O.argmax(axis=1) == y).mean():.3f}')
```

To compute each prediction's confidence, we apply the numerically shifted
softmax ([Section 3.3](#sec_softmax_scratch)) to the logits in NumPy and take the
maximum probability per row.

<a id="classification-calibration-2" name="classification-calibration-2"></a>

```python
def softmax(O):
    """Row-wise softmax of a NumPy array of logits."""
    E = np.exp(O - O.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

conf = softmax(O).max(axis=1)  # Confidence of each prediction
correct = (O.argmax(axis=1) == y).astype(float)
```

Next, `reliability(conf, correct, num_bins=10)` groups the validation predictions into ten equal-width confidence bins via `np.bincount`, returning the per-bin sample counts `n`, mean confidences `mean_conf`, empirical accuracies `acc`, and sample-weighted `ece`:

<a id="softmax-regression-concise-calibration-2" name="softmax-regression-concise-calibration-2"></a>

```python
def reliability(conf, correct, num_bins=10):
    """Count, mean confidence, and accuracy per confidence bin; the ECE."""
    bins = np.minimum((conf * num_bins).astype(int), num_bins - 1)
    n = np.bincount(bins, minlength=num_bins)
    mean_conf = np.bincount(bins, conf, num_bins) / np.maximum(n, 1)
    acc = np.bincount(bins, correct, num_bins) / np.maximum(n, 1)
    return n, mean_conf, acc, np.sum(n * np.abs(acc - mean_conf)) / len(conf)

n, mean_conf, acc, ece = reliability(conf, correct)
for b in np.flatnonzero(n):
    print(f'confidence {b / 10:.1f} to {(b + 1) / 10:.1f}: {n[b]:4d} '
          f'predictions, mean {mean_conf[b]:.3f}, accuracy {acc[b]:.3f}')
print(f'ECE: {ece:.3f}')
```

Filtering to well-populated bins with at least $100$ predictions (`used = n >= 100`) so noisy small-sample ratios do not distort the curve, we plot `acc[used]` against `mean_conf[used]` alongside the ideal $y = x$ diagonal:

<a id="softmax-regression-concise-calibration-3" name="softmax-regression-concise-calibration-3"></a>

```python
used = n >= 100  # Fewer predictions give too noisy an accuracy
d2l.plot([mean_conf[used], [0, 1]], [acc[used], [0, 1]], 'mean confidence',
         'accuracy', legend=['softmax regression', 'calibrated'],
         fmts=('o-', 'k:'), figsize=(3.5, 3.5))
```

Across all well-populated bins ($n_b \geq 100$), empirical accuracy tracks mean confidence within eight percentage points, sitting slightly *above* the diagonal (average confidence $\sim 81\%$ vs. accuracy $\sim 83\%$, for an ECE below $0.03$). Unlike deep overparameterized networks, which frequently become severely overconfident, shallow softmax regression on Fashion-MNIST is already well calibrated (slightly underconfident).

#### Temperature Scaling <a id="temperature-scaling" name="temperature-scaling"></a>

When a reliability diagram reveals miscalibration, *temperature scaling* (Guo et al., 2017) offers a one-parameter post-hoc fix: hold the trained weights fixed, divide the logits by a scalar temperature $T > 0$ ([Section 3.1](#sec_softmax)), and fit $T$ to minimize cross-entropy on a held-out validation split. Because dividing by $T > 0$ preserves logit ordering, temperature scaling never alters a single class prediction or changes accuracy; it only rescales confidence ($T > 1$ damps overconfidence; $T < 1$ sharpens underconfidence). Let us fit $T$ on the first half of our Fashion-MNIST validation set and check the ECE on the second half:

<a id="classification-temperature-scaling" name="classification-temperature-scaling"></a>

```python
def nll(O, y, T):
    """Mean cross-entropy of softmax(O / T), computed from the logits."""
    Z = O / T
    m = Z.max(axis=1)
    lse = m + np.log(np.exp(Z - m[:, None]).sum(axis=1))
    return np.mean(lse - Z[np.arange(len(y)), y])

half = len(y) // 2
Ts = np.linspace(0.5, 2, 151)
T = Ts[np.argmin([nll(O[:half], y[:half], t) for t in Ts])]
ece = lambda Z: reliability(softmax(Z).max(axis=1), correct[half:])[3]
print(f'T = {T:.2f}; ECE on the second half: {ece(O[half:]):.3f} before, '
      f'{ece(O[half:] / T):.3f} after scaling')
```

Consistent with our slightly underconfident reliability curve, the fitted temperature sits just below $1$ ($T \approx 0.9$), leaving the already tiny ECE essentially unchanged.

### Summary <a id="summary-4" name="summary-4"></a>

Raw accuracy is an adequate figure of merit only when classes are balanced and all errors cost the same. When positive examples are rare, true negatives dominate overall accuracy, so we separate positive detection into *recall* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$, an intrinsic property of the classifier) and *precision* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$, which scales with population prevalence via Bayes' theorem). When false negatives and false positives carry unequal costs $\kappa_{\textrm{FN}}$ and $\kappa_{\textrm{FP}}$, expected cost is minimized by predicting positive whenever $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$, a rule that relies on the predicted probabilities being calibrated. Reliability diagrams and expected calibration error audit that agreement, and fitting a single post-hoc temperature $T > 0$ on held-out data rescales confidence without changing accuracy.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. **Optimal decisions and rejection.** In a multiclass problem, let
   $\kappa_{ij}$ be the cost of predicting class $i$ when the true class is
   $j$, and let $p(j \mid x)$ be the probability of class $j$ given the
   input $x$.
    1. Write the expected cost of predicting $i$ in terms of the costs and
       $p(j \mid x)$, and state the rule that selects the optimal $i$.
       Check that it reduces to [Eq. 3.4.1](#eq_cost-threshold) for two classes.
    1. Let a correct guess cost $0$ and a wrong guess cost $\lambda_s$,
       and allow the classifier to *abstain* instead of guessing, at a
       fixed cost $\lambda_r < \lambda_s$. Derive the threshold on the
       top-class probability above which guessing beats abstaining.
    1. In medical diagnosis, deferring to a specialist is cheap relative to
       a misdiagnosis, say $\lambda_r/\lambda_s = 0.05$. Compute the
       threshold and state what the classifier should do with a prediction
       at $0.9$ confidence. Then describe a case in which reporting the
       full distribution $p(y \mid x)$ serves the physician better than
       either guessing or abstaining.

    *Adapted from Kevin Murphy,
    [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html),
    Exercise 5.1.*

1. **Class-weighted loss.** In the screening example of
   [The Limits of Accuracy](#subsec_beyond-accuracy), missing a sick patient costs much
   more than a false alarm. Give each class $j$ a weight $w_j > 0$ and
   train $f$ on the class-weighted average loss

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   where $l$ is the cross-entropy loss and $y^{(i)}$ is the class of
   example $i$, so that every example of class $j$ counts $w_j$ times.
    1. Let the training examples be drawn with class prior $p(y)$ and
       class-conditional densities $p(\mathbf{x} \mid y)$. Show that the
       expected class-weighted loss is proportional to the expected
       unweighted loss under the distribution with the same
       class-conditionals and class prior proportional to $w_y\, p(y)$.
       Name the change to the training data, rather than to the loss,
       that has the same effect.
    1. Fix an input $\mathbf{x}$ with class probabilities
       $p(j \mid \mathbf{x})$, and suppose the model can output any
       distribution $\hat{\mathbf{y}}$. Show that the expected weighted loss
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       is minimized by $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$.
    1. For the two classes healthy and sick, find the threshold on
       $p(\textrm{sick} \mid \mathbf{x})$ above which the $\arg\max$ of
       this $\hat{\mathbf{y}}$ is sick, and choose the weights so that the
       threshold equals that of [Eq. 3.4.1](#eq_cost-threshold). Explain why
       choosing $w_\textrm{sick} > w_\textrm{healthy}$ raises recall, and
       what it does to the number of false positives.
1. **Calibration and usefulness.** A ten-class problem has the same number
   of examples in every class.
    1. A classifier ignores its input and outputs the probability $0.1$ for
       every class, breaking ties at random. Show that it is calibrated,
       and compute its accuracy.
    1. Another classifier is right on 95% of the examples and always
       reports confidence $1$. Draw its reliability diagram and compute its
       expected calibration error.
    1. Explain why calibration and accuracy measure different things, and
       why neither can replace the other when a decision uses the
       threshold [Eq. 3.4.1](#eq_cost-threshold).
1. <a id="ex_classification-roc-curves" name="ex_classification-roc-curves"></a>[code] **ROC curves.** A binary classifier that outputs a score
   $s \in (0, 1)$ for the positive class can be thresholded at any
   $\tau \in [0, 1]$, not just $\frac{1}{2}$: predict positive whenever
   $s > \tau$. The *receiver operating characteristic* (ROC) curve plots
   the true-positive rate (recall) against the false-positive rate
   $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ as $\tau$ sweeps from $1$ down
   to $0$. Simulate $1000$ positive and $1000$ negative examples with
   scores $s = \sigma(z)$, where $\sigma(z) = 1/(1 + \exp(-z))$ is the
   sigmoid, $z \sim \mathcal{N}(\mu, 1)$ for positives, and
   $z \sim \mathcal{N}(0, 1)$ for negatives.
    1. Compute and plot the ROC curve for $\mu \in \{0, 1, 2\}$, and state
       which points of the plot the endpoints $\tau = 1$ and $\tau = 0$
       give.
    1. Show that a classifier whose scores are independent of the labels
       traces the diagonal in expectation.
    1. For $\mu = 2$, plot the *precision-recall curve*, precision against
       recall as $\tau$ sweeps, once with equal numbers of positives and
       negatives and once with positives making up 1% of the examples
       (keep 1000 negatives and draw 10 positives, or reweight). Explain why
       the ROC curve does not change with the prevalence while the
       precision-recall curve drops, and which of the two describes the
       screening test of this section better.
1. <a id="ex_classification-auc-ranking-probability" name="ex_classification-auc-ranking-probability"></a>[code] **AUC as ranking probability.** ● This problem uses the ROC
   curves and simulated scores of problem [ROC curves](#ex_classification-roc-curves).
    1. Show that, when no two scores tie, the area under the ROC curve
       equals the probability that a randomly chosen positive example
       receives a higher score than a randomly chosen negative one, which
       makes it a threshold-free summary of ranking quality.
    1. Compute this probability in closed form for the simulated scores
       and compare it with the trapezoidal area under each of the curves.
    1. Apply the ROC curve and the AUC to the trained softmax regression
       on the validation images of two classes $a$ and $b$, with $a$ as the
       positive class and the score $s = \sigma(o_a - o_b)$, the sigmoid of
       the difference of the two logits: sneaker versus sandal, and shirt
       versus T-shirt. Compare the ordering of the two AUCs with the
       entries of the confusion matrix $\mathbf{C}$ of
       [Section 3.3](#sec_softmax_scratch) for the same pairs, and explain why
       the two diagnostics need not agree.

1. [code] **Temperature scaling.** The text fits $T$ on the first half of
   the validation images.
    1. Draw the reliability diagrams of the second half before and after
       scaling, and show that the accuracy does not change.
    1. Fit $T$ on the training images instead and compare it with the $T$
       of the text. Explain why the fit should use data that the model was
       not trained on.
    1. Compute the expected calibration error of the unscaled model with 5,
       10, and 20 bins. How much does the number depend on the binning?

[Discussions](https://d2l.discourse.group/t/6809)

## Generalization in Classification <a id="chap_classification_generalization" name="chap_classification_generalization"></a>

Our Fashion-MNIST classifier achieved roughly $83\%$ accuracy on $10{,}000$ validation images. How far can we trust that number as a guarantee of performance on future garments? Two fundamental obstacles stand in the way:

1. **Finite-sample uncertainty and test-set reuse:** Even a fresh test set of $n = 10{,}000$ images is only a finite random sample, and worse still, in real development we consult the same evaluation split repeatedly as we compare models and tune hyperparameters.
2. **Memorization vs. learning:** In high dimensions where every training image is distinct, a lookup-table memorizer achieves $100\%$ training accuracy while guessing randomly on every new image. Why does a low training error for a *linear* classifier certify low population error when a memorizer's zero training error certifies nothing?

Where [Section 2.6](07_chapter_linear-regression.md#sec_generalization_basics) introduced overfitting and validation splits qualitatively for regression, this section makes generalization quantitative for classification: we derive exact and asymptotic confidence intervals for a test set of size $n$, quantify how selection bias and adaptive overfitting inflate scores under test-set reuse, and introduce the *Vapnik--Chervonenkis (VC) dimension* and *uniform convergence* from statistical learning theory.

<a id="generalization-classification-the-test-set-1" name="generalization-classification-the-test-set-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Test Set <a id="the-test-set" name="the-test-set"></a>

#### Empirical and Population Error <a id="empirical-and-population-error" name="empirical-and-population-error"></a>

Fix a single classifier $f$ *before* drawing an independent test set $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ i.i.d. from the population distribution $P(X, Y)$. Its *empirical error* on $\mathcal{D}$ and its true *population error* are

$$\epsilon_\mathcal{D}(f) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\left(f(\mathbf{x}^{(i)}) \neq y^{(i)}\right), \qquad \epsilon(f) = P\left(f(X) \neq Y\right).$$

Because $f$ was fixed in advance, each error indicator $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ is an independent $\mathrm{Bernoulli}(\epsilon(f))$ coin flip with mean $\epsilon(f)$ and variance $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$. Therefore, the test error $\epsilon_{\mathcal{D}}(f)$ is an unbiased estimator ($\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$) with standard error

$$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \leq \frac{0.5}{\sqrt{n}}.$$

For our Fashion-MNIST classifier ($\epsilon(f) \approx 0.17$) on $n = 10{,}000$ test images, the standard error is $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ percentage points). Notice the $1/\sqrt{n}$ scaling law: halving our measurement uncertainty requires *four times* as many test examples.

#### Confidence Intervals and Hoeffding's Inequality <a id="confidence-intervals-and-hoeffding-s-inequality" name="confidence-intervals-and-hoeffding-s-inequality"></a>

To convert the standard error into a $95\%$ confidence interval $\epsilon_{\mathcal{D}}(f) \pm r$, we have two tools:

1. **Asymptotic normal interval (Central Limit Theorem):** For large $n$, $\epsilon_{\mathcal{D}}(f)$ is approximately normal, falling within $1.96$ standard errors of $\epsilon(f)$ with probability $\approx 0.95$:
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   At $\epsilon \approx 0.17$ and $n = 10{,}000$, the $95\%$ normal radius is $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ percentage points); in the worst case ($\epsilon = 1/2$), guaranteeing a $95\%$ radius $\leq 0.01$ takes $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ examples. This is a useful way to read the $10{,}000$-example test sets of MNIST, Fashion-MNIST, and CIFAR-10: they pin accuracy to about one point.
2. **Finite-sample Hoeffding interval:** Because the normal approximation can undercover badly when $\epsilon(f)$ is very close to $0$ (where a small test set may observe zero mistakes and collapse the plug-in normal radius to $0$), *Hoeffding's inequality* (Hoeffding, 1963) uses only the fact that each error lies in $[0, 1]$ to give an exact bound valid for every $n$ and every distribution ([Section 36.9](33_chapter_mdl-probability-statistics.md#sec_mdl-concentration-generalization)):
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$

   <p align="right">(3.5.1)</p>

<a id="eq_generalization-classification-hoeffding" name="eq_generalization-classification-hoeffding"></a>

   Setting the right-hand side to $\delta = 0.05$ yields the $95\%$ Hoeffding radius $r = \sqrt{\log(2/\delta)/(2n)}$ (requiring $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ examples for $r \leq 0.01$, roughly twice the normal prescription: both assume the worst-case variance $1/4$, but Hoeffding's exponential tail bound holds for every $n$ and is looser than the exact normal quantile).

Let us simulate $10{,}000$ independent test sets across sizes $n \in [100, 10{,}000]$ for two classifiers (one with $\epsilon = 0.17$ and one with $\epsilon = 0.01$) and plot the empirical coverage of both $95\%$ intervals:

<a id="generalization-classification-the-test-set-2" name="generalization-classification-the-test-set-2"></a>

```python
rng = np.random.default_rng()
num_sets = 10000
ns = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
curves, legend = [], []
for eps in [0.17, 0.01]:
    # The number of errors on a test set of size n is Binomial(n, eps)
    errs = [rng.binomial(n, eps, num_sets) / n for n in ns]
    normal = [1.96 * np.sqrt(e * (1 - e) / n) for e, n in zip(errs, ns)]
    hoeffding = [np.sqrt(np.log(2 / 0.05) / (2 * n)) for n in ns]
    for name, radii in [('normal', normal), ('Hoeffding', hoeffding)]:
        curves.append([np.mean(np.abs(e - eps) <= r)  # coverage
                       for e, r in zip(errs, radii)])
        legend.append(rf'{name}, $\epsilon = {eps}$')
d2l.plot(ns, curves + [[0.95] * len(ns)], 'test set size n', 'coverage',
         legend=legend + ['0.95'], xscale='log', ylim=(0.5, 1.02),
         fmts=('C0-', 'C0--', 'C1-', 'C1--', 'k:'), figsize=(4.5, 3))
```

At $\epsilon = 0.17$, the plug-in normal interval stays close to $95\%$ coverage at every $n$; at $\epsilon = 0.01$ and small $n$, the normal interval drops to $\sim 63\%$ coverage whenever zero-error test sets occur, whereas Hoeffding's conservative interval exceeds $95\%$ coverage everywhere.

### Test Set Reuse <a id="test-set-reuse" name="test-set-reuse"></a>

#### Selection Among Many Classifiers <a id="selection-among-many-classifiers" name="selection-among-many-classifiers"></a>

What happens when we evaluate $k$ fixed candidate classifiers $f_1, \ldots, f_k$ on the *same* test set $\mathcal{D}$ and report the winner? Even if all $k$ candidates were fixed before $\mathcal{D}$ was drawn, picking the best score cherry-picks whichever candidate got luckiest on $\mathcal{D}$. Applying the *union bound* (the probability that at least one of $k$ bad events occurs is at most the sum of their individual probabilities) to [Eq. 3.5.1](#eq_generalization-classification-hoeffding) gives

$$
P\left(\max_{j=1,\ldots,k} |\epsilon_\mathcal{D}(f_j) - \epsilon(f_j)| \geq t\right) \leq 2k\exp\left(-2nt^2\right).
$$

<p align="right">(3.5.2)</p>

<a id="eq_generalization-classification-union" name="eq_generalization-classification-union"></a>

Setting the right-hand side to $\delta$ shows that simultaneous $1 - \delta$ accuracy across all $k$ models widens the confidence radius to $\sqrt{\log(2k/\delta)/(2n)}$. Notice the benign $\sqrt{\log k}$ growth: comparing $k = 1{,}000$ fixed models increases the radius by only a logarithmic factor, yet on $n = 1{,}000$ coin-flip test labels scored by $k = 10{,}000$ purely random coin-flipping guessers (every single one having true accuracy $0.50$), the luckiest guesser's test accuracy climbs steadily along $0.5 + \sqrt{\log(k)/(2n)}$ to $\sim 0.56$:

<a id="generalization-classification-test-set-reuse-1" name="generalization-classification-test-set-reuse-1"></a>

```python
n, k = 1000, 10000
labels = rng.random(n) < 0.5            # one test set with coin-flip labels
guesses = rng.random((k, n)) < 0.5      # k classifiers that guess at random
accuracy = (guesses == labels).mean(axis=1)
ks = np.arange(1, k + 1)
d2l.plot(ks, [np.maximum.accumulate(accuracy),
              0.5 + np.sqrt(np.log(ks) / (2 * n))],
         'number of classifiers k', 'best test accuracy',
         legend=['best of k', r'$0.5 + \sqrt{\log(k) / (2n)}$'], xscale='log',
         ylim=(0.4, 0.6))
```

#### Adaptive Overfitting <a id="adaptive-overfitting" name="adaptive-overfitting"></a>

Selection bias grows far more dangerous when new candidates are chosen *adaptively* based on previous test scores (Dwork et al., 2015). Once test feedback guides model design, the classifiers are no longer independent of $\mathcal{D}$ and the union bound [Eq. 3.5.2](#eq_generalization-classification-union) breaks down completely. Following Blum & Hardt (2015), watch what happens if we take just the first $1{,}000$ random coin-flipping guessers above, select only those that happened to score above $0.50$ on the test set, and take their majority vote on each test example:

<a id="generalization-classification-adaptive-overfitting" name="generalization-classification-adaptive-overfitting"></a>

```python
kept = guesses[:1000][accuracy[:1000] > 0.5]  # guessers that scored above 0.5
vote = kept.mean(axis=0) > 0.5                # their majority vote
print(f'majority vote: {(vote == labels).mean():.3f}, '
      f'best single guesser: {accuracy[:1000].max():.3f}')
```

Without ever seeing an individual test label, using only $1{,}000$ scalar accuracy queries, the majority vote of pure coin flippers jumps to $\sim 70\%$ test accuracy while still having $50\%$ population accuracy on any new data. (In fact, $O(n)$ queries can reconstruct every test label; see Exercise [Leaking a test set](#ex_generalization-classification-leaking-test-set).) This is why hyperparameter tuning and architecture exploration belong on a validation split (Exercise [A validation split for Fashion-MNIST](#ex_generalization-classification-validation-split)), leaving the test set for one-shot final evaluation.

How much damage has a decade of reuse done to the standard benchmarks? When Recht et al. (2019) collected fresh test sets for CIFAR-10 and ImageNet, accuracies fell by $3$ to $15$ points, yet the ranking of the models barely changed. The worst case above is possible, but ordinary model development had overfit these test sets far less than the theory permits. The drop itself is better explained by a small change in the data distribution, which is the subject of [Section 3.6](#sec_environment-and-distribution-shift).

### Statistical Learning Theory <a id="statistical-learning-theory" name="statistical-learning-theory"></a>

#### Uniform Convergence <a id="uniform-convergence" name="uniform-convergence"></a>

How can we guarantee *a priori* that a classifier $f_{\mathcal{S}}$ selected from a hypothesis class $\mathcal{F}$ by minimizing training error $\epsilon_{\mathcal{S}}(f)$ on a training set $\mathcal{S}$ of size $n$ will generalize to the population? Since the learner picks $f_{\mathcal{S}} \in \mathcal{F}$ after inspecting $\mathcal{S}$, we need the training error to stay close to the population error *simultaneously for every $f \in \mathcal{F}$* (*uniform convergence*). If $\mathcal{F}$ is finite ($|\mathcal{F}| < \infty$), applying the union bound [Eq. 3.5.2](#eq_generalization-classification-union) across all $k = |\mathcal{F}|$ hypotheses on $\mathcal{S}$ yields, with probability at least $1 - \delta$,

$$
|\epsilon_\mathcal{S}(f) - \epsilon(f)| \leq \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}} \quad \textrm{for every } f \in \mathcal{F}.
$$

<p align="right">(3.5.3)</p>

<a id="eq_generalization-classification-finite" name="eq_generalization-classification-finite"></a>

#### The VC Dimension and the VC Bound <a id="the-vc-dimension-and-the-vc-bound" name="the-vc-dimension-and-the-vc-bound"></a>

For continuous parameter families like linear halfspaces $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ on $\mathbb{R}^d$, $|\mathcal{F}| = \infty$, making [Eq. 3.5.3](#eq_generalization-classification-finite) vacuous. Yet Vapnik & Chervonenkis (1971) observed that on any finite set of $n$ points, two classifiers that produce the exact same binary $\pm 1$ labeling are indistinguishable on $\mathcal{S}$. We say that $\mathcal{F}$ *shatters* a set of $m$ points if functions in $\mathcal{F}$ can realize all $2^m$ possible binary labelings of those $m$ points. The *Vapnik--Chervonenkis (VC) dimension* $v = \mathrm{VC}(\mathcal{F})$ is the size of the largest set of points that $\mathcal{F}$ can shatter:

- **Lines in the plane ($\mathbb{R}^2$) have VC dimension $3$ ([Figure: Lines in $\mathbb{R}^2$ shatter three non-collinear points (left, all…](#fig_mdl-clf-shattering)):** Any three non-collinear points can be shattered in all $2^3 = 8$ ways by a straight line, whereas no four points in $\mathbb{R}^2$ can ever be shattered (splitting opposite corners of a convex quadrilateral requires crossing diagonals, and a halfplane containing the three vertices of a triangle automatically contains any point inside it).
- **Linear halfspaces in $\mathbb{R}^d$ have VC dimension $d + 1$ (Exercise [VC dimension of linear classifiers](#ex_generalization-classification-linear-vc)):** They shatter the origin and the $d$ standard basis vectors, and by Radon's theorem no $d + 2$ points in $\mathbb{R}^d$ can be shattered.
- **Unconstrained lookup-table memorizers have $v = \infty$:** They shatter every finite set of distinct points.

![Lines in $\mathbb{R}^2$ shatter three non-collinear points (left, all $2^3 = 8$ labelings) but cannot shatter any four points (middle and right).](img/mdl-clf-shattering.svg)

<a id="fig_mdl-clf-shattering" name="fig_mdl-clf-shattering"></a>

By *Sauer's lemma*, once $n \geq v$, the number of distinct labelings that a class of VC dimension $v$ can induce on $n$ points grows only polynomially—at most $(en/v)^v$ rather than $2^n$. Running a symmetrized union bound over those labelings ([Section 36.10](33_chapter_mdl-probability-statistics.md#sec_mdl-generalization-bounds)) yields the *VC bound*: for an absolute constant $c$, with probability at least $1 - \delta$ over the training draw $\mathcal{S}$,

$$
\epsilon(f) \leq \epsilon_\mathcal{S}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}} \quad \textrm{for every } f \in \mathcal{F}.
$$

<p align="right">(3.5.4)</p>

<a id="eq_generalization-classification-vc" name="eq_generalization-classification-vc"></a>

This theorem answers our conceptual puzzle: because linear classifiers in $\mathbb{R}^d$ have finite VC dimension $v = d + 1$, driving training error low when $n \gg d$ guarantees low population error for *any* distribution $P$, whereas an infinite-VC memorizer enjoys no bound at all. At the same time, because worst-case uniform convergence bounds must hold even for adversarial distributions, [Eq. 3.5.4](#eq_generalization-classification-vc) is numerically loose on natural images (for a single one-vs-rest halfspace $\sqrt{785 / 60{,}000} \approx 0.11$ before the constant $c$, and the capacity of all ten classes together is larger still, versus our empirical $0.01$ train--test gap on Fashion-MNIST) and becomes vacuous ($v \geq n$) for overparameterized deep neural networks capable of memorizing random labels (Zhang, 2021). We return to that puzzle in [Section 4.5](09_chapter_multilayer-perceptrons.md#sec_generalization_deep) while relying on held-out test sets for sharp empirical measurement.

### Summary <a id="summary-5" name="summary-5"></a>

On an untouched test set of $n$ examples, a fixed classifier's empirical error $\epsilon_{\mathcal{D}}(f)$ has standard error $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$, so pinning accuracy to within one percentage point at $95\%$ confidence requires roughly $10{,}000$ test examples under the normal approximation or $18{,}500$ under Hoeffding's finite-sample bound. Reusing the same test set to select among $k$ fixed models widens that uncertainty slowly as $\sqrt{\log(2k/\delta)/(2n)}$, whereas adaptive design guided by past test scores can overfit a test set in far fewer queries. To bound generalization from training error alone, statistical learning theory measures hypothesis-class capacity by the VC dimension $v$—the largest set of points the class can shatter ($v = d + 1$ for linear halfspaces in $\mathbb{R}^d$)—yielding a uniform $O(\sqrt{v/n})$ bound that explains why linear models cannot memorize large datasets while remaining vacuous for overparameterized deep networks.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. **Two models, one test set.** A paper reports that model A reaches
   91.2% and model B 91.6% on a test set of 10,000 images.
    1. Compute the standard error of each accuracy and the 95% radius of
       the normal approximation. Is the difference of 0.4 points
       meaningful if the two models were evaluated on two independent test
       sets of this size?
    1. Both models were in fact evaluated on the same 10,000 images.
       Explain why the question is now about the images on which the two
       models disagree, and describe how you would decide it if the paper
       reported, for every test image, which models got it right.
    1. How large a test set would make a 0.4-point difference between two
       independently evaluated models lie outside the radius?

1. **No errors on the test set.** A classifier makes no error on a test
   set of $n$ examples.
    1. State the interval that the normal approximation, with
       $\epsilon_\mathcal{D}(f)$ in place of $\epsilon(f)$, reports, and
       the Hoeffding interval.
    1. Show that a classifier with population error $\epsilon$ makes no
       error on $n$ independent test examples with probability
       $(1 - \epsilon)^n \leq e^{-n\epsilon}$. Conclude that if
       $\epsilon \geq 3/n$, a test set without errors occurs with
       probability below 0.05 (the "rule of three").
    1. Compare $3/n$ with the Hoeffding radius for $n = 100$ and
       $n = 10{,}000$, and explain the difference.

1. <a id="ex_generalization-classification-leaking-test-set" name="ex_generalization-classification-leaking-test-set"></a>**Leaking a test set.** Somebody else holds a test set $\mathcal{D}$ of
   $n$ examples with binary labels and releases only the inputs. You may
   submit any model $f$, with no restriction on the model class, and you
   receive only its test error $\epsilon_\mathcal{D}(f)$.
    1. Give a strategy that recovers every test label, and hence a model
       with test error $0$ whatever its population error, and count the
       submissions it uses.
    1. Each answer $\epsilon_\mathcal{D}(f)$ takes one of $n+1$ values.
       Use this to lower-bound the number of submissions that any
       strategy needs to distinguish all $2^n$ labelings.

1. <a id="ex_generalization-classification-validation-split" name="ex_generalization-classification-validation-split"></a>[code] **A validation split for Fashion-MNIST.** The chapter selected
   models on the 10,000 test images. Hold out 10,000 of the 60,000 training
   images as a validation split instead, and train softmax regression on
   the remaining 50,000.
    1. Choose the learning rate from $\{0.01, 0.03, 0.1, 0.3, 1\}$ by its
       accuracy on the validation split.
    1. Evaluate the selected model once on the test images, and compare its
       test accuracy with its validation accuracy. Is the difference within
       the radius of the 95% interval for 10,000 examples?
    1. Explain why the test accuracy, measured once after the choice, is an
       unbiased estimate for the selected model, while the best validation
       accuracy is not.

1. <a id="ex_generalization-classification-linear-vc" name="ex_generalization-classification-linear-vc"></a>**VC dimension of linear classifiers.** ● Consider the linear classifiers
   $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ on
   $\mathbb{R}^d$.
    1. Show that they shatter the $d+1$ points
       $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$. Given arbitrary
       labels $y_0, y_1, \ldots, y_d \in \{\pm 1\}$, construct $b$ and
       $\mathbf{w}$ that produce them. Hint: $f(\mathbf{0})$ depends on $b$
       alone, so choose $b$ first.
    1. Let $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$. Show
       that the $d + 2$ vectors $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$,
       each $\mathbf{x}_i$ with a 1 appended, are linearly dependent, so that
       $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ for some $a_i$ that are
       not all zero. Let $I$ be the indices with
       $a_i > 0$ and $J$ those with $a_i < 0$. Show that neither is empty and
       that no linear classifier labels the points in $I$ with $+1$ and those
       in $J$ with $-1$. Hint: evaluate
       $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ in two ways.
    1. Conclude that the VC dimension is $d + 1$, and show that the convex
       hulls of $\{\mathbf{x}_i : i \in I\}$ and
       $\{\mathbf{x}_j : j \in J\}$ intersect.

1. **VC dimension of polynomials.** What is the VC dimension of the class
   of classifiers $f(x) = \operatorname{sign}(p(x))$ with $p$ a polynomial
   of degree at most five in $x \in \mathbb{R}$? What is it for
   $\mathbf{x} \in \mathbb{R}^d$? Hint: such a classifier is a linear
   classifier on the monomials of $\mathbf{x}$. Then say what the VC
   bound predicts for the training error of a degree-five polynomial
   classifier on Fashion-MNIST, and why nobody trains one.

[Discussions](https://d2l.discourse.group/t/6829)

## Environment and Distribution Shift <a id="sec_environment-and-distribution-shift" name="sec_environment-and-distribution-shift"></a>

Every guarantee in [Section 3.5](#chap_classification_generalization) rested on one quiet assumption: that deployment data are drawn from the exact same distribution as our training and test sets. In the real world, that assumption breaks constantly. Scanners and cameras get upgraded, seasonal flu waves alter disease prevalence overnight, regional slang evolves, and worse yet, deploying a model can *itself* cause the population to change its behavior. Suppose a bank discovers in historical records that loan applicants wearing Oxfords repay more often than applicants in sneakers, and deploys a classifier that approves Oxfords and rejects sneakers; within weeks, every applicant shows up in Oxfords while the underlying default rate never budges—a textbook example of *Goodhart's law* (when a statistical correlate becomes a decision target, it ceases to be a valid correlate).

In this section, we study how to detect and correct distribution shift between a *source distribution* $p_S(\mathbf{x}, y)$ (where we have labeled training data) and a *target distribution* $p_T(\mathbf{x}, y)$ (where we observe only unlabeled deployment inputs $\mathbf{x}$). We organize the three canonical types of passive shift by which factor of the joint distribution remains invariant, derive and implement *importance-weighted covariate shift correction* and *confusion-matrix label shift correction*, and close with concept shift and feedback loops.

<a id="environment-and-distribution-shift-a-two-dimensional-example-1" name="environment-and-distribution-shift-a-two-dimensional-example-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Types of Distribution Shift <a id="types-of-distribution-shift" name="types-of-distribution-shift"></a>

Without *some* structural assumption connecting $p_S(\mathbf{x}, y)$ and $p_T(\mathbf{x}, y)$, adapting to an unlabeled target domain is mathematically impossible: if $p_T(\mathbf{x}) = p_S(\mathbf{x})$ stays identical while the labels of cats and dogs secretly swap overnight ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$), no algorithm looking only at unlabeled target images can ever detect the swap.

Every joint distribution factors in two ways:

$$p(\mathbf{x}, y) = p(\mathbf{x})\, p(y \mid \mathbf{x}) = p(y)\, p(\mathbf{x} \mid y).$$

Holding one conditional factor invariant while the marginal drifts defines the three classic regimes of distribution shift ([Figure: Three regimes of distribution shift for a 1D input $x$ and two…](#fig_mdl-clf-shift-types)):

| Shift regime | What changes | What stays fixed | Natural causal setting |
|:--|:--|:--|:--|
| **Covariate shift** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | features $\mathbf{x}$ cause label $y$ |
| **Label shift** | $p(y)$ | $p(\mathbf{x} \mid y)$ | label $y$ causes features $\mathbf{x}$ |
| **Concept shift** | $p(y \mid \mathbf{x})$ | often $p(\mathbf{x})$ | label definition drifts over time or space |

![Three regimes of distribution shift for a 1D input $x$ and two classes (top: source $p_S$; bottom: target $p_T$; dotted line: optimal decision boundary). Covariate shift moves $p(x)$ while leaving $p(y \mid x)$ and the true boundary fixed; label shift changes the class priors $p(y)$ while keeping $p(x \mid y)$ fixed (shifting the Bayes boundary toward the rarer class); concept shift alters $p(y \mid x)$ directly.](img/mdl-clf-shift-types.svg)

<a id="fig_mdl-clf-shift-types" name="fig_mdl-clf-shift-types"></a>

#### Covariate Shift, Label Shift, and Concept Shift <a id="covariate-shift-label-shift-and-concept-shift" name="covariate-shift-label-shift-and-concept-shift"></a>

1. **Covariate shift ($p(y \mid \mathbf{x})$ invariant):** Natural whenever $\mathbf{x}$ causes $y$. Suppose we train a cat-versus-dog classifier on real photographs ([Figure: Source training images for cat vs. dog classification: photographs…](#fig_cat-dog-train)) and deploy it on cartoons ([Figure: Target deployment images for cat vs. dog classification: cartoons…](#fig_cat-dog-test)). A cartoon cat is still a cat ($p(y \mid \mathbf{x})$ is unchanged), but the marginal input distribution $p(\mathbf{x})$ has shifted into a new region of pixel space. Even though the true Bayes boundary has not moved, a misspecified or capacity-limited model fitted to source photos will focus its accuracy where $p_S(\mathbf{x})$ is dense and can fail badly where $p_T(\mathbf{x})$ lives.
2. **Label shift ($p(\mathbf{x} \mid y)$ invariant):** Natural whenever $y$ causes $\mathbf{x}$: for instance, diseases cause symptoms, so during a flu epidemic the prevalence $p(y)$ of influenza surges while the symptom distribution $p(\mathbf{x} \mid y)$ of a flu patient stays unchanged. By Bayes' theorem, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$, so a shift in class priors shifts the optimal decision boundary. Correcting label shift requires estimating only $q$ class-prior ratios rather than a high-dimensional density ratio over $\mathbf{x}$.
3. **Concept shift ($p(y \mid \mathbf{x})$ changes):** The meaning of the label itself changes across geography or time, whether in regional names for soft drinks across U.S. counties ([Figure: Geographic concept shift: the most common word for a sweetened…](#fig_popvssoda)), evolving diagnostic criteria, or seasonal shopping intent.

![Source training images for cat vs. dog classification: photographs (illustrations: Lafeez Hossain / 500px / Getty Images; ilkermetinkursova / iStock / Getty Images Plus; GlobalP / iStock / Getty Images Plus; Musthafa Aboobakuru / 500px / Getty Images).](img/cat-dog-train.png)

<a id="fig_cat-dog-train" name="fig_cat-dog-train"></a>

![Target deployment images for cat vs. dog classification: cartoons (illustrations: SIBAS_minich / iStock / Getty Images Plus; Ghrzuzudu / iStock / Getty Images Plus; id-work / DigitalVision Vectors / Getty Images; Yime / iStock / Getty Images Plus).](img/cat-dog-test.png)

<a id="fig_cat-dog-test" name="fig_cat-dog-test"></a>

![Geographic concept shift: the most common word for a sweetened carbonated beverage ("pop", "soda", or "coke") across U.S. counties (CC-BY: Alan McConchie, PopVsSoda.com).](img/popvssoda.png)

<a id="fig_popvssoda" name="fig_popvssoda"></a>

### Covariate Shift Correction <a id="subsec_covariate-shift-correction" name="subsec_covariate-shift-correction"></a>

#### Importance Weights <a id="importance-weights" name="importance-weights"></a>

At deployment we want to minimize the *target risk* $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$. Under covariate shift ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$), whenever the source support covers the target ($p_S(\mathbf{x}) > 0$ wherever $p_T(\mathbf{x}) > 0$), multiplying and dividing by $p_S(\mathbf{x})$ rewrites the target risk as an expectation over the *source* distribution (Shimodaira, 2000):

$$
\begin{aligned}
R_T[f] &= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_T(\mathbf{x}) \;d\mathbf{x} \\
&= \sum_{y} \int l(f(\mathbf{x}), y)\, p(y \mid \mathbf{x})\, p_S(\mathbf{x})\, \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \;d\mathbf{x} \\
&= \mathbb{E}_{(\mathbf{x}, y) \sim p_S}\left[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)\right],
\end{aligned}
$$

<p align="right">(3.6.1)</p>

<a id="eq_covariate-shift-identity" name="eq_covariate-shift-identity"></a>

where $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ is the *importance weight* of input $\mathbf{x}$. Approximating [Eq. 3.6.1](#eq_covariate-shift-identity) on our $n$ labeled source examples gives *weighted empirical risk minimization*:

$$
\begin{aligned}
\mathop{\mathrm{minimize}}_f \; &\frac{1}{n} \sum_{i=1}^n \beta_i\, l(f(\mathbf{x}^{(i)}), y^{(i)}), \\
\textrm{where } &\beta_i = \frac{p_T(\mathbf{x}^{(i)})}{p_S(\mathbf{x}^{(i)})}.
\end{aligned}
$$

<p align="right">(3.6.2)</p>

<a id="eq_weighted-empirical-risk-min" name="eq_weighted-empirical-risk-min"></a>

Notice why *support overlap* ($p_S(\mathbf{x}) > 0$ wherever $p_T(\mathbf{x}) > 0$) is non-negotiable: if a medical startup collects diseased blood samples from elderly patients and healthy control samples exclusively from 20-year-old university students, no reweighting can ever manufacture healthy elderly controls where $p_S(\mathbf{x}) = 0$. Even when support overlaps, extreme right-tail ratios ([Figure: Source density $p_S = \mathcal{N}(0, 1)$, shifted target density…](#fig_mdl-clf-density-ratio)) can cause a handful of points to dominate the sum, collapsing the *effective sample size* $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$; clipping weights at a cap $\min(\beta_i, c)$ trades a sliver of bias for a much larger $n_{\textrm{eff}}$.

![Source density $p_S = \mathcal{N}(0, 1)$, shifted target density $p_T = \mathcal{N}(2, 1)$ (top), and the resulting importance weight $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ on a log scale with clipping threshold $c = 5$ (bottom).](img/mdl-clf-density-ratio.svg)

<a id="fig_mdl-clf-density-ratio" name="fig_mdl-clf-density-ratio"></a>

#### Estimating Weights with a Domain Classifier <a id="estimating-weights-with-a-domain-classifier" name="estimating-weights-with-a-domain-classifier"></a>

How can we estimate $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ without estimating high-dimensional densities $p_S$ and $p_T$ separately? Pool the $n$ source inputs (assigned domain label $z = 0$) with $m$ unlabeled target inputs (assigned domain label $z = 1$) and train a binary logistic regression *domain classifier* $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ with logit $h(\mathbf{x})$. By Bayes' theorem,

$$
\begin{aligned}
\frac{P(z = 1 \mid \mathbf{x})}{P(z = 0 \mid \mathbf{x})} &= \frac{m}{n}\,\frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} = \exp(h(\mathbf{x})), \\
\textrm{so} \quad \beta(\mathbf{x}) &= \frac{n}{m}\exp(h(\mathbf{x})).
\end{aligned}
$$

Dropping the constant factor $n/m$ (which scales the objective without moving its minimizer), we simply weight each source example by $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (or $\min(\exp(h(\mathbf{x}^{(i)})), c)$).

The domain classifier has a second use: it tells us whether there is any shift to correct. If $p_T(\mathbf{x}) = p_S(\mathbf{x})$, nothing separates source inputs from target inputs, and on pooled inputs that it was not trained on the domain classifier stays at chance ($1/2$ when $n = m$). An accuracy clearly above chance is therefore evidence that the inputs have shifted. This check is known as a *classifier two-sample test* (Lopez-Paz & Oquab, 2017). Label shift has an even cheaper check: run the deployed classifier on the unlabeled target inputs and compare how often it predicts each class with the same frequencies on source validation data. A deployed system should watch both numbers, since a shift has to be noticed before it can be corrected.

#### A Two-Dimensional Example <a id="a-two-dimensional-example" name="a-two-dimensional-example"></a>

Let us watch domain-classifier reweighting rescue a linear classifier on a 2D problem where $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$, and the true label is $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$. Because the true parabolic boundary curves upward, the best linear boundary near $(0, 0)$ is nearly horizontal and fails miserably near $(2, 0)$. We generate $n = 1{,}000$ source and $1{,}000$ target points, fit the logistic domain classifier $h(\mathbf{x})$ to estimate $\beta_i = \exp(h(\mathbf{x}^{(i)}))$, and compare unweighted, importance-weighted, and clipped ($c = 5$) logistic regression:

<a id="environment-and-distribution-shift-covariate-shift-correction-1" name="environment-and-distribution-shift-covariate-shift-correction-1"></a>

```python
rng = np.random.default_rng()
n = 1000
X_src = rng.normal(0, 1, (n, 2))            # source p_S: centered at (0, 0)
X_tgt = rng.normal(0, 1, (n, 2)) + [2, 0]   # target p_T: centered at (2, 0)
label = lambda X: (X[:, 1] > 0.5 * X[:, 0]**2 - 1).astype(float)
y_src, y_tgt = label(X_src), label(X_tgt)   # one labeling rule for both
```

Our sole learning primitive is weighted logistic regression trained by
gradient descent. By [The Gradient](#subsec_softmax_and_derivatives), the
cross-entropy gradient with respect to the logit is the residual
$\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$, so weighting example $i$ by
$\beta_i$ simply multiplies its residual by $\beta_i$.

<a id="environment-and-distribution-shift-a-two-dimensional-example-2" name="environment-and-distribution-shift-a-two-dimensional-example-2"></a>

```python
def fit_logreg(X, y, weights=None, lr=0.1, steps=2000):
    """Logistic regression by gradient descent on the weighted mean loss."""
    w, b = np.zeros(X.shape[1]), 0.0
    v = np.ones(len(y)) if weights is None else weights / weights.mean()
    for _ in range(steps):
        r = v * (1 / (1 + np.exp(-(X @ w + b))) - y)   # weighted error
        w -= lr * X.T @ r / len(y)
        b -= lr * r.mean()
    return w, b
```

First, we pool `X_src` (domain label $z = 0$) and `X_tgt` ($z = 1$) to train our domain classifier `(w_h, b_h)` via `fit_logreg`, compare the learned logit $h(\mathbf{x})$ against the analytical Gaussian log-ratio $2x_1 - 2$, and inspect the resulting source importance weights `beta` and their effective sample size `ess`. The last lines draw fresh source and target inputs and measure how often the domain classifier tells them apart:

<a id="environment-and-distribution-shift-covariate-shift-correction-2" name="environment-and-distribution-shift-covariate-shift-correction-2"></a>

```python
z = np.concatenate([np.zeros(n), np.ones(n)])      # domain label: 1 = target
w_h, b_h = fit_logreg(np.concatenate([X_src, X_tgt]), z)
beta = np.exp(X_src @ w_h + b_h)                   # weights of source examples
ess = lambda v: v.sum()**2 / (v**2).sum()          # effective sample size
print(f'learned h(x) = {w_h[0]:.2f} x1 {w_h[1]:+.2f} x2 {b_h:+.2f}'
      f'   (true log-ratio: 2 x1 - 2)')
print(f'largest weight: {beta.max():.0f}; effective sample size: '
      f'{ess(beta):.0f} of {n}, {ess(np.minimum(beta, 5)):.0f} if clipped at 5')
X_out = np.concatenate([rng.normal(0, 1, (n, 2)),          # fresh source and
                        rng.normal(0, 1, (n, 2)) + [2, 0]])  # target inputs
print(f'domain classifier accuracy on held-out inputs: '
      f'{((X_out @ w_h + b_h > 0) == (z == 1)).mean():.2f} (chance: 0.50)')
```

On fresh inputs the domain classifier separates source from target with an accuracy of about $0.84$, against $0.50$ by chance, so this shift is easy to detect. No classifier can do better here: the two Gaussians differ only in the mean of $x_1$, the best rule is $x_1 > 1$, and it is right with probability $\Phi(1) \approx 0.84$, where $\Phi$ is the standard normal distribution function.

Next, we train `fit_logreg` on the labeled source data `(X_src, y_src)` under three weighting schemes (`'unweighted'`, raw importance weights `'weighted'`, and clipped weights `'clipped'` at $5$) and evaluate each classifier's accuracy on `X_tgt` and `X_src`:

<a id="environment-and-distribution-shift-covariate-shift-correction-3" name="environment-and-distribution-shift-covariate-shift-correction-3"></a>

```python
acc = lambda wb, X, y: ((X @ wb[0] + wb[1] > 0) == (y == 1)).mean()
models = {name: fit_logreg(X_src, y_src, v) for name, v in [
    ('unweighted', None), ('weighted', beta), ('clipped', np.minimum(beta, 5))]}
for name, wb in models.items():
    print(f'{name:10s}  target accuracy {acc(wb, X_tgt, y_tgt):.3f}'
          f'   source accuracy {acc(wb, X_src, y_src):.3f}')
print(f'always predicting the most common target class: '
      f'{max(y_tgt.mean(), 1 - y_tgt.mean()):.3f}')
```

To visualize why reweighting helps so dramatically, we plot the target and source point clouds (scaling each source marker's area by `beta`) together with the true parabolic curve $x_2 = \frac{1}{2}x_1^2 - 1$ and the `'unweighted'` and `'weighted'` linear decision boundaries:

<a id="environment-and-distribution-shift-a-two-dimensional-example-3" name="environment-and-distribution-shift-a-two-dimensional-example-3"></a>

```python
x1 = np.linspace(-2.5, 4.5, 50)
d2l.set_figsize((4.5, 3.5))
d2l.plt.scatter(*X_tgt.T, s=2, c='C1', label='target')
d2l.plt.scatter(*X_src.T, s=np.clip(beta, 0.2, 20), c='C0',
                label=r'source, area $\propto \beta$')
d2l.plt.plot(x1, 0.5 * x1**2 - 1, 'k--', label='true boundary')
for name, fmt in [('unweighted', 'C2'), ('weighted', 'C3')]:
    (w1, w2), b = models[name]
    d2l.plt.plot(x1, -(w1 * x1 + b) / w2, fmt, label=name)
d2l.plt.xlabel('$x_1$'), d2l.plt.ylabel('$x_2$'), d2l.plt.ylim(-3, 5)
d2l.plt.legend();
```

Look at the result: on the shifted target cloud, unweighted training scores only $\sim 50\%$–$60\%$ (worse than always guessing the majority class at $\sim 70\%$), whereas importance reweighting tilts the linear decision boundary along the right arm of the parabola and boosts target accuracy to $\sim 95\%$ using *zero* target labels.

It would be wrong to conclude that we should always reweight under covariate shift. Reweighting helped here because a line cannot follow a parabola: the model is misspecified and has to choose where to be accurate. A model flexible enough to fit $p(y \mid \mathbf{x})$ wherever the source has data gains nothing, since the weighted and the unweighted objective then share the same minimizer (Shimodaira, 2000). Deep networks are close to this regime. Once they are trained to a low training loss, the effect of importance weights fades (Byrd & Lipton, 2019), and on the WILDS collection of real-world shifts, methods designed for distribution shift rarely beat plain empirical risk minimization (Koh et al., 2021). In practice, covariate shift is handled mostly by training on broader data and by fine-tuning on a few labeled target examples.

### Label Shift Correction <a id="subsec_label-shift-correction" name="subsec_label-shift-correction"></a>

Under label shift ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$ while class proportions $p_T(y) \neq p_S(y)$ shift), the exact same importance-weighting identity weights each source example of class $y$ by the class-prior ratio $\beta(y) = p_T(y) / p_S(y)$. Since $p_S(y)$ is known from the training labels, the only challenge is estimating the target class proportions $\mathbf{p}_T \in \mathbb{R}^q$ from *unlabeled* target data.

#### Estimating Target Proportions via the Confusion Matrix <a id="estimating-target-proportions-via-the-confusion-matrix" name="estimating-target-proportions-via-the-confusion-matrix"></a>

Let $\mathbf{C} \in \mathbb{R}^{q \times q}$ be our source classifier's column-normalized confusion matrix from [Section 3.3](#sec_softmax_scratch), with entries $C_{ij} = P_S(\hat{c} = i \mid y = j)$ estimated on labeled source validation data. Because $\hat{c}$ is a function of $\mathbf{x}$ alone and $p(\mathbf{x} \mid y)$ is invariant under label shift, $P_T(\hat{c} = i \mid y = j) = C_{ij}$ holds on the target domain as well. By the law of total probability, the vector $\boldsymbol{\mu} \in \mathbb{R}^q$ of predicted class frequencies on the unlabeled target inputs satisfies (Saerens et al., 2002; Lipton et al., 2018)

$$
\begin{aligned}
\mu_i &= \sum_{j=1}^q P(\hat{c} = i \mid y = j)\, p_T(y = j) = \sum_{j=1}^q C_{ij}\, p_T(y = j), \\
\textrm{or} \quad \mathbf{C}\, \mathbf{p}_T &= \boldsymbol{\mu}.
\end{aligned}
$$

<p align="right">(3.6.3)</p>

<a id="eq_label-shift-system" name="eq_label-shift-system"></a>

Whenever $\mathbf{C}$ is invertible (which is guaranteed if the classifier gets more than half of each class right, $C_{jj} > 1/2$; see Exercise [The label shift system](#ex_environment-and-distribution-shift-label-shift-system)), solving the $q \times q$ linear system $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recovers the unknown target class proportions without a single target label. Furthermore, if the source classifier's probabilities approximate the source posterior $p_S(y \mid \mathbf{x})$ (a stronger requirement than the top-class calibration of [Section 3.4](#sec_classification)), Bayes' rule adapts its predictions to the target domain immediately, without retraining, by adding the log-prior shift $\log(\hat{p}_T(y) / p_S(y))$ to each class's logit.

Let us test confusion-matrix inversion and Bayes logit adjustment on Fashion-MNIST. We first train `d2l.SoftmaxRegression` on the balanced training split and collect its validation logits `O`, labels `y`, and predicted classes `pred = O.argmax(axis=1)`:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist" name="environment-and-distribution-shift-label-shift-on-fashion-mnist"></a>

```python
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
pred = O.argmax(axis=1)
```

Next, we randomly partition the $10{,}000$ validation examples into a $5{,}000$-image source validation set `src` (used to estimate the column-normalized $10 \times 10$ confusion matrix `C`) and a target pool `pool` from which we draw a skewed target set `tgt` where $50\%$ of all garments are shirts ($400$ shirts and $45$ of each other class), then solve `p_hat = np.linalg.solve(C, mu)` from the unlabeled target prediction frequencies `mu`:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist-2" name="environment-and-distribution-shift-label-shift-on-fashion-mnist-2"></a>

```python
perm = rng.permutation(len(y))
src, pool = perm[:5000], perm[5000:]  # Source validation set; target pool
C = np.zeros((10, 10))
np.add.at(C, (pred[src], y[src]), 1)  # The confusion matrix of the source
C /= C.sum(axis=0, keepdims=True)     # Each column sums to 1
counts = np.full(10, 45)
counts[6] = 400                       # Half of the target images are shirts
p_T = counts / counts.sum()
tgt = np.concatenate([rng.choice(pool[y[pool] == j], counts[j], replace=False)
                      for j in range(10)])
mu = np.bincount(pred[tgt], minlength=10) / len(tgt)  # Needs no labels
p_hat = np.linalg.solve(C, mu)
for j, name in enumerate(data.text_labels(range(10))):
    print(f'{name:10s} true {p_T[j]:.2f}, predicted {mu[j]:.3f}, '
          f'estimated {p_hat[j]:.3f}')
```

Finally, we adapt the classifier's predictions to the estimated target distribution by adding the log-prior shift `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)` to the target logits `O[tgt]` and comparing target accuracy before and after adjustment:

<a id="environment-and-distribution-shift-label-shift-on-fashion-mnist-3" name="environment-and-distribution-shift-label-shift-on-fashion-mnist-3"></a>

```python
log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)  # log p_T(y) - log p_S(y)
accuracy = lambda O: (O.argmax(axis=1) == y[tgt]).mean()
print(f'target accuracy: {accuracy(O[tgt]):.3f} as trained, '
      f'{accuracy(O[tgt] + log_w):.3f} adapted to the estimated proportions')
```

Even though the raw classifier predicts "shirt" on only $\sim 20\%$–$40\%$ of the target images (spilling the rest into look-alike tops), $\mathbf{C}^{-1}\boldsymbol{\mu}$ unscrambles that confusion to recover a shirt proportion near the true $0.50$ (typically within a few hundredths, occasionally off by almost a tenth), and adding $\log(\hat{\mathbf{p}}_T / 0.1)$ to the logits lifts target accuracy by roughly 5 to 15 percentage points with zero target labels and zero gradient steps.

### Concept Shift and Feedback <a id="concept-shift-and-feedback" name="concept-shift-and-feedback"></a>

When *concept shift* alters $p(y \mid \mathbf{x})$ itself, historical labels are outdated and no importance reweighting of old data can teach the new labeling rule; continuous monitoring on a trickle of freshly labeled examples and periodic fine-tuning or retraining are essential.

Even more care is needed when a model's predictions trigger *actions that reshape future training data* (*performative prediction* and *feedback loops*). In predictive policing ([Figure: A runaway feedback loop in predictive policing: model predictions…](#fig_mdl-clf-feedback-loop)), dispatching extra patrols to neighborhoods with high predicted crime causes more incidents to be recorded there; feeding those biased arrest records back into the next training round reinforces the forecast in a runaway loop. Breaking or auditing such loops requires randomized exploration or independent data collection, crossing from passive supervised learning into *reinforcement learning* ([Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning)).

![A runaway feedback loop in predictive policing: model predictions steer patrol allocation, patrol presence determines where incidents are observed, and logged incidents become the next training dataset.](img/mdl-clf-feedback-loop.svg)

<a id="fig_mdl-clf-feedback-loop" name="fig_mdl-clf-feedback-loop"></a>

### Summary <a id="summary-6" name="summary-6"></a>

Adapting to an unlabeled deployment environment is impossible without a structural invariance connecting source $p_S(\mathbf{x}, y)$ and target $p_T(\mathbf{x}, y)$, factored either as covariate shift ($p(y \mid \mathbf{x})$ fixed while $p(\mathbf{x})$ drifts), label shift ($p(\mathbf{x} \mid y)$ fixed while $p(y)$ drifts), or concept shift ($p(y \mid \mathbf{x})$ drifts). Under covariate shift with overlapping support, weighting source losses by $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$—estimated by a logistic domain classifier separating source from unlabeled target inputs—aligns misspecified models with the target risk. Under label shift, inverting the source confusion matrix via $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ recovers target class proportions from unlabeled target predictions and adapts calibrated logits directly by adding $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$. When concept shift or decision-driven feedback loops alter the environment itself, passive reweighting is not enough: deployed systems need fresh target labels and independent exploration.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Missing support.** Suppose that $p_S(\mathbf{x}) = 0$ on a region
   $\mathcal{A}$ of inputs that has probability $\pi > 0$ under the target,
   and that $p_S(\mathbf{x}) > 0$ everywhere else. Define
   $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ outside
   $\mathcal{A}$.
    1. Show that the weighted source risk
       $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$
       equals the target risk with the contribution of $\mathcal{A}$
       removed. Write the missing term as $\pi$ times a conditional
       expectation.
    1. Explain why no choice of weights on source examples can recover the
       missing term. Construct two models that agree outside
       $\mathcal{A}$ and have the same weighted source risk but different
       target risks.

1. <a id="ex_environment-and-distribution-shift-when-reweighting-fails" name="ex_environment-and-distribution-shift-when-reweighting-fails"></a>[code] **When reweighting fails.** The code of
   [Covariate Shift Correction](#subsec_covariate-shift-correction) (`fit_logreg`, `X_src`,
   `X_tgt`, `label`) places the target mean at $(2, 0)$. Sweep the target
   mean over $(s, 0)$ for $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$, keeping
   $n = 1000$ and the labeling rule fixed.
    1. For each $s$, report the accuracy of the domain classifier $h$ on
       held-out pooled data, and interpret its growth with $s$ in terms of
       how detectable the shift is.
    1. For each $s$, record the target accuracy of the unweighted,
       weighted, and clipped ($c = 5$) models, and of always predicting the
       most common target class. Explain why target accuracy alone cannot
       show whether reweighting worked at large $s$.

1. <a id="ex_environment-and-distribution-shift-label-shift-system" name="ex_environment-and-distribution-shift-label-shift-system"></a>**The label shift system.** Let $\mathbf{C}$ be the column-normalized
   confusion matrix of [Eq. 3.6.3](#eq_label-shift-system).
    1. Show that $\mathbf{C}$ is invertible whenever $C_{jj} > \frac{1}{2}$
       for every class $j$. Hint: suppose that $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$
       for some $\mathbf{v} \neq \mathbf{0}$, look at the column $j$ for
       which $|v_j|$ is largest, and use that the column sums to 1.
    1. Give an example of a classifier for which $\mathbf{C}$ is singular,
       and describe what $\boldsymbol{\mu}$ can still reveal about
       $\mathbf{p}_T$ in that case.
    1. For two classes, show that an error $\delta$ in the fraction
       $\mu_1$ of positive predictions changes the estimated fraction of
       positives by $\delta/(C_{11} - C_{10})$. Using the standard error
       $\sqrt{\mu_1 (1 - \mu_1)/m}$ of a fraction estimated from $m$ target
       inputs, find how many target inputs the screening example needs for
       a standard error of 0.01 in the estimated fraction of sick patients.
       Repeat for a weaker test with $C_{11} = 0.6$ and $C_{10} = 0.4$ on
       the same population.

1. <a id="ex_environment-and-distribution-shift-learned-true-weights" name="ex_environment-and-distribution-shift-learned-true-weights"></a>[code] **Learned versus true weights.** ● Reuse the sweep of exercise
   [When reweighting fails](#ex_environment-and-distribution-shift-when-reweighting-fails)
   over target means $(s, 0)$.
    1. Derive the true log-ratio $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ as
       a function of $s$, and compare it with the learned $h$ at each $s$.
       Explain how the domain classifier can reach high accuracy at large
       $s$ while $h$ is far from the true log-ratio.
    1. Show that under the source the true weights satisfy
       $\mathbb{E}[\beta(\mathbf{x})] = 1$ and $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$, so
       that for large $n$ their effective sample size is about
       $n e^{-s^2}$. Evaluate this for $n = 1000$ and $s = 1, 2, 3$.
    1. For each $s$, compute the effective sample size of the true weights
       and of the learned weights on the actual source sample. Explain why
       at $s = 2$ the sample value is usually much larger than
       $1000\, e^{-4} \approx 18$, and what this means for judging the
       reliability of a reweighted fit from the sample alone. Does clipping
       at $c = 5$ repair the shortage?

1. **Shift assumptions from unlabeled data.** ● In a binary source domain,
   $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$, and the scalar input satisfies
   $x \mid y = 1 \sim \mathcal{N}(1, 1)$ and
   $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. Hence
   $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. Unlabeled target inputs follow
   the mixture

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Assume label shift. Give $p_T(y = 1)$ and the threshold on $x$ of
       the Bayes-optimal target classifier.
    1. Assume instead covariate shift with the same $p_T(x)$. Compute
       $p_T(y = 1)$ numerically and give the Bayes-optimal threshold.
    1. Use your results to explain why no statistic of the unlabeled
       target sample can decide which of the two corrections of this
       section applies.

[Discussions](https://d2l.discourse.group/t/105)
