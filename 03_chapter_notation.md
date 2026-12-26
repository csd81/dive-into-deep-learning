# Notation <a id="chap_notation" name="chap_notation"></a>

## Table of Contents

- [Numerical Objects](#numerical-objects)
- [Set Theory](#set-theory)
- [Functions and Operators](#functions-and-operators)
- [Linear Algebra](#linear-algebra)
- [Calculus](#calculus)
- [Probability and Information Theory](#probability-and-information-theory)
- [Data, Models, and Training](#data-models-and-training)
- [Attention and Transformers](#attention-and-transformers)
- [State Space Models](#state-space-models)
- [Reinforcement Learning](#reinforcement-learning)
- [Generative Adversarial Networks](#generative-adversarial-networks)
- [Diffusion Models](#diffusion-models)


Clear, consistent notation makes it much easier to connect mathematical ideas to code across a book that spans linear algebra, calculus, probability, optimization, and modern neural architectures. Throughout this book, we adhere to a uniform typographic hierarchy: lowercase italic letters ($x$) denote scalars, bold lowercase letters ($\mathbf{x}$) denote vectors, bold uppercase letters ($\mathbf{X}$) denote matrices, sans-serif uppercase letters ($\mathsf{X}$) denote higher-order tensors, calligraphic letters ($\mathcal{X}$) denote sets, and uppercase italic letters ($X$) denote random variables.

In the reference lists below, the indefinite article *"a"* indicates a general typographic convention (for example, "$x$: a scalar" means that lowercase italic letters generally represent scalars), whereas the definite article *"the"* indicates a symbol with a specific fixed meaning, such as "$\mathbb{R}$: the set of real numbers".

Because the alphabet is finite, a few standard letters carry more than one meaning across subfields. In every case, the syntactic form and context of the symbol disambiguate it: for example, the sigmoid function $\sigma(\cdot)$ takes a parenthesized argument, a standard deviation $\sigma\_X$ carries a random variable as a subscript, a singular value $\sigma\_i(\mathbf{X})$ is indexed and applied to a matrix, and the noise schedule $\sigma\_t$ of a diffusion model is indexed by time $t$. We note potential ambiguities explicitly below. Chapters that introduce a larger domain-specific vocabulary also open with a dedicated notation table, including optimization ([Table: Symbols of the optimization chapter](32_chapter_mdl-optimization-01-notation.md#tab_mdl-opt-notation)), information theory ([Table: Symbols of the information theory chapter](34_chapter_mdl-information-theory-01-entropy-cross-entropy-and-kl-divergence.md#tab_mdl-it-notation)), dynamics ([Table: Notation for the dynamics chapter](35_chapter_mdl-dynamics-01-notation.md#tab_mdl-dyn-notation)), reinforcement learning ([Table: Symbols of the reinforcement-learning chapters](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#tab_rl_notation)), generative adversarial networks ([Table: Notation used in this chapter](22_chapter_generative-adversarial-networks-01-notation.md#tab_gan_notation)), and diffusion models ([Table: Notation of the diffusion chapter](23_chapter_diffusion-models-01-denoising-and-the-score.md#tab_diffusion-notation)). The final sections of this chapter summarize the core notation for several advanced topics.

## Numerical Objects <a id="numerical-objects" name="numerical-objects"></a>

* $x$: a scalar
* $\mathbf{x}$: a vector (by default a column vector)
* $(x\_1, \ldots, x\_n)$: the column vector with entries $x\_1, \ldots, x\_n$ written inline; a matrix row is written the same way in running text, as in "the rows $(0, 1, 2)$ and $(3, 4, 5)$"
* $\mathbf{X}$: a matrix
* $\mathsf{X}$: a tensor with more than two axes
* $\mathbf{I}$: the identity matrix of a contextually determined dimension (a square matrix with $1$ on the main diagonal and $0$ everywhere else)
* $\mathbf{0}$, $\mathbf{1}$: the vectors of all zeros and all ones of a contextually determined dimension
* $x\_i$: the $i^\textrm{th}$ element of vector $\mathbf{x}$
* $x\_{ij}$, $[\mathbf{X}]\_{i,j}$: the element of matrix $\mathbf{X}$ at row $i$ and column $j$

## Set Theory <a id="set-theory" name="set-theory"></a>

* $\mathcal{X}$: a set
* $\mathbb{R}$: the set of real numbers
* $\mathbb{R}^n$: the set of $n$-dimensional real vectors
* $\mathbb{R}^{a\times b}$: the set of real matrices with $a$ rows and $b$ columns
* $|\mathcal{X}|$: the cardinality (number of elements) of set $\mathcal{X}$
* $\mathcal{A}\cup\mathcal{B}$: the union of sets $\mathcal{A}$ and $\mathcal{B}$
* $\mathcal{A}\cap\mathcal{B}$: the intersection of sets $\mathcal{A}$ and $\mathcal{B}$
* $\mathcal{A}\setminus\mathcal{B}$: the set difference (the elements of $\mathcal{A}$ that do not belong to $\mathcal{B}$)

## Functions and Operators <a id="functions-and-operators" name="functions-and-operators"></a>

* $f(\cdot)$: a function
* $\log(\cdot)$: the natural logarithm (base $e$)
* $\log\_2(\cdot)$: the base-$2$ logarithm
* $\exp(\cdot)$: the exponential function
* $\sigma(\cdot)$: the logistic sigmoid function, $\sigma(x) = 1/(1 + e^{-x})$
* $\mathrm{softmax}(\mathbf{o})$: the softmax vector with entries $\exp(o\_i) / \sum\_j \exp(o\_j)$
* $\mathbf{1}(\cdot)$: the indicator function, equal to $1$ when its Boolean argument is true and $0$ otherwise (distinguished from the all-ones vector $\mathbf{1}$ by taking an argument)
* $\mathrm{argmax}\_x f(x)$, $\mathrm{argmin}\_x f(x)$: a value of $x$ that maximizes or minimizes $f(x)$
* $\sum$: summation over a collection of elements
* $\prod$: product over a collection of elements
* $O(\cdot)$: an asymptotic upper bound up to a constant factor, as in a cost of $O(n^2)$ operations
* $\propto$: proportional to (the two sides differ by a constant factor independent of the variable of interest)
* $\stackrel{\textrm{def}}{=}$: equality by definition of the symbol on the left-hand side

## Linear Algebra <a id="linear-algebra" name="linear-algebra"></a>

* $(\cdot)^\top$: the transpose of a vector or matrix
* $\mathbf{X}^{-1}$: the inverse of square matrix $\mathbf{X}$
* $\mathbf{X}^{+}$: the Moore–Penrose pseudoinverse of matrix $\mathbf{X}$
* $\langle \mathbf{x}, \mathbf{y} \rangle$: the inner (dot) product of vectors $\mathbf{x}$ and $\mathbf{y}$, also written $\mathbf{x}^\top \mathbf{y}$
* $\odot$: the Hadamard (elementwise) product
* $[\cdot, \cdot]$: concatenation of vectors or matrices
* $\\|\cdot\\|\_p$: the $\ell\_p$ vector norm
* $\\|\cdot\\|$: the Euclidean ($\ell\_2$) norm
* $\\|\mathbf{X}\\|\_2$: the spectral (operator) norm of matrix $\mathbf{X}$, equal to its largest singular value
* $\\|\mathbf{X}\\|\_F$: the Frobenius norm of matrix $\mathbf{X}$, equal to the $\ell\_2$ norm of its entries
* $\\|\mathbf{X}\\|\_\ast$: the nuclear (trace) norm of matrix $\mathbf{X}$, equal to the sum of its singular values
* $\mathrm{diag}(\mathbf{x})$: the diagonal matrix with the entries of vector $\mathbf{x}$ on its main diagonal
* $\mathrm{rank}\mathbf{X}$, $\mathrm{tr}\mathbf{X}$, $\det\mathbf{X}$: the rank, trace, and determinant of matrix $\mathbf{X}$
* $\lambda\_i$, $\lambda\_{\max}(\mathbf{X})$: an eigenvalue of a square matrix, and the largest eigenvalue of a symmetric matrix $\mathbf{X}$
* $\sigma\_i(\mathbf{X})$: the $i^\textrm{th}$ largest singular value of matrix $\mathbf{X}$ (not to be confused with the sigmoid function $\sigma(\cdot)$)
* $\kappa(\mathbf{X})$: the condition number of matrix $\mathbf{X}$, equal to the ratio of its largest to its smallest nonzero singular value
* $\rho(\mathbf{X})$: the spectral radius of a square matrix $\mathbf{X}$, equal to the largest absolute value (modulus) among its eigenvalues (not to be confused with the correlation coefficient $\rho(X, Y)$ below)
* $\mathbf{X}\succeq 0$, $\mathbf{X}\succ 0$: the symmetric matrix $\mathbf{X}$ is positive semidefinite ($\mathbf{X}\succeq 0$) or positive definite ($\mathbf{X}\succ 0$)

## Calculus <a id="calculus" name="calculus"></a>

* $\frac{dy}{dx}$, $f'(x)$: the derivative of $y$ with respect to $x$, and the derivative of $f$ evaluated at $x$
* $\frac{\partial y}{\partial x}$: the partial derivative of $y$ with respect to $x$
* $\nabla\_{\mathbf{x}} y$: the gradient of scalar $y$ with respect to vector $\mathbf{x}$
* $\mathbf{J}$, $\frac{\partial \mathbf{f}}{\partial \mathbf{x}}$: the Jacobian matrix of vector-valued function $\mathbf{f}$ with respect to $\mathbf{x}$
* $\nabla^2 f$: the Hessian matrix of $f$, containing its second-order partial derivatives
* $\nabla \cdot \mathbf{f}$, $\Delta f$: the divergence of vector field $\mathbf{f}$ and the Laplacian of scalar function $f$
* $\int\_a^b f(x) \\,dx$: the definite integral of $f$ from $a$ to $b$ with respect to $x$
* $\int f(x) \\,dx$: the indefinite integral (antiderivative) of $f$ with respect to $x$

## Probability and Information Theory <a id="probability-and-information-theory" name="probability-and-information-theory"></a>

* $X$: a random variable
* $P$: a probability distribution
* $X \sim P$: the random variable $X$ follows distribution $P$
* $P(X=x)$: the probability assigned to the event that random variable $X$ takes the value $x$
* $P(X \mid Y)$: the conditional probability distribution of $X$ given $Y$
* $p(\cdot)$: a probability density function (PDF) or probability mass function (PMF) associated with distribution $P$
* $\mathbb{E}[X]$: the expectation of random variable $X$
* $\mathbb{E}\_{x \sim P}[f(x)]$: the expectation of $f(x)$ when $x$ is drawn from distribution $P$
* $X \perp Y$: random variables $X$ and $Y$ are statistically independent
* $X \perp Y \mid Z$: random variables $X$ and $Y$ are conditionally independent given $Z$
* $\sigma$, $\sigma\_X$: a standard deviation in general, and the standard deviation of random variable $X$ in particular
* $\textrm{Var}(X)$: the variance of random variable $X$, equal to $\sigma^2\_X$
* $\textrm{Cov}(X, Y)$: the covariance of random variables $X$ and $Y$
* $\boldsymbol{\Sigma}$: a covariance matrix
* $\rho(X, Y)$: the Pearson correlation coefficient between $X$ and $Y$, equal to $\frac{\textrm{Cov}(X, Y)}{\sigma\_X \sigma\_Y}$
* $\mathcal{N}(\mu, \sigma^2)$: the univariate Gaussian (normal) distribution with mean $\mu$ and variance $\sigma^2$; $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ denotes its multivariate form
* $H(X)$, $h(X)$: the Shannon entropy of a discrete random variable $X$, and the differential entropy of a continuous random variable $X$
* $I(X; Y)$: the mutual information between random variables $X$ and $Y$
* $D\_{\textrm{KL}}(P\\|Q)$: the Kullback–Leibler (KL) divergence (relative entropy) from distribution $P$ to distribution $Q$

## Data, Models, and Training <a id="data-models-and-training" name="data-models-and-training"></a>

* $n$: the number of examples in a dataset
* $d$: the number of input features (dimensionality of an example)
* $\mathbf{x}^{(i)}$, $y^{(i)}$: the feature vector and target label of the $i^\textrm{th}$ example
* $\mathcal{D}$: a dataset, such as $\\{(\mathbf{x}^{(i)}, y^{(i)})\\}\_{i=1}^n$
* $\mathbf{X} \in \mathbb{R}^{n \times d}$: a design matrix or minibatch matrix, arranged with one example per row
* $\mathcal{B}$: a minibatch of examples, of size $|\mathcal{B}|$
* $\hat{y}$: a model's prediction of target $y$
* $\mathbf{w}$, $b$: the weight vector and scalar bias of a linear model
* $\mathbf{W}^{(\ell)}$, $\mathbf{b}^{(\ell)}$: the weight matrix and bias vector of layer $\ell$, as in $\mathbf{W}^{(1)}$
* $\theta$, $\boldsymbol{\theta}$: the parameters of a model (written in bold $\boldsymbol{\theta}$ when collected into a single vector)
* $l$, $\ell$: a per-example loss function
* $L$: the empirical loss averaged over a dataset or minibatch
* $\eta$: the learning rate (step size) of a gradient-based optimizer
* $\lambda$: the regularization strength of an $\ell\_2$ weight-decay penalty $\frac{\lambda}{2}\\|\mathbf{w}\\|^2$
* $t$, $T$: a discrete or continuous time step $t$, and the total length $T$ of a sequence
* $\mathbf{x}\_t$, $\mathbf{h}\_t$: the input and hidden state at time step $t$

## Attention and Transformers <a id="attention-and-transformers" name="attention-and-transformers"></a>

These symbols are introduced in [Chapter 10](16_chapter_attention.md#chap_attention) and used throughout [Chapter 11](17_chapter_transformers.md#chap_transformers) and the chapters that build on it.

* $\mathbf{q}$, $\mathbf{k}\_i$, $\mathbf{v}\_i$: a query vector, and the key and value vectors of item $i$ ([Section 10.1](16_chapter_attention-01-queries-keys-and-values.md#sec_queries-keys-values))
* $a(\mathbf{q}, \mathbf{k})$: an attention scoring function, such as $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ for scaled dot-product attention
* $\alpha(\mathbf{q}, \mathbf{k}\_i)$: the attention weight assigned to key $i$, obtained by applying the softmax function to the scores across all keys
* $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$: the stacked matrices of $n$ queries, $m$ keys, and $m$ values (one per row), which scaled dot-product attention maps to $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\\,\mathbf{V}$ ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions))
* $d$, $d\_v$: the dimension (width) of queries and keys ($d$), and of values ($d\_v$)
* $H$, $d\_h$: the number of attention heads and the per-head dimension, $d\_h = d/H$ ([Section 10.3](16_chapter_attention-01-queries-keys-and-values.md#sec_multihead-attention))

## State Space Models <a id="state-space-models" name="state-space-models"></a>

These symbols are introduced in [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn).

* $\mathbf{A}$, $\mathbf{B}$, $\mathbf{C}$, $D$: the state transition matrix, input projection, output readout, and feedthrough (skip) term of a state space model ([Continuous-Time Dynamics](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_state-space))
* $N$: the latent state dimension per channel
* $\lambda\_n$: the $n^\textrm{th}$ diagonal entry (rate) of a diagonal state matrix, whose corresponding state component decays by $e^{\Delta \lambda\_n}$ per step
* $\Delta$, $\Delta\_t$: the discretization step size ([Discretization](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#subsec_zoh)), and its input-dependent (selective) counterpart in Mamba ([Section 12.5](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_mamba))
* $\mathbf{S}\_t \in \mathbb{R}^{d\_v \times d\_k}$: a matrix-valued recurrent state updated via outer products $\mathbf{v}\_t \mathbf{k}\_t^\top$ and read with a query $\mathbf{q}\_t$ ([Section 12.6](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_matrix-state)); here the key dimension is written $d\_k$ alongside the value dimension $d\_v$
* $\beta\_t$: the write strength (learning rate) of the delta update rule ([Section 12.7](18_chapter_recurrent-modern-02-selective-state-space-models.md#sec_deltanet))

## Reinforcement Learning <a id="reinforcement-learning" name="reinforcement-learning"></a>

These symbols are used across [Chapter 14](20_chapter_reinforcement-learning.md#chap_reinforcement_learning) and [Chapter 15](21_chapter_deep-reinforcement-learning.md#chap_deep_rl); [Table: Symbols of the reinforcement-learning chapters](20_chapter_reinforcement-learning-01-resources-and-further-reading.md#tab_rl_notation) provides a complete listing along with the section where each symbol is defined.

* $\mathcal{S}$, $\mathcal{A}$: the state space and action space
* $s\_t$, $a\_t$, $r\_t$: the state, action, and scalar reward at time step $t$
* $P(s' \mid s, a)$: the Markov transition kernel giving the probability of transitioning to state $s'$ from state $s$ under action $a$
* $r(s, a)$: the expected immediate reward for taking action $a$ in state $s$
* $\gamma$: the discount factor, $\gamma \in [0, 1)$
* $\tau$, $R(\tau)$: a trajectory $(s\_0, a\_0, r\_0, s\_1, \ldots)$ and its discounted return $R(\tau) = \sum\_t \gamma^t r\_t$
* $\pi(a \mid s)$: a stochastic policy giving the probability of selecting action $a$ in state $s$; for a deterministic policy, $\pi(s)$ denotes the chosen action
* $\pi\_\theta$, $J(\theta)$: a parameterized policy with parameters $\theta$, and its expected discounted return
* $V^\pi(s)$, $Q^\pi(s, a)$: the state-value and action-value functions under policy $\pi$ (the expected return starting from state $s$, and starting from state $s$ after taking action $a$)
* $V^\ast$, $Q^\ast$: the optimal state-value and action-value functions
* $A^\pi(s, a)$: the advantage function, $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$
* $\delta\_t$: the temporal-difference (TD) error at step $t$
* $\epsilon$: the exploration probability in $\epsilon$-greedy action selection

## Generative Adversarial Networks <a id="generative-adversarial-networks" name="generative-adversarial-networks"></a>

These symbols belong to [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans); [Table: Notation used in this chapter](22_chapter_generative-adversarial-networks-01-notation.md#tab_gan_notation) lists every symbol along with its defining section and common alternatives in the literature.

* $p$, $q$, $m$: the true data density, the generator's model density, and their equal mixture $m = \tfrac12(p + q)$
* $x \sim p$, $x' \sim q$: a real sample drawn from the data distribution and a synthetic sample drawn from the generator
* $y$: the binary source label of a sample ($y = 1$ for real data and $y = 0$ for generated samples)
* $z$, $G$: the latent noise variable and the generator network, producing $x' = G(z)$
* $D$: the critic's (or discriminator's) realness logit, so that $\sigma(D(x))$ represents the estimated probability that sample $x$ is real
* $V$: the value function of the minimax log-loss game
* $\rho = p/q$, $\lambda = \log \rho$: the likelihood ratio (density ratio) and log-density ratio
* $\eta = p/(p + q)$: the Bayes-optimal class posterior probability that a sample is real (note that within [Chapter 16](22_chapter_generative-adversarial-networks.md#chap_gans), the optimizer step size is written $h$ rather than $\eta$)
* $f$, $D\_f$: a divergence function and its $f$-divergence
* $\Phi$, $d\_{\mathrm{Rp}}$: the pairing (relativistic) objective and its value at the optimal critic
* $\gamma$, $R\_1$, $R\_2$: the gradient-penalty weight and the zero-centered gradient penalties evaluated on real data ($R\_1$) and generated samples ($R\_2$)
* $c$: a conditioning variable, such as a class label or text prompt

## Diffusion Models <a id="diffusion-models" name="diffusion-models"></a>

These symbols belong to [Chapter 17](23_chapter_diffusion-models.md#chap_diffusion) and match the conventions of [Chapter 38](35_chapter_mdl-dynamics.md#chap_mdl-dynamics) ([Table: Notation for the dynamics chapter](35_chapter_mdl-dynamics-01-notation.md#tab_mdl-dyn-notation)). Throughout this book, we use a single unified time direction: clean data reside at $t = 0$, pure noise resides at $t = 1$, and generative samplers integrate backward from $t = 1$ down to $t = 0$. (Note that some flow-matching papers reverse this convention; see [Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths).) The chapter collects its symbols, with the notations papers use for them, in [Table: Notation of the diffusion chapter](23_chapter_diffusion-models-01-denoising-and-the-score.md#tab_diffusion-notation).

* $\mathbf{x}\_0$, $\boldsymbol{\epsilon}$: a clean data point and an independent standard Gaussian noise vector, $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
* $\mathbf{x}\_t = \alpha\_t \mathbf{x}\_0 + \sigma\_t \boldsymbol{\epsilon}$: the noisy state at time $t \in [0, 1]$ along a Gaussian probability path
* $\alpha\_t$, $\sigma\_t$: the signal and noise schedule coefficients along the path (distinct from a learning rate or the standard deviation of the data)
* $\bar\alpha\_t = \alpha\_t^2$, $\beta(t)$: the squared signal coefficient of the variance-preserving path and its rate ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths))
* $k$, $T$, $\beta\_k$: a step of the DDPM chain, the number of steps, and the variance added at step $k$ ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths))
* $\lambda\_t = \log(\alpha\_t^2 / \sigma\_t^2)$: the log signal-to-noise ratio (log-SNR), which decreases monotonically from $+\infty$ at clean data ($t=0$) to $-\infty$ at pure noise ($t=1$)
* $p\_t$, $\nabla \log p\_t$: the marginal density of $\mathbf{x}\_t$ at time $t$ and its score function
* $\hat{\mathbf{x}}\_0$, $\hat{\boldsymbol{\epsilon}}$: the posterior expectations $\mathbb{E}[\mathbf{x}\_0 \mid \mathbf{x}\_t]$ and $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}\_t]$ predicted by a denoising network
* $\mathbf{u}\_t$, $\mathbf{u}\_{\boldsymbol{\theta}}$, $\hat{\mathbf{u}}$: the probability-flow velocity field that transports samples along the path, a neural network parameterized by $\boldsymbol{\theta}$ trained to approximate it, and that network's predicted velocity
* $\bar{\mathbf{x}} = \mathbf{x}\_t / \alpha\_t$, $\bar\sigma = \sigma\_t / \alpha\_t$: the coordinates in which every Gaussian path reads $\bar{\mathbf{x}} = \mathbf{x}\_0 + \bar\sigma \boldsymbol{\epsilon}$ and the samplers take their steps ([Section 17.3](23_chapter_diffusion-models-02-sampling-by-integration.md#sec_diffusion-integration)); here the bar means division by $\alpha\_t$, not the square it denotes in $\bar\alpha\_t = \alpha\_t^2$
* $\mathbf{v} = \alpha\_t \boldsymbol{\epsilon} - \sigma\_t \mathbf{x}\_0$: the target vector in $\mathbf{v}$-prediction ([Section 17.2](23_chapter_diffusion-models-01-denoising-and-the-score.md#sec_diffusion-gaussian-paths))
* $\tilde{\mathbf{u}}$: the classifier-free guided velocity field ([Classifier-Free Guidance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-images-guided))
* $\bar{\mathbf{u}}(\mathbf{x}\_t, s, t)$, $\mathbf{u}\_{\textrm{ref}}$: the average velocity between times $t$ and $s$, and the reference velocity (either a teacher model's prediction $\hat{\mathbf{u}}$ or the conditional velocity $\boldsymbol{\epsilon} - \mathbf{x}\_0$) used in few-step distillation losses ([Section 17.8](23_chapter_diffusion-models-04-latent-diffusion-and-transformers.md#sec_diffusion-few-step))
* $c$, $\gamma$: a conditioning signal and the guidance scale ([Classifier-Free Guidance](23_chapter_diffusion-models-02-sampling-by-integration.md#subsec_diffusion-images-guided))

[Discussions](https://d2l.discourse.group/t/25)
