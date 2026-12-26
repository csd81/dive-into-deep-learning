# Optimization <a id="chap_mdl-optimization" name="chap_mdl-optimization"></a>

## Table of Contents

- [Notation](32_chapter_mdl-optimization-01-notation.md#notation)
- [Gradient Descent and Curvature](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization)
  - [Descent Directions and Smoothness](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-gd-smoothness)
    - [The Steepest Direction](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-descent-directions)
    - [Smoothness and the Descent Lemma](32_chapter_mdl-optimization-01-notation.md#smoothness-and-the-descent-lemma)
    - [Stationary Points Without Convexity](32_chapter_mdl-optimization-01-notation.md#stationary-points-without-convexity)
    - [Backtracking Line Search](32_chapter_mdl-optimization-01-notation.md#backtracking-line-search)
    - [Relaxed Smoothness and Gradient Clipping](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-relaxed-smoothness)
  - [The Quadratic Model and the Condition Number](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-quadratic-model)
    - [Ill-Conditioned Valleys](32_chapter_mdl-optimization-01-notation.md#ill-conditioned-valleys)
    - [Per-Mode Contraction and the Stability Ceiling](32_chapter_mdl-optimization-01-notation.md#per-mode-contraction-and-the-stability-ceiling)
    - [The Optimal Step](32_chapter_mdl-optimization-01-notation.md#the-optimal-step)
    - [The Edge of Stability](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-edge-of-stability)
    - [From Quadratics to Convex Functions](32_chapter_mdl-optimization-01-notation.md#from-quadratics-to-convex-functions)
  - [Momentum and Acceleration](32_chapter_mdl-optimization-01-notation.md#subsec_mdl-momentum-acceleration)
    - [Heavy-Ball Momentum](32_chapter_mdl-optimization-01-notation.md#heavy-ball-momentum)
    - [The $\sqrt{\kappa}$ Law](32_chapter_mdl-optimization-01-notation.md#the-law)
    - [Nesterov's Look-Ahead](32_chapter_mdl-optimization-01-notation.md#nesterov-s-look-ahead)
  - [Summary](32_chapter_mdl-optimization-01-notation.md#summary)
  - [Exercises](32_chapter_mdl-optimization-01-notation.md#exercises)
- [Curvature Methods: Newton, Quasi-Newton, and Trust Regions](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods)
  - [Newton's Method](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-why-not-newton)
    - [The Newton Step](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-newton-step)
    - [Quadratic Convergence](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#quadratic-convergence)
    - [The Cost of a Step](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-cost-of-a-step)
    - [Saddle Points](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#saddle-points)
  - [Quasi-Newton Methods](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#quasi-newton-methods)
    - [The Secant Method](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-secant-method)
    - [BFGS](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-quasi-newton)
  - [Trust Regions](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-trust-region)
    - [The Subproblem](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-subproblem)
    - [The Trust-Region Step at a Saddle](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-trust-region-step-at-a-saddle)
  - [Summary](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#summary-2)
  - [Exercises](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#exercises-2)
- [Convexity](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity)
  - [Convex Sets](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-convex-sets)
    - [Definition and Examples](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#definition-and-examples)
    - [New Convex Sets from Old](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#new-convex-sets-from-old)
  - [Convex Functions](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-three-lenses)
    - [The Chord Condition](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-chord-condition)
    - [Local Minima Are Global](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subsec_mdl-local-global)
    - [The First-Order Condition](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-first-order-condition)
    - [The Second-Order Condition](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#the-second-order-condition)
    - [A Numerical Check of the Three Tests](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#a-numerical-check-of-the-three-tests)
    - [Strict and Strong Convexity](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#strict-and-strong-convexity)
    - [Subgradients](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#subgradients)
  - [Consequences of Convexity](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-why-convexity-matters)
    - [Jensen's Inequality](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-jensen)
    - [Local and Global Minima](32_chapter_mdl-optimization-03-convexity.md#local-and-global-minima)
    - [Convergence Rates](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-convergence-rates)
  - [Recognizing Convexity](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-recognizing-convexity)
    - [A Calculus of Convex Functions](32_chapter_mdl-optimization-03-convexity.md#a-calculus-of-convex-functions)
    - [Log-Sum-Exp and the Softmax Covariance](32_chapter_mdl-optimization-03-convexity.md#log-sum-exp-and-the-softmax-covariance)
  - [Beyond Convexity](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-beyond-convexity)
    - [Nonconvex Networks](32_chapter_mdl-optimization-03-convexity.md#nonconvex-networks)
    - [The Polyak–Łojasiewicz Condition](32_chapter_mdl-optimization-03-convexity.md#subsec_mdl-pl-condition)
    - [Implicit Bias](32_chapter_mdl-optimization-03-convexity.md#implicit-bias)
  - [Summary](32_chapter_mdl-optimization-03-convexity.md#summary-3)
  - [Exercises](32_chapter_mdl-optimization-03-convexity.md#exercises-3)
- [Stochastic Gradient Methods](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-stochastic-gradient-methods)
  - [Minibatch Gradients](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-stochastic-gradients)
    - [The Cost of a Full Gradient](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#the-cost-of-a-full-gradient)
    - [Unbiasedness and the $1/b$ Law](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#unbiasedness-and-the-1-b-law)
    - [The Noise Floor](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#the-noise-floor)
  - [Step-Size Decay](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-step-size-decay)
    - [The Robbins--Monro Conditions](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#the-robbins-monro-conditions)
    - [The Constant in a $1/k$ Schedule](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#the-constant-in-a-1-k-schedule)
    - [Schedule Shapes under the Exact Recursion](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#schedule-shapes-under-the-exact-recursion)
  - [Rates for a Fixed Budget](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-fixed-budget-rates)
    - [Averaged Iterates on Convex Losses](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#averaged-iterates-on-convex-losses)
    - [Random Iterates on Nonconvex Losses](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#subsec_mdl-nonconvex-sgd)
    - [The Rate on a Single $\tanh$ Neuron](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#the-rate-on-a-single-neuron)
  - [Variance Reduction](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-variance-reduction)
    - [Control Variates](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#control-variates)
    - [SVRG and SAGA](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#svrg-and-saga)
  - [Summary](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#summary-4)
  - [Exercises](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#exercises-4)
- [Adaptive Methods](32_chapter_mdl-optimization-05-adaptive-methods.md#sec_mdl-adaptive-stochastic-methods)
  - [Per-Coordinate Step Sizes](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-per-coordinate)
    - [A Diagonal Quadratic](32_chapter_mdl-optimization-05-adaptive-methods.md#a-diagonal-quadratic)
    - [AdaGrad](32_chapter_mdl-optimization-05-adaptive-methods.md#adagrad)
    - [RMSProp](32_chapter_mdl-optimization-05-adaptive-methods.md#rmsprop)
    - [Adam and Its Bias Correction](32_chapter_mdl-optimization-05-adaptive-methods.md#adam-and-its-bias-correction)
    - [Scale Invariance](32_chapter_mdl-optimization-05-adaptive-methods.md#scale-invariance)
  - [Coordinate Scaling and Its Limits](32_chapter_mdl-optimization-05-adaptive-methods.md#coordinate-scaling-and-its-limits)
    - [Aligned and Rotated Valleys](32_chapter_mdl-optimization-05-adaptive-methods.md#aligned-and-rotated-valleys)
    - [A Convex Counterexample to Adam](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-adam-counterexample)
  - [Decoupled Weight Decay](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-decoupled-weight-decay)
    - [Coupled and Decoupled Decay](32_chapter_mdl-optimization-05-adaptive-methods.md#coupled-and-decoupled-decay)
    - [Fixed Points](32_chapter_mdl-optimization-05-adaptive-methods.md#fixed-points)
  - [Warmup](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-schedules-warmup)
  - [Structured Preconditioners](32_chapter_mdl-optimization-05-adaptive-methods.md#subsec_mdl-preconditioning-ladder)
    - [Kronecker Factors](32_chapter_mdl-optimization-05-adaptive-methods.md#kronecker-factors)
    - [K-FAC, Shampoo and Muon](32_chapter_mdl-optimization-05-adaptive-methods.md#k-fac-shampoo-and-muon)
  - [Summary](32_chapter_mdl-optimization-05-adaptive-methods.md#summary-5)
  - [Exercises](32_chapter_mdl-optimization-05-adaptive-methods.md#exercises-5)
- [Constrained Optimization](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality)
  - [Equality Constraints and Lagrange Multipliers](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-lagrange-multipliers)
    - [Tangency and the Lagrange Condition](32_chapter_mdl-optimization-06-constrained-optimization.md#tangency-and-the-lagrange-condition)
    - [The Lagrangian](32_chapter_mdl-optimization-06-constrained-optimization.md#the-lagrangian)
    - [The Closest Point on a Hyperplane](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-closest-point)
  - [Inequality Constraints and the KKT Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-kkt-conditions)
    - [Active and Inactive Constraints](32_chapter_mdl-optimization-06-constrained-optimization.md#active-and-inactive-constraints)
    - [The Karush--Kuhn--Tucker Conditions](32_chapter_mdl-optimization-06-constrained-optimization.md#the-karush-kuhn-tucker-conditions)
    - [Constraint Qualifications and Sufficiency](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-constraint-qualifications)
  - [Projections and Projected Gradient Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-projected-gd)
    - [Projection onto a Convex Set](32_chapter_mdl-optimization-06-constrained-optimization.md#projection-onto-a-convex-set)
    - [Projected Gradient Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#projected-gradient-descent)
    - [Projection onto the Simplex](32_chapter_mdl-optimization-06-constrained-optimization.md#projection-onto-the-simplex)
  - [Proximal Operators and Coordinate Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#proximal-operators-and-coordinate-descent)
    - [Soft-Thresholding and the Proximal Operator](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-proximal-operators)
    - [Proximal Gradient Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#proximal-gradient-descent)
    - [Coordinate Descent](32_chapter_mdl-optimization-06-constrained-optimization.md#subsec_mdl-coordinate-descent)
  - [Summary](32_chapter_mdl-optimization-06-constrained-optimization.md#summary-6)
  - [Exercises](32_chapter_mdl-optimization-06-constrained-optimization.md#exercises-6)
- [Duality](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality)
  - [The Dual Problem](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-dual-problem)
    - [A Lower Bound from One Multiplier](32_chapter_mdl-optimization-07-duality.md#a-lower-bound-from-one-multiplier)
    - [The Lagrange Dual Function](32_chapter_mdl-optimization-07-duality.md#the-lagrange-dual-function)
  - [Strong Duality](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-strong-duality)
    - [Slater's Condition](32_chapter_mdl-optimization-07-duality.md#slater-s-condition)
    - [Saddle Points](32_chapter_mdl-optimization-07-duality.md#saddle-points-2)
  - [Multipliers as Prices](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-shadow-prices)
    - [Shadow Prices](32_chapter_mdl-optimization-07-duality.md#shadow-prices)
    - [Weight Decay and Norm Constraints](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-weight-decay-duality)
  - [The Convex Conjugate](32_chapter_mdl-optimization-07-duality.md#subsec_mdl-convex-conjugate)
    - [Supporting Lines](32_chapter_mdl-optimization-07-duality.md#supporting-lines)
    - [Duals of Linearly Constrained Problems](32_chapter_mdl-optimization-07-duality.md#duals-of-linearly-constrained-problems)
    - [Log-Sum-Exp and Entropy](32_chapter_mdl-optimization-07-duality.md#log-sum-exp-and-entropy)
  - [Worked Examples](32_chapter_mdl-optimization-08-duality.md#subsec_mdl-worked-duals)
    - [The Support Vector Machine Dual](32_chapter_mdl-optimization-08-duality.md#subsec_mdl-svm-dual)
    - [Water-Filling](32_chapter_mdl-optimization-08-duality.md#water-filling)
    - [An Explicit Duality Gap](32_chapter_mdl-optimization-08-duality.md#subsec_mdl-explicit-duality-gap)
  - [Summary](32_chapter_mdl-optimization-08-duality.md#summary-7)
  - [Exercises](32_chapter_mdl-optimization-08-duality.md#exercises-7)
- [Numerical Stability and Conditioning](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-numerical-stability-conditioning)
  - [Floating-Point Arithmetic](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-floating-point)
    - [Representation and Spacing](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#representation-and-spacing)
    - [Formats](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#formats)
    - [Overflow, Underflow, and Small Updates](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#overflow-underflow-and-small-updates)
  - [Stable Softmax and Cross-Entropy](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-stable-softmax)
    - [The Max Shift](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#the-max-shift)
    - [Bounds for Log-Sum-Exp](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#bounds-for-log-sum-exp)
    - [Cross-Entropy from Logits](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#cross-entropy-from-logits)
  - [Catastrophic Cancellation](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-catastrophic-cancellation)
    - [The Condition Number of a Function](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-relative-condition-number)
    - [Subtraction of Nearly Equal Numbers](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subtraction-of-nearly-equal-numbers)
    - [One-Pass Variance](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#one-pass-variance)
    - [Summation Order](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#summation-order)
  - [Conditioning](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-conditioning-revisited)
    - [Two Nearly Parallel Lines](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#subsec_mdl-two-lines)
    - [Backward and Forward Error](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#backward-and-forward-error)
    - [Example: The Hilbert Matrix](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#example-the-hilbert-matrix)
    - [Conditioning of the Normal Equations](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#conditioning-of-the-normal-equations)
    - [Ridge Regularization and Conditioning](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#ridge-regularization-and-conditioning)
  - [Summary](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#summary-8)
  - [Exercises](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#exercises-8)
- [Further Reading](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-optimization-further-reading)
  - [Gradient Methods](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#gradient-methods)
    - [Self-Stabilization at the Edge of Stability](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#self-stabilization-at-the-edge-of-stability)
    - [Optimal Polynomials and Conjugate Gradients](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#optimal-polynomials-and-conjugate-gradients)
    - [Rates Certified by Semidefinite Programs](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#rates-certified-by-semidefinite-programs)
  - [Stochastic and Adaptive Methods](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#stochastic-and-adaptive-methods)
    - [Averaging with a Constant Step](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#averaging-with-a-constant-step)
    - [Interpolation](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#interpolation)
    - [The Fisher and the Gauss–Newton Matrix](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#the-fisher-and-the-gaussnewton-matrix)
    - [Mirror Descent](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#mirror-descent)
  - [Constraints and Duality](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#constraints-and-duality)
    - [Saddle-Point Methods](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#saddle-point-methods)
    - [Problem Classes and Interior-Point Methods](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#problem-classes-and-interior-point-methods)
    - [Operator Splitting and ADMM](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#operator-splitting-and-admm)
    - [The Frank–Wolfe Method](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#the-frankwolfe-method)
  - [Floating Point](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#floating-point)
    - [Probabilistic Rounding-Error Analysis](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#probabilistic-rounding-error-analysis)
    - [Growth Factors and Iterative Refinement](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#growth-factors-and-iterative-refinement)
  - [General Optimization Resources](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#general-optimization-resources)

Every neural network in this book is trained by the same basic loop: compute
the gradient of the loss, take a step in the opposite direction, and repeat.
In [Chapter 9](15_chapter_optimization.md#chap_optimization), we saw empirically what momentum, adaptive
step sizes, and learning-rate schedules do for that loop on real networks,
leaving three questions open. Why is there a hard ceiling on the learning rate?
Why can a step safely below that ceiling still make painfully slow progress?
And why does gradient noise keep a training run from settling down?

Optimization theory ties each question to the geometry of the objective. The
steepest curvature sets the largest safe step size; the ratio of the steepest
curvature to the flattest sets the iteration count; and convexity decides
whether a stationary point is globally optimal. Throughout this chapter, we
return to the narrow bowl $\tfrac12(x\_1^2 + 1000\\,x\_2^2)$, which is a thousand
times steeper in one direction than in the other: a step size that stays safe
along the steep wall barely nudges the iterate along the flat valley. While
[Chapter 9](15_chapter_optimization.md#chap_optimization) focuses on practice and measurement, this chapter
supplies the self-contained proofs and underlying geometry.

The chapter unfolds in three parts. Under exact gradients,
[Section 35.1](32_chapter_mdl-optimization-01-notation.md#sec_mdl-gradient-based-optimization) proves the step-size ceiling and
iteration count and shows how momentum replaces the curvature ratio with its
square root, while [Section 35.3](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-convexity) establishes when stationary
points are global minima; between them, [Section 35.2](32_chapter_mdl-optimization-02-curvature-methods-newton-quasi-newton-and-trust.md#sec_mdl-curvature-methods)
covers Newton, quasi-Newton, and trust-region methods that actively model
curvature. Turning to noisy gradients,
[Section 35.4](32_chapter_mdl-optimization-04-stochastic-gradient-methods.md#sec_mdl-stochastic-gradient-methods) shows why fixed-step SGD stalls
at a noise floor proportional to the step size, and
[Section 35.5](32_chapter_mdl-optimization-05-adaptive-methods.md#sec_mdl-adaptive-stochastic-methods) tests per-coordinate scaling and
AdamW against heavy-ball momentum. Finally,
[Section 35.6](32_chapter_mdl-optimization-06-constrained-optimization.md#sec_mdl-constrained-optimization-duality) and
[Section 35.7](32_chapter_mdl-optimization-07-duality.md#sec_mdl-lagrangian-duality) develop KKT conditions, projections,
proximal steps, and duality behind norm budgets ([Section 2.7](07_chapter_linear-regression-02-generalization.md#sec_weight_decay)),
and [Section 35.8](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-numerical-stability-conditioning) analyzes floating-point
precision, cancellation, and conditioning ([Section 5.5](10_chapter_builders-guide.md#sec_numerics)).

We assume familiarity with gradients and Hessians
([Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)) and eigendecompositions
([Section 33.3](30_chapter_mdl-linear-algebra-04-eigendecompositions.md#sec_mdl-eigendecompositions)). Because deep-network losses are
neither globally smooth nor convex, our theorems serve as local models whose
limits each section notes explicitly; interior-point and operator-splitting
methods are surveyed in [Further Reading](32_chapter_mdl-optimization-09-numerical-stability-and-conditioning.md#sec_mdl-optimization-further-reading).

