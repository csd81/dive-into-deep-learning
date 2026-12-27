# Calculus and Automatic Differentiation <a id="chap_mdl-calculus" name="chap_mdl-calculus"></a>

## Table of Contents

- [Single Variable Calculus](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus)
  - [The Derivative](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-derivative)
    - [The Difference Quotient](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-difference-quotient)
    - [The Derivative and the Linear Approximation](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-derivative-and-the-linear-approximation)
  - [Computing Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-derivative_table)
    - [A Table of Common Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#a-table-of-common-derivatives)
    - [Rules for Combining Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#rules-for-combining-derivatives)
    - [Inverse Functions](31_chapter_mdl-calculus-01-single-variable-calculus.md#inverse-functions)
    - [The Softplus, the Sigmoid, and the Logit](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-softplus-the-sigmoid-and-the-logit)
  - [The Mean Value Theorem](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-mvt)
  - [Gradient Descent in One Variable](31_chapter_mdl-calculus-01-single-variable-calculus.md#gradient-descent-in-one-variable)
    - [The Gradient-Descent Step](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-gradient-descent-step)
    - [The Quadratic Case](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-quadratic-case)
  - [Curvature and Taylor Series](31_chapter_mdl-calculus-01-single-variable-calculus.md#curvature-and-taylor-series)
    - [The Second Derivative](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-second-derivative)
    - [The Taylor Polynomial](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-taylor-series)
    - [The Lagrange Remainder](31_chapter_mdl-calculus-01-single-variable-calculus.md#the-lagrange-remainder)
    - [The Descent Lemma](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-descent-lemma)
    - [Newton's Method](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-newton)
  - [Nondifferentiable Points](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-tangent-fails)
    - [One-Sided Derivatives](31_chapter_mdl-calculus-01-single-variable-calculus.md#one-sided-derivatives)
    - [Subgradients and Optimality](31_chapter_mdl-calculus-01-single-variable-calculus.md#subgradients-and-optimality)
    - [Kinks in a Network](31_chapter_mdl-calculus-01-single-variable-calculus.md#subsec_mdl-nonsmooth-training)
  - [Summary](31_chapter_mdl-calculus-01-single-variable-calculus.md#summary)
  - [Exercises](31_chapter_mdl-calculus-01-single-variable-calculus.md#exercises)
- [Multivariable Calculus](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)
  - [Partial Derivatives and the Gradient](31_chapter_mdl-calculus-02-multivariable-calculus.md#partial-derivatives-and-the-gradient)
    - [Partial Derivatives](31_chapter_mdl-calculus-02-multivariable-calculus.md#partial-derivatives)
    - [Differentiability and the Gradient](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-gradient)
    - [Directional Derivatives](31_chapter_mdl-calculus-02-multivariable-calculus.md#directional-derivatives)
  - [The Geometry of Gradients](31_chapter_mdl-calculus-02-multivariable-calculus.md#the-geometry-of-gradients)
    - [Steepest Descent](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-steepest-descent)
    - [Gradients and Level Sets](31_chapter_mdl-calculus-02-multivariable-calculus.md#gradients-and-level-sets)
    - [Tangent Planes](31_chapter_mdl-calculus-02-multivariable-calculus.md#tangent-planes)
    - [Critical Points](31_chapter_mdl-calculus-02-multivariable-calculus.md#critical-points)
  - [The Hessian](31_chapter_mdl-calculus-02-multivariable-calculus.md#the-hessian)
    - [Symmetry of the Hessian](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-hessian-symmetry)
    - [The Second-Order Taylor Approximation](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-second-order-taylor)
    - [The Second-Derivative Test](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-second-derivative-test)
    - [Saddles in High Dimension](31_chapter_mdl-calculus-02-multivariable-calculus.md#saddles-in-high-dimension)
  - [Constrained Optimization and Lagrange Multipliers](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-lagrange)
  - [Summary](31_chapter_mdl-calculus-02-multivariable-calculus.md#summary-2)
  - [Exercises](31_chapter_mdl-calculus-02-multivariable-calculus.md#exercises-2)
- [The Chain Rule on Computational Graphs](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-chain-rule-graphs)
  - [The Chain Rule as a Sum over Paths](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-chain-rule-paths)
    - [A Graph of Scalars](31_chapter_mdl-calculus-02-multivariable-calculus.md#a-graph-of-scalars)
    - [Two Paths through One Step](31_chapter_mdl-calculus-02-multivariable-calculus.md#two-paths-through-one-step)
    - [Edge Derivatives and Total Derivatives](31_chapter_mdl-calculus-02-multivariable-calculus.md#edge-derivatives-and-total-derivatives)
  - [Backpropagation](31_chapter_mdl-calculus-02-multivariable-calculus.md#subsec_mdl-backpropagation)
    - [Forward Mode](31_chapter_mdl-calculus-02-multivariable-calculus.md#forward-mode)
    - [Adjoints and the Backward Pass](31_chapter_mdl-calculus-02-multivariable-calculus.md#adjoints-and-the-backward-pass)
    - [Backpropagation in a Framework](31_chapter_mdl-calculus-02-multivariable-calculus.md#backpropagation-in-a-framework)
  - [Summary](31_chapter_mdl-calculus-02-multivariable-calculus.md#summary-3)
  - [Exercises](31_chapter_mdl-calculus-02-multivariable-calculus.md#exercises-3)
- [Matrix Calculus](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)
  - [The Jacobian](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-jacobian)
    - [The Best Linear Approximation](31_chapter_mdl-calculus-03-matrix-calculus.md#the-best-linear-approximation)
    - [Gradients, Hessians, and the Shape of a Derivative](31_chapter_mdl-calculus-03-matrix-calculus.md#gradients-hessians-and-the-shape-of-a-derivative)
  - [The Chain Rule for Jacobians](31_chapter_mdl-calculus-03-matrix-calculus.md#the-chain-rule-for-jacobians)
    - [Composition as a Matrix Product](31_chapter_mdl-calculus-03-matrix-calculus.md#composition-as-a-matrix-product)
    - [The Jacobian of a Network](31_chapter_mdl-calculus-03-matrix-calculus.md#the-jacobian-of-a-network)
    - [The Order of Multiplication](31_chapter_mdl-calculus-03-matrix-calculus.md#the-order-of-multiplication)
  - [Derivatives with Respect to Vectors and Matrices](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-matrix-identities)
    - [The Differential Method](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-differential-method)
    - [Backward Rules of a Layer](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-layer-vjp)
    - [Softmax and Cross-Entropy](31_chapter_mdl-calculus-03-matrix-calculus.md#softmax-and-cross-entropy)
  - [Summary](31_chapter_mdl-calculus-03-matrix-calculus.md#summary-4)
  - [Exercises](31_chapter_mdl-calculus-03-matrix-calculus.md#exercises-4)
- [Automatic Differentiation](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)
  - [Forward Mode and Dual Numbers](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-forward-mode)
    - [Dual Numbers](31_chapter_mdl-calculus-03-matrix-calculus.md#dual-numbers)
    - [A Forward-Mode Engine](31_chapter_mdl-calculus-03-matrix-calculus.md#a-forward-mode-engine)
    - [Vector Tangents and Jacobian Columns](31_chapter_mdl-calculus-03-matrix-calculus.md#vector-tangents-and-jacobian-columns)
  - [Reverse Mode and the Tape](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-reverse-mode)
    - [Two Orders of One Product](31_chapter_mdl-calculus-03-matrix-calculus.md#two-orders-of-one-product)
    - [The Tape](31_chapter_mdl-calculus-03-matrix-calculus.md#the-tape)
    - [Parameter Gradients](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-param-gradients)
    - [Cost of the Two Modes](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-cost-asymmetry)
    - [Gradient Checkpointing](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-checkpointing)
  - [Composing Jacobian Products](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-composing-products)
    - [Jacobian--Vector and Vector--Jacobian Products](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-jvp-vjp)
    - [Hessian--Vector Products](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-hvp)
    - [Implicit Differentiation](31_chapter_mdl-calculus-03-matrix-calculus.md#subsec_mdl-implicit-diff)
  - [Summary](31_chapter_mdl-calculus-03-matrix-calculus.md#summary-5)
  - [Exercises](31_chapter_mdl-calculus-03-matrix-calculus.md#exercises-5)
- [Integral Calculus](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-integral_calculus)
  - [The Definite Integral](31_chapter_mdl-calculus-04-integral-calculus.md#the-definite-integral)
    - [Riemann Sums](31_chapter_mdl-calculus-04-integral-calculus.md#riemann-sums)
    - [Signed Area](31_chapter_mdl-calculus-04-integral-calculus.md#signed-area)
  - [The Fundamental Theorem](31_chapter_mdl-calculus-04-integral-calculus.md#the-fundamental-theorem)
    - [The Theorem](31_chapter_mdl-calculus-04-integral-calculus.md#the-theorem)
    - [Improper Integrals](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-improper-integrals)
    - [Integration by Parts](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-integration-by-parts)
    - [Substitution](31_chapter_mdl-calculus-04-integral-calculus.md#substitution)
  - [Multiple Integrals](31_chapter_mdl-calculus-04-integral-calculus.md#multiple-integrals)
    - [Double Integrals and Fubini's Theorem](31_chapter_mdl-calculus-04-integral-calculus.md#double-integrals-and-fubini-s-theorem)
    - [Change of Variables in Many Dimensions](31_chapter_mdl-calculus-04-integral-calculus.md#change-of-variables-in-many-dimensions)
    - [The Gaussian Integral](31_chapter_mdl-calculus-04-integral-calculus.md#the-gaussian-integral)
  - [Summary](31_chapter_mdl-calculus-04-integral-calculus.md#summary-6)
  - [Exercises](31_chapter_mdl-calculus-04-integral-calculus.md#exercises-6)
- [Expectations and Their Gradients](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-expectation-gradients)
  - [Expectations as Integrals](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-integration-in-probability)
  - [Differentiation under the Integral Sign](31_chapter_mdl-calculus-04-integral-calculus.md#differentiation-under-the-integral-sign)
    - [The Swap](31_chapter_mdl-calculus-04-integral-calculus.md#the-swap)
    - [The Leibniz Rule](31_chapter_mdl-calculus-04-integral-calculus.md#the-leibniz-rule)
    - [Log-Integral-Exp](31_chapter_mdl-calculus-04-integral-calculus.md#log-integral-exp)
  - [Score-Function and Pathwise Gradients](31_chapter_mdl-calculus-04-integral-calculus.md#subsec_mdl-stochastic-gradient-estimators)
    - [The Score-Function Estimator](31_chapter_mdl-calculus-04-integral-calculus.md#the-score-function-estimator)
    - [The Pathwise Estimator](31_chapter_mdl-calculus-04-integral-calculus.md#the-pathwise-estimator)
    - [The Two Estimators Compared](31_chapter_mdl-calculus-04-integral-calculus.md#the-two-estimators-compared)
  - [Summary](31_chapter_mdl-calculus-04-integral-calculus.md#summary-7)
  - [Exercises](31_chapter_mdl-calculus-04-integral-calculus.md#exercises-7)
- [Further Reading](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-calculus-further-reading)
  - [Derivatives at Kinks](31_chapter_mdl-calculus-04-integral-calculus.md#derivatives-at-kinks)
    - [Conservative Fields](31_chapter_mdl-calculus-04-integral-calculus.md#conservative-fields)
    - [Subgradient Methods](31_chapter_mdl-calculus-04-integral-calculus.md#subgradient-methods)
  - [Derivatives of Vector and Matrix Maps](31_chapter_mdl-calculus-04-integral-calculus.md#derivatives-of-vector-and-matrix-maps)
    - [The Mean Value Theorem for Vector-Valued Maps](31_chapter_mdl-calculus-04-integral-calculus.md#the-mean-value-theorem-for-vector-valued-maps)
    - [Jacobians of Matrix-Valued Maps](31_chapter_mdl-calculus-04-integral-calculus.md#jacobians-of-matrix-valued-maps)
  - [Automatic Differentiation](31_chapter_mdl-calculus-04-integral-calculus.md#automatic-differentiation)
    - [Optimal Jacobian Accumulation](31_chapter_mdl-calculus-04-integral-calculus.md#optimal-jacobian-accumulation)
    - [Recursive Checkpointing](31_chapter_mdl-calculus-04-integral-calculus.md#recursive-checkpointing)
    - [Taylor Mode](31_chapter_mdl-calculus-04-integral-calculus.md#taylor-mode)
    - [Forward Gradients](31_chapter_mdl-calculus-04-integral-calculus.md#forward-gradients)
  - [Integration](31_chapter_mdl-calculus-04-integral-calculus.md#integration)
    - [The Lebesgue Integral](31_chapter_mdl-calculus-04-integral-calculus.md#the-lebesgue-integral)
    - [Quasi-Monte Carlo](31_chapter_mdl-calculus-04-integral-calculus.md#quasi-monte-carlo)
    - [Gradient Estimators beyond Score and Pathwise](31_chapter_mdl-calculus-04-integral-calculus.md#gradient-estimators-beyond-score-and-pathwise)
  - [Books, Courses, and Tutorials](31_chapter_mdl-calculus-04-integral-calculus.md#books-courses-and-tutorials)

Throughout this book, training a neural network follows the same rhythm:
evaluate a loss, ask the framework for its gradient, and nudge every weight a
small step downhill. We have relied on that loop without pausing to ask two
natural questions about how it works. First, suppose a training run suddenly
diverges after we double the learning rate. The gradient itself is still
correct, yet the step has carried us past the small neighborhood where a local
slope reliably predicts the loss. How far can that linear approximation be
trusted? Second, notice how remarkably cheap the gradient is. Estimating every
slope by perturbing a hundred million weights one at a time would require a
hundred million forward passes, yet a single backward call returns all of them
for roughly the cost of a few forward passes. How is that possible?

Both questions belong to calculus, a subject born in the seventeenth century
when Newton and Leibniz asked how to measure continuous change and how to add
up infinitely many tiny pieces. Their two tools, the derivative and the
integral, turn out to be inverses of each other. In deep learning, the
derivative supplies the best linear model of a loss surface near our current
weights, and aside from the loss value itself, it is the only information an
optimizer ever sees. The integral enters as soon as data or weights are
random: a probability or an expected loss is an area under a curve, and
methods such as policy gradients ([Section 14.7](20_chapter_reinforcement-learning-03-optimal-control-lqr-and-model-predictive-control.md#sec_policygradient)) must
differentiate that integral with respect to the very distribution they sample
from.

Earlier in the book, we stated the basic rules of differentiation
([Section 1.4](06_chapter_preliminaries-02-calculus.md#sec_calculus)) and treated automatic differentiation as a ready-made
tool ([Section 1.5](06_chapter_preliminaries-02-calculus.md#sec_autograd)). The main chapters require nothing more, so this
appendix chapter is optional reading for readers who want to see why the
machinery works and where its guarantees come from. Three results do most of
the heavy lifting: the descent lemma, which converts a bound on curvature into
the safe step-size rule quoted in [Section 9.1](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_gd); the chain rule written as
a product of Jacobians, which becomes far cheaper when multiplied from the
loss backward to give backpropagation ([Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop)); and the two
complementary estimators for the gradient of an expectation, which trade
generality against variance.

The chapter unfolds in three parts. We first build linear and quadratic
approximations of a function, in one variable
([Section 34.1](31_chapter_mdl-calculus-01-single-variable-calculus.md#sec_mdl-single_variable_calculus)) and then in many
([Section 34.2](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-multivariable_calculus)), so we can bound safe step sizes
and tell a minimum from a saddle point. Next, we follow the chain rule from a
sum over paths in a computation graph ([Section 34.3](31_chapter_mdl-calculus-02-multivariable-calculus.md#sec_mdl-chain-rule-graphs)) to
products of layer Jacobians ([Section 34.4](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus)), and finally
to the algorithms that multiply them automatically
([Section 34.5](31_chapter_mdl-calculus-03-matrix-calculus.md#sec_mdl-matrix-calculus-autodiff)). The closing part introduces
integration ([Section 34.6](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-integral_calculus)) and brings sampling and
differentiation together to estimate gradients of expectations
([Section 34.7](31_chapter_mdl-calculus-04-integral-calculus.md#sec_mdl-expectation-gradients)).

If you are already comfortable with introductory calculus, feel free to skim
the warm-up pages that open several sections. We omit vector calculus beyond
the gradient (such as divergence and Stokes' theorem) as well as measure
theory; for differential equations, see [Chapter 38](35_chapter_mdl-dynamics.md#chap_mdl-dynamics).

