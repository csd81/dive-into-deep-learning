# Optimization Algorithms <a id="chap_optimization" name="chap_optimization"></a>

## Table of Contents

- [Landscapes and Gradient Descent](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_gd)
  - [Optimization Landscapes and the Condition Number](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_optimization-intro)
  - [Critical Points, Saddle Points, and Plateaus](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_opt-intro-saddles)
  - [The Descent Guarantee and Stability of Minima](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-local-minima)
  - [The Edge of Stability](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-edge-of-stability)
  - [Newton's Method and Preconditioning](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-preconditioning)
    - [Second-Order Steps and Newton's Method](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_gd-newton)
    - [Diagonal Preconditioning](15_chapter_optimization-01-landscapes-and-gradient-descent.md#diagonal-preconditioning)
  - [Summary](15_chapter_optimization-01-landscapes-and-gradient-descent.md#summary)
  - [Exercises](15_chapter_optimization-01-landscapes-and-gradient-descent.md#exercises)
- [Stochastic and Minibatch Gradient Descent](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_sgd)
  - [Stochastic Gradient Descent](15_chapter_optimization-01-landscapes-and-gradient-descent.md#stochastic-gradient-descent)
    - [Sampled Gradients and the Valley](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sampled-gradients-and-the-valley)
    - [The Noise Ball](15_chapter_optimization-01-landscapes-and-gradient-descent.md#the-noise-ball)
    - [Decreasing Learning Rates](15_chapter_optimization-01-landscapes-and-gradient-descent.md#decreasing-learning-rates)
  - [Minibatches](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_minibatch_sgd)
    - [Gradient Variance and Batch Size](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_sgd-variance)
    - [The Excess Loss on Data](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_sgd-where-stops)
    - [Sampling without Replacement](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sampling-without-replacement)
    - [Batch Size and Hardware Throughput](15_chapter_optimization-01-landscapes-and-gradient-descent.md#batch-size-and-hardware-throughput)
  - [Summary](15_chapter_optimization-01-landscapes-and-gradient-descent.md#summary-2)
  - [Exercises](15_chapter_optimization-01-landscapes-and-gradient-descent.md#exercises-2)
- [Two Test Models](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models)
  - [The Language Model TinyLM](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_tinylm)
    - [Architecture and Parameter Groups](15_chapter_optimization-01-landscapes-and-gradient-descent.md#architecture-and-parameter-groups)
  - [The Image Classifier FashionCNN](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_fashioncnn)
  - [Training Harness and Evaluation Helpers](15_chapter_optimization-01-landscapes-and-gradient-descent.md#training-harness-and-evaluation-helpers)
  - [Baseline Minibatch SGD Runs and Experimental Protocol](15_chapter_optimization-01-landscapes-and-gradient-descent.md#baseline-minibatch-sgd-runs-and-experimental-protocol)
    - [Comparison Protocol and Significance Thresholds](15_chapter_optimization-01-landscapes-and-gradient-descent.md#comparison-protocol-and-significance-thresholds)
  - [Summary](15_chapter_optimization-01-landscapes-and-gradient-descent.md#summary-3)
  - [Exercises](15_chapter_optimization-01-landscapes-and-gradient-descent.md#exercises-3)
- [Momentum](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum)
  - [The Momentum Method](15_chapter_optimization-01-landscapes-and-gradient-descent.md#the-momentum-method)
    - [Velocity and Effective Step Size](15_chapter_optimization-01-landscapes-and-gradient-descent.md#velocity-and-effective-step-size)
    - The Timescale of $\beta$ and Minibatch Noise
  - [Acceleration and Critical Damping](15_chapter_optimization-01-landscapes-and-gradient-descent.md#subsec_momentum_acceleration)
  - [Momentum on Data](15_chapter_optimization-01-landscapes-and-gradient-descent.md#momentum-on-data)
  - [Nesterov Momentum](15_chapter_optimization-01-landscapes-and-gradient-descent.md#nesterov-momentum)
  - [Summary](15_chapter_optimization-01-landscapes-and-gradient-descent.md#summary-4)
  - [Exercises](15_chapter_optimization-01-landscapes-and-gradient-descent.md#exercises-4)
- [Adam and AdamW](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)
  - [Per-Coordinate Adaptive Learning Rates](15_chapter_optimization-02-adam-and-adamw.md#per-coordinate-adaptive-learning-rates)
    - [AdaGrad and RMSProp](15_chapter_optimization-02-adam-and-adamw.md#adagrad-and-rmsprop)
    - [Adam and Bias Correction](15_chapter_optimization-02-adam-and-adamw.md#adam-and-bias-correction)
  - [Adam on a Language Model](15_chapter_optimization-02-adam-and-adamw.md#adam-on-a-language-model)
    - [Gradient Scales and Comparison with SGD on `TinyLM`](15_chapter_optimization-02-adam-and-adamw.md#subsec_adam-where-wins)
    - Role of $\epsilon$ and Limits of the Second-Moment Estimate
  - [Decoupled Weight Decay (AdamW)](15_chapter_optimization-02-adam-and-adamw.md#sec_adamw)
    - Coupled $\ell\_2$ Regularization vs. Decoupled Weight Decay
    - [The Timescale of Decay and Equilibrium Norm](15_chapter_optimization-02-adam-and-adamw.md#subsec_wd-at-scale)
    - [Parameters Exempt from Weight Decay and Optimizer State Memory](15_chapter_optimization-02-adam-and-adamw.md#subsec_adamw-what-not-to-decay)
    - [Optimizer State Memory](15_chapter_optimization-02-adam-and-adamw.md#subsec_adamw-memory)
  - [Summary](15_chapter_optimization-02-adam-and-adamw.md#summary-5)
  - [Exercises](15_chapter_optimization-02-adam-and-adamw.md#exercises-5)
- [Muon](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)
  - [Norms and Steepest Descent](15_chapter_optimization-02-adam-and-adamw.md#norms-and-steepest-descent)
    - [Steepest Descent in a Norm Ball](15_chapter_optimization-02-adam-and-adamw.md#steepest-descent-in-a-norm-ball)
    - [Matrices and the Spectral Norm](15_chapter_optimization-02-adam-and-adamw.md#matrices-and-the-spectral-norm)
    - [Connection to Matrix Preconditioners (Shampoo) and Parameter Partitioning](15_chapter_optimization-02-adam-and-adamw.md#connection-to-matrix-preconditioners-shampoo-and-parameter-partitioning)
  - [Orthogonalization by Newton–Schulz](15_chapter_optimization-02-adam-and-adamw.md#subsec_muon-newton-schulz)
  - [Muon from Scratch](15_chapter_optimization-02-adam-and-adamw.md#muon-from-scratch)
    - [The Update and RMS Alignment](15_chapter_optimization-02-adam-and-adamw.md#the-update-and-rms-alignment)
    - [Parameter Groups and Hybrid Optimizer](15_chapter_optimization-02-adam-and-adamw.md#subsec_muon-parameter-groups)
    - [Comparison with AdamW](15_chapter_optimization-02-adam-and-adamw.md#subsec_muon-comparison)
  - [Summary](15_chapter_optimization-02-adam-and-adamw.md#summary-6)
  - [Exercises](15_chapter_optimization-02-adam-and-adamw.md#exercises-6)
- [Schedules](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)
  - [Learning-Rate Decay on the Noisy Valley](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-valley)
  - [Decay Shapes on a Language Model](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-decay-shapes)
  - [Learning-Rate Warmup](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-warmup)
  - [Warmup–Stable–Decay (WSD) and Checkpoint Branching](15_chapter_optimization-02-adam-and-adamw.md#warmupstabledecay-wsd-and-checkpoint-branching)
    - [Branching Off the Plateau](15_chapter_optimization-02-adam-and-adamw.md#subsec_scheduler-branching)
  - [Summary](15_chapter_optimization-02-adam-and-adamw.md#summary-7)
  - [Exercises](15_chapter_optimization-02-adam-and-adamw.md#exercises-7)
- [Batch Size](15_chapter_optimization-03-batch-size.md#sec_batch_size)
  - [The Gradient-Noise Scale](15_chapter_optimization-03-batch-size.md#the-gradient-noise-scale)
    - [Signal, Noise, and a Two-Batch Estimator](15_chapter_optimization-03-batch-size.md#subsec_batch-size-estimator)
  - [Batch Size, Step Efficiency, and Learning-Rate Scaling](15_chapter_optimization-03-batch-size.md#batch-size-step-efficiency-and-learning-rate-scaling)
    - [Optimal Step Size and the Efficiency Frontier](15_chapter_optimization-03-batch-size.md#optimal-step-size-and-the-efficiency-frontier)
    - [Linear vs. Square-Root Learning-Rate Scaling](15_chapter_optimization-03-batch-size.md#subsec_batch-size-limits)
  - [Empirical Verification: Steps to Target and Scaling Rules](15_chapter_optimization-03-batch-size.md#subsec_batch-size-steps)
    - [Practical Procedure for Selecting Batch Size](15_chapter_optimization-03-batch-size.md#practical-procedure-for-selecting-batch-size)
  - [Summary](15_chapter_optimization-03-batch-size.md#summary-8)
  - [Exercises](15_chapter_optimization-03-batch-size.md#exercises-8)
- [Scaling Up](15_chapter_optimization-03-batch-size.md#sec_scaling)
  - [Learning Rate and Width Under Standard Parametrization](15_chapter_optimization-03-batch-size.md#learning-rate-and-width-under-standard-parametrization)
    - [A Family of Widths and Learning-Rate Drift](15_chapter_optimization-03-batch-size.md#subsec_scaling-sweep)
    - [Optimal Learning Rate Drift on the First Adam Step](15_chapter_optimization-03-batch-size.md#optimal-learning-rate-drift-on-the-first-adam-step)
  - Maximal Update Parametrization ($\mu\text{P}$)
    - The $\mu\text{P}$ Scaling Rules
    - [The Coordinate Check and Learning-Rate Transfer](15_chapter_optimization-03-batch-size.md#subsec_scaling-coord-check)
  - [Extensions to Transformers and Spectral Optimizers](15_chapter_optimization-03-batch-size.md#extensions-to-transformers-and-spectral-optimizers)
    - $\mu\text{P}$ Rules for a Transformer
    - [The Spectral Scaling Condition and Muon](15_chapter_optimization-03-batch-size.md#the-spectral-scaling-condition-and-muon)
    - [Depth, Weight Decay, and Finite Size](15_chapter_optimization-03-batch-size.md#subsec_scaling-depth)
  - [Summary](15_chapter_optimization-03-batch-size.md#summary-9)
  - [Exercises](15_chapter_optimization-03-batch-size.md#exercises-9)
- [Practice](15_chapter_optimization-03-batch-size.md#sec_practice)
  - [Gradient Clipping and Spike Recovery](15_chapter_optimization-03-batch-size.md#gradient-clipping-and-spike-recovery)
    - [Clipping as a Guard vs. a Constant Brake](15_chapter_optimization-03-batch-size.md#subsec_practice-nan)
    - [Clipping Under AdamW and Operational Spike Recovery](15_chapter_optimization-03-batch-size.md#subsec_practice-spikes)
  - [Weight Averaging (EMA)](15_chapter_optimization-03-batch-size.md#subsec_practice-weight-averaging)
  - [A Worked End-to-End Configuration](15_chapter_optimization-03-batch-size.md#a-worked-end-to-end-configuration)
  - [Summary](15_chapter_optimization-03-batch-size.md#summary-10)
  - [Exercises](15_chapter_optimization-03-batch-size.md#exercises-10)
- [Further Reading](15_chapter_optimization-03-batch-size.md#sec_optimization-further-reading)
  - [Foundational Textbooks, Surveys, and Playbooks](15_chapter_optimization-03-batch-size.md#foundational-textbooks-surveys-and-playbooks)
  - [The Loss Surface](15_chapter_optimization-03-batch-size.md#the-loss-surface)
    - [Visualizing High-Dimensional Loss Landscapes and Mode Connectivity](15_chapter_optimization-03-batch-size.md#subsec_optimization-fr-connected-minima)
    - [Flat Minima and Sharpness-Aware Minimization (SAM)](15_chapter_optimization-03-batch-size.md#subsec_optimization-fr-flat-minima)
  - [Classical Second-Order and Variance-Reduced Methods](15_chapter_optimization-03-batch-size.md#classical-second-order-and-variance-reduced-methods)
    - [Quasi-Newton, Line Search, and Trust-Region Methods](15_chapter_optimization-03-batch-size.md#subsec_optimization-fr-quasi-newton)
    - [Hessian-Free and Saddle-Free Newton Methods](15_chapter_optimization-03-batch-size.md#subsec_optimization-fr-hessian-free)
    - [Stochastic Convergence Rates and Variance Reduction](15_chapter_optimization-03-batch-size.md#stochastic-convergence-rates-and-variance-reduction)
  - [Matrix and Structural Optimizers](15_chapter_optimization-03-batch-size.md#matrix-and-structural-optimizers)
  - [Schedules, Averaging, and Large-Scale Benchmarks](15_chapter_optimization-03-batch-size.md#schedules-averaging-and-large-scale-benchmarks)

Every deep network in the preceding chapters was trained with a standard recipe—such as minibatch SGD with momentum $0.9$, or AdamW with linear warmup and cosine decay ([Section 7.6](12_chapter_convolutional-modern.md#sec_training_recipes)). When a training run diverges to `nan`, we lower the learning rate; when progress stalls, we adjust the schedule or batch size. This chapter opens the black box of the optimizer to answer three practical questions: what determines the largest safe learning rate and the speed of convergence below it, how does each component of a modern training recipe reshape the update step, and how must those hyperparameters scale as models and batch sizes grow?

Gradient descent itself predates modern computing: Augustin-Louis Cauchy proposed it in 1847 to compute planetary orbits, and in 1951 Herbert Robbins and Sutton Monro analyzed root-finding under noisy observations with decaying step sizes. Across both classical and modern settings, two fundamental obstacles limit any gradient-based optimizer:

1. **Ill-conditioning (uneven curvature):** When the loss surface curves sharply in some directions and gently in others, a learning rate small enough to remain stable along the steepest direction makes painfully slow progress along the flattest directions.
2. **Gradient noise:** Because gradients are estimated from finite minibatches rather than the full dataset, every update carries sampling variance that prevents constant-step-size iterates from settling at a minimum.

![The two obstacles on a valley whose curvature is $20$ times larger across than along ($\kappa = 20$). Left: gradient descent zig-zags across the steep direction and creeps along the flat one. Right: with noisy gradients and a constant step size, the iterates reach the minimum but never settle; they wander inside a noise ball (dashed ellipse: two standard deviations).](img/mdl-opt-two-obstacles.svg)

<a id="fig_opt_two_obstacles" name="fig_opt_two_obstacles"></a>

Figure: The two obstacles on a valley whose curvature is $20$ times larger… shows both obstacles on the same two-dimensional valley. Every design choice in a modern optimizer targets one of them through three levers:

* **Step direction:** Momentum ([Section 9.4](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_momentum)), adaptive coordinate-wise methods such as Adam and AdamW ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)), and matrix-level orthogonalized methods such as Muon ([Section 9.6](15_chapter_optimization-02-adam-and-adamw.md#sec_muon)) replace the raw gradient with a preconditioned or smoothed direction that travels faster along ill-conditioned valleys.
* **Step-size schedule:** Learning-rate warmup, cosine or linear decay, and warmup–stable–decay (WSD) schedules ([Section 9.7](15_chapter_optimization-02-adam-and-adamw.md#sec_scheduler)) navigate the trade-off between rapid early traversal and low final noise.
* **Minibatch size and scaling:** The critical batch size ([Section 9.8](15_chapter_optimization-03-batch-size.md#sec_batch_size)) determines when larger minibatches stop reducing the number of optimization steps, while Maximal Update Parametrization ($\mu\text{P}$, [Section 9.9](15_chapter_optimization-03-batch-size.md#sec_scaling)) allows learning rates tuned on a small proxy model to transfer directly to much wider networks.

We develop each method by pairing an analytical model (a two-dimensional quadratic valley with condition number $\kappa = 20$) with systematic empirical measurements on two neural network benchmarks introduced in [Section 9.3](15_chapter_optimization-01-landscapes-and-gradient-descent.md#sec_test_models): the convolutional classifier `FashionCNN` and the byte-level Transformer language model `TinyLM`. Finally, [Section 9.10](15_chapter_optimization-03-batch-size.md#sec_practice) combines gradient clipping, weight averaging, and hyperparameter scaling into an end-to-end protocol for configuring and diagnosing large-scale training runs.

This chapter assumes familiarity with gradients, eigenvalues of symmetric matrices, and basic minibatch SGD ([Minibatch Stochastic Gradient Descent](07_chapter_linear-regression-01-linear-regression.md#subsec_linear-regression-minibatch-sgd)). We give concise derivations where they directly guide hyperparameter choices and defer longer mathematical proofs to [Chapter 35](32_chapter_mdl-optimization.md#chap_mdl-optimization). Annotated references to textbooks, papers, and practitioner playbooks are collected in [Further Reading](15_chapter_optimization-03-batch-size.md#sec_optimization-further-reading).

