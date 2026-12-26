# Attention <a id="chap_attention" name="chap_attention"></a>

## Table of Contents

- [Queries, Keys, and Values](16_chapter_attention-01-queries-keys-and-values.md#sec_queries-keys-values)
  - [Attention as Differentiable Lookup](16_chapter_attention-01-queries-keys-and-values.md#attention-as-differentiable-lookup)
  - [Attention Pooling with Fixed Kernels](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-pooling)
    - [Kernels and the Nadaraya--Watson Estimator](16_chapter_attention-01-queries-keys-and-values.md#kernels-and-the-nadaraya-watson-estimator)
    - [The Bandwidth](16_chapter_attention-01-queries-keys-and-values.md#the-bandwidth)
  - [Attention Weights as a Diagnostic](16_chapter_attention-01-queries-keys-and-values.md#attention-weights-as-a-diagnostic)
  - [Summary](16_chapter_attention-01-queries-keys-and-values.md#summary)
  - [Exercises](16_chapter_attention-01-queries-keys-and-values.md#exercises)
- [Attention Scoring and Masking](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions)
  - [Dot-Product Attention](16_chapter_attention-01-queries-keys-and-values.md#dot-product-attention)
    - [A Worked Example](16_chapter_attention-01-queries-keys-and-values.md#subsec_attention-worked-example)
    - [Score Variance and the $1/\sqrt{d}$ Factor](16_chapter_attention-01-queries-keys-and-values.md#score-variance-and-the-1-d-factor)
  - [Masking](16_chapter_attention-01-queries-keys-and-values.md#masking)
    - [The Masked Softmax Operation](16_chapter_attention-01-queries-keys-and-values.md#the-masked-softmax-operation)
    - [Causal Masking](16_chapter_attention-01-queries-keys-and-values.md#causal-masking)
    - [Composing Masks](16_chapter_attention-01-queries-keys-and-values.md#subsec_composing-masks)
  - [Attention for a Minibatch](16_chapter_attention-01-queries-keys-and-values.md#attention-for-a-minibatch)
    - [The DotProductAttention Class](16_chapter_attention-01-queries-keys-and-values.md#subsec_dot-product-attention-class)
    - [Matching the Letters of Two Words](16_chapter_attention-01-queries-keys-and-values.md#subsec_cross-attention-alignment)
  - [Attention as Learned Alignment](16_chapter_attention-01-queries-keys-and-values.md#subsec_learned-alignment)
  - [Summary](16_chapter_attention-01-queries-keys-and-values.md#summary-2)
  - [Exercises](16_chapter_attention-01-queries-keys-and-values.md#exercises-2)
- [Self-Attention and Multiple Heads](16_chapter_attention-01-queries-keys-and-values.md#sec_multihead-attention)
  - [Self-Attention](16_chapter_attention-01-queries-keys-and-values.md#self-attention)
    - [One Head on One Sentence](16_chapter_attention-01-queries-keys-and-values.md#one-head-on-one-sentence)
    - [Separate Maps for Queries and Keys](16_chapter_attention-01-queries-keys-and-values.md#separate-maps-for-queries-and-keys)
  - [Limits of a Single Head](16_chapter_attention-01-queries-keys-and-values.md#subsec_one-mixture-bottleneck)
  - [Multi-Head Attention](16_chapter_attention-01-queries-keys-and-values.md#multi-head-attention)
    - [Projected Heads](16_chapter_attention-01-queries-keys-and-values.md#projected-heads)
    - [Parameter and FLOP Counts](16_chapter_attention-01-queries-keys-and-values.md#parameter-and-flop-counts)
    - [Comparison with Convolution and Recurrence](16_chapter_attention-01-queries-keys-and-values.md#comparison-with-convolution-and-recurrence)
    - [Implementation](16_chapter_attention-01-queries-keys-and-values.md#implementation)
    - [Learned Heads on the Copy-Both Task](16_chapter_attention-01-queries-keys-and-values.md#subsec_copy-both-learned)
    - [Shared Keys and Values](16_chapter_attention-01-queries-keys-and-values.md#subsec_kv-head-sharing)
  - [Cross-Attention](16_chapter_attention-01-queries-keys-and-values.md#cross-attention)
  - [Summary](16_chapter_attention-01-queries-keys-and-values.md#summary-3)
  - [Exercises](16_chapter_attention-01-queries-keys-and-values.md#exercises-3)
- [Positional Information](16_chapter_attention-02-positional-information.md#sec_positional-information)
  - [Permutation Equivariance](16_chapter_attention-02-positional-information.md#subsec_pos-ignores-order)
  - [Absolute Position Embeddings](16_chapter_attention-02-positional-information.md#absolute-position-embeddings)
    - [Learned Positions](16_chapter_attention-02-positional-information.md#learned-positions)
    - [Sinusoidal Encodings](16_chapter_attention-02-positional-information.md#subsec_pos-sinusoidal)
    - [Sinusoidal Encodings as Rotations](16_chapter_attention-02-positional-information.md#sinusoidal-encodings-as-rotations)
  - [Rotary Position Embeddings](16_chapter_attention-02-positional-information.md#subsec_pos-rope)
  - [Distance Penalties and No Encoding](16_chapter_attention-02-positional-information.md#distance-penalties-and-no-encoding)
  - [Extrapolation Beyond the Training Length](16_chapter_attention-02-positional-information.md#extrapolation-beyond-the-training-length)
    - [The Language Model TinyCharLM](16_chapter_attention-02-positional-information.md#subsec_tinycharlm)
    - [The Experiment](16_chapter_attention-02-positional-information.md#subsec_pos-experiment)
    - [Extending a Trained Model's Context](16_chapter_attention-02-positional-information.md#subsec_pos-context-extension)
  - [Summary](16_chapter_attention-02-positional-information.md#summary-4)
  - [Exercises](16_chapter_attention-02-positional-information.md#exercises-4)
- [The Cost of Attention](16_chapter_attention-02-positional-information.md#sec_attention-at-scale)
  - [Quadratic Time and Memory](16_chapter_attention-02-positional-information.md#quadratic-time-and-memory)
    - [Counting FLOPs](16_chapter_attention-02-positional-information.md#counting-flops)
    - [Counting Memory](16_chapter_attention-02-positional-information.md#subsec_attn-counting-memory)
    - [Measuring Time](16_chapter_attention-02-positional-information.md#measuring-time)
  - [Exact Attention Without the Matrix](16_chapter_attention-02-positional-information.md#exact-attention-without-the-matrix)
    - [Blockwise Online Softmax](16_chapter_attention-02-positional-information.md#blockwise-online-softmax)
    - [A Chunked Implementation](16_chapter_attention-02-positional-information.md#subsec_attn-chunked)
    - [Memory Traffic and Fused Kernels](16_chapter_attention-02-positional-information.md#memory-traffic-and-fused-kernels)
  - [Summary](16_chapter_attention-02-positional-information.md#summary-5)
  - [Exercises](16_chapter_attention-02-positional-information.md#exercises-5)
- [Windowed and Linear Attention](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention)
  - [Sliding-Window Attention](16_chapter_attention-02-positional-information.md#sliding-window-attention)
    - [The Band Mask](16_chapter_attention-02-positional-information.md#the-band-mask)
    - [Receptive Field Growth with Depth](16_chapter_attention-02-positional-information.md#subsec_attn-receptive-field)
    - [Global Layers](16_chapter_attention-02-positional-information.md#global-layers)
    - [Tiles in a Fused Kernel](16_chapter_attention-02-positional-information.md#tiles-in-a-fused-kernel)
    - [Windowed and Dense Kernels Compared](16_chapter_attention-02-positional-information.md#windowed-and-dense-kernels-compared)
  - [Linear Attention](16_chapter_attention-02-positional-information.md#linear-attention)
    - [Kernelizing the Score](16_chapter_attention-02-positional-information.md#kernelizing-the-score)
    - [Chunked Computation](16_chapter_attention-02-positional-information.md#chunked-computation)
    - [Capacity and Sharpness](16_chapter_attention-02-positional-information.md#capacity-and-sharpness)
    - [Recall Under Each Mechanism](16_chapter_attention-02-positional-information.md#recall-under-each-mechanism)
  - [Choosing a Mechanism](16_chapter_attention-02-positional-information.md#choosing-a-mechanism)
  - [Summary](16_chapter_attention-02-positional-information.md#summary-6)
  - [Exercises](16_chapter_attention-02-positional-information.md#exercises-6)
- [Attention Circuits](16_chapter_attention-02-positional-information.md#sec_what-attention-computes)
  - [Circuits and the Residual Stream](16_chapter_attention-02-positional-information.md#circuits-and-the-residual-stream)
    - [QK and OV Circuits](16_chapter_attention-02-positional-information.md#qk-and-ov-circuits)
    - [Residual Representations Across Layers](16_chapter_attention-02-positional-information.md#residual-representations-across-layers)
    - [Bigrams, Skip-Trigrams, and the Limits of One Layer](16_chapter_attention-02-positional-information.md#bigrams-skip-trigrams-and-the-limits-of-one-layer)
  - [Copying and Induction](16_chapter_attention-02-positional-information.md#copying-and-induction)
    - [A Repeated-Sequence Task](16_chapter_attention-02-positional-information.md#a-repeated-sequence-task)
    - [A Fixed-Offset Solution](16_chapter_attention-02-positional-information.md#subsec_fixed-offset-shortcut)
    - [A Two-Block Induction Circuit](16_chapter_attention-02-positional-information.md#subsec_two-block-induction)
  - [Evidence for the Circuit](16_chapter_attention-02-positional-information.md#evidence-for-the-circuit)
    - [Attention Patterns of the Learned Heads](16_chapter_attention-02-positional-information.md#attention-patterns-of-the-learned-heads)
    - [The Copy Matrix](16_chapter_attention-02-positional-information.md#the-copy-matrix)
    - [Head Ablation](16_chapter_attention-02-positional-information.md#subsec_head-ablation)
  - [In-Context Learning](16_chapter_attention-02-positional-information.md#in-context-learning)
    - [Generalization to Unseen Patterns](16_chapter_attention-02-positional-information.md#subsec_unseen-patterns)
    - [Induction Heads in Larger Models](16_chapter_attention-02-positional-information.md#subsec_induction-larger-models)
  - [Attention Weights as Explanations](16_chapter_attention-02-positional-information.md#attention-weights-as-explanations)
  - [Summary](16_chapter_attention-02-positional-information.md#summary-7)
  - [Exercises](16_chapter_attention-02-positional-information.md#exercises-7)
- [Further Reading](16_chapter_attention-02-positional-information.md#sec_attention-further-reading)
  - [The Lookup and Its Normalization](16_chapter_attention-02-positional-information.md#the-lookup-and-its-normalization)
    - [Attention as Associative Memory](16_chapter_attention-02-positional-information.md#attention-as-associative-memory)
    - [Monotone Alignment](16_chapter_attention-02-positional-information.md#monotone-alignment)
    - [Weights That Need Not Sum to One](16_chapter_attention-02-positional-information.md#subsec_attention-fr-sinks)
  - [Self-Attention and Heads](16_chapter_attention-02-positional-information.md#self-attention-and-heads)
    - [Origins and Head Redundancy](16_chapter_attention-02-positional-information.md#origins-and-head-redundancy)
  - [Positions](16_chapter_attention-02-positional-information.md#positions)
    - [Learned Relative Positions](16_chapter_attention-02-positional-information.md#learned-relative-positions)
    - [RoPE in Trained Models](16_chapter_attention-02-positional-information.md#subsec_attention-fr-rope)
    - [Length Generalization and Long-Context Utilization](16_chapter_attention-02-positional-information.md#length-generalization-and-long-context-utilization)
  - [Cost](16_chapter_attention-02-positional-information.md#cost)
    - [Early Linear-Complexity Approximations](16_chapter_attention-02-positional-information.md#early-linear-complexity-approximations)
    - [Windows and Content-Adaptive Sparsity in Released Models](16_chapter_attention-02-positional-information.md#windows-and-content-adaptive-sparsity-in-released-models)
    - [FlashAttention-2, FlashAttention-3, and FlexAttention](16_chapter_attention-02-positional-information.md#flashattention-2-flashattention-3-and-flexattention)
    - [Gated Recurrences and Hybrids](16_chapter_attention-02-positional-information.md#subsec_attention-fr-gated)
  - [Circuits in Large Models](16_chapter_attention-02-positional-information.md#circuits-in-large-models)
    - [Activation Patching, Superposition, and Explanation](16_chapter_attention-02-positional-information.md#activation-patching-superposition-and-explanation)
    - [In-Context Learning as an Algorithm](16_chapter_attention-02-positional-information.md#in-context-learning-as-an-algorithm)
  - [Recommended Resources](16_chapter_attention-02-positional-information.md#recommended-resources)

The recurrent models of [Chapter 8](13_chapter_recurrent-neural-networks.md#chap_rnn) read a sequence one token at a
time and compress everything they have seen into a hidden state of fixed
size. If a prediction near the end of a long document depends on a detail
from the first paragraph, the recurrent network must have written that detail
into its hidden state long before knowing it would be needed. Rather than
compressing history into a single vector, can a network retain a
representation at every position and retrieve only what the current
prediction requires?

*Attention* does exactly this. At each lookup, a *query* vector representing
what the current position seeks is scored against a *key* vector at every
candidate position. A softmax converts those scores into nonnegative weights
that sum to one, and the layer returns the weighted average of the *value*
vectors stored at those positions. Because a weighted average is smooth,
gradient descent can train the projections that produce queries, keys, and
values end to end. Running several such lookups in parallel gives *multi-head
attention*. Introduced for neural machine translation so a decoder could
consult every source word directly (Bahdanau et al., 2014),
attention became the sole position-mixing operation in the Transformer
(Vaswani et al., 2017).

Replacing recurrence with all-pairs lookup introduces three new challenges:

1. **Order blindness:** A weighted sum is invariant to permutations of its
   inputs, so positional information must be injected explicitly.
2. **Quadratic scaling:** Scoring all pairs of $n$ tokens requires $O(n^2)$
   operations and memory, motivating both IO-aware exact kernels and sub-quadratic
   approximations.
3. **Mechanistic interpretation:** Attention weights show *where* a head
   reads, not *what* function it computes across layers.

The first three sections construct the layer: differentiable key--value
lookup ([Section 10.1](16_chapter_attention-01-queries-keys-and-values.md#sec_queries-keys-values)), scaled dot-product scoring and
boolean masking ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions)), and multi-head
self-attention ([Section 10.3](16_chapter_attention-01-queries-keys-and-values.md#sec_multihead-attention)).
[Section 10.4](16_chapter_attention-02-positional-information.md#sec_positional-information) addresses sequence order through
absolute, rotary (RoPE), and relative (ALiBi) positional encodings. The next
two sections address computational scale: [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale)
derives tiled online-softmax kernels (FlashAttention) that avoid
materializing the $n \times n$ score matrix, and
[Section 10.6](16_chapter_attention-02-positional-information.md#sec_windowed-linear-attention) examines sliding-window and linear
attention variants. Finally, [Section 10.7](16_chapter_attention-02-positional-information.md#sec_what-attention-computes) analyzes
trained attention circuits through the residual stream, QK/OV decompositions,
and two-layer induction heads, and [Further Reading](16_chapter_attention-02-positional-information.md#sec_attention-further-reading)
surveys extensions and primary literature.

Readers heading directly to [Chapter 11](17_chapter_transformers.md#chap_transformers) need only the first
four sections and the residual-stream formulation at the start of
[Section 10.7](16_chapter_attention-02-positional-information.md#sec_what-attention-computes); the sections on computational cost can
be read alongside [Section 11.3](17_chapter_transformers-01-the-transformer-block.md#sec_kv-cache) and [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn).

