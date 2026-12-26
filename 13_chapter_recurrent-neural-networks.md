# Sequence Models <a id="chap_rnn" name="chap_rnn"></a>

## Table of Contents

- [Working with Sequences](#sec_sequence)
  - [Sequential Data](#sequential-data)
  - [Autoregressive Models](#autoregressive-models)
    - [Fixed Windows](#fixed-windows)
    - [Latent Summaries](#latent-summaries)
    - [From Conditionals to Sequences](#from-conditionals-to-sequences)
  - [Markov Models and Stationarity](#markov-models-and-stationarity)
    - [The Markov Condition](#subsec_markov-models)
    - [Stationarity](#subsec_stationarity)
  - [Forecasting a Noisy Sine Wave](#forecasting-a-noisy-sine-wave)
    - [Data and Model](#data-and-model)
    - [One-Step-Ahead Prediction](#one-step-ahead-prediction)
    - [Multistep Rollout](#multistep-rollout)
    - [Error Growth with the Horizon](#subsec_error-accumulation)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [From Text to Tokens](#sec_text-sequence)
  - [Reading the Dataset](#reading-the-dataset)
  - [Characters, Words, and Bytes](#characters-words-and-bytes)
    - [Characters and Words](#characters-and-words)
    - [From Tokens to Indices](#from-tokens-to-indices)
    - [Text as Bytes](#text-as-bytes)
  - [Byte Pair Encoding](#byte-pair-encoding)
    - [The Merge Rule](#the-merge-rule)
    - [Implementation](#implementation)
    - [Encoding and Decoding](#encoding-and-decoding)
    - [Training on The Time Machine](#training-on-the-time-machine)
    - [Pre-Tokenization](#pre-tokenization)
  - [Special Tokens](#subsec_special-tokens)
  - [Tokenizers in the Wild](#tokenizers-in-the-wild)
    - [The Rank Table of a Production Tokenizer](#the-rank-table-of-a-production-tokenizer)
    - [Verifying Our Implementation](#verifying-our-implementation)
    - [Fertility, Digits, and Glitch Tokens](#subsec_fertility-digits-glitch)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Language Models](#sec_language-model)
  - [$n$-gram Language Models](#subsec_markov-models-and-n-grams)
    - [Markov Models and Counting](#markov-models-and-counting)
    - [Sampling from $n$-gram Models](#sampling-from-n-gram-models)
    - [Count Sparsity](#count-sparsity)
    - [Word Frequency and Zipf's Law](#subsec_natural-lang-stat)
  - [Perplexity and Smoothing](#subsec_perplexity)
    - [Perplexity](#perplexity)
    - [Laplace Smoothing](#laplace-smoothing)
    - [Kneser--Ney Smoothing](#subsec_kneser-ney)
    - [Bits per Byte](#subsec_bits-per-byte)
  - [Partitioning Sequences](#subsec_partitioning-seqs)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Recurrent Neural Networks](#sec_rnn)
  - [Recurrent Neural Networks with Hidden States](#subsec_rnn_w_hidden_states)
    - [Constant Memory per Step](#subsec_rnn-constant-memory)
    - [RNN Language Models and Teacher Forcing](#subsec_teacher-forcing)
  - [An RNN Language Model from Scratch](#sec_rnn-scratch)
    - [The Recurrent Cell](#the-recurrent-cell)
    - [The Embedding and Output Layers](#the-embedding-and-output-layers)
  - [Gradient Clipping](#gradient-clipping)
  - [Training and Evaluation](#training-and-evaluation)
    - [A Plain Model and the Role of Clipping](#a-plain-model-and-the-role-of-clipping)
    - [Embeddings under SGD and a Wider Model with Dropout](#embeddings-under-sgd-and-a-wider-model-with-dropout)
    - [Comparison with Kneser–Ney and Effective Context Horizon](#comparison-with-kneserney-and-effective-context-horizon)
  - [Text Generation](#text-generation)
  - [Concise Implementation](#sec_rnn-concise)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Backpropagation Through Time](#sec_bptt)
  - [Vanishing and Exploding Gradients](#subsec_bptt_analysis)
    - [Remedies for Exploding and Vanishing Gradients](#subsec_bptt-gradient-pathologies)
  - [Truncated Backpropagation Through Time](#truncated-backpropagation-through-time)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Decoding and Generation](#sec_decoding)
  - [The Decoding Problem](#the-decoding-problem)
    - [A Model to Decode From](#a-model-to-decode-from)
  - [Greedy Decoding](#greedy-decoding)
  - [Beam Search](#sec_beam-search)
  - [Sampling](#sampling)
    - [A Unified Sampler](#a-unified-sampler)
    - [Cutoffs on a Trained Model](#cutoffs-on-a-trained-model)
    - [Strategies Compared on One Prefix](#strategies-compared-on-one-prefix)
  - [Evaluation and Cost](#evaluation-and-cost)
    - [The Quality of Generated Text](#subsec_evaluating-generated-text)
    - [The Cost of Generation](#subsec_cost-of-generation)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)

Having spent two chapters on images, we close this part of the book by turning
to sequential data. Every model we have built so far expects an input of fixed
shape, such as a tabular vector of attributes or a $28 \times 28$ grid of
pixels, and treats each example independently. A sentence, an audio recording,
a video, or a stream of sensor measurements behaves quite differently: its
length varies from one example to the next, and its entries depend strongly on
one another and on the order in which they arrive. Consider the opening
sentence of H. G. Wells' *The Time Machine*, which serves as our running
dataset throughout this chapter: "The Time Traveller (for so it will be
convenient to speak of him) was expounding a recondite matter to us." Guessing
the final word requires reading the nineteen words before it in order. How can
a single model make that prediction when the preceding text might be
arbitrarily long?

Claude Shannon framed this question as a guessing game (Shannon, 1951),
estimating the predictability of printed English by asking human readers to
guess a passage one character at a time. A *language model* plays the same
game: it assigns a probability to the next *token* (whether a character, a
subword, or a whole word) given the tokens that preceded it, and can generate
new text by feeding each chosen token back in as its next input.

Because the history already read grows with every step, restricting attention
to a fixed window of recent tokens discards everything earlier. A *recurrent
neural network* (RNN) instead maintains a fixed-size *hidden state* that
summarizes the sequence read so far, updating that state with the same
parameters after every token. Even where modern large language models replace
recurrence with attention ([Chapter 10](16_chapter_attention.md#chap_attention)) or structured state space
models ([Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)), the core machinery of this
chapter—subword tokenization, perplexity and bits-per-byte evaluation, and
autoregressive decoding—carries over unchanged.

We begin by formulating autoregressive sequence forecasting and observing why
multistep rollouts degrade much faster than one-step predictions
([Section 8.1](#sec_sequence)). Next, we convert raw text into subword token
sequences via byte-level Byte Pair Encoding ([Section 8.2](#sec_text-sequence)) and
build count-based $n$-gram language models alongside the perplexity and
bits-per-byte metrics ([Section 8.3](#sec_language-model)). We then formulate and
implement recurrent neural network language models from scratch and with
high-level APIs ([Section 8.4](#sec_rnn)), stabilizing training with gradient
clipping and comparing the learned representations against Kneser--Ney
$n$-grams. Finally, [Section 8.5](#sec_bptt) derives backpropagation through time to
explain why vanilla RNN gradients vanish or explode, and
[Section 8.6](#sec_decoding) studies greedy search, beam search, and truncated
sampling methods for generating text.

## Working with Sequences <a id="sec_sequence" name="sec_sequence"></a>

When an email client sees the prefix "Thank you for your", it naturally
proposes continuations such as "help" or "time". Likewise, a weather service
that records the temperature every hour relies on recent readings to forecast
the next one. In both situations, a good prediction depends not only on what
appeared earlier, but also on the order in which it appeared: scrambling the
words to "your thank for you" changes the continuation entirely, and a falling
temperature curve calls for a very different forecast from a rising one. None
of the models from earlier chapters can capture this structure directly,
because they map a single input of fixed shape—a vector
$\mathbf{x} \in \mathbb{R}^d$—to an output and treat each example as
independent of the rest. A sentence, an audio recording, or a stream of sensor
measurements violates both assumptions: its length varies from one instance to
the next, and its entries depend strongly on one another.

In this section, we recast sequence modeling as a problem we already know how
to solve: regression. We predict each entry from the entries that precede it,
reducing the growing history to a fixed-size input either by keeping a window
of the most recent observations or by maintaining a running summary of
everything seen so far. To test these ideas in a setting where we know the
exact ground truth, we fit a linear autoregressive model on a fixed window to
a noisy sine wave. As we will discover, predicting a single step ahead is
straightforward, whereas predicting many steps ahead by feeding the model
its own predictions is considerably harder. The remainder of the chapter
carries these same principles over to text.

<a id="sequence-working-with-sequences" name="sequence-working-with-sequences"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Sequential Data <a id="sequential-data" name="sequential-data"></a>

A *sequence* is an ordered list of feature vectors
$\mathbf{x}\_1, \ldots, \mathbf{x}\_T$, or in the scalar case, values
$x\_1, \ldots, x\_T$, where the index $t \in \mathbb{Z}^+$ denotes the *time
step* and the length $T$ may vary from one sequence to the next. Familiar
examples abound: text is a sequence of characters, subwords, or words; audio
(whether speech or music) is a sequence of waveform samples or spectrogram
frames; and time series such as stock prices, sensor readings, and patient
vital signs arrive one measurement at a time.

While we continue to assume that *entire* sequences, such as complete documents
or full hospital stays, are drawn independently from a single underlying
distribution over sequences, we certainly cannot assume that entries *within*
a sequence are independent. The medication a patient receives on the tenth
day of a hospital stay depends heavily on what transpired over the preceding
nine days. Far from being a nuisance, this internal dependence is precisely
what makes the past informative: if consecutive entries were independent,
conditioning on earlier observations would tell us nothing about the next one.
Nor do we need to assume that every position in a sequence shares the same
marginal distribution; a document typically looks quite different at its
closing paragraph than at its opening sentence, and a patient's condition
evolves over the course of treatment toward recovery or decline.

Sequence prediction tasks arise in several distinct forms. We may want to
assign a single label to an entire sequence (such as classifying the sentiment
of a movie review), generate a sequence from a fixed input (such as captioning
an image), or map an input sequence to an output sequence (such as translating
a sentence or transcribing speech). Before tackling supervised targets of any
kind, however, it is instructive to model the sequence itself by estimating
its joint probability $P(x\_1, \ldots, x\_T)$. Estimating this distribution
requires no external labels, because every entry naturally serves as the
target for the entries preceding it. Moreover, a model that assigns
probabilities to sequences can both generate new sequences and rank competing
candidates—for instance, choosing the more plausible of two transcriptions
for the same audio clip.

### Autoregressive Models <a id="autoregressive-models" name="autoregressive-models"></a>

Consider a numerical series such as a stock index or an hourly temperature
record. A forecaster deciding how to act on the next measurement is primarily
interested in the conditional distribution of the upcoming value given all
observations seen so far:

$$P(x\_t \mid x\_1, \ldots, x\_{t-1}).$$

Because the prefix $x\_1, \ldots, x\_{t-1}$ appears throughout this chapter, we
abbreviate it as $x\_{\lt t}$. Even when estimating the full conditional
distribution is difficult, its conditional expectation
$\mathbb{E}[x\_t \mid x\_{\lt t}]$ is already a useful summary—one we might attempt
to fit with linear regression ([Section 2.1](07_chapter_linear-regression-01-linear-regression.md#sec_linear_regression)). Any model
that regresses a signal on its own past values is called an *autoregressive
model*, since both the features and the target come from the same series.

There is, however, an immediate snag: the number of conditioning inputs in
$x\_{\lt t}$ grows with $t$, meaning that each time step presents a different
number of features and cannot be fed directly into a fixed-input model. Two
general strategies resolve this mismatch by compressing the history into a
fixed-size representation (Figure: Two ways to give a sequence model a fixed-size input). Both remain
autoregressive, differing only in how much of the past they retain.

#### Fixed Windows <a id="fixed-windows" name="fixed-windows"></a>

The first strategy conditions only on the $m$ most recent observations,
$x\_{t-m}, \ldots, x\_{t-1}$, and discards all earlier history. For every
$t \gt  m$, each training example has exactly $m$ features, so any fixed-input
architecture—linear or deep—applies directly. This is the classical form of
autoregression, with $m$ called the *window length*. Fixed windows are simple
to implement and easy to parallelize across time steps, because every
prediction depends only on its own local slice of the series. Their drawback
is a hard horizon: anything more than $m$ steps in the past is completely
invisible to the model.

#### Latent Summaries <a id="latent-summaries" name="latent-summaries"></a>

The second strategy maintains a fixed-size running summary $\mathbf{h}\_t$ of
all observations $x\_1, \ldots, x\_t$, updating it recursively as each new value
arrives via $\mathbf{h}\_t = g(\mathbf{h}\_{t-1}, x\_t)$ and predicting the next
entry from that summary via $\hat{x}\_{t+1} = f(\mathbf{h}\_t)$. Because
$\mathbf{h}\_t$ is never observed directly, such a model is called a *latent
autoregressive model*. The state vector $\mathbf{h}\_t$ occupies the same
fixed amount of memory regardless of how long the sequence becomes, allowing
the model to summarize an arbitrarily long history in bounded space. Recurrent
neural networks ([Section 8.4](#sec_rnn)) are latent autoregressive models with a
learned transition function $g$, as are the state space models of
[Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn). Deciding what the hidden state should remember and
how to update it reliably are the central design questions of those chapters.

![Two ways to give a sequence model a fixed-size input. (left) A fixed window conditions on the last $m$ observations and discards the rest. (right) A latent summary carries a state $\mathbf{h}\_t$ that summarizes the whole past in fixed size.](img/mdl-rnn-ar-vs-latent.svg)

<a id="fig_ar-vs-latent" name="fig_ar-vs-latent"></a>

#### From Conditionals to Sequences <a id="from-conditionals-to-sequences" name="from-conditionals-to-sequences"></a>

Whichever representation we choose, the one-step conditional distributions
completely specify a probability model over the entire sequence. By the
*chain rule of probability*, any joint distribution factors into a product of
conditionals, one per time step, each conditioned on all preceding entries:

$$P(x\_1, \ldots, x\_T) = \prod\_{t=1}^T P(x\_t \mid x\_{\lt t}).$$

<p align="right">(8.1.1)</p>

<a id="eq_chain_rule" name="eq_chain_rule"></a>

For $t = 1$, the prefix $x\_{\lt 1}$ is empty and the first factor is simply
$P(x\_1)$. Because this identity is exact for every joint distribution over
sequences, modeling the next entry is mathematically equivalent to modeling
the entire sequence. For a three-word phrase, for example,

$$P(\textrm{the}, \textrm{cat}, \textrm{sat}) =
P(\textrm{the})\\, P(\textrm{cat} \mid \textrm{the})\\,
P(\textrm{sat} \mid \textrm{the}, \textrm{cat}),$$

so if a model assigns probabilities $0.05$, $0.01$, and $0.2$ to those three
factors, the sentence receives joint probability $10^{-4}$. In practice, we
score a sequence by summing the logarithms of its conditionals rather than
multiplying them directly, avoiding numerical underflow on long sequences. To
generate a new sequence, we reverse the process: sample $x\_1$, then sample
$x\_2$ given $x\_1$, and continue feeding each newly drawn value into the next
conditional distribution.

Notice that [Eq. 8.1.1](#eq_chain_rule) makes an implicit choice of ordering: we
factored the sequence from left to right. In principle, any permutation of the
indices yields a mathematically valid factorization. In causal domains,
however, the forward direction is usually much easier to model, because
predicting an effect from its causes tends to be simpler than inverting the
process (Peters et al., 2017). Since forecasting the future
from the past is also what we want in practice, we factor sequences left to
right throughout this chapter.

When the sequence entries are discrete tokens, each conditional distribution
is a classifier over the vocabulary, and estimating $P(x\_1, \ldots, x\_T)$ is
known as *language modeling* ([Section 8.3](#sec_language-model)). For the remainder
of this section, we stay with continuous values so that we can focus directly
on the mechanics of autoregressive prediction.

### Markov Models and Stationarity <a id="markov-models-and-stationarity" name="markov-models-and-stationarity"></a>

Using a fixed window implicitly assumes that older observations can be safely
ignored, while fitting a single model across all time steps assumes that the
underlying predictive rule does not drift over time. Both assumptions are
classical concepts in probability and time-series analysis.

#### The Markov Condition <a id="subsec_markov-models" name="subsec_markov-models"></a>

When conditioning on the $m$ most recent steps provides just as much
predictive power as conditioning on the entire history, we say that the
sequence satisfies a *Markov condition*: the future is conditionally
independent of the distant past given the recent past. When $m = 1$, the
process is a *first-order* Markov model; in general, it is an
$m^{\textrm{th}}$-order Markov model. Under the first-order condition, each
factor in [Eq. 8.1.1](#eq_chain_rule) depends solely on its immediate predecessor,
and the joint probability simplifies to a product over adjacent pairs:

$$P(x\_1, \ldots, x\_T) = P(x\_1) \prod\_{t=2}^T P(x\_t \mid x\_{t-1}).$$

Real-world sequences rarely obey a Markov condition exactly. In natural text,
extending the context continues to yield useful information, albeit with
diminishing returns for each additional token. Even so, assuming an
$m^{\textrm{th}}$-order Markov condition is often a practical necessity,
because it keeps the model tractable to compute and estimate from finite data;
even modern large language models operate over a bounded context window rather
than an infinite history. For discrete sequences, the simplest Markov model
estimates $P(x\_t \mid x\_{t-1})$ directly by counting how often each successor
follows each context—the exact principle behind the $n$-gram language models
we build in [Section 8.3](#sec_language-model).

#### Stationarity <a id="subsec_stationarity" name="subsec_stationarity"></a>

Fitting a single predictor across all time steps relies on a second
assumption: that the *dynamics* generating each entry from its predecessors do
not change over time. Processes with time-invariant dynamics are called
*time-homogeneous*—or, more loosely and far more commonly in machine learning,
*stationary*. The observed values themselves may still fluctuate widely; what
remains constant is the conditional distribution
$P(x\_t \mid x\_{t-m}, \ldots, x\_{t-1})$. Crucially, a fixed transition rule
does not force the entries to be identically distributed: the end of a
document still behaves differently from its beginning because the same rule is
evaluated on a different context. Stationarity is what justifies pooling
examples from different parts of a single sequence, or across many sequences, by
sliding a window along the series to assemble one shared training set.

### Forecasting a Noisy Sine Wave <a id="forecasting-a-noisy-sine-wave" name="forecasting-a-noisy-sine-wave"></a>

To see these concepts in action in a setting where we know the exact ground
truth, let us fit a simple autoregressive model to synthetic data and compare
one-step-ahead forecasting against multistep rollouts.

#### Data and Model <a id="data-and-model" name="data-and-model"></a>

We generate a series of $T = 1000$ time steps from a noisy sine wave,
$x\_t = \sin(0.01\\, t) + \epsilon\_t$, where the additive noise
$\epsilon\_t \sim \mathcal{N}(0, 0.2^2)$ is drawn independently at every step.
At this frequency, one full period spans $2\pi / 0.01 \approx 628$ steps.

<a id="sequence-training-1" name="sequence-training-1"></a>

```python
class Data(d2l.DataModule):
    def __init__(self, batch_size=16, T=1000, num_train=600, m=4):
        self.save_hyperparameters()
        self.time = d2l.arange(1, T + 1, dtype=d2l.float32)
        self.x = d2l.sin(0.01 * self.time) + d2l.randn(T) * 0.2
```

Instantiating `Data` and plotting `data.x` against `data.time` shows roughly
one and a half periods of the noisy oscillation.

<a id="sequence-training-2" name="sequence-training-2"></a>

```python
data = Data()
d2l.plot(data.time, data.x, 'time', 'x', xlim=[1, 1000], figsize=(6, 3))
```

To turn this series into supervised training examples, we apply the
fixed-window strategy with window length $m$: each example pairs the feature
vector $(x\_{t-m}, \ldots, x\_{t-1})$ with the target label $y = x\_t$. This
yields $T - m$ examples in total, since the first $m$ entries lack sufficient
history and are simply dropped (zero-padding is a common alternative). The
`lag_features` method builds the entire feature matrix at once, with one
column per lag, and the data loader uses the first 600 examples—just under
one full period of the sine wave—for training. Figure: Lag features and labels for $m = 4$ and $T = 1000$ shows
the resulting table for our setting of $m = 4$ and $T = 1000$.

![Lag features and labels for $m = 4$ and $T = 1000$. Row $i$ pairs the four values $(x\_i, \ldots, x\_{i+3})$ with the label $x\_{i+4}$, so the 996 rows end at $x\_{1000}$. The first 600 rows are used for training and the remaining 396 for validation.](img/mdl-rnn-lag-matrix.svg)

<a id="fig_lag-matrix" name="fig_lag-matrix"></a>

<a id="sequence-training-3" name="sequence-training-3"></a>

```python
@d2l.add_to_class(Data)
def lag_features(self):
    """Features (x_{t-m}, ..., x_{t-1}) and labels x_t for t > m."""
    features = [self.x[i : self.T-self.m+i] for i in range(self.m)]
    return d2l.stack(features, 1), d2l.reshape(self.x[self.m:], (-1, 1))

@d2l.add_to_class(Data)
def get_dataloader(self, train):
    i = slice(0, self.num_train) if train else slice(self.num_train, None)
    return self.get_tensorloader(self.lag_features(), train, i)
```

For our predictor, we use ordinary linear regression over the $m = 4$ lag
features—about the simplest autoregressive model imaginable.

<a id="sequence-training-4" name="sequence-training-4"></a>

```python
model = d2l.LinearRegression(lr=0.01)
trainer = d2l.Trainer(max_epochs=5)
trainer.fit(model, data)
```

#### One-Step-Ahead Prediction <a id="one-step-ahead-prediction" name="one-step-ahead-prediction"></a>

We begin with the easy case: predicting $\hat{x}\_t$ from the *observed*
preceding $m$ values at every time step $t \gt  m$.

<a id="sequence-prediction-1" name="sequence-prediction-1"></a>

```python
features, labels = data.lag_features()
with torch.inference_mode():  # prediction only: record no gradients
    onestep_preds = d2l.numpy(model(features))
```

We overlay the one-step predictions `onestep_preds` on the ground-truth
`labels` across all $T - m = 996$ time steps.

<a id="sequence-one-step-ahead-prediction-1" name="sequence-one-step-ahead-prediction-1"></a>

```python
d2l.plot(data.time[data.m:], [labels, onestep_preds], 'time', 'x',
         legend=['labels', '1-step preds'], figsize=(6, 3))
```

The one-step predictions track the underlying wave closely, even beyond step
600 where the model is evaluated on data outside its training split.

#### Multistep Rollout <a id="multistep-rollout" name="multistep-rollout"></a>

Forecasting multiple steps into the future is considerably more challenging.
Suppose observations stop at time step $t$ and we wish to forecast
$\hat{x}\_{t+5}$. We cannot evaluate the one-step predictor directly, because
$x\_{t+1}, \ldots, x\_{t+4}$ have not been observed. Instead, we feed the
model's own predictions back in as if they were true observations, stepping
forward one time step at a time:

$$
\begin{aligned}
\hat{x}\_{t+1} &= f(x\_{t-3}, x\_{t-2}, x\_{t-1}, x\_{t}), \\
\hat{x}\_{t+2} &= f(x\_{t-2}, x\_{t-1}, x\_{t}, \hat{x}\_{t+1}), \\
\hat{x}\_{t+3} &= f(x\_{t-1}, x\_{t}, \hat{x}\_{t+1}, \hat{x}\_{t+2}),\\
\hat{x}\_{t+4} &= f(x\_{t}, \hat{x}\_{t+1}, \hat{x}\_{t+2}, \hat{x}\_{t+3}),\\
\hat{x}\_{t+5} &= f(\hat{x}\_{t+1}, \hat{x}\_{t+2}, \hat{x}\_{t+3}, \hat{x}\_{t+4}).
\end{aligned}
$$

From the fifth step onward, the model relies exclusively on its own prior
predictions. We refer to $\hat{x}\_{t+k}$ as a *$k$-step-ahead prediction*,
and to the process of chaining one-step predictions forward as a *rollout*.
The code below rolls the linear model forward from $t = 604$—the last value
used by the training split—through the end of the series.

<a id="sequence-prediction-2" name="sequence-prediction-2"></a>

```python
multistep_preds = data.x.clone()
with torch.inference_mode():
    for i in range(data.num_train + data.m, data.T):
        multistep_preds[i] = model(
            multistep_preds[i-data.m : i].reshape(1, -1))
multistep_preds = d2l.numpy(multistep_preds)
```

<a id="sequence-prediction-3" name="sequence-prediction-3"></a>

```python
start = data.num_train + data.m
d2l.plot([data.time, data.time[start:]], [data.x, multistep_preds[start:]],
         'time', 'x', figsize=(6, 3))
ax = d2l.plt.gca()
ax.lines[0].set(color='0.6', linewidth=0.8)  # The series: thin and grey
ax.legend(['observed', 'rollout']);
```

The rollout fails completely to follow the oscillation: starting near the
level of the last observed window, it drifts gradually toward a constant while
the true wave continues to rise and fall. How can a model with such a low
one-step error break down so thoroughly? Inspecting the learned weights
immediately explains why.

<a id="sequence-multistep-rollout-1" name="sequence-multistep-rollout-1"></a>

```python
w, b = model.get_w_b()
print(f'weights on x[t-{data.m}], ..., x[t-1]:',
      d2l.numpy(d2l.reshape(w, -1)).round(3))
```

All four weights sit close to $1/4$, meaning the model has simply learned to
predict the next observation as the average of the previous four. For
one-step prediction, this is a sensible strategy: the sine wave moves by at
most $0.01$ per step, whereas the additive noise has standard deviation $0.2$.
Averaging four noisy measurements cuts the noise variance by a factor of four
(from $0.04$ down to $0.01$), while lagging the slowly varying curve by a step
or two introduces negligible bias. Yet when fed its own outputs, a moving
average can only perpetuate its current level—and because the weights sum to
slightly less than one, that level slowly decays toward the rollout's fixed
point $b / (1 - \sum\_i w\_i)$, where $b$ is the bias (a ratio of two small
numbers, so the exact asymptote varies from run to run). The model never
learned the curvature of the sine wave because the one-step objective barely
rewarded doing so, and over long horizons that omission dominates the error.
Importantly, linearity itself is not the culprit. Without noise, a sine wave
satisfies the exact second-order recurrence
$x\_t = 2\cos(0.01)\\, x\_{t-1} - x\_{t-2}$, so just two lags with weights near
$2$ and $-1$ would reproduce the oscillation indefinitely. In the presence of
noise, however, those weights would amplify the noise variance fivefold, so
minimizing one-step squared error pushes the fit toward averaging instead
(exercise [Window length](#ex_sequence-window-length)).

#### Error Growth with the Horizon <a id="subsec_error-accumulation" name="subsec_error-accumulation"></a>

To measure how rapidly the forecast degrades as the horizon $k$ grows, we
compute $k$-step-ahead predictions starting from every valid position in the
series simultaneously. The helper `k_step_pred` maintains a list of columns,
one entry per starting index: it begins with the $m$ observed lags and then
appends each round of predictions computed from the most recent $m$ columns,
returning a list whose $(j-1)^{\textrm{th}}$ element contains the
$j$-step-ahead forecasts.

<a id="sequence-prediction-4" name="sequence-prediction-4"></a>

```python
def k_step_pred(model, x, m, k):
    """Predictions 1, 2, ..., k steps ahead from every start position."""
    n = len(x) - m - k + 1                       # number of start positions
    columns = [x[i : i + n] for i in range(m)]   # observed lags
    for j in range(k):
        preds = model(d2l.stack(columns[j : j + m], 1))
        columns.append(d2l.reshape(preds, -1))
    return columns[m:]                           # entry j-1: j steps ahead
```

Using `k_step_pred`, we roll the trained model forward up to $k = 64$ steps
ahead from every valid starting window in `data.x`.

<a id="sequence-prediction-5" name="sequence-prediction-5"></a>

```python
steps = (1, 4, 16, 64)
with torch.inference_mode():
    preds = k_step_pred(model, data.x, data.m, steps[-1])
```

We now plot the resulting forecast curves at horizons $k \in \\{1, 4, 16, 64\\}$
from `preds` to see how errors accumulate with horizon length.

<a id="sequence-error-accumulation-1" name="sequence-error-accumulation-1"></a>

```python
d2l.plot([data.time[data.m+k-1 : data.T-steps[-1]+k] for k in steps],
         [d2l.numpy(preds[k-1]) for k in steps], 'time', 'x',
         legend=[f'{k}-step preds' for k in steps], figsize=(6, 3))
```

The 1-step and 4-step forecasts track the series closely, whereas the 16-step
forecast lags noticeably behind and the 64-step forecast looks like a copy of
the wave shifted by roughly 64 steps and visibly damped in amplitude (with the
degree of shrinkage governed by how far the sum of weights falls below one).
We can quantify this degradation via the mean squared error against the
observed values, using the variance of the series—the error of a trivial
constant forecast predicting the mean—as a baseline.

<a id="sequence-error-accumulation-2" name="sequence-error-accumulation-2"></a>

```python
x = d2l.numpy(data.x)
for k in steps:
    err = d2l.numpy(preds[k-1]) - x[data.m+k-1 : data.T-steps[-1]+k]
    print(f'{k:2d} steps ahead: mean squared error {(err**2).mean():.3f}')
print(f'variance of the series: {x.var():.3f}')
```

One step ahead, the mean squared error sits near $0.05$: the irreducible
noise variance $0.2^2 = 0.04$ plus the $0.01$ noise variance remaining in an
average of four observations. The subsequent growth with $k$ is explained
almost entirely by the phase lag. Because a $k$-step forecast roughly
reproduces the level of the series $k$ steps earlier, its additional error
equals how much the sine wave moves over $k$ steps. Averaged over the phase
$a$ of the wave, that squared change is

$$\frac{1}{2\pi}\int\_0^{2\pi} \bigl(\sin(a + 0.01\\,k) - \sin a\bigr)^2 \\, da
= 1 - \cos(0.01\\,k),$$

which evaluates to $0.001$ for $k = 4$, $0.013$ for $k = 16$, and $0.20$ for
$k = 64$. Adding the baseline floor of $0.05$ yields predicted errors of about
$0.05$, $0.05$, $0.065$, and $0.25$—closely matching our measurements. By 64
steps ahead, the error is four to six times the one-step error and already
roughly half the variance of the entire series.

Notice an important subtlety: none of this error arose from runaway
accumulation. Because the averaging model damps whatever is fed back into it,
its rollout decays smoothly toward a constant rather than diverging; the
$k$-step forecast misses the target because the true wave has moved on, not
because small errors compounded exponentially. More broadly, a
model trained strictly on a one-step objective learns only what helps one step
ahead. When rolled out over many steps, performance depends on capturing the
true underlying dynamics, and a low one-step loss offers no guarantee that
those dynamics have been learned.

Multistep rollouts also face a second, more famous failure mode that this
damped linear model does not exhibit: because every prediction error becomes
part of the input for all subsequent steps, a model that amplifies rather than
damps perturbations can drift progressively further away from the data
distribution. In language modeling, a few unfortunate sampled tokens can steer
a generator into unnatural phrasing unlike anything seen during training,
leading it off topic or into repetitive loops; learned physical simulators
lose stability over long trajectories for much the same reason. Two broad
strategies help mitigate this mismatch. During training, a model can be
exposed to its own predictions alongside ground-truth histories so that
imperfect prefixes are no longer out of distribution. At inference time, the decoding rule
that converts each predicted distribution into a concrete output can be
designed to suppress low-probability choices that derail a rollout—a topic we
return to for text in [Section 8.6](#sec_decoding). First, however, we need to
convert raw text into a representation that sequence models can process.

### Summary <a id="summary" name="summary"></a>

Autoregressive models cast sequence modeling as supervised prediction by
estimating each entry from its predecessors, using either a fixed window of
the $m$ most recent observations (the principle behind $n$-grams) or a
bounded-size latent state that summarizes the entire past (the principle
behind recurrent networks). By the chain rule of probability, multiplying the
one-step conditional distributions yields a complete probabilistic model of
the sequence capable of both scoring and generating sequences. Fitting a
single model across all time steps relies on stationarity—the assumption that
the conditional rule generating each entry from its history does not change
over time. Finally, strong one-step accuracy does not ensure strong multistep
forecasting, because one-step training rewards only short-range features: on
our noisy sine wave, an averaging linear model approaches the one-step noise
floor yet incurs four to six times greater error 64 steps ahead, even before
accounting for the compounding drift that afflicts models whose errors amplify
during rollouts.

### Exercises <a id="exercises" name="exercises"></a>

1. <a id="ex_sequence-window-length" name="ex_sequence-window-length"></a>[code] **Window length.** `Data` supplies `m=4` lag features and
   `d2l.LinearRegression` fits them.
    1. Increase `m` and retrain. How many past observations are needed
       before the validation error stops improving?
    1. Remove the noise term in `Data` and fit `m=2`. Compare the two
       weights with $2\cos(0.01)$ and $-1$, and roll the model out. Then
       restore the noise at standard deviations between $0.001$ and $0.2$.
       At what noise level do the weights give up the curvature and turn
       to averaging?

1. [code] **Nonlinear autoregressor.** Replace `d2l.LinearRegression` by a
   small MLP on the same four lag features and retrain, possibly for more
   epochs. How do the one-step and the multistep predictions change?

1. [code] **Error growth with the horizon.** For each $k$, the last entry
   of the list that `k_step_pred(model, data.x, data.m, k)` returns holds
   the $k$-step-ahead predictions of `data.x[data.m+k-1:]`.
    1. For $k \in \\{1, 2, 4, \ldots, 256\\}$, plot the mean squared
       $k$-step error against $k$ on a logarithmic axis. Where does the
       curve bend upward, and how does the bend relate to the damping of
       the 16-step and 64-step forecasts?
    1. Find the smallest $k$ at which the mean squared $k$-step error
       exceeds the variance of the series. What does a forecast beyond
       this horizon offer over the constant forecast?

1. [code] **Dilated and averaged lags.** ● Keep four features for
   `d2l.LinearRegression` but let them reach further back: once as the
   lags $x\_{t-1}, x\_{t-2}, x\_{t-4}, x\_{t-8}$, and once as the four block
   means $\frac{1}{4}\sum\_{i=0}^{3} x\_{t-4j+i}$ for $j = 1, \ldots, 4$.
   Compare their validation errors with those for $m = 4$ and
   $m = 16$. Which construction helps, and why?

1. [code] **Regime switching.** ● Replace the single sine in `Data` by a
   series that alternates between $\sin(0.01\\,t)$ and $\sin(0.05\\,t)$
   every 200 time steps, and keep the additive noise. Both regimes then
   occur among the training examples and among the validation examples.
   The switching series violates the stationarity assumption
   of [Stationarity](#subsec_stationarity). Does one linear model with $m = 4$
   nevertheless fit both regimes, and why? Report training and validation
   error for each regime separately and locate the positions along the
   series where the fit is worst.

[Discussions](https://d2l.discourse.group/t/114)

## From Text to Tokens <a id="sec_text-sequence" name="sec_text-sequence"></a>

Most sequences we model in this chapter are text, which introduces a challenge
that the synthetic numerical series of [Section 8.1](#sec_sequence) did not: neural
networks operate on vectors of numbers, whereas text arrives as a raw string of
characters. Before we can train any language model, we must decide how to
segment a string into *tokens* (the atomic units treated as observations
$x\_t$) and how to map each token to a numerical index. This seemingly mundane
preprocessing choice has far-reaching consequences: it determines the size of
the model's embedding and output layers, the sequence length of every document
the model reads, and even how hard tasks such as arithmetic turn out to be.
Splitting *The Time Machine* into individual characters forces a model to step
through roughly 170,000 time steps; splitting it into whole words requires an
output class for each of about 4,600 distinct words while still breaking on
any word not seen during training. For this reason, every modern language model
ships with a dedicated tokenizer, and it is best to think of the tokenizer as
an integral part of the model itself.

We begin by comparing character-level and word-level tokenization, which lie
at opposite ends of the trade-off between vocabulary size and sequence length.
We then drop down to raw bytes as a universal base alphabet and learn a
subword vocabulary directly from data using *byte pair encoding* (BPE), the
scheme underlying the GPT family of models
(Sennrich et al., 2015; Radford et al., 2019). Our from-scratch
implementation is only a few dozen lines of Python, yet it reproduces GPT-2's
production tokenizer token for token.

### Reading the Dataset <a id="reading-the-dataset" name="reading-the-dataset"></a>

Throughout this chapter, our running corpus is H. G. Wells'
[The Time Machine](http://www.gutenberg.org/ebooks/35), a novella of just over
30,000 words. Although real-world pretraining corpora run to trillions of
tokens, this dataset is rich enough to exhibit the statistical properties of
natural language while remaining small enough to tokenize in seconds. The
`_download` method below fetches the book and reads the raw text into a single
string.

<a id="text-sequence-converting-raw-text-into-sequence-data" name="text-sequence-converting-raw-text-into-sequence-data"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="text-sequence-reading-the-dataset-3" name="text-sequence-reading-the-dataset-3"></a>

```python
import collections
import re
import tiktoken
```

<a id="text-sequence-reading-the-dataset-1" name="text-sequence-reading-the-dataset-1"></a>

```python
class TimeMachine(d2l.DataModule): #@save
    """The Time Machine dataset."""
    def _download(self):
        fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', self.root,
                             '090b5e7e70c295757f55df93cb0a180b9691891a')
        with open(fname) as f:
            return f.read()

data = TimeMachine()
raw_text = data._download()
raw_text[:60]
```

Classical NLP pipelines normalized raw text aggressively—stripping out
punctuation, folding all letters to lowercase, and only then splitting the
cleaned string into tokens. We keep a simple normalization step here for the
character- and word-level comparisons below, as well as for later sections
that still use those pipelines. Still, such preprocessing is undeniably crude:
it discards informative signals (capitalization distinguishes "Bill" from
"bill") and bakes in brittle assumptions about which characters matter. By
contrast, the byte-level tokenizer we construct later in this section requires
no normalization whatsoever.

<a id="text-sequence-reading-the-dataset-2" name="text-sequence-reading-the-dataset-2"></a>

```python
@d2l.add_to_class(TimeMachine)  #@save
def _preprocess(self, text):
    return re.sub('[^A-Za-z]+', ' ', text).lower()

text = data._preprocess(raw_text)
text[:60]
```

### Characters, Words, and Bytes <a id="characters-words-and-bytes" name="characters-words-and-bytes"></a>

#### Characters and Words <a id="characters-and-words" name="characters-and-words"></a>

Because a sequence model processes one token per time step, the two most
natural choices of token are individual characters and whole words. Let us
examine both, starting with characters.

<a id="text-sequence-tokenization" name="text-sequence-tokenization"></a>

```python
@d2l.add_to_class(TimeMachine)  #@save
def _tokenize(self, text):
    return list(text)

tokens = data._tokenize(text)
','.join(tokens[:30])
```

Splitting on whitespace produces word tokens instead. For each scheme, we
count both the number of *distinct* token types (which sets the vocabulary
size) and the total number of tokens in the corpus (which sets the sequence
length).

<a id="text-sequence-two-ends-of-a-spectrum-1" name="text-sequence-two-ends-of-a-spectrum-1"></a>

```python
words = text.split()
print(f'characters: {len(set(tokens)):>6} distinct, '
      f'{len(tokens):>7} tokens in the corpus')
print(f'words:      {len(set(words)):>6} distinct, '
      f'{len(words):>7} tokens in the corpus')
```

Character-level tokenization of our normalized text requires only 27 symbols
and can never encounter an unknown letter, yet it stretches the novella across
more than 170,000 time steps, forcing any long-range dependency, such as
agreement between a subject and its verb, to span dozens of steps. Word-level
tokenization compresses the same text into roughly one-fifth as many tokens,
each carrying far more semantic content. Even on this short novella, however,
splitting into words already yields thousands of distinct types, and the
vocabulary grows continually with the corpus: every proper name, typographical
error, and inflection ("traveller", "travellers", "travelled") claims its own
entry, most of which appear only once or twice ([Section 8.3](#sec_language-model)).
Worse still, any word absent from the training set is *out of vocabulary*
(OOV) at test time. Figure: Tokenization granularities on one trade-off curve: a larger… illustrates this
fundamental trade-off: enlarging the vocabulary shortens the resulting
sequences, and the central design question is where along this spectrum to
operate. Subword tokenizers allow us to choose that operating point flexibly,
and most of the remainder of this section is devoted to building one.

![Tokenization granularities on one trade-off curve: a larger vocabulary encodes the same text in fewer tokens. Bytes never fall out of vocabulary; a fixed word list does. Byte pair encoding interpolates between the extremes.](img/mdl-rnn-granularity-spectrum.svg)

<a id="fig_granularity_spectrum" name="fig_granularity_spectrum"></a>

#### From Tokens to Indices <a id="from-tokens-to-indices" name="from-tokens-to-indices"></a>

Before moving to subwords, let us complete the classical pipeline, which
several later sections of the book still use. Because neural networks operate
on integer indices rather than strings, character and word pipelines rely on a
*vocabulary* object that assigns each distinct token an index, sorted from most
to least frequent, and maps unseen tokens to a reserved `<unk>` entry. Rare
tokens occurring fewer than `min_freq` times can also be pruned to keep the
vocabulary compact, falling back to `<unk>` as well.

<a id="text-sequence-vocabulary-1" name="text-sequence-vocabulary-1"></a>

```python
class Vocab:  #@save
    """Vocabulary for text."""
    def __init__(self, tokens=(), min_freq=0, reserved_tokens=()):
        # Flatten a 2D list if needed
        if tokens and isinstance(tokens[0], list):
            tokens = [token for line in tokens for token in line]
        # Count token frequencies
        counter = collections.Counter(tokens)
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1],
                                  reverse=True)
        # The list of unique tokens, ordered by descending frequency.
        # Reserve <unk> at index 0 so vocab[0] is the unknown token.
        self.idx_to_token = ['<unk>'] + list(reserved_tokens) + [
            token for token, freq in self.token_freqs
            if freq >= min_freq and token not in reserved_tokens]
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if isinstance(indices, (list, tuple)) or getattr(indices, 'ndim', 0):
            return [self.idx_to_token[int(index)] for index in indices]
        return self.idx_to_token[int(indices)]

    @property
    def unk(self):  # Index for the unknown token
        return self.token_to_idx['<unk>']
```

To test `Vocab`, we build a vocabulary over our character `tokens`, map the
first ten characters to integer `indices`, and invert them with
`vocab.to_tokens`.

<a id="text-sequence-vocabulary-2" name="text-sequence-vocabulary-2"></a>

```python
vocab = Vocab(tokens)
indices = vocab[tokens[:10]]
print('indices:', indices)
print('tokens:', vocab.to_tokens(indices))
```

The `build` convenience method packages this entire classical
pipeline (preprocessing, tokenizing, and indexing) into a single call that
returns the corpus of integer indices alongside its vocabulary.

<a id="text-sequence-putting-it-all-together" name="text-sequence-putting-it-all-together"></a>

```python
@d2l.add_to_class(TimeMachine)  #@save
def build(self, raw_text, vocab=None):
    tokens = self._tokenize(self._preprocess(raw_text))
    if vocab is None: vocab = Vocab(tokens)
    corpus = [vocab[token] for token in tokens]
    return corpus, vocab

corpus, vocab = data.build(raw_text)
len(corpus), len(vocab)
```

#### Text as Bytes <a id="text-as-bytes" name="text-as-bytes"></a>

To interpolate smoothly between characters and words, we first need a base
alphabet capable of representing every possible string. Characters themselves
are surprisingly ill-suited for this role: Unicode defines roughly 150,000
characters across scripts, diacritics, mathematical symbols, and emoji, so a
character-level vocabulary ceases to be small as soon as we step beyond plain
English. Modern tokenizers drop one level lower. Every string stored on a
computer is ultimately represented as a sequence of *bytes* under a character
encoding, almost universally UTF-8. Because a single byte takes one of only
$2^8 = 256$ values, a byte-level base vocabulary contains just 256 symbols and
can *never* encounter an out-of-vocabulary input: any string, in any language,
complete with punctuation, code, or typos, decomposes cleanly into bytes.

UTF-8 achieves this universality through a variable-length encoding that uses
one byte for standard ASCII characters and up to four bytes for less common
scripts and symbols.

<a id="text-sequence-text-as-bytes" name="text-sequence-text-as-bytes"></a>

```python
s = 'Hello, naïve café: 你好 🚀'
print(len(s), 'characters,', len(s.encode('utf-8')), 'bytes')
for ch in 'a é 你 🚀'.split():
    print(repr(ch), '->', list(ch.encode('utf-8')))
n_bytes = len(raw_text.encode('utf-8'))
print(f'The novella: {n_bytes} bytes, {n_bytes / len(words):.1f} per word')
```

The price of this universal alphabet is sequence length. Our novella expands
to nearly 180,000 bytes (more than five tokens per word), and because accented
letters such as "é" require two bytes, Chinese characters three, and emoji
four, raw byte sequences stretch non-English text even further. Everything
that follows preserves the universality of bytes while compressing sequences
back down to manageable lengths.

### Byte Pair Encoding <a id="byte-pair-encoding" name="byte-pair-encoding"></a>

#### The Merge Rule <a id="the-merge-rule" name="the-merge-rule"></a>

Byte pair encoding (BPE) began as a compression scheme: replace the most
frequent pair of adjacent bytes by a new symbol, and repeat (Gage, 1994).
Sennrich et al. (2015) applied the same rule to the characters
inside words to obtain subword units for machine translation, and GPT-2
returned it to raw bytes (Radford et al., 2019). This byte-level
variant is the one we build. It begins with the 256 single-byte symbols and
grows its vocabulary greedily: at each iteration, it counts every adjacent
*pair* of tokens in the training corpus, merges the most frequent pair into a
single new token, and repeats until the vocabulary reaches its target size.
Because each merge shortens the corpus by
exactly the number of occurrences it replaces, BPE acts as a greedy
compression algorithm whose learned vocabulary forms a dictionary of the
corpus's most common recurring fragments.

Tracing the algorithm by hand makes its behavior transparent. Consider a toy
corpus containing five distinct words across eight occurrences:

```
hug pug pun bun hugs hug hug pug
```

The raw corpus is 32 bytes long. The most frequent adjacent pair is (`u`, `g`),
appearing six times (inside "hug", "pug", and "hugs"), so the first merge
introduces the new token `ug`. After substituting `ug` everywhere, the most
frequent adjacent pair becomes (`h`, `ug`), and the process continues:

| step | most frequent pair | count | new token | corpus length |
|:----:|:------------------:|:-----:|:---------:|:-------------:|
| 0    | (start from bytes) |       |           | 32            |
| 1    | `u`, `g`           | 6     | `ug`      | 26            |
| 2    | `h`, `ug`          | 4 (tie) | `hug`   | 22            |
| 3    | `hug`, `' '`       | 3 (tie) | `'hug '` | 19           |

Note that steps 2 and 3 involve ties: (`ug`, `' '`) also appears four times at
step 2, while (`' '`, `p`) and (`' '`, `hug`) also appear three times at step
3. Following standard convention, we break ties in favor of the pair that
occurs earliest in the corpus.

Two important properties emerge directly from this trace. First, merges
compose hierarchically: because `hug` is formed from `h` and `ug`, the learned
vocabulary defines a *merge tree* over the byte alphabet
(Figure: The first three merges learned on the toy corpus form a tree over the…), allowing any unseen text to be segmented by
replaying the learned merges. The word "hugs", for instance, splits cleanly
into `hug` and `s`, while the rare word "bun" remains three raw bytes—any
substring untouched by learned merges simply falls back to individual bytes.
Second, notice that step 3 fused a word with its *trailing space*. While a
trailing space is benign on its own, nothing prevents subsequent merges from
attaching the beginning of the following word as well. On a real corpus,
unconstrained BPE readily creates multi-word tokens, a flaw we remedy shortly.

![The first three merges learned on the toy corpus form a tree over the byte alphabet. New text reuses the tree: "hugs" becomes two tokens, while unseen fragments fall back to bytes.](img/mdl-rnn-merge-tree.svg)

<a id="fig_merge_tree" name="fig_merge_tree"></a>

#### Implementation <a id="implementation" name="implementation"></a>

We implement the BPE algorithm in three concise pieces. First, the
`BPETokenizer` class holds the tokenizer's state: token ids 0 through 255
represent raw bytes, and each learned merge receives the next available
integer id, so ids double as merge *ranks* (a smaller id indicates an earlier
merge). The dictionary `merges` maps each merged pair of ids to its new id,
while `vocab` maps every id to its corresponding byte string. The `pattern`
and `specials` arguments, along with `byte_ids`, come into play later in this
section and can be ignored for the moment. We also import the `regex` package,
an extension of Python's standard `re` module that supports Unicode character
classes (such as `\p{L}` for any letter) needed for pre-tokenization.

<a id="text-sequence-implementation-1" name="text-sequence-implementation-1"></a>

```python
#@save
import regex

class BPETokenizer:  #@save
    """Byte-level BPE tokenizer trained by iterated most-frequent-pair
    merges.

    Token ids 0..255 are raw bytes; learned merges get ids
    256..vocab_size-1; special tokens sit above those and are never
    produced by BPE itself. `pattern` is an optional pre-tokenization
    regex: text is split into chunks and merges never cross chunk
    boundaries.
    """

    GPT2_PATTERN = (r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+"
                    r"| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")

    def __init__(self, vocab_size=1024, pattern=None,
                 specials=('<pad>', '<bos>', '<eos>')):
        self.vocab_size, self.pattern = vocab_size, pattern
        self.merges = {}                                  # (id, id) -> new id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.byte_ids = list(range(256))                  # byte value -> id
        self.specials = {s: vocab_size + i for i, s in enumerate(specials)}

    def __len__(self):
        return self.vocab_size + len(self.specials)

    @property
    def pad(self):
        return self.specials['<pad>']

    @property
    def bos(self):
        return self.specials['<bos>']

    @property
    def eos(self):
        return self.specials['<eos>']

    def _chunks(self, text):
        return [text] if self.pattern is None else regex.findall(
            self.pattern, text)
```

Both training and encoding depend on a single core operation: replacing every
occurrence of a target pair of adjacent ids with the id of their merged token.
The helper `_merge` scans left to right, writing `new_id` and advancing by two
whenever `pair` matches, and copying one id otherwise. Consequently, on the
string `aaa`, the pair (`a`, `a`) is replaced once on the left rather than
overlappingly.

<a id="text-sequence-implementation-3" name="text-sequence-implementation-3"></a>

```python
@d2l.add_to_class(BPETokenizer)  #@save
def _merge(self, ids, pair, new_id):
    """Replace every occurrence of pair in ids by new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)  # Merge the pair and skip past it
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

Training repeats the same loop we traced by hand: count all adjacent pairs,
merge the most frequent pair everywhere, and record the resulting rule. Just
as in the trace, ties are broken in favor of whichever pair was seen first—the
exact behavior of Python's `max`. One practical optimization is that identical
text chunks are stored only once, with their pair counts weighted by the
chunk's frequency in the corpus. Before pre-tokenization, the entire corpus is
a single chunk with weight 1; once pre-tokenization breaks text into words, a
common word is processed once instead of thousands of times. Production BPE
trainers go further by updating pair counts incrementally around each merge;
here we simply recount after each step, trading speed for clarity.

<a id="text-sequence-implementation-4" name="text-sequence-implementation-4"></a>

```python
@d2l.add_to_class(BPETokenizer)  #@save
def train(self, text):
    """Learn vocab_size - 256 merges, most frequent pair first."""
    chunk_freq = collections.Counter(self._chunks(text))
    seqs = [list(chunk.encode('utf-8')) for chunk in chunk_freq]
    for new_id in range(256, self.vocab_size):
        pairs = collections.Counter()
        for seq, w in zip(seqs, chunk_freq.values()):
            for pair in zip(seq, seq[1:]):
                pairs[pair] += w  # A chunk that occurs w times counts w times
        if not pairs:
            break  # nothing left to merge
        pair = max(pairs, key=pairs.get)
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        seqs = [self._merge(seq, pair, new_id) for seq in seqs]
```

Training `BPETokenizer` for three merges (`vocab_size=256 + 3`) on our toy
corpus and inspecting `toy_tok.merges` reproduces the three merge steps from
our hand trace above:

<a id="text-sequence-implementation-2" name="text-sequence-implementation-2"></a>

```python
toy_tok = BPETokenizer(vocab_size=256 + 3)
toy_tok.train('hug pug pun bun hugs hug hug pug')
for (a, b), new_id in toy_tok.merges.items():
    print(f'{toy_tok.vocab[a]} + {toy_tok.vocab[b]} -> '
          f'{toy_tok.vocab[new_id]}')
```

#### Encoding and Decoding <a id="encoding-and-decoding" name="encoding-and-decoding"></a>

Training produces a merge table. To *encode* new text, we start from its raw
UTF-8 bytes and repeatedly merge the adjacent pair with the lowest merge rank
until no adjacent pair appears in the table. Notice that encoding consults
only the merge ranks—never corpus counts—so it is a pure function of the
learned table: **the tokenizer is completely defined by its merge ranks**.
Applying the lowest-ranked merge first faithfully retraces training, because
each training merge was learned on text where all earlier merges had already
been applied (a property formalized in the exercises). Decoding is simpler
still: every token id maps directly to a byte sequence, so we concatenate the
bytes and decode them as UTF-8, using `errors='replace'` so that any partial
or malformed byte sequence emitted by a generative model degrades gracefully
instead of raising an exception.

<a id="text-sequence-encoding-and-decoding-1" name="text-sequence-encoding-and-decoding-1"></a>

```python
@d2l.add_to_class(BPETokenizer)  #@save
def _encode_chunk(self, text_bytes):
    ids = [self.byte_ids[b] for b in text_bytes]
    while len(ids) > 1:
        # The lowest-rank merge applicable anywhere in this chunk
        pair = min(zip(ids, ids[1:]),
                   key=lambda p: self.merges.get(p, float('inf')))
        if pair not in self.merges:
            break
        ids = self._merge(ids, pair, self.merges[pair])
    return ids

@d2l.add_to_class(BPETokenizer)  #@save
def encode(self, text, allow_special=False):
    if allow_special and self.specials:
        pat = '(' + '|'.join(regex.escape(s) for s in self.specials) + ')'
        ids = []
        for part in regex.split(pat, text):
            if part in self.specials:
                ids.append(self.specials[part])
            elif part:
                ids.extend(self.encode(part))
        return ids
    return [i for chunk in self._chunks(text)
            for i in self._encode_chunk(chunk.encode('utf-8'))]

@d2l.add_to_class(BPETokenizer)  #@save
def decode(self, ids):
    specials = {i: s.encode('utf-8') for s, i in self.specials.items()}
    data = b''.join(self.vocab[i] if i in self.vocab else specials[i]
                    for i in ids)
    return data.decode('utf-8', errors='replace')
```

On the toy tokenizer, encoding matches our hand trace and decoding recovers
the original string cleanly.

<a id="text-sequence-encoding-and-decoding-2" name="text-sequence-encoding-and-decoding-2"></a>

```python
print([toy_tok.vocab[i] for i in toy_tok.encode('hugs')])
print([toy_tok.vocab[i] for i in toy_tok.encode('bun')])
toy_tok.decode(toy_tok.encode('hug pug hugs'))
```

#### Training on The Time Machine <a id="training-on-the-time-machine" name="training-on-the-time-machine"></a>

To see what BPE learns from real prose, we train it on *The Time Machine*.
Because token lists and generated passages often exceed the width of a
printed page, we first define a small printing helper that wraps long lines
neatly for use here and throughout the rest of the book.

<a id="text-sequence-training-on-the-time-machine-3" name="text-sequence-training-on-the-time-machine-3"></a>

```python
#@save
import textwrap

def print_wrapped(*args, width=76):  #@save
    """Print like `print`, folding each line to the width of a page."""
    for line in ' '.join(str(a) for a in args).split('\n'):
        print(textwrap.fill(line, width, subsequent_indent='    '))
```

We now train a 1,024-token vocabulary directly on the raw, unnormalized text
of the novella. The earliest merges capture common letter pairs, whereas the
final merges assemble whole words from Wells' prose. Notice, however, that
one token in the encoded sample below is the two-word composite
`"Time Traveller "`, spaces and all—an artifact we examine next.

<a id="text-sequence-training-on-the-time-machine-1" name="text-sequence-training-on-the-time-machine-1"></a>

```python
tok = BPETokenizer(vocab_size=1024)
tok.train(raw_text)
merged_ids = list(tok.merges.values())
print('first:', [tok.vocab[i] for i in merged_ids[:8]])
print('last: ', [tok.vocab[i] for i in merged_ids[-8:]])
ids = tok.encode('The Time Traveller smiled. Are you sure?')
print_wrapped(len(ids), 'tokens:', [tok.vocab[i] for i in ids])
```

How much shorter does a sequence become as we enlarge the vocabulary? Because
merges are numbered in the exact order they are learned, any smaller BPE
vocabulary is a *prefix* of a larger one trained on the same corpus: retaining
only merges with id strictly below $|\mathcal{V}|$ reproduces the exact
tokenizer we would have obtained by stopping training at size $|\mathcal{V}|$.
A single training run therefore lets us sweep vocabulary sizes from 256 up to
4,096. Below, we measure compression in bytes per token on the first 10,000
characters of the novella (exercise [Pre-tokenization ablation](#ex_text-sequence-pretok-ablation)
evaluates held-out text).

<a id="text-sequence-training-on-the-time-machine-2" name="text-sequence-training-on-the-time-machine-2"></a>

```python
big = BPETokenizer(vocab_size=4096)
big.train(raw_text)
excerpt = raw_text[:10000]
sizes = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
ratios = []
for v in sizes:
    sub = BPETokenizer(vocab_size=v)  # the first v - 256 merges of big
    sub.merges = {p: i for p, i in big.merges.items() if i < v}
    sub.vocab = {i: b for i, b in big.vocab.items() if i < v}
    ratios.append(len(excerpt.encode('utf-8')) / len(sub.encode(excerpt)))
d2l.plot(sizes, [ratios], 'vocabulary size', 'bytes per token',
         xscale='log')
```

Each doubling of the vocabulary buys roughly a constant gain in compression,
so bytes per token grows approximately logarithmically with vocabulary size.
This scaling follows directly from the greedy merge rule: early merges such as
`"e "`, `"th"`, and `"d "` collapse thousands of occurrences apiece, whereas
the 4,000th merge collapses only a handful. We should be careful, however, not
to extrapolate this curve blindly to production vocabularies of 50,000 to
200,000 tokens. The upper end of our plot is flattered because we evaluated on
the same text used to train the tokenizer, where a 4,096-token vocabulary has
memorized words and phrases specific to *The Time Machine*. On general English
prose, production vocabularies typically achieve four to five bytes per
token—roughly one token per word—as we verify below, devoting their extra
capacity to rarer words, source code, and (in multilingual vocabularies such
as `o200k_base`) other languages.

#### Pre-Tokenization <a id="pre-tokenization" name="pre-tokenization"></a>

The composite `"Time Traveller "` is hardly an isolated case. Alongside true
word fragments, our unconstrained tokenizer accumulates dozens of tokens that
straddle word boundaries:

<a id="text-sequence-pre-tokenization-telling-bpe-where-words-end-1" name="text-sequence-pre-tokenization-telling-bpe-where-words-end-1"></a>

```python
crossers = [v.decode('utf-8', 'replace') for i, v in tok.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print_wrapped(len(crossers), 'tokens cross a word boundary, e.g.',
              crossers[:8])
```

Although multi-word merges like `"of the "` help compress the training text,
they are brittle composites: they consume vocabulary slots on fixed phrases
while fragmenting the statistical evidence for their constituent words (since
`"of"` now appears scattered across many distinct tokens). Every production
BPE tokenizer therefore inserts a *pre-tokenization* stage before merging.
A regular expression first splits the input string into chunks, and BPE is
trained and applied strictly *within* each chunk so that merges never cross
chunk boundaries. GPT-2's pattern (Radford et al., 2019), stored as
`BPETokenizer.GPT2_PATTERN`, consists of five branches:

```
's|'t|'re|'ve|'m|'ll|'d        common English contractions, split off
| ?\p{L}+                      a run of letters, with its leading space
| ?\p{N}+                      a run of digits, with its leading space
| ?[^\s\p{L}\p{N}]+            a run of punctuation or other symbols
|\s+(?!\S)|\s+                 remaining whitespace
```

This pattern encodes three deliberate conventions: each word retains its
*leading space* (`" the"` rather than `"the "`) so that spacing travels with
the word itself; letters, digits, and punctuation are separated into distinct
chunks so that numbers and symbols never fuse onto words; and common English
contractions are split off as standalone chunks.

<a id="text-sequence-pre-tokenization-telling-bpe-where-words-end-2" name="text-sequence-pre-tokenization-telling-bpe-where-words-end-2"></a>

```python
regex.findall(BPETokenizer.GPT2_PATTERN,
              "The traveller's clock struck 12,345 times.")
```

Enabling pre-tokenization requires only passing `pattern` to `BPETokenizer`;
Figure: Pre-tokenization in action on a real sentence illustrates the full pipeline from raw text to
token ids. Compared with the unconstrained run, every boundary-crossing
composite vanishes, freeing those vocabulary slots for complete words paired
with their leading spaces. The earliest merges now attach frequent letters to
leading spaces (`" t"`, `" a"`) or join common letter pairs (`"he"`, `"in"`).

<a id="text-sequence-pre-tokenization-telling-bpe-where-words-end-3" name="text-sequence-pre-tokenization-telling-bpe-where-words-end-3"></a>

```python
bpe = BPETokenizer(vocab_size=1024, pattern=BPETokenizer.GPT2_PATTERN)
bpe.train(raw_text)
crossers = [v for i, v in bpe.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print('boundary-crossing tokens now:', len(crossers))
gained = sorted(set(bpe.vocab.values()) - set(tok.vocab.values()),
                key=lambda v: (-len(v), v))
print_wrapped('longest tokens gained instead:',
              [v.decode('utf-8', 'replace') for v in gained[:6]])
print('first merges:', [bpe.vocab[i] for i in list(bpe.merges.values())[:6]])
```

![Pre-tokenization in action on a real sentence. The regex first cuts the text into chunks: words with their leading spaces, digit runs, and punctuation. BPE merges are then applied within each chunk, and can never cross a chunk boundary.](img/mdl-rnn-pretokenization-pipeline.svg)

<a id="fig_pretok_pipeline" name="fig_pretok_pipeline"></a>

### Special Tokens <a id="subsec_special-tokens" name="subsec_special-tokens"></a>

Training and serving pipelines also require a small set of control tokens that
carry meaning for the *infrastructure* rather than the text itself: `<pad>`
pads shorter sequences to a common batch length, `<bos>` marks the start of a
sequence, and `<eos>` lets a model signal that generation has finished (the
decoders of [Section 8.6](#sec_decoding) watch for it as a stopping cue). Our
`BPETokenizer` places these special ids *above* the BPE range—a deliberate
safety invariant ensuring that ordinary text can never accidentally encode to
a special token. Otherwise, any document or user message containing the
literal characters `"<eos>"` could inject a control signal directly into the
model's input stream, a classic vector for *prompt injection* in which untrusted
user text is interpreted as a system instruction. Accordingly, our `encode`
method treats special token strings as ordinary bytes unless the caller
explicitly passes `allow_special=True`, mirroring `tiktoken`'s
`allowed_special` guard (which raises an error by default).

<a id="text-sequence-special-tokens" name="text-sequence-special-tokens"></a>

```python
print('as plain text:  ', bpe.encode('<bos>the time machine'))
print('as control code:', bpe.encode('<bos>the time machine',
                                     allow_special=True))
print('pad/bos/eos ids:', bpe.pad, bpe.bos, bpe.eos, '| len:', len(bpe))
```

### Tokenizers in the Wild <a id="tokenizers-in-the-wild" name="tokenizers-in-the-wild"></a>

#### The Rank Table of a Production Tokenizer <a id="the-rank-table-of-a-production-tokenizer" name="the-rank-table-of-a-production-tokenizer"></a>

Most widely deployed language models, including the GPT family and Llama from
version 3 onward, rely on byte-level BPE tokenizers built along these exact lines,
simply trained on vastly larger corpora. GPT-2's tokenizer
(Radford et al., 2019) is stored compactly as a lookup table mapping
each token's byte sequence to its merge rank, paired with the pre-tokenization
regex and special-token registry; there is no neural network inside it.
(Other subword families, such as WordPiece or Unigram, additionally store text
normalization rules or token probabilities used to pick among competing
segmentations.) OpenAI's `tiktoken` library ships GPT-2's rank table directly.
Below, we inspect entries right across the boundary between single bytes and
learned merges—noting that the leading underscore on `_mergeable_ranks`
indicates an internal attribute whose name may change across library releases.

<a id="text-sequence-what-a-production-tokenizer-stores" name="text-sequence-what-a-production-tokenizer-stores"></a>

```python
enc = tiktoken.get_encoding('gpt2')
print(list(enc._mergeable_ranks.items())[254:260])
print(enc._special_tokens)
```

Ranks 0 through 255 correspond to the individual bytes in a permuted order
(GPT-2 lists printable ASCII characters first), followed from rank 256 onward
by the learned merges in training order—the exact same layout as our
`BPETokenizer`. Remarkably, GPT-2's first four merges learned from 40
gigabytes of web text (`" t"`, `" a"`, `"he"`, and `"in"`) are identical to the
first four merges `bpe` learned from a single nineteenth-century novella,
reflecting the stability of the most frequent English character patterns.

#### Verifying Our Implementation <a id="verifying-our-implementation" name="verifying-our-implementation"></a>

Because a BPE tokenizer is completely specified by its rank table, we can load
GPT-2's published ranks straight into our own `BPETokenizer` encoder. Each
rank becomes a token id, and the 256 single-byte entries define the byte
permutation. Since the published table records only the final bytes of each
token rather than the pair of parents that formed it, we reconstruct each
merge pair by replaying all lower-ranked merges on the token's bytes until
exactly two pieces remain. The reconstruction details below can be skimmed;
the key point is the verification cell that follows.

<a id="text-sequence-verifying-our-implementation-1" name="text-sequence-verifying-our-implementation-1"></a>

```python
@d2l.add_to_class(BPETokenizer)  #@save
@classmethod
def from_tiktoken(cls, name):
    """Load a published bytes->rank table (e.g. 'gpt2') into our encoder."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    enc = tiktoken.get_encoding(name)
    ranks = enc._mergeable_ranks
    tok = cls(vocab_size=len(ranks), pattern=enc._pat_str, specials=())
    tok.specials = dict(enc._special_tokens)
    tok.vocab = {rank: b for b, rank in ranks.items()}
    tok.byte_ids = [ranks[bytes([b])] for b in range(256)]
    for token, rank in ranks.items():
        if len(token) > 1:  # recover which pair merged into this token
            parts = [bytes([b]) for b in token]
            while len(parts) > 2:
                a, b = min(zip(parts, parts[1:]),
                           key=lambda p: ranks.get(p[0] + p[1],
                                                   float('inf')))
                i = list(zip(parts, parts[1:])).index((a, b))
                parts[i:i + 2] = [a + b]
            tok.merges[ranks[parts[0]], ranks[parts[1]]] = rank
    return tok
```

On a test paragraph mixing prose, numbers, accented characters, currency
symbols, and an emoji, our encoder matches `tiktoken` token for token—an
assertion checked automatically whenever this book is built.

<a id="text-sequence-verifying-our-implementation-2" name="text-sequence-verifying-our-implementation-2"></a>

```python
ours = BPETokenizer.from_tiktoken('gpt2')
para = ('The Time Traveller (for so it will be convenient to speak of '
        'him) was expounding a recondite matter to us; his pale grey '
        'eyes shone and twinkled. Prices rose 3.5% in 1895, and naïve '
        'café patrons paid £12,345 more! 🚀')
assert ours.encode(para) == enc.encode(para)
print(len(ours.encode(para)), 'tokens, identical to tiktoken')
print([ours.vocab[i].decode('utf-8', 'replace')
       for i in ours.encode(para)[:8]])
```

How well do large production vocabularies compress *The Time Machine*? Below,
we compare our 1,024-token tokenizer against GPT-2's 50,257-token vocabulary
and `o200k_base`, the roughly 200,000-token vocabulary used by GPT-4o.

<a id="text-sequence-verifying-our-implementation-3" name="text-sequence-verifying-our-implementation-3"></a>

```python
rows = [('ours (1k, in-domain)', len(bpe.encode(raw_text)))]
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    rows.append((f'{name} ({len(e._mergeable_ranks) // 1000}k)',
                 len(e.encode(raw_text))))
for name, n in rows:
    print(f'{name:>22}: {n:>6} tokens, {n_bytes / n:.2f} bytes/token')
```

Even though our vocabulary is 50 to 200 times smaller, it achieves roughly
two-thirds of their compression ratio because it was trained specifically on
this novella. Like any statistical model, a tokenizer is a compression model
of its training distribution and performs best on text resembling the corpus
it was built from.

#### Fertility, Digits, and Glitch Tokens <a id="subsec_fertility-digits-glitch" name="subsec_fertility-digits-glitch"></a>

The average number of tokens a tokenizer spends per word in a given language
is known as its *fertility*. Because GPT-2's tokenizer was trained primarily
on English web text, translating the very same sentence into three languages
yields starkly different token counts:

<a id="text-sequence-fertility-digits-and-glitch-tokens-1" name="text-sequence-fertility-digits-and-glitch-tokens-1"></a>

```python
sentences = {
    'English': 'The time traveller returned after many years.',
    'German': 'Der Zeitreisende kehrte nach vielen Jahren zurück.',
    'Greek': 'Ο ταξιδιώτης του χρόνου επέστρεψε μετά από πολλά χρόνια.'}
for lang, s in sentences.items():
    gpt2, o200k = [len(tiktoken.get_encoding(e).encode(s)) / len(s.split())
                   for e in ('gpt2', 'o200k_base')]
    print(f'{lang:>8}: {gpt2:.2f} (gpt2), {o200k:.2f} (o200k_base) '
          'tokens per word')
```

Under GPT-2's tokenizer, a Greek word consumes roughly seven tokens (each Greek
letter takes two UTF-8 bytes and very few Greek merges were learned), compared
with roughly one token per English word. Consequently, a 1,024-token context
window holds about 900 English words but only about 140 Greek words, making
inference both slower and more expensive for non-English users. By contrast,
the multilingual `o200k_base` vocabulary brings Greek fertility down to
roughly two tokens per word.

Numbers reveal how subtle tokenization details reshape what a model must
learn. Whereas GPT-2 splits digit sequences wherever BPE happened to discover
frequent fragments, newer tokenizers cap digit chunks at three characters
during pre-tokenization so that segmentation is more uniform:

<a id="text-sequence-fertility-digits-and-glitch-tokens-2" name="text-sequence-fertility-digits-and-glitch-tokens-2"></a>

```python
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    print(f'{name}: 12345678 ->',
          [e.decode([t]) for t in e.encode('12345678')])
```

Even so, neither segmentation aligns with the columns of positional
arithmetic, which groups digits from right to left into ones, tens, and
hundreds. Under a left-to-right three-digit cap, `"12345678"` splits into
`"123"`, `"456"`, and `"78"`, forcing a language model to perform carries
across misaligned boundaries. This mismatch is a well-known contributor to
arithmetic errors in language models, and helps explain why inserting standard
thousands separators (`"12,345,678"`) can make numerical tasks easier.

Finally, a vocabulary entry is only as reliable as the model's exposure to it
during training. Early GPT-2 and GPT-3 vocabularies included tokens such as
`" SolidGoldMagikarp"`—a Reddit username that appeared frequently enough in
the *tokenizer's* training corpus to earn a dedicated merge, yet was largely
absent from the *language model's* pretraining data. Such a *glitch token* can
still be produced from user prompts even though its embedding vector received
almost no gradient updates; prompted to repeat it, early models often
responded with evasions or unrelated words.

<a id="text-sequence-fertility-digits-and-glitch-tokens-3" name="text-sequence-fertility-digits-and-glitch-tokens-3"></a>

```python
enc.encode(' SolidGoldMagikarp')  # one token for an 18-character string
```

### Summary <a id="summary-2" name="summary-2"></a>

A tokenizer bridges raw text and the integer sequences consumed by neural
networks. Its vocabulary size governs a core trade-off between sequence length
and output-layer size, while fixed word vocabularies additionally break on
unseen words. Byte-level BPE begins with the 256 single-byte symbols, eliminating
out-of-vocabulary inputs altogether, and greedily merges the most frequent
adjacent token pairs until the target vocabulary size is reached. Because
encoding replays learned merges strictly in rank order, the merge table alone
defines the tokenizer. In practice, a pre-tokenization regex prevents merges
from crossing word boundaries, and special control tokens are assigned ids
above the BPE range so that ordinary text cannot synthesize them. GPT-2's
production tokenizer follows this exact construction at larger scale, and our
implementation reproduces it token for token; its varying fertility across
languages, its digit-splitting quirks, and its glitch tokens are all direct
consequences of its training data and merge rules. In the next section, we
turn to modeling the token sequences that a tokenizer produces.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. **Encoding by rank.** Suppose a `BPETokenizer` with `vocab_size=258`
   has learned exactly two merges: (`b`, `c`) with id 256, and then
   (`a`, `b`) with id 257. The *rank rule* of `_encode_chunk` always
   applies the lowest-ranked applicable merge. The *leftmost rule* always
   merges the leftmost adjacent pair that appears in the merge table.
    1. Segment the string "abc" under each of the two rules.
    1. Give the segmentation that every occurrence of "abc" in the
       training corpus had at the end of training, and say which rule
       agrees with it.

1. [code] **Special-token round trip.** [Special Tokens](#subsec_special-tokens)
   places special tokens above the BPE id range so that ordinary text can
   never produce them. Construct a `BPETokenizer` whose `specials` add a
   document separator `<sep>` to the three defaults, and train it on
   `raw_text`. Let `x` be two short documents joined by `<sep>`.
    1. Encode `x` once with and once without `allow_special=True`, and
       check that both id sequences decode to `x`.
    1. Re-encode the decoded text once with `allow_special=True` and once
       without it. Which of the two id sequences from the previous
       sub-problem does each re-encoding reproduce? State what this
       implies for a pipeline that decodes a model's output and later
       feeds the text back in as input.
    1. `tiktoken` raises an error when a special string appears in text
       that is not allowed to contain it, whereas `encode` treats the
       string as plain bytes. Give one situation in which each policy is
       preferable.

    *Adapted from Andrej Karpathy,
    [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md),
    Step 4.*

1. [code] **Digit chunking.** Tokenize the addition prompts "1234+5678=",
   "1234+567=" and "567+678=" and their sums "6912", "1801" and "1245"
   with the `gpt2` and `o200k_base` encodings of `tiktoken`, writing out
   the token boundaries of each number.
    1. Under the three-digit cap of `o200k_base`, label each digit token
       with the place values (ones, tens, hundreds, thousands) it covers.
       For each prompt, state whether the tokens at matching positions of
       the two summands and of the sum cover the same place values.
       Explain what goes wrong for a model that adds token by token when
       they do not.
    1. Propose a pre-tokenization rule that aligns tokens with place
       value, and state one drawback of your rule.

1. **Glitch tokens.** [Fertility, Digits, and Glitch Tokens](#subsec_fertility-digits-glitch) attributes
   a glitch token to a string that was frequent in the tokenizer's
   training corpus but rare in the language model's.
    1. Why does the merge rule of `BPETokenizer.train` turn such a string
       into a single token rather than several fragments, and what role
       does pre-tokenization play in fixing the token's extent?
    1. Propose a test that flags glitch tokens given the trained embedding
       table and the model's training corpus, and state what each of the
       two inputs contributes.

1. <a id="ex_text-sequence-pretok-ablation" name="ex_text-sequence-pretok-ablation"></a>[code] **Pre-tokenization ablation.** ● Split `raw_text` into its first
   90% and its last 10%. On the first part, train two 4,096-token
   tokenizers that differ only in the pattern: one without a pattern, as
   `big` was trained, and one with `BPETokenizer.GPT2_PATTERN`.
    1. List the 20 longest tokens learned by each tokenizer, and mark
       those that span more than one word.
    1. Measure which of the two compresses the first part better, and
       explain the outcome in terms of the merge rule.
    1. Measure bytes per token of both tokenizers on the last 10%. Which
       tokenizer loses the larger fraction of its compression on this
       held-out text, and which compresses it better? Relate both answers
       to the tokens you listed.

[Discussions](https://d2l.discourse.group/t/3857)

## Language Models <a id="sec_language-model" name="sec_language-model"></a>

A smartphone keyboard suggesting the next word and a speech recognizer
deciding whether a speaker said "to recognize speech" or "to wreck a nice
beach" both depend on the same capability: assigning a numerical score that
reflects how plausible a passage of text is. Because those two phrases sound
nearly identical, acoustics alone cannot tell them apart; what resolves the
ambiguity is knowing that the first is idiomatic English while the second is
outlandish. A *language model* provides this judgment: given a sequence of
tokens $x\_1, \ldots, x\_T$ drawn from a vocabulary $\mathcal{V}$, such as the
BPE tokens constructed in [Section 8.2](#sec_text-sequence), it estimates the joint
probability $P(x\_1, \ldots, x\_T)$.

At first glance, assigning a probability to every possible sequence appears
hopeless: even with our modest 1,024-token vocabulary, there are already
$1024^{10} \approx 10^{30}$ sequences of length ten. Fortunately, the chain
rule of probability ([Section 8.1](#sec_sequence)) converts this intractable joint
distribution without approximation into a product of next-token conditionals,
each conditioned on the preceding prefix $x\_{\lt t} = x\_1, \ldots, x\_{t-1}$:

$$P(x\_1, \ldots, x\_T) = \prod\_{t=1}^T P(x\_t \mid x\_{\lt t}).$$

<p align="right">(8.3.1)</p>

<a id="eq_lm_factorization" name="eq_lm_factorization"></a>

A language model is therefore fundamentally a next-token predictor. The same
conditional distributions let us both *score* an existing sequence (by
multiplying them, or adding their logarithms) and *generate* new text (by
sampling $x\_1$, then sampling $x\_2$ given $x\_1$, and continuing step by step).
Remarkably, a wide range of tasks can be framed directly as text continuation:
completing the prompt "The novella The Time Machine was written by" answers a
factual question, which is precisely the paradigm behind modern large language
models ([Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt)).

We begin with the simplest possible estimator for these conditional
probabilities, counting occurrences in a corpus, and investigate why it breaks
down. To evaluate improvements objectively, we introduce perplexity, compare
two classical smoothing methods, and then define bits per byte so that models
with different tokenizers can be compared fairly. Finally, we build the
minibatch data loader that feeds tokenized sequences into the neural language
models of the upcoming sections.

<a id="language-model-language-models" name="language-model-language-models"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="language-model-language-models-1" name="language-model-language-models-1"></a>

```python
import collections
import random
import re
```

### $n$-gram Language Models <a id="subsec_markov-models-and-n-grams" name="subsec_markov-models-and-n-grams"></a>

#### Markov Models and Counting <a id="markov-models-and-counting" name="markov-models-and-counting"></a>

Because each factor in [Eq. 8.3.1](#eq_lm_factorization) conditions on the entire
prefix $x\_{\lt t}$, the number of distinct contexts grows without bound as $t$
increases. Invoking the Markov condition ([The Markov Condition](#subsec_markov-models))
truncates the context to the $n-1$ most recent tokens:

$$P(x\_t \mid x\_{\lt t}) \approx P(x\_t \mid x\_{t-n+1}, \ldots, x\_{t-1}).$$

Although this assumption is undeniably crude (a sentence hardly forgets its
subject after two words), it reduces the set of possible contexts to a finite
number. A model with no context ($n=1$) is called a *unigram* model, one that
conditions on a single preceding token ($n=2$) a *bigram* model, and one that
conditions on two preceding tokens ($n=3$) a *trigram* model. Under maximum
likelihood estimation, each conditional probability is simply a ratio of
corpus counts. Writing $N(\cdot)$ for the number of times a token tuple
appears in the training corpus, we obtain

$$\hat{P}(x\_t \mid x\_{t-n+1}, \ldots, x\_{t-1}) = \frac{N(x\_{t-n+1}, \ldots, x\_{t})}{N(x\_{t-n+1}, \ldots, x\_{t-1})},$$

<p align="right">(8.3.2)</p>

<a id="eq_ngram_mle" name="eq_ngram_mle"></a>

the empirical fraction of times the context $(x\_{t-n+1}, \ldots, x\_{t-1})$ was
followed by $x\_t$. An $n$-gram language model is nothing more than a lookup
table of these conditional relative frequencies.

Let us estimate unigram, bigram, and trigram tables on *The Time Machine*.
While the neural language models later in this chapter operate on BPE tokens,
here we tokenize the novella into words so that generated passages are easy to
inspect by eye. Reusing the simple lowercase-letter normalization from
[Section 8.2](#sec_text-sequence), we split on whitespace and hold out the final 10%
of the text for evaluation. The vocabulary consists of all words occurring in
the training split; any held-out word absent from training is mapped to the
unknown token `<unk>`.

<a id="language-model-markov-models-and-counting-1" name="language-model-markov-models-and-counting-1"></a>

```python
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
raw_text = open(fname).read()
text = re.sub('[^A-Za-z]+', ' ', raw_text).lower()
split = text.rindex(' ', 0, int(0.9 * len(text)))
words_train = text[:split].split()
known = set(words_train)  # A held-out word never seen in training is <unk>
words_val = [w if w in known else '<unk>' for w in text[split:].split()]
len(words_train), len(words_val)
```

The `NGramLM` class below stores, for every observed $(n-1)$-token context, a
counter of the tokens that followed it in training—everything needed to
evaluate [Eq. 8.3.2](#eq_ngram_mle) (the `alpha` attribute will be used shortly
when we introduce smoothing). Its `sample` method extends a given prefix by
repeatedly drawing the next token in proportion to its count given the most
recent $n-1$ tokens.

<a id="language-model-markov-models-and-counting-2" name="language-model-markov-models-and-counting-2"></a>

```python
class NGramLM:
    """An n-gram language model estimated from counts."""
    def __init__(self, tokens, n, vocab_size, alpha=0.01):
        self.n, self.vocab_size, self.alpha = n, vocab_size, alpha
        cont = collections.defaultdict(collections.Counter)
        for gram in zip(*(tokens[i:] for i in range(n))):
            cont[gram[:-1]][gram[-1]] += 1
        self.cont = dict(cont)
        self.total = {ctx: sum(c.values()) for ctx, c in self.cont.items()}

    def sample(self, prefix, num_tokens, rng):
        """Extend prefix by sampling from the unsmoothed count model."""
        out = list(prefix)
        for _ in range(num_tokens):
            ctx = tuple(out[len(out) - self.n + 1:])
            counts = self.cont[ctx]
            out.append(rng.choices(list(counts), counts.values())[0])
        return out

vocab_size = len(known) + 1  # The training words and <unk>
models = {n: NGramLM(words_train, n, vocab_size) for n in (1, 2, 3)}
```

To inspect what these tables actually capture, let us query the trigram model
on the context `"the time"`, which appears frequently throughout a novella
about time travel.

<a id="language-model-markov-models-and-counting-3" name="language-model-markov-models-and-counting-3"></a>

```python
trigram = models[3]
total = trigram.total[('the', 'time')]
for word, count in trigram.cont[('the', 'time')].most_common(3):
    print(f'P({word} | the time) = {count}/{total} = {count / total:.2f}')
single = sum(len(c) == 1 for c in trigram.cont.values()) / len(trigram.cont)
print(f'word pairs followed by a single word in training: {single:.0%}')
```

In the training split, `"the time"` occurs 87 times and is followed by
`"traveller"` roughly half the time and by `"machine"` roughly a third of the
time—showing that the table readily picks up the central phrases of the novel.
Yet frequent contexts like this are the rare exception: for more than four out
of five observed word pairs, the training table records only a single
continuation.

#### Sampling from $n$-gram Models <a id="sampling-from-n-gram-models" name="sampling-from-n-gram-models"></a>

Generating text directly applies [Eq. 8.3.1](#eq_lm_factorization): draw the next
token from the conditional distribution given the prefix so far, append it,
and repeat. Because fluent-looking output can easily mask verbatim
memorization, we pair our samples with a diagnostic function, `longest_copy`,
that measures the longest contiguous span of generated words appearing
verbatim in the training set.

<a id="language-model-sampling-from-n-gram-models-1" name="language-model-sampling-from-n-gram-models-1"></a>

```python
def longest_copy(words, train_words):
    """Length of the longest run of words that also occurs in train_words."""
    corpus, best = ' ' + ' '.join(train_words) + ' ', 0
    for i in range(len(words)):
        while (i + best < len(words) and
               ' ' + ' '.join(words[i:i + best + 1]) + ' ' in corpus):
            best += 1
    return best
```

We seed each model with the prefix `"the time"` and generate 25 words, leaving
the random number generator unseeded so that each execution produces fresh
samples.

<a id="language-model-sampling-from-n-gram-models" name="language-model-sampling-from-n-gram-models"></a>

```python
rng = random.Random()
for n, model in models.items():
    sample = model.sample(['the', 'time'], 25, rng)
    copied = longest_copy(sample, words_train)
    d2l.print_wrapped(f'{n}-gram (longest copied run: {copied} words): '
                      + ' '.join(sample))
```

The unigram model emits words at their corpus frequencies with no grammatical
coherence; the bigram model strings together locally plausible pairs that
wander aimlessly, since each word depends only on its immediate predecessor;
and the trigram sample already sounds remarkably like H. G. Wells.

On a 30,000-word corpus, however, the trigram sounds like Wells largely
because much of it *is* Wells. The longest copied run exposes this behavior
immediately, rising from two or three words for the unigram, to a handful for
the bigram, and typically seven to a dozen consecutive words for the trigram.
Whenever the sampler lands on a word pair that occurred with only one
successor in training, it is forced onto a single deterministic track,
replaying entire clauses of the novella verbatim. Rather than generalizing,
the model is stitching together memorized fragments. (When estimated over
billions of words, $n$-gram tables do capture rich local English syntax, which
is why they powered speech recognition and statistical machine translation
for decades.)

#### Count Sparsity <a id="count-sparsity" name="count-sparsity"></a>

This memorization is the visible symptom of a deeper statistical bottleneck.
The number of *possible* $n$-grams is $|\mathcal{V}|^n$, growing exponentially
with $n$, whereas the number of $n$-grams actually present in a corpus grows
only linearly with corpus length. We can measure the resulting sparsity
directly by checking what fraction of held-out $n$-grams never appeared even
once in training.

<a id="language-model-the-sparsity-wall" name="language-model-the-sparsity-wall"></a>

```python
for n in (1, 2, 3):
    seen = set(zip(*(words_train[i:] for i in range(n))))
    grams = list(zip(*(words_val[i:] for i in range(n))))
    rate = sum(gram not in seen for gram in grams) / len(grams)
    print(f'unseen held-out {n}-grams: {rate:.1%} '
          f'({len(seen)} distinct in training)')
```

Roughly one in twelve held-out words never appeared in training, half of all
held-out word pairs are unseen, and nearly nine out of ten word triples have
count zero. Under the maximum likelihood estimate [Eq. 8.3.2](#eq_ngram_mle), every
unseen $n$-gram receives probability zero—and a single zero factor in
[Eq. 8.3.1](#eq_lm_factorization) assigns probability zero to an entire valid
English passage.

#### Word Frequency and Zipf's Law <a id="subsec_natural-lang-stat" name="subsec_natural-lang-stat"></a>

Why do count tables become sparse so rapidly? The underlying cause is the
strongly skewed distribution of word frequencies in natural language. Using
the `Vocab` class from [Section 8.2](#sec_text-sequence), which ranks tokens by
descending frequency, let us inspect the ten most common words in *The Time
Machine*.

<a id="language-model-word-frequency-and-zipf-s-law-1" name="language-model-word-frequency-and-zipf-s-law-1"></a>

```python
words = text.split()
vocab = d2l.Vocab(words)
vocab.token_freqs[:10]
```

These ten most frequent words reveal nothing about time travel: they are
articles, pronouns, and prepositions (often called *stop words*), and almost any
Victorian novel would produce a nearly identical list. What is striking is how
steeply frequencies drop off: the tenth most common word is already less than
one-fifth as frequent as the first. Plotted on log–log axes, frequency versus
rank closely follows a straight line beyond the top few ranks, which is the
signature of a power law. Specifically, the frequency $n\_i$ of the
$i^\textrm{th}$ most common word obeys *Zipf's law*:

$$n\_i \propto \frac{1}{i^s}, \quad \textrm{equivalently} \quad \log n\_i = -s \log i + c,$$

<p align="right">(8.3.3)</p>

<a id="eq_zipf_law" name="eq_zipf_law"></a>

for an exponent $s$ and constant $c$. The helper `zipf_fit` below estimates $s$
and $c$ by fitting a straight line in log–log space over ranks 10 through
1,000.

<a id="language-model-word-frequency-and-zipf-s-law-4" name="language-model-word-frequency-and-zipf-s-law-4"></a>

```python
def zipf_fit(freqs, lo=10, hi=1000):
    """Fit log n_i = -s log i + c over ranks lo..hi; return (s, c)."""
    ranks = np.arange(lo, hi + 1)
    slope, c = np.polyfit(np.log(ranks), np.log(freqs[lo - 1:hi]), 1)
    return -slope, c
```

Applying `zipf_fit` to the word frequencies `freqs` from `vocab.token_freqs`,
we print the fitted exponent $s$ and overlay the power-law line on the
empirical counts.

<a id="language-model-word-frequency-and-zipf-s-law-2" name="language-model-word-frequency-and-zipf-s-law-2"></a>

```python
freqs = [freq for token, freq in vocab.token_freqs]
s, c = zipf_fit(freqs)
print(f'Zipf exponent s = {s:.2f}')
ranks = np.arange(1, len(freqs) + 1)
d2l.plot(ranks, [freqs, np.exp(c) * ranks ** -s], xlabel='rank $i$',
         ylabel='frequency $n_i$', xscale='log', yscale='log',
         legend=['words', 'Zipf fit'])
```

The fitted exponent sits close to 1, matching Zipf's classic observation
across natural languages. Power-law distributions are heavy-tailed: although
any individual rare word appears infrequently, there are so many distinct rare
words that together they account for a substantial share of any text. To see
whether bigrams and trigrams behave similarly, we compute their frequency
curves, fit their Zipf exponents, measure the fraction of distinct $n$-grams
that appear only once, and plot all three curves together.

<a id="language-model-word-frequency-and-zipf-s-law-3" name="language-model-word-frequency-and-zipf-s-law-3"></a>

```python
counts = [sorted(collections.Counter(zip(*(words[i:] for i in range(n))))
                 .values(), reverse=True) for n in (1, 2, 3)]
for n, f in zip((1, 2, 3), counts):
    print(f'{n}-grams: s = {zipf_fit(f)[0]:.2f}, '
          f'{np.mean(np.array(f) == 1):.0%} of distinct {n}-grams occur once')
d2l.plot([np.arange(1, len(f) + 1) for f in counts], counts,
         xlabel='rank $i$', ylabel='frequency $n_i$', xscale='log',
         yscale='log', legend=['unigram', 'bigram', 'trigram'])
```

Word pairs and triples also follow power laws, albeit with smaller exponents
(roughly 0.7 and 0.5). Crucially for count-based models, the tail grows
dramatically heavier as $n$ increases: while half of all distinct words occur
only once, more than nine in ten distinct trigrams are singletons whose
probability estimates rest on a lone observation. It is this heavy tail that
produces the deluge of unseen trigrams on held-out text: any model that
estimates each context independently requires exponentially more data as the
context lengthens.

### Perplexity and Smoothing <a id="subsec_perplexity" name="subsec_perplexity"></a>

#### Perplexity <a id="perplexity" name="perplexity"></a>

Inspection of the count tables revealed severe sparsity that our sample
generations had concealed. Before attempting to repair these tables, we need a
principled quantitative metric so we can tell whether a modification truly
improves generalization. Evaluating the joint probability of held-out text is
an obvious starting point, but raw sequence probabilities shrink exponentially
with document length: every model assigns a vastly smaller probability to
Tolstoy's *War and Peace* than to Saint-Exupéry's *The Little Prince*,
regardless of model quality. What we need is a per-token average.

Information theory gives us exactly that. In
[Entropy and Cross-Entropy](08_chapter_linear-classification-01-softmax-regression.md#subsec_info_theory_basics), we saw that the cross-entropy loss of a
probabilistic classifier equals the *surprisal* of the true label—the negative
logarithm of the probability assigned to it. Since a language model is a
next-token classifier at every position, we evaluate it by its average
surprisal across all $T$ tokens of the sequence:

$$\frac{1}{T} \sum\_{t=1}^T -\log P(x\_t \mid x\_{\lt t}),$$

<p align="right">(8.3.4)</p>

<a id="eq_avg_ce_for_lm" name="eq_avg_ce_for_lm"></a>

where $P$ is the model's predictive distribution and $x\_t$ is the actual token
at step $t$. Because this average normalizes by length, documents of different
lengths become comparable. In natural language processing, it is customary to
report the exponential of [Eq. 8.3.4](#eq_avg_ce_for_lm), known as *perplexity*
(Jelinek et al., 1977):

$$\textrm{PPL} = \exp\left(-\frac{1}{T} \sum\_{t=1}^T \log P(x\_t \mid x\_{\lt t})\right).$$

Equivalently, perplexity is the geometric mean of the inverse probability
assigned to each observed token. A model that assigns probability $1/4$ to
every target token achieves a perplexity of 4, matching the uncertainty of a
uniform choice among four equally likely candidates. Perplexity is therefore
naturally interpreted as the model's *effective branching factor* per token.
Three limiting cases anchor the scale:

* A model that always predicts the true token with probability 1 achieves the
  minimum possible perplexity of 1.
* A model that assigns probability 0 to even a single observed token incurs
  infinite perplexity.
* A baseline model predicting the uniform distribution over the vocabulary
  achieves perplexity $|\mathcal{V}|$, setting an upper bound that any useful
  model must beat.

Our unsmoothed maximum likelihood $n$-grams immediately run into the second
case: because they assign zero probability to every unseen $n$-gram, a single
novel trigram in the held-out text sends perplexity to infinity. To evaluate
and compare count models meaningfully, we must first *smooth* the counts to
eliminate zeros.

#### Laplace Smoothing <a id="laplace-smoothing" name="laplace-smoothing"></a>

The classical remedy is *Laplace smoothing* (also called add-$\alpha$
smoothing), which adds a positive constant $\alpha \gt  0$ to every count and
$\alpha |\mathcal{V}|$ to the denominator so that the resulting distribution
remains normalized:

$$\hat{P}(x\_t \mid x\_{t-n+1}, \ldots, x\_{t-1}) = \frac{N(x\_{t-n+1}, \ldots, x\_{t}) + \alpha}{N(x\_{t-n+1}, \ldots, x\_{t-1}) + \alpha |\mathcal{V}|}.$$

<p align="right">(8.3.5)</p>

<a id="eq_laplace_smoothing" name="eq_laplace_smoothing"></a>

Every unseen $n$-gram now receives a small positive probability, and any
completely unseen context defaults to the uniform distribution
$1/|\mathcal{V}|$. The idea predates language modeling by two centuries:
Laplace introduced it with $\alpha = 1$ to estimate the probability that the
sun will rise tomorrow given that it has risen every day so far.

Let us first add a Laplace-smoothed `prob` method to `NGramLM` that implements
[Eq. 8.3.5](#eq_laplace_smoothing) using the model's stored smoothing constant
`alpha`.

<a id="language-model-laplace-smoothing-1" name="language-model-laplace-smoothing-1"></a>

```python
@d2l.add_to_class(NGramLM)
def prob(self, context, token):
    """Laplace-smoothed P(token | last n-1 tokens of context)."""
    ctx = tuple(context[len(context) - self.n + 1:])
    num = self.cont.get(ctx, {}).get(token, 0) + self.alpha
    return num / (self.total.get(ctx, 0) + self.alpha * self.vocab_size)
```

With `prob` in place, `eval_nll` sums the negative log-likelihood across a
token sequence so we can compute held-out perplexity on `words_val` for each
$n$-gram order.

<a id="language-model-perplexity" name="language-model-perplexity"></a>

```python
def eval_nll(model, tokens):
    """Total negative log-likelihood of tokens, in nats."""
    return -sum(math.log(model.prob(tokens[max(0, t - model.n + 1):t],
                                    tokens[t]))
                for t in range(len(tokens)))

for n, model in models.items():
    ppl = math.exp(eval_nll(model, words_val) / len(words_val))
    print(f'{n}-gram held-out perplexity, Laplace smoothing: {ppl:7.1f}')
```

Under Laplace smoothing, the trigram model, whose generated samples
looked most convincing, actually suffers the *worst* held-out perplexity by a
wide margin, while the bigram barely edges past the unigram. Count sparsity
explains both outcomes: when 87% of held-out trigrams are unseen, the vast
majority of trigram predictions collapse into nearly uniform smoothed guesses.
Nor can tuning $\alpha$ save it: even the optimal $\alpha$ from exercise
[Smoothing constant](#ex_language-model-smoothing-constant) leaves trigram perplexity above
2,400. Fluent samples turned out to be a misleading guide to generalization.

These numbers expose the two core flaws of Laplace smoothing. First, it
distributes probability mass equally across all unseen successors, ignoring
how plausible each word is in general. Second, it fails to fall back on
shorter contexts: an unseen trigram receives the same flat estimate regardless
of whether its final two words form a frequent bigram or an implausible pair.

#### Kneser--Ney Smoothing <a id="subsec_kneser-ney" name="subsec_kneser-ney"></a>

Kneser--Ney smoothing (Kneser & Ney, 1995), in the interpolated formulation
of Chen & Goodman (1999), addresses both flaws and reigned as the
strongest count-based language model for two decades. Denote by $u$ a context
of $n-1$ tokens, by $w$ the next token, and by $u'$ the shorter context
obtained by dropping the oldest token of $u$. The method combines three
interlocking ideas.

The first is *absolute discounting*. Empirical counts systematically
overestimate the true frequencies of rare events: an $n$-gram observed once in
training will, on average, appear fewer than once in a fresh sample of the
same size because of selection bias among the huge pool of rare $n$-grams.
Subtracting a fixed discount $0 \lt  D \lt  1$ from every nonzero count corrects
this upward bias, most strongly for small counts where the distortion is
largest, and frees a total probability mass of $D\\,S(u)/N(u)$ in context $u$,
where $S(u)$ is the number of distinct token types observed immediately after
$u$ in training.

The second idea is *interpolation*: rather than spreading the discounted mass
uniformly, we allocate it to the next-lower-order estimate $P\_\textrm{KN}(w \mid u')$,
which is defined recursively in the exact same way down to the uniform floor
$1/|\mathcal{V}|$:

$$P\_\textrm{KN}(w \mid u) = \frac{\max(N(u, w) - D, 0)}{N(u)} + \frac{D\\,S(u)}{N(u)}\\, P\_\textrm{KN}(w \mid u').$$

<p align="right">(8.3.6)</p>

<a id="eq_kneser_ney" name="eq_kneser_ney"></a>

Under this recursion, a frequently seen context relies primarily on its own
empirical counts, whereas a context observed with many diverse successors
shifts more weight to the shorter context—reflecting the intuition that a
context with many past continuations is also more likely to admit novel ones.
If a context $u$ was never observed in training at all, all probability mass
passes directly down: $P\_\textrm{KN}(w \mid u) = P\_\textrm{KN}(w \mid u')$.

The third idea changes *what* the lower orders count. Because the lower-order
distribution is invoked primarily to score words that have not appeared in the
longer context, it should measure how readily a word enters *new* contexts
rather than its raw corpus frequency. In our training text, `"traveller"`
appears 49 times, yet follows only two distinct words (`"time"` 48 times and
`"real"` once), whereas `"said"` appears 76 times after 48 different
predecessors. Raw unigram frequency would mistakenly predict `"traveller"`
almost as eagerly as `"said"` in an unfamiliar context, whereas counting
distinct predecessors recognizes that `"traveller"` rarely appears without
`"time"`. (The classic NLP example is `"Francisco"`, which is common in news
text yet almost exclusively preceded by `"San"`.) Kneser--Ney therefore
replaces $N(u, w)$ at every order below the highest with the *continuation
count*, the number of distinct tokens that precede $(u, w)$ in training, with
$N(u)$ and $S(u)$ computed analogously from those continuation counts.

Better still, the discount parameter $D$ has a clean closed-form estimate
derived by Ney et al. (1994): $D = c\_1 / (c\_1 + 2 c\_2)$ at each
order, where $c\_1$ and $c\_2$ are the numbers of distinct $n$-grams at that
order occurring exactly once and twice, respectively (using continuation
counts below the highest order).

The function `kneser_ney` below implements [Eq. 8.3.6](#eq_kneser_ney) in full: it
tallies the highest-order $n$-grams, derives continuation counts for every
lower order from the distinct tuples one order above, computes $N(u)$, $S(u)$,
and $D$, and evaluates the recursion across a token sequence, returning the
log-probability (in nats) of each token given its available prefix.

<a id="language-model-kneser-ney-smoothing" name="language-model-kneser-ney-smoothing"></a>

```python
def kneser_ney(train, tokens, vocab_size, n=3):  #@save
    """Interpolated Kneser-Ney log-probabilities (nats) of each of tokens."""
    counts = {n: collections.Counter(zip(*(train[i:] for i in range(n))))}
    for k in range(n - 1, 0, -1):  # Lower orders: continuation counts
        counts[k] = collections.Counter(g[1:] for g in counts[k + 1])
    stats = {}
    for k, c in counts.items():
        c1, c2 = (sum(x == r for x in c.values()) for r in (1, 2))
        N, S = collections.Counter(), collections.Counter()
        for g, x in c.items():
            N[g[:-1]] += x
            S[g[:-1]] += 1
        stats[k] = c, N, S, c1 / max(c1 + 2 * c2, 1)
    logp = []
    for i in range(len(tokens)):
        p = 1 / vocab_size  # Below the unigram: uniform
        for k in range(1, min(n, i + 1) + 1):
            c, N, S, D = stats[k]
            g = tuple(tokens[i - k + 1:i + 1])
            if N[g[:-1]]:  # An unseen context passes p down unchanged
                p = (max(c[g] - D, 0) + D * S[g[:-1]] * p) / N[g[:-1]]
        logp.append(math.log(p))
    return logp
```

Before scoring the full validation split, let us watch Kneser--Ney at work on
our familiar context `"the time"`. Below, we print the trigram discount $D$
and compare the probabilities that Kneser--Ney and Laplace smoothing assign to
three candidate continuations: `"traveller"`, which followed `"the time"` in
47 of its 87 training occurrences, and two words that never followed it in
training, `"was"` and `"filby"`.

<a id="language-model-kneser-ney-smoothing-1" name="language-model-kneser-ney-smoothing-1"></a>

```python
c3 = collections.Counter(zip(words_train, words_train[1:], words_train[2:]))
c1, c2 = (sum(x == r for x in c3.values()) for r in (1, 2))
print(f'trigram discount D = {c1 / (c1 + 2 * c2):.2f}')
for w in ('traveller', 'was', 'filby'):
    lp = kneser_ney(words_train, ['the', 'time', w], vocab_size)[-1]
    print(f'P({w} | the time): Kneser-Ney {math.exp(lp):.2g}, '
          f'Laplace {models[3].prob(["the", "time"], w):.2g}')
```

The trigram discount is roughly $0.9$, subtracting nearly an entire count from
every observed trigram—a vivid reflection of how noisy single-count
observations are. For a common trigram with count 47, subtracting $0.9$ barely
moves the needle, keeping `"traveller"` close to its empirical frequency of
$47/87$, whereas Laplace smoothing squanders nearly a third of that
probability mass across the vocabulary. The contrast on unseen continuations
is even sharper: Laplace smoothing treats `"was"` and `"filby"` identically,
whereas Kneser--Ney recognizes that `"was"` follows a wide variety of contexts
while `"filby"` appears in very few, separating their probabilities by more
than an order of magnitude. Let us measure how much this gains on the held-out
text.

<a id="language-model-kneser-ney-smoothing-2" name="language-model-kneser-ney-smoothing-2"></a>

```python
for n in (1, 2, 3):
    kn = kneser_ney(words_train, words_val, vocab_size, n)
    print(f'{n}-gram held-out perplexity, Kneser-Ney: '
          f'{math.exp(-sum(kn) / len(kn)):7.1f}')
```

Kneser--Ney completely reverses the ranking. Even its unigram beats Laplace's,
its bigram cuts perplexity roughly in half, and its trigram outperforms all
other count models because unseen trigrams back off smoothly to well-calibrated
bigram and unigram continuation estimates rather than collapsing to a uniform
guess. Notice, though, that the trigram improves only modestly over the
bigram: because most held-out trigrams remain unseen, the trigram model falls
back to the bigram for the majority of positions. Achieving low perplexity on
*unseen* text is the defining test of a language model, and perplexity will
serve as our primary benchmark for the neural models that follow.

Still, Kneser--Ney shares a fundamental limitation with every count-based
method: while smoothing redistributes probability mass away from zeros, it
cannot infer which unseen combinations are semantically plausible. Because a
count table treats each token as an atomic, unrelated symbol, it has no way of
knowing that `"cat"` and `"feline"` share syntactic and semantic roles, or
that `"I want to eat, grandma"` is benign whereas `"I want to eat grandma"` is
alarming. Sharing statistical strength across related words and contexts
demands learned continuous representations—the exact motivation for turning to
neural networks in [Section 8.4](#sec_rnn).

#### Bits per Byte <a id="subsec_bits-per-byte" name="subsec_bits-per-byte"></a>

Perplexity suffers from one crucial limitation: it is tied to the choice of
tokenization. Because a character model chooses among 27 symbols at each step
while a word model chooses among thousands, their raw perplexities are on
completely different scales and cannot be compared directly. Yet tokenization
is an internal design choice ([Section 8.2](#sec_text-sequence)), and a fair
evaluation metric must be invariant to it. Fortunately, the remedy is simple:
replace the denominator. Instead of dividing total surprisal by the number of
tokens, we divide by the number of *bytes* in the evaluated text, a quantity
determined solely by the text itself. Measuring surprisal in bits (base-2
logarithms) gives *bits per byte* (bpb):

$$\textrm{bpb} = \frac{1}{B} \sum\_{t=1}^T -\log\_2 P(x\_t \mid x\_{\lt t}),$$

<p align="right">(8.3.7)</p>

<a id="eq_bpb" name="eq_bpb"></a>

where $B$ is the length of the evaluated text in UTF-8 bytes. Bits per byte
has an immediate operational meaning as a lossless compression rate: paired
with an arithmetic coder, a model achieving $\textrm{bpb}$ bits per byte
compresses the text to $\textrm{bpb}/8$ of its original byte size.

To compare perplexity and bits per byte directly, we fit trigram models, first
with Laplace smoothing and then with Kneser--Ney, on the same normalized
training text under three tokenizations: characters, words, and a 1,024-token
BPE vocabulary (trained on the normalized training split using the tokenizer
from [Section 8.2](#sec_text-sequence)). One subtlety is required to keep the
comparison honest: whenever the word model predicts `<unk>`, it has not yet
specified *which* out-of-vocabulary word occurred. To encode the held-out text
losslessly, the word model must still spell each unknown word out, so we add
$\log\_2 27$ bits per letter plus the trailing space—the cost of coding each
character uniformly from the 27 normalized symbols.

<a id="language-model-bits-per-byte" name="language-model-bits-per-byte"></a>

```python
bpe = d2l.BPETokenizer(vocab_size=1024, pattern=d2l.BPETokenizer.GPT2_PATTERN)
bpe.train(text[:split])
streams = {'character': (list(text[:split]), list(text[split:]),
                         len(set(text))),
           'BPE (1,024)': (bpe.encode(text[:split]), bpe.encode(text[split:]),
                           bpe.vocab_size),
           'word': (words_train, words_val, vocab_size)}
n_bytes = len(text[split:].encode('utf-8'))
spell = sum((len(w) + 1) * math.log(27)  # Nats to spell out the <unk> words
            for w in text[split:].split() if w not in known)
print(f'{"tokenization":>12} {"|V|":>5} {"tokens":>7} {"ppl":>7} '
      f'{"bpb":>5} {"KN bpb":>6}')
for name, (train, val, m) in streams.items():
    nll = eval_nll(NGramLM(train, 3, m), val)
    nll_kn = -sum(kneser_ney(train, val, m))
    extra = spell if name == 'word' else 0
    print(f'{name:>12} {m:>5} {len(val):>7} {math.exp(nll / len(val)):>7.1f} '
          f'{(nll + extra) / math.log(2) / n_bytes:>5.2f} '
          f'{(nll_kn + extra) / math.log(2) / n_bytes:>6.2f}')
```

Measured by raw perplexity, the three Laplace-smoothed models appear separated
by more than two orders of magnitude; measured by bits per byte, they lie
within a third of a bit of one another, and the character model, seemingly far
ahead in perplexity, no longer wins. For a fixed Markov order $n$, coarser
tokens span longer stretches of text: two words of context reach back roughly
ten characters, whereas two characters scarcely cover a syllable. The word
model would lead were it not penalized by out-of-vocabulary words, whose
spelling cost adds roughly $0.6$ bits per byte and drops it to last place
under Laplace smoothing. Byte-level BPE suffers no OOV penalty at all,
achieving the strongest compression and providing yet another reason modern
language models adopt subword tokenization.

In the final column, Kneser--Ney trims more than half a bit per byte from both
the BPE and word trigrams while leaving the character trigram virtually
unchanged, since with only 27 symbols very few character trigrams are unseen
and smoothing has little work to do. At roughly $1.9$ bits per byte, the
Kneser--Ney BPE trigram is our strongest count-based baseline.

Bits per byte is therefore the standard metric when comparing modern language
models built on different vocabularies (for instance, a 50,000-token model
against a 200,000-token model). Three benchmarks help calibrate the scale:
Shannon's classic human-prediction experiments estimated the entropy of
printed English at roughly 1 bit per character (Shannon, 1951); modern
neural language models compress diverse web text to well below 1 bit per byte;
and the count-based models of this section sit between roughly $1.9$ and $2.8$
bits per byte.

### Partitioning Sequences <a id="subsec_partitioning-seqs" name="subsec_partitioning-seqs"></a>

The neural language models in the upcoming sections ingest minibatches of
fixed-length BPE token subsequences produced by the tokenizer from
[Section 8.2](#sec_text-sequence). Let us assemble that data pipeline now.

Picture the tokenized corpus as a single contiguous stream of token ids
$x\_1, x\_2, x\_3, \ldots$. An input window of length $T$ starting at index $t$
contains $x\_t, \ldots, x\_{t+T-1}$, and its paired target is the same window
shifted one token to the right, $x\_{t+1}, \ldots, x\_{t+T}$. As the model steps
through the input window, it predicts the next token at every position, so
each window supplies $T$ supervised next-token targets. Every starting offset
in the corpus except the final $T$ tokens defines a valid window, with
adjacent windows overlapping in all but one token
(Figure: The first two input windows of length $T = 5$ over the opening BPE…). During training, we sample minibatches of
these windows at random to provide the shuffling that stochastic gradient
descent requires.

![The first two input windows of length $T = 5$ over the opening BPE tokens of *The Time Machine* (␣ marks a leading space). Each target is its input shifted forward by one token, and consecutive windows overlap in all but one token; a minibatch gathers windows drawn at random.](img/mdl-rnn-partitioning.svg)

<a id="fig_lang_model_data" name="fig_lang_model_data"></a>

The `TimeMachine` constructor below puts the pipeline together: it downloads
the novella, trains the BPE tokenizer from [Section 8.2](#sec_text-sequence),
encodes the text into integer ids, and stacks all overlapping windows of
length `num_steps` into aligned input (`X`) and target (`Y`) arrays. The
trained tokenizer is stored on both `data.tokenizer` and `data.vocab` so that
we can decode ids back to text and query `len(data.vocab)` uniformly across
tokenization modes.

<a id="language-model-partitioning-sequences-1" name="language-model-partitioning-sequences-1"></a>

```python
@d2l.add_to_class(d2l.TimeMachine)  #@save
def __init__(self, batch_size, num_steps, num_train=50000, num_val=5000,
             tokenization='bpe', vocab_size=1024):
    super(d2l.TimeMachine, self).__init__()
    self.save_hyperparameters()
    raw_text = self._download()
    if tokenization == 'bpe':
        self.tokenizer = d2l.BPETokenizer(
            vocab_size, pattern=d2l.BPETokenizer.GPT2_PATTERN)
        self.tokenizer.train(raw_text)
        corpus, self.vocab = self.tokenizer.encode(raw_text), self.tokenizer
    else:  # tokenization='char': characters, via TimeMachine.build
        corpus, self.vocab = self.build(raw_text)
    windows = [corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)]
    # Drop the windows that straddle the split, so that no validation token
    # is a training target
    windows = windows[:num_train] + windows[num_train+num_steps:]
    array = d2l.tensor(windows)
    self.X, self.Y = array[:,:-1], array[:,1:]
```

We reserve the first `num_train` windows for training and `num_val` subsequent
windows for validation. Because adjacent windows overlap heavily, the windows
immediately following the training split would contain tokens that already
appeared as training targets; dropping a buffer of `num_steps` boundary
windows prevents any data leakage between training and validation. During
validation, minibatches are iterated sequentially without shuffling.

<a id="language-model-partitioning-sequences-2" name="language-model-partitioning-sequences-2"></a>

```python
@d2l.add_to_class(d2l.TimeMachine)  #@save
def get_dataloader(self, train):
    idx = slice(0, self.num_train) if train else slice(
        self.num_train, self.num_train + self.num_val)
    return self.get_tensorloader([self.X, self.Y], train, idx)
```

Each minibatch consists of two integer tensors of shape
(`batch_size`, `num_steps`). Decoding a sample row confirms that `X` contains
Wells' prose and that `Y` is shifted forward by exactly one token.

<a id="language-model-partitioning-sequences-3" name="language-model-partitioning-sequences-3"></a>

```python
data = d2l.TimeMachine(batch_size=2, num_steps=10)
for X, Y in data.train_dataloader():
    print('X:', X, '\nY:', Y)
    break
print('X[0]:', repr(data.tokenizer.decode([int(i) for i in X[0]])))
print('Y[0]:', repr(data.tokenizer.decode([int(i) for i in Y[0]])))
```

A window of BPE tokens supplies far more context than any count table can
exploit—our word tables already ran out of data at just two words of history.
In the next section, we replace lookup tables with a neural network that
compresses an arbitrarily long prefix into a learned hidden state.

### Summary <a id="summary-3" name="summary-3"></a>

A language model assigns probabilities to token sequences, and the chain rule
of probability reduces this task to next-token prediction, enabling the same
model to both score and generate text. Under a Markov assumption, $n$-gram
models estimate next-token probabilities directly from corpus counts; although
simple to construct and capable of locally fluent samples, they suffer from
exponentially growing context spaces and Zipfian heavy tails, leaving most
observed $n$-grams as singletons and causing the models to memorize rather
than generalize. Perplexity, the exponential of average per-token
cross-entropy, measures a model's effective branching factor and exposes why
Laplace-smoothed trigrams perform poorly on held-out text. Interpolated
Kneser--Ney smoothing discounts observed counts and redistributes the freed
mass to lower-order continuation counts, yielding the strongest count-based
models, yet it still cannot generalize across semantically related tokens.
Because perplexity depends on vocabulary granularity, bits per byte provides
a tokenization-invariant compression rate for fair cross-model comparisons.
Finally, to feed neural language models in the sections ahead, we convert the
BPE-tokenized corpus into overlapping fixed-length input–target windows with a
clean gap preventing leakage into the validation split.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. **Dense versus sparse storage.** Consider a 5-gram model over a
   vocabulary of $|\mathcal{V}| = 50{,}000$ word tokens.
    1. How many entries does a dense table of the conditional
       probabilities [Eq. 8.3.2](#eq_ngram_mle) contain?
    1. Suppose instead that only the 5-grams observed in a trillion-token
       corpus are stored, at 16 bytes per entry. How much memory is needed
       at most, and what fraction of all possible 5-grams is covered?
    1. The word vocabulary of [$n$-gram Language Models](#subsec_markov-models-and-n-grams)
       has $|\mathcal{V}| = 4{,}316$ entries, and the code there prints the
       number of distinct word trigrams in the training text. Which
       fraction of all possible trigrams occurs in training? Which fraction
       of the held-out trigrams does? Is the coverage computed in (b)
       therefore a good estimate of how often a query on new text finds
       its 5-gram in the table?

1. <a id="ex_language-model-smoothing-constant" name="ex_language-model-smoothing-constant"></a>[code] **Smoothing constant.** Sweep $\alpha$ in
   [Eq. 8.3.5](#eq_laplace_smoothing) over the 19 values
   $\alpha = 10^{k/4}$ for $k = -16, -15, \ldots, 2$, for the unigram,
   bigram, and trigram word models, and plot held-out perplexity against
   $\alpha$ on a logarithmic axis.
    1. How does the best $\alpha$ change with $n$, and why?
    1. Rank the three models, each at its own best $\alpha$, by held-out
       perplexity. How does this ranking differ from the one printed in
       [Perplexity and Smoothing](#subsec_perplexity) with the default $\alpha = 0.01$ of
       `NGramLM`?

1. **Perplexity under skew.** A training corpus over ten symbols consists
   of one symbol 91% of the time and each of the other nine 1% of the
   time.
    1. Compute the perplexity of the unigram model estimated from this
       corpus on a long test text drawn from the same distribution. How
       does it compare with the vocabulary size of ten?
    1. The word-level unigram model of [Perplexity and Smoothing](#subsec_perplexity) chooses
       among thousands of word types. Read off its held-out perplexity as
       an effective number of equally likely choices, and explain with
       Zipf's law [Eq. 8.3.3](#eq_zipf_law) why this number is far below
       $|\mathcal{V}|$.

    *Adapted from Daniel Jurafsky and James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    3rd ed. draft, Exercise 3.12.*

1. **Overlapping windows.** `d2l.TimeMachine` builds one row of
   `num_steps + 1` consecutive tokens for every possible start position
   in the corpus. The first `num_steps` tokens of a row form a row of `X`,
   and the last `num_steps` tokens form the matching row of `Y`. The first
   `num_train` rows go to training, the next `num_steps` rows are dropped,
   and the `num_val` rows after them go to validation
   ([Partitioning Sequences](#subsec_partitioning-seqs)). Take `num_steps=32`,
   `num_train=10000`, and `num_val=5000`.
    1. Counting input and target tokens together, which corpus positions do
       the training rows touch, and which do the validation rows touch?
       How many positions would both touch if no rows were dropped, and
       why would that inflate the validation score?
    1. How many times per epoch does a token in the interior of the
       training range serve as a target?
    1. How many windows does a partition of the entire corpus of about
       66,000 tokens into non-overlapping 32-token windows yield? Compare
       this partition with the 10,000 overlapping training rows in the
       number of windows and in the number of distinct corpus positions
       covered.

1. [code] **Normalization across lengths.** ● `NGramLM` has no
   end-of-sequence token. Train a bigram `NGramLM` with $\alpha = 1$ and
   `vocab_size=3` on a short string over a three-symbol vocabulary. Use
   `prob` and the chain rule [Eq. 8.3.1](#eq_lm_factorization) to sum the
   probabilities of all sequences of length 2, and separately those of all
   sequences of length 3.
    1. What does each sum equal, and what do the two sums say about the
       model as a distribution over sequences whose length is not fixed in
       advance?
    1. Add an end-of-sequence token to the vocabulary, so that
       `vocab_size=4`, and append it to the training string. Treat a
       sequence as complete once it emits this token. Show that the
       probabilities of all complete sequences now sum to exactly one.
       Which property of the model rules out probability mass on
       sequences that never end?

    *Adapted from Daniel Jurafsky and James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    3rd ed. draft, Exercise 3.5.*

1. [code] **Seen and unseen trigrams.** ● Split the held-out positions
   from the third word on by whether the word trigram ending at that
   position occurred in training. Take the bigram and the trigram word
   models, each at its best $\alpha$ from the sweep of
   problem [Smoothing constant](#ex_language-model-smoothing-constant),
   and compute the average negative log-likelihood of each model
   on each group. On which group is the trigram the better model, and how
   does Kneser--Ney [Eq. 8.3.6](#eq_kneser_ney) exploit this?

[Discussions](https://d2l.discourse.group/t/118)

## Recurrent Neural Networks <a id="sec_rnn" name="sec_rnn"></a>

The count-based language models of [Section 8.3](#sec_language-model) predict each
token from a short window of immediate predecessors. A trigram model conditions
only on the two preceding tokens; anything earlier in the document has zero
influence on its prediction. Simply widening the window quickly hits a wall: a
count table spanning 20 BPE tokens would have to track $1024^{20} \approx
10^{60}$ contexts, and even a neural network reading a fixed window of $m$
concatenated token embeddings (Bengio et al., 2003) remains
blind to any token $m + 1$ steps back while growing linearly in parameter count
with $m$.

In [Section 8.1](#sec_sequence), we introduced a fundamentally different approach: a
*latent* autoregressive model that compresses the entire history into a
fixed-size *hidden state* vector $\mathbf{h}\_{t-1}$ and predicts the next token
from that summary,

$$P(x\_t \mid x\_{\lt t}) \approx P(x\_t \mid \mathbf{h}\_{t-1}), \qquad \mathbf{h}\_t = g(\mathbf{h}\_{t-1}, x\_t).$$

<p align="right">(8.4.1)</p>

<a id="eq_ht_xt" name="eq_ht_xt"></a>

Under this recurrence, the computational cost per step stays constant no matter
how long the prefix becomes. A *recurrent neural network* (RNN) parameterizes
the transition function $g$ with a neural network layer whose weights are
shared across all time steps (Elman, 1990). (Note that a *hidden
state* carried across time steps differs from a feedforward *hidden layer*
sitting between input and output within a single step.) In this section, we
formulate the RNN language model, tally its parameters and compute, and
implement it both from scratch and with high-level framework layers on *The
Time Machine*.

<a id="rnn-implementation-implementing-rnn-language-models" name="rnn-implementation-implementing-rnn-language-models"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Recurrent Neural Networks with Hidden States <a id="subsec_rnn_w_hidden_states" name="subsec_rnn_w_hidden_states"></a>

An RNN is easiest to understand by starting from a single-hidden-layer MLP
([Section 4.1](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_mlp)) and adding one recurrent connection. Given a minibatch of
$b$ examples with $d$ features each, $\mathbf{X} \in \mathbb{R}^{b \times d}$
(we use $b$ for batch size throughout this chapter because $n$ denotes $n$-gram
order), an ordinary hidden layer with activation function $\phi$ computes

$$\mathbf{H} = \phi(\mathbf{X} \mathbf{W}\_{\textrm{xh}} + \mathbf{b}\_\textrm{h}),$$

<p align="right">(8.4.2)</p>

<a id="rnn_h_without_state" name="rnn_h_without_state"></a>

with $\mathbf{W}\_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ and
$\mathbf{b}\_\textrm{h} \in \mathbb{R}^{1 \times h}$, followed by an output
projection $\mathbf{O} = \mathbf{H} \mathbf{W}\_{\textrm{hq}} +
\mathbf{b}\_\textrm{q}$ into $q$ logits.

Now suppose we receive a sequence of minibatch inputs
$\mathbf{X}\_t \in \mathbb{R}^{b \times d}$ indexed by time step $t$. To let the
hidden representation remember earlier steps, we feed the previous hidden state
$\mathbf{H}\_{t-1} \in \mathbb{R}^{b \times h}$ back into the layer via a
recurrent weight matrix
$\mathbf{W}\_{\textrm{hh}} \in \mathbb{R}^{h \times h}$:

$$
\begin{aligned}
\mathbf{H}\_t &= \phi(\mathbf{X}\_t \mathbf{W}\_{\textrm{xh}} + \mathbf{H}\_{t-1} \mathbf{W}\_{\textrm{hh}} + \mathbf{b}\_\textrm{h}), \\
\mathbf{O}\_t &= \mathbf{H}\_t \mathbf{W}\_{\textrm{hq}} + \mathbf{b}\_\textrm{q}.
\end{aligned}
$$

<p align="right">(8.4.3)</p>

<a id="rnn_h_with_state" name="rnn_h_with_state"></a>

Because the same five parameter tensors ($\mathbf{W}\_{\textrm{xh}}$,
$\mathbf{W}\_{\textrm{hh}}$, $\mathbf{b}\_\textrm{h}$ in the recurrent layer and
$\mathbf{W}\_{\textrm{hq}}$, $\mathbf{b}\_\textrm{q}$ in the output layer) are
reused at every step (starting from $\mathbf{H}\_0 = \mathbf{0}$), the parameter
count is completely independent of sequence length (Figure: An RNN with a hidden state, unrolled across three adjacent time steps). Viewed
in unrolled form, an RNN running over $T$ steps is a $T$-layer feedforward
network whose layers all share the same weights.

![An RNN with a hidden state, unrolled across three adjacent time steps. The same weights are reused at every step.](img/mdl-rnn-unfolded.svg)

<a id="fig_rnn" name="fig_rnn"></a>

Notice that the two matrix products in [Eq. 8.4.3](#rnn_h_with_state) equal a single
product of the horizontally concatenated inputs with the vertically stacked
weights:

$$[\mathbf{X}\_t, \mathbf{H}\_{t-1}] \begin{bmatrix} \mathbf{W}\_{\textrm{xh}} \\\\ \mathbf{W}\_{\textrm{hh}} \end{bmatrix} = \mathbf{X}\_t \mathbf{W}\_{\textrm{xh}} + \mathbf{H}\_{t-1} \mathbf{W}\_{\textrm{hh}}.$$

Libraries nevertheless keep the two products separate because during training
all inputs $\mathbf{X}\_1, \ldots, \mathbf{X}\_T$ are known up front, allowing
$\mathbf{X}\_t \mathbf{W}\_{\textrm{xh}}$ across all $T$ steps to be batched
outside the sequential time loop (exercise [Separating the input product](#ex_rnn-input-product)).

Furthermore, a recurrent state can solve tasks that are impossible for *any*
fixed-window model, such as reporting at every step whether the running count
of ones in a bit stream is even or odd (parity): flipping a bit older than any
fixed window $m$ reverses the true parity while leaving the last $m$ bits
unchanged, whereas a two-unit recurrent state tracks parity over arbitrary
lengths.

#### Constant Memory per Step <a id="subsec_rnn-constant-memory" name="subsec_rnn-constant-memory"></a>

Because computing $\mathbf{H}\_t$ requires only $\mathbf{H}\_{t-1}$ and
$\mathbf{X}\_t$, both memory and computation per step remain constant regardless
of sequence length: with $h = 128$ `float32` hidden units, the state of a
sequence occupies just 512 bytes whether the model has read ten tokens or a
million. That constant footprint is also an inherent *lossy* bottleneck—every
detail remembered from the prefix must pass through those 512 bytes, unlike
*attention* ([Chapter 10](16_chapter_attention.md#chap_attention)), which retains representations of every
past token at a cost that grows with sequence length.

#### RNN Language Models and Teacher Forcing <a id="subsec_teacher-forcing" name="subsec_teacher-forcing"></a>

An RNN language model consumes one token id per step and predicts a
distribution over the next token across all $q = |\mathcal{V}|$ vocabulary
entries (Figure: An RNN language model trained by teacher forcing over BPE tokens of…). At step $t$, the $b$ token ids in the
minibatch look up their corresponding rows in a learned embedding table
$\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ to form
$\mathbf{X}\_t \in \mathbb{R}^{b \times d}$ (mathematically identical to
multiplying a $b \times |\mathcal{V}|$ one-hot matrix by $\mathbf{E}$, without
materializing or multiplying by zeros). The recurrent layer updates
$\mathbf{H}\_t$, and $\textrm{softmax}(\mathbf{O}\_t)$ defines
$P(x\_{t+1} \mid x\_{\leq t})$ in the chain-rule factorization
$P(x\_1, \ldots, x\_T) = \prod\_{t=1}^T P(x\_t \mid x\_{\lt t})$
([Section 8.3](#sec_language-model)).

![An RNN language model trained by teacher forcing over BPE tokens of *The Time Machine*. The target sequence is the input shifted forward by one token, so each step is trained to predict the next token.](img/mdl-rnn-lm-shift.svg)

<a id="fig_rnn_train" name="fig_rnn_train"></a>

Where do the parameters and FLOPs sit? For our BPE vocabulary of
$|\mathcal{V}| = 1{,}027$ ids (1,024 BPE tokens plus three special tokens),
embedding width $d = 64$, and hidden size $h = 128$:

| part | shape | parameters |
|---|---|--:|
| embedding table $\mathbf{E}$ | $1{,}027 \times 64$ | 65,728 |
| input weight $\mathbf{W}\_\textrm{xh}$ | $64 \times 128$ | 8,192 |
| recurrent weight $\mathbf{W}\_\textrm{hh}$ | $128 \times 128$ | 16,384 |
| hidden bias $\mathbf{b}\_\textrm{h}$ | $128$ | 128 |
| output weight $\mathbf{W}\_\textrm{hq}$ | $128 \times 1{,}027$ | 131,456 |
| output bias $\mathbf{b}\_\textrm{q}$ | $1{,}027$ | 1,027 |
| total | | 222,915 |

The recurrent layer accounts for just 24,704 parameters (11% of the model) and
$24{,}576$ multiply-adds per token, whereas the vocabulary-sized embedding and
output layers hold 89% of the parameters and the output projection alone costs
$128 \cdot 1{,}027 = 131{,}456$ multiply-adds.

During training, the input at every step is the *ground-truth* token from the
corpus regardless of what the model predicted at the previous step—a regime
known as *teacher forcing*. Because all ground-truth inputs in a window are
known up front, the entire window's cross-entropy loss (the logarithm of
perplexity) is evaluated in one forward pass. During generation, however, each
sampled or greedy token is fed back in as the next input, exposing the rollout
to its own errors just like our multistep sine-wave forecast in
[Section 8.1](#sec_sequence).

### An RNN Language Model from Scratch <a id="sec_rnn-scratch" name="sec_rnn-scratch"></a>

We now implement the three components of this language model (the recurrent
cell, the embedding lookup, and the output layer) from scratch.

#### The Recurrent Cell <a id="the-recurrent-cell" name="the-recurrent-cell"></a>

The `RNNScratch` class stores the parameters of [Eq. 8.4.3](#rnn_h_with_state) with
$\phi = \tanh$. We draw $\mathbf{W}\_{\textrm{xh}}$ and
$\mathbf{W}\_{\textrm{hh}}$ from $\mathcal{N}(0, \sigma^2)$ with $\sigma = 0.01$
and initialize $\mathbf{b}\_\textrm{h}$ to zero. At this scale, the spectral
radius of $\mathbf{W}\_{\textrm{hh}}$ is roughly $\sigma\sqrt{h} \approx 0.11$,
so an untrained cell decays its past state rapidly and leaves training to grow
recurrent weights where needed.

<a id="rnn-implementation-the-recurrent-cell-1" name="rnn-implementation-the-recurrent-cell-1"></a>

```python
class RNNScratch(d2l.Module):  #@save
    """The RNN model implemented from scratch."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W_xh = nn.Parameter(
            d2l.randn(num_inputs, num_hiddens) * sigma)
        self.W_hh = nn.Parameter(
            d2l.randn(num_hiddens, num_hiddens) * sigma)
        self.b_h = nn.Parameter(d2l.zeros(num_hiddens))
```

The forward pass loops over the leading time axis of `inputs` of shape
(`num_steps`, `batch_size`, `num_inputs`), initializing the hidden state to
zeros when none is supplied and returning the list of all per-step hidden
states alongside the final state.

<a id="rnn-implementation-the-recurrent-cell-2" name="rnn-implementation-the-recurrent-cell-2"></a>

```python
@d2l.add_to_class(RNNScratch)  #@save
def forward(self, inputs, state=None):
    if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        state = d2l.zeros((inputs.shape[1], self.num_hiddens),
                          device=inputs.device)
    outputs = []
    for X in inputs:  # Shape of inputs: (num_steps, batch_size, num_inputs)
        state = d2l.tanh(d2l.matmul(X, self.W_xh) +
                         d2l.matmul(state, self.W_hh) + self.b_h)
        outputs.append(state)
    return outputs, state
```

To verify the recurrent cell's dimensions, we first run `RNNScratch` forward on
a dummy minibatch `X` of shape `(num_steps, batch_size, num_inputs)`.

<a id="rnn-implementation-the-recurrent-cell-3" name="rnn-implementation-the-recurrent-cell-3"></a>

```python
batch_size, num_inputs, num_hiddens, num_steps = 2, 16, 32, 100
rnn = RNNScratch(num_inputs, num_hiddens)
X = d2l.ones((num_steps, batch_size, num_inputs))
outputs, state = rnn(X)
```

We now define a `check_shape` helper (reused throughout later chapters) to
confirm that stacking `outputs` produces `(num_steps, batch_size, num_hiddens)`
and `state` has shape `(batch_size, num_hiddens)`.

<a id="rnn-implementation-the-recurrent-cell-4" name="rnn-implementation-the-recurrent-cell-4"></a>

```python
def check_shape(a, shape):  #@save
    """Check the shape of a tensor."""
    assert a.shape == shape, \
            f'tensor\'s shape {a.shape} != expected shape {shape}'

check_shape(d2l.stack(outputs, 0), (num_steps, batch_size, num_hiddens))
check_shape(state, (batch_size, num_hiddens))
```

#### The Embedding and Output Layers <a id="the-embedding-and-output-layers" name="the-embedding-and-output-layers"></a>

`RNNLMScratch` wraps a recurrent cell `rnn` with an embedding table `E` and an
output projection (`W_hq`, `b_q`), plus optional dropout rates on the
embeddings and hidden states. Embedding rows are initialized from
$\mathcal{N}(0, 1)$ (matching unit-scale one-hot inputs) while output weights
use scale $\sigma = 0.01$ with zero bias, so an untrained model produces
near-zero logits and an initial perplexity close to $|\mathcal{V}|$. Subclassing
`d2l.Classifier` provides mean cross-entropy loss, and overriding
`validation_step` records that loss directly so its exponential gives
validation perplexity.

<a id="rnn-implementation-from-token-ids-to-embeddings-1" name="rnn-implementation-from-token-ids-to-embeddings-1"></a>

```python
class RNNLMScratch(d2l.Classifier):  #@save
    """The RNN-based language model implemented from scratch."""
    def __init__(self, rnn, vocab_size, lr=0.01, dropout=0, emb_dropout=0):
        super().__init__()
        self.save_hyperparameters()
        self.sigma = getattr(rnn, 'sigma', 0.01)  # Scale of the output weights
        self.init_params()

    def init_params(self):
        self.E = nn.Parameter(
            d2l.randn(self.vocab_size, self.rnn.num_inputs))
        self.W_hq = nn.Parameter(
            d2l.randn(self.rnn.num_hiddens, self.vocab_size) * self.sigma)
        self.b_q = nn.Parameter(d2l.zeros(self.vocab_size))

    def validation_step(self, batch):
        return self.loss(self(*batch[:-1]), batch[-1])
```

Because the data loader yields minibatches of shape (`batch_size`,
`num_steps`), `embedding` transposes the token ids before indexing `E`,
returning a (`num_steps`, `batch_size`, `num_inputs`) tensor whose leading axis
is time.

<a id="rnn-implementation-from-token-ids-to-embeddings-2" name="rnn-implementation-from-token-ids-to-embeddings-2"></a>

```python
@d2l.add_to_class(RNNLMScratch)  #@save
def embedding(self, X):
    # Output shape: (num_steps, batch_size, num_inputs)
    return self.E[X.T]
```

`output_layer` stacks the per-step states into shape (`batch_size`,
`num_steps`, `num_hiddens`) and applies the shared output projection in a
single batched matrix product, while `forward` chains embedding lookup,
dropout, the recurrent cell, and the output projection.

<a id="rnn-implementation-the-output-layer-1" name="rnn-implementation-the-output-layer-1"></a>

```python
@d2l.add_to_class(RNNLMScratch)  #@save
def output_layer(self, rnn_outputs):
    # A list of per-step states, or a tensor whose first axis is time
    H = d2l.stack(list(rnn_outputs), 1)  # (batch_size, num_steps, num_hiddens)
    return d2l.matmul(H, self.W_hq) + self.b_q

@d2l.add_to_class(RNNLMScratch)  #@save
def forward(self, X, state=None):
    embs = F.dropout(self.embedding(X), self.emb_dropout, self.training)
    rnn_outputs, _ = self.rnn(embs, state)
    H = d2l.stack(list(rnn_outputs), 0)  # (num_steps, batch_size, num_hiddens)
    return self.output_layer(F.dropout(H, self.dropout, self.training))
```

Passing a dummy minibatch of token indices of shape `(batch_size, num_steps)`
through `RNNLMScratch` confirms that the returned logits tensor `outputs` has
shape `(batch_size, num_steps, vocab_size)`.

<a id="rnn-implementation-the-output-layer-2" name="rnn-implementation-the-output-layer-2"></a>

```python
model = RNNLMScratch(rnn, vocab_size=1024)
outputs = model(d2l.ones((batch_size, num_steps), dtype=d2l.int64))
check_shape(outputs, (batch_size, num_steps, 1024))
```

### Gradient Clipping <a id="gradient-clipping" name="gradient-clipping"></a>

Because an unrolled RNN applies the same transition Jacobian across $T$ steps,
gradients can shrink or grow exponentially with $T$ ([Section 8.5](#sec_bptt)). A
sudden gradient spike moves the parameters by Euclidean distance
$\eta\\|\mathbf{g}\\|$, overshooting the local region where the first-order
Taylor approximation holds and undoing dozens of updates in a single step.
Rather than shrinking $\eta$ across the board, *gradient clipping* caps the
global gradient norm (computed jointly over all model parameters) at a
threshold $\theta$ by projecting $\mathbf{g}$ onto the ball of radius $\theta$:

$$\mathbf{g} \leftarrow \min\left(1, \frac{\theta}{\\|\mathbf{g}\\|}\right) \mathbf{g}.$$

<p align="right">(8.4.4)</p>

<a id="eq_grad_clipping" name="eq_grad_clipping"></a>

A gradient longer than $\theta$ is scaled back to length $\theta$ without
changing its direction, and a shorter one is left alone
(Figure: Gradient clipping as a projection onto the ball of radius $\theta$).

![Gradient clipping as a projection onto the ball of radius $\theta$. The long gradient $\mathbf{g}$ is rescaled to length $\theta$ along its own direction, whereas the gradient $\mathbf{g}'$ inside the ball is left unchanged.](img/mdl-rnn-grad-clipping.svg)

<a id="fig_grad-clipping" name="fig_grad-clipping"></a>

Whenever `gradient_clip_val` is positive, `d2l.Trainer` ([Section 2.4](07_chapter_linear-regression-01-linear-regression.md#sec_oo-design))
applies [Eq. 8.4.4](#eq_grad_clipping) right after backpropagation and before the
optimizer step.

The method below rescales each parameter's gradient in place.

<a id="rnn-implementation-gradient-clipping" name="rnn-implementation-gradient-clipping"></a>

```python
@d2l.add_to_class(d2l.Trainer)  #@save
def clip_gradients(self, grad_clip_val, model):
    params = [p for p in model.parameters() if p.requires_grad]
    norm = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in params))
    scale = torch.clamp(grad_clip_val / norm, max=1.0)  # no `if` on the host
    for param in params:
        param.grad.mul_(scale)
```

### Training and Evaluation <a id="training-and-evaluation" name="training-and-evaluation"></a>

`d2l.TimeMachine` ([Section 8.3](#sec_language-model)) encodes the 65,741 BPE tokens
of the novella and yields minibatches of $T = 32$ overlapping windows—50,000
for training and 5,000 for validation, separated by a 32-window gap so no
validation token appears as a training target. Because each window starts from
$\mathbf{H}\_0 = \mathbf{0}$, backpropagation is *truncated* to 32 steps
([Section 8.5](#sec_bptt)).

<a id="rnn-implementation-training-1" name="rnn-implementation-training-1"></a>

```python
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

#### A Plain Model and the Role of Clipping <a id="a-plain-model-and-the-role-of-clipping" name="a-plain-model-and-the-role-of-clipping"></a>

We first instantiate our 222,915-parameter baseline model ($d = 64$, $h = 128$,
no dropout) with SGD learning rate $\eta = 4$.

<a id="rnn-implementation-training-2" name="rnn-implementation-training-2"></a>

```python
rnn = RNNScratch(num_inputs=64, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4)
```

Before training begins, we snapshot a NumPy copy of the random initial
embedding matrix `model.E` in `E_init` so we can measure how far SGD moves it.

<a id="rnn-implementation-a-plain-model-1" name="rnn-implementation-a-plain-model-1"></a>

```python
E_init = d2l.numpy(model.E).copy()
```

We next evaluate the untrained model's initial validation perplexity `ppl_init`
and then train `model` for 10 epochs with gradient clipping at
`gradient_clip_val=1`.

<a id="rnn-implementation-training-3" name="rnn-implementation-training-3"></a>

```python
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
ppl_init = math.exp(trainer.evaluate(model, data)['loss'])
print(f'initial validation perplexity {ppl_init:.0f}')
trainer.fit(model, data)
```

Exponentiating the final validation cross-entropy loss
`trainer.history['val_loss'][-1]` gives the trained baseline's validation
perplexity `ppl_plain`.

<a id="rnn-implementation-training-4" name="rnn-implementation-training-4"></a>

```python
ppl_plain = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_plain:.1f}')
```

Initial validation perplexity sits near $|\mathcal{V}| = 1{,}027$, and after
ten epochs the clipped model reaches a validation perplexity of about 85 to
100, even though its loss often jumps well above the starting value during the
first epoch (while training perplexity drops below half that value as the
222,915 parameters begin overfitting the 50,000 training tokens).

To see why gradient clipping is essential at $\eta = 4$, we define a helper
`unclipped_model()` that constructs a fresh baseline instance with the exact
same architecture and learning rate.

<a id="rnn-implementation-a-plain-model-2" name="rnn-implementation-a-plain-model-2"></a>

```python
def unclipped_model():
    return RNNLMScratch(RNNScratch(num_inputs=64, num_hiddens=128),
                        vocab_size=len(data.vocab), lr=4)
```

We now train three independent unseeded instances without gradient clipping,
recording each run's epoch-by-epoch validation perplexities in `ppl_runs` and
reporting its peak and final values.

<a id="rnn-implementation-a-plain-model-3" name="rnn-implementation-a-plain-model-3"></a>

```python
ppl_runs = []
for run in range(3):  # Three unseeded runs, no clipping
    trainer_unclipped = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer_unclipped.board.display = False  # One plot for all runs below
    trainer_unclipped.fit(unclipped_model(), data)
    ppls = [math.exp(loss) for loss in trainer_unclipped.history['val_loss']]
    ppl_runs.append(ppls)
    print(f'run {run + 1}: highest {max(ppls):.3g}, final {ppls[-1]:.3g}')
finals = [ppls[-1] for ppls in ppl_runs]
print(f'{sum(f > 2 * ppl_plain for f in finals)} of 3 runs end above twice '
      f'the clipped {ppl_plain:.3g}; finals from {min(finals):.3g} to '
      f'{max(finals):.3g}')
```

Plotting the three unclipped trajectories in `ppl_runs` against the clipped
baseline `ppl_clipped` on a logarithmic axis makes the instability
unmistakable.

<a id="rnn-implementation-a-plain-model-4" name="rnn-implementation-a-plain-model-4"></a>

```python
ppl_clipped = [math.exp(loss) for loss in trainer.history['val_loss']]
d2l.plot(list(range(1, 11)), [ppl_clipped] + ppl_runs, 'epoch',
         'validation perplexity', yscale='log',
         legend=['clipped', 'run 1', 'run 2', 'run 3'],
         legend_loc='outside', figsize=(5, 2.5))
```

Without clipping, gradient spikes send validation perplexity
jumping violently, sometimes far above the untrained baseline of 1,027, and most
runs finish at more than twice the clipped model's perplexity. Converting our
clipped validation perplexity to bits per byte ([Bits per Byte](#subsec_bits-per-byte)) divides
$\log\_2 \textrm{ppl}$ by the average UTF-8 bytes per BPE token ($\approx 2.8$):

<a id="rnn-implementation-training-5" name="rnn-implementation-training-5"></a>

```python
ids = d2l.numpy(data.X[data.num_train:data.num_train+data.num_val, 0]).tolist()
bytes_per_token = len(data.tokenizer.decode(ids).encode('utf-8')) / len(ids)
print(f'{bytes_per_token:.2f} bytes/token, '
      f'{math.log2(ppl_plain) / bytes_per_token:.2f} bits per byte')
```

#### Embeddings under SGD and a Wider Model with Dropout <a id="embeddings-under-sgd-and-a-wider-model-with-dropout" name="embeddings-under-sgd-and-a-wider-model-with-dropout"></a>

Inspecting how far each row of $\mathbf{E}$ moved over the ten epochs of SGD
exposes a second bottleneck. We first extract the trained embedding table into
a NumPy array `E_final`.

<a id="rnn-implementation-embeddings-under-sgd-1" name="rnn-implementation-embeddings-under-sgd-1"></a>

```python
E_final = d2l.numpy(model.E)
```

Computing the relative Euclidean displacement `change` between `E_final` and
`E_init` across all vocabulary rows reveals how little each token vector moved.

<a id="rnn-implementation-embeddings-under-sgd-2" name="rnn-implementation-embeddings-under-sgd-2"></a>

```python
change = (((E_final - E_init) ** 2).sum(1) / (E_init ** 2).sum(1)) ** 0.5
print(f'mean change of an embedding row: {change.mean():.1%} of its length')
```

Because row $i$ receives a gradient only from positions where token $i$ occurs,
and the loss averages over all $1{,}024 \times 32 = 32{,}768$ tokens in a
minibatch, rare or moderate-frequency tokens receive tiny gradients under a
uniform SGD learning rate, leaving $\mathbf{E}$ almost frozen. While adaptive
optimizers like Adam ([Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam)) rescale per-coordinate step sizes to
move embeddings much further (explored in the exercises), we can also address
this directly within SGD: widening the embedding from $d = 64$ to $d = 512$
gives the densely updated input matrix $\mathbf{W}\_{\textrm{xh}}$ a far richer
random feature basis, while adding dropout (0.1 on embeddings, 0.5 on hidden
states) curbs overfitting.

<a id="rnn-implementation-a-wider-embedding-with-dropout-1" name="rnn-implementation-a-wider-embedding-with-dropout-1"></a>

```python
rnn = RNNScratch(num_inputs=512, num_hiddens=128)
model = RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                     emb_dropout=0.1)
```

We train this wider regularized model for 10 epochs using the same learning
rate `lr=4` and clipping threshold `gradient_clip_val=1`.

<a id="rnn-implementation-a-wider-embedding-with-dropout-2" name="rnn-implementation-a-wider-embedding-with-dropout-2"></a>

```python
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

From the final validation loss we compute both the validation perplexity
`ppl_scratch` and the corresponding compression rate in bits per byte.

<a id="rnn-implementation-a-wider-embedding-with-dropout-3" name="rnn-implementation-a-wider-embedding-with-dropout-3"></a>

```python
ppl_scratch = math.exp(trainer.history['val_loss'][-1])
print(f'validation perplexity {ppl_scratch:.1f}, '
      f'{math.log2(ppl_scratch) / bytes_per_token:.2f} bits per byte')
```

Validation perplexity drops from 85–100 down to around 60, cutting bits
per byte from 2.3–2.4 to roughly 2.1.

#### Comparison with Kneser–Ney and Effective Context Horizon <a id="comparison-with-kneserney-and-effective-context-horizon" name="comparison-with-kneserney-and-effective-context-horizon"></a>

How does 2.1 bits per byte compare against interpolated Kneser--Ney smoothing
([Kneser--Ney Smoothing](#subsec_kneser-ney))? The $1.9$ bits per byte that the Kneser--Ney
trigram reached in [Section 8.3](#sec_language-model) cannot serve as the yardstick:
that number was measured on lowercased text stripped to letters and spaces,
whereas this section models the raw novella with its capitals, punctuation,
and line breaks. We therefore fit Kneser--Ney $n$-grams
($n = 2, 3, 4$) on the exact same 50,000 BPE training tokens and evaluate them
on `val[32:]`, where each token is scored as the final target of its 32-token
validation window.

<a id="rnn-implementation-training-6" name="rnn-implementation-training-6"></a>

```python
first_tokens = d2l.numpy(data.X[:, 0]).tolist()  # First token of each window
train = first_tokens[:data.num_train]
val = first_tokens[data.num_train:data.num_train + data.num_val]
lp_kns = {n: d2l.kneser_ney(train, val, len(data.vocab), n)[32:]
          for n in (2, 3, 4)}
for n, lp in lp_kns.items():
    bits = -sum(lp) / len(lp) / math.log(2)
    print(f'KN {n}-gram: {bits / bytes_per_token:.2f} bits per byte')
lp_kn = lp_kns[3]
```

To score our trained RNN on the exact same held-out tokens `val[32:]`, we
select the slice `[start:stop]` of validation windows whose final target covers
`val[32:]`.

<a id="rnn-implementation-comparison-with-kneser-ney-1" name="rnn-implementation-comparison-with-kneser-ney-1"></a>

```python
start, stop = data.num_train, data.num_train + data.num_val - 32  # val[32:]
```

Running `model` in evaluation mode over `data.X[start:stop]` in batches of
1,024 windows collects the matrix `logp` of per-position target
log-probabilities across all 32 window steps.

<a id="rnn-implementation-comparison-with-kneser-ney-2" name="rnn-implementation-comparison-with-kneser-ney-2"></a>

```python
model.eval()
with torch.inference_mode():  # Log-probability of every target
    logp = d2l.numpy(torch.cat([
        F.log_softmax(model(X.to(d2l.try_gpu())), -1).gather(
            -1, Y.to(d2l.try_gpu())[..., None])[..., 0]
        for X, Y in zip(data.X[start:stop].split(1024),
                        data.Y[start:stop].split(1024))]))
```

The RNN and the trigram arrive at nearly the same average. Do they also make
the same predictions? The last column of `logp` scores the same tokens
`val[32:]` as `lp_kn`, so we can compare the two models token by token. We
also score their equal mixture $0.5\\, P\_\textrm{RNN} + 0.5\\, P\_\textrm{KN}$,
the usual way of combining a neural language model with a count-based one
(Mikolov et al., 2011).

<a id="rnn-comparison-with-kneser-ney-and-effective-context-horizon-1" name="rnn-comparison-with-kneser-ney-and-effective-context-horizon-1"></a>

```python
lp_rnn, lp_tri = logp[:, -1], np.array(lp_kn)
lp_mix = np.logaddexp(lp_rnn, lp_tri) + math.log(0.5)  # 0.5 P_RNN + 0.5 P_KN
for name, lp in [('RNN', lp_rnn), ('KN trigram', lp_tri), ('mixture', lp_mix)]:
    print(f'{name}: {-lp.mean() / math.log(2) / bytes_per_token:.2f} '
          'bits per byte')
print(f'RNN more confident on {np.mean(lp_rnn > lp_tri):.0%} of the tokens')
```

The two models tie on average, but not token by token. The RNN assigns the
higher probability on about half the tokens and the trigram on the other
half, and the mixture lands about 0.06 bits per byte below the trigram, ahead
of both of its members.

A mixture can gain only where its members disagree, so the two models have
learned partly different things about the text. That makes the tie more
puzzling, not less. Why does a recurrent network reading 32 tokens of history
land near the same $\approx 2.1$ bits per byte as a Kneser--Ney trigram that
looks back only two tokens? To see
how much context the trained RNN actually uses, we plot its average validation
bits per byte at each window position $1, \ldots, 32$ against the Kneser--Ney
trigram baseline.

<a id="rnn-implementation-comparison-with-kneser-ney-4" name="rnn-implementation-comparison-with-kneser-ney-4"></a>

```python
bits = -logp.mean(0) / math.log(2) / bytes_per_token  # One per position
kn_bits = -sum(lp_kn) / len(lp_kn) / math.log(2) / bytes_per_token
positions = np.arange(1, data.num_steps + 1)
d2l.plot(positions, [bits, [kn_bits] * data.num_steps],
         'tokens of context', 'bits per byte', legend=['RNN', 'KN trigram'],
         figsize=(4.5, 3))
print('bits per byte with 1, 2, 3, 4, 8, 32 tokens of context:',
      [round(float(bits[k - 1]), 2) for k in (1, 2, 3, 4, 8, 32)])
```

The diagnostic curve explains the tie. Almost all of the gain arrives with the
second token of context, which lowers the loss by about 0.15, from about 2.3
to about 2.14 bits per byte. The third token adds a hundredth or two, and from position 4
through 32 the curve is flat. Although the hidden state *can* depend on all 32
tokens in the forward pass, the trained model exploits only the last two or
three.

Why so few? One explanation is optimization: the gradient that would teach the
cell to use a distant token shrinks at every step on its way back, as we
measure in [Section 8.5](#sec_bptt). The other is data: 50,000 training tokens may
hold little that can be learned about a token from those more than two or
three positions before it. The Kneser--Ney models printed above speak for the
second explanation. They are fit by counting, with no gradient that could
vanish, and they saturate at the same place: the trigram improves on the
bigram by 0.15 bits per byte, and the 4-gram improves on the trigram by only
0.01. Our experiment cannot tell the two explanations apart. A clean test
needs a model whose gradients survive over long lags, trained on the same
tokens, and [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn) builds such models.

### Text Generation <a id="text-generation" name="text-generation"></a>

Once trained, our language model generates text autoregressively via `predict`:
it first warms up the hidden state on the user's prefix tokens, then generates
`num_tokens` continuation tokens by feeding each chosen token back in as the
next input (using greedy argmax when `temperature=0.0`, or sampling from the
temperature-scaled softmax otherwise; see [Section 8.6](#sec_decoding)).

<a id="rnn-implementation-generating-text-1" name="rnn-implementation-generating-text-1"></a>

```python
@d2l.add_to_class(RNNLMScratch)  #@save
@torch.inference_mode()  # Generation needs no autograd graph
def predict(self, prefix, num_tokens, tok, device=None, temperature=0.0):
    outputs, state = tok.encode(prefix), None
    for i in range(len(outputs) - 1):  # Warm up on the prefix
        X = d2l.tensor([[outputs[i]]], device=device)
        _, state = self.rnn(self.embedding(X), state)
    for _ in range(num_tokens):  # Generate num_tokens continuation tokens
        X = d2l.tensor([[outputs[-1]]], device=device)
        rnn_outputs, state = self.rnn(self.embedding(X), state)
        logits = self.output_layer(rnn_outputs)[0, 0]
        if temperature == 0:  # Greedy: the highest-scoring token
            token = logits.argmax()
        else:  # Sample from the softmax of logits / temperature
            token = torch.distributions.Categorical(
                logits=logits / temperature).sample()
        outputs.append(int(token))
    return tok.decode(outputs)
```

Let us test `model.predict` with greedy decoding (`temperature=0.0`) by
generating a 50-token continuation from the prompt `'The Time Traveller'`.

<a id="rnn-implementation-generating-text-2" name="rnn-implementation-generating-text-2"></a>

```python
d2l.print_wrapped(repr(model.predict('The Time Traveller', 50,
                                     data.tokenizer, d2l.try_gpu())))
```

Because greedy decoding is deterministic, once the hidden state revisits a
recent phrase it cycles through that loop indefinitely—a failure mode we study
and fix in [Section 8.6](#sec_decoding).

### Concise Implementation <a id="sec_rnn-concise" name="sec_rnn-concise"></a>

Framework-supplied recurrent layers fuse the recurrent step and time loop into
optimized low-level kernels. The `RNN` module below matches the interface and
initialization of `RNNScratch`, and `RNNLM` subclasses `RNNLMScratch` by
swapping in built-in embedding and linear layers.

`nn.RNN` keeps two bias vectors, one for the input term and one for the
recurrent term. Their sum plays the role of $\mathbf{b}\_\textrm{h}$, and
both start at zero.

<a id="rnn-implementation-concise-implementation-1" name="rnn-implementation-concise-implementation-1"></a>

```python
class RNN(d2l.Module):  #@save
    """The RNN model implemented with high-level APIs."""
    def __init__(self, num_inputs, num_hiddens, sigma=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.rnn = nn.RNN(num_inputs, num_hiddens)
        for name, param in self.rnn.named_parameters():
            if name.startswith('weight'):
                nn.init.normal_(param, std=sigma)
            else:  # Both bias vectors start at zero
                nn.init.zeros_(param)

    def forward(self, inputs, H=None):
        return self.rnn(inputs, H)
```

`nn.Embedding` draws its rows from $\mathcal{N}(0, 1)$ by default; the
weights of `nn.Linear` are set explicitly.

<a id="rnn-implementation-concise-implementation-2" name="rnn-implementation-concise-implementation-2"></a>

```python
class RNNLM(d2l.RNNLMScratch):  #@save
    """The RNN-based language model implemented with high-level APIs."""
    def init_params(self):
        self.emb = nn.Embedding(self.vocab_size, self.rnn.num_inputs)
        self.linear = nn.Linear(self.rnn.num_hiddens, self.vocab_size)
        nn.init.normal_(self.linear.weight, std=self.sigma)
        nn.init.zeros_(self.linear.bias)

    def embedding(self, X):
        return self.emb(X.T)

    def output_layer(self, hiddens):
        return d2l.swapaxes(self.linear(hiddens), 0, 1)
```

To verify our high-level implementation, we instantiate `RNN` and `RNNLM` with
the same hyperparameters ($d = 512$, $h = 128$, and dropout).

<a id="rnn-implementation-concise-implementation-3" name="rnn-implementation-concise-implementation-3"></a>

```python
rnn = RNN(num_inputs=512, num_hiddens=128)
model = RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
              emb_dropout=0.1)
```

We now train `RNNLM` for 10 epochs with `gradient_clip_val=1`, running the
fused recurrent kernel at a fraction of the from-scratch wall-clock time.

<a id="rnn-implementation-concise-implementation-5" name="rnn-implementation-concise-implementation-5"></a>

```python
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

Finally, we report the concise model's validation perplexity `ppl_concise`
alongside a 30-token greedy continuation from `'The Time Traveller'`.

<a id="rnn-implementation-concise-implementation-6" name="rnn-implementation-concise-implementation-6"></a>

```python
ppl_concise = math.exp(trainer.history['val_loss'][-1])
pred = model.predict('The Time Traveller', 30, data.tokenizer, d2l.try_gpu())
d2l.print_wrapped(f'perplexity {ppl_concise:.1f}, {pred!r}')
```

### Summary <a id="summary-4" name="summary-4"></a>

A recurrent neural network updates a fixed-size hidden state from the current
input and previous state using weights shared across all time steps, achieving
constant memory and compute per step at the cost of compressing history into a
lossy state vector. An RNN language model pairs an embedding table, a
$\tanh$ recurrent cell, and a vocabulary-sized output projection (where 89% of
our baseline's parameters reside), trained by teacher forcing to minimize
per-token cross-entropy. Global gradient clipping ([Eq. 8.4.4](#eq_grad_clipping))
prevents exploding gradient spikes from derailing training at high learning
rates. On *The Time Machine*, a wider embedding with dropout brings the
SGD-trained RNN to $\approx 2.1$ bits per byte, tying an interpolated
Kneser--Ney trigram: the trained vanilla RNN effectively exploits only
the last two or three tokens of context. [Section 8.5](#sec_bptt) measures how far
its gradients reach.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_rnn-input-product" name="ex_rnn-input-product"></a>**Separating the input product.** Let
   $\mathbf{X}\_t \in \mathbb{R}^{b \times d}$ and
   $\mathbf{H}\_{t-1} \in \mathbb{R}^{b \times h}$ be the input and
   the state in [Eq. 8.4.3](#rnn_h_with_state).
    1. During training, the inputs $\mathbf{X}\_1, \ldots, \mathbf{X}\_T$
       of a window are all known before the first time step is computed.
       Which of the two products $\mathbf{X}\_t \mathbf{W}\_{\textrm{xh}}$
       and $\mathbf{H}\_{t-1} \mathbf{W}\_{\textrm{hh}}$ can be computed for
       all $T$ steps in a single matrix multiplication, and what are the
       shapes of its factors? Which product must stay inside the
       sequential loop over time steps, and why?
    1. Compare the work per step left inside the loop with the work per
       step of the concatenated form $[\mathbf{X}\_t, \mathbf{H}\_{t-1}]$.
       During generation, the input at step $t$ is the token generated at
       step $t-1$. Does the advantage of the separate form survive there?

1. **Exposure bias.** Teacher forcing ([RNN Language Models and Teacher Forcing](#subsec_teacher-forcing))
   conditions every training step on the true prefix, whereas generation
   conditions each step on the model's own earlier outputs. The resulting
   mismatch is called *exposure bias* (Ranzato et al., 2016).
    1. Suppose generation samples each token from the model's next-token
       distribution, and the model assigns probability $1 - \epsilon$ to
       the correct next token whenever its prefix is correct. What is the
       probability that $T$ generated tokens contain no error? Evaluate
       it for $\epsilon = 0.01$ and $T = 100$.
    1. *Scheduled sampling* (Bengio et al., 2015) exposes
       the model to its own outputs during training: at each step, with
       some probability, the input is a token sampled from the model's
       prediction at the previous step instead of the true token. Which
       property of teacher forcing that
       [RNN Language Models and Teacher Forcing](#subsec_teacher-forcing) relies on does this give up, and
       how does that change the computation of a training window?

1. **A window inside a recurrence.** The neural $n$-gram reads a fixed
   window of the last $m$ input embeddings. Take $\phi$ to be the identity
   and $\mathbf{b}\_\textrm{h} = \mathbf{0}$ in [Eq. 8.4.3](#rnn_h_with_state),
   and give the state $h = md$ units.
    1. Choose $\mathbf{W}\_{\textrm{xh}}$ and $\mathbf{W}\_{\textrm{hh}}$ so
       that, starting from $\mathbf{H}\_0 = \mathbf{0}$, the state is the
       concatenation
       $\mathbf{H}\_t = [\mathbf{X}\_t, \mathbf{X}\_{t-1}, \ldots, \mathbf{X}\_{t-m+1}]$
       for every $t \geq m$.
    1. Show that $\mathbf{W}\_{\textrm{hh}}^m = \mathbf{0}$, and explain why
       this means that no input older than $m$ steps affects
       $\mathbf{H}\_t$.
    1. For $d = 256$ and $m = 20$, how many state units does this
       construction need? Explain what an RNN whose state has only 256
       units must do instead of storing the window.

1. [code] **Embedding lookup as a product.** Let
   $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ be an embedding
   table, and let $\mathbf{x}$ hold the token ids of a minibatch of $b$
   tokens.
    1. Compute the inputs once by selecting the rows of $\mathbf{E}$ that
       $\mathbf{x}$ indexes and once as the product of the
       $b \times |\mathcal{V}|$ one-hot matrix of $\mathbf{x}$ with
       $\mathbf{E}$, and check that the two agree. Time both for
       $|\mathcal{V}| \in \\{10^3, 10^4, 10^5\\}$ with $d = b = 256$, and
       state how the running time of each grows with $|\mathcal{V}|$.
    1. Differentiate the sum of all entries of the selected rows with
       respect to $\mathbf{E}$ by automatic differentiation. Which rows of
       the gradient are nonzero, and what does a row contain when its
       token occurs several times in the minibatch? For
       $|\mathcal{V}| = 10^4$ and $b = 256$ ids drawn uniformly at random,
       estimate the fraction of rows that receive a nonzero gradient.

1. **Parity beyond any window.** ● Let $x\_1, x\_2, \ldots$ be a sequence of
   bits, and let the desired output at step $t$ be the parity of
   $x\_1 + \cdots + x\_t$.
    1. Show that no model that reads only the last $m$ inputs can produce
       the correct output at every step of a sequence longer than $m$,
       whatever the finite $m$.
    1. Let $\phi$ be a threshold activation. Construct an RNN of the form
       [Eq. 8.4.3](#rnn_h_with_state) with two hidden units whose output
       equals the parity at every step, for any sequence length. Give
       the weights, and show that one hidden unit does not suffice.
    1. How many bits of information about $x\_1, \ldots, x\_t$ must the
       hidden state retain for the outputs at all later steps to be
       correct? Relate this to the description of the state as a lossy
       fixed-size summary in [Constant Memory per Step](#subsec_rnn-constant-memory).

1. [code] **Gradient clipping ablation.** `d2l.Trainer` applies the
   projection [Eq. 8.4.4](#eq_grad_clipping) whenever `gradient_clip_val` is
   positive.
    1. Record the norm of the gradient before clipping at every update
       of the first epoch, and plot it. How often does clipping act, and
       when?
    1. Most unclipped runs of this section jumped at `lr=4`. Halve the
       learning rate until three unclipped runs in a row train without a
       jump in the validation perplexity. How does their validation
       perplexity after ten epochs compare with that of the clipped run at
       `lr=4`? What, then, does clipping make possible?
    1. Replace $\tanh$ by ReLU in `RNNScratch` and train again, with and
       without clipping. Is clipping still needed? Explain the difference
       from the $\tanh$ cell in terms of the range of the hidden state.

1. [code] **Usable history.** Every training window starts from a zero
   state, so the model is never trained to use more than `num_steps`
   tokens of context, and the loss by position showed that it uses far
   fewer. `predict`, by contrast, carries the state across the whole
   prefix and every generated token. Evaluate the trained model
   on 512 consecutive validation tokens in two ways: resetting the state
   to zero every 32 tokens as in training, and carrying the state across
   all 512 tokens. Compare the average cross-entropy of the two. Does the
   carried state help, hurt, or make no difference, and what does the
   answer say about the states the model reaches beyond its training
   horizon?

1. [code] **Adam.** Train the model with the wider embedding with the Adam
   optimizer of [Section 9.5](15_chapter_optimization-02-adam-and-adamw.md#sec_adam) instead of SGD: subclass
   `RNNLMScratch`, override `configure_optimizers` to return Adam with
   learning rate 0.003, and keep clipping at 1.
    1. With `emb_dropout=0.2`, score the tokens `val[32:]` as in the
       comparison above, and compare its bits per byte with the SGD
       model, the Kneser–Ney trigram and 4-gram, and the mixture of the
       RNN and the trigram at $\lambda = 0.5$.
    1. Record the validation loss after every epoch, with
       `emb_dropout=0.1` and with 0.2. At which epoch is it lowest, and what
       happens after that?
    1. Measure again how far the embedding rows move during training. Why
       does Adam move them further than SGD does?

1. [code] **Vocabulary size and bits per byte.** ● Retrain the model with
   the wider embedding for `vocab_size` 512, 1,024, 2,048, and 4,096 in
   `d2l.TimeMachine`. The number of windows depends on the vocabulary size,
   so split by fraction: build each dataset once to read off
   `n = len(data.X)`, then build it again with `num_train=int(0.8 * n)` and
   `num_val=n - int(0.8 * n)`. (Setting `data.num_train` afterwards would
   skip the step that keeps validation tokens out of the training targets.)
   Every model then trains and validates on about the same stretch of text.
   Their per-token perplexities are not comparable, so compare them by bits
   per byte.
    1. Which vocabulary size gives the lowest bits per byte?
    1. How do the parameter counts of the embedding table and the output
       layer, and the length of the corpus in tokens, change with the
       vocabulary size? Which of these effects best explains the trend
       you measured?

1. [code] **Cross-book generalization.** ● Subclass `d2l.TimeMachine` and
   override `_download` to return the text of a different H. G. Wells
   novel, such as *The War of the Worlds* (Project Gutenberg ebook 36).
   Train the tokenizer and the model on it.
    1. Evaluate the model on held-out text of its own novel and on *The
       Time Machine*, encoding both with the new novel's tokenizer.
       Report perplexity and bits per byte for both.
    1. Write $s = \log\_2(\textrm{ppl})$ for the per-token surprisal and
       $b$ for the bytes per token of an evaluated text, so that bits per
       byte is $s / b$. The ratio of bits per byte on *The Time Machine*
       (TM) to bits per byte on the held-out text of the new novel (own)
       factors as
       $$\frac{s\_\textrm{TM}}{s\_\textrm{own}} \cdot \frac{b\_\textrm{own}}{b\_\textrm{TM}}.$$
       The first factor reflects the model's predictions and the second
       the tokenizer's compression. Measure both factors. Which lies
       further from one?

[Discussions](https://d2l.discourse.group/t/486)

## Backpropagation Through Time <a id="sec_bptt" name="sec_bptt"></a>

Our experiments with the RNN language model in [An RNN Language Model from Scratch](#sec_rnn-scratch) left
us with two striking empirical findings: without gradient clipping, most
training runs destabilized; with clipping, training converged reliably, yet
the learned network used only the last few tokens of its 32-token context
window. Both phenomena share the exact same mathematical root. Because a
recurrent network applies the same weight matrix at every time step, any
gradient propagating backward through a sequence is multiplied by a state
Jacobian at each step. Over many steps these factors compound, much like
compound interest, causing the gradient to grow or shrink geometrically.

Even a scalar recurrence $h\_t = w\_\textrm{h} h\_{t-1} + x\_t$ shows why:
unrolling gives $h\_t = \sum\_{s \leq t} w\_\textrm{h}^{t-s} x\_s$, so
$\partial h\_t / \partial h\_{t-k} = w\_\textrm{h}^k$. Over forty steps,
$w\_\textrm{h} = 0.9$ shrinks a gradient to $0.9^{40} \approx 0.015$, whereas
$w\_\textrm{h} = 1.1$ inflates it to $1.1^{40} \approx 45$. Exploding gradients
destabilize optimization immediately, forcing us to clip updates; vanishing
gradients are quieter yet more insidious, attenuating error signals from
distant tokens until the model cannot learn long-range dependencies.

Computing gradients in an RNN requires no new differentiation algorithm: we
unroll the recurrence across time into a deep feedforward network with shared
weights and apply standard backpropagation ([Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop)), a
procedure known as *backpropagation through time* (BPTT) (Werbos, 1990).
Below, we derive the backward recursion directly in matrix form, measure how
far gradients actually travel inside our trained RNN from
[An RNN Language Model from Scratch](#sec_rnn-scratch), and examine truncated backpropagation through time.

<a id="bptt-backpropagation-through-time" name="bptt-backpropagation-through-time"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Vanishing and Exploding Gradients <a id="subsec_bptt_analysis" name="subsec_bptt_analysis"></a>

Consider an RNN unrolled across $T$ steps with shared recurrent parameters and
average sequence loss $L = \frac{1}{T}\sum\_{t=1}^T l(\mathbf{y}\_t,
\mathbf{o}\_t)$. Backpropagation handles weight sharing by summing the local
gradient contributions from every time step where a weight matrix appears. To
see the structure of the backward pass transparently, take the RNN of
[Section 8.4](#sec_rnn) and temporarily omit biases and the $\tanh$ nonlinearity (we
restore $\tanh$ immediately afterward). For a minibatch of $b$ sequences with
step inputs $\mathbf{X}\_t \in \mathbb{R}^{b\times d}$, the linear RNN computes

$$
\begin{aligned}
\mathbf{H}\_t &= \mathbf{X}\_t \mathbf{W}\_\textrm{xh} + \mathbf{H}\_{t-1}\mathbf{W}\_\textrm{hh}, \\
\mathbf{O}\_t &= \mathbf{H}\_t \mathbf{W}\_\textrm{hq},
\end{aligned}
$$

<p align="right">(8.5.1)</p>

<a id="eq_bptt_linear_rnn" name="eq_bptt_linear_rnn"></a>

with $\mathbf{W}\_\textrm{xh}\in\mathbb{R}^{d\times h}$,
$\mathbf{W}\_\textrm{hh}\in\mathbb{R}^{h\times h}$, and
$\mathbf{W}\_\textrm{hq}\in\mathbb{R}^{h\times q}$. Figure: Forward pass (grey) and backward pass (red) of a linear RNN unrolled…
depicts three unrolled time steps of this network, showing the forward pass in
grey and the backward pass in red.

![Forward pass (grey) and backward pass (red) of a linear RNN unrolled over three time steps. The gradient that reaches each hidden state except the last is the sum of two red arrows: one from its own output, through $\mathbf{W}\_\textrm{hq}^\top$, and one from the next state, through $\mathbf{W}\_\textrm{hh}^\top$.](img/mdl-rnn-bptt.svg)

<a id="fig_rnn_bptt" name="fig_rnn_bptt"></a>

Let $\mathbf{G}\_t = \partial L/\partial \mathbf{H}\_t$ denote the gradient of
the total loss with respect to $\mathbf{H}\_t$. Because $\mathbf{H}\_t$ feeds
into both its immediate output $\mathbf{O}\_t$ and the next hidden state
$\mathbf{H}\_{t+1}$, and backpropagating through a right-multiplication
multiplies by the transposed weight matrix ([Section 4.3](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_backprop)),
$\mathbf{G}\_t$ obeys the backward recursion

$$
\begin{aligned}
\mathbf{G}\_t &= \frac{\partial L}{\partial \mathbf{O}\_t}\mathbf{W}\_\textrm{hq}^\top + \mathbf{G}\_{t+1}\mathbf{W}\_\textrm{hh}^\top, \\
\mathbf{G}\_{T+1} &= \mathbf{0},
\end{aligned}
$$

<p align="right">(8.5.2)</p>

<a id="eq_bptt_partial_L_ht_recur" name="eq_bptt_partial_L_ht_recur"></a>

corresponding to the two incoming red arrows at each hidden state in
Figure: Forward pass (grey) and backward pass (red) of a linear RNN unrolled…. Unrolling [Eq. 8.5.2](#eq_bptt_partial_L_ht_recur) backward
from $\mathbf{G}\_T$ down to $\mathbf{G}\_t$ yields

$$
\mathbf{G}\_t = \sum\_{j=t}^{T} \frac{\partial L}{\partial \mathbf{O}\_j}\\,
\mathbf{W}\_\textrm{hq}^\top\big(\mathbf{W}\_\textrm{hh}^\top\big)^{j-t}.
$$

<p align="right">(8.5.3)</p>

<a id="eq_bptt_partial_L_ht" name="eq_bptt_partial_L_ht"></a>

Thus, the loss at future step $j$ communicates back to the state $k = j - t$
steps earlier through the $k^\textrm{th}$ power of
$\mathbf{W}\_\textrm{hh}^\top$ (for a general nonlinear transition
$\mathbf{H}\_t = g(\mathbf{H}\_{t-1}, \mathbf{X}\_t, \mathbf{W}\_\textrm{hh})$,
this matrix power is replaced by the product of the $j - t$ intermediate state
Jacobians $\prod\_{i=t+1}^j \partial \mathbf{H}\_i / \partial \mathbf{H}\_{i-1}$).
Once $\mathbf{G}\_1, \ldots, \mathbf{G}\_T$ are computed in a single backward
sweep, the parameter gradients simply sum one outer product per step:

$$
\begin{aligned}
\frac{\partial L}{\partial \mathbf{W}\_\textrm{hh}} &= \sum\_{t=1}^{T} \mathbf{H}\_{t-1}^\top \mathbf{G}\_t, \\
\frac{\partial L}{\partial \mathbf{W}\_\textrm{xh}} &= \sum\_{t=1}^{T} \mathbf{X}\_t^\top \mathbf{G}\_t.
\end{aligned}
$$

<p align="right">(8.5.4)</p>

<a id="eq_bptt_param_grads" name="eq_bptt_param_grads"></a>

As we saw in [Eigenvectors and Eigenvalues](06_chapter_preliminaries-01-data-manipulation.md#subsec_lin-alg-eigenvalues) and
[Section 4.4](09_chapter_multilayer-perceptrons-01-multilayer-perceptrons.md#sec_numerical_stability), raising a matrix to the $k^\textrm{th}$
power scales each eigenvector by $\lambda^k$. Letting $\rho$ denote the
*spectral radius* (largest $|\lambda|$) of $\mathbf{W}\_\textrm{hh}$, the norm
of $(\mathbf{W}\_\textrm{hh}^\top)^k$ scales asymptotically as $\rho^k$: when
$\rho \lt  1$, contributions from distant steps vanish exponentially; when
$\rho \gt  1$, they explode exponentially. Reintroducing the $\tanh$ activation
multiplies each step's backward gradient entrywise by its local derivative
$1 - \mathbf{H}\_t^2 \in (0, 1]$ before multiplying by
$\mathbf{W}\_\textrm{hh}^\top$. Because $1 - h^2 \leq 1$, $\tanh$ never
amplifies a gradient and pulls strongly toward vanishing whenever hidden units
saturate near $\pm 1$, while still permitting explosion if
$\mathbf{W}\_\textrm{hh}$ is large and activations stay near zero.

Let us measure what actually happens inside our trained language model from
[An RNN Language Model from Scratch](#sec_rnn-scratch). We first load the `TimeMachine` dataset with
32-token windows.

<a id="bptt-vanishing-and-exploding-gradients-1" name="bptt-vanishing-and-exploding-gradients-1"></a>

```python
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

Next, we instantiate the from-scratch recurrent language model `RNNLMScratch`
with embedding dimension $d = 512$, hidden size $h = 128$, and dropout.

<a id="bptt-vanishing-and-exploding-gradients-2" name="bptt-vanishing-and-exploding-gradients-2"></a>

```python
rnn = d2l.RNNScratch(num_inputs=512, num_hiddens=128)
model = d2l.RNNLMScratch(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                         emb_dropout=0.1)
```

We train `model` for 10 epochs with learning rate `lr=4` and global gradient
clipping at `gradient_clip_val=1`.

<a id="bptt-vanishing-and-exploding-gradients-3" name="bptt-vanishing-and-exploding-gradients-3"></a>

```python
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
```

To probe gradient flow over a longer horizon, we sample 256 random validation
segments `seqs` of length $L = 64$ (twice the training window) along with their
following tokens `targets`.

<a id="bptt-vanishing-and-exploding-gradients-4" name="bptt-vanishing-and-exploding-gradients-4"></a>

```python
L = 64
val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val, 0])
starts = np.random.default_rng().choice(len(val) - L, 256, replace=False)
seqs = np.stack([val[s:s + L] for s in starts])  # (256, L) token ids
targets = val[starts + L]                        # The token after each stretch
```

We now run `model.rnn` forward across `seqs` to collect all 64 per-step hidden
states in `H`, the final-step `logits`, and the weight matrices `W_hh` and
`W_hq`.

<a id="bptt-vanishing-and-exploding-gradients-5" name="bptt-vanishing-and-exploding-gradients-5"></a>

```python
with torch.inference_mode():
    states, _ = model.rnn(model.embedding(
        d2l.tensor(seqs, device=d2l.try_gpu())))
    logits = model.output_layer(states[-1:])[:, 0]  # The last step only
H, logits = d2l.numpy(d2l.stack(states, 0)), d2l.numpy(logits)
W_hh, W_hq = d2l.numpy(model.rnn.W_hh), d2l.numpy(model.W_hq)
```

Starting from the final-step loss gradient $\partial L\_L / \partial
\mathbf{O}\_L = \textrm{softmax}(\mathbf{O}\_L) - \mathbf{Y}\_L$, we step backward
through time via $\mathbf{G}\_{t-1} = (\mathbf{G}\_t \odot (1 -
\mathbf{H}\_t^2))\mathbf{W}\_\textrm{hh}^\top$ and plot the geometric mean of
the relative gradient norm $\\|\mathbf{G}\_{L-k}\\| / \\|\mathbf{G}\_L\\|$ as a
function of the lag $k$.

<a id="bptt-vanishing-and-exploding-gradients-6" name="bptt-vanishing-and-exploding-gradients-6"></a>

```python
P = np.exp(logits - logits.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
P[np.arange(len(targets)), targets] -= 1  # dL/dO: softmax minus one-hot
G = (P @ W_hq.T).astype(np.float64)       # dL/dH at the last step
norms = []
for t in range(L - 1, -1, -1):            # Backward through time
    norms.append(np.linalg.norm(G, axis=1))
    G = (G * (1 - H[t] ** 2)) @ W_hh.T    # Through the tanh, then W_hh
rel = np.exp(np.log(np.array(norms) / norms[0]).mean(1))
print(f'spectral radius of W_hh: {np.abs(np.linalg.eigvals(W_hh)).max():.2f}; '
      f'mean tanh derivative: {(1 - H ** 2).mean():.2f}')
print('relative gradient norm at lags 1, 2, 4, 8, 16, 32:',
      [float(f'{rel[k]:.2g}') for k in (1, 2, 4, 8, 16, 32)])
d2l.plot(np.arange(L), rel, 'lag $k$', 'relative gradient norm',
         yscale='log', figsize=(4.5, 3))
```

Even though the trained $\mathbf{W}\_\textrm{hh}$ has a spectral radius near
$1.8$, which would explode in a purely linear recurrence, the actual gradient
vanishes rapidly: it drops below 1% of its initial norm within roughly eight
steps and shrinks to a few billionths across 32 tokens. Each backward step
retains a little over half of the gradient norm (the printed value at lag 8
gives $0.008^{1/8} \approx 0.55$), close to the rough estimate
$1.8 \times 0.27 \approx 0.5$ that multiplies the spectral radius by the
average $\tanh$ derivative. This decay is consistent with our finding in
[An RNN Language Model from Scratch](#sec_rnn-scratch) that per-position validation loss flattens out after
two or three tokens of context, but it does not prove that vanishing gradients
are the cause. At lags 2 and 4 the gradient still has about a third and a
tenth of its size, an attenuation that SGD routinely learns through, and the
Kneser--Ney counts of [An RNN Language Model from Scratch](#sec_rnn-scratch) saturate at the same context
length without using gradients at all. What the decay does rule out is
learning from tokens much further back, whatever the data may hold.

#### Remedies for Exploding and Vanishing Gradients <a id="subsec_bptt-gradient-pathologies" name="subsec_bptt-gradient-pathologies"></a>

Exploding and vanishing gradients demand fundamentally different remedies.
Because an exploding gradient threatens to corrupt the parameters in a single
oversized update, global gradient clipping ([Section 8.4](#sec_rnn)) provides
a simple safeguard—yet multiplying the entire gradient sum
[Eq. 8.5.3](#eq_bptt_partial_L_ht) by a scalar never changes the *relative* weight
of distant versus recent lags. Overcoming vanishing gradients therefore
requires changing the recurrence itself so that state Jacobians stay near unity
along memory directions: either via *gated* recurrent cells (such as LSTMs and
GRUs) that create an additive memory path controlled by learned gates, or via
*structured linear recurrences* and state space models that remove the state
nonlinearity and constrain eigenvalues near the unit circle. Both families are
developed in [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn).

### Truncated Backpropagation Through Time <a id="truncated-backpropagation-through-time" name="truncated-backpropagation-through-time"></a>

Evaluating [Eq. 8.5.2](#eq_bptt_partial_L_ht_recur) across an entire corpus of $T$
tokens requires retaining all $T$ forward hidden states in memory and
traversing all $T$ steps for a single parameter update. *Truncated
backpropagation through time* caps both memory and compute per update by
slicing long streams into fixed-length segments of length $T\_0$ and halting
backpropagation at each segment boundary (Figure: Full and truncated backpropagation through time over a token sequence).

![Full and truncated backpropagation through time over a token sequence. Both run the same forward pass (grey). Full backpropagation sends the gradient (red) back along the entire sequence. Truncation cuts the sequence into segments of four tokens and detaches the state at each boundary: its value crosses into the next segment, but no gradient flows back across.](img/mdl-rnn-truncated-bptt.svg)

<a id="fig_truncated_bptt" name="fig_truncated_bptt"></a>

Whether each window resets $\mathbf{H}\_0 = \mathbf{0}$ (as in
[An RNN Language Model from Scratch](#sec_rnn-scratch)) or carries the previous segment's final state
forward while *detaching* it from the computational graph (as in
Figure: Full and truncated backpropagation through time over a token sequence), no gradient ever crosses a segment boundary,
imposing a hard learning horizon of at most $T\_0$ steps (Jaeger, 2002). In
a vanilla RNN, however, vanishing gradients already choke off the backward
signal after roughly eight steps, well inside our 32-token window, so lengthening
the window alone cannot extend the model's effective memory.

### Summary <a id="summary-5" name="summary-5"></a>

Backpropagation through time applies ordinary backpropagation to an unrolled
RNN, propagating loss sensitivities backward via
[Eq. 8.5.2](#eq_bptt_partial_L_ht_recur) and summing parameter gradients across time
steps ([Eq. 8.5.4](#eq_bptt_param_grads)). Because a gradient traveling back $k$
steps multiplies $k$ state Jacobians, which reduces in a linear RNN to
$(\mathbf{W}\_\textrm{hh}^\top)^k \sim \rho^k$, gradients explode when $\rho \gt  1$
and vanish when $\rho \lt  1$. Including $\tanh$ multiplies each step by
$1 - \mathbf{H}\_t^2 \in (0, 1]$, causing gradients in our trained RNN to fall
below 1% within roughly eight steps despite $\rho \approx 1.8$. Gradient
clipping contains exploding spikes, truncated BPTT bounds memory and compute
per update, and architectural innovations ([Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)) are
required to preserve gradients over long horizons.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_bptt-backward-pass-hand" name="ex_bptt-backward-pass-hand"></a>**Backward pass by hand.** One step of
   `RNNScratch` ([An RNN Language Model from Scratch](#sec_rnn-scratch)) computes
   $$\mathbf{H}\_t = \tanh(\mathbf{X}\_t \mathbf{W}\_{\textrm{xh}} + \mathbf{H}\_{t-1} \mathbf{W}\_{\textrm{hh}} + \mathbf{b}\_\textrm{h}).$$
   Let $\mathbf{G}\_t = \partial L / \partial \mathbf{H}\_t$ be the gradient
   arriving from later steps and from the output at step $t$.
    1. Derive the contributions of this step to
       $\partial L / \partial \mathbf{W}\_{\textrm{xh}}$,
       $\partial L / \partial \mathbf{W}\_{\textrm{hh}}$,
       $\partial L / \partial \mathbf{b}\_\textrm{h}$, and
       $\partial L / \partial \mathbf{H}\_{t-1}$ as functions of
       $\mathbf{G}\_t$, $\mathbf{X}\_t$, $\mathbf{H}\_t$, $\mathbf{H}\_{t-1}$,
       and $\mathbf{W}\_{\textrm{hh}}$.
    1. Adding the output contribution at step $t-1$ to the contribution
       to $\partial L / \partial \mathbf{H}\_{t-1}$ gives a recursion for
       $\mathbf{G}\_{t-1}$. Show that it reduces to
       [Eq. 8.5.2](#eq_bptt_partial_L_ht_recur) when the $\tanh$ and the bias
       are dropped, and name the factor that the $\tanh$ adds at every step.
       Explain also how the parameter gradients accumulate over the $T$
       steps of a window, and compare with [Eq. 8.5.4](#eq_bptt_param_grads).

    *Adapted from CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

1. **Power iteration and alignment.** Let
   $\mathbf{M} \in \mathbb{R}^{h \times h}$ be symmetric with eigenvalues
   $\lambda\_i$ and eigenvectors $\mathbf{v}\_i$ for $i = 1, \ldots, h$,
   ordered so that $|\lambda\_i| \geq |\lambda\_{i+1}|$.
    1. Show that $\mathbf{M}^k$ has eigenvalues $\lambda\_i^k$ with the
       same eigenvectors.
    1. Show that for a random vector $\mathbf{x} \in \mathbb{R}^h$ with
       independent standard normal entries, $\mathbf{M}^k \mathbf{x}$
       becomes aligned with $\mathbf{v}\_1$ as $k$ grows. State the
       condition on the eigenvalues that this requires and the sense in
       which the alignment holds.
    1. What does this imply for the gradient [Eq. 8.5.3](#eq_bptt_partial_L_ht)
       of an RNN, beyond the change in its norm?

1. [code] **Backward pass in code.** ● Train `d2l.RNNLMScratch` on
   `d2l.TimeMachine` as in [An RNN Language Model from Scratch](#sec_rnn-scratch). Using the
   single-step gradients and the recursion of problem [Backward pass by hand](#ex_bptt-backward-pass-hand),
   implement the backward pass of its `RNNScratch` cell over a full
   window with tensor operations only, starting from the gradient of the
   loss with respect to the
   logits ([The Gradient](08_chapter_linear-classification-01-softmax-regression.md#subsec_softmax_and_derivatives)). Run it on one training
   minibatch, and compare your gradients of `W_xh`, `W_hh`, and `b_h`
   with those computed by automatic differentiation.

    *Adapted from CMU 11-785,
    [Homework 3 Part 1](https://deeplearning.cs.cmu.edu/F22/document/homework/HW3/HW3P1_F22.pdf).*

1. [code] **Nonlinear Jacobians.** ● Draw a random symmetric
   $100 \times 100$ matrix, rescale it to spectral radius
   $\rho \in \\{0.9, 1.0, 1.1\\}$, and plot the norm of its $k^\textrm{th}$
   power $\\|\mathbf{J}^k\\|$ against $k$ on a logarithmic axis: three
   straight lines, as the eigenvalues predict. Then leave the symmetric
   linear case.
    1. Replace the symmetric matrix by a general, nonsymmetric
       $\mathbf{W}\_\textrm{hh}$ rescaled to each radius, and plot
       $\\|\mathbf{J}^k\\|$ against $k$. Report the largest value of
       $\\|\mathbf{J}^k\\|$ at $\rho = 0.9$ and the lag at which it occurs.
       Explain why the ratio $\\|\mathbf{J}^k\\| / \rho^k$ can exceed one
       and why it stays bounded as $k$ grows (a random matrix is
       diagonalizable with probability one).
    1. Return to the symmetric $\mathbf{W}\_\textrm{hh}$ and run the
       $\tanh$ RNN
       $$\mathbf{H}\_t = \tanh(\mathbf{H}\_{t-1}\mathbf{W}\_\textrm{hh} + \mathbf{X}\_t), \qquad \mathbf{H}\_0 = \mathbf{0},$$
       for a single sequence ($\mathbf{H}\_t \in \mathbb{R}^{1 \times h}$)
       with inputs $\mathbf{X}\_t$ whose entries are drawn independently
       from $\mathcal{N}(0, s^2)$.
       Plot the norm of the product of the Jacobians
       $\partial \mathbf{H}\_j / \partial \mathbf{H}\_{j-1}$ along the
       trajectory for $s = 0.1$ and $s = 1$. How do the nonlinearity and
       the input scale change the growth of the norm, and why?
    1. Explain why a largest singular value of $\mathbf{W}\_\textrm{hh}$
       below one is sufficient for the product to shrink, whereas a
       largest singular value above one is necessary but not sufficient
       for it to grow (Bengio, 1994; Pascanu et al., 2013).
       Relate the argument to your $\tanh$ curves at $\rho = 0.9$ and
       $\rho = 1.1$.

1. [code] **Window length and memory horizon.** ● In the model of
   [Vanishing and Exploding Gradients](#subsec_bptt_analysis), the gradient of the last loss
   falls below 1% of its size within about eight steps, well inside the
   training window of 32 tokens.
    1. Before running anything: if the model is retrained with
       `num_steps=128`, do you expect this horizon to move? Argue from the
       product of state Jacobians in [Eq. 8.5.3](#eq_bptt_partial_L_ht).
    1. Retrain with `num_steps` set to 128, measure the gradient against
       the lag on stretches of 256 validation tokens, and compare the
       result with your prediction.
    1. Repeat the loss-by-position measurement of
       [An RNN Language Model from Scratch](#sec_rnn-scratch) for the retrained model. Does the loss
       now keep improving beyond the third token of context?

[Discussions](https://d2l.discourse.group/t/334)

## Decoding and Generation <a id="sec_decoding" name="sec_decoding"></a>

So far in this chapter, we have judged language models strictly by how well
they assign probabilities to the next token. To *generate* text, however, a
model must also select a concrete token at each step from its predicted
distribution—and this decision matters far more than one might expect, because
different selection rules cause the very same model to produce dramatically
different prose. In [An RNN Language Model from Scratch](#sec_rnn-scratch), we saw the simplest rule fall
short: greedily picking the single most probable token at every step rapidly
traps the generator in repetitive loops. How, then, should we turn next-token
distributions into fluent text?

The algorithm that converts a sequence of next-token distributions into output
tokens is called *decoding* (Graves, 2013; Holtzman et al., 2020), and
decoding strategies fall into two broad families. *Maximization* algorithms
search for an output sequence with high joint probability under the model,
whereas *sampling* algorithms draw each token stochastically after reshaping
or pruning the unreliable tail of the distribution. Below, we develop and
compare both families in turn. Crucially, every decoding rule interacts with
the language model solely through its next-token distribution, so the
algorithms we build here apply unchanged to any autoregressive language
model—whether an RNN, a state space model, or a Transformer.

<a id="decoding-decoding-and-generation" name="decoding-decoding-and-generation"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### The Decoding Problem <a id="the-decoding-problem" name="the-decoding-problem"></a>

A trained language model supplies next-token conditional distributions: given
any prefix $x\_{\lt t} = x\_1, \ldots, x\_{t-1}$, it outputs $P(x\_t \mid x\_{\lt t})$,
and by the chain rule of probability ([Section 8.1](#sec_sequence)), these
conditionals define the joint probability of any complete sequence via
$P(x\_1, \ldots, x\_T) = \prod\_{t=1}^{T} P(x\_t \mid x\_{\lt t})$.

Decoding poses the inverse problem: given those conditionals, which sequence
should we emit? At first glance, finding the *most probable* sequence seems
like the obvious goal, yet exact maximization is completely intractable. Over
a vocabulary $\mathcal{V}$ and horizon $T$, there are $|\mathcal{V}|^T$
possible continuations—for our 1,027-token vocabulary and a 50-token
continuation, $1027^{50} \gt  10^{150}$ candidates, far beyond anything we could
ever enumerate. Every practical decoder must therefore explore only a tiny
slice of the search tree, deciding at each step which prefixes to retain.

Even if exact search were feasible, the single highest-probability sequence is
frequently *not* what we want. When a task admits only a narrow band of
correct outputs, such as transcribing speech or translating a technical
sentence, seeking a high-probability sequence works well. By contrast, when
many continuations are equally valid—as in dialogue or creative writing—each
individual continuation necessarily carries tiny probability mass, because a
well-calibrated model spreads probability across many plausible trajectories.
Forcing the model to pick the single most probable path destroys that natural
variety, whereas sampling preserves it by drawing directly from the learned
distribution.

Figure: Two families of decoding rules organizes decoding strategies along this
divide. Maximization methods (greedy decoding and beam search) remain the
standard choice for constrained tasks with few valid outputs, while
sampling methods augmented with temperature scaling or truncation are the
default for open-ended generation.

![Two families of decoding rules. Searching for high-probability sequences suits tasks with few acceptable outputs; sampling preserves diversity in open-ended generation.](img/mdl-rnn-decoding-taskmap.svg)

<a id="fig_decoding-taskmap" name="fig_decoding-taskmap"></a>

#### A Model to Decode From <a id="a-model-to-decode-from" name="a-model-to-decode-from"></a>

For our experiments, we use the concise RNN language model from
[Concise Implementation](#sec_rnn-concise): 512-dimensional embeddings, 128 hidden units,
dropout on both embeddings and hidden states, and an output layer over the
1,027 BPE tokens of *The Time Machine*. We begin by loading the 32-token
training and validation windows from `d2l.TimeMachine`.

<a id="decoding-a-model-to-decode-from-1" name="decoding-a-model-to-decode-from-1"></a>

```python
data = d2l.TimeMachine(batch_size=1024, num_steps=32)
```

Next, we construct the concise recurrent cell `d2l.RNN` and language model
`d2l.RNNLM` with $d = 512$, $h = 128$, dropout, and learning rate `lr=4`.

<a id="decoding-a-model-to-decode-from-2" name="decoding-a-model-to-decode-from-2"></a>

```python
rnn = d2l.RNN(num_inputs=512, num_hiddens=128)
model = d2l.RNNLM(rnn, vocab_size=len(data.vocab), lr=4, dropout=0.5,
                  emb_dropout=0.1)
```

Training `model` for 10 epochs with gradient clipping at `gradient_clip_val=1`
reproduces a validation perplexity near 60 on *The Time Machine*.

<a id="decoding-a-model-to-decode-from-3" name="decoding-a-model-to-decode-from-3"></a>

```python
trainer = d2l.Trainer(max_epochs=10, gradient_clip_val=1, num_gpus=1)
trainer.fit(model, data)
print(f'validation perplexity {math.exp(trainer.history["val_loss"][-1]):.1f}')
```

Every decoding algorithm in this section accesses the language model through a
single model-agnostic interface `step_fn(ids)` that takes the prefix token ids
so far and returns a 1-D NumPy vector of next-token logits. Returning plain
NumPy arrays lets us write every decoder once across all four frameworks, and
omitting any explicit hidden state is deliberate: any autoregressive model,
recurrent or Transformer, fits this exact signature.

<a id="decoding-a-model-to-decode-from-4" name="decoding-a-model-to-decode-from-4"></a>

```python
model.eval()  # Dropout off

def seq_logits(ids):  # Token ids in, NumPy logits at every position out
    with torch.inference_mode():
        logits = model(d2l.tensor([ids], device=d2l.try_gpu()))
    return d2l.numpy(logits)[0]

def step_fn(ids):  # Token ids in, NumPy logits for the next token out
    return seq_logits(ids)[-1]
```

The trade-off is efficiency: each call re-evaluates the network across the
*entire* prefix just to extract one vector of logits. For an RNN, that extra
work is avoidable, and we return to its computational cost at the end of the
section.

### Greedy Decoding <a id="greedy-decoding" name="greedy-decoding"></a>

The simplest possible decoder commits at every step to the single token with
highest conditional probability:

$$x\_t = \mathop{\mathrm{argmax}}\_{x \in \mathcal{V}} P(x \mid x\_{\lt t}).$$

Score the prefix, pick the argmax, append it, and repeat. Greedy decoding
requires just one model evaluation per generated token and is completely
deterministic—the same prefix always yields the exact same continuation. The
helper `show` below decodes token ids into a quoted string, displaying line
breaks as `\n` and replacing any unprintable bytes with `U+FFFD`.

<a id="decoding-greedy-decoding" name="decoding-greedy-decoding"></a>

```python
def show(ids):  # Decoded text as a literal; control characters -> U+FFFD
    text = data.tokenizer.decode(ids)
    return repr(''.join(c if c.isprintable() or c == '\n' else '\ufffd'
                        for c in text))

def decode_greedy(text, num_tokens=50):
    ids = data.tokenizer.encode(text)
    for _ in range(num_tokens):
        ids.append(int(step_fn(ids).argmax()))
    return ids

for text in ('The Time Traveller', 'It seemed to me that'):
    d2l.print_wrapped(show(decode_greedy(text)))
```

Just as in [An RNN Language Model from Scratch](#sec_rnn-scratch), both continuations quickly collapse into
repetitive loops. Two structural weaknesses are built into greedy decoding.
The first is *myopia*: stringing together locally optimal choices does not
necessarily yield the globally optimal sequence. Suppose the model assigns
first-token probabilities $P(A) = 0.5$ and $P(B) = 0.4$, followed by an
uncertain second step after $A$ (top continuation probability $0.3$) but a
highly confident step after $B$ (top probability $0.9$). Greedy decoding
immediately commits to $A$ and finishes with joint probability
$0.5 \times 0.3 = 0.15$, missing the far more probable sequence beginning with
$B$ at $0.4 \times 0.9 = 0.36$ (Figure: The myopia of greedy decoding on a two-step example).

![The myopia of greedy decoding on a two-step example. Greedy decoding takes the more probable first token $A$ and ends with the sequence $AC$ at joint probability $0.5 \times 0.3 = 0.15$. The path through $B$, which it never explores, reaches $0.4 \times 0.9 = 0.36$.](img/mdl-rnn-greedy-myopia.svg)

<a id="fig_greedy-myopia" name="fig_greedy-myopia"></a>

The second weakness is repetition itself. Because greedy decoding feeds its
own deterministic argmax back into the recurrence at every step, the next
hidden state is a deterministic function of the current state; once the
trajectory falls into an attracting cycle, there is no randomness to knock it
out. Nor is this merely a quirk of our small RNN:
Holtzman et al. (2020) demonstrated the exact same *neural text
degeneration* in language models a thousand times larger, showing that
likelihood maximization on open-ended text consistently yields repetitive,
bland prose noticeably unlike human writing.

### Beam Search <a id="sec_beam-search" name="sec_beam-search"></a>

Whereas greedy decoding commits immediately to a single path and exhaustive
search retains every possible path, *beam search* strikes a controlled middle
ground parameterized by a single hyperparameter—the *beam width* $w$. At every
step, beam search keeps the $w$ highest-scoring prefixes alive. Starting from
the $w$ most probable first tokens, each subsequent step expands every
surviving prefix across the vocabulary, scores all $w \cdot |\mathcal{V}|$
candidate extensions by their cumulative log-probability, and prunes back down
to the top $w$ sequences. Setting $w = 1$ recovers greedy decoding, while
letting $w$ grow large enough that no candidate is ever pruned recovers
exhaustive search.

![Beam search with beam width 2 over a five-token vocabulary. At every step each surviving prefix is expanded over the whole vocabulary and only the two highest-scoring prefixes are kept; the survivors here are $A$ and $C$, then $AB$ and $CE$, then $ABD$ and $CED$.](img/mdl-rnn-beam-tree.svg)

<a id="fig_beam-search" name="fig_beam-search"></a>

Figure: Beam search with beam width 2 over a five-token vocabulary illustrates beam search with $w = 2$ over a
five-token vocabulary $\mathcal{V} = \\{A, B, C, D, E\\}$ across three steps
(suppressing the shared prompt from the notation). Suppose $A$ and $C$ are the
two most probable first tokens. At step 2, we score all ten extensions
$x' \in \mathcal{V}$,

$$
\begin{aligned}
P(A, x') &= P(A)\\, P(x' \mid A),\\
P(C, x') &= P(C)\\, P(x' \mid C),
\end{aligned}
$$

and retain the top two, say $AB$ and $CE$, repeating the same expansion at step
3 to keep $ABD$ and $CED$. Rather than scoring all $5^3 = 125$ sequences, beam
search evaluates only $5 + 10 + 10 = 25$. In general, generating $T$ tokens
costs $O(w |\mathcal{V}| T)$—just $w$ times the cost of greedy decoding and
exponentially less than exhaustive search.

When sequences are allowed to terminate early by emitting an end-of-sequence
token, comparing candidates of different lengths requires a length correction.
Because every token log-probability is non-positive, raw cumulative
log-probability monotonically decreases as a sequence grows, unfairly favoring
short hypotheses. The standard remedy is *length normalization*
(Wu et al., 2016), scoring a candidate that adds $T$ tokens to
a prefix of length $t\_0$ by

$$\frac{1}{T^\beta} \sum\_{t=t\_0+1}^{t\_0+T} \log P(x\_t \mid x\_{\lt t}),$$

<p align="right">(8.6.1)</p>

<a id="eq_beam-search-score" name="eq_beam-search-score"></a>

where the exponent $\beta$ (typically around $0.75$) interpolates between
unnormalized log-probability ($\beta = 0$) and per-token average
log-probability ($\beta = 1$); in the code below, we name this argument
`alpha` following Wu et al. (2016).

The `beam_search` implementation below carries completed hypotheses (those
ending in `eos_id`) forward untouched while expanding only active beams. Note
one clean optimization: because the overall top $w$ candidates can include at
most $w$ extensions of any single prefix, we only need to take the top $w$
next tokens from each active beam rather than sorting all $|\mathcal{V}|$
extensions.

<a id="decoding-beam-search-1" name="decoding-beam-search-1"></a>

```python
def beam_search(step_fn, prefix, num_tokens, beam_size=4,  #@save
                alpha=0.75, eos_id=None):
    """Length-normalized beam search (score = log P / len^alpha).
    Returns candidates sorted best-first; [0][1] is the argmax sequence."""
    def log_softmax(logits):
        logits = [float(l) for l in logits]
        m = max(logits)
        lse = m + math.log(sum(math.exp(l - m) for l in logits))
        return [l - lse for l in logits]
    score = lambda logp, ids: logp / max(1, len(ids) - len(prefix))**alpha
    beams = [(0.0, list(prefix), False)]  # (log-prob, sequence, finished)
    for _ in range(num_tokens):
        if all(done for _, _, done in beams):
            break
        candidates = [b for b in beams if b[2]]  # Finished pass through
        for logp, ids, _ in (b for b in beams if not b[2]):
            logprobs = log_softmax(step_fn(ids))
            best = sorted(range(len(logprobs)),
                          key=lambda i: -logprobs[i])[:beam_size]
            candidates += [(logp + logprobs[i], ids + [i], i == eos_id)
                           for i in best]
        beams = sorted(candidates, key=lambda b: score(b[0], b[1]),
                       reverse=True)[:beam_size]
    return sorted([(score(logp, ids), ids) for logp, ids, _ in beams],
                  reverse=True)
```

Let us decode the same two prompts with $w = 1$ (reproducing greedy decoding)
and $w = 4$, printing the length-normalized score [Eq. 8.6.1](#eq_beam-search-score)
of the top hypothesis. Since our corpus has no end-of-sequence token, all
candidates reach length 30 and the constant denominator
$30^{0.75} \approx 12.8$ leaves their relative ranking unchanged.

<a id="decoding-beam-search-2" name="decoding-beam-search-2"></a>

```python
for text in ('The Time Traveller', 'It seemed to me that'):
    prefix = data.tokenizer.encode(text)
    for w in (1, 4):
        score, ids = beam_search(step_fn, prefix, 30, beam_size=w)[0]
        d2l.print_wrapped(f'w={w}, score {score:.2f}: {show(ids)}')
```

Expanding the beam generally discovers higher-probability continuations than
greedy decoding—though not with certainty, since approximate pruning can still
discard a prefix that would have paid off later. Yet higher probability does
not automatically equate to *better* prose: on open-ended generation, beam
search in large language models produces text markedly more repetitive than
human writing (Holtzman et al., 2020), a contrast we quantify shortly.
By contrast, on tightly constrained tasks such as speech recognition and
machine translation, beam search with a modest width (typically 4 to 10)
remains the standard decoder
(Sutskever et al., 2014; Wu et al., 2016).

### Sampling <a id="sampling" name="sampling"></a>

If our model has learned a reasonable distribution over continuations, the
most natural alternative to maximization is direct *ancestral sampling*: draw
$x\_t \sim P(x\_t \mid x\_{\lt t})$, append it, and repeat. Sampling restores the
rich variety that maximization suppresses, but raw sampling runs straight into
a tail problem. Because the softmax assigns nonzero probability to every entry
in the vocabulary (a thousand tokens here, and over a hundred thousand in
modern LLMs), the tiny probabilities across thousands of implausible tokens add
up to a substantial collective mass at every step. Consequently, pure sampling
regularly draws a wildly implausible token, and feeding that token back in as
context can derail the rest of the passage—the exact rollout error compounding
discussed in [Section 8.1](#sec_sequence). Holtzman et al. (2020) termed
this the *unreliable tail*: a language model's probabilities are well
calibrated near the head of the distribution, yet noisy far down the tail. The
practical remedy is to reshape or truncate the distribution before sampling,
and four widely used controls accomplish this in distinct ways.

**Temperature scaling** divides every logit $o\_x$ by a positive scalar
$\tau \gt  0$ prior to the softmax:

$$P\_\tau(x \mid x\_{\lt t}) = \frac{\exp(o\_x / \tau)}{\sum\_{x' \in \mathcal{V}} \exp(o\_{x'} / \tau)} \propto P(x \mid x\_{\lt t})^{1/\tau}.$$

<p align="right">(8.6.2)</p>

<a id="eq_temperature" name="eq_temperature"></a>

Lowering $\tau$ below 1 sharpens the distribution (converging to greedy
decoding as $\tau \to 0$), whereas raising $\tau$ above 1 flattens it toward
uniform. Because temperature rescales the entire distribution uniformly,
however, it is a blunt instrument: cooling the softmax enough to suppress the
unreliable tail simultaneously collapses legitimate diversity among plausible
head tokens.

**Top-$k$ sampling** truncates by rank, keeping only the $k$ most probable
tokens, renormalizing, and sampling
(Fan et al., 2018; Radford et al., 2019). **Top-$p$** (or
*nucleus*) sampling truncates by cumulative probability mass instead,
retaining the smallest head of tokens whose probabilities sum to at least $p$
(commonly $p = 0.9$) (Holtzman et al., 2020). This distinction
matters because the model's entropy fluctuates dramatically from token to
token: when the next word is nearly certain, a fixed $k = 20$ lets in nineteen
poor candidates, whereas when dozens of words are equally natural, $k = 20$
may clip genuine variety. Top-$p$ adapts dynamically, shrinking its candidate
set on peaked distributions and widening it on flat ones, though it can still
behave overly greedily when a single top token exceeds $p$ (e.g., probability
$0.95$ under $p = 0.9$, excluding a solid runner-up).

**Min-$p$ sampling** sets the threshold relative to the model's top
probability (Nguyen et al., 2025), retaining every token whose
probability is at least $p\_{\min}$ times that of the single most likely token
(for instance, $p\_{\min} = 0.05$). When the model is confident, the cutoff
rises automatically and admits only strong contenders; when the model is
uncertain, the cutoff lowers to allow broader exploration.
Nguyen et al. (2025) show that this relative threshold degrades
far more gracefully than top-$p$ at elevated temperatures, where an absolute
mass threshold sweeps in much of the flattened tail.

#### A Unified Sampler <a id="a-unified-sampler" name="a-unified-sampler"></a>

Because temperature, top-$k$, top-$p$, and min-$p$ all operate on the exact
same next-token distribution, a single compact function handles every
combination. Below, `sample_next` returns the greedy argmax when
`temperature == 0`, and otherwise forms $P\_\tau$ via [Eq. 8.6.2](#eq_temperature),
sorts tokens in descending probability order, computes how many leading tokens
each active cutoff permits, keeps the tightest bound, renormalizes, and draws
one token using a NumPy random generator `rng`.

<a id="decoding-a-unified-sampler-1" name="decoding-a-unified-sampler-1"></a>

```python
def sample_next(logits, temperature=1.0, k=None, p=None, min_p=None,
                rng=None):
    """Draw a token id from 1-D NumPy logits; temperature 0 is greedy.
    Top-k, top-p, and min-p truncate the temperature-scaled distribution."""
    logits = np.asarray(logits, dtype=np.float64)
    if temperature == 0:
        return int(logits.argmax())
    probs = np.exp((logits - logits.max()) / temperature)
    order = np.argsort(-probs)               # token ids, most probable first
    probs = probs[order] / probs.sum()
    keep = len(probs)
    if k is not None:                        # top-k: a fixed count
        keep = min(keep, k)
    if p is not None:                        # top-p: smallest head of mass p
        keep = min(keep, int(np.searchsorted(probs.cumsum(), p)) + 1)
    if min_p is not None:                    # min-p: a fraction of the top
        keep = min(keep, int((probs >= min_p * probs[0]).sum()))
    rng = np.random.default_rng() if rng is None else rng
    return int(order[rng.choice(keep, p=probs[:keep] / probs[:keep].sum())])
```

The wrapper `generate` packages the autoregressive decoding loop: call
`step_fn`, draw the next token with `sample_next` (forwarding any strategy
keyword arguments), append it, and terminate early if `eos_id` is emitted.
Because open-ended prose from *The Time Machine* has no end-of-sequence token,
our examples generate a fixed number of tokens.

<a id="decoding-a-unified-sampler-2" name="decoding-a-unified-sampler-2"></a>

```python
def generate(step_fn, prefix, num_tokens, eos_id=None, **strategy):
    """Extend prefix by up to num_tokens ids, each chosen by sample_next
    from step_fn(ids), the next-token logits; stop early at eos_id."""
    ids = list(prefix)
    for _ in range(num_tokens):
        ids.append(sample_next(step_fn(ids), **strategy))
        if eos_id is not None and ids[-1] == eos_id:
            break
    return ids
```

A five-token toy distribution with probabilities $0.45, 0.25, 0.15, 0.10$, and
$0.05$ lets us verify each cutoff directly: top-$k$ with $k = 2$ retains only
tokens 0 and 1; top-$p$ with $p = 0.8$ retains tokens 0, 1, and 2 (whose
cumulative mass reaches $0.85$); and min-$p$ with $p\_{\min} = 0.5$ retains
tokens with probability at least $0.5 \times 0.45 = 0.225$, again tokens 0
and 1. Drawing 1,000 samples under each rule confirms the exact support.

<a id="decoding-a-unified-sampler-3" name="decoding-a-unified-sampler-3"></a>

```python
logits = np.log([0.45, 0.25, 0.15, 0.10, 0.05])
print('greedy:', sample_next(logits, temperature=0))
for cutoff in (dict(k=2), dict(p=0.8), dict(min_p=0.5)):
    drawn = {sample_next(logits, **cutoff) for _ in range(1000)}
    print(cutoff, 'tokens drawn:', sorted(drawn))
```

As expected, each rule samples strictly from its surviving support: tokens 0
and 1 for top-$k$ and min-$p$, and tokens 0 through 2 for top-$p$.

#### Cutoffs on a Trained Model <a id="cutoffs-on-a-trained-model" name="cutoffs-on-a-trained-model"></a>

To see how these three rules behave on a real language model, let us plot our
RNN's sorted next-token distribution following `"The Time Traveller"` on
log–log axes. Viewed this way, each truncation rule has a clean geometric
interpretation: top-$k$ draws a fixed vertical line at rank $k$ regardless of
the curve's shape; top-$p$ draws a vertical line at whichever rank accumulates
probability mass $p$; and min-$p$ draws a *horizontal* line at $p\_{\min}$
times the top probability, rising and falling with the model's confidence.
Everything to the right of a vertical cutoff, or beneath the horizontal cutoff,
is pruned away.

<a id="decoding-one-distribution-three-cutoffs-1" name="decoding-one-distribution-three-cutoffs-1"></a>

```python
def next_probs(text):  # Next-token probabilities after text, sorted
    logits = step_fn(data.tokenizer.encode(text))
    probs = np.exp(logits - logits.max())
    return np.sort(probs / probs.sum())[::-1]

def cutoffs(probs, p=0.9, min_p=0.05):  # Tokens kept by top-p and min-p
    return (int(np.searchsorted(probs.cumsum(), p)) + 1,
            int((probs >= min_p * probs[0]).sum()))

probs = next_probs('The Time Traveller')
n_p, n_m = cutoffs(probs)
lo, hi = probs[-1], probs[0]
d2l.plot([np.arange(1, len(probs) + 1), [20, 20], [n_p, n_p],
          [1, len(probs)]], [probs, [lo, hi], [lo, hi], [0.05 * hi] * 2],
         xlabel='token rank', ylabel='probability', xscale='log',
         yscale='log', figsize=(5.5, 3),
         legend=['model', 'top-k, k=20', f'top-p=0.9: keep {n_p}',
                 f'min-p=0.05: keep {n_m}'])
```

On log–log axes, the sorted probabilities fall steadily from between $0.1$ and
$0.25$ at rank 1 down to about $10^{-3}$ near rank 100 before plunging more steeply
across the remaining hundreds of tokens—the vast low-probability tail that
truncation removes. To observe how adaptively each rule responds to model
confidence, we compare `"The Time Traveller"` against the shorter prefix
`"The Time"`, which is followed by `" Traveller"` in 11 of its 13 occurrences
in the novella and therefore yields a sharply peaked distribution.

<a id="decoding-one-distribution-three-cutoffs-2" name="decoding-one-distribution-three-cutoffs-2"></a>

```python
for text in ('The Time Traveller', 'The Time'):
    probs = next_probs(text)
    n_p, n_m = cutoffs(probs)
    print(f'{text!r}: top probability {probs[0]:.2f}; kept: top-k 20, '
          f'top-p {n_p}, min-p {n_m}')
```

While top-$k$ rigidly retains 20 tokens regardless of context, both adaptive
rules contract sharply once the model is confident: after `"The Time"`, where
the top token dominates, both prune aggressively, with min-$p$ retaining only
a handful of candidates. When the model is uncertain after `"The Time
Traveller"`, however, the two diverge: top-$p$ must reach deep into the tail
to accumulate 90% of the mass—admitting well over a hundred tokens, most
individually below 1%—whereas min-$p$ anchors solely on the leading candidate,
retaining at most a few dozen tokens within a factor of twenty of the top
probability.

#### Strategies Compared on One Prefix <a id="strategies-compared-on-one-prefix" name="strategies-compared-on-one-prefix"></a>

Let us inspect the actual continuations produced by each strategy, starting
with pure temperature scaling at $\tau = 0.5$, $1.0$, and $2.0$.

<a id="decoding-the-same-prefix-under-every-strategy-1" name="decoding-the-same-prefix-under-every-strategy-1"></a>

```python
prefix = data.tokenizer.encode('The Time Traveller')
for tau in (0.5, 1.0, 2.0):
    out = generate(step_fn, prefix, 50, temperature=tau)
    d2l.print_wrapped(f'tau={tau}: {show(out)}')
```

At $\tau = 0.5$, the sampler stays conservatively close to high-probability
tokens; at $\tau = 1.0$, outputs become noticeably more varied and occasionally
slip into garbled words; and at $\tau = 2.0$, flattening the distribution lets
tail tokens overwhelm the stream, breaking out of English and even emitting
byte sequences that fail to form valid UTF-8 characters. Next, we compare our
main decoding strategies head to head on the same prompt at their standard
settings.

<a id="decoding-the-same-prefix-under-every-strategy-2" name="decoding-the-same-prefix-under-every-strategy-2"></a>

```python
strategies = {'greedy': dict(temperature=0), 'tau=1': dict(),
              'top-k=20': dict(k=20), 'top-p=0.9': dict(p=0.9),
              'min-p=0.05': dict(min_p=0.05)}
for name, strategy in strategies.items():
    out = generate(step_fn, prefix, 50, **strategy)
    d2l.print_wrapped(f'{name:>10}: {show(out)}')
```

Naturally, a small single-layer RNN trained on one novella cannot produce
flawless prose under any decoder, and a single sample per rule is noisy
evidence. Even so, the qualitative contrast is unmistakable: greedy decoding
is deterministic and falls into a repeating cycle, whereas every sampler
produces fresh, non-looping text on every call. In practice, combining a
moderate temperature with top-$p$ or min-$p$ truncation balances fluency and
diversity well and serves as the default for open-ended generation.

### Evaluation and Cost <a id="evaluation-and-cost" name="evaluation-and-cost"></a>

#### The Quality of Generated Text <a id="subsec_evaluating-generated-text" name="subsec_evaluating-generated-text"></a>

Beyond eyeballing individual passages, how can we compare decoding strategies
systematically? Perplexity cannot answer this question: perplexity evaluates
the *model* on held-out human text, not a particular decoding rule, and
scoring generated samples by their own model likelihood would tautologically
crown maximization the winner even though sampling deliberately trades peak
likelihood for diversity.

Automated diagnostics can nonetheless pinpoint specific failure modes. To
quantify repetition, we use *distinct-3*—the ratio of unique 3-grams to total
3-grams in a generated continuation, equal to 1 when no three-token span ever
repeats and approaching 0 when text locks into a cycle. Below, we generate
100-token continuations from 20 random six-token validation prefixes under
greedy decoding, beam search ($w = 4$), and each sampler, reporting both mean
per-token log-probability under the model and mean distinct-3.

<a id="decoding-evaluating-generated-text" name="decoding-evaluating-generated-text"></a>

```python
def log_prob(ids, start):  # Mean log-probability of ids[start:] in one pass
    logits = seq_logits(ids[:-1])[start - 1:]
    lse = logits.max(1) + np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1))
    return float(np.mean(logits[np.arange(len(logits)), ids[start:]] - lse))

def distinct(ids, n=3):  # Fraction of distinct n-grams in ids
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / len(grams)

val = d2l.numpy(data.X[data.num_train:data.num_train + data.num_val])
rows = np.random.default_rng().choice(len(val), 20, replace=False)
prefixes = [[int(i) for i in val[r, :6]] for r in rows]
decoders = {
    'greedy': lambda pre: generate(step_fn, pre, 100, temperature=0),
    'beam, w=4': lambda pre: beam_search(step_fn, pre, 100, beam_size=4)[0][1],
    'tau=1': lambda pre: generate(step_fn, pre, 100),
    'top-k=20': lambda pre: generate(step_fn, pre, 100, k=20),
    'top-p=0.9': lambda pre: generate(step_fn, pre, 100, p=0.9),
    'min-p=0.05': lambda pre: generate(step_fn, pre, 100, min_p=0.05)}
for name, decode in decoders.items():
    outs = [decode(pre) for pre in prefixes]
    print(f'{name:>10}: log-prob per token '
          f'{np.mean([log_prob(o, 6) for o in outs]):.2f}, distinct-3 '
          f'{np.mean([distinct(o[6:]) for o in outs]):.2f}')
```

The two metrics pull cleanly in opposite directions. Both maximization
strategies achieve markedly higher per-token log-probability than any sampler
(with beam search typically edging out greedy decoding), yet their distinct-3
scores plunge because they repeat most of their 3-grams. All four samplers
achieve distinct-3 near 1, reproducing on a miniature scale the exact
likelihood-versus-diversity trade-off documented by
Holtzman et al. (2020).

Within the sampling family, diversity is nearly saturated across all four
rules, while per-token log-probability cleanly separates them. Pure ancestral
sampling ($\tau = 1$) incurs the lowest average log-probability (around $-4$
nats per token), whereas all three truncated samplers raise likelihood
substantially without sacrificing distinct-3. Consistent with our earlier
cutoff counts, top-$p$ ($0.9$) sits closest to pure sampling because it
retains the broadest support, while top-$k$ ($20$) and min-$p$ ($0.05$) prune
more aggressively and boost per-token log-probability by roughly a full
nat—demonstrating directly that tail truncation works as intended.

Automatic metrics like distinct-3 are valuable for catching concrete failure
modes, yet they cannot measure coherence, factuality, or style. Ultimately,
open-ended text generation is judged by human readers (or calibrated proxy
evaluators), while constrained tasks with ground-truth references such as
translation can be measured against reference outputs. In short, perplexity
guides *model* selection, whereas human preference—or task-specific
benchmarks—guides *decoder* selection.

#### The Cost of Generation <a id="subsec_cost-of-generation" name="subsec_cost-of-generation"></a>

Because we kept `step_fn` stateless so that it could wrap any autoregressive
model, every newly generated token re-runs the RNN over the *entire* prefix,
making a $T$-token continuation cost $O(T^2)$ cell updates. Autoregressive
generation is also inherently *sequential*: unlike teacher-forced training,
where all positions are known up front, token $t + 1$ cannot be scored until
token $t$ has been chosen. While that sequential dependency is fundamental,
the quadratic recomputation is completely unnecessary for an RNN: because the
hidden state already summarizes the prefix, carrying that state forward from
step to step (as `predict` did in [An RNN Language Model from Scratch](#sec_rnn-scratch)) brings the cost
down to exactly one cell update per token, independent of sequence length.
Models without a recurrent state avoid the same recomputation by caching what
they computed for each past token, at a memory cost that grows with the
length of the prefix ([Chapter 10](16_chapter_attention.md#chap_attention)).

Constant compute and constant memory per generated token are the defining
efficiency advantages of recurrent language models. Yet that same fixed-size
state is also our model's bottleneck, forcing everything remembered from the
prefix through just 128 floating-point numbers
([Constant Memory per Step](#subsec_rnn-constant-memory)). No decoding trick can coax nuance out
of a model whose next-token distributions fail to capture long-range
structure—though because our decoders treat the model purely as a black box,
every algorithm developed here transfers unchanged to far stronger models.

With this, Part *Basics* draws to a close—and it closes right on a sharp
architectural boundary. Our RNN predicts text one token at a time at constant
cost, yet it effectively uses only the last two or three tokens of history
([An RNN Language Model from Scratch](#sec_rnn-scratch)), and with gradients that vanish within a handful
of steps ([Section 8.5](#sec_bptt)) it has little chance of learning to use many
more. Two paths lead forward from here.
The first retains a fixed-size state while redesigning the recurrence so that
gradients survive across long horizons ([Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn)). The second
abandons fixed-size compression altogether, retaining representations of every
past token and attending directly across them at a cost that grows with
sequence length—the *attention* mechanism ([Chapter 10](16_chapter_attention.md#chap_attention)) at the
heart of modern large language models. Whichever architecture lies underneath,
the subword tokenizers, bits-per-byte evaluation, and decoding algorithms of
this chapter carry directly over.

### Summary <a id="summary-6" name="summary-6"></a>

Decoding converts a language model's next-token distributions into concrete
token sequences. Maximization methods seek high-probability outputs: greedy
decoding commits locally at each step and suffers from both myopia and
repetitive loops, while beam search tracks the top $w$ hypotheses at $w$ times
the cost (using length normalization when candidates can terminate early) and
excels on constrained tasks with narrow output spaces. For open-ended
generation, sampling preserves natural diversity, while temperature scaling
([Eq. 8.6.2](#eq_temperature)) and tail truncation via top-$k$, top-$p$, or min-$p$
prevent low-probability tail tokens from derailing the rollout—producing text
that matches pure sampling in distinct-3 diversity while remaining
substantially more probable. Finally, perplexity evaluates models rather than
decoders, and carrying a recurrent hidden state avoids the $O(T^2)$
recomputation of naive stateless decoding.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. **Beam search properties.**
    1. Take beam width 2, the five-token vocabulary of
       Figure: Beam search with beam width 2 over a five-token vocabulary, and three steps. Assign conditional
       probabilities for which beam search does not return the most
       probable three-token sequence, and compute the probabilities of
       both sequences. What does your construction imply about how beam
       search can miss the most probable sequence?
    1. What is the smallest beam width that guarantees that beam search
       over $T$ steps returns the most probable of all
       $|\mathcal{V}|^T$ sequences, whatever the model?
    1. Let $w \leq |\mathcal{V}|$, and assume that no end-of-sequence
       token occurs. Count the calls to `step_fn` that `beam_search`
       makes over $T$ steps. Count also the calls that exhaustive search
       makes when it evaluates every prefix once. Evaluate both counts
       for $|\mathcal{V}| = 1{,}027$, $T = 50$, and $w = 4$.

1. [code] **Length normalization.** Run `beam_search` with $w = 4$ for up
   to 40 tokens after `'The Time Traveller'` and `'It seemed to me that'`.
   Pass the id of the newline character, `data.tokenizer.encode('\n')[0]`,
   as `eos_id`, and vary $\beta$ (the argument `alpha`) over
   $\\{0, 0.75, 1.5\\}$. Compare the lengths and the total log-probabilities
   of the winning candidates, and explain the trend using [Eq. 8.6.1](#eq_beam-search-score).

1. **Truncation under temperature.** `sample_next` applies every
   cutoff to the temperature-scaled distribution $P\_\tau$
   of [Eq. 8.6.2](#eq_temperature). Write the min-$p$ condition
   $P\_\tau(x \mid x\_{\lt t}) \geq p\_{\min} \max\_{x'} P\_\tau(x' \mid x\_{\lt t})$ as
   a condition on the untempered probabilities. For the five-token
   distribution 0.45, 0.25, 0.15, 0.10, 0.05, compute the sets that
   top-$k$ with $k = 2$, top-$p$ with $p = 0.85$, and min-$p$ with
   $p\_{\min} = 0.5$ keep at $\tau = 2$. Which of the three rules keeps the
   same set at every temperature?

1. [code] **Top-$p$ versus min-$p$.** ● At $\tau = 1.5$, sweep $p$ for
   top-$p$ and $p\_{\min}$ for min-$p$ over a grid of values. For each
   setting, generate 50-token continuations of five prefixes of your
   choice and record two averages over the generated tokens: the number
   of tokens the rule keeps, and the log-probability of the drawn token
   under the untempered model. Plot the second average against the
   first, one curve per rule. Which rule draws more probable tokens at
   the same average number of kept tokens? Compare your finding with
   those of Nguyen et al. (2025).

1. [code] **Constant cost per token.** ● `step_fn` re-runs the network over
   the entire prefix for every generated token, so a $T$-token
   continuation costs $O(T^2)$ cell
   updates ([The Cost of Generation](#subsec_cost-of-generation)).
    1. Write a stateful replacement for `step_fn` that keeps the hidden
       state of `model.rnn` and consumes only the newest token, so that
       each call performs one cell update. Verify that `generate` produces
       the same greedy continuation with both versions.
    1. Time `generate` for 50, 200, and 800 tokens with both versions.
       Estimate from the ratios how each time grows with the number of
       tokens, and explain any departure from the quadratic and linear
       growth that the count of cell updates predicts.
    1. Why does the same replacement not carry over directly to
       `beam_search`, and what bookkeeping would make it work?

[Discussions](https://d2l.discourse.group/t/338)
