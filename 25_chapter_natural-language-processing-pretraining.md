# Natural Language Processing: Pretraining <a id="chap_nlp_pretrain" name="chap_nlp_pretrain"></a>

## Table of Contents

- [Word Embedding (word2vec)](#sec_word2vec)
  - [One-Hot Vectors Are a Bad Choice](#one-hot-vectors-are-a-bad-choice)
  - [Self-Supervised word2vec](#self-supervised-word2vec)
  - [The Skip-Gram Model](#subsec_skip-gram)
    - [Training](#training)
  - [The Continuous Bag of Words (CBOW) Model](#the-continuous-bag-of-words-cbow-model)
    - [Training](#training-2)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Approximate Training](#sec_approx_train)
  - [Negative Sampling](#subsec_negative-sampling)
  - [Hierarchical Softmax](#hierarchical-softmax)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [The Dataset for Pretraining Word Embeddings](#sec_word2vec_data)
  - [Reading the Dataset](#reading-the-dataset)
  - [Subsampling](#subsampling)
  - [Extracting Center Words and Context Words](#extracting-center-words-and-context-words)
  - [Negative Sampling](#negative-sampling)
  - [Loading Training Examples in Minibatches](#subsec_word2vec-minibatch-loading)
  - [Putting It All Together](#putting-it-all-together)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Pretraining word2vec](#sec_word2vec_pretraining)
  - [The Skip-Gram Model](#the-skip-gram-model)
    - [Embedding Layer](#embedding-layer)
    - [Defining the Forward Propagation](#defining-the-forward-propagation)
  - [Training](#training-3)
    - [Binary Cross-Entropy Loss](#binary-cross-entropy-loss)
    - [Initializing Model Parameters](#initializing-model-parameters)
    - [Defining the Training Loop](#defining-the-training-loop)
  - [Applying Word Embeddings](#subsec_apply-word-embed)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Word Embedding with Global Vectors (GloVe)](#sec_glove)
  - [Skip-Gram with Global Corpus Statistics](#subsec_skipgram-global)
  - [The GloVe Model](#the-glove-model)
  - [Interpreting GloVe from the Ratio of Co-occurrence Probabilities](#interpreting-glove-from-the-ratio-of-co-occurrence-probabilities)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Subword Embedding](#sec_fasttext)
  - [The fastText Model](#the-fasttext-model)
  - [Byte Pair Encoding](#subsec_Byte_Pair_Encoding)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Word Similarity and Analogy](#sec_synonyms)
  - [Loading Pretrained Word Vectors](#loading-pretrained-word-vectors)
  - [Applying Pretrained Word Vectors](#applying-pretrained-word-vectors)
    - [Word Similarity](#word-similarity)
    - [Word Analogy](#word-analogy)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Bidirectional Encoder Representations from Transformers (BERT)](#sec_bert)
  - [From Context-Independent to Context-Sensitive](#from-context-independent-to-context-sensitive)
  - [From Task-Specific to Task-Agnostic](#from-task-specific-to-task-agnostic)
  - [BERT: Combining the Best of Both Worlds](#bert-combining-the-best-of-both-worlds)
  - [Input Representation](#subsec_bert_input_rep)
  - [Pretraining Tasks](#subsec_bert_pretraining_tasks)
    - [Masked Language Modeling](#subsec_mlm)
    - [Next Sentence Prediction](#subsec_nsp)
  - [Putting It All Together](#putting-it-all-together-2)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [The Dataset for Pretraining BERT](#sec_bert-dataset)
  - [Defining Helper Functions for Pretraining Tasks](#defining-helper-functions-for-pretraining-tasks)
    - [Generating the Next Sentence Prediction Task](#generating-the-next-sentence-prediction-task)
    - [Generating the Masked Language Modeling Task](#subsec_prepare_mlm_data)
  - [Transforming Text into the Pretraining Dataset](#transforming-text-into-the-pretraining-dataset)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Pretraining BERT](#sec_bert-pretraining)
  - [Pretraining BERT](#pretraining-bert)
  - [Representing Text with BERT](#representing-text-with-bert)
  - [Summary](#summary-10)
  - [Exercises](#exercises-10)

Humans need to communicate.
Out of this basic need of the human condition, a vast amount of written text has been generated on an everyday basis.
Given rich text in social media, chat apps, emails, product reviews, news articles,  research papers, and books, it becomes vital to enable computers to understand them to offer assistance or make decisions based on human languages.

*Natural language processing* studies interactions between computers and humans using natural languages.
In practice, it is very common to use natural language processing techniques to process and analyze text (human natural language) data, such as language models in [Section 8.3](13_chapter_recurrent-neural-networks.md#sec_language-model) and machine translation models in [Section 12.2](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_seq2seq).

To understand text, we can begin by learning
its representations.
Leveraging the existing text sequences
from large corpora,
*self-supervised learning*
has been extensively
used to pretrain text representations,
such as by predicting some hidden part of the text
using some other part of their surrounding text.
In this way,
models learn through supervision
from *massive* text data
without *expensive* labeling efforts!

As we will see in this chapter,
when treating each word or subword as an individual token,
the representation of each token can be pretrained
using word2vec, GloVe, or subword embedding models
on large corpora.
After pretraining, representation of each token can be a vector,
however, it remains the same no matter what the context is.
For instance, the vector representation of "bank" is the same
in both
"go to the bank to deposit some money"
and
"go to the bank to sit down".
Thus, many more recent pretraining models adapt representation of the same token
to different contexts.
Among them is BERT, a much deeper self-supervised model based on the Transformer encoder.
In this chapter, we will focus on how to pretrain such representations for text,
as highlighted in Figure: Pretrained text representations can be fed to various deep learning….

![Pretrained text representations can be fed to various deep learning architectures for different downstream natural language processing applications. This chapter focuses on the upstream text representation pretraining.](img/nlp-map-pretrain.svg)

<a id="fig_nlp-map-pretrain" name="fig_nlp-map-pretrain"></a>

For sight of the big picture,
Figure: Pretrained text representations can be fed to various deep learning… shows that
the pretrained text representations can be fed to
a variety of deep learning architectures for different downstream natural language processing applications.
We will cover them in [Natural Language Processing: Applications](26_chapter_natural-language-processing-applications.md#chap_nlp_app).

## Word Embedding (word2vec) <a id="sec_word2vec" name="sec_word2vec"></a>

Natural language is a complex system used to express meanings.
In this system, words are the basic unit of the meaning.
As the name implies,
*word vectors* are vectors used to represent words,
and can also be considered as feature vectors or representations of words.
The technique of mapping words to real vectors
is called *word embedding*.
In recent years,
word embedding has gradually become
the basic knowledge of natural language processing.

### One-Hot Vectors Are a Bad Choice <a id="one-hot-vectors-are-a-bad-choice" name="one-hot-vectors-are-a-bad-choice"></a>

We used one-hot vectors to represent words in [An RNN Language Model from Scratch](13_chapter_recurrent-neural-networks.md#sec_rnn-scratch).
Suppose that the number of different words in the dictionary (the dictionary size) is $N$,
and each word corresponds to
a different integer (index) from $0$ to $N-1$.
To obtain the one-hot vector representation
for any word with index $i$,
we create a length-$N$ vector with all 0s
and set the element at position $i$ to 1.
In this way, each word is represented as a vector of length $N$, and it
can be used directly by neural networks.

Although one-hot word vectors are easy to construct,
they are usually not a good choice.
A main reason is that one-hot word vectors cannot accurately express the similarity between different words, such as the *cosine similarity* that we often use.
For vectors $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$, their cosine similarity is the cosine of the angle between them:

$$\frac{\mathbf{x}^\top \mathbf{y}}{\\|\mathbf{x}\\| \\|\mathbf{y}\\|} \in [-1, 1].$$

Since the cosine similarity between one-hot vectors of any two different words is 0,
one-hot vectors cannot encode similarities among words.

### Self-Supervised word2vec <a id="self-supervised-word2vec" name="self-supervised-word2vec"></a>

The [word2vec](https://code.google.com/archive/p/word2vec/) tool was proposed to address the above issue.
It maps each word to a fixed-length vector, and these vectors can better express the similarity and analogy relationship among different words.
The word2vec tool contains two models, namely *skip-gram* (Mikolov et al., 2013) and *continuous bag of words* (CBOW) (Mikolov et al., 2013).
For semantically meaningful representations,
their training relies on
conditional probabilities
that can be viewed as predicting
some words using some of their surrounding words
in corpora.
Since supervision comes from the data without labels,
both skip-gram and continuous bag of words
are self-supervised models.

In the following, we will introduce these two models and their training methods.

### The Skip-Gram Model <a id="subsec_skip-gram" name="subsec_skip-gram"></a>

The *skip-gram* model assumes that a word can be used to generate its surrounding words in a text sequence.
Take the text sequence "the", "man", "loves", "his", "son" as an example.
Let's choose "loves" as the *center word* and set the context window size to 2.
As shown in Figure: The skip-gram model considers the conditional probability of…,
given the center word "loves",
the skip-gram model considers
the conditional probability for generating the *context words*: "the", "man", "his", and "son",
which are no more than 2 words away from the center word:

$$P(\textrm{"the"},\textrm{"man"},\textrm{"his"},\textrm{"son"}\mid\textrm{"loves"}).$$

Assume that
the context words are independently generated
given the center word (i.e., conditional independence).
In this case, the above conditional probability
can be rewritten as

$$P(\textrm{"the"}\mid\textrm{"loves"})\cdot P(\textrm{"man"}\mid\textrm{"loves"})\cdot P(\textrm{"his"}\mid\textrm{"loves"})\cdot P(\textrm{"son"}\mid\textrm{"loves"}).$$

![The skip-gram model considers the conditional probability of generating the surrounding context words given a center word.](img/skip-gram.svg)

<a id="fig_skip_gram" name="fig_skip_gram"></a>

In the skip-gram model, each word
has two $d$-dimensional-vector representations
for calculating conditional probabilities.
More concretely,
for any word with index $i$ in the dictionary,
denote by $\mathbf{v}\_i\in\mathbb{R}^d$
and $\mathbf{u}\_i\in\mathbb{R}^d$
its two vectors
when used as a *center* word and a *context* word, respectively.
The conditional probability of generating any
context word $w\_o$ (with index $o$ in the dictionary) given the center word $w\_c$ (with index $c$ in the dictionary) can be modeled by
a softmax operation on vector dot products:

$$P(w\_o \mid w\_c) = \frac{\exp(\mathbf{u}\_o^\top \mathbf{v}\_c)}{ \sum\_{i \in \mathcal{V}} \exp(\mathbf{u}\_i^\top \mathbf{v}\_c)},$$

<p align="right">(1)</p>

<a id="eq_skip-gram-softmax" name="eq_skip-gram-softmax"></a>

where the vocabulary index set $\mathcal{V} = \\{0, 1, \ldots, |\mathcal{V}|-1\\}$.
Given a text sequence of length $T$, where the word at time step $t$ is denoted as $w^{(t)}$,
assume that
context words are independently generated
given any center word.
For context window size $m$,
the likelihood function of the skip-gram model
is the probability of generating all context words
given any center word:

$$ \prod\_{t=1}^{T} \prod\_{-m \leq j \leq m,\ j \neq 0} P(w^{(t+j)} \mid w^{(t)}),$$

where any time step that is less than $1$ or greater than $T$ can be omitted.

#### Training <a id="training" name="training"></a>

The skip-gram model parameters are the center word vector and context word vector for each word in the vocabulary.
In training, we learn the model parameters by maximizing the likelihood function (i.e., maximum likelihood estimation). This is equivalent to minimizing the following loss function:

$$ - \sum\_{t=1}^{T} \sum\_{-m \leq j \leq m,\ j \neq 0} \log P(w^{(t+j)} \mid w^{(t)}).$$

When using stochastic gradient descent to minimize the loss,
in each iteration
we can
randomly sample a shorter subsequence to calculate the (stochastic) gradient for this subsequence to update the model parameters.
To calculate this (stochastic) gradient,
we need to obtain
the gradients of
the log conditional probability with respect to the center word vector and the context word vector.
In general, according to [Eq. 1](#eq_skip-gram-softmax)
the log conditional probability
involving any pair of the center word $w\_c$ and
the context word $w\_o$ is

$$\log P(w\_o \mid w\_c) =\mathbf{u}\_o^\top \mathbf{v}\_c - \log\left(\sum\_{i \in \mathcal{V}} \exp(\mathbf{u}\_i^\top \mathbf{v}\_c)\right).$$

<p align="right">(2)</p>

<a id="eq_skip-gram-log" name="eq_skip-gram-log"></a>

Through differentiation, we can obtain its gradient
with respect to the center word vector $\mathbf{v}\_c$ as

$$\begin{aligned}\frac{\partial \log P(w\_o \mid w\_c)}{\partial \mathbf{v}\_c}&= \mathbf{u}\_o - \frac{\sum\_{j \in \mathcal{V}} \exp(\mathbf{u}\_j^\top \mathbf{v}\_c)\mathbf{u}\_j}{\sum\_{i \in \mathcal{V}} \exp(\mathbf{u}\_i^\top \mathbf{v}\_c)}\\\\&= \mathbf{u}\_o - \sum\_{j \in \mathcal{V}} \left(\frac{\exp(\mathbf{u}\_j^\top \mathbf{v}\_c)}{ \sum\_{i \in \mathcal{V}} \exp(\mathbf{u}\_i^\top \mathbf{v}\_c)}\right) \mathbf{u}\_j\\\\&= \mathbf{u}\_o - \sum\_{j \in \mathcal{V}} P(w\_j \mid w\_c) \mathbf{u}\_j.\end{aligned}$$

<p align="right">(3)</p>

<a id="eq_skip-gram-grad" name="eq_skip-gram-grad"></a>

Note that the calculation in [Eq. 3](#eq_skip-gram-grad) requires the conditional probabilities of all words in the dictionary with $w\_c$ as the center word.
The gradients for the other word vectors can be obtained in the same way.

After training, for any word with index $i$ in the dictionary, we obtain both word vectors
$\mathbf{v}\_i$ (as the center word) and $\mathbf{u}\_i$ (as the context word).
In natural language processing applications, the center word vectors of the skip-gram model are typically
used as the word representations.

### The Continuous Bag of Words (CBOW) Model <a id="the-continuous-bag-of-words-cbow-model" name="the-continuous-bag-of-words-cbow-model"></a>

The *continuous bag of words* (CBOW) model is similar to the skip-gram model.
The major difference
from the skip-gram model is that
the continuous bag of words model
assumes that a center word is generated
based on its surrounding context words in the text sequence.
For example,
in the same text sequence "the", "man", "loves", "his", and "son", with "loves" as the center word and the context window size being 2,
the continuous bag of words model
considers
the conditional probability of generating the center word "loves" based on the context words "the", "man", "his" and "son" (as shown in Figure: The continuous bag of words model considers the conditional…), which is

$$P(\textrm{"loves"}\mid\textrm{"the"},\textrm{"man"},\textrm{"his"},\textrm{"son"}).$$

![The continuous bag of words model considers the conditional probability of generating the center word given its surrounding context words.](img/cbow.svg)

<a id="fig_cbow" name="fig_cbow"></a>

Since there are multiple context words
in the continuous bag of words model,
these context word vectors are averaged
in the calculation of the conditional probability.
Specifically,
for any word with index $i$ in the dictionary,
denote by $\mathbf{v}\_i\in\mathbb{R}^d$
and $\mathbf{u}\_i\in\mathbb{R}^d$
its two vectors
when used as a *context* word and a *center* word
(meanings are switched in the skip-gram model), respectively.
The conditional probability of generating any
center word $w\_c$ (with index $c$ in the dictionary) given its surrounding context words $w\_{o\_1}, \ldots, w\_{o\_{2m}}$ (with index $o\_1, \ldots, o\_{2m}$ in the dictionary) can be modeled by

$$P(w\_c \mid w\_{o\_1}, \ldots, w\_{o\_{2m}}) = \frac{\exp\left(\frac{1}{2m}\mathbf{u}\_c^\top (\mathbf{v}\_{o\_1} + \ldots + \mathbf{v}\_{o\_{2m}}) \right)}{ \sum\_{i \in \mathcal{V}} \exp\left(\frac{1}{2m}\mathbf{u}\_i^\top (\mathbf{v}\_{o\_1} + \ldots + \mathbf{v}\_{o\_{2m}}) \right)}.$$

<p align="right">(4)</p>

<a id="eq_cbow-full" name="eq_cbow-full"></a>

For brevity, let $\mathcal{W}\_o= \\{w\_{o\_1}, \ldots, w\_{o\_{2m}}\\}$ and $\bar{\mathbf{v}}\_o = \left(\mathbf{v}\_{o\_1} + \ldots + \mathbf{v}\_{o\_{2m}} \right)/(2m)$. Then [Eq. 4](#eq_cbow-full) can be simplified as

$$P(w\_c \mid \mathcal{W}\_o) = \frac{\exp\left(\mathbf{u}\_c^\top \bar{\mathbf{v}}\_o\right)}{\sum\_{i \in \mathcal{V}} \exp\left(\mathbf{u}\_i^\top \bar{\mathbf{v}}\_o\right)}.$$

Given a text sequence of length $T$, where the word at time step $t$ is denoted as $w^{(t)}$,
for context window size $m$,
the likelihood function of the continuous bag of words model
is the probability of generating all center words
given their context words:

$$ \prod\_{t=1}^{T}  P(w^{(t)} \mid  w^{(t-m)}, \ldots, w^{(t-1)}, w^{(t+1)}, \ldots, w^{(t+m)}).$$

#### Training <a id="training-2" name="training-2"></a>

Training continuous bag of words models
is almost the same as
training skip-gram models.
The maximum likelihood estimation of the
continuous bag of words model is equivalent to minimizing the following loss function:

$$  -\sum\_{t=1}^T \log P(w^{(t)} \mid  w^{(t-m)}, \ldots, w^{(t-1)}, w^{(t+1)}, \ldots, w^{(t+m)}).$$

Notice that

$$\log\\,P(w\_c \mid \mathcal{W}\_o) = \mathbf{u}\_c^\top \bar{\mathbf{v}}\_o - \log\\,\left(\sum\_{i \in \mathcal{V}} \exp\left(\mathbf{u}\_i^\top \bar{\mathbf{v}}\_o\right)\right).$$

Through differentiation, we can obtain its gradient
with respect to any context word vector $\mathbf{v}\_{o\_i}$($i = 1, \ldots, 2m$)
as

$$
\begin{aligned}
\frac{\partial \log\\, P(w\_c \mid \mathcal{W}\_o)}{\partial \mathbf{v}\_{o\_i}}
&= \frac{1}{2m} \left(\mathbf{u}\_c - \sum\_{j \in \mathcal{V}} \frac{\exp(\mathbf{u}\_j^\top \bar{\mathbf{v}}\_o)\mathbf{u}\_j}{ \sum\_{i \in \mathcal{V}} \exp(\mathbf{u}\_i^\top \bar{\mathbf{v}}\_o)} \right) \\
&= \frac{1}{2m}\left(\mathbf{u}\_c - \sum\_{j \in \mathcal{V}} P(w\_j \mid \mathcal{W}\_o) \mathbf{u}\_j \right).
\end{aligned}
$$

<p align="right">(5)</p>

<a id="eq_cbow-gradient" name="eq_cbow-gradient"></a>

The gradients for the other word vectors can be obtained in the same way.
Unlike the skip-gram model,
the continuous bag of words model
typically
uses context word vectors as the word representations.

### Summary <a id="summary" name="summary"></a>

* Word vectors are vectors used to represent words, and can also be considered as feature vectors or representations of words. The technique of mapping words to real vectors is called word embedding.
* The word2vec tool contains both the skip-gram and continuous bag of words models.
* The skip-gram model assumes that a word can be used to generate its surrounding words in a text sequence; while the continuous bag of words model assumes that a center word is generated based on its surrounding context words.

### Exercises <a id="exercises" name="exercises"></a>

1. What is the computational complexity for calculating each gradient? What could be the issue if the dictionary size is huge?
1. Some fixed phrases in English consist of multiple words, such as "new york". How to train their word vectors? Hint: see Section 4 in the word2vec paper (Mikolov et al., 2013).
1. Let's reflect on the word2vec design by taking the skip-gram model as an example. What is the relationship between the dot product of two word vectors in the skip-gram model and the cosine similarity? For a pair of words with similar semantics, why may the cosine similarity of their word vectors (trained by the skip-gram model) be high?
1. Consider one pass over a corpus of $T$ tokens with context window size
   $m$, ignoring the two ends of the corpus.
    1. How many conditional probabilities does the skip-gram model evaluate
       in one pass, and how many does the continuous bag of words model
       evaluate? Show that the $2m$ probabilities of the skip-gram model
       that share a center word also share the denominator of
       [Eq. 1](#eq_skip-gram-softmax), and count the sums over $\mathcal{V}$
       that each model needs per pass.
    1. Each occurrence of a word $w$ lies in the context windows of $2m$
       center words. Compare the gradient that the representation of $w$
       receives from one occurrence in the two models: its center word
       vector in the skip-gram model ([Eq. 3](#eq_skip-gram-grad)) and its
       context word vector in the continuous bag of words
       model ([Eq. 5](#eq_cbow-gradient)).
    1. The word2vec project page linked above reports that the continuous
       bag of words model trains several times faster, while the skip-gram
       model represents rare words better. Explain both observations,
       assuming that each conditional probability can be approximated at a
       cost that does not grow with $|\mathcal{V}|$ (the next section shows
       how).
1. Write $\mathbf{y}$ for the one-hot vector of the context word $w\_o$ and
   $\hat{\mathbf{y}}$ for the vector of probabilities $P(w\_j \mid w\_c)$,
   $j \in \mathcal{V}$, given by [Eq. 1](#eq_skip-gram-softmax).
    1. Derive $\partial \log P(w\_o \mid w\_c) / \partial \mathbf{u}\_j$ for
       $j = o$ and for $j \neq o$, and write both cases as one expression in
       $\mathbf{y}$, $\hat{\mathbf{y}}$, and $\mathbf{v}\_c$.
    1. How many context word vectors receive a nonzero gradient from one
       (center word, context word) pair, and how many center word vectors?
    1. Show that the gradients with respect to all the context word vectors
       sum to zero. What does this imply for the mean of the context word
       vectors during stochastic gradient descent?
    1. Show that [Eq. 1](#eq_skip-gram-softmax) is unchanged when the same
       vector $\mathbf{a}$ is added to every $\mathbf{u}\_i$. Which property
       of the trained context word vectors is therefore not determined by
       the training data?

   *Adapted from Stanford CS224N,
   [Assignment 2](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf),
   Problem 1(c).*

[Discussions](https://d2l.discourse.group/t/381)

## Approximate Training <a id="sec_approx_train" name="sec_approx_train"></a>

Recall our discussions in [Word Embedding (word2vec)](#sec_word2vec).
The main idea of the skip-gram model is
using softmax operations to calculate
the conditional probability of
generating a context word $w\_o$
based on the given center word $w\_c$
in [Eq. 1](#eq_skip-gram-softmax),
whose corresponding logarithmic loss is given by
the opposite of [Eq. 2](#eq_skip-gram-log).

Due to the nature of the softmax operation,
since a context word may be any word in the
dictionary $\mathcal{V}$,
the opposite of [Eq. 2](#eq_skip-gram-log)
contains the summation
of items as many as the entire size of the vocabulary.
Consequently,
the gradient calculation
for the skip-gram model
in [Eq. 3](#eq_skip-gram-grad)
and that
for the continuous bag-of-words model
in [Eq. 5](#eq_cbow-gradient)
both contain
the summation.
Unfortunately,
the computational cost
for such gradients
that sum over
a large dictionary
(often with
hundreds of thousands or millions of words)
is huge!

In order to reduce the aforementioned computational complexity, this section will introduce two approximate training methods:
*negative sampling* and *hierarchical softmax*.
Due to the similarity
between the skip-gram model and
the continuous bag of words model,
we will just take the skip-gram model as an example
to describe these two approximate training methods.

### Negative Sampling <a id="subsec_negative-sampling" name="subsec_negative-sampling"></a>

Negative sampling modifies the original objective function.
Given the context window of a center word $w\_c$,
the fact that any (context) word $w\_o$
comes from this context window
is considered as an event with the probability
modeled by

$$P(D=1\mid w\_c, w\_o) = \sigma(\mathbf{u}\_o^\top \mathbf{v}\_c),$$

where $\sigma$ uses the definition of the sigmoid activation function:

$$\sigma(x) = \frac{1}{1+\exp(-x)}.$$

<p align="right">(6)</p>

<a id="eq_sigma-f" name="eq_sigma-f"></a>

Let's begin by
maximizing the joint probability of
all such events in text sequences
to train word embeddings.
Specifically,
given a text sequence of length $T$,
denote by $w^{(t)}$ the word at time step $t$
and let the context window size be $m$,
consider maximizing the joint probability

$$ \prod\_{t=1}^{T} \prod\_{-m \leq j \leq m,\ j \neq 0} P(D=1\mid w^{(t)}, w^{(t+j)}).$$

<p align="right">(7)</p>

<a id="eq-negative-sample-pos" name="eq-negative-sample-pos"></a>

However,
[Eq. 7](#eq-negative-sample-pos)
only considers those events
that involve positive examples.
As a result,
the joint probability in
[Eq. 7](#eq-negative-sample-pos)
is maximized to 1
only if all the word vectors are equal to infinity.
Of course,
such results are meaningless.
To make the objective function
more meaningful,
*negative sampling*
adds negative examples sampled
from a predefined distribution.

Denote by $S$
the event that
a context word $w\_o$ comes from
the context window of a center word $w\_c$.
For this event involving $w\_o$,
from a predefined distribution $P(w)$
sample $K$ *noise words*
that are not from this context window.
Denote by $N\_k$
the event that
a noise word $w\_k$ ($k=1, \ldots, K$)
does not come from
the context window of $w\_c$.
Assume that
these events involving
both the positive example and negative examples
$S, N\_1, \ldots, N\_K$ are mutually independent.
Negative sampling
rewrites the joint probability (involving only positive examples)
in [Eq. 7](#eq-negative-sample-pos)
as

$$ \prod\_{t=1}^{T} \prod\_{-m \leq j \leq m,\ j \neq 0} P(w^{(t+j)} \mid w^{(t)}),$$

where the conditional probability is approximated through
events $S, N\_1, \ldots, N\_K$:

$$ P(w^{(t+j)} \mid w^{(t)}) =P(D=1\mid w^{(t)}, w^{(t+j)})\prod\_{k=1,\ w\_k \sim P(w)}^K P(D=0\mid w^{(t)}, w\_k).$$

<p align="right">(8)</p>

<a id="eq-negative-sample-conditional-prob" name="eq-negative-sample-conditional-prob"></a>

Denote by
$i\_t$ and $h\_k$
the indices of
a word $w^{(t)}$ at time step $t$
of a text sequence
and a noise word $w\_k$,
respectively.
The logarithmic loss with respect to the conditional probabilities in [Eq. 8](#eq-negative-sample-conditional-prob) is

$$
\begin{aligned}
-\log P(w^{(t+j)} \mid w^{(t)})
=& -\log P(D=1\mid w^{(t)}, w^{(t+j)}) \\
&\quad - \sum\_{k=1,\ w\_k \sim P(w)}^K \log P(D=0\mid w^{(t)}, w\_k)\\
=&-  \log\\, \sigma\left(\mathbf{u}\_{i\_{t+j}}^\top \mathbf{v}\_{i\_t}\right) - \sum\_{k=1,\ w\_k \sim P(w)}^K \log\left(1-\sigma\left(\mathbf{u}\_{h\_k}^\top \mathbf{v}\_{i\_t}\right)\right)\\
=&-  \log\\, \sigma\left(\mathbf{u}\_{i\_{t+j}}^\top \mathbf{v}\_{i\_t}\right) - \sum\_{k=1,\ w\_k \sim P(w)}^K \log\sigma\left(-\mathbf{u}\_{h\_k}^\top \mathbf{v}\_{i\_t}\right).
\end{aligned}
$$

We can see that
now the computational cost for gradients
at each training step
has nothing to do with the dictionary size,
but linearly depends on $K$.
When setting the hyperparameter $K$
to a smaller value,
the computational cost for gradients
at each training step with negative sampling
is smaller.

### Hierarchical Softmax <a id="hierarchical-softmax" name="hierarchical-softmax"></a>

As an alternative approximate training method,
*hierarchical softmax*
uses the binary tree,
a data structure
illustrated in Figure: Hierarchical softmax for approximate training, where each leaf node…,
where each leaf node
of the tree represents
a word in dictionary $\mathcal{V}$.

![Hierarchical softmax for approximate training, where each leaf node of the tree represents a word in the dictionary.](img/hi-softmax.svg)

<a id="fig_hi_softmax" name="fig_hi_softmax"></a>

Denote by $L(w)$
the number of nodes (including both ends)
on the path
from the root node to the leaf node representing word $w$
in the binary tree.
Let $n(w,j)$ be the $j^\textrm{th}$ node on this path,
with its context word vector being
$\mathbf{u}\_{n(w, j)}$.
For example,
$L(w\_3) = 4$ in Figure: Hierarchical softmax for approximate training, where each leaf node….
Hierarchical softmax approximates the conditional probability in [Eq. 1](#eq_skip-gram-softmax) as

$$P(w\_o \mid w\_c) = \prod\_{j=1}^{L(w\_o)-1} \sigma\left( [\\![  n(w\_o, j+1) = \textrm{leftChild}(n(w\_o, j)) ]\\!] \cdot \mathbf{u}\_{n(w\_o, j)}^\top \mathbf{v}\_c\right),$$

where function $\sigma$
is defined in Eq. 6,
and $\textrm{leftChild}(n)$ is the left child node of node $n$: if $x$ is true, $[\\![x]\\!] = 1$; otherwise $[\\![x]\\!] = -1$.

To illustrate,
let's calculate
the conditional probability
of generating word $w\_3$
given word $w\_c$ in Figure: Hierarchical softmax for approximate training, where each leaf node….
This requires dot products
between the word vector
$\mathbf{v}\_c$ of $w\_c$
and
non-leaf node vectors
on the path (the path in bold in Figure: Hierarchical softmax for approximate training, where each leaf node…) from the root to $w\_3$,
which is traversed left, right, then left:

$$P(w\_3 \mid w\_c) = \sigma(\mathbf{u}\_{n(w\_3, 1)}^\top \mathbf{v}\_c) \cdot \sigma(-\mathbf{u}\_{n(w\_3, 2)}^\top \mathbf{v}\_c) \cdot \sigma(\mathbf{u}\_{n(w\_3, 3)}^\top \mathbf{v}\_c).$$

Since $\sigma(x)+\sigma(-x) = 1$,
it holds that
the conditional probabilities of
generating all the words in
dictionary $\mathcal{V}$
based on any word $w\_c$
sum up to one:

$$\sum\_{w \in \mathcal{V}} P(w \mid w\_c) = 1.$$

<p align="right">(9)</p>

<a id="eq_hi-softmax-sum-one" name="eq_hi-softmax-sum-one"></a>

Fortunately, since $L(w\_o)-1$ is on the order of $O(\textrm{log}\_2|\mathcal{V}|)$ due to the binary tree structure,
when the dictionary size $\mathcal{V}$ is huge,
the computational cost for each training step using hierarchical softmax
is significantly reduced compared with that
without approximate training.

### Summary <a id="summary-2" name="summary-2"></a>

* Negative sampling constructs the loss function by considering mutually independent events that involve both positive and negative examples. The computational cost for training is linearly dependent on the number of noise words at each step.
* Hierarchical softmax constructs the loss function using  the path from the root node to the leaf node in the binary tree. The computational cost for training is dependent on the logarithm of the dictionary size at each step.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. How can we sample noise words in negative sampling?
1. Verify that Eq. 9 holds.
1. How to train the continuous bag of words model using negative sampling and hierarchical softmax, respectively?
1. For a center word $w\_c$, a context word $w\_o$, and noise words
   $w\_{h\_1}, \ldots, w\_{h\_K}$, the negative sampling loss is
   $\ell = -\log \sigma(\mathbf{u}\_o^\top \mathbf{v}\_c) - \sum\_{k=1}^K \log \sigma(-\mathbf{u}\_{h\_k}^\top \mathbf{v}\_c)$.
    1. Show that $\sigma'(x) = \sigma(x)(1 - \sigma(x))$ and that the
       derivative of $\log \sigma(x)$ is $1 - \sigma(x)$.
    1. Assume that the $K$ noise words are distinct and differ from $w\_o$.
       Derive $\partial \ell / \partial \mathbf{v}\_c$,
       $\partial \ell / \partial \mathbf{u}\_o$, and
       $\partial \ell / \partial \mathbf{u}\_{h\_k}$. How many word vectors
       receive a nonzero gradient, and how many operations does computing
       all of these gradients take, in terms of $K$ and the dimension $d$?
    1. Now let a word $w$ be drawn several times among the noise words.
       Derive $\partial \ell / \partial \mathbf{u}\_w$.

   *Adapted from Stanford CS224N,
   [Assignment 2](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/assignments/a2.pdf),
   Problems 1(e)–1(g).*
1. Negative sampling does not fit the probabilities
   of [Eq. 1](#eq_skip-gram-softmax). To find what it fits instead, let $n\_{co}$
   be the number of times word $w\_o$ occurs in a context window of center
   word $w\_c$ in the corpus, let $n\_c = \sum\_o n\_{co}$ and
   $n\_o = \sum\_c n\_{co}$, and let $D = \sum\_{c, o} n\_{co}$ be the number of
   (center word, context word) pairs. Treat $x = \mathbf{u}\_o^\top \mathbf{v}\_c$
   as a free parameter for every pair of words.
    1. Show that the terms of the expected loss over the corpus that depend
       on $x$ are $n\_{co} \log(1 + e^{-x}) + K n\_c P(w\_o) \log(1 + e^{x})$,
       and that they are minimized at
       $x^\star = \log \left(n\_{co} / (K n\_c P(w\_o))\right)$.
    1. Let the noise distribution be $P(w\_o) = n\_o / D$. Show that
       $x^\star$ is the pointwise mutual information
       $\log \left(n\_{co} D / (n\_c n\_o)\right)$ minus $\log K$
       (Levy & Goldberg, 2014).
    1. What is $x^\star$ for two words that never co-occur? Explain why the
       trained dot products stay finite nonetheless.

[Discussions](https://d2l.discourse.group/t/382)

## The Dataset for Pretraining Word Embeddings <a id="sec_word2vec_data" name="sec_word2vec_data"></a>

Now that we know the technical details of 
the word2vec models and approximate training methods,
let's walk through their implementations. 
Specifically,
we will take the skip-gram model in [Word Embedding (word2vec)](#sec_word2vec)
and negative sampling in [Approximate Training](#sec_approx_train)
as an example.
In this section,
we begin with the dataset
for pretraining the word embedding model:
the original format of the data
will be transformed
into minibatches
that can be iterated over during training.

<a id="word-embedding-dataset-the-dataset-for-pretraining-word-embeddings" name="word-embedding-dataset-the-dataset-for-pretraining-word-embeddings"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="word-embedding-dataset-the-dataset-for-pretraining-word-embeddings-1" name="word-embedding-dataset-the-dataset-for-pretraining-word-embeddings-1"></a>

```python
import collections
import os
import random
```

### Reading the Dataset <a id="reading-the-dataset" name="reading-the-dataset"></a>

The dataset that we use here
is [Penn Tree Bank (PTB)]( https://catalog.ldc.upenn.edu/LDC99T42). 
This corpus is sampled
from Wall Street Journal articles,
split into training, validation, and test sets.
In the original format,
each line of the text file
represents a sentence of words that are separated by spaces.
Here we treat each word as a token.

<a id="word-embedding-dataset-reading-the-dataset-1" name="word-embedding-dataset-reading-the-dataset-1"></a>

```python
#@save
d2l.DATA_HUB['ptb'] = (d2l.DATA_URL + 'ptb.zip',
                       '319d85e578af0cdc590547f26231e4e31cdf1e42')

#@save
def read_ptb():
    """Load the PTB dataset into a list of text lines."""
    data_dir = d2l.download_extract('ptb')
    # Read the training set
    with open(os.path.join(data_dir, 'ptb.train.txt')) as f:
        raw_text = f.read()
    return [line.split() for line in raw_text.split('\n')]

sentences = read_ptb()
f'# sentences: {len(sentences)}'
```

After reading the training set,
we build a vocabulary for the corpus,
where any word that appears 
less than 10 times is replaced by 
the "&lt;unk&gt;" token.
Note that the original dataset
also contains "&lt;unk&gt;" tokens that represent rare (unknown) words.

<a id="word-embedding-dataset-reading-the-dataset-2" name="word-embedding-dataset-reading-the-dataset-2"></a>

```python
vocab = d2l.Vocab(sentences, min_freq=10)
f'vocab size: {len(vocab)}'
```

### Subsampling <a id="subsampling" name="subsampling"></a>

Text data
typically have high-frequency words
such as "the", "a", and "in":
they may even occur billions of times in
very large corpora.
However,
these words often co-occur
with many different words in
context windows, providing little useful signals.
For instance,
consider the word "chip" in a context window:
intuitively
its co-occurrence with a low-frequency word "intel"
is more useful in training
than 
the co-occurrence with a high-frequency word "a".
Moreover, training with vast amounts of (high-frequency) words
is slow.
Thus, when training word embedding models, 
high-frequency words can be *subsampled* (Mikolov et al., 2013).
Specifically, 
each indexed word $w\_i$
in the dataset will be discarded with probability

$$ P(w\_i) = \max\left(1 - \sqrt{\frac{t}{f(w\_i)}}, 0\right),$$

where $f(w\_i)$ is the ratio of
the number of words $w\_i$
to the total number of words in the dataset, 
and the constant $t$ is a hyperparameter
($10^{-4}$ in the experiment). 
We can see that only when
the relative frequency
$f(w\_i) \gt  t$  can the (high-frequency) word $w\_i$ be discarded,
and the higher the relative frequency of the word, 
the greater the probability of being discarded.

<a id="word-embedding-dataset-subsampling-1" name="word-embedding-dataset-subsampling-1"></a>

```python
#@save
def subsample(sentences, vocab):
    """Subsample high-frequency words."""
    # Exclude unknown tokens ('<unk>')
    sentences = [[token for token in line if vocab[token] != vocab.unk]
                 for line in sentences]
    counter = collections.Counter([
        token for line in sentences for token in line])
    num_tokens = sum(counter.values())

    # Return True if `token` is kept during subsampling
    def keep(token):
        return(random.uniform(0, 1) <
               math.sqrt(1e-4 / counter[token] * num_tokens))

    return ([[token for token in line if keep(token)] for line in sentences],
            counter)

subsampled, counter = subsample(sentences, vocab)
```

The following code snippet 
plots the histogram of
the number of tokens per sentence
before and after subsampling.
As expected, 
subsampling significantly shortens sentences
by dropping high-frequency words,
which will lead to training speedup.

<a id="word-embedding-dataset-subsampling-2" name="word-embedding-dataset-subsampling-2"></a>

```python
d2l.show_list_len_pair_hist(['origin', 'subsampled'], '# tokens per sentence',
                            'count', sentences, subsampled);
```

For individual tokens, the sampling rate of the high-frequency word "the" is less than 1/20.

<a id="word-embedding-dataset-subsampling-3" name="word-embedding-dataset-subsampling-3"></a>

```python
def compare_counts(token):
    return (f'# of "{token}": '
            f'before={sum([l.count(token) for l in sentences])}, '
            f'after={sum([l.count(token) for l in subsampled])}')

compare_counts('the')
```

In contrast, 
low-frequency words "join" are completely kept.

<a id="word-embedding-dataset-subsampling-4" name="word-embedding-dataset-subsampling-4"></a>

```python
compare_counts('join')
```

After subsampling, we map tokens to their indices for the corpus.

<a id="word-embedding-dataset-subsampling-5" name="word-embedding-dataset-subsampling-5"></a>

```python
corpus = [vocab[line] for line in subsampled]
corpus[:3]
```

### Extracting Center Words and Context Words <a id="extracting-center-words-and-context-words" name="extracting-center-words-and-context-words"></a>

The following `get_centers_and_contexts`
function extracts all the 
center words and their context words
from `corpus`.
It uniformly samples an integer between 1 and `max_window_size`
at random as the context window size.
For any center word,
those words 
whose distance from it
does not exceed the sampled
context window size
are its context words.

<a id="word-embedding-dataset-extracting-center-words-and-context-words-1" name="word-embedding-dataset-extracting-center-words-and-context-words-1"></a>

```python
#@save
def get_centers_and_contexts(corpus, max_window_size):
    """Return center words and context words in skip-gram."""
    centers, contexts = [], []
    for line in corpus:
        # To form a "center word--context word" pair, each sentence needs to
        # have at least 2 words
        if len(line) < 2:
            continue
        centers += line
        for i in range(len(line)):  # Context window centered at `i`
            window_size = random.randint(1, max_window_size)
            indices = list(range(max(0, i - window_size),
                                 min(len(line), i + 1 + window_size)))
            # Exclude the center word from the context words
            indices.remove(i)
            contexts.append([line[idx] for idx in indices])
    return centers, contexts
```

Next, we create an artificial dataset containing two sentences of 7 and 3 words, respectively. 
Let the maximum context window size be 2 
and print all the center words and their context words.

<a id="word-embedding-dataset-extracting-center-words-and-context-words-2" name="word-embedding-dataset-extracting-center-words-and-context-words-2"></a>

```python
tiny_dataset = [list(range(7)), list(range(7, 10))]
print('dataset', tiny_dataset)
for center, context in zip(*get_centers_and_contexts(tiny_dataset, 2)):
    print('center', center, 'has contexts', context)
```

When training on the PTB dataset,
we set the maximum context window size to 5. 
The following extracts all the center words and their context words in the dataset.

<a id="word-embedding-dataset-extracting-center-words-and-context-words-3" name="word-embedding-dataset-extracting-center-words-and-context-words-3"></a>

```python
all_centers, all_contexts = get_centers_and_contexts(corpus, 5)
f'# center-context pairs: {sum([len(contexts) for contexts in all_contexts])}'
```

### Negative Sampling <a id="negative-sampling" name="negative-sampling"></a>

We use negative sampling for approximate training. 
To sample noise words according to 
a predefined distribution,
we define the following `RandomGenerator` class,
where the (possibly unnormalized) sampling distribution is passed
via the argument `sampling_weights`.

<a id="word-embedding-dataset-negative-sampling-1" name="word-embedding-dataset-negative-sampling-1"></a>

```python
#@save
class RandomGenerator:
    """Randomly draw among {1, ..., n} according to n sampling weights."""
    def __init__(self, sampling_weights):
        # Exclude 
        self.population = list(range(1, len(sampling_weights) + 1))
        self.sampling_weights = sampling_weights
        self.candidates = []
        self.i = 0

    def draw(self):
        if self.i == len(self.candidates):
            # Cache `k` random sampling results
            self.candidates = random.choices(
                self.population, self.sampling_weights, k=10000)
            self.i = 0
        self.i += 1
        return self.candidates[self.i - 1]
```

For example, 
we can draw 10 random variables $X$
among indices 1, 2, and 3
with sampling probabilities $P(X=1)=2/9, P(X=2)=3/9$, and $P(X=3)=4/9$ as follows.

<a id="word-embedding-dataset-negative-sampling-2" name="word-embedding-dataset-negative-sampling-2"></a>

```python
generator = RandomGenerator([2, 3, 4])
[generator.draw() for _ in range(10)]
```

For a pair of center word and context word, 
we randomly sample `K` (5 in the experiment) noise words. According to the suggestions in the word2vec paper,
the sampling probability $P(w)$ of 
a noise word $w$
is 
set to its relative frequency 
in the dictionary
raised to 
the power of 0.75 (Mikolov et al., 2013).

<a id="word-embedding-dataset-negative-sampling-3" name="word-embedding-dataset-negative-sampling-3"></a>

```python
#@save
def get_negatives(all_contexts, vocab, counter, K):
    """Return noise words in negative sampling."""
    # Sampling weights for words with indices 1, 2, ... (index 0 is the
    # excluded unknown token) in the vocabulary
    sampling_weights = [counter[vocab.to_tokens(i)]**0.75
                        for i in range(1, len(vocab))]
    all_negatives, generator = [], RandomGenerator(sampling_weights)
    for contexts in all_contexts:
        negatives = []
        while len(negatives) < len(contexts) * K:
            neg = generator.draw()
            # Noise words cannot be context words
            if neg not in contexts:
                negatives.append(neg)
        all_negatives.append(negatives)
    return all_negatives

all_negatives = get_negatives(all_contexts, vocab, counter, 5)
```

### Loading Training Examples in Minibatches <a id="subsec_word2vec-minibatch-loading" name="subsec_word2vec-minibatch-loading"></a>

After
all the center words
together with their
context words and sampled noise words are extracted,
they will be transformed into 
minibatches of examples
that can be iteratively loaded
during training.

In a minibatch,
the $i^\textrm{th}$ example includes a center word
and its $n\_i$ context words and $m\_i$ noise words.
Due to varying context window sizes,
$n\_i+m\_i$ varies for different $i$.
Thus,
for each example
we concatenate its context words and noise words in 
the `contexts_negatives` variable,
and pad zeros until the concatenation length
reaches $\max\_i n\_i+m\_i$ (`max_len`).
To exclude paddings
in the calculation of the loss,
we define a mask variable `masks`.
There is a one-to-one correspondence
between elements in `masks` and elements in `contexts_negatives`,
where zeros (otherwise ones) in `masks` correspond to paddings in `contexts_negatives`.

To distinguish between positive and negative examples,
we separate context words from noise words in  `contexts_negatives` via a `labels` variable. 
Similar to `masks`,
there is also a one-to-one correspondence
between elements in `labels` and elements in `contexts_negatives`,
where ones (otherwise zeros) in `labels` correspond to context words (positive examples) in `contexts_negatives`.

The above idea is implemented in the following `batchify` function.
Its input `data` is a list with length
equal to the batch size,
where each element is an example
consisting of
the center word `center`, its context words `context`, and its noise words `negative`.
This function returns 
a minibatch that can be loaded for calculations 
during training,
such as including the mask variable.

<a id="word-embedding-dataset-loading-training-examples-in-minibatches-1" name="word-embedding-dataset-loading-training-examples-in-minibatches-1"></a>

```python
#@save
def batchify(data):
    """Return a minibatch of examples for skip-gram with negative sampling."""
    max_len = max(len(c) + len(n) for _, c, n in data)
    centers, contexts_negatives, masks, labels = [], [], [], []
    for center, context, negative in data:
        cur_len = len(context) + len(negative)
        centers += [center]
        contexts_negatives += [context + negative + [0] * (max_len - cur_len)]
        masks += [[1] * cur_len + [0] * (max_len - cur_len)]
        labels += [[1] * len(context) + [0] * (max_len - len(context))]
    return (d2l.reshape(d2l.tensor(centers), (-1, 1)), d2l.tensor(
        contexts_negatives), d2l.tensor(masks), d2l.tensor(labels))
```

Let's test this function using a minibatch of two examples.

<a id="word-embedding-dataset-loading-training-examples-in-minibatches-2" name="word-embedding-dataset-loading-training-examples-in-minibatches-2"></a>

```python
x_1 = (1, [2, 2], [3, 3, 3, 3])
x_2 = (1, [2, 2, 2], [3, 3])
batch = batchify((x_1, x_2))

names = ['centers', 'contexts_negatives', 'masks', 'labels']
for name, data in zip(names, batch):
    print(name, '=', data)
```

### Putting It All Together <a id="putting-it-all-together" name="putting-it-all-together"></a>

`batchify` makes the padding/masking logic explicit on a single minibatch,
but calling it once per training step would dominate the cost of our tiny
skip-gram step. A simple optimization is to apply the same idea *once*
to the whole dataset at load time: pad every example to the *global* max
of `len(context) + len(negative)`, and store the result as dense NumPy
arrays. Per-epoch shuffling and per-batch slicing are then both O(1)
per batch. The helper `_pad_ptb` below does the one-time padding and is
what `load_data_ptb` actually calls.

<a id="word-embedding-dataset-putting-it-all-together-1" name="word-embedding-dataset-putting-it-all-together-1"></a>

```python
#@save
def _pad_ptb(all_centers, all_contexts, all_negatives):
    """Pre-pad all skip-gram examples to the global max length.

    Returns four NumPy arrays: centers (N,), contexts_negatives (N, L),
    masks (N, L), labels (N, L), where L = max(len(c) + len(n))."""
    import numpy as _np
    n = len(all_centers)
    max_len = max(len(c) + len(neg)
                  for c, neg in zip(all_contexts, all_negatives))
    centers = _np.asarray(all_centers, dtype=_np.int64)
    contexts_negatives = _np.zeros((n, max_len), dtype=_np.int64)
    masks = _np.zeros((n, max_len), dtype=_np.float32)
    labels = _np.zeros((n, max_len), dtype=_np.float32)
    for i, (c, neg) in enumerate(zip(all_contexts, all_negatives)):
        cur_len = len(c) + len(neg)
        contexts_negatives[i, :cur_len] = c + neg
        masks[i, :cur_len] = 1.
        labels[i, :len(c)] = 1.
    return centers, contexts_negatives, masks, labels
```

Finally, `load_data_ptb` wires everything together: read the PTB dataset,
build the vocabulary, extract centers/contexts/negatives, pad once, and
return a framework-native data iterator backed by those arrays.

<a id="word-embedding-dataset-putting-it-all-together-2" name="word-embedding-dataset-putting-it-all-together-2"></a>

```python
#@save
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    """Download the PTB dataset and then load it into memory."""
    num_workers = d2l.get_dataloader_workers()
    sentences = read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    centers, cn, masks, labels = _pad_ptb(
        all_centers, all_contexts, all_negatives)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(centers).unsqueeze(1),
        torch.from_numpy(cn), torch.from_numpy(masks),
        torch.from_numpy(labels))
    data_iter = torch.utils.data.DataLoader(
        dataset, batch_size, shuffle=True, num_workers=num_workers)
    return data_iter, vocab
```

Let's print the first minibatch of the data iterator.

<a id="word-embedding-dataset-putting-it-all-together-3" name="word-embedding-dataset-putting-it-all-together-3"></a>

```python
data_iter, vocab = load_data_ptb(512, 5, 5)
for batch in data_iter:
    for name, data in zip(names, batch):
        print(name, 'shape:', data.shape)
    break
```

### Summary <a id="summary-3" name="summary-3"></a>

* High-frequency words may not be so useful in training. We can subsample them for speedup in training.
* For computational efficiency, we load examples in minibatches. We can define other variables to distinguish paddings from non-paddings, and positive examples from negative ones.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. How does the running time of code in this section changes if not using subsampling?
1. The `RandomGenerator` class caches `k` random sampling results. Set `k` to other values and see how it affects the data loading speed.
1. What other hyperparameters in the code of this section may affect the data loading speed?
1. Let $c(w)$ be the number of occurrences of word $w$ and $N$ the total
   number of tokens, both counted after removing unknown tokens, as
   `counter` and `num_tokens` are in `subsample`.
    1. Show that the expected number of occurrences of $w$ that `subsample`
       keeps is $\min\left(c(w), \sqrt{t N c(w)}\right)$, so that the kept
       count of a frequent word grows only as the square root of its count.
    1. Predict the kept count of "the" from `counter`, and compare it with
       the output of `compare_counts('the')`.
    1. Predict the total number of tokens in `subsampled` from `counter`,
       and compare it with the actual number.
1. `get_centers_and_contexts` draws the context window size of every center
   word uniformly from $\\{1, \ldots, W\\}$, where $W$ is `max_window_size`.
    1. Ignoring sentence boundaries, show that a word at distance
       $d \leq W$ from the center word is one of its context words with
       probability $(W - d + 1)/W$, and that a center word has $W + 1$
       context words on average.
    1. For the PTB corpus with $W = 5$, compute the average number of
       context words per center word from `all_centers` and
       `all_contexts`. Explain why it is smaller than $W + 1$.

[Discussions](https://d2l.discourse.group/t/1330)

## Pretraining word2vec <a id="sec_word2vec_pretraining" name="sec_word2vec_pretraining"></a>

We go on to implement the skip-gram
model defined in
[Word Embedding (word2vec)](#sec_word2vec).
Then
we will pretrain word2vec using negative sampling
on the PTB dataset.
First of all,
let's obtain the data iterator
and the vocabulary for this dataset
by calling the `d2l.load_data_ptb`
function, which was described in [The Dataset for Pretraining Word Embeddings](#sec_word2vec_data)

<a id="word2vec-pretraining-pretraining-word2vec" name="word2vec-pretraining-pretraining-word2vec"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="word2vec-pretraining-pretraining-word2vec-2" name="word2vec-pretraining-pretraining-word2vec-2"></a>

```python
batch_size, max_window_size, num_noise_words = 512, 5, 5
data_iter, vocab = d2l.load_data_ptb(batch_size, max_window_size,
                                     num_noise_words)
```

### The Skip-Gram Model <a id="the-skip-gram-model" name="the-skip-gram-model"></a>

We implement the skip-gram model
by using embedding layers and batch matrix multiplications.
First, let's review
how embedding layers work.

#### Embedding Layer <a id="embedding-layer" name="embedding-layer"></a>

As described in [Section 12.2](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_seq2seq),
an embedding layer
maps a token's index to its feature vector.
The weight of this layer
is a matrix whose number of rows equals to
the dictionary size (`input_dim`) and
number of columns equals to
the vector dimension for each token (`output_dim`).
After a word embedding model is trained,
this weight is what we need.

<a id="word2vec-pretraining-embedding-layer-1" name="word2vec-pretraining-embedding-layer-1"></a>

```python
embed = nn.Embedding(num_embeddings=20, embedding_dim=4)
print(f'Parameter embedding_weight ({embed.weight.shape}, '
      f'dtype={embed.weight.dtype})')
```

The input of an embedding layer is the
index of a token (word).
For any token index $i$,
its vector representation
can be obtained from
the $i^\textrm{th}$ row of the weight matrix
in the embedding layer.
Since the vector dimension (`output_dim`)
was set to 4,
the embedding layer
returns vectors with shape (2, 3, 4)
for a minibatch of token indices with shape
(2, 3).

<a id="word2vec-pretraining-embedding-layer-2" name="word2vec-pretraining-embedding-layer-2"></a>

```python
x = d2l.tensor([[1, 2, 3], [4, 5, 6]])
embed(x)
```

#### Defining the Forward Propagation <a id="defining-the-forward-propagation" name="defining-the-forward-propagation"></a>

In the forward propagation,
the input of the skip-gram model
includes
the center word indices `center`
of shape (batch size, 1)
and
the concatenated context and noise word indices `contexts_and_negatives`
of shape (batch size, `max_len`),
where `max_len`
is defined
in [Loading Training Examples in Minibatches](#subsec_word2vec-minibatch-loading).
These two variables are first transformed from the
token indices into vectors via the embedding layer,
then their batch matrix multiplication
returns
an output of shape (batch size, 1, `max_len`).
Each element in the output is the dot product of
a center word vector and a context or noise word vector.

<a id="word2vec-pretraining-defining-the-forward-propagation-1" name="word2vec-pretraining-defining-the-forward-propagation-1"></a>

```python
def skip_gram(center, contexts_and_negatives, embed_v, embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = torch.bmm(v, u.permute(0, 2, 1))
    return pred
```

Let's print the output shape of this `skip_gram` function for some example inputs.

<a id="word2vec-pretraining-defining-the-forward-propagation-2" name="word2vec-pretraining-defining-the-forward-propagation-2"></a>

```python
skip_gram(torch.ones((2, 1), dtype=torch.long),
          torch.ones((2, 4), dtype=torch.long), embed, embed).shape
```

### Training <a id="training-3" name="training-3"></a>

Before training the skip-gram model with negative sampling,
let's first define its loss function.

#### Binary Cross-Entropy Loss <a id="binary-cross-entropy-loss" name="binary-cross-entropy-loss"></a>

According to the definition of the loss function
for negative sampling in [Negative Sampling](#subsec_negative-sampling), 
we will use 
the binary cross-entropy loss.

<a id="word2vec-pretraining-binary-cross-entropy-loss-1" name="word2vec-pretraining-binary-cross-entropy-loss-1"></a>

```python
class SigmoidBCELoss(nn.Module):
    # Binary cross-entropy loss with masking
    def __init__(self):
        super().__init__()

    def forward(self, inputs, target, mask=None):
        out = nn.functional.binary_cross_entropy_with_logits(
            inputs, target, weight=mask, reduction="none")
        return out.mean(dim=1)

loss = SigmoidBCELoss()
```

Recall our descriptions
of the mask variable
and the label variable in
[Loading Training Examples in Minibatches](#subsec_word2vec-minibatch-loading).
The following
calculates the 
binary cross-entropy loss
for the given variables.

<a id="word2vec-pretraining-binary-cross-entropy-loss-2" name="word2vec-pretraining-binary-cross-entropy-loss-2"></a>

```python
pred = d2l.tensor([[1.1, -2.2, 3.3, -4.4]] * 2)
label = d2l.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
mask = d2l.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
loss(pred, label, mask) * mask.shape[1] / mask.sum(axis=1)
```

Below shows
how the above results are calculated
(in a less efficient way)
using the
sigmoid activation function
in the binary cross-entropy loss.
We can consider 
the two outputs as
two normalized losses
that are averaged over non-masked predictions.

<a id="word2vec-pretraining-binary-cross-entropy-loss-3" name="word2vec-pretraining-binary-cross-entropy-loss-3"></a>

```python
def sigmd(x):
    return -math.log(1 / (1 + math.exp(-x)))

print(f'{(sigmd(1.1) + sigmd(2.2) + sigmd(-3.3) + sigmd(4.4)) / 4:.4f}')
print(f'{(sigmd(-1.1) + sigmd(-2.2)) / 2:.4f}')
```

#### Initializing Model Parameters <a id="initializing-model-parameters" name="initializing-model-parameters"></a>

We define two embedding layers
for all the words in the vocabulary
when they are used as center words
and context words, respectively.
The word vector dimension
`embed_size` is set to 100.

<a id="word2vec-pretraining-initializing-model-parameters" name="word2vec-pretraining-initializing-model-parameters"></a>

```python
embed_size = 100
net = nn.Sequential(nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size),
                    nn.Embedding(num_embeddings=len(vocab),
                                 embedding_dim=embed_size))
```

#### Defining the Training Loop <a id="defining-the-training-loop" name="defining-the-training-loop"></a>

The training loop is defined below. Because of the existence of padding, the calculation of the loss function is slightly different compared to the previous training functions.

<a id="word2vec-pretraining-defining-the-training-loop-1" name="word2vec-pretraining-defining-the-training-loop-1"></a>

```python
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    def init_weights(module):
        if type(module) == nn.Embedding:
            nn.init.xavier_uniform_(module.weight)
    net.apply(init_weights)
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs])
    # Sum of normalized losses, no. of normalized losses
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer, num_batches = d2l.Timer(), len(data_iter)
        for i, batch in enumerate(data_iter):
            optimizer.zero_grad()
            center, context_negative, mask, label = [
                data.to(device) for data in batch]

            pred = skip_gram(center, context_negative, net[0], net[1])
            l = (loss(pred.reshape(label.shape).float(), label.float(), mask)
                     / mask.sum(axis=1) * mask.shape[1])
            l.sum().backward()
            optimizer.step()
            metric.add(l.sum(), l.numel())
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.1f} tokens/sec on {str(device)}')
```

Now we can train a skip-gram model using negative sampling.

<a id="word2vec-pretraining-defining-the-training-loop-2" name="word2vec-pretraining-defining-the-training-loop-2"></a>

```python
lr, num_epochs = 0.002, 5
train(net, data_iter, lr, num_epochs)
```

### Applying Word Embeddings <a id="subsec_apply-word-embed" name="subsec_apply-word-embed"></a>

After training the word2vec model,
we can use the cosine similarity
of word vectors from the trained model
to 
find words from the dictionary
that are most semantically similar
to an input word.

<a id="word2vec-pretraining-applying-word-embeddings" name="word2vec-pretraining-applying-word-embeddings"></a>

```python
def get_similar_tokens(query_token, k, embed):
    W = embed.weight.data
    x = W[vocab[query_token]]
    # Compute the cosine similarity. Add 1e-9 for numerical stability
    cos = torch.mv(W, x) / torch.sqrt(torch.sum(W * W, dim=1) *
                                      torch.sum(x * x) + 1e-9)
    topk = torch.topk(cos, k=k+1)[1].cpu().numpy().astype('int32')
    for i in topk[1:]:  # Remove the input words
        print(f'cosine sim={float(cos[i]):.3f}: {vocab.to_tokens(i)}')

get_similar_tokens('chip', 3, net[0])
```

### Summary <a id="summary-4" name="summary-4"></a>

* We can train a skip-gram model with negative sampling using embedding layers and the binary cross-entropy loss.
* Applications of word embeddings include finding semantically similar words for a given word based on the cosine similarity of word vectors.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. Using the trained model, find semantically similar words for other input words. Can you improve the results by tuning hyperparameters?
1. The loss that `train` reports is the binary cross-entropy averaged over
   the non-padded positions of each example. Example $i$ has $n\_i$ context
   words and $K n\_i$ noise words, where $K$ is `num_noise_words`.
    1. At initialization all dot products are close to zero. Show that the
       loss is then close to $\log 2 \approx 0.693$.
    1. Consider a predictor that outputs the same logit $b$ for every pair
       of a center word and a context or noise word. Find the $b$ that
       minimizes the loss, and show that the minimum is the binary entropy
       of $1/(K + 1)$, about 0.451 for $K = 5$. Show that the skip-gram
       model can represent this predictor although it has no bias terms.
    1. Compare both values with the loss in the training plot. What
       fraction of the decrease below $\log 2$ does the constant predictor
       already achieve?
1. The training loop multiplies the masked loss of each example by
   `mask.shape[1] / mask.sum(axis=1)`, so that each center word contributes
   the mean of the losses at its $(K + 1) n\_i$ non-padded positions, where
   $n\_i$ is its number of context words and $K$ the number of noise words
   per context word.
    1. Show that the negative sampling objective
       of [Approximate Training](#sec_approx_train), a sum over all (center word, context
       word) pairs, instead gives every non-padded position the same weight.
    1. Relative to that objective, by what factor does the training loop
       weight the loss of one (center word, context word) pair, as a
       function of $n\_i$? Which pairs does it weight up: those of center
       words near either end of a sentence or with a small sampled window,
       or the others?
1. `get_similar_tokens` compares center word vectors, the rows of `net[0]`
   (`embed_v` in TensorFlow).
    1. Pass the context word table `net[1]` (`embed_u`) instead, and
       compare the neighbors of "chip" and of two query words of your choice
       with those from the center word table.
    1. Write a variant that ranks every word $w$ by the cosine similarity
       between the center word vector $\mathbf{v}\_q$ of the query word $q$
       and the context word vector $\mathbf{u}\_w$, and report its five
       nearest words for "bank", "stock", and "president".
    1. Training increases $\mathbf{u}\_w^\top \mathbf{v}\_q$ for words $w$
       that occur near $q$. Explain why the variant of the previous part
       tends to return words that occur next to the query word, whereas the
       center word table tends to return words that occur in contexts
       similar to those of the query word.
1. When a training corpus is huge, we often sample context words and noise words for the center words in the current minibatch *when updating model parameters*. In other words, the same center word may have different context words or noise words in different training epochs. What are the benefits of this method? Try to implement this training method.

[Discussions](https://d2l.discourse.group/t/1335)

## Word Embedding with Global Vectors (GloVe) <a id="sec_glove" name="sec_glove"></a>

Word-word co-occurrences
within context windows
may carry rich semantic information.
For example,
in a large corpus
word "solid" is
more likely to co-occur
with "ice" than "steam",
but word "gas"
probably co-occurs with "steam"
more frequently than "ice".
Besides,
global corpus statistics
of such co-occurrences
can be precomputed:
this can lead to more efficient training.
To leverage statistical
information in the entire corpus
for word embedding,
let's first revisit
the skip-gram model in [The Skip-Gram Model](#subsec_skip-gram),
but interpreting it
using global corpus statistics
such as co-occurrence counts.

### Skip-Gram with Global Corpus Statistics <a id="subsec_skipgram-global" name="subsec_skipgram-global"></a>

Denoting by $q\_{ij}$
the conditional probability
$P(w\_j\mid w\_i)$
of word $w\_j$ given word $w\_i$
in the skip-gram model,
we have

$$q\_{ij}=\frac{\exp(\mathbf{u}\_j^\top \mathbf{v}\_i)}{ \sum\_{k \in \mathcal{V}} \exp(\mathbf{u}\_k^\top \mathbf{v}\_i)},$$

where
for any index $i$
vectors $\mathbf{v}\_i$ and $\mathbf{u}\_i$
represent word $w\_i$
as the center word and context word,
respectively, and $\mathcal{V} = \\{0, 1, \ldots, |\mathcal{V}|-1\\}$
is the index set of the vocabulary.

Consider word $w\_i$
that may occur multiple times
in the corpus.
In the entire corpus,
all the context words
wherever $w\_i$ is taken as their center word
form a *multiset* $\mathcal{C}\_i$
of word indices
that *allows for multiple instances of the same element*.
For any element,
its number of instances is called its *multiplicity*.
To illustrate with an example,
suppose that word $w\_i$ occurs twice in the corpus
and indices of the context words
that take $w\_i$ as their center word
in the two context windows
are
$k, j, m, k$ and $k, l, k, j$.
Thus, multiset $\mathcal{C}\_i = \\{j, j, k, k, k, k, l, m\\}$, where
multiplicities of elements $j, k, l, m$
are 2, 4, 1, 1, respectively.

Now let's denote the multiplicity of element $j$ in
multiset $\mathcal{C}\_i$ as $x\_{ij}$.
This is the global co-occurrence count
of word $w\_j$ (as the context word)
and word $w\_i$ (as the center word)
in the same context window
in the entire corpus.
Using such global corpus statistics,
the loss function of the skip-gram model
is equivalent to

$$-\sum\_{i\in\mathcal{V}}\sum\_{j\in\mathcal{V}} x\_{ij} \log\\,q\_{ij}.$$

<p align="right">(10)</p>

<a id="eq_skipgram-x_ij" name="eq_skipgram-x_ij"></a>

We further denote by
$x\_i$
the number of all the context words
in the context windows
where $w\_i$ occurs as their center word,
which is equivalent to $|\mathcal{C}\_i|$.
Letting $p\_{ij}$
be the conditional probability
$x\_{ij}/x\_i$ for generating
context word $w\_j$ given center word $w\_i$,
[Eq. 10](#eq_skipgram-x_ij)
can be rewritten as

$$-\sum\_{i\in\mathcal{V}} x\_i \sum\_{j\in\mathcal{V}} p\_{ij} \log\\,q\_{ij}.$$

<p align="right">(11)</p>

<a id="eq_skipgram-p_ij" name="eq_skipgram-p_ij"></a>

In [Eq. 11](#eq_skipgram-p_ij), $-\sum\_{j\in\mathcal{V}} p\_{ij} \log\\,q\_{ij}$ calculates
the cross-entropy
of
the conditional distribution $p\_{ij}$
of global corpus statistics
and
the
conditional distribution $q\_{ij}$
of model predictions.
This loss
is also weighted by $x\_i$ as explained above.
Minimizing the loss function in
[Eq. 11](#eq_skipgram-p_ij)
will allow
the predicted conditional distribution
to get close to
the conditional distribution
from the global corpus statistics.

Though being commonly used
for measuring the distance
between probability distributions,
the cross-entropy loss function may not be a good choice here.
On the one hand, as we mentioned in [Approximate Training](#sec_approx_train),
the cost of properly normalizing $q\_{ij}$
results in the sum over the entire vocabulary,
which can be computationally expensive.
On the other hand,
a large number of rare
events from a large corpus
are often modeled by the cross-entropy loss
to be assigned with
too much weight.

### The GloVe Model <a id="the-glove-model" name="the-glove-model"></a>

In view of this,
the *GloVe* model makes three changes
to the skip-gram model based on squared loss (Pennington et al., 2014):

1. Use variables $p'\_{ij}=x\_{ij}$ and $q'\_{ij}=\exp(\mathbf{u}\_j^\top \mathbf{v}\_i)$
that are not probability distributions
and take the logarithm of both, so the squared loss term is $\left(\log\\,p'\_{ij} - \log\\,q'\_{ij}\right)^2 = \left(\mathbf{u}\_j^\top \mathbf{v}\_i - \log\\,x\_{ij}\right)^2$.
2. Add two scalar model parameters for each word $w\_i$: the center word bias $b\_i$ and the context word bias $c\_i$.
3. Replace the weight of each loss term with the weight function $h(x\_{ij})$, where $h(x)$ is increasing in the interval of $[0, 1]$.

Putting all things together, training GloVe is to minimize the following loss function:

$$\sum\_{i\in\mathcal{V}} \sum\_{j\in\mathcal{V}} h(x\_{ij}) \left(\mathbf{u}\_j^\top \mathbf{v}\_i + b\_i + c\_j - \log\\,x\_{ij}\right)^2.$$

<p align="right">(12)</p>

<a id="eq_glove-loss" name="eq_glove-loss"></a>

For the weight function, a suggested choice is:
$h(x) = (x/c) ^\alpha$ (e.g $\alpha = 0.75$) if $x \lt  c$ (e.g., $c = 100$); otherwise $h(x) = 1$.
In this case,
because $h(0)=0$,
the squared loss term for any $x\_{ij}=0$ can be omitted
for computational efficiency.
For example,
when using minibatch stochastic gradient descent for training,
at each iteration
we randomly sample a minibatch of *non-zero* $x\_{ij}$
to calculate gradients
and update the model parameters.
Note that these non-zero $x\_{ij}$ are precomputed
global corpus statistics;
thus, the model is called GloVe
for *Global Vectors*.

It should be emphasized that
if word $w\_i$ appears in the context window of
word $w\_j$, then *vice versa*.
Therefore, $x\_{ij}=x\_{ji}$.
Unlike word2vec
that fits the asymmetric conditional probability
$p\_{ij}$,
GloVe fits the symmetric $\log \\, x\_{ij}$.
Therefore, the center word vector and
the context word vector of any word are mathematically equivalent in the GloVe model.
However in practice, owing to different initialization values,
the same word may still get different values
in these two vectors after training:
GloVe sums them up as the output vector.

### Interpreting GloVe from the Ratio of Co-occurrence Probabilities <a id="interpreting-glove-from-the-ratio-of-co-occurrence-probabilities" name="interpreting-glove-from-the-ratio-of-co-occurrence-probabilities"></a>

We can also interpret the GloVe model from another perspective.
Using the same notation in
[Skip-Gram with Global Corpus Statistics](#subsec_skipgram-global),
let $p\_{ij} \stackrel{\textrm{def}}{=} P(w\_j \mid w\_i)$ be the conditional probability of generating the context word $w\_j$ given $w\_i$ as the center word in the corpus.
Throughout this section, the *first* index of $p$ denotes the
conditioning *center* word and the *second* index the *context* word
being generated; thus $p\_{ji}$ below means "probability of context $w\_i$
given center $w\_j$".
[Table: Word-word co-occurrence probabilities and their ratios from a large…](#tab_glove)
lists several co-occurrence probabilities
given words "ice" and "steam"
and their ratios based on  statistics from a large corpus.

Word-word co-occurrence probabilities and their ratios from a large corpus (adapted from Table 1 in Pennington et al. (2014))

<a id="tab_glove" name="tab_glove"></a>

|$w\_k$=|solid|gas|water|fashion|
|:--|:-|:-|:-|:-|
|$p\_1=P(w\_k\mid \textrm{ice})$|0.00019|0.000066|0.003|0.000017|
|$p\_2=P(w\_k\mid\textrm{steam})$|0.000022|0.00078|0.0022|0.000018|
|$p\_1/p\_2$|8.9|0.085|1.36|0.96|

We can observe the following from [Table: Word-word co-occurrence probabilities and their ratios from a large…](#tab_glove):

* For a word $w\_k$ that is related to "ice" but unrelated to "steam", such as $w\_k=\textrm{solid}$, we expect a larger ratio of co-occurrence probabilities, such as 8.9.
* For a word $w\_k$ that is related to "steam" but unrelated to "ice", such as $w\_k=\textrm{gas}$, we expect a smaller ratio of co-occurrence probabilities, such as 0.085.
* For a word $w\_k$ that is related to both "ice" and "steam", such as $w\_k=\textrm{water}$, we expect a ratio of co-occurrence probabilities that is close to 1, such as 1.36.
* For a word $w\_k$ that is unrelated to both "ice" and "steam", such as $w\_k=\textrm{fashion}$, we expect a ratio of co-occurrence probabilities that is close to 1, such as 0.96.

It can be seen that the ratio
of co-occurrence probabilities
can intuitively express
the relationship between words.
Thus, we can design a function
of three word vectors
to fit this ratio.
For the ratio of co-occurrence probabilities
${p\_{ji}}/{p\_{ki}}$
with $w\_j$ and $w\_k$ being the center words
(played by "ice" and "steam" in [Table: Word-word co-occurrence probabilities and their ratios from a large…](#tab_glove))
and $w\_i$ being the shared context word,
we want to fit this ratio
using some function $f$:

$$f(\mathbf{v}\_j, \mathbf{v}\_k, \mathbf{u}\_i) \approx \frac{p\_{ji}}{p\_{ki}}.$$

<p align="right">(13)</p>

<a id="eq_glove-f" name="eq_glove-f"></a>

Among many possible designs for $f$,
we only pick a reasonable choice in the following.
Since the ratio of co-occurrence probabilities
is a scalar,
we require that
$f$ be a scalar function, such as
$f(\mathbf{v}\_j, \mathbf{v}\_k, \mathbf{u}\_i) = f\left((\mathbf{v}\_j - \mathbf{v}\_k)^\top \mathbf{u}\_i\right)$.
Switching word indices
$j$ and $k$ in [Eq. 13](#eq_glove-f),
it must hold that
$f(x)f(-x)=1$,
so one possibility is $f(x)=\exp(x)$,
i.e.,

$$f(\mathbf{v}\_j, \mathbf{v}\_k, \mathbf{u}\_i) = \frac{\exp\left(\mathbf{v}\_j^\top \mathbf{u}\_i\right)}{\exp\left(\mathbf{v}\_k^\top \mathbf{u}\_i\right)} \approx \frac{p\_{ji}}{p\_{ki}}.$$

Now let's pick
$\exp\left(\mathbf{v}\_j^\top \mathbf{u}\_i\right) \approx \alpha p\_{ji}$,
where $\alpha$ is a constant.
Since $p\_{ji}=x\_{ji}/x\_j$, after taking the logarithm on both sides we get $\mathbf{v}\_j^\top \mathbf{u}\_i \approx \log\\,\alpha + \log\\,x\_{ji} - \log\\,x\_j$.
Renaming $j \to i$ and $i \to j$ so that the final relation is stated in the conventional form (center word $w\_i$, context word $w\_j$) and absorbing $-\log\alpha + \log x\_i$ into bias terms ($b\_i$ for the center word and $c\_j$ for the context word), we obtain

$$\mathbf{u}\_j^\top \mathbf{v}\_i + b\_i + c\_j \approx \log\\, x\_{ij}.$$

<p align="right">(14)</p>

<a id="eq_glove-square" name="eq_glove-square"></a>

Measuring the squared error of
[Eq. 14](#eq_glove-square) with weights,
the GloVe loss function in
[Eq. 12](#eq_glove-loss) is obtained.

### Summary <a id="summary-5" name="summary-5"></a>

* The skip-gram model can be interpreted using global corpus statistics such as word-word co-occurrence counts.
* The cross-entropy loss may not be a good choice for measuring the difference of two probability distributions, especially for a large corpus. GloVe uses squared loss to fit precomputed global corpus statistics.
* The center word vector and the context word vector are mathematically equivalent for any word in GloVe.
* GloVe can be interpreted from the ratio of word-word co-occurrence probabilities.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. If words $w\_i$ and $w\_j$ co-occur in the same context window, how can we use their distance in the text sequence to redesign the method for calculating the conditional probability $p\_{ij}$? Hint: see Section 4.2 of the GloVe paper (Pennington et al., 2014).
1. For any word, are its center word bias and context word bias mathematically equivalent in GloVe? Why?
1. Let $X = \sum\_{i, j} x\_{ij}$, and define the pointwise mutual information
   $\textrm{PMI}\_{ij} = \log \left(x\_{ij} X / (x\_i x\_j)\right)$, where
   $x\_j = \sum\_i x\_{ji}$ as in the text.
    1. Show that with the biases fixed to
       $b\_i = \log x\_i - \frac{1}{2} \log X$ and
       $c\_j = \log x\_j - \frac{1}{2} \log X$, the relation
       [Eq. 14](#eq_glove-square) becomes
       $\mathbf{u}\_j^\top \mathbf{v}\_i \approx \textrm{PMI}\_{ij}$.
    1. Suppose that a word becomes twice as frequent while the words it
       co-occurs with stay the same, so that every count in its row and
       column doubles. Which of $\log x\_{ij}$ and $\textrm{PMI}\_{ij}$ stays
       approximately unchanged? What do the biases therefore absorb?
    1. What is $\textrm{PMI}\_{ij}$ for two words that never co-occur, and
       how does $h(0) = 0$ avoid the problem? Compare with skip-gram with
       negative sampling, whose dot products approximate
       $\textrm{PMI}\_{ij} - \log K$ for $K$ noise words
       (Levy & Goldberg, 2014).
1. The derivation of [Eq. 14](#eq_glove-square) requires $f(x) f(-x) = 1$
   and then picks $f(x) = \exp(x)$.
    1. Show that $f(x) = \exp(g(x))$ satisfies this condition for every odd
       function $g$, so that the condition alone does not single out the
       exponential function.
    1. The next step uses a stronger property: it writes
       $f\left((\mathbf{v}\_j - \mathbf{v}\_k)^\top \mathbf{u}\_i\right)$ as
       $f(\mathbf{v}\_j^\top \mathbf{u}\_i) / f(\mathbf{v}\_k^\top \mathbf{u}\_i)$
       for all vectors, that is, $f(a - b) = f(a) / f(b)$ for all real $a$
       and $b$. Show that every continuous $f \gt  0$ with this property is
       $f(x) = \exp(\lambda x)$ for some constant $\lambda$.
    1. Explain why the value of $\lambda$ does not matter for the model.
1. Let $\mathbf{A}$ be an invertible $d \times d$ matrix.
    1. Show that the loss [Eq. 12](#eq_glove-loss) does not change when every
       $\mathbf{v}\_i$ is replaced by $\mathbf{A} \mathbf{v}\_i$ and every
       $\mathbf{u}\_j$ by $\mathbf{A}^{-\top} \mathbf{u}\_j$.
    1. Which of the quantities $\mathbf{u}\_j^\top \mathbf{v}\_i$,
       $\mathbf{v}\_i^\top \mathbf{v}\_k$, and the cosine similarity of
       $\mathbf{v}\_i$ and $\mathbf{v}\_k$ are unchanged for every invertible
       $\mathbf{A}$, and which only for orthogonal $\mathbf{A}$?
    1. The loss cannot prefer one $\mathbf{A}$ over another. What then
       determines the cosine similarities of the trained vectors, and what
       does this imply for interpreting individual coordinates of a word
       vector?

[Discussions](https://d2l.discourse.group/t/385)

## Subword Embedding <a id="sec_fasttext" name="sec_fasttext"></a>

In English,
words such as
"helps", "helped", and "helping" are 
inflected forms of the same word "help".
The relationship 
between "dog" and "dogs"
is the same as 
that between "cat" and "cats",
and 
the relationship 
between "boy" and "boyfriend"
is the same as 
that between "girl" and "girlfriend".
In other languages
such as French and Spanish,
many verbs have over 40 inflected forms,
while in Finnish,
a noun may have up to 15 cases.
In linguistics,
morphology studies word formation and word relationships.
However,
the internal structure of words
was neither explored in word2vec
nor in GloVe.

### The fastText Model <a id="the-fasttext-model" name="the-fasttext-model"></a>

Recall how words are represented in word2vec.
In both the skip-gram model
and the continuous bag-of-words model,
different inflected forms of the same word
are directly represented by different vectors
without shared parameters.
To use morphological information,
the *fastText* model
proposed a *subword embedding* approach,
where a subword is a character $n$-gram (Bojanowski et al., 2017).
Instead of learning word-level vector representations,
fastText can be considered as
the subword-level skip-gram,
where each *center word* is represented by the sum of 
its subword vectors.

Let's illustrate how to obtain 
subwords for each center word in fastText
using the word "where".
First, add special characters “&lt;” and “&gt;” 
at the beginning and end of the word to distinguish prefixes and suffixes from other subwords. 
Then, extract character $n$-grams from the word.
For example, when $n=3$,
we obtain all subwords of length 3: "&lt;wh", "whe", "her", "ere", "re&gt;", and the special subword "&lt;where&gt;".

In fastText, for any word $w$,
denote by $\mathcal{G}\_w$
the union of all its subwords of length between 3 and 6
and its special subword.
The vocabulary 
is the union of the subwords of all words.
Letting $\mathbf{z}\_g$
be the vector of subword $g$ in the dictionary,
the vector $\mathbf{v}\_w$ for
word $w$ as a center word
in the skip-gram model
is the sum of its subword vectors:

$$\mathbf{v}\_w = \sum\_{g\in\mathcal{G}\_w} \mathbf{z}\_g.$$

The rest of fastText is the same as the skip-gram model. Compared with the skip-gram model, 
the vocabulary in fastText is larger,
resulting in more model parameters. 
Besides, 
to calculate the representation of a word,
all its subword vectors
have to be summed,
leading to higher computational complexity.
However,
thanks to shared parameters from subwords among words with similar structures,
rare words and even out-of-vocabulary words
may obtain better vector representations in fastText.

### Byte Pair Encoding <a id="subsec_Byte_Pair_Encoding" name="subsec_Byte_Pair_Encoding"></a>

In fastText, all the extracted subwords have to be of the specified lengths, such as $3$ to $6$, thus the vocabulary size cannot be predefined.
To allow for variable-length subwords in a fixed-size vocabulary,
we can apply a compression algorithm
called *byte pair encoding* (BPE) to extract subwords (Sennrich et al., 2015).

Byte pair encoding performs a statistical analysis of the training dataset to discover common symbols within a word,
such as consecutive characters of arbitrary length.
Starting from symbols of length 1,
byte pair encoding iteratively merges the most frequent pair of consecutive symbols to produce new longer symbols.
Note that for efficiency, pairs crossing word boundaries are not considered.
In the end, we can use such symbols as subwords to segment words.
Byte pair encoding and its variants has been used for input representations in popular natural language processing pretraining models such as GPT-2 (Radford et al., 2019) and RoBERTa (Liu et al., 2019).
In the following, we will illustrate how byte pair encoding works.

First, we initialize the vocabulary of symbols as all the English lowercase characters, a special end-of-word symbol `'_'`, and a special unknown symbol `'[UNK]'`.

<a id="subword-embedding-byte-pair-encoding-1" name="subword-embedding-byte-pair-encoding-1"></a>

```python
import collections
from pprint import pprint

symbols = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
           'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
           '_', '[UNK]']
```

Since we do not consider symbol pairs that cross boundaries of words,
we only need a dictionary `raw_token_freqs` that maps words to their frequencies (number of occurrences)
in a dataset.
Note that the special symbol `'_'` is appended to each word so that
we can easily recover a word sequence (e.g., "a taller man")
from a sequence of output symbols ( e.g., "a_ tall er_ man").
Since we start the merging process from a vocabulary of only single characters and special symbols, space is inserted between every pair of consecutive characters within each word (keys of the dictionary `token_freqs`).
In other words, space is the delimiter between symbols within a word.

<a id="subword-embedding-byte-pair-encoding-2" name="subword-embedding-byte-pair-encoding-2"></a>

```python
raw_token_freqs = {'fast_': 4, 'faster_': 3, 'tall_': 5, 'taller_': 4}
token_freqs = {}
for token, freq in raw_token_freqs.items():
    token_freqs[' '.join(list(token))] = raw_token_freqs[token]
token_freqs
```

We define the following `get_max_freq_pair` function that
returns the most frequent pair of consecutive symbols within a word,
where words come from keys of the input dictionary `token_freqs`.

<a id="subword-embedding-byte-pair-encoding-3" name="subword-embedding-byte-pair-encoding-3"></a>

```python
def get_max_freq_pair(token_freqs):
    pairs = collections.defaultdict(int)
    for token, freq in token_freqs.items():
        symbols = token.split()
        for i in range(len(symbols) - 1):
            # Key of `pairs` is a tuple of two consecutive symbols
            pairs[symbols[i], symbols[i + 1]] += freq
    return max(pairs, key=pairs.get)  # Key of `pairs` with the max value
```

As a greedy approach based on frequency of consecutive symbols,
byte pair encoding will use the following `merge_symbols` function to merge the most frequent pair of consecutive symbols to produce new symbols.

<a id="subword-embedding-byte-pair-encoding-4" name="subword-embedding-byte-pair-encoding-4"></a>

```python
def merge_symbols(max_freq_pair, token_freqs, symbols):
    symbols.append(''.join(max_freq_pair))
    new_token_freqs = dict()
    for token, freq in token_freqs.items():
        new_token = token.replace(' '.join(max_freq_pair),
                                  ''.join(max_freq_pair))
        new_token_freqs[new_token] = token_freqs[token]
    return new_token_freqs
```

Now we iteratively perform the byte pair encoding algorithm over the keys of the dictionary `token_freqs`. In the first iteration, the most frequent pair of consecutive symbols are `'t'` and `'a'`, thus byte pair encoding merges them to produce a new symbol `'ta'`. In the second iteration, byte pair encoding continues to merge `'ta'` and `'l'` to result in another new symbol `'tal'`.

<a id="subword-embedding-byte-pair-encoding-5" name="subword-embedding-byte-pair-encoding-5"></a>

```python
num_merges = 10
for i in range(num_merges):
    max_freq_pair = get_max_freq_pair(token_freqs)
    token_freqs = merge_symbols(max_freq_pair, token_freqs, symbols)
    print(f'merge #{i + 1}:', max_freq_pair)
```

After 10 iterations of byte pair encoding, we can see that list `symbols` now contains 10 more symbols that are iteratively merged from other symbols.

<a id="subword-embedding-byte-pair-encoding-6" name="subword-embedding-byte-pair-encoding-6"></a>

```python
pprint(symbols, compact=True)
```

For the same dataset specified in the keys of the dictionary `raw_token_freqs`,
each word in the dataset is now segmented by subwords "fast_", "fast", "er_", "tall_", and "tall"
as a result of the byte pair encoding algorithm.
For instance, words "faster_" and "taller_" are segmented as "fast er_" and "tall er_", respectively.

<a id="subword-embedding-byte-pair-encoding-7" name="subword-embedding-byte-pair-encoding-7"></a>

```python
print(list(token_freqs.keys()))
```

Note that the result of byte pair encoding depends on the dataset being used.
We can also use the subwords learned from one dataset
to segment words of another dataset.
As a greedy approach, the following `segment_BPE` function tries to break words into the longest possible subwords from the input argument `symbols`.

<a id="subword-embedding-byte-pair-encoding-8" name="subword-embedding-byte-pair-encoding-8"></a>

```python
def segment_BPE(tokens, symbols):
    outputs = []
    for token in tokens:
        start, end = 0, len(token)
        cur_output = []
        # Segment token with the longest possible subwords from symbols
        while start < len(token) and start < end:
            if token[start: end] in symbols:
                cur_output.append(token[start: end])
                start = end
                end = len(token)
            else:
                end -= 1
        if start < len(token):
            cur_output.append('[UNK]')
        outputs.append(' '.join(cur_output))
    return outputs
```

In the following, we use the subwords in list `symbols`, which is learned from the aforementioned dataset,
to segment `tokens` that represent another dataset.

<a id="subword-embedding-byte-pair-encoding-9" name="subword-embedding-byte-pair-encoding-9"></a>

```python
tokens = ['tallest_', 'fatter_']
print(segment_BPE(tokens, symbols))
```

### Summary <a id="summary-6" name="summary-6"></a>

* The fastText model proposes a subword embedding approach. Based on the skip-gram model in word2vec, it represents a center word as the sum of its subword vectors.
* Byte pair encoding performs a statistical analysis of the training dataset to discover common symbols within a word. As a greedy approach, byte pair encoding iteratively merges the most frequent pair of consecutive symbols.
* Subword embedding may improve the quality of representations of rare words and out-of-dictionary words.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. As an example, there are about $3\times 10^8$ possible  $6$-grams in English. What is the issue when there are too many subwords? How to address the issue? Hint: refer to the end of Section 3.2 of the fastText paper (Bojanowski et al., 2017).
1. How to design a subword embedding model based on the continuous bag-of-words model?
1. To get a vocabulary of size $m$, how many merging operations are needed when the initial symbol vocabulary size is $n$?
1. `segment_BPE` segments a word greedily, taking the longest symbol that
   matches at the current position. It does not replay the merges that
   training learned.
    1. Record `max_freq_pair` in every iteration of the training loop, and
       write a function that segments a word by splitting it into
       characters and applying the recorded merges in the order in which
       they were learned.
    1. Segment "tallest_", "fatter_", and "fastall_" with both functions,
       and report the results.
    1. Explain why the two functions disagree on one of these words, and
       show that replaying the merges reproduces the segmentation of every
       word in `token_freqs`.
1. How to extend the idea of byte pair encoding to extract phrases?

[Discussions](https://d2l.discourse.group/t/4587)

## Word Similarity and Analogy <a id="sec_synonyms" name="sec_synonyms"></a>

In [Pretraining word2vec](#sec_word2vec_pretraining), 
we trained a word2vec model on a small dataset, 
and applied it
to find semantically similar words 
for an input word.
In practice,
word vectors that are pretrained
on large corpora can be
applied to downstream
natural language processing tasks,
which will be covered later
in [Natural Language Processing: Applications](26_chapter_natural-language-processing-applications.md#chap_nlp_app).
To demonstrate 
semantics of pretrained word vectors
from large corpora in a straightforward way,
let's apply them
in the word similarity and analogy tasks.

<a id="similarity-analogy-word-similarity-and-analogy" name="similarity-analogy-word-similarity-and-analogy"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="similarity-analogy-word-similarity-and-analogy-1" name="similarity-analogy-word-similarity-and-analogy-1"></a>

```python
import os
```

### Loading Pretrained Word Vectors <a id="loading-pretrained-word-vectors" name="loading-pretrained-word-vectors"></a>

Below lists pretrained GloVe embeddings of dimension 50, 100, and 300,
which can be downloaded from the [GloVe website](https://nlp.stanford.edu/projects/glove/).
The pretrained fastText embeddings are available in multiple languages.
Here we consider one English version (300-dimensional "wiki.en") that can be downloaded from the
[fastText website](https://fasttext.cc/).

<a id="similarity-analogy-loading-pretrained-word-vectors-1" name="similarity-analogy-loading-pretrained-word-vectors-1"></a>

```python
#@save
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')

#@save
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')

#@save
d2l.DATA_HUB['glove.42b.300d'] = (d2l.DATA_URL + 'glove.42B.300d.zip',
                                  'b5116e234e9eb9076672cfeabf5469f3eec904fa')

#@save
d2l.DATA_HUB['wiki.en'] = (d2l.DATA_URL + 'wiki.en.zip',
                           'c1816da3821ae9f43899be655002f6c723e91b88')
```

To load these pretrained GloVe and fastText embeddings, we define the following `TokenEmbedding` class.

<a id="similarity-analogy-loading-pretrained-word-vectors-2" name="similarity-analogy-loading-pretrained-word-vectors-2"></a>

```python
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        # GloVe website: https://nlp.stanford.edu/projects/glove/
        # fastText website: https://fasttext.cc/
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                # Skip header information, such as the top row in fastText
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, d2l.tensor(idx_to_vec)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        vecs = self.idx_to_vec[d2l.tensor(indices)]
        return vecs

    def __len__(self):
        return len(self.idx_to_token)
```

Below we load the
50-dimensional GloVe embeddings
(pretrained on a Wikipedia subset).
When creating the `TokenEmbedding` instance,
the specified embedding file has to be downloaded if it
was not yet.

<a id="similarity-analogy-loading-pretrained-word-vectors-3" name="similarity-analogy-loading-pretrained-word-vectors-3"></a>

```python
glove_6b50d = TokenEmbedding('glove.6b.50d')
```

Output the vocabulary size. The vocabulary contains 400000 words (tokens) and a special unknown token.

<a id="similarity-analogy-loading-pretrained-word-vectors-4" name="similarity-analogy-loading-pretrained-word-vectors-4"></a>

```python
len(glove_6b50d)
```

We can get the index of a word in the vocabulary, and vice versa.

<a id="similarity-analogy-loading-pretrained-word-vectors-5" name="similarity-analogy-loading-pretrained-word-vectors-5"></a>

```python
glove_6b50d.token_to_idx['beautiful'], glove_6b50d.idx_to_token[3367]
```

### Applying Pretrained Word Vectors <a id="applying-pretrained-word-vectors" name="applying-pretrained-word-vectors"></a>

Using the loaded GloVe vectors,
we will demonstrate their semantics
by applying them
in the following word similarity and analogy tasks.

#### Word Similarity <a id="word-similarity" name="word-similarity"></a>

Similar to [Applying Word Embeddings](#subsec_apply-word-embed),
in order to find semantically similar words
for an input word
based on cosine similarities between
word vectors,
we implement the following `knn`
($k$-nearest neighbors) function.

<a id="similarity-analogy-word-similarity-1" name="similarity-analogy-word-similarity-1"></a>

```python
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = torch.mv(W, x.reshape(-1,)) / (
        torch.sqrt(torch.sum(W * W, axis=1) + 1e-9) *
        torch.sqrt((x * x).sum()))
    vals, topk = torch.topk(cos, k=k)
    return topk, vals
```

Then, we 
search for similar words
using the pretrained word vectors 
from the `TokenEmbedding` instance `embed`.

<a id="similarity-analogy-word-similarity-2" name="similarity-analogy-word-similarity-2"></a>

```python
def get_similar_tokens(query_token, k, embed):
    topk, cos = knn(embed.idx_to_vec, embed[[query_token]], k + 1)
    for i, c in zip(topk[1:], cos[1:]):  # Exclude the input word
        print(f'cosine sim={float(c):.3f}: {embed.idx_to_token[int(i)]}')
```

The vocabulary of the pretrained word vectors
in `glove_6b50d` contains 400000 words and a special unknown token. 
Excluding the input word and unknown token,
among this vocabulary
let's find 
three most semantically similar words
to word "chip".

<a id="similarity-analogy-word-similarity-3" name="similarity-analogy-word-similarity-3"></a>

```python
get_similar_tokens('chip', 3, glove_6b50d)
```

Below outputs similar words
to "baby" and "beautiful".

<a id="similarity-analogy-word-similarity-4" name="similarity-analogy-word-similarity-4"></a>

```python
get_similar_tokens('baby', 3, glove_6b50d)
```

<a id="similarity-analogy-word-similarity-5" name="similarity-analogy-word-similarity-5"></a>

```python
get_similar_tokens('beautiful', 3, glove_6b50d)
```

#### Word Analogy <a id="word-analogy" name="word-analogy"></a>

Besides finding similar words,
we can also apply word vectors
to word analogy tasks.
For example,
“man”:“woman”::“son”:“daughter”
is the form of a word analogy:
“man” is to “woman” as “son” is to “daughter”.
Specifically,
the word analogy completion task
can be defined as:
for a word analogy 
$a : b :: c : d$, given the first three words $a$, $b$ and $c$, find $d$. 
Denote the vector of word $w$ by $\textrm{vec}(w)$. 
To complete the analogy,
we will find the word 
whose vector is most similar
to the result of $\textrm{vec}(c)+\textrm{vec}(b)-\textrm{vec}(a)$.

<a id="similarity-analogy-word-analogy-1" name="similarity-analogy-word-analogy-1"></a>

```python
def get_analogy(token_a, token_b, token_c, embed):
    vecs = embed[[token_a, token_b, token_c]]
    x = vecs[1] - vecs[0] + vecs[2]
    topk, cos = knn(embed.idx_to_vec, x, 1)
    return embed.idx_to_token[int(topk[0])]  # Remove unknown words
```

Let's verify the "male-female" analogy using the loaded word vectors.

<a id="similarity-analogy-word-analogy-2" name="similarity-analogy-word-analogy-2"></a>

```python
get_analogy('man', 'woman', 'son', glove_6b50d)
```

Below completes a
“capital-country” analogy: 
“beijing”:“china”::“tokyo”:“japan”.
This demonstrates 
semantics in the pretrained word vectors.

<a id="similarity-analogy-word-analogy-3" name="similarity-analogy-word-analogy-3"></a>

```python
get_analogy('beijing', 'china', 'tokyo', glove_6b50d)
```

For the
“adjective-superlative adjective” analogy
such as 
“bad”:“worst”::“big”:“biggest”,
we can see that the pretrained word vectors
may capture the syntactic information.

<a id="similarity-analogy-word-analogy-4" name="similarity-analogy-word-analogy-4"></a>

```python
get_analogy('bad', 'worst', 'big', glove_6b50d)
```

To show the captured notion
of past tense in the pretrained word vectors,
we can test the syntax using the
"present tense-past tense" analogy: “do”:“did”::“go”:“went”.

<a id="similarity-analogy-word-analogy-5" name="similarity-analogy-word-analogy-5"></a>

```python
get_analogy('do', 'did', 'go', glove_6b50d)
```

### Summary <a id="summary-7" name="summary-7"></a>

* In practice, word vectors that are pretrained on large corpora can be applied to downstream natural language processing tasks.
* Pretrained word vectors can be applied to the word similarity and analogy tasks.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. Test the fastText results using `TokenEmbedding('wiki.en')`.
1. Write a variant of `knn` that ranks words by the dot product
   $\mathbf{W} \mathbf{x}$ instead of the cosine similarity. Run
   `get_similar_tokens` with both scores for "chip", "baby", and
   "beautiful", and report the five nearest words of each together with
   the norms of their vectors. Explain why the dot product prefers the
   words that it adds to the lists.
1. `get_analogy` returns the word whose vector is closest to
   $\mathbf{x} = \textrm{vec}(b) - \textrm{vec}(a) + \textrm{vec}(c)$ among
   all words, including $a$, $b$, and $c$.
    1. Complete the analogies "man":"king"::"woman":? and
       "good":"better"::"bad":? with `get_analogy` and `glove_6b50d`, and
       report the answers.
    1. Show that ranking words $d$ by the cosine similarity of
       $\textrm{vec}(d)$ and $\mathbf{x}$ is the same as ranking them by
       $\\|\textrm{vec}(b)\\| \cos(d, b) - \\|\textrm{vec}(a)\\| \cos(d, a) + \\|\textrm{vec}(c)\\| \cos(d, c)$,
       where $\cos(d, b)$ is the cosine similarity of $\textrm{vec}(d)$ and
       $\textrm{vec}(b)$. Use this to explain the answers of the previous
       part.
    1. Modify `get_analogy` to exclude $a$, $b$, $c$, and the unknown token
       from the candidates. Report its answers for the two analogies above
       and for the four analogies of this section.
1. Word vectors reproduce associations that are present in their training
   corpus. Using a version of `get_analogy` that excludes the query words
   from the candidates, report the five best candidates for
   "man":"doctor"::"woman":? and for "woman":"nurse"::"man":?. Find one more
   analogy in `glove_6b50d` that reproduces a social stereotype, for
   example about professions or nationalities. Explain how the
   co-occurrence counts $x\_{ij}$ of [Word Embedding with Global Vectors (GloVe)](#sec_glove) produce such
   associations, and describe one way in which they can harm a downstream
   system that uses these vectors as input features.

   *Adapted from Stanford CS224N,
   [Assignment 1](https://web.stanford.edu/class/cs224n/assignments/a1_preview/exploring_word_vectors.html),
   Questions 2.7–2.9.*
1. When the vocabulary is extremely large, how can we find similar words or complete a word analogy faster?

[Discussions](https://d2l.discourse.group/t/1336)

## Bidirectional Encoder Representations from Transformers (BERT) <a id="sec_bert" name="sec_bert"></a>

We have introduced several word embedding models for natural language understanding.
After pretraining, the output can be thought of as a matrix
where each row is a vector that represents a word of a predefined vocabulary.
In fact, these word embedding models are all *context-independent*.
Let's begin by illustrating this property.

### From Context-Independent to Context-Sensitive <a id="from-context-independent-to-context-sensitive" name="from-context-independent-to-context-sensitive"></a>

Recall the experiments in [Pretraining word2vec](#sec_word2vec_pretraining) and [Word Similarity and Analogy](#sec_synonyms).
For instance, word2vec and GloVe both assign the same pretrained vector to the same word regardless of the context of the word (if any).
Formally, a context-independent representation of any token $x$
is a function $f(x)$ that only takes $x$ as its input.
Given the abundance of polysemy and complex semantics in natural languages,
context-independent representations have obvious limitations.
For instance, the word "crane" in contexts
"a crane is flying" and "a crane driver came" has completely different meanings;
thus, the same word may be assigned different representations depending on contexts.

This motivates the development of *context-sensitive* word representations,
where representations of words depend on their contexts.
Hence, a context-sensitive representation of token $x$ is a function $f(x, c(x))$
depending on both $x$ and its context $c(x)$.
Popular context-sensitive representations
include TagLM (language-model-augmented sequence tagger) (Peters et al., 2017),
CoVe (Context Vectors) (McCann et al., 2017),
and ELMo (Embeddings from Language Models) (Peters et al., 2018).

For example, by taking the entire sequence as input,
ELMo is a function that assigns a representation to each word from the input sequence.
Specifically, ELMo combines all the intermediate layer representations from pretrained bidirectional LSTM as the output representation.
Then the ELMo representation will be added to a downstream task's existing supervised model
as additional features, such as by concatenating ELMo representation and the original representation (e.g., GloVe) of tokens in the existing model.
On the one hand,
all the weights in the pretrained bidirectional LSTM model are frozen after ELMo representations are added.
On the other hand,
the existing supervised model is specifically customized for a given task.
Leveraging different best models for different tasks at that time,
adding ELMo improved the state of the art across six natural language processing tasks:
sentiment analysis, natural language inference,
semantic role labeling, coreference resolution,
named entity recognition, and question answering.

### From Task-Specific to Task-Agnostic <a id="from-task-specific-to-task-agnostic" name="from-task-specific-to-task-agnostic"></a>

Although ELMo has significantly improved solutions to a diverse set of natural language processing tasks,
each solution still hinges on a *task-specific* architecture.
However, it is practically non-trivial to craft a specific architecture for every natural language processing task.
The GPT (Generative Pre-Training) model represents an effort in designing
a general *task-agnostic* model for context-sensitive representations (Radford et al., 2018).
Built on a Transformer decoder,
GPT pretrains a language model that will be used to represent text sequences.
When applying GPT to a downstream task,
the output of the language model will be fed into an added linear output layer
to predict the label of the task.
In sharp contrast to ELMo that freezes parameters of the pretrained model,
GPT fine-tunes *all* the parameters in the pretrained Transformer decoder
during supervised learning of the downstream task.
GPT was evaluated on twelve tasks of natural language inference,
question answering, sentence similarity, and classification,
and improved the state of the art in nine of them with minimal changes
to the model architecture.

However, due to the autoregressive nature of language models,
GPT only looks forward (left-to-right).
In contexts "i went to the bank to deposit cash" and "i went to the bank to sit down",
as "bank" is sensitive to the context to its left,
GPT will return the same representation for "bank",
though it has different meanings.

### BERT: Combining the Best of Both Worlds <a id="bert-combining-the-best-of-both-worlds" name="bert-combining-the-best-of-both-worlds"></a>

As we have seen,
ELMo encodes context bidirectionally but uses task-specific architectures;
while GPT is task-agnostic but encodes context left-to-right.
Combining the best of both worlds,
BERT (Bidirectional Encoder Representations from Transformers)
encodes context bidirectionally and requires minimal architecture changes
for a wide range of natural language processing tasks (Devlin et al., 2018).
Using a pretrained Transformer encoder,
BERT is able to represent any token based on its bidirectional context.
During supervised learning of downstream tasks,
BERT is similar to GPT in two aspects.
First, BERT representations will be fed into an added output layer,
with minimal changes to the model architecture depending on nature of tasks,
such as predicting for every token vs. predicting for the entire sequence.
Second,
all the parameters of the pretrained Transformer encoder are fine-tuned,
while the additional output layer will be trained from scratch.
Figure: A comparison of ELMo, GPT, and BERT depicts the differences among ELMo, GPT, and BERT.

![A comparison of ELMo, GPT, and BERT.](img/elmo-gpt-bert.svg)

<a id="fig_elmo-gpt-bert" name="fig_elmo-gpt-bert"></a>

BERT further improved the state of the art on eleven natural language processing tasks
under broad categories of (i) single text classification (e.g., sentiment analysis), (ii) text pair classification (e.g., natural language inference),
(iii) question answering, (iv) text tagging (e.g., named entity recognition).
All proposed in 2018,
from context-sensitive ELMo to task-agnostic GPT and BERT,
conceptually simple yet empirically powerful pretraining of deep representations for natural languages have revolutionized solutions to various natural language processing tasks.

In the rest of this chapter,
we will dive into the pretraining of BERT.
When natural language processing applications are explained in [Natural Language Processing: Applications](26_chapter_natural-language-processing-applications.md#chap_nlp_app),
we will illustrate fine-tuning of BERT for downstream applications.

<a id="bert-bert-combining-the-best-of-both-worlds" name="bert-bert-combining-the-best-of-both-worlds"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Input Representation <a id="subsec_bert_input_rep" name="subsec_bert_input_rep"></a>

In natural language processing,
some tasks (e.g., sentiment analysis) take single text as input,
while in some other tasks (e.g., natural language inference),
the input is a pair of text sequences.
The BERT input sequence unambiguously represents both single text and text pairs.
In the former,
the BERT input sequence is the concatenation of
the special classification token “&lt;cls&gt;”,
tokens of a text sequence,
and the special separation token “&lt;sep&gt;”.
In the latter,
the BERT input sequence is the concatenation of
“&lt;cls&gt;”, tokens of the first text sequence,
“&lt;sep&gt;”, tokens of the second text sequence, and “&lt;sep&gt;”.
We will consistently distinguish the terminology "BERT input sequence"
from other types of "sequences".
For instance, one *BERT input sequence* may include either one *text sequence* or two *text sequences*.

To distinguish text pairs,
the learned segment embeddings $\mathbf{e}\_A$ and $\mathbf{e}\_B$
are added to the token embeddings of the first sequence and the second sequence, respectively.
For single text inputs, only $\mathbf{e}\_A$ is used.

The following `get_tokens_and_segments` takes either one sentence or two sentences
as input, then returns tokens of the BERT input sequence
and their corresponding segment IDs.

<a id="bert-input-representation-1" name="bert-input-representation-1"></a>

```python
#@save
def get_tokens_and_segments(tokens_a, tokens_b=None):
    """Get tokens of the BERT input sequence and their segment IDs."""
    tokens = ['<cls>'] + tokens_a + ['<sep>']
    # 0 and 1 are marking segment A and B, respectively
    segments = [0] * (len(tokens_a) + 2)
    if tokens_b is not None:
        tokens += tokens_b + ['<sep>']
        segments += [1] * (len(tokens_b) + 1)
    return tokens, segments
```

BERT chooses the Transformer encoder as its bidirectional architecture.
Common in the Transformer encoder,
positional embeddings are added at every position of the BERT input sequence.
However, different from the original Transformer encoder,
BERT uses *learnable* positional embeddings.
To sum up, Figure: The embeddings of the BERT input sequence are the sum of the token… shows that
the embeddings of the BERT input sequence are the sum
of the token embeddings, segment embeddings, and positional embeddings.

![The embeddings of the BERT input sequence are the sum
of the token embeddings, segment embeddings, and positional embeddings.](img/bert-input.svg)

<a id="fig_bert-input" name="fig_bert-input"></a>

The following `BERTEncoder` class is similar to the `TransformerEncoder` class
as implemented in [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer).
Different from `TransformerEncoder`, `BERTEncoder` uses
segment embeddings and learnable positional embeddings.

<a id="bert-input-representation-2" name="bert-input-representation-2"></a>

```python
#@save
class BERTEncoder(nn.Module):
    """BERT encoder."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000, **kwargs):
        super(BERTEncoder, self).__init__(**kwargs)
        self.token_embedding = nn.Embedding(vocab_size, num_hiddens)
        self.segment_embedding = nn.Embedding(2, num_hiddens)
        self.blks = nn.Sequential()
        for i in range(num_blks):
            self.blks.add_module(f"{i}", d2l.TransformerEncoderBlock(
                num_hiddens, ffn_num_hiddens, num_heads, dropout, True))
        # In BERT, positional embeddings are learnable, thus we create a
        # parameter of positional embeddings that are long enough
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len,
                                                      num_hiddens))

    def forward(self, tokens, segments, valid_lens):
        # Shape of `X` remains unchanged in the following code snippet:
        # (batch size, max sequence length, `num_hiddens`)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding[:, :X.shape[1], :]
        for blk in self.blks:
            X = blk(X, valid_lens)
        return X
```

Suppose that the vocabulary size is 10000.
To demonstrate forward inference of `BERTEncoder`,
let's create an instance of it and initialize its parameters.

<a id="bert-input-representation-3" name="bert-input-representation-3"></a>

```python
vocab_size, num_hiddens, ffn_num_hiddens, num_heads = 10000, 768, 1024, 4
ffn_num_input, num_blks, dropout = 768, 2, 0.2
encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                      num_blks, dropout)
```

We define `tokens` to be 2 BERT input sequences of length 8,
where each token is an index of the vocabulary.
The forward inference of `BERTEncoder` with the input `tokens`
returns the encoded result where each token is represented by a vector
whose length is predefined by the hyperparameter `num_hiddens`.
This hyperparameter is usually referred to as the *hidden size*
(number of hidden units) of the Transformer encoder.

<a id="bert-input-representation-4" name="bert-input-representation-4"></a>

```python
tokens = torch.randint(0, vocab_size, (2, 8))
segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
encoded_X = encoder(tokens, segments, None)
encoded_X.shape
```

### Pretraining Tasks <a id="subsec_bert_pretraining_tasks" name="subsec_bert_pretraining_tasks"></a>

The forward inference of `BERTEncoder` gives the BERT representation
of each token of the input text and the inserted
special tokens “&lt;cls&gt;” and “&lt;sep&gt;”.
Next, we will use these representations to compute the loss function
for pretraining BERT.
The pretraining is composed of the following two tasks:
masked language modeling and next sentence prediction.

#### Masked Language Modeling <a id="subsec_mlm" name="subsec_mlm"></a>

As illustrated in [Section 8.3](13_chapter_recurrent-neural-networks.md#sec_language-model),
a language model predicts a token using the context on its left.
To encode context bidirectionally for representing each token,
BERT randomly masks tokens and uses tokens from the bidirectional context to
predict the masked tokens in a self-supervised fashion.
This task is referred to as a *masked language model*.

In this pretraining task,
15% of tokens will be selected at random as the masked tokens for prediction.
To predict a masked token without cheating by using the label,
one straightforward approach is to always replace it with a special “&lt;mask&gt;” token in the BERT input sequence.
However, the artificial special token “&lt;mask&gt;” will never appear
in fine-tuning.
To avoid such a mismatch between pretraining and fine-tuning,
if a token is masked for prediction (e.g., "great" is selected to be masked and predicted in "this movie is great"),
in the input it will be replaced with:

* a special “&lt;mask&gt;” token for 80% of the time (e.g., "this movie is great" becomes "this movie is &lt;mask&gt;");
* a random token for 10% of the time (e.g., "this movie is great" becomes "this movie is drink");
* the unchanged label token for 10% of the time (e.g., "this movie is great" becomes "this movie is great").

Note that for 10% of 15% time a random token is inserted.
This occasional noise encourages BERT to be less biased towards the masked token (especially when the label token remains unchanged) in its bidirectional context encoding.

We implement the following `MaskLM` class to predict masked tokens
in the masked language model task of BERT pretraining.
The prediction uses a one-hidden-layer MLP (`self.mlp`).
In forward inference, it takes two inputs:
the encoded result of `BERTEncoder` and the token positions for prediction.
The output is the prediction results at these positions.

<a id="bert-masked-language-modeling-1" name="bert-masked-language-modeling-1"></a>

```python
#@save
class MaskLM(nn.Module):
    """The masked language model task of BERT."""
    def __init__(self, vocab_size, num_hiddens, **kwargs):
        super(MaskLM, self).__init__(**kwargs)
        self.mlp = nn.Sequential(nn.LazyLinear(num_hiddens),
                                 nn.ReLU(),
                                 nn.LayerNorm(num_hiddens),
                                 nn.LazyLinear(vocab_size))

    def forward(self, X, pred_positions):
        num_pred_positions = pred_positions.shape[1]
        pred_positions = pred_positions.reshape(-1)
        batch_size = X.shape[0]
        batch_idx = torch.arange(0, batch_size)
        # Suppose that `batch_size` = 2, `num_pred_positions` = 3, then
        # `batch_idx` is `torch.tensor([0, 0, 0, 1, 1, 1])`
        batch_idx = torch.repeat_interleave(batch_idx, num_pred_positions)
        masked_X = X[batch_idx, pred_positions]
        masked_X = masked_X.reshape((batch_size, num_pred_positions, -1))
        mlm_Y_hat = self.mlp(masked_X)
        return mlm_Y_hat
```

To demonstrate the forward inference of `MaskLM`,
we create its instance `mlm` and initialize it.
Recall that `encoded_X` from the forward inference of `BERTEncoder`
represents 2 BERT input sequences.
We define `mlm_positions` as the 3 indices to predict in either BERT input sequence of `encoded_X`.
The forward inference of `mlm` returns prediction results `mlm_Y_hat`
at all the masked positions `mlm_positions` of `encoded_X`.
For each prediction, the size of the result is equal to the vocabulary size.

<a id="bert-masked-language-modeling-2" name="bert-masked-language-modeling-2"></a>

```python
mlm = MaskLM(vocab_size, num_hiddens)
mlm_positions = torch.tensor([[1, 5, 2], [6, 1, 5]])
mlm_Y_hat = mlm(encoded_X, mlm_positions)
mlm_Y_hat.shape
```

With the ground truth labels `mlm_Y` of the predicted tokens `mlm_Y_hat` under masks,
we can calculate the cross-entropy loss of the masked language model task in BERT pretraining.

<a id="bert-masked-language-modeling-3" name="bert-masked-language-modeling-3"></a>

```python
mlm_Y = torch.tensor([[7, 8, 9], [10, 20, 30]])
loss = nn.CrossEntropyLoss(reduction='none')
mlm_l = loss(mlm_Y_hat.reshape((-1, vocab_size)), mlm_Y.reshape(-1))
mlm_l.shape
```

#### Next Sentence Prediction <a id="subsec_nsp" name="subsec_nsp"></a>

Although masked language modeling is able to encode bidirectional context
for representing words, it does not explicitly model the logical relationship
between text pairs.
To help understand the relationship between two text sequences,
BERT considers a binary classification task, *next sentence prediction*, in its pretraining.
When generating sentence pairs for pretraining,
for half of the time they are indeed consecutive sentences with the label "True";
while for the other half of the time the second sentence is randomly sampled from the corpus with the label "False".

The following `NextSentencePred` class uses a one-hidden-layer MLP
to predict whether the second sentence is the next sentence of the first
in the BERT input sequence.
Due to self-attention in the Transformer encoder,
the BERT representation of the special token “&lt;cls&gt;”
encodes both the two sentences from the input.
Hence, the output layer (`self.output`) of the MLP classifier takes `X` as input,
where `X` is the output of the MLP hidden layer whose input is the encoded “&lt;cls&gt;” token.

<a id="bert-next-sentence-prediction-1" name="bert-next-sentence-prediction-1"></a>

```python
#@save
class NextSentencePred(nn.Module):
    """The next sentence prediction task of BERT."""
    def __init__(self, **kwargs):
        super(NextSentencePred, self).__init__(**kwargs)
        self.output = nn.LazyLinear(2)

    def forward(self, X):
        # `X` shape: (batch size, `num_hiddens`)
        return self.output(X)
```

We can see that the forward inference of an `NextSentencePred` instance
returns binary predictions for each BERT input sequence.

<a id="bert-next-sentence-prediction-2" name="bert-next-sentence-prediction-2"></a>

```python
# Use the `<cls>` token (index 0) as input to NSP
# input_shape for NSP: (batch size, `num_hiddens`)
nsp = NextSentencePred()
nsp_Y_hat = nsp(encoded_X[:, 0, :])
nsp_Y_hat.shape
```

The cross-entropy loss of the 2 binary classifications can also be computed.

<a id="bert-next-sentence-prediction-3" name="bert-next-sentence-prediction-3"></a>

```python
nsp_y = torch.tensor([0, 1])
nsp_l = loss(nsp_Y_hat, nsp_y)
nsp_l.shape
```

It is noteworthy that all the labels in both the aforementioned pretraining tasks
can be trivially obtained from the pretraining corpus without manual labeling effort.
The original BERT has been pretrained on the concatenation of BookCorpus (Zhu et al., 2015)
and English Wikipedia.
These two text corpora are huge:
they have 800 million words and 2.5 billion words, respectively.

### Putting It All Together <a id="putting-it-all-together-2" name="putting-it-all-together-2"></a>

When pretraining BERT, the final loss function is a linear combination of
both the loss functions for masked language modeling and next sentence prediction.
Now we can define the `BERTModel` class by instantiating the three classes
`BERTEncoder`, `MaskLM`, and `NextSentencePred`.
The forward inference returns the encoded BERT representations `encoded_X`,
predictions of masked language modeling `mlm_Y_hat`,
and next sentence predictions `nsp_Y_hat`.

<a id="bert-putting-it-all-together" name="bert-putting-it-all-together"></a>

```python
#@save
class BERTModel(nn.Module):
    """The BERT model."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, 
                 num_heads, num_blks, dropout, max_len=1000):
        super(BERTModel, self).__init__()
        self.encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens,
                                   num_heads, num_blks, dropout,
                                   max_len=max_len)
        self.hidden = nn.Sequential(nn.LazyLinear(num_hiddens),
                                    nn.Tanh())
        self.mlm = MaskLM(vocab_size, num_hiddens)
        self.nsp = NextSentencePred()

    def forward(self, tokens, segments, valid_lens=None, pred_positions=None):
        encoded_X = self.encoder(tokens, segments, valid_lens)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # The hidden layer of the MLP classifier for next sentence prediction.
        # 0 is the index of the '<cls>' token
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:, 0, :]))
        return encoded_X, mlm_Y_hat, nsp_Y_hat
```

### Summary <a id="summary-8" name="summary-8"></a>

* Word embedding models such as word2vec and GloVe are context-independent. They assign the same pretrained vector to the same word regardless of the context of the word (if any). It is hard for them to handle well polysemy or complex semantics in natural languages.
* For context-sensitive word representations such as ELMo and GPT, representations of words depend on their contexts.
* ELMo encodes context bidirectionally but uses task-specific architectures (however, it is practically non-trivial to craft a specific architecture for every natural language processing task); while GPT is task-agnostic but encodes context left-to-right.
* BERT combines the best of both worlds: it encodes context bidirectionally and requires minimal architecture changes for a wide range of natural language processing tasks.
* The embeddings of the BERT input sequence are the sum of the token embeddings, segment embeddings, and positional embeddings.
* Pretraining BERT is composed of two tasks: masked language modeling and next sentence prediction. The former is able to encode bidirectional context for representing words, while the latter explicitly models the logical relationship between text pairs.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. All other things being equal, will a masked language model require more or fewer pretraining steps to converge than a left-to-right language model? Why?
1. In the original implementation of BERT, the positionwise feed-forward network in `BERTEncoder` (via `d2l.TransformerEncoderBlock`) and the fully connected layer in `MaskLM` both use the Gaussian error linear unit (GELU) (Hendrycks & Gimpel, 2016) as the activation function. Research into the difference between GELU and ReLU.
1. `MaskLM` applies its MLP only at the positions in `pred_positions`. For
   the instances `encoder` and `mlm` of this section, count the
   multiply-adds per token of one `d2l.TransformerEncoderBlock`, ignoring
   the attention scores and the normalization layers, and of the MLP of
   `MaskLM`. If 15% of the positions are predicted, what fraction of the
   forward computation of the encoder and `MaskLM` together does gathering
   these positions save, compared with applying the MLP at every position?
1. The text claims that GPT gives "bank" the same representation in
   "i went to the bank to deposit cash" and "i went to the bank to sit
   down". `BERTEncoder` becomes causal without any change to its code when
   it receives a `valid_lens` of shape (batch size, sequence length) whose
   rows are $1, 2, \ldots, T$. Position $t$ then attends only to positions
   up to $t$, as in the decoder of [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer).
    1. Map the words of both sentences to indices with a small vocabulary
       of your own, build the inputs with `get_tokens_and_segments`, and
       encode both with the untrained `encoder`, dropout disabled, once with
       `valid_lens` set to `None` and once with the causal `valid_lens`.
    1. In each case, report the largest absolute difference between the
       two encodings of "bank" and between the two encodings of the last
       word.
    1. Explain why the result does not depend on the parameter values, so
       that no training is needed to confirm the claim.
1. Suppose that, instead of corrupting the input, we train `BERTEncoder` to
   predict every input token $x\_t$ from the encoding at position $t$, and
   prevent each query from attending to its own key, so that position $t$
   cannot read $x\_t$ through attention.
    1. Show that $x\_t$ still reaches the encoding at position $t$ within a
       single `d2l.TransformerEncoderBlock`. Which component carries it?
    1. Remove that component as well. Show that with two blocks $x\_t$
       reaches the encoding at position $t$ again, and give the path.
    1. Explain why replacing $x\_t$ by `<mask>` in the input blocks every
       such path, and why the causal mask of GPT blocks them when position
       $t$ predicts $x\_{t+1}$.

[Discussions](https://d2l.discourse.group/t/1490)

## The Dataset for Pretraining BERT <a id="sec_bert-dataset" name="sec_bert-dataset"></a>

To pretrain the BERT model as implemented in [Bidirectional Encoder Representations from Transformers (BERT)](#sec_bert),
we need to generate the dataset in the ideal format to facilitate
the two pretraining tasks:
masked language modeling and next sentence prediction.
On the one hand,
the original BERT model is pretrained on the concatenation of
two huge corpora BookCorpus and English Wikipedia (see [Pretraining Tasks](#subsec_bert_pretraining_tasks)),
making it hard to run for most readers of this book.
On the other hand,
the off-the-shelf pretrained BERT model
may not fit for applications from specific domains like medicine.
Thus, it is getting popular to pretrain BERT on a customized dataset.
To facilitate the demonstration of BERT pretraining,
we use a smaller corpus WikiText-2 (Merity et al., 2016).

Comparing with the PTB dataset used for pretraining word2vec in [The Dataset for Pretraining Word Embeddings](#sec_word2vec_data),
WikiText-2 (i) retains the original punctuation, making it suitable for next sentence prediction; (ii) retains the original case and numbers; (iii) is over twice larger.

<a id="bert-dataset-the-dataset-for-pretraining-bert-1" name="bert-dataset-the-dataset-for-pretraining-bert-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="bert-dataset-the-dataset-for-pretraining-bert-3" name="bert-dataset-the-dataset-for-pretraining-bert-3"></a>

```python
import os
import random
```

In the WikiText-2 dataset,
each line represents a paragraph where
space is inserted between any punctuation and its preceding token.
Paragraphs with at least two sentences are retained.
To split sentences, we only use the period as the delimiter for simplicity.
We leave discussions of more complex sentence splitting techniques in the exercises
at the end of this section.

<a id="bert-dataset-the-dataset-for-pretraining-bert-2" name="bert-dataset-the-dataset-for-pretraining-bert-2"></a>

```python
#@save
WIKITEXT_2_URL = ('https://huggingface.co/datasets/Salesforce/wikitext/'
                  'resolve/main/wikitext-2-v1/train-00000-of-00001.parquet')
WIKITEXT_2_SHA1 = '98ee727e59fcc34fddaadae93e15b1f8ed5561a4'

#@save
def _read_wiki(data_dir=None):
    import contextlib
    import io
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()):
        fname = d2l.download(WIKITEXT_2_URL, folder='../data',
                              sha1_hash=WIKITEXT_2_SHA1)
    lines = pd.read_parquet(fname)['text'].tolist()
    # Uppercase letters are converted to lowercase ones
    paragraphs = [line.strip().lower().split(' . ')
                  for line in lines if len(line.split(' . ')) >= 2]
    random.shuffle(paragraphs)
    return paragraphs
```

### Defining Helper Functions for Pretraining Tasks <a id="defining-helper-functions-for-pretraining-tasks" name="defining-helper-functions-for-pretraining-tasks"></a>

In the following,
we begin by implementing helper functions for the two BERT pretraining tasks:
next sentence prediction and masked language modeling.
These helper functions will be invoked later
when transforming the raw text corpus
into the dataset of the ideal format to pretrain BERT.

#### Generating the Next Sentence Prediction Task <a id="generating-the-next-sentence-prediction-task" name="generating-the-next-sentence-prediction-task"></a>

According to descriptions of [Next Sentence Prediction](#subsec_nsp),
the `_get_next_sentence` function generates a training example
for the binary classification task.

<a id="bert-dataset-generating-the-next-sentence-prediction-task-1" name="bert-dataset-generating-the-next-sentence-prediction-task-1"></a>

```python
#@save
def _get_next_sentence(sentence, next_sentence, paragraphs):
    if random.random() < 0.5:
        is_next = True
    else:
        # `paragraphs` is a list of lists of lists
        next_sentence = random.choice(random.choice(paragraphs))
        is_next = False
    return sentence, next_sentence, is_next
```

The following function generates training examples for next sentence prediction
from the input `paragraph` by invoking the `_get_next_sentence` function.
Here `paragraph` is a list of sentences, where each sentence is a list of tokens.
The argument `max_len` specifies the maximum length of a BERT input sequence during pretraining.

<a id="bert-dataset-generating-the-next-sentence-prediction-task-2" name="bert-dataset-generating-the-next-sentence-prediction-task-2"></a>

```python
#@save
def _get_nsp_data_from_paragraph(paragraph, paragraphs, vocab, max_len):
    nsp_data_from_paragraph = []
    for i in range(len(paragraph) - 1):
        tokens_a, tokens_b, is_next = _get_next_sentence(
            paragraph[i], paragraph[i + 1], paragraphs)
        # Consider 1 '<cls>' token and 2 '<sep>' tokens
        if len(tokens_a) + len(tokens_b) + 3 > max_len:
            continue
        tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
        nsp_data_from_paragraph.append((tokens, segments, is_next))
    return nsp_data_from_paragraph
```

#### Generating the Masked Language Modeling Task <a id="subsec_prepare_mlm_data" name="subsec_prepare_mlm_data"></a>

In order to generate training examples
for the masked language modeling task
from a BERT input sequence,
we define the following `_replace_mlm_tokens` function.
In its inputs, `tokens` is a list of tokens representing a BERT input sequence,
`candidate_pred_positions` is a list of token indices of the BERT input sequence
excluding those of special tokens (special tokens are not predicted in the masked language modeling task),
and `num_mlm_preds` indicates the number of predictions (recall 15% random tokens to predict).
Following the definition of the masked language modeling task in [Masked Language Modeling](#subsec_mlm),
at each prediction position, the input may be replaced by
a special “&lt;mask&gt;” token or a random token, or remain unchanged.
In the end, the function returns the input tokens after possible replacement,
the token indices where predictions take place and labels for these predictions.

<a id="bert-dataset-generating-the-masked-language-modeling-task-1" name="bert-dataset-generating-the-masked-language-modeling-task-1"></a>

```python
#@save
def _replace_mlm_tokens(tokens, candidate_pred_positions, num_mlm_preds,
                        vocab):
    # For the input of a masked language model, make a new copy of tokens and
    # replace some of them by '<mask>' or random tokens
    mlm_input_tokens = [token for token in tokens]
    pred_positions_and_labels = []
    # Shuffle for getting 15% random tokens for prediction in the masked
    # language modeling task
    random.shuffle(candidate_pred_positions)
    for mlm_pred_position in candidate_pred_positions:
        if len(pred_positions_and_labels) >= num_mlm_preds:
            break
        masked_token = None
        # 80% of the time: replace the word with the '<mask>' token
        if random.random() < 0.8:
            masked_token = '<mask>'
        else:
            # 10% of the time: keep the word unchanged
            if random.random() < 0.5:
                masked_token = tokens[mlm_pred_position]
            # 10% of the time: replace the word with a random word
            else:
                masked_token = random.choice(vocab.idx_to_token)
        mlm_input_tokens[mlm_pred_position] = masked_token
        pred_positions_and_labels.append(
            (mlm_pred_position, tokens[mlm_pred_position]))
    return mlm_input_tokens, pred_positions_and_labels
```

By invoking the aforementioned `_replace_mlm_tokens` function,
the following function takes a BERT input sequence (`tokens`)
as an input and returns indices of the input tokens
(after possible token replacement as described in [Masked Language Modeling](#subsec_mlm)),
the token indices where predictions take place,
and label indices for these predictions.

<a id="bert-dataset-generating-the-masked-language-modeling-task-2" name="bert-dataset-generating-the-masked-language-modeling-task-2"></a>

```python
#@save
def _get_mlm_data_from_tokens(tokens, vocab):
    candidate_pred_positions = []
    # `tokens` is a list of strings
    for i, token in enumerate(tokens):
        # Special tokens are not predicted in the masked language modeling
        # task
        if token in ['<cls>', '<sep>']:
            continue
        candidate_pred_positions.append(i)
    # 15% of random tokens are predicted in the masked language modeling task
    num_mlm_preds = max(1, round(len(tokens) * 0.15))
    mlm_input_tokens, pred_positions_and_labels = _replace_mlm_tokens(
        tokens, candidate_pred_positions, num_mlm_preds, vocab)
    pred_positions_and_labels = sorted(pred_positions_and_labels,
                                       key=lambda x: x[0])
    pred_positions = [v[0] for v in pred_positions_and_labels]
    mlm_pred_labels = [v[1] for v in pred_positions_and_labels]
    return vocab[mlm_input_tokens], pred_positions, vocab[mlm_pred_labels]
```

### Transforming Text into the Pretraining Dataset <a id="transforming-text-into-the-pretraining-dataset" name="transforming-text-into-the-pretraining-dataset"></a>

Now we are almost ready to customize a `Dataset` class for pretraining BERT.
Before that, 
we still need to define a helper function `_pad_bert_inputs`
to append the special “&lt;pad&gt;” tokens to the inputs.
Its argument `examples` contain the outputs from the helper functions `_get_nsp_data_from_paragraph` and `_get_mlm_data_from_tokens` for the two pretraining tasks.

<a id="bert-dataset-transforming-text-into-the-pretraining-dataset-1" name="bert-dataset-transforming-text-into-the-pretraining-dataset-1"></a>

```python
#@save
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens,  = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(torch.tensor(token_ids + [vocab['<pad>']] * (
            max_len - len(token_ids)), dtype=torch.long))
        all_segments.append(torch.tensor(segments + [0] * (
            max_len - len(segments)), dtype=torch.long))
        # `valid_lens` excludes count of '<pad>' tokens
        valid_lens.append(torch.tensor(len(token_ids), dtype=torch.float32))
        all_pred_positions.append(torch.tensor(pred_positions + [0] * (
            max_num_mlm_preds - len(pred_positions)), dtype=torch.long))
        # Predictions of padded tokens will be filtered out in the loss via
        # multiplication of 0 weights
        all_mlm_weights.append(
            torch.tensor([1.0] * len(mlm_pred_label_ids) + [0.0] * (
                max_num_mlm_preds - len(pred_positions)),
                dtype=torch.float32))
        all_mlm_labels.append(torch.tensor(mlm_pred_label_ids + [0] * (
            max_num_mlm_preds - len(mlm_pred_label_ids)), dtype=torch.long))
        nsp_labels.append(torch.tensor(is_next, dtype=torch.long))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)
```

Putting the helper functions for
generating training examples of the two pretraining tasks,
and the helper function for padding inputs together,
we customize the following `_WikiTextDataset` class as the WikiText-2 dataset for pretraining BERT.
By implementing the `__getitem__ `function,
we can arbitrarily access the pretraining (masked language modeling and next sentence prediction) examples 
generated from a pair of sentences from the WikiText-2 corpus.

The original BERT model uses WordPiece embeddings whose vocabulary size is 30000 (Wu et al., 2016).
The tokenization method of WordPiece is a slight modification of
the original byte pair encoding algorithm in [Byte Pair Encoding](#subsec_Byte_Pair_Encoding).
For simplicity, we use the `d2l.tokenize` function for tokenization.
Infrequent tokens that appear less than five times are filtered out.

<a id="bert-dataset-transforming-text-into-the-pretraining-dataset-2" name="bert-dataset-transforming-text-into-the-pretraining-dataset-2"></a>

```python
#@save
class _WikiTextDataset(torch.utils.data.Dataset):
    def __init__(self, paragraphs, max_len):
        # Input `paragraphs[i]` is a list of sentence strings representing a
        # paragraph; while output `paragraphs[i]` is a list of sentences
        # representing a paragraph, where each sentence is a list of tokens
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # Get data for the next sentence prediction task
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # Get data for the masked language model task
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                      + (segments, is_next))
                     for tokens, segments, is_next in examples]
        # Pad inputs
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx], self.all_pred_positions[idx],
                self.all_mlm_weights[idx], self.all_mlm_labels[idx],
                self.nsp_labels[idx])

    def __len__(self):
        return len(self.all_token_ids)
```

By using the `_read_wiki` function and the `_WikiTextDataset` class,
we define the following `load_data_wiki` to download the WikiText-2 dataset
and generate pretraining examples from it.

<a id="bert-dataset-transforming-text-into-the-pretraining-dataset-3" name="bert-dataset-transforming-text-into-the-pretraining-dataset-3"></a>

```python
#@save
def load_data_wiki(batch_size, max_len):
    """Load the WikiText-2 dataset."""
    num_workers = d2l.get_dataloader_workers()
    paragraphs = _read_wiki()
    train_set = _WikiTextDataset(paragraphs, max_len)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                        shuffle=True, num_workers=num_workers)
    return train_iter, train_set.vocab
```

Setting the batch size to 512 and the maximum length of a BERT input sequence to be 64,
we print out the shapes of a minibatch of BERT pretraining examples.
Note that in each BERT input sequence,
$10$ ($64 \times 0.15$) positions are predicted for the masked language modeling task.

<a id="bert-dataset-transforming-text-into-the-pretraining-dataset-4" name="bert-dataset-transforming-text-into-the-pretraining-dataset-4"></a>

```python
batch_size, max_len = 512, 64
train_iter, vocab = load_data_wiki(batch_size, max_len)

for (tokens_X, segments_X, valid_lens_x, pred_positions_X, mlm_weights_X,
     mlm_Y, nsp_y) in train_iter:
    print(tokens_X.shape, segments_X.shape, valid_lens_x.shape)
    print(pred_positions_X.shape, mlm_weights_X.shape, mlm_Y.shape,
          nsp_y.shape)
    break
```

In the end, let's take a look at the vocabulary size.
Even after filtering out infrequent tokens,
it is still over twice larger than that of the PTB dataset.

<a id="bert-dataset-transforming-text-into-the-pretraining-dataset-5" name="bert-dataset-transforming-text-into-the-pretraining-dataset-5"></a>

```python
len(vocab)
```

### Summary <a id="summary-9" name="summary-9"></a>

* Comparing with the PTB dataset, the WikiText-2 dataset retains the original punctuation, case and numbers, and is over twice larger.
* We can arbitrarily access the pretraining (masked language modeling and next sentence prediction) examples generated from a pair of sentences from the WikiText-2 corpus.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. For simplicity, the period is used as the only delimiter for splitting sentences. Try other sentence splitting techniques, such as the spaCy and NLTK. Take NLTK as an example. You need to install NLTK first: `pip install nltk`. In the code, first `import nltk`. Then, download the Punkt sentence tokenizer: `nltk.download('punkt')`. To split sentences such as `sentences = 'This is great ! Why not ?'`, invoking `nltk.tokenize.sent_tokenize(sentences)` will return a list of two sentence strings: `['This is great !', 'Why not ?']`.
1. What is the vocabulary size if we do not filter out any infrequent token?
1. `_get_nsp_data_from_paragraph` drops a sentence pair whose BERT input
   sequence would be longer than `max_len` tokens instead of truncating it.
    1. For `max_len` = 64, compute the fraction of candidate sentence pairs
       that are dropped and the fraction of all their tokens that the
       dropped pairs contain. Repeat for `max_len` = 128.
    1. Which sentences are underrepresented in the resulting pretraining
       data? Modify the function so that it removes tokens from the end of
       the longer sentence until the pair fits, and report the number of
       examples for `max_len` = 64.
1. Every BERT input sequence is padded to `max_len` = 64 tokens and every
   example to 10 masked language modeling predictions.
    1. From the lists `valid_lens` and `all_mlm_weights` of
       `_WikiTextDataset`, compute the fraction of token positions that hold
       `<pad>` and the fraction of prediction slots whose weight is zero.
    1. Self-attention over $n$ positions computes $n^2$ attention scores.
       Estimate the fraction of attention scores that involve a padded
       position.
    1. Sort the examples by length and group them into minibatches of 512,
       each padded only to its longest sequence. Compute the fraction of
       attention scores that involve a padded position in this scheme.
1. `_get_next_sentence` draws the second sentence of a negative example by
   choosing a paragraph uniformly at random and then a sentence of that
   paragraph uniformly at random.
    1. With $P$ paragraphs in the corpus, what is the probability of drawing
       a given sentence of a paragraph with $n$ sentences? Compare with
       drawing uniformly from all sentences of the corpus.
    1. From `paragraphs`, compute the average number of sentences of the
       paragraph that the second sentence comes from, for positive and for
       negative examples.
    1. The two sentences of a negative example almost always come from
       different articles. Explain how a classifier can then solve next
       sentence prediction without checking whether the second sentence
       follows the first, and propose negative examples that remove this
       shortcut.

[Discussions](https://d2l.discourse.group/t/1496)

## Pretraining BERT <a id="sec_bert-pretraining" name="sec_bert-pretraining"></a>

With the BERT model implemented in [Bidirectional Encoder Representations from Transformers (BERT)](#sec_bert)
and the pretraining examples generated from the WikiText-2 dataset in [The Dataset for Pretraining BERT](#sec_bert-dataset), we will pretrain BERT on the WikiText-2 dataset in this section.

<a id="bert-pretraining-pretraining-bert-1" name="bert-pretraining-pretraining-bert-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

To start, we load the WikiText-2 dataset as minibatches
of pretraining examples for masked language modeling and next sentence prediction.
The batch size is 512 and the maximum length of a BERT input sequence is 64.
Note that in the original BERT model, the maximum length is 512.

<a id="bert-pretraining-pretraining-bert-2" name="bert-pretraining-pretraining-bert-2"></a>

```python
batch_size, max_len = 512, 64
train_iter, vocab = d2l.load_data_wiki(batch_size, max_len)
```

### Pretraining BERT <a id="pretraining-bert" name="pretraining-bert"></a>

The original BERT has two versions of different model sizes (Devlin et al., 2018).
The base model ($\textrm{BERT}\_{\textrm{BASE}}$) uses 12 layers (Transformer encoder blocks)
with 768 hidden units (hidden size) and 12 self-attention heads.
The large model ($\textrm{BERT}\_{\textrm{LARGE}}$) uses 24 layers
with 1024 hidden units and 16 self-attention heads.
Notably, the former has 110 million parameters while the latter has 340 million parameters.
For demonstration with ease,
we define a small BERT, using 2 layers, 128 hidden units, and 2 self-attention heads.

<a id="bert-pretraining-pretraining-bert-2-1" name="bert-pretraining-pretraining-bert-2-1"></a>

```python
net = d2l.BERTModel(len(vocab), num_hiddens=128, 
                    ffn_num_hiddens=256, num_heads=2, num_blks=2, dropout=0.2)
devices = d2l.try_all_gpus()
# Use reduction='none' so per-token losses can be masked properly below.
loss = nn.CrossEntropyLoss(reduction='none')
```

Before defining the training loop,
we define a helper function `_get_batch_loss_bert`.
Given the shard of training examples,
this function computes the loss for both the masked language modeling and next sentence prediction tasks.
Note that the final loss of BERT pretraining
is just the sum of both the masked language modeling loss
and the next sentence prediction loss.

<a id="bert-pretraining-pretraining-bert-2-2" name="bert-pretraining-pretraining-bert-2-2"></a>

```python
#@save
def _get_batch_loss_bert(net, loss, vocab_size, tokens_X,
                         segments_X, valid_lens_x,
                         pred_positions_X, mlm_weights_X,
                         mlm_Y, nsp_y):
    # Forward pass
    _, mlm_Y_hat, nsp_Y_hat = net(tokens_X, segments_X,
                                  valid_lens_x.reshape(-1),
                                  pred_positions_X)
    # Compute masked language model loss (mask per-token losses before summing)
    mlm_l = loss(mlm_Y_hat.reshape(-1, vocab_size), mlm_Y.reshape(-1)) *\
    mlm_weights_X.reshape(-1)
    mlm_l = mlm_l.sum() / (mlm_weights_X.sum() + 1e-8)
    # Compute next sentence prediction loss
    nsp_l = loss(nsp_Y_hat, nsp_y).mean()
    l = mlm_l + nsp_l
    return mlm_l, nsp_l, l
```

Invoking the two aforementioned helper functions,
the following `train_bert` function
defines the procedure to pretrain BERT (`net`) on the WikiText-2 (`train_iter`) dataset.
Training BERT can take very long.
Instead of specifying the number of epochs for training
as in the `train_ch13` function (see [Image Augmentation](28_chapter_computer-vision.md#sec_image_augmentation)),
the input `num_steps` of the following function
specifies the number of iteration steps for training.

<a id="bert-pretraining-pretraining-bert-2-3" name="bert-pretraining-pretraining-bert-2-3"></a>

```python
def train_bert(train_iter, net, loss, vocab_size, devices, num_steps):
    net(*next(iter(train_iter))[:4])
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    trainer = torch.optim.Adam(net.parameters(), lr=1e-4)
    step, timer = 0, d2l.Timer()
    animator = d2l.Animator(xlabel='step', ylabel='loss',
                            xlim=[1, num_steps], legend=['mlm', 'nsp'])
    # Sum of masked language modeling losses, sum of next sentence prediction
    # losses, no. of sentence pairs, count
    metric = d2l.Accumulator(4)
    num_steps_reached = False
    while step < num_steps and not num_steps_reached:
        for tokens_X, segments_X, valid_lens_x, pred_positions_X,\
            mlm_weights_X, mlm_Y, nsp_y in train_iter:
            tokens_X = tokens_X.to(devices[0])
            segments_X = segments_X.to(devices[0])
            valid_lens_x = valid_lens_x.to(devices[0])
            pred_positions_X = pred_positions_X.to(devices[0])
            mlm_weights_X = mlm_weights_X.to(devices[0])
            mlm_Y, nsp_y = mlm_Y.to(devices[0]), nsp_y.to(devices[0])
            trainer.zero_grad()
            timer.start()
            mlm_l, nsp_l, l = _get_batch_loss_bert(
                net, loss, vocab_size, tokens_X, segments_X, valid_lens_x,
                pred_positions_X, mlm_weights_X, mlm_Y, nsp_y)
            l.backward()
            trainer.step()
            metric.add(mlm_l, nsp_l, tokens_X.shape[0], 1)
            timer.stop()
            animator.add(step + 1,
                         (metric[0] / metric[3], metric[1] / metric[3]))
            step += 1
            if step == num_steps:
                num_steps_reached = True
                break

    print(f'MLM loss {metric[0] / metric[3]:.3f}, '
          f'NSP loss {metric[1] / metric[3]:.3f}')
    print(f'{metric[2] / timer.sum():.1f} sentence pairs/sec on '
          f'{str(devices)}')
```

We can plot both the masked language modeling loss and the next sentence prediction loss
during BERT pretraining.
The 50-step run below is a mechanics-only smoke test for the training loop;
it is intentionally too short to produce a converged BERT model or meaningful downstream representations.

<a id="bert-pretraining-pretraining-bert-2-4" name="bert-pretraining-pretraining-bert-2-4"></a>

```python
train_bert(train_iter, net, loss, len(vocab), devices, 50)
```

### Representing Text with BERT <a id="representing-text-with-bert" name="representing-text-with-bert"></a>

After pretraining BERT,
we can use it to represent single text, text pairs, or any token in them.
The following function returns the BERT (`net`) representations for all tokens
in `tokens_a` and `tokens_b`.

<a id="bert-pretraining-representing-text-with-bert-1" name="bert-pretraining-representing-text-with-bert-1"></a>

```python
def get_bert_encoding(net, tokens_a, tokens_b=None):
    tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
    token_ids = torch.tensor(vocab[tokens], device=devices[0]).unsqueeze(0)
    segments = torch.tensor(segments, device=devices[0]).unsqueeze(0)
    valid_len = torch.tensor(len(tokens), device=devices[0]).unsqueeze(0)
    encoded_X, _, _ = net(token_ids, segments, valid_len)
    return encoded_X
```

Consider the sentence "a crane is flying".
Recall the input representation of BERT as discussed in [Input Representation](#subsec_bert_input_rep).
After inserting special tokens “&lt;cls&gt;” (used for classification)
and “&lt;sep&gt;” (used for separation),
the BERT input sequence has a length of six.
Since zero is the index of the “&lt;cls&gt;” token,
`encoded_text[:, 0, :]` is the BERT representation of the entire input sentence.
To evaluate the polysemy token "crane",
we also print out the first three elements of the BERT representation of the token.

<a id="bert-pretraining-representing-text-with-bert-2" name="bert-pretraining-representing-text-with-bert-2"></a>

```python
tokens_a = ['a', 'crane', 'is', 'flying']
encoded_text = get_bert_encoding(net, tokens_a)
# Tokens: '<cls>', 'a', 'crane', 'is', 'flying', '<sep>'
encoded_text_cls = encoded_text[:, 0, :]
encoded_text_crane = encoded_text[:, 2, :]
encoded_text.shape, encoded_text_cls.shape, encoded_text_crane[0][:3]
```

Now consider a sentence pair
"a crane driver came" and "he just left".
Similarly, `encoded_pair[:, 0, :]` is the encoded result of the entire sentence pair from the pretrained BERT.
Note that the first three elements of the polysemy token "crane" are different from those when the context is different.
This supports that BERT representations are context-sensitive.

<a id="bert-pretraining-representing-text-with-bert-3" name="bert-pretraining-representing-text-with-bert-3"></a>

```python
tokens_a, tokens_b = ['a', 'crane', 'driver', 'came'], ['he', 'just', 'left']
encoded_pair = get_bert_encoding(net, tokens_a, tokens_b)
# Tokens: '<cls>', 'a', 'crane', 'driver', 'came', '<sep>', 'he', 'just',
# 'left', '<sep>'
encoded_pair_cls = encoded_pair[:, 0, :]
encoded_pair_crane = encoded_pair[:, 2, :]
encoded_pair.shape, encoded_pair_cls.shape, encoded_pair_crane[0][:3]
```

In [Natural Language Processing: Applications](26_chapter_natural-language-processing-applications.md#chap_nlp_app), we will fine-tune a pretrained BERT model
for downstream natural language processing applications.

### Summary <a id="summary-10" name="summary-10"></a>

* The original BERT has two versions, where the base model has 110 million parameters and the large model has 340 million parameters.
* After pretraining BERT, we can use it to represent single text, text pairs, or any token in them.
* In the experiment, the same token has different BERT representation when their contexts are different. This supports that BERT representations are context-sensitive.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. In the experiment, we can see that the masked language modeling loss is significantly higher than the next sentence prediction loss. Why?
1. Set the maximum length of a BERT input sequence to be 512 (same as the original BERT model). Use the configurations of the original BERT model such as $\textrm{BERT}\_{\textrm{LARGE}}$. Do you encounter any error when running this section? Why?
1. The text quotes 110 million parameters for
   $\textrm{BERT}\_{\textrm{BASE}}$ and 340 million for
   $\textrm{BERT}\_{\textrm{LARGE}}$.
    1. Write the number of parameters of `BERTEncoder` as a function of the
       vocabulary size $V$, the hidden size $H$, the hidden size $F$ of the
       positionwise feed-forward network, the number of blocks $L$, and
       `max_len`. Note that its attention projections have biases.
    1. Evaluate the function for both models with $V = 30000$,
       `max_len` = 512, and $F = 4H$, and compare with the quoted numbers.
    1. Count the parameters of `net` in this section with code. What
       fraction lies in the token embedding and in the output layer of
       `MaskLM`? How many parameters would tying the output weights of
       `MaskLM` to the token embedding save?
1. The section compares the first three elements of the encoding of
   "crane" in two contexts and concludes that BERT representations are
   context-sensitive.
    1. Encode "a crane is flying" twice with `get_bert_encoding` and compare
       the two encodings of "crane". If they differ, find the cause and fix
       it.
    1. Construct a freshly initialized `BERTModel` with the same
       hyperparameters as `net`. For both models, compute the cosine
       similarity between the encodings of "crane" in the two contexts of
       this section.
    1. What does the comparison of this section show about pretraining, and
       what does it not show? Design a comparison with several sentences
       for each meaning of "crane" that tests whether pretraining made the
       encodings depend on the meaning, run it on `net`, and report the
       result.
1. `_WikiTextDataset` draws the masked positions of every example once,
   when the dataset is built, so that every pass over the data repeats the
   same masks.
    1. How many passes over the dataset does the 50-step run of this
       section make? Could drawing new masks every time an example is
       loaded change its result?
    1. Implement such dynamic masking (Liu et al., 2019) by
       calling `_get_mlm_data_from_tokens` in `__getitem__`. Train once
       with static and once with dynamic masking for about ten passes over
       the data. For each model, report the masked language modeling loss
       at the end of training and on the same 5,000 examples with newly
       drawn masks.
    1. Explain the differences among the four numbers.

[Discussions](https://d2l.discourse.group/t/1497)
