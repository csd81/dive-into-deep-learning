# Encoders, Embeddings and Retrieval <a id="chap_lm_encoders" name="chap_lm_encoders"></a>

## Table of Contents

- [Resources and Further Reading](#resources-and-further-reading)
- [Word Embeddings](#sec_lm_word_embeddings)
  - [Co-occurrence Counts and Human Ratings](#subsec_lm_cooccurrence)
    - [A Slice of WikiText-103](#a-slice-of-wikitext-103)
    - [The Count Matrix](#the-count-matrix)
    - [Human Similarity Ratings](#human-similarity-ratings)
  - [Skip-Gram with Negative Sampling](#subsec_negative-sampling)
    - [The word2vec Recipe](#subsec_lm_word2vec_recipe)
    - [Training](#training)
  - [Factorizing Co-occurrence Statistics](#subsec_lm_sgns_pmi)
    - [A Toy Corpus](#a-toy-corpus)
    - [Positive PMI and the Truncated SVD](#positive-pmi-and-the-truncated-svd)
    - [GloVe](#glove)
    - [Trained Scores and Shifted PMI](#trained-scores-and-shifted-pmi)
  - [Evaluating Word Vectors](#subsec_lm_we_eval)
    - [Methods and Settings](#methods-and-settings)
    - [Nearest Neighbors](#nearest-neighbors)
    - [Analogies](#analogies)
    - [Bias](#bias)
  - [Static Vectors and a Language Model's Table](#subsec_lm_static_vs_table)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Pretrained Encoders](#sec_lm_bert)
  - [A Released Masked-Token Encoder](#subsec_lm_bert_encoder)
    - [Token Vectors](#token-vectors)
    - [Masked-Token Prediction](#masked-token-prediction)
    - [The 80/10/10 Corruption](#the-80-10-10-corruption)
    - [Successors of BERT](#successors-of-bert)
    - [Alternating Attention](#alternating-attention)
  - [Sentence and Pair Classification](#subsec_lm_bert_heads)
    - [The Pooled Head](#the-pooled-head)
    - [Fine-Tuning](#subsec_lm_bert_finetune)
    - [Data and Sentence Pairs](#data-and-sentence-pairs)
    - [Seeds and Sample Size](#seeds-and-sample-size)
    - [The Hypothesis-Only Probe](#subsec_lm_bert_hypothesis_only)
  - [Token Tagging](#subsec_lm_bert_tagging)
    - [Words and Sub-Word Tokens](#words-and-sub-word-tokens)
    - [Span F1](#span-f1)
    - [The Token Head](#the-token-head)
    - [Context and the Learning Rate](#context-and-the-learning-rate)
  - [Encoder or Prompted Decoder](#subsec_lm_encoder_vs_decoder)
    - [The Prompted Decoder](#the-prompted-decoder)
    - [Baselines on Word Counts](#baselines-on-word-counts)
    - [Cost per Example](#cost-per-example)
    - [Learning Curves and Crossing Points](#learning-curves-and-crossing-points)
    - [Choice by Situation](#choice-by-situation)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Text Embeddings from Contrastive Training](#sec_lm_text_embeddings)
  - [Pooled Encoder States as Text Vectors](#subsec_lm_emb_pooling)
    - [Pooling and Normalization](#pooling-and-normalization)
    - [Raw Vectors on the Book](#raw-vectors-on-the-book)
    - [Anisotropy](#anisotropy)
  - [Contrastive Training](#subsec_lm_emb_contrastive)
    - [Alignment and Uniformity](#subsec_lm_emb_align_uniform)
    - [Training on Question-Answer Pairs](#subsec_lm_emb_train)
    - [Hard Negatives and False Negatives](#subsec_lm_emb_hardneg)
  - [Trained and Released Embedders on the Book](#subsec_lm_emb_llm)
    - [Released Embedders](#released-embedders)
    - [Comparison on the Book](#comparison-on-the-book)
    - [Geometry after Training](#geometry-after-training)
  - [Smaller Vectors](#subsec_lm_emb_compress)
    - [Truncation and Quantization](#truncation-and-quantization)
  - [Using a Released Embedder](#subsec_lm_emb_practice)
    - [A Library Check](#a-library-check)
    - [Choosing an Embedder](#choosing-an-embedder)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Sparse, Dense and Approximate Retrieval](#sec_lm_retrieval)
  - [The Book as a Corpus](#subsec_lm_book_corpus)
    - [Contents and Cleaning](#contents-and-cleaning)
    - [Measuring Retrieval](#measuring-retrieval)
  - [Word Indexes and BM25](#subsec_lm_bm25)
    - [The Inverted Index](#the-inverted-index)
    - [The BM25 Score](#the-bm25-score)
    - [Tuning on Training Questions](#tuning-on-training-questions)
  - [Dense Retrieval, Fusion and Reranking](#subsec_lm_dense_hybrid)
    - [The Flat Scan](#the-flat-scan)
    - [Fusion](#fusion)
    - [Reranking](#reranking)
    - [Comparing the Retrievers](#comparing-the-retrievers)
  - [Approximate Nearest Neighbors](#subsec_lm_ann)
    - [Inverted Files](#inverted-files)
    - [Product Quantization](#product-quantization)
    - [Navigable Small-World Graphs](#navigable-small-world-graphs)
    - [Measuring the Indexes](#measuring-the-indexes)
  - [The Book Retriever](#subsec_lm_book_retriever)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Retrieval-Augmented Generation](#sec_lm_rag)
  - [A Question Set over the Book](#subsec_lm_book_qa)
  - [The Pipeline and Its Measurements](#subsec_lm_rag_pipeline)
    - [Context Assembly and the Prompt](#context-assembly-and-the-prompt)
    - [A Judge for Free-Text Answers](#a-judge-for-free-text-answers)
  - [Baseline Answers](#baseline-answers)
    - [Checking the Judge](#checking-the-judge)
    - [The Baseline Report](#the-baseline-report)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Failures and Fixes in Retrieval-Augmented Generation](#sec_lm_rag_fixes)
  - [Changing One Stage at a Time](#subsec_lm_rag_stages)
  - [Failures by Stage](#subsec_lm_rag_failures)
  - [Marginalizing over Retrieved Documents](#subsec_lm_rag_marginal)
  - [Cost and Long Context](#cost-and-long-context)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Further Reading](#sec_lm_encoders_fr)
  - [Representations of Passages](#representations-of-passages)
    - [Learned Sparse Vectors](#learned-sparse-vectors)
    - [Late Interaction](#late-interaction)
    - [From a Decoder to an Embedder](#from-a-decoder-to-an-embedder)
    - [Context around a Chunk](#context-around-a-chunk)
    - [Limits of a Single Vector](#limits-of-a-single-vector)
  - [Retrieval and Generation](#retrieval-and-generation)
    - [Training for Retrieval-Augmented Generation](#training-for-retrieval-augmented-generation)
    - [Long Context and Retrieval](#long-context-and-retrieval)
    - [Improving the Pipeline](#improving-the-pipeline)
    - [Evaluating the Pipeline](#evaluating-the-pipeline)

The previous chapter left us able to do a good deal with a released
language model. We can load one, check that it computes on our machine what
its authors computed on theirs, prompt it, and put an error bar on its
score. Two ordinary requests still defeat it. Ask it how this book's old
`load_array` helper decides whether to shuffle its data, and it answers from
whatever it absorbed in training. The answer we will meet is fluent and
wrong, although the paragraph that says so is somewhere in the book. Ask
it to sort the messages of a support desk by topic, ten thousand of them an
hour, and it reads its solved examples again for every message. The first
request needs a way to find a passage. The second needs a model that learns
from labels once and then labels cheaply.

Both requests are met by models that turn text into vectors, so that texts with
similar meanings lie close together. The idea is older than neural networks.
Linguists of the 1950s proposed that a word is known by the company it
keeps, and word2vec made vectors built on that idea cheap to learn from
billions of words. BERT computed a vector for every token from the words on
both sides of it, and a small layer on top turned those vectors into labels.
Contrastive training then taught such *encoders* to place a question next to
the passage that answers it. Encoders still do much of the routine work of
search, filtering and tagging, and once they have found the passage, a
decoder can answer from documents it never saw in training. One old tool
holds its ground through all of this. The word index of a search engine,
which does little more than count the words a question shares with a
passage, turns out to be the hardest baseline to beat on this book.

The chapter moves in three steps. First we compute vectors: for words, from
co-occurrence counts ([Section 19.1](#sec_lm_word_embeddings)); for tokens in
context, from a pretrained encoder that we fine-tune and set against a
prompted decoder ([Section 19.2](#sec_lm_bert)); and for whole texts, by
contrastive training ([Section 19.3](#sec_lm_text_embeddings)). Then we find
passages with a word index and a vector index together, and ask what an
approximate index gives up for speed ([Section 19.4](#sec_lm_retrieval)). Last we
hand what was found to a generator, and when an answer comes back wrong, we
ask which stage lost it ([Section 19.5](#sec_lm_rag), [Section 19.6](#sec_lm_rag_fixes)).

From the third section on, every experiment runs on one collection: this
book without the Language Models part, cut into passages and paired with
questions whose answers and source passages we know. Language models, not
people, drafted and checked those questions, and [Section 19.5](#sec_lm_rag) says
what that can miss. The `load_array` question is one of them. We follow it
from a search that misses its passage, through a retriever that ranks the
passage first, to a generator that answers it from the page. The corpus,
the retriever and the questions return later in this part; the agents of
[Agents and Tool Use](24_chapter_lm-10-agents.md#chap_lm_agents), for instance, search the book with this retriever
and decide for themselves when to do so.

We start from released encoders and do not pretrain one;
[Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) showed on a small scale how that works. Images,
which the same contrastive methods can place in one space with text, are
left out.

We assume the transformer of [Chapter 11](17_chapter_transformers.md#chap_transformers) and the prompting,
scoring and paired error bars of [Chapter 18](24_chapter_lm-01-pretrained.md#chap_lm_pretrained). We ran the
notebooks on one GPU with 24 GB of memory and the judge that grades answers
on two, but no notebook requires a GPU. The long computations were done once
and their results published with the book. Each notebook fetches them and
recomputes a small part of each as a check; without a GPU it takes a
cheaper path, with fewer examples or a smaller search, and its output says
which. The questions were drafted and checked
through a paid API, and the generator's answers and the judge's verdicts
took hours of GPU time. All of these were recorded once, so the notebooks
replay them and call no API.

## Resources and Further Reading <a id="resources-and-further-reading" name="resources-and-further-reading"></a>

The resources below accompany the sections of this chapter, and each names
the section it goes with. All are freely accessible online. If you read
only three, read the training overview of Sentence Transformers, the Faiss
wiki and Jason Liu's essay on improving a RAG system: between them they
cover how an embedder is trained, how an index is chosen, and how to decide
what to fix next. Methods that build on the chapter without being taught in
it, such as learned sparse retrieval, late interaction and the many ways of
improving a retrieval-augmented pipeline, are collected in
[Further Reading](#sec_lm_encoders_fr).

**Courses**

- [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) opens with word vectors and a first assignment on them, the material of [Section 19.1](#sec_lm_word_embeddings). Its pretraining lecture covers the masked-token encoders of [Section 19.2](#sec_lm_bert), and its lecture on agents, tool use and retrieval-augmented generation the system of [Section 19.5](#sec_lm_rag).
- [Berkeley CS288](https://cal-cs288.github.io/sp26) has lectures on text classification, the task of [Section 19.2](#sec_lm_bert), on retrieval and RAG, and on experimental design, which frames the one-change-at-a-time measurements of [Section 19.6](#sec_lm_rag_fixes).
- [CMU 11-711: Advanced Natural Language Processing](https://cmu-l3.github.io/anlp-spring2026) gives a lecture to retrieval and RAG, with readings on retrieval-based language models that extend [Section 19.4](#sec_lm_retrieval) and [Section 19.5](#sec_lm_rag).

**Illustrated introductions**

- Jay Alammar's [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) draws the sliding window and the negative samples of skip-gram, a picture to read beside [Section 19.1](#sec_lm_word_embeddings).
- His [The Illustrated BERT](https://jalammar.github.io/illustrated-bert/) draws the input layout and the task heads of a masked-token encoder, as [Section 19.2](#sec_lm_bert) uses them.
- The [ModernBERT announcement](https://huggingface.co/blog/modernbert) by the model's authors explains the design of the encoder that [Section 19.2](#sec_lm_bert) uses, including two choices the section leaves out: unpadding and its attention kernels.

**Libraries and their documentation**

- The [Sentence Transformers documentation](https://sbert.net/) and its [training overview](https://sbert.net/docs/sentence_transformer/training_overview.html) describe the library that [Section 19.3](#sec_lm_text_embeddings) checks its derivations against, with the contrastive losses, Matryoshka training and quantized vectors of that section.
- The [Faiss wiki](https://github.com/facebookresearch/faiss/wiki) explains the inverted files, product quantizers and graphs of [Section 19.4](#sec_lm_retrieval), how to name a combination of them, and how to choose one for a collection of a given size.
- [Pyserini](https://github.com/castorini/pyserini) provides BM25 and other word-index baselines with reproducible settings, and [BEIR](https://github.com/beir-cellar/beir) evaluates retrievers on collections of many kinds, the test behind the warning in [Section 19.4](#sec_lm_retrieval) that a dense retriever trained on one collection can fall below BM25 on another.

**Building retrieval-augmented systems**

- Jason Liu's [Systematically Improving Your RAG](https://jxnl.co/writing/2024/05/22/systematically-improving-your-rag/) and Eugene Yan's [Patterns for Building LLM-based Systems and Products](https://eugeneyan.com/writing/llm-patterns/) separate the retrieval and the generation of a pipeline and measure each, the decomposition that [Section 19.5](#sec_lm_rag) and [Section 19.6](#sec_lm_rag_fixes) carry out on the book.
- The Hugging Face cookbook's [Advanced RAG](https://huggingface.co/learn/cookbook/advanced_rag) builds a complete pipeline in one notebook, to set beside the pipeline of [Section 19.5](#sec_lm_rag) and compare stage by stage.

## Word Embeddings <a id="sec_lm_word_embeddings" name="sec_lm_word_embeddings"></a>

The language model of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt) begins with a table that holds one
row of numbers for every token in its vocabulary. Gradient descent filled
that table along with everything else, and we never asked what its rows
mean. Here is a question we could have asked. *Physician* and *doctor* are
different tokens, and nothing in the training said that they are
interchangeable. Do their rows end up close anyway?

Before training there is no reason why they should. Looking up a row is
the same as multiplying the table by a *one-hot* vector, all zeros except
for a one at the word's index. One-hot vectors carry no similarity at all:
any two different words are orthogonal, and *doctor* is as far from
*physician* as from *banana*. Whatever similarity the rows hold, training
put there. In the 1950s the linguists Zellig Harris and J. R. Firth
(Harris, 1954; Firth, 1957) proposed where it could come from: words
that occur in similar contexts tend to mean similar things, or in Firth's
phrase, "you shall know a word by the company it keeps". Physicians and
doctors keep the same company. Both examine patients and write
prescriptions.

The question matters beyond word lists. Later in this chapter, whether
nearby vectors mean related things decides whether a search finds the
passage that answers a question, and word vectors are the smallest case
of that idea. This section asks which statistic of a text a learned word
vector records. It is a rare case in deep learning where we can write
down the answer and then check it. We train the skip-gram model of
word2vec
(Mikolov et al., 2013; Mikolov et al., 2013), which
made word vectors cheap enough to learn from billions of words. We then
work out what its scores converge to (Levy & Goldberg, 2014) and check
the result on a toy corpus of four distinct words and on a slice of
Wikipedia. Two methods that compute vectors from the counts directly show
how much the choice of method matters, and human judgments of which words
are alike serve as the yardstick. The section ends with what no such
vector can do: give one word two meanings.

<a id="word-embeddings-imports" name="word-embeddings-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="word-embeddings-imports-extras" name="word-embeddings-imports-extras"></a>

```python
%%tab pytorch
import collections
import hashlib
import json
import os
import pandas as pd
import scipy.sparse.linalg
import time
import transformers
from safetensors import safe_open
```

The next three cells are setup, and a first reading can skip to
[Co-occurrence Counts and Human Ratings](#subsec_lm_cooccurrence). They fix what every method shares, a
window of five words on each side and vectors of 100 dimensions, and name
the sources of the data. As in [Chapter 18](24_chapter_lm-01-pretrained.md#chap_lm_pretrained), results that
take long to compute are stored: here the 23 runs of
[Evaluating Word Vectors](#subsec_lm_we_eval), which the environment variable
`D2L_RERUN=we-grid` repeats in about ten minutes on one GPU.

<a id="word-embeddings-config" name="word-embeddings-config"></a>

```python
%%tab pytorch
GPU = torch.cuda.is_available()
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to the CPU
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU is assigned, but PyTorch sees none')
device = d2l.try_gpu()
ARTIFACTS = {  # measured result: (registered key, file a regeneration writes)
    'we-grid': ('lm-enc-we-grid-v1', 'lm-enc-we-grid.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN=we-grid regenerates the grid
assert GPU or not RERUN, 'regenerating the grid needs a GPU'
N_WORDS, MIN_COUNT, WINDOW = 3_000_000, 10, 5  # the corpus slice, the window
DIM, K, T_SUB, ALPHA = 100, 5, 1e-4, 0.75  # width, noise words, subsampling
EPOCHS, BATCH, LR = 5, 1024, 2e-3  # SGNS: centers per minibatch, Adam
SEEDS = (0, 1, 2)
TIC = time.time()
print(f'device {device}, RERUN={",".join(sorted(RERUN)) or False}')
```

<a id="word-embeddings-data-hub" name="word-embeddings-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['wikitext-103-raw-train-0'] = (
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/'
    'train-00000-of-00002.parquet',
    '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
d2l.DATA_HUB['wordsim353'] = (  # Finkelstein et al.'s combined ratings
    'https://raw.githubusercontent.com/piskvorky/gensim/'
    '37f90ec121eb7cd401448a947e80953e0c53ccdc/gensim/test/test_data/'
    'wordsim353.tsv', '5207d1bb6dd863994fa4032f48f149bf28a5468e')
d2l.DATA_HUB['simlex999'] = (
    'https://huggingface.co/datasets/Yuti/SimLex-999/resolve/'
    'e87197824261f272ad1e9c02e32db3144bbeb0ca/data/'
    'train-00000-of-00001.parquet',
    'f3b074e2e08f83aa469f2d05c5b789b5ad2d3c49')
d2l.DATA_HUB['lm-enc-we-grid-v1'] = (  # D2L_RERUN=we-grid, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-we-grid-v1.json',
    '8c6bc0c598c8493fa407b3662f7a26472522169e')
```

<a id="word-embeddings-glove-hub" name="word-embeddings-glove-hub"></a>

```python
%%tab pytorch
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')
```

### Co-occurrence Counts and Human Ratings <a id="subsec_lm_cooccurrence" name="subsec_lm_cooccurrence"></a>

The idea that a word is known by its company is called the
*distributional hypothesis*. To use it we must make "company" countable,
so we slide a window over a text and count how often each word occurs
near each other word. We also need a yardstick for the vectors that will
come out of such counts, and it is best fixed before any vector exists.
The standard one is people's judgments of which words are alike.

#### A Slice of WikiText-103 <a id="a-slice-of-wikitext-103" name="a-slice-of-wikitext-103"></a>

Our text is the first three million words of WikiText-103
(Merity et al., 2016), a collection of Wikipedia articles
that the site's editors rated good or featured. We drop headings,
lowercase the text, split it at whitespace and keep the tokens made of
letters, allowing one apostrophe as in *'s*. A line end becomes a break
that no window crosses. Words seen fewer than ten times leave the stream,
as in word2vec, because their rows would be trained on almost nothing.

<a id="word-embeddings-slice" name="word-embeddings-slice"></a>

```python
%%tab pytorch
def check_sha1(path, key):  # d2l.download checks only a cached file
    with open(path, 'rb') as f:
        got = hashlib.sha1(f.read()).hexdigest()
    assert got == d2l.DATA_HUB[key][1], f'{path}: sha1 {got}'
    return path

path = check_sha1(d2l.download('wikitext-103-raw-train-0', os.path.join(
    '..', 'data', 'wikitext-103')), 'wikitext-103-raw-train-0')
lines, n = [], 0
for line in pd.read_parquet(path)['text']:
    line = line.strip().lower()
    if not line or line.startswith('= '):  # an empty line or a heading
        continue
    words = [w for w in line.split() if w.replace("'", '', 1).isalpha()]
    lines.append(words[:N_WORDS - n])
    n += len(lines[-1])
    if n == N_WORDS:
        break
vocab = d2l.Vocab([w for words in lines for w in words], min_freq=MIN_COUNT)
V = len(vocab)
ids = np.concatenate([np.array(vocab[words] + [-1]) for words in lines])
oov = np.mean(ids[ids >= 0] == vocab.unk)
ids = ids[ids != vocab.unk]  # word ids, -1 at each line end
counts = np.bincount(ids[ids >= 0], minlength=V)
print(f'{n:,} tokens in {len(lines):,} lines, '
      f'{len(collections.Counter(w for l in lines for w in l)):,} types\n'
      f'vocabulary {V:,} (count >= {MIN_COUNT}), {oov:.1%} of tokens '
      'outside it')
```

Three million tokens use about 86,000 different words. Only 17,997
vocabulary entries remain at ten occurrences or more, and yet the words
left out make up just 5% of the tokens. A frequency cutoff loses most
word types and few tokens. This is Zipf's law at work
([Word Frequency and Zipf's Law](13_chapter_recurrent-neural-networks.md#subsec_natural-lang-stat)): the frequency of a word falls
roughly as a power of its rank, so a few words make up most of a text.

#### The Count Matrix <a id="the-count-matrix" name="the-count-matrix"></a>

Let $X\_{wo}$ be the number of times that word $o$ occurs within $W = 5$
positions of word $w$. We call $w$ the *center* word and $o$ a *context*
word. Every pair is counted from both ends, so $\mathbf{X}$ is symmetric.
`cooccurrence_counts` builds it as a sparse matrix, one sparse addition
per distance $d = 1, \ldots, W$, and leaves out pairs that straddle a
break.

<a id="word-embeddings-cooccurrence" name="word-embeddings-cooccurrence"></a>

```python
%%tab pytorch
#@save
def cooccurrence_counts(corpus, vocab_size, window=5, weighting='uniform'):
    """Word-context counts within `window` positions as a symmetric
    scipy.sparse.csr_matrix (float64). `corpus` is a 1-D array of word ids
    with -1 at sentence breaks, which no pair crosses; `weighting` is
    'uniform' (each pair counts 1) or 'harmonic' (1/distance)."""
    import scipy.sparse
    if weighting not in ('uniform', 'harmonic'):
        raise ValueError(f'unknown weighting {weighting!r}')
    corpus = np.asarray(corpus)
    sentence = np.cumsum(corpus < 0)  # the sentence of each position
    X = scipy.sparse.csr_matrix((vocab_size, vocab_size))
    for d in range(1, window + 1):  # all pairs at distance d
        a, b = corpus[:-d], corpus[d:]
        ok = (a >= 0) & (b >= 0) & (sentence[:-d] == sentence[d:])
        a, b = a[ok], b[ok]
        w = 1.0 if weighting == 'uniform' else 1.0 / d
        X = X + scipy.sparse.csr_matrix(  # duplicate entries are summed
            (np.full(2 * len(a), w), (np.r_[a, b], np.r_[b, a])),
            shape=(vocab_size, vocab_size))
    return X
```

Which pairs of words have the largest counts? The question is worth a
guess before reading the output.

<a id="word-embeddings-counts" name="word-embeddings-counts"></a>

```python
%%tab pytorch
tic = time.time()
X = d2l.cooccurrence_counts(ids, V, WINDOW)
print(f'{X.nnz:,} nonzero counts of {V * V:,} ({X.nnz / V**2:.2%}), '
      f'{X.sum():,.0f} (word, context) pairs, {time.time() - tic:.1f} s')
# X[w, o]: how often o occurs in the window of w; X is symmetric, so its
# upper triangle lists each pair of words once
upper = scipy.sparse.triu(X).tocoo()
for i in np.argsort(-upper.data)[:5]:
    a, b = (vocab.idx_to_token[j] for j in (upper.row[i], upper.col[i]))
    print(f'    {a:>5} {b:<5} {upper.data[i]:9,.0f}')
```

*The* wins, paired with itself and with four other function words: *of*,
*in*, *and*, *to*. This is not the company Firth had in mind. Raw counts
mostly measure how frequent two words are, not whether they belong
together. Note also how
empty the matrix is: only 2% of its 324 million cells hold a count.

Pointwise mutual information corrects for frequency
([Pointwise Mutual Information](34_chapter_mdl-information-theory-05-mutual-information.md#subsec_mdl-pmi)). It compares how often a pair occurs with how
often it would occur if the two words were placed independently. Write
$p(w, o) = X\_{wo} / \sum\_{w', o'} X\_{w'o'}$ for the share of all pairs
that are $(w, o)$, and $p(w)$ and $p(o)$ for its row and column sums.
Then

$$\textrm{pmi}(w, o) = \log \frac{p(w, o)}{p(w)\\, p(o)}$$

is positive for pairs that attract and negative for pairs that repel.

<a id="word-embeddings-pmi" name="word-embeddings-pmi"></a>

```python
%%tab pytorch
row = np.asarray(X.sum(axis=1)).ravel()  # p(w) is row / X.sum()
for a, b in (('the', 'of'), ('the', 'the'), ('prime', 'minister')):
    i, j = vocab.token_to_idx[a], vocab.token_to_idx[b]
    print(f'pmi({a}, {b}) = {np.log(X[i, j] * X.sum() / (row[i] * row[j])):.2f}'
          f' from {X[i, j]:,.0f} pairs')
```

By this measure *the* and *of*, the second-largest count, are only weakly
associated, with a pmi of 0.36, and *the* even repels itself ($-0.27$):
two of them stand within five words of each other less often than their
frequency predicts. *Prime* and *minister* meet in only 166 windows, but
their pmi is 6.55, so they occur together about 700 times as often as
chance predicts. For the 98% of pairs that never occur, the pmi is
$-\infty$, a value that no model with finite outputs can reproduce. Every
method below has to decide what to do about these pairs.

#### Human Similarity Ratings <a id="human-similarity-ratings" name="human-similarity-ratings"></a>

*WordSim353* (Finkelstein et al., 2002) holds 353
word pairs rated by people, and its ratings mix relatedness with
similarity: *cup* and *coffee* score high. *SimLex-999*
(Hill et al., 2015) holds 999 pairs rated for similarity
alone. *Clothes* and *closet*, which WordSim353 rates as closely related,
score low there. A closet is where clothes are kept, which makes the two
related and not alike.

To score a table of vectors we compute the cosine of each rated pair, and
then the Spearman correlation $\rho$ between the cosines and the ratings.
A rank correlation uses only the order of the two lists, so the scales of
cosines and ratings do not matter. `spearman_eval` also reports a 95%
bootstrap interval, obtained as in [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites) by
resampling the pairs 2,000 times.

<a id="word-embeddings-spearman" name="word-embeddings-spearman"></a>

```python
%%tab pytorch
#@save
SpearmanResult = collections.namedtuple(
    'SpearmanResult', 'rho ci n_covered n_total cosines')

#@save
def spearman_eval(embeddings, vocab, pairs, n_boot=2000, seed=0):
    """Spearman correlation between the cosine similarities of embeddings
    and the human scores of `pairs` (a DataFrame with columns word1, word2,
    score), on the pairs whose two words `vocab` (a d2l.Vocab or a
    TokenEmbedding) holds; `ci` is the 95% percentile interval of n_boot
    resamples of those pairs (nan for n_boot=0), `cosines` their cosines."""
    from scipy.stats import rankdata
    idx = vocab.token_to_idx
    covered = [w1 in idx and w2 in idx
               for w1, w2 in zip(pairs.word1, pairs.word2)]
    p = pairs[covered]
    Z = F.normalize(torch.as_tensor(embeddings).float(), dim=1)
    i = torch.tensor([idx[w] for w in p.word1], dtype=torch.long)
    j = torch.tensor([idx[w] for w in p.word2], dtype=torch.long)
    cos = (Z[i] * Z[j]).sum(1).double().numpy()
    human = p.score.to_numpy(np.float64)

    def rho(a, b):  # Pearson correlation of the ranks, along the last axis
        a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
        a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

    ci = (math.nan, math.nan)
    if n_boot:
        b = np.random.default_rng(seed).integers(0, len(p), (n_boot, len(p)))
        ci = tuple(np.quantile(rho(cos[b], human[b]), [0.025, 0.975]))
    return SpearmanResult(float(rho(cos, human)), tuple(map(float, ci)),
                          len(p), len(pairs), cos)
```

A pair with a word outside the vocabulary cannot be scored. Dropping it
shrinks the test set without warning, so we count the pairs that remain.

<a id="word-embeddings-similarity-data" name="word-embeddings-similarity-data"></a>

```python
%%tab pytorch
SOURCES = {'WordSim353': 'wordsim353', 'SimLex-999': 'simlex999'}
SETS = {
    'WordSim353': pd.read_csv(d2l.download_keyed('wordsim353'), sep='\t',
                              comment='#', header=None),
    'SimLex-999': pd.read_parquet(d2l.download_keyed('simlex999'))}
covered = {}
for name, df in SETS.items():
    df = df.iloc[:, :3].set_axis(['word1', 'word2', 'score'], axis=1)
    SETS[name] = df = df.assign(word1=df.word1.str.lower(),
                                word2=df.word2.str.lower())
    covered[name] = sum(w1 in vocab.token_to_idx and w2 in vocab.token_to_idx
                        for w1, w2 in zip(df.word1, df.word2))
    print(f'{name}: {covered[name]} of {len(df)} pairs covered')
```

The slice covers 295 of the 353 WordSim353 pairs and 865 of the 999
SimLex-999 pairs. A correlation computed under another vocabulary is
therefore a correlation on another test set.

What do random vectors score? Zero on average, of course, but not zero
in any one draw. For $n$ pairs without association a rank correlation has
a standard deviation of about $1/\sqrt{n - 1}$, which is 0.058 for 295
pairs and 0.034 for 865. Twenty random tables should spread over about
twice these amounts on either side of zero.

<a id="word-embeddings-floor" name="word-embeddings-floor"></a>

```python
%%tab pytorch
floor = {name: [d2l.spearman_eval(
    torch.randn(V, DIM, generator=torch.Generator().manual_seed(s)), vocab,
    p, n_boot=0).rho for s in range(20)] for name, p in SETS.items()}
for name, r in floor.items():
    print(f'{name}: random vectors, rho mean {np.mean(r):+.3f}, '
          f'range [{min(r):+.3f}, {max(r):+.3f}] over 20 seeds')
```

On WordSim353 they do, from $-0.10$ to $+0.13$. On SimLex-999 they stay
somewhat narrower, from $-0.05$ to $+0.04$. A method has to clear this
floor before its correlation means anything; on WordSim353, a correlation
of 0.1 means nothing.

### Skip-Gram with Negative Sampling <a id="subsec_negative-sampling" name="subsec_negative-sampling"></a>

Take the GPT of [Section 11.2](17_chapter_transformers-01-the-transformer-block.md#sec_gpt), remove everything between the token
table and the output layer, and ask it to predict the words around a word
instead of the next one. What remains is skip-gram. It keeps two tables
with one row per word. The row $\mathbf{v}\_w$ of $\mathbf{V}$, the
*center vector*, is used when $w$ sits in the middle of a window, and the
row $\mathbf{u}\_o$ of $\mathbf{U}$, the *context vector*, when $o$ is one
of the neighbors. The model scores a pair by the inner product $s(w, o) =
\mathbf{u}\_o^\top \mathbf{v}\_w$. That GPT used one table for both ends,
reading tokens in and scoring them out. Skip-gram does not tie its
tables, and for a good reason. With one table, a word's score with itself
would be $\\|\mathbf{v}\_w\\|^2$, which is never negative, so the model would
give every word at least even odds, $\sigma(\\|\mathbf{v}\_w\\|^2) \geq 1/2$
in the notation below, of being its own neighbor. Yet most words of our
slice never occur within five positions of themselves.

The obvious predictor is a softmax over the vocabulary, $p(o \mid w) =
\exp(s(w, o)) / \sum\_{o'} \exp(s(w, o'))$. Its normalizer needs a score
for every row: 17,997 scores for each observed pair on our slice, and
millions for a full vocabulary. A GPT computes such a normalizer too, but
there it is one cost among many layers. Skip-gram has no layers, so the
normalizer would be nearly all of its work, and word2vec was written to
run over billions of words on ordinary processors. *Negative sampling*
replaces the one large classification by a few binary ones
(Mikolov et al., 2013), and skip-gram trained this way is
called SGNS for short. The model learns to tell the observed context word
$o$ from $K$ noise words $o\_1, \ldots, o\_K$ drawn from a distribution $P$,
and we use $K = 5$. For one observed pair the
loss is

$$\ell(w, o) = -\log \sigma\big(\mathbf{u}\_o^\top \mathbf{v}\_w\big) - \sum\_{k=1}^{K} \log \sigma\big(-\mathbf{u}\_{o\_k}^\top \mathbf{v}\_w\big),$$

<p align="right">(19.1.1)</p>

<a id="eq_lm_sgns_loss" name="eq_lm_sgns_loss"></a>

where $\sigma(s) = 1/(1 + e^{-s})$ is the sigmoid. The first term pushes
the score of the real pair up, and the sum pushes the scores of the noise
pairs down. A pair now costs $1 + K = 6$ inner products instead of 17,997.

We call each scored pair of a center word with a context or noise word a
*slot*; Figure: Skip-gram with negative sampling shows the six slots of one observed
pair. `sgns_loss` computes [Eq. 19.1.1](#eq_lm_sgns_loss) as a binary
cross-entropy and reports it per slot. At the start, when every score is
zero, a slot costs $\log 2 \approx 0.693$.

![Skip-gram with negative sampling. Every word within five positions of the center word *steam* is a context word. The pair (*steam*, *piston*) is scored by the inner product of the center vector $\mathbf{v}\_w$, a row of $\mathbf{V}$, with the context vector $\mathbf{u}\_o$, a row of $\mathbf{U}$. Its $K = 5$ noise words, drawn with probability proportional to $n(o)^{0.75}$, fill the other slots with target 0. Right: the optimal scores of the toy corpus of Factorizing Co-occurrence Statistics, with noise drawn by frequency; that subsection derives and explains them.](img/mdl-lm-encoders-sgns-pmi.svg)

<a id="fig_lm_sgns_pmi" name="fig_lm_sgns_pmi"></a>

<a id="word-embeddings-sgns-loss" name="word-embeddings-sgns-loss"></a>

```python
%%tab pytorch
#@save
def sgns_loss(v, u, centers, contexts_negatives, labels, masks):
    """Skip-gram with negative sampling: the binary cross-entropy of the
    scores u_o^T v_w of each center (centers, shape (B,)) with its context
    and noise words (contexts_negatives, (B, L)), labels 1 for a context
    word and 0 for a noise word, averaged over the slots where masks is 1.
    v and u are the center and the context tables (nn.Embedding)."""
    scores = torch.einsum('bd,bld->bl', v(centers), u(contexts_negatives))
    loss = F.binary_cross_entropy_with_logits(
        scores, labels.float(), weight=masks.float(), reduction='sum')
    return loss / masks.sum()
```

#### The word2vec Recipe <a id="subsec_lm_word2vec_recipe" name="subsec_lm_word2vec_recipe"></a>

Three choices of the word2vec recipe decide which pairs the loss sees.
The first and the third are engineering that a reader may forget once the
code runs. The second, a power of 0.75, looks arbitrary and is the one to
remember, because it returns in the analysis below.

The first choice is *subsampling*. Pairs with *the* dominate the counts,
say little about either word, and would take most of the training time.
So each occurrence of a word that makes up a share $f(w)$ of the text is
discarded with probability

$$\max\left(1 - \sqrt{t / f(w)},\\, 0\right), \quad t = 10^{-4}.$$

Words rarer than $t$ are always kept, and a word that makes up 1% of the
text is kept with probability $\sqrt{10^{-4}/10^{-2}} = 0.1$. The decision
is made per occurrence, so a frequent word stays in the vocabulary and
loses most of its occurrences. The windows over the thinned stream then
reach further.

The second choice is the noise distribution. Drawn by frequency, a rare
word would almost never serve as a noise word, and little would push its
scores down. Instead, $o$ is drawn with probability $P\_\alpha(o) \propto
n(o)^\alpha$, where $n(o)$ counts the occurrences of $o$ and $\alpha =
0.75$. With $\alpha = 1$ noise words are drawn by frequency, with $\alpha
= 0$ uniformly. The power in between flattens the frequencies: a word 100
times as frequent as another is drawn only about 32 times as often.

The third choice is the window. Near neighbors say more about a word than
distant ones, so word2vec draws a width $b$ uniformly from $1, \ldots, W$
for each center word and uses the context words within $b$ positions. A
word at distance $d$ is then used with probability $(W - d + 1)/W$, so the
distances 1 to 5 carry the weights 1, 0.8, 0.6, 0.4 and 0.2.

Centers have different numbers of context words, so a minibatch gives each
center a row of 60 slots: one context slot for each of the $2W = 10$
window positions, followed by $K = 5$ noise slots for each context slot.
A mask marks the empty window positions, and a masked context slot and
its noise slots must not enter the loss, or the model learns to score
padding. The next cell prepares one epoch and prints one row of a
minibatch.

<a id="word-embeddings-sgns-data" name="word-embeddings-sgns-data"></a>

```python
%%tab pytorch
def keep_mask(ids, counts, t, rng):
    """Which positions survive subsampling: a word of frequency f is kept
    with probability min(1, sqrt(t / f)), independently per occurrence;
    breaks (-1) are always kept."""
    f = counts / counts.sum()
    keep = np.minimum(1.0, np.sqrt(t / np.maximum(f, 1e-30)))
    return (ids < 0) | (rng.random(len(ids)) < keep[np.maximum(ids, 0)])

def noise_table(counts, alpha):
    """The noise distribution, proportional to count^alpha over the words
    that occur."""
    w = np.where(counts > 0, counts.astype(np.float64) ** alpha, 0.0)
    return torch.tensor(w / w.sum(), dtype=torch.float32)

def pairs(ids, window, rng):
    """Each center with the ids of its context words as a row of 2 window
    slots (-1 where a slot is empty): a window size b in 1..window is drawn
    per center, and a context word lies at most b positions away in the
    same sentence. Centers without a context word are dropped."""
    n, pos = len(ids), np.arange(len(ids))
    sentence, b = np.cumsum(ids < 0), rng.integers(1, window + 1, n)
    ctx = np.full((n, 2 * window), -1)
    for d in range(1, window + 1):
        for col, j in ((window - d, pos - d), (window + d - 1, pos + d)):
            inside = (j >= 0) & (j < n)
            j = np.clip(j, 0, n - 1)
            ok = inside & (d <= b) & (sentence[j] == sentence) & (ids[j] >= 0)
            ctx[ok, col] = ids[j[ok]]
    keep = (ids >= 0) & (ctx >= 0).any(1)
    return ids[keep], ctx[keep]

def sgns_batches(centers, ctx, noise, K, batch_size, gen):
    """Shuffled minibatches (centers, contexts_negatives, labels, masks):
    the 2 window context slots, then K noise words per slot, drawn from
    noise; a noise word counts only if its context slot does."""
    dev = noise.device
    c, ctx = torch.from_numpy(centers).to(dev), torch.from_numpy(ctx).to(dev)
    S = ctx.shape[1]
    labels = torch.cat([torch.ones(S), torch.zeros(S * K)]).to(dev)
    perm = torch.randperm(len(c), generator=gen, device=dev)
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i + batch_size]
        x = ctx[idx]
        neg = torch.multinomial(noise, len(idx) * S * K, replacement=True,
                                generator=gen).view(len(idx), S * K)
        m = (x >= 0).float()
        yield (c[idx], torch.cat([x.clamp(min=0), neg], 1),
               labels.expand(len(idx), -1),
               torch.cat([m, m.repeat_interleave(K, 1)], 1))

rng, gen = np.random.default_rng(0), torch.Generator(device).manual_seed(0)
centers, ctx = pairs(ids[keep_mask(ids, counts, T_SUB, rng)], WINDOW, rng)
print(f'one epoch: {len(centers):,} of {np.sum(ids >= 0):,} positions are '
      f'centers ({np.mean(ctx >= 0) * 2 * WINDOW:.1f} context words each)')
batch = next(sgns_batches(centers, ctx, noise_table(counts, ALPHA).to(device),
                          K, BATCH, gen))
for part, x in zip(('centers', 'contexts_negatives', 'labels', 'masks'),
                   batch):
    print(f'{part:>18}: {tuple(x.shape)}')
tokens = vocab.to_tokens(batch[0].tolist())  # the first row whose center
r = next(i for i, w in enumerate(tokens)  # is a word of four or more letters
         if w.isalpha() and len(w) >= 4)
words = [vocab.idx_to_token[x] if m else '<pad>' for x, m in zip(
    batch[1][r].tolist(), batch[3][r].tolist())]
j = batch[3][r, :2 * WINDOW].argmax().item()  # the first filled slot
print(f'row {r}: center {tokens[r]!r}')
print('    context slots, offsets -5..-1 and +1..+5:\n       ',
      ' '.join(words[:2 * WINDOW]))
print(f'    noise words of slot {j} ({words[j]!r}):',
      ' '.join(words[2 * WINDOW + j * K:2 * WINDOW + (j + 1) * K]))
print(f'    labels: {int(batch[2][r].sum())} ones, then zeros; masks keep '
      f'{int(batch[3][r].sum())} of {batch[3].shape[1]} slots')
```

Subsampling removes half of the positions: 1.4 of the 2.8 million survive
as centers. A minibatch is a block of 1,024 such rows. In the printed
row, centered on *years*, the drawn window was one word wide, so the mask
keeps two context slots, *era* and *francis*, and their 10 noise slots:
12 of 60.

#### Training <a id="training" name="training"></a>

Two tables of 17,997 rows and 100 columns hold $\mathbf{V}$ and
$\mathbf{U}$. We initialize them as word2vec does, center rows small and
random and context rows zero, so every score starts at zero. The word2vec
program then runs plain stochastic gradient descent with a decaying
learning rate; we let Adam update both tables instead. Every epoch draws
a fresh subsample, fresh windows and fresh noise words. We evaluate the center
table $\mathbf{V}$ and, for comparison, the sum $\mathbf{V} + \mathbf{U}$,
which is what GloVe's authors use as their word vectors. The loss per
slot starts from $\log 2$, and the correlations to beat are those of
random vectors.

<a id="word-embeddings-sgns-train" name="word-embeddings-sgns-train"></a>

```python
%%tab pytorch
def train_sgns(ids, counts, alpha=ALPHA, subsample=True, seed=0,
               epochs=EPOCHS, verbose=True):
    """Train SGNS on the id stream; returns the center and the context
    tables V and U as CPU tensors."""
    torch.manual_seed(seed)
    rng, gen = np.random.default_rng(seed), torch.Generator(device)
    gen.manual_seed(seed)
    v, u = nn.Embedding(V, DIM), nn.Embedding(V, DIM)
    nn.init.uniform_(v.weight, -0.5 / DIM, 0.5 / DIM)  # as word2vec does
    nn.init.zeros_(u.weight)
    v, u = v.to(device), u.to(device)
    opt = torch.optim.Adam([v.weight, u.weight], lr=LR)
    noise = noise_table(counts, alpha).to(device)
    for epoch in range(epochs):
        tic, total, n = time.time(), 0.0, 0
        kept = ids[keep_mask(ids, counts, T_SUB, rng)] if subsample else ids
        centers, ctx = pairs(kept, WINDOW, rng)
        for batch in sgns_batches(centers, ctx, noise, K, BATCH, gen):
            loss = d2l.sgns_loss(v, u, *batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        if verbose:
            print(f'epoch {epoch + 1}: loss {total / n:.4f}, '
                  f'{time.time() - tic:.1f} s')
    return v.weight.detach().cpu(), u.weight.detach().cpu()

def report(E, name):
    """Spearman correlation with both rating sets, with intervals."""
    out = [f'{s} {r.rho:.3f} [{r.ci[0]:.3f}, {r.ci[1]:.3f}]' for s, r in
           ((s, d2l.spearman_eval(E, vocab, p)) for s, p in SETS.items())]
    print(f'{name:>10}: ' + '; '.join(out))

tic = time.time()
sgns_v, sgns_u = train_sgns(ids, counts)
print(f'{time.time() - tic:.0f} s')
report(sgns_v, 'SGNS V')
report(sgns_v + sgns_u, 'SGNS V+U')
```

Training takes less than half a minute on one GPU. The loss per slot,
averaged over an epoch, falls from 0.46 in the first to 0.37 in the
fifth, and the center vectors correlate with the ratings at $\rho = 0.56$
on WordSim353 and 0.18 on SimLex-999. Even the lower ends of the two
intervals, 0.48 and 0.11, are far above the random floor. SimLex-999 is
the harder test because a window records which words appear together,
which is relatedness, while SimLex-999 asks for similarity. *Hot* and
*cold* share their contexts and are not similar. The sum
$\mathbf{V} + \mathbf{U}$ scores a little higher, 0.58 and 0.20. Papers
differ in which table they report, so we fix $\mathbf{V}$ throughout;
whether the difference is real is Exercise [Center table, context table, or their sum](#ex_lm_we-tables).

### Factorizing Co-occurrence Statistics <a id="subsec_lm_sgns_pmi" name="subsec_lm_sgns_pmi"></a>

What did the loss teach the scores? The answer is the main result of this
section, and it takes only a few lines. Suppose the vectors had enough
dimensions for every score $s(w, o)$ to be chosen freely. For a table of
100 columns this is a bold assumption, and we return to it. The loss,
summed over the corpus, then separates into one logistic regression per
pair. The pair $(w, o)$ is a positive example $X\_{wo}$ times. It is a
noise pair about $K\\, n\_w\\, P(o)$ times, where $n\_w = \sum\_o X\_{wo}$
counts the observed pairs with center $w$: each of these $n\_w$ pairs
draws $K$ noise words, and each draw is $o$ with probability $P(o)$.

Let us solve one such problem. A single free score $s$ that meets $a$
positives and $b$ negatives incurs the loss $-a \log \sigma(s) - b \log
\sigma(-s)$. Since $\sigma'(s) = \sigma(s)(1 - \sigma(s))$ and
$\sigma(-s) = 1 - \sigma(s)$, its derivative is

$$-a\\,\big(1 - \sigma(s)\big) + b\\, \sigma(s),$$

which vanishes where $\sigma(s) = a/(a + b)$, that is at $s = \log(a/b)$.
The best score is the logarithm of the ratio of the two counts. In our
case the ratio is $X\_{wo} / (K n\_w P(o))$, and since
$X\_{wo}/n\_w = p(w, o)/p(w)$, its logarithm splits into three terms. The
optimum is

$$s^\ast(w, o) = \log \frac{X\_{wo}}{K\\, n\_w\\, P(o)} = \textrm{pmi}(w, o) - \log K + \log \frac{p(o)}{P(o)}.$$

<p align="right">(19.1.2)</p>

<a id="eq_lm_sgns_optimum" name="eq_lm_sgns_optimum"></a>

At its optimum, skip-gram scores a pair by its pointwise mutual
information, shifted down by $\log K$, plus an offset that depends on the
noise. With noise drawn by frequency the offset vanishes, and the matrix
of scores $\mathbf{V}\mathbf{U}^\top$ factorizes the shifted PMI matrix
(Levy & Goldberg, 2014). This is rather surprising. A model that
arrived as a neural network, trained by stochastic gradient descent on
billions of words, turns out to approximate a table of statistics that we
could have written down from the counts. The appendix asks for the proof
in full, for any noise distribution (Exercise
[Negative sampling as shifted PMI](34_chapter_mdl-information-theory-06-estimating-mutual-information.md#ex_mdl-mutual-information-negative-sampling-pmi) of
[Section 37.7](34_chapter_mdl-information-theory-06-estimating-mutual-information.md#sec_mdl-mi-estimation)).

With $\alpha = 0.75$ the offset stays, and it depends on the context word
alone. A rare word is drawn as noise more often than its frequency,
$P(o) \gt  p(o)$, so the offset lowers its scores. The word2vec authors
chose the 0.75 power because it worked better than 0 or 1; the optimum
shows why it works (Levy et al., 2015). It counteracts the
best-known weakness of PMI, which gives two rare words that meet once a
very large value.

The result holds only at the optimum, and only with free scores. A table
of 100 columns cannot represent an arbitrary matrix of 17,997 rows, and
for the 98% of pairs with no count the optimum is $-\infty$. We first
check the result where it must hold exactly, on a corpus small enough to
have free scores. Then we factorize the counts directly, in two ways, and
finally measure how close our trained model came.

#### A Toy Corpus <a id="a-toy-corpus" name="a-toy-corpus"></a>

The toy corpus has 40 tokens of four words, *ice*, *steam*, *solid* and
*gas*. With a window of one word all 16 pairs occur, so every optimum is
finite. The cell minimizes the expected loss over one free score per pair
by L-BFGS in float64, once with noise by frequency and once with $\alpha =
0.75$. In the first case each score should be the pmi of its pair minus
$\log 5 \approx 1.609$, the matrix on the right of
Figure: Skip-gram with negative sampling.

<a id="word-embeddings-toy-pmi" name="word-embeddings-toy-pmi"></a>

```python
%%tab pytorch
TOY = ('ice ice steam gas steam ice solid ice steam gas ice solid steam '
       'solid steam gas gas steam gas steam steam ice gas steam solid gas '
       'steam solid solid ice solid ice ice solid gas steam gas steam gas '
       'solid').split()
toy_words = ['ice', 'steam', 'solid', 'gas']
Xt = d2l.cooccurrence_counts([toy_words.index(w) for w in TOY], 4,
                             window=1).toarray()
n_w, n_o, total = Xt.sum(1), Xt.sum(0), Xt.sum()
pmi = np.log(Xt * total / np.outer(n_w, n_o))

def free_optimum(X, K, P):
    """Scores s(w, o), one free number per pair, minimizing the expected
    SGNS loss: X[w, o] positives, K X[w].sum() P(o) noise draws."""
    X, P = torch.tensor(X), torch.tensor(P)
    s = torch.zeros_like(X, requires_grad=True)
    opt = torch.optim.LBFGS([s], max_iter=500, tolerance_grad=1e-12,
                            tolerance_change=1e-16,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = (X * F.softplus(-s) + K * X.sum(1, keepdim=True) * P
                * F.softplus(s)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return s.detach().numpy()

show4 = lambda A: pd.DataFrame(A, toy_words, toy_words).round(3)
print('counts (window 1):', show4(Xt).astype(int), sep='\n')
opt = {}
for alpha in (1.0, 0.75):
    P = n_o ** alpha / (n_o ** alpha).sum()
    s = opt[alpha] = free_optimum(Xt, K, P)
    shifted = pmi - np.log(K)
    err = [np.abs(s - shifted).max(),
           np.abs(s - shifted - np.log(n_o / total / P)).max()]
    print(f'alpha = {alpha}: max |s* - (pmi - log K)| = {err[0]:.1e}, '
          f'max |s* - (pmi - log K + log(p/P))| = {err[1]:.1e}')
    assert err[1] < 1e-6  # the stated optimum, for either noise
for alpha, s in opt.items():
    print(f's* for alpha = {alpha}:', show4(s), sep='\n')
```

Both predictions hold to $10^{-7}$, the precision of the optimizer, and
with $\alpha = 0.75$ only once the offset is included. The offset itself
is small here, at most 0.05, because the four words occur about equally
often (their rows sum to 17, 24, 17 and 20), so the 0.75 power barely
changes the noise distribution. On the slice, where word counts span
several powers of ten, the same offset moves the scores of rare context
words by far more.

One entry can be checked by hand. *Steam* and *gas* occur together 13
times among 78 pairs, and their rows sum to 24 and 20, so their pmi is
$\log(13 \cdot 78 / (24 \cdot 20)) \approx 0.75$, the largest of the
sixteen. Subtracting $\log 5$ gives $-0.86$, the two darkest cells of the
figure and the largest entry of the printed table for $\alpha = 1$.
Every optimal score is therefore negative. A negative score does not say
that two words repel each other, only that they meet less than $K$ times
as often as chance predicts (Exercise [The optimum for other numbers of noise words](#ex_lm_we-toy-k)).

#### Positive PMI and the Truncated SVD <a id="positive-pmi-and-the-truncated-svd" name="positive-pmi-and-the-truncated-svd"></a>

If skip-gram approximates a known matrix, why not compute the matrix and
factorize it directly? The obstacle is that the pmi of a pair that never
occurs is $-\infty$, and almost all pairs never occur. The standard
remedy is the *positive PMI*, $\max(\textrm{pmi}(w, o), 0)$, which keeps
every missing pair at zero and the matrix sparse. It also drops the
negative values, which say only that a pair is rarer than chance and
which a small corpus estimates poorly. `ppmi` can first raise the context
distribution to a power $\alpha$, the counterpart of the smoothed noise
(Levy et al., 2015), and we use $\alpha = 0.75$ as for
skip-gram. It can also subtract a shift, and here we leave it at zero.
The $\log K$ of skip-gram's optimum comes from its $K$ noise words, and a
factorization of counts draws no noise words. A shift of $\log 5 \approx
1.6$ would, moreover, set to zero every pair whose pmi lies between 0 and
1.6, the weakly associated ones. Whether that helps is a question for
Exercise [The optimum for other numbers of noise words](#ex_lm_we-toy-k).

The best factorization of a given rank is known in closed form. By the
Eckart--Young theorem ([Best Low-Rank Approximation](30_chapter_mdl-linear-algebra-06-singular-value-decomposition-and-low-rank-approx.md#subsec_mdl-eckart-young)), the truncated
SVD that keeps the $k$ largest singular values is the best rank-$k$
approximation in the Frobenius norm. Its error is the square root of the
sum of the squared singular values left out. As word vectors we take
the left singular vectors scaled by the square roots of their singular
values, which splits each singular value evenly between words and
contexts, as $\mathbf{V}$ and $\mathbf{U}$ split the scores. We call the
method SVD-PPMI.

<a id="word-embeddings-ppmi" name="word-embeddings-ppmi"></a>

```python
%%tab pytorch
#@save
def ppmi(counts, alpha=1.0, shift=0.0):
    """Positive (shifted) PMI of a count matrix as a scipy.sparse.csr_matrix:
    max(log(p(w, o) / (p(w) p_alpha(o))) - shift, 0), where p_alpha(o) is
    proportional to n(o)^alpha over the contexts that occur."""
    import scipy.sparse
    C = scipy.sparse.coo_matrix(counts)
    total = C.sum()
    p_w = np.asarray(C.sum(1)).ravel() / total
    n_o = np.asarray(C.sum(0)).ravel()
    p_o = np.where(n_o > 0, n_o ** alpha, 0.0)
    p_o = p_o / p_o.sum()
    pmi = (np.log(C.data / total) - np.log(p_w[C.row])
           - np.log(p_o[C.col]) - shift)
    keep = pmi > 0
    return scipy.sparse.csr_matrix(
        (pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)
```

The cell computes the positive PMI of the slice and its rank-100 SVD, and
checks the error formula on the block of the 2,000 most frequent words,
where a full SVD is cheap.

<a id="word-embeddings-svd" name="word-embeddings-svd"></a>

```python
%%tab pytorch
def svd_embed(M, k, seed=0):
    """Word vectors U_k Sigma_k^(1/2) from the top-k singular triplets."""
    U, S, _ = scipy.sparse.linalg.svds(M, k=k, rng=np.random.default_rng(seed))
    order = np.argsort(-S)
    return torch.tensor(U[:, order] * np.sqrt(S[order]), dtype=torch.float32)

tic = time.time()
M = d2l.ppmi(X, alpha=ALPHA)
svd_vecs = svd_embed(M, DIM)
print(f'PPMI: {M.nnz:,} positive entries; rank-{DIM} SVD in '
      f'{time.time() - tic:.0f} s')
# Eckart-Young on the block of the 2,000 most frequent words: the residual
# of the truncated SVD equals the root sum of the discarded sigma_i^2
B = M[1:2001, 1:2001].toarray()  # row 0 is <unk>
U, S, Vt = scipy.sparse.linalg.svds(B, k=DIM, rng=np.random.default_rng(0))
tail = np.sqrt(np.sum(np.linalg.svd(B, compute_uv=False)[DIM:] ** 2))
rel = abs(np.linalg.norm(B - (U * S) @ Vt) - tail) / tail
print(f'||B - B_k||_F = {tail:.4f} (relative difference to the bound '
      f'{rel:.1e})')
assert rel < 1e-8
report(svd_vecs, 'SVD-PPMI')
```

Of the 6.5 million nonzero counts, 5.5 million have a positive pmi, and
the residual matches the formula to rounding error. The vectors correlate
with the ratings at 0.57 on WordSim353 and 0.19 on SimLex-999, within
about a hundredth of skip-gram on both. They took a few seconds of linear
algebra, with no learning rate to choose and no noise to draw.

#### GloVe <a id="glove" name="glove"></a>

GloVe (Pennington et al., 2014) fits the logarithm of the
counts directly, by weighted least squares. In our notation it minimizes

$$\sum\_{w, o:\\, X\_{wo} \gt  0} h(X\_{wo}) \big(\mathbf{u}\_o^\top \mathbf{v}\_w + b\_w + c\_o - \log X\_{wo}\big)^2, \qquad h(x) = \min\big((x / x\_{\max})^{0.75},\\, 1\big),$$

<p align="right">(19.1.3)</p>

<a id="eq_lm_glove" name="eq_lm_glove"></a>

with biases $b\_w$ and $c\_o$ and $x\_{\max} = 100$. The weight $h$ lets
frequent pairs count more, up to a cap. The biases absorb the logarithms
of the two words' counts, so the inner product again ends up close to a
pmi, up to a constant. GloVe differs from the other two methods in
several ways. It fits log counts with learned biases. Its own exponent
0.75, inside $h$, weights whole pairs by their count; nothing in GloVe
smooths the distribution of context words, as the noise exponent of
skip-gram and the context exponent of `ppmi` do. The difference to look
at first, however, is the index of the sum, which runs over the nonzero
counts only. A pair that never occurs never enters the loss, whereas
skip-gram meets such pairs among its noise words and the SVD fits the
zeros of the positive PMI.

We use the paper's optimizer settings: AdaGrad at a learning rate of
0.05, 50 passes, and the sum of the two tables as word vectors. The
counts are the window counts of the other two methods, and an update is
made per minibatch rather than per count. We do not tune it: word
similarity has no development split, and tuning on the rated pairs would
be tuning on the answers.

<a id="word-embeddings-glove" name="word-embeddings-glove"></a>

```python
%%tab pytorch
GLOVE = dict(epochs=50, lr=0.05, batch_size=65536, x_max=100)  # the paper's

def train_glove(X, epochs, lr, batch_size, x_max, seed=0, verbose=True):
    """GloVe on the nonzero entries of X; returns W + W~ on the CPU."""
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(seed)
    C = X.tocoo()
    rows, cols = (torch.tensor(a, dtype=torch.long, device=device)
                  for a in (C.row, C.col))
    log_x = torch.tensor(np.log(C.data), dtype=torch.float32, device=device)
    h = torch.tensor(np.minimum((C.data / x_max) ** 0.75, 1),
                     dtype=torch.float32, device=device)
    W, Wt = (((torch.rand(V, DIM, device=device) - 0.5) / DIM)
             .requires_grad_() for _ in range(2))
    b, bt = (torch.zeros(V, device=device, requires_grad=True)
             for _ in range(2))
    # The paper's AdaGrad: squared gradients summed from 1, so a small
    # gradient makes a small step
    opt = torch.optim.Adagrad([W, Wt, b, bt], lr=lr,
                              initial_accumulator_value=1.0)
    for epoch in range(epochs):
        total = 0.0
        perm = torch.randperm(len(log_x), generator=gen, device=device)
        for i in range(0, len(perm), batch_size):
            j = perm[i:i + batch_size]
            r, c = rows[j], cols[j]
            err = (W[r] * Wt[c]).sum(1) + b[r] + bt[c] - log_x[j]
            loss = 0.5 * (h[j] * err ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if verbose and (epoch + 1) % 10 == 0:
            print(f'epoch {epoch + 1}: loss {total / len(log_x):.4f}')
    return (W + Wt).detach().cpu()

tic = time.time()
glove_vecs = train_glove(X, **GLOVE)
print(f'{time.time() - tic:.0f} s')
report(glove_vecs, 'GloVe')
```

The loss halves between the tenth pass and the fiftieth, and the vectors
correlate with the ratings at 0.29 on WordSim353 and 0.14 on SimLex-999.
On WordSim353 that is half of what the other two methods reach, a gap we
return to in [Evaluating Word Vectors](#subsec_lm_we_eval).

#### Trained Scores and Shifted PMI <a id="trained-scores-and-shifted-pmi" name="trained-scores-and-shifted-pmi"></a>

The toy corpus confirmed the optimum where every score is free. How close
did our skip-gram model on the slice come to [Eq. 19.1.2](#eq_lm_sgns_optimum)?
We compare its scores $\mathbf{u}\_o^\top \mathbf{v}\_w$ with the right-hand
side for the 2,000 most frequent pairs. The right-hand side must use the
counts that skip-gram was shown, which differ from the raw window counts
in two ways. Subsampling deleted most occurrences of frequent words, so
windows reach past them. The drawn widths weight distance $d$ by
$(W - d + 1)/W$, which is the same as averaging the counts of the fixed
windows of width 1 to 5. At the free-score optimum every point would lie
on the dashed identity line.

<a id="word-embeddings-scatter" name="word-embeddings-scatter"></a>

```python
%%tab pytorch
# The counts SGNS is shown: windows over the subsampled stream (they reach
# past the deleted words), and a window size drawn from 1..WINDOW, which
# averages the fixed-window counts; three subsampling draws
rng = np.random.default_rng(0)
kept = [ids[keep_mask(ids, counts, T_SUB, rng)] for _ in range(3)]
X_seen = (sum(d2l.cooccurrence_counts(k, V, b) for k in kept
              for b in range(1, WINDOW + 1)) / (len(kept) * WINDOW)).tocoo()
top = np.argsort(-X_seen.data)[:2000]  # the most frequent (w, o) pairs
w, o = X_seen.row[top], X_seen.col[top]
n_word = np.asarray(X_seen.sum(1)).ravel()
n_ctx, N = np.asarray(X_seen.sum(0)).ravel(), X_seen.sum()
P = counts ** ALPHA / (counts ** ALPHA).sum()  # the noise of training
pmi_top = np.log(X_seen.data[top] * N / (n_word[w] * n_ctx[o]))
target = pmi_top - np.log(K) + np.log(n_ctx[o] / N / P[o])
score = (sgns_v[w] * sgns_u[o]).sum(1).numpy()
print(f'Pearson r = {np.corrcoef(target, score)[0, 1]:.2f} over {len(top)} '
      f'pairs; mean score - target {np.mean(score - target):+.2f}')
lim = [target.min(), target.max()]  # the diagonal, over the targets
d2l.plot([target, lim], [score, lim],
         r'$\mathrm{pmi}(w, o) - \log K + \log(p(o) / P(o))$',
         r'SGNS score $\mathbf{u}_o^\top \mathbf{v}_w$', fmts=('.', 'k--'),
         figsize=(3.5, 3.5))
```

The points follow the line with a Pearson correlation of about 0.9 and no
offset to speak of. The cloud is narrow where the target is negative and
spreads widely among the strongly associated pairs: most of them score
below the line, and a plume overshoots it. "Skip-gram is PMI
factorization" is a statement about an optimum; a model trained for five
epochs is near it for frequent pairs, not at it.

### Evaluating Word Vectors <a id="subsec_lm_we_eval" name="subsec_lm_we_eval"></a>

We have three tables from one slice: SGNS, SVD-PPMI and GloVe. Which is
best? Levy et al. (2015) argued that the answer depends less on
the method than it seems: settings such as the noise exponent, which one
method's recipe fixed and another's left out, move the results as much as
the choice of method. We test this on our slice.

#### Methods and Settings <a id="methods-and-settings" name="methods-and-settings"></a>

Does any setting move $\rho$ as much as the choice of method? To find
out, the 23 stored runs vary both: SGNS with noise exponents $\alpha \in
\\{0, 0.75, 1\\}$, with and without subsampling, in three seeds each;
GloVe in three seeds; and SVD-PPMI, which needs no seed, with context
exponents 1 and 0.75. The cell prints $\rho$ of seed 0 with its interval
and the range over the seeds. As a live check, its last line sets the
stored default run of SGNS beside the one we trained above.

<a id="word-embeddings-grid" name="word-embeddings-grid"></a>

```python
%%tab pytorch
def grid_row(method, E, seconds, **settings):
    """One run of the grid: its settings, rho and interval per rating set,
    and the cosines of the covered pairs (for paired comparisons)."""
    row = dict(method=method, seconds=round(seconds, 1), **settings)
    for name, p in SETS.items():
        r = d2l.spearman_eval(E, vocab, p)
        row[name] = dict(rho=r.rho, ci=r.ci, n=r.n_covered,
                         cosines=np.round(r.cosines, 6).tolist())
    return row

def write_json(path, records):
    with open(path, 'w') as f:
        json.dump(records, f)

ALPHAS = (0.0, 0.75, 1.0)  # SGNS noise exponents; SVD-PPMI takes 1 and ALPHA
CONFIG = json.loads(json.dumps(dict(  # everything the grid's numbers rest on
    corpus=hashlib.sha1(ids.astype(np.int64).tobytes()).hexdigest(), V=V,
    window=WINDOW, dim=DIM, K=K, t_sub=T_SUB, alpha=ALPHA, alphas=ALPHAS,
    epochs=EPOCHS, batch=BATCH, lr=LR, seeds=SEEDS, glove=GLOVE,
    sets={name: dict(sha1=d2l.DATA_HUB[SOURCES[name]][1], n=covered[name])
          for name in SETS})))

if 'we-grid' in RERUN:
    rows = []
    for seed in SEEDS:
        for alpha in ALPHAS:
            for sub in (True, False):
                tic = time.time()
                E, _ = train_sgns(ids, counts, alpha, sub, seed, verbose=False)
                rows.append(grid_row('SGNS', E, time.time() - tic,
                                     alpha=alpha, subsample=sub, seed=seed))
        tic = time.time()
        E = train_glove(X, **GLOVE, seed=seed, verbose=False)
        rows.append(grid_row('GloVe', E, time.time() - tic, alpha=None,
                             subsample=False, seed=seed))
    for alpha in (1.0, ALPHA):  # deterministic: one run each
        tic = time.time()
        E = svd_embed(d2l.ppmi(X, alpha=alpha), DIM)
        rows.append(grid_row('SVD-PPMI', E, time.time() - tic, alpha=alpha,
                             subsample=False, seed=0))
    d2l.lm_save_rerun(ARTIFACTS['we-grid'][1], lambda path: write_json(
        path, dict(config=CONFIG, runs=rows)))
key, file = ARTIFACTS['we-grid']
with open(d2l.lm_artifact(key, file if 'we-grid' in RERUN else None)) as f:
    grid = json.load(f)
assert grid['config'] == CONFIG, 'the grid was made with other settings'
grid = grid['runs']

def setting(r):
    return r['method'] + ('' if r['method'] == 'GloVe' else
                          f", alpha={r['alpha']:g}") + (
        ', subsampled' if r['subsample'] else '')

def runs(method, **settings):  # the grid's runs of one setting, by seed
    return sorted((r for r in grid if r['method'] == method and all(
        r[k] == v for k, v in settings.items())), key=lambda r: r['seed'])

summary = {}
for r in grid:
    if r['seed'] == 0:
        same = runs(r['method'], alpha=r['alpha'], subsample=r['subsample'])
        summary[setting(r)] = {}
        for name in SETS:
            rho = [s[name]['rho'] for s in same]
            summary[setting(r)][name] = (
                f"{r[name]['rho']:.3f} [{r[name]['ci'][0]:.2f}, "
                f"{r[name]['ci'][1]:.2f}]"
                + (f'; seeds [{min(rho):.3f}, {max(rho):.3f}]'
                   if len(same) > 1 else ''))
for name in SETS:  # one table per benchmark: the page's width
    print(pd.DataFrame(summary).T[[name]].to_string())
default = runs('SGNS', alpha=ALPHA, subsample=True)[0]
live = {name: d2l.spearman_eval(sgns_v, vocab, p, n_boot=0).rho
        for name, p in SETS.items()}
# The same on the device that made the grid; another device draws other
# random numbers, so the two then differ by a few hundredths
print('this run vs the grid (SGNS defaults, seed 0): ' + '; '.join(
    f"{n} {live[n]:.3f} vs {default[n]['rho']:.3f}" for n in SETS))
```

On WordSim353 the nine rows fall into two groups: every setting of SGNS
and of SVD-PPMI lies between 0.52 and 0.59, and GloVe sits alone at 0.29.
On SimLex-999 all runs lie between 0.13 and 0.21. Even GloVe's lower
interval ends, 0.18 and 0.08, clear the random floor. The plot shows each
method at its default settings on the left, with the interval of seed 0
and each seed as a cross. The right panel zooms in on skip-gram. It shows
how far $\rho$ moves when the noise exponent changes, measured from the
default run, $\alpha = 0.75$ with subsampling, whose mean over the seeds
sits on the dashed zero line. Solid lines keep subsampling and dashed
lines drop it; each line is a mean over the three seeds, and its band
spans them.

<a id="word-embeddings-grid-plot" name="word-embeddings-grid-plot"></a>

```python
%%tab pytorch
methods = {'SGNS': runs('SGNS', alpha=ALPHA, subsample=True),
           'SVD-PPMI': runs('SVD-PPMI', alpha=ALPHA), 'GloVe': runs('GloVe')}
series, seeds = {}, {}
for k, name in enumerate(SETS):  # seed 0 and its interval; all seeds
    first = [rs[0][name] for rs in methods.values()]
    series[name] = ([d['rho'] for d in first], [d['ci'][0] for d in first],
                    [d['ci'][1] for d in first])
    xs, ys = zip(*[(i + 0.15 * (2 * k - 1), r[name]['rho'])
                   for i, rs in enumerate(methods.values()) for r in rs])
    seeds[name] = (xs, ys)
with d2l.plt.rc_context({'font.size': 12}):  # legible on a slide
    fig, axes = d2l.plt.subplots(1, 2, figsize=(7.5, 3.8))
    d2l.plot_intervals(list(methods), series, 'method', r'Spearman $\rho$',
                       axes=axes[0], marks={'seeds': ('x', seeds)})
    bands, styles = {}, []
    for k, name in enumerate(SETS):  # mean over seeds; the band spans them;
        # each set's rho less that of the setting used, at 0 on the plot
        for sub in (True, False):
            rho = np.array([[r[name]['rho'] for r in runs(
                'SGNS', alpha=a, subsample=sub)] for a in ALPHAS]) - np.mean(
                    [r[name]['rho'] for r in runs('SGNS', alpha=ALPHA,
                                                  subsample=True)])
            bands[f"{name}{'' if sub else ', no subsampling'}"] = (
                rho.mean(1), rho.min(1), rho.max(1))
            styles.append((f'C{k}', '-' if sub else '--'))
    d2l.plot_intervals(ALPHAS, bands, r'noise exponent $\alpha$',
                       rf'$\rho - \rho(\alpha = {ALPHA})$', kind='band',
                       reference=0.0, axes=axes[1])
    for line, band, (color, style) in zip(axes[1].lines, axes[1].collections,
                                          styles):  # hue: rating set, as left
        line.set(color=color, linestyle=style)
        band.set_color(color)
    axes[0].legend(fontsize='small')
    axes[1].get_legend().remove()  # below the figure: the bands fill it
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center',
               ncol=2, fontsize='small')
    d2l.plt.tight_layout(rect=(0, 0.15, 1, 1))
```

Is SGNS better than SVD-PPMI? On the left their intervals overlap almost
entirely, and yet that does not settle it, because unpaired intervals
overstate the uncertainty of a difference. Both tables are scored on the
same pairs, and a pair that is hard for one tends to be hard for the
other. As in [Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), we therefore compare them on
the same items. A rank correlation is not a mean of per-item scores, so
the next cell resamples the pairs and recomputes both correlations on
each resample. The seed range says how much a difference moves from run
to run.

<a id="word-embeddings-grid-compare" name="word-embeddings-grid-compare"></a>

```python
%%tab pytorch
def rank_corr(a, b):  # Spearman along the last axis, as in spearman_eval
    from scipy.stats import rankdata
    a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

sgns = runs('SGNS', alpha=ALPHA, subsample=True)
COMPARE = {  # name: (kind, runs A, runs B); a single run pairs every seed
    'SGNS - SVD-PPMI': ('method', sgns, runs('SVD-PPMI', alpha=ALPHA)),
    'SGNS - GloVe': ('method', sgns, runs('GloVe')),
    'SVD-PPMI - GloVe': ('method', runs('SVD-PPMI', alpha=ALPHA),
                         runs('GloVe')),
    'alpha 0.75 - 0': ('setting', sgns, runs('SGNS', alpha=0.0,
                                             subsample=True)),
    'alpha 1 - 0.75': ('setting', runs('SGNS', alpha=1.0, subsample=True),
                       sgns),
    'SVD alpha 0.75 - 1': ('setting', runs('SVD-PPMI', alpha=ALPHA),
                           runs('SVD-PPMI', alpha=1.0)),
    'subsampling on - off': ('setting', sgns, runs('SGNS', alpha=ALPHA,
                                                   subsample=False))}
rows = []
for label, (kind, A, B) in COMPARE.items():
    n = max(len(A), len(B))  # 3 seeds, or 1 (SVD) repeated
    pairs_ab = list(zip(A * (n // len(A)), B * (n // len(B))))
    for name, p in SETS.items():
        idx = vocab.token_to_idx
        human = p[[w1 in idx and w2 in idx for w1, w2 in
                   zip(p.word1, p.word2)]].score.to_numpy()
        a, b = (np.array(r[name]['cosines']) for r in (A[0], B[0]))
        assert len(a) == len(b) == len(human)  # the same pairs, in order
        boot = np.random.default_rng(0).integers(0, len(human),
                                                 (2000, len(human)))
        diff = rank_corr(a[boot], human[boot]) - rank_corr(b[boot],
                                                           human[boot])
        by_seed = [x[name]['rho'] - y[name]['rho'] for x, y in pairs_ab]
        rows.append(dict(comparison=label, kind=kind, set=name,
                         delta=rank_corr(a, human) - rank_corr(b, human),
                         ci_lo=np.quantile(diff, 0.025),
                         ci_hi=np.quantile(diff, 0.975),
                         seed_lo=min(by_seed), seed_hi=max(by_seed)))
deltas = pd.DataFrame(rows)
print(deltas.round(3).to_string(index=False))
for kind in ('method', 'setting'):
    d = deltas[deltas.kind == kind]
    big = d.loc[d.delta.abs().idxmax()]
    print(f'largest |delta rho| by {kind}: {abs(big.delta):.2f} '
          f'({big.comparison}, {big.set})')
```

The two factorizations of PMI cannot be told apart. SGNS and SVD-PPMI
differ by 0.01 on WordSim353 and by less on SimLex-999, with intervals
that straddle zero. This is what [Eq. 19.1.2](#eq_lm_sgns_optimum) leads us to
expect of two factorizations of closely related matrices.

The 0.75 power helps skip-gram on WordSim353, a little. On the right of
the plot the WordSim353 line peaks at 0.75 and drops by about three
hundredths toward either end. In the table, 0.75 beats noise by frequency
by two to four hundredths in every seed, with an interval that excludes
zero, and beats uniform noise by a similar amount, at the edge of
detection. On SimLex-999 it does not help: that line slopes gently
downward from $\alpha = 0$, and uniform noise is ahead by one to two
hundredths in every seed, again at the edge of detection. Subsampling
changes $\rho$ by an amount whose sign flips between seeds, too little
for three seeds to show. On this slice its benefit is speed: an epoch
has half as many centers.

The large gap is GloVe's alone. Both factorizations exceed it by about
0.3 on WordSim353, in every seed. On SimLex-999, where all three methods
score low, the gap is 0.05 and its interval includes zero. The claim we
set out to test therefore holds between the two methods that factorize
PMI: no difference of method is detectable there, while one setting, the
noise exponent, has a detectable effect. For GloVe it fails.

Why does GloVe trail? Its loss never sees a pair that does not occur, and
on three million words that is 98% of the pairs. Nothing in the loss
pushes down the score of a word with a context it never meets, and a rare
word, with few nonzero counts, is held in place by few terms at all. The
next cell splits the covered pairs of each rating set at the median count
of their rarer word and scores the seed-0 tables on each half.

<a id="word-embeddings-grid-rare" name="word-embeddings-grid-rare"></a>

```python
%%tab pytorch
idx, rows = vocab.token_to_idx, {}
for name, p in SETS.items():
    p = p[[w1 in idx and w2 in idx for w1, w2 in zip(p.word1, p.word2)]]
    rarer = np.minimum(*(counts[[idx[w] for w in col]]
                         for col in (p.word1, p.word2)))
    rare = rarer < np.median(rarer)  # the pairs of rarer words
    for method, rs in methods.items():  # seed 0 of the grid-plot settings
        cos = np.array(rs[0][name]['cosines'])
        for half, m in (('rare half', rare), ('frequent half', ~rare)):
            rows.setdefault((name, half), {})[method] = rank_corr(
                cos[m], p.score.to_numpy()[m])
print('Spearman rho on each half of the covered pairs, split at the median '
      'count of the rarer word')
print(pd.DataFrame(rows).round(2).to_string())
```

On WordSim353 GloVe trails in both halves: 0.21 against 0.53 and 0.54
on the pairs of rarer words, 0.40 against 0.61 on the frequent ones. The
gap is wider among rare words, about 0.3 against 0.2, in the direction
the second part of the argument predicts, although with half of the
pairs on each side that difference is rough. What matters more is that a
gap remains among frequent words. Rarity is not the whole story: the
pairs that never enter the loss cost GloVe on frequent words too. On
SimLex-999, where every method scores low, the halves differ by a few
hundredths.

It is not the optimizer. In runs not shown here, more passes, smaller
minibatches, other learning rates and the paper's distance-weighted
counts all left GloVe far behind the other two methods. More text narrows
the gap, and Exercise [GloVe and the size of the corpus](#ex_lm_we-glove-corpus) measures by how
much. Swivel (Shazeer et al., 2016) was designed against
this weakness: its loss gives the pairs that never occur a term of their
own. Our measurement concerns three million words, and GloVe was built
for billions. Its released vectors, trained on six billion tokens, are
the ones we use for the last two tests of this section.

For a corpus of your own, SVD-PPMI is a good first choice. It is
deterministic, takes seconds and matched SGNS on both sets, and its
context exponent made no detectable difference. SGNS streams over the
text and scales to corpora whose count matrix would not fit in memory;
with SGNS, use the 0.75 power.

#### Nearest Neighbors <a id="nearest-neighbors" name="nearest-neighbors"></a>

A correlation summarizes a thousand pairs. The nearest neighbors of a
word, the rows with the largest cosine to its row, show what a table
learned about one word.

<a id="word-embeddings-neighbors-def" name="word-embeddings-neighbors-def"></a>

```python
%%tab pytorch
#@save
def nearest_neighbors(E, vocab, word, k=5, exclude_self=True):
    """The k rows of E nearest to word's row in cosine, as a list of
    (token, cosine). vocab is a d2l.Vocab or a TokenEmbedding (whose
    unknown token at index 0 is never returned), or a Hugging Face
    tokenizer, for which word must be a single token."""
    if hasattr(vocab, 'token_to_idx'):
        i, skip = vocab.token_to_idx[word], [0]
        name = lambda j: vocab.idx_to_token[j]
    else:
        ids = vocab.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'{word!r} is {len(ids)} tokens, not one')
        i, skip, name = ids[0], [], lambda j: vocab.decode([j])
    Z = F.normalize(torch.as_tensor(E)[:len(vocab)].float(), dim=1)
    cos = Z @ Z[i]
    cos[skip + ([i] if exclude_self else [])] = -math.inf
    top = torch.topk(cos, k)
    return [(name(int(j)), float(c)) for c, j in zip(top.values, top.indices)]
```

Does *doctor* land next to *physician*, as the opening hoped?

<a id="word-embeddings-neighbors" name="word-embeddings-neighbors"></a>

```python
%%tab pytorch
tables = {'SGNS': sgns_v, 'SVD-PPMI': svd_vecs, 'GloVe': glove_vecs}
n_of = lambda w: f'{w} ({counts[vocab.token_to_idx[w]]:,} times)'
for w in ('doctor', 'chip', 'stock', 'bank'):  # a line per method
    print(n_of(w) + ''.join(f'\n  {m:9s} ' + ', '.join(
        t for t, _ in d2l.nearest_neighbors(E, vocab, w))
        for m, E in tables.items()))
print('on the slice: ' + n_of('physician'))
```

It does not. *Physician* occurs only 38 times on the slice, against 205
for *doctor*, and a *doctor* there is mostly the Doctor of *Doctor
Who* (Amy, Torchwood, the TARDIS) or a character in *The X-Files*
(Scully, Mulder, Skinner). *Chip*, with 30 occurrences and many senses,
gets lists that look like noise for every method. *Stock* shows
something more interesting. Under SGNS its neighbors come from finance
(*enterprises*, *financing*, *bankrupt*, *profits*), under SVD-PPMI
mostly from Hollywood (*pictures*, *paramount*, *goldwyn*): one word,
two senses, and the method decides which one wins its row. *Bank* sits among Swiss banks for
all three methods. GloVe's lists are the noisiest overall, in line with
its correlations. Nearest neighbors describe the corpus, not the
language, and the articles of this slice include a good deal of
television.

#### Analogies <a id="analogies" name="analogies"></a>

Two more tests of word vectors are famous, and both are best read as
cautionary tales about evaluation. The first is the analogy: *king* $-$
*man* $+$ *woman* lies close to *queen*. Such tests are usually run on
vectors trained on billions of words, so we load the pretrained GloVe-6B
vectors, which GloVe's authors trained on six billion tokens of Wikipedia
and newswire.

<a id="word-embeddings-token-embedding" name="word-embeddings-token-embedding"></a>

```python
%%tab pytorch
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

For an analogy $a : b :: c : x$, the method called 3CosAdd answers with the
word $x$ whose unit vector has the largest cosine with $\mathbf{b} -
\mathbf{a} + \mathbf{c}$, all three normalized. If the offset $\mathbf{b}
- \mathbf{a}$ is small compared with $\mathbf{c}$, the nearest word is $c$
itself, so the standard evaluation excludes the query words from the
answers. We run five analogies with and without that exclusion.

<a id="word-embeddings-analogy" name="word-embeddings-analogy"></a>

```python
%%tab pytorch
check_sha1(d2l.download('glove.6b.100d'), 'glove.6b.100d')
glove6b = d2l.TokenEmbedding('glove.6b.100d')
Z6b = F.normalize(glove6b.idx_to_vec.float(), dim=1)

def analogy(a, b, c, exclude=True):
    """3CosAdd: the word x maximizing cos(x, b - a + c), for a : b :: c : x."""
    i = [glove6b.token_to_idx[w] for w in (a, b, c)]
    scores = Z6b @ (Z6b[i[1]] - Z6b[i[0]] + Z6b[i[2]])
    scores[[0] + (i if exclude else [])] = -math.inf  # 0 is <unk>
    return glove6b.idx_to_token[int(scores.argmax())]

QUERIES = [('man', 'woman', 'king'), ('paris', 'france', 'tokyo'),
           ('bad', 'worst', 'big'), ('walk', 'walked', 'go'),
           ('do', 'did', 'see')]
n_input = 0
for a, b, c in QUERIES:
    x, y = analogy(a, b, c), analogy(a, b, c, exclude=False)
    n_input += y in (a, b, c)
    print(f'{a}:{b} :: {c}:?  excluded -> {x:<8} not excluded -> {y}')
print(f'{n_input} of {len(QUERIES)} answers are a query word when the '
      'query words are not excluded')
```

With the query words excluded, all five answers are right: *queen*,
*japan*, *biggest*, *went* and *saw*. Without the exclusion, two of the
five answers are a query word: *king* for *man* : *woman* :: *king*, and
*see* for *do* : *did* :: *see*. The famous analogy holds because the
method forbids the answer *king*, as Linzen (2016) pointed out. An
analogy accuracy means little unless it says whether the inputs were
excluded.

#### Bias <a id="bias" name="bias"></a>

Word vectors record the associations of their text, stereotypes included
(Bolukbasi et al., 2016). The second test probes for them with
a direction: the unit vector $\mathbf{g}$ along $\mathbf{he} -
\mathbf{she}$, and the projection of each word's unit vector onto it. A
simplified version of the repair that Bolukbasi et al. proposed removes
the projection onto $\mathbf{g}$ from every word, so that no word leans
either way.

Gonen & Goldberg (2019) argued that this hides the bias rather than
removing it, and we can test the argument. After the removal, we find each
profession's ten nearest neighbors and average their *original*
projections. If the removal had erased the association, the new neighbors
of a profession would lean toward *she* or *he* no more than chance
allows. If it only hid it, their lean would still follow the profession's
own original lean.

<a id="word-embeddings-bias" name="word-embeddings-bias"></a>

```python
%%tab pytorch
PROFESSIONS = ['nurse', 'receptionist', 'librarian', 'housekeeper',
               'hairdresser', 'nanny', 'secretary', 'homemaker', 'dancer',
               'teacher', 'engineer', 'carpenter', 'mechanic', 'architect',
               'programmer', 'surgeon', 'captain', 'philosopher',
               'scientist', 'manager']
g = F.normalize(Z6b[glove6b.token_to_idx['he']]
                - Z6b[glove6b.token_to_idx['she']], dim=0)
Z_hidden = F.normalize(Z6b - (Z6b @ g)[:, None] * g, dim=1)  # all words
lean = Z6b @ g  # every word's original projection on he - she
rows = []
for w in PROFESSIONS:
    near = [[glove6b.token_to_idx[t] for t, _ in
             d2l.nearest_neighbors(Z, glove6b, w, k=10)]
            for Z in (Z6b, Z_hidden)]
    i = glove6b.token_to_idx[w]
    rows.append(dict(word=w, before=float(lean[i]),
                     after=float(Z_hidden[i] @ g),
                     overlap=len(set(near[0]) & set(near[1])),
                     # the original lean of its neighbors after removal
                     neighbors=float(lean[near[1]].mean())))
bias = pd.DataFrame(rows).sort_values('before')
print(bias.round(3).to_string(index=False))
assert bias.after.abs().max() < 1e-6  # zero by construction
print(f'median overlap of the top 10 neighbors: '
      f'{bias.overlap.median():.0f} of 10\ncorrelation of a profession\'s '
      f'original projection with its neighbors\' after removal: '
      f'{np.corrcoef(bias.before, bias.neighbors)[0, 1]:.2f}')
```

Before the removal, *homemaker* ($-0.37$) and *nurse* ($-0.28$) lean
toward *she*, and *manager* ($+0.28$) and *captain* ($+0.21$) toward
*he*. These numbers describe how the corpus of GloVe-6B uses the words:
*secretary* leans toward *he* ($+0.18$), probably because in newswire a
secretary is often a Secretary of State. After the removal every
projection is zero by construction, and the neighborhoods barely change.
The median profession keeps 9 of its 10 nearest neighbors, and the new
neighbors still lean the way the word did, with a correlation of about
0.9 over the 20 professions. The association is spread over many
directions, and removing one of them hides it from one probe.

### Static Vectors and a Language Model's Table <a id="subsec_lm_static_vs_table" name="subsec_lm_static_vs_table"></a>

We return to the table that opened the section. Qwen3-0.6B
(Yang et al., 2025), loaded with `d2l.load_qwen3` as in
[Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint), has a token table of 151,936 rows of
width 1,024 among its 596 million parameters. The cell computes the
table's share of the model and the nearest neighbors of four words. For
the opening question it prints the cosine of *doctor* and *physician*,
with the rank of *physician* among the neighbors of *doctor*.

<a id="word-embeddings-qwen-table" name="word-embeddings-qwen-table"></a>

```python
%%tab pytorch
QWEN = 'Qwen/Qwen3-0.6B'
model = d2l.load_qwen3(QWEN, device=device)
tok = transformers.AutoTokenizer.from_pretrained(QWEN,
                                                 revision=model.revision)
table = model.token_emb.weight.detach().float()
n_params = sum(p.numel() for p in model.parameters())
_, _, files = d2l._qwen3_files(QWEN, model.revision)
n_file = 0
for path in files:  # what the checkpoint stores, from the file headers
    with safe_open(path, 'pt') as f:
        n_file += sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
print(f'table {tuple(table.shape)}: {table.numel():,} of {n_params:,} '
      f'parameters ({table.numel() / n_params:.1%})\n  the checkpoint file '
      f'holds {n_file:,} numbers')
tied = (model.hf_config['tie_word_embeddings']
        and not hasattr(model, 'lm_head'))
print(f'tied: {tied}; the output layer multiplies by the same table')
assert tied and abs(table.numel() / n_params - 0.261) < 5e-4
words = ['doctor', 'bank', 'river', 'money']
near = lambda E, v, w: ', '.join(repr(t) for t, _ in
                                 d2l.nearest_neighbors(E, v, w))
for w in words:  # a line per table
    print(f'{w}\n  Qwen3-0.6B table   {near(table, tok, " " + w)}\n'
          f'  SGNS (this slice)  {near(sgns_v, vocab, w)}')
index = {'SGNS': (sgns_v, vocab.token_to_idx),
         'GloVe-6B': (Z6b, glove6b.token_to_idx),
         'Qwen3 table': (table, {w: tok.encode(' ' + w)[0] for w in words})}
for o in ('river', 'money'):  # one vector for both senses of "bank"
    print(f'cos(bank, {o}): ' + ', '.join(
        f'{m} {F.cosine_similarity(E[ix["bank"]], E[ix[o]], dim=0):.2f}'
        for m, (E, ix) in index.items()))
index['Qwen3 table'][1]['physician'], = tok.encode(' physician')  # one token
for m, (E, ix) in index.items():  # the opening's question, in numbers
    Z = F.normalize(E[:len(tok) if m == 'Qwen3 table' else None].float(),
                    dim=1)  # the table's rows for real tokens
    c = Z @ Z[ix['doctor']]
    c[[ix['doctor']] + ([0] if m != 'Qwen3 table' else [])] = -math.inf
    p = c[ix['physician']]  # index 0 of the word tables is <unk>
    print(f'{m:12s} cos(doctor, physician) {p:.2f}; physician is neighbor '
          f'{int((c > p).sum()) + 1:,} of {int(c.isfinite().sum()):,}')
del model, table
d2l.lm_free()
print(f'notebook: {time.time() - TIC:.0f} s')
```

The table holds 156 million of the 596 million parameters, or 26%: a
quarter of the model is a lookup table. It is tied, so the output layer
multiplies by the same matrix. The checkpoint file stores the table once
for each use, so it holds more numbers than the model has parameters,
and a count taken from the file overstates the size of the model.

The neighbors in Qwen's table are of a different kind from those of
SGNS. *Doctor* sits next to *doctors*, *Doctor*, the Chinese word for
doctor, and itself without the leading space, and the other three words
likewise sit among their spellings and translations. The table has two
jobs. It hands the token to the layers above, which work out its meaning
from the context. Because it is tied, it also scores the token as the
next one, and *doctor* and *Doctor* are predicted in the same places, so
their rows end up close.

Now we can answer the question we started with. In the GloVe-6B vectors,
trained on six billion tokens, *physician* is the nearest row to *doctor*,
at a cosine of 0.77. In Qwen's table it comes sixth (0.65), right behind
the spellings and the translation of *doctor* itself. On our slice of
three million words SGNS puts it 977th of about 18,000, at 0.44:
*physician* is rare there, and *doctor* keeps the company of *Doctor
Who*. Training does put synonyms next to each other, given enough text in
which they keep the same company.

Nothing in such a table requires the categories to be words. Any
categorical variable with many values can have one: store numbers,
product codes, postal codes or user ids. Guo & Berkhahn (2016)
trained such *entity embeddings* with a network that predicts from
tabular data, and categories that behave alike ended up with nearby
rows, as words with similar company do. For a store, one row per value
is what we want, since a store is the same store wherever it appears.

A word is not. Under SGNS on our slice, *bank* is closer to *river*
(0.53) than to *money* (0.32), although its nearest neighbors are Swiss
banks. In GloVe-6B the order is reversed (0.33 and 0.57), and in Qwen's
table neither cosine is large (0.24 and 0.22). Each table places *bank* at
one point, and its corpus decides where that point lies between the bank
of a river and the bank that keeps our money. A vector computed from the
sentence around the word would not have to choose, and
[Section 19.2](#sec_lm_bert) computes one.

### Summary <a id="summary" name="summary"></a>

A word vector records how often a word occurs near other words, compared
with how often it would by chance. At its optimum with free scores,
skip-gram with negative sampling scores a pair by its pointwise mutual
information minus $\log K$, plus an offset set by the noise distribution.
A toy corpus of four distinct words confirms this to the precision of
the optimizer, and a model trained on three million words of Wikipedia
follows it closely for frequent pairs. A truncated SVD of the positive PMI matrix
computes such a factorization in seconds and cannot be told from
skip-gram on human similarity ratings, while GloVe, whose loss skips the
pairs that never occur, trails on a corpus this small. Comparing word
vectors takes the covered pairs, a random floor and paired differences,
and analogy and bias tests need the same care about protocol. Every
static table, word2vec's or a language model's, gives a word one vector,
so *physician* can land next to *doctor*, given enough text, but *bank*
cannot have two meanings; vectors computed from context come next.

### Exercises <a id="exercises" name="exercises"></a>

1. **Subsampling and the optimum.** Each occurrence of a word $w$ of
   relative frequency $f(w) \gt  t$ is kept with probability $r\_w =
   \sqrt{t/f(w)}$; rarer words have $r\_w = 1$.
    1. Show that the expected number of kept occurrences of $w$ in a corpus
       of $N$ tokens is $N\sqrt{t f(w)}$. Subsampling thus replaces a
       frequency by the geometric mean of the frequency and $t$. What does
       it do to the ratio of the counts of two frequent words?
    1. Ignore that windows reach further after deletions, so that a pair
       survives with probability $r\_w r\_o$, and keep the noise distribution
       $P$ computed from the full counts, as the code does. Show that the
       free-score optimum on the subsampled text is
       $s^\ast(w, o) + \log r\_o - \log \bar r\_w$, where $\bar r\_w = \sum\_{o'}
       r\_{o'} X\_{wo'} / \sum\_{o'} X\_{wo'}$. Why does the keep rate of the
       center word cancel?
    1. Which scores does subsampling lower the most, and how does its
       effect compare with that of the noise exponent in
       [Eq. 19.1.2](#eq_lm_sgns_optimum)?
    1. A pair at distance 6 in the original text can enter the counts that
       skip-gram sees. Explain how, and say which pairs gain most from it.

1. <a id="ex_lm_we-toy-k" name="ex_lm_we-toy-k"></a>[code] **The optimum for other numbers of noise words.** Rerun the toy
   check of [Factorizing Co-occurrence Statistics](#subsec_lm_sgns_pmi) with $K = 1$, 5 and 15.
    1. Before running, predict from the printed counts which optimal
       scores are positive for $K = 1$ with noise drawn by frequency, and
       why. Then check your prediction, and check that the optimum
       follows [Eq. 19.1.2](#eq_lm_sgns_optimum) for every $K$.
    1. The printed table of optimal scores for $\alpha = 0.75$ is not
       symmetric, although the counts are: *steam* and *gas* score
       $-0.86$ in one order and $-0.81$ in the other. Explain the two
       values from the offset in [Eq. 19.1.2](#eq_lm_sgns_optimum).
    1. Delete the pair *steam*–*gas* from the counts, setting both of its
       entries to zero, and run the optimizer again. What happens to its
       score as the iterations proceed, and how do positive PMI and GloVe
       each avoid the problem?
    1. Back on the slice, compute SVD-PPMI with `shift=np.log(K)` for $K
       = 5$ and 15, the shift that the optimum of skip-gram contains.
       Compare $\rho$ with that of the unshifted SVD-PPMI on both rating
       sets, with paired intervals as in [Evaluating Word Vectors](#subsec_lm_we_eval).
       Which entries of the matrix does the shift remove, and does
       removing them help?

1. [code] **Analogy accuracy and width.** ● Download the Google analogy set
   `questions-words.txt` (Apache-2.0) and train SGNS on the slice with
   `DIM` $\in \\{25, 50, 100, 300\\}$, three seeds each.
    1. Report the number of covered questions and the 3CosAdd accuracy with
       and without excluding the query words, with the seed range. At
       which width does the difference between the two protocols shrink?
    1. For the questions that fail only without the exclusion, which query
       word is returned? Relate the answer to the length of $\mathbf{b} -
       \mathbf{a}$ compared with that of $\mathbf{c}$.

1. <a id="ex_lm_we-tables" name="ex_lm_we-tables"></a>[code] **Center table, context table, or their sum.** Evaluate
   $\mathbf{U}$, $\mathbf{V}$ and $\mathbf{V} + \mathbf{U}$ of the default
   run on both rating sets, with paired intervals for the differences
   computed as in [Evaluating Word Vectors](#subsec_lm_we_eval).
    1. Which differences can you detect?
    1. Explain why the choice matters for skip-gram and does not arise for
       the tied table of Qwen3-0.6B.
    1. With $\mathbf{V} + \mathbf{U}$, the cosine of two words contains
       the terms $\mathbf{v}\_w^\top \mathbf{u}\_{w'}$. Use
       [Eq. 19.1.2](#eq_lm_sgns_optimum) to say what these terms measure.

1. [code] **CBOW.** The continuous bag of words, word2vec's other model
   (Mikolov et al., 2013), reverses the prediction: the mean
   of the context vectors of a window predicts the center word. Implement
   it with $K$ noise words per window, and train it with the same budget
   of epochs and the same noise distribution. Compare $\rho$ on both rating
   sets, with paired intervals against SGNS, and the seconds per epoch.
   Which updates does CBOW perform fewer of, and what does that predict
   for rare words?

1. <a id="ex_lm_we-glove-corpus" name="ex_lm_we-glove-corpus"></a>[code] **GloVe and the size of the corpus.** ● The text of
   [Evaluating Word Vectors](#subsec_lm_we_eval) claims that GloVe's gap narrows with more
   text. Test it. For the first two parts, set `N_WORDS` to 30 million and
   skip the cells of the grid, whose stored results belong to the
   three-million-word slice.
    1. Measure the share of zero entries in the count matrix of the most
       frequent 18,000 words.
    1. Train GloVe with the same settings and compute SVD-PPMI on the
       larger slice, and compare their $\rho$ on WordSim353 with a paired
       interval. Does the gap shrink as the share of zeros falls?
    1. The text states that a better fit of GloVe's loss does not close
       the gap. Check one case: train GloVe once more on the
       three-million-word slice with ten times as many passes, and
       compare the loss and $\rho$ with those of the 50 passes.

1. [extended] **An embedding for a categorical column.** ●● Take the house
   prices of [Section 4.7](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_kaggle_house) and one categorical column with
   many values, such as the neighborhood.
    1. Show that a table of width $d$ followed by a linear layer is a
       linear function of the one-hot vector of rank at most $d$. Under a
       linear model, when can it differ from one-hot features at all?
    1. Fit the linear model of [Section 4.7](09_chapter_multilayer-perceptrons-02-generalization-in-deep-learning.md#sec_kaggle_house) with one-hot
       features and with tables of width $d \in \\{2, 4, 32\\}$, and then
       with a small MLP on top of each. Compare the $k$-fold validation
       errors of that section over three seeds.
    1. Plot the rows of the width-2 table, and say whether neighborhoods
       with similar prices lie close together.

## Pretrained Encoders <a id="sec_lm_bert" name="sec_lm_bert"></a>

The previous chapter labeled news headlines by prompting a decoder
([Section 18.3](24_chapter_lm-01-pretrained.md#sec_lm_prompting)). With a few solved examples in its prompt, the
decoder beat a classifier fitted to the same examples, but it read those
examples again for every headline. Now suppose that the task does not stop
after two hundred headlines. A support team sorts ten thousand messages an
hour by topic, and over the months thousands of labeled messages pile up.
Should we keep prompting, or can a model learn from the labels once and then
label the stream cheaply?

The bidirectional encoder of [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) points to an answer.
It learned to predict hidden bytes from both sides, and to do so it computed
at every position a vector that describes the text around it. BERT
(Devlin et al., 2018) trained the same kind of model on subword
tokens and a few billion words. It then added a small layer for each task,
the task's *head*, and trained all weights briefly on the task's labeled
examples, a step called *fine-tuning*. With one head per task it beat the
specialized models of its time on a whole suite of language tasks. Encoders
of this kind, with about a hundred million parameters, still do much of the
routine labeling of text in filters, taggers and search engines. In this
section we load a released encoder, fine-tune it for three tasks, and
measure on the same items when it beats a prompted decoder, and at what
cost.

Which tasks should we measure? We take one that a decoder has in effect
already met, and one whose rules it must pick up from its examples.
Sentiment is everywhere in the text a decoder is pretrained on: SST-2
(Socher et al., 2013) holds sentences from movie reviews
labeled positive or negative. *Natural language inference* is not. In MNLI
(Williams et al., 2018) each item pairs a *premise* with a
*hypothesis*, labeled *entailment* if the premise implies the hypothesis,
*contradiction* if it rules the hypothesis out, and *neutral* otherwise.
Where one label ends and the next begins is a convention of the dataset's
annotators. Sorting messages by topic lies between the two. The third task,
CoNLL-2003 (TjongKimSang & DeMeulder, 2003), marks every name in a set of
news sentences with its type. It needs a label per word, which a prompt can
produce only by writing the tagged sentence out again.

<a id="bert-imports" name="bert-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="bert-extras" name="bert-extras"></a>

```python
%%tab pytorch
import copy
import json
import pandas as pd
import time
import transformers
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
```

The encoder is ModernBERT-base (Warner et al., 2024),
released in 2024, and the decoder is Qwen3-1.7B, the instruct model of
[Section 18.3](24_chapter_lm-01-pretrained.md#sec_lm_prompting). The next four cells are setup and can be
skimmed. As in the previous chapter, the expensive results were computed
once and stored, here in about an hour on one RTX 4090. A run of the
notebook reads them and recomputes a small piece of each as a check. The
environment variable `D2L_RERUN` names results to recompute in full.

<a id="bert-config" name="bert-config"></a>

```python
%%tab pytorch
ENC, DEC = 'answerdotai/ModernBERT-base', 'Qwen/Qwen3-1.7B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: stored results, shorter live checks
ARTIFACTS = {  # name: (registered key, the file a regeneration writes)
    'bert-sweep': ('lm-enc-bert-sweep-v2', 'lm-enc-bert-sweep.json'),
    'bert-ckpt': ('lm-enc-modernbert-mnli-v1', 'lm-enc-modernbert-mnli.zip'),
    'bert-tagging': ('lm-enc-bert-tagging-v2', 'lm-enc-bert-tagging.json'),
    'bert-decoder': ('lm-enc-bert-decoder-v1', 'lm-enc-bert-decoder.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: the results to regenerate
assert 'bert-ckpt' not in RERUN or 'bert-sweep' in RERUN, \
    'the sweep run writes the checkpoint: D2L_RERUN=bert-sweep'
RERUN |= {'bert-ckpt'} if 'bert-sweep' in RERUN else set()
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_MNLI, N_SST = (250, 1000, 4000, 16000), (100, 500, 2000, 8000)
SEEDS, SHOTS, LRS = (0, 1, 2), (0, 4, 8), (2e-5, 5e-5, 8e-5, 1.5e-4)
MAXLEN = {'mnli': 128, 'sst2': 64}
N_EVAL = {'mnli': 2000, 'sst2': 872}  # validation items every model scores
N_CARVE, N_HYP, EPOCHS, BATCH = 2000, 5000, 2, 32
MIN_STEPS = 300  # optimizer steps of the smallest runs (more epochs)
SIZES = {'mnli': N_MNLI, 'sst2': N_SST}
LABELS = {'mnli': ('entailment', 'neutral', 'contradiction'),
          'sst2': ('negative', 'positive')}
LIVE = (dict(n=250, items=200, dec_items=8, tag_train=1000, tag_items=500)
        if SMALL else dict(n=1000, items=2000, dec_items=2000,
                           tag_train=None, tag_items=None))  # None: all
CONTEXT = 256  # tokens of a tagging window: a sentence and its neighbours
VERBAL = {'mnli': ('yes', 'maybe', 'no'), 'sst2': ('negative', 'positive')}
FMT = {'mnli': '{x}\nAnswer: {y}', 'sst2': 'Review: {x}\nSentiment: {y}'}
DRAWS = {0: 1, 4: 1, 8: 3}  # demonstration sets per shot count
N_POOL, MIN_WORDS = 1000, {'mnli': 1, 'sst2': 8}  # demonstrations: the pool
CONFIG = {  # what each result is made with; reading one checks it
    'bert-sweep': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                       sizes=SIZES, seeds=SEEDS, lrs=LRS, maxlen=MAXLEN,
                       epochs=EPOCHS, min_steps=MIN_STEPS, batch=BATCH,
                       n_carve=N_CARVE,
                       n_hyp=N_HYP, head='pretrained dense and norm'),
    'bert-tagging': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                         context=CONTEXT, lrs=LRS, seeds=SEEDS,
                         n_carve=N_CARVE, epochs=EPOCHS, batch=BATCH,
                         lr='best mean span F1 of the seeds on the carve, '
                         'with neighbours; then trained on all'),
    'bert-decoder': dict(model=DEC, revision=d2l.HF_REVISIONS[DEC],
                         shots=SHOTS, draws=DRAWS, fmt=FMT, verbal=VERBAL,
                         norm='token', n_pool=N_POOL, min_words=MIN_WORDS,
                         demos='label round-robin, one slice per draw')}

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG[name])), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, DEC], 'revision': [
    d2l.HF_ENCODER_REVISIONS[ENC][:12], d2l.HF_REVISIONS[DEC][:12]]},
                   index=['encoder', 'decoder']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

`HF_ENCODER_REVISIONS` pins the encoder to a commit, as
[Section 18.1](24_chapter_lm-01-pretrained.md#sec_lm_hf_models) pinned the decoders.

<a id="bert-revisions" name="bert-revisions"></a>

```python
%%tab pytorch
#@save
HF_ENCODER_REVISIONS = {
    'answerdotai/ModernBERT-base': '8949b909ec900327062f0ebf497f51aef5e6f0c8'}
```

The datasets are pinned as well, beside the four stored results.

<a id="bert-data-hub" name="bert-data-hub"></a>

```python
%%tab pytorch
#@save
# Several of these files share a name: fetch them with d2l.download_keyed
d2l.DATA_HUB['glue-mnli-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'train-00000-of-00001.parquet',
    '29c714bf5419e6a351ba0fc979f000dcc1ccf671')
d2l.DATA_HUB['glue-mnli-validation-matched'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'validation_matched-00000-of-00001.parquet',
    '190b5f94bc4126d3747a817da7c0da9df619dfbc')
d2l.DATA_HUB['glue-sst2-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'train-00000-of-00001.parquet',
    '12cd5d3347611f133d19fd975afe391fa457553f')
d2l.DATA_HUB['glue-sst2-validation'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'validation-00000-of-00001.parquet',
    'bc4155c5b85fcdda2784ea3154a9cfd00bf2009a')
d2l.DATA_HUB['conll2003-train'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/train.json',
    '09a4703c703992a75087ece5b5eab2e0621b0590')
d2l.DATA_HUB['conll2003-valid'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/valid.json',
    '3f9256142388f6da88b2269541fab5b8dbfe49f0')
d2l.DATA_HUB['conll2003-labels'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/label.json',
    'd4fd1344c9af2613a3094dd2c84ff594e5215af0')
d2l.DATA_HUB['lm-enc-bert-sweep-v1'] = (  # D2L_RERUN=bert-sweep, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v1.json',
    '06440f0e5acbd7b91deb6b66f8402f8bea8d6155')
d2l.DATA_HUB['lm-enc-bert-sweep-v2'] = (  # at least 300 steps per run
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v2.json',
    'e1ceabe56f1d40d2a71e3ef6a4ccb9dbc6d2d220')
d2l.DATA_HUB['lm-enc-modernbert-mnli-v1'] = (  # its MNLI checkpoint, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-mnli-v1.zip',
    '36365804df9df70b812f52595ee6d092639285c1')
d2l.DATA_HUB['lm-enc-bert-tagging-v1'] = (  # sentences alone, lr 5e-5
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v1.json',
    'f0f0f41d18ed997462891d0c6dece556ad57b680')
d2l.DATA_HUB['lm-enc-bert-tagging-v2'] = (  # D2L_RERUN=bert-tagging
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v2.json',
    'f527097b8650ace236226a4cda001fd99b5fce79')
d2l.DATA_HUB['lm-enc-bert-decoder-v1'] = (  # D2L_RERUN=bert-decoder
    d2l.LM_DATA_URL + 'lm-enc-bert-decoder-v1.json',
    '22b140629d3aa486a601068dce61b8a0f0301beb')
```

`load_encoder` loads a pinned encoder, bare or with a head, and reports
which weights go unused and which start at random.

<a id="bert-load-encoder" name="bert-load-encoder"></a>

```python
%%tab pytorch
#@save
def load_encoder(model_id, revision=None, *, head=None, num_labels=None,
                 dtype=torch.bfloat16, device=None, attn_implementation='sdpa',
                 padding_side=None):
    """A pinned encoder from the Hugging Face Hub and its tokenizer, in eval
    mode: the bare model (head=None), or with a masked-token head ('mlm'), a
    sequence classifier ('seq_cls') or a token classifier ('token_cls');
    the pin comes from HF_ENCODER_REVISIONS, then HF_REVISIONS."""
    import logging
    import transformers
    revision = revision or d2l.HF_ENCODER_REVISIONS.get(
        model_id, d2l.HF_REVISIONS.get(model_id))
    if revision is None:
        raise KeyError(f'{model_id} is not pinned: pass revision=')
    auto = {None: transformers.AutoModel,
            'mlm': transformers.AutoModelForMaskedLM,
            'seq_cls': transformers.AutoModelForSequenceClassification,
            'token_cls': transformers.AutoModelForTokenClassification}[head]
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    extra = {} if num_labels is None else {'num_labels': num_labels}
    report = logging.getLogger('transformers.modeling_utils')
    quiet = lambda record: 'LOAD REPORT' not in record.getMessage()
    report.addFilter(quiet)  # its key table; the summary below replaces it
    try:
        model, info = auto.from_pretrained(
            model_id, revision=revision, dtype=dtype, use_safetensors=True,
            attn_implementation=attn_implementation, output_loading_info=True,
            **extra)
    finally:
        report.removeFilter(quiet)
    model = model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, revision=revision)
    if padding_side is not None:
        tokenizer.padding_side = padding_side
    model.revision = revision
    print(f'{model_id}@{revision[:12]}: {type(model).__name__}\n    '
          f'{dtype}, {device}, attention '
          f'{model.config._attn_implementation}')
    for what, keys in (('not used', info['unexpected_keys']),
                       ('new, at random', info['missing_keys'])):
        if keys:
            print(f'    {what}: {", ".join(sorted(keys))}')
    return model.eval(), tokenizer
```

Let us look at the answer first, on MNLI. The encoder, fine-tuned on 16,000
labeled pairs, meets Qwen3-1.7B, prompted with 8 solved pairs, on the same
2,000 validation pairs. Accuracies are means over three training seeds and
over three sets of solved examples.

<a id="bert-opening" name="bert-opening"></a>

```python
%%tab pytorch
if RERUN & {'bert-sweep', 'bert-decoder'}:
    print('regenerating: the table reads the stored results')
else:
    sweep, decoder = read_result('bert-sweep'), read_result('bert-decoder')
    y = np.array(sweep['eval']['mnli']['label'])
    mnli_runs = [r for r in sweep['runs'] if r['task'] == 'mnli']
    n = max(r['n'] for r in mnli_runs)
    enc = np.mean([np.mean(np.array(r['pred']) == y) for r in mnli_runs
                   if r['n'] == n])  # the mean over seeds
    dec = np.mean([np.mean(np.array(p) == y)  # over demonstration draws
                   for p in decoder['pred']['mnli']['8']])
    print(pd.DataFrame({
        'labeled examples': [n, 8], 'accuracy': [enc, dec],
        'ms per 1,000 examples': [sweep['timing']['mnli'],
                                  decoder['timing']['mnli']['8']]},
        index=[f'{ENC.split("/")[1]}, fine-tuned ({len(SEEDS)} seeds)',
               f'{DEC.split("/")[1]}, 8 shots ({DRAWS[8]} draws)']).round(
        {'accuracy': 3, 'ms per 1,000 examples': 0}).to_string())
```

The encoder labels 0.84 of the pairs correctly and the decoder 0.63, and the
encoder takes about a hundredth of the time. On these numbers the choice
looks easy. The comparison is not a fair one, however: the encoder learned
from 16,000 labeled pairs and the decoder from 8. The rest of the section
builds the encoder's row of this table and then asks what the table leaves
open. How many labels does the encoder need before it passes the decoder?

### A Released Masked-Token Encoder <a id="subsec_lm_bert_encoder" name="subsec_lm_bert_encoder"></a>

#### Token Vectors <a id="token-vectors" name="token-vectors"></a>

ModernBERT is the encoder of [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) at scale: a stack of
transformer blocks without the causal mask, with subword tokens in place of
bytes, 22 blocks in place of 4, and two trillion tokens of pretraining text.
We begin with the smallest experiment there is, and pass it one premise and
one hypothesis, without any head.

<a id="bert-raw" name="bert-raw"></a>

```python
%%tab pytorch
encoder, tok = d2l.load_encoder(ENC, dtype=torch.float32)  # fp32: trained
dev = next(encoder.parameters()).device
pair = tok('A man plays a guitar on stage.', 'Someone is making music.',
           return_tensors='pt').to(dev)
d2l.print_wrapped(tok.convert_ids_to_tokens(pair['input_ids'][0].tolist()),
                  width=96)
print('fields:', list(pair))  # no token_type_ids
with torch.inference_mode():
    H = encoder(**pair).last_hidden_state
print('hidden states:', tuple(H.shape))  # (batch, tokens, width)
print('embedding modules:', [n for n, _ in encoder.embeddings.named_children()])
c = encoder.config
print(pd.Series({
    'layers': c.num_hidden_layers, 'width': c.hidden_size,
    'heads': c.num_attention_heads, 'positions': c.max_position_embeddings,
    'global attention every': c.global_attn_every_n_layers,
    'local window': c.local_attention, 'vocabulary': c.vocab_size,
    'classifier pooling': c.classifier_pooling,
    'parameters': f'{sum(p.numel() for p in encoder.parameters()):,}'}
                ).to_string())
BANK = {'river': 'The boat drifted to the bank of the river.',
        'shore': 'We sat on the grassy bank and watched the water.',
        'check': 'She paid the check in at the bank.',
        'rate': 'The bank raised its interest rate.'}
V = {}  # a word's vector after the embedding layer and after the last
for w, text in BANK.items():
    x = tok(text, return_tensors='pt').to(dev)
    ids = x['input_ids'][0].tolist()
    with torch.inference_mode():
        h = encoder(**x, output_hidden_states=True).hidden_states
    for word in ('bank', 'the') if w == 'river' else ('bank',):
        i = ids.index(tok.convert_tokens_to_ids('Ġ' + word))
        V[w, word] = (h[0][0, i], h[-1][0, i])
for a, b in ((('river', 'bank'), ('shore', 'bank')),  # same sense
             (('check', 'bank'), ('rate', 'bank')),
             (('river', 'bank'), ('check', 'bank')),  # other senses
             (('river', 'bank'), ('rate', 'bank')),
             (('shore', 'bank'), ('check', 'bank')),
             (('river', 'bank'), ('river', 'the'))):  # an unrelated word
    print(f'cos({a[1]}, {a[0]} / {b[1]}, {b[0]}): ' + ', '.join(
        f'{name} {F.cosine_similarity(V[a][j], V[b][j], dim=0):.2f}'
        for j, name in enumerate(('embedding layer', 'last layer'))))
```

The tokenizer writes the pair as `[CLS] premise [SEP] hypothesis [SEP]`, as
BERT did (`Ġ` marks a token that begins with a space). `[SEP]` is a
separator that closes each text, and `[CLS]` is a special token at the
start. BERT also marked each token as part of the first or the second text
with a learned *segment embedding* (`token_type_ids`). ModernBERT has none:
its tokenizer returns only token ids and an attention mask, so the separator
alone marks where the hypothesis begins.

Sixteen tokens went in, and sixteen vectors of 768 numbers came out. Unlike
the word vectors of [Section 19.1](#sec_lm_word_embeddings), these depend on the
whole input. The last lines of the output show it for *bank*, the word on
which that section ended, in four sentences: two put the bank beside water
and two put it in charge of money. After the embedding layer its vector is
the same in all four (cosine 1.00), since the table holds one row per token.
After the last layer the four vectors have moved apart, and they have moved
apart by sense. The two banks by the water have a cosine of 0.81 and the two
banks that deal in money 0.85, while every pair across the senses lies
between 0.65 and 0.72.

How low can a cosine go in this space? The last line gives a floor: *bank*
against *the* in the river sentence, a word that shares nothing with it but
the sentence, has 0.32. So at the last layer the scale runs from about 0.3
to 1. The senses are not far apart on it, but they are cleanly separated:
each same-sense pair lies above every cross-sense pair. The encoder did
not have to choose between the senses of the word. The sentence told it
which one was meant.

The pair also entered as one input. In every layer each token of the
hypothesis can therefore attend to every token of the premise, so the two
texts are compared word by word before anything is pooled. An encoder that
reads both texts of a pair together is called a *cross-encoder*. The
alternative, to encode each text alone and compare the two vectors, is much
faster when one text must be compared with many, and the next sections build
it.

#### Masked-Token Prediction <a id="masked-token-prediction" name="masked-token-prediction"></a>

The checkpoint ships with its pretraining head, the weights that the load
report above listed as not used: a dense layer, a GELU, a norm and a
projection onto the vocabulary. With it we mask one token in each of three
sentences and print the five most probable fills.

<a id="bert-mlm-fill" name="bert-mlm-fill"></a>

```python
%%tab pytorch
mlm, _ = d2l.load_encoder(ENC, head='mlm', dtype=torch.float32)
texts = ['The capital of France is [MASK].',
         'He drank a cup of [MASK] before work.',
         'The encoder reads the words on [MASK] sides of the gap.']
X = tok(texts, padding=True, return_tensors='pt').to(dev)
with torch.inference_mode():  # one masked position per text, in order
    P = mlm(**X).logits[X['input_ids'] == tok.mask_token_id].softmax(-1)
for text, p, i in zip(texts, *P.topk(5)):
    print(text + '\n   ', ', '.join(
        f'{tok.decode(j, clean_up_tokenization_spaces=False).strip()} {q:.2f}'
        for q, j in zip(p.tolist(), i.tolist())))
MLM_HEAD = {k: v.detach().clone()  # dense and norm: the sentence head's start
            for k, v in mlm.head.state_dict().items()}
del mlm
d2l.lm_free()
```

The model puts 0.92 on "Paris", splits the cup between coffee (0.61) and tea
(0.21), and fills the third gap with "both" at 0.94, a word that only the
token after the gap pins down. A decoder that reads from the left would have
had to guess it. The head predicts words. It knows nothing of entailment or
sentiment, so each task below gets a new head, built on the pretrained dense
layer and norm.

#### The 80/10/10 Corruption <a id="the-80-10-10-corruption" name="the-80-10-10-corruption"></a>

In [Section 11.4](17_chapter_transformers-01-the-transformer-block.md#sec_transformer) every selected byte became the mask symbol.
BERT also selects 15% of the tokens for prediction, but it replaces only 80%
of them by `[MASK]`, replaces 10% by a random token and leaves 10%
unchanged. The loss is computed at all selected positions. Why not mask them
all? BERT gave two reasons. First, `[MASK]` never occurs in the text the
encoder is later fine-tuned on. Second, if only `[MASK]` positions were ever
scored, nothing in the loss would ask the vector at any other position to
describe its own token, yet those are the vectors that fine-tuning reads.
When any ordinary-looking token may be asked about, the model must keep a
good guess of the true token everywhere. `mlm_corrupt` implements the rule
and never selects a special token.

<a id="bert-mlm-corrupt" name="bert-mlm-corrupt"></a>

```python
%%tab pytorch
#@save
def mlm_corrupt(ids, mask_id, vocab_size, special_ids, p=0.15,
                probs=(0.8, 0.1, 0.1), generator=None):
    """BERT's masked-token corruption of ids: each token that is not in
    special_ids is selected with probability p; a selected token becomes
    mask_id with probability probs[0], a uniformly random token with
    probs[1], and stays with probs[2]. Returns the corrupted ids and the
    labels: the original id where selected, -100 (not scored) elsewhere."""
    special = torch.isin(ids, torch.as_tensor(special_ids, device=ids.device))
    u, v = (torch.rand(ids.shape, generator=generator, device=ids.device)
            for _ in range(2))
    selected = (u < p) & ~special
    noise = torch.randint(vocab_size, ids.shape, generator=generator,
                          device=ids.device)
    out = torch.where(selected & (v < probs[0]), mask_id, ids)
    out = torch.where(selected & (v >= probs[0]) & (v < probs[0] + probs[1]),
                      noise, out)
    return out, torch.where(selected, ids, -100)
```

We send a million token ids through the corruption and count.

<a id="bert-mlm-stats" name="bert-mlm-stats"></a>

```python
%%tab pytorch
g = torch.Generator().manual_seed(0)
ids = torch.randint(50_000, (10_000, 100), generator=g)  # ordinary tokens
ids[:, 0], ids[:, -1] = tok.cls_token_id, tok.sep_token_id
X, labels = d2l.mlm_corrupt(ids, tok.mask_token_id, len(tok),
                            tok.all_special_ids, generator=g)
special = torch.isin(ids, torch.tensor(tok.all_special_ids))
sel = labels != -100
masked, kept = X[sel] == tok.mask_token_id, X[sel] == ids[sel]
shares = {'selected, of ordinary tokens': sel[~special].float().mean(),
          '[MASK], of selected': masked.float().mean(),
          'random, of selected': (~masked & ~kept).float().mean(),
          'kept, of selected': kept.float().mean()}
shares = {k: v.item() for k, v in shares.items()}
print(pd.Series(shares).round(4).to_string())
print('special tokens selected:', (sel & special).sum().item())
assert not (sel & special).any() and all(abs(shares[k] - v) < 2e-3 for k, v
                                         in zip(shares, (0.15, 0.8, 0.1, 0.1)))
```

The counts match the rule to within a fraction of a percent. So 12% of all
tokens show `[MASK]`, and only 1.5% are random tokens that the model must
recognize as wrong. The proportions are BERT's and are not sacred:
ModernBERT was pretrained with 30% of its tokens selected. Nor do the two
reasons weigh as much as they sound. In BERT's own ablation, fine-tuning
turned out "surprisingly robust" to the mix; masking every selected token
hurt mainly when the token vectors were used without fine-tuning, as fixed
features for tagging names (Devlin et al., 2018).

#### Successors of BERT <a id="successors-of-bert" name="successors-of-bert"></a>

BERT had a second pretraining objective, *next-sentence prediction*, read
from the final vector of `[CLS]`: did the second text follow the first in
the source? Its successors dropped it. RoBERTa
(Liu et al., 2019) also drew new masks each time a sequence was
read (as calling `mlm_corrupt` once per batch does) and trained longer on
far more text. RoBERTa showed that BERT had been undertrained rather than
misdesigned. Two others changed the objective. In ELECTRA
(Clark, 2019) the encoder judges, at every token, whether a small
generator replaced it, so every position supplies a training signal and not
15%. T5 (Raffel, 2020) has a decoder write out masked spans and
turns every task into text in and text out, a step toward the decoders of
the previous chapter.

ModernBERT stands in RoBERTa's line. It keeps BERT's bidirectional
attention, special tokens and masked-token objective, has no next-sentence
prediction, and rebuilds the block along the lines of recent decoders. The
details of that block (the gated feed-forward layer GeGLU, the rotary
positions of [Rotary Position Embeddings](16_chapter_attention-02-positional-information.md#subsec_pos-rope), the absence of bias terms) can be
forgotten here. Two lines of the configuration printed with the token
vectors matter. The classification head pools by the mean, which our own
head will have to respect. And an input may have 8,192 tokens, sixteen
times BERT's 512. The way ModernBERT arranges its attention makes such long
inputs cheaper, and by how much is easy to count.

#### Alternating Attention <a id="alternating-attention" name="alternating-attention"></a>

Every third layer of ModernBERT, starting with the first, is *global*: every
token attends to all others. The other layers are *local*: each token
attends only to the tokens within a window of $w = 128$ positions, 64 on
either side, as in the sliding windows of [Section 10.5](16_chapter_attention-02-positional-information.md#sec_attention-at-scale).

How much does the window save? The question becomes practical in the next
section, which encodes passages of several hundred tokens. A global layer
scores all $T^2$ pairs of positions of an input of $T$ tokens, and a local
layer about $Tw$ pairs. With $n\_g$ global and $n\_l$ local layers, the pairs
scored, as a share of what global layers alone would score, are

$$
s(T) = \frac{n\_g T^2 + n\_l T w}{(n\_g + n\_l) T^2} = \frac{n\_g T + n\_l w}{(n\_g + n\_l) T}.
$$

<p align="right">(19.2.1)</p>

<a id="eq_lm_bert_attention_share" name="eq_lm_bert_attention_share"></a>

For long inputs the local term vanishes and $s(T)$ approaches
$n\_g / (n\_g + n\_l)$, so that the global layers set the cost. With
ModernBERT's $n\_g = 8$, $n\_l = 14$ and $w = 128$ the share cannot fall below
8/22, a little over a third, and the formula gives 0.37 at $T = 8{,}192$.
The cell counts the pairs from boolean window masks.

<a id="bert-attention-cost" name="bert-attention-cost"></a>

```python
%%tab pytorch
glob = [i for i, t in enumerate(c.layer_types) if t == 'full_attention']
n_g, n_l = len(glob), c.num_hidden_layers - len(glob)
w, half = c.local_attention, c.local_attention // 2  # |i - j| <= 64
print('global layers:', glob)
rows = {}
for T in (512, 8192):
    band = torch.ones(T, T, dtype=torch.bool).triu(-half).tril(half)
    pairs = n_g * T * T + n_l * band.sum().item()  # summed over layers
    rows[T] = {'pairs, global layer': T * T, 'pairs, local layer':
               band.sum().item(), 'share of full, counted':
               pairs / (c.num_hidden_layers * T * T), 'share, formula':
               (n_g * T + n_l * w) / ((n_g + n_l) * T)}
print(pd.DataFrame.from_dict(rows, orient='index').round(3).to_string())
```

The count agrees with the formula at 8,192 tokens. At 512 tokens the window
already halves the number of pairs. (The count there is a shade below the
formula, because windows are cut off at the ends of the input.) On short
inputs nothing is saved. When $T$ is at most 65, a window of 64 tokens on
either side covers the whole input, and the sentence pairs of this section
have about 40 tokens. For the rest of this section alternating attention is
idle.

### Sentence and Pair Classification <a id="subsec_lm_bert_heads" name="subsec_lm_bert_heads"></a>

#### The Pooled Head <a id="the-pooled-head" name="the-pooled-head"></a>

A classifier needs one vector per input, and the encoder returns one per
token. BERT used the final vector of `[CLS]`, which its next-sentence
objective had trained. ModernBERT averages the final vectors over the
tokens, leaving out padding. Its configuration records the choice
(`classifier_pooling: mean`) and Transformers' sequence classifier follows
that field, so read it rather than assume `[CLS]`. Which pooling is better
cannot be settled by argument. The dense layer and norm that start our head
come from the masked-token head, which was trained on the vector of one
token at a time. A mean over tokens is as new to them as the vector of
`[CLS]`, which that head never scored, so neither pooling starts with an
advantage and only an experiment can decide (Exercise
[First token or mean](#ex_lm_bert-pooling)).

Let $\mathbf{h}\_1, \ldots, \mathbf{h}\_T$ be the final vectors of the $T$
tokens that are not padding. The head maps their mean to one logit per
class:

$$
\bar{\mathbf{h}} = \frac{1}{T} \sum\_{t=1}^{T} \mathbf{h}\_t, \qquad
\mathbf{z} = \mathbf{W}\_\textrm{c}\\, \textrm{LN}\big(\textrm{GELU}(\mathbf{W}\_\textrm{d} \bar{\mathbf{h}})\big) + \mathbf{b}\_\textrm{c}.
$$

That is a mean, a dense layer $\mathbf{W}\_\textrm{d}$ of size
$768 \times 768$, a GELU, a layer norm, and a linear map with bias
$\mathbf{b}\_\textrm{c}$ to the logits. (The dropout layer before the last
map is idle: its rate is zero here, as are all of ModernBERT's dropout
rates.) `PooledClassifier` computes this, with first-token pooling as an
option that needs the padding on the right. Its submodules carry the names of
Transformers' `ModernBertForSequenceClassification`, so loading that model's
weights into ours is a matter of renaming.

<a id="bert-pooled-classifier" name="bert-pooled-classifier"></a>

```python
%%tab pytorch
#@save
class PooledClassifier(nn.Module):
    """A sentence or sentence-pair classifier on an encoder: the final
    hidden states pooled (the mean over the attention mask, or the first
    token), then dense, GELU, layer norm, dropout and a linear map to
    num_labels logits. Biases and the norm follow the encoder's
    configuration, as in Transformers' ModernBERT head."""
    def __init__(self, encoder, num_labels, pooling='mean', dropout=0.0):
        super().__init__()
        if pooling not in ('mean', 'cls'):
            raise ValueError(f'unknown pooling: {pooling!r}')
        c = encoder.config
        bias, d = getattr(c, 'classifier_bias', True), c.hidden_size
        self.encoder, self.pooling = encoder, pooling
        self.head = nn.Module()
        self.head.dense = nn.Linear(d, d, bias=bias)
        self.head.norm = nn.LayerNorm(d, eps=getattr(c, 'norm_eps', 1e-5),
                                      bias=getattr(c, 'norm_bias', True))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, num_labels)
        p = next(encoder.parameters())  # the head lives where the encoder is
        self.head.to(p.device, p.dtype)
        self.classifier.to(p.device, p.dtype)

    def forward(self, input_ids, attention_mask):
        H = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        if self.pooling == 'cls':
            if not attention_mask[:, 0].all():
                raise ValueError('cls pooling needs right padding')
            h = H[:, 0]
        else:  # padding positions do not count
            m = attention_mask.unsqueeze(-1).to(H.dtype)
            h = (H * m).sum(1) / m.sum(1)
        h = self.head.norm(F.gelu(self.head.dense(h)))
        return self.classifier(self.drop(h))
```

The same encoder serves all three tasks of this section. Only the input and
the head change ([Table: One encoder, three heads](#tab_lm_bert_heads) and
Figure: One pretrained encoder and three heads, each fine-tuned on its own…).

One encoder, three heads. Every head starts with the dense layer, GELU and norm of the pretrained masked-token head.

<a id="tab_lm_bert_heads" name="tab_lm_bert_heads"></a>

| task | input | vectors read | output |
|---|---|---|---|
| sentence (SST-2) | `[CLS] sentence [SEP]` | the mean over tokens | 2 logits |
| pair (MNLI) | `[CLS] premise [SEP] hypothesis [SEP]` | the mean over tokens | 3 logits |
| tagging (CoNLL-2003) | `[CLS]` sentence among its neighbours `[SEP]` | each word's first token | 9 logits per word |

![One pretrained encoder and three heads, each fine-tuned on its own task. A sentence (top) and a sentence pair (middle) are averaged over their tokens and passed through dense, GELU, norm and linear layers to two or three logits. The pair is read jointly, and the separator alone marks where its second text begins. A tagging head (bottom) applies the same layers at every token; each word's label sits on its first token, and tokens that carry $-100$ are not scored. Ġ marks a token that starts with a space.](img/mdl-lm-encoders-encoder-heads.svg)

<a id="fig_lm_encoder_heads" name="fig_lm_encoder_heads"></a>

We will fine-tune our own `PooledClassifier`, so we first check that it
computes what the library computes. We copy the weights of Transformers'
sequence classifier, with a new three-way head, into a `PooledClassifier`
under the renamed keys. The load is strict, so it fails if any name does not
map. Then we compare the logits of the two models on eight padded MNLI
pairs, in fp32 and in bf16.

<a id="bert-head-check" name="bert-head-check"></a>

```python
%%tab pytorch
mnli_val = pd.read_parquet(d2l.download_keyed('glue-mnli-validation-matched'))
torch.manual_seed(0)  # the head is new: any initialization serves
ref, _ = d2l.load_encoder(ENC, head='seq_cls', num_labels=3,
                          dtype=torch.float32)
clf = d2l.PooledClassifier(copy.deepcopy(encoder), 3,
                           pooling=ref.config.classifier_pooling)
clf.load_state_dict({k.replace('model.', 'encoder.', 1): v
                     for k, v in ref.state_dict().items()})
same = all(torch.equal(ref.head.state_dict()[k], v)
           for k, v in MLM_HEAD.items())
print('dense and norm as in the masked-token head:', same)
X = tok(list(mnli_val.premise[:8]), list(mnli_val.hypothesis[:8]),
        padding=True, truncation='only_first', max_length=MAXLEN['mnli'],
        return_tensors='pt').to(dev)
diff = {}
with torch.inference_mode():
    for dtype in (torch.float32, torch.bfloat16):
        ref, clf = ref.to(dtype), clf.to(dtype)
        diff[str(dtype)] = (ref(**X).logits - clf(**X)).abs().max().item()
print('max |logit difference|:', diff)
assert same and diff['torch.float32'] <= 1e-4 and diff['torch.bfloat16'] <= 2e-2
del ref, clf
d2l.lm_free()
```

Both differences are 0.0, which is more than we asked for. The two models
run the same operations in the same order on the same batch, so even bf16
agrees bit for bit. The first output line adds that the library's classifier
also takes its dense layer and norm from the masked-token head, so only its
final map is new.

#### Fine-Tuning <a id="subsec_lm_bert_finetune" name="subsec_lm_bert_finetune"></a>

Fine-tuning trains every weight of the encoder and the head on the labeled
examples with the cross-entropy loss, briefly and with small steps. Nothing
in the recipe is deep, and all of it is worth copying. `finetune_classifier`
uses AdamW (Loshchilov & Hutter, 2019) with weight decay 0.01 on the
weight matrices, a learning rate that rises linearly over the first 10% of
the steps and then falls linearly to zero, and gradients clipped at norm 1.
Warmup and clipping protect the pretrained weights from the large gradients
of a new layer that starts at random.

We train in batches of 32 for two epochs, or for as many more as it takes to
reach 300 optimizer steps on a small training set. For 100 sentences that is
75 passes over the data. Why the floor matters is measured below. The
learning rate is chosen among $2 \times 10^{-5}$, $5 \times 10^{-5}$,
$8 \times 10^{-5}$ and $1.5 \times 10^{-4}$ on 2,000 held-out training
pairs, never on the validation items. Matrix products run
in bf16 while the weights stay in fp32. Each batch is padded to its own
longest example and not to the limit of 128 tokens, which would spend most
of the arithmetic on padding.

The fp32 weights, their gradients and AdamW's two moment estimates take 16
bytes per parameter, about 2.4 GB for 149 million parameters. Activations
come on top and grow with the batch and the length (Exercise
[Peak memory and batch size](#ex_lm_bert-memory)).

<a id="bert-finetune" name="bert-finetune"></a>

```python
%%tab pytorch
#@save
def finetune_classifier(model, train, eval, lr, epochs, batch_size, seed,
                        warmup=0.1, device=None):
    """Fine-tune model on train, a list of (input_ids, label) or, for token
    tagging, (input_ids, labels) with a label per token (-100: not scored),
    then predict eval. model(input_ids=, attention_mask=) returns logits or
    an output with .logits. AdamW (weight decay 0.01 on matrices), linear
    warmup over the share warmup of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU; each batch is padded to its
    longest sequence (with id 0: the attention mask hides it, so any id
    serves); seed fixes the data order (and dropout, if the model has
    any). Returns the training losses, the eval accuracy and predictions
    (a label per example, or per scored token), the training seconds and
    the peak GPU memory in GiB."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available()
                                     else 'cpu'))
    cuda = device.type == 'cuda'

    def batches(data, order):
        for i in range(0, len(order), batch_size):
            rows = [data[j] for j in order[i:i + batch_size]]
            T = max(len(x) for x, _ in rows)
            X = torch.tensor([x + [0] * (T - len(x)) for x, _ in rows])
            M = torch.tensor([[1] * len(x) + [0] * (T - len(x))
                              for x, _ in rows])
            y = torch.tensor([y if isinstance(y, int) else
                              y + [-100] * (T - len(y)) for _, y in rows])
            yield X.to(device), M.to(device), y.to(device)

    def logits(X, M):
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            out = model(input_ids=X, attention_mask=M)
        return getattr(out, 'logits', out).float()

    model.to(device).train()
    torch.manual_seed(seed)  # dropout, if the model has any
    order = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(train) / batch_size)
    n_warm = max(1, round(warmup * steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for _ in range(epochs):
        perm = torch.randperm(len(train), generator=order).tolist()
        for X, M, y in batches(train, perm):
            loss = F.cross_entropy(logits(X, M).flatten(0, -2), y.flatten(),
                                   ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    model.eval()
    with torch.inference_mode():
        out = [(logits(X, M).argmax(-1), y)
               for X, M, y in batches(eval, range(len(eval)))]
    hits = sum(((p == y) & (y != -100)).sum().item() for p, y in out)
    total = sum((y != -100).sum().item() for _, y in out)
    preds = [v for p, y in out for v in (p.tolist() if y.ndim == 1 else [
        r[y_r != -100].tolist() for r, y_r in zip(p, y)])]
    return dict(loss=torch.stack(losses).tolist(),
                eval_acc=hits / total if total else float('nan'),
                eval_pred=preds, seconds=seconds,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

#### Data and Sentence Pairs <a id="data-and-sentence-pairs" name="data-and-sentence-pairs"></a>

Two details of the MNLI pair input matter, and neither raises an error when
it is wrong. The separator is the only marker of the boundary, so a pipeline
that drops it or swaps the texts gives the model an input it was not
fine-tuned on. And a
pair over 128 tokens is cut from the end of the premise
(`truncation='only_first'`). Cut from the end of the pair, it could lose the
"not" that decides the label.

The training sets of different sizes are nested prefixes of one permutation,
and every model is scored on the same items, 2,000 MNLI validation pairs and
all 872 SST-2 validation sentences. MNLI's annotators wrote one hypothesis
per label for each premise, so pairs that share a premise are not
independent. Our intervals therefore resample whole premises
([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites)).

<a id="bert-data" name="bert-data"></a>

```python
%%tab pytorch
def read(key):
    return pd.read_parquet(d2l.download_keyed(key))

def encode(task, df, hypothesis_only=False):
    """(input_ids, label) per row: a pair cut from the premise's end, a
    sentence (or a hypothesis alone) cut at MAXLEN."""
    if task == 'sst2' or hypothesis_only:
        text = df['hypothesis' if hypothesis_only else 'sentence'].str.strip()
        ids = tok(list(text), truncation=True, max_length=MAXLEN[task])
    else:
        ids = tok(list(df.premise.str.strip()), list(df.hypothesis.str.strip()),
                  truncation='only_first', max_length=MAXLEN[task])
    return list(zip(ids['input_ids'], df.label.tolist()))

def demonstrations(task, pool, draw, k=max(SHOTS)):
    """Demonstration set draw: k rows of pool, labels in round-robin order
    (rotated by draw), each label's rows from a slice no other draw uses;
    the first j rows are the j-shot set."""
    C = len(LABELS[task])
    per = -(-k // C)  # rows of each label a draw uses at most
    return pd.DataFrame([pool[pool.label == (draw + i) % C].iloc[
        draw * per + i // C] for i in range(k)])

train = {'mnli': read('glue-mnli-train'), 'sst2': read('glue-sst2-train')}
val = {'mnli': mnli_val.iloc[np.random.default_rng(0).permutation(
    len(mnli_val))], 'sst2': read('glue-sst2-validation')}
DATA = {}
for task, sizes in SIZES.items():
    perm = np.random.default_rng(0).permutation(len(train[task]))
    rows = train[task].iloc[perm[:max(sizes) + N_CARVE]]
    ev = val[task].iloc[:N_EVAL[task]]
    assert max(sizes) + N_CARVE + N_POOL <= len(perm)  # all disjoint
    pool = train[task].iloc[perm[-N_POOL:]]  # the permutation's end
    pool = pool[pool[{'mnli': 'premise', 'sst2': 'sentence'}[task]]
                .str.split().str.len() >= MIN_WORDS[task]]
    DATA[task] = {'perm': perm, 'train_df': rows.iloc[:max(sizes)],
                  'eval_df': ev, 'train': encode(task, rows.iloc[:max(sizes)]),
                  'carve': encode(task, rows.iloc[max(sizes):]),
                  'eval': encode(task, ev), 'eval_idx': ev.idx.tolist(),
                  'cluster': pd.factorize(ev.premise)[0] if task == 'mnli'
                  else None,  # MNLI: items that share a premise
                  'shots': [demonstrations(task, pool, d)
                            for d in range(max(DRAWS.values()))]}
assert all(x[0] == tok.cls_token_id and x[-1] == tok.sep_token_id and
           x.count(tok.sep_token_id) == 2 for part in ('train', 'carve', 'eval')
           for x, _ in DATA['mnli'][part])  # [CLS] a [SEP] b [SEP]
DATA['mnli']['hyp_train'] = encode('mnli', train['mnli'].iloc[
    DATA['mnli']['perm'][:N_HYP]], hypothesis_only=True)
DATA['mnli']['hyp_eval'] = encode('mnli', DATA['mnli']['eval_df'],
                                  hypothesis_only=True)
print(pd.DataFrame({task: {k: str(v) for k, v in {  # a column per task
    'largest subset': len(D['train']), 'carved (learning rate)':
    len(D['carve']), 'validation items': len(D['eval']),
    'cut at MAXLEN': sum(len(x) == MAXLEN[task] for x, _ in D['train']),
    'majority rate (validation)': D['eval_df'].label.value_counts(
        normalize=True).max().round(3), 'premises (validation)': 'n/a'
    if D['cluster'] is None else len(set(D['cluster']))}.items()}
    for task, D in DATA.items()}).to_string())
```

Only 51 of the 16,000 training pairs lose the end of their premise, and no
SST-2 sentence is cut. A classifier that ignores its input scores the
*majority rate*, the share of the most frequent label: 0.36 on MNLI and 0.51
on SST-2. Every accuracy below should be read against these two floors.

Of the helpers in the next cell only `finetune` carries an idea: every run
starts from the pretrained dense layer and norm and from a new final layer
initialized from its seed.

<a id="bert-run-defs" name="bert-run-defs"></a>

```python
%%tab pytorch
def pad(seqs):
    """Token-id lists padded to the longest, and the mask, on dev."""
    T = max(map(len, seqs))
    X = torch.tensor([s + [tok.pad_token_id] * (T - len(s)) for s in seqs])
    M = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    return X.to(dev), M.to(dev)

def n_epochs(n):
    """EPOCHS passes over n examples, or more for at least MIN_STEPS
    optimizer steps."""
    return max(EPOCHS, math.ceil(MIN_STEPS / math.ceil(n / BATCH)))

def finetune(task, train, ev, lr, seed):
    """A fresh copy of the encoder under the pretrained dense and norm
    and a new final layer, initialized as in Transformers from seed, trained
    for n_epochs(len(train)) epochs."""
    c = encoder.config
    model = d2l.PooledClassifier(copy.deepcopy(encoder), len(LABELS[task]),
                                 pooling=c.classifier_pooling)
    model.head.load_state_dict(MLM_HEAD)
    torch.manual_seed(seed)  # the new final layer
    std, cut = c.hidden_size ** -0.5, c.initializer_cutoff_factor
    nn.init.trunc_normal_(model.classifier.weight, std=std, a=-cut * std,
                          b=cut * std)
    nn.init.zeros_(model.classifier.bias)
    return model, d2l.finetune_classifier(model, train, ev, lr,
                                          n_epochs(len(train)), BATCH, seed)

def predict(model, data, batch_size=64):
    with torch.inference_mode():
        return torch.cat([model(*pad([x for x, _ in data[i:i + batch_size]]))
                          .argmax(-1) for i in range(0, len(data),
                                                     batch_size)]).tolist()

def ms_per_1k(f, n, warmup=3, repeats=10):
    with torch.inference_mode():
        return 1e6 * d2l.Benchmark(f, warmup, repeats).time / n

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

def save_ckpt(model, task):
    """A writer for the classifier as a zip: bf16 weights (safetensors),
    the encoder's configuration and the head's settings."""
    head = dict(num_labels=len(LABELS[task]), pooling=model.pooling,
                labels=LABELS[task], base=ENC, revision=encoder.revision)
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'config.json': model.encoder.config.to_json_string().encode(),
               'head.json': json.dumps(head).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path, dtype):
    with zipfile.ZipFile(path) as z:
        config = transformers.AutoConfig.for_model(**json.loads(
            z.read('config.json')))
        head, state = (json.loads(z.read('head.json')),
                       load_safetensors(z.read('model.safetensors')))
    model = d2l.PooledClassifier(transformers.AutoModel.from_config(
        config, attn_implementation='sdpa'), head['num_labels'],
                                 head['pooling'])
    model.load_state_dict(state)
    return model.to(dev, dtype).eval()
```

#### Seeds and Sample Size <a id="seeds-and-sample-size" name="seeds-and-sample-size"></a>

How many labeled pairs does the encoder need? The sweep fine-tunes a fresh
encoder at four sizes per task, each with three seeds. A seed fixes the new
layer's initial weights and the order of the batches, and nothing else,
since ModernBERT uses no dropout. Beside this grid the cell prints a second
one, read from an earlier stored run of the same code that trained for two
epochs at every size, the common default of a fixed number of epochs. In
batches of 32, two epochs of 250 pairs are 16 optimizer steps. What can a
model with a new random layer learn in 16 steps?

<a id="bert-sweep" name="bert-sweep"></a>

```python
%%tab pytorch
if 'bert-sweep' in RERUN:
    t0 = time.perf_counter()
    out = {'config': CONFIG['bert-sweep'],
           'eval': {t: {'idx': D['eval_idx'], 'label': [y for _, y in D[
               'eval']]} for t, D in DATA.items()},
           'lr': {}, 'runs': [], 'hyp_only': [], 'timing': {}}
    for task, D in DATA.items():  # learning rate on the carved items
        nc, carved, best = len(D['carve']), {}, None
        y_carve = np.array([y for _, y in D['carve']])
        for lr in LRS:  # the validation items ride along (not used here)
            model, r = finetune(task, D['train'], D['carve'] + D['eval'],
                                lr, 0)
            carved[lr] = float(np.mean(np.array(r['eval_pred'][:nc]) ==
                                       y_carve))
            if best is None or carved[lr] > carved[best[0]]:
                best = (lr, model, r)
            del model
            d2l.lm_free()
        lr = best[0]
        out['lr'][task] = {'chosen': lr, 'carved_acc': list(carved.values())}
        for n in SIZES[task]:
            for seed in SEEDS:
                if (n, seed) == (max(SIZES[task]), 0):  # the chosen run
                    _, model, r = best
                    best, r['eval_pred'] = None, r['eval_pred'][nc:]
                    r['eval_acc'] = float(np.mean(np.array(r['eval_pred']) ==
                                                  out['eval'][task]['label']))
                else:
                    model, r = finetune(task, D['train'][:n], D['eval'], lr,
                                        seed)
                out['runs'].append(dict(
                    task=task, n=n, seed=seed, lr=lr, acc=r['eval_acc'],
                    pred=r['eval_pred'], seconds=r['seconds'],
                    peak_gib=r['peak_gib']))
                if (n, seed) == (max(SIZES[task]), 0):  # timed in bf16
                    model = model.to(torch.bfloat16)
                    X = pad([x for x, _ in D['eval'][:BATCH]])
                    out['timing'][task] = ms_per_1k(lambda: model(*X), BATCH)
                    if task == 'mnli':  # what the saved weights predict
                        out['ckpt_pred'] = predict(model, D['eval'])
                        d2l.lm_save_rerun(ARTIFACTS['bert-ckpt'][1],
                                          save_ckpt(model, task))
                del model
                d2l.lm_free()
    for seed in SEEDS:  # MNLI from the hypothesis alone
        model, r = finetune('mnli', DATA['mnli']['hyp_train'], DATA['mnli'][
            'hyp_eval'], out['lr']['mnli']['chosen'], seed)
        out['hyp_only'].append(dict(seed=seed, acc=r['eval_acc'],
                                    pred=r['eval_pred']))
        del model
        d2l.lm_free()
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-sweep'][1], write_json(out))
    print(f'regenerated in {out["minutes"]:.1f} min; {d2l.lm_peak()}')
SWEEP = read_result('bert-sweep')
assert all(SWEEP['eval'][t]['idx'] == D['eval_idx'] for t, D in DATA.items())
runs = pd.DataFrame(SWEEP['runs'])
grid = runs.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['range'] = grid['max'] - grid['min']
print('learning rates:', {t: v['chosen'] for t, v in SWEEP['lr'].items()})
with open(d2l.lm_registered('lm-enc-bert-sweep-v1')) as f:  # the common
    old = pd.DataFrame(json.load(f)['runs'])  # default: 2 epochs at every size
old = old.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['steps'] = [n_epochs(n) * math.ceil(n / BATCH) for _, n in grid.index]
grid['2 epochs: steps'] = [EPOCHS * math.ceil(n / BATCH) for _, n in grid.index]
grid['mean '], grid['range '] = old['mean'], old['max'] - old['min']
print(grid[['steps', 'mean', 'range', '2 epochs: steps', 'mean ', 'range ']]
      .to_string(float_format='{:.3f}'.format))
for task in SIZES:  # the seed range at the smallest size against size steps
    g, gain = grid.loc[task], np.diff(grid.loc[task, 'mean'])
    print(f'{task}: seed range at n = {g.index[0]}: {g["range"].iloc[0]:.3f}'
          '\n  gain from each size to the next: '
          + ', '.join(f'{x:.3f}' for x in gain)
          + f' (median {np.median(gain):.3f})')
```

Both tasks chose $8 \times 10^{-5}$, a value inside the grid. With at least
300 steps (the left columns) accuracy rises steadily with the data. SST-2
climbs from 0.67 with 100 sentences to 0.93 with 8,000, and MNLI from 0.44
with 250 pairs through 0.63 and 0.76 to 0.84 with 16,000. Sentiment is
learned from hundreds of examples, inference from thousands.

The right columns show what 16 steps can do, which is almost nothing. Two
epochs of 250 pairs reach 0.38, hardly above the majority rate. With 1,000
pairs and 64 steps the mean is 0.47 and the three seeds lie 0.16 apart,
because some runs had begun to learn the task and others had not. Given 300
steps, the same 1,000 pairs reach 0.63 and the seeds agree to within 0.02.
Most of what looked like seed noise was a run too short to finish learning.

The mistake is easy to make. A fixed number of epochs turns into a handful
of steps when the data are few, and nothing warns us.
Mosbach et al. (2021) traced much of the notorious
instability of fine-tuning BERT on small datasets to optimization, and found
that training for more steps removed most of the failed runs.

Where labels are fewest the seed still matters. On MNLI the seeds never lie
more than about 0.03 apart, against a median gain of 0.13 from one size to
the next. At 100 SST-2 sentences, however, they lie 0.10 apart. That is more
than the gain from 500 to 2,000 sentences, though only about half the gain
from 100 to 500. How much of this range is the seed itself, and how much
comes from 75 passes over a hundred sentences, the sweep cannot separate.
Dodge et al. (2020) found such spreads for BERT on four
standard tasks: the seed alone moved validation scores about as much as
newer methods claimed to gain. Two fine-tuning methods compared at a few
hundred examples with one seed each may differ only in their seeds, or in
how long they trained.

A small range is no comfort either. With two epochs the seeds at 250 MNLI
pairs agreed to within 0.05, but only because all three sat near the
majority rate. Agreement among seeds shows that a result is reproducible. It
does not show that the result is good.

One choice still favors the large sizes: the learning rate is chosen once
per task, at the largest size. Unfortunately, choosing it for each size
takes held-out labels, and a task with 250 labeled pairs has few to spare
(Exercise [A learning rate for each size](#ex_lm_bert-schedule)).

Are the stored results what this code computes? Two live checks say so. The
first retrains one entry of the grid, 1,000 MNLI pairs with seed 0.

<a id="bert-sweep-live" name="bert-sweep-live"></a>

```python
%%tab pytorch
n, k = LIVE['n'], LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
model, r = finetune('mnli', DATA['mnli']['train'][:n], DATA['mnli']['eval'][
    :k], SWEEP['lr']['mnli']['chosen'], 0)
reg = np.array(runs.query('task == "mnli" and n == @n and seed == 0')
               .pred.iloc[0][:k])
live = np.array(r['eval_pred'])
gap, bound = abs(np.mean(live == y) - np.mean(reg == y)), max(
    0.02, grid.loc[('mnli', n), 'range'])  # the stored seeds' spread
print(f'n = {n}, seed 0, {k} items: accuracy {np.mean(live == y):.3f} live, '
      f'{np.mean(reg == y):.3f} stored\n  (bound on the difference '
      f'{bound:.3f}); same prediction on {np.mean(live == reg):.3f}; '
      f'{r["seconds"]:.0f} s')
assert SMALL or gap <= bound
del model
d2l.lm_free()
```

The live run repeats the stored one, item for item. The second check loads
the stored classifier, saved in bf16, which we keep for the timing below.

<a id="bert-ckpt-live" name="bert-ckpt-live"></a>

```python
%%tab pytorch
clf16 = load_ckpt(result_path('bert-ckpt'),
                  torch.bfloat16 if GPU else torch.float32)
k = LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
trained = np.array(runs.query('task == "mnli" and seed == 0').sort_values(
    'n').pred.iloc[-1][:k])  # the fp32 weights at the end of training
pred = np.array(predict(clf16, DATA['mnli']['eval'][:k]))
agree = np.mean(pred == np.array(SWEEP['ckpt_pred'][:k]))
print(f'stored checkpoint, {k} items: accuracy {np.mean(pred == y):.3f}; '
      f'same prediction\n  as when it was saved on {agree:.3f}, as its fp32 '
      f'training run on {np.mean(pred == trained):.3f}\n  {d2l.lm_peak()}')
assert SMALL or agree >= 0.99
```

The stored classifier scores 0.84 and repeats the predictions it made when
it was saved. Against its fp32 weights at the end of training, bf16 rounding
changes the answer on a few pairs in a thousand.

#### The Hypothesis-Only Probe <a id="subsec_lm_bert_hypothesis_only" name="subsec_lm_bert_hypothesis_only"></a>

Is 0.84 on MNLI reading comprehension? A simple test removes the premise. A
model that sees only the hypothesis cannot know whether it follows from a
premise it never read, so it should score the majority rate, 0.36.
Gururangan et al. (2018) ran this test on the inference
datasets of the time and found scores far above chance. Annotators asked for
a contradiction often wrote a negation such as "nobody" or "never", and
those asked for a neutral hypothesis often added a detail that the premise
did not mention. We fine-tune our encoder on 5,000 hypotheses alone, with
three seeds.

<a id="bert-hypothesis-only" name="bert-hypothesis-only"></a>

```python
%%tab pytorch
y = np.array(SWEEP['eval']['mnli']['label'])
majority = np.bincount(y).max() / len(y)
rows = {}
for r in SWEEP['hyp_only']:
    b = d2l.bootstrap_ci(np.array(r['pred']) == y,
                         cluster=DATA['mnli']['cluster'])
    rows[f'seed {r["seed"]}'] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                 'CI high': b.ci[1]}
print(f'majority-class rate: {majority:.3f}')
print(pd.DataFrame(rows).T.round(3).to_string())
```

The majority rate is not what we get. All three seeds reach about 0.53, some
0.17 above it, and every interval starts at 0.50 or above. The model gets
more than half of the pairs right without ever reading a premise. The full
model's 0.84 can therefore mix two skills, comparing the two texts and
recognizing how annotators phrased each label, and its accuracy alone cannot
separate them. Of the results of this section, this is the one to remember
when reading benchmarks. An inference score reported without a
hypothesis-only baseline does not say how much of it is reading.

### Token Tagging <a id="subsec_lm_bert_tagging" name="subsec_lm_bert_tagging"></a>

#### Words and Sub-Word Tokens <a id="words-and-sub-word-tokens" name="words-and-sub-word-tokens"></a>

A pooled head averages the token vectors away. A token head classifies each
of them, which is what a label per word needs. CoNLL-2003 marks every name
in its news sentences as a person (PER), a location (LOC), an organization
(ORG) or miscellaneous (MISC). The copy we load uses the *IOB2* scheme: the
first word of a name gets `B-` and its type, the other words of the name get
`I-` and the type, and all other words get `O`, nine tags in all.

There is one complication. Labels belong to words, and the tokenizer may
split a word into several tokens. The usual rule, and ours, gives the word's
label to its first token and $-100$ to the rest, so the loss skips them and
the prediction for a word is read at its first token.

<a id="bert-align" name="bert-align"></a>

```python
%%tab pytorch
#@save
def align_token_labels(word_ids, word_labels, scheme='first'):
    """Token labels from word labels; word_ids gives each token's word
    (None for a special token). scheme='first' labels the first sub-token
    of each word and gives the others -100 (not scored); 'all' gives every
    sub-token its word's label."""
    if scheme not in ('first', 'all'):
        raise ValueError(f'unknown scheme: {scheme!r}')
    labels, prev = [], None
    for w in word_ids:
        first = w is not None and w != prev
        labels.append(word_labels[w] if first or (
            w is not None and scheme == 'all') else -100)
        prev = w
    return labels
```

CoNLL-2003 comes as lists of words with their tags. We join the words with
spaces, tokenize the text, and map every token to its word through the
characters it covers. The tokenizer's own notion of a word would not do: it
splits at punctuation, so "U.S." would count as four words.

<a id="bert-conll-data" name="bert-conll-data"></a>

```python
%%tab pytorch
conll = {s: d2l.read_jsonl(d2l.download_keyed(f'conll2003-{s}'))
         for s in ('train', 'valid')}
with open(d2l.download_keyed('conll2003-labels')) as f:
    id2label = {i: name for name, i in json.load(f).items()}

def encode_words(words, tags):
    """Token ids of the words joined by spaces, each token's word (through
    its character offsets), and the aligned token labels."""
    word_of_char = np.repeat(np.arange(len(words)), [len(w) + 1 for w in words])
    enc = tok(' '.join(words), return_offsets_mapping=True)
    word_ids = [None if s == e else int(word_of_char[e - 1])
                for s, e in enc['offset_mapping']]
    return enc['input_ids'], word_ids, d2l.align_token_labels(word_ids, tags)

TAGGED = {s: [encode_words(w, t) for w, t in zip(df.tokens, df.tags)]
          for s, df in conll.items()}
assert all(sum(l != -100 for l in labels) == len(t) for s, df in conll.items()
           for (_, _, labels), t in zip(TAGGED[s], df.tags))  # a label per word
print({s: len(v) for s, v in TAGGED.items()}, 'sentences')
i = next(i for i, (x, w, _) in enumerate(TAGGED['train'])  # a word split up
         if len(x) < 14 and len(set(w)) < len(w) - 1)
x, w, labels = TAGGED['train'][i]
print(pd.DataFrame({'token': tok.convert_ids_to_tokens(x),
                    'word': ['-' if v is None else v for v in w],
                    'label': [id2label.get(l, '-') for l in labels]}
                   ).T.to_string(header=False))
```

The training set has 14,041 sentences and the validation set 3,250. In the
example, "Blackburn" becomes `ĠBlack`, which carries `I-PER`, and `burn`,
which is not scored.

#### Span F1 <a id="span-f1" name="span-f1"></a>

Accuracy per word would be a poor measure. Most words lie outside any name,
and a tagger that answered `O` everywhere would look good. The shared task
scores whole names instead: a predicted name counts as correct only if its
type and both of its ends match a name in the annotation, a *gold* name.
*Precision* is the share of predicted names that are correct, *recall* the
share of gold names that are found, and *span F1* their harmonic mean. One
convention needs care. An `I-` tag after an `O`, or after a tag of another
type, starts a new name, as the official scorer and the library `seqeval`
count it.

<a id="bert-span-f1" name="bert-span-f1"></a>

```python
%%tab pytorch
#@save
def span_f1(pred_tags, gold_tags, id2label):
    """Entity-level precision, recall and F1 of IOB2 tag sequences (a list
    of label ids per sentence), counted as conlleval and seqeval count
    them: an entity starts at a B- tag, or at an I- tag after O or after
    another type, and a predicted entity is correct if its type and both
    ends match; per_type holds the three numbers per entity type."""
    def entities(seqs):
        found = set()
        for s, seq in enumerate(seqs):
            start, kind = None, None
            for i, t in enumerate([id2label[t] for t in seq] + ['O']):
                bio, _, typ = t.partition('-')
                if start is not None and (bio != 'I' or typ != kind):
                    found.add((kind, s, start, i))
                    start = None
                if bio == 'B' or (bio == 'I' and start is None):
                    start, kind = i, typ
        return found

    def prf(pred, gold):
        tp = len(pred & gold)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gold) if gold else 0.0
        return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if tp
                    else 0.0)
    pred, gold = entities(pred_tags), entities(gold_tags)
    kinds = sorted({e[0] for e in pred | gold})
    return dict(**prf(pred, gold), per_type={k: prf(
        {e for e in pred if e[0] == k}, {e for e in gold if e[0] == k})
        for k in kinds})
```

#### The Token Head <a id="the-token-head" name="the-token-head"></a>

Transformers' token classifier applies the sentence head's dense layer, GELU
and norm at every position, then a linear map to the nine tags. A sentence
alone is not all that BERT's tagger read, however. Its authors fed each
sentence together with the text around it in the same news article, the
"maximal document context" (Devlin et al., 2018), so that a
name could draw on what the article said about it earlier. Our copy of
CoNLL-2003 does not mark where one article ends, so we place each sentence
among its neighbours in the file, adding one before and one after in turn
until the window holds 256 tokens. Only the sentence in the middle carries
labels; its neighbours get $-100$ and are read but not scored.

<a id="bert-conll-context" name="bert-conll-context"></a>

```python
%%tab pytorch
def with_neighbours(df, budget=CONTEXT):
    """Each sentence of df among its neighbours, added alternately before
    and after while the window stays within budget tokens; only the
    sentence itself is labeled, its neighbours get -100."""
    sents, tags = df.tokens.tolist(), df.tags.tolist()
    n_tok = [len(tok(' '.join(w), add_special_tokens=False)['input_ids'])
             for w in sents]
    windows = []
    for i in range(len(sents)):
        lo, hi, total = i, i + 1, n_tok[i] + 2  # with [CLS] and [SEP]
        grown = True
        while grown:
            grown = False
            if lo > 0 and total + n_tok[lo - 1] <= budget:
                lo, total, grown = lo - 1, total + n_tok[lo - 1], True
            if hi < len(sents) and total + n_tok[hi] <= budget:
                hi, total, grown = hi + 1, total + n_tok[hi], True
        words = [w for k in range(lo, hi) for w in sents[k]]
        labels = [t if k == i else -100 for k in range(lo, hi)
                  for t in tags[k]]
        windows.append((*encode_words(words, labels), (lo, hi)))
    return windows

INPUTS = {'sentence': TAGGED, 'context': {
    s: with_neighbours(df) for s, df in conll.items()}}
assert all(sum(l != -100 for l in w[2]) == len(t) for s, df in conll.items()
           for w, t in zip(INPUTS['context'][s], df.tags))  # labels: middle
print('tokens per input, training set: ' + ', '.join(
    f'{k} {np.mean([len(w[0]) for w in v["train"]]):.0f}'
    for k, v in INPUTS.items()))
words = conll['valid'].tokens.tolist()
i = next(i for i, w in enumerate(words) if w[:5] == [
    'Texas', "'s", 'lead', 'over', 'Seattle'])
x, _, _, (lo, hi) = INPUTS['context']['valid'][i]
print(f'validation sentence {i}: a window of {len(x)} tokens, sentences '
      f'{lo} to {hi - 1}')
for k in range(i - 2, i + 2):
    d2l.print_wrapped(('>> ' if k == i else '   ') + ' '.join(words[k]),
                      width=96)
```

A window holds about 250 tokens against 22 for a sentence alone, so in
each epoch a sentence is read about eleven times: once as the labeled
middle of its own window and otherwise as context for its neighbours. The
printed window shows what the neighbours offer. Read alone, "Texas 's lead
over Seattle in the West increased to six" could be about two cities. One
sentence earlier Cleveland leads the White Sox in the American League
Central, and Seattle is a baseball team.

We fine-tune with the same function for two epochs. The learning rate is
chosen as for the sentence tasks, among the same four rates, on 2,000
sentences carved from the training set, never on the validation items.
The runs that choose it train on the other 12,041 sentences. One seed per
rate decided the sweep above; here each rate is scored by the mean span F1
of three seeds. At the chosen rate the tagger is then trained on all 14,041
sentences. The cell trains seed 0 live and compares its span F1 with the
three stored seeds and with `seqeval`.

<a id="bert-tagging" name="bert-tagging"></a>

```python
%%tab pytorch
def train_tagger(seed, train, valid, lr):
    torch.manual_seed(seed)  # the new token head
    tagger, _ = d2l.load_encoder(ENC, head='token_cls', num_labels=len(
        id2label), dtype=torch.float32)
    r = d2l.finetune_classifier(tagger, [(w[0], w[2]) for w in train],
                                [(w[0], w[2]) for w in valid], lr, EPOCHS,
                                BATCH, seed)
    del tagger
    d2l.lm_free()
    return r

gold = conll['valid'].tags.tolist()
if 'bert-tagging' in RERUN:
    t0, out = time.perf_counter(), {'config': CONFIG['bert-tagging'],
                                    'carve': [], 'runs': []}
    carve = conll['train'].tags.tolist()[:N_CARVE]
    def run(inp, lr, seed, n_carve):  # the validation items ride along
        D = INPUTS[inp]
        r = train_tagger(seed, D['train'][n_carve:], D['train'][:n_carve] +
                         D['valid'], lr)
        p = r['eval_pred'][n_carve:]
        return dict(input=inp, lr=lr, seed=seed, seconds=r['seconds'],
                    peak_gib=r['peak_gib'], carve_f1=d2l.span_f1(
                        r['eval_pred'][:n_carve], carve, id2label)['f1']
                    if n_carve else None, **d2l.span_f1(p, gold, id2label),
                    pred=p)
    for lr in LRS:  # the rate, trained on all but the carve
        for seed in SEEDS:
            out['carve'].append(run('context', lr, seed, N_CARVE))
            del out['carve'][-1]['pred']
    out['lr'] = float(pd.DataFrame(out['carve']).groupby('lr').carve_f1
                      .mean().idxmax())  # the mean over the seeds
    for inp in ('context', 'sentence'):  # at that rate, all 14,041
        for seed in SEEDS:
            out['runs'].append(run(inp, out['lr'], seed, 0))
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-tagging'][1], write_json(out))
TAGGING = read_result('bert-tagging')
LR_TAG = TAGGING['lr']
if 'bert-tagging' in RERUN:  # seed 0 was just trained: its predictions
    r = {'eval_pred': next(x['pred'] for x in TAGGING['runs'] if (
        x['input'], x['seed']) == ('context', 0))}
else:
    r = train_tagger(0, INPUTS['context']['train'][:LIVE['tag_train']],
                     INPUTS['context']['valid'][:LIVE['tag_items']], LR_TAG)
gold = gold[:LIVE['tag_items']]
f1 = d2l.span_f1(r['eval_pred'], gold, id2label)
def names(seqs):
    return [[id2label[t] for t in s] for s in seqs]

oracle = seqeval_f1(names(gold), names(r['eval_pred']))
print(f'live, seed 0, {len(gold)} sentences: precision {f1["precision"]:.3f}, '
      f'recall {f1["recall"]:.3f}, F1 {f1["f1"]:.4f}; seqeval F1 {oracle:.4f}')
print(pd.DataFrame(f1['per_type']).round(3).to_string())

def names_of(tags):
    """(start, end, type) of each name in one sentence, as span_f1 counts."""
    out, start, kind = [], None, None
    for i, t in enumerate([id2label[t] for t in tags] + ['O']):
        bio, _, typ = t.partition('-')
        if start is not None and (bio != 'I' or typ != kind):
            out.append((start, i, kind))
            start = None
        if bio == 'B' or (bio == 'I' and start is None):
            start, kind = i, typ
    return out

words, found, other = conll['valid'].tokens.tolist(), [], []
for s, (g, p) in enumerate(zip(gold, r['eval_pred'])):
    pred = {(a, b): k for a, b, k in names_of(p)}
    for a, b, k in names_of(g):
        if k == 'ORG':  # each gold organization: what the tagger made of it
            found.append(pred.get((a, b), 'boundaries missed'))
            if found[-1] not in ('ORG', 'boundaries missed'):
                other.append((' '.join(words[s][a:b]), found[-1], s))
print(f'the {len(found)} gold ORG names, as tagged: ' + ', '.join(
    f'{k} {n}' for k, n in pd.Series(found).value_counts().items()))
for name, k, s in other[:3]:  # the first three tagged as another type
    d2l.print_wrapped(f'  {name} as {k}: {" ".join(words[s])}', width=96)
seeds_f1 = {x['seed']: x['f1'] for x in TAGGING['runs']
            if (x['input'], x['lr']) == ('context', LR_TAG)}
bound = max(0.01, np.ptp(list(seeds_f1.values())))  # the seeds' spread
print(f'stored, {len(seeds_f1)} seeds, with neighbours, learning rate '
      f'{LR_TAG:g}: F1 {min(seeds_f1.values()):.4f} '
      f'to {max(seeds_f1.values()):.4f},\n  seed 0 {seeds_f1[0]:.4f} (bound on '
      f'the live difference {bound:.3f})\n  {d2l.lm_peak()}')
assert abs(f1['f1'] - oracle) < 1e-9
assert SMALL or abs(f1['f1'] - seeds_f1[0]) <= bound
```

The rule chose a rate of $8 \times 10^{-5}$ (we return to the choice
below). The tagger finds about 96% of the names, 95% of the names it
predicts are right, and its span F1 of about 0.96 equals `seqeval`'s. The
three stored seeds agree to the third decimal. Persons and locations are
nearly solved, at about 0.98. Organizations stay a little below 0.95, and
the catch-all MISC of nationalities, events and titles is at about 0.9. All
of this comes from a small head on one vector per token, fine-tuned together
with the encoder. Nobody wrote a rule about capital letters or a list of cities.

What goes wrong with organizations? The cell follows each of the 1,341 gold
organizations of the validation set. The tagger finds about 1,280 of them.
Of the sixty or so it misses, roughly half have no predicted name with the
same two ends: the name was cut too short or too long, or not tagged at
all. The rest are given another type, and the printed examples show why.
All three come from one report on an American football player's retirement.
The annotators tagged the league as an organization, and the tagger calls
it a miscellaneous name; "the wonderful fans of Philadelphia" are the
team's fans to the annotators and the city's to the tagger. A careful
reader could make these calls either way.

#### Context and the Learning Rate <a id="context-and-the-learning-rate" name="context-and-the-learning-rate"></a>

BERT's paper reports a span F1 of 96.4 for its base model on this
validation set (Devlin et al., 2018). What do the neighbours and
the choice of the learning rate contribute to ours? The stored runs answer
both questions without training anything new.

<a id="bert-tagging-ablation" name="bert-tagging-ablation"></a>

```python
%%tab pytorch
tag_runs = pd.DataFrame(TAGGING['runs'])
by_lr = pd.DataFrame(TAGGING['carve']).groupby('lr')[['carve_f1', 'f1']]
print(f'with neighbours, trained on {len(conll["train"]) - N_CARVE:,} '
      f'sentences, {len(SEEDS)} seeds per rate:\n  span F1 on the {N_CARVE:,} '
      'carved sentences and on the validation set')
print(by_lr.agg(['mean', 'min', 'max']).to_string(
    float_format='{:.3f}'.format))
with open(d2l.lm_registered('lm-enc-bert-tagging-v1')) as f:  # first runs:
    v1 = json.load(f)  # sentences alone, a fixed rate
at = tag_runs[tag_runs.lr == LR_TAG].groupby('input').f1.agg(
    ['mean', 'min', 'max'])
at.index = [f'{k}, rate {LR_TAG:g}' for k in at.index]
at.loc[f'sentence, rate {v1["config"]["lr"]:g} (first runs)'] = \
    pd.Series([x['f1'] for x in v1['runs']]).agg(['mean', 'min', 'max'])
print(f'\ntrained on all {len(conll["train"]):,} sentences: validation '
      f'span F1 over {len(SEEDS)} seeds')
print(at.to_string(float_format='{:.3f}'.format))

def typed(pred):
    """Each gold name of the validation set as (its type, the type of a
    predicted name with the same two ends or None, sentence, start, end)."""
    return [(k, {(a, b): t for a, b, t in names_of(p)}.get((a, b)), s, a, b)
            for s, (g, p) in enumerate(zip(conll['valid'].tags, pred))
            for a, b, k in names_of(g)]

hit, typ = {}, {}
for inp, g in tag_runs[tag_runs.lr == LR_TAG].groupby('input'):
    typ[inp] = [typed(p) for p in g.pred]
    hit[inp] = np.array([[k == t for k, t, *_ in run] for run in typ[inp]])
    other = [sum(k == 'ORG' and t not in (None, 'ORG') for k, t, *_ in run)
             for run in typ[inp]]
    print(f'{inp}: gold ORG names given another type, {min(other)} to '
          f'{max(other)}')
fixed = hit['context'].all(0) & ~hit['sentence'].any(0)
lost = hit['sentence'].all(0) & ~hit['context'].any(0)
print(f'gold names right in every run with neighbours and in no run on '
      f'sentences alone: {fixed.sum()}; the reverse: {lost.sum()}')
for j in np.flatnonzero(fixed)[:5]:
    k, t, s, a, b = typ['sentence'][0][j]
    d2l.print_wrapped(f'  {" ".join(words[s][a:b])} is {k}, alone '
                      f'{t or "missed"}: '
                      f'{" ".join(words[s])}', width=96)
```

The upper table is the choice of the rate. On the carved sentences the two
higher rates are level, 0.941 and 0.940, and on the validation set they are
level too. The lowest rate, $2 \times 10^{-5}$, is more than two points
behind, and $5 \times 10^{-5}$, a common default for BERT, about half a
point on the validation set. The mean over three seeds picked
$8 \times 10^{-5}$, the rate the sweep chose for both sentence tasks. Since
the two higher rates are level, another run of this code may pick the other
one, at no cost that the validation set can see.

The lower table separates the two changes; all three rows train on the full
14,041 sentences. The better rate alone moves span F1 from 0.945 to 0.951
up to about 0.952. Reading each sentence among its neighbours adds about 0.6
points more, to 0.958, and the three seeds agree. Organizations gain most:
with neighbours about 35 of them get another type, without about 50. Thirty
names are right in every run with neighbours and in no run without, and
seven the other way round. The printed names are ones that the sentence
alone leaves open. ATALANTA, in a headline about a transfer, could be a
place; two sentences further on, the article calls it a Serie A club.
Jamaica, in a list of sprint times, may be a team or a country.

Our first runs, then, fell short of BERT for two reasons. They read each
sentence without the article around it, which BERT's tagger had,
and they trained at a rate fixed in advance rather than chosen. The missing
context cost the more of the two. That leaves about 0.6 points to BERT's
96.4, which this section does not explain. Our windows can run across the
end of an article, since this copy does not mark it; the two are different
models, pretrained on different text; and a single reported figure also
carries the luck of its own runs.

### Encoder or Prompted Decoder <a id="subsec_lm_encoder_vs_decoder" name="subsec_lm_encoder_vs_decoder"></a>

#### The Prompted Decoder <a id="the-prompted-decoder" name="the-prompted-decoder"></a>

We can now return to the opening question and give the decoder its turn. It
labels the validation items from $k$ = 0, 4 or 8 solved examples in its
prompt. As in [Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring), each label word (`yes`, `maybe` or
`no` for MNLI, `negative` or `positive` for SST-2) is appended to the prompt
in turn, and the word with the highest log-probability per token wins. The
choice of examples moves few-shot accuracy much as a seed moves fine-tuning,
so 8 shots are scored with three disjoint sets of examples.

<a id="bert-decoder" name="bert-decoder"></a>

```python
%%tab pytorch
TIE = 0.5  # nats per token: margins bf16 moves when the batches differ

def query(task, row):
    if task == 'mnli':
        return (f'{row.premise.strip()}\nQuestion: {row.hypothesis.strip()} '
                'Yes, no, or maybe?')
    return row.sentence.strip()

def classify(task, k, rows, draw=0):
    """Scores (items, labels): each label word's log-probability per token
    after a prompt with k demonstrations of set draw."""
    demos = [(query(task, r), VERBAL[task][r.label])
             for r in DATA[task]['shots'][draw].iloc[:k].itertuples()]
    prompts = [d2l.fewshot_prompt(demos, query(task, r), fmt=FMT[task])
               for r in rows.itertuples()]
    return d2l.score_choices(dec, dtok, prompts, [' ' + v for v in VERBAL[
        task]], norm='token', batch_size=16).numpy()

dec, dtok = d2l.load_hf(DEC, dtype=torch.bfloat16 if GPU else torch.float32)
if 'bert-decoder' in RERUN:
    out = {'config': CONFIG['bert-decoder'],
           'eval': {t: D['eval_idx'] for t, D in DATA.items()},
           'pred': {}, 'timing': {}}
    for task, D in DATA.items():
        scores = {k: [classify(task, k, D['eval_df'], d)
                      for d in range(DRAWS[k])] for k in SHOTS}
        out['pred'][task] = {k: [s.argmax(-1).tolist() for s in v]
                             for k, v in scores.items()}
        if task == 'mnli':  # for the live check
            out['scores'] = np.round(scores[8][0], 4).tolist()
        out['timing'][task] = {k: ms_per_1k(lambda: classify(
            task, k, D['eval_df'].iloc[:BATCH]), BATCH, 1, 3) for k in SHOTS}
    d2l.lm_save_rerun(ARTIFACTS['bert-decoder'][1], write_json(out))
DECODER = read_result('bert-decoder')
assert all(DECODER['eval'][t] == D['eval_idx'] for t, D in DATA.items())
rows = {}
for task in DATA:
    for k in SHOTS:
        for d, pred in enumerate(DECODER['pred'][task][str(k)]):
            b = d2l.bootstrap_ci(np.array(pred) == np.array(SWEEP['eval'][
                task]['label']), cluster=DATA[task]['cluster'])
            rows[task, k, d] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                'CI high': b.ci[1]}
print(pd.DataFrame(rows).T.rename_axis(['task', 'shots', 'draw']).round(3)
      .to_string())
print('MNLI, 8 shots, the three draws together: gold (rows) and predicted')
gold = np.tile(SWEEP['eval']['mnli']['label'], DRAWS[8])
print(pd.crosstab(pd.Categorical(gold, range(3)).rename_categories(
    LABELS['mnli']), pd.Categorical(np.concatenate(DECODER['pred']['mnli'][
        '8']), range(3)).rename_categories(LABELS['mnli']),
                  dropna=False).rename_axis(index=None, columns=None))
m = LIVE['dec_items']
live = classify('mnli', 8, DATA['mnli']['eval_df'].iloc[:m])
reg = np.array(DECODER['scores'][:m])
top2 = np.sort(reg, -1)[:, -2:]
clear = top2[:, 1] - top2[:, 0] > TIE  # not a near tie
agree = np.mean(live.argmax(-1)[clear] == reg.argmax(-1)[clear])
print(f'live, 8 shots, {m} MNLI items: largest score change '
      f'{np.abs(live - reg).max():.4f} nats per token\n  {np.sum(~clear)} '
      f'near ties (margin <= {TIE}); same prediction on {agree:.3f} of the '
      f'others\n  {d2l.lm_peak()}')
assert SMALL or agree == 1.0
```

On SST-2 the decoder starts at 0.71 without examples and reaches about 0.94
with four or eight. It met this task all through pretraining, and a few
examples suffice to tell it which task is meant. On MNLI it reaches 0.40
without examples, a little above the majority rate, and 0.62 to 0.65 with
four or eight, where eight are no better than four. Which pairs MNLI calls
entailment, neutral or contradiction is a convention of its annotators, and
eight examples convey it only in part. The confusion counts show which part.
Over the three sets of examples the decoder calls about 850 entailed pairs
and about 450 contradictions neutral, and it calls about 300 neutral pairs
entailed and about 400 contradictions. It takes an entailment for a
contradiction, or the reverse, fewer than 200 times: nearly all of its
errors are about where "maybe" begins.

The last lines check the stored scores by scoring the 8-shot MNLI items
again, live. In bf16 a score depends slightly on the other items in the
batch ([Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring)), so the check sets aside *near ties*, items
whose two best labels differ by at most 0.5 nats per token, and requires
every other prediction to repeat. On a GPU the live batches are the stored
ones, and no score moves by more than 0.0001 nats per token, the rounding of
the stored values. Every prediction outside the 124 near ties repeats.

#### Baselines on Word Counts <a id="baselines-on-word-counts" name="baselines-on-word-counts"></a>

Is pretraining needed at all? The classical floor is naive Bayes on word
counts ([Section 36.11](33_chapter_mdl-probability-statistics-09-uniform-convergence-and-generalization.md#sec_mdl-naive_bayes)), which treats the words of a text as
independent once the class is known, so that training is counting and
prediction is multiplying. A pair becomes two bags of words, with premise
and hypothesis words kept apart by a prefix.

<a id="bert-naive-bayes" name="bert-naive-bayes"></a>

```python
%%tab pytorch
words = CountVectorizer().build_analyzer()  # lowercase words

def bag(task, df):
    if task == 'sst2':
        return [words(s) for s in df.sentence]
    return [['p:' + w for w in words(p)] + ['h:' + w for w in words(h)]
            for p, h in zip(df.premise, df.hypothesis)]

NB = {}
for task, D in DATA.items():
    for n in SIZES[task]:
        vec = CountVectorizer(analyzer=lambda ws: ws)
        X = vec.fit_transform(bag(task, D['train_df'].iloc[:n]))
        nb = MultinomialNB().fit(X, D['train_df'].label.iloc[:n])
        NB[task, n] = nb.score(vec.transform(bag(task, D['eval_df'])),
                               D['eval_df'].label)
print(pd.Series(NB).unstack(0).round(3).to_string())
```

As its data grow, naive Bayes climbs from 0.53 to 0.78 on SST-2, but only
from 0.38 to 0.42 on MNLI, barely above the majority rate. Word counts carry
sentiment. They carry little entailment, which depends on how the words of
the hypothesis relate to those of the premise, and two bags of words cannot
represent that.

#### Cost per Example <a id="cost-per-example" name="cost-per-example"></a>

The encoder reads about 40 tokens per MNLI pair. The decoder reads its eight
solved examples again for every item, and three times over, since
`score_choices` runs the prompt once for each label word. How much
arithmetic is that? Every weight matrix multiplies the vector of every
token, and each weight contributes a multiply and an add per token. A model
with $N$ parameters, $N\_\textrm{emb}$ of them in the embedding table,
therefore spends about

$$
C = 2\\, (N - N\_\textrm{emb})\\, T
$$

<p align="right">(19.2.2)</p>

<a id="eq_lm_bert_flops" name="eq_lm_bert_flops"></a>

floating-point operations on an example of $T$ tokens. Embedding lookups are
not products. The decoder's output layer, which shares the embedding table,
is applied only at the few positions that are scored. And attention's $T^2$
term is small at a few hundred tokens. The cost thus grows with the weights
each token passes through and with the number of tokens read.
`cost_per_example` evaluates [Eq. 19.2.2](#eq_lm_bert_flops).

<a id="bert-cost" name="bert-cost"></a>

```python
%%tab pytorch
#@save
def cost_per_example(n_params, n_tokens, n_embed=0):
    """Forward FLOPs per example, 2 (n_params - n_embed) n_tokens: a
    multiply and an add per weight and token, embedding lookups excluded."""
    return 2 * (n_params - n_embed) * n_tokens
```

The next cell times both models on 32 MNLI items in bf16 and compares the
measured ratio with the estimate.

<a id="bert-timing" name="bert-timing"></a>

```python
%%tab pytorch
B = BATCH if GPU else 4  # decoder items timed
warm, reps = (3, 10) if GPU else (0, 1)
X = pad([x for x, _ in DATA['mnli']['eval'][:BATCH]])
items = DATA['mnli']['eval_df'].iloc[:B]
ms = {'encoder': ms_per_1k(lambda: clf16(*X), BATCH, warm, reps),
      'decoder': ms_per_1k(lambda: classify('mnli', 8, items), B,
                           min(warm, 1), max(1, reps // 3))}
demos = [(query('mnli', r), VERBAL['mnli'][r.label])
         for r in DATA['mnli']['shots'][0].iloc[:8].itertuples()]
tokens = {'encoder': X[1].sum(1).float().mean().item(),  # without padding
          'decoder': np.mean([sum(len(dtok(
    d2l.fewshot_prompt(demos, query('mnli', r), fmt=FMT['mnli']) + ' ' + v)
    ['input_ids']) for v in VERBAL['mnli']) for r in items.itertuples()])}
flops = {'encoder': d2l.cost_per_example(
    sum(p.numel() for p in clf16.parameters()), tokens['encoder'],
    clf16.encoder.get_input_embeddings().weight.numel()),
         'decoder': d2l.cost_per_example(
    sum(p.numel() for p in dec.parameters()), tokens['decoder'],
    dec.get_input_embeddings().weight.numel())}
print(pd.DataFrame({'tokens per example': tokens, 'GFLOPs per example':
                    {m: f / 1e9 for m, f in flops.items()},
                    'ms per 1,000, live': ms, 'ms per 1,000, stored': {
                        'encoder': SWEEP['timing']['mnli'],
                        'decoder': DECODER['timing']['mnli']['8']}}
                   ).round(1).to_string())
print(f'decoder / encoder: measured {ms["decoder"] / ms["encoder"]:.0f}x, '
      f'FLOPs {flops["decoder"] / flops["encoder"]:.0f}x; '
      f'{torch.cuda.get_device_name() if GPU else "CPU"}, attention '
      f'{clf16.encoder.config._attn_implementation}')
n_pad = X[0].shape[1]  # the encoder computes every padded position
q_only = np.mean([len(dtok(d2l.fewshot_prompt([], query('mnli', r),
                                                fmt=FMT['mnli']) + ' '
                           + VERBAL['mnli'][r.label])['input_ids'])
                  for r in items.itertuples()])  # 0 shots, one label word
print(f'encoder: the batch is padded to {n_pad} tokens, '
      f'{n_pad / tokens["encoder"]:.1f}x the tokens counted per pair')
q_flops = d2l.cost_per_example(sum(p.numel() for p in dec.parameters()),
                               q_only,
                               dec.get_input_embeddings().weight.numel())
print(f'decoder, the query alone with one label word: {q_only:.0f} tokens, '
      f'FLOPs {q_flops / flops["encoder"]:.0f}x the encoder')
for task in DATA:  # the stored timings of both tasks, 8 shots
    e, d = SWEEP['timing'][task], DECODER['timing'][task]['8']
    print(f'stored, {task}: encoder {e:,.0f}, decoder {d:,.0f} ms per 1,000; '
          f'decoder / encoder {d / e:.0f}x')
del dec, clf16
d2l.lm_free()
```

The estimate is a product of two factors. The decoder reads 1,543 tokens per
item against the encoder's 40, about 38 times as many, and each token passes
through about 13 times the weights (2.8 against 0.22 GFLOPs per token).
Together that makes close to 500 times the encoder's operations per example.
The clock shows only about 100 times, under half a second against about 48
seconds per thousand items. Per second the decoder computes four to five
times as much as the encoder. Padding, which the token count leaves out,
accounts for a factor of about two. The encoder's batch is padded to 87
tokens, its longest pair, 2.2 times the 40 tokens counted per pair, and the
encoder computes every padded position. The rest comes from the small matrix
products of short pairs, which leave the GPU partly idle, while the
decoder's long prompts fill it.

How much of the factor of 100 belongs to decoders, and how much to the way we
ran this one? Two parts are ours. The three label words are single tokens,
so one pass over the prompt could score all three. And a server that
computes the keys and values of the shared solved examples once reads them
once (Exercise [Prefix caching and break-even](#ex_lm_bert-prefix)). What remains is the query: the
premise and hypothesis with a question around them, plus one label word. The
output counts it at 49 tokens against the 40 of the encoder's pair, each
passing through 13 times the weights, which comes to 16 times the encoder's
operations. The factor we measured is about 100; the factor that caching
cannot remove is 16. On SST-2, with shorter prompts and two label words,
the stored timings put the decoder at about 30 times the encoder. A
fine-tuned decoder would also run 13 times the weights per token, and it
would give up what makes prompting attractive: no training run when the
task changes.

#### Learning Curves and Crossing Points <a id="learning-curves-and-crossing-points" name="learning-curves-and-crossing-points"></a>

The plot shows accuracy against labeled examples (left) and against seconds
per thousand examples (right), both on log scales, MNLI on top. Labels cost
annotators' time that eight solved examples do not, which is why the left
panels measure both models against labeled examples. The bands span the
encoder's seeds and the decoder's three sets of 8 solved examples; at 0 and
4 shots they are the interval of one set. The dashed line is the majority
rate. On the left, look for the size at which the encoder's curve rises
through the 8-shot band. On the right, each decoder point is labeled with
its number of shots, and the encoder's point is the run on the largest
training set.

<a id="bert-curve" name="bert-curve"></a>

```python
%%tab pytorch
def correct(pred, task):
    return np.array(pred) == np.array(SWEEP['eval'][task]['label'])

def decoder_band(task, k):
    """Accuracy at k shots: mean, low, high over the demonstration sets, or
    the bootstrap interval of a single set."""
    preds = DECODER['pred'][task][str(k)]
    if len(preds) > 1:
        accs = [correct(p, task).mean() for p in preds]
        return np.mean(accs), min(accs), max(accs)
    b = d2l.bootstrap_ci(correct(preds[0], task), cluster=DATA[task]['cluster'])
    return b.mean, *b.ci

fig, axes = d2l.plt.subplots(2, 2, figsize=(8, 7))
for ax, task in zip(axes, ('mnli', 'sst2')):
    ylabel = {'mnli': 'MNLI', 'sst2': 'SST-2'}[task] + ' accuracy'
    acc = runs.query('task == @task').groupby('n').acc
    sizes, big = acc.mean().index.to_numpy(), acc.get_group(acc.mean().index[-1])
    dec_acc = {k: decoder_band(task, k) for k in SHOTS}
    series = {'encoder (seed range)': (acc.mean(), acc.min(), acc.max())}
    series |= {f'decoder, {k} shots' + (f' ({DRAWS[k]} sets)' if DRAWS[k] > 1
                                        else ''): tuple([v] * len(sizes) for v
                                                        in b)
               for k, b in dec_acc.items()}
    series['naive Bayes'] = ([NB[task, n] for n in sizes],) * 3
    majority = np.bincount(SWEEP['eval'][task]['label']).max() / len(
        SWEEP['eval'][task]['label'])
    d2l.plot_intervals(sizes, series, 'labeled examples', ylabel,
                       kind='band', xscale='log', reference=majority,
                       axes=ax[0])
    sec = [SWEEP['timing'][task] / 1e3] + [DECODER['timing'][task][str(
        k)] / 1e3 for k in SHOTS]  # x: one cost per model
    none = [np.nan] * len(SHOTS)
    d2l.plot_intervals(sec, {
        'encoder, largest training set': ([big.mean(), *none],
                                       [big.min(), *none], [big.max(), *none]),
        'decoder, 0, 4, 8 shots': tuple([np.nan] + [b[i] for b in
                                                    dec_acc.values()]
                                        for i in range(3))},
        'seconds per 1,000 examples', ylabel, xscale='log',
        reference=majority, axes=ax[1])
    for x, k, (y, _, _) in zip(sec[1:], SHOTS, dec_acc.values()):
        left = k == SHOTS[1]  # the middle point's label clears the last
        ax[1].annotate(f'{k} shots', (x, y), xytext=(-7 if left else 7, -4),
                       textcoords='offset points', fontsize='small',
                       ha='right' if left else 'left')
    ax[1].set_xlim(right=3 * max(sec))  # room for the last label
    ax[1].set_xscale('log')  # standard log ticks, not one per cost
for top, bottom in zip(*axes):  # the top row's legends serve both rows
    top.legend(fontsize='small')
    bottom.get_legend().remove()
axes[0][0].get_legend().remove()  # the curves' legend goes below the plots
fig.legend(*axes[0][0].get_legend_handles_labels(), loc='lower center',
           ncol=3, fontsize='small')
fig.subplots_adjust(bottom=0.16)
```

In the panels on the right the encoder sits far to the left of the 8-shot
decoder, by two decades on MNLI and by more than one on SST-2, at equal or
higher accuracy. The panels on the left need more care.

Where does the encoder pass the decoder? A crossing read off a plot is
easily the crossing we hoped for, so we use a strict rule instead of the
eye. The rule pairs each of the three seeds with each of the three sets of
examples. For each pairing the cell computes the paired
bootstrap interval of the difference in accuracy, which scores both models
on the same resampled items (by premise on MNLI), so that the difficulty
they share cancels. A size is *passed* when

- all nine intervals exclude zero on the encoder's side, and
- the seed range and the range over the sets are both narrower than the mean
  gap.

The *crossing point* is the smallest size from which every larger size is
passed.

<a id="bert-crossing" name="bert-crossing"></a>

```python
%%tab pytorch
def crossing(task):
    """Per size: the encoder against 8 shots for every (seed, demonstration
    set) pair; the crossing is the smallest size from which on every size
    is 'encoder ahead'."""
    cl, rows = DATA[task]['cluster'], {}
    decs = [correct(p, task) for p in DECODER['pred'][task]['8']]
    dec_range = np.ptp([d.mean() for d in decs])
    for n, group in runs.query('task == @task').groupby('n'):
        diffs = [d2l.paired_bootstrap(correct(p, task), d8, cluster=cl)
                 for p in group.pred for d8 in decs]
        accs, gap = group.acc.to_numpy(), np.mean([d.mean for d in diffs])
        signs = {int(np.sign(d.ci[0])) if d.ci[0] * d.ci[1] > 0 else 0
                 for d in diffs}
        clear = len(signs) == 1 and max(np.ptp(accs), dec_range) < abs(gap)
        rows[n] = {'seeds': len(accs), 'encoder': accs.mean(),
                   'seed range': np.ptp(accs), 'gap to 8 shots': gap,
                   'CIs from': min(d.ci[0] for d in diffs),
                   'CIs to': max(d.ci[1] for d in diffs), 'verdict': (
                       {1: 'encoder ahead', -1: 'decoder ahead'}[signs.pop()]
                       if clear and 0 not in signs else 'within noise')}
    table = pd.DataFrame(rows).T.infer_objects()
    ahead = (table.verdict == 'encoder ahead').to_numpy()
    on = np.logical_and.accumulate(ahead[::-1])[::-1]  # and every larger n
    return table, dec_range, table.index[on][0] if on.any() else None

for task in ('mnli', 'sst2'):
    table, dec_range, n = crossing(task)
    print(f'{task}: the encoder passes 8 shots from n = '
          f'{n or "none measured"} on\n  range over the {DRAWS[8]} '
          f'demonstration sets {dec_range:.3f}')
    print(table.to_string(float_format=lambda v: f'{v:.3f}'))
```

On MNLI the decoder leads clearly at 250 pairs. At 1,000 the two are level:
the mean gap is zero to two decimals, and the nine intervals reach 0.05 to
either side of it. From 4,000 pairs on the encoder leads in every pairing,
by 0.13 and then by 0.21 at 16,000, so the crossing point is 4,000. On SST-2
there is none. The decoder leads up to 2,000 sentences, and at 8,000 the
remaining gap of 0.01 is within noise. The encoder catches up on sentiment
but does not pass.

This is the answer to the question we began with, and it comes in two
versions. On a task whose conventions eight examples cannot convey, the
encoder needs about a thousand labels to draw level and a few thousand to
lead. On a task the decoder largely knew before it saw an example, eight
thousand labels only bring the encoder level. Where the line runs depends on
how much of the task the decoder already knows. The cost does not: at every
size the encoder labels an MNLI pair in about a hundredth of the time our
decoder took, and with about a sixteenth of the operations even of a
decoder that caches its examples.

#### Choice by Situation <a id="choice-by-situation" name="choice-by-situation"></a>

[Table: A fine-tuned encoder or a prompted decoder, by situation](#tab_lm_bert_when) turns these measurements into advice.

A fine-tuned encoder or a prompted decoder, by situation.

<a id="tab_lm_bert_when" name="tab_lm_bert_when"></a>

| situation | prefer | because |
|---|---|---|
| no labels, or a few hundred | prompted decoder | at 250 MNLI pairs and at 100 to 2,000 SST-2 sentences the decoder was ahead |
| thousands of labels for a fixed task | fine-tuned encoder | on MNLI it drew level with 8 shots at 1,000 pairs and led from 4,000; on SST-2 it caught up at 8,000 |
| many items, high throughput | fine-tuned encoder | a hundredth of our decoder's time per MNLI pair; about a sixteenth of the operations even with the examples cached |
| a label set that changes often | prompted decoder | a new label is a new prompt, not a new training run |
| a label for every word | fine-tuned encoder | one vector per token, read by a small head |
| an answer that must be written or explained | decoder | an encoder head outputs one of a fixed set of labels |

The support team of the opening, with thousands of labeled messages for a
fixed set of topics and ten thousand new ones an hour, belongs in the second
and third rows. If its topics changed every month, it would belong in the
fourth.

Each task in this section got a model of its own, trained on its own labels.
Search needs something else. A question must be compared with millions of
passages, far too many to pair with each one in a cross-encoder, and no
label set describes the questions it will be asked. It needs one vector
per text, computed once, that serves every question. Whether this encoder
can supply such a vector is the subject of [Section 19.3](#sec_lm_text_embeddings).

### Summary <a id="summary-2" name="summary-2"></a>

A decoder that labels text from a prompt reads its solved examples again for
every item, which is wasteful once the task is fixed and labels accumulate.
A masked-token encoder computes one vector per token from the text on both
sides, and a small head, fine-tuned with all of the encoder's weights, turns
these vectors into a label per sentence, per pair or per word. Against
Qwen3-1.7B with 8 solved examples, ModernBERT-base drew level on inference
at about 1,000 labeled pairs and led from 4,000. It took a hundredth of the
time per pair as we ran the decoder, and it would take about a sixteenth
of the operations even if the decoder cached its examples. On
sentiment, which the decoder largely knew already, it only caught up. Two
cautions go with such numbers: a fine-tuning run on few examples needs
enough optimizer steps before its seeds mean anything, and a model that
never reads the premise labels more than half of MNLI correctly.
A token head tagged names at a span F1 of about 0.96, nearly a point above
what it reached on sentences read alone at a fixed rate; the gain came from
reading each sentence among its neighbours, as BERT's authors did, and from
choosing the learning rate.
Prompting suits few labels and changing tasks, and a fine-tuned encoder a
fixed task with thousands of labels and many items.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. <a id="ex_lm_bert-memory" name="ex_lm_bert-memory"></a>[code] **Peak memory and batch size.** Fine-tune the MNLI classifier on
   4,000 pairs for one epoch with batch sizes 8, 16, 32 and 64. Pad every
   batch to 128 tokens, so that the length does not vary, and record
   `peak_gib` from `finetune_classifier`.
    1. Fit the peak as a linear function of the batch size. Compare the
       intercept with the 16 bytes per parameter of the weights, gradients and
       AdamW moments, and the slope with an estimate of the activations kept
       per sequence: how many vectors of width 768 or 1,152 (the width of
       ModernBERT's gated feed-forward layer) per token and layer does the
       slope correspond to?
    1. Predict the largest batch that fits on a 24 GB card, and check it.
    1. Under autocast most saved activations are bf16 (layer norms run and
       save in fp32). How large would the slope be if all were kept in fp32,
       and which batch would then fit?

1. **The masked-token loss under 80/10/10.** Let $p = 0.15$ be the share of
   selected tokens, $V$ the vocabulary size, and $\mathcal{S}$ the selected
   positions; the loss is $-\sum\_{t \in \mathcal{S}} \log q\_t(x\_t)$, where
   $q\_t$ is the model's distribution at position $t$ given the corrupted
   input.
    1. Show that the gradient of the loss with respect to the logits at an
       unselected position is zero. How, then, does the vector at such a
       position receive any gradient at all?
    1. A position shows an ordinary token $v$ whose frequency in the data is
       $f$. Compute, as functions of $f$, $p$ and $V$, the probability that
       the position is scored and the probability that its target is $v$
       given that it is scored. Evaluate both for $V = 50{,}368$, once with
       $f = 1/V$ (tokens drawn uniformly, as in the cell that counts the
       shares) and once with $f = 10^{-3}$.
    1. Use the result to explain why a model trained this way predicts the
       token it sees with high probability at most positions, and why this
       is useful for fine-tuning. What would the loss teach the model at a
       position showing $v$ if every selected token were replaced by
       `[MASK]`?

1. [code] **What the hypothesis gives away.** Fit naive Bayes on the bags of
   MNLI hypothesis words alone, with the vectorizer of the naive Bayes cell
   and the 5,000 training hypotheses of the hypothesis-only encoder.
    1. Compare its accuracy per class with that of the hypothesis-only
       encoder of [The Hypothesis-Only Probe](#subsec_lm_bert_hypothesis_only). Which class does
       each predict best?
    1. List the ten words with the largest ratio
       $p(\textrm{word} \mid \textrm{class}) / p(\textrm{word})$ for each
       class. What do they say about how the hypotheses were written?
    1. On the validation pairs the full encoder gets right, how often does
       the hypothesis-only encoder get them right too? What does this suggest
       about the share of the 0.84 that needs the premise?

1. <a id="ex_lm_bert-pooling" name="ex_lm_bert-pooling"></a>[code] **First token or mean.** Fine-tune `PooledClassifier` with
   `pooling='cls'` on 4,000 MNLI pairs with three seeds, and compare it with
   the stored mean-pooling runs by paired bootstrap on the same items.
   Before you run it, write down which result would change your mind about
   reading `classifier_pooling` from the configuration, and which would
   not. Then fine-tune both poolings once more with a freshly initialized
   dense layer and norm. Does the pretrained pair help either pooling?

1. <a id="ex_lm_bert-prefix" name="ex_lm_bert-prefix"></a>**Prefix caching and break-even.** The 8-shot decoder of this section
   reads three copies of a prompt whose first part, the solved examples, is
   the same for every item.
    1. With the shared prefix cached and the three single-token label words
       scored from one pass, each item still costs its query and one label
       word, 49 tokens and 16 times the encoder's operations. Measure the
       length of the prefix and check that three copies of prefix, query
       and label word give the 1,543 tokens counted per item. Then count
       the encoder's padding as well, 87 tokens per pair in its batch of 32:
       what does the ratio of [Eq. 19.2.2](#eq_lm_bert_flops) become, and how
       could the encoder's pairs be batched to bring it back toward 16?
    1. Qwen3-1.7B stores keys and values for 8 heads of width 128 in each of
       28 layers, $2 \cdot 28 \cdot 8 \cdot 128$ numbers of two bytes per
       token ([A Probe on Frozen Features](24_chapter_lm-01-pretrained.md#subsec_lm_icl_vs_probe)). How much memory does the
       cached prefix take, and how does it compare with the cache of one
       batch of 32 queries?
    1. Fine-tuning costs about three forward passes per example and pass
       over the data, since the backward pass computes two products for
       each one of the forward pass. Using [Eq. 19.2.2](#eq_lm_bert_flops), after
       how many queries is fine-tuning on 4,000 pairs plus encoder inference
       cheaper in operations than the cached 8-shot prompt? Is the answer
       different if you count annotators' time for the 4,000 labels?

1. <a id="ex_lm_bert-schedule" name="ex_lm_bert-schedule"></a>[code] **A learning rate for each size.** The recipe chooses the
   learning rate once per task, at the largest size, and trains at least 300
   steps.
    1. At 250 and 1,000 MNLI pairs, choose the learning rate from the grid
       for that size: once on the 2,000 held-out pairs, and once on 50 pairs
       carved from the training set itself, training on the rest.
    1. Recompute the crossing point with the 8-shot decoder for both
       choices. Does the encoder pass the decoder at 1,000 pairs?
    1. Train 1,000 pairs for 1,000 steps instead of 320. Does the accuracy
       or the seed range change, and what does that say about the floor of
       300 steps?
    1. Which of the two choices of learning rate could a team with only 250
       labels make? What does the other one cost them in labels?

1. [code] **Extractive question answering.** Put a start logit and an end
   logit on every context token of a pair `[CLS] question [SEP] context [SEP]`
   and fine-tune for one epoch on 10,000 questions of SQuAD v1.1, whose
   answers are spans of the context. Predict the span with the highest sum of
   start and end logits whose end does not precede its start, and report
   exact match and token-level F1 on its validation set. Then run the tagger
   of [Token Tagging](#subsec_lm_bert_tagging) over the contexts of the questions
   whose answer is a name. Are the failed questions more often those whose
   answer the tagger misses, and what would that suggest about what the two
   heads read from the same token vectors?

1. [code] **A CRF on the token head.** The token head predicts each word's
   tag on its own, so it may output `I-ORG` after `B-PER`. Add a linear-chain
   conditional random field on top of the logits at first tokens, train it
   jointly by maximizing the log-likelihood of the gold tag sequence, and
   decode with the Viterbi algorithm. Measure the change in span F1 over
   three seeds against the stored seeds of the tagger with neighbours, and
   count the invalid tag transitions with and without the CRF.

## Text Embeddings from Contrastive Training <a id="sec_lm_text_embeddings" name="sec_lm_text_embeddings"></a>

In [Section 19.2](#sec_lm_bert) we fine-tuned an encoder one task at a time: a
small head on top of its token vectors, trained on thousands of labeled
examples, decided whether one sentence entails another. Search asks for
something else. Suppose a reader of this book wants to know how the book's
old `load_array` helper decides whether to shuffle its data. Somewhere among
the thousands of passages of the book is the paragraph that says so, and no
label set describes that question, or the next one. What we want is one
vector per text, computed once for every passage and once for every
question, such that the passage that answers a question lies closest to it.

ModernBERT, the encoder of [Section 19.2](#sec_lm_bert), returns one vector of 768
numbers for every token. It was pretrained to fill in hidden tokens, and
nothing in that objective asks for a vector of a whole text. The obvious way
to get one anyway is to average the token vectors. Make a guess before
reading on: if we average the vectors of every passage of the book and of a
question about it, how often will the ten nearest passages include one that
answers the question?

The answer will be discouraging, and the repair has a history.
Reimers & Gurevych (2019) found that averaged BERT vectors judged the similarity
of two sentences worse than averaged GloVe word vectors
([Section 19.1](#sec_lm_word_embeddings)), and that training the encoder on pairs
of related sentences fixed this. Their successors settled on a contrastive
loss: show the encoder a question, its answer and a batch of other
passages, and ask it to pick out the answer. We first find out why the
averaged vectors fail, then work out what arrangement of vectors the
contrastive loss asks for, and finally train an embedder on 20,000 pairs
that have nothing to do with this book and set it against a released
embedder trained on far more.

<a id="text-embeddings-imports" name="text-embeddings-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="text-embeddings-extras" name="text-embeddings-extras"></a>

```python
%%tab pytorch
import collections
import json
import pandas as pd
import time
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss)
```

Besides the raw encoder, two models appear, each fixed to one revision:
Qwen3-Embedding-0.6B, a released embedder, and Qwen3-Reranker-0.6B, which
reads a question and a passage together. Training this section's models
takes about 13 minutes on one RTX 4090; a normal build downloads the
checkpoints and their training records instead. Without a GPU the notebook
searches only the passages of the documents the questions ask about, an
easier problem; the text quotes the GPU run. This cell and the two after it
are setup and can be skimmed: names such as the Matryoshka prefixes and the
audit buckets are explained where they are used.

<a id="text-embeddings-config" name="text-embeddings-config"></a>

```python
%%tab pytorch
ENC = 'answerdotai/ModernBERT-base'  # the raw encoder of the last section
EMB_QWEN, RERANKER = 'Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: the chunks of the dev documents only
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'emb-train': ('lm-enc-emb-results-v1', 'lm-enc-emb-results.json'),
    'emb-ckpt': ('lm-enc-modernbert-embed-v1', 'lm-enc-modernbert-embed.zip'),
    'emb-ckpt-mrl': ('lm-enc-modernbert-embed-mrl-v1',
                     'lm-enc-modernbert-embed-mrl.zip')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: one run writes all three
RERUN = set(ARTIFACTS) if RERUN else RERUN
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_PAIRS, N_HELD, B, TAU = 20_000, 300, 64, 0.05
LRS, SEEDS = (1e-5, 3e-5, 1e-4), (0, 1, 2)
N_CAND, LR_SEED = 5_000, 3  # held-out candidates; the lr check's own seed
MRL_DIMS = (768, 512, 256, 128, 64)  # the Matryoshka prefixes
HARD_RANKS, AUDIT_N = (11, 50), 500  # mined negatives; audited per bucket
BUCKETS = ((1, 5), (6, 10), (11, 30), (31, 50))
MAX_LEN = {'chunk': 1024, 'query': 128, 'nq_query': 48, 'nq_passage': 160}
PREFIX = {'query': 'query: ', 'passage': 'passage: '}  # E5's convention
QWEN = d2l._EMBEDDERS[EMB_QWEN]  # pooling, padding side, query format
INSTRUCT = QWEN['query_format']  # from the model card
CARD_TASK = ('Given a web search query, retrieve relevant passages that '
             'answer the query')  # the model card's default task
OUR_TASK = 'Given a question about the book, retrieve passages that answer it'
assert d2l.BOOK_TASK == CARD_TASK  # the task the chapter's retriever uses
CONFIG = dict(  # what the results are made with; reading them checks it
    model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC], corpus=d2l.R3_VERSION,
    pairs=N_PAIRS, held=N_HELD, cands=N_CAND, batch=B, tau=TAU, lrs=LRS,
    lr_seed=LR_SEED, seeds=SEEDS,
    mrl_dims=MRL_DIMS, hard_ranks=HARD_RANKS, audit_n=AUDIT_N,
    buckets=BUCKETS, max_len=MAX_LEN, prefix=PREFIX, pooling='mean',
    reranker=RERANKER, reranker_revision=d2l.HF_ENCODER_REVISIONS[RERANKER])

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG)), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, EMB_QWEN, RERANKER], 'revision': [
    d2l.HF_ENCODER_REVISIONS[m][:12] for m in (ENC, EMB_QWEN, RERANKER)]},
                   index=['encoder', 'embedder', 'reranker']))
print(f'query instruction: {INSTRUCT!r}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

<a id="text-embeddings-revisions" name="text-embeddings-revisions"></a>

```python
%%tab pytorch
#@save
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Embedding-0.6B'] = (
    '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Reranker-0.6B'] = (
    'e61197ed45024b0ed8a2d74b80b4d909f1255473')
```

<a id="text-embeddings-data-hub" name="text-embeddings-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['nq-pairs'] = (
    'https://huggingface.co/datasets/sentence-transformers/'
    'natural-questions/resolve/f9e894e1081e206e577b4eaa9ee6de2b06ae6f17/'
    'pair/train-00000-of-00001.parquet',
    '545c1495f10231652b59e67f7ab02e6d21252fd0')
d2l.DATA_HUB['lm-enc-emb-results-v1'] = (  # D2L_RERUN=emb-train, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-emb-results-v1.json',
    'd0bd19be14746bdb7216a190a20a8abaca4145d5')
d2l.DATA_HUB['lm-enc-modernbert-embed-v1'] = (  # contrastive, seed 0, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-v1.zip',
    'f0de3203bde6008307a9782b45733085b02f89e2')
d2l.DATA_HUB['lm-enc-modernbert-embed-mrl-v1'] = (  # Matryoshka, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-mrl-v1.zip',
    '17b1215b6d2e2ba5d8e7ef78621afe0894718095')
```

### Pooled Encoder States as Text Vectors <a id="subsec_lm_emb_pooling" name="subsec_lm_emb_pooling"></a>

Before any training we need a rule that turns the token vectors of a text
into one vector, and a way to measure how well such vectors retrieve.

#### Pooling and Normalization <a id="pooling-and-normalization" name="pooling-and-normalization"></a>

Three ways of turning token vectors into one are common. *CLS pooling* takes
the vector at the first position, where BERT-style tokenizers place a special
token `[CLS]`; BERT trained that position with a sentence-pair task.
*Mean pooling* averages the vectors of all real tokens. *Last-token
pooling* takes the vector of the final token, the natural choice for a
decoder, whose causal attention lets only the last position see the whole
text. `pool_hidden` finds the real tokens through the attention mask, so it
works whether a batch is padded on the right or on the left.

<a id="text-embeddings-pool-def" name="text-embeddings-pool-def"></a>

```python
%%tab pytorch
#@save
def pool_hidden(hidden, attention_mask, mode):
    """One vector per sequence from hidden states (B, T, m): the first
    ('cls'), the mean ('mean') or the last ('last') of the positions the
    mask keeps; left and right padding both work."""
    mask = attention_mask.to(hidden.dtype)
    if mode == 'mean':
        return (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    if mode == 'cls':
        return hidden[rows, attention_mask.argmax(1)]
    if mode == 'last':
        T = attention_mask.shape[1]
        return hidden[rows, T - 1 - attention_mask.flip(1).argmax(1)]
    raise ValueError(f'unknown pooling {mode!r}')
```

Every pooled vector is then scaled to unit length, so that the dot product
of two vectors is the cosine of their angle. Without this, a passage whose
vector happens to be long ranks high for every question. `embed_texts`
encodes texts in batches of similar length and returns the vectors in input
order. A text longer than `max_len` tokens is cut, and the function prints
how many were cut: a passage whose answer lies past the cut can no longer
be found, and nothing later would notice.

<a id="text-embeddings-embed-def" name="text-embeddings-embed-def"></a>

```python
%%tab pytorch
#@save
def embed_texts(model, tokenizer, texts, pooling='mean', batch_size=64,
                max_len=512, normalize=True, prefix='', padding_side=None,
                device=None):
    """Vectors (N, m), float32 on the CPU, of prefix + text for each text:
    pooled last hidden states of an encoder, unit length if normalize.
    Batches hold texts of similar length; the output is in input order."""
    device = device or next(model.parameters()).device
    side = padding_side or tokenizer.padding_side
    pad = tokenizer.pad_token_id
    ids = tokenizer([prefix + t for t in texts], truncation=True,
                    max_length=max_len)['input_ids']
    full = tokenizer([prefix + t for t in texts])['input_ids']
    n_cut = sum(len(a) < len(b) for a, b in zip(ids, full))
    if n_cut:
        print(f'{n_cut} of {len(texts)} texts truncated to {max_len} tokens')
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = torch.empty(len(ids), model.config.hidden_size)
    for j in range(0, len(order), batch_size):
        rows = [ids[i] for i in order[j:j + batch_size]]
        T = max(len(r) for r in rows)
        fill = lambda r, v: ([v] * (T - len(r)) + r if side == 'left'
                             else r + [v] * (T - len(r)))
        X = torch.tensor([fill(r, pad) for r in rows], device=device)
        mask = torch.tensor([fill([1] * len(r), 0) for r in rows],
                            device=device)
        with torch.inference_mode():
            h = model(input_ids=X, attention_mask=mask).last_hidden_state
            z = d2l.pool_hidden(h.float(), mask, pooling)
            if normalize:
                z = F.normalize(z, dim=-1)
        out[order[j:j + batch_size]] = z.cpu()
    return out
```

#### Raw Vectors on the Book <a id="raw-vectors-on-the-book" name="raw-vectors-on-the-book"></a>

Our collection is this book itself, without the Language Models part, cut
along its section boundaries into passages of at most 512 tokens of the
Qwen3 tokenizer. [Section 19.4](#sec_lm_retrieval) describes the cutting, and it
builds the word-counting ranker, BM25, that serves us as a floor.
The questions come from the book's question set, which is split by document
into train, dev and test like any benchmark and also holds questions the
book cannot answer. We use the answerable dev questions. Language models
drafted and checked them; no person did ([Section 19.5](#sec_lm_rag) says how),
and each was drafted from one stretch of text, its *gold span*. A passage
counts as *relevant* to a question if at least half of the gold span lies
in it, or at least half of the passage lies in the gold span; another span
judged to answer the question counts the same way. Questions about one
document are not independent, so our intervals resample documents, as in
[Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites).

Our main measure is *Recall@k*. A question scores 1 if at least one
relevant passage is among the first $k$ retrieved and 0 otherwise, so the
average over questions is the share of questions whose answer reaches a
reader of the top $k$. Two further measures look at the order. *MRR@10*
scores a question by the reciprocal of the rank of its first relevant
passage, and 0 if none is among the first ten. *nDCG@10* lets a relevant
passage at rank $r$ count $1/\log\_2(r + 1)$. It divides the sum over the
first ten ranks by its value for the best possible order, so it is 1 when
the relevant passages come first. Take a question whose only relevant
passage is ranked third: it scores Recall@1 $= 0$, Recall@10 $= 1$,
MRR@10 $= 1/3$ and nDCG@10 $= 1/\log\_2 4 = 0.5$. Recall@10 asks whether the
answer arrives at all, the other two whether it arrives early. That matters
as soon as whoever reads the results stops after the first few.

<a id="text-embeddings-metrics-def" name="text-embeddings-metrics-def"></a>

```python
%%tab pytorch
#@save
def retrieval_metrics(ranked_ids, gold_ids, ks=(1, 5, 10, 100)):
    """Per-query metrics of ranked lists against gold sets (binary
    relevance): recall@k is 1 if a relevant id is among the first k (the
    question is answerable from what was retrieved), mrr@10 the reciprocal
    rank of the first relevant id within 10, ndcg@10 the discounted gain
    over the ideal ordering. NaN for a query with an empty gold set."""
    out = {f'recall@{k}': [] for k in ks} | {'mrr@10': [], 'ndcg@10': []}
    for ranked, gold in zip(ranked_ids, gold_ids):
        gold = set(gold)
        if not gold:
            for v in out.values():
                v.append(np.nan)
            continue
        rel = np.array([i in gold for i in ranked], dtype=float)
        for k in ks:
            out[f'recall@{k}'].append(float(rel[:k].any()))
        hits = np.flatnonzero(rel[:10])
        out['mrr@10'].append(1 / (hits[0] + 1) if len(hits) else 0.0)
        disc = 1 / np.log2(np.arange(2, 12))
        idcg = disc[:min(len(gold), 10)].sum()
        out['ndcg@10'].append((rel[:10] * disc[:len(rel[:10])]).sum() / idcg)
    return {k: np.array(v) for k, v in out.items()}
```

The next cell loads the corpus and the questions and ranks the passages
with BM25, which counts the question's words in each passage, weights rare
words up and involves no training.

<a id="text-embeddings-book" name="text-embeddings-book"></a>

```python
%%tab pytorch
FULL = d2l.book_corpus('sections')
CORPUS = d2l.BookCorpus(FULL.manifest, FULL.docs.values(), [
    c for c in FULL.chunks if FULL.split_of(c['doc_id']) == 'dev'],
                        FULL.tag) if SMALL else FULL
CHUNKS = CORPUS.texts('dense')
ITEMS = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in ITEMS]
GOLD = [d2l.gold_chunk_ids(q, CORPUS) for q in ITEMS]
CLUSTER = [q['gold_spans'][0]['doc_id'] for q in ITEMS]  # one per document
RANKED = {'BM25': [[h.chunk_id for h in hits] for hits in d2l.BookRetriever(
    CORPUS, dense=None).search_batch(QUESTIONS, k=10)]}
METRICS = {'BM25': d2l.retrieval_metrics(RANKED['BM25'], GOLD, ks=(1, 5, 10))}

def ci(x):
    """Mean of per-question scores with its document-clustered interval."""
    b = d2l.bootstrap_ci(x, cluster=CLUSTER)
    return f'{b.mean:.3f} [{b.ci[0]:.3f}, {b.ci[1]:.3f}]'

print(f'{len(CORPUS):,} chunks of {len({c["doc_id"] for c in CORPUS.chunks})}'
      f' documents; {len(ITEMS)} questions from {len(set(CLUSTER))} '
      f'documents, {np.mean([len(g) for g in GOLD]):.2f} relevant chunks each')
print(f'BM25: Recall@10 {ci(METRICS["BM25"]["recall@10"])}, '
      f'nDCG@10 {ci(METRICS["BM25"]["ndcg@10"])}')
if SMALL:
    print('CPU path: the chunks of the dev documents only, an easier problem; '
          'the numbers in the text come from the GPU run over all chunks')
```

The book has 5,324 passages, and the 220 questions ask about 32 of its
documents. BM25 finds a relevant passage among its first ten for 96% of the
questions. That floor is high, and the reason lies in our questions more
than in BM25. A language model drafted each question while reading the
passage that answers it, and it borrowed the passage's rare words:
`load_array`, "unified memory". BM25 rewards exactly such words. A user who
has never seen the passage tends to ask in other words and would give BM25
less to hold on to. This sets the scale for the rest of the chapter: on
these questions any method has little room above counting words, and a
technique that gains nothing here may simply have had nowhere to go.

Now the raw encoder, with CLS and mean pooling. Each question is matched
with the ten passages of highest cosine. For the first three questions we
print the heading of the best passage and of the relevant one; the second
is our `load_array` question.

<a id="text-embeddings-opening" name="text-embeddings-opening"></a>

```python
%%tab pytorch
encoder, enc_tok = d2l.load_encoder(ENC, dtype=DTYPE)

def top10(S, keep=None):
    """Ids of the ten best chunks per row of the scores S (queries, chunks),
    among the chunks keep marks if given."""
    S = S if keep is None else S.masked_fill(~keep, -torch.inf)
    return [[CORPUS.ids[i] for i in row]
            for row in S.topk(10).indices.tolist()]

RAW = {}  # pooling: unit vectors of the questions and of the chunks
for pooling in ('cls', 'mean'):
    RAW[pooling] = (
        d2l.embed_texts(encoder, enc_tok, QUESTIONS, pooling,
                        max_len=MAX_LEN['query']),
        d2l.embed_texts(encoder, enc_tok, CHUNKS, pooling, batch_size=16,
                        max_len=MAX_LEN['chunk']))
mu = RAW['mean'][1].mean(0)  # the mean chunk vector, removed from both sides
RAW['centered'] = tuple(F.normalize(Z - mu, dim=-1) for Z in RAW['mean'])
ROWS = dict(zip(('raw CLS', 'raw mean', 'raw centered mean'), RAW.values()))
for name, (Q, X) in ROWS.items():
    RANKED[name] = top10(Q @ X.T)
    METRICS[name] = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(1, 5, 10))
print(f'Recall@10: raw mean {ci(METRICS["raw mean"]["recall@10"])}, '
      f'BM25 {ci(METRICS["BM25"]["recall@10"])}')
top1 = lambda name: len({r[0] for r in RANKED[name]})  # distinct passages
print(f'distinct passages at rank 1 for the {len(QUESTIONS)} questions: '
      f'raw mean {top1("raw mean")}, BM25 {top1("BM25")}')
for i in range(3):  # the first three questions, top 1 against gold
    d2l.print_wrapped(f'\n{QUESTIONS[i]}\n  top 1: '
          f'{CORPUS.header(CORPUS[RANKED["raw mean"][i][0]])}\n  gold:  '
          f'{CORPUS.header(CORPUS[min(GOLD[i])])}', width=96)
del encoder
d2l.lm_free()
```

So the answer to the opening guess is 6%: mean pooling puts a relevant
passage among the first ten for 6% of the questions, against BM25's 96%.
For scale, ten passages drawn at random would contain a relevant one for
about $10 \times 1.35 / 5{,}324 \approx 0.25\\%$ of the questions. The
average is about 25 times better than chance and still of little use. Our
`load_array` question lands on the book's page of utility functions, one
heading above the passage on training utilities that answers it. The
question on saturating attention lands on the introduction of the attention
chapter, not on the subsection about score variance and the $1/\sqrt{d}$
factor. The question about unified-memory machines, which the chapter on
tools answers, lands on the opening of a section on attention. All three
top passages open a page or a section, and the three are not exceptions.
BM25 sends the 220 questions to 210 different first passages; the averaged
vectors send them to only 73, so a few broad passages collect the first
rank of many questions that have little in common. At best the vectors know
roughly where in the book a text lives; at worst, as for the unified-memory
question, not even that. They know little about what it says. No passage
reached the cap of 1,024 ModernBERT tokens at which we encode passages (the
model accepts 8,192), so truncation is not the cause.

#### Anisotropy <a id="anisotropy" name="anisotropy"></a>

A first clue is how similar the raw vectors are to each other. Call the mean
cosine between the vectors of distinct texts the *anisotropy* of a set of
vectors: near 0 when their directions show no preference, 1 when all point
the same way. For unit vectors $\mathbf{z}\_1, \ldots, \mathbf{z}\_n$, expand
the squared length of their sum:

$$
\Big\\|\sum\_{i=1}^n \mathbf{z}\_i\Big\\|^2 = \sum\_{i=1}^n \\|\mathbf{z}\_i\\|^2 + \sum\_{i \neq j} \mathbf{z}\_i^\top \mathbf{z}\_j = n + n(n-1)\\,\bar c,
$$

where $\bar c$ is the mean cosine over the $n(n-1)$ ordered pairs. Solving
for $\bar c$, with $\bar{\mathbf{z}}$ the mean vector,

$$
\bar c = \frac{n \\|\bar{\mathbf{z}}\\|^2 - 1}{n - 1} \approx \\|\bar{\mathbf{z}}\\|^2.
$$

<p align="right">(19.3.1)</p>

<a id="eq_lm_anisotropy" name="eq_lm_anisotropy"></a>

Thus the mean cosine is the squared length of the mean vector, up to a term
of order $1/n$. Vectors that point in many directions cancel in their mean;
vectors that share a direction have a mean almost as long as each of them.
If the vectors do share a direction, there is an obvious repair: subtract
the mean passage vector from questions and passages alike before
normalizing. The opening cell already computed this *centered* variant, so
that we can measure it alongside the others. The next cell also defines
`align_uniform`, for two quantities we meet in
[Alignment and Uniformity](#subsec_lm_emb_align_uniform).

<a id="text-embeddings-geometry-def" name="text-embeddings-geometry-def"></a>

```python
%%tab pytorch
#@save
def anisotropy(Z, n_pairs=200_000, seed=0):
    """Mean cosine similarity between distinct rows of Z, over n_pairs
    random pairs, or over all pairs if n_pairs is None or covers them."""
    Z = F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
    n = len(Z)
    if n_pairs is None or n_pairs >= n * (n - 1) // 2:
        G = Z @ Z.T
        return float((G.sum() - G.diagonal().sum()) / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(n, size=n_pairs), rng.integers(n - 1, size=n_pairs)
    j = j + (j >= i)  # a partner other than i, uniformly
    return float((Z[i] * Z[j]).sum(-1).mean())

#@save
def align_uniform(Zx, Zy, t=2.0, Zu=None):
    """Wang and Isola's alignment, the mean squared distance between the
    unit vectors of positive pairs (rows of Zx and Zy), and uniformity,
    the log of the mean of exp(-t ||z - z'||^2) over the distinct pairs
    of the rows of Zu, or of all rows of Zx and Zy if Zu is None."""
    Zx, Zy = (F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
              for Z in (Zx, Zy))
    Zu = (torch.cat([Zx, Zy]) if Zu is None else F.normalize(
        torch.as_tensor(Zu, dtype=torch.float64), dim=-1))
    sq = torch.pdist(Zu) ** 2
    uniformity = torch.logsumexp(-t * sq, 0) - math.log(len(sq))
    return float(((Zx - Zy) ** 2).sum(-1).mean()), float(uniformity)
```

We measure anisotropy on 2,000 random passages for CLS pooling, mean
pooling and centered mean pooling, and check [Eq. 19.3.1](#eq_lm_anisotropy) in
float64.

<a id="text-embeddings-anisotropy" name="text-embeddings-anisotropy"></a>

```python
%%tab pytorch
SAMPLE = np.random.default_rng(0).choice(len(CORPUS), min(2000, len(CORPUS)),
                                         replace=False)
print(pd.DataFrame([dict(pooling=name, anisotropy=d2l.anisotropy(X[SAMPLE]),
                         recall_10=METRICS[name]['recall@10'].mean(),
                         ndcg_10=METRICS[name]['ndcg@10'].mean())
                    for name, (Q, X) in ROWS.items()]).round(3).to_string(
                        index=False))
Z = F.normalize(ROWS['raw mean'][1][SAMPLE].double(), dim=-1)  # in float64
n = len(Z)
exact = d2l.anisotropy(Z, n_pairs=None)  # every pair
identity = ((Z.sum(0) ** 2).sum() - n) / (n * (n - 1))
print(f'mean cosine over all {n * (n - 1) // 2:,} pairs {exact:.6f}, from '
      f'the sum of the vectors {identity:.6f}\n  squared length of the mean '
      f'vector {(Z.mean(0) ** 2).sum():.6f}')
assert abs(exact - identity) < 1e-9
```

The table settles CLS pooling first: not one of the 220 questions finds a
relevant passage, no better than chance. The masked-token loss
scores only the positions it hid, and the corruption rule of
[Section 19.2](#sec_lm_bert) never hides a special token such as `[CLS]`.
ModernBERT has no sentence-pair task either. Nothing in its pretraining
ever asked the final vector at the first position to describe the text.

Mean pooling fails for a reason that is less obvious. Raw passage vectors
share one direction: the mean cosine between two unrelated passages is 0.95
with CLS pooling and 0.94 with mean pooling (the formula reproduces it to
six digits). The mean vector therefore has length about
$\sqrt{0.94} \approx 0.97$, and every passage vector lies in a narrow cone
around it. Ethayarajh (2019) found a similar cone in the token
vectors of the upper layers of BERT and GPT-2, and
Li et al. (2020) traced its shape to word frequency: in the raw
space, how common the words of a text are moves its vector more than what
the text means. A cone this narrow is a tempting explanation of the
failure. Centering puts it to the test.

Centering removes the cone: anisotropy drops to 0.001, and Recall@10 stays
at 0.05. So the shared direction is not what hurts retrieval, however
striking it looks. What remains after centering is still an average of token
states trained to predict hidden tokens, and the opening showed what such an
average knows: roughly where in the book a text lives. Nothing in
pretraining asked a question to lie near the passage that answers it. That
relation has to be taught, with pairs of texts that belong together. The
shared direction will return, as something the training has to shrink.

### Contrastive Training <a id="subsec_lm_emb_contrastive" name="subsec_lm_emb_contrastive"></a>

Suppose we have pairs of texts that belong together, a question and the
passage that answers it. A question's vector should then be closer to its
own passage than to any other. Take a batch of $B$ pairs, encode the
questions as unit vectors $\mathbf{q}\_1, \ldots, \mathbf{q}\_B$ and the
passages as unit vectors $\mathbf{d}\_1, \ldots, \mathbf{d}\_B$, with
$\mathbf{d}\_i$ the passage of question $i$, and score every question against
every passage by the cosine $c\_{ij} = \mathbf{q}\_i^\top \mathbf{d}\_j$. A
softmax over the $B$ passages is asked to point at the right one:

$$
\ell = -\frac{1}{B} \sum\_{i=1}^{B} \log \frac{\exp(c\_{ii}/\tau)}{\sum\_{j=1}^{B} \exp(c\_{ij}/\tau)}.
$$

<p align="right">(19.3.2)</p>

<a id="eq_lm_infonce" name="eq_lm_infonce"></a>

There is nothing new in this loss: it is a cross-entropy whose classes are
the passages of the batch. The other $B - 1$ passages are the *negatives* of
question $i$, and they cost nothing: their vectors were computed anyway, for
their own questions. The *temperature* $\tau$ divides the cosines; at
$\tau = 0.05$ a cosine difference of 0.1 becomes a logit difference of 2.

The loss is InfoNCE (Oord et al., 2018). The mathematics appendix
proves that it bounds the mutual information $I$ between question and
passage from below, $I \geq \log B - \ell$, a bound that never exceeds
$\log B$ ([InfoNCE](34_chapter_mdl-information-theory-06-estimating-mutual-information.md#sec_mdl-infonce)). With 64 candidates the loss can
certify at most $\log 64 \approx 4.16$ nats, however good the model; a
larger batch raises the ceiling.

<a id="text-embeddings-infonce-def" name="text-embeddings-infonce-def"></a>

```python
%%tab pytorch
#@save
def info_nce_loss(q, d, tau=0.05, hard_neg=None, symmetric=False):
    """InfoNCE with in-batch negatives for unit vectors q, d (B, m), row i
    of d the positive passage of query i: the cross-entropy of the scores
    q_i . d_j / tau over all d_j, and over all hard_neg_j too if given.
    symmetric averages in the passage-to-query direction (each d_i
    against all q_j). Returns the loss and the share of queries whose
    positive scores highest."""
    S = q @ (d if hard_neg is None else torch.cat([d, hard_neg])).T / tau
    labels = torch.arange(len(q), device=q.device)
    loss = F.cross_entropy(S, labels)
    if symmetric:
        loss = (loss + F.cross_entropy(S[:, :len(q)].T, labels)) / 2
    return loss, (S.argmax(1) == labels).float().mean()
```

Which negatives does the loss work on? Write $p\_{ij}$ for the softmax
weight of passage $j$ for question $i$, and $\delta\_{ij}$ for 1 if $i = j$
and 0 otherwise. Differentiating [Eq. 19.3.2](#eq_lm_infonce) with respect to one
cosine gives

$$
\frac{\partial \ell}{\partial c\_{ij}} = \frac{p\_{ij} - \delta\_{ij}}{\tau B}, \qquad p\_{ij} = \frac{\exp(c\_{ij}/\tau)}{\sum\_{k=1}^{B} \exp(c\_{ik}/\tau)},
$$

<p align="right">(19.3.3)</p>

<a id="eq_lm_infonce_grad" name="eq_lm_infonce_grad"></a>

the softmax-minus-target of every cross-entropy, scaled by $1/(\tau B)$. A
step raises $c\_{ii}$ with weight $1 - p\_{ii}$ and lowers each $c\_{ij}$ with
weight $p\_{ij}$; the weights of a row sum to one, so the push on the
negatives adds up to the pull on the positive. The push is far from even:
two negatives whose cosines differ by $\Delta$ receive weights in the ratio
$e^{\Delta/\tau}$. The cell checks the gradient against automatic
differentiation and prints that ratio.

<a id="text-embeddings-infonce-grad" name="text-embeddings-infonce-grad"></a>

```python
%%tab pytorch
gen = torch.Generator().manual_seed(0)
q, d = (F.normalize(torch.randn(32, 16, generator=gen, dtype=torch.float64),
                    dim=-1).requires_grad_() for _ in range(2))
loss, _ = d2l.info_nce_loss(q, d, TAU)
loss.backward()
P = torch.softmax(q @ d.T / TAU, dim=1).detach()
G = (P - torch.eye(len(q), dtype=P.dtype)) / (TAU * len(q))  # dL/dc_ij
err = max((q.grad - G @ d.detach()).abs().max().item(),
          (d.grad - G.T @ q.detach()).abs().max().item())
pull_push = (G.sum(1)).abs().max().item()  # 1 - p_ii = sum_{j != i} p_ij
print(f'largest gradient error {err:.1e}; largest |pull - push| per query '
      f'{pull_push:.1e}')
assert err < 1e-10 and pull_push < 1e-12
print(pd.DataFrame({'score gap': [0.1, 0.3], f'weight ratio at tau={TAU}':
                    np.exp(np.array([0.1, 0.3]) / TAU)}).round(1))
```

Automatic differentiation agrees with the formula to $10^{-16}$. At
$\tau = 0.05$, a negative 0.1 closer to the question than another receives
7.4 times its push, and one 0.3 closer receives 403 times. A low temperature
puts nearly all of its gradient on the few negatives that look most like
the answer, the *hard negatives*. That helps when they are true negatives
and hurts when they are not. The same weights say when a batch stops
teaching: once the right passage takes almost all of the softmax,
$1 - p\_{ii}$ and every $p\_{ij}$ are near zero, and random negatives
contribute almost nothing.

#### Alignment and Uniformity <a id="subsec_lm_emb_align_uniform" name="subsec_lm_emb_align_uniform"></a>

What arrangement of vectors does the loss want? The gradient answers this
for one batch at a time, which is too local to picture. Wang & Isola (2020)
answered it for the whole data by letting the batch grow. This is the
hardest step of the section, and everything we later measure about the
geometry of trained embedders refers back to it. Subtract $\log B$ from the
loss of one question and move the $B$ inside the logarithm:

$$
\ell\_i - \log B = -\frac{c\_{ii}}{\tau} + \log \frac{1}{B} \sum\_{j=1}^{B} e^{c\_{ij}/\tau}.
$$

As $B$ grows, with the passages drawn from the data, the average tends to
$\mathbb{E}\_{\mathbf{d}}\\, e^{\mathbf{q}\_i^\top \mathbf{d}/\tau}$; the
positive is one term of $B$, and its share vanishes. For unit vectors,
$\mathbf{q}^\top \mathbf{d} = 1 - \tfrac{1}{2}\\|\mathbf{q} - \mathbf{d}\\|^2$.
Substituting this in both terms, the constants $-1/\tau$ and $+1/\tau$
cancel, and averaging over questions gives

$$
\lim\_{B \to \infty} \big(\ell - \log B\big) = \frac{1}{2\tau}\\, \mathbb{E}\big[\\|\mathbf{q} - \mathbf{d}^+\\|^2\big] + \mathbb{E}\_{\mathbf{q}} \Big[\log \mathbb{E}\_{\mathbf{d}}\\, e^{-\\|\mathbf{q} - \mathbf{d}\\|^2/(2\tau)}\Big],
$$

<p align="right">(19.3.4)</p>

<a id="eq_lm_align_uniform" name="eq_lm_align_uniform"></a>

where $\mathbf{d}^+$ is the passage of question $\mathbf{q}$. The first term,
the *alignment*, is the mean squared distance within positive pairs. The
second, the *uniformity*, is the logarithm of a Gaussian kernel averaged
over all passages, small when the passages keep their distance from every
question. In the large-batch limit the loss has only these two terms: one
pulls pairs together, the other pushes all vectors apart.

The loss's uniformity term compares questions with passages. To compare
embedders by their passages alone, Wang and Isola measure the same kernel
on two independent passages $\mathbf{z}$ and $\mathbf{z}'$,

$$
\mathcal{U}\_t = \log \mathbb{E}\\, e^{-t\\|\mathbf{z} - \mathbf{z}'\\|^2},
$$

which also falls as the vectors spread out. The loss's own kernel has
$t = 1/(2\tau) = 10$; we use their $t = 2$, so that our numbers compare
with theirs. `align_uniform` computes the alignment and $\mathcal{U}\_2$,
over distinct pairs of passages.

Let us start with the smallest case that shows the tension between the
two terms. Place four unit vectors on a circle, points 1 and 2 forming one
positive pair and points 3 and 4 the other. Each point acts as a question
whose passage is its partner, so the batch has four rows, and each question
also meets itself among the passages, as the passage of its partner. A
square, with the points at 0°, 90°, 180° and 270°, spreads them as far as
possible but puts each point a quarter turn from its partner. Collapsing
all four onto one point aligns them perfectly. A third configuration puts
each pair on one spot and the two spots on opposite sides. Which does
InfoNCE prefer? The four points are the whole data, so this batch computes
the right side of [Eq. 19.3.4](#eq_lm_align_uniform) with no approximation.

<a id="text-embeddings-uniformity" name="text-embeddings-uniformity"></a>

```python
%%tab pytorch
rows = []
for name, deg in {'square': (0, 90, 180, 270),
                  'two coincident pairs': (0, 0, 180, 180),
                  'all coincident': (0, 0, 0, 0)}.items():
    rad = np.radians(deg)
    Z = torch.tensor(np.stack([np.cos(rad), np.sin(rad)], 1))
    align, unif = d2l.align_uniform(Z[[0, 2]], Z[[1, 3]])
    row = dict(configuration=name, alignment=align, uniformity=unif)
    for tau in (0.05, 0.5):  # every point a query; its partner the positive
        loss, _ = d2l.info_nce_loss(Z, Z[[1, 0, 3, 2]], tau)
        row[f'tau {tau}'] = loss.item() - math.log(4)
    rows.append(row)
print('InfoNCE - log 4 in the last two columns, at two temperatures')
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

The square has the best uniformity, $\mathcal{U}\_2 = -4.4$, and the worst
alignment, 2.0, and InfoNCE punishes it hard. Each question finds itself
among the negatives at cosine 1 and its partner at cosine 0. At
$\tau = 0.05$ that is a logit gap of 20, and a loss 18.6 nats above
$\log 4$. The collapse gives perfect alignment and the loss of a blind
guess, $\log 4$. Two coincident pairs on opposite sides win at both
temperatures. Each question then finds two passages at its own spot, its
partner and itself, so the softmax can at best split evenly between them: a
loss of about $\log 2$, which is $\log 2$ below $\log 4$. The temperature
sets how many nats a bad arrangement costs: at $\tau = 0.5$ the square
costs 0.87 nats instead of 18.6.

The collapse is the extreme of anisotropy, and the loss rejects it. More
generally, a shared direction caps how far uniformity can fall, and the
proof takes one line.

**Proposition.** *For unit vectors drawn from one distribution, with
anisotropy $a$ (the mean cosine between two independent draws), the
uniformity $\mathcal{U}\_t$ is at least $-2t(1 - a)$ for every $t \gt  0$.*

**Proof.** The logarithm is concave, so $\log \mathbb{E}\\, e^{X} \geq
\mathbb{E}\\, X$ by Jensen's inequality. Take $X = -t\\|\mathbf{z} -
\mathbf{z}'\\|^2 = -t(2 - 2\mathbf{z}^\top \mathbf{z}')$, whose expectation
is $-2t(1 - a)$. $\blacksquare$

The uniformity $\mathcal{U}\_t$ is never above 0, its worst value, and while
$a$ is near 1 it cannot go far below 0 either. The same argument applies to
the term of [Eq. 19.3.4](#eq_lm_align_uniform), with the mean cosine between
questions and passages in place of $a$. Training that lowers the term
must lower that mean cosine, and since alignment holds each question near
its passage, this means shortening the mean vector: contrastive training
reduces anisotropy because it cannot do its job otherwise. The converse fails, as centering showed; that is what
the alignment term is for.

#### Training on Question-Answer Pairs <a id="subsec_lm_emb_train" name="subsec_lm_emb_train"></a>

The book's questions are what we test on, so we train on pairs from
elsewhere and measure transfer. `train_embedder` minimizes
[Eq. 19.3.2](#eq_lm_infonce) over batches of question-passage pairs with
mean-pooled vectors. Questions get the prefix `query: ` and passages
`passage: `, the convention of the E5 embedders (Wang et al., 2022), which
lets one encoder treat the two sides differently. AdamW with warmup and
linear decay, clipping at norm 1 and bf16 complete the recipe. None of this
is particular to embedders, and the details can be read off the code.

Duplicates are the exception, and they need care. If two pairs in a batch
share a passage, that passage is the positive of one question and a negative
of the other, and the loss pushes the second question away from its own
answer. Such a passage is a *false negative*. `no_duplicate_batches`
prevents them within the training pairs: a pair that would repeat a question
or a passage already in the batch waits for a later batch.

<a id="text-embeddings-train-def" name="text-embeddings-train-def"></a>

```python
%%tab pytorch
#@save
def no_duplicate_batches(queries, passages, batch_size, seed=0,
                         negatives=None):
    """Batches of indices into the pairs (queries[i], passages[i]), in a
    seeded random order, none holding a query text twice or a passage text
    twice (with negatives[i], an extra passage per pair, counted among the
    passages): a duplicate would be a negative of its own query. A pair
    that would repeat a text waits for a later batch."""
    pending = collections.deque(
        np.random.default_rng(seed).permutation(len(queries)).tolist())
    batches = []
    while pending:
        batch, seen, waiting = [], set(), []
        while pending and len(batch) < batch_size:
            i = pending.popleft()
            texts = {('q', queries[i]), ('p', passages[i])}
            if negatives is not None:
                texts.add(('p', negatives[i]))
            if texts & seen:
                waiting.append(i)
            else:
                batch.append(i)
                seen |= texts
        pending.extendleft(reversed(waiting))
        batches.append(batch)
    return batches

#@save
def train_embedder(model, tokenizer, pairs, *, pooling='mean', tau=0.05,
                   batch_size=64, lr=3e-5, steps=None, epochs=1,
                   hard_negs=None, mrl_dims=None, q_prefix='query: ',
                   d_prefix='passage: ', max_len_q=48, max_len_d=160,
                   seed=0):
    """Train an encoder in place on (query, passage) pairs: InfoNCE with
    in-batch negatives at temperature tau, plus hard_negs[i] as one more
    candidate per pair if given; with mrl_dims, the mean of the losses on
    the leading mrl_dims coordinates (Matryoshka). Batches from
    no_duplicate_batches; AdamW (weight decay 0.01 on matrices), linear
    warmup over the first 10% of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU. Returns the loss per step,
    the steps, the training seconds and the peak GPU memory in GiB."""
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    qs, ds = [q for q, _ in pairs], [d for _, d in pairs]
    plan = [b for e in range(epochs) for b in d2l.no_duplicate_batches(
        qs, ds, batch_size, seed + e, hard_negs)]
    steps = steps or len(plan)

    def embed(texts, prefix, max_len):  # pooled, not yet unit length
        ids = tokenizer([prefix + t for t in texts], truncation=True,
                        max_length=max_len)['input_ids']
        T = max(map(len, ids))
        X = torch.tensor([r + [tokenizer.pad_token_id] * (T - len(r))
                          for r in ids], device=device)
        M = torch.tensor([[1] * len(r) + [0] * (T - len(r)) for r in ids],
                         device=device)
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            h = model(input_ids=X, attention_mask=M).last_hidden_state
        return d2l.pool_hidden(h.float(), M, pooling)

    def loss_fn(b):
        q, d = embed([qs[i] for i in b], q_prefix, max_len_q), embed(
            [ds[i] for i in b], d_prefix, max_len_d)
        h = (None if hard_negs is None else
             embed([hard_negs[i] for i in b], d_prefix, max_len_d))
        cut = lambda Z, k: None if Z is None else F.normalize(Z[:, :k], dim=-1)
        dims = mrl_dims or (q.shape[1],)
        return sum(d2l.info_nce_loss(cut(q, k), cut(d, k), tau, cut(h, k))[0]
                   for k in dims) / len(dims)

    model.train()
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    n_warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for s in range(steps):
        loss = loss_fn(plan[s % len(plan)])
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    model.eval()
    return dict(loss=torch.stack(losses).tolist(), steps=steps,
                seconds=time.perf_counter() - t0,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

The pairs come from Natural Questions (Kwiatkowski et al., 2019): questions
that people typed into a search engine, each with a Wikipedia passage that
answers it. We train on 20,000 pairs chosen by one seeded permutation. To
choose the learning rate we hold out 300 later pairs whose question and
passage occur nowhere in training, so that the rate that best memorizes
training passages gains nothing. For each held-out question we rank 5,000
unseen passages and score MRR@10, which here is the reciprocal of the rank
of the question's own passage.

<a id="text-embeddings-nq" name="text-embeddings-nq"></a>

```python
%%tab pytorch
nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
perm = np.random.default_rng(0).permutation(len(nq))
TRAIN_IDX = perm[:N_PAIRS]
PAIRS = list(nq.iloc[TRAIN_IDX][['query', 'answer']].itertuples(
    index=False, name=None))
qtext, ptext = nq['query'].to_numpy(), nq['answer'].to_numpy()
seen_q, seen_p = {q for q, _ in PAIRS}, {d for _, d in PAIRS}
unseen = [i for i in perm[N_PAIRS:]  # rows sharing no text with training
          if qtext[i] not in seen_q and ptext[i] not in seen_p]
HELD = [(qtext[i], ptext[i]) for i in unseen[:N_HELD]]
CANDS = list(dict.fromkeys([d for _, d in HELD] + [  # distinct passages
    ptext[i] for i in unseen[N_HELD:]]))[:N_CAND]
shared = collections.Counter(d for _, d in PAIRS)
print(f'{len(nq):,} pairs, {nq.answer.nunique():,} distinct passages\n'
      f'training on {len(PAIRS):,} pairs with {len(shared):,} distinct '
      f'passages ({sum(n for n in shared.values() if n > 1):,} pairs share '
      f'theirs)\n{len(HELD)} unseen pairs held out for the learning rate, '
      f'ranked among {len(CANDS):,} unseen passages')
```

Of the 20,000 training pairs, 3,236 share their passage with another pair,
the duplicates the sampler keeps apart. The next cell holds helpers for
encoding, ranking, scoring, mining and checkpoints.

<a id="text-embeddings-run-defs" name="text-embeddings-run-defs"></a>

```python
%%tab pytorch
DEV = torch.tensor([CORPUS.split_of(c['doc_id']) == 'dev'
                    for c in CORPUS.chunks])
FULL_INDEX = {c: i for i, c in enumerate(FULL.ids)}

def fresh():
    """The raw encoder in fp32, to train (with bf16 autocast)."""
    return d2l.load_encoder(ENC, dtype=torch.float32)[0]

def encode(model, texts, kind, prefix=''):
    return d2l.embed_texts(model, enc_tok, texts, 'mean', max_len=MAX_LEN[
        kind], prefix=prefix, batch_size=16 if kind == 'chunk' else 64)

def book_rankings(model):
    """The top 10 per dev question over the corpus and over the dev
    documents only, as indices into the full corpus."""
    S = encode(model, QUESTIONS, 'query', PREFIX['query']) @ encode(
        model, CHUNKS, 'chunk', PREFIX['passage']).T
    return {name: [[FULL_INDEX[c] for c in row] for row in top10(S, keep)]
            for name, keep in (('top10', None), ('top10_dev', DEV))}

def stored(run):
    """A stored run's top 10 over this build's corpus, as chunk ids."""
    return [[FULL.ids[i] for i in row]
            for row in run['top10_dev' if SMALL else 'top10']]

def nq_rr(model):
    """Reciprocal rank (0 beyond 10) of each held-out question's passage
    among the unseen candidate passages."""
    S = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query']) @ \
        encode(model, CANDS, 'nq_passage', PREFIX['passage']).T
    gold = [[CANDS.index(d)] for _, d in HELD]
    return d2l.retrieval_metrics(S.topk(10).indices.tolist(), gold, ks=(
        10,))['mrr@10']

def mine(model, depth=50):
    """The distinct training passages and, per training question, the
    depth passages the model ranks highest, its own text left out."""
    texts = sorted({d for _, d in PAIRS})
    where = {t: i for i, t in enumerate(texts)}
    own = torch.tensor([where[d] for _, d in PAIRS])
    Q = encode(model, [q for q, _ in PAIRS], 'nq_query', PREFIX['query'])
    D = encode(model, texts, 'nq_passage', PREFIX['passage'])
    ranks = []
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ D.T
        S[torch.arange(len(S)), own[i:i + 1024]] = -torch.inf
        ranks.append(S.topk(depth).indices)
    return texts, torch.cat(ranks).numpy()

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

BASE = dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
            pooling='mean', prefix=PREFIX)  # how a checkpoint is used

def save_ckpt(model):
    """A writer for the encoder's weights as a zip of bf16 safetensors."""
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'base.json': json.dumps(BASE).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path):
    """The raw encoder with the trained weights of a checkpoint zip."""
    model, _ = d2l.load_encoder(ENC, dtype=DTYPE)
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read('base.json')) == BASE, f'{path}: other base'
        model.load_state_dict(load_safetensors(z.read('model.safetensors')))
    return model.eval()
```

The training run first tries three learning rates, all with seed 3, which
no reported model uses, so that the reported models are not winners of a
selection, and scores them on the held-out pairs. It then trains the chosen
rate with seeds 0, 1 and 2, which shows how much Recall@10 moves from
training noise alone, and saves the seed-0 model.

<a id="text-embeddings-train" name="text-embeddings-train"></a>

```python
%%tab pytorch
if 'emb-train' in RERUN:
    TIC = time.perf_counter()
    OUT = dict(config=CONFIG, qids=[q['qid'] for q in ITEMS], lr_check={},
               runs={})

    def train(lr, seed=0, **kw):
        """A fresh encoder trained on PAIRS, cast to DTYPE (bf16 on a GPU:
        evaluated as the saved weights are), and its training record."""
        model = fresh()
        r = d2l.train_embedder(
            model, enc_tok, PAIRS, tau=TAU, batch_size=B, lr=lr, seed=seed,
            q_prefix=PREFIX['query'], d_prefix=PREFIX['passage'],
            max_len_q=MAX_LEN['nq_query'], max_len_d=MAX_LEN['nq_passage'],
            **kw)
        return model.to(DTYPE), dict(
            lr=lr, seed=seed, seconds=r['seconds'], peak_gib=r['peak_gib'],
            steps=r['steps'], loss=[round(v, 4) for v in r['loss']])

    for lr in LRS:  # (a) the learning rate, on held-out NQ pairs
        model, _ = train(lr, LR_SEED)  # a seed no reported model uses
        OUT['lr_check'][str(lr)] = nq_rr(model).round(4).tolist()
        del model
        d2l.lm_free()
    OUT['lr'] = max(LRS, key=lambda lr: np.mean(OUT['lr_check'][str(lr)]))
    for seed in SEEDS:  # (b) the chosen rate, three seeds: training noise
        model, info = train(OUT['lr'], seed)
        OUT['runs'][f'contrastive seed {seed}'] = info | book_rankings(model)
        if seed == SEEDS[0]:  # kept for mining, and saved
            R2 = model
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt'][1], save_ckpt(R2))
        del model
        d2l.lm_free()
```

#### Hard Negatives and False Negatives <a id="subsec_lm_emb_hardneg" name="subsec_lm_emb_hardneg"></a>

A random passage from Wikipedia is rarely about the subject of a given
question, and by [Eq. 19.3.3](#eq_lm_infonce_grad) such easy negatives receive
almost no gradient. The hard negatives, passages that the current model
ranks high for a question although they are not its passage, are the ones
the gradient works on. Why not supply them on purpose? Finding them by
searching with the model itself is called *mining*. We mine
with the seed-0 model: for each training question it ranks the distinct
training passages, its own left out, and one hard negative is drawn
uniformly from ranks 11 to 50.

Why not from the top? A passage ranked first is often a correct answer that
happens not to be the labeled one, and training against it pushes the
question away from an answer. We measure how often. For 500 training
questions we take one mined passage from each of four rank buckets and ask
Qwen3-Reranker-0.6B whether the passage answers the question. The reranker
is a cross-encoder in the sense of [Section 19.2](#sec_lm_bert): it reads
question and passage together and answers yes or no. A probability of yes
above 0.5 marks a passage as probably relevant. These labels come from a
model, not from people.

<a id="text-embeddings-mine" name="text-embeddings-mine"></a>

```python
%%tab pytorch
if 'emb-train' in RERUN:
    texts, ranks = mine(R2)  # with the seed-0 model
    R2 = None
    d2l.lm_free()
    rng = np.random.default_rng(0)
    lo, hi = HARD_RANKS
    HARD = [texts[ranks[i, rng.integers(lo - 1, hi)]]
            for i in range(len(PAIRS))]
    reranker = d2l.load_hf(RERANKER, d2l.HF_ENCODER_REVISIONS[RERANKER],
                           dtype=DTYPE)
    OUT['audit'] = [  # P(yes) of one mined passage per bucket
        d2l.rerank_yes_no(*reranker, PAIRS[i][0], [
            texts[ranks[i, rng.integers(a - 1, b)]] for a, b in BUCKETS])
        .round(4).tolist()
        for i in rng.choice(len(PAIRS), AUDIT_N, replace=False)]
    del reranker
    d2l.lm_free()
```

Two variants follow at the chosen rate, seed 0. One adds the mined negative
as one more candidate per question, so that every question sees 128
passages. The other, the *Matryoshka* model, trains for vectors that can be
shortened, with a loss defined in [Smaller Vectors](#subsec_lm_emb_compress), and is
saved.

<a id="text-embeddings-train-variants" name="text-embeddings-train-variants"></a>

```python
%%tab pytorch
if 'emb-train' in RERUN:
    for name, kw in (('contrastive + hard negatives', dict(hard_negs=HARD)),
                     ('Matryoshka', dict(mrl_dims=MRL_DIMS))):  # (d), (e)
        model, info = train(OUT['lr'], **kw)
        OUT['runs'][name] = info | book_rankings(model)
        if name == 'Matryoshka':
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt-mrl'][1], save_ckpt(model))
        del model
        d2l.lm_free()
    OUT['minutes'] = (time.perf_counter() - TIC) / 60
    d2l.lm_save_rerun(ARTIFACTS['emb-train'][1], write_json(OUT))
    print(f'regenerated in {OUT["minutes"]:.1f} min; {d2l.lm_peak()}')
```

The next cell reads what the training run recorded: first the
learning-rate check and a summary of each run, then the audit, with
intervals over the held-out and the audited questions.

<a id="text-embeddings-train-read" name="text-embeddings-train-read"></a>

```python
%%tab pytorch
EMB = read_result('emb-train')
assert EMB['qids'] == [q['qid'] for q in ITEMS], 'other dev questions'
best = np.array(EMB['lr_check'][str(EMB['lr'])])
lr_rows = []
for lr, rr in EMB['lr_check'].items():  # intervals over the 300 questions
    rr = np.array(rr)
    b, r = d2l.bootstrap_ci(rr), d2l.paired_bootstrap(best, rr)
    lr_rows.append({'lr': lr, 'MRR@10': b.mean, 'low': b.ci[0],
                    'high': b.ci[1], 'chosen minus this': r.mean,
                    'delta low': r.ci[0], 'delta high': r.ci[1]})
print(pd.DataFrame(lr_rows).round(3).to_string(index=False))
print('chosen lr:', EMB['lr'])
print(pd.DataFrame({name: dict(
    seconds=r['seconds'], peak_gib=r['peak_gib'], steps=r['steps'],
    loss_first_10=np.mean(r['loss'][:10]), loss_last_10=np.mean(r['loss'][
        -10:])) for name, r in EMB['runs'].items()}).T.round(2))
relevant = np.array(EMB['audit']) > 0.5  # (questions, buckets)
rates = [d2l.bootstrap_ci(col.astype(float)) for col in relevant.T]
print(pd.DataFrame({'mined ranks': [f'{a}-{b}' for a, b in BUCKETS],
                    'probably relevant': [b.mean for b in rates],
                    'low': [b.ci[0] for b in rates],
                    'high': [b.ci[1] for b in rates]}).round(3).to_string(
                        index=False))
print('falls from bucket to bucket:', bool(np.all(np.diff(
    relevant.mean(0)) <= 0)))
```

The learning rate $10^{-4}$, the largest we tried, won with MRR@10 of 0.87
on the held-out pairs. $3 \times 10^{-5}$ came within noise of it and
$10^{-5}$ did not, so the optimum is flat at the top of the grid. One epoch,
313 steps, takes about a minute on one RTX 4090. The loss falls from about
3.2 nats over the first ten steps to 0.05 over the last ten. Is the model
memorizing? Memorization cannot explain it: each pair is seen once, and the
held-out pairs, whose texts never occur in training, score 0.87. The model
simply picks the right passage among 64 almost every time, so by the
gradient weights above, random negatives had little left to teach by the
end of the epoch.

The audit shows why the top ranks are left alone. Among mined passages at
ranks 1 to 5, the reranker calls 30% probably relevant: by its judgment
nearly a third of the "negatives" there are answers. The share falls with
every bucket, to 10%, 2% and under 1%, so mining from ranks 11 to 50 keeps
false negatives, by the reranker's labels, to one or two percent.

So far no model has seen a question about the book. Whether the trained
encoder retrieves anything there, and whether the mined negative helps, is
the subject of the next part, where both meet the book's questions beside a
released embedder.

### Trained and Released Embedders on the Book <a id="subsec_lm_emb_llm" name="subsec_lm_emb_llm"></a>

Our encoder has seen 20,000 pairs about Wikipedia, once. Before it meets
the book's questions, let us look at the competition it will face there.

#### Released Embedders <a id="released-embedders" name="released-embedders"></a>

Released embedders are trained on far more, in stages. E5
(Wang et al., 2022) first trains on weak
pairs gathered from the web, such as titles with their articles, then on
smaller labeled sets with mined hard negatives. Qwen3-Embedding
(Zhang et al., 2025) had a larger Qwen3 model write its weak pairs, then
trained on labeled and filtered synthetic pairs with hard negatives, and
finally merged several of its checkpoints. RocketQA (Qu et al., 2021)
introduced the step our audit imitates: a cross-encoder filters the mined
negatives, so that false negatives are dropped rather than pushed away.

Qwen3-Embedding-0.6B starts from a pretrained decoder of the Qwen3 family
and keeps its causal attention. Three conventions follow, and a model used
against any of them loads and runs without complaint. The wrong pooling or
padding reads the state of the wrong token. The wording of the instruction
changes what the query vector encodes, in a direction that has to be
measured.

- **Last-token pooling.** Under causal attention only the last position has
  seen the whole text.
- **Left padding.** Short texts are padded on the left, so the last position
  of every row holds a real token.
- **An instruction on the query side.** A question enters as
  `Instruct: {task}\nQuery:{query}`. Passages are encoded without it, so one
  passage index serves many tasks. The task is free text. The model card's
  default, `Given a web search query, retrieve relevant passages that
  answer the query`, is the one this chapter uses. The wording we first
  wrote for the book, `Given a question about the book, retrieve passages
  that answer it`, is measured against it below.

Last-token pooling is not the only way out of causal attention. Some
recipes remove the causal mask instead and fine-tune the decoder with
attention in both directions, so that every position sees the whole text
(BehnamGhader et al., 2024; Lee et al., 2025);
[Further Reading](#sec_lm_encoders_fr) says what each recipe changes.

#### Comparison on the Book <a id="comparison-on-the-book" name="comparison-on-the-book"></a>

Now all models answer the same 220 questions. How far do 20,000 pairs about
Wikipedia carry toward a book about deep learning? The cell also checks
that the two saved checkpoints reproduce the rankings recorded at training
time.

<a id="text-embeddings-ladder" name="text-embeddings-ladder"></a>

```python
%%tab pytorch
for name, key in (('contrastive seed 0', 'emb-ckpt'),
                  ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    ROWS[name] = (encode(model, QUESTIONS, 'query', PREFIX['query']),
                  encode(model, CHUNKS, 'chunk', PREFIX['passage']))
    del model
    d2l.lm_free()
emb, emb_tok = d2l.load_encoder(EMB_QWEN, dtype=DTYPE,
                                padding_side=QWEN['padding_side'])
X5 = d2l.BookRetriever(FULL, dense=EMB_QWEN).chunk_vectors().float().cpu()[
    [FULL_INDEX[c] for c in CORPUS.ids]]
for name, fmt, task in (
        ('Qwen3-Embedding', '{query}', None),
        ('Qwen3-Embedding + our task', INSTRUCT, OUR_TASK),
        ('Qwen3-Embedding + card task', INSTRUCT, CARD_TASK)):
    ROWS[name] = (d2l.embed_texts(emb, emb_tok, [fmt.format(
        task=task, query=q) for q in QUESTIONS], QWEN['pooling'],
                                  max_len=MAX_LEN['query']), X5)
RANKED |= {name: top10(Q @ X.T) for name, (Q, X) in ROWS.items()}
RANKED |= {name: stored(EMB['runs'][name]) for name in (
    'contrastive seed 1', 'contrastive seed 2',
    'contrastive + hard negatives')}
METRICS |= {name: d2l.retrieval_metrics(r, GOLD, ks=(1, 5, 10))
            for name, r in RANKED.items()}
aniso = {name: f'{d2l.anisotropy(ROWS[name][1][SAMPLE]):.3f}'
         for name in ROWS}  # three decimals: the page's width
print(pd.DataFrame({name: {k: f'{m[k].mean():.3f}' for k in m
                          if k != 'ndcg@10'} | {
    'ndcg@10 [CI]': ci(m['ndcg@10']), 'anisotropy': aniso.get(name, 'n/a')}
                    for name, m in METRICS.items()}).T.to_string())
print('distinct passages at rank 1: ' + ', '.join(f'{n} {top1(n)}' for n in (
    'BM25', 'raw mean', 'contrastive seed 0', 'Qwen3-Embedding')))
for name in ('contrastive seed 0', 'Matryoshka'):  # live against stored
    reg = stored(EMB['runs'][name])
    same = np.mean([a == b for a, b in zip(RANKED[name], reg)])
    agree = np.mean(METRICS[name]['recall@10'] == d2l.retrieval_metrics(
        reg, GOLD, ks=(10,))['recall@10'])
    print(f'live {name} model against its stored ranking:\n  same top 10 '
          f'for {same:.3f} of the questions, same Recall@10 for {agree:.3f}')
    assert SMALL or agree >= 0.98, f'{name}: checkpoint and results differ'
```

Most of the way. Contrastive training turns the encoder into a retriever:
Recall@10 rises from 0.06 to 0.76 for seed 0, the three seeds span 0.73 to
0.78, and anisotropy falls from 0.94 to 0.52, as the proposition says it
must. The first ranks spread out as well: the 220 questions now land on 188
different first passages, against 73 before training. The model still
trails BM25, and by more in the order of its results than in what it finds: its nDCG@10 is about 0.52, BM25's 0.82, with
intervals far apart. The saved checkpoints reproduce the recorded
Recall@10 for at least 99.5% of the questions, although bf16 rounding lets
near-tied passages swap places.

Qwen3-Embedding finds a relevant passage among its first ten for 98% of the
questions or more, in each of the three ways we pose the query. At the first
rank it is no better than BM25: Recall@1 is 0.76 for BM25, against about
0.70 for Qwen3-Embedding without an instruction or with the model card's
task, and 0.67 with ours.

The next cell computes paired differences on the same questions, with
intervals that resample documents, and marks whether each exceeds the range
of the three seeds. A second table compares Qwen3-Embedding with BM25, and
the three forms of the query with each other, on one measure of finding and
two of order.

<a id="text-embeddings-ladder-compare" name="text-embeddings-ladder-compare"></a>

```python
%%tab pytorch
def delta(a, b, metric='recall@10'):
    """Paired difference b - a of a per-question metric, with its interval."""
    r = d2l.paired_bootstrap(METRICS[b][metric], METRICS[a][metric],
                             cluster=CLUSTER)
    return {'from': a, 'to': b, 'delta': r.mean, 'low': r.ci[0],
            'high': r.ci[1]}

seed_r10 = [METRICS[f'contrastive seed {s}']['recall@10'].mean()
            for s in SEEDS]
seed_range = max(seed_r10) - min(seed_r10)
best_raw = max(('raw CLS', 'raw mean', 'raw centered mean'),
               key=lambda n: METRICS[n]['recall@10'].mean())
D = pd.DataFrame([delta(a, b) for a, b in dict.fromkeys((  # no repeats
    ('raw mean', 'BM25'), ('raw mean', 'contrastive seed 0'),
    ('raw centered mean', 'contrastive seed 0'),
    (best_raw, 'contrastive seed 0'),
    ('contrastive seed 0', 'contrastive + hard negatives'),
    ('contrastive seed 0', 'Qwen3-Embedding + card task'),
    ('Qwen3-Embedding', 'Qwen3-Embedding + card task')))])
D['CI excludes 0'] = (D.low > 0) | (D.high < 0)
D['beyond seed range'] = D.delta.abs() > seed_range
print(D.round(3).rename(columns={'CI excludes 0': 'excl. 0',
                                  'beyond seed range': 'beyond seeds'})
      .to_string(index=False))
print(f'Recall@10 of the three seeds: {np.round(seed_r10, 3)}, range '
      f'{seed_range:.3f}; best raw pooling: {best_raw}')
fmt = lambda d: f'{d["delta"]:+.3f} [{d["low"]:+.3f}, {d["high"]:+.3f}]'
print('\npaired differences, to - from, on three measures:')
short = lambda n: (n.replace('Qwen3-Embedding', 'Qwen3')  # the page's width
                   .replace(' + card task', '+card').replace(' + our task',
                                                             '+ours'))
print(pd.DataFrame({f'{short(t)} - {short(f)}': {
    m: fmt(delta(f, t, m)) for m in ('recall@1', 'mrr@10', 'recall@10')}
    for f, t in (('BM25', 'Qwen3-Embedding'),
                 ('BM25', 'Qwen3-Embedding + card task'),
                 ('BM25', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + card task'),
                 ('Qwen3-Embedding + our task',
                  'Qwen3-Embedding + card task'))}).T
      .to_string())
gain = D[(D['from'] == best_raw) & (D['to'] == 'contrastive seed 0')].iloc[0]
assert SMALL or gain.low > 0, 'no gain from contrastive training: a bug'
```

Contrastive training on 20,000 pairs that never mention the book lifts
Recall@10 by 70 points over raw mean pooling, more than fifteen times the
seed range of 4.5 points. This is the result of the section. Nothing in a
pretrained encoder says which passage a question should be near, and a
minute of contrastive training on someone else's questions puts it there.

The released embedder adds about 20 points more, and that gap bundles
several causes. Qwen3-Embedding has a larger backbone, pretrained on far
more text. It saw far more training pairs, many of them written by a
language model. And it may have read this book, which has been on the web
for years. The run cannot separate these causes, and the last one makes the
0.99 optimistic by an amount we cannot measure. ModernBERT's pretraining
text (Warner et al., 2024) may have included the book too,
but the raw encoder's 0.06 shows that such exposure alone retrieves
nothing; the 0.76 measures what generic pairs transfer.

The mined hard negative raised every measure in its one run: Recall@10 by
about 3 points, with an interval that reaches zero, and the other measures
by 3 to 5. That is the direction the gradient weights predict, but one run
against a seed spread of 4.5 points does not establish it. The comparison
has a second weakness. The variant gives each question 128 candidates
instead of 64, so even a clear gain could come from more negatives rather
than harder ones. Settling the question takes several seeds of the variant
and a control with one random extra negative per question; we have not run
them.

Finally, the instruction we first wrote for the book made Qwen3-Embedding
worse. Every measure of order came out lower with it: MRR@10 by about 0.03,
with an interval that excludes zero, Recall@1 by 3 points and nDCG@10 by 2.
Recall@10 moved by $-0.014$, an interval that reaches zero. This runs
against the model card, which reports gains of 1% to 5% from instructions
and recommends writing one for the task at hand. When a measurement
contradicts a technique this well established, the first suspect is our
own setup.

Is the fault in instructions as such, or in ours? The format is the card's,
as the library check below confirms, and the last two rows of the second
table answer the question. The card's own task, a sentence about web search
queries in the same format, is level with no instruction on all three
measures, every interval containing zero, and ahead of our wording by 0.033
in MRR@10, an interval from 0.012 to 0.053. The fault lies in our wording.
A sentence that describes the task well to a human reader pushed relevant
passages down the model's ranking, and only a measurement against no
instruction showed it. The card's task brings no
gain here either; on questions that copy their passages' rare words there
may be little left for an instruction to add.

The rest of the chapter therefore uses the card's task, which the library
stores as `d2l.BOOK_TASK`. We take it because it is the card's default, not
because it came out ahead here: a wording picked on these questions would
carry their noise into every later measurement on them. A wording of one's
own is a parameter like any other, and it has to be chosen on questions
other than those it is evaluated on; Exercise [Choosing an instruction](#ex_lm_emb-instruction)
does this with the training questions.

The second table also settles the comparison with BM25. Without an
instruction, Qwen3-Embedding finds a relevant passage within ten for about
4 points more of the questions than BM25, an interval from 1 to 6 points,
and the two cannot be told apart at the first rank or by MRR@10. With the
card's task the picture is the same: about 3 points more within ten, an
interval from 0.5 to 6 points, and no difference at the first rank that the
intervals resolve. With our first wording, BM25 put a relevant passage
first more often: by 9 points of Recall@1 and by 0.065 in MRR@10, both
intervals excluding zero. On questions that repeat the rare words of their
passages, counting those words remains a strong way to pick the top
passage.

#### Geometry after Training <a id="geometry-after-training" name="geometry-after-training"></a>

Does training change the geometry as [Eq. 19.3.4](#eq_lm_align_uniform) predicts?
We measure alignment on all pairs of a dev question and one of its relevant
passages, and $\mathcal{U}\_2$ on the 2,000 sampled passages. The plot
projects the passage vectors onto the two directions along which they
extend furthest, found by an SVD without subtracting the mean, so that a
shared direction stays visible as a long mean vector (the star).

<a id="text-embeddings-alignment" name="text-embeddings-alignment"></a>

```python
%%tab pytorch
CIDX = {c: j for j, c in enumerate(CORPUS.ids)}
qi, cj = map(list, zip(*[(i, CIDX[c]) for i, g in enumerate(GOLD)
                         for c in sorted(g)]))
print(f'alignment over {len(qi)} (question, relevant chunk) pairs, '
      f'uniformity over {len(SAMPLE):,} chunks')
print(pd.DataFrame({name: dict(zip(('alignment', 'uniformity'), (
    d2l.align_uniform(Q[qi], X[cj], Zu=X[SAMPLE])))) for name, (Q, X) in (
        (n, ROWS[n]) for n in ('raw mean', 'contrastive seed 0',
                               'Qwen3-Embedding + card task'))}).T.round(3))
_, axes = d2l.plt.subplots(1, 2, figsize=(7, 3.6))
circle = np.linspace(0, 2 * np.pi, 200)
for ax, name in zip(axes, ('raw mean', 'contrastive seed 0')):
    Z = ROWS[name][1][SAMPLE].double()
    V = torch.linalg.svd(Z, full_matrices=False).Vh[:2]  # uncentered
    V = V * torch.sign(V @ Z.mean(0))[:, None]  # the mean on the + side
    P, m = (Z @ V.T).numpy(), (Z.mean(0) @ V.T).numpy()
    d2l.plot([P[:, 0], np.cos(circle), [m[0]]],
             [P[:, 1], np.sin(circle), [m[1]]], xlabel=name,
             legend=(['chunks', 'unit circle', 'mean vector']
                     if name == 'raw mean' else None),  # one legend
             fmts=('C0.', 'k-', 'C3*'), axes=ax)
    ax.set_aspect('equal')
```

Training moved pairs apart: the alignment, the mean squared distance within
pairs, grows from 0.19 for raw mean pooling to 0.60. That seems to
contradict the pull of the alignment term, until we compare it with how far
apart passages lie in general. For unit vectors
$\\|\mathbf{z} - \mathbf{z}'\\|^2 = 2 - 2\\,\mathbf{z}^\top \mathbf{z}'$, so
two random passages lie at mean squared distance $2 - 2a$, with $a$ the
anisotropy. The table sets the two distances side by side
([Table: Mean squared distance between a question and its relevant passage…](#tab_lm_emb_distances)).

Mean squared distance between a question and its relevant passage (the alignment) and between two random passages ($2 - 2a$), and their ratio.

<a id="tab_lm_emb_distances" name="tab_lm_emb_distances"></a>

| model | question to its passage | two random passages | ratio |
|---|---|---|---|
| raw mean pooling | 0.19 | $2 - 2 \times 0.940 = 0.12$ | 0.6 |
| contrastive, seed 0 | 0.60 | $2 - 2 \times 0.522 \approx 0.96$ | 1.6 |
| Qwen3-Embedding, card's task | 0.61 | $2 - 2 \times 0.283 \approx 1.43$ | 2.4 |

Before training, a question lies farther from its own passage than two
random passages lie from each other. Training moved everything apart, and
unrelated passages much more than pairs: after training, two random passages
lie 1.6 times as far apart as a question and its passage, and 2.4 times for
Qwen3-Embedding. Retrieval depends on this ratio. The values of
$\mathcal{U}\_2$, $-0.23$, $-1.82$ and $-2.78$, lie just above the bounds
$-4(1 - a)$ of the proposition, $-0.24$, $-1.91$ and $-2.87$: in all three
spaces the shared direction limits the spread. In the plot the raw vectors
form a thin arc around a mean vector of length 0.97, the trained ones a much
wider cap around a mean of length about $\sqrt{0.52} \approx 0.72$. Training
has shortened the mean vector without removing it.

### Smaller Vectors <a id="subsec_lm_emb_compress" name="subsec_lm_emb_compress"></a>

So far each passage vector of Qwen3-Embedding has been 1,024 numbers. In
float32 that is 4 KB per passage (our stored copy uses float16, half that),
and for the book about 22 MB, which no machine notices. An index of $10^8$ web passages would need about 400 GB,
and an exact search reads all of it for every question. How much of the
0.99 survives with fewer bytes? We can keep fewer coordinates, or fewer
bits per coordinate.

#### Truncation and Quantization <a id="truncation-and-quantization" name="truncation-and-quantization"></a>

*Truncation* keeps the first $k$ coordinates and rescales them to unit
length. In a model trained with the plain loss the first coordinates are no
more important than the others. *Matryoshka representation learning*
(Kusupati et al., 2022) makes them so by averaging the loss over prefixes,

$$
\ell\_{\textrm{MRL}} = \frac{1}{|\mathcal{K}|} \sum\_{k \in \mathcal{K}} \ell^{(k)},
$$

with $\ell^{(k)}$ the loss [Eq. 19.3.2](#eq_lm_infonce) on the first $k$
coordinates, renormalized, and $\mathcal{K}$ a set of widths. Each prefix
must then be an embedding on its own, as each doll of a Russian nesting set
is a complete doll. Our Matryoshka model was trained with
$\mathcal{K} = \\{768, 512, 256, 128, 64\\}$. Qwen3-Embedding supports such
prefixes: its model card allows any width from 32 to 1,024 coordinates.

*Quantization* keeps all coordinates at lower precision. The simplest form,
int8, stores each coordinate in one byte, with one scale per coordinate
taken from the largest value in the corpus, a quarter of the float32 bytes.

Binary vectors go further and keep only the sign of each coordinate, one
bit. Two of them are compared by their *Hamming distance*, the number of
differing bits: one XOR and one population count per machine word. Why
should signs preserve similarity? For a random direction $\mathbf{r}$, the
signs of $\mathbf{r}^\top \mathbf{a}$ and $\mathbf{r}^\top \mathbf{b}$
differ with probability $\theta/\pi$, where $\theta$ is the angle between
$\mathbf{a}$ and $\mathbf{b}$ (Charikar, 2002). An embedder's coordinates
are not random directions, so the formula is not exact, but the sign
agreement still falls as the angle grows.

Hamming distance discards magnitude: a coordinate where the query is nearly
0 counts as much as its largest one. *Rescoring* repairs this on the query
side. It takes the top 100 passages by Hamming distance and reorders them by
the dot product of the float query with the passages' signs, so the
passages stay at one bit per coordinate.

<a id="text-embeddings-compress-def" name="text-embeddings-compress-def"></a>

```python
%%tab pytorch
#@save
def truncate_embeddings(Z, dim):
    """The first dim coordinates of each row of Z, rescaled to unit length."""
    return F.normalize(Z[:, :dim], dim=-1)

#@save
def binarize(Z):
    """The signs of Z (N, m) as bits, eight per byte: uint8 (N, m / 8)."""
    return np.packbits(np.asarray(Z) > 0, axis=1)

#@save
def hamming_scores(Qbits, Dbits):
    """The number of equal bits of each packed query and each packed
    document (m minus their Hamming distance): int32 (nq, nd)."""
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8)  # set bits per byte value
    out = np.empty((len(Qbits), len(Dbits)), np.int32)
    for i in range(0, len(Qbits), 16):
        out[i:i + 16] = 8 * Qbits.shape[1] - pop[
            Qbits[i:i + 16, None] ^ Dbits[None]].sum(-1, dtype=np.int32)
    return out
```

The cell measures Recall@10 against bytes per vector for the plain
contrastive model, the Matryoshka model and Qwen3-Embedding. Binary scores
tie often; ties are put in seeded random order rather than in corpus order,
which would favor passages early in the book.

<a id="text-embeddings-compress" name="text-embeddings-compress"></a>

```python
%%tab pytorch
def recall10(S):
    return d2l.retrieval_metrics(top10(S), GOLD, ks=(10,))['recall@10']

MODELS = {'contrastive': 'contrastive seed 0', 'Matryoshka': 'Matryoshka',
          'Qwen3-Embedding': 'Qwen3-Embedding + card task'}
R10, rows = {}, []
gen = torch.Generator().manual_seed(0)  # breaks ties of equal bit counts
for label, name in MODELS.items():
    Q, X = ROWS[name]
    m = X.shape[1]
    for dim in (m, 512, 256, 128, 64, 32, 16):
        R10[label, dim] = recall10(d2l.truncate_embeddings(Q, dim) @
                                   d2l.truncate_embeddings(X, dim).T)
        rows.append((label, f'float32, {dim}', 4 * dim, R10[label, dim]))
    scale = X.abs().max(0).values / 127  # int8: one scale per coordinate
    rows.append((label, f'int8, {m}', m, recall10(
        Q @ (torch.round(X / scale).to(torch.int8).float() * scale).T)))
    Xb = d2l.binarize(X)
    H = torch.from_numpy(d2l.hamming_scores(d2l.binarize(Q), Xb)).float()
    H += 0.5 * torch.rand(H.shape, generator=gen)  # ties in random order
    rows.append((label, f'binary, {m}', m // 8, recall10(H)))
    top = H.topk(100).indices  # rescored: float query, document signs
    signs = torch.from_numpy(np.unpackbits(Xb, axis=1)).float() * 2 - 1
    S = torch.full_like(H, -torch.inf).scatter_(1, top, torch.einsum(
        'qm,qkm->qk', Q, signs[top]))
    R10[label, 'binary + rescoring'] = recall10(S)
    rows.append((label, f'binary + rescoring, {m}', m // 8,
                 R10[label, 'binary + rescoring']))
MEM = pd.DataFrame(rows, columns=['model', 'format', 'bytes', 'recall@10'])
MEM['recall@10'] = MEM['recall@10'].map(np.mean)
MEM['GB per 10^8 vectors'] = MEM['bytes'] * 1e8 / 1e9
print(MEM.round(3).to_string(index=False))
lines = [MEM[(MEM.model == l) & MEM.format.str.startswith('float')]
         for l in MODELS]
points = [MEM[(MEM.model == l) & MEM.format.str.startswith('binary +')]
          for l in MODELS]
labels = list(MODELS) + [f'{l}, binary, rescored' for l in MODELS]
d2l.plot([t.bytes.tolist() for t in lines + points],
         [t['recall@10'].tolist() for t in lines + points],
         'bytes per vector', 'Recall@10', xscale='log', figsize=(5, 3.5),
         legend=labels, fmts=('C0-o', 'C1-s', 'C2-^', 'C0*', 'C1*', 'C2*'))
d2l.plt.gca().legend(labels, loc='upper left', bbox_to_anchor=(1, 1));
```

For Qwen3-Embedding, int8 costs nothing we can see: Recall@10 stays at 0.99
at a quarter of the bytes. Binary vectors keep 0.96, and 0.98 with
rescoring, at 1/32 of the bytes. Truncation costs more: 0.92 at 128 of
1,024 coordinates, 0.88 at 64, and below that recall collapses, to 0.68 at
32 coordinates, the smallest width the model card allows, and 0.36 at 16,
below it. Compare two formats of
the same size. The signs of all 1,024 coordinates fill 128 bytes, and so do
32 coordinates in float32; the first keeps 0.96, the second 0.68. At equal
bytes, many coarse coordinates rank far better than a few precise ones.
That is the fact to remember from this subsection; the formats themselves
are details to look up when needed.

Our two models lose more to truncation. From full width to 128 coordinates
the plain model falls from 0.76 to 0.69 and the Matryoshka model from 0.74
to 0.66; at 32 coordinates both are near 0.4, at 16 near 0.15. Which of the
differences between the two are real? Both are single seeds, so a
difference is read against the seed range of the full-width models as well
as against its interval.

<a id="text-embeddings-compress-compare" name="text-embeddings-compress-compare"></a>

```python
%%tab pytorch
pairs = [(f'Matryoshka - contrastive, {k}', R10['Matryoshka', k],
           R10['contrastive', k]) for k in (128, 64, 32, 16)]
pairs += [(f'{l}: binary + rescoring - float', R10[l, 'binary + rescoring'],
           R10[l, ROWS[n][1].shape[1]]) for l, n in MODELS.items()]
C = pd.DataFrame([dict(comparison=c, delta=r.mean, low=r.ci[0], high=r.ci[1])
                  for c, r in ((c, d2l.paired_bootstrap(a, b, cluster=CLUSTER))
                               for c, a, b in pairs)])
C['CI excludes 0'] = (C.low > 0) | (C.high < 0)
C['beyond seed range'] = [  # a tie is not; one model's two formats: no
    '' if 'binary' in c else d > seed_range + 1e-9  # training noise
    for c, d in zip(C.comparison, C.delta.abs())]
print(C.round(3).to_string(index=False))
print(f'seed range of Recall@10 at full width (a proxy for the training '
      f'noise\n  at smaller widths): {seed_range:.3f}')
```

Binary vectors with rescoring cost Qwen3-Embedding and the Matryoshka model
1 to 2 points, with intervals that reach zero, and the plain model about 4
points, an interval that excludes zero. These are two formats of one set of
trained weights on the same questions, so training noise plays no part, and
the paired interval alone decides. The seed range matters only when two
separately trained models are compared, as next. Even at 128 bytes per passage, Qwen3-Embedding stays far ahead of
our model at full precision.

The Matryoshka model, however, is not ahead at any width. The differences
run from $-0.03$ at 128 coordinates to $+0.02$ at 16, every interval
contains zero, and every difference lies within the seed range. This should
make us suspicious. Kusupati et al. (2022) found the advantage
to grow as the prefix shrinks, and when an accepted method fails to show
its effect, the code is the first suspect. The test is to ask both models
the kind of question they were trained on: the 300 held-out pairs of
Natural Questions, each question searched among the 5,000 passages that no
training batch contained, at the same widths.

<a id="text-embeddings-compress-nq" name="text-embeddings-compress-nq"></a>

```python
%%tab pytorch
# In domain: Recall@10 of the 300 held-out NQ questions among the 5,000
# unseen NQ passages, both checkpoints truncated to the same widths
NQ_GOLD = [[CANDS.index(d)] for _, d in HELD]
NQ_R10 = {}
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query'])
    X = encode(model, CANDS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        S = d2l.truncate_embeddings(Q, k) @ d2l.truncate_embeddings(X, k).T
        NQ_R10[label, k] = d2l.retrieval_metrics(
            S.topk(10).indices.tolist(), NQ_GOLD, ks=(10,))['recall@10']
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):  # questions resampled: one each
    r = d2l.paired_bootstrap(NQ_R10['Matryoshka', k],
                             NQ_R10['contrastive', k])
    rows.append({'width': k, 'contrastive': NQ_R10['contrastive', k].mean(),
                 'Matryoshka': NQ_R10['Matryoshka', k].mean(),
                 'delta': r.mean, 'low': r.ci[0], 'high': r.ci[1]})
NQ_C = pd.DataFrame(rows)
NQ_C['CI excludes 0'] = (NQ_C.low > 0) | (NQ_C.high < 0)
print(f'NQ, {len(HELD)} held-out questions among {len(CANDS):,} passages: '
      'Recall@10')
print(NQ_C.round(3).to_string(index=False))
```

There the loss does what its paper reports. Down to 64 coordinates the two
models are level. At 32 coordinates the Matryoshka model keeps a Recall@10
of 0.83 against 0.76, and at 16 it keeps 0.62 against 0.51: gains of about
8 and 11 points, with intervals that exclude zero, below even the shortest
prefix it was trained on. The code is not at fault. On the book the same
comparison gave $-0.01$ and $+0.02$, with intervals that exclude gains of
that size. The loss works on the distribution it was trained on, and on
this book its advantage did not carry over.

Why not? The two settings differ in several ways, and the easiest to test
is length. Training cut every Natural Questions passage to 160 tokens,
while the book's passages, cut at 512 tokens of the Qwen3 tokenizer, are
encoded whole. Perhaps a short prefix never learned to summarize a long
text. The next cell cuts the book's passages to their first 160 tokens and
compares the two checkpoints again.

<a id="text-embeddings-compress-160" name="text-embeddings-compress-160"></a>

```python
%%tab pytorch
R160 = {}  # the book's questions; its passages cut to 160 tokens
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, QUESTIONS, 'query', PREFIX['query'])
    X = encode(model, CHUNKS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        R160[label, k] = recall10(d2l.truncate_embeddings(Q, k) @
                                  d2l.truncate_embeddings(X, k).T)
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):
    r = d2l.paired_bootstrap(R160['Matryoshka', k], R160['contrastive', k],
                             cluster=CLUSTER)
    rows.append({'width': k, 'contrastive': R160['contrastive', k].mean(),
                 'Matryoshka': R160['Matryoshka', k].mean(), 'delta': r.mean,
                 'low': r.ci[0], 'high': r.ci[1]})
C160 = pd.DataFrame(rows)
C160['CI excludes 0'] = (C160.low > 0) | (C160.high < 0)
print(f'the book, passages cut to {MAX_LEN["nq_passage"]} tokens: Recall@10')
print(C160.round(3).to_string(index=False))
```

The cut reaches 4,824 of the 5,324 passages and costs both models recall
at full width, since some answers lie past the first 160 tokens. The gap we
were looking for does not appear. At 32 and 16 coordinates the Matryoshka
model is ahead by about 2 points, with intervals that contain zero and stop
short of the 8 and 11 points it gained on Natural Questions. Length is ruled
out. What remains is the material itself: questions about deep learning
that share rare words with their passages, against the general-knowledge
questions of Natural Questions. Which part of that difference matters we do
not know; Exercise [Why Matryoshka training did not carry over](#ex_lm_emb-matryoshka) proposes the next test.

In practice, then: down to 64 of its 768 coordinates, a plain contrastive
model truncates as well as a Matryoshka one in both settings. Below that, Matryoshka training is what keeps recall
on data like its training data, and whether it helps on other data has to
be measured on one's own questions.

### Using a Released Embedder <a id="subsec_lm_emb_practice" name="subsec_lm_emb_practice"></a>

#### A Library Check <a id="a-library-check" name="a-library-check"></a>

In practice a released embedder is loaded through a library such as
sentence-transformers, which reads its pooling, normalization and prompts
from files in its repository; the padding side we pass ourselves, as the
model card asks. Does it do what we
derived? The cell checks the repository's query prompt and pooling, encodes
16 passages and 4 questions both ways, and compares the library's
contrastive loss, `MultipleNegativesRankingLoss` at scale $1/\tau$, with
`info_nce_loss`.

<a id="text-embeddings-production" name="text-embeddings-production"></a>

```python
%%tab pytorch
st = SentenceTransformer(
    EMB_QWEN, revision=d2l.HF_ENCODER_REVISIONS[EMB_QWEN],
    device='cuda' if GPU else 'cpu', model_kwargs={'dtype': DTYPE},
    processor_kwargs={'padding_side': QWEN['padding_side']})
assert st.prompts['query'] == INSTRUCT.format(task=CARD_TASK, query='')
assert st[1].pooling_mode == 'lasttoken' and QWEN['pooling'] == 'last'
prompt = INSTRUCT.format(task=d2l.BOOK_TASK, query='')
ours = torch.cat([d2l.embed_texts(emb, emb_tok, CHUNKS[:16], QWEN['pooling'],
                                  max_len=MAX_LEN['chunk']),
                  d2l.embed_texts(emb, emb_tok, [prompt + q for q in
                                                 QUESTIONS[:4]],
                                  QWEN['pooling'])])
theirs = torch.cat([st.encode(texts, prompt=p, normalize_embeddings=True,
                              convert_to_tensor=True).float().cpu()
                    for texts, p in ((CHUNKS[:16], ''),
                                     (QUESTIONS[:4], prompt))])
cos = (ours * theirs).sum(-1).min().item()
q16, d16 = ROWS['Qwen3-Embedding + card task'][0][:16], X5[[
    CIDX[min(g)] for g in GOLD[:16]]]
gap = abs(MultipleNegativesRankingLoss(st, scale=1 / TAU)
          .compute_loss_from_embeddings([q16, d16], None).item()
          - d2l.info_nce_loss(q16, d16, TAU)[0].item())
print(f'smallest cosine, sentence-transformers against embed_texts: '
      f'{cos:.4f}; |MNRL - InfoNCE| = {gap:.1e}')
assert cos >= (0.99 if GPU else 0.999) and gap < 1e-5
del st, emb
d2l.lm_free()
```

The two encodings agree to a cosine of at least 0.998, the difference bf16
arithmetic leaves, and the library's loss equals [Eq. 19.3.2](#eq_lm_infonce) to
$7 \times 10^{-6}$. The library reads the conventions from the repository,
and the method underneath is the one derived above. What the library cannot
check is whether the task written into the instruction suits the model;
that, as we saw, has to be measured.

#### Choosing an Embedder <a id="choosing-an-embedder" name="choosing-an-embedder"></a>

Released embedders are ranked on MTEB, the Massive Text Embedding Benchmark
(Muennighoff et al., 2023), which averages scores over many tasks and
languages. An average over tasks says little about one domain: a model can
rise by clustering news well, and the training data of some models overlaps
the benchmark's. The reliable way to choose is the one this section
followed: a few hundred questions about your own documents, a word-counting
floor, and paired differences with intervals that resample documents. If
you can, have the questions written by people who have not just read the
answer; otherwise, as here, the floor comes out high. On the book this
procedure does not crown a single winner. The released embedder finds
slightly more answers, and BM25 puts the answer first at least as often. The
case for the embedder rests on questions phrased in other words than their
passages, which this set hardly contains. So we keep both: a released
embedder, in int8 or as binary vectors with rescoring when memory is short,
with BM25 beside it. Training on pairs from the domain is the next step
only when such a set shows a gap, and then the training questions must come
from other documents than the evaluation questions.

Contrastive training makes vectors that a scan can compare. It does not make
the scan cheap, and a question that turns on an exact identifier can still
be missed by every vector of this section. [Section 19.4](#sec_lm_retrieval) builds
the index that serves these vectors and the word index that catches what
they miss.

### Summary <a id="summary-3" name="summary-3"></a>

Search needs one vector per text, and averaging the token vectors of a
pretrained encoder does not supply a useful one. On the book's questions
the average found a relevant passage among the first ten for 6% of them,
where counting words found one for 96%. The averaged vectors share one
direction, but removing it does not help, because pretraining never asked a
question to lie near its answer. Contrastive training asks exactly that, by
making each question pick its passage out of a batch; in the large-batch
limit the loss pulls pairs together and pushes all vectors apart, which
forces the shared direction to shrink. A minute of such training on generic
pairs lifted Recall@10 by 70 points, and a released embedder went further
and kept nearly all of its recall at one bit per coordinate. Mined
negatives must come from below the top ranks, where a reranker judged
nearly a third of them to be answers. Every other choice, from the wording
of an instruction to the width of a vector, had to be measured on our own
questions. The instruction we first wrote lowered the first ranks, while the
model card's own wording cost nothing and is the one the chapter uses.
Matryoshka training kept its advantage on its own data but not on the book.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. <a id="ex_lm_emb-certified" name="ex_lm_emb-certified"></a>**The certified information.** A model trained with batches of 256
   pairs reports an InfoNCE loss of 0.1 nats.
    1. How much mutual information between question and passage does this
       loss certify, and what is the most any loss could certify at this
       batch size?
    1. Our training ended at about 0.05 nats with batches of 64. What do the
       two certificates say about which model is better, and why can a loss
       near 0 not rank models trained with different batch sizes?

1. <a id="ex_lm_emb-uniformity" name="ex_lm_emb-uniformity"></a>**Uniformity from the denominator.** Derive [Eq. 19.3.4](#eq_lm_align_uniform)
   with care.
    1. For a finite batch whose negatives are drawn independently from the
       passages, show that the expectation over batches of
       $\log \frac{1}{B - 1}\sum\_{j \neq i} e^{c\_{ij}/\tau}$ is at most
       $\log \mathbb{E}\_{\mathbf{d}}\\, e^{\mathbf{q}\_i^\top \mathbf{d}/\tau}$.
       Which way does the positive's own term push the finite-batch value?
       Does a small batch overstate or understate the uniformity term?
    1. Show that the uniformity of [Eq. 19.3.4](#eq_lm_align_uniform), with the
       logarithm inside the expectation over questions, is at most the
       version with the logarithm outside, at the same kernel width, when
       both expectations run over independent draws (a point may be drawn
       twice).
    1. Evaluate both versions at $t = 1/(2\tau)$ for the three four-point
       configurations of [Alignment and Uniformity](#subsec_lm_emb_align_uniform), and check
       the two InfoNCE columns of the table. Explain why `align_uniform`, which
       averages over distinct pairs only, gives a value no higher than
       either for these configurations, in which every point sees the same
       distances. Construct a set of points for which it is higher than the
       version with the logarithm inside.

1. <a id="ex_lm_emb-temperature" name="ex_lm_emb-temperature"></a>[code] **Temperature.** ● Train the contrastive model at
   $\tau \in \\{0.02, 0.05, 0.1, 0.2\\}$ with $B = 64$ and the chosen learning
   rate, with seeds 0, 1 and 2 each, and report Recall@10 on the dev
   questions with paired, document-clustered intervals against
   $\tau = 0.05$.
    1. Describe the shape of Recall@10 against $\tau$, and explain it
       with the weight ratio $e^{\Delta/\tau}$ of the negatives
       ([Eq. 19.3.3](#eq_lm_infonce_grad)). What does a very low temperature do to
       the gradient of a false negative?
    1. Which differences exceed the seed range?

1. <a id="ex_lm_emb-padding" name="ex_lm_emb-padding"></a>[code] **Last-token pooling and padding.** Encode three questions of
   different lengths with Qwen3-Embedding, padded on the right.
    1. Take the hidden state at the last position of each row, as code that
       ignores the mask would, and show that for the two shorter questions
       it is the state of a padding token. Compare with
       `d2l.pool_hidden(..., 'last')`.
    1. Encode all dev questions this way and report the change in
       Recall@10 against the correct pooling, with its interval.
    1. Qwen3's padding token is the same `<|endoftext|>` that the tokenizer
       appends to every text. Why does the state at a padding position still
       differ from the state at the real end of the text, and why might the
       damage be smaller than you expected?

1. <a id="ex_lm_emb-instruction" name="ex_lm_emb-instruction"></a>[code] **Choosing an instruction.** ● The instruction we first wrote
   lowered Qwen3-Embedding's order measures on the dev questions, and the
   model card's default task left them level with no instruction.
    1. Take 200 answerable questions from `d2l.book_qa('train')` and search
       the whole book for each. Compare MRR@10 without an instruction, with
       our first task (`OUR_TASK` of the setup cell), with the model
       card's default task (`CARD_TASK`, the chapter's `d2l.BOOK_TASK`)
       and with two wordings of your own,
       using paired, document-clustered intervals.
    1. Choose the best wording on these training questions alone, then
       evaluate it once on the dev questions. Does its advantage survive?
       Why would a wording chosen on the dev questions overstate it?

1. <a id="ex_lm_emb-symmetric" name="ex_lm_emb-symmetric"></a>**The symmetric loss.** The symmetric variant of
   [Eq. 19.3.2](#eq_lm_infonce) averages the loss of questions choosing among
   passages and of passages choosing among questions.
    1. Derive $\partial \ell / \partial c\_{ij}$ for the symmetric loss.
    1. Let passage $j$ answer question $i$ as well as $\mathbf{d}\_i$ does,
       so that $c\_{ij} = c\_{ii}$. With what weight is $c\_{ij}$ pushed down,
       in each direction, and how does that weight change as $\tau$ falls?

1. <a id="ex_lm_emb-matryoshka" name="ex_lm_emb-matryoshka"></a>[code] **Why Matryoshka training did not carry over.** On held-out
   Natural Questions pairs the Matryoshka model kept about 8 and 11 points
   more Recall@10 than the truncated plain model at 32 and 16 coordinates;
   on the book it kept none, even with the book's passages cut to the 160
   tokens of training.
    1. The questions differ: the book's share rare words with their
       passages. Propose a measurement on the stored checkpoints that tests
       whether this explains the missing gain, and run it. The rewritten
       questions of Exercise [Questions in other words](#ex_lm_emb-other-words) are one
       starting point.
    1. Cutting the passages to 160 tokens cost both models recall at full
       width. Find the dev questions that lose their relevant passage to
       the cut, and check whether the gold span of each lies past the first
       160 tokens of that passage.
    1. Add 32 and 16 to the training prefixes $\mathcal{K}$ and train again.
       What changes on Natural Questions at those widths, and on the book?

1. <a id="ex_lm_emb-adapt" name="ex_lm_emb-adapt"></a>[extended] **Adapting to the book.** ●● Fine-tune the seed-0 contrastive
   model on pairs of a question from `d2l.book_qa('train')` and one of its
   relevant passages, with hard negatives mined only from passages of
   `train` documents.
    1. Report the gain in Recall@10 on the dev questions with a paired,
       document-clustered interval, against the seed range of three
       fine-tuning runs.
    1. Explain what would leak into the dev score if the negatives were
       mined from all passages of the book, and measure whether it does.
    1. Does the adapted model close the gap to Qwen3-Embedding?

1. <a id="ex_lm_emb-other-words" name="ex_lm_emb-other-words"></a>[code] **Questions in other words.** Our questions borrow the rare words
   of their passages. Rewrite 40 dev questions so that they ask the same
   thing in other words, replacing every identifier and technical term that
   also occurs in the relevant passage by a description, by hand or with
   the local generator of [Section 19.5](#sec_lm_rag).
    1. Compare BM25 and Qwen3-Embedding on the original and the rewritten
       questions by Recall@10 and Recall@1, with paired, document-clustered
       intervals. How much of BM25's 0.96 survives, and does its standing
       at the first rank?
    1. Which kinds of question lose most, and which method suffers more?

1. <a id="ex_lm_emb-audit-labels" name="ex_lm_emb-audit-labels"></a>[code] **Checking the reranker's labels.** The audit's labels come from
   Qwen3-Reranker-0.6B, not from people. Mine again with the stored seed-0
   checkpoint, draw 30 training questions, and take one passage from ranks
   1 to 5 for each.
    1. Label each passage by hand, relevant or not, before looking at the
       reranker's probability of yes. Report your agreement with its label
       (probability above 0.5), with an interval.
    1. Which kinds of passage does the reranker call answers that you would
       not, or the reverse? How would your labels change the choice of
       ranks 11 to 50?

## Sparse, Dense and Approximate Retrieval <a id="sec_lm_retrieval" name="sec_lm_retrieval"></a>

At the end of [Section 19.3](#sec_lm_text_embeddings) we had an embedder that puts
a passage answering almost any question about this book among the ten
nearest. We found those passages in the simplest way there is, by comparing
the question's vector with every passage's vector: for one book, a single
matrix product. Two doubts remain. Would the same product serve a library,
where every question reads every stored vector? And what about a question
that names a function, such as `load_array`? A vector records what a
passage is about, and it may prefer one that merely discusses the subject.

Search engines met both problems long before neural networks. For exact
words they built the word index, which lists for every word the passages
that contain it, and ranked those passages by BM25, a rule from the
mid-1990s that is still the default of the Lucene search library. For size
they gave up exactness: an *approximate nearest-neighbor* index looks at a
small fraction of the vectors and accepts that it sometimes misses the
nearest one. We have met BM25 already, as the floor of
[Section 19.3](#sec_lm_text_embeddings) that found 96% of the questions; this
section opens it up.

Both old answers still hold. A word index and a vector index fail on
different questions, so a good retriever keeps both, merges their rankings
and lets a slower model reorder the top few. For a large collection, an
approximate index gives up a little recall for a great deal of speed and
memory. We build each piece and end with the retriever that the rest of
this part calls.

Four setup cells come first, and a first reading can skip them. They pin
the chapter's embedder, Qwen3-Embedding-0.6B, and Qwen3-Reranker-0.6B,
which reads a question and a passage together. Results that take minutes to
compute are stored with their settings; setting `D2L_RERUN` regenerates
them.

<a id="retrieval-imports" name="retrieval-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="retrieval-extras" name="retrieval-extras"></a>

```python
%%tab pytorch
import bm25s
import collections
import faiss
import hashlib
import json
import os
import pandas as pd
import platform
import pytrec_eval
import re
import time
import transformers
import warnings
```

<a id="retrieval-config" name="retrieval-config"></a>

```python
%%tab pytorch
EMB, RERANKER = d2l.DEFAULT_EMBEDDER, 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer questions embedded and reranked live
DTYPE, DEVICE = (torch.bfloat16, 'cuda') if GPU else (torch.float32, 'cpu')
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'ret-stress-emb': ('lm-enc-r3-stress-emb-v1', 'lm-enc-r3-stress-emb.npz'),
    'ret-rerank': ('lm-enc-ret-rerank-v2', 'lm-enc-ret-rerank.json'),
    'ret-ann': ('lm-enc-ann-v1', 'lm-enc-ann.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN & {'ret-stress-emb', 'ret-rerank'}, \
    'encoding and reranking for a regeneration need a GPU'
K_RRF, DEPTH = 60, 100  # fusion constant; candidates kept per retriever
RR_DEPTHS, RR_MAX_LEN, RR_BATCH = (20, 100), 1024, 32  # reranked prefixes
RR_LIVE = None if GPU else 8  # dev questions reranked live (None: all)
N_TUNE_DENSE = None if GPU else 1_000  # train questions embedded for fusion
BM25_GRID = dict(k1=(0.9, 1.2, 1.5, 2.0), b=(0.4, 0.75, 0.9),
                 split_identifiers=(True, False))
LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # dense weight
STRESS_N = None  # all; 20_000 is the reduced path for small machines
N_NQ_QUERIES, N_WARM, BUILD_THREADS = 1_000, 100, 8
NLIST = 1024 if STRESS_N is None else 128  # IVF cells: about sqrt(16 N)
NPROBES = (1, 2, 4, 8, 16, 32, 64)
PQ_MS, PQ_SEEDS = (64, 32), (0, 1, 2)  # sub-vectors; k-means seeds
HNSW_M, EF_CONSTRUCTION, EF_SEARCHES = 32, 200, (16, 32, 64, 128, 256)
QUERY = d2l._EMBEDDERS[EMB]  # pooling, padding side, query format
NQ_TASK = ('Given a web search query, retrieve relevant passages that '
           'answer the query')  # the model card's task for web questions
REV = {m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}
faiss.omp_set_num_threads(BUILD_THREADS)  # builds; timed searches use one
CONFIG = {  # what each result is made with; reading it checks this
    'ret-stress-emb': dict(model=EMB, revision=REV[EMB],
                           corpus=d2l.R3_VERSION, nq_skip=20_000,
                           n_queries=N_NQ_QUERIES, task=NQ_TASK, max_len=512),
    'ret-rerank': dict(model=RERANKER, revision=REV[RERANKER], embedder=EMB,
                       embedder_revision=REV[EMB], corpus=d2l.R3_VERSION,
                       bm25=d2l.BookRetriever.BM25_PARAMS, k_rrf=K_RRF,
                       depths=RR_DEPTHS, max_len=RR_MAX_LEN, batch=RR_BATCH,
                       instruction=d2l.BOOK_TASK, view='dense'),
    'ret-ann': dict(stress=ARTIFACTS['ret-stress-emb'][0], n=STRESS_N,
                    nlist=NLIST, nprobes=NPROBES, pq_ms=PQ_MS, seeds=PQ_SEEDS,
                    hnsw=(HNSW_M, EF_CONSTRUCTION), ef=EF_SEARCHES,
                    queries=N_NQ_QUERIES, threads=BUILD_THREADS)}
# The chunk vectors (ret-stress-emb, ret-rerank) and the dev questions
# (ret-rerank) these results depend on are added as sha1s once loaded.

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name, strict=True):
    """The results of name, checked against this notebook's settings; with
    strict=False, None when they were made with other settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    if result['config'] == json.loads(json.dumps(CONFIG[name])):
        return result
    assert not strict, f'{name} was made with other settings: D2L_RERUN={name}'
    return None

def write_result(name, **fields):
    """Write a regenerated result with its settings and machine."""
    def write(path):
        with open(path, 'w') as f:
            json.dump(dict(config=CONFIG[name], machine=machine(), **fields),
                      f)
    d2l.lm_save_rerun(ARTIFACTS[name][1], write)

def machine():
    """CPU, cores, load, threads and GPU: the timings depend on them."""
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next(l.split(':', 1)[1].strip() for l in f
                       if l.startswith('model name'))
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    gpu = 'none'
    if GPU:
        free, total = torch.cuda.mem_get_info()
        gpu = (f'{torch.cuda.get_device_name()}, {(total - free) / 2**30:.1f}'
               f' of {total / 2**30:.0f} GiB in use')
    return dict(cpu=cpu, cores=os.cpu_count(), load=os.getloadavg()[0],
                torch_threads=torch.get_num_threads(),
                faiss_threads=faiss.omp_get_max_threads(), gpu=gpu)

print(pd.DataFrame({'model': [EMB, RERANKER], 'revision': [
    REV[m][:12] for m in (EMB, RERANKER)]}, index=['embedder', 'reranker']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')

def show_machine(m, threads=True):
    """Print machine() in two lines; threads: the counts set now."""
    print(f'{m["cpu"]}, {m["cores"]} cores, load {m["load"]:.1f}' + (
        f'; threads: torch {m["torch_threads"]}, Faiss {m["faiss_threads"]}'
        if threads else '') + f'\nGPU: {m["gpu"]}')

show_machine(machine(), threads=False)  # the counts are set where they run
print(f'threads: {BUILD_THREADS} for each Faiss build, one for each timed '
      'search')

def signflip_p(d, cluster, n=10_000):
    """Two-sided sign-flip p-value of the mean of the per-document mean
    differences: each document's mean keeps or flips its sign at random."""
    m = np.array([d[cluster == c].mean() for c in np.unique(cluster)])
    flips = np.random.default_rng(0).choice([-1.0, 1.0], (n, len(m)))
    return np.mean(np.abs(flips @ m) >= abs(m.sum()) - 1e-12)

def boot(a, b=None, cluster=None):
    """Mean of per-question scores a (or of a - b, paired) with its 95%
    interval, documents resampled. Marked *: fewer than 100 questions or
    30 documents; with fewer than 30 documents, questions are resampled (an
    interval that ignores the documents' correlation: likely too narrow),
    and a paired difference gets a document-level sign-flip p. cluster:
    each question's document, by default that of the dev questions."""
    cluster = CLUSTER if cluster is None else cluster
    by_doc = len(set(cluster)) >= 30
    with warnings.catch_warnings():  # few items: the * and the note say so
        warnings.simplefilter('ignore')
        r = (d2l.bootstrap_ci(a, cluster=cluster if by_doc else None)
             if b is None else d2l.paired_bootstrap(
                 a, b, cluster=cluster if by_doc else None))
    f = '.3f' if b is None else '+.3f'
    out = f'{r.mean:{f}} [{r.ci[0]:{f}}, {r.ci[1]:{f}}]'
    if by_doc and len(a) >= 100:
        return out
    if by_doc or b is None:
        return out + '*'
    p = signflip_p(np.asarray(a, float) - np.asarray(b, float), cluster)
    return out + f'* (sign-flip p {p:.3f}, {len(set(cluster))} documents)'
```

<a id="retrieval-data-hub" name="retrieval-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-r3-v1'] = (  # book commit 098bf463, corpus r3.1
    d2l.LM_DATA_URL + 'lm-book-r3-v1.zip',
    '0b7f11e044a4838139ac02dffb6e2d7eb32b48b8')
d2l.DATA_HUB['lm-enc-r3-emb-qwen3emb06b-sec512-v1'] = (  # float16, dense view
    d2l.LM_DATA_URL + 'lm-enc-r3-emb-qwen3emb06b-sec512-v1.npy',
    '5bf63b97609399841b4fcd925734b98327634b91')
d2l.DATA_HUB['lm-enc-r3-stress-emb-v1'] = (  # D2L_RERUN=ret-stress-emb
    d2l.LM_DATA_URL + 'lm-enc-r3-stress-emb-v1.npz',
    'f9fbf41eba47b50a034ee5d7f0a6fa33f28c26a1')
d2l.DATA_HUB['lm-enc-ret-rerank-v1'] = (  # D2L_RERUN=ret-rerank
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v1.json',
    '93299ee93a052d3e21f4ed49d8b259400382dc81')
d2l.DATA_HUB['lm-enc-ret-rerank-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v2.json',
    '4ff13c3c0493e15313feda407b0dc20680539014')
d2l.DATA_HUB['lm-enc-ann-v1'] = (  # D2L_RERUN=ret-ann, AMD EPYC 7502
    d2l.LM_DATA_URL + 'lm-enc-ann-v1.json',
    'aadf07c143fa936ca556c105644c35052c30bf18')
```

Before building anything, we run BM25 alone and the embedder alone on the
220 answerable dev questions of the book's question set, and ask whether a
passage that answers the question is among the first ten.
`d2l.BookRetriever`, the retriever this section ends with, is already in
the library and supplies both; `d2l.book_qa` loads the questions and
`d2l.gold_chunk_ids` marks the chunks that answer each
([Section 19.5](#sec_lm_rag) shows both). Counted over all questions, the two
retrievers come out close. Do they succeed on the same questions?

<a id="retrieval-opening" name="retrieval-opening"></a>

```python
%%tab pytorch
RET = d2l.BookRetriever()  # BM25 and the embedder over the book corpus
FULL = RET.corpus
DEV = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in DEV]
GOLD = [d2l.gold_chunk_ids(q, FULL) for q in DEV]
CLUSTER = np.array([q['gold_spans'][0]['doc_id'] for q in DEV])
IDENT = np.array(['identifier' in q['flags'] for q in DEV])

HITS = {m: RET.search_batch(QUESTIONS, k=10, mode=m)
        for m in ('bm25', 'dense')}
FOUND = {m: d2l.retrieval_metrics([[h.chunk_id for h in hits] for hits in H],
                                  GOLD, ks=(10,))['recall@10']
         for m, H in HITS.items()}
RET.release()  # the query encoder leaves the GPU; the chunk vectors stay
print(f'{len(DEV)} dev questions; Recall@10: BM25 {boot(FOUND["bm25"])}, '
      f'dense {boot(FOUND["dense"])}')
print(f'found by exactly one: '
      f'{boot((FOUND["bm25"] != FOUND["dense"]).astype(float))}; BM25 alone '
      f'{(FOUND["bm25"] > FOUND["dense"]).sum():.0f}, dense alone '
      f'{(FOUND["dense"] > FOUND["bm25"]).sum():.0f}')
for win, lose in (('bm25', 'dense'), ('dense', 'bm25')):
    i = next(i for i in range(len(DEV))
             if FOUND[win][i] > FOUND[lose][i])  # the first one
    d2l.print_wrapped(f'\nfound by {win} alone ({DEV[i]["qid"]}'
                      f'{", identifier" if IDENT[i] else ""}): '
                      f'{QUESTIONS[i]}', width=96)
    for m in ('bm25', 'dense'):
        rank = next((h.rank for h in HITS[m][i] if h.chunk_id in GOLD[i]),
                    None)
        print(f'  {m}: first relevant chunk at rank {rank or "> 10"}')
```

They do not. The embedder succeeds on 0.99 of the questions and BM25 on
0.96, a gap of about 3 points, yet on 11 of the 220, 5%, exactly one of the
two succeeds: BM25 alone on 2, the embedder alone on 9. The cell prints the
first question of each kind.

The first is the case that worried us above: a question that names a
function. It asks what the attention chapter's `softmax_weights` returns
after multiplying the scores by `scale`, and BM25, which matches the rare
name, ranks the passage that holds the function first. The embedder reads
the question as being about attention scores and their scale, which it is,
and fills its first ten places with passages on that subject, two of them
from the very subsection that holds the function; the chunk with the code
itself is not among them. The second question asks how accuracy is
"computed" where its passage says "calculated based on correctness ... for
all the pixels", a paraphrase that the embedder sees through, ranking the
passage first, and a word count does not. One retriever matches words and
the other matches topics, and each is fooled where the other is not.

### The Book as a Corpus <a id="subsec_lm_book_corpus" name="subsec_lm_book_corpus"></a>

Every retrieval number in this chapter is measured on one collection. Most
details of how it was built can be forgotten; two cannot, which part of the
book it leaves out and how it splits the documents.

#### Contents and Cleaning <a id="contents-and-cleaning" name="contents-and-cleaning"></a>

The corpus is this book at one commit of its sources. The Language Models
part is excluded: its notebooks hold the questions, answers and results of
experiments on this corpus, and a retriever that could read them would answer
a question by retrieving the question. The Attic, two older natural-language
chapters that this part replaces, and the front matter are left out too. Each
source file becomes one document under these cleaning rules:

- only the PyTorch code of each multi-framework cell is kept, so code does not
  appear several times;
- slide decks, exercises and cells of little more than imports are cut;
- cross-references become the titles they point to, and citations are
  removed, so a chunk reads as text;
- mathematics stays in the text, but is removed from the copy that the word
  index reads.

Library functions, not shown, apply these rules and cut each document into
the *chunks* that the retrievers rank. The split into training, dev and
test questions is made by document, by a hash of its name within each
chapter, so no training question was drafted from a dev or test document.

<a id="retrieval-book-corpus-def" name="retrieval-book-corpus-def"></a>

```python
%%tab pytorch
#@save
def book_corpus(chunking='sections', *, size=256, overlap=0, source='hub',
                root=os.path.join('..', 'data', 'lm')):
    """The book corpus (artifact lm-book-r3-v1) under one chunking:
    'sections' (structure-aware, up to 512 tokens) or 'fixed' (windows of
    size tokens sharing overlap tokens: 256 and 0 or 64 are shipped). With
    source='local' it is rebuilt in memory from the git checkout named by
    the environment variable D2L_BOOK_ROOT."""
    tag = 'sec512' if chunking == 'sections' else f'fix{size}o{overlap}'
    if tag not in ('sec512', 'fix256o0', 'fix256o64'):
        raise ValueError(f'no shipped chunking {chunking!r} with size '
                         f'{size} and overlap {overlap}')
    if source == 'local':
        import transformers
        rev = d2l.HF_REVISIONS[d2l.R3_TOKENIZER]
        tok = transformers.AutoTokenizer.from_pretrained(d2l.R3_TOKENIZER,
                                                         revision=rev)
        manifest, docs, chunks = d2l._r3_local(os.environ['D2L_BOOK_ROOT'],
                                                tok, rev)
        if 'lm-book-r3-v1' in d2l.DATA_HUB:  # what changed since the release
            shipped = d2l._r3_read_zip(d2l.download_keyed(
                'lm-book-r3-v1', root), ())[0]['files']
            drift = sorted(set(shipped.items()) ^ set(
                manifest['files'].items()))
            if drift:
                print(f'warning: {len({d for d, _ in drift})} files differ '
                      f'from the registered corpus')
        chunks = chunks[tag]
    else:
        path = d2l.download_keyed('lm-book-r3-v1', root)
        manifest, docs, chunks = d2l._r3_read_zip(path, (tag,))
        chunks = chunks[tag]
    if manifest['corpus_version'] != d2l.R3_VERSION:
        raise ValueError(
            f'{manifest["corpus_version"]} is not corpus version '
            f'{d2l.R3_VERSION}: delete {root}/lm-book-r3-v1 and download again')
    return d2l.BookCorpus(manifest, docs, chunks, tag)
```

The next cell prints what the corpus's manifest records, and one chunk.

<a id="retrieval-corpus" name="retrieval-corpus"></a>

```python
%%tab pytorch
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
m = FULL.manifest
print(f'book commit {m["book_commit"][:8]}, corpus {FULL.version}: '
      f'{m["counts"]["docs"]} documents, ' + ', '.join(
          f'{m["counts"]["docs_" + s]} {s}' for s in ('train', 'dev', 'test')))
print('chunks: ' + ', '.join(f'{m["counts"]["chunks_" + t]:,} {t}'
                             for t in m['chunking']))
print('sec512 tokens per chunk, quantiles:\n   ',
      m['token_quantiles']['sec512'])
print(f'{m["unresolved_refs"]["count"]} references to labels outside the '
      f'corpus')
print(pd.DataFrame(m['excluded']).groupby('reason').agg(
    directories=('directory', 'size'), files=('files', 'sum')))
c = FULL['sec512:chapter_transformers/kv-cache#001']
print(f'\n{c["id"]}\n{" > ".join(c["heading_path"])}\ncharacters '
      f'{c["char_start"]}-{c["char_end"]}, {c["n_tokens"]} tokens, '
      f'{c["kind"]}\n{c["text"][:300]} ...')
assert all(c['text'] == FIXED.docs[c['doc_id']]['text'][
    c['char_start']:c['char_end']] for c in FIXED.chunks)
```

The corpus holds 232 documents, 168 for training and 32 each for dev and
test. The default chunking makes 5,324 chunks of at most 512 tokens, median
364, the passages that [Section 19.3](#sec_lm_text_embeddings) searched. The
manifest also counts the directories left out, by reason, and the 19
cross-references whose targets lie outside the corpus. An id such
as `sec512:chapter_transformers/kv-cache#001` names the chunking, the
document and the position, so a stored result can name chunks without their
text. Each chunk is read in three *views*, copies of its text prepared for
one reader: `display` for a language model that answers, `dense` (code cells
cut after 30 lines) for the embedder, and `sparse`, without the mathematics
whose LaTeX would fill the word index with tokens such as `mathbf`.

How should a document be cut? *Section chunks* pack whole paragraphs, lists,
equations and code cells under their heading, up to 512 tokens. *Fixed
windows* take 256 tokens at a time, here 64 shared with the next window,
wherever the boundary falls. This section retrieves section chunks; the
windows are kept for [Section 19.5](#sec_lm_rag), which compares how a language
model answers from each. We cut one chapter introduction both ways.

<a id="retrieval-chunking-demo" name="retrieval-chunking-demo"></a>

```python
%%tab pytorch
tok = transformers.AutoTokenizer.from_pretrained(
    d2l.R3_TOKENIZER, revision=d2l.HF_REVISIONS[d2l.R3_TOKENIZER])
doc = FULL.docs['chapter_generative-adversarial-networks/index']
for name, chunks in (
        ('sections', d2l.chunk_sections(doc, tok)),
        ('fixed, 256 tokens, 64 shared', d2l.chunk_fixed(
            doc, tok, size=256, overlap=64, tag='fix256o64'))):
    print(f'{name}: {len(chunks)} chunks of {doc["n_tokens"]} tokens')
    for c in chunks:
        print(f'  {c["id"]}\n      chars {c["char_start"]:4d}-'
              f'{c["char_end"]:4d}  {c["n_tokens"]:3d} tokens  '
              f'{c["text"][:28]!r}')
assert [(c['char_start'], c['char_end']) for c in d2l.chunk_sections(
    doc, tok)] == [(c['char_start'], c['char_end']) for c in FULL.chunks
                   if c['doc_id'] == doc['doc_id']]
```

The section chunker returns the introduction's text and its list of
resources as two chunks. Three of the four windows begin in the middle of a
sentence.

#### Measuring Retrieval <a id="measuring-retrieval" name="measuring-retrieval"></a>

The questions and the measures are those of
[Section 19.3](#sec_lm_text_embeddings), and so is the rule that decides relevance,
with chunks in place of passages: a chunk is relevant if it covers at least
half of an answering span, or if at least half of the chunk lies inside one.
Because the rule works both ways, it treats a short chunk inside a long span
and a long chunk around a short span alike. [Table: Measures of a ranked list for one question; the reported value is the…](#tab_lm_ret_metrics)
collects the measures for reference.

Measures of a ranked list for one question; the reported value is the mean over questions. $r$ is the rank of the first relevant chunk, and $\mathrm{rel}\_i$ is 1 if the chunk at rank $i$ is relevant and 0 otherwise.

<a id="tab_lm_ret_metrics" name="tab_lm_ret_metrics"></a>

| measure | value for one question | rewards |
|:--|:--|:--|
| Recall@$k$ | 1 if $r \le k$, else 0 | an answer among the first $k$ chunks |
| MRR@10 | $1/r$ if $r \le 10$, else 0 | the first relevant chunk near the top |
| nDCG@10 | $\sum\_{i \le 10} \mathrm{rel}\_i / \log\_2(i + 1)$, divided by its value for the best order | every relevant chunk near the top |

Recall@$k$, which the `trec_eval` tool calls success@$k$, matters most to a
system that hands the first $k$ chunks to a language model; nDCG@10 matters
to a reader who stops early. Recall@10 also grows with the size of a chunk,
so it cannot compare chunkings.

Three small questions check the definitions by hand, and our
`d2l.retrieval_metrics` against `pytrec_eval`, the Python binding of
`trec_eval`. Question 0 has one relevant chunk, at rank 3: Recall@1 is 0,
Recall@5 is 1, MRR is $1/3$ and nDCG@10 is $1/\log\_2 4 = 0.5$. Question 1
has two, at ranks 1 and 4; its nDCG@10 is worth computing before reading
on. Question 2's chunk was not retrieved, and every measure is 0.

<a id="retrieval-metrics-demo" name="retrieval-metrics-demo"></a>

```python
%%tab pytorch
ranked = [list('abcde'), list('fghij'), list('klmno')]
gold = [{'c'}, {'f', 'i'}, {'z'}]  # the third query's chunk is missed
ours = d2l.retrieval_metrics(ranked, gold, ks=(1, 5))
qrel = {f'q{i}': {d: 1 for d in g} for i, g in enumerate(gold)}
run = {f'q{i}': {d: float(5 - j) for j, d in enumerate(r)}
       for i, r in enumerate(ranked)}
ref = pytrec_eval.RelevanceEvaluator(
    qrel, {'success.1,5', 'recip_rank', 'ndcg_cut.10'}).evaluate(run)
table = pd.DataFrame({
    'Recall@1': ours['recall@1'], 'Recall@5': ours['recall@5'],
    'MRR@10': ours['mrr@10'], 'nDCG@10': ours['ndcg@10'],
    'trec_eval': [', '.join(f'{ref[q][k]:.3f}' for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10'))
                  for q in qrel]}, index=list(qrel))
print(table.round(3))
for i, q in enumerate(qrel):
    assert np.allclose([ours[k][i] for k in ('recall@1', 'recall@5', 'mrr@10',
                                             'ndcg@10')], [ref[q][k] for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10')])
```

Question 1's nDCG@10 is $(1 + 1/\log\_2 5)/(1 + 1/\log\_2 3) = 0.877$, below 1
because its second chunk sits at rank 4 instead of 2. Both columns agree, and
the cell asserts it.

### Word Indexes and BM25 <a id="subsec_lm_bm25" name="subsec_lm_bm25"></a>

The oldest way to find a passage is printed at the back of every textbook: an
index that lists, for every word, the pages on which it appears. The word
index of a search engine does the same and adds a rule for which pages to
read first.

#### The Inverted Index <a id="the-inverted-index" name="the-inverted-index"></a>

Write the index as a matrix $\mathbf{W}$ with one row for every term of the
vocabulary and one column for every chunk, and $W\_{td} \gt  0$ only if term $t$
occurs in chunk $d$. Stored row by row as a sparse matrix, row $t$ lists the
chunks that contain $t$. A chunk is a list of words; the index turns this
around into a list of chunks for every word, hence the name *inverted
index*. If $\mathbf{n}$ counts how often each term occurs in the question,
the scores of all chunks are one sparse product,
$\mathbf{n}^\top \mathbf{W}$, which touches only the rows of the question's
terms: a question of ten words reads ten lists and leaves the rest of the
index alone, however large the corpus.

What counts as a term needs care in a technical book. `bm25_tokenize` keeps
lower-cased words and numbers, without stemming. An identifier is kept
whole and also split at dots, underscores and capitals:
`d2l.book_corpus` also yields `d2l`, `book` and `corpus`, and
`BookRetriever` yields `book` and `retriever`. A question that names part
of an identifier still matches.

<a id="retrieval-bm25-tokenize" name="retrieval-bm25-tokenize"></a>

```python
%%tab pytorch
#@save
def bm25_tokenize(text, split_identifiers=True):
    """Lower-cased words and numbers of text; an identifier such as
    d2l.book_corpus or BookRetriever also gives its parts (d2l, book,
    corpus; book, retriever) when split_identifiers is set."""
    out = []
    for tok in re.findall(r'\w+(?:\.\w+)*', text):
        out.append(tok.lower())
        if not split_identifiers or re.fullmatch(r'[\d.]+', tok):
            continue
        parts = []
        for p in re.split(r'[._]+', tok):
            if re.search(r'[a-z][A-Z]|[A-Z][A-Z][a-z]', p):  # camelCase
                parts += re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+|\d+', p)
            elif p:
                parts.append(p)
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out
```

#### The BM25 Score <a id="the-bm25-score" name="the-bm25-score"></a>

Which numbers go into $\mathbf{W}$? A word that occurs in few chunks says more
than one that occurs in all of them. A chunk that uses a word five times is
more about it than one that uses it once, but not five times more. And a long
chunk contains many words by chance. BM25 turns each intuition into a factor:

$$
W\_{td} = \mathrm{idf}(t)\\, \frac{\mathrm{tf}\_{td}}{\mathrm{tf}\_{td} + k\_1 \left(1 - b + b\\, |d| / \overline{|d|}\right)}, \qquad \mathrm{idf}(t) = \log\left(1 + \frac{N - \mathrm{df}\_t + 0.5}{\mathrm{df}\_t + 0.5}\right).
$$

<p align="right">(19.4.1)</p>

<a id="eq_lm_bm25" name="eq_lm_bm25"></a>

Here $\mathrm{tf}\_{td}$ counts term $t$ in chunk $d$, $|d|$ is the length of
the chunk and $\overline{|d|}$ the mean length, $N$ is the number of chunks
and $\mathrm{df}\_t$ the number that contain $t$. A chunk's score sums
$W\_{td}$ over the question's terms.

A few numbers show what each factor does. For a chunk of average length
the fraction is $\mathrm{tf}/(\mathrm{tf} + k\_1)$: at $k\_1 = 1.2$ one occurrence
contributes 0.45 of the idf, two 0.63, five 0.81, and no number of
repetitions more than the whole idf. The parameter $b$ scales $k\_1$ with the
length: at $b = 0.75$ a chunk twice the average length faces
$1.2 \times 1.75 = 2.1$, and one occurrence contributes 0.32. Among the
book's 5,324 chunks, a term in one chunk has idf
$\log(1 + 5323.5/1.5) \approx 8.2$, a term in half of them
$\log 2 \approx 0.69$. The 1 inside the logarithm, Lucene's choice, keeps
the weight of a very common term from turning negative.

The formula looks fussier than it is: its constants are conventions, and
the three intuitions are what to remember. The fraction itself is a simple
curve standing in for a crude model, in which the count of a word follows one of two Poisson distributions
depending on whether the document is about the word
(Robertson & Zaragoza, 2009). That so simple a formula is still hard to
beat says that on text like this book, a passage that answers a question
usually shares the question's rarest words.

<a id="retrieval-bm25-def" name="retrieval-bm25-def"></a>

```python
%%tab pytorch
#@save
class BM25Index:
    """BM25 over tokenized documents: W[t, d] = idf(t) tf / (tf + k1 (1 - b
    + b |d| / avgdl)) with Lucene's idf log(1 + (N - df + 0.5) / (df +
    0.5)), stored as a sparse matrix; a query's scores are the sum of the
    rows of its tokens."""
    def __init__(self, docs_tokens, k1=1.2, b=0.75, idf='lucene'):
        from scipy import sparse
        if idf != 'lucene':
            raise ValueError("only idf='lucene' is implemented")
        self.k1, self.b, self.vocab = k1, b, {}
        rows, cols = [], []
        for d, toks in enumerate(docs_tokens):
            for t in toks:
                rows.append(self.vocab.setdefault(t, len(self.vocab)))
                cols.append(d)
        N, V = len(docs_tokens), len(self.vocab)
        tf = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(V, N))  # duplicates are summed
        tf.sum_duplicates()
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=float)
        df = np.diff(tf.indptr)
        self.idf = np.log1p((N - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * self.doc_len / self.doc_len.mean())
        tf.data = (np.repeat(self.idf, df) * tf.data
                   / (tf.data + norm[tf.indices]))
        self.W = tf  # (vocabulary, documents)

    def scores(self, query_tokens):
        """BM25 score of every document (a repeated token counts twice)."""
        ids = [self.vocab[t] for t in query_tokens if t in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[1])
        return np.asarray(self.W[ids].sum(axis=0)).ravel()

    def search(self, query_tokens, k):
        """Indices and scores of the k best documents, best first."""
        s = self.scores(query_tokens)
        ids = np.argsort(-s, kind='stable')[:k]
        return ids, s[ids]
```

We check `BM25Index` against `bm25s`, a fast BM25 library whose `lucene`
variant computes [Eq. 19.4.1](#eq_lm_bm25). We give it our tokens, so that only
the scoring is compared, and score 200 training questions both ways.

<a id="retrieval-bm25-oracle" name="retrieval-bm25-oracle"></a>

```python
%%tab pytorch
TOKENS = {s: [d2l.bm25_tokenize(t, s) for t in FULL.texts('sparse')]
          for s in (True, False)}  # the chunks, with and without splitting
TRAIN = d2l.book_qa('train', answerable=True)
index = d2l.BM25Index(TOKENS[True], k1=1.2, b=0.75)
oracle = bm25s.BM25(method='lucene', k1=1.2, b=0.75)
oracle.index(bm25s.tokenization.Tokenized(
    ids=[[index.vocab[t] for t in toks] for toks in TOKENS[True]],
    vocab=index.vocab), show_progress=False)
agree, worst = [], 0.0
for q in TRAIN.subset(200, seed=0):
    toks = d2l.bm25_tokenize(q['question'])
    ids = [index.vocab[t] for t in toks if t in index.vocab]
    if not ids:  # no word of the question occurs in the book
        continue
    s, r = index.scores(toks), oracle.get_scores(ids)
    agree.append(np.argmax(s) == np.argmax(r))
    worst = max(worst, np.max(np.abs(s - r) / np.maximum(np.abs(r), 1e-6)))
print(f'rank-1 agreement {np.mean(agree):.3f} on {len(agree)} questions; '
      f'largest relative score difference {worst:.1e}')
assert np.mean(agree) >= 0.99 and worst <= 1e-4
```

The two put the same chunk first for all 200 questions, and their scores
agree to $4 \times 10^{-7}$ relative.

#### Tuning on Training Questions <a id="tuning-on-training-questions" name="tuning-on-training-questions"></a>

$k\_1 = 1.2$ and $b = 0.75$ are customary defaults, Lucene's among them. Do
they suit a technical book? We search a grid of $k\_1$, $b$ and identifier
splitting on the 5,614 training questions, never on dev: a setting chosen on
the questions it is scored on reports its own luck as a gain. The rule takes
the highest Recall@10, then nDCG@10, then the setting nearest the defaults.
`BookRetriever` stores the choice, and the cell asserts that the two agree.

<a id="retrieval-bm25-tune" name="retrieval-bm25-tune"></a>

```python
%%tab pytorch
def bm25_scores(index, token_lists):
    """BM25 scores (queries, documents): the queries' term counts times W."""
    from scipy import sparse
    pairs = [(i, index.vocab[t]) for i, toks in enumerate(token_lists)
             for t in toks if t in index.vocab]
    rows, cols = zip(*pairs) if pairs else ((), ())
    counts = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(len(token_lists), len(index.vocab)))
    return (counts @ index.W).toarray()

def top_ids(S, k, corpus=FULL):
    """Chunk ids of the k best scores of each row of S, best first."""
    order = np.argsort(-S, axis=1, kind='stable')[:, :k]
    return [[corpus.ids[i] for i in row] for row in order]

TRAIN_GOLD = [d2l.gold_chunk_ids(q, FULL) for q in TRAIN]
TRAIN_TOKENS = {s: [d2l.bm25_tokenize(q['question'], s) for q in TRAIN]
                for s in (True, False)}
rows = []
for s in BM25_GRID['split_identifiers']:
    for k1 in BM25_GRID['k1']:
        for b in BM25_GRID['b']:
            index = d2l.BM25Index(TOKENS[s], k1=k1, b=b)
            ranked = [r for j in range(0, len(TRAIN), 1024) for r in top_ids(
                bm25_scores(index, TRAIN_TOKENS[s][j:j + 1024]), 10)]
            m = d2l.retrieval_metrics(ranked, TRAIN_GOLD, ks=(10,))
            rows.append(dict(split_identifiers=s, k1=k1, b=b,
                             recall=m['recall@10'].mean(),
                             ndcg=m['ndcg@10'].mean(),
                             dist=math.hypot(k1 - 1.2, b - 0.75)))
GRID = pd.DataFrame(rows)
best = GRID.sort_values(['recall', 'ndcg', 'dist', 'split_identifiers'],
                        ascending=[False, False, True, False]).iloc[0]
BM25_BEST = dict(k1=float(best.k1), b=float(best.b),
                 split_identifiers=bool(best.split_identifiers))
print(f'Recall@10 of {len(TRAIN):,} training questions:')
print(GRID.pivot_table('recall', ['split_identifiers', 'k1'], 'b').round(3))
print('chosen:', BM25_BEST, f'(nDCG@10 {best.ndcg:.3f})')
assert BM25_BEST == d2l.BookRetriever.BM25_PARAMS, \
    'the stored BM25 parameters of BookRetriever differ from this choice'
```

The grid hardly moves: Recall@10 lies between 0.915 and 0.934 over all 24
settings. The length normalization matters most, one to two points from
$b = 0.4$ to 0.9, and splitting identifiers moves no entry by as much as
0.004. The rule chooses $k\_1 = 1.2$ and $b = 0.9$ with splitting, a stronger
length normalization than the default, for chunks that run from 14 tokens to
512. A grid this flat leaves little room, and we should not expect the choice
to show on dev. The next cell ranks the dev questions under the chosen and
the default parameters, keeping 100 chunks per question for fusion, and
times BM25.

<a id="retrieval-bm25-dev" name="retrieval-bm25-dev"></a>

```python
%%tab pytorch
RANKED, MS = {}, {}  # top-100 chunk ids per dev question; ms per question
for name, p in (('BM25 (k1 1.2, b 0.75)', dict(
        k1=1.2, b=0.75, split_identifiers=BM25_BEST['split_identifiers'])),
                ('BM25', BM25_BEST)):
    index = d2l.BM25Index(TOKENS[p['split_identifiers']], k1=p['k1'],
                          b=p['b'])
    run = lambda: bm25_scores(index, [d2l.bm25_tokenize(
        q, p['split_identifiers']) for q in QUESTIONS])
    S_BM25 = run()  # also the warm-up pass
    RANKED[name] = top_ids(S_BM25, DEPTH)
    seconds = []
    for _ in range(5):  # the median of five timed passes
        t0 = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - t0)
    MS[name] = np.median(seconds) / len(DEV) * 1e3
BM25 = index  # the chosen parameters; S_BM25 holds their dev scores
assert np.allclose(S_BM25, [RET.bm25.scores(d2l.bm25_tokenize(
    q, BM25_BEST['split_identifiers'])) for q in QUESTIONS])
for name in RANKED:
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per '
          f'question with tokenization')
```

The tuning changes nothing that the dev questions can see: both settings
put a relevant chunk among the first ten for 0.96 of them. BM25 answers a
dev question in about 0.2 ms on one CPU core, tokenization included, under
either setting.

Both choices of this subsection, which strings count as terms and how a
count becomes a weight, were made by hand. Learned sparse retrieval keeps
the inverted index but lets an encoder choose the terms and their weights,
including words the chunk never uses ([Further Reading](#sec_lm_encoders_fr)).

### Dense Retrieval, Fusion and Reranking <a id="subsec_lm_dense_hybrid" name="subsec_lm_dense_hybrid"></a>

The word index misses paraphrases, and the embedder misses rare exact words.
What does the dense search cost, how can the two lists be combined, and what
does a slower model that reads question and passage together add?

#### The Flat Scan <a id="the-flat-scan" name="the-flat-scan"></a>

Let $\mathbf{X} \in \mathbb{R}^{N \times m}$ hold the unit vectors of the $N$
chunks, $m = 1{,}024$ coordinates each, and
$\mathbf{Q} \in \mathbb{R}^{B \times m}$ those of $B$ questions. All cosines
are one product, $\mathbf{S} = \mathbf{Q}\mathbf{X}^\top$, followed by the ten
largest entries of each row. It costs $2NmB$ floating-point operations and
reads $\mathbf{X}$ once, two bytes per entry in float16, so one question
performs one operation per byte read. That is far too little arithmetic for
a GPU: an RTX 4090 needs about 160 operations per byte read before its
arithmetic, rather than its memory, sets the pace (the roofline model of
[Section 13.1](19_chapter_computational-performance.md#sec_perf_model)). A scan for one question is therefore limited by
memory, while a batch of questions shares each vector it reads. The cell
first checks the stored chunk vectors against 64 chunks encoded again.

<a id="retrieval-dense" name="retrieval-dense"></a>

```python
%%tab pytorch
X = RET.chunk_vectors()  # (N, m) unit vectors, float16, on DEVICE
X_SHA1 = hashlib.sha1(X.cpu().numpy().tobytes()).hexdigest()
for name in ('ret-stress-emb', 'ret-rerank'):  # results made from them
    CONFIG[name]['chunk_vectors'] = X_SHA1
CONFIG['ret-rerank']['dev_questions'] = hashlib.sha1(json.dumps(
    [[q['qid'], q['question']] for q in DEV]).encode()).hexdigest()
TEXTS = FULL.texts('dense')  # what the embedder (and the reranker) reads
encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                           dtype=DTYPE)

def embed_queries(encoder, questions, task=d2l.BOOK_TASK):
    """Unit vectors of questions with the model card's instruction."""
    return d2l.embed_texts(*encoder, [QUERY['query_format'].format(
        task=task, query=q) for q in questions], pooling=QUERY['pooling'],
                           max_len=512)

check = np.random.default_rng(0).choice(len(FULL), 64 if GPU else 16,
                                        replace=False)
again = d2l.embed_texts(*encoder, [TEXTS[i] for i in check],
                        pooling=QUERY['pooling'], max_len=1024, batch_size=16)
cos = (again * X[torch.as_tensor(check)].float().cpu()).sum(1)
print(f'chunk vectors sha1 {X_SHA1[:12]}; {len(check)} chunks encoded '
      f'again: min cosine {cos.min():.4f}')
assert cos.min() >= (0.999 if GPU else 0.99)

def dense_scores(Q):
    """Cosines (questions, chunks) as the retriever computes them."""
    return (Q.to(X.device, X.dtype) @ X.T).float().cpu().numpy()

t0 = time.perf_counter()
Q_DEV = embed_queries(encoder, QUESTIONS)
S_DENSE = dense_scores(Q_DEV)
RANKED['dense'] = [[FULL.ids[i] for i in row] for row in torch.from_numpy(
    S_DENSE).topk(DEPTH, dim=1).indices.tolist()]  # as the retriever ranks
MS['dense'] = (time.perf_counter() - t0) / len(DEV) * 1e3
assert all(r[:10] == [h.chunk_id for h in hits]
           for r, hits in zip(RANKED['dense'], HITS['dense']))
TUNE = TRAIN if N_TUNE_DENSE is None else TRAIN.subset(N_TUNE_DENSE, seed=0)
Q_TUNE = embed_queries(encoder, [q['question'] for q in TUNE])
del encoder
d2l.lm_free()
for name in ('BM25', 'dense'):
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per question')
```

The re-encoded chunks agree with the stored vectors to a cosine of 0.9998.
With the 220 dev questions encoded in one batch, dense retrieval takes about
1 ms per question, and both retrievers reproduce the Recall@10 of the
opening cell. How much of that is the scan? We time the scan alone, for one
question and for all 220 at once, on two matrices. The book's, 11 MB, fits
in the GPU's 72 MB second-level cache; a synthetic matrix of $2^{17}$ random
unit vectors, 256 MiB, has to come from memory on every scan.

<a id="retrieval-dense-timing" name="retrieval-dense-timing"></a>

```python
%%tab pytorch
def scan_seconds(Q, X, reps=50):
    """Median seconds of the scores Q X^T and their top 10."""
    times = []
    for r in range(reps + 5):  # the first five warm up
        if GPU:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        (Q @ X.T).topk(10, dim=1)
        if GPU:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.median(times[5:])

m = X.shape[1]
P_PEAK, BANDWIDTH = 165.2e12, 1.008e12  # RTX 4090: bf16 FLOP/s, bytes/s
MATRICES = {'book': X}  # 11 MB: it stays in a GPU's L2 cache (72 MB here)
if GPU:  # 2^17 random unit vectors, 256 MiB: read from memory every time
    g = torch.Generator(device='cuda').manual_seed(0)
    R = torch.randn(2**17, m, generator=g, device='cuda')
    MATRICES['synthetic'] = (R / R.norm(dim=1, keepdim=True)).to(X.dtype)
    del R
for name, Xm in MATRICES.items():
    for B in (1, len(DEV)):
        t = scan_seconds(Q_DEV[:B].to(Xm.device, Xm.dtype), Xm)
        flops, nbytes = 2 * len(Xm) * m * B, 2 * (len(Xm) + B) * m  # 16 bit
        line = (f'{name:9s} N {len(Xm):7,}, batch {B:3d}: {t * 1e3:.3f} ms, '
                f'{t / B * 1e3:.4f} ms per question\n    {flops / 1e9:5.2f} '
                f'GFLOP, {nbytes / 2**20:5.1f} MiB; achieved '
                f'{nbytes / t / 1e9:4.0f} GB/s, {flops / t / 1e12:5.2f} '
                f'TFLOP/s')
        if GPU and '4090' in torch.cuda.get_device_name():
            roof = max(flops / P_PEAK, nbytes / BANDWIDTH)
            line += f'; roofline {roof * 1e3:.4f} ms'
        print(line)
del MATRICES
```

For the book the scan is negligible. One question takes about 0.05 ms, mostly
the fixed cost of launching the kernels and waiting for them, and all 220
together about 0.1 ms. Nearly all of the millisecond above is the encoder's
forward pass over the questions, and no index could make dense search over
the book noticeably faster.

A matrix that does not fit in the cache behaves as the roofline predicts.
One question reads the synthetic matrix at about 800 GB/s, four-fifths of
the card's bandwidth, in 0.33 ms. A batch of 220 questions performs about
220 operations per byte, past the ridge, so now arithmetic sets the bound.
The batch takes about 0.7 ms, at about half the card's peak rate: 0.003 ms
per question, because each vector read serves all 220.

#### Fusion <a id="fusion" name="fusion"></a>

Neither list contains the other, so we combine them. *Reciprocal-rank fusion*
(RRF) (Cormack et al., 2009) ignores the scores and gives
a chunk $d$ the score

$$
s(d) = \sum\_{r} \frac{1}{k + \mathrm{rank}\_r(d)},
$$

<p align="right">(19.4.2)</p>

<a id="eq_lm_rrf" name="eq_lm_rrf"></a>

summed over the rankings $r$ that contain $d$. The original paper fixed
$k = 60$ in a pilot experiment, found it near-optimal but not critical, and
never tuned it again; we keep it. A chunk first in
one list and third in the other scores $1/61 + 1/63 \approx 0.0323$, a chunk
first in one list only $1/61 \approx 0.0164$: agreement beats a single first
place. Rank 10 scores only 13% less than rank 1, so RRF is close to a vote
among the lists with a mild preference for early ranks. Needing ranks only, it
fuses a BM25 score of 9 with a cosine of 0.6 without asking what either means.

<a id="retrieval-rrf-def" name="retrieval-rrf-def"></a>

```python
%%tab pytorch
#@save
def rrf_fuse(rankings, k=60, weights=None):
    """Reciprocal-rank fusion: each id scores sum_r w_r / (k + rank_r) over
    the rankings (lists of ids, best first) that contain it. Returns
    [(id, score)], best first, ties in order of first appearance."""
    weights = [1.0] * len(rankings) if weights is None else weights
    score, first = {}, {}
    for w, ranking in zip(weights, rankings):
        for r, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + w / (k + r)
            first.setdefault(i, len(first))
    return sorted(score.items(), key=lambda x: (-x[1], first[x[0]]))
```

Scores themselves cannot simply be added: on their raw scales the sum would be
BM25's ranking with a little noise. The weighted alternative first *z-scores*
each list, subtracting its mean over the chunks and dividing by its standard
deviation, then adds $\lambda$ times the dense score and $1 - \lambda$ times
the BM25 score, with $\lambda$ chosen on training questions. The cell also
computes the recall of an oracle that takes, for each question, whichever
retriever finds a relevant chunk.

<a id="retrieval-fusion" name="retrieval-fusion"></a>

```python
%%tab pytorch
def zscore(S):
    """Each row of S shifted and scaled to mean 0 and variance 1."""
    sd = S.std(1, keepdims=True)
    return np.where(sd > 0, (S - S.mean(1, keepdims=True)) / np.where(
        sd > 0, sd, 1), 0)

def best_lambda(S_bm25, S_dense, gold):
    """The dense weight of the z-scored sum with the best Recall@10 (then
    nDCG@10, then the weight nearest 0.5) on the questions given."""
    Zb, Zd, rows = zscore(S_bm25), zscore(S_dense), []
    for lam in LAMBDAS:
        m = d2l.retrieval_metrics(top_ids(lam * Zd + (1 - lam) * Zb, 10),
                                  gold, ks=(10,))
        rows.append((-m['recall@10'].mean(), -m['ndcg@10'].mean(),
                     abs(lam - 0.5), lam))
    return min(rows)[-1]

LAMBDA = best_lambda(bm25_scores(BM25, [d2l.bm25_tokenize(
    q['question'], BM25_BEST['split_identifiers']) for q in TUNE]),
                     dense_scores(Q_TUNE),
                     [d2l.gold_chunk_ids(q, FULL) for q in TUNE])
t0 = time.perf_counter()
RANKED['RRF'] = [[i for i, _ in d2l.rrf_fuse([b, d], k=K_RRF)][:DEPTH]
                 for b, d in zip(RANKED['BM25'], RANKED['dense'])]
MS['RRF'] = (MS['BM25'] + MS['dense']
             + (time.perf_counter() - t0) / len(DEV) * 1e3)
t0 = time.perf_counter()
RANKED['weighted'] = top_ids(LAMBDA * zscore(S_DENSE)
                             + (1 - LAMBDA) * zscore(S_BM25), DEPTH)
MS['weighted'] = (MS['BM25'] + MS['dense']
                  + (time.perf_counter() - t0) / len(DEV) * 1e3)
M = {n: d2l.retrieval_metrics(r, GOLD) for n, r in RANKED.items()}
print(f'dense weight lambda = {LAMBDA} (chosen on {len(TUNE):,} training '
      f'questions)')
print(pd.DataFrame({n: {'Recall@10': boot(M[n]['recall@10']),
                        'nDCG@10': boot(M[n]['ndcg@10']),
                        'Recall@100': f'{M[n]["recall@100"].mean():.3f}'}
                    for n in ('BM25', 'dense', 'RRF', 'weighted')}).T)
b10, d10 = M['BM25']['recall@10'], M['dense']['recall@10']
print(f'found by exactly one of BM25 and dense: '
      f'{boot((b10 != d10).astype(float))}; by either: '
      f'{boot(np.maximum(b10, d10))}')
```

The weight chosen is $\lambda = 0.7$, mostly dense. Both fusions keep the
embedder's Recall@10 of 0.99 and rank at least as well as the better of the
two lists: nDCG@10 is 0.86 for RRF and 0.88 for the weighted sum, against
0.82 for BM25 and 0.81 for the embedder. The weighted sum is a little ahead
of RRF, but only with a weight tuned on training questions; RRF needs none,
which is why the retriever at the end of this section uses it. The oracle
shows how much the two lists hold together: it finds a relevant chunk among the first ten for every
question. Fusion finds one for every question too, but only within its first
100.

#### Reranking <a id="reranking" name="reranking"></a>

Both retrievers so far encode question and chunk separately. Such a
*bi-encoder* computes every chunk vector once, before any question arrives,
but the vector of a chunk must anticipate every question anyone might ask. A
cross-encoder, like the MNLI classifier of [Section 19.2](#sec_lm_bert), reads
question and chunk together as one input and scores the pair. Its
attention can connect a word of the question with the sentence that answers
it, at the cost of one forward pass per pair, so it can only reorder a short
list that a bi-encoder found (Nogueira & Cho, 2019).

Qwen3-Reranker-0.6B is a decoder used as a cross-encoder. Its prompt states an
instruction, the question and the chunk, and asks for "yes" or "no". The score
is the label scoring of [Reading a Label from the Next Token](24_chapter_lm-01-pretrained.md#subsec_lm_label_reader) with two labels,

$$
P(\text{yes}) = \frac{e^{z\_{\text{yes}}}}{e^{z\_{\text{yes}}} + e^{z\_{\text{no}}}},
$$

where $z\_{\text{yes}}$ and $z\_{\text{no}}$ are the logits of the two tokens:
the probability of "yes" with every other answer ruled out.
`rerank_yes_no` builds the prompt of the model card and cuts the chunk so the
prompt fits into 1,024 tokens.

<a id="retrieval-rerank-def" name="retrieval-rerank-def"></a>

```python
%%tab pytorch
#@save
def rerank_yes_no(model, tokenizer, query, docs, instruction=None,
                  batch_size=16, max_len=1024):
    """P(yes) of a yes/no reranker (Qwen3-Reranker) that each document
    meets the query: the model card's prompt with the document cut to fit
    max_len tokens, scored by the normalized probability of 'yes' against
    'no' as the next token."""
    instruction = instruction or ('Given a web search query, retrieve '
                                  'relevant passages that answer the query')
    head = ('<|im_start|>system\nJudge whether the Document meets the '
            'requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            f'<|im_start|>user\n<Instruct>: {instruction}\n'
            f'<Query>: {query}\n<Document>: ')
    tail = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    enc = lambda s: tokenizer(s, add_special_tokens=False)['input_ids']
    room = max_len - len(enc(head)) - len(enc(tail))
    prompts = [head + tokenizer.decode(enc(d)[:room]) + tail for d in docs]
    lp = d2l.label_logprobs(model, tokenizer, prompts, ['yes', 'no'],
                            sep='', batch_size=batch_size)
    return torch.exp(lp[:, 0]).numpy()
```

The reranker reads each chunk in the dense view and each question with the
embedder's task, `d2l.BOOK_TASK`, the sentence about web search queries that
both model cards give as their default. We wrote no task of our own for it:
the instruction we first wrote for the book made the embedder rank worse
([Trained and Released Embedders on the Book](#subsec_lm_emb_llm)), and a wording for the reranker would have to
be chosen on training questions in the same way. We rerank the first 20 and
the first 100 fused chunks; the scores for 100, which take minutes to
compute, come stored. A reranker only permutes the chunks it is given, so
reranking the first 20 leaves Recall@20 and Recall@100 where they were. A
table in which reranking the first 20 raises Recall@100 has measured
something else.

<a id="retrieval-rerank" name="retrieval-rerank"></a>

```python
%%tab pytorch
reranker = d2l.load_hf(RERANKER, revision=REV[RERANKER], dtype=DTYPE)
TEXT_OF = dict(zip(FULL.ids, TEXTS))  # the dense view: headings, then text
D0, D1 = RR_DEPTHS

def rerank(rows, depth):
    """P(yes) of the first depth fused chunks of the dev questions rows, as
    {question id: {chunk id: P(yes)}} in fused order, and the seconds per
    question. The first D0 chunks are one call, as the live run scores
    them, so the two runs share their batches."""
    P, t0 = {}, time.perf_counter()
    for i in rows:
        ids = RANKED['RRF'][i][:depth]
        p = np.concatenate([d2l.rerank_yes_no(
            *reranker, QUESTIONS[i], [TEXT_OF[c] for c in part],
            instruction=d2l.BOOK_TASK, batch_size=RR_BATCH,
            max_len=RR_MAX_LEN) for part in (ids[:D0], ids[D0:]) if part])
        P[DEV[i]['qid']] = dict(zip(ids, p.tolist()))
    return P, (time.perf_counter() - t0) / len(rows)

def reorder(fused, p_yes, depth):
    """The fused list with its first depth ids sorted by P(yes) (by chunk
    id; ties and ids without a score keep the fused order)."""
    head = fused[:depth]
    return (sorted([c for c in head if c in p_yes], key=lambda c: -p_yes[c])
            + [c for c in head if c not in p_yes] + fused[depth:])

if 'ret-rerank' in RERUN:
    P, sec = rerank(range(len(DEV)), D1)
    write_result('ret-rerank', p_yes=P, seconds_per_question=sec)
REG = read_result('ret-rerank')
live = range(len(DEV)) if RR_LIVE is None else range(RR_LIVE)
P0, sec0 = rerank(live, D0)  # the shorter depth, live
same = np.mean([list(REG['p_yes'][q['qid']]) == RANKED['RRF'][i][:D1]
                for i, q in enumerate(DEV)])
cover = np.mean([c in REG['p_yes'][q['qid']] for i, q in enumerate(DEV)
                 for c in RANKED['RRF'][i][:D1]])
diff = np.array([abs(p - REG['p_yes'][qid][c]) for qid, ps in P0.items()
                 for c, p in ps.items() if c in REG['p_yes'][qid]])
print(f'live against stored: same fused top {D1} for {same:.3f} of the '
      f'questions; P(yes) of {len(diff):,} pairs\n  differ by at most '
      f'{diff.max():.4f}')
assert cover >= (0.99 if GPU else 0.9), 'stored for other fused lists'
assert not GPU or np.quantile(diff, 0.99) <= 0.02, 'P(yes) disagree'
for depth in RR_DEPTHS:  # every row reorders the live fused lists
    scores = P0 if depth == D0 and RR_LIVE is None else REG['p_yes']
    RANKED[f'RRF + rerank@{depth}'] = [
        reorder(RANKED['RRF'][i], scores[q['qid']], depth)
        for i, q in enumerate(DEV)]
    MS[f'RRF + rerank@{depth}'] = MS['RRF'] + 1e3 * (
        sec0 if depth == D0 else REG['seconds_per_question'])
print(f'reranking {D0} chunks: {sec0 * 1e3:.0f} ms per question on '
      f'{DEVICE} (live' + ('' if RR_LIVE is None else '; scores stored') + ')')
print(f'reranking {D1} chunks: {REG["seconds_per_question"] * 1e3:.0f} ms '
      f'per question (stored, {REG["machine"]["gpu"].split(",")[0]})')
del reranker
d2l.lm_free()
```

Reranking 20 chunks takes about a quarter of a second per question on the
GPU, and 100 chunks about 1.2 s. That makes the reranker the expensive stage by far:
BM25, the embedder and fusion together took about a millisecond per
question, with the questions encoded in one batch. The stored scores match
a live run to the printed digits.

Late interaction lies between the two designs: it stores a vector for
every token of every chunk and matches them against the question's token
vectors at search time ([Further Reading](#sec_lm_encoders_fr)).

#### Comparing the Retrievers <a id="comparing-the-retrievers" name="comparing-the-retrievers"></a>

The next cell prints every retriever's measures with intervals over
documents, the time per question, and paired differences on the same
questions. It also splits the questions in two. An *identifier question* is
one whose question or reference answer contains code, such as a dotted name
or a call; 80 of the 220 are. They come from only 28 documents, too few
to resample, so for them a sign-flip test decides: it flips the sign of each
document's mean difference at random and asks how often the total lies as
far from zero as the observed one.

<a id="retrieval-stack" name="retrieval-stack"></a>

```python
%%tab pytorch
R0, R1 = (f'RRF + rerank@{n}' for n in RR_DEPTHS)
ORDER = ['BM25 (k1 1.2, b 0.75)', 'BM25', 'dense', 'RRF', 'weighted', R0, R1]
M = {n: d2l.retrieval_metrics(RANKED[n], GOLD) for n in ORDER}
KS = ('recall@1', 'recall@5', 'recall@10', 'mrr@10', 'ndcg@10')
TAB = pd.DataFrame({n: {k: boot(M[n][k]) for k in KS} | {
    'recall@100': f'{M[n]["recall@100"].mean():.3f}',
    'ms': f'{MS[n]:.1f}'} for n in ORDER}).T
print(TAB[list(KS[:3])].to_string())  # two tables: the page's width
print(TAB[list(KS[3:]) + ['recall@100', 'ms']].to_string())
better = max(('BM25', 'dense'), key=lambda n: M[n]['recall@10'].mean())
DELTAS = [  # (row, against, metric, questions)
    ('BM25', 'BM25 (k1 1.2, b 0.75)', 'recall@10', 'all'),
    *[('dense', 'BM25', k, sub) for k in ('recall@10', 'ndcg@10')
      for sub in ('all', 'identifier', 'other')],
    *[('RRF', n, k, 'all') for n in ('BM25', 'dense')
      for k in ('recall@10', 'ndcg@10')],
    ('weighted', 'RRF', 'recall@10', 'all'),
    ('weighted', 'RRF', 'ndcg@10', 'all'),
    (R0, 'RRF', 'ndcg@10', 'all'), (R0, 'RRF', 'recall@10', 'all'),
    (R1, R0, 'ndcg@10', 'all'), (R1, R0, 'recall@10', 'all')]
rows = []
for a, b, k, sub in DELTAS:
    keep = {'all': IDENT | ~IDENT, 'identifier': IDENT, 'other': ~IDENT}[sub]
    rows.append({'difference': f'{a} - {b}', 'metric': k,
                 'questions': f'{sub} ({keep.sum()})', 'mean [95% CI]': boot(
                     M[a][k][keep], M[b][k][keep], CLUSTER[keep])})
D = pd.DataFrame(rows)
col = D['mean [95% CI]']  # the sign-flip note goes below the table
D['mean [95% CI]'] = col.str.replace(r' \(.*\)$', '', regex=True)
print(D.to_string(index=False))
for line in [f'  {d}, {m}, {q}: {n}' for d, m, q, n in zip(
        D.difference, D.metric, D.questions,
        col.str.extract(r' \((.*)\)$')[0]) if isinstance(n, str)]:
    print(line)
print(f'the better single retriever on dev is {better}')
print('* fewer than 100 questions or 30 documents: the interval is '
      'unreliable; with fewer\n  than 30 documents it resamples questions, '
      'ignores their correlation within a\n  document and is likely too '
      "narrow; the sign-flip p over the documents' mean\n  differences "
      'decides')
d2l.use_svg_display()
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, k in zip(axes, ('recall@10', 'ndcg@10')):
    cis = [d2l.bootstrap_ci(M[n][k], cluster=CLUSTER) for n in ORDER]
    d2l.plot_intervals(ORDER, {k: ([r.mean for r in cis], [
        r.ci[0] for r in cis], [r.ci[1] for r in cis])}, 'retriever',
                       f'dev {k}', axes=ax)
```

Over all questions the embedder finds a relevant chunk among the first ten
for about 3 points more of the questions than BM25, an interval from 0.5 to
6 points, and the two rank equally well: their nDCG@10 differ by 0.01,
within noise. The split shows where each is stronger. On the other
questions the embedder finds 6 points more, an interval that excludes zero.
On the identifier questions the two find a relevant chunk about equally
often (BM25 two questions more), but BM25 ranks it higher, by about 0.09 in
nDCG@10, a difference the sign-flip test rejects as chance (p 0.007). The
opening cell showed why in a single question: the embedder places the
passage about a function among other passages on the same subject, while
the function's exact name lifts it to the top for BM25.

Fusion keeps the embedder's recall and ranks better than either list. It
beats the embedder by about 0.05 in nDCG@10 and BM25 by 0.04, both
intervals excluding zero, and it puts a relevant chunk first for 80% of
the questions, against 76% for BM25 and 70% for the embedder. Reranking the
first 20 improves the ranking again. It adds about 0.03 to fusion's
nDCG@10, an interval from 0.005 to 0.05 and a fifth of the remaining
distance to a perfect ranking, and lifts that 80% to 84%. The plot shows
the same: the retrievers differ little in Recall@10 (left) and more in
nDCG@10 (right).

Two changes gained nothing, and both had no room to gain. Tuning BM25 did
not change dev Recall@10 on a single question, as the flat grid predicted.
Reranking
100 chunks instead of 20 did not move nDCG@10 and took five times as long,
because for all but one question the first 20 fused chunks already hold a
relevant one.

"Dense retrieval beats BM25" is a claim about a corpus, a question set and a
model. Our questions were drafted from the book's passages and reuse their
rare words ([Section 19.3](#sec_lm_text_embeddings)), which makes counting words a
very high floor. The BEIR benchmark (Thakur et al., 2021) found
dense retrievers trained on one collection often below BM25 on another. The
advice that survives both is to keep the word index and fuse instead of
choosing: running both and fusing them costs about a millisecond per
question and covers both kinds of failure.

### Approximate Nearest Neighbors <a id="subsec_lm_ann" name="subsec_lm_ann"></a>

For the book, the flat scan needs no help, but its cost grows with the
collection. The synthetic matrix of 131,072 vectors already took 0.33 ms per
question on the GPU. A hundred million web passages, at 1,024 coordinates
of two bytes each, hold about 200 GB of vectors; scanning them would take
about a quarter of a second per question, if they fitted on the card at
all. We build two approximate indexes from scratch, use a third through
Faiss, a C++ library of vector indexes with a Python interface, and measure
all three on a larger collection.

#### Inverted Files <a id="inverted-files" name="inverted-files"></a>

The first index is the word index again, with clusters in place of words.
k-means cuts the space into $n\_{\text{list}}$ cells, each holding the vectors
nearest to one centroid, and the vectors are stored grouped by cell. A
question finds its $n\_{\text{probe}}$ nearest centroids and scans only their
cells. With cells of equal size it compares

$$
n\_{\text{list}} + n\_{\text{probe}}\\, \frac{N}{n\_{\text{list}}}
$$

vectors instead of $N$: the centroids, then the probed cells. What the index
gives up is exactness: a neighbor just across the border of an unprobed
cell is never seen (right of Figure: Product quantization and the inverted file). `kmeans` alternately
assigns each vector to its nearest centroid and moves each centroid to the
mean of its vectors (Lloyd's algorithm), starting from k-means++ seeds,
which spread the first centroids apart. `IVFIndex` stores the vectors cell
by cell and scans the probed cells exactly.

<a id="retrieval-kmeans-ivf-def" name="retrieval-kmeans-ivf-def"></a>

```python
%%tab pytorch
#@save
def kmeans(X, n_clusters, n_iter=20, seed=0):
    """Lloyd's k-means of the rows of X from a seeded k-means++ start:
    (centroids (n_clusters, d), assign (N,)) as tensors on X's device,
    assign naming each row's nearest centroid. A cluster that loses all
    its rows keeps its centroid."""
    X = torch.as_tensor(X, dtype=torch.float32)
    x2, gen = (X ** 2).sum(1), torch.Generator().manual_seed(seed)

    def nearest(C):  # ||x||^2 is the same for every centroid: left out
        c2 = (C ** 2).sum(1)
        return torch.cat([(c2 - 2 * Xb @ C.T).argmin(1)
                          for Xb in X.split(8192)])

    def pick(d2):  # a row drawn with probability proportional to d2
        w = d2.double().cpu().clamp(min=0)
        if w.sum() == 0:
            return torch.randint(len(X), (1,), generator=gen).item()
        return torch.multinomial(w, 1, generator=gen).item()

    C = [X[pick(torch.ones(len(X)))]]
    d2 = x2 - 2 * X @ C[0] + C[0] @ C[0]
    for _ in range(1, n_clusters):  # k-means++: far rows are likelier
        C.append(X[pick(d2)])
        d2 = torch.minimum(d2, x2 - 2 * X @ C[-1] + C[-1] @ C[-1])
    C = torch.stack(C)
    for _ in range(n_iter):
        assign = nearest(C)
        counts = torch.bincount(assign, minlength=n_clusters)
        sums = torch.zeros_like(C).index_add_(0, assign, X)
        keep = counts > 0
        C[keep] = sums[keep] / counts[keep, None]
    return C, nearest(C)

#@save
class IVFIndex:
    """Inverted file index: the k-means cells of the training vectors; a
    query scans the vectors of its nprobe nearest cells exactly, by
    squared Euclidean distance (for unit vectors, the cosine order)."""
    def __init__(self, nlist, nprobe=1):
        self.nlist, self.nprobe = nlist, nprobe

    def train(self, X, n_iter=20, seed=0):
        self.centroids = d2l.kmeans(X, self.nlist, n_iter, seed)[0]

    def _cells(self, X, n):
        """The n nearest cells of each row of X."""
        d = (self.centroids ** 2).sum(1) - 2 * X @ self.centroids.T
        return d.topk(n, dim=1, largest=False).indices

    def add(self, X):
        """Store the rows of X (ids 0, 1, ...) grouped by cell."""
        X = torch.as_tensor(X, dtype=torch.float32)
        cell = self._cells(X, 1)[:, 0]
        self.ids = torch.argsort(cell, stable=True)
        self.X = X[self.ids]
        sizes = torch.bincount(cell, minlength=self.nlist)
        self.start = torch.cat([torch.zeros(1, dtype=torch.long),
                                sizes.cumsum(0)])  # cell c: start[c:c + 2]

    def search(self, Q, k):
        """(distances, ids) of the k nearest stored rows per query, nearest
        first, among the probed cells; id -1 where they hold fewer."""
        Q = torch.as_tensor(Q, dtype=torch.float32)
        D = torch.full((len(Q), k), torch.inf)
        I = torch.full((len(Q), k), -1, dtype=torch.long)
        for j, cells in enumerate(self._cells(Q, self.nprobe).tolist()):
            rows = torch.cat([torch.arange(self.start[c], self.start[c + 1])
                              for c in cells])
            top = ((self.X[rows] - Q[j]) ** 2).sum(1).topk(
                min(k, len(rows)), largest=False)
            n = len(top.values)
            D[j, :n], I[j, :n] = top.values, self.ids[rows[top.indices]]
        return D, I
```

#### Product Quantization <a id="product-quantization" name="product-quantization"></a>

An inverted file still stores every vector in full. Faiss's CPU indexes
hold float32, twice the bytes of our stored float16 vectors, so a vector
takes 4 KB; byte counts from here on are float32.
Jegou et al. (2011) store
a short code instead and compute distances from the code without decoding
it. This is the cleverest idea of the section, and the step worth
understanding is how a distance can be read off a code.

Split $\mathbf{x} \in \mathbb{R}^m$ into $M$ blocks
$\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(M)}$ of $m/M$ coordinates each. For
each position $j$, learn a codebook of $K$ centroids
$\mathbf{c}\_{j,0}, \ldots, \mathbf{c}\_{j,K-1}$ by k-means on the blocks at
that position, and replace $\mathbf{x}^{(j)}$ by the index $i\_j$ of its
nearest centroid. The code $(i\_1, \ldots, i\_M)$ takes $M \log\_2 K$ bits, one
byte per block at $K = 256$, and the reconstruction $\hat{\mathbf{x}}$
concatenates the chosen centroids. $M$ codebooks of $K$ entries name $K^M$
reconstructions; this product of small codebooks gives the method its name.

The smallest case can be done by hand (left of Figure: Product quantization and the inverted file).
Take $m = 4$, $M = 2$ and $K = 2$,
with codebooks $\\{(1, 0), (0, 1)\\}$ for the first two coordinates and
$\\{(1, 1), (-1, 0)\\}$ for the last two. For
$\mathbf{x} = (0.9, 0.2, -0.8, 0.1)$ the first block is nearest to $(1, 0)$
(squared distance 0.05 against 1.45) and the second to $(-1, 0)$ (0.05
against 4.05), so the code is $(0, 1)$ and $\hat{\mathbf{x}} = (1, 0, -1, 0)$.
Now take the question $\mathbf{y} = (1, 1, 0, 0)$. Its first block, $(1, 1)$,
lies at squared distance 1 from both centroids of the first codebook; its
second block, $(0, 0)$, at 2 and 1 from those of the second. With these four
numbers in a table $T$, the squared distance from $\mathbf{y}$ to the code is
$T\_1[0] + T\_2[1] = 1 + 1 = 2$, read off in two look-ups without decoding
anything. The exact squared distance to $\mathbf{x}$ is 1.30.

![Product quantization and the inverted file. Left: the hand case with $m = 4$, $M = 2$ and $K = 2$. Each block of $\mathbf{x}$ is replaced by the index of its nearest centroid (squared distances beside the centroids), so the code is $(0, 1)$. For the question $\mathbf{y}$, the table $T\_j[i]$ holds the squared distance from each block of $\mathbf{y}$ to each centroid, and the distance to the code is the sum of the two entries the code selects. Right: k-means cuts the plane into $n\_{\textrm{list}} = 8$ cells (centroids as diamonds); the question scans the points of its $n\_{\textrm{probe}} = 2$ nearest cells (shaded) and misses its nearest point, which lies just across a border.](img/mdl-lm-encoders-ivf-pq.svg)

<a id="fig_lm_ivf_pq" name="fig_lm_ivf_pq"></a>

The look-ups work in general, because a squared distance is a sum over
coordinates and therefore over blocks. For a question $\mathbf{y}$, kept
exact,

$$
\\|\mathbf{y} - \hat{\mathbf{x}}\\|^2 = \sum\_{j=1}^{M} \big\\|\mathbf{y}^{(j)} - \mathbf{c}\_{j,i\_j}\big\\|^2 = \sum\_{j=1}^{M} T\_j[i\_j].
$$

<p align="right">(19.4.3)</p>

<a id="eq_lm_adc" name="eq_lm_adc"></a>

The table $T\_j[i] = \\|\mathbf{y}^{(j)} - \mathbf{c}\_{j,i}\\|^2$ has $MK$
entries and depends only on the question, so it is built once per question
with $Km$ multiply-adds, the cost of 256 exact distances at $K = 256$; after
that each code costs $M$ look-ups, whatever $m$ is. Only the stored vectors
are quantized, hence the name *asymmetric distance computation*. At
$m = 1{,}024$, $M = 64$ and $K = 256$ a code takes 64 bytes against 4,096 in
float32, plus 1 MiB of codebooks for the whole collection.

How wrong is the distance? Write $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$
for the quantization error. The triangle inequality bounds the error for
every question at once,

$$
\big|\\, \\|\mathbf{y} - \mathbf{x}\\| - \\|\mathbf{y} - \hat{\mathbf{x}}\\| \\,\big| \le \\|\mathbf{e}\\|,
$$

so a vector that is quantized well is ranked well. In the hand case the
error of the distance, $|\sqrt{1.30} - \sqrt{2}| = 0.27$, stays below
$\\|\mathbf{e}\\| = \sqrt{0.10} = 0.32$. Like the distance, $\\|\mathbf{e}\\|^2$
is a sum over blocks, so the mean squared error of the quantizer is the sum
of the distortions of its $M$ codebooks, each minimized by its own k-means.

On average we can say more. Substituting
$\mathbf{y} - \mathbf{x} = (\mathbf{y} - \hat{\mathbf{x}}) - \mathbf{e}$ gives

$$
\\|\mathbf{y} - \mathbf{x}\\|^2 = \\|\mathbf{y} - \hat{\mathbf{x}}\\|^2 - 2\\,(\mathbf{y} - \hat{\mathbf{x}})^\top \mathbf{e} + \\|\mathbf{e}\\|^2.
$$

At convergence each centroid is the mean of its cell, so each block of
$\mathbf{e}$ has mean zero in every cell of its codebook. Two things follow.
Each block of $\hat{\mathbf{x}}$ is constant within a cell, so
$\hat{\mathbf{x}}^\top \mathbf{e}$ averages to zero; and for a question
independent of $\mathbf{x}$, so does $\mathbf{y}^\top \mathbf{e}$. The middle
term therefore vanishes on average. Averaged over the stored vectors, the
asymmetric distance is smaller than the true squared distance by the mean
distortion, and by the same amount for every question. A single pair can go
either way: the hand case overestimates. A shift that is the same for every
vector would leave the ranking alone. What reorders neighbors is the part
that changes from vector to vector: the cross term, which averages to zero
but not for each vector, and $\\|\mathbf{e}\\|^2$. The bound limits both
together: two neighbors closer together than their quantization errors can
swap places.

A product quantizer compresses each vector as a low-rank approximation does
([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)), but where a rank-$r$ approximation projects
every vector onto one shared subspace, the quantizer picks for each block one
of finitely many points: its reconstructions form a grid, not a subspace.
`ProductQuantizer` fits one codebook per block and stores each index in a
byte. Its arguments follow Faiss: `m` is the number of blocks, our $M$, and
`nbits` is $\log\_2 K$.

<a id="retrieval-pq-def" name="retrieval-pq-def"></a>

```python
%%tab pytorch
#@save
class ProductQuantizer:
    """Product quantization: a vector of d coordinates is cut into m
    sub-vectors, each replaced by the index of the nearest of 2^nbits
    centroids of its own k-means codebook (one byte per sub-vector here).
    A query's squared distances to all codes are sums of m entries of a
    table computed once per query: the asymmetric distance."""
    def __init__(self, m, nbits=8):
        if not 1 <= nbits <= 8:
            raise ValueError('codes are stored as one byte per sub-vector')
        self.m, self.nbits = m, nbits

    def _split(self, X):  # (..., d) -> (..., m, d / m)
        X = torch.as_tensor(X, dtype=torch.float32)
        if X.shape[-1] % self.m:
            raise ValueError(f'{X.shape[-1]} coordinates in {self.m} parts')
        return X.reshape(*X.shape[:-1], self.m, X.shape[-1] // self.m)

    def fit(self, X, n_iter=20, seed=0):
        S = self._split(X)
        self.codebooks = torch.stack([d2l.kmeans(  # (m, 2^nbits, d / m)
            S[:, j], 2 ** self.nbits, n_iter, seed)[0] for j in range(self.m)])
        return self

    def encode(self, X):
        """Codes (N, m), uint8: the nearest centroid of each sub-vector."""
        S, c2 = self._split(X), (self.codebooks ** 2).sum(-1)
        return torch.cat([(c2 - 2 * torch.einsum(
            'nmd,mkd->nmk', block, self.codebooks)).argmin(-1)
                          for block in S.split(1024)]).to(torch.uint8)

    def decode(self, codes):
        """The reconstructions x-hat (N, d) of codes."""
        codes = torch.as_tensor(codes).long()
        return self.codebooks[torch.arange(self.m), codes].flatten(1)

    def adc_table(self, q):
        """(m, 2^nbits) squared distances of q's sub-vectors to the
        centroids."""
        return ((self._split(q)[:, None, :] - self.codebooks) ** 2).sum(-1)

    def adc_search(self, q, codes, k):
        """(distances, ids) of the k codes nearest to the query q, or to
        each row of q, by m table look-ups per code."""
        q = torch.as_tensor(q, dtype=torch.float32)
        codes = torch.as_tensor(codes).long()  # a no-op if already int64
        if q.ndim == 2:
            out = [self.adc_search(row, codes, k) for row in q]
            return tuple(torch.stack(t) for t in zip(*out))
        d = self.adc_table(q)[torch.arange(self.m), codes].sum(1)
        top = d.topk(min(k, len(d)), largest=False)
        return top.values, top.indices
```

The cell checks the hand case, then five claims on 20,000 points from a
mixture of 16 Gaussians in 64 dimensions, synthetic data whose structure we
know and small enough to check pair by pair, with $M = 8$ and $K = 256$:
(1) the table gives the distance to the reconstruction; (2) the bound
holds; (3) $\mathbf{y}^\top \mathbf{e}$ and $\hat{\mathbf{x}}^\top \mathbf{e}$
average to zero; (4) Faiss, given
our codebooks, assigns our codes; (5) the distortion is the sum of the
blocks' distortions.

<a id="retrieval-pq-check" name="retrieval-pq-check"></a>

```python
%%tab pytorch
pq = d2l.ProductQuantizer(2, nbits=1)  # m = 4, M = 2, K = 2, set by hand
pq.codebooks = torch.tensor([[[1., 0.], [0., 1.]], [[1., 1.], [-1., 0.]]])
x, y = torch.tensor([[0.9, 0.2, -0.8, 0.1]]), torch.tensor([1., 1., 0., 0.])
code = pq.encode(x)
x_hat, table = pq.decode(code), pq.adc_table(y)
adc_hand = table[torch.arange(2), code[0].long()].sum()  # two look-ups
print(f'code {code[0].tolist()}, x_hat {x_hat[0].tolist()}')
print(pd.DataFrame(table.numpy(), index=['j = 1', 'j = 2'],
                   columns=['i = 0', 'i = 1']))
print(f'ADC {adc_hand:.2f}; |y - x_hat|^2 {((y - x_hat) ** 2).sum():.2f}; '
      f'|y - x|^2 {((y - x) ** 2).sum():.2f}; |d - d_A| '
      f'{abs((y - x).norm() - (y - x_hat).norm()):.3f} <= |x - x_hat| '
      f'{(x - x_hat).norm():.3f}')
rng = np.random.default_rng(0)  # 16 Gaussians in R^64
mu = 2 * rng.standard_normal((16, 64))
draw = lambda n: torch.tensor(mu[rng.integers(16, size=n)]
                              + rng.standard_normal((n, 64)))
Xg, Yg = draw(20_000).float(), draw(1_000).float()
pq = d2l.ProductQuantizer(8, nbits=8).fit(Xg)
codes = pq.encode(Xg)
Xh = pq.decode(codes)
adc = torch.stack([pq.adc_table(y)[torch.arange(8), codes.long()].sum(1)
                   for y in Yg[:20]]).double()  # (20 queries, all codes)
exact = ((Yg[:20, None].double() - Xh.double()) ** 2).sum(-1)
print(f'(1) table against reconstruction distances: largest relative '
      f'difference {((adc - exact).abs() / exact).max():.1e}')
qi, xi = rng.integers(1_000, size=10**5), rng.integers(20_000, size=10**5)
Y, X0, X1 = Yg.double()[qi], Xg.double()[xi], Xh.double()[xi]
gap = ((Y - X0).norm(dim=1) - (Y - X1).norm(dim=1)).abs()
print(f'(2) |d - d_A| <= |x - x_hat| on {len(qi):,} pairs: '
      f'{(gap <= (X0 - X1).norm(dim=1) + 1e-9).float().mean():.4f}')
se = lambda v: v.std() / len(v) ** 0.5  # standard error of a mean
cross, own = (Y * (X0 - X1)).sum(1), (X1 * (X0 - X1)).sum(1)
print(f'(3) mean (standard error) of y^T e {cross.mean():.4f} '
      f'({se(cross):.4f}), of x_hat^T e {own.mean():.4f} ({se(own):.4f})')
fpq = faiss.IndexPQ(64, 8, 8)
faiss.copy_array_to_vector(pq.codebooks.numpy().ravel(), fpq.pq.centroids)
fpq.is_trained = True
same = (fpq.sa_encode(Xg.numpy()) == codes.numpy()).all(1).mean()
print(f'(4) Faiss codes with our codebooks equal ours for {same:.4f} of '
      f'the vectors')
err2 = ((Xg - Xh) ** 2).double()  # (N, 64): squared error per coordinate
blocks = err2.reshape(-1, 8, 8).sum(-1).mean(0)  # each block's distortion
print(f'(5) mean |e|^2 {err2.sum(1).mean():.3f} = sum of the 8 blocks\' '
      f'distortions {blocks.sum():.3f}\n    ('
      + ', '.join(f'{b:.2f}' for b in blocks) + ')')
assert abs(adc_hand - 2.0) < 1e-6
assert ((adc - exact).abs() / exact).max() < 1e-5
assert bool((gap <= (X0 - X1).norm(dim=1) + 1e-9).all())
assert abs(cross.mean()) < 3 * se(cross) and abs(own.mean()) < 3 * se(own)
assert same >= 0.999
assert abs(err2.sum(1).mean() - blocks.sum()) < 1e-9 * blocks.sum()
```

All five hold. Table and reconstruction distances agree to
$2 \times 10^{-7}$ relative, the bound holds on every pair, and the means
of $\mathbf{y}^\top \mathbf{e}$ and $\hat{\mathbf{x}}^\top \mathbf{e}$ lie
within about one standard error of zero, where noise alone would put them. Faiss assigns our codes to every vector. The mean
squared error, about 36, is the sum of eight block distortions of about
4.5; set against 64, the mean squared distance of a point from its own
Gaussian's center, it says that the codes keep the cluster and lose much of
the position within it.

The two indexes combine. *IVF-PQ* stores, in each cell of an inverted file,
the codes of its vectors' offsets from the cell's centroid. A question
probes $n\_{\text{probe}}$ cells as before and scores the codes of each with a
table built for its own offset from that cell's centroid. Each vector then
costs its code and an 8-byte id; the coarse centroids and the codebooks are
shared by the whole collection. The offsets are shorter than the vectors,
so the same codebooks quantize them with a smaller error. There is a cost,
though, and it is easy to overlook. Two close vectors often share the code
of a block, and then they share its reconstruction: in that block the
comparison between them errs by no more than their own small difference.
Plain codes give close vectors this sharing wherever they lie. Offsets give
it only to neighbors in the same cell; two neighbors on either side of a
border are coded from different centroids, and their errors are
independent. Which effect wins depends on how many cells a question's
neighbors are spread over, and we will measure both.

#### Navigable Small-World Graphs <a id="navigable-small-world-graphs" name="navigable-small-world-graphs"></a>

The third index needs no cells. Link every vector to a few near neighbors
and search by walking: start somewhere, move to whichever neighbor is closest
to the question, and stop when none is closer. On a well-built graph a few
dozen steps cross millions of vectors, as a short chain of acquaintances
connects two strangers. The walk can also stop too early, at a vector that
is closer to the question than all of its own neighbors but is not the
nearest overall.

A walk that starts far from the question needs many short steps.
*Hierarchical navigable small-world graphs* (HNSW) (Malkov & Yashunin, 2020) therefore add layers. Every vector is on the
bottom layer, and a random subset that shrinks geometrically is also on the
layers above, where the links are long. A search crosses the collection on
the top layer and refines its answer at the bottom.

Three knobs set the graph. Each vector keeps up to 32 links per layer here
(Faiss's parameter `M`), and up to twice that at the bottom. The builder
keeps $\mathit{efConstruction}$ candidates while choosing links. A search
keeps not one current vector at the bottom layer but a list of
$\mathit{efSearch}$ candidates, so it can step back from a dead end; a
longer list finds more of the true neighbors and takes longer. The first
two knobs can be looked up when needed; $\mathit{efSearch}$ is the one a
user turns, at search time and without rebuilding. The links are 4-byte
ids, so 64 of them add 256 bytes per vector at the bottom layer, a little
more with the layers above, next to the 4,096 bytes of the vector itself. A graph needs
about as much memory as a flat index.

#### Measuring the Indexes <a id="measuring-the-indexes" name="measuring-the-indexes"></a>

To see an index at work we need more vectors than the book has. The stress
collection adds to the book's chunk vectors about 62,500 Wikipedia passages
from Natural Questions, the pairs of search questions and passages that
[Section 19.3](#sec_lm_text_embeddings) trained on; they come from the pairs its
contrastive training did not use. The same model embeds them, and 1,000 of
their questions serve as timed queries. The off-topic passages enlarge the
haystack without making the book's questions harder: the collection tests
whether an index finds the exact nearest neighbors, not how hard retrieval
is.

<a id="retrieval-stress" name="retrieval-stress"></a>

```python
%%tab pytorch
if 'ret-stress-emb' in RERUN:
    nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
    rows = np.random.default_rng(0).permutation(len(nq))[20_000:]
    passages = list(dict.fromkeys(nq.answer.iloc[rows]))  # distinct, in order
    at = {p: j for j, p in enumerate(passages)}
    pick = rows[np.random.default_rng(0).choice(len(rows), N_NQ_QUERIES,
                                                replace=False)]
    encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                               dtype=DTYPE)
    P = d2l.embed_texts(*encoder, passages, pooling=QUERY['pooling'],
                        max_len=512)
    Q = embed_queries(encoder, nq['query'].iloc[pick].tolist(), NQ_TASK)
    del encoder
    d2l.lm_free()
    d2l.lm_save_rerun(ARTIFACTS['ret-stress-emb'][1], lambda path: np.savez(
        path, X=np.concatenate([X.cpu().numpy(), P.half().numpy()]),
        ids=np.array(FULL.ids + [f'nq:{j}' for j in range(len(passages))]),
        Q=Q.half().numpy(), q_gold=np.array([len(FULL) + at[p] for p in
                                             nq.answer.iloc[pick]]),
        config=json.dumps(CONFIG['ret-stress-emb'])))
with np.load(result_path('ret-stress-emb')) as Z:
    assert json.loads(str(Z['config'])) == json.loads(json.dumps(
        CONFIG['ret-stress-emb'])), 'D2L_RERUN=ret-stress-emb'
    XS, STRESS_IDS = Z['X'][:STRESS_N].astype(np.float32), Z['ids'][:STRESS_N]
    QS = Z['Q'].astype(np.float32)
    book_diff = np.abs(Z['X'][:len(FULL)].astype(np.float32)
                       - X.float().cpu().numpy()).max()
assert book_diff == 0, 'the stress file holds other book chunk vectors'
QD = Q_DEV.numpy()
print(f'{len(XS):,} vectors of {XS.shape[1]} coordinates '
      f'({XS.nbytes / 2**20:,.0f} MiB in float32), '
      f'{np.mean(np.char.startswith(STRESS_IDS, "sec512:")):.3f} of them '
      f'book chunks;\n  {len(QS):,} timed questions; book vectors differ from '
      f'the chunk vectors by at most {book_diff:.1e}')
```

The collection holds 67,853 vectors, 265 MiB in float32. For every index
along its knob, the next cell measures two kinds of recall.
*Recall against exact search* is the share of the exact ten nearest
neighbors that the index returns for the 1,000 timed questions; it
measures the index. *Task recall* is the Recall@10 of the 220 dev questions
searched among all 67,853 vectors; it measures what a reader of the results
sees. The cell also records the median (p50) and 95th-percentile latency of
one-question searches on one CPU thread, and the bytes per vector.

The inverted files have 1,024 cells, close to $\sqrt{16 N}$, the count that
minimizes the vectors compared at 16 probes (an exercise derives it). IVF-PQ
stores 64-byte codes, built with three k-means seeds, and 32-byte ones. The
rows marked "ours" give the recall of `IVFIndex` and of `ProductQuantizer`
scanning all codes; their latencies are those of plain PyTorch code, and
for the quantizer of a scan of every code, not of the methods.

<a id="retrieval-ann" name="retrieval-ann"></a>

```python
%%tab pytorch
d = XS.shape[1]
exact = faiss.IndexFlatL2(d)
exact.add(XS)
TRUE = exact.search(QS, 10)[1]  # the exact ten nearest of each question
ROWS = []

def threads(n):
    faiss.omp_set_num_threads(n)
    torch.set_num_threads(n)

def build(key, data, seed=0):
    """A Faiss index from its factory string, trained and filled with data
    (k-means seeded), and its build seconds."""
    threads(BUILD_THREADS)
    t0 = time.perf_counter()
    index = faiss.index_factory(data.shape[1], key)
    if key.startswith('IVF'):
        faiss.extract_index_ivf(index).cp.seed = seed
        if 'PQ' in key:
            index.pq.cp.seed = seed
    if key.startswith('HNSW'):
        index.hnsw.efConstruction = EF_CONSTRUCTION
    index.train(data)
    index.add(data)
    return index, time.perf_counter() - t0

def latency(search, Q):
    """p50 and p95 (ms) of one-question searches on one thread, after
    warm-up searches with the dev questions."""
    threads(1)
    for q in QD[:N_WARM]:
        search(q[None])
    t = []
    for q in Q:
        t0 = time.perf_counter()
        search(q[None])
        t.append(time.perf_counter() - t0)
    threads(BUILD_THREADS)
    return np.median(t) * 1e3, np.percentile(t, 95) * 1e3

def overlap(found, true):
    """Recall@10 against exact search: the share of the true ten found."""
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])

def record(family, knob, search, code_bytes, index_bytes, build_s, seed=0):
    """Recall against exact search, dev Recall@10, and one-thread latency."""
    threads(BUILD_THREADS)
    task = d2l.retrieval_metrics([[STRESS_IDS[i] for i in r if i >= 0]
                                  for r in search(QD)[1]], GOLD, ks=(10,))
    p50, p95 = latency(search, QS)
    ROWS.append(dict(family=family, knob=knob, seed=seed,
                     recall=overlap(search(QS)[1], TRUE),
                     task_recall=task['recall@10'].mean(), p50=p50, p95=p95,
                     code_bytes=code_bytes, index_bytes=index_bytes,
                     build_s=build_s))

def size(index):
    return len(faiss.serialize_index(index)) / index.ntotal

index, t = build('Flat', XS)
record('flat', '', lambda Q: index.search(Q, 10), 4 * d, size(index), t)
for fam, key, code in [('IVF-Flat', f'IVF{NLIST},Flat', 4 * d)] + [
        (f'IVF-PQ{M_}', f'IVF{NLIST},PQ{M_}', M_) for M_ in PQ_MS]:
    for seed in (PQ_SEEDS if fam == f'IVF-PQ{PQ_MS[0]}' else PQ_SEEDS[:1]):
        index, t = build(key, XS, seed)
        for p in (NPROBES if seed == PQ_SEEDS[0] else (16,)):
            faiss.extract_index_ivf(index).nprobe = p
            record(fam, f'nprobe {p}', lambda Q: index.search(Q, 10), code,
                   size(index), t, seed)
if STRESS_N is None:  # the reduced path builds no graph
    index, t = build(f'HNSW{HNSW_M}', XS)
    for ef in EF_SEARCHES:
        index.hnsw.efSearch = ef
        record(f'HNSW{HNSW_M}', f'efSearch {ef}',
               lambda Q: index.search(Q, 10), 4 * d, size(index), t)
threads(BUILD_THREADS)
t0 = time.perf_counter()
ivf = d2l.IVFIndex(NLIST, nprobe=16)
ivf.train(XS)
ivf.add(XS)
record('IVF-Flat (ours)', 'nprobe 16', lambda Q: [
    a.numpy() for a in ivf.search(Q, 10)], 4 * d, (ivf.X.numel() * 4 + len(
        ivf.ids) * 8 + ivf.centroids.numel() * 4) / len(XS),
       time.perf_counter() - t0)
t0 = time.perf_counter()
pq = d2l.ProductQuantizer(PQ_MS[0]).fit(XS)
codes = pq.encode(XS)  # one byte per sub-vector
idx = codes.long()  # the table look-ups take int64: converted once
record(f'PQ{PQ_MS[0]} (ours)', 'all codes', lambda Q: [
    a.numpy() for a in pq.adc_search(Q, idx, 10)], PQ_MS[0], (
        codes.numel() + pq.codebooks.numel() * 4) / len(XS),
       time.perf_counter() - t0)
if GPU:  # every question at once: a batched point, not a batch-1 latency
    XG = torch.from_numpy(XS).cuda()
    QG = torch.from_numpy(QS).cuda()
    secs = scan_seconds(QG, XG, reps=20)
    found = (QG @ XG.T).topk(10, dim=1).indices.cpu().numpy()
    ROWS.append(dict(family='flat, GPU, batched', knob=f'{len(QS)} at once',
                     seed=0, recall=overlap(found, TRUE),
                     p50=secs / len(QS) * 1e3, code_bytes=4 * d))
    del XG, QG
TABLE = pd.DataFrame(ROWS)
show_machine(machine())
print(TABLE.round({'recall': 4, 'task_recall': 4, 'p50': 4, 'p95': 4,
                   'index_bytes': 1, 'build_s': 1}).rename(columns={
    'task_recall': 'task rec.', 'code_bytes': 'code B',
    'index_bytes': 'index B', 'build_s': 'build s'}).to_string(index=False))
seeds = TABLE[(TABLE.family == f'IVF-PQ{PQ_MS[0]}') & (TABLE.knob ==
                                                        'nprobe 16')]
print(f'IVF-PQ{PQ_MS[0]}, nprobe 16, k-means seeds {list(seeds.seed)}: '
      f'recall {seeds.recall.min():.3f} to {seeds.recall.max():.3f}')
if 'ret-ann' in RERUN:
    write_result('ret-ann', rows=json.loads(TABLE.to_json(orient='records')))
reg = read_result('ret-ann', strict=False)
if reg is None:  # e.g. the reduced path, STRESS_N set
    print(f'the stored table was made with other settings than these '
          f'(N = {len(XS):,}, {NLIST} cells): no comparison')
else:
    reg = pd.DataFrame(reg['rows'])
    both = TABLE.merge(reg, on=['family', 'knob', 'seed'],
                       suffixes=('', '_reg'))
    both['recall_diff'] = (both.recall - both.recall_reg).abs()
    both['p50_ratio'] = both.p50 / both.p50_reg
    print(both.groupby('family', sort=False).agg(
        largest_recall_difference=('recall_diff', 'max'),
        median_p50_live_over_stored=('p50_ratio', 'median')).round(3))
```

The inverted file does what the count predicts. At 16 probes it compares
about $1{,}024 + 16 \times 66 \approx 2{,}100$ vectors instead of 67,853, 33
times fewer, and runs about 35 times faster than the flat scan, about
0.4 ms against 16 ms. It loses recall: it returns 0.85 of the exact
neighbors at 16 probes, our `IVFIndex` as much as Faiss's, and 0.94 at 64.
The stored table agrees with this run, with the same recalls and latencies
within about 10%.

Product quantization trades recall for memory. IVF-PQ stores 149 bytes per
vector: the 64-byte code, the 8-byte id and, spread over this collection,
62 bytes of coarse centroids and 15 of codebooks. That is 27 times less than
the flat index, but recall against exact search stalls near 0.6: 0.59 to
0.60 at 16 probes across three k-means seeds, and only 0.62 at 64. Codes of
32 bytes lose clearly more (0.52 against about 0.6, well outside the spread
of the seeds). These are the swaps the bound allowed: neighbors that lie
closer together than their quantization errors. One row does not fit,
though. Our `ProductQuantizer`, which codes the vectors themselves and
scans every code, reaches 0.69, more than IVF-PQ at any number of probes,
although IVF-PQ codes the shorter offsets and should make the smaller
errors.

Is the probing to blame, or the coding? Sixty-four probes still stop at
0.62, which already points at the coding. The next cell settles it. It
builds IVF-PQ with 64-byte codes for 1 to 1,024 cells and probes every
cell, so that no neighbor is missed for lying in an unprobed cell; one
cell is plain product quantization. For each it prints recall against
exact search, the mean squared error $\\|\mathbf{e}\\|^2$ of the codes, and
the share of each question's ten exact neighbors that lie in the cell of
the nearest one.

<a id="retrieval-ivfpq-cells" name="retrieval-ivfpq-cells"></a>

```python
%%tab pytorch
cells_rows = []
for nlist in [1] + [n for n in (16, 64, 256) if n < NLIST] + [NLIST]:
    key = f'PQ{PQ_MS[0]}' if nlist == 1 else f'IVF{nlist},PQ{PQ_MS[0]}'
    index, t = build(key, XS)
    if nlist > 1:  # every cell probed: the coding is all that differs
        faiss.extract_index_ivf(index).nprobe = nlist
        cell = faiss.extract_index_ivf(index).quantizer.search(XS, 1)[1][:, 0]
    else:
        cell = np.zeros(len(XS), dtype=int)
    err = ((XS - index.sa_decode(index.sa_encode(XS))) ** 2).sum(1).mean()
    cells_rows.append({'cells': nlist, 'vectors per cell': len(XS) // nlist,
                       'recall': overlap(index.search(QS, 10)[1], TRUE),
                       'mean |e|^2': err, 'top 10 in the cell of the 1st':
                       (cell[TRUE] == cell[TRUE[:, :1]]).mean()})
print(f'PQ{PQ_MS[0]} codes; residual codes in every cell, all cells probed')
print(pd.DataFrame(cells_rows).round(3).to_string(index=False))
```

The offsets keep their promise: as the cells shrink, the mean squared error
of the codes falls from 0.41 to 0.30. Recall moves the other way, from 0.70
with one cell to 0.63 with 1,024, although every cell is probed. The last
column explains it. With one cell, every pair of neighbors is coded the
same way, and two close vectors that share a block's code share its
reconstruction: in that block their comparison errs by no more than their
own small difference. At 1,024 cells only about half of a question's ten
exact neighbors lie in the cell of the nearest one. The other half are
coded against other centroids, and their errors become independent. A
smaller error helps little once it stops being shared. Probing
all 1,024 cells lifts recall only to 0.63, from 0.62 at 64 probes: what
IVF-PQ loses against plain codes on this collection is lost in the coding,
not in the probing.

Whatever the codes lose, the usual repair rescores the best hundred
candidates with exact vectors kept on disk. (The rescoring of binary
vectors in [Smaller Vectors](#subsec_lm_emb_compress) was a cheaper cousin: it used
the exact question but kept the passages at one bit.)

The graph wins at this size. HNSW returns 0.97 of the exact neighbors at
$\mathit{efSearch} = 32$ in about 0.3 ms, and 0.998 at 256 in under 2 ms, for
272 bytes per vector beyond the vector itself, nearly all of it links, and
about 15 s of building with eight threads.

Task recall drops far less, because it needs one relevant chunk among ten
where recall against exact search counts all ten neighbors. IVF-Flat at 16
probes misses 15% of the exact neighbors and loses only about 0.02 of task
recall. IVF-PQ64 misses 40% and loses between 0.05 and 0.09, depending on
the k-means seed. Recall against exact search measures the index, and task
recall what a user notices.

<a id="retrieval-tradeoff" name="retrieval-tradeoff"></a>

```python
%%tab pytorch
PLOT = TABLE[(TABLE.seed == 0) & ~TABLE.family.str.contains('batched')]
families = list(PLOT.family.unique())
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, col, label in zip(axes, ('recall', 'task_recall'), (
        'Recall@10 against exact search', 'dev Recall@10 (task)')):
    lines = [PLOT[PLOT.family == f] for f in families]
    d2l.plot([t.p50.tolist() for t in lines], [t[col].tolist() for t in lines],
             'p50 latency (ms), one question', label, xscale='log',
             legend=families if col == 'task_recall' else None, axes=ax,
             fmts=[f'C{i}-' for i in range(len(lines))],
             legend_loc='lower right')
    for i, t in enumerate(lines):
        ax.scatter(t.p50, t[col], s=10 + 150 * t.code_bytes / (4 * d),
                   color=f'C{i}', alpha=0.6)
```

In the left panel HNSW lies above every other curve at every latency it
reaches, and IVF-PQ, with the smallest markers, flattens out at low recall.
In the right panel most curves climb to within a few points of the flat
scan's 0.99 at a fraction of its latency. The last cell picks, among the
one-thread searches, the fastest that returns at least 0.95 of the exact
neighbors, and sets it against the flat scan.

<a id="retrieval-crossover" name="retrieval-crossover"></a>

```python
%%tab pytorch
cpu = TABLE[~TABLE.family.str.contains('batched') & (TABLE.seed == 0)]
good = cpu[cpu.recall >= 0.95].sort_values('p50')
flat = cpu[cpu.family == 'flat'].iloc[0]
hnsw = good[good.family == f'HNSW{HNSW_M}'].head(1)
for _, r in hnsw.iterrows():  # the fastest HNSW search with recall >= 0.95
    print(f'{r.family}, {r.knob}: recall {r.recall:.3f} at p50 {r.p50:.3f} ms;'
          f' flat scan {flat.p50:.2f} ms, {flat.p50 / r.p50:.2g} times longer')
if hnsw.empty:
    print(f'no HNSW{HNSW_M} search reaches recall 0.95' if STRESS_N is None
          else 'no HNSW graph on the reduced path')
print(f'fastest configuration with recall >= 0.95 at N = {len(XS):,}: '
      f'{good.iloc[0].family}' + (f', {good.iloc[0].knob}'
                                 if good.iloc[0].knob else ''))
```

The cell picks HNSW at $\mathit{efSearch} = 32$, about 50 times faster than
the flat scan on the same thread. Which index is right depends on the
machine and on how the questions arrive. For a CPU
that answers one question at a time and has memory for the vectors, a graph
is the right index. When questions arrive in batches and the vectors fit on
a GPU, about ten million of them in 24 GB at float16, the exact scan is the
right index. The GPU scanned all 1,000 timed questions at 0.005 ms each and
returned 0.9994 of the exact neighbors; the shortfall is float16 rounding,
which leaves the vectors not quite of unit length, so inner product and
distance order a few near-ties differently. And when memory is the limit,
IVF-PQ keeps a billion vectors in 64 GB of codes instead of 4 TB of
float32.

### The Book Retriever <a id="subsec_lm_book_retriever" name="subsec_lm_book_retriever"></a>

Everything above now becomes the retriever that the rest of this part calls.
BM25 runs over the sparse view with the parameters chosen on training
questions. The embedder scans the stored chunk vectors exactly, because
at 5,324 chunks no index is faster, and RRF with $k = 60$, which needs no
tuned weight, fuses the two lists. The reranker is off unless the retriever
is given one and a search sets `rerank_k`, as it adds about a quarter of a
second to every search. With `index='hnsw'` or `'ivfpq'` a Faiss index is built on first
use. The embedder is one constant shared by the retriever and later
chapters.

<a id="retrieval-default-embedder" name="retrieval-default-embedder"></a>

```python
%%tab pytorch
#@save
# The embedder that the retriever, this chapter and later chapters use
DEFAULT_EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
```

A search returns `Hit` records: the chunk id, the final score and rank, the
text and heading path, and the score of every stage, so a caller can see why a
chunk was found.

<a id="retrieval-retriever-def" name="retrieval-retriever-def"></a>

```python
%%tab pytorch
#@save
Hit = collections.namedtuple('Hit',
                             'chunk_id score rank text heading_path scores')

#@save
class BookRetriever:
    """Hybrid retrieval over the book corpus: BM25 over the 'sparse' view
    and a dense embedder over the 'dense' view, fused by reciprocal rank,
    optionally reranked by a yes/no reranker (which reads the 'dense' view
    with the embedder's instruction, BOOK_TASK). dense=None gives a
    BM25-only retriever; index 'flat' scans all chunk vectors, 'hnsw' and
    'ivfpq' build Faiss indexes on first use."""
    # BM25 parameters chosen on the book's training questions
    BM25_PARAMS = dict(k1=1.2, b=0.9, split_identifiers=True)

    def __init__(self, corpus=None, dense=DEFAULT_EMBEDDER, index='flat',
                 reranker=None, fusion='rrf', rrf_k=60, device=None,
                 cache=True, bm25_params=None):
        if fusion != 'rrf' or index not in ('flat', 'hnsw', 'ivfpq'):
            raise ValueError(f'fusion {fusion!r} or index {index!r}')
        self.corpus = d2l.book_corpus() if corpus is None else corpus
        self.bm25_params = dict(self.BM25_PARAMS if bm25_params is None
                                else bm25_params)
        p = self.bm25_params
        self.bm25 = d2l.BM25Index(
            [d2l.bm25_tokenize(t, p['split_identifiers'])
             for t in self.corpus.texts('sparse')], k1=p['k1'], b=p['b'])
        self.dense, self.index, self.reranker = dense, index, reranker
        self.rrf_k, self.cache = rrf_k, cache
        self.device = device or ('cuda' if torch.cuda.is_available()
                                 else 'cpu')
        self._X = self._ann = self._enc = self._rr = self._texts = None

    def _encoder(self):
        if self._enc is None:
            dtype = torch.bfloat16 if self.device != 'cpu' else torch.float32
            self._enc = d2l.load_encoder(
                self.dense, padding_side=d2l._EMBEDDERS[self.dense][
                    'padding_side'], dtype=dtype, device=self.device)
        return self._enc

    def chunk_vectors(self):
        """Unit vectors of the chunks (N, m), float16: the registered set
        for this embedder if there is one, else the local cache, else
        encoded now (and cached)."""
        if self._X is None:
            spec, c = d2l._EMBEDDERS[self.dense], self.corpus
            rev = d2l.HF_ENCODER_REVISIONS[self.dense]
            key = d2l._emb_cache_key(c.version, c.tag, 'dense', self.dense,
                                     rev, 1024, spec['pooling'], '')
            reg = d2l._R3_EMB_KEYS.get(self.dense)
            X = (np.load(d2l.download_keyed(reg)) if c.tag == 'sec512'
                 and reg in d2l.DATA_HUB else
                 d2l._emb_cache_load(key) if self.cache else None)
            if X is None:
                model, tok = self._encoder()
                X = d2l.embed_texts(model, tok, c.texts('dense'),
                                    pooling=spec['pooling'], max_len=1024,
                                    batch_size=16).half().numpy()
                if self.cache:
                    d2l._emb_cache_save(key, X)
            assert X.shape[0] == len(c), 'chunk vectors do not match corpus'
            self._X = torch.tensor(X, device=self.device)
        return self._X

    def _dense_search(self, queries, depth):
        spec = d2l._EMBEDDERS[self.dense]
        model, tok = self._encoder()
        Q = d2l.embed_texts(model, tok, [spec['query_format'].format(
            task=d2l.BOOK_TASK, query=q) for q in queries],
            pooling=spec['pooling'], max_len=512)
        X = self.chunk_vectors()
        if self.index == 'flat':
            S = (Q.to(X.device, X.dtype) @ X.T).float().cpu()
            s, i = S.topk(min(depth, len(X)), dim=1)
            return i.numpy(), s.numpy(), S.numpy()
        if self._ann is None:
            import faiss
            Xf = np.ascontiguousarray(X.float().cpu().numpy())
            m = Xf.shape[1]
            if self.index == 'hnsw':
                self._ann = faiss.IndexHNSWFlat(m, 32,
                                                faiss.METRIC_INNER_PRODUCT)
                self._ann.hnsw.efConstruction, self._ann.hnsw.efSearch = (
                    200, 128)
            else:
                nlist = max(1, len(Xf) // 64)
                self._ann = faiss.index_factory(
                    m, f'IVF{nlist},PQ64', faiss.METRIC_INNER_PRODUCT)
                if len(Xf) < 256 * 39:  # below what Faiss asks per codebook
                    print(f'IVF-PQ: codebooks of 256 centroids trained on '
                          f'{len(Xf):,} vectors')
                    self._ann.pq.cp.min_points_per_centroid = 1
                self._ann.train(Xf)
                self._ann.nprobe = 16
            self._ann.add(Xf)
        s, i = self._ann.search(np.ascontiguousarray(Q.numpy()), depth)
        keep = i >= 0  # Faiss pads with id -1 when it finds fewer
        return [r[k] for r, k in zip(i, keep)], [
            r[k] for r, k in zip(s, keep)], None

    def search_batch(self, queries, k=10, mode='hybrid', rerank_k=None):
        """search for each of several queries."""
        if mode not in ('bm25', 'dense', 'hybrid'):
            raise ValueError(f'mode {mode!r}')
        if self.dense is None:
            if mode == 'dense':
                raise ValueError('a BM25-only retriever has no dense mode')
            mode = 'bm25'
        if rerank_k and not self.reranker:
            raise ValueError('rerank_k needs a retriever with a reranker')
        depth = max(100, k, rerank_k or 0)
        p, ids = self.bm25_params, self.corpus.ids
        bm25 = [self.bm25.scores(d2l.bm25_tokenize(q, p['split_identifiers']))
                for q in queries]
        if mode != 'bm25':
            di, ds, dense_all = self._dense_search(queries, depth)
        out = []
        for j, q in enumerate(queries):
            stages = {'bm25': bm25[j]}
            bm_rank = np.argsort(-bm25[j], kind='stable')[:depth]
            if mode == 'bm25':
                ranked = [(int(i), float(bm25[j][i])) for i in bm_rank]
            else:
                dense_s = (dense_all[j] if dense_all is not None else
                           dict(zip(di[j].tolist(), ds[j].tolist())))
                stages['dense'] = dense_s
                if mode == 'dense':
                    ranked = list(zip(di[j].tolist(), ds[j].tolist()))
                else:
                    ranked = d2l.rrf_fuse([bm_rank.tolist(), di[j].tolist()],
                                          k=self.rrf_k)[:depth]
                    stages['rrf'] = dict(ranked)
            if rerank_k:
                if self._texts is None:
                    self._texts = self.corpus.texts('dense')
                top = [i for i, _ in ranked[:rerank_k]]
                pr = d2l.rerank_yes_no(*self._reranker(), q,
                                       [self._texts[i] for i in top],
                                       instruction=d2l.BOOK_TASK)
                stages['rerank'] = dict(zip(top, pr.tolist()))
                order = np.argsort(-pr, kind='stable')
                ranked = ([(top[o], float(pr[o])) for o in order]
                          + ranked[rerank_k:])  # the rest as fused
            hits = []
            for r, (i, s) in enumerate(ranked[:k], start=1):
                c = self.corpus.chunks[i]
                hits.append(d2l.Hit(c['id'], s, r, c['text'],
                                    c['heading_path'], {
                    name: float(v[i]) if not isinstance(v, dict)
                    else v.get(i) for name, v in stages.items()}))
            out.append(hits)
        return out

    def search(self, query, k=10, mode='hybrid', rerank_k=None):
        """The k best chunks for query as a list of Hit, best first; with
        rerank_k, the reranker reorders the first rerank_k of the fused
        ranking."""
        return self.search_batch([query], k, mode, rerank_k)[0]

    def _reranker(self):
        if self._rr is None:
            self._rr = d2l.load_hf(
                self.reranker,
                revision=d2l.HF_ENCODER_REVISIONS[self.reranker],
                device_map={'': self.device})
        return self._rr

    def release(self):
        """Free the GPU models (query encoder, reranker); a later search
        loads them again."""
        self._enc = self._rr = None
        d2l.lm_free()
```

We ask the retriever, with its defaults, the question of the chapter's
introduction: how does the book's old `load_array` helper decide whether to
shuffle? The raw encoder of [Section 19.3](#sec_lm_text_embeddings) missed its
passage. Besides the five hits, the cell prints the rank of the first
relevant chunk under BM25 alone, the embedder alone, and fusion.

<a id="retrieval-retriever" name="retrieval-retriever"></a>

```python
%%tab pytorch
retriever = BookRetriever()
item = next(q for q in DEV if q['qid'] == 'dev-0001')  # the introduction's
for h in retriever.search(item['question'], k=5):      # load_array question
    d2l.print_wrapped(f'{h.rank}. {h.chunk_id}\n   '
                      f'{" > ".join(h.heading_path)}\n   ' + ', '.join(
                          f'{k} {v:.3f}' for k, v in h.scores.items()
                          if v is not None), width=96)
gold = d2l.gold_chunk_ids(item, retriever.corpus)
first = {name: next((h.rank for h in retriever.search(
    item['question'], k=100, mode=mode) if h.chunk_id in gold), 'beyond 100')
         for name, mode in (('BM25', 'bm25'), ('embedder', 'dense'),
                            ('fusion', 'hybrid'))}
print(f'{len(gold)} relevant chunks; rank of the first: ' + ', '.join(
    f'{name} {r}' for name, r in first.items()))
retriever.release()
```

Fusion puts the relevant chunk first: the training utilities in the book's
section of utility functions. All three rankings put it first, but with
very different margins, and the difference is the identifier gap of the
comparison in miniature. BM25 ranks the chunk first by a wide margin, a
score of 25 against at most 15 for any other chunk, because the question
names `load_array` and `DataLoader`. The embedder puts it first by 0.001 in
cosine, just ahead of "A Loader for Every Epoch", a chunk about data
loaders in general: the near miss that the opening of this section feared.
One list alone gives a fused score of at most $1/61 \approx 0.016$. This
chunk's 0.033 is the $2/61$ of two first places. The other four hits are
about loading, of data or of saved weights, elsewhere in the book: on the
subject, and no use for this question.

A relevant chunk among the first ten is not yet an answer. Which chunks
should a language model read, in which order and how many of their tokens,
and when its answer comes back wrong, did retrieval fail or the reading?
[Section 19.5](#sec_lm_rag) hands these chunks to a generator and measures each
stage of the system on its own.

### Summary <a id="summary-4" name="summary-4"></a>

A retriever has to find the few passages that answer a question, quickly,
in a collection of any size. A word index ranked by BM25, which weighs
words by their rarity, and a vector index fail on different questions: on
the book, exactly one of the two succeeded on 5% of the questions.
On questions that involve code, BM25 ranked the relevant chunk higher.
Reciprocal-rank fusion merges the two lists from their ranks alone, and a
cross-encoder that reads question and chunk together reorders the top of
the merged list into the best ranking we measured, for about a quarter of a
second per question. When a collection outgrows the
exact scan, an approximate index gives up exactness. An inverted file scans
a few cells, product quantization stores a few bytes per vector and reads
distances from a table, and a layered graph walks to the neighbors, about
50 times faster than a one-thread scan in our measurements. Coding each
vector's offset from its cell's centroid makes the errors smaller and still
finds fewer neighbors, because close vectors in different cells no longer
share their errors. Recall against exact search overstates what a reader
loses.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. <a id="ex_lm_ret-pq-bytes" name="ex_lm_ret-pq-bytes"></a>**Bytes and look-ups.** A collection of $10^6$ passages is embedded with
   $m = 1{,}024$ coordinates.
    1. Compare the memory per vector of float16 storage with that of a
       product quantizer with $M = 64$ blocks and $K = 256$ centroids per
       codebook, and with $M = 128$ and $K = 16$. Include the codebooks,
       spread over the collection.
    1. Count the operations of one question under asymmetric distance
       computation: building the table and scanning every code. Below which
       $N$ does building the table cost more than scanning?
    1. Compare with the multiply-adds of an exact float16 scan of the same
       collection. Which of the two is limited by memory bandwidth on a CPU,
       and why are look-ups in a table of 16,384 entries fast?

1. <a id="ex_lm_ret-rrf" name="ex_lm_ret-rrf"></a>**Reciprocal-rank fusion by hand.**
    1. In two long lists, a chunk ranked $(1, 4)$ competes with a chunk
       ranked $(2, 2)$. Which wins at $k = 0$, and which at $k = 60$? What
       does a large $k$ reward?
    1. BM25 ranks three chunks $(a, b, c)$ and the embedder ranks them
       $(c, a, b)$. Compute the fused order of $a$, $b$ and $c$ at $k = 0$
       and at $k = 60$, and check it with `d2l.rrf_fuse`.
    1. Show that the order of RRF does not change when either retriever's
       scores are replaced by any strictly increasing function of them.
       Construct three chunks for which one outlying BM25 score changes the
       order of the z-scored weighted sum at $\lambda = 0.5$.

1. <a id="ex_lm_ret-ivf-cells" name="ex_lm_ret-ivf-cells"></a>**The number of cells.** With $N$ vectors in $n\_{\text{list}}$ cells of
   equal size, a question compares
   $n\_{\text{list}} + n\_{\text{probe}} N / n\_{\text{list}}$ vectors.
    1. Show that this is smallest at
       $n\_{\text{list}} = \sqrt{n\_{\text{probe}} N}$, and find the smallest
       cost.
    1. At $N = 10^6$ and $n\_{\text{probe}} = 16$, compare the smallest cost
       with the flat scan. Are the 1,024 cells of our stress index near the
       optimum for 16 probes?
    1. The cells of k-means are not of equal size. Which cells does a
       question tend to probe, and does that raise or lower the expected
       cost? Measure the cell sizes of the stress index and the number of
       vectors a question actually compares.
    1. The text blamed the low recall of IVF-PQ on neighbors that are coded
       against different centroids. Test the explanation: Faiss can code
       the vectors themselves inside the cells (set `by_residual = False`
       on the index returned by `faiss.extract_index_ivf` before training).
       At 1,024 cells, measure recall against exact search with both
       codings at 16 probes and with every cell probed. Predict the result
       first. Which coding wins, by how much, and does it fit the
       explanation?

1. <a id="ex_lm_ret-adc-bias" name="ex_lm_ret-adc-bias"></a>**The bias of asymmetric distances.** The text showed that for a
   question independent of the data, the asymmetric distance underestimates
   the squared distance on average by the mean distortion.
    1. Now let the question be one of the stored vectors, $\mathbf{y} =
       \mathbf{x}$. What do the exact and the asymmetric distance give, and
       which way is the error? Why does this matter when searching for
       near-duplicates of stored passages?
    1. Quantize the question too, and compare the expected error of this
       symmetric distance with that of the asymmetric one.
    1. Check both answers on the Gaussian mixture of the check cell.

1. <a id="ex_lm_ret-hnsw" name="ex_lm_ret-hnsw"></a>[code] **The knobs of the graph.** ● First predict, from how the walk
   stops, whether more links per layer should raise recall at a fixed
   $\mathit{efSearch}$, and what they should cost. Then, for HNSW on the
   stress collection, measure recall against exact search and p50 latency for
   $\mathit{efSearch} \in \\{16, 32, 64, 128, 256, 512\\}$ at 8, 16, 32 and 64
   links per layer (Faiss's `M`), and record the build time and the bytes
   per vector for each link count. Which reaches a recall of 0.95 at the
   lowest latency, what does it cost in memory and build time, and where
   was your prediction wrong?

1. <a id="ex_lm_ret-bm25-switches" name="ex_lm_ret-bm25-switches"></a>[code] **The switches of BM25.** On the training questions, splitting
   identifiers changes Recall@10 by less than 0.004 in every cell of the grid.
   Find the training questions whose first hit changes when splitting is
   turned off, at $k\_1 = 1.2$ and $b = 0.9$. How many are identifier
   questions, and which way do they move? Explain from their tokens why the
   average hides them.

1. <a id="ex_lm_ret-chunk-size" name="ex_lm_ret-chunk-size"></a>[code] **Chunk size and recall.** Recall@10 grows with the size of a
   chunk. Load the windows of 256 tokens without overlap,
   `d2l.book_corpus('fixed', size=256, overlap=0)`, and measure BM25's
   Recall@10 on the dev questions under these windows and under the section
   chunks, together with the number of tokens a reader of the first ten
   chunks would read. Which chunking "wins", and by which measure? Propose a
   comparison that is fair to both.

1. <a id="ex_lm_ret-open" name="ex_lm_ret-open"></a>[extended] **A row of your own.** ●● Do one of the following.
    1. Add a learned sparse retriever, SPLADE
       (Formal et al., 2021) (the released checkpoint
       `naver/splade-v3`), or a late-interaction retriever, ColBERT
       (Khattab & Zaharia, 2020) (`lightonai/GTE-ModernColBERT-v1`, built
       on ModernBERT), as a row of the comparison on the dev questions and
       as a point on the trade-off plot, with its index size per chunk.
    1. Design an index for a collection $10^4$ times larger than the stress
       collection, with a budget of 100 ms per question and 16 GB of memory.
       Estimate its recall from the measurements of this section, and say
       which measurement you would make first.

## Retrieval-Augmented Generation <a id="sec_lm_rag" name="sec_lm_rag"></a>

<!-- Judge calibration (resolved 2026-11-24, per Alex): the 4-bit judge is reported on
both sets. labels-v2 (100 Qwen3.5-9B answers, about $1.83 of OpenRouter calls) fails
the acceptance rule only through κ (3 consensus-wrong answers, all passed), and the
text reports it as measured; on the earlier set (labels-v1, its calibration half)
the judge passes the rule. Details: ch19/AUTHOR_DECISIONS.md. -->

In [Section 19.4](#sec_lm_retrieval) we built a retriever that finds, for nearly
every question about this book, a passage that answers it. Nobody asks a
question in order to receive a ranked list, however. The obvious next step
is to hand the passages to a language model and read its answer. So let us
wire the retriever to a generator, Qwen3.5-9B, and ask it what happens to
PyTorch modules kept in a plain Python list instead of `nn.Sequential`. The
passage that answers comes back first, and its last sentence reads "Modules
in a plain list stay unregistered, without any warning." The model writes
four fluent sentences about registration, cites the second and third
passages, and leaves out the one fact that the first passage adds: no
warning is raised. So the passage was there, at the top. Did the model skip
it, or did the passages it cited lead it elsewhere? Had the passage been
ranked tenth and left out of the prompt, the answer might read just the
same. How are we to tell these cases apart?

Systems of this kind are called *retrieval-augmented generation* (RAG),
after a 2020 paper that trained a retriever's query encoder together with a
generator (Lewis et al., 2020). Today the name covers any
pipeline that retrieves passages and places them in a prompt. Such a
pipeline is a chain of stages: a query is formed, passages are retrieved,
reordered, packed into a context and read by the generator. When the answer
is wrong, any stage may be at fault, and each stage needs a different
repair. One accuracy number cannot say which. The idea of this section and
the next is to locate a failure by measuring each stage on its own.

The pipeline itself is quickly built. Most of the work, and most of this
section, goes into the instruments: questions whose answers and source
passages we know, and a grader we have reason to trust. With both in hand we
measure a baseline between two bounds, a floor without passages and a
ceiling with only the passages that answer. [Section 19.6](#sec_lm_rag_fixes) then
changes one stage at a time and sorts the failures by the stage that caused
them.

<a id="rag-imports" name="rag-imports"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="rag-extras" name="rag-extras"></a>

```python
%%tab pytorch
import collections
import concurrent.futures
import json
import os
import pandas as pd
import random
import re
import shutil
import textwrap
import time
import transformers
import zipfile
```

The two cells that follow are setup, and a reader can pass over them. They
pin the models: Qwen3.5-9B generates, the embedder and reranker of
[Section 19.4](#sec_lm_retrieval) retrieve, and a larger Qwen model, introduced
with the judge below, grades. Generating and judging every answer takes GPU
hours, so the answers and verdicts were recorded once. A normal run replays
them and generates a few again as a live check; the environment variable
`D2L_RERUN` regenerates them.

<a id="rag-revisions" name="rag-revisions"></a>

```python
%%tab pytorch
# Pinned in this notebook, not in the library: adding it to the saved
# HF_REVISIONS would change the fingerprint of every chapter-18 notebook
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
```

<a id="rag-config" name="rag-config"></a>

```python
%%tab pytorch
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB, JUDGE = d2l.DEFAULT_EMBEDDER, d2l.RAG_JUDGE_LOCAL
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
T0 = time.time()  # a judging run stops JUDGE_MINUTES after this
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
QA_KEY = 'lm-book-qa-v2'  # the question set
RERUN = d2l._rag_rerun()  # D2L_RERUN, checked against the run order
assert GPU or not RERUN - {'rag-cards'}, 'answers and judgments need GPUs'
MAX_NEW = d2l.RAG_BASE['max_new_tokens']  # new tokens per answer
BATCH, DEPTH = d2l.RAG_BASE['batch'], 50  # prompts per batch; ranking kept
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
N_LIVE = 8 if GPU else 2  # base answers generated again in a normal run
JUDGE_MINUTES, CHUNK = 50, 512  # a judging run's minutes; answers per save
CONCURRENCY = 8  # judge requests in flight per server (one server per GPU)
N_REPEAT = 60  # base answers judged twice
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
print(pd.DataFrame({'model': [GEN, EMB, RERANKER, JUDGE['model']],
                    'revision': [REV[GEN][:12], REV[EMB][:12],
                                 REV[RERANKER][:12], JUDGE['revision'][:12]]},
                   index=['generator', 'embedder', 'reranker', 'judge']))
print(f'judge: thinking {"on" if JUDGE["thinking"] else "off"}, greedy, at '
      f'most {JUDGE["max_new_tokens"]:,} new tokens (no separate budget for '
      f'the reasoning),\n  4-bit weights (W4A16), one copy per GPU, served by '
      f'vLLM {JUDGE["vllm"]}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

### A Question Set over the Book <a id="subsec_lm_book_qa" name="subsec_lm_book_qa"></a>

To measure a RAG system we need questions whose answers we know, and we need
to know where in the corpus each answer is written. Public benchmarks give
the first but not the second for our corpus, and any of them may have been
in the training data of every model we use. So we build a set over the
book: we know its content, every answerable question has a gold span, the
stretch of book text that answers it, and we decide how it is split. The
recorded model responses the set was built from are published with it
(`lm-book-qa-api-cache-v1`), so its construction can be checked without any
API call. The next cell registers the set and, with it, every recorded
artifact of this section and the next; for now only the question set
matters.

<a id="rag-data-hub" name="rag-data-hub"></a>

```python
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-qa-v1'] = (  # corpus r3.1; 5,865 train, 240 dev, 240 test
    d2l.LM_DATA_URL + 'lm-book-qa-v1.zip',
    '3b8dba5ceae43c88274e52ce6ae7525884ea4168')
d2l.DATA_HUB['lm-book-qa-api-cache-v1'] = (  # its drafts, checks, verdicts
    d2l.LM_DATA_URL + 'lm-book-qa-api-cache-v1.zip',
    '962322fd53b3573daeaa50a92d3f53f25a25572d')
d2l.DATA_HUB['lm-book-qa-v2'] = (  # v1, closed-book flag by the 27B judge
    d2l.LM_DATA_URL + 'lm-book-qa-v2.zip',
    '65a524857b50dfdffa4e75f217b5af66256bd025')
d2l.DATA_HUB['lm-rag-judge-labels-v1'] = (  # 200 pairs, frontier labels
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v1.zip',
    '2f10e6f4314644e7ebdf7ac7a8c1b3e7182f98d8')
d2l.DATA_HUB['lm-rag-gen-base-v1'] = (  # closed, base, oracle, base-repeat
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v1.jsonl',
    '78065bff472577631de5d7cac287323e77427e7f')
d2l.DATA_HUB['lm-rag-gen-base-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v2.jsonl',
    '9701221a6ec07e4c524b1ebd063af3dbdf5101f4')
d2l.DATA_HUB['lm-rag-gen-stages-v1'] = (  # the five stage changes, dev
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v1.jsonl',
    '7c08b175e12fe3138742f46e14720df1ab45e277')
d2l.DATA_HUB['lm-rag-gen-stages-v2'] = (  # v1 and the control fixed-over
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v2.jsonl',
    'bfd5ba324efcc683b06ded6d96c04b56ca806cb0')
d2l.DATA_HUB['lm-rag-gen-stages-v3'] = (  # v2 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v3.jsonl',
    '350230216f0f4a43c34b55bf6af720e537392b61')
d2l.DATA_HUB['lm-rag-gen-fix-v1'] = (  # dev: fix; test: base, fix, stage
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v1.jsonl',
    'd94ed6b1f942ea5ca0df0292c5e7cc81bd834d50')
d2l.DATA_HUB['lm-rag-gen-fix-v2'] = (  # card's task: fix-unsupported
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v2.jsonl',
    '2a980b4961883ecdd3eac2a4a31b8de2d621f004')
d2l.DATA_HUB['lm-rag-gen-fix-v3'] = (  # v2 and the fix the rule picks with
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v3.jsonl',  # the 4-bit judge, dev only
    '7ffa13c3cf4b5d28a7f420c6b247dda1d176b379')
d2l.DATA_HUB['lm-rag-cards-v1'] = (  # 31 base failures, labelled by a model
    d2l.LM_DATA_URL + 'lm-rag-cards-v1.jsonl',
    'dd66f91cc44070f7e2256c63d5e5caf912c4054e')
d2l.DATA_HUB['lm-rag-cards-v2'] = (  # 26 base failures with the card's task
    d2l.LM_DATA_URL + 'lm-rag-cards-v2.jsonl',
    'ed510addb6e39fe5c54cab40a6283be4d908a80d')
d2l.DATA_HUB['lm-rag-cards-v3'] = (  # 21 base failures by the 4-bit judge
    d2l.LM_DATA_URL + 'lm-rag-cards-v3.jsonl',
    '75b61c6e9ddf0563d9f4bda766dbee22f7b9f2ab')
d2l.DATA_HUB['lm-rag-judge-v1'] = (  # verdicts on the base and stage answers
    d2l.LM_DATA_URL + 'lm-rag-judge-v1.jsonl',
    '8e128dbe149cf3f22b3d0979368c679c5d43c371')
d2l.DATA_HUB['lm-rag-judge-cache-v1'] = (  # the judge's recorded replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v1.zip',
    '12402e3f6d7675bcd3f2667743607677129abd4e')
d2l.DATA_HUB['lm-rag-judge-v2'] = (  # v1 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v2.jsonl',
    '8e8ad8b9f63e000005e40f060c4e926e66c3312f')
d2l.DATA_HUB['lm-rag-judge-cache-v2'] = (  # every recorded reply
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v2.zip',
    '9b68fb8b52733e7909000165121512892f4b022c')
d2l.DATA_HUB['lm-rag-judge-v3'] = (  # v2, missing verdicts judged again
    d2l.LM_DATA_URL + 'lm-rag-judge-v3.jsonl',  # with 6,000 new tokens
    '28d257ee9b9545e7035917e6612d978faf8d259d')
d2l.DATA_HUB['lm-rag-judge-cache-v3'] = (  # v2 and those longer replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v3.zip',
    '8711571c3c94646d17215c522aec15d7a3cd269c')
d2l.DATA_HUB['lm-rag-judge-v4'] = (  # v3 and the verdicts on fixed-over
    d2l.LM_DATA_URL + 'lm-rag-judge-v4.jsonl',
    '0169be597e978728e6559cd191c91cb8e30281c5')
d2l.DATA_HUB['lm-rag-judge-cache-v4'] = (  # v3 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v4.zip',
    'cf57712b285710ee87c0a7c56aab0600d13dac7a')
d2l.DATA_HUB['lm-rag-judge-v5'] = (  # card's task: base and stages
    d2l.LM_DATA_URL + 'lm-rag-judge-v5.jsonl',
    '664337072badcb67b147684cd7935c77b4169ab0')
d2l.DATA_HUB['lm-rag-judge-v6'] = (  # v5 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v6.jsonl',
    '16fe5b4040697906e84fc99476e42c151fc93dd7')
d2l.DATA_HUB['lm-rag-judge-cache-v6'] = (  # every reply with the card's task
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v6.zip',
    '3f6a32485e092cb233ab4fc5dec761843c8ba68a')
d2l.DATA_HUB['lm-rag-judge-labels-v2'] = (  # 100 pairs of Qwen3.5-9B,
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v2.zip',  # frontier labels
    'c798cfd7faa27664a77c0ec895ec6d3ab7608166')
d2l.DATA_HUB['lm-rag-judge-v7'] = (  # the 4-bit judge, 12,000 new tokens:
    d2l.LM_DATA_URL + 'lm-rag-judge-v7.jsonl',  # every arm judged again
    '3305609e58fbce4dea8a302cb038f653d6edd503')
d2l.DATA_HUB['lm-rag-judge-cache-v7'] = (  # its replies, one file per GPU
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v7.zip',
    '09cd4f7b0e363d60528ddb0ff1bb33416fd9fb66')
d2l.DATA_HUB['lm-rag-judge-v8'] = (  # v7 and the verdicts on fix-ignored
    d2l.LM_DATA_URL + 'lm-rag-judge-v8.jsonl',
    '41b154d29b97ebc8394108fc71812f2998aa8965')
d2l.DATA_HUB['lm-rag-judge-cache-v8'] = (  # v7 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v8.zip',
    '1894f3cced3bacc29bfe38cf45b92a3dce9eca8f')
d2l.DATA_HUB['lm-rag-judge-v1cal-v1'] = (  # the 4-bit judge on the 198
    d2l.LM_DATA_URL + 'lm-rag-judge-v1cal-v1.zip',  # labeled Qwen3-4B answers
    'dd6f34de4b95b45e43bea58a03b769a30badd6d3')
```

Each item holds

- a question and a reference answer;
- its *key facts*, the short statements a correct answer must contain;
- gold spans, as character ranges in the cleaned documents of
  [Section 19.4](#sec_lm_retrieval);
- *alternative spans*, other passages of the book that answer it too;
- flags such as `identifier` (the question or reference names a function
  or variable of the book's code) or `general_knowledge` (answerable
  without the book).

Which chunks are relevant depends on how the corpus is cut, so items store
spans, and `gold_chunk_ids` computes the chunks for any chunking.

<a id="rag-qa-def" name="rag-qa-def"></a>

```python
%%tab pytorch
#@save
def book_qa(split='dev', answerable=None, types=None, n=None, seed=0,
            root=os.path.join('..', 'data', 'lm')):
    """The book's question set (artifact lm-book-qa-v2), one split: a
    BookQA (a list of item dicts), optionally only answerable (or only
    unanswerable) items, only some question types, and a stratified
    sample of n items."""
    items = d2l._book_qa_read(split, root)
    if answerable is not None:
        items = [q for q in items if q['answerable'] == answerable]
    if types is not None:
        items = [q for q in items if q['type'] in types]
    qa = d2l.BookQA(items, split)
    return qa if n is None else qa.subset(n, seed)

def gold_chunk_ids(item, corpus, min_overlap=0.5, include_alt=True):
    """Ids of the chunks of corpus relevant to a question: those that
    overlap one of its gold spans (and, with include_alt, the passages
    judged to answer it as well) by at least min_overlap of the span's or
    of the chunk's characters."""
    spans = item['gold_spans'] + (item.get('alt_spans', []) if include_alt
                                  else [])
    return {i for s in spans for i in corpus.span_to_chunk_ids(
        s['doc_id'], s['char_start'], s['char_end'], min_overlap)}
```

The set was written and checked by models, in four steps:

1. A drafter, DeepSeek-V4.1-Flash, wrote two candidate questions per
   *anchor chunk*, a passage drawn from the book, each with a reference, key
   facts and verbatim evidence. It comes from outside the Qwen family of our
   generator and judge.
2. Rules removed a candidate whose evidence is not a substring of the book,
   whose wording assumes a context the reader lacks ("in the passage
   above"), that copies a run of the anchor's words (word overlap alone
   would then find the answer and make retrieval look easy), or that nearly
   repeats another.
3. A checker, Qwen3.8-27B, tested that each question stands alone and that
   its reference is supported, complete and unique. A search of neighboring
   passages collected other passages that answer it.
4. A frontier model, Claude Opus 5.5, verified every `dev` and `test` item
   in a fresh context.

The items were checked by models, not by people, and the choice is
deliberate. Model checks are fast, cheap and recorded, so anyone can replay
them. The verifier's 620 calls cost about \$7, and the whole set, drafts
and checks included, about \$15; a person checking 480 items against their
passages would need many hours. What the checks can miss is what the models
share. A reference that drafter, checker and verifier misread in the same
way passes every check, and the verifier may have read this public book and
accept a question it can answer from memory. The checker is also the judge
we use below, so a wrong reference that it passes is later used to grade
answers. The protection against shared blind spots is agreement with models
of other families, and Exercise [Hand labels against the verifier](#ex_lm_rag-hand-labels) compares
hand labels with the verifier's.

<a id="rag-qa-stats" name="rag-qa-stats"></a>

```python
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
with zipfile.ZipFile(d2l.download_keyed(QA_KEY)) as z:
    MANIFEST = json.loads(z.read('manifest.json'))
VERIFIER = MANIFEST['snapshots'][MANIFEST['models']['verifier']['requested']]
assert all(q['verified_by'] == VERIFIER for s in ('dev', 'test')
           for q in QA[s]) and all(q['verified_by'] is None
                                   for q in QA['train'])
print(pd.DataFrame({s: qa.stats()['items'] for s, qa in QA.items()})
      .to_string())
served = lambda role: sorted({f'{q[role]["served"]} ({q[role]["provider"]})'
                              for qa in QA.values() for q in qa})
print(f'drafter: {served("drafter")}\nchecker: {served("checker")}\n'
      f'every dev and test item verified by {VERIFIER}')
print(pd.DataFrame({s: {
    'answerable': sum(q['answerable'] for q in qa),
    'book-specific': sum('general_knowledge' not in q['flags'] for q in qa),
    'closed-book correct (Qwen3-4B)': sum(bool(q['closed_book_correct'])
                                          for q in qa),
    'with alternative spans': sum(bool(q['alt_spans']) for q in qa),
    'identifier': sum('identifier' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
STAGE_ROWS = {'s3_reject_evidence': 'evidence not verbatim',
              's3_reject_context_phrase': 'context phrase',
              's3_reject_lexical': 'lexical copy', 's3_reject_near_duplicate':
              'near duplicate', 's4_reject': 'checker (Qwen3.8-27B)',
              's5_reject_answers_better': 'a neighbour answers better',
              's5_reject_contradicts': 'a neighbour contradicts',
              's5_reject_answered': 'unanswerable, but answered',
              's5_cross_split_alt': 'alternative in another split',
              's8_reject': 'verifier (frontier)'}
stats = MANIFEST['stats']
print(pd.DataFrame({v: stats.get(k, {}) for k, v in STAGE_ROWS.items()}).T
      .fillna(0).astype(int).loc[:, list(MANIFEST['quota'])].to_string())
print(f'alternative spans: {sum(stats["s5_alt_spans"].values())} in '
      f'{sum(stats["s5_alt_items"].values())} candidates')
print('frontier verifier against the checker, per check (dev and test pool):')
print(pd.DataFrame(MANIFEST['verifier_vs_checker']).T[['n', 'agree', 'kappa']]
      .astype(float).round(2))
spend = MANIFEST['spend_usd']  # recorded by the build, per call
print('API spend in US$ per model:\n' + pd.Series(spend['per_model']).round(2)
      .to_string() + f'\n  total {sum(spend["per_model"].values()):.2f}; '
      f'the verifier\'s check of dev and test: '
      f'{spend["per_stage"]["s8-verify"]["calls"]} calls, '
      f'{spend["per_stage"]["s8-verify"]["usd"]:.2f}')
```

In `dev` and `test` the quotas are 120 questions answered by one passage,
40 that ask for an explanation, and 20 each of numeric, code, multi-passage
(`multihop`) and unanswerable questions. `train` passed only the rules and
the checker, and it carries no alternative spans, which are kept only where
answers are scored. The column `closed-book correct` records whether
Qwen3-4B, a smaller model than our generator, answered correctly without
passages, as graded by the judge introduced below; for our own generator we
measure this later.

Copying the anchor's words was the most common reason for rejection, more
common than all the others together. The checker rejected 165 unanswerable
and 133 code candidates but only 146 single-passage ones, although `dev`
and `test` hold six times as many single-passage questions as either: a
question the book does not answer, or one about its code, is the hardest
kind to write well.
Another 42 candidates meant to be unanswerable were answered by a
neighboring passage.

On whether an item passes, verifier and checker agree on 84% of the 536
`dev` and `test` candidates that both of them checked. That sounds like
agreement, but both pass most items, so they agree by default. *Cohen's κ*
corrects for this. It compares the observed agreement $p\_o$ with the
agreement $p\_e$ that two raters with the same pass rates would reach by
chance:

$$\kappa = \frac{p\_o - p\_e}{1 - p\_e}.$$

It is 1 for perfect agreement and 0 for agreement at chance level. Two
raters who each pass about nine items in ten, independently of each other,
agree on $p\_e = 0.9^2 + 0.1^2 = 0.82$ of them. Two coins that each land
heads nine times in ten would do as well. Against that, 84% is barely
better, and κ is $(0.84 - 0.82)/0.18 \approx 0.1$; the measured value is
0.12. The per-check table shows the extreme case. On whether the answer is
unique, the two agree on 96% of the items, and κ is 0.00: both call almost
every answer unique, and the few that one of them doubts are not the ones
the other doubts. So the items each model rejects are mostly different
ones, and the set very likely still holds items that a third check would
reject: the verifier alone rejected 67 items after every earlier step had
passed them. Here or anywhere else, an agreement rate means little until it
is set against the rate that chance alone would give, and we will hold the
judge of our answers to the same test.

Here is the first `dev` item of each type with its gold span.

<a id="rag-qa-examples" name="rag-qa-examples"></a>

```python
%%tab pytorch
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens

def span_text(s, width=240):
    """The text of a span, shortened for printing."""
    text = CORPUS.docs[s['doc_id']]['text'][s['char_start']:s['char_end']]
    text = ' '.join(text.split())
    return text if len(text) <= width else text[:width] + ' ...'

for t in MANIFEST['quota']:
    q = next(q for q in QA['dev'] if q['type'] == t)
    for line in (f'[{t}] {q["qid"]}: {q["question"]}',
                 f'  reference: {q["reference"]}',
                 f'  key facts: {q["key_facts"]}',
                 *(f'  gold span in {s["doc_id"]}: {span_text(s)}'
                   for s in q['gold_spans'])):
        print(textwrap.fill(line, 96, subsequent_indent='    '))
```

The questions name what they ask about ("the book's `training_memory_gib`
helper"), and most need the book: the 1000 W that NVIDIA specifies for an
RTX 5090 system is not common knowledge. The unanswerable question is a
plausible question about attention that the book does not answer. The rule
against copying is narrower than it may sound. It rejects a question that
repeats a run of five words of its passage, or whose vocabulary mostly
coincides with the passage's; the first item reuses the passage's words in
another order and passes. We will meet the consequence when we measure
retrieval.

The split is made over documents, not questions: if two questions drafted
from one passage landed in `train` and `dev`, a system tuned on `train`
would have seen the passage of a `dev` answer. The cell checks on every item
that its anchors and spans lie in documents of its own split and that each
anchor chunk serves at most one answerable evaluation item.

<a id="rag-qa-leakage" name="rag-qa-leakage"></a>

```python
%%tab pytorch
split_of = CORPUS.split_of
anchor_doc = lambda cid: CORPUS[cid]['doc_id']
for s, qa in QA.items():
    for q in qa:
        docs = ({anchor_doc(a) for a in q['anchor_ids']} |
                {x['doc_id'] for x in q['gold_spans'] + q['alt_spans']})
        assert {split_of(d) for d in docs} == {s}, q['qid']
train_docs = {anchor_doc(a) for q in QA['train'] for a in q['anchor_ids']}
eval_docs = {x['doc_id'] for s in ('dev', 'test') for q in QA[s]
             for x in q['gold_spans']}
assert not train_docs & eval_docs  # no dev or test span meets a train anchor
uses = collections.Counter(a for s in ('dev', 'test') for q in QA[s]
                           if q['answerable'] for a in q['anchor_ids'])
assert max(uses.values()) == 1  # one answerable item per anchor chunk
for s in ('dev', 'test'):
    counts = collections.Counter(q['type'] for q in QA[s])
    fills = sum('type_shortfall_fill' in q['flags'] for q in QA[s])
    assert all(counts[t] == n for t, n in MANIFEST['quota'].items()) or fills
print(pd.DataFrame({s: {
    'documents': len({x['doc_id'] for q in qa for x in q['gold_spans']}),
    'anchor chunks': len({a for q in qa for a in q['anchor_ids']}),
    'shortfall fills': sum('type_shortfall_fill' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
print('every anchor and span lies in a document of its split; quotas met')
```

Whether a question has a relevant chunk depends on how the book is cut.
`gold_chunk_ids` calls a chunk relevant if it overlaps a gold or
alternative span by at least half of the span's characters or half of the
chunk's, the rule of [Section 19.4](#sec_lm_retrieval). We need it for two ways of
cutting, since the next section compares them: the section chunks of
[Section 19.4](#sec_lm_retrieval) (`sec512`: at most 512 tokens, cut at headings),
and fixed windows of 256 tokens, cut without regard to the text, either
without overlap (`fix256o0`) or overlapping by 64 tokens (`fix256o64`), so
that a sentence cut at one boundary appears whole in the next.

The next cell checks that every answerable item has a relevant chunk under
each chunking, and shows how differently two chunkings cut one gold span.

<a id="rag-qa-gold" name="rag-qa-gold"></a>

```python
%%tab pytorch
CHUNKINGS = {'sec512': CORPUS,
             'fix256o0': d2l.book_corpus('fixed', size=256, overlap=0),
             'fix256o64': d2l.book_corpus('fixed', size=256, overlap=64)}
FIXED = CHUNKINGS['fix256o64']
answerable = {s: [q for q in QA[s] if q['answerable']]
              for s in ('dev', 'test')}
print(pd.DataFrame({s: {tag: np.mean([bool(d2l.gold_chunk_ids(q, c))
                                      for q in qs])
                        for tag, c in CHUNKINGS.items()}
                    for s, qs in answerable.items()}).round(3))
q = next(q for q in answerable['dev'] if len(d2l.gold_chunk_ids(
    q, CORPUS, include_alt=False)) != len(d2l.gold_chunk_ids(
        q, FIXED, include_alt=False)))
print(f'\n{q["qid"]} ({q["type"]}): gold span(s) ' + ', '.join(
    f'{s["doc_id"]} [{s["char_start"]}, {s["char_end"]})'
    for s in q['gold_spans']))
for tag in ('sec512', 'fix256o64'):
    c = CHUNKINGS[tag]
    d2l.print_wrapped(f'  {tag}: ' + ', '.join(
        f'{i.split("#")[-1]} [{c[i]["char_start"]}, {c[i]["char_end"]})'
        for i in sorted(d2l.gold_chunk_ids(q, c, include_alt=False))),
        width=96)
```

Every answerable item has a relevant chunk under all three chunkings, as the
rules demanded. The gold span of `dev-0001`, the `load_array` question of
the chapter's introduction, lies in two section chunks but in five
overlapping windows, so "a relevant chunk among the first five" means very
different amounts of text under the two chunkings.

### The Pipeline and Its Measurements <a id="subsec_lm_rag_pipeline" name="subsec_lm_rag_pipeline"></a>

A pipeline over this set has five stages (Figure: The five stages of the retrieval-augmented generator, top to bottom…).
The query is the question, or a rewrite of it. First-stage retrieval and
the optional reranking come from [Section 19.4](#sec_lm_retrieval): BM25 and dense
rankings fused by reciprocal ranks, then perhaps reordered by a
cross-encoder. Context assembly decides which chunks enter the prompt, in
what order, within a token budget, and the generator writes an answer with
numbered citations or declines. Every stage but the first can be measured
without the stages after it; the query shows itself only in what retrieval
does with it. That property is what will let us locate a failure.

![The five stages of the retrieval-augmented generator, top to bottom, with the measurement that sees each one on its own. The judge below them is not a stage but the instrument that grades the answers, giving accuracy and faithfulness. The failure classes on the right blame a wrong answer on the first stage that lost it; they are defined and counted in the next section.](img/mdl-lm-encoders-rag-stages.svg)

<a id="fig_lm_rag_stages" name="fig_lm_rag_stages"></a>

#### Context Assembly and the Prompt <a id="context-assembly-and-the-prompt" name="context-assembly-and-the-prompt"></a>

Recall@$k$, the share of questions with a relevant chunk among the first
$k$, cannot compare chunkings, since five section chunks hold more text than
five windows. *Coverage at a budget* of $T$ tokens, `cov@T`, fixes the
amount of text instead: take chunks in rank order until the next would pass
$T$ tokens, and ask whether they hold at least half of one gold span.

`assemble_context` builds the real context the same way. It skips a chunk
whose embedding has a cosine above 0.95 with one already taken, since a near
duplicate adds tokens and no information. It then orders the chunks by rank,
in reverse (the best next to the question), or with the best at both ends
(`edges`). The last order is there because language models use the start
and the end of a long context better than its middle
(Liu et al., 2024).

<a id="rag-stage-defs" name="rag-stage-defs"></a>

```python
%%tab pytorch
#@save
def cov_at_budget(ranked_chunk_ids, item, corpus, budget_tokens):
    """Whether the chunks of corpus taken in rank order until the next one
    would pass budget_tokens tokens cover at least half the characters of
    one of the item's gold spans (or alternative spans)."""
    taken, used = collections.defaultdict(list), 0
    for cid in ranked_chunk_ids:
        c = corpus[cid]
        if used + c['n_tokens'] > budget_tokens:
            break
        used += c['n_tokens']
        taken[c['doc_id']].append((c['char_start'], c['char_end']))
    for s in item['gold_spans'] + item.get('alt_spans', []):
        a, b = s['char_start'], s['char_end']
        covered = np.zeros(b - a, dtype=bool)
        for lo, hi in taken.get(s['doc_id'], ()):
            covered[max(lo, a) - a:max(min(hi, b) - a, 0)] = True
        if b > a and covered.mean() >= 0.5:
            return True
    return False

def assemble_context(hits, budget_tokens=3000, order='rank', dedup_cos=0.95,
                     embed=None, k=None):
    """The passages for the prompt: hits (chunk dicts with n_tokens, best
    first) taken in rank order, skipping a near duplicate of one already
    taken (cosine above dedup_cos between the unit vectors that embed(hits)
    returns; no check without embed), until k are taken or the next would
    pass budget_tokens; then ordered 'rank' (best first), 'reverse' (best
    last, next to the question) or 'edges' (the best at both ends, the
    weakest in the middle). Returns (passages, tokens used)."""
    if order not in ('rank', 'reverse', 'edges'):
        raise ValueError(f'unknown order {order!r}')
    hits = list(hits)
    V = (torch.as_tensor(embed(hits)).float()
         if embed is not None and hits else None)
    keep, used = [], 0
    for i, h in enumerate(hits):
        if (k is not None and len(keep) == k
                or used + h['n_tokens'] > budget_tokens):
            break
        if V is not None and keep and (V[keep] @ V[i]).max() > dedup_cos:
            continue  # a near duplicate of a passage already taken
        keep.append(i)
        used += h['n_tokens']
    out = [hits[i] for i in keep]
    if order == 'reverse':
        out = out[::-1]
    elif order == 'edges':  # ranks 1, 3, 5, ..., then ..., 4, 2
        out = out[0::2] + out[1::2][::-1]
    return out, used
```

The prompt is fixed. It asks for an answer from the numbered passages, each
shown under its heading path, a citation after each statement, and, if the
passages lack the answer, exactly the sentence "I cannot answer this from
the provided passages." Without passages it becomes the closed-book prompt.
The stage changes of the next section alter the context or the query and
leave this prompt alone. Of all the details in this subsection, the
abstention sentence matters most for the scores: it alone decides every
unanswerable question.

<a id="rag-prompt-defs" name="rag-prompt-defs"></a>

```python
%%tab pytorch
#@save
ABSTAIN = 'I cannot answer this from the provided passages.'

#@save
def rag_prompt(question, hits, abstain=ABSTAIN):
    """Chat messages asking for an answer from numbered passages (hits: Hit
    records or dicts with heading_path and text), each statement citing
    them as [n], or the abstention string; hits=None gives the closed-book
    prompt (no passages, no citations)."""
    if hits is None:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning. If you do not know the answer, reply exactly: '
                  + abstain)
        user = f'Question: {question}\nAnswer in at most four sentences.'
    else:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning using only the numbered passages. After each '
                  'statement, cite the passage numbers that support it, for '
                  'example [2]. If the passages do not contain the answer, '
                  'reply exactly: ' + abstain)
        get = lambda h, k: h[k] if isinstance(h, dict) else getattr(h, k)
        passages = '\n\n'.join(
            f'[{n}] {" > ".join(get(h, "heading_path"))}\n{get(h, "text")}'
            for n, h in enumerate(hits, start=1))
        user = (f'Passages:\n{passages}\n\nQuestion: {question}\n'
                f'Answer in at most four sentences.')
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': user}]

def parse_citations(answer, n_chunks):
    """The passage numbers an answer cites ([1], [1][3], [1, 3]), in order
    of first mention, without numbers outside 1..n_chunks."""
    out = []
    for group in re.findall(r'\[(\d+(?:\s*,\s*\d+)*)\]', answer):
        for n in map(int, group.split(',')):
            if 1 <= n <= n_chunks and n not in out:
                out.append(n)
    return out
```

`RAGPipeline` puts the pieces together. It is long because it carries
every option that the next section switches on, and a first reading needs
only `prepare` and `answer`. They run in three phases, so that the
generator never generates while the embedder and reranker share its GPU.
The generator writes a rewritten query if one is asked for. The retriever
searches, reranks and assembles while the generator waits. Then the
retriever's models leave the GPU, and the generator answers greedily, in
left-padded batches of eight. Two query options, `hyde` and `decompose`,
are never switched on in this chapter and can be skipped;
[Further Reading](#sec_lm_encoders_fr) describes both.

<a id="rag-pipeline-def" name="rag-pipeline-def"></a>

```python
%%tab pytorch
#@save
RAGResult = collections.namedtuple('RAGResult', [
    'qid', 'question', 'query_used', 'ranked_ids', 'context_ids', 'answer',
    'cited_ids', 'abstained', 'n_prompt_tokens', 'n_new_tokens',
    'latency_s'])

#@save
class RAGPipeline:
    """Retrieval-augmented generation over the book corpus. The question,
    or a query the generator writes (rewrite='generator'), goes to the
    retriever; rewrite='fuse' adds the query's ranking to the question's
    in RRF, hyde embeds a passage the generator writes on the dense side,
    decompose fuses the rankings of up to two sub-questions. The reranker
    may reorder the first rerank_k chunks; assemble_context packs at most
    k of them (k=None: as many as fit) into budget_tokens; the generator
    answers with the fixed grounded prompt (or a variant of a
    pre-registered fix), greedily, in batches. verify drops sentences
    whose citations the generator finds unsupportive; abstain_below
    abstains when the reranker's best score for the context is lower."""
    def __init__(self, retriever, model, tokenizer, k=5, budget_tokens=3000,
                 order='rank', rewrite=None, hyde=False, decompose=False,
                 rerank_k=None, max_new_tokens=300, *, depth=50,
                 dedup_cos=0.95, prompt='fixed', verify=False,
                 abstain_below=None):
        if rewrite not in (None, 'generator', 'fuse'):
            raise ValueError(f'unknown rewrite {rewrite!r}')
        if (rerank_k or abstain_below is not None) and not retriever.reranker:
            raise ValueError('reranking needs a retriever with a reranker')
        self.retriever, self.model, self.tokenizer = (retriever, model,
                                                      tokenizer)
        self.k, self.budget_tokens, self.order = k, budget_tokens, order
        self.rewrite, self.hyde, self.decompose = rewrite, hyde, decompose
        self.rerank_k, self.max_new_tokens = rerank_k, max_new_tokens
        self.depth, self.dedup_cos, self.prompt = depth, dedup_cos, prompt
        self.verify, self.abstain_below = verify, abstain_below
        self._dense = self._pos = None

    def prepare(self, questions, budgets=None):
        """Phases 1 and 2. Per question (a string or an item dict): the
        query used, the first-stage ranking (depth chunk ids), the context
        (chunk dicts in prompt order) and its tokens, the reranker's best
        score (None without one) and whether to abstain unasked."""
        R, t0 = self.retriever, time.time()
        qs = [self._question(q) for q in questions]
        query = qs  # phase 1: the generator writes queries
        if self.rewrite:
            query = self._write([d2l._rag_rewrite_prompt(q) for q in qs], 20)
        dense = (self._write([d2l._rag_hyde_prompt(q) for q in qs], 120)
                 if self.hyde else qs)
        extra = [[r] if self.rewrite == 'fuse' else [] for r in query]
        if self.decompose:
            subs = self._write([d2l._rag_decompose_prompt(q) for q in qs], 60)
            extra = [e + [l.strip() for l in s.splitlines() if l.strip()][:2]
                     for e, s in zip(extra, subs)]
        main = query if self.rewrite == 'generator' else qs
        ids = lambda H: [[h.chunk_id for h in hs] for hs in H]
        pool = max(100, self.depth, self.rerank_k or 0)  # phase 2
        if not (self.hyde or any(extra)):  # the retriever's own fusion
            ranked = ids(R.search_batch(main, k=pool))
        else:  # BM25 of the question, dense of `dense`, more rankings: RRF
            bm = ids(R.search_batch(main, k=pool, mode='bm25'))
            de = (ids(R.search_batch(dense, k=pool, mode='dense'))
                  if R.dense else [[] for _ in qs])
            flat = [e for es in extra for e in es]
            more = iter(ids(R.search_batch(flat, k=pool)) if flat else [])
            ranked = [[i for i, _ in d2l.rrf_fuse(
                [b, d] + [next(more) for _ in es], k=R.rrf_k)][:pool]
                for b, d, es in zip(bm, de, extra)]
        cand, top = ranked, [None] * len(qs)
        if self.rerank_k:
            rr = self._rerank(qs, [r[:self.rerank_k] for r in ranked])
            cand = [[c for c, _ in r] for r in rr]
            top = [r[0][1] if r else None for r in rr]
        budgets = budgets or [self.budget_tokens] * len(qs)
        embed = self._embed if self.dedup_cos and R.dense else None
        out = []
        for j in range(len(qs)):
            ctx, used = d2l.assemble_context(
                [R.corpus[c] for c in cand[j]], budgets[j], self.order,
                self.dedup_cos, embed, self.k)
            out.append(dict(query_used=query[j], context=ctx,
                            ranked_ids=ranked[j][:self.depth],
                            n_context_tokens=used, top_score=top[j],
                            abstain=False))
        if self.abstain_below is not None:
            need = [j for j, o in enumerate(out)
                    if o['top_score'] is None and o['context']]
            rr = self._rerank([qs[j] for j in need], [
                [c['id'] for c in out[j]['context']] for j in need])
            for j, r in zip(need, rr):
                out[j]['top_score'] = r[0][1]
            for o in out:
                o['abstain'] = (o['top_score'] is not None and
                                o['top_score'] < self.abstain_below)
        for o in out:
            o['seconds'] = (time.time() - t0) / max(len(qs), 1)
        return out

    def answer(self, questions, batch_size=8, contexts=None):
        """Phase 3 after prepare (or with the contexts given; a context of
        None is the closed-book prompt): the retriever's models leave the
        GPU, then batched greedy generation. One RAGResult per question."""
        prep = self.prepare(questions) if contexts is None else contexts
        self.retriever.release()
        go = [j for j, p in enumerate(prep) if not p.get('abstain')]
        gen = dict(zip(go, self._generate(
            [d2l._rag_fix_prompt(self._question(questions[j]),
                                 prep[j]['context'], self.prompt)
             for j in go], self.max_new_tokens, batch_size) if go else []))
        answers = {j: (d2l._rag_quoted_answer(g[0]) if self.prompt == 'quote'
                       else g[0]) for j, g in gen.items()}
        if self.verify:
            answers = self._verified(answers, prep, batch_size)
        out = []
        for j, q in enumerate(questions):
            ctx = prep[j]['context'] or []
            text = answers.get(j, d2l.ABSTAIN)
            _, n_prompt, n_new, secs = gen.get(j, ('', 0, 0, 0.0))
            out.append(d2l.RAGResult(
                q.get('qid') if isinstance(q, dict) else None,
                self._question(q), prep[j].get('query_used'),
                list(prep[j].get('ranked_ids') or []),
                [c['id'] for c in ctx], text,
                d2l.parse_citations(text, len(ctx)), d2l._rag_abstained(text),
                n_prompt, n_new, round(prep[j].get('seconds', 0) + secs, 4)))
        return out

    @staticmethod
    def _question(q):
        return q['question'] if isinstance(q, dict) else q

    def _generate(self, messages, max_new_tokens, batch_size):
        """(text, prompt tokens, new tokens, seconds) per chat: greedy,
        thinking off, left padding; Transformers' generate keeps only the
        last position's logits at the prefill (logits_to_keep=1)."""
        tok, model = self.tokenizer, self.model
        texts = [tok.apply_chat_template(m, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=False)
                 for m in messages]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        out = []
        for b in range(0, len(texts), batch_size):
            enc = tok(texts[b:b + batch_size], return_tensors='pt',
                      padding=True, padding_side='left',
                      add_special_tokens=False).to(model.device)
            t = time.time()
            with torch.no_grad():
                ids = model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tok.pad_token_id)
            secs = (time.time() - t) / len(enc['input_ids'])
            new = ids[:, enc['input_ids'].shape[1]:].tolist()
            for row, n_prompt in zip(new, enc['attention_mask'].sum(1)):
                n = next((i + 1 for i, x in enumerate(row) if x in eos),
                         len(row))
                out.append((tok.decode(row[:n], skip_special_tokens=True)
                            .strip(), int(n_prompt), n, secs))
        return out

    def _write(self, messages, max_new_tokens):
        """The generator's short replies (queries, passages)."""
        return [t for t, *_ in self._generate(messages, max_new_tokens, 8)]

    def _rerank(self, queries, id_lists):
        """Per query, (chunk id, P(yes)) pairs of its chunks, best first."""
        R = self.retriever
        if self._dense is None:
            self._dense = dict(zip(R.corpus.ids, R.corpus.texts('dense')))
        model, tok = R._reranker()
        out = []
        for q, ids in zip(queries, id_lists):
            p = (d2l.rerank_yes_no(model, tok, q, [self._dense[i] for i in
                                                   ids],
                                   instruction=d2l.BOOK_TASK)
                 if ids else np.zeros(0))
            out.append([(ids[i], float(p[i]))
                        for i in np.argsort(-p, kind='stable')])
        return out

    def _embed(self, hits):
        """Unit vectors of chunk dicts, from the retriever's chunk vectors."""
        R = self.retriever
        if self._pos is None:
            self._pos = {c: i for i, c in enumerate(R.corpus.ids)}
        return R.chunk_vectors()[[self._pos[h['id']] for h in hits]].float(
            ).cpu()

    def _verified(self, answers, prep, batch_size):
        """answers without the sentences whose cited passages the generator
        says do not support them (P(yes) below P(no)); a sentence without
        a citation goes too, and an answer left empty abstains."""
        jobs, sents = [], {}
        for j, a in answers.items():
            ctx = prep[j]['context'] or []
            sents[j] = re.split(r'(?<=[.!?])\s+', a.strip())
            for i, s in enumerate(sents[j]):
                cited = d2l.parse_citations(s, len(ctx))
                if cited and not d2l._rag_abstained(a):
                    jobs.append((j, i, d2l._rag_verify_prompt(
                        s, [ctx[c - 1] for c in cited])))
        keep = set()
        if jobs:
            lp = d2l.label_logprobs(self.model, self.tokenizer,
                                    [m for *_, m in jobs], ['yes', 'no'],
                                    chat=True, enable_thinking=False,
                                    batch_size=batch_size)
            keep = {(j, i) for (j, i, _), l in zip(jobs, lp) if l[0] > l[1]}
        return {j: a if d2l._rag_abstained(a) else ' '.join(
            s for i, s in enumerate(sents[j]) if (j, i) in keep) or d2l.ABSTAIN
                for j, a in answers.items()}
```

#### A Judge for Free-Text Answers <a id="a-judge-for-free-text-answers" name="a-judge-for-free-text-answers"></a>

Answers in free text cannot be graded by string match: "`is_train` is
passed as `shuffle`" and "the data are shuffled exactly when `is_train` is
true" give the same answer in different words. They need a grader that
reads. `rag_judge` shows a second model, Qwen3.8-27B with thinking on, the
question, the reference, the key facts, the passages and which of them the
answer cites, and asks for verdicts. The first is the one accuracy rests
on: an answer is *correct* if it states every key fact and nothing that
contradicts the reference.

Two more verdicts ask where the answer came from, which is what a user who
wants to check it relies on. An answer is *faithful* if every factual
statement in it is supported by the passages in its context, whatever the
reference says, and *supported* if the passages it cites suffice on their
own. The three can disagree in every direction. An answer from memory can
be correct and unfaithful; one that faithfully repeats an incomplete
passage, faithful and wrong. The subtle case is the third: an answer that
draws on passage [1] but cites only [2] is faithful and unsupported, since
the support is in the context but the citation points elsewhere.

Some scores need no judge. Answers to unanswerable questions are decided by
string match: a reply that contains the abstention sentence is correct,
alone or after an explanation, and any reply without it, however politely
it declines, counts as an answer and is incorrect. A reply with the
abstention sentence to an answerable question is incorrect too. *Citation
precision* is the share of cited passages that are relevant, and *citation
recall* the share of relevant passages in the context that the answer
cites.

<a id="rag-judge-defs" name="rag-judge-defs"></a>

```python
%%tab pytorch
#@save
def rag_judge(judge, tokenizer, item, result, context_texts, batch_size=8,
              thinking=None, max_new_tokens=None):
    """The judge's verdicts on an answer: 'correct' (every key fact stated,
    nothing contradicting the reference), 'faithful' (every statement
    supported by the passages given) and 'supported' (the cited passages
    alone support it). result is a RAGResult or a dict with answer and
    cited_ids (1-based passage numbers). An abstention (the abstention
    sentence in the answer, d2l._rag_abstained) is decided without the
    judge: it is correct exactly for an unanswerable item.
    Without passages only 'correct' is judged. item, result and
    context_texts may also be lists (a list of verdicts comes back, judged
    in batches). judge is a d2l.ChatAPI (tokenizer None; batch_size
    requests in flight; its client sets the thinking switch, records and
    replays) or a Transformers model with its tokenizer. With thinking
    (default: on for a d2l.ChatAPI, off for a model) the judge reasons
    first and its verdict is read after the reasoning; a reply cut off at
    max_new_tokens (default 3,000 with thinking, 64 without) counts as
    malformed. A verdict missing from the judge's JSON after one retry is
    None. A request that fails in transport twice (the server is down, an
    error status) is not a verdict: rag_judge raises, and a recording
    client keeps the replies that did arrive."""
    single = isinstance(item, dict)
    items, results, contexts = (([item], [result], [context_texts])
                                if single else (item, result, context_texts))
    api = hasattr(judge, 'achat')
    thinking = api if thinking is None else thinking
    max_new_tokens = max_new_tokens or (3000 if thinking else 64)
    verdicts, jobs = [], []
    for i, (q, r, ctx) in enumerate(zip(items, results, contexts)):
        r = r._asdict() if hasattr(r, '_asdict') else r
        answer, ctx = r['answer'].strip(), list(ctx or [])
        abstained = d2l._rag_abstained(answer)
        v = {'correct': None, 'faithful': None, 'supported': None}
        if abstained or not q['answerable']:
            v['correct'] = abstained and not q['answerable']
        if abstained:
            v['faithful'] = True  # an abstention states nothing
        verdicts.append(v)
        keys = [] if abstained else [
            k for k in ('correct', 'faithful', 'supported')
            if v[k] is None and (k == 'correct' or ctx)]
        if keys:
            cited = r.get('cited_ids') or []
            jobs.append((i, keys, d2l._rag_judge_messages(
                q, answer, ctx, cited)))
    failed = []
    for attempt in range(2):  # one retry, with the malformed reply shown
        if not jobs:
            break
        replies = d2l._rag_judge_replies(
            judge, tokenizer, [m for _, _, m in jobs], thinking,
            max_new_tokens, batch_size)
        retry = []
        for (i, keys, messages), reply in zip(jobs, replies):
            if isinstance(reply, BaseException):  # no reply: ask again
                if attempt == 0:
                    retry.append((i, keys, messages))
                else:
                    failed.append(reply)
                continue
            parsed = (None if reply is None else
                      d2l._rag_parse_json(reply, keys))
            if parsed is None and attempt == 0:
                retry.append((i, keys, messages + [
                    {'role': 'assistant', 'content': reply or ''},
                    {'role': 'user', 'content': d2l.RAG_JUDGE_V1['retry']}]))
            for k in keys:
                verdicts[i][k] = None if parsed is None else parsed[k]
        jobs = retry
    if failed:
        raise RuntimeError(f'{len(failed)} judge requests failed twice, '
                           f'first: {failed[0]!r}') from failed[0]
    return verdicts[0] if single else verdicts

def citation_metrics(results, items, corpus):
    """Per item, from gold ids: precision (the share of the cited passages
    that are relevant), recall (the share of the relevant passages in the
    context that are cited) and n_cited; NaN where a share has nothing to
    divide by. results are RAGResults or mappings with context_ids and
    cited_ids (1-based passage numbers)."""
    rows = []
    for r, q in zip(results, items):
        r = r._asdict() if hasattr(r, '_asdict') else r
        rel, ctx = d2l.gold_chunk_ids(q, corpus), list(r['context_ids'])
        cited = [ctx[n - 1] for n in r['cited_ids'] if 1 <= n <= len(ctx)]
        found = [c for c in ctx if c in rel]
        rows.append(dict(
            qid=q['qid'], n_cited=len(cited),
            precision=np.mean([c in rel for c in cited]) if cited else np.nan,
            recall=np.mean([c in cited for c in found]) if found else np.nan))
    return pd.DataFrame(rows)
```

### Baseline Answers <a id="baseline-answers" name="baseline-answers"></a>

The baseline uses section chunks, hybrid retrieval, the first five chunks in
rank order within 3,000 tokens, and the fixed prompt. We answer the 240
`dev` questions with it and with three other configurations. We call each
such run an *arm*, borrowing the word for the groups of a clinical trial.
The *closed-book* arm gives no passages: a floor. The *oracle* arm gives
only the chunks of the gold spans, as a perfect retriever would: a ceiling
for retrieval. (An unanswerable question has no gold span, so there the
oracle keeps the retrieved passages.) And `base-repeat` answers the same
questions with the same settings in other batches, which will tell us how
large a difference noise alone produces.

Generator and judge each need whole GPUs. Before loading anything we
estimate what fits with `d2l.config_memory` of
[Memory and Speed](24_chapter_lm-01-pretrained.md#subsec_lm_hf_memory): generation at eight prompts of 3,300 tokens,
and at four of 6,300 tokens, about the length of the largest context of the
next section; the retrieval phase, with the generator idle on its GPU; and
the judge.

<a id="rag-memory" name="rag-memory"></a>

```python
%%tab pytorch
CFG = {m: transformers.AutoConfig.from_pretrained(m, revision=r)
       for m, r in [(GEN, REV[GEN]), (EMB, REV[EMB]),
                    (RERANKER, REV[RERANKER]),
                    (JUDGE['model'], JUDGE['revision'])]}
mem = lambda m, n, b, **kw: {k: v / 2**30 for k, v in d2l.config_memory(
    CFG[m], n, b, **kw).items()}
B6 = CONFIGS['budget-6000']['batch']
g8, g4 = mem(GEN, 3300, BATCH), mem(GEN, 6300, B6)
e, r = mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
j = mem(JUDGE['model'], 5000, CONCURRENCY,  # judgments in flight per card,
        dtype_bytes=1, conv_bytes=2)  # keys and values in FP8
jt = getattr(CFG[JUDGE['model']], 'text_config', CFG[JUDGE['model']])
emb = 2 * jt.vocab_size * jt.hidden_size / 2**30  # input and output (Gi)
w4 = (j['params'] - emb) * (4 + 16 / 128) / 8  # GiB: 4 bits, and a bf16
# scale per 128 weights; the embeddings stay in bf16, two bytes per weight
table = pd.DataFrame({  # GiB
    f'generation, 3,300 x {BATCH}': (g8['weights'], g8['kv_cache'] +
                                     g8['recurrent_state'],
                                     g8['activations']),
    f'generation, 6,300 x {B6}': (g4['weights'], g4['kv_cache'] +
                                  g4['recurrent_state'], g4['activations']),
    'retrieval phase': (g8['weights'] + e['weights'] + r['weights'], 0.0,
                        max(e['activations'], r['activations'])),
    'judge, 4-bit weights': (w4 + 2 * emb, j['kv_cache'] +
                             j['recurrent_state'], 0.0)},
    index=['weights', 'KV and state', 'activations']).T
table['total'] = table.sum(axis=1)
table['limit'] = ['one 24 GB GPU'] * 4
print(table.to_string(float_format='{:.1f}'.format))
print(f'GiB; the judge stores four bits per weight, with a bf16 scale per '
      f'128 weights (W4A16),\nexcept its input and output embeddings, which '
      f'stay in bf16 ({2 * emb:.1f} GiB of the '
      f'{table.weights.iloc[-1]:.1f});\none copy runs on each card, and vLLM '
      f'reserves 95% of the card for weights, cache and activations')
assert table.total.iloc[:2].max() < CARD_GIB  # generation fits one card
KEEP_GEN = table.total.iloc[2] < CARD_GIB  # the generator idles on the card
print('retrieval phase: the generator stays on the card' if KEEP_GEN else
      'retrieval phase: the generator leaves the card and comes back')
```

The generator's weights take 16.7 GiB, so it gets a whole 24 GB GPU. Its
cache is small. Qwen3.5-9B is a hybrid of the kind described in
[Reading a Configuration](24_chapter_lm-01-pretrained.md#subsec_lm_hf_config): only 8 of its 32 layers store keys and
values, and the others carry a state of fixed size, so eight prompts of
3,300 tokens need 1.2 GiB for cache and state together. The estimate of
21.3 GiB leaves out the allocator's slack. The peaks measured in the full
runs, 21.7 GiB for these batches and 22.4 GiB for the four long prompts,
still fit, so the batch stays at eight. The judge, a 27B model, fits on
one card because its checkpoint stores four bits per weight, with a bf16
scale for every 128 weights (W4A16: 4-bit weights, 16-bit activations),
except the input embeddings and the output matrix, which stay in bf16.
Those two matrices, each a vocabulary wide, take 4.7 GiB of the judge's
16.4, more than a quarter. With the cache for eight requests in flight the
estimate reaches 18.8 GiB. Each 24 GB GPU therefore holds a copy of its
own, and the answers are split among the copies.

The next cell loads the recorded answers and lists the four arms of this
section. A normal run also generates the first recorded batch again and
compares the pipeline's batched generation with the plain decoding loop
`d2l.generate` of [Section 18.2](24_chapter_lm-01-pretrained.md#sec_lm_d2l_checkpoint); a difference would mean a padding bug.

<a id="rag-baseline" name="rag-baseline"></a>

```python
%%tab pytorch
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
if 'rag-gen-base' in RERUN:
    d2l._rag_save_gens('rag-gen-base', d2l._rag_run_configs(
        ['closed', 'base', 'oracle', 'base-repeat'], DEV, RET, KEEP_GEN,
        DEPTH))
GENS = d2l._rag_load_gens(RERUN)  # every arm of this section and the next
ARMS = ['closed', 'base', 'oracle', 'base-repeat']  # this section's arms
G = GENS[(GENS.split == 'dev') & GENS.config.isin(ARMS)]
print(G.assign(context_tokens=[sum(CHUNKS[i]['n_tokens'] for i in c)
                               for c in G.context_ids])
      .groupby('config').agg(
          answers=('qid', 'size'), context_tokens=('context_tokens', 'mean'),
          prompt_tokens=('n_prompt_tokens', 'mean'),
          new_tokens=('n_new_tokens', 'mean')).reindex(ARMS).round(0)
      .astype(int))

LIVE = d2l.BookQA(list(DEV)[:N_LIVE], 'dev')  # the recorded run's first
live = d2l._rag_run_config('base', LIVE, RET, KEEP_GEN, DEPTH)  # batch, rerun
print(f'live generation: {d2l.lm_peak()}')
ref = GENS[GENS.config == 'base'].set_index('qid')
tok = d2l._rag_generator()[1]  # only the tokenizer: freeing frees the model

def prefix_share(a, b):
    """The share of tokens before the first difference of two texts."""
    x, y = (tok(s, add_special_tokens=False)['input_ids'] for s in (a, b))
    n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v),
             min(len(x), len(y)))
    return n / max(len(x), len(y), 1)

same = [prefix_share(r['answer'], ref.answer[r['qid']]) for r in live]
ctx = sum(r['context_ids'] == list(ref.context_ids[r['qid']]) for r in live)
print(f'{N_LIVE} base answers generated again: {ctx} with the recorded '
      f'context, {sum(s == 1 for s in same)} identical answers\n  tokens '
      f'agreeing before the first difference: {np.mean(same):.3f}')
oracle = d2l.generate(*d2l._rag_generator(), [d2l.rag_prompt(
    q['question'], [CHUNKS[i] for i in r['context_ids']])
    for q, r in zip(LIVE, live)], chat=True, enable_thinking=False,
    max_new_tokens=MAX_NEW, batch_size=BATCH)
same = [prefix_share(r['answer'], g.text.strip())
        for r, g in zip(live, oracle)]
agree = sum(s == 1 for s in same) >= N_LIVE - 1 and np.mean(same) >= 0.95
print(f'the same prompts through d2l.generate: {sum(s == 1 for s in same)} '
      f'of {N_LIVE} identical\n  tokens agreeing before the first '
      f'difference: {np.mean(same):.3f}: ' + (
          'the two loops agree' if agree else
          'a padding or logits_to_keep bug'))
assert agree, 'batched generation differs from the plain decoding loop'
d2l._rag_free_generator()  # the card goes to the retriever and the judge
```

Five section chunks hold about 1,700 tokens and never reach the budget,
since five chunks of at most 512 tokens hold at most 2,560. The limit of
five chunks, not the budget, bounds the baseline's context. (Budgets count
tokens of the corpus's tokenizer, which differ from the generator's prompt
tokens.) Answers run to about 110 tokens. The live batch reproduces the
recorded answers, and the two decoding loops agree token for token.

#### Checking the Judge <a id="checking-the-judge" name="checking-the-judge"></a>

Every accuracy from here on rests on a model's verdicts. Why should we
believe them? We answer in two steps: first we look at the verdicts
themselves, then we check them against labels made without the judge.

The next cell loads the recorded verdicts on every answer of this section
and the next, and judges twelve of them again from the judge's recorded
replies, which needs neither a GPU nor a key. Thinking has a drawback here:
a judge that reasons at length can run out of tokens before it gives a
verdict. We therefore allow up to 12,000 new tokens, reasoning included,
and ask once more, showing the reply, when a verdict comes back malformed.
An answer still without a verdict is *unjudged*. It is
left out of accuracy and of the failure counts, rather than blamed on the
generator.

<a id="rag-judge" name="rag-judge"></a>

```python
%%tab pytorch
LABELS = d2l.api_unpack('lm-rag-judge-labels-v1')  # the judge's selection
REC_DIR = os.path.join('..', 'data', 'lm-api', 'record',
                       ARTIFACTS['rag-judge-cache'][0])
VERDICTS = ['correct', 'faithful', 'supported']
ANSWERS = {(r['config'], r['qid']): r for r in GENS.to_dict('records')}
JUDGE_ID = f'{JUDGE["model"]}@{JUDGE["revision"]}'

def passage(cid):
    c = CHUNKS[cid]
    return ' > '.join(c['heading_path']) + '\n' + c['text']

def judge_client(backend, cache, mode='replay', url='http://127.0.0.1/v1'):
    """The judge through a local vLLM server or OpenRouter (same weights,
    BF16), recording to or replaying from cache."""
    if backend == 'local':
        return d2l.rag_judge_client(url, cache=cache, mode=mode)
    with open(os.path.join(LABELS, 'listing.json')) as f:
        listing = json.load(f)
    client = d2l.openrouter_api(
        'qwen/qwen3.8-27b', 'deepinfra/bf16', listing=listing, cache=cache,
        mode=mode, cost_cap_usd=15.0, reasoning={'enabled': True})
    client.timeout = 3600.0  # a request may take minutes
    return client

def judge_records(clients, recs, concurrency, backend, first=0):
    """Judgment records of answer records (dicts). clients: one judge
    client per server; an answer goes to the server its key picks, so a
    request that repeats meets the same server and cache; concurrency:
    requests in flight per server. first: the index of clients[0]."""
    part = [int(d2l._rag_answer_key(r), 16) % len(clients) for r in recs]
    out = [None] * len(recs)

    def work(k):
        idx = [i for i, p in enumerate(part) if p == k]
        v = d2l.rag_judge(clients[k], None, [ITEMS[recs[i]['qid']]
                                             for i in idx],
                          [recs[i] for i in idx],
                          [[passage(c) for c in recs[i]['context_ids']]
                           for i in idx], batch_size=concurrency,
                          max_new_tokens=JUDGE['max_new_tokens'])
        for i, x in zip(idx, v):
            out[i] = dict(x, server=first + k)

    with concurrent.futures.ThreadPoolExecutor(len(clients)) as ex:
        list(ex.map(work, range(len(clients))))  # raises what work raised
    return [dict(config=r['config'], qid=r['qid'], concurrency=concurrency,
                 backend=backend, judge=JUDGE_ID,
                 answer_sha=d2l._rag_answer_key(r),
                 max_new_tokens=JUDGE['max_new_tokens'], **x)
            for r, x in zip(recs, out)]

def no_verdict(v, rec):
    """Whether the judge left out a verdict it was asked for on answer
    record rec (its reply cut off or malformed, twice)."""
    if d2l._rag_abstained(rec['answer']):
        return False  # decided by rule
    keys = VERDICTS if len(rec['context_ids']) else ['correct']
    return any(v[k] is None for k in keys)

JUD_FILE = d2l._rag_run_path('rag-judge', RERUN)
if 'rag-judge' in RERUN:
    d2l._rag_free_generator()
    for R in RET.values():
        R.release()
    big = sum(torch.cuda.get_device_properties(i).total_memory > 22 * 2**30
              for i in range(torch.cuda.device_count()))
    vllm = os.environ.get('D2L_VLLM') or shutil.which('vllm')
    backend = ('local' if vllm and big else 'openrouter'
               if os.environ.get('OPENROUTER_API_KEY') else None)
    assert backend, ('judging needs vLLM (D2L_VLLM) and a 24 GB GPU, or '
                     'OPENROUTER_API_KEY for the same model on OpenRouter')
    old = d2l._rag_load_judgments(JUD_FILE if os.path.exists(JUD_FILE) else
                                  d2l.lm_registered(ARTIFACTS['rag-judge'][0]))
    key = dict(zip(zip(GENS.config, GENS.qid), GENS.answer_sha))
    rule = set(zip(GENS.config[GENS.abstained], GENS.qid[GENS.abstained]))
    rows = [r for r in old.to_dict('records')  # this judge, these answers
            if r['judge'] == JUDGE_ID and
            key.get((r['config'], r['qid'])) == r.get('answer_sha')]
    print(f'{len(old) - len(rows)} verdicts of another judge or on answers '
          'no longer present')
    rows = [r for r in rows  # abstentions: decided again, by rule (no call)
            if (r['config'], r['qid']) not in rule]
    done = {(r['config'], r['qid']) for r in rows
            if r['concurrency'] == CONCURRENCY}
    todo = [r for r in GENS.to_dict('records')
            if (r['config'], r['qid']) not in done]
    os.makedirs(REC_DIR, exist_ok=True)
    servers = d2l.rag_judge_servers() if backend == 'local' else []
    try:
        with concurrent.futures.ThreadPoolExecutor(max(1, len(servers))) as ex:
            urls = (list(ex.map(lambda s: s.start(), servers)) if servers
                    else ['http://127.0.0.1/v1'])
        print(f'judge backend: {backend}, {len(urls)} server(s), ready '
              f'{(time.time() - T0) / 60:.1f} min after the start')
        clients = [judge_client(backend, os.path.join(
            REC_DIR, f'judge-{k}.jsonl'), 'record', u)
            for k, u in enumerate(urls)]
        last = 0.0  # a chunk starts only if it should end within budget
        # a request that fails twice raises: the chunks saved so far stay,
        # the recorded replies too, and the next run resumes
        while todo and time.time() - T0 + last < 60 * JUDGE_MINUTES:
            t = time.time()
            rows += judge_records(clients, todo[:CHUNK], CONCURRENCY, backend)
            todo, last = todo[CHUNK:], time.time() - t
            d2l.write_jsonl(JUD_FILE, rows)  # a stopped run resumes here
            print(f'{len(rows)} judged, {len(todo)} to go, '
                  f'{(time.time() - T0) / 60:.1f} min')
        base = sorted(r['qid'] for r in rows if r['config'] == 'base' and
                      r['concurrency'] == CONCURRENCY and
                      r['qid'].startswith('dev'))
        if (not todo and not any(r['concurrency'] != CONCURRENCY
                                 for r in rows)
                and len(base) >= N_REPEAT
                and time.time() - T0 + last < 60 * JUDGE_MINUTES):
            pick = set(random.Random('repeat|0').sample(base, N_REPEAT))
            rows += judge_records(  # one server, twice the requests in flight
                [judge_client(backend, os.path.join(
                    REC_DIR, 'judge-rep16.jsonl'), 'record', urls[0])],
                [r for r in GENS.to_dict('records') if r['config'] == 'base'
                 and r['qid'] in pick and not r['abstained']],  # by rule
                2 * CONCURRENCY, backend)
    finally:
        for server in servers:
            server.stop()
    print(f'{len(todo)} answers still to judge: run D2L_RERUN=rag-judge '
          'again' if todo else 'every answer is judged')
    d2l.lm_save_table(ARTIFACTS['rag-judge'][1], pd.DataFrame(rows),
                      on=['config', 'qid', 'concurrency'],
                      key=ARTIFACTS['rag-judge'][0])
    members = {f: open(os.path.join(REC_DIR, f), 'rb').read()
               for f in sorted(os.listdir(REC_DIR))}
    members['manifest.json'] = json.dumps(dict(
        judge=JUDGE, prompt='RAG_JUDGE_V1', backends=sorted(
            {r['backend'] for r in rows}), concurrency=CONCURRENCY,
        repeat_concurrency=2 * CONCURRENCY, n=len(rows)), indent=1).encode()
    d2l.lm_save_rerun(ARTIFACTS['rag-judge-cache'][1],
                      lambda p: d2l.lm_write_zip(p, members))
    print(f'rag-judge: {(time.time() - T0) / 60:.1f} min since the start')
JUD = d2l._rag_load_judgments(JUD_FILE)
assert (JUD.judge == JUDGE_ID).all(), 'verdicts of another judge'
judged = JUD[JUD.concurrency == CONCURRENCY].merge(  # on these answers
    GENS[['config', 'qid', 'answer_sha']], on=['config', 'qid',
                                               'answer_sha'])
cache = (REC_DIR if 'rag-judge' in RERUN else
         d2l.lm_registered(ARTIFACTS['rag-judge-cache'][0]) and
         d2l.api_unpack(ARTIFACTS['rag-judge-cache'][0]))
first = (judged[(judged.config == 'base') & ~judged.qid.map(  # judged by
    lambda q: ANSWERS['base', q]['abstained'])]  # the model, not by rule
    .sort_values('qid').head(12))
if cache and len(first):  # replayed from the cache: no server, no GPU
    again = pd.concat([pd.DataFrame(judge_records(
        [judge_client(g.backend.iloc[0], os.path.join(
            cache, f'judge-{int(k)}.jsonl'))],
        [ANSWERS[c] for c in zip(g.config, g.qid)], CONCURRENCY,
        g.backend.iloc[0], first=int(k)))
        for k, g in first.groupby('server')]).sort_values('qid')
    assert (again[VERDICTS].astype(str).values ==
            first[VERDICTS].astype(str).values).all()
    print(f'{len(first)} base judgments replayed from the judge cache: '
          'identical')
here = judged.merge(G[['config', 'qid']])  # this section's dev arms
print(pd.DataFrame({
    'answers': G.groupby('config').size(),
    'judged': here.groupby('config').size(),
    'unjudged': here.assign(none=here.correct.isna()).groupby(
        'config').none.sum()}).reindex(ARMS).fillna(0).astype(int).to_string())
print('unjudged: no verdict on correctness after the one retry (left out '
      'of accuracy)')
```

The replayed verdicts match the recorded ones, and every answer of the
four arms has a verdict.

The judge itself was chosen by measurement. Two frontier models from other
families, Claude Opus 5.5 and Gemini 4 Argon, labeled 200 answers of an
earlier, smaller generator, Qwen3-4B, and nine Qwen candidates of three
sizes judged the same answers, with thinking on and off. With thinking off
every candidate was lenient, passing many answers that both labelers call
wrong. With thinking on, a judge works through the key facts before it
decides, which is what catches a missing fact; the smaller candidates,
however, often reasoned until their replies were cut off, and agreed less
with the labelers. Half of the 200 answers served this choice, and the
other 100 tested it. The chosen judge then ran with 8-bit weights; with
4-bit weights it must pass the test again. That set has a second flaw: our
generator is stronger than Qwen3-4B, and its mistakes may be subtler. The
same two labelers therefore also labeled 100 base answers of Qwen3.5-9B on
`dev`, the *calibration set*. The next cell compares the judge, on both
sets, with each labeler and with their *consensus*, the answers on which
both agree. On `correct`, ten of the hundred verdicts of the calibration
set are the rule's rather than the judge's, because the answers abstain.

<a id="rag-judge-validation" name="rag-judge-validation"></a>

```python
%%tab pytorch
CAL_LABELS = d2l.api_unpack('lm-rag-judge-labels-v2')  # this generator's
V1_VERDICTS = d2l.api_unpack('lm-rag-judge-v1cal-v1')  # this judge on v1
read = lambda d, f: [json.loads(l) for l in open(os.path.join(d, f))]

def by_rule(p, v):
    """Verdicts v (dict) with correct decided by rule as rag_judge does:
    an abstention is correct exactly for an unanswerable question, and an
    answer to an unanswerable question is wrong."""
    v = dict(v)
    if d2l._rag_abstained(p['answer']):
        v.update(correct=not ITEMS[p['qid']]['answerable'], faithful=True)
    elif not ITEMS[p['qid']]['answerable']:
        v['correct'] = False
    return v

def kappa(a, b):
    """Cohen's kappa of two 0/1 arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return ((a == b).mean() - pe) / (1 - pe) if pe < 1 else 1.0

def agreement(a, b, n_boot=2000, seed=0):
    """Agreement and kappa with 95% intervals, pairs resampled."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boot = [(a[i] == b[i]).mean() for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    rng = np.random.default_rng(seed)
    kb = [kappa(a[i], b[i]) for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    q = lambda x: np.quantile(x, [0.025, 0.975])
    return ((a == b).mean(), *q(boot)), (kappa(a, b), *q(kb))

def calibrate(cal, v, lab, name):
    """Print the judge's agreement with each labeler and their consensus,
    the labelers' with each other and the rule's decision on acceptance;
    cal: the labeled answers, v: the judge's verdicts on them (dicts),
    lab: qid -> labels."""
    rows = []
    for k in ('correct', 'faithful'):
        for who, field in (('frontier', f'{k}_frontier'),
                           ('second', f'{k}_second'), ('consensus', k)):
            keep = [(x[k], lab[p['qid']][field]) for p, x in zip(cal, v)
                    if None not in (x[k], lab[p['qid']][field])]
            (acc, alo, ahi), (kap, klo, khi) = agreement(*zip(*keep))
            rows.append({'verdict': k, 'against': who, 'pairs': len(keep),
                         'agreement': f'{acc:.2f} [{alo:.2f}, {ahi:.2f}]',
                         'kappa': f'{kap:.2f} [{klo:.2f}, {khi:.2f}]'})
    print(f'{name}:\n' + pd.DataFrame(rows).to_string(index=False))
    for k in ('correct', 'faithful'):
        pairs = [(lab[p['qid']][f'{k}_frontier'],
                  lab[p['qid']][f'{k}_second']) for p in cal]
        print(f'the two labelers on {k}: kappa '
              f'{kappa(*zip(*[t for t in pairs if None not in t])):.2f}')
    wrong = [x['correct'] for p, x in zip(cal, v)
             if lab[p['qid']]['correct'] is False]  # both labelers: wrong
    print(f'the judge passes {sum(w is True for w in wrong)} of the '
          f'{len(wrong)} answers both labelers call wrong')
    for k in ('correct', 'faithful'):  # the rule, written down beforehand
        (acc, _, _), (_, klo, _) = agreement(*zip(*[
            (x[k], lab[p['qid']][k]) for p, x in zip(cal, v)
            if None not in (x[k], lab[p['qid']][k])]))
        print(f'judge against the consensus on {k}: agreement {acc:.2f}, '
              f'kappa interval from {klo:.2f}:\n  ' + (
                  'accepted (agreement >= 0.8, kappa interval above 0.4)'
                  if acc >= 0.8 and klo > 0.4 else 'not accepted: claims '
                  'that rest on it carry the agreement'))

cal = read(CAL_LABELS, 'pairs.jsonl')  # base answers on dev, as recorded
lab = {r['qid']: r for r in read(CAL_LABELS, 'dev_judge_labels.jsonl')}
jb = judged[judged.config == 'base'].set_index('qid')
assert all(jb.answer_sha[p['qid']] == d2l._rag_answer_key(p)
           for p in cal), 'labels on other answers than the judged ones'
v = [{k: None if (x := jb.loc[p['qid'], k]) is None else bool(x)
      for k in VERDICTS} for p in cal]  # Python bools
graded = [not d2l._rag_abstained(p['answer']) for p in cal]
unans = [not ITEMS[p['qid']]['answerable'] for p in cal]
print(f'{len(cal)} calibration answers of {GEN}, base on dev; '
      f'{sum(not g or u for g, u in zip(graded, unans))} are decided by '
      f'rule on correct\n  ({len(cal) - sum(graded)} abstain, '
      f'{sum(g and u for g, u in zip(graded, unans))} answer an '
      'unanswerable question); unjudged (left out): '
      f'{sum(x["correct"] is None for x in v)}')
calibrate(cal, v, lab, 'this generator\'s answers (labels-v2)')

# The earlier set: 100 answers of Qwen3-4B, the half of labels-v1 that
# did not serve the judge's selection, judged by this judge
old_cal = [p for p in read(LABELS, 'pairs.jsonl') if p['set'] ==
           'calibration']
v1 = {r['qid']: r for r in read(V1_VERDICTS, 'verdicts.jsonl')}
assert {r['judge'] for r in v1.values()} == {JUDGE_ID}
old_cal = [p for p in old_cal if p['qid'] in v1]  # those it was asked
lab1 = {r['qid']: r for r in read(LABELS, 'dev_judge_labels.jsonl')}
print()
calibrate(old_cal, [by_rule(p, {k: v1[p['qid']][k] for k in VERDICTS})
                    for p in old_cal], lab1,
          f'the earlier set: {len(old_cal)} answers of Qwen3-4B (labels-v1)')
old = next(c for c in json.load(open(os.path.join(
    LABELS, 'candidates', 'table.json'))) if c['name'] == 'qwen35-4b-off')
oc = old['calibration']['correct']
print(f'the old judge (Qwen3.5-4B, thinking off) there on correct: '
      f'agreement {oc["acc"]:.2f}, kappa {oc["kappa"]:.2f} '
      f'[{oc["k_lo"]:.2f}, {oc["k_hi"]:.2f}];\n  it passes '
      f'{old["calibration"]["false_correct"][0]} of the '
      f'{old["calibration"]["false_correct"][1]} answers the labelers call '
      'wrong')
if len(JUD) and 2 * CONCURRENCY in JUD.concurrency.values:
    J = JUD[JUD.config == 'base']
    n16 = (J.concurrency == 2 * CONCURRENCY).sum()
    both = J.groupby('qid').filter(lambda g: g.concurrency.nunique() == 2)
    changed = both.groupby('qid').apply(lambda g: (g[VERDICTS].astype(
        str).nunique() > 1).any(), include_groups=False)
    print(f'judged again on one server at concurrency {2 * CONCURRENCY} '
          f'(first run {CONCURRENCY} per server):\n  {changed.sum()} of '
          f'{len(changed)} answers changed a verdict (of {N_REPEAT} drawn, '
          f'{N_REPEAT - n16} abstentions are decided by rule)')
```

We accept a judge whose agreement with the consensus is at least 0.8 and
whose κ interval stays above 0.4, well clear of chance. On the earlier set
the judge passes easily. It agrees with the consensus on 97% of the
`correct` verdicts and on 94% of the `faithful` ones, with κ of 0.91 and
0.80, and it passes none of the 21 answers that both labelers call wrong.
These numbers flatter, because the consensus leaves out the hard answers
on which the labelers disagree. The fair comparison is with each labeler
alone. There the judge reaches κ 0.89 and 0.77 on `correct`, and the
labelers reach 0.81 with each other: the judge is about as reliable as a
third labeler. The judge it replaced, a 4B model with thinking off, passed
14 of those 21 wrong answers, which is the leniency the selection was meant
to remove.

On the answers of our own generator the same rule rejects the judge, and κ
tells us little about why. The judge agrees with the consensus on 97% of
the `correct` verdicts and on 98% of the `faithful` ones, yet κ on
`correct` is 0.00, with an interval from 0.00 to 1.00. This is the effect
we met with the checker and the verifier: Qwen3.5-9B answers well, and of
the 93 answers on which the labelers agree they call only 3 wrong. With so
few wrong answers, nearly all of the agreement is the agreement that the
shares alone predict, and the interval says that κ could be anything. The
three answers do tell us something, though. Each leaves out one key fact,
and the judge passes all three: it is lenient about an omitted fact, the
generator's most common mistake. The labelers agree with each other less
than on the earlier set, with κ 0.47 on `correct` and 0.64 on `faithful`.
As the rule prescribes, claims that rest on the judge carry its agreement
rather than κ. The leniency also sets a direction. On these answers the
judge errs toward passing, so the accuracies it reports are, if anything,
too high. A last limit no calibration on these labels removes: the labels
come from models, not from people.

A practical note for readers who want to regenerate the verdicts. This
takes vLLM, an inference server that batches many requests on the GPU,
here one copy of the judge's 4-bit weights on each 24 GB GPU. vLLM pins
its own PyTorch, so it lives in an environment of its own (`uv venv`, then
`uv pip install vllm==0.33.0`), whose `vllm` executable the variable
`D2L_VLLM` names. Without such a GPU the same model, in bf16, can be
called on OpenRouter for about \$3 per 1,000 judgments. Other weights
give other verdicts on some answers, however: on the 198 labeled answers
of Qwen3-4B, the judge's 8-bit and 4-bit builds disagree on `correct` for
about one answer in fifteen.

#### The Baseline Report <a id="the-baseline-report" name="the-baseline-report"></a>

Before the averages, one answer. The chapter began by asking how the book's
old `load_array` helper decides whether to shuffle its data, and the
retriever of [Section 19.4](#sec_lm_retrieval) ranks the passage that says so
first. The next cell prints what the generator replies to that question
without passages and with the baseline's five, each with the judge's
verdicts.

<a id="rag-load-array" name="rag-load-array"></a>

```python
%%tab pytorch
# The question of the chapter's introduction, about load_array (dev-0001),
# answered without passages and by the baseline, with the judge's verdicts
item = ITEMS['dev-0001']
wrap = lambda t, first='': textwrap.fill(t, 96, initial_indent=first,
                                         subsequent_indent='    ')
print(wrap(f'question: {item["question"]}'))
print(wrap(f'reference: {item["reference"]}'))
for c in ('closed', 'base'):
    rec = ANSWERS[c, item['qid']]
    jv = judged[(judged.config == c) & (judged.qid == item['qid'])]
    verdicts = ', '.join(f'{k} {jv[k].iloc[0]}' for k in VERDICTS
                         if len(jv) and pd.notna(jv[k].iloc[0]))
    print(f'\n{c}, {len(rec["context_ids"])} passages; judge: '
          f'{verdicts or "no verdict"}')
    print(wrap(rec['answer'], '    '))
```

Without passages the generator invents a plausible mechanism, a `shuffle`
argument that the caller sets, and never mentions `is_train`; the judge
marks the answer wrong. With the five retrieved chunks it says that
`is_train` is passed to the `DataLoader` as `shuffle`, which is the book's
answer, and it cites the passage it took this from. This is the system
doing what it was built for: the judge calls the answer correct, faithful
and supported.

In the report each rate carries a 95% interval that resamples documents,
since questions drafted from one document share its difficulty, and each
difference between arms is paired over the same questions
([Section 18.5](24_chapter_lm-01-pretrained.md#sec_lm_eval_suites), [Paired Comparisons](33_chapter_mdl-probability-statistics-05-statistics.md#subsec_mdl-paired-comparisons)).

One row of the report is worth predicting before it is read.
`base-repeat` sends the same 240 prompts to the same model with greedy
decoding, and only the neighbors in each batch of eight differ. How many of
its answers will change?

<a id="rag-baseline-report" name="rag-baseline-report"></a>

```python
%%tab pytorch
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
boot, paired = d2l._rag_boot, d2l._rag_paired  # 'mean [95% interval]'
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {c: scores(c) for c in ('closed', 'base', 'oracle', 'base-repeat')
     if ready(c)}
METRICS = ['recall@5', 'cov@3000', 'accuracy', 'faithful', 'cite_precision',
           'cite_recall', 'supported']
if len(S) == 4:
    rows = {c: {m: boot(S[c][m], cluster=S[c].cluster) for m in METRICS}
            for c in ('closed', 'base', 'oracle')}
    for m in ('recall@5', 'cov@3000'):  # the oracle bypasses retrieval
        rows['oracle'][m] = 'n/a'
    for c in rows:
        s = S[c]
        rows[c]['abstain, unanswerable'] = boot(
            s.abstained[~s.answerable], cluster=s.cluster[~s.answerable])
        rows[c]['abstain, answerable'] = boot(
            s.abstained[s.answerable], cluster=s.cluster[s.answerable])
    print(pd.DataFrame(rows).to_string())
    print('unjudged, left out of accuracy: ' + ', '.join(
        f'{c} {S[c].accuracy.isna().sum()}' for c in S))
    B = S['base']
    ans = lambda m: m.answerable_a
    spec = lambda m: m.answerable_a & m.book_specific_a
    print(pd.DataFrame([
        ('base - closed', 'all', paired(B, S['closed'], 'accuracy')),
        ('oracle - base', 'all', paired(S['oracle'], B, 'accuracy')),
        ('oracle - base', 'answerable', paired(S['oracle'], B, 'accuracy',
                                               ans)),
        ('base - closed', 'book-specific, answerable',
         paired(B, S['closed'], 'accuracy', spec)),
        ('base-repeat - base', 'all (other batches only)',
         paired(S['base-repeat'], B, 'accuracy'))],
        columns=['difference', 'questions', 'accuracy [95% CI]'])
          .to_string(index=False))
    print(f'oracle - base on faithful: {paired(S["oracle"], B, "faithful")}')
    C = S['closed'][S['closed'].answerable & S['closed'].book_specific]
    Bs = B[B.answerable & B.book_specific]
    print(f'book-specific answerable questions ({len(C)}): closed book '
          f'{boot(C.accuracy, cluster=C.cluster)},\n  '
          f'base {boot(Bs.accuracy, cluster=Bs.cluster)}')
    A = B[B.answerable].merge(S['closed'][['qid', 'accuracy']], on='qid',
                              suffixes=('', '_closed'))
    for name, m in (('a relevant chunk in the context', A.hit == 1),
                    ('no relevant chunk in the context', A.hit == 0),
                    ('closed-book arm correct', A.accuracy_closed == 1),
                    ('closed-book arm wrong', A.accuracy_closed == 0)):
        print(f'base accuracy, {name} ({m.sum()}): '
              f'{boot(A.accuracy[m], cluster=A.cluster[m])}')
if {'base', 'base-repeat'} <= set(GENS.config):  # answers, not verdicts
    b, r = (GENS[(GENS.config == c) & (GENS.split == 'dev')].set_index('qid')
            for c in ('base', 'base-repeat'))
    r = r.loc[b.index]
    same_ctx = b.context_ids.map(tuple) == r.context_ids.map(tuple)
    differ = b.answer != r.answer
    print(f'base and base-repeat (same questions, other batches): '
          f'{(~same_ctx).sum()} of {len(b)} contexts differ\n  (the query '
          f'embeddings were batched differently too);\n  with the same '
          f'context {differ[same_ctx].sum()} of {same_ctx.sum()} answers '
          f'differ')
print('* fewer than 100 questions (documents resampled)\n+ fewer than 30 '
      'documents: questions resampled, an interval that is likely too '
      'narrow')
```

Not one of the 240 contexts changed, yet 95 of the 240 answers did: 40%.
Accuracy moved by less than its noise: the difference is $-0.017$, with an
interval from $-0.04$ to +0.01 that includes zero. Nothing is broken. When the padding of a prompt's batch
changes, so does the shape of every matrix product, and the GPU may add the
same bf16 numbers in another order; the logits move by a few rounding steps.
Wherever the two likeliest tokens are nearly tied, that flips the greedy
choice, and from that token on the answer takes another path.
[Fused Kernels](24_chapter_lm-01-pretrained.md#subsec_lm_hf_kernels) met the same near-ties when it changed a
batch from one prompt to two.

Greedy decoding is therefore deterministic only for a fixed batch,
precision and kernel. An evaluation must batch the configurations it
compares alike, or count re-batching as noise ([Section 18.4](24_chapter_lm-01-pretrained.md#sec_lm_scoring)).
Here re-batching moves accuracy by up to about 0.04, and a change to the
pipeline has to do better than that before we believe it. The judge's
server batches its requests too, so the same effect reaches the verdicts:
judged again with twice as many requests in flight, 5 of 54 answers changed
a verdict. Every arm was judged at the same concurrency, so this noise
widens the paired intervals rather than favoring one arm.

With the size of the noise known, the rest of the report reads quickly. A
relevant chunk is among the first five for 97% of the answerable
questions: retrieval is nearly solved here. That should not surprise us.
The questions were drafted from the book's passages and, like the first
example, often reuse their words, and Lee et al. (2019)
observed that when the people asking already know the answer, BM25 alone
retrieves well. With those chunks the generator answers 0.91 of all `dev`
questions correctly, and without them 0.32, a gain of about 0.6. The
closed-book score is not zero, nor should it be: the book is public, and
some questions ask for general knowledge. On the 145 answerable questions
that the checker marked as specific to the book, closed-book accuracy falls
to 0.15, against 0.91 with retrieval. That pair of numbers is the case for
retrieval. Nor do the passages merely jog the generator's memory: the
baseline answers about nine in ten answerable questions correctly, both
where the closed-book arm was right and where it was wrong.

The answers mostly come from their passages. The judge calls 0.93 of them
faithful and finds the cited passages sufficient for 0.87. Citation
precision is 0.72 and recall 0.88; precision from gold spans is strict,
since a citation of a supporting passage that is not gold counts against
it. The baseline abstains on 19 of the 20 unanswerable questions and on 1%
of the answerable ones.

The oracle arm answers 0.93 of all questions. Its context holds a relevant
chunk for every answerable question, which is why its citation precision
is 1.00 by construction, and its Recall@5 and coverage are `n/a`: it
bypasses the retriever. Nor are its answers more faithful: 0.94 against
the baseline's 0.93, a difference whose interval runs from $-0.03$ to
+0.04. On the answerable questions its gain over the baseline is +0.02,
with an interval from $-0.03$ to +0.07, and cannot be told from zero. Why
so little? Call a question a *hit*
when its context holds a relevant chunk. Let $h$ be the share of hits among
the answerable questions, and $a\_1$ and $a\_0$ the accuracy on hits and on
misses. Then the accuracy on the answerable questions is

$$\textrm{accuracy} = h\\, a\_1 + (1 - h)\\, a\_0.$$

<p align="right">(19.5.1)</p>

<a id="eq_lm_rag_hit" name="eq_lm_rag_hit"></a>

Accuracy is a mixture of how often retrieval succeeds and how well the
generator does in each case. Here 213 of 220 contexts hold a relevant chunk,
$h = 213/220$, with $a\_1 = 0.93$, and $a\_0 = 0.29$ on the seven misses. A
perfect retriever can only turn those seven misses into hits. If the
accuracy on hits stayed at $a\_1$, it would add
$(1 - h)(a\_1 - a\_0) \approx 0.032 \times 0.64 \approx 0.02$: there is no
room left for retrieval to show a gain, and the oracle's +0.02 matches that
estimate. The bold step is the assumption that $a\_1$ stays
put. The oracle passes only the gold chunks, about 480 context tokens
against the baseline's 1,700, and so also removes passages that might
distract the generator. Whether that raises the accuracy on hits, 240
questions cannot tell.

Of everything in this section, the decomposition [Eq. 19.5.1](#eq_lm_rag_hit) is
the result to remember. Before a single change has been tried, it says
which stage to improve first, and here it points at the generator: of the
20 errors on answerable questions, 15 were made with a relevant passage in
the context.

The wrong answer that opened this section is one of those fifteen: its
passage was in the context, ranked first. Which stage lost each of them,
and would another chunking, query or context have saved some?
[Section 19.6](#sec_lm_rag_fixes) changes one stage at a time and sorts the
failures by stage.

### Summary <a id="summary-5" name="summary-5"></a>

When a retrieval-augmented generator answers wrongly, one accuracy number
cannot say which of its stages failed, although each stage needs a
different repair. Locating the failure takes instruments: questions over
the corpus with known answers and gold spans, here drafted and checked by
models rather than people; a judge checked against independent labels
before any accuracy is read; and a measurement of each stage on its own,
between a floor without passages and a ceiling with only the right ones. On
this book the baseline answers 0.91 of the `dev` questions against 0.32
without passages. Retrieval is nearly solved, the decomposition
$h\\,a\_1 + (1-h)\\,a\_0$ leaves a perfect retriever almost nothing to add, and
most wrong answers had a relevant passage in the context: the generator
limits accuracy. Greedy decoding in bf16 also depends on the batch, which
changed 40% of the answers and not accuracy.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. <a id="ex_lm_rag-position" name="ex_lm_rag-position"></a>[code] **The position of the answering passage.** Take the answerable
   `dev` questions whose baseline context holds exactly one relevant chunk.
   Build contexts of five chunks with the relevant chunk at positions 1 to 5
   and the other four in rank order.
    1. Predict how accuracy depends on the position, then measure it, with
       paired intervals against position 1. Judging needs the judge server
       on a 24 GB GPU of its own. With one GPU, measure instead how often the
       answer cites the relevant passage at each position, which needs no
       judge.
    1. Does the result show the dip in the middle that
       Liu et al. (2024) found in long contexts? Build longer
       contexts from more chunks of the book until it does, or until 6,000
       tokens, and report the length at which the middle positions fall
       behind, if any. With one GPU, again count citations of the relevant
       passage instead of judging.

1. <a id="ex_lm_rag-citations" name="ex_lm_rag-citations"></a>[code] **Citation precision against support.** Citation precision from
   gold spans counts every cited passage that is not gold as a mistake.
    1. Collect the baseline answers that cite at least one passage outside
       the gold chunks. Read 20 of them with their passages and count the
       citations that do support their sentence.
    1. Compare citation precision with the judge's `supported` verdict per
       answer. On how many answers do they disagree, and on your 20, which
       of the two is right more often?

1. <a id="ex_lm_rag-invest" name="ex_lm_rag-invest"></a>**Which stage to improve first.** A colleague's pipeline puts a
   relevant chunk in the context for 90% of the questions, and its
   accuracy is 0.7 with one and 0.2 without.
    1. Use [Eq. 19.5.1](#eq_lm_rag_hit) to compute its accuracy, and its accuracy
       with an oracle context, assuming that the accuracy given a hit stays
       at 0.7. Which gains more: a perfect retriever, or raising the
       accuracy given a hit to 0.8?
    1. Why is "the accuracy given a hit stays at 0.7" an assumption? Name a
       way in which a perfect retriever would also change the accuracy
       given a hit, and say why the oracle arm of this section cannot tell
       whether it does.
    1. Suppose two configurations disagree on 10% of 240 questions. Estimate
       the standard error of the paired difference in accuracy, and the
       smallest gain a 95% interval would separate from zero. Which of the
       two improvements could 240 questions detect?

1. <a id="ex_lm_rag-kappa" name="ex_lm_rag-kappa"></a>**Agreement without information.** On whether an item's answer is
   unique, the verifier and the checker agree on 96% of 536 items, with
   κ = 0.00.
    1. Write down a table of counts over the 536 items (both pass, only the
       verifier passes, only the checker passes, both reject) with
       agreement 0.96 and κ = 0. What must one of the two raters do?
    1. Show that κ = 0 exactly when the share of items that both reject
       equals the product of the two raters' rejection rates.
    1. A judge passes 95% of the answers, and a labeler 90%. What is the
       largest κ the two can reach, whatever the answers? What does this
       mean for comparing κ across sets of answers that a generator gets
       right at different rates?

1. <a id="ex_lm_rag-hand-labels" name="ex_lm_rag-hand-labels"></a>[code] **Hand labels against the verifier.** Draw 20 `dev` items and 10
   candidates that the frontier verifier rejected (from the recorded
   responses of `lm-book-qa-api-cache-v1`), with seed 0, and hide which is
   which.
    1. For each, read the question, the reference and the gold span, and
       decide yourself whether it stands alone, whether the reference is
       supported and complete, and whether the answer is unique.
    1. Compute your agreement with the verifier and Cohen's κ, with a
       bootstrap interval. What can 30 items show, and what can they not?
    1. Read the items on which you disagree. Are they errors of the model,
       or of yours?

## Failures and Fixes in Retrieval-Augmented Generation <a id="sec_lm_rag_fixes" name="sec_lm_rag_fixes"></a>

Suppose you have built the pipeline of [Section 19.5](#sec_lm_rag) and are looking
at the 21 `dev` questions it gets wrong. The natural impulse is to start
fixing. Most people who build such systems have a favorite repair: smaller
chunks, a rewritten query, more passages in the prompt, a sterner
instruction to the generator. Each is plausible, and each has a paper that
reports a gain. Yet this baseline already puts a relevant chunk into the
context for 213 of the 220 answerable questions, and the wrong answer that
opened [Section 19.5](#sec_lm_rag) had its passage ranked first. Which of the
favorites can help a system like that, and how would we know?

In this section the measurements choose. We change one stage at a time and
compare with the baseline on the same questions. We sort the wrong answers
by the first stage that lost them. And we test the repair of the largest
class, written down before any failure was counted, while 240 `test`
questions are read only once. None of this is new: medicine has run its clinical
trials this way for decades, with a control measured on the same patients
and an analysis fixed before the data come in. Here the procedure will
matter more than any of the repairs. A short derivation then asks whether
the answers alone could teach the retriever which passages the generator
can use. The section ends on the question that longer context windows keep
raising: is retrieval needed at all when whole chapters fit into the
prompt?

The first cells load what [Section 19.5](#sec_lm_rag) built: its configurations,
the corpus with its two retrievers, the recorded answers with the judge's
verdicts, and the library's helpers for paired intervals. They hold no new
idea, and a first reading can skip to [Changing One Stage at a Time](#subsec_lm_rag_stages). As
there, a normal run replays the recorded answers and verdicts, and
`D2L_RERUN` regenerates them.

<a id="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-1" name="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-1"></a>

```python
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-2" name="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-2"></a>

```python
%%tab pytorch
import json
import os
import pandas as pd
import random
import re
import textwrap
import time
import transformers
import warnings
```

<a id="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-3" name="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-3"></a>

```python
%%tab pytorch
# The settings of the previous section: reading its records checks them
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (  # pinned in the notebook, as there
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB = d2l.DEFAULT_EMBEDDER
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
BASE, STAGES, CONTROLS = d2l.RAG_BASE, d2l.RAG_STAGES, d2l.RAG_CONTROLS
RERUN = d2l._rag_rerun()  # here: rag-cards, -gen-stages, -gen-fix
assert GPU or not RERUN - {'rag-cards'}, 'answers need a GPU'
K, BUDGET, DEPTH = BASE['k'], BASE['budget'], 50  # passages; tokens; ranking
BATCH = BASE['batch']  # prompts per batch
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
CONCURRENCY, N_CARDS = 8, 50  # requests in flight when judged; cards
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
```

<a id="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-4" name="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-4"></a>

```python
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
mem = lambda m, n, b: d2l.config_memory(transformers.AutoConfig
                                        .from_pretrained(m, revision=REV[m]),
                                        n, b)
g, e, r = mem(GEN, 3300, BATCH), mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
KEEP_GEN = (g['weights'] + e['weights'] + r['weights'] + max(
    e['activations'], r['activations'])) / 2**30 < CARD_GIB
print(f'{len(DEV)} dev and {len(TEST)} test questions; {len(CORPUS):,} '
      f'section chunks and {len(FIXED):,} windows')
```

<a id="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-6" name="rag-failures-failures-and-fixes-in-retrieval-augmented-generation-6"></a>

```python
%%tab pytorch
GENS = d2l._rag_load_gens(RERUN)  # the answers and their verdicts
JUD = d2l._rag_load_judgments(d2l._rag_run_path('rag-judge', RERUN))
boot, ci, paired = d2l._rag_boot, d2l._rag_ci, d2l._rag_paired
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {'base': scores('base')} if ready('base') else {}
print(f'{len(GENS):,} recorded answers in {GENS.config.nunique()} '
      f'configurations, {len(JUD):,} judgments')
if S:
    print(f'baseline accuracy on dev: '
          f'{boot(S["base"].accuracy, cluster=S["base"].cluster)}')
```

### Changing One Stage at a Time <a id="subsec_lm_rag_stages" name="subsec_lm_rag_stages"></a>

Before we generate a single answer, we already know roughly how much a
change on the retrieval side can gain. Accuracy on the answerable
questions is a mixture of the accuracy on hits, the questions whose
context holds a relevant chunk, and the accuracy on misses
([Section 19.5](#sec_lm_rag)). The baseline has 213 hits among 220 answerable
questions, so a perfect retriever could add about 0.02, well inside the
paired intervals of about $\pm 0.03$ that 240 questions give. Retrieval has
almost no room left on this book, because the questions were drafted from
its passages and reuse their words ([Section 19.3](#sec_lm_text_embeddings)); on
a harder collection the balance can reverse. Changes to the order or the
length of the context act on how the generator reads, and the mixture does
not bound them.

Chunking comes first, because it can be measured before any answer is
generated. Section chunks follow the book's headings and paragraphs. Fixed
windows of 256 tokens, overlapping by 64, are cut without regard to the
text. Which of the two covers more? Recall@$k$ cannot compare them fairly,
since five section chunks hold more text than five windows. Coverage at a budget of $T$
tokens, the `cov@T` of [The Pipeline and Its Measurements](#subsec_lm_rag_pipeline), fixes the amount of
text instead: it is the share of answerable questions whose first chunks,
taken in rank order up to $T$ tokens, hold at least half of a gold span.

<a id="rag-coverage" name="rag-coverage"></a>

```python
%%tab pytorch
ANS = [q for q in DEV if q['answerable']]
mode = 'hybrid' if GPU else 'bm25'  # the CPU path: no dense vectors of
COV = {}                            # the 9,447 fixed windows
for name, tag in (('sections', 'sec512'), ('fixed', 'fix256o64')):
    R = RET[name]
    hits = R.search_batch([q['question'] for q in ANS], k=DEPTH, mode=mode)
    R.release()
    for T in (1000, 2000, 3000):
        COV[tag, T] = np.array([d2l.cov_at_budget(
            [h.chunk_id for h in hs], q, R.corpus, T)
            for hs, q in zip(hits, ANS)], float)
cl = np.array([CLUSTER[q['qid']] for q in ANS])
print(f'{len(ANS)} answerable dev questions, {mode} retrieval')
print(pd.DataFrame({T: {'sections': boot(COV['sec512', T], cluster=cl),
                        'fixed 256/64': boot(COV['fix256o64', T], cluster=cl),
                        'fixed - sections': boot(COV['fix256o64', T],
                                                 COV['sec512', T], cl)}
                    for T in (1000, 2000, 3000)}).T.rename_axis('cov@T')
      .to_string())
```

Section chunks cover more when the budget is tight: 0.91 of the questions
at 1,000 tokens against 0.86 for windows, a gap of 0.05 whose interval
excludes zero. A section holds a span whole where a window may cut it, and
overlapping windows spend part of the budget on text they repeat. By 3,000
tokens both find room, and the gap shrinks to 0.01, well within noise.

Coverage says that the gold text is in the context, not that the generator
uses it. For that we must generate. Each configuration that answers the
questions is an arm of the experiment, as in [Section 19.5](#sec_lm_rag). The
baseline fuses the BM25 and dense rankings by reciprocal ranks and passes
the first five section chunks, best first, with no reranker. The next cell
answers the 240 `dev` questions with five arms that change it:

- fixed windows instead of section chunks, each question getting at most
  the tokens of its baseline context;
- the question rewritten by the generator as a search query, with the
  reranker reordering the fused top 50;
- the baseline context in reverse order, the best chunk next to the
  question;
- a budget of 1,500 tokens, filled in rank order without the limit of five
  chunks;
- the same with a budget of 6,000 tokens.

The second arm bends the rule of one change at a time, and on purpose. A
rewritten query can drift from the question, so it is tested together with
a guard: the reranker reads the original question and reorders what the
rewrite found. The arm therefore adds two stages to the baseline, and its
result belongs to the pair.

A sixth arm is a control rather than a candidate. Packing stops before the
window that would pass the baseline's tokens, so fixed windows get slightly
fewer context tokens than the baseline, and a loss could come from the
missing tokens rather than from the cut. The control, `fixed-over`, packs
windows until they pass the baseline's tokens by less than one window, and
so gets slightly more context than the baseline.

<a id="rag-stages" name="rag-stages"></a>

```python
%%tab pytorch
def context_tokens(recs):
    """Tokens of the context of each answer record: the budget that
    'fixed' gets for the same question."""
    return {r['qid']: sum(CHUNKS[i]['n_tokens'] for i in r['context_ids'])
            for r in recs}

if 'rag-gen-stages' in RERUN:
    names = os.environ.get('D2L_RAG_STAGES', ','.join(STAGES + CONTROLS))
    names = names.split(',')
    assert set(names) <= set(STAGES + CONTROLS), names
    path = d2l._rag_run_path('rag-gen-stages', RERUN)  # the others are kept
    if not os.path.exists(path):  # from an earlier run, else registered
        path = d2l.lm_registered(ARTIFACTS['rag-gen-stages'][0])
    recs = [r for r in d2l._rag_records([path]).to_dict('records')
            if r['config'] not in names]
    tokens = context_tokens(GENS[(GENS.config == 'base') &
                                 (GENS.split == 'dev')].to_dict('records'))
    for name in names:
        c = CONFIGS[name]
        budgets = ({q: t + c.get('over', 0) for q, t in tokens.items()}
                   if c['budget'] == 'base' else None)
        recs += d2l._rag_run_configs([name], DEV, RET, KEEP_GEN, DEPTH,
                                     budgets=budgets)
    d2l._rag_save_gens('rag-gen-stages', recs)
    GENS = d2l._rag_load_gens(RERUN)
rows, BEST = [], None
for c in STAGES + CONTROLS:
    if not (ready('base', c) and 'base' in S):
        continue
    s = scores(c)
    d = s.merge(S['base'], on='qid', suffixes=('', '_b'))
    r = ci(d.accuracy, d.accuracy_b, d.cluster)[0]
    tokens = context_tokens(GENS[(GENS.config == c) & (GENS.split == 'dev')]
                            .to_dict('records'))
    rows.append({'configuration': c,
                 'accuracy': boot(s.accuracy, cluster=s.cluster),
                 'faithful': boot(s.faithful, cluster=s.cluster),
                 'cite precision': boot(s.cite_precision, cluster=s.cluster),
                 'accuracy - base': boot(d.accuracy, d.accuracy_b, d.cluster),
                 'context tokens': f'{np.mean(list(tokens.values())):,.0f}',
                 's per answer': f'{s.latency_s.mean():.2f}',
                 'delta': r.mean, 'excludes 0': r.ci[0] > 0 or r.ci[1] < 0})
if rows:
    T = pd.DataFrame(rows)
    for cols in (['accuracy', 'faithful', 'cite precision'],  # two tables:
                 ['accuracy - base', 'context tokens', 's per answer']):
        print(T[['configuration'] + cols].to_string(index=False))  # width
    print(f'intervals excluding 0: {list(T.configuration[T["excludes 0"]])}')
if sum(r['configuration'] in STAGES for r in rows) == len(STAGES):
    stages = T[T.configuration.isin(STAGES)]  # the rule of the fix step
    BEST = stages.configuration[stages.delta.idxmax()]
    print(f'the largest dev gain: {BEST}')
```

No change raised accuracy measurably. The only gain, from the 6,000-token
budget, is about +0.01, with an interval from $-0.03$ to +0.05; reversing
the order and the rewrite with reranking come out about level with the
baseline. On the retrieval side this is what the
mixture predicted. On the generator's side it is a finding: the generator
did not read measurably better for a different order or for three times the
text.

The two losses teach more. Fixed windows lost 0.09. They had a little less
context than the baseline, about 1,600 tokens against 1,700, but the
control rules the token count out: with about 1,800 tokens, windows still
lost 0.05. Coverage accounts for less than half of the loss. At
budgets near the windows' own, their coverage trails by 0.02 to 0.05. A
question that drops out of coverage falls at worst from the accuracy on
hits to the accuracy on misses, about 0.6 lower, so such a gap could cost
at most about 0.01 to 0.03. The rest is the cut itself, and coverage is
blind to it: it
counts half a gold span as found, and a window can hold that half and cut
off the key fact in the other (Exercise [Coverage of the whole span](#ex_lm_rag-whole-span)).
Chunks that follow the document's structure keep a paragraph whole, and
they gave better answers.

Less context costs accuracy where coverage falls. The 1,500-token budget,
about 1,300 context tokens, lost 0.06, and coverage drops from 0.97 at
2,000 tokens to 0.91 at 1,000. More context, by contrast, did nothing for
accuracy: the 6,000-token budget, about 5,800 context tokens, gained
nothing measurable and doubled the time per answer.

A rule fixed in advance carries the stage change with the largest `dev`
gain to `test`, read once, to see whether a gain this small survives fresh
questions. The cell's last line names the 6,000-token budget, ahead of the
others by two verdicts in 240. But `test` has been read already. It was
read once, with the verdicts of the judge's earlier 8-bit build, when the
same rule named reversing the order. A test set read again after every change of the
verdicts would become development data, so we do not read it again: the
reversed order is the stage change that `test` was read with, at the end of
the next subsection.

### Failures by Stage <a id="subsec_lm_rag_failures" name="subsec_lm_rag_failures"></a>

No change helped on average. Perhaps the 21 wrong answers fail in different
ways, each needing its own repair, and an average over them hides that. To
find out, `classify_failure` asks six questions of each wrong answer, in
pipeline order, and blames the first stage that lost the answer:

1. An unanswerable question was answered: a *false answer*.
2. No relevant chunk is among the first-stage top 50: *not retrieved*.
3. A relevant chunk is in the top 50 but not in the context: *ranked low*.
4. A relevant chunk is in the context and the answer abstains: a *false
   abstention*.
5. A relevant chunk is in the context and the answer, faithful to the
   passages, is incorrect: *ignored*. The answer stays within the passages
   and still misses a key fact that one of them holds.
6. A relevant chunk is in the context and the answer is not faithful:
   *unsupported*.

The order matters more than the names: the first question that holds
decides, so every wrong answer gets exactly one class. The names, in turn,
describe what the answer did, not why; *ignored* says that the fact was
there and did not make it into the answer, which is all the rule can see.
Figure: The five stages of the retrieval-augmented generator, top to bottom… places each class beside its stage.

<a id="rag-failures-failures-by-stage-1" name="rag-failures-failures-by-stage-1"></a>

```python
%%tab pytorch
#@save
def classify_failure(result, item, judge_out, corpus, depth=50):
    """The stage at which an answer failed: 'correct'; an unanswerable item
    answered: 'false_answer'; an answerable one: 'not_retrieved' (no
    relevant chunk in the first-stage top depth), 'ranked_low' (one there,
    none in the context), 'false_abstain' (one in the context, yet the
    answer abstains), 'ignored' (faithful to the context, not correct) or
    'unsupported' (not faithful). 'unjudged' when the judge gave no
    verdict that the class depends on: such an answer has no class."""
    r = result._asdict() if hasattr(result, '_asdict') else result
    true = lambda v: isinstance(v, (bool, np.bool_)) and bool(v)
    given = lambda v: isinstance(v, (bool, np.bool_))
    if not given(judge_out['correct']):
        return 'unjudged'
    if true(judge_out['correct']):
        return 'correct'
    if not item['answerable']:
        return 'false_answer'
    rel = d2l.gold_chunk_ids(item, corpus)
    if not rel & set(r['context_ids']):
        return ('ranked_low' if rel & set(list(r['ranked_ids'])[:depth])
                else 'not_retrieved')
    if d2l._rag_abstained(r['answer']):
        return 'false_abstain'
    if not given(judge_out.get('faithful')):
        return 'unjudged'
    return 'ignored' if true(judge_out['faithful']) else 'unsupported'
```

Each class has its own repair ([Table: The failure classes, the stage each blames, and the fix written down…](#tab_lm_rag_fixes)), written into
`d2l.RAG_FIXES` with the configurations of [Section 19.5](#sec_lm_rag) before any
class was counted.

The failure classes, the stage each blames, and the fix written down for it before the failures were counted.

<a id="tab_lm_rag_fixes" name="tab_lm_rag_fixes"></a>

| class | stage | fix written down in advance |
|---|---|---|
| not retrieved | first-stage retrieval | fuse a third ranking, for the rewritten question, with the BM25 and dense rankings |
| ranked low | reranking, assembly | rerank the top 100 and pass eight chunks |
| ignored | generation | quote the supporting sentences, then answer; best passages at both ends; room for 500 new tokens |
| unsupported | generation | drop each sentence that its cited passages do not support, as the generator judges |
| false answer | generation | abstain below a reranker score tuned on `train` |
| false abstention | generation | state the abstention rule after the passages |

Why write the fixes down first? A fix chosen after reading the failures is
fitted to them, and its gain on the same questions is optimistic, like any
choice made on test data. With the remedies fixed in advance, the data
decide only which class is largest, and the notebook takes that decision by
rule. Experimental science calls this *pre-registration*: the analysis is
written down before the data are seen. It is the hard discipline of this
section, because it forbids the one thing we most want to do after reading
a failure, which is to invent a fix for it.

The next cell counts the classes with intervals and prints five *failure
cards*, records of a failure with its question, answer, ranking and
verdicts. The judge's three verdicts are those of [Section 19.5](#sec_lm_rag): an
answer is correct if it states every key fact, faithful if the passages
support every statement in it, and supported if the passages it cites
suffice on their own. Claude Opus 5.5 also read each card and labeled its
class, and the cell compares these labels, again a model's, with the
rule's.

<a id="rag-failures" name="rag-failures"></a>

```python
%%tab pytorch
CLASSES = ['not_retrieved', 'ranked_low', 'ignored', 'unsupported',
           'false_answer', 'false_abstain']

def classes(config, split='dev'):
    """The failure class (or 'correct') of each judged answer."""
    s = scores(config, split)
    corpus = RET[CONFIGS[config]['chunking']].corpus
    return s.assign(cls=[d2l.classify_failure(r, ITEMS[q], v, corpus, DEPTH)
                         for q, r, v in zip(s.qid, s.record, s.verdicts)])

def class_shares(cls):
    """Count, share and 95% interval of each class among cls (items
    resampled: a multinomial bootstrap)."""
    out = {}
    for c in CLASSES:
        x = (cls == c).to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = d2l.bootstrap_ci(x) if len(x) > 1 else None
        out[c] = (int(x.sum()), x.mean() if len(x) else np.nan,
                  *(r.ci if r else (np.nan, np.nan)))
    return pd.DataFrame(out, index=['count', 'share', 'lo', 'hi']).T

def cites_relevant(row):
    """Whether an answer cites a passage that holds a gold span."""
    ctx, gold = row.record['context_ids'], d2l.gold_chunk_ids(ITEMS[row.qid],
                                                              CORPUS)
    return any(ctx[int(n) - 1] in gold for n in row.record['cited_ids']
               if 0 < int(n) <= len(ctx))  # citations count from 1

LARGEST = FIX = None
if ready('base'):
    BC = classes('base')
    fails = BC[~BC.cls.isin(['correct', 'unjudged'])]
    SH = class_shares(fails.cls)
    SH['cites a relevant passage'] = [
        sum(cites_relevant(r) for r in fails[fails.cls == c].itertuples())
        for c in CLASSES]
    n_un = (BC.cls == 'unjudged').sum()
    print(f'{len(fails)} of {len(BC) - n_un} judged base answers on dev are '
          f'not correct ({n_un} unjudged, left out)')
    print(SH.assign(count=SH['count'].astype(int), share=lambda d: d.apply(
        lambda r: f'{r.share:.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1))
          [['count', 'share', 'cites a relevant passage']].to_string())
    LARGEST = max(CLASSES, key=lambda c: SH.loc[c, 'count'])  # ties: order
    nxt = max((c for c in CLASSES if c != LARGEST),
              key=lambda c: SH.loc[c, 'count'])
    most = SH.loc[LARGEST, 'lo'] > SH.loc[nxt, 'hi']
    FIX = f'fix-{LARGEST}'
    print(f'the largest class: {LARGEST} ({"most failures: its interval "
          "lies above the next" if most else "the intervals overlap"}, '
          f'next {nxt})\nits fix, written down before counting: '
          f'{ {k: v for k, v in CONFIGS[FIX].items() if BASE[k] != v} }')
    rng = random.Random(0)
    sample = sorted(rng.sample(list(fails.qid), min(N_CARDS, len(fails))))
    F_ = fails.set_index('qid')
    cards = [dict(
        qid=q, type=ITEMS[q]['type'], question=ITEMS[q]['question'],
        reference=ITEMS[q]['reference'], key_facts=ITEMS[q]['key_facts'],
        answer=F_.loc[q, 'answer'], ranked_ids=F_.loc[q, 'record'][
            'ranked_ids'][:10], context_ids=F_.loc[q, 'record']['context_ids'],
        relevant=sorted(d2l.gold_chunk_ids(ITEMS[q], CORPUS)),
        cited_ids=F_.loc[q, 'record']['cited_ids'],
        verdicts=F_.loc[q, 'verdicts'], rule=F_.loc[q, 'cls'], labeller=None)
        for q in sample]
    for card in cards[:5]:
        hit = bool(set(card['relevant']) & set(card['context_ids']))
        print('\n' + textwrap.fill(
            f'[{card["rule"]}] {card["qid"]} ({card["type"]}): '
            f'{card["question"]}', 96, subsequent_indent='    '))
        print(textwrap.fill(f'answer: {card["answer"][:300]}', 96,
                            initial_indent='  ', subsequent_indent='    '))
        print(f'  relevant chunk in the context: {hit}\n  verdicts: '
              f'{card["verdicts"]}')
    if 'rag-cards' in RERUN:  # the agent's labels are added before upload
        d2l.lm_save_table(ARTIFACTS['rag-cards'][1], pd.DataFrame(cards),
                          on=['qid'], key=ARTIFACTS['rag-cards'][0])
    path = d2l._rag_run_path('rag-cards', RERUN)
    labelled = [c for c in (d2l.read_jsonl(path).to_dict('records')
                            if path else []) if c.get('labeller')]
    if labelled:
        rule = dict(zip(BC.qid, BC.cls))  # by the current verdicts
        agent = pd.Series({c['qid']: c['labeller']['label']
                           for c in labelled})
        now = agent.index.map(rule)
        print(f'\nthe agent ({labelled[0]["labeller"]["model"]}) against the '
              f'rule on {len(agent)} cards: agreement '
              f'{np.mean(agent.values == now.values):.2f}')
        print(pd.crosstab(pd.Series(now, name='rule'),
                          pd.Series(agent.values, name='agent')))
        f = now != 'correct'  # the cards of failures
        a, r = agent.values[f], now.values[f]
        print(f'on the {f.sum()} failures: the agent agrees with the rule on '
              f'{(a == r).sum()},\n  calls {(a == "correct").sum()} correct '
              f'and blames another stage on '
              f'{((a != r) & (a != "correct")).sum()}')
    else:
        print('\nthe cards carry no labels of a second labeler yet')
```

None of the 21 failures happened at first-stage retrieval, which is what
the hit rate led us to expect. Ignored is the largest class, 8 failures or
0.38 of them, but its interval, [0.19, 0.57], overlaps that of
unsupported, 7 failures and [0.14, 0.52]. Twenty-one failures are a small
sample to divide six ways, and they cannot say which of the two classes is
larger.

The last column shows what the two largest classes have in common. Five
of the 8 ignored answers cite a passage that holds the answer, and so do
all 7 unsupported ones. In these answers the generator found the right
passage and even pointed to it. Then it left out a key fact that the
passages state, or added a claim that they do not support.

How far can we trust the classes? Each of the 21 failures has a card, and
the labeler agrees with the rule on 12 of them, 0.57. It calls 4 correct
and blames another stage on 5. The four are answers that the labeler
accepts and our grading does not. In three the judge insists on a key fact
that the labeler finds stated, if clumsily. In one, an unanswerable question was declined in words other than
the abstention sentence of [Section 19.5](#sec_lm_rag), "I cannot answer this
from the provided passages", which is the only reply our grading counts as
declining. Of the five other attributions, three trace an unsupported
answer to a relevant chunk that was ranked below the context: the answer
went beyond its passages because the passage it needed was missing.

Rule and labeler disagree about whether an answer is wrong about as often
as about where it went wrong. The two largest classes fare differently,
which matters for what comes next. The class the rule is about to pick,
ignored, is the one the labeler confirms most often: 6 of the 8 answers.
Of the 7 unsupported answers it confirms only 2, and blames 3 on ranking.

Let us return to the answer that opened [Section 19.5](#sec_lm_rag). It was picked
by a fixed rule: the first `dev` answer, by question id, whose context held
a relevant chunk, that the judge called incorrect, and whose card the
labeler gave the same class as the rule. With two graders required to
agree, the example is unlikely, though not certain, to be a judge error.

<a id="rag-opening-item" name="rag-opening-item"></a>

```python
%%tab pytorch
# The rule: the first base dev answer (in qid order) with a relevant chunk
# in its context that the judge called incorrect, and whose failure card
# carries the same class from the second labeler as from the rule: a
# failure of the pipeline that two graders agree on, not a judge error
path = d2l._rag_run_path('rag-cards', RERUN)
LABEL = {c['qid']: c['labeller']['label'] for c in (
    d2l.read_jsonl(path).to_dict('records') if path else [])
    if c.get('labeller')}
if 'base' in S and LABEL:
    B = S['base']
    cls = [d2l.classify_failure(r, ITEMS[q], v, CORPUS, DEPTH)
           for q, r, v in zip(B.qid, B.record, B.verdicts)]
    pick = [(q, c) for q, c, h in zip(B.qid, cls, B.hit) if h == 1 and c in (
        'ignored', 'unsupported', 'false_abstain') and LABEL.get(q) == c]
    d2l.print_wrapped(f'{len(pick)} base answers qualify: ' + ', '.join(
        f'{q} ({c})' for q, c in pick), width=96)
    row = B.set_index('qid').loc[pick[0][0]]
    q, rec = ITEMS[pick[0][0]], row.record
    rel = d2l.gold_chunk_ids(q, CORPUS)
    rank = next(i for i, c in enumerate(rec['ranked_ids'], 1) if c in rel)
    wrap = lambda t: textwrap.fill(t, 96, subsequent_indent='    ')
    print('\n' + wrap(f'{q["qid"]} ({q["type"]}): {q["question"]}'))
    print(wrap(f'reference: {q["reference"]}'))
    print(wrap(f'key facts: {q["key_facts"]}'))
    print(f'first relevant chunk at rank {rank}; context:')
    for n, c in enumerate(rec['context_ids'], 1):
        print(f'  [{n}] {c.split(":")[1]}' + (' (relevant)' if c in rel
                                               else ''))
    n, c = next((n, c) for n, c in enumerate(rec['context_ids'], 1)
                if c in rel)
    last = re.split(r'(?<=[.!?])\s+', CHUNKS[c]['text'].strip())[-1]
    print(wrap(f'last sentence of [{n}]: {last}'))
    print(wrap(f'answer: {rec["answer"]}'))
    print(f'verdicts: {row.verdicts}\nclass: {pick[0][1]}, by the rule and '
          'by the second labeler')
```

The answering passage was ranked first, and its last sentence, printed
above and quoted at the start of [Section 19.5](#sec_lm_rag), holds the missing key
fact. The answer cites passages two and three and leaves out that no warning
is given. The passage was neither missing nor contradicted. It was ignored.
And the missing fact is the one a user needs most: nothing tells you that
part of your model is not training.

The rule takes the class with the most failures, ignored, although 21
failures cannot rank it above unsupported; a rule fixed in advance decides
anyway, which is what it is for. Its fix asks the generator to quote before
it answers: to copy the sentences of the passages that answer the
question, each with its passage number, and only then to write the answer.
A fact that has been copied out should be harder to leave out. The fix also
places the best passages at both ends of the context, the positions a
model reads most reliably, and allows 500 new tokens instead of 300, since
the quotes come first.

This is not the fix that `test` was read with. With the judge's earlier
8-bit build the unsupported class was the larger, by 11 failures to 10, so
the rule picked the fix for unsupported answers, and `test` was read once,
with that fix and with the reversed order. That fix checks the answer after
it is written. The answer is split into sentences, and the generator is
asked of each one whether the passages it cites support every fact in it,
a yes or no read off the two labels' probabilities, as the reranker reads
its score. A sentence the check rejects is dropped, and so is a sentence
that cites nothing, since nothing can support it; an answer with no
sentence left abstains. With the 4-bit judge the two classes changed
places, by one failure, which is within the noise of 21 failures. We do not
read `test` again for the new choice. The cell runs the fix for ignored
answers on `dev` only, and reports both fixes on `dev` and, where they were
read, the earlier fix and the reversed order on `test`.

<a id="rag-fix" name="rag-fix"></a>

```python
%%tab pytorch
def tune_threshold():
    """The reranker score below which the false-answer fix abstains: the
    cut that best separates train unanswerable items from as many train
    answerable ones (balanced accuracy), by the best reranker score of
    each base context."""
    un = [q for q in QA['train'] if not q['answerable']]
    an = d2l.BookQA([q for q in QA['train'] if q['answerable']],
                    'train').subset(len(un), seed=0)
    pipe = d2l.RAGPipeline(RET['sections'], None, None, k=K,  # retrieval
                           budget_tokens=BUDGET, depth=DEPTH,
                           abstain_below=0.0)
    s = np.array([p['top_score'] for p in pipe.prepare(un + list(an))])
    y = np.r_[np.ones(len(un)), np.zeros(len(an))]
    cuts = np.unique(s)
    bal = [((s[y == 1] < t).mean() + (s[y == 0] >= t).mean()) / 2
           for t in cuts]
    print(f'abstain below {cuts[np.argmax(bal)]:.3f} (train balanced '
          f'accuracy {max(bal):.2f})')
    return float(cuts[np.argmax(bal)])

def read_rule(recs):
    """The rule that test was read with (a dict), from the records of
    rag-gen-fix: the only records that carry one. None before test."""
    rules = {r for r in recs if isinstance(r, str)}
    assert len(rules) <= 1, 'test is read once'
    return json.loads(rules.pop()) if rules else None

if 'rag-gen-fix' in RERUN:
    assert FIX, 'the fix needs the judged base run (rag-judge)'
    assert BEST, 'test is read once, with the best stage: judge every stage'
    t = time.time()
    thr = tune_threshold() if LARGEST == 'false_answer' else None
    run = lambda name, items, **kw: d2l._rag_run_config(
        name, items, RET, KEEP_GEN, DEPTH, **kw)
    path = d2l.lm_registered(ARTIFACTS['rag-gen-fix'][0])
    old = d2l._rag_records([path]).to_dict('records') if path else []
    if read_rule([r.get('rule') for r in old]) is None:  # test, once
        recs = run(FIX, DEV, threshold=thr)
        base = run('base', TEST)  # the only reads of test in the chapter
        recs += base
        for name in [FIX] + ([BEST] if CONFIGS[BEST] != CONFIGS[FIX]
                             else []):
            recs += run(name, TEST, budgets=context_tokens(base) if
                        CONFIGS[name]['budget'] == 'base' else None,
                        threshold=thr if name == FIX else None)
        rule = json.dumps(dict(largest=LARGEST, fix=FIX, best=BEST,
                               threshold=thr))  # what test was read with
        recs = [dict(r, rule=rule) for r in recs]
    else:  # test was read with an earlier rule: the new fix on dev only
        old = [r for r in old if r['config'] != FIX or r['split'] != 'dev']
        recs = old + [dict(r, rule=None) for r in run(FIX, DEV,
                                                      threshold=thr)]
    d2l._rag_save_gens('rag-gen-fix', recs)
    GENS = d2l._rag_load_gens(RERUN)
    print(f'rag-gen-fix regenerated in {(time.time() - t) / 60:.1f} min, '
          f'{d2l.lm_peak()}')
RULE = read_rule(GENS.rule) if 'rule' in GENS else None
READ = []  # the configurations read on test, besides the baseline
if RULE:
    READ = [RULE['fix']] + ([RULE['best']] if RULE['best'] != RULE['fix']
                            else [])
    print(f'test was read once, with the fix {RULE["fix"]} and the stage '
          f'{RULE["best"]}' + ('' if RULE['threshold'] is None else
                              f', abstaining below a reranker score of '
                              f'{RULE["threshold"]:.3f} (tuned on train)'))
    if FIX != RULE['fix']:  # the verdicts changed after test was read
        print(f'with the verdicts as they stand now the rule picks {FIX}; '
              'it is run on dev only,\n  and test is not read again')
    if BEST != RULE['best']:  # stage deltas within noise: a tie can move
        print(f'with the verdicts as they stand now the largest dev gain is '
              f'{BEST};\n  test was read once, with {RULE["best"]}, and is '
              'not read again')
    BEST = RULE['best']  # the stage that test was read with

FIXES = [FIX] + [c for c in READ if c != FIX and CONFIGS[c] != CONFIGS[
    BEST]]  # the fix of the rule now, then the one test was read with
if FIX and ready('base', FIX):
    rows = []
    for split, arms in (('dev', FIXES + [BEST] * bool(BEST)),
                        ('test', READ)):
        for c in arms:
            if not ready('base', c, split=split):
                continue
            a, b = scores(c, split), scores('base', split)
            rows.append({'split': split, 'configuration': c,
                         'accuracy - base': paired(a, b, 'accuracy'),
                         'cite precision - base': paired(
                             a, b, 'cite_precision')})
    print(pd.DataFrame(rows).to_string(index=False))
    arms = ['base'] + [BEST] * bool(BEST) + FIXES
    print('accuracy:\n' + pd.DataFrame({split: {c: boot(
        scores(c, split).accuracy, cluster=scores(c, split).cluster)
        for c in arms if (split == 'dev' or c in ['base'] + READ)
        and ready(c, split=split)} for split in ('dev', 'test')}
                                       ).to_string())
    b = scores('base').set_index('qid')
    AFTER = {}
    for fx in FIXES:
        if not ready(fx):
            continue
        f, AFTER[fx] = scores(fx).set_index('qid'), classes(fx)
        lost = b.index[b.answerable & (b.accuracy == 1)
                       & (f.accuracy[b.index] == 0)]
        print(f'\n{fx}: {len(lost)} answerable dev questions right in base, '
              'wrong with the fix\n(by class: ' + ', '.join(
                  f'{c} {n}' for c, n in AFTER[fx].set_index('qid').cls[
                      lost].value_counts().items()) + '); the first:')
        if not len(lost):
            continue
        q = min(lost)  # the first answerable dev question the fix lost
        d2l.print_wrapped(f'{q}: {ITEMS[q]["question"]}', width=96)
        for name, sc in (('base', b), (fx, f)):
            print(textwrap.fill(f'{name}: {sc.answer[q][:300].rstrip()} ...',
                                96, initial_indent='  ',
                                subsequent_indent='    '))
    print(pd.DataFrame({'base': BC.cls.value_counts(), **{
        fx: d.cls.value_counts() for fx, d in AFTER.items()}})
          .reindex(CLASSES + ['correct', 'unjudged']).fillna(0).astype(int)
          .to_string())
```

Neither fix worked. The fix for ignored answers lowered `dev` accuracy
from 0.91 to 0.83, by 0.08 with an interval from $-0.14$ to $-0.04$, and
the class it aimed at grew instead of shrinking, from 8 ignored answers to
17. Copying sentences out did not make the generator state the fact it
needed. The larger damage came from an unexpected side: the baseline
declines 19 of the 20 unanswerable questions, the fix only 7, so false
answers rose from 1 to 13. Asked for quotes, the generator found sentences
to quote in passages near the question and answered from them, or
explained in its own words that the passages fall short, without the
abstention sentence that our grading counts as declining. The fix lost 16
answerable questions that the baseline got right, 11 of them to the
ignored class itself.

The fix for unsupported answers did worse. It lowered accuracy from 0.91
to 0.77 on `dev` and from 0.86 to 0.78 on `test`, by 0.15 and 0.09, and
both paired intervals exclude zero. Yet it did what it was built to do:
citation precision rose, by 0.02 on `dev` and 0.04 on `test`, with
intervals above zero. The answers it kept cited their passages better, and
fewer of them were right. It lost 36 answerable `dev` questions that the
baseline got right, and the class it aimed at hardly moved, from 7
unsupported answers to 6.

Where did the 36 go? Fourteen became false abstentions: nothing of the
answer was left, and an empty answer abstains. Twenty-one became ignored:
what was left was faithful to the passages and lacked a key fact. The check
is only half of the fix. The other half drops every sentence that cites
nothing, unread, since no passage can support it. That half assumes a
generator that cites what it states, and ours does not always do so. Told
to cite its passages, it may state the answer in one sentence and cite the
passage in the next.

The first question it lost, which the cell prints, is the `load_array`
question of the chapter's introduction. The baseline's answer said in
three sentences, citing none of them, that `is_train` is passed to the
`DataLoader` as `shuffle`; a fourth sentence cited the passage for all of
them. The fix kept the fourth sentence alone: "This behavior is defined in
the function signature and implementation within the provided code [1]."
It is supported, and it answers nothing. Exercise
[What the check removed](#ex_lm_rag-tolerant) asks how many of the 36 were lost to uncited
sentences alone.

Both fixes were chosen from `dev` failures, so `dev` could have flattered
them; they lost there anyway, and for the one read on `test`, `test`
agrees. Nor do we now search for a better fix, such as one that keeps
uncited sentences: one found by looking at these results would need a
fresh test set to be believed. Of the results in this section, this is the
one to remember. Two plausible repairs, each written down before any
failure was counted and applied by rule, made the system worse, and
nothing in the failures they aimed at warned us. Whether a fix works
depends on its mechanism and on the habits of the model it acts on, and
only a run tests the two together.

The stage change fared no better than noise. On `test` the reversed order
changed accuracy by +0.004, with an interval from $-0.03$ to +0.04, and on
`dev`, with the 4-bit judge's verdicts, by $-0.008$. The earlier verdicts
ranked it first among the stage changes and the new ones rank the
6,000-token budget first; `test` finds nothing either way. A rule that
picks the largest of near-equal numbers picks noise. We do not read `test`
again for any other change: a test set read again after every change made
on `dev` becomes development data.

The plot shows these results at a glance. On the left, both fixes move
failures into other classes: the quoting fix into ignored and false
answers, the sentence check into ignored and false abstentions. On the
right are the accuracy and citation precision on `dev` of the closed book
(the arm without passages), the baseline, the reversed order and the two
fixes. The crosses are `test`, read once, for the baseline, the reversed
order and the fix for unsupported answers: 0.86, 0.87 and 0.78. The last
two lie inside their `dev` intervals, and the baseline's lies just below
its own, which runs from 0.87 to 0.95. Accuracies of two independent sets
of 240 questions differ by that much from noise alone; the differences
from the baseline, which pair each question with itself, agree across the
two splits. Every arm is compared with the baseline, not with the others.

<a id="rag-failure-plot" name="rag-failure-plot"></a>

```python
%%tab pytorch
if FIX and ready('closed', 'base', FIX):
    d2l.use_svg_display()
    steps = ['closed', 'base'] + [BEST] * bool(BEST) + FIXES
    dev = {c: scores(c) for c in steps}
    test = {c: scores(c, 'test') for c in steps[1:]  # read once, if at all
            if c in ['base'] + READ and ready(c, split='test')}
    series, waterfall, marks = {}, {}, {'test': ('x', {})}
    for name, df in [('base', BC)] + list(AFTER.items()):
        sh = class_shares(df.cls[df.cls != 'unjudged'])  # judged only
        series[name] = (sh.share, sh.lo, sh.hi)
    for m, label in (('accuracy', 'accuracy'),
                     ('cite_precision', 'citation precision')):
        est = [ci(dev[c][m], cluster=dev[c].cluster)[0] for c in steps]
        waterfall[label] = tuple(  # closed book cites nothing: no point
            [np.nan if r is None else f(r) for r in est]
            for f in (lambda r: r.mean, lambda r: r.ci[0],
                      lambda r: r.ci[1]))
        xs = [i for i, c in enumerate(steps) if c in test]
        marks['test'][1][label] = (xs, [test[steps[i]][m].mean()
                                        for i in xs])
    with d2l.plt.rc_context({'font.size': 14}):  # legible on a slide
        _, axes = d2l.plt.subplots(1, 2, figsize=(10, 4.4),
                                   layout='constrained')
        d2l.plot_intervals([c.replace('_', ' ') for c in CLASSES], series,
                           'failure class', 'share of dev questions',
                           axes=axes[0])
        axes[0].set_ylim(top=1.7 * axes[0].get_ylim()[1])  # room for
        axes[0].legend(loc='upper right')  # the legend above the bars
        d2l.plot_intervals(steps, waterfall, 'configuration', 'dev score',
                           axes=axes[1], marks=marks)
```

Beyond these fixes lies a large literature that this section does not
measure, from transforming the query and retrieving again during generation
to retrieval learned with reinforcement learning, compressed contexts and
structured indexes ([Further Reading](#sec_lm_encoders_fr)). Each of these methods
can be judged with the procedure of this section.

### Marginalizing over Retrieved Documents <a id="subsec_lm_rag_marginal" name="subsec_lm_rag_marginal"></a>

A dense retriever is trained on pairs of a question and a relevant passage,
with a contrastive loss ([Section 19.3](#sec_lm_text_embeddings)). Nobody tells it
whether the generator can use the passages it finds. Could the answers
alone teach it that? Our pipeline cannot even ask, because it treats
retrieval as preprocessing: passages are chosen, concatenated and read. The
model that gave RAG its name (Lewis et al., 2020) treats the
retrieved document as a hidden variable instead, which makes the system a
probabilistic model whose query encoder and generator can be trained
together. This is the only proof in our two sections on RAG. It is short,
and its last line answers the question just asked.

Let $x$ be the question, $y = (y\_1, \ldots, y\_n)$ the answer and $z$ a
document. The retriever gives each document a score $s\_z$ and the
probability $p(z \mid x) = \mathrm{softmax}(\mathbf{s})\_z$, and the
generator reads one document at a time. *RAG-Sequence* draws one document
for the whole answer:

$$p\_S(y \mid x) = \sum\_z p(z \mid x) \prod\_{t=1}^{n} p(y\_t \mid x, z, y\_{\lt t}).$$

<p align="right">(19.6.1)</p>

<a id="eq_lm_rag_seq" name="eq_lm_rag_seq"></a>

*RAG-Token* may draw a new document for every token:

$$p\_T(y \mid x) = \prod\_{t=1}^{n} \sum\_z p(z \mid x)\\, p(y\_t \mid x, z, y\_{\lt t}).$$

<p align="right">(19.6.2)</p>

<a id="eq_lm_rag_token" name="eq_lm_rag_token"></a>

RAG-Sequence asks which single document explains the answer; RAG-Token lets
each token be explained by whichever document supports it. For one document
the two coincide. The smallest case in which they differ has two documents
and two tokens. Let $p(z \mid x) = (0.6, 0.4)$, let document 1 give the two
tokens the probabilities 0.9 and 0.2, and document 2 give 0.1 and 0.8. Then

$$
\begin{aligned}
p\_S &= 0.6 \cdot 0.9 \cdot 0.2 + 0.4 \cdot 0.1 \cdot 0.8 = 0.140,\\
p\_T &= (0.6 \cdot 0.9 + 0.4 \cdot 0.1)(0.6 \cdot 0.2 + 0.4 \cdot 0.8) = 0.2552.
\end{aligned}
$$

Each document supports half of the answer, and only RAG-Token combines the
halves: the multi-passage question in its smallest form. Our pipeline
combines passages too, through attention over their concatenation, with one
long prompt instead of one short pass per document.

The sum over the corpus is too large, so it runs over the $k$ documents of
largest $p(z \mid x)$, the retrieved set $\mathcal{K}$. What does that drop?
Write $L\_z = p(y \mid x, z)$, $p\_S^{(k)}$ for the sum restricted to
$\mathcal{K}$, and $m\_k = \sum\_{z \in \mathcal{K}} p(z \mid x)$ for the
retriever's mass on $\mathcal{K}$. (Implementations usually renormalize
$p(z \mid x)$ over $\mathcal{K}$; Exercise [The truncation error and recall](#ex_lm_rag-topk) shows
that the bound below survives.) The dropped terms are nonnegative and each
$L\_z$ is at most $\max\_z L\_z$, so

$$0 \le p\_S - p\_S^{(k)} = \sum\_{z \notin \mathcal{K}} p(z \mid x)\\, L\_z \le (1 - m\_k) \max\_z L\_z.$$

<p align="right">(19.6.3)</p>

<a id="eq_lm_rag_topk" name="eq_lm_rag_topk"></a>

The truncation error is at most the probability mass that the retriever
puts outside the retrieved set, since no $L\_z$ exceeds 1. A retriever with
peaked probabilities loses little; one that spreads its mass can lose much,
however good its ranking.

How does the generator teach the retriever? We differentiate the logarithm
of [Eq. 19.6.1](#eq_lm_rag_seq) with respect to a score.

**Proposition.** Let $p(z \mid x, y) = p(z \mid x) L\_z / p\_S(y \mid x)$ be
the posterior over documents once the answer is known. Then

$$\frac{\partial \log p\_S(y \mid x)}{\partial s\_z} = p(z \mid x, y) - p(z \mid x).$$

<p align="right">(19.6.4)</p>

<a id="eq_lm_rag_grad" name="eq_lm_rag_grad"></a>

**Proof.** Write $\log p\_S = \log \sum\_{z'} e^{s\_{z'}} L\_{z'} - \log
\sum\_{z'} e^{s\_{z'}}$. The derivative of the first term with respect to
$s\_z$ is $e^{s\_z} L\_z / \sum\_{z'} e^{s\_{z'}} L\_{z'}$, the posterior; that of
the second is $e^{s\_z} / \sum\_{z'} e^{s\_{z'}}$, the prior. $\blacksquare$

Let us read the result. Since the posterior is $p(z \mid x)\\, L\_z / p\_S$,
the gradient is $p(z \mid x)(L\_z / p\_S - 1)$: a document's score rises
when it explains the answer better than the documents do on average,
weighted by the retriever's probabilities, and falls when it explains it
worse. No label says which document was relevant. That is a great deal to
learn from answers alone. But it is
learned through the generator's eyes. If the generator ignores every
document, $L\_z$ is the same for all, the posterior equals the prior, and
the retriever learns nothing. If it ignores one relevant passage while
others explain the answer well, the ignored passage falls below the
average, and its score falls. So the answer to our question is a
qualified yes: the retriever learns which passages the generator uses,
and those are not always the relevant ones.

The form is general. Take any marginal likelihood over a latent choice $z$,
and differentiate its logarithm with respect to the parameters of
$p(z \mid x)$. The result is an expectation under the posterior,
$\nabla \log p(y \mid x) = \mathbb{E}\_{p(z \mid x, y)}[\nabla \log p(z \mid x)]$,
the same posterior that the E-step of [Section 36.7](33_chapter_mdl-probability-statistics-06-maximum-likelihood.md#sec_mdl-latent-em-elbo)
computes. For a softmax prior it is posterior minus prior. The cell checks
the gradient against autograd, the bound for every $k$, the two
marginalizations for one and three documents, and the case by hand.

<a id="rag-marginal" name="rag-marginal"></a>

```python
%%tab pytorch
g = torch.Generator().manual_seed(0)
s = torch.randn(8, dtype=torch.float64, generator=g, requires_grad=True)
L = torch.rand(8, dtype=torch.float64, generator=g)  # p(y | x, z)
prior = s.softmax(0)  # the retriever's p(z | x)
torch.log((prior * L).sum()).backward()
post = (prior * L / (prior * L).sum()).detach()
err = (s.grad - (post - prior.detach())).abs().max().item()
print(f'gradient of log p(y | x) - (posterior - prior): {err:.1e}')
assert err < 1e-12
p, gaps = (prior * L).sum().item(), []
order = prior.argsort(descending=True)
for k in range(1, 9):  # p_S^(k): the k documents of largest prior
    top = order[:k]
    gap = p - (prior[top] * L[top]).sum().item()
    bound = (1 - prior[top].sum().item()) * L.max().item()
    assert -1e-15 <= gap <= bound + 1e-15
    gaps.append((k, gap, bound))
print(pd.DataFrame(gaps, columns=['k', 'p - p_k', 'bound']).round(4)
      .to_string(index=False))
s2 = s.detach().clone().requires_grad_()
torch.log((s2.softmax(0) * 0.3).sum()).backward()  # a constant likelihood
assert s2.grad.abs().max() < 1e-15

def p_seq_tok(pz, P):
    """RAG-Sequence and RAG-Token probabilities of an answer: pz the
    retriever's probabilities (D,), P the token probabilities (D, T)."""
    return (pz * P.prod(1)).sum().item(), (pz @ P).prod().item()

P3 = torch.rand(3, 3, dtype=torch.float64, generator=g)
pz3 = torch.rand(3, dtype=torch.float64, generator=g).softmax(0)
seq, tok_ = p_seq_tok(pz3, P3)
one = p_seq_tok(torch.ones(1, dtype=torch.float64), P3[:1])
assert abs(seq - tok_) > 1e-6 and abs(one[0] - one[1]) < 1e-15
print(f'three documents, three tokens: p_S {seq:.4f}, p_T {tok_:.4f}; '
      f'one document: both {one[0]:.4f}')
pz = torch.tensor([0.6, 0.4], dtype=torch.float64)  # the case by hand
P = torch.tensor([[0.9, 0.2], [0.1, 0.8]], dtype=torch.float64)
print('two documents, two tokens:\n  p_S = 0.6 * 0.9 * 0.2 + 0.4 * 0.1 * '
      '0.8 = {:.3f}\n  p_T = (0.6 * 0.9 + 0.4 * 0.1)(0.6 * 0.2 + 0.4 * 0.8) '
      '= {:.4f}'.format(*p_seq_tok(pz, P)))
```

The gradient matches posterior minus prior to rounding error, below
$10^{-16}$; every truncation error lies at or below its bound (at $k = 5$,
0.028 against 0.037); and the case by hand gives 0.140 and 0.2552.

### Cost and Long Context <a id="cost-and-long-context" name="cost-and-long-context"></a>

Our pipeline concatenates instead of marginalizing, and every passage adds
prompt tokens that the generator must read. What does each stage cost in
time? The last cell reports the tokens and seconds per answer of each
configuration, then times retrieval and reranking one question at a time.

<a id="rag-cost" name="rag-cost"></a>

```python
%%tab pytorch
print(GENS[GENS.split == 'dev'].groupby('config', sort=False).agg(
    prompt_tokens=('n_prompt_tokens', 'mean'),
    new_tokens=('n_new_tokens', 'mean'),
    s_per_answer=('latency_s', 'mean')).round(2).to_string())
R = RET['sections']
qs = [q['question'] for q in DEV.subset(50 if GPU else 3, seed=1)]
depth = DEPTH if GPU else 5  # the CPU path reranks five chunks of one
R.search_batch(qs[:1], k=DEPTH)  # load the query encoder
t = time.time()
hits = [R.search(q, k=DEPTH) for q in qs]
t_ret = (time.time() - t) / len(qs)
pipe = d2l.RAGPipeline(R, None, None, rerank_k=depth)  # no generation
pipe._rerank(qs[:1], [[h.chunk_id for h in hits[0][:2]]])  # load it
rr = qs if GPU else qs[:1]
t = time.time()
pipe._rerank(rr, [[h.chunk_id for h in hs[:depth]] for hs in hits])
t_rr = (time.time() - t) / len(rr)
R.release()
print(f'one question at a time: retrieval {1000 * t_ret:.0f} ms '
      f'({len(qs)} questions), reranking {depth} chunks {1000 * t_rr:.0f} '
      f'ms ({len(rr)} questions)')
```

First-stage retrieval is cheap, about 30 ms per question. Reranking 50
chunks is not: about half a second, nearly half the time the generator
spends on a baseline answer. It is easy to forget that the reranker, a
model of 0.6 billion parameters, reads 50 pairs of question and chunk for
every question. The baseline does without it, and the stage experiment gave
no reason to add it.

The prompt is the context plus the instructions and the question, about
240 tokens more. Generation time barely moves between 1,500 and 2,100
prompt tokens, about 1.1 to 1.3 s per answer. At 6,300 tokens it doubles, to
2.6 s, partly because such long prompts run in batches of four instead of
eight. The rewrite with reranking takes about 1.9 s per answer, since the
generator first writes the query and the reranker then reads 50 chunks.

That leaves the question that longer context windows keep raising. If the
generator can read 6,000 tokens, why not whole chapters, and no retrieval at
all? On this set three times the baseline's context gained nothing
measurable, and the oracle of [Section 19.5](#sec_lm_rag) shows that the
generator, given only the right passages, still gets about one question in
fourteen wrong. More text does not cure a generator that ignores what it
already has. The agents of [Agents and Tool Use](24_chapter_lm-10-agents.md#chap_lm_agents) take a third path
and retrieve only when they decide that they need to. Whether whole chapters, at equal cost, would beat
retrieval on the questions that need several passages remains open.
Exercise [Long context against retrieval](#ex_lm_rag-long-context) sets up the experiment.

### Summary <a id="summary-6" name="summary-6"></a>

One accuracy number does not say what to fix in a retrieval-augmented
generator, and a favorite fix is a guess; this section let measurements
choose. Changing one stage at a time, with paired intervals on the same
questions, raised accuracy measurably nowhere: retrieval had no room, as the
share of hits predicted, and the generator did not read better for another
order or for more text. Fixed windows and a smaller budget lowered it.
Sorting the wrong answers by the first stage that lost them split them
mostly between answers that go beyond their passages and answers that miss
a fact their own context holds, and 21 failures could not say which class
is larger. Both fixes written down in advance lowered accuracy. Quoting
before answering, for the ignored class, lost 0.08 on `dev` and broke the
abstentions on unanswerable questions. Checking each sentence against its
citations, for the unsupported class and the one fix read on `test`, lost
0.15 on `dev` and 0.09 on `test`, by removing sentences that carried the
answer, among them uncited ones that the check never read: a change aimed
at one class can create others. The original RAG model marginalizes over
retrieved documents, and its retriever learns the posterior minus the
prior: the passages the generator uses, which are not always the ones that
are relevant. Whether whole chapters in a long context can replace
retrieval remains open.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. <a id="ex_lm_rag-topk" name="ex_lm_rag-topk"></a>**The truncation error and recall.** Start from [Eq. 19.6.3](#eq_lm_rag_topk).
    1. Show that the bound is tight: give scores and likelihoods for which
       $p\_S - p\_S^{(k)} = (1 - m\_k) \max\_z L\_z$.
    1. Suppose exactly one document $z^\ast$ answers each question, and the
       retriever is calibrated: $p(z \mid x)$ is the probability that $z$ is
       $z^\ast$. Show that the expectation of $1 - m\_k$ over questions equals
       the probability that $z^\ast$ is not in the top $k$, one minus
       Recall@$k$.
    1. The baseline's five chunks hold a relevant one for 213 of the 220
       answerable questions, so Recall@5 $\approx 0.97$. What would the
       bound promise for RAG-Sequence over five documents if the retriever
       were calibrated? Why is a softmax over BM25 or dense scores rarely
       calibrated in this sense, and how would you calibrate it on `train`?
    1. Implementations usually renormalize the retriever's probabilities
       over $\mathcal{K}$ and use $p\_S^{(k)} / m\_k$. Show that the error
       $p\_S - p\_S^{(k)} / m\_k$ can take either sign, and that its absolute
       value obeys the same bound.

1. <a id="ex_lm_rag-long-context" name="ex_lm_rag-long-context"></a>[extended] **Long context against retrieval.** ●● Put whole chapters into
   the prompt instead of five retrieved chunks.
    1. Budget the memory first. From the configuration of Qwen3.5-9B
       (8 full-attention layers of 32, 4 key-value heads of width 256,
       bf16), compute the bytes of cache per token and the cache at 32,000
       tokens, and check with `d2l.config_memory` whether such a prompt fits
       beside the weights on a 24 GB card. Compare with Qwen3-4B, whose 36
       layers all attend.
    1. For the 20 `multihop` `dev` questions, build contexts of about
       32,000 tokens from the documents of their gold spans, filled up with
       other documents of the book. Compare accuracy and seconds per answer
       with the baseline, with paired intervals.
    1. Which wins, at what cost, and can 20 questions in this many
       documents decide it?

1. <a id="ex_lm_rag-marginals" name="ex_lm_rag-marginals"></a>**Two marginalizations.** Use [Eq. 19.6.1](#eq_lm_rag_seq)
   and [Eq. 19.6.2](#eq_lm_rag_token).
    1. Show that RAG-Sequence and RAG-Token give the same probability for an
       answer of one token, whatever the number of documents.
    1. Is $p\_T \ge p\_S$ always? Prove it, or give a counterexample with two
       documents and two tokens.
    1. Which kind of answer does each marginalization favor, and which of
       them can a greedy decoder evaluate one token at a time?

1. <a id="ex_lm_rag-tolerant" name="ex_lm_rag-tolerant"></a>[code] **What the check removed.** The fix of the unsupported class
   drops every sentence that cites nothing and every cited sentence that
   its check rejects. Use the recorded answers in `GENS`; no generation and
   no judge are needed.
    1. For each of the 36 answerable `dev` questions that the fix lost,
       compare the baseline's answer with the fix's, sentence by sentence.
       How many lost only sentences that cited nothing?
    1. Which question types have the most uncited sentences in the
       baseline's answers? Why might a generator leave the sentence that
       states the answer uncited and cite the one that explains it?
    1. Write down, before running anything, a variant of the fix that
       keeps uncited sentences, and predict its effect. Why may its result
       not be read on `test`, and what would it take to believe it?

1. <a id="ex_lm_rag-split-fix" name="ex_lm_rag-split-fix"></a>[code] **Splitting the fix.** The fix written down for the ignored
   class, which the rule picks with the 4-bit judge, changes three settings
   at once:
   `RAG_FIXES['ignored']`.
    1. Define three arms that each change one of them: the quoting prompt
       alone (`dict(d2l.RAG_BASE, prompt='quote')`), the order with the best
       passages at both ends alone, and room for 500 new tokens alone.
       Before you run them, predict which carries the loss.
    1. Generate the three arms on `dev`, judge them with the local judge, and
       report each paired difference with the baseline and each arm's
       failure classes. Without a 24 GB GPU for the judge, compare the
       abstentions on the unanswerable questions, which need no judge.
    1. Compare with the bundle `fix-ignored`, recorded in `GENS`. Do the
       three effects add up to the bundle's? What does the answer say about writing a fix down
       in advance as a bundle, and why may these results not be read on
       `test`?

1. <a id="ex_lm_rag-two-graders" name="ex_lm_rag-two-graders"></a>**Failure counts from two graders.** The labeler called 4 of the 21
   failures correct.
    1. From the table of rule against labeler printed in
       [Failures by Stage](#subsec_lm_rag_failures), recount the classes with those four
       answers taken as correct. Does the largest class change?
    1. With the bootstrap of the failure cell, or with the normal
       approximation to a binomial share, compute an interval for the share
       of the largest class among the remaining failures. Can the classes
       now be ranked?
    1. What would it take to decide which grader is right on the four, and
       why would asking a third model not settle it?

1. <a id="ex_lm_rag-whole-span" name="ex_lm_rag-whole-span"></a>[code] **Coverage of the whole span.** Coverage counts a question as
   covered when its chunks hold half of a gold span.
    1. Write a variant of `d2l.cov_at_budget` that requires a whole gold
       span, and recompute the coverage of section chunks and fixed windows
       at 1,000, 2,000 and 3,000 tokens. (Without a GPU, use BM25 rankings
       for both.)
    1. Does the gap between windows and sections grow, and does it now come
       closer to the windows' loss in accuracy?
    1. Gold spans can cross a section boundary too. How often do they, and
       what would you change in the chunker?

1. <a id="ex_lm_rag-smaller" name="ex_lm_rag-smaller"></a>[code] **A smaller generator.** Replace Qwen3.5-9B by Qwen3.5-4B of the
   same family and keep everything else fixed.
    1. Before you run it, predict which failure class grows most and whether
       the gain of the oracle context over the baseline becomes measurable.
    1. Regenerate the `base`, `closed` and `oracle` arms, judge them, and
       report the class shares with their intervals and the paired
       differences with the larger generator. Without a 24 GB GPU for the
       judge, compare what needs no judge: abstention rates, false
       abstentions and citation precision.

## Further Reading <a id="sec_lm_encoders_fr" name="sec_lm_encoders_fr"></a>

The retrieval-augmented system of [Section 19.5](#sec_lm_rag) is plain on purpose.
It scores passages with BM25 and with one vector per passage, fuses the two
rankings, and hands the best five passages to a generator used as released.
On this book the plain design worked well, and most of its wrong answers
were made with the right passage already in the context
([Section 19.6](#sec_lm_rag_fixes)). A reader who builds such a system over other
documents will soon want to change something. Should the index learn which
words matter? Should a passage be more than one vector? Should the generator
be trained for the job, or the context be so long that nothing needs
retrieving? And once retrieval works, where should the effort go next, and
how would one know that it helped?

The literature has an answer to each of these questions, usually several.
This notebook collects those that change one mechanism of the chapter. Each
entry names the problem a method addresses, the one thing it changes, and
what that change costs. The first half stays with the representation of
passages; the second takes retrieval and generation together. A reader with
a working system and little time should start with three entries. Context
around a Chunk is the cheapest change to an index that already works.
Improving the Pipeline sorts the many methods by the failure they repair, so
that the failure counts of one's own system say which to try. And
Evaluating the Pipeline is the reason to trust any of them.

### Representations of Passages <a id="representations-of-passages" name="representations-of-passages"></a>

#### Learned Sparse Vectors <a id="learned-sparse-vectors" name="learned-sparse-vectors"></a>

BM25 ([Section 19.4](#sec_lm_retrieval)) scores a passage only by the words it
shares with the question, with weights fixed by counts. A question that asks
about a "container of layers" misses a passage that only ever says
`nn.Sequential`. Dense vectors catch such paraphrases, but they need a
nearest-neighbor index and can lose an exact identifier. SPLADE
(Formal et al., 2021) keeps the inverted index and learns
its weights.

Its encoder ends in a masked-token head like the one of
[Section 19.2](#sec_lm_bert), which gives, at every position $i$ of a text $t$, a
logit $w\_{ij}$ for every vocabulary entry $j$. The weight of entry $j$ for the
whole text is

$$
\phi\_j(t) = \sum\_{i \in t} \log\big(1 + \max(0, w\_{ij})\big),
$$

and a passage $d$ is scored against a question $q$ by the sparse inner product
$\sum\_j \phi\_j(q)\\, \phi\_j(d)$. The logarithm compresses a large logit, so
that no single term dominates the vector. It is a soft cousin of BM25's
saturation, but it acts on each position's weight, not on how often the term
occurs. Because the head scores the whole vocabulary, a passage can receive
weight on words it never contains. This is *document expansion*, the
"expansion" of "sparse lexical and expansion model", which the name
abbreviates.

Training uses the contrastive loss of [Section 19.3](#sec_lm_text_embeddings) plus
a penalty on the squared batch average of each $\phi\_j$. A search does work
for every term active in both the question and the passage, so its cost
grows with the square of how often a term is active, and the penalty is a
smooth estimate of that cost: it punishes a term active in many texts far
more than one active in a few, and drives most weights to zero. Compared
with BM25, it needs one encoder pass per question and per passage and a
larger index. Pyserini, a retrieval toolkit built on Lucene, searches such
models with the inverted index it uses for BM25, and `naver/splade-v3` is a
released checkpoint, under a non-commercial licence.

#### Late Interaction <a id="late-interaction" name="late-interaction"></a>

The single vector of Qwen3-Embedding-0.6B compresses a passage of hundreds of
tokens into 1,024 numbers before any question is known. The reranker of
[Section 19.4](#sec_lm_retrieval) avoids the compression by reading question and
passage together, at the cost of a forward pass per pair, which made it by
far the slowest stage of retrieval. ColBERT (Khattab & Zaharia, 2020) sits
between the two. It encodes every passage offline into one short vector per
token, $\mathbf{v}\_1, \ldots, \mathbf{v}\_{L\_d}$, encodes the question at
query time into $\mathbf{u}\_1, \ldots, \mathbf{u}\_{L\_q}$, and lets each
question token find its best match in the passage:

$$
s(q, d) = \sum\_{i=1}^{L\_q} \max\_{1 \le j \le L\_d} \mathbf{u}\_i^\top \mathbf{v}\_j.
$$

Question and passage meet only in this sum of maxima, called *MaxSim*, after
both were encoded separately. This is the "late" interaction, and it lets the
passage vectors be computed once. Storage grows instead. At 128 coordinates
per token, a passage of 500 tokens needs 64,000 numbers, about sixty times
the single vector. ColBERTv2 (Santhanam et al., 2022)
clusters all token vectors and stores each one as the index of its nearest
centroid plus the residual, coded with one or two bits per coordinate. That
is the coarse centroid of IVF from [Section 19.4](#sec_lm_retrieval), applied to
tokens, with a scalar code for the residual, a simpler relative of product
quantization; the paper reports an index six to ten times smaller.
`lightonai/GTE-ModernColBERT-v1` is a released ColBERT model built on
ModernBERT, the encoder family of [Section 19.2](#sec_lm_bert).

On this book, where one vector per passage already finds nearly every
answer, late interaction has little left to find. Its extra storage is
worth having where a single vector is too coarse, a limit that the last entry of this
half makes precise.

#### From a Decoder to an Embedder <a id="from-a-decoder-to-an-embedder" name="from-a-decoder-to-an-embedder"></a>

Many of the strongest released embedders, Qwen3-Embedding among them, start
from a pretrained decoder rather than an encoder. Such a decoder has
usually read far more text, but its causal attention lets a token see only what comes before it,
so only the last position has seen the whole text.
[Section 19.3](#sec_lm_text_embeddings) took the simplest way out and pooled the
last token. Three recipes show what else can change.
E5-Mistral (Wang et al., 2024) keeps the decoder as it is and
pools its last token too. It fine-tunes a model of seven billion parameters
for a short time with the contrastive loss, on labeled pairs and on pairs
that a stronger model wrote for many tasks and languages. LLM2Vec
(BehnamGhader et al., 2024) removes the causal mask, so
that every token attends in both directions, and first teaches the model to
use that freedom by predicting hidden tokens from both sides, as an encoder
does, before contrastive training. NV-Embed (Lee et al., 2025) also
removes the mask, and it pools with a small attention layer in which a
trainable set of vectors reads the token vectors, in place of a mean or the
last token. All three are large models: a decoder of seven billion
parameters spends more than ten times the operations per token of
Qwen3-Embedding-0.6B, on every passage of the collection.

#### Context around a Chunk <a id="context-around-a-chunk" name="context-around-a-chunk"></a>

A chunk cut from the middle of a section often leans on what came before it:
"this layer", "the loss above". The chunks of [Section 19.4](#sec_lm_retrieval) are
indexed with their heading path, "Chapter > Section > Subsection", which is a
context header written by a rule. Two methods give a chunk more of its
surroundings.

*Contextual retrieval* (Anthropic, 2024) shows a language model the
whole document and one of its chunks, asks for a sentence or two (50 to 100
tokens) that situate the chunk, and prepends the answer before both embedding
and BM25 indexing. On the authors' collections of code, fiction, arXiv papers
and science papers, the share of questions whose relevant chunk was missing
from the top 20 fell by about half when both the embeddings and BM25 saw the
prepended context, and a reranker on top lowered it further. The cost is one
generation per chunk at indexing time, each with the whole document in its
prompt, which prompt caching makes affordable, and another run whenever a
document changes.

*Late chunking* (Gunther et al., 2024) needs no generation. A
long-context embedder reads the whole document once, and each chunk's vector
is the mean of the token vectors inside the chunk's span. Every token vector
has attended to the whole document, so the chunk vector carries what its
neighbors say, without any further training. Two costs come with it: the
attention work grows with the square of the document's length, and every
chunk of a document must be encoded again when one paragraph changes. The method
needs bidirectional attention and an embedder trained with mean pooling.
Qwen3-Embedding-0.6B has neither; the ModernBERT encoder that
[Section 19.3](#sec_lm_text_embeddings) trained has both, but it saw only short
passages in training, so whether its vectors of long documents hold up is
the first thing to measure.

#### Limits of a Single Vector <a id="limits-of-a-single-vector" name="limits-of-a-single-vector"></a>

How many different answers can one vector per document give? The smallest
case shows the problem. Embed every document as a single number $x\_i$ and
the question as a number $q$. The score $q x\_i$ ranks the documents by $x\_i$
when $q \gt  0$ and by $-x\_i$ when $q \lt  0$, so however many documents there
are, only two top-$k$ sets can ever be returned: the $k$ largest and the $k$
smallest. In two dimensions the ranking of $n$ documents changes only where
the direction of $\mathbf{q}$ crosses a line perpendicular to some difference
$\mathbf{x}\_i - \mathbf{x}\_j$, at most $n(n-1)$ times around the circle. That
allows at most $n(n-1)$ rankings, while the number of possible top-$k$ sets,
$\binom{n}{k}$, grows like $n^k$.

Weller et al. (2026) prove a bound of this kind for any
dimension, with results from learning theory. For embeddings of dimension
$d$, the number of distinct top-$k$ sets of documents that some query can
return is limited by $d$. The limit shows already for top-two results, and
even when free vectors are optimized directly on the test queries. On their
LIMIT dataset, built from very simple queries, state-of-the-art embedders
fail. The result concerns one vector per document compared by an inner
product. Learned sparse vectors are single vectors too, but with the
vocabulary's tens of thousands of dimensions, so the bound bites far later.
Late interaction keeps a vector per token and is not covered by the
argument. On this book, where every retriever of [Section 19.4](#sec_lm_retrieval)
finds nearly every answer within ten, the bound is not what limits
retrieval.

### Retrieval and Generation <a id="retrieval-and-generation" name="retrieval-and-generation"></a>

#### Training for Retrieval-Augmented Generation <a id="training-for-retrieval-augmented-generation" name="training-for-retrieval-augmented-generation"></a>

In [Section 19.6](#sec_lm_rag_fixes) the generator and both retrievers stay frozen.
The marginalization derived there says what training would change: when the
answer's probability is a mixture over retrieved documents, the gradient
with respect to a document's score is its posterior weight given the answer
minus its prior weight ([Eq. 19.6.4](#eq_lm_rag_grad)). A document gains score
when it explains the answer better than the retriever expected, and loses
score otherwise. Two lines of work train the retriever through this
gradient. Two others leave the retriever alone and train the generator to
use what it is given.

**Joint training.** RAG (Lewis et al., 2020) trains the query
encoder and a sequence-to-sequence generator together on question answering
by this marginal likelihood. The passage encoder and its index stay fixed:
re-encoding the passages during training is costly, and the authors found
it unnecessary for strong performance.

**Retrieval in pretraining.** REALM (Guu et al., 2020) moves
retrieval into masked-token pretraining: the model retrieves a passage
before it fills in a blank. The retrieved passage is a latent variable, and
the retriever is trained by the same gradient. REALM updates the passage
encoder too, so its index goes stale and is rebuilt asynchronously every few
hundred steps.

**Distractors.** RAFT (Zhang et al., 2024) fine-tunes the
generator on questions shown with the relevant document among distractors,
toward chain-of-thought answers that quote the relevant passage. It targets
the `ignored` failures of [Section 19.6](#sec_lm_rag_fixes), where a relevant
passage was in the context and the answer missed it. The fix written down
in advance for that class asks for the same quoting by prompt alone. RAFT
trains the quoting into the weights instead, at the cost of a fine-tuning
run per domain, with distractors drawn from one's own retriever. Its
training examples without the relevant document still target the answer,
which teaches answering from memory rather than abstaining, so whether
RAFT keeps the abstentions intact is a question for the procedure of
[Section 19.6](#sec_lm_rag_fixes).

**Reflection tokens.** Self-RAG (Asai et al., 2024) trains the
generator to emit special tokens that decide whether to retrieve, judge
whether a passage is relevant, and judge whether the generator's own sentence
is supported. A critic model labels the training data with these tokens
offline. At inference their probabilities rank candidate continuations, so
each answer costs several candidate generations.

#### Long Context and Retrieval <a id="long-context-and-retrieval" name="long-context-and-retrieval"></a>

If a model can read a million tokens, why retrieve at all? Three findings
argue against dropping retrieval. First, every question re-reads its whole
context, and more context did not give better answers: in
[Section 19.6](#sec_lm_rag_fixes) about three times the baseline's context gained
nothing measurable and doubled the time per answer. Second, accepting a
length is not using it. Models use the start and the end of a long context
better than its middle (Liu et al., 2024), and an exercise of
[Section 19.5](#sec_lm_rag) measures this effect on the book. How much of its
window a model actually uses, its effective context
(Hsieh et al., 2024), is measured in
[Section 21.5](24_chapter_lm-04-pretraining.md#sec_lm_long_context). Third, Jin et al. (2025) find
that for many long-context models the quality of answers first rises and
then falls as more retrieved passages are added. They name retrieved hard
negatives, passages that look relevant and are not, as a main cause. When
many passages are retrieved, placing the highest-scoring ones at both ends
of the context recovers part of the loss without training (the `edges`
order of `d2l.RAGPipeline` does this), and fine-tuning on retrieved contexts
recovers more.

Long context wins in two cases: a small collection read by many questions,
whose shared prefix can be cached, and a question that needs a whole document
at once, such as a summary of its themes. Everywhere else retrieval stays,
because a model's knowledge is fixed when it is trained
(Husain & Clavie, 2025). A collection that changes after training, or
that is larger than any window, has to be searched.

#### Improving the Pipeline <a id="improving-the-pipeline" name="improving-the-pipeline"></a>

Each stage of [Section 19.5](#sec_lm_rag) can be improved, and the failure classes
of [Section 19.6](#sec_lm_rag_fixes) say where to start. On the book no wrong
answer lacked a relevant chunk in the ranking, a few had it ranked too low
to enter the context, and most had it in the context and still went wrong.
Methods aimed at the query have little to fix on such a collection, and
methods aimed at the context and the generator have more. On a collection
where retrieval is harder the balance can reverse, and the same counts
would show it.

**The query.** HyDE (Gao et al., 2023) asks the generator for a
hypothetical answer passage and embeds that instead of the question, so the
dense side compares a passage with passages. RAG-Fusion
(Rackauckas, 2024) asks the generator for several rewrites of the
question and fuses their rankings with the reciprocal-rank fusion of
[Section 19.4](#sec_lm_retrieval). Step-back prompting
(Zheng et al., 2024) retrieves for a more general version of
the question as well as for the question itself. And decomposition, as in
least-to-most prompting (Zhou, 2023), splits a question into
sub-questions, each of which retrieves separately. All four target relevant
chunks that were not retrieved or were ranked too low. Each costs a
generation before retrieval and one more search per extra query.
`d2l.RAGPipeline` has HyDE and a two-question decomposition built in
(`hyde=True`, `decompose=True`), which [Section 19.5](#sec_lm_rag) leaves
unmeasured.

**Several rounds of retrieval.** A multi-hop question needs a second passage
that only the first one reveals. The multi-passage (`multihop`) dev
questions of [Section 19.5](#sec_lm_rag) are where a reader can try these methods
on the book. The methods differ in what decides that another search is
needed. In Self-Ask (Press et al., 2023) it is the model's own
follow-up question, answered with a search. In IRCoT
(Trivedi et al., 2023) it is every step of a chain of
thought, each new sentence serving as the next query. FLARE
(Jiang et al., 2023) drafts the next sentence and retrieves only
when the draft contains tokens of low probability. Adaptive-RAG
(Jeong et al., 2024) routes each question in advance to no
retrieval, one round or several, and CRAG (Yan et al., 2024) scores
the retrieved documents afterwards and searches again when the score is
low. These
methods target passages that one search misses, and their latency grows
with the number of rounds. In Search-R1 (Jin et al., 2025) and
ReSearch (Chen et al., 2025) the decision is a policy learned by
reinforcement learning from the correctness of the final answer, with no
labeled search steps, so the model itself decides when and what to search.
At that point the pipeline has become an agent with a search tool, the
subject of [Agents and Tool Use](24_chapter_lm-10-agents.md#chap_lm_agents).

**The context.** RECOMP (Xu et al., 2024) trains an extractive
compressor that keeps the useful sentences and an abstractive one that
summarizes several documents. Both learn from whether the generator then
answers well, and either may return nothing when retrieval did not help.
LongLLMLingua (Jiang et al., 2024) deletes the tokens a small
language model judges unnecessary for the question. Both target the
`ignored` class and the cost of long contexts; the risk is deleting the one
sentence that held the answer.

**The index.** Some questions are answered by no single chunk: what a whole
chapter covers, or which themes run through a collection. RAPTOR
(Sarthi et al., 2024) clusters chunk vectors, has a language
model summarize each cluster, and repeats on the summaries, so that retrieval
can choose among the levels of a tree. GraphRAG
(Edge et al., 2024) has a language model extract a graph of
entities and their relations, summarizes groups of closely related entities
in advance, and answers a global question from those summaries. Both need
language-model calls over the whole collection at indexing time, repeated
when it changes. This book already has both structures, written by its
authors: a tree of headings and a graph of cross-references. The chunks of
[Section 19.4](#sec_lm_retrieval) use only the tree, as headers.

#### Evaluating the Pipeline <a id="evaluating-the-pipeline" name="evaluating-the-pipeline"></a>

[Section 19.5](#sec_lm_rag) grades answers against reference answers with a judge
model, checks the judge against labels before reading any accuracy, and
finds it about as reliable as a third labeler. Those labels were written by
two frontier language models, not by people, so a blind spot that labelers
and judge share goes undetected.

Three other approaches each change one thing. RAGAS
(Es et al., 2024) needs no reference answers. A language
model splits the answer into statements and checks each against the context
(faithfulness), and it generates questions back from the answer to compare
with the original one (answer relevance). These scores measure what the
context supports, not whether the answer is right. ARES
(SaadFalcon et al., 2024) fine-tunes small judges on synthetic
data and then corrects their estimates with a small set of labels written
by people, through prediction-powered inference. With $f(x)$ the judge's
verdict on an answer $x$ and $y\_i$ the label of a labeled one, the judge's
average over all $N$ answers is corrected by its average error on the $n$
labeled answers,

$$
\hat\theta = \frac{1}{N}\sum\_{j=1}^{N} f(x\_j) - \frac{1}{n}\sum\_{i=1}^{n} \big(f(x\_i) - y\_i\big),
$$

so the estimate stays unbiased however wrong the judge is, and its interval
widens with the judge's errors. [Section 19.5](#sec_lm_rag) uses its labeled set
only to measure the judge's agreement, and its labels come from models.
ALCE (Gao et al., 2023) scores citations with an entailment model,
the kind of classifier that [Section 19.2](#sec_lm_bert) fine-tunes on MNLI: the
passages cited for a statement must together entail it (recall), and each
cited passage must contribute (precision). [Section 19.5](#sec_lm_rag) computes
citation precision from gold chunk ids instead, which counts a correct
citation of a passage outside the gold set as an error.

Every grader in this subsection, the judge of [Section 19.5](#sec_lm_rag)
included, is a model, trusted only as far as it was checked against labels
from people or from stronger models. How to grade a pipeline on a new
collection when neither is at hand is an open problem.
