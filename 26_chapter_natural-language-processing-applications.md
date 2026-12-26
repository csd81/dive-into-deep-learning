# Natural Language Processing: Applications <a id="chap_nlp_app" name="chap_nlp_app"></a>

## Table of Contents

- [Sentiment Analysis and the Dataset](#sec_sentiment)
  - [Reading the Dataset](#reading-the-dataset)
  - [Preprocessing the Dataset](#preprocessing-the-dataset)
  - [Creating Data Iterators](#creating-data-iterators)
  - [Putting It All Together](#putting-it-all-together)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn)
  - [Representing Single Text with RNNs](#representing-single-text-with-rnns)
  - [Loading Pretrained Word Vectors](#loading-pretrained-word-vectors)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Sentiment Analysis: Using Convolutional Neural Networks](#sec_sentiment_cnn)
  - [One-Dimensional Convolutions](#one-dimensional-convolutions)
  - [Max-Over-Time Pooling](#max-over-time-pooling)
  - [The textCNN Model](#the-textcnn-model)
    - [Defining the Model](#defining-the-model)
    - [Loading Pretrained Word Vectors](#loading-pretrained-word-vectors-2)
    - [Training and Evaluating the Model](#training-and-evaluating-the-model-2)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [Natural Language Inference and the Dataset](#sec_natural-language-inference-and-dataset)
  - [Natural Language Inference](#natural-language-inference)
  - [The Stanford Natural Language Inference (SNLI) Dataset](#the-stanford-natural-language-inference-snli-dataset)
    - [Reading the Dataset](#reading-the-dataset-2)
    - [Defining a Class for Loading the Dataset](#defining-a-class-for-loading-the-dataset)
    - [Putting It All Together](#putting-it-all-together-2)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Natural Language Inference: Using Attention](#sec_natural-language-inference-attention)
  - [The Model](#the-model)
    - [Attending](#attending)
    - [Comparing](#comparing)
    - [Aggregating](#aggregating)
    - [Putting It All Together](#putting-it-all-together-3)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model-3)
    - [Reading the dataset](#reading-the-dataset-3)
    - [Creating the Model](#creating-the-model)
    - [Training and Evaluating the Model](#training-and-evaluating-the-model-4)
    - [Using the Model](#using-the-model)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Fine-Tuning BERT for Sequence-Level and Token-Level Applications](#sec_finetuning-bert)
  - [Single Text Classification](#single-text-classification)
  - [Text Pair Classification or Regression](#text-pair-classification-or-regression)
  - [Text Tagging](#text-tagging)
  - [Question Answering](#question-answering)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Natural Language Inference: Fine-Tuning BERT](#sec_natural-language-inference-bert)
  - [Loading Pretrained BERT](#loading-pretrained-bert)
  - [The Dataset for Fine-Tuning BERT](#the-dataset-for-fine-tuning-bert)
  - [Fine-Tuning BERT](#fine-tuning-bert)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)

We have seen how to represent tokens in text sequences and train their representations in [Natural Language Processing: Pretraining](25_chapter_natural-language-processing-pretraining.md#chap_nlp_pretrain).
Such pretrained text representations can be fed to various models for different downstream natural language processing tasks.

In fact,
earlier chapters have already discussed some natural language processing applications
*without pretraining*,
just for explaining deep learning architectures.
For instance, in [Chapter 8](13_chapter_recurrent-neural-networks.md#chap_rnn),
we have relied on RNNs to design language models to generate novella-like text.
In [Chapter 11](17_chapter_transformers.md#chap_transformers) and [Chapter 12](18_chapter_recurrent-modern.md#chap_modern_rnn),
we have also designed encoder--decoder models, transformer-based and
recurrent, for sequence-to-sequence tasks such as machine translation.

However, this book does not intend to cover all such applications in a comprehensive manner.
Instead,
our focus is on *how to apply (deep) representation learning of languages to addressing natural language processing problems*.
Given pretrained text representations,
this chapter will explore two 
popular and representative
downstream natural language processing tasks:
sentiment analysis and natural language inference,
which analyze single text and relationships of text pairs, respectively.

![Pretrained text representations can be fed to various deep learning architectures for different downstream natural language processing applications. This chapter focuses on how to design models for different downstream natural language processing applications.](img/nlp-map-app.svg)

<a id="fig_nlp-map-app" name="fig_nlp-map-app"></a>

As depicted in [Figure: Pretrained text representations can be fed to various deep learning…](#fig_nlp-map-app),
this chapter focuses on describing the basic ideas of designing natural language processing models using different types of deep learning architectures, such as MLPs, CNNs, RNNs, and attention.
Though it is possible to combine any pretrained text representations with any architecture for either application in [Figure: Pretrained text representations can be fed to various deep learning…](#fig_nlp-map-app),
we select a few representative combinations.
Specifically, we will explore popular architectures based on RNNs and CNNs for sentiment analysis.
For natural language inference, we choose attention and MLPs to demonstrate how to analyze text pairs.
In the end, we introduce how to fine-tune a pretrained BERT model
for a wide range of natural language processing applications,
such as on a sequence level (single text classification and text pair classification)
and a token level (text tagging and question answering).
As a concrete empirical case,
we will fine-tune BERT for natural language inference.

As we have introduced in [Bidirectional Encoder Representations from Transformers (BERT)](25_chapter_natural-language-processing-pretraining.md#sec_bert),
BERT requires minimal architecture changes
for a wide range of natural language processing applications.
However, this benefit comes at the cost of fine-tuning
a huge number of BERT parameters for the downstream applications.
When space or time is limited,
those crafted models based on MLPs, CNNs, RNNs, and attention
are more feasible.
In the following, we start with the sentiment analysis application
and illustrate the model design based on RNNs and CNNs, respectively.

## Sentiment Analysis and the Dataset <a id="sec_sentiment" name="sec_sentiment"></a>

With the proliferation of online social media
and review platforms,
a plethora of
opinionated data
has been logged,
bearing great potential for
supporting decision making processes.
*Sentiment analysis*
studies people's sentiments
in their produced text,
such as product reviews,
blog comments,
and
forum discussions.
It enjoys wide applications
to fields as diverse as 
politics (e.g., analysis of public sentiments towards policies),
finance (e.g., analysis of sentiments of the market),
and 
marketing (e.g., product research and brand management).

Since sentiments
can be categorized
as discrete polarities or scales (e.g., positive and negative),
we can consider 
sentiment analysis 
as a text classification task,
which transforms a varying-length text sequence
into a fixed-length text category.
In this chapter,
we will use Stanford's [large movie review dataset](https://ai.stanford.edu/%7Eamaas/data/sentiment/)
for sentiment analysis. 
It consists of a training set and a testing set, 
each containing 25000 movie reviews downloaded from IMDb.
In both datasets, 
there are an equal number of 
"positive" and "negative" labels,
indicating different sentiment polarities.

<a id="sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset" name="sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset-1" name="sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset-1"></a>

```python
import os
```

### Reading the Dataset <a id="reading-the-dataset" name="reading-the-dataset"></a>

First, download and extract this IMDb review dataset
in the path `../data/aclImdb`.

<a id="sentiment-analysis-and-dataset-reading-the-dataset-1" name="sentiment-analysis-and-dataset-reading-the-dataset-1"></a>

```python
#@save
d2l.DATA_HUB['aclImdb'] = (d2l.DATA_URL + 'aclImdb_v1.tar.gz', 
                          '01ada507287d82875905620988597833ad4e0903')

data_dir = d2l.download_extract('aclImdb', 'aclImdb')
```

Next, read the training and test datasets. Each example is a review and its label: 1 for "positive" and 0 for "negative".

<a id="sentiment-analysis-and-dataset-reading-the-dataset-2" name="sentiment-analysis-and-dataset-reading-the-dataset-2"></a>

```python
#@save
def read_imdb(data_dir, is_train):
    """Read the IMDb review dataset text sequences and labels."""
    data, labels = [], []
    for label in ('pos', 'neg'):
        folder_name = os.path.join(data_dir, 'train' if is_train else 'test',
                                   label)
        for file in os.listdir(folder_name):
            with open(os.path.join(folder_name, file), 'rb') as f:
                review = f.read().decode('utf-8').replace('\n', '')
                data.append(review)
                labels.append(1 if label == 'pos' else 0)
    return data, labels

train_data = read_imdb(data_dir, is_train=True)
print('# training examples:', len(train_data[0]))
for x, y in zip(train_data[0][:3], train_data[1][:3]):
    print('label:', y, 'review:', x[:60])
```

### Preprocessing the Dataset <a id="preprocessing-the-dataset" name="preprocessing-the-dataset"></a>

Treating each word as a token
and filtering out words that appear less than 5 times,
we create a vocabulary out of the training dataset.

<a id="sentiment-analysis-and-dataset-preprocessing-the-dataset-1" name="sentiment-analysis-and-dataset-preprocessing-the-dataset-1"></a>

```python
train_tokens = d2l.tokenize(train_data[0], token='word')
vocab = d2l.Vocab(train_tokens, min_freq=5, reserved_tokens=['<pad>'])
```

After tokenization,
let's plot the histogram of
review lengths in tokens.

<a id="sentiment-analysis-and-dataset-preprocessing-the-dataset-2" name="sentiment-analysis-and-dataset-preprocessing-the-dataset-2"></a>

```python
d2l.set_figsize()
d2l.plt.xlabel('# tokens per review')
d2l.plt.ylabel('count')
d2l.plt.hist([len(line) for line in train_tokens], bins=range(0, 1000, 50));
```

As we expected,
the reviews have varying lengths.
To process
a minibatch of such reviews at each time,
we set the length of each review to 500 with truncation and padding,
which is similar to 
the preprocessing step 
for the machine translation dataset
in [Section 12.2](18_chapter_recurrent-modern-01-gated-recurrent-networks.md#sec_seq2seq).

<a id="sentiment-analysis-and-dataset-preprocessing-the-dataset-3" name="sentiment-analysis-and-dataset-preprocessing-the-dataset-3"></a>

```python
num_steps = 500  # sequence length
train_features = d2l.tensor([d2l.truncate_pad(
    vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
print(train_features.shape)
```

### Creating Data Iterators <a id="creating-data-iterators" name="creating-data-iterators"></a>

Now we can create data iterators.
At each iteration, a minibatch of examples are returned.

<a id="sentiment-analysis-and-dataset-creating-data-iterators" name="sentiment-analysis-and-dataset-creating-data-iterators"></a>

```python
train_iter = d2l.load_array((train_features, torch.tensor(train_data[1])), 64)

for X, y in train_iter:
    print('X:', X.shape, ', y:', y.shape)
    break
print('# batches:', len(train_iter))
```

### Putting It All Together <a id="putting-it-all-together" name="putting-it-all-together"></a>

Last, we wrap up the above steps into the `load_data_imdb` function.
It returns training and test data iterators and the vocabulary of the IMDb review dataset.

<a id="sentiment-analysis-and-dataset-putting-it-all-together" name="sentiment-analysis-and-dataset-putting-it-all-together"></a>

```python
#@save
def load_data_imdb(batch_size, num_steps=500):
    """Return data iterators and the vocabulary of the IMDb review dataset."""
    data_dir = d2l.download_extract('aclImdb', 'aclImdb')
    train_data = read_imdb(data_dir, True)
    test_data = read_imdb(data_dir, False)
    train_tokens = d2l.tokenize(train_data[0], token='word')
    test_tokens = d2l.tokenize(test_data[0], token='word')
    vocab = d2l.Vocab(train_tokens, min_freq=5)
    train_features = torch.tensor([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
    test_features = torch.tensor([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in test_tokens])
    train_iter = d2l.load_array((train_features, torch.tensor(train_data[1])),
                                batch_size)
    test_iter = d2l.load_array((test_features, torch.tensor(test_data[1])),
                               batch_size,
                               is_train=False)
    return train_iter, test_iter, vocab
```

### Summary <a id="summary" name="summary"></a>

* Sentiment analysis studies people's sentiments in their produced text, which is considered as a text classification problem that transforms a varying-length text sequence
into a fixed-length text category.
* After preprocessing, we can load Stanford's large movie review dataset (IMDb review dataset) into data iterators with a vocabulary.

### Exercises <a id="exercises" name="exercises"></a>

1. What hyperparameters in this section can we modify to accelerate training sentiment analysis models?
1. The vocabulary built in the preprocessing cell reserves the token `<pad>`, but the one built inside `load_data_imdb` does not. Find the index that `load_data_imdb` uses for padding and the other token that has the same index. Report the fraction of positions in the training features built by `load_data_imdb` that hold this index, separately for padding and for words that occur fewer than 5 times. Explain why a model trained on these features cannot tell the end of a short review from a rare word, and change `load_data_imdb` so that the two receive different indices.
1. With `num_steps = 500`, compute the fraction of positions in `train_features` that are padding and the fraction of reviews that are truncated. An RNN or a CNN processes every position, so a padding position costs as much computation as a word. Pad each minibatch of 64 reviews only to the length of its longest review (at most 500 tokens) and report the padding fraction twice: for minibatches drawn after shuffling, and for minibatches of reviews sorted by length. Explain the difference between the two numbers, and describe how to group reviews by length while still presenting the minibatches in random order.
1. Can you implement a function to load the dataset of [Amazon reviews](https://snap.stanford.edu/data/web-Amazon.html) into data iterators and labels for sentiment analysis?
1. Build a bag-of-words baseline: a linear classifier that assigns each vocabulary token a learned vector of two scores and predicts the class with the larger average score over the non-padding positions of a review. This is softmax regression ([Section 3.1](08_chapter_linear-classification-01-softmax-regression.md#sec_softmax)) on the relative word frequencies of the review. Train it on the iterators returned by `load_data_imdb` and report its test accuracy. Then list the 10 tokens with the largest and the 10 with the smallest difference between their positive and negative scores, among tokens that occur at least 100 times in the training set.

[Discussions](https://d2l.discourse.group/t/1387)

## Sentiment Analysis: Using Recurrent Neural Networks <a id="sec_sentiment_rnn" name="sec_sentiment_rnn"></a>

Like word similarity and analogy tasks,
we can also apply pretrained word vectors
to sentiment analysis.
Since the IMDb review dataset
in [Sentiment Analysis and the Dataset](#sec_sentiment)
is not very big,
using text representations
that were pretrained
on large-scale corpora
may reduce overfitting of the model.
As a specific example
illustrated in [Figure: This section feeds pretrained GloVe to an RNN-based architecture for…](#fig_nlp-map-sa-rnn),
we will represent each token
using the pretrained GloVe model,
and feed these token representations
into a multilayer bidirectional RNN
to obtain the text sequence representation,
which will
be transformed into 
sentiment analysis outputs (Maas et al., 2011).
For the same downstream application,
we will consider a different architectural
choice later.

![This section feeds pretrained GloVe to an RNN-based architecture for sentiment analysis.](img/nlp-map-sa-rnn.svg)

<a id="fig_nlp-map-sa-rnn" name="fig_nlp-map-sa-rnn"></a>

<a id="sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks" name="sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2" name="sentiment-analysis-rnn-sentiment-analysis-using-recurrent-neural-networks-2"></a>

```python
batch_size = 64
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

### Representing Single Text with RNNs <a id="representing-single-text-with-rnns" name="representing-single-text-with-rnns"></a>

In text classification tasks,
such as sentiment analysis,
a varying-length text sequence 
will be transformed into fixed-length categories.
In the following `BiRNN` class,
while each token of a text sequence
gets its individual
pretrained GloVe
representation via the embedding layer
(`self.embedding`),
the entire sequence
is encoded by a bidirectional RNN (`self.encoder`).
More concretely,
the hidden states (at the last layer)
of the bidirectional LSTM
at both the initial and final time steps
are concatenated 
as the representation of the text sequence.
This single text representation
is then transformed into output categories
by a fully connected layer (`self.decoder`)
with two outputs ("positive" and "negative").

<a id="sentiment-analysis-rnn-representing-single-text-with-rnns-1" name="sentiment-analysis-rnn-representing-single-text-with-rnns-1"></a>

```python
class BiRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, num_hiddens,
                 num_layers, **kwargs):
        super(BiRNN, self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # Set `bidirectional` to True to get a bidirectional RNN
        self.encoder = nn.LSTM(embed_size, num_hiddens, num_layers=num_layers,
                                bidirectional=True)
        self.decoder = nn.Linear(4 * num_hiddens, 2)

    def forward(self, inputs):
        # The shape of `inputs` is (batch size, no. of time steps). Because
        # LSTM requires its input's first dimension to be the temporal
        # dimension, the input is transposed before obtaining token
        # representations. The output shape is (no. of time steps, batch size,
        # word vector dimension)
        embeddings = self.embedding(inputs.T)
        self.encoder.flatten_parameters()
        # Returns hidden states of the last hidden layer at different time
        # steps. The shape of `outputs` is (no. of time steps, batch size,
        # 2 * no. of hidden units)
        outputs, _ = self.encoder(embeddings)
        # Concatenate the hidden states at the initial and final time steps as
        # the input of the fully connected layer. Its shape is (batch size,
        # 4 * no. of hidden units)
        encoding = torch.cat((outputs[0], outputs[-1]), dim=1)
        outs = self.decoder(encoding)
        return outs
```

Let's construct a bidirectional RNN with two hidden layers to represent single text for sentiment analysis.

<a id="sentiment-analysis-rnn-representing-single-text-with-rnns-2" name="sentiment-analysis-rnn-representing-single-text-with-rnns-2"></a>

```python
embed_size, num_hiddens, num_layers, devices = 100, 100, 2, d2l.try_all_gpus()
net = BiRNN(len(vocab), embed_size, num_hiddens, num_layers)
```

<a id="sentiment-analysis-rnn-representing-single-text-with-rnns-3" name="sentiment-analysis-rnn-representing-single-text-with-rnns-3"></a>

```python
def init_weights(module):
    if type(module) == nn.Linear:
        nn.init.xavier_uniform_(module.weight)
    if type(module) == nn.LSTM:
        for param in module._flat_weights_names:
            if "weight" in param:
                nn.init.xavier_uniform_(module._parameters[param])
net.apply(init_weights);
```

### Loading Pretrained Word Vectors <a id="loading-pretrained-word-vectors" name="loading-pretrained-word-vectors"></a>

Below we load the pretrained 100-dimensional (needs to be consistent with `embed_size`) GloVe embeddings for tokens in the vocabulary.

<a id="sentiment-analysis-rnn-loading-pretrained-word-vectors-1" name="sentiment-analysis-rnn-loading-pretrained-word-vectors-1"></a>

```python
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
```

Print the shape of the vectors
for all the tokens in the vocabulary.

<a id="sentiment-analysis-rnn-loading-pretrained-word-vectors-2" name="sentiment-analysis-rnn-loading-pretrained-word-vectors-2"></a>

```python
embeds = glove_embedding[vocab.idx_to_token]
embeds.shape
```

We use these pretrained
word vectors
to represent tokens in the reviews
and will not update
these vectors during training.

<a id="sentiment-analysis-rnn-loading-pretrained-word-vectors-3" name="sentiment-analysis-rnn-loading-pretrained-word-vectors-3"></a>

```python
net.embedding.weight.data.copy_(embeds)
net.embedding.weight.requires_grad = False
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model" name="training-and-evaluating-the-model"></a>

Now we can train the bidirectional RNN for sentiment analysis.

<a id="sentiment-analysis-rnn-training-and-evaluating-the-model-1" name="sentiment-analysis-rnn-training-and-evaluating-the-model-1"></a>

```python
lr, num_epochs = 0.01, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

We define the following function to predict the sentiment of a text sequence using the trained model `net`.

<a id="sentiment-analysis-rnn-training-and-evaluating-the-model-2" name="sentiment-analysis-rnn-training-and-evaluating-the-model-2"></a>

```python
#@save
def predict_sentiment(net, vocab, sequence):
    """Predict the sentiment of a text sequence."""
    sequence = torch.tensor(vocab[sequence.split()], device=d2l.try_gpu())
    label = torch.argmax(net(sequence.reshape(1, -1)), dim=1)
    return 'positive' if label == 1 else 'negative'
```

Finally, let's use the trained model to predict the sentiment for two simple sentences.

<a id="sentiment-analysis-rnn-training-and-evaluating-the-model-3" name="sentiment-analysis-rnn-training-and-evaluating-the-model-3"></a>

```python
predict_sentiment(net, vocab, 'this movie is so great')
```

<a id="sentiment-analysis-rnn-training-and-evaluating-the-model-4" name="sentiment-analysis-rnn-training-and-evaluating-the-model-4"></a>

```python
predict_sentiment(net, vocab, 'this movie is so bad')
```

### Summary <a id="summary-2" name="summary-2"></a>

* Pretrained word vectors can represent individual tokens in a text sequence.
* Bidirectional RNNs can represent a text sequence, such as via the concatenation of its hidden states at the initial and final time steps. This single text representation can be transformed into categories using a fully connected layer.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. Increase the number of epochs. Can you improve the training and testing accuracies? How about tuning other hyperparameters?
1. Use larger pretrained word vectors, such as 300-dimensional GloVe embeddings. Does it improve classification accuracy?
1. `glove_embedding` returns the zero vector for every token that GloVe does not contain, and the embedding layer is frozen, so these tokens pass no information to the LSTM. Count the rows of `embeds` that are zero and the fraction of token occurrences in the training reviews that map to them. List the 20 most frequent such tokens and explain why GloVe lacks them. Then build `embeds` from each vocabulary token in lowercase with leading and trailing punctuation removed, keeping `vocab` unchanged, and report the two numbers and the test accuracy again.
1. Can we improve the classification accuracy by using the spaCy tokenization? You need to install spaCy (`pip install spacy`) and install the English package (`python -m spacy download en_core_web_sm`). In the code, first, import spaCy (`import spacy`). Then, load the spaCy English package (`spacy_en = spacy.load('en_core_web_sm')`). Finally, define the function `def tokenizer(text): return [tok.text for tok in spacy_en.tokenizer(text)]` and replace the original `tokenizer` function. Note the different forms of phrase tokens in GloVe and spaCy. For example, the phrase token "new york" takes the form of "new-york" in GloVe and the form of "new york" after the spaCy tokenization.
1. `BiRNN` represents a review by the top-layer outputs at the first and the last time step, and `load_data_imdb` pads each review at the end to 500 tokens.
    1. For a single-layer bidirectional LSTM and a review of $L \lt  500$ tokens, state for each of the four blocks of `encoding` (forward and backward state at the first and the last time step) which input positions it has read. Which block is the same for all reviews shorter than 500 tokens?
    1. Explain why in the section's two-layer model, whose second layer reads both directions of the first, no block is the same for all short reviews. Identify the blocks that receive the review's content only through $500 - L$ steps of padding.
    1. Change `forward` to use the outputs at the first token and at the last token of the review instead of the last time step. Find each review's length from its last non-padding position (padding and `<unk>` share index 0 in `load_data_imdb`, so counting nonzero entries is not enough), train with the section's hyperparameters, and report the test accuracy next to that of the original model.

[Discussions](https://d2l.discourse.group/t/1424)

## Sentiment Analysis: Using Convolutional Neural Networks <a id="sec_sentiment_cnn" name="sec_sentiment_cnn"></a>

In [Chapter 6](11_chapter_convolutional-neural-networks.md#chap_cnn),
we investigated mechanisms
for processing
two-dimensional image data
with two-dimensional CNNs,
which were applied to
local features such as adjacent pixels.
Though originally
designed for computer vision,
CNNs are also widely used
for natural language processing.
Simply put,
just think of any text sequence
as a one-dimensional image.
In this way,
one-dimensional CNNs
can process local features
such as $n$-grams in text.

In this section,
we will use the *textCNN* model
to demonstrate
how to design a CNN architecture
for representing single text (Kim, 2014).
Compared with
[Figure: This section feeds pretrained GloVe to an RNN-based architecture for…](#fig_nlp-map-sa-rnn)
that uses an RNN architecture with GloVe pretraining
for sentiment analysis,
the only difference in [Figure: This section feeds pretrained GloVe to a CNN-based architecture for…](#fig_nlp-map-sa-cnn)
lies in
the choice of the architecture.

![This section feeds pretrained GloVe to a CNN-based architecture for sentiment analysis.](img/nlp-map-sa-cnn.svg)

<a id="fig_nlp-map-sa-cnn" name="fig_nlp-map-sa-cnn"></a>

<a id="sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks" name="sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2" name="sentiment-analysis-cnn-sentiment-analysis-using-convolutional-neural-networks-2"></a>

```python
batch_size = 64
train_iter, test_iter, vocab = d2l.load_data_imdb(batch_size)
```

### One-Dimensional Convolutions <a id="one-dimensional-convolutions" name="one-dimensional-convolutions"></a>

Before introducing the model,
let's see how a one-dimensional convolution works.
Bear in mind that it is just a special case
of a two-dimensional convolution
based on the cross-correlation operation.

![One-dimensional cross-correlation operation. The shaded portions are the first output element as well as the input and kernel tensor elements used for the output computation: $0\times1+1\times2=2$.](img/conv1d.svg)

<a id="fig_conv1d" name="fig_conv1d"></a>

As shown in [Figure: One-dimensional cross-correlation operation](#fig_conv1d),
in the one-dimensional case,
the convolution window
slides from left to right
across the input tensor.
During sliding,
the input subtensor (e.g., $0$ and $1$ in [Figure: One-dimensional cross-correlation operation](#fig_conv1d)) contained in the convolution window
at a certain position
and the kernel tensor (e.g., $1$ and $2$ in [Figure: One-dimensional cross-correlation operation](#fig_conv1d)) are multiplied elementwise.
The sum of these multiplications
gives the single scalar value (e.g., $0\times1+1\times2=2$ in [Figure: One-dimensional cross-correlation operation](#fig_conv1d))
at the corresponding position of the output tensor.

We implement one-dimensional cross-correlation in the following `corr1d` function.
Given an input tensor `X`
and a kernel tensor `K`,
it returns the output tensor `Y`.

<a id="sentiment-analysis-cnn-one-dimensional-convolutions-1" name="sentiment-analysis-cnn-one-dimensional-convolutions-1"></a>

```python
def corr1d(X, K):
    w = K.shape[0]
    Y = d2l.zeros((X.shape[0] - w + 1))
    for i in range(Y.shape[0]):
        Y[i] = (X[i: i + w] * K).sum()
    return Y
```

We can construct the input tensor `X` and the kernel tensor `K` from [Figure: One-dimensional cross-correlation operation](#fig_conv1d) to validate the output of the above one-dimensional cross-correlation implementation.

<a id="sentiment-analysis-cnn-one-dimensional-convolutions-2" name="sentiment-analysis-cnn-one-dimensional-convolutions-2"></a>

```python
X, K = d2l.tensor([0, 1, 2, 3, 4, 5, 6]), d2l.tensor([1, 2])
corr1d(X, K)
```

For any
one-dimensional input with multiple channels,
the convolution kernel
needs to have the same number of input channels.
Then for each channel,
perform a cross-correlation operation on the one-dimensional tensor of the input and the one-dimensional tensor of the convolution kernel,
summing the results over all the channels
to produce the one-dimensional output tensor.
[Figure: One-dimensional cross-correlation operation with 3 input channels](#fig_conv1d_channel) shows a one-dimensional cross-correlation operation with 3 input channels.

![One-dimensional cross-correlation operation with 3 input channels. The shaded portions are the first output element as well as the input and kernel tensor elements used for the output computation: $0\times1+1\times2+1\times3+2\times4+2\times(-1)+3\times(-3)=2$.](img/conv1d-channel.svg)

<a id="fig_conv1d_channel" name="fig_conv1d_channel"></a>

We can implement the one-dimensional cross-correlation operation for multiple input channels
and validate the results in [Figure: One-dimensional cross-correlation operation with 3 input channels](#fig_conv1d_channel).

<a id="sentiment-analysis-cnn-one-dimensional-convolutions-3" name="sentiment-analysis-cnn-one-dimensional-convolutions-3"></a>

```python
def corr1d_multi_in(X, K):
    # First, iterate through the 0th dimension (channel dimension) of `X` and
    # `K`. Then, add them together
    return sum(corr1d(x, k) for x, k in zip(X, K))

X = d2l.tensor([[0, 1, 2, 3, 4, 5, 6],
              [1, 2, 3, 4, 5, 6, 7],
              [2, 3, 4, 5, 6, 7, 8]])
K = d2l.tensor([[1, 2], [3, 4], [-1, -3]])
corr1d_multi_in(X, K)
```

Note that
multi-input-channel one-dimensional cross-correlations
are equivalent
to
single-input-channel
two-dimensional cross-correlations.
To illustrate,
an equivalent form of
the multi-input-channel one-dimensional cross-correlation
in [Figure: One-dimensional cross-correlation operation with 3 input channels](#fig_conv1d_channel)
is
the
single-input-channel
two-dimensional cross-correlation
in [Figure: Two-dimensional cross-correlation operation with a single input…](#fig_conv1d_2d),
where the height of the convolution kernel
has to be the same as that of the input tensor.

![Two-dimensional cross-correlation operation with a single input channel. The shaded portions are the first output element as well as the input and kernel tensor elements used for the output computation: $2\times(-1)+3\times(-3)+1\times3+2\times4+0\times1+1\times2=2$.](img/conv1d-2d.svg)

<a id="fig_conv1d_2d" name="fig_conv1d_2d"></a>

Both the outputs in [Figure: One-dimensional cross-correlation operation](#fig_conv1d) and [Figure: One-dimensional cross-correlation operation with 3 input channels](#fig_conv1d_channel) have only one channel.
Same as two-dimensional convolutions with multiple output channels described in [Multiple Output Channels](11_chapter_convolutional-neural-networks.md#subsec_multi-output-channels),
we can also specify multiple output channels
for one-dimensional convolutions.

### Max-Over-Time Pooling <a id="max-over-time-pooling" name="max-over-time-pooling"></a>

Similarly, we can use pooling
to extract the highest value
from sequence representations
as the most important feature
across time steps.
The *max-over-time pooling* used in textCNN
works like
the one-dimensional global max-pooling
(Collobert et al., 2011).
For a multi-channel input
where each channel stores values
at different time steps,
the output at each channel
is the maximum value
for that channel.
Note that
the max-over-time pooling
allows different numbers of time steps
at different channels.

### The textCNN Model <a id="the-textcnn-model" name="the-textcnn-model"></a>

Using the one-dimensional convolution
and max-over-time pooling,
the textCNN model
takes individual pretrained token representations
as input,
then obtains and transforms sequence representations
for the downstream application.

For a single text sequence
with $n$ tokens represented by
$d$-dimensional vectors,
the width, height, and number of channels
of the input tensor
are $n$, $1$, and $d$, respectively.
The textCNN model transforms the input
into the output as follows:

1. Define multiple one-dimensional convolution kernels and perform convolution operations separately on the inputs. Convolution kernels with different widths may capture local features among different numbers of adjacent tokens.
1. Perform max-over-time pooling on all the output channels, and then concatenate all the scalar pooling outputs as a vector.
1. Transform the concatenated vector into the output categories using the fully connected layer. Dropout can be used for reducing overfitting.

![The model architecture of textCNN.](img/textcnn.svg)

<a id="fig_conv1d_textcnn" name="fig_conv1d_textcnn"></a>

[Figure: The model architecture of textCNN](#fig_conv1d_textcnn)
illustrates the model architecture of textCNN
with a concrete example.
The input is a sentence with 11 tokens,
where
each token is represented by a 6-dimensional vector.
So we have a 6-channel input with width 11.
Define
two one-dimensional convolution kernels
of widths 2 and 4,
with 4 and 5 output channels, respectively.
They produce
4 output channels with width $11-2+1=10$
and 5 output channels with width $11-4+1=8$.
Despite different widths of these 9 channels,
the max-over-time pooling
gives a concatenated 9-dimensional vector,
which is finally transformed
into a 2-dimensional output vector
for binary sentiment predictions.

#### Defining the Model <a id="defining-the-model" name="defining-the-model"></a>

We implement the textCNN model in the following class.
Compared with the bidirectional RNN model in
[Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn),
besides
replacing recurrent layers with convolutional layers,
we also use two embedding layers:
one with trainable weights and the other
with fixed weights.

<a id="sentiment-analysis-cnn-defining-the-model-1" name="sentiment-analysis-cnn-defining-the-model-1"></a>

```python
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_size, kernel_sizes, num_channels,
                 **kwargs):
        super(TextCNN, self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # The embedding layer not to be trained
        self.constant_embedding = nn.Embedding(vocab_size, embed_size)
        self.dropout = nn.Dropout(0.5)
        self.decoder = nn.Linear(sum(num_channels), 2)
        # The max-over-time pooling layer has no parameters, so this instance
        # can be shared
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.relu = nn.ReLU()
        # Create multiple one-dimensional convolutional layers
        self.convs = nn.ModuleList()
        for c, k in zip(num_channels, kernel_sizes):
            self.convs.append(nn.Conv1d(2 * embed_size, c, k))

    def forward(self, inputs):
        # Concatenate two embedding layer outputs with shape (batch size, no.
        # of tokens, token vector dimension) along vectors
        embeddings = torch.cat((
            self.embedding(inputs), self.constant_embedding(inputs)), dim=2)
        # Per the input format of one-dimensional convolutional layers,
        # rearrange the tensor so that the second dimension stores channels
        embeddings = embeddings.permute(0, 2, 1)
        # For each one-dimensional convolutional layer, after max-over-time
        # pooling, a tensor of shape (batch size, no. of channels, 1) is
        # obtained. Remove the last dimension and concatenate along channels
        encoding = torch.cat([
            torch.squeeze(self.relu(self.pool(conv(embeddings))), dim=-1)
            for conv in self.convs], dim=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs
```

Let's create a textCNN instance.
It has 3 convolutional layers with kernel widths of 3, 4, and 5, all with 100 output channels.

<a id="sentiment-analysis-cnn-defining-the-model-2" name="sentiment-analysis-cnn-defining-the-model-2"></a>

```python
embed_size, kernel_sizes, nums_channels = 100, [3, 4, 5], [100, 100, 100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab), embed_size, kernel_sizes, nums_channels)

def init_weights(module):
    if type(module) in (nn.Linear, nn.Conv1d):
        nn.init.xavier_uniform_(module.weight)

net.apply(init_weights);
```

#### Loading Pretrained Word Vectors <a id="loading-pretrained-word-vectors-2" name="loading-pretrained-word-vectors-2"></a>

Same as [Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn),
we load pretrained 100-dimensional GloVe embeddings
as the initialized token representations.
These token representations (embedding weights)
will be trained in `embedding`
and fixed in `constant_embedding`.

<a id="sentiment-analysis-cnn-loading-pretrained-word-vectors" name="sentiment-analysis-cnn-loading-pretrained-word-vectors"></a>

```python
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.data.copy_(embeds)
net.constant_embedding.weight.data.copy_(embeds)
net.constant_embedding.weight.requires_grad = False
```

#### Training and Evaluating the Model <a id="training-and-evaluating-the-model-2" name="training-and-evaluating-the-model-2"></a>

Now we can train the textCNN model for sentiment analysis.

<a id="sentiment-analysis-cnn-training-and-evaluating-the-model-1" name="sentiment-analysis-cnn-training-and-evaluating-the-model-1"></a>

```python
lr, num_epochs = 0.001, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

Below we use the trained model to predict the sentiment for two simple sentences.

<a id="sentiment-analysis-cnn-training-and-evaluating-the-model-2" name="sentiment-analysis-cnn-training-and-evaluating-the-model-2"></a>

```python
d2l.predict_sentiment(net, vocab, 'this movie is so great')
```

<a id="sentiment-analysis-cnn-training-and-evaluating-the-model-3" name="sentiment-analysis-cnn-training-and-evaluating-the-model-3"></a>

```python
d2l.predict_sentiment(net, vocab, 'this movie is so bad')
```

### Summary <a id="summary-3" name="summary-3"></a>

* One-dimensional CNNs can process local features such as $n$-grams in text.
* Multi-input-channel one-dimensional cross-correlations are equivalent to single-input-channel two-dimensional cross-correlations.
* The max-over-time pooling allows different numbers of time steps at different channels.
* The textCNN model transforms individual token representations into downstream application outputs using one-dimensional convolutional layers and max-over-time pooling layers.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. The PyTorch `TextCNN` applies the ReLU after max-over-time pooling, while the other implementations apply it to every convolution output before pooling. Show that $\max_t \sigma(x_t) = \sigma(\max_t x_t)$ for every nondecreasing function $\sigma$, so both orders produce the same `encoding`. Count the ReLU evaluations per review of 500 tokens in each order, and give a sequence $x_1, x_2$ for which the two orders differ when max-over-time pooling is replaced by average pooling.
1. Count the multiply-accumulate operations that one review of $n = 500$ tokens requires in the convolutional layers of the section's `TextCNN` (200 input channels, kernel widths 3, 4, and 5 with 100 output channels each) and in the two bidirectional LSTM layers of the `BiRNN` in [Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn) (100-dimensional embeddings, 100 hidden units). Ignore biases and elementwise operations. For each model, give the length of the longest chain of operations that must run one after another. Measure the time per training epoch of both models on your hardware, compare the ratio of the two times with the ratio of the two operation counts, and explain what limits the speed of each model.
1. Tune hyperparameters and compare the two architectures for sentiment analysis in [Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn) and in this section, such as in classification accuracy and computational efficiency.
1. Can you further improve the classification accuracy of the model by using the methods introduced in the exercises of [Sentiment Analysis: Using Recurrent Neural Networks](#sec_sentiment_rnn)?
1. Add positional encoding in the input representations. Does it improve the classification accuracy?
1. Max-over-time pooling selects, for each channel and each review, one window of $k$ consecutive tokens, where $k$ is the kernel width of the channel. For the trained `net`, record for every test review and each of the 300 channels the pooled value and the position of the window that attains it. Take the 5 channels whose decoder weights favor the positive class most strongly (the largest difference between their weights to the positive and to the negative output) and the 5 that favor the negative class most strongly. For each, print the $k$-grams from the 10 test reviews with the largest pooled values. Report whether these channels respond to sentiment phrases, and whether any channel attains its maximum on a window that consists of padding.

[Discussions](https://d2l.discourse.group/t/1425)

## Natural Language Inference and the Dataset <a id="sec_natural-language-inference-and-dataset" name="sec_natural-language-inference-and-dataset"></a>

In [Sentiment Analysis and the Dataset](#sec_sentiment), we discussed the problem of sentiment analysis.
This task aims to classify a single text sequence into predefined categories,
such as a set of sentiment polarities.
However, when there is a need to decide whether one sentence can be inferred from another, 
or eliminate redundancy by identifying sentences that are semantically equivalent,
knowing how to classify one text sequence is insufficient.
Instead, we need to be able to reason over pairs of text sequences.

### Natural Language Inference <a id="natural-language-inference" name="natural-language-inference"></a>

*Natural language inference* studies whether a *hypothesis*
can be inferred from a *premise*, where both are a text sequence.
In other words, natural language inference determines the logical relationship between a pair of text sequences.
Such relationships usually fall into three types:

* *Entailment*: the hypothesis can be inferred from the premise.
* *Contradiction*: the negation of the hypothesis can be inferred from the premise.
* *Neutral*: all the other cases.

Natural language inference is also known as the recognizing textual entailment task.
For example, the following pair will be labeled as *entailment* because "showing affection" in the hypothesis can be inferred from "hugging one another" in the premise.

> Premise: Two women are hugging each other.

> Hypothesis: Two women are showing affection.

The following is an example of *contradiction* as "running the coding example" indicates "not sleeping" rather than "sleeping".

> Premise: A man is running the coding example from Dive into Deep Learning.

> Hypothesis: The man is sleeping.

The third example shows a *neutral* relationship because neither "famous" nor "not famous" can be inferred from the fact that "are performing for us".

> Premise: The musicians are performing for us.

> Hypothesis: The musicians are famous.

Natural language inference has been a central topic for understanding natural language.
It enjoys wide applications ranging from
information retrieval to open-domain question answering.
To study this problem, we will begin by investigating a popular natural language inference benchmark dataset.

### The Stanford Natural Language Inference (SNLI) Dataset <a id="the-stanford-natural-language-inference-snli-dataset" name="the-stanford-natural-language-inference-snli-dataset"></a>

Stanford Natural Language Inference (SNLI) Corpus is a collection of over 500000 labeled English sentence pairs (Bowman et al., 2015).
We download and store the extracted SNLI dataset in the path `../data/snli_1.0`.

<a id="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset" name="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-1" name="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-1"></a>

```python
import os
import re
```

<a id="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-2" name="natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-2"></a>

```python
#@save
d2l.DATA_HUB['SNLI'] = (
    'https://nlp.stanford.edu/projects/snli/snli_1.0.zip',
    '9fcde07509c7e87ec61c640c1b2753d9041758e4')

data_dir = d2l.download_extract('SNLI')
```

#### Reading the Dataset <a id="reading-the-dataset-2" name="reading-the-dataset-2"></a>

The original SNLI dataset contains much richer information than what we really need in our experiments. Thus, we define a function `read_snli` to only extract part of the dataset, then return lists of premises, hypotheses, and their labels.

<a id="natural-language-inference-and-dataset-reading-the-dataset-1" name="natural-language-inference-and-dataset-reading-the-dataset-1"></a>

```python
#@save
def read_snli(data_dir, is_train):
    """Read the SNLI dataset into premises, hypotheses, and labels."""
    def extract_text(s):
        # Remove information that will not be used by us
        s = re.sub('\\(', '', s) 
        s = re.sub('\\)', '', s)
        # Substitute two or more consecutive whitespace with space
        s = re.sub('\\s{2,}', ' ', s)
        return s.strip()
    label_set = {'entailment': 0, 'contradiction': 1, 'neutral': 2}
    file_name = os.path.join(data_dir, 'snli_1.0_train.txt'
                             if is_train else 'snli_1.0_test.txt')
    with open(file_name, 'r') as f:
        rows = [row.split('\t') for row in f.readlines()[1:]]
    premises = [extract_text(row[1]) for row in rows if row[0] in label_set]
    hypotheses = [extract_text(row[2]) for row in rows if row[0] in label_set]
    labels = [label_set[row[0]] for row in rows if row[0] in label_set]
    return premises, hypotheses, labels
```

Now let's print the first 3 pairs of premise and hypothesis, as well as their labels ("0", "1", and "2" correspond to "entailment", "contradiction", and "neutral", respectively ).

<a id="natural-language-inference-and-dataset-reading-the-dataset-2" name="natural-language-inference-and-dataset-reading-the-dataset-2"></a>

```python
train_data = read_snli(data_dir, is_train=True)
for x0, x1, y in zip(train_data[0][:3], train_data[1][:3], train_data[2][:3]):
    print('premise:', x0)
    print('hypothesis:', x1)
    print('label:', y)
```

The training set has about 550000 pairs,
and the testing set has about 10000 pairs.
The following shows that 
the three labels "entailment", "contradiction", and "neutral" are balanced in 
both the training set and the testing set.

<a id="natural-language-inference-and-dataset-reading-the-dataset-3" name="natural-language-inference-and-dataset-reading-the-dataset-3"></a>

```python
test_data = read_snli(data_dir, is_train=False)
for data in [train_data, test_data]:
    print([[row for row in data[2]].count(i) for i in range(3)])
```

#### Defining a Class for Loading the Dataset <a id="defining-a-class-for-loading-the-dataset" name="defining-a-class-for-loading-the-dataset"></a>

Below we define a class for loading the SNLI dataset by inheriting from the `Dataset` class in Gluon. The argument `num_steps` in the class constructor specifies the length of a text sequence so that each minibatch of sequences will have the same shape. 
In other words,
tokens after the first `num_steps` ones in longer sequence are trimmed, while special tokens “&lt;pad&gt;” will be appended to shorter sequences until their length becomes `num_steps`.
By implementing the `__getitem__` function, we can arbitrarily access the premise, hypothesis, and label with the index `idx`.

<a id="natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset" name="natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset"></a>

```python
#@save
class SNLIDataset(torch.utils.data.Dataset):
    """A customized dataset to load the SNLI dataset."""
    def __init__(self, dataset, num_steps, vocab=None):
        self.num_steps = num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab = d2l.Vocab(all_premise_tokens + all_hypothesis_tokens,
                                   min_freq=5, reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = torch.tensor(dataset[2])
        print('read ' + str(len(self.premises)) + ' examples')

    def _pad(self, lines):
        return torch.tensor([d2l.truncate_pad(
            self.vocab[line], self.num_steps, self.vocab['<pad>'])
                         for line in lines])

    def __getitem__(self, idx):
        return (self.premises[idx], self.hypotheses[idx]), self.labels[idx]

    def __len__(self):
        return len(self.premises)
```

#### Putting It All Together <a id="putting-it-all-together-2" name="putting-it-all-together-2"></a>

Now we can invoke the `read_snli` function and the `SNLIDataset` class to download the SNLI dataset and return data-loader objects for both training and testing sets, together with the vocabulary of the training set.
It is noteworthy that we must use the vocabulary constructed from the training set
as that of the testing set. 
As a result, any new token from the testing set will be unknown to the model trained on the training set.

<a id="natural-language-inference-and-dataset-putting-it-all-together-1" name="natural-language-inference-and-dataset-putting-it-all-together-1"></a>

```python
#@save
def load_data_snli(batch_size, num_steps=50):
    """Download the SNLI dataset and return data iterators and vocabulary."""
    num_workers = d2l.get_dataloader_workers()
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                             shuffle=True,
                                             num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(test_set, batch_size,
                                            shuffle=False,
                                            num_workers=num_workers)
    return train_iter, test_iter, train_set.vocab
```

Here we set the batch size to 128 and sequence length to 50,
and invoke the `load_data_snli` function to get the data iterators and vocabulary.
Then we print the vocabulary size.

<a id="natural-language-inference-and-dataset-putting-it-all-together-2" name="natural-language-inference-and-dataset-putting-it-all-together-2"></a>

```python
train_iter, test_iter, vocab = load_data_snli(128, 50)
len(vocab)
```

Now we print the shape of the first minibatch.
Contrary to sentiment analysis,
we have two inputs `X[0]` and `X[1]` representing pairs of premises and hypotheses.

<a id="natural-language-inference-and-dataset-putting-it-all-together-3" name="natural-language-inference-and-dataset-putting-it-all-together-3"></a>

```python
for X, Y in train_iter:
    print(X[0].shape)
    print(X[1].shape)
    print(Y.shape)
    break
```

### Summary <a id="summary-4" name="summary-4"></a>

* Natural language inference studies whether a hypothesis can be inferred from a premise, where both are a text sequence.
* In natural language inference, relationships between premises and hypotheses include entailment, contradiction, and neutral.
* Stanford Natural Language Inference (SNLI) Corpus is a popular benchmark dataset of natural language inference.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. Machine translation has long been evaluated based on superficial $n$-gram matching between an output translation and a ground-truth translation. Can you design a measure for evaluating machine translation results by using natural language inference?
1. How can we change hyperparameters to reduce the vocabulary size?
1. Swap the premise and the hypothesis of a pair. Show that a contradiction stays a contradiction under the definitions given in this section, and give one example each of an entailment pair and of a neutral pair whose label changes. Then print 20 randomly chosen contradiction pairs from the SNLI training set with the two sentences swapped, report how many you would still label as contradictions, and explain the pairs that do not remain contradictions.
1. SNLI was collected by showing crowdworkers a premise and asking them for one hypothesis that is definitely true, one that might be true, and one that is definitely false (Bowman et al., 2015). For every word that occurs in at least 500 training hypotheses (ignoring case), compute the distribution of labels over the pairs whose hypothesis contains it. List the 10 words with the most skewed distributions, together with their distributions, and explain for each why the instructions lead annotators to use it for one label. Explain why such words let a classifier that never reads the premise beat the one third accuracy of uniform guessing.
1. The SNLI files store the labels of up to five annotators in the columns `label1` to `label5`, which `read_snli` discards. Extend `read_snli` to return them for the test set, and report the number of test pairs that `read_snli` drops because their gold label is `-` (no majority among the annotators), the fraction of the remaining pairs on which all five annotators agree, and how often one annotator's label matches the majority label of the other four (skip ties). Explain why this agreement of a single annotator is not an upper bound on the test accuracy of a model evaluated against the gold labels.

[Discussions](https://d2l.discourse.group/t/1388)

## Natural Language Inference: Using Attention <a id="sec_natural-language-inference-attention" name="sec_natural-language-inference-attention"></a>

We introduced the natural language inference task and the SNLI dataset in [Natural Language Inference and the Dataset](#sec_natural-language-inference-and-dataset). In view of many models that are based on complex and deep architectures, Parikh et al. (2016) proposed to address natural language inference with attention mechanisms and called it a "decomposable attention model".
This results in a model without recurrent or convolutional layers, achieving the best result at the time on the SNLI dataset with much fewer parameters.
In this section, we will describe and implement this attention-based method (with MLPs) for natural language inference, as depicted in [Figure: This section feeds pretrained GloVe to an architecture based on…](#fig_nlp-map-nli-attention).

![This section feeds pretrained GloVe to an architecture based on attention and MLPs for natural language inference.](img/nlp-map-nli-attention.svg)

<a id="fig_nlp-map-nli-attention" name="fig_nlp-map-nli-attention"></a>

### The Model <a id="the-model" name="the-model"></a>

Rather than preserving the order of tokens in premises and hypotheses,
we can simply align tokens in one text sequence to every token in the other, and vice versa,
then compare and aggregate such information to predict the logical relationships
between premises and hypotheses.
Similar to alignment of tokens between source and target sentences in machine translation,
the alignment of tokens between premises and hypotheses
can be neatly accomplished by attention mechanisms.

![Natural language inference using attention mechanisms.](img/nli-attention.svg)

<a id="fig_nli_attention" name="fig_nli_attention"></a>

[Figure: Natural language inference using attention mechanisms](#fig_nli_attention) depicts the natural language inference method using attention mechanisms.
At a high level, it consists of three jointly trained steps: attending, comparing, and aggregating.
We will illustrate them step by step in the following.

<a id="natural-language-inference-attention-the-model" name="natural-language-inference-attention-the-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

#### Attending <a id="attending" name="attending"></a>

The first step is to align tokens in one text sequence to each token in the other sequence.
Suppose that the premise is "i do need sleep" and the hypothesis is "i am tired".
Due to semantical similarity,
we may wish to align "i" in the hypothesis with "i" in the premise,
and align "tired" in the hypothesis with "sleep" in the premise.
Likewise, we may wish to align "i" in the premise with "i" in the hypothesis,
and align "need" and "sleep" in the premise with "tired" in the hypothesis.
Note that such alignment is *soft* using weighted average,
where ideally large weights are associated with the tokens to be aligned.
For ease of demonstration, [Figure: Natural language inference using attention mechanisms](#fig_nli_attention) shows such alignment in a *hard* way.

Now we describe the soft alignment using attention mechanisms in more detail.
Denote by $\mathbf{A} = (\mathbf{a}_1, \ldots, \mathbf{a}_m)$
and $\mathbf{B} = (\mathbf{b}_1, \ldots, \mathbf{b}_n)$ the premise and hypothesis,
whose number of tokens are $m$ and $n$, respectively,
where $\mathbf{a}_i, \mathbf{b}_j \in \mathbb{R}^{d}$ ($i = 1, \ldots, m, j = 1, \ldots, n$) is a $d$-dimensional word vector.
For soft alignment, we compute the attention weights $e_{ij} \in \mathbb{R}$ as

$$e_{ij} = f(\mathbf{a}_i)^\top f(\mathbf{b}_j),$$

<p align="right">(1)</p>

<a id="eq_nli_e" name="eq_nli_e"></a>

where the function $f$ is an MLP defined in the following `mlp` function.
The output dimension of $f$ is specified by the `num_hiddens` argument of `mlp`.

<a id="natural-language-inference-attention-attending-1" name="natural-language-inference-attention-attending-1"></a>

```python
def mlp(num_inputs, num_hiddens, flatten):
    net = []
    net.append(nn.Dropout(0.2))
    net.append(nn.Linear(num_inputs, num_hiddens))
    net.append(nn.ReLU())
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    net.append(nn.Dropout(0.2))
    net.append(nn.Linear(num_hiddens, num_hiddens))
    net.append(nn.ReLU())
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    return nn.Sequential(*net)
```

It should be highlighted that, in [Eq. 1](#eq_nli_e)
$f$ takes inputs $\mathbf{a}_i$ and $\mathbf{b}_j$ separately rather than taking a pair of them together as input.
This *decomposition* trick leads to only $m + n$ applications (linear complexity) of $f$ rather than $mn$ applications
(quadratic complexity).

Normalizing the attention weights in [Eq. 1](#eq_nli_e),
we compute the weighted average of all the token vectors in the hypothesis
to obtain representation of the hypothesis that is softly aligned with the token indexed by $i$ in the premise:

$$
\boldsymbol{\beta}_i = \sum_{j=1}^{n}\frac{\exp(e_{ij})}{ \sum_{k=1}^{n} \exp(e_{ik})} \mathbf{b}_j.
$$

Likewise, we compute soft alignment of premise tokens for each token indexed by $j$ in the hypothesis:

$$
\boldsymbol{\alpha}_j = \sum_{i=1}^{m}\frac{\exp(e_{ij})}{ \sum_{k=1}^{m} \exp(e_{kj})} \mathbf{a}_i.
$$

Below we define the `Attend` class to compute the soft alignment of hypotheses (`beta`) with input premises `A` and soft alignment of premises (`alpha`) with input hypotheses `B`.

<a id="natural-language-inference-attention-attending-2" name="natural-language-inference-attention-attending-2"></a>

```python
class Attend(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Attend, self).__init__(**kwargs)
        self.f = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B):
        # Shape of `A`/`B`: (`batch_size`, no. of tokens in sequence A/B,
        # `embed_size`)
        # Shape of `f_A`/`f_B`: (`batch_size`, no. of tokens in sequence A/B,
        # `num_hiddens`)
        f_A = self.f(A)
        f_B = self.f(B)
        # Shape of `e`: (`batch_size`, no. of tokens in sequence A,
        # no. of tokens in sequence B)
        e = torch.bmm(f_A, f_B.permute(0, 2, 1))
        # Shape of `beta`: (`batch_size`, no. of tokens in sequence A,
        # `embed_size`), where sequence B is softly aligned with each token
        # (axis 1 of `beta`) in sequence A
        beta = torch.bmm(F.softmax(e, dim=-1), B)
        # Shape of `alpha`: (`batch_size`, no. of tokens in sequence B,
        # `embed_size`), where sequence A is softly aligned with each token
        # (axis 1 of `alpha`) in sequence B
        alpha = torch.bmm(F.softmax(e.permute(0, 2, 1), dim=-1), A)
        return beta, alpha
```

#### Comparing <a id="comparing" name="comparing"></a>

In the next step, we compare a token in one sequence with the other sequence that is softly aligned with that token.
Note that in soft alignment, all the tokens from one sequence, though with probably different attention weights, will be compared with a token in the other sequence.
For ease of demonstration, [Figure: Natural language inference using attention mechanisms](#fig_nli_attention) pairs tokens with aligned tokens in a *hard* way.
For example, suppose that the attending step determines that "need" and "sleep" in the premise are both aligned with "tired" in the hypothesis, the pair "tired--need sleep" will be compared.

In the comparing step, we feed the concatenation (operator $[\cdot, \cdot]$) of tokens from one sequence and aligned tokens from the other sequence into a function $g$ (an MLP):

$$
\begin{aligned}
\mathbf{v}_{A,i} &= g([\mathbf{a}_i, \boldsymbol{\beta}_i]), i = 1, \ldots, m\\
\mathbf{v}_{B,j} &= g([\mathbf{b}_j, \boldsymbol{\alpha}_j]), j = 1, \ldots, n.
\end{aligned}
$$

<p align="right">(2)</p>

<a id="eq_nli_v_ab" name="eq_nli_v_ab"></a>

In [Eq. 2](#eq_nli_v_ab), $\mathbf{v}_{A,i}$ is the comparison between token $i$ in the premise and all the hypothesis tokens that are softly aligned with token $i$;
while $\mathbf{v}_{B,j}$ is the comparison between token $j$ in the hypothesis and all the premise tokens that are softly aligned with token $j$.
The following `Compare` class defines such a comparing step.

<a id="natural-language-inference-attention-comparing" name="natural-language-inference-attention-comparing"></a>

```python
class Compare(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Compare, self).__init__(**kwargs)
        self.g = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B, beta, alpha):
        V_A = self.g(torch.cat([A, beta], dim=2))
        V_B = self.g(torch.cat([B, alpha], dim=2))
        return V_A, V_B
```

#### Aggregating <a id="aggregating" name="aggregating"></a>

With two sets of comparison vectors $\mathbf{v}_{A,i}$ ($i = 1, \ldots, m$) and $\mathbf{v}_{B,j}$ ($j = 1, \ldots, n$) on hand,
in the last step we will aggregate such information to infer the logical relationship.
We begin by summing up both sets:

$$
\mathbf{v}_A = \sum_{i=1}^{m} \mathbf{v}_{A,i}, \quad \mathbf{v}_B = \sum_{j=1}^{n}\mathbf{v}_{B,j}.
$$

Next we feed the concatenation of both summarization results into function $h$ (an MLP) to obtain the classification result of the logical relationship:

$$
\hat{\mathbf{y}} = h([\mathbf{v}_A, \mathbf{v}_B]).
$$

The aggregation step is defined in the following `Aggregate` class.

<a id="natural-language-inference-attention-aggregating" name="natural-language-inference-attention-aggregating"></a>

```python
class Aggregate(nn.Module):
    def __init__(self, num_inputs, num_hiddens, num_outputs, **kwargs):
        super(Aggregate, self).__init__(**kwargs)
        self.h = mlp(num_inputs, num_hiddens, flatten=True)
        self.linear = nn.Linear(num_hiddens, num_outputs)

    def forward(self, V_A, V_B):
        # Sum up both sets of comparison vectors
        V_A = V_A.sum(dim=1)
        V_B = V_B.sum(dim=1)
        # Feed the concatenation of both summarization results into an MLP
        Y_hat = self.linear(self.h(torch.cat([V_A, V_B], dim=1)))
        return Y_hat
```

#### Putting It All Together <a id="putting-it-all-together-3" name="putting-it-all-together-3"></a>

By putting the attending, comparing, and aggregating steps together,
we define the decomposable attention model to jointly train these three steps.

<a id="natural-language-inference-attention-putting-it-all-together" name="natural-language-inference-attention-putting-it-all-together"></a>

```python
class DecomposableAttention(nn.Module):
    def __init__(self, vocab, embed_size, num_hiddens, num_inputs_attend=100,
                 num_inputs_compare=200, num_inputs_agg=400, **kwargs):
        super(DecomposableAttention, self).__init__(**kwargs)
        self.embedding = nn.Embedding(len(vocab), embed_size)
        self.attend = Attend(num_inputs_attend, num_hiddens)
        self.compare = Compare(num_inputs_compare, num_hiddens)
        # There are 3 possible outputs: entailment, contradiction, and neutral
        self.aggregate = Aggregate(num_inputs_agg, num_hiddens, num_outputs=3)

    def forward(self, X):
        premises, hypotheses = X
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model-3" name="training-and-evaluating-the-model-3"></a>

Now we will train and evaluate the defined decomposable attention model on the SNLI dataset.
We begin by reading the dataset.

#### Reading the dataset <a id="reading-the-dataset-3" name="reading-the-dataset-3"></a>

We download and read the SNLI dataset using the function defined in
[Natural Language Inference and the Dataset](#sec_natural-language-inference-and-dataset). Most implementations use
minibatches of $256$ examples padded or truncated to $50$ tokens. The JAX
implementation uses minibatches of $512$ and length $32$ to avoid spending most
of its time on padding. With the tokenization performed by `read_snli`, about
1.2% of the labeled training premises and 0.02% of the hypotheses exceed 32
tokens. This substantially reduces computation while introducing little
additional truncation.

<a id="natural-language-inference-attention-reading-the-dataset" name="natural-language-inference-attention-reading-the-dataset"></a>

```python
batch_size, num_steps = 256, 50
train_iter, test_iter, vocab = d2l.load_data_snli(batch_size, num_steps)
```

#### Creating the Model <a id="creating-the-model" name="creating-the-model"></a>

We use the pretrained 100-dimensional GloVe embedding to represent the input tokens.
Thus, we predefine the dimension of vectors $\mathbf{a}_i$ and $\mathbf{b}_j$ in [Eq. 1](#eq_nli_e) as 100.
The output dimension of functions $f$ in [Eq. 1](#eq_nli_e) and $g$ in [Eq. 2](#eq_nli_v_ab) is set to 200.
Then we create a model instance, initialize its parameters,
and load the GloVe embedding to initialize vectors of input tokens.

<a id="natural-language-inference-attention-creating-the-model" name="natural-language-inference-attention-creating-the-model"></a>

```python
embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(vocab, embed_size, num_hiddens)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.data.copy_(embeds);
```

#### Training and Evaluating the Model <a id="training-and-evaluating-the-model-4" name="training-and-evaluating-the-model-4"></a>

Now we can train and evaluate the model on the SNLI dataset.

<a id="natural-language-inference-attention-training-and-evaluating-the-model-2-2" name="natural-language-inference-attention-training-and-evaluating-the-model-2-2"></a>

```python
lr, num_epochs = 0.001, 4
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

#### Using the Model <a id="using-the-model" name="using-the-model"></a>

Finally, define the prediction function to output the logical relationship between a pair of premise and hypothesis.

<a id="natural-language-inference-attention-using-the-model-1" name="natural-language-inference-attention-using-the-model-1"></a>

```python
#@save
def predict_snli(net, vocab, premise, hypothesis):
    """Predict the logical relationship between the premise and hypothesis."""
    net.eval()
    premise = torch.tensor(vocab[premise], device=d2l.try_gpu())
    hypothesis = torch.tensor(vocab[hypothesis], device=d2l.try_gpu())
    label = torch.argmax(net([premise.reshape((1, -1)),
                           hypothesis.reshape((1, -1))]), dim=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
            else 'neutral'
```

We can use the trained model to obtain the natural language inference result for a sample pair of sentences.

<a id="natural-language-inference-attention-using-the-model-2" name="natural-language-inference-attention-using-the-model-2"></a>

```python
predict_snli(net, vocab, ['he', 'is', 'good', '.'], ['he', 'is', 'bad', '.'])
```

### Summary <a id="summary-5" name="summary-5"></a>

* The decomposable attention model consists of three steps for predicting the logical relationships between premises and hypotheses: attending, comparing, and aggregating.
* With attention mechanisms, we can align tokens in one text sequence to every token in the other, and vice versa. Such alignment is soft using weighted average, where ideally large weights are associated with the tokens to be aligned.
* The decomposition trick leads to a more desirable linear complexity than quadratic complexity when computing attention weights.
* We can use pretrained word vectors as the input representation for downstream natural language processing tasks such as natural language inference.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. Train the model with other combinations of hyperparameters. Can you get better accuracy on the test set?
1. What are major drawbacks of the decomposable attention model for natural language inference?
1. Show that the output of `DecomposableAttention` does not change when the tokens of the premise are permuted, or when those of the hypothesis are permuted (with dropout turned off). Confirm it numerically by comparing the outputs of the trained `net` for a premise and for its reversal. Then write a premise and two hypotheses that consist of the same words in different orders but should receive different labels, and state which change to the model would let it tell them apart.
1. `Attend` normalizes the attention weights over all `num_steps` positions, padding included, and `Aggregate` sums the comparison vectors over the padding positions as well, so the prediction for a pair depends on how much padding it carries. Take 1000 test pairs and report the fraction whose predicted label changes when they are fed without padding, as `predict_snli` does, instead of padded to `num_steps`. Then mask the padding: compute the valid lengths of premises and hypotheses by counting the positions that differ from `vocab['<pad>']`, replace the softmax operations in `Attend` by a masked softmax that gives the padding zero weight ([Section 10.2](16_chapter_attention-01-queries-keys-and-values.md#sec_attention-scoring-functions)), and set the comparison vectors of padding positions to zero before `Aggregate` sums them. Retrain the model and report the same fraction and the test accuracy for both models.
1. Suppose that we want to get the level of semantical similarity (e.g., a continuous value between 0 and 1) for any pair of sentences. How shall we collect and label the dataset? Can you design a model with attention mechanisms?

[Discussions](https://d2l.discourse.group/t/1530)

## Fine-Tuning BERT for Sequence-Level and Token-Level Applications <a id="sec_finetuning-bert" name="sec_finetuning-bert"></a>

In the previous sections of this chapter,
we have designed different models for natural language processing applications,
such as based on RNNs, CNNs, attention, and MLPs.
These models are helpful when there is space or time constraint,
however,
crafting a specific model for every natural language processing task
is practically infeasible.
In [Bidirectional Encoder Representations from Transformers (BERT)](25_chapter_natural-language-processing-pretraining.md#sec_bert),
we introduced a pretraining model, BERT,
that requires minimal architecture changes
for a wide range of natural language processing tasks.
On the one hand,
at the time of its proposal,
BERT improved the state of the art on various natural language processing tasks.
On the other hand,
as noted in [Pretraining BERT](25_chapter_natural-language-processing-pretraining.md#sec_bert-pretraining),
the two versions of the original BERT model
come with 110 million and 340 million parameters.
Thus, when there are sufficient computational resources,
we may consider
fine-tuning BERT for downstream natural language processing applications.

In the following,
we generalize a subset of natural language processing applications
as sequence-level and token-level.
On the sequence level,
we introduce how to transform the BERT representation of the text input
to the output label
in single text classification
and text pair classification or regression.
On the token level, we will briefly introduce new applications
such as text tagging and question answering
and shed light on how BERT can represent their inputs and get transformed into output labels.
During fine-tuning,
the "minimal architecture changes" required by BERT across different applications
are the extra fully connected layers.
During supervised learning of a downstream application,
parameters of the extra layers are learned from scratch while
all the parameters in the pretrained BERT model are fine-tuned.

### Single Text Classification <a id="single-text-classification" name="single-text-classification"></a>

*Single text classification* takes a single text sequence as input and outputs its classification result.
Besides sentiment analysis that we have studied in this chapter,
the Corpus of Linguistic Acceptability (CoLA)
is also a dataset for single text classification,
judging whether a given sentence is grammatically acceptable or not (Warstadt et al., 2019).
For instance, "I should study." is acceptable but "I should studying." is not.

![Fine-tuning BERT for single text classification applications, such as sentiment analysis and testing linguistic acceptability. Suppose that the input single text has six tokens.](img/bert-one-seq.svg)

<a id="fig_bert-one-seq" name="fig_bert-one-seq"></a>

[Bidirectional Encoder Representations from Transformers (BERT)](25_chapter_natural-language-processing-pretraining.md#sec_bert) describes the input representation of BERT.
The BERT input sequence unambiguously represents both single text and text pairs,
where the special classification token 
“&lt;cls&gt;” is used for sequence classification and 
the special classification token 
“&lt;sep&gt;” marks the end of single text or separates a pair of text.
As shown in [Figure: Fine-tuning BERT for single text classification applications, such as…](#fig_bert-one-seq),
in single text classification applications,
the BERT representation of the special classification token 
“&lt;cls&gt;” encodes the information of the entire input text sequence.
As the representation of the input single text,
it will be fed into a small MLP consisting of fully connected (dense) layers
to output the distribution of all the discrete label values.

### Text Pair Classification or Regression <a id="text-pair-classification-or-regression" name="text-pair-classification-or-regression"></a>

We have also examined natural language inference in this chapter.
It belongs to *text pair classification*,
a type of application classifying a pair of text.

Taking a pair of text as input but outputting a continuous value,
*semantic textual similarity* is a popular *text pair regression* task.
This task measures semantic similarity of sentences.
For instance, in the Semantic Textual Similarity Benchmark dataset,
the similarity score of a pair of sentences
is an ordinal scale ranging from 0 (no meaning overlap) to 5 (meaning equivalence) (Cer et al., 2017).
The goal is to predict these scores.
Examples from the Semantic Textual Similarity Benchmark dataset include (sentence 1, sentence 2, similarity score):

* "A plane is taking off.", "An air plane is taking off.", 5.000;
* "A woman is eating something.", "A woman is eating meat.", 3.000;
* "A woman is dancing.", "A man is talking.", 0.000.

![Fine-tuning BERT for text pair classification or regression applications, such as natural language inference and semantic textual similarity. Suppose that the input text pair has two and three tokens.](img/bert-two-seqs.svg)

<a id="fig_bert-two-seqs" name="fig_bert-two-seqs"></a>

Comparing with single text classification in [Figure: Fine-tuning BERT for single text classification applications, such as…](#fig_bert-one-seq),
fine-tuning BERT for text pair classification in [Figure: Fine-tuning BERT for text pair classification or regression…](#fig_bert-two-seqs) 
is different in the input representation.
For text pair regression tasks such as semantic textual similarity,
trivial changes can be applied such as outputting a continuous label value
and using the mean squared loss: they are common for regression.

### Text Tagging <a id="text-tagging" name="text-tagging"></a>

Now let's consider token-level tasks, such as *text tagging*,
where each token is assigned a label.
Among text tagging tasks,
*part-of-speech tagging* assigns each word a part-of-speech tag (e.g., adjective and determiner)
according to the role of the word in the sentence.
For example,
according to the Penn Treebank II tag set,
the sentence "John Smith 's car is new"
should be tagged as
"NNP (noun, proper singular) NNP POS (possessive ending) NN (noun, singular or mass) VBZ (verb, third-person singular present) JJ (adjective)".

![Fine-tuning BERT for text tagging applications, such as part-of-speech tagging. Suppose that the input single text has six tokens.](img/bert-tagging.svg)

<a id="fig_bert-tagging" name="fig_bert-tagging"></a>

Fine-tuning BERT for text tagging applications
is illustrated in [Figure: Fine-tuning BERT for text tagging applications, such as…](#fig_bert-tagging).
Comparing with [Figure: Fine-tuning BERT for single text classification applications, such as…](#fig_bert-one-seq),
the only distinction lies in that
in text tagging, the BERT representation of *every token* of the input text
is fed into the same extra fully connected layers to output the label of the token,
such as a part-of-speech tag.

### Question Answering <a id="question-answering" name="question-answering"></a>

As another token-level application,
*question answering* reflects capabilities of reading comprehension.
For example,
the Stanford Question Answering Dataset (SQuAD v1.1)
consists of reading passages and questions,
where the answer to every question
is just a segment of text (text span) from the passage that the question is about (Rajpurkar et al., 2016).
To explain,
consider a passage
"Some experts report that a mask's efficacy is inconclusive. However, mask makers insist that their products, such as N95 respirator masks, can guard against the virus."
and a question "Who says that N95 respirator masks can guard against the virus?".
The answer should be the text span "mask makers" in the passage.
Thus, the goal in SQuAD v1.1 is to predict the start and end of the text span in the passage given a pair of question and passage.

![Fine-tuning BERT for question answering. Suppose that the input text pair has two and three tokens.](img/bert-qa.svg)

<a id="fig_bert-qa" name="fig_bert-qa"></a>

To fine-tune BERT for question answering,
the question and passage are packed as
the first and second text sequence, respectively,
in the input of BERT.
To predict the position of the start of the text span,
the same additional fully connected layer will transform
the BERT representation of any token from the passage of position $i$
into a scalar score $s_i$.
Such scores of all the passage tokens
are further transformed by the softmax operation
into a probability distribution,
so that each token position $i$ in the passage is assigned
a probability $p_i$ of being the start of the text span.
Predicting the end of the text span
is the same as above, except that
parameters in its additional fully connected layer
are independent from those for predicting the start.
When predicting the end,
any passage token of position $i$
is transformed by the same fully connected layer
into a scalar score $e_i$.
[Figure: Fine-tuning BERT for question answering](#fig_bert-qa)
depicts fine-tuning BERT for question answering.

For question answering,
the supervised learning's training objective is as straightforward as
maximizing the log-likelihoods of the ground-truth start and end positions.
When predicting the span,
we can compute the score $s_i + e_j$ for a valid span
from position $i$ to position $j$ ($i \leq j$),
and output the span with the highest score.

### Summary <a id="summary-6" name="summary-6"></a>

* BERT requires minimal architecture changes (extra fully connected layers) for sequence-level and token-level natural language processing applications, such as single text classification (e.g., sentiment analysis and testing linguistic acceptability), text pair classification or regression (e.g., natural language inference and semantic textual similarity), text tagging (e.g., part-of-speech tagging), and question answering.
* During supervised learning of a downstream application, parameters of the extra layers are learned from scratch while all the parameters in the pretrained BERT model are fine-tuned.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. Take BERT base, which has a hidden size of 768 and about 110 million parameters. For each of the following output layers, count the parameters that fine-tuning learns from scratch and give the count as a fraction of BERT base: a single fully connected layer on the “&lt;cls&gt;” representation for binary sentiment classification and for three-way natural language inference, a tagging layer for a tag set of 45 tags, and the start and end layers for question answering. Show that the biases of the start and end layers change neither the start probabilities $p_i$ nor the end probabilities, so that question answering needs only $2 \times 768$ new parameters.
1. Question answering predicts the span from position $i$ to position $j$ with the largest score $s_i + e_j$ subject to $i \leq j$.
    1. Let $p_i$ and $q_j$ be the softmax probabilities of start position $i$ and end position $j$ computed from the scores. Show that the predicted span maximizes $p_i q_j$ over all valid spans.
    1. A passage of $n$ tokens has $n(n+1)/2$ valid spans. Give an algorithm that finds the best span in $O(n)$ time.
    1. Answers are usually short, so systems also require $j - i \lt  L$. Extend your algorithm to this constraint while keeping $O(n)$ time, and count the spans that a search over all valid spans evaluates for $n = 384$ and $L = 30$, with and without the constraint.
1. Let's design a search engine algorithm for news articles. When the system receives a query (e.g., "oil industry during the coronavirus outbreak"), it should return a ranked list of news articles that are most relevant to the query. Suppose that we have a huge pool of news articles and a large number of queries. To simplify the problem, suppose that the most relevant article has been labeled for each query. How can we apply negative sampling (see [Negative Sampling](25_chapter_natural-language-processing-pretraining.md#subsec_negative-sampling)) and BERT in the algorithm design?
1. How can we leverage BERT in training language models?
1. Can we leverage BERT in machine translation?

[Discussions](https://d2l.discourse.group/t/396)

## Natural Language Inference: Fine-Tuning BERT <a id="sec_natural-language-inference-bert" name="sec_natural-language-inference-bert"></a>

In earlier sections of this chapter,
we have designed an attention-based architecture
(in [Natural Language Inference: Using Attention](#sec_natural-language-inference-attention))
for the natural language inference task
on the SNLI dataset (as described in [Natural Language Inference and the Dataset](#sec_natural-language-inference-and-dataset)).
Now we revisit this task by fine-tuning BERT.
As discussed in [Fine-Tuning BERT for Sequence-Level and Token-Level Applications](#sec_finetuning-bert),
natural language inference is a sequence-level text pair classification problem,
and fine-tuning BERT only requires an additional MLP-based architecture,
as illustrated in [Figure: This section feeds pretrained BERT to an MLP-based architecture for…](#fig_nlp-map-nli-bert).

![This section feeds pretrained BERT to an MLP-based architecture for natural language inference.](img/nlp-map-nli-bert.svg)

<a id="fig_nlp-map-nli-bert" name="fig_nlp-map-nli-bert"></a>

In this section,
we will download a pretrained small version of BERT,
then fine-tune it
for natural language inference on the SNLI dataset.

<a id="natural-language-inference-bert-natural-language-inference-fine-tuning-bert" name="natural-language-inference-bert-natural-language-inference-fine-tuning-bert"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="natural-language-inference-bert-natural-language-inference-fine-tuning-bert-1" name="natural-language-inference-bert-natural-language-inference-fine-tuning-bert-1"></a>

```python
import json
import multiprocessing
import os
```

### Loading Pretrained BERT <a id="loading-pretrained-bert" name="loading-pretrained-bert"></a>

We have explained how to pretrain BERT on the WikiText-2 dataset in
[The Dataset for Pretraining BERT](25_chapter_natural-language-processing-pretraining.md#sec_bert-dataset) and [Pretraining BERT](25_chapter_natural-language-processing-pretraining.md#sec_bert-pretraining)
(note that the original BERT model is pretrained on much bigger corpora).
As discussed in [Pretraining BERT](25_chapter_natural-language-processing-pretraining.md#sec_bert-pretraining),
the original BERT model has hundreds of millions of parameters.
In the following,
we provide two versions of pretrained BERT:
"bert.base" is about as big as the original BERT base model that requires a lot of computational resources to fine-tune,
while "bert.small" is a small version to facilitate demonstration.

<a id="natural-language-inference-bert-loading-pretrained-bert-1" name="natural-language-inference-bert-loading-pretrained-bert-1"></a>

```python
d2l.DATA_HUB['bert.base'] = (d2l.DATA_URL + 'bert.base.torch.zip',
                             '225d66f04cae318b841a13d32af3acc165f253ac')
d2l.DATA_HUB['bert.small'] = (d2l.DATA_URL + 'bert.small.torch.zip',
                              'c72329e68a732bef0452e4b96a1c341c8910f81f')
```

Either pretrained BERT model contains a "vocab.json" file that defines the vocabulary set
and a "pretrained.params" file of the pretrained parameters.
We implement the following `load_pretrained_model` function to load pretrained BERT parameters.

<a id="natural-language-inference-bert-loading-pretrained-bert-2" name="natural-language-inference-bert-loading-pretrained-bert-2"></a>

```python
def load_pretrained_model(pretrained_model, num_hiddens, ffn_num_hiddens,
                          num_heads, num_blks, dropout, max_len, devices):
    data_dir = d2l.download_extract(pretrained_model)
    # Define an empty vocabulary to load the predefined vocabulary
    vocab = d2l.Vocab()
    vocab.idx_to_token = json.load(open(os.path.join(data_dir, 'vocab.json')))
    vocab.token_to_idx = {token: idx for idx, token in enumerate(
        vocab.idx_to_token)}
    bert = d2l.BERTModel(
        len(vocab), num_hiddens, ffn_num_hiddens=ffn_num_hiddens,
        num_heads=num_heads, num_blks=num_blks, dropout=dropout,
        max_len=max_len)
    # Load pretrained BERT parameters
    bert.load_state_dict(torch.load(os.path.join(data_dir,
                                                 'pretrained.params')))
    return bert, vocab
```

To facilitate demonstration on most machines,
we will load and fine-tune the small version ("bert.small") of the pretrained BERT in this section.
In the exercise, we will show how to fine-tune the much larger "bert.base" to significantly improve the testing accuracy.

<a id="natural-language-inference-bert-loading-pretrained-bert-3" name="natural-language-inference-bert-loading-pretrained-bert-3"></a>

```python
devices = d2l.try_all_gpus()
bert, vocab = load_pretrained_model(
    'bert.small', num_hiddens=256, ffn_num_hiddens=512, num_heads=4,
    num_blks=2, dropout=0.1, max_len=512, devices=devices)
```

### The Dataset for Fine-Tuning BERT <a id="the-dataset-for-fine-tuning-bert" name="the-dataset-for-fine-tuning-bert"></a>

For the downstream task natural language inference on the SNLI dataset,
we define a customized dataset class `SNLIBERTDataset`.
In each example,
the premise and hypothesis form a pair of text sequence
and is packed into one BERT input sequence as depicted in [Figure: Fine-tuning BERT for text pair classification or regression…](#fig_bert-two-seqs).
Recall [Input Representation](25_chapter_natural-language-processing-pretraining.md#subsec_bert_input_rep) that segment IDs
are used to distinguish the premise and the hypothesis in a BERT input sequence.
With the predefined maximum length of a BERT input sequence (`max_len`),
the last token of the longer of the input text pair keeps getting removed until
`max_len` is met.
To accelerate generation of the SNLI dataset
for fine-tuning BERT,
we use 4 worker processes to generate training or testing examples in parallel.

<a id="natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1" name="natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1"></a>

```python
class SNLIBERTDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, max_len, vocab=None):
        all_premise_hypothesis_tokens = [[
            p_tokens, h_tokens] for p_tokens, h_tokens in zip(
            *[d2l.tokenize([s.lower() for s in sentences])
              for sentences in dataset[:2]])]
        
        self.labels = torch.tensor(dataset[2])
        self.vocab = vocab
        self.max_len = max_len
        (self.all_token_ids, self.all_segments,
         self.valid_lens) = self._preprocess(all_premise_hypothesis_tokens)
        print('read ' + str(len(self.all_token_ids)) + ' examples')

    def _preprocess(self, all_premise_hypothesis_tokens):
        with multiprocessing.Pool(4) as pool:  # Use 4 worker processes
            out = pool.map(self._mp_worker, all_premise_hypothesis_tokens)
        all_token_ids = [
            token_ids for token_ids, segments, valid_len in out]
        all_segments = [segments for token_ids, segments, valid_len in out]
        valid_lens = [valid_len for token_ids, segments, valid_len in out]
        return (torch.tensor(all_token_ids, dtype=torch.long),
                torch.tensor(all_segments, dtype=torch.long), 
                torch.tensor(valid_lens))

    def _mp_worker(self, premise_hypothesis_tokens):
        p_tokens, h_tokens = premise_hypothesis_tokens
        self._truncate_pair_of_tokens(p_tokens, h_tokens)
        tokens, segments = d2l.get_tokens_and_segments(p_tokens, h_tokens)
        token_ids = self.vocab[tokens] + [self.vocab['<pad>']] \
                             * (self.max_len - len(tokens))
        segments = segments + [0] * (self.max_len - len(segments))
        valid_len = len(tokens)
        return token_ids, segments, valid_len

    def _truncate_pair_of_tokens(self, p_tokens, h_tokens):
        # Reserve slots for '<cls>', '<sep>', and '<sep>' tokens for the BERT
        # input
        while len(p_tokens) + len(h_tokens) > self.max_len - 3:
            if len(p_tokens) > len(h_tokens):
                p_tokens.pop()
            else:
                h_tokens.pop()

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx]), self.labels[idx]

    def __len__(self):
        return len(self.all_token_ids)
```

After downloading the SNLI dataset,
we generate training and testing examples
by instantiating the `SNLIBERTDataset` class.
Such examples will be read in minibatches during training and testing
of natural language inference.

<a id="natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2" name="natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2"></a>

```python
# Reduce `batch_size` if there is an out of memory error. In the original BERT
# model, `max_len` = 512
batch_size, max_len, num_workers = 512, 128, d2l.get_dataloader_workers()
data_dir = d2l.download_extract('SNLI')
train_set = SNLIBERTDataset(d2l.read_snli(data_dir, True), max_len, vocab)
test_set = SNLIBERTDataset(d2l.read_snli(data_dir, False), max_len, vocab)
train_iter = torch.utils.data.DataLoader(train_set, batch_size, shuffle=True,
                                   num_workers=num_workers)
test_iter = torch.utils.data.DataLoader(test_set, batch_size,
                                  num_workers=num_workers)
```

### Fine-Tuning BERT <a id="fine-tuning-bert" name="fine-tuning-bert"></a>

As [Figure: Fine-tuning BERT for text pair classification or regression…](#fig_bert-two-seqs) indicates,
fine-tuning BERT for natural language inference
requires only an extra MLP consisting of two fully connected layers
(see `self.hidden` and `self.output`---named `self.output_layer` in the
TensorFlow tab to avoid clashing with Keras's reserved `output` property---in
the following `BERTClassifier` class).
This MLP transforms the
BERT representation of the special “&lt;cls&gt;” token,
which encodes the information of both the premise and the hypothesis,
into three outputs of natural language inference:
entailment, contradiction, and neutral.

<a id="natural-language-inference-bert-fine-tuning-bert-1" name="natural-language-inference-bert-fine-tuning-bert-1"></a>

```python
class BERTClassifier(nn.Module):
    def __init__(self, bert):
        super(BERTClassifier, self).__init__()
        self.encoder = bert.encoder
        self.hidden = bert.hidden
        self.output = nn.LazyLinear(3)

    def forward(self, inputs):
        tokens_X, segments_X, valid_lens_x = inputs
        encoded_X = self.encoder(tokens_X, segments_X, valid_lens_x)
        return self.output(self.hidden(encoded_X[:, 0, :]))
```

In the following,
the pretrained BERT model `bert` is fed into the `BERTClassifier` instance `net` for
the downstream application.
In common implementations of BERT fine-tuning,
only the parameters of the output layer of the additional MLP (`net.output`, or `net.output_layer` in the TensorFlow tab) will be learned from scratch.
All the parameters of the pretrained BERT encoder (`net.encoder`) and the hidden layer of the additional MLP (`net.hidden`) will be fine-tuned.

<a id="natural-language-inference-bert-fine-tuning-bert-2" name="natural-language-inference-bert-fine-tuning-bert-2"></a>

```python
net = BERTClassifier(bert)
```

Recall that
in [Bidirectional Encoder Representations from Transformers (BERT)](25_chapter_natural-language-processing-pretraining.md#sec_bert)
both the `MaskLM` class and the `NextSentencePred` class
have parameters in their employed MLPs.
These parameters are part of those in the pretrained BERT model
`bert`, and thus part of parameters in `net`.
However, such parameters are only for computing
the masked language modeling loss
and the next sentence prediction loss
during pretraining.
These two loss functions are irrelevant to fine-tuning downstream applications,
thus the parameters of the employed MLPs in 
`MaskLM` and `NextSentencePred` are not updated (and so their gradients become stale) when BERT is fine-tuned.

To allow parameters with stale gradients,
the flag `ignore_stale_grad=True` is set in the `step` function of `d2l.train_batch_ch13`.
We use this function to train and evaluate the model `net` using the training set
(`train_iter`) and the testing set (`test_iter`) of SNLI.
Due to the limited computational resources, the training and testing accuracy
can be further improved: we leave its discussions in the exercises.

<a id="natural-language-inference-bert-fine-tuning-bert-3" name="natural-language-inference-bert-fine-tuning-bert-3"></a>

```python
lr, num_epochs = 1e-4, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction='none')
net(next(iter(train_iter))[0])
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

### Summary <a id="summary-7" name="summary-7"></a>

* We can fine-tune the pretrained BERT model for downstream applications, such as natural language inference on the SNLI dataset.
* During fine-tuning, the BERT model becomes part of the model for the downstream application. Parameters that are only related to pretraining loss will not be updated during fine-tuning. 

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. Write the number of parameters of the BERT encoder `bert.encoder` as a function of the vocabulary size $V$, the hidden size $h$, the feed-forward width $f$, the number of blocks $L$, and the maximum length $T$ (`max_len`). Count the token, segment, and position embeddings, and in each block the four attention projections with their biases, the two layer normalizations, and the feed-forward network. Evaluate the formula for `bert.small` with $V$ equal to `len(vocab)` and compare the result with the sum of the sizes of the encoder's parameters. What fraction of the encoder's parameters is in the token embedding, for `bert.small` and for a model with the same vocabulary, $h = 768$, $f = 3072$, and $L = 12$?
1. Fine-tune a much larger pretrained BERT model that is about as big as the original BERT base model if your computational resource allows. Set arguments in the `load_pretrained_model` function as: replacing 'bert.small' with 'bert.base', increasing values of `num_hiddens=256`, `ffn_num_hiddens=512`, `num_heads=4`, and `num_blks=2` to 768, 3072, 12, and 12, respectively. By increasing fine-tuning epochs (and possibly tuning other hyperparameters), can you get a testing accuracy higher than 0.86?
1. How to truncate a pair of sequences according to their ratio of length? Compare this pair truncation method and the one used in the `SNLIBERTDataset` class. What are their pros and cons?
1. Compute the distribution of `valid_lens` in `train_set`. Report the fraction of token positions in a minibatch that are padding at `max_len = 128`, and the number of training pairs that `max_len = 64` would truncate. Predict the speedup of one encoder block from halving `max_len`, taking the cost of the attention scores and of the weighted sums as quadratic in the length and the cost of the projections and of the feed-forward network as linear, and then measure the examples per second at both settings. Explain why halving `max_len` does not change the prediction for any pair that it does not truncate.
1. Fine-tune `BERTClassifier` on inputs that contain only the hypothesis: modify `SNLIBERTDataset` so that each input consists of “&lt;cls&gt;”, the hypothesis tokens, and “&lt;sep&gt;”, and keep the section's hyperparameters. Report the test accuracy next to the one third accuracy of uniform guessing and the accuracy of the model that reads both sentences. Explain what the result implies for reading the accuracy of the full model as a measure of inference between the two sentences.

[Discussions](https://d2l.discourse.group/t/1526)
