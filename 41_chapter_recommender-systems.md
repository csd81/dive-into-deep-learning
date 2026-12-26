# Recommender Systems <a id="chap_recsys" name="chap_recsys"></a>

## Table of Contents

- [Overview of Recommender Systems](#overview-of-recommender-systems)
  - [Collaborative Filtering](#collaborative-filtering)
  - [Explicit Feedback and Implicit Feedback](#explicit-feedback-and-implicit-feedback)
  - [Recommendation Tasks](#recommendation-tasks)
  - [Summary](#summary)
  - [Exercises](#exercises)
- [The MovieLens Dataset](#the-movielens-dataset)
  - [Getting the Data](#getting-the-data)
  - [Statistics of the Dataset](#statistics-of-the-dataset)
  - [Splitting the dataset](#splitting-the-dataset)
  - [Loading the data](#loading-the-data)
  - [Summary](#summary-2)
  - [Exercises](#exercises-2)
- [Matrix Factorization](#matrix-factorization)
  - [The Matrix Factorization Model](#the-matrix-factorization-model)
  - [Model Implementation](#model-implementation)
  - [Evaluation Measures](#evaluation-measures)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model)
  - [Summary](#summary-3)
  - [Exercises](#exercises-3)
- [AutoRec: Rating Prediction with Autoencoders](#autorec-rating-prediction-with-autoencoders)
  - [Model](#model)
  - [Implementing the Model](#implementing-the-model)
  - [Reimplementing the Evaluator](#reimplementing-the-evaluator)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model-2)
  - [Summary](#summary-4)
  - [Exercises](#exercises-4)
- [Personalized Ranking for Recommender Systems](#personalized-ranking-for-recommender-systems)
  - [Bayesian Personalized Ranking Loss and its Implementation](#bayesian-personalized-ranking-loss-and-its-implementation)
  - [Hinge Loss and its Implementation](#hinge-loss-and-its-implementation)
  - [Summary](#summary-5)
  - [Exercises](#exercises-5)
- [Neural Collaborative Filtering for Personalized Ranking](#neural-collaborative-filtering-for-personalized-ranking)
  - [The NeuMF model](#the-neumf-model)
  - [Model Implementation](#model-implementation-2)
  - [Customized Dataset with Negative Sampling](#customized-dataset-with-negative-sampling)
  - [Evaluation on a Chronological Holdout](#evaluation-on-a-chronological-holdout)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model-3)
  - [Summary](#summary-6)
  - [Exercises](#exercises-6)
- [Sequence-Aware Recommender Systems](#sequence-aware-recommender-systems)
  - [Model Architectures](#model-architectures)
  - [Model Implementation](#model-implementation-3)
  - [Sequential Dataset with Negative Sampling](#sequential-dataset-with-negative-sampling)
  - [Load the MovieLens 100K dataset](#load-the-movielens-100k-dataset)
  - [Train the Model](#train-the-model)
  - [Summary](#summary-7)
  - [Exercises](#exercises-7)
- [Feature-Rich Recommender Systems](#feature-rich-recommender-systems)
  - [An Online Advertising Dataset](#an-online-advertising-dataset)
  - [Dataset Wrapper](#dataset-wrapper)
  - [Summary](#summary-8)
  - [Exercises](#exercises-8)
- [Factorization Machines](#factorization-machines)
  - [2-Way Factorization Machines](#2-way-factorization-machines)
  - [An Efficient Optimization Criterion](#an-efficient-optimization-criterion)
  - [Model Implementation](#model-implementation-4)
  - [Load the Advertising Dataset](#load-the-advertising-dataset)
  - [Train the Model](#train-the-model-2)
  - [Summary](#summary-9)
  - [Exercises](#exercises-9)
- [Deep Factorization Machines](#deep-factorization-machines)
  - [Model Architectures](#model-architectures-2)
  - [Implementation of DeepFM](#implementation-of-deepfm)
  - [Training and Evaluating the Model](#training-and-evaluating-the-model-4)
  - [Summary](#summary-10)
  - [Exercises](#exercises-10)

**Shuai Zhang** (*Amazon*), **Aston Zhang** (*Amazon*), and **Yi Tay** (*Google*)

A catalog may contain millions of items, while any one user will inspect only a
small fraction of them. A recommender system uses the interactions that have
been observed---ratings, clicks, purchases, or viewing histories---to score or
rank the remaining candidates for that user. Unlike search, which begins with
an explicit query, recommendation must infer a useful ranking from partial and
selectively observed behavior.

This setting creates two recurring difficulties. First, an unobserved
user--item pair is not an observed dislike: the user may never have encountered
the item. Second, the evaluation protocol determines the question being asked.
A random interaction split measures a warm-start interpolation problem, whereas
a chronological split asks whether past behavior predicts a later choice.

The chapter develops three families of tasks. Rating models predict explicit
scores; ranking models learn from implicit interactions; and feature-rich
models predict events such as clicks from user, item, and contextual fields.
The progression from matrix factorization to AutoRec, NeuMF, Caser,
factorization machines, and DeepFM shows how the input data and objective---not
the presence of a neural network alone---determine what a model can learn.

The models can be compared by the evidence supplied to them and the question
used for evaluation:

| Model | Input | Training objective | Assumption about unobserved pairs | Evaluation used here |
|:--|:--|:--|:--|:--|
| MF | Explicit ratings | Masked squared error | Omitted from the loss | RMSE on a random warm-start holdout |
| AutoRec | Partially observed rating vectors | Masked reconstruction error | Omitted from the loss | RMSE on the same holdout |
| NeuMF | User, observed item, sampled item | BPR pairwise loss | Sampled unobserved items act as comparisons | Hit rate and AUC on a chronological holdout |
| Caser | Ordered recent items and user ID | BPR pairwise loss | Same sampling assumption as NeuMF | Next-item ranking after chronological holdout |
| FM | Categorical impression fields | Binary log loss | Every row is an observed impression with a click label | Held-out log loss |
| DeepFM | The same impression fields | Binary log loss | The same labeled-impression assumption as FM | Held-out log loss |

## Overview of Recommender Systems <a id="overview-of-recommender-systems" name="overview-of-recommender-systems"></a>

A recommender observes a sparse set of interactions between users and items and
uses them to rank items that have not yet been observed. Here an *item* may be a
movie, article, song, product, or advertisement. The system does not observe a
user's preferences directly; it sees only actions produced jointly by
preference, exposure, interface design, and circumstance.

User, item, and optional context information enter a scoring model. The scores
order a candidate set, and subsequent interactions become later observations.
This feedback loop distinguishes recommendation from an ordinary supervised
dataset whose examples are sampled independently of the model.

![A recommendation cycle. Observed user--item interactions and optional features determine scores for a candidate set. The highest-ranked items are displayed; subsequent interactions provide new, selectively observed data.](img/rec-intro.svg)

### Collaborative Filtering <a id="collaborative-filtering" name="collaborative-filtering"></a>

Collaborative filtering (CF) predicts from the pattern of interactions across users and items. The name arose in the Tapestry system (Goldberg et al., 1992), where people helped one another filter messages. In its modern statistical sense, no direct collaboration is required: two users inform one another's predictions because their observed interactions have a related pattern.

Memory-based methods compare users or items through their overlapping interactions (Sarwar et al., 2001). Their estimates are easy to inspect, but sparse overlap makes the similarities noisy. Model-based methods instead fit a parameterized score, such as the latent-factor model developed later in this chapter (Su & Khoshgoftaar, 2009). These categories describe how a method uses interaction data; they do not by themselves determine the training objective or evaluation protocol.

The available variables define a second, independent distinction:

| Input to the score | Common name | Information available for a new item |
|:--|:--|:--|
| User--item interactions only | Collaborative filtering | None until the item receives interactions |
| Item or user attributes | Content-based recommendation | Attributes may support a cold-start score |
| Interaction-time variables such as device, location, or time | Context-aware recommendation | A score can vary with the current setting |

### Explicit Feedback and Implicit Feedback <a id="explicit-feedback-and-implicit-feedback" name="explicit-feedback-and-implicit-feedback"></a>

*Explicit feedback* records a value that a user deliberately supplies, such as
a star rating or a like/dislike response. It provides a direct label for the
displayed item, but only for users and items that receive a response.

*Implicit feedback* records behavior such as an impression, click, purchase,
or completed view (Hu et al., 2008). Such events are plentiful,
but their interpretation depends on exposure and context. A view may reflect
interest, accidental playback, or limited alternatives; absence of a view may
mean that the item was never displayed. Consequently, implicit-feedback models
must state how they sample or weight unobserved pairs.

### Recommendation Tasks <a id="recommendation-tasks" name="recommendation-tasks"></a>

The target determines the task. *Rating prediction* estimates a recorded
explicit score. Top- $n$ recommendation ranks a candidate set from implicit
events. *Next-item recommendation* conditions that ranking on an ordered
history (Quadrana et al., 2018). *Click-through-rate
prediction* estimates the click probability of a displayed impression from
user, item, and contextual fields.

These tasks also differ in what identifiers are available at evaluation time.
Warm-start evaluation includes users and items seen during training. A
*cold-start* protocol withholds users, items, or both and therefore requires
attributes or another mechanism that can score unseen identifiers
(Schein et al., 2002).

### Summary <a id="summary" name="summary"></a>

* Recommendation ranks a candidate set from selectively observed interactions;
  search instead begins with an explicit query.
* Explicit ratings, implicit events, item attributes, and context provide
  different evidence and require different observation assumptions.
* Rating prediction, candidate ranking, next-item prediction, CTR prediction,
  and cold-start evaluation are distinct tasks rather than interchangeable
  measures of one model.

### Exercises <a id="exercises" name="exercises"></a>

1. A memory-based method scores the similarity of items $i$ and $j$ by the
   cosine of their rating vectors restricted to the users who rated both.
   Show that two items with a single common rater have similarity 1 whenever
   ratings are positive. Suppose item 1 has similarity 1 with item 2 through
   one common rater and similarity 0.8 with item 3 through 20 common raters.
   With the shrunk similarity $\frac{n}{n+\beta}s$, where $n$ is the number
   of common raters, find the values of $\beta$ for which item 3 ranks above
   item 2.
2. Construct two histories with the same interacted items but different order.
   Which chapter models assign them identical scores, and which can distinguish
   them?
3. Give an example in which an unobserved item is a false negative. How would
   uniform negative sampling change the expected training objective?
4. Design separate warm-start and item-cold-start splits. Which input fields
   are required to produce a score in each split?
5. A system has three items with appeal $a=(0.5, 0.4, 0.6)$: a displayed item
   is clicked with probability equal to its appeal. In each round it displays
   the two items with the most recorded clicks. Items 1 and 2 start with one
   click each and item 3 with none. Show that item 3 is never displayed and
   that its count stays zero, although it has the highest appeal. Now let the
   system show item 3 in the second slot with probability $\varepsilon$ in
   each round. Compute the expected number of rounds until item 3 is first
   displayed and until it is first clicked. Explain why a model evaluated
   offline on the logs of the first system cannot learn that item 3 is the
   best item.

[Discussions](https://d2l.discourse.group/t/398)

## The MovieLens Dataset <a id="the-movielens-dataset" name="the-movielens-dataset"></a>

There are a number of datasets that are available for recommendation research. Amongst them, the [MovieLens](https://movielens.org/) dataset is probably one of the more popular ones. MovieLens is a non-commercial web-based movie recommender system. It is created in 1997 and run by GroupLens, a research lab at the University of Minnesota, in order to gather movie rating data for research purposes.  MovieLens data has been critical for several research studies including personalized recommendation and social psychology.

### Getting the Data <a id="getting-the-data" name="getting-the-data"></a>

MovieLens 100K contains $100{,}000$ ratings on a one-to-five scale, contributed by 943 users for 1,682 movies (Herlocker et al., 1999). Every included user rated at least 20 movies, so the dataset cannot evaluate a truly new user. The archive also contains timestamps and limited demographic and genre fields; this chapter uses the ratings and timestamps in `u.data`. The [GroupLens documentation](http://files.grouplens.org/datasets/movielens/ml-100k-README.txt) describes the remaining files.

To begin with, let's import the packages required to run this section's experiments.

<a id="movielens-getting-the-data-1" name="movielens-getting-the-data-1"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="movielens-getting-the-data-3" name="movielens-getting-the-data-3"></a>

```python
import os
import pandas as pd
import random
```

Then, we download the MovieLens 100k dataset and load the interactions as `DataFrame`.

<a id="movielens-getting-the-data-2" name="movielens-getting-the-data-2"></a>

```python
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

### Statistics of the Dataset <a id="statistics-of-the-dataset" name="statistics-of-the-dataset"></a>

Inspecting a few records checks both the delimiter and the column order before downstream indexing turns identifiers into array positions.

<a id="movielens-statistics-of-the-dataset-1" name="movielens-statistics-of-the-dataset-1"></a>

```python
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

Each record contains a user identifier, item identifier, rating, and timestamp. Placing the observed ratings in an $m\times n$ user--item matrix leaves most entries missing: the observed fraction is $100{,}000/(943\cdot1{,}682)$, or about $6.3\\%$. Missing is not the numerical value zero, nor does it mean dislike. A separate observation mask is therefore required whenever the matrix is represented densely.

We then plot the distribution of the count of different ratings. As expected, it appears to be a normal distribution, with most ratings centered at 3-4.

<a id="movielens-statistics-of-the-dataset-2" name="movielens-statistics-of-the-dataset-2"></a>

```python
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

### Splitting the dataset <a id="splitting-the-dataset" name="splitting-the-dataset"></a>

The split defines the prediction problem. In `random` mode, each interaction is
assigned independently to training or test data, with 90% used for training by
default. The same users and items can therefore occur in both sets, and later
interactions may be used to predict earlier ones. This is a warm-start
interpolation protocol; it should not be interpreted as a prospective
recommendation test.

In `seq-aware` mode, each user's most recent interaction is held out and the
earlier interactions are ordered by time for training. This protocol asks
whether a history predicts a later event, although it still excludes cold-start
users and items. A production evaluation should also preserve a validation set
for model selection and reserve the test set for the final report. The compact
experiments below use a single holdout to keep the implementation short. They
therefore demonstrate the mechanics of the metrics but do not provide a clean
estimate after hyperparameter selection.

<a id="movielens-splitting-the-dataset" name="movielens-splitting-the-dataset"></a>

```python
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()]
        # O(N) set-membership filter instead of O(N^2) list-membership.
        test_set = set(test_data)
        train_data = [item for item in train_list if item not in test_set]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        # Seed for deterministic splits across frameworks; uses Python's
        # `random` for cross-framework portability (some frameworks' numpy
        # shim lacks `np.random.default_rng`).
        rng = random.Random(0)
        mask = [rng.random() < 1 - test_ratio for _ in range(len(data))]
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

The returned second split is named `test_data` for compatibility with the
chapter code. If its metrics guide architecture or hyperparameter choices, it
is functioning as validation data and a separate untouched test split is still
required for a final estimate.

### Loading the data <a id="loading-the-data" name="loading-the-data"></a>

After splitting, `load_data_ml100k` maps the one-based identifiers to zero-based array indices and returns aligned user, item, and rating lists. For explicit feedback it also constructs a dense rating matrix; for implicit feedback it records each user's observed item set. These representations retain the split chosen above and must not be recombined before evaluation.

<a id="movielens-loading-the-data-1" name="movielens-loading-the-data-1"></a>

```python
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = np.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

Afterwards, we put the above steps together and it will be used in the next section. The results are wrapped with `Dataset` and `DataLoader`. We keep the partial last batch so that no training samples are silently dropped from each epoch, and orders are shuffled.

The training `DataLoader` is created with `drop_last=False`.

<a id="movielens-loading-the-data-2" name="movielens-loading-the-data-2"></a>

```python
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = torch.utils.data.TensorDataset(
        torch.tensor(train_u), torch.tensor(train_i),
        torch.tensor(train_r).float())
    test_set = torch.utils.data.TensorDataset(
        torch.tensor(test_u), torch.tensor(test_i),
        torch.tensor(test_r).float())
    train_iter = torch.utils.data.DataLoader(
        train_set, shuffle=True, drop_last=False,
        batch_size=batch_size)
    test_iter = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

### Summary <a id="summary-2" name="summary-2"></a>

* MovieLens datasets are widely used for recommendation research. They are publicly available and free to use.
* We define functions to download and preprocess the MovieLens 100k dataset for further use in later sections.

### Exercises <a id="exercises-2" name="exercises-2"></a>

1. `load_data_ml100k` stores explicit ratings in a dense array with one entry
   per item--user pair. Compute its size in megabytes with 32-bit floats for
   MovieLens 100K, and for a dataset with 160,000 users, 60,000 items, and 25
   million ratings, roughly the scale of MovieLens 25M. Compare each with
   storing only the observed ratings as (user, item, rating) triples of 32-bit
   numbers. At which fraction of observed entries do the two representations
   need the same memory?
1. Compute the number of ratings of every user and of every item. Report the
   minimum, median, and maximum of each, and the fraction of all ratings that
   go to the 10% most-rated items. Which of the two distributions is more
   skewed, and what does that imply for a model that learns one parameter
   vector per item from its ratings alone?
1. Split the data with `split_data_ml100k` in `random` mode with the default
   `test_ratio=0.1`. Count the test ratings whose item has no rating in the
   training split, and the number of such items. Repeat the count for
   `seq-aware` mode, and explain why the two protocols hold out different
   kinds of items.
1. For each test rating of the `random` split, check whether the same user has
   a training rating with a later timestamp. Report the fraction of test
   ratings for which this holds, and verify that the fraction is zero in
   `seq-aware` mode. What can a model learn about a user in `random` mode that
   it could not know when making a prediction at the time of the test rating?
1. Before training any model, compute the test RMSE of three predictors in both
   split modes: the global mean $\mu$ of the training ratings; the training mean
   of each item, with $\mu$ for items without training ratings; and the
   additive baseline $\mu + b\_u + b\_i$, where $b\_i$ is the mean of the item's
   training residuals $r\_{ui}-\mu$ and $b\_u$ the mean of the user's residuals
   $r\_{ui}-\mu-b\_i$. Which protocol is harder, and by how much? These values
   are the reference that a learned rating model has to beat.

[Discussions](https://d2l.discourse.group/t/399)

## Matrix Factorization <a id="matrix-factorization" name="matrix-factorization"></a>

Matrix factorization represents each user and item by a low-dimensional vector
and predicts a rating from their inner product (Koren et al., 2009).
The method became prominent through the Netflix Prize, where factor models were
important components of the winning ensemble
(Toscher et al., 2009). Its lasting value is conceptual as well as
practical: a sparse interaction matrix can be modeled through two compact sets
of embeddings, with parameters shared across all observed ratings.

### The Matrix Factorization Model <a id="the-matrix-factorization-model" name="the-matrix-factorization-model"></a>

Let $\mathbf R\in\mathbb R^{m\times n}$ contain the explicit ratings of $m$
users for $n$ items. We approximate it by
$\hat{\mathbf R}=\mathbf P\mathbf Q^\top$, where
$\mathbf P\in\mathbb R^{m\times k}$ contains user embeddings and
$\mathbf Q\in\mathbb R^{n\times k}$ contains item embeddings, with $k\ll\min(m,n)$.

The row $\mathbf p\_u$ represents user $u$, and $\mathbf q\_i$ represents item
$i$. Their inner product is large when the two embeddings align. Individual
coordinates should not usually be read as fixed semantic attributes: rotating
both embedding spaces by the same orthogonal matrix leaves every prediction
unchanged. The model identifies a useful relative geometry, not a unique label
for each latent coordinate. The predicted matrix is

$$\hat{\mathbf{R}} = \mathbf{PQ}^\top$$

The plain inner product omits systematic offsets: some users give higher ratings
than others, and some items receive higher ratings across users. User and item
biases model these effects,

$$
\hat{\mathbf{R}}\_{ui} = \mathbf{p}\_u\mathbf{q}^\top\_i + b\_u + b\_i
$$

We fit the model only on the observed set $\mathcal K$ and regularize all learned parameters:

$$
\underset{\mathbf P,\mathbf Q,\mathbf b^{(u)},\mathbf b^{(i)}}{\mathrm{argmin}}
\sum\_{(u,i)\in\mathcal K}(R\_{ui}-\hat R\_{ui})^2
+\lambda\left(\\|\mathbf P\\|\_F^2+\\|\mathbf Q\\|\_F^2
+\\|\mathbf b^{(u)}\\|\_2^2+\\|\mathbf b^{(i)}\\|\_2^2\right).
$$

The loss does not treat missing entries as zero ratings. The coefficient
$\lambda$ penalizes embedding and bias magnitudes, and the parameters can be
fitted with stochastic gradient methods.

![Matrix factorization looks up a user embedding $\mathbf p\_u$ and an item embedding $\mathbf q\_i$. Their inner product, together with user and item biases, predicts $R\_{ui}$; the parameters share information across the sparse interaction matrix.](img/rec-mf.svg)

<a id="mf-the-matrix-factorization-model" name="mf-the-matrix-factorization-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Model Implementation <a id="model-implementation" name="model-implementation"></a>

First, we implement the matrix factorization model described above. The user and item latent factors can be created with the `nn.Embedding`. The number of rows of an embedding is the number of items/users and its width is the dimension of the latent factors $k$.  We can also use `nn.Embedding` to create the user/item biases by setting the width to one. In the `forward` function, user and item ids are used to look up the embeddings.

In PyTorch, the number of rows and the width are the `num_embeddings` and `embedding_dim` arguments.

<a id="mf-model-implementation" name="mf-model-implementation"></a>

```python
class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(dim=1) + b_u.squeeze() + b_i.squeeze()
        return outputs.flatten()
```

### Evaluation Measures <a id="evaluation-measures" name="evaluation-measures"></a>

We then implement the RMSE (root-mean-square error) measure, which is commonly used to measure the differences between rating scores predicted by the model and the actually observed ratings (ground truth) (Gunawardana & Shani, 2015). RMSE is defined as:

$$
\textrm{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|}\sum\_{(u, i) \in \mathcal{T}}(\mathbf{R}\_{ui} -\hat{\mathbf{R}}\_{ui})^2}
$$

where $\mathcal{T}$ is the set consisting of pairs of users and items that you want to evaluate on. $|\mathcal{T}|$ is the size of this set.

We accumulate the squared errors over the test set and take the square root.

<a id="mf-evaluation-measures" name="mf-evaluation-measures"></a>

```python
def evaluator(net, test_iter, devices):
    net.eval()
    sq_err_total, n = 0.0, 0
    with torch.no_grad():
        for users, items, ratings in test_iter:
            users, items, ratings = (users.to(devices[0]),
                                     items.to(devices[0]),
                                     ratings.to(devices[0]))
            preds = net(users, items)
            sq_err_total += ((preds - ratings) ** 2).sum().item()
            n += ratings.numel()
    return (sq_err_total / n) ** 0.5
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model" name="training-and-evaluating-the-model"></a>

In the training function, we adopt the $\ell\_2$ loss with weight decay. The weight decay mechanism has the same effect as the $\ell\_2$ regularization.

<a id="mf-training-and-evaluating-the-model-1" name="mf-training-and-evaluating-the-model-1"></a>

```python
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    net = net.to(devices[0])
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        net.train()
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            users, items, ratings = [v.to(devices[0]) for v in values]
            trainer.zero_grad()
            preds = net(users, items)
            ls = loss(preds, ratings)
            ls.backward()
            trainer.step()
            l += ls.item()
            metric.add(ls.item() * users.shape[0], users.shape[0],
                       users.shape[0])
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

Finally, let's put all things together and train the model. Here, we set the latent factor dimension to 30.

<a id="mf-training-and-evaluating-the-model-2" name="mf-training-and-evaluating-the-model-2"></a>

```python
devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
loss = nn.MSELoss()
trainer = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=1e-5)
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs=20,
                    devices=devices, evaluator=evaluator)
```

Below, we use the trained model to predict the rating that a user (ID 20) might give to an item (ID 30).

<a id="mf-training-and-evaluating-the-model-3" name="mf-training-and-evaluating-the-model-3"></a>

```python
scores = net(torch.tensor([20], device=devices[0]),
             torch.tensor([30], device=devices[0]))
scores
```

### Summary <a id="summary-3" name="summary-3"></a>

* The matrix factorization model is widely used in recommender systems.  It can be used to predict ratings that a user might give to an item.
* We can implement and train matrix factorization for recommender systems.

### Exercises <a id="exercises-3" name="exercises-3"></a>

1. `split_and_load_ml100k` defaults to `split_mode='seq-aware'`, so the test
   set above holds each user's most recent rating. Train `MF` with the same
   settings on `split_mode='random'` and report both test RMSEs. Explain the
   difference by what each test set asks the model to predict.
1. `MF` has no global offset, so its bias tables, initialized at zero, must
   absorb the mean rating of about 3.5. Add a learned global offset $\mu$, and
   write a second variant that keeps only $\mu + b\_u + b\_i$. Train both with
   the settings above and compare their test RMSEs with that of `MF` and with
   that of the constant prediction $\mu$ set to the training mean. How much of
   the improvement of `MF` over the constant comes from the biases?
1. In `train_recsys_rating`, the weight-decay setting of Adam adds
   $\lambda\boldsymbol\theta$ to the gradient of every parameter at every
   step, including the embedding rows of users who do not occur in the
   minibatch. Many SGD implementations instead minimize
   $\sum\_{(u,i)\in\mathcal K}\big[(R\_{ui}-\hat R\_{ui})^2
   +\lambda(\\|\mathbf p\_u\\|^2+\\|\mathbf q\_i\\|^2)\big]$. For a user with $n\_u$
   training ratings, count per epoch how often $\mathbf p\_u$ is pulled toward
   zero under each scheme and under the objective of the text, which penalizes
   $\\|\mathbf P\\|\_F^2$ once. Which scheme regularizes frequent users more
   strongly than rare ones?
1. Train `MF` with $k \in \\{1, 5, 30, 100\\}$ and weight decay
   $\in \\{0, 10^{-5}, 10^{-3}\\}$, and tabulate the final training loss and the
   test RMSE. The model has $(m+n)(k+1)$ parameters: at which $k$ does it
   have more parameters than training ratings? Does the test RMSE start to
   rise at the same $k$ for every weight decay?
1. Show that replacing $\mathbf P$ by $\mathbf P\mathbf A$ and $\mathbf Q$ by
   $\mathbf Q\mathbf A^{-\top}$ leaves every prediction unchanged for any
   invertible $\mathbf A$, and that the regularizer
   $\\|\mathbf P\\|\_F^2+\\|\mathbf Q\\|\_F^2$ is unchanged only for orthogonal
   $\mathbf A$. Then prove that
   $\min\\{\tfrac12(\\|\mathbf P\\|\_F^2+\\|\mathbf Q\\|\_F^2) :
   \mathbf P\mathbf Q^\top=\mathbf X\\}=\\|\mathbf X\\|\_\ast$, the sum of the
   singular values of $\mathbf X$ ([Section 33.5](30_chapter_mdl-linear-algebra-05-spectra-in-practice.md#sec_mdl-svd-low-rank)). For the
   upper bound, split the singular values evenly between the factors of the
   SVD $\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\top$. For the lower
   bound, write $\\|\mathbf X\\|\_\ast=\mathrm{tr}(\mathbf U^\top\mathbf X
   \mathbf V)$ and apply the Cauchy--Schwarz inequality to
   $\langle\mathbf U^\top\mathbf P,\mathbf V^\top\mathbf Q\rangle\_F$. What
   does this say about the rank of the matrices that the regularized objective
   prefers?

[Discussions](https://d2l.discourse.group/t/400)

## AutoRec: Rating Prediction with Autoencoders <a id="autorec-rating-prediction-with-autoencoders" name="autorec-rating-prediction-with-autoencoders"></a>

Matrix factorization assigns each user and item a vector and scores their
interaction with a bilinear function. AutoRec replaces that score with a
nonlinear reconstruction map (Sedhain et al., 2015). Its input is
a partially observed row or column of the rating matrix, and its output predicts
ratings for the same user or item. The observation mask, rather than the filler
value used for missing entries, determines which reconstruction errors enter the
loss.

Like an ordinary autoencoder, AutoRec contains an encoder, a hidden
representation, and a decoder. Its distinctive feature is the data it
reconstructs: a sparse vector of ratings rather than a fully observed example.
The hidden representation and decoder are learned jointly from errors on the
observed output coordinates; predictions at unobserved coordinates supply the
recommendations.

An item-based AutoRec reconstructs one item column across users. A user-based
variant applies the same construction to user rows. We develop the item-based
version.

### Model <a id="model" name="model"></a>

Let $\mathbf R\in\mathbb R^{m\times n}$ contain ratings from $m$ users for
$n$ items, and let $M\_{ui}=1$ when $R\_{ui}$ is observed and $0$ otherwise.
For item $i$, the network input is the filled vector
$\mathbf x\_i=\mathbf M\_{\asti}\odot\mathbf R\_{\asti}\in\mathbb R^m$. Zero is only a
computational filler; $\mathbf M$ determines which entries are missing. With a
hidden width $h$, item-based AutoRec computes

$$
h\_\theta(\mathbf x\_i)
=f\\!\left(\mathbf Wg(\mathbf V\mathbf x\_i+\boldsymbol\mu)+\mathbf b\right),
$$

where $\mathbf V\in\mathbb R^{h\times m}$,
$\boldsymbol\mu\in\mathbb R^h$, $\mathbf W\in\mathbb R^{m\times h}$, and
$\mathbf b\in\mathbb R^m$. The output contains one reconstructed rating per
user.

The observation mask is applied to the output error:

$$
\underset{\theta}{\mathrm{minimize}}\quad
\sum\_{i=1}^n\sum\_{u=1}^m
M\_{ui}\big(R\_{ui}-h\_\theta(\mathbf x\_i)\_u\big)^2
+\lambda\big(\\|\mathbf W\\|\_F^2+\\|\mathbf V\\|\_F^2\big).
$$

Masking removes loss terms for unobserved *outputs*. It does not restrict an
update to a subset of parameters: every encoder or decoder parameter that
influences an observed reconstruction may receive a gradient.

<a id="autorec-model" name="autorec-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

### Implementing the Model <a id="implementing-the-model" name="implementing-the-model"></a>

The implementation uses a sigmoid encoder, a linear decoder, and dropout on the
hidden representation. During training, multiplying the predictions by the
binary observation mask makes the squared loss equivalent to the elementwise
objective above. During evaluation, the unmasked output is needed because its
unobserved coordinates are the predictions of interest. This code assumes all
recorded ratings are positive, so `sign(input)` is the binary mask.

<a id="autorec-implementing-the-model" name="autorec-implementing-the-model"></a>

```python
class AutoRec(nn.Module):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super().__init__()
        self.encoder = nn.Linear(num_users, num_hidden)
        self.decoder = nn.Linear(num_hidden, num_users)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(torch.sigmoid(self.encoder(input)))
        pred = self.decoder(hidden)
        if self.training:  # Mask unobserved output errors
            return pred * torch.sign(input)
        else:
            return pred
```

### Reimplementing the Evaluator <a id="reimplementing-the-evaluator" name="reimplementing-the-evaluator"></a>

Since the input and output have been changed, we need to reimplement the evaluation function, while we still use RMSE as the accuracy measure.

<a id="autorec-reimplementing-the-evaluator" name="autorec-reimplementing-the-evaluator"></a>

```python
def evaluator(network, inter_matrix, test_data, devices):
    network.eval()
    scores = []
    with torch.no_grad():
        for values in inter_matrix:
            values = values.to(devices[0])
            scores.append(network(values).cpu().numpy())
    recons = np.concatenate(scores, axis=0)
    # Calculate the test RMSE
    rmse = np.sqrt(
        np.sum(np.square(test_data - np.sign(test_data) * recons))
        / np.sum(np.sign(test_data)))
    return float(rmse)
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model-2" name="training-and-evaluating-the-model-2"></a>

We train AutoRec on the MovieLens split defined earlier and report RMSE over held-out observed ratings. In this run its RMSE can be compared with the matrix-factorization run only as a local result: the architectures, tuning budgets, and random variation have not been controlled well enough to attribute the difference to nonlinearity alone.

<a id="autorec-training-and-evaluating-the-model" name="autorec-training-and-evaluating-the-model"></a>

```python
devices = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_inter_mat_t = torch.tensor(train_inter_mat, dtype=torch.float32)
test_inter_mat_np = np.array(test_inter_mat)
train_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=True,
                                         drop_last=True, batch_size=256,
                                         num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=False,
                                        batch_size=1024,
                                        num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
nn.init.normal_(net.encoder.weight, std=0.01)
nn.init.normal_(net.decoder.weight, std=0.01)
net = net.to(devices[0])
lr, num_epochs, wd = 0.002, 25, 1e-5
loss = nn.MSELoss(reduction='sum')
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
timer = d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                        legend=['train loss', 'test RMSE'])
for epoch in range(num_epochs):
    net.train()
    total_loss, n = 0., 0
    for i, values in enumerate(train_iter):
        timer.start()
        values = values.to(devices[0])
        optimizer.zero_grad()
        preds = net(values)
        # The model already zeros out predictions where the input rating is
        # 0 (unobserved). Comparing against `values` directly therefore
        # gives a loss that only penalizes observed entries, matching the
        # masked-loss formulation used in the MXNet branch.
        l = loss(preds, values)
        l.backward()
        optimizer.step()
        total_loss += l.item()
        n += values.shape[0]
        timer.stop()
    test_rmse = evaluator(net, test_iter, test_inter_mat_np, devices)
    train_l = total_loss / n
    animator.add(epoch + 1, (train_l, test_rmse))
print(f'train loss {total_loss / n:.3f}, test RMSE {test_rmse:.3f}')
```

### Summary <a id="summary-4" name="summary-4"></a>

* AutoRec learns a nonlinear map from a partially observed rating vector to its
  reconstruction; an observation mask restricts the training error to known
  ratings.
* On the MovieLens split and hyperparameters used here, AutoRec obtains a lower
  test RMSE than the matrix-factorization run. This local comparison is not a
  general ranking of the two model classes.

### Exercises <a id="exercises-4" name="exercises-4"></a>

1. Show that the item-based AutoRec of this section predicts the same vector
   $f(\mathbf W g(\boldsymbol\mu)+\mathbf b)$ for every item without training
   ratings, so each user gives all such items the same score. Compare with
   what `MF` predicts for an item that never occurs in training. Which input
   would a model need to give new items distinct scores?
1. The evaluator reconstructs each item from its *training* column and
   compares the reconstruction with the test ratings. Predict what happens to
   the test RMSE if the network is fed the columns of `test_inter_mat`
   instead, then compute it with the trained `net`. Why does that number not
   measure prediction?
1. AutoRec is trained on `split_data_ml100k` with its default
   `split_mode='random'`, while the matrix-factorization experiment uses
   `split_and_load_ml100k`, whose default is `'seq-aware'`. Train `MF` on the
   random split used here and AutoRec on the `seq-aware` split, and tabulate
   the four test RMSEs. Does the comparison in the summary hold on a shared
   split?
1. Train AutoRec with hidden width $h\in\\{50, 200, 500, 1000\\}$ and dropout
   rates $0.05$ and $0.5$, and tabulate the test RMSE. Compare the number of
   parameters at each width with the number of training ratings. Which
   setting overfits, and does the larger dropout rate change the best width?
1. Implement user-based AutoRec by transposing the rating matrix, so that each
   input is a user's row of length $n$. Compare the number of parameters, the
   number of input vectors per epoch, and the mean number of observed entries
   per input vector with those of the item-based model, and report its test
   RMSE on the same split.

[Discussions](https://d2l.discourse.group/t/401)

## Personalized Ranking for Recommender Systems <a id="personalized-ranking-for-recommender-systems" name="personalized-ranking-for-recommender-systems"></a>

Explicit-rating models learn only from user--item pairs with recorded scores.
Implicit-feedback data pose a different problem. An observed click or purchase
is evidence of interaction, but an unobserved pair may represent dislike, lack
of exposure, or a future interaction. It is therefore safer to call such pairs
*unobserved items*, not negative examples. A training procedure that samples
them as negatives is making an explicit modeling assumption.

Ranking objectives differ in the unit they compare. A **pointwise** objective
fits one user--item score or label at a time. A **pairwise** objective asks that,
for a given user, an observed item receive a higher score than a sampled
unobserved item. A **listwise** objective operates on a candidate list and may
approximate a ranking metric such as normalized discounted cumulative gain
(NDCG). Pairwise objectives align directly with local ordering constraints and
are cheaper than most listwise alternatives, but they do not by themselves
identify which unobserved items are genuine negatives. This section develops
the Bayesian personalized ranking (BPR) and hinge objectives.

### Bayesian Personalized Ranking Loss and its Implementation <a id="bayesian-personalized-ranking-loss-and-its-implementation" name="bayesian-personalized-ranking-loss-and-its-implementation"></a>

Bayesian personalized ranking (BPR)
(Rendle et al., 2009) derives a pairwise objective from a
maximum-a-posteriori model. A training triple $(u,i,j)$ asserts that user $u$
prefers observed item $i$ to sampled unobserved item $j$.

Let $D$ denote the collection of such triples. The posterior factorizes into a
pairwise likelihood and a parameter prior,

$$
p(\Theta \mid \gt \_u )  \propto  p(\gt \_u \mid \Theta) p(\Theta)
$$

Here $\Theta$ contains the recommender parameters and $\gt \_u$ denotes the latent
ordering for user $u$. With a logistic likelihood for each observed ordering
constraint, the log posterior is

$$
\begin{aligned}
\textrm{BPR-OPT} : &= \ln p(\Theta \mid \gt \_u) \\
         & \propto \ln p(\gt \_u \mid \Theta) p(\Theta) \\
         &= \ln \prod\_{(u, i, j) \in D} \sigma(\hat{y}\_{ui} - \hat{y}\_{uj}) p(\Theta) \\
         &= \sum\_{(u, i, j) \in D} \ln \sigma(\hat{y}\_{ui} - \hat{y}\_{uj}) + \ln p(\Theta) \\
         &= \sum\_{(u, i, j) \in D} \ln \sigma(\hat{y}\_{ui} - \hat{y}\_{uj}) - \lambda\_\Theta \\|\Theta \\|^2
\end{aligned}
$$

Here $I\_u^+$ is the set of observed positive items, $I$ is the item catalog,
and $j$ is sampled from $I\setminus I\_u^+$. The scores $\hat y\_{ui}$ and
$\hat y\_{uj}$ come from any differentiable recommender. We use a zero-mean
isotropic Gaussian prior with precision $2\lambda\_\Theta$, equivalently
$p(\Theta)\propto\exp(-\lambda\_\Theta\\|\Theta\\|^2)$. If
$\lambda\_\Theta$ instead denoted the prior variance, the regularization
coefficient would be its inverse, up to a factor of $1/2$.

![BPR compares an observed item $i$ with a sampled unobserved item $j$ for the same user $u$. The score difference $\hat y\_{ui}-\hat y\_{uj}$ enters a logistic pairwise loss; the comparison is a sampling assumption, not an observed dislike of $j$.](img/rec-ranking.svg)

We will subclass `nn.Module` and implement the BPR loss in its `forward` method.

<a id="ranking-bayesian-personalized-ranking-loss-and-its-implementation-1" name="ranking-bayesian-personalized-ranking-loss-and-its-implementation-1"></a>

```python
import torch
from torch import nn
```

The implementation of BPR loss is as follows.

<a id="ranking-bayesian-personalized-ranking-loss-and-its-implementation-2" name="ranking-bayesian-personalized-ranking-loss-and-its-implementation-2"></a>

```python
#@save
class BPRLoss(nn.Module):
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, positive, negative):
        distances = positive - negative
        loss = -torch.sum(torch.log(torch.sigmoid(distances)), dim=0,
                          keepdim=True)
        return loss
```

### Hinge Loss and its Implementation <a id="hinge-loss-and-its-implementation" name="hinge-loss-and-its-implementation"></a>

The Hinge loss for ranking has a different form from the standard hinge loss that is often used in classifiers such as SVMs.  The loss used for ranking in recommender systems has the following form.

$$
 \sum\_{(u, i, j) \in D} \max( m - \hat{y}\_{ui} + \hat{y}\_{uj}, 0)
$$

where $m\gt 0$ is the required score margin. For each sampled triple, the loss is
zero once the observed item's score exceeds the sampled unobserved item's score
by at least $m$. As with BPR, this is a constraint induced by the sampling
procedure, not evidence that the unobserved item is disliked.

<a id="ranking-hinge-loss-and-its-implementation" name="ranking-hinge-loss-and-its-implementation"></a>

```python
#@save
class HingeLossbRec(nn.Module):
    def __init__(self):
        super(HingeLossbRec, self).__init__()

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        loss = torch.sum(torch.clamp(-distances + margin, min=0))
        return loss
```

Both losses express the same ordering goal, but they have different gradients.
BPR is smooth and continues to reward larger score gaps; the hinge loss has a
fixed margin and zero gradient once that margin is satisfied.

### Summary <a id="summary-5" name="summary-5"></a>

- Pointwise, pairwise, and listwise objectives compare different units: one
  item, an ordered pair, or a candidate list.
- BPR and hinge losses encode pairwise order constraints with different gradient
  behavior. Neither turns an unobserved item into a verified negative.

### Exercises <a id="exercises-5" name="exercises-5"></a>

1. Differentiate the BPR and hinge losses with respect to the score difference
   $d=\hat y\_{ui}-\hat y\_{uj}$. Compare their gradients as $d\to-\infty$, at
   $d=0$, and after the hinge margin is satisfied.
2. `BPRLoss` takes the logarithm of a sigmoid. Evaluate the loss and its
   gradient with respect to $d$ in 32-bit floats for
   $d\in\\{-10, -50, -90, -100, -120\\}$, and find where each stops being
   finite or correct. Rewrite the loss with the identity
   $-\ln\sigma(d)=\ln(1+e^{-d})$, evaluated stably as the softplus of $-d$,
   and check that the two versions agree for moderate $d$.
3. For one user, let $I^+$ be the observed items and $I^-$ the unobserved
   ones, and define the AUC as the fraction of pairs
   $(i,j)\in I^+\times I^-$ with $\hat y\_{ui}\gt \hat y\_{uj}$. Show that
   $\mathbf 1\\{d\le 0\\}\le-\log\_2\sigma(d)$ for every $d$. Conclude that the
   BPR loss summed over all such pairs and divided by $|I^+|\\,|I^-|\ln 2$ is
   an upper bound on $1-\textrm{AUC}$. For which score differences is the
   bound tight?
4. Suppose unobserved items are sampled uniformly or in proportion to item
   popularity. Write the expectation optimized by each proposal. Which proposal
   is more likely to sample an exposed but skipped item, and which requires
   importance weights to estimate the uniform-item objective?
5. Construct a user history in which a held-out positive is sampled as a
   training negative. Explain how this label contradiction affects BPR and how
   a strict train/validation/test protocol can avoid consulting test identities
   during model fitting.

[Discussions](https://d2l.discourse.group/t/402)

## Neural Collaborative Filtering for Personalized Ranking <a id="neural-collaborative-filtering-for-personalized-ranking" name="neural-collaborative-filtering-for-personalized-ranking"></a>

Clicks, purchases, and viewing events are easier to record than explicit ratings, but they pose a different statistical problem. An observed event is evidence of interest; an unobserved event may instead reflect a lack of exposure. We therefore seek a score that ranks plausible items for each user, and train it against sampled unobserved items. Neural matrix factorization (NeuMF) (He et al., 2017) constructs this score from two complementary feature maps: an elementwise interaction, closely related to matrix factorization, and a multilayer network applied to the user and item embeddings.

### The NeuMF model <a id="the-neumf-model" name="the-neumf-model"></a>

The generalized matrix factorization (GMF) branch associates user $u$ and item $i$ with vectors $\mathbf{p}\_u,\mathbf{q}\_i\in\mathbb{R}^k$ and forms

$$
\begin{aligned}
\mathbf{x}\_{\mathrm{GMF}} = \mathbf{p}\_u \odot \mathbf{q}\_i,
\end{aligned}
$$

where $\odot$ denotes elementwise multiplication. Unlike the dot product $\mathbf{p}\_u^\top\mathbf{q}\_i$, this operation retains all $k$ coordinatewise products for the final prediction layer.

The multilayer perceptron (MLP) branch uses separate embeddings $\mathbf{U}\_u$ and $\mathbf{V}\_i$. Starting from their concatenation, it computes

$$
\begin{aligned}
\mathbf{z}^{(1)} &= [\mathbf{U}\_u;\mathbf{V}\_i], \\
\mathbf{z}^{(\ell)} &= \alpha\_\ell\\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=2,\ldots,L,
\end{aligned}
$$

where $[\cdot;\cdot]$ denotes concatenation and $\alpha\_\ell$ is the activation at layer $\ell$. Separate embeddings allow the two branches to represent users and items in coordinate systems suited to their respective computations.

NeuMF concatenates the two feature vectors and applies a learned linear
readout. Because BPR depends only on score differences, the implementation
returns the raw score

$$
s\_{ui} = \mathbf{h}^\top[\mathbf{x}\_{\mathrm{GMF}};\mathbf{z}^{(L)}].
$$

A sigmoid may convert this logit to a pointwise probability in a separately
calibrated model, but it should not be inserted before the BPR score
difference.

![NeuMF combines a GMF branch, which preserves coordinatewise products, with an MLP branch, which transforms concatenated user and item embeddings. A linear readout maps the combined features to an implicit-feedback score.](img/rec-neumf.svg)

<a id="neumf-the-neumf-model" name="neumf-the-neumf-model"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="neumf-the-neumf-model-1" name="neumf-the-neumf-model-1"></a>

```python
import random
```

### Model Implementation <a id="model-implementation-2" name="model-implementation-2"></a>
The following code implements the NeuMF model. It consists of a generalized matrix factorization model and an MLP with different user and item embedding vectors. The structure of the MLP is controlled with the parameter `nums_hiddens`. ReLU is used as the default activation function.

<a id="neumf-model-implementation" name="neumf-model-implementation"></a>

```python
class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        mlp_layers = []
        input_size = num_factors * 2
        for num_hiddens in nums_hiddens:
            mlp_layers.append(nn.Linear(input_size, num_hiddens))
            mlp_layers.append(nn.ReLU())
            input_size = num_hiddens
        self.mlp = nn.Sequential(*mlp_layers)
        # Output raw logits; BPRLoss applies sigmoid internally, so adding
        # a sigmoid here would compose with it and squash gradients.
        self.prediction_layer = nn.Linear(num_factors + nums_hiddens[-1], 1,
                                          bias=False)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=1))
        con_res = torch.cat([gmf, mlp], dim=1)
        return self.prediction_layer(con_res)
```

### Customized Dataset with Negative Sampling <a id="customized-dataset-with-negative-sampling" name="customized-dataset-with-negative-sampling"></a>

For pairwise ranking, the sampling distribution is part of the objective. The
following dataset samples uniformly from the complement of each user's observed
training items. Samples are redrawn on every access, so repeated epochs compare
an observed item with different unobserved items.

This compact experiment also removes the held-out positive from the sampling
pool. That avoids assigning opposite labels to the same item, but it consults
the identity of the evaluation event during training. A strict final test would
instead tune this choice on validation users or define a proposal without using
test labels, then reserve test identities until evaluation.

<a id="neumf-customized-dataset-with-negative-sampling" name="neumf-customized-dataset-with-negative-sampling"></a>

```python
class PRDataset(torch.utils.data.Dataset):
    def __init__(self, users, items, candidates, num_items, test_items=None):
        self.users = users
        self.items = items
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This avoids a contradictory sampled label but uses evaluation identity;
        # see the protocol limitation in the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        neg_items = self.neg_pool[int(self.users[idx])]
        indices = random.randint(0, len(neg_items) - 1)
        return self.users[idx], self.items[idx], neg_items[indices]
```

### Evaluation on a Chronological Holdout <a id="evaluation-on-a-chronological-holdout" name="evaluation-on-a-chronological-holdout"></a>

For each user $u$, the final observed item $g\_u$ is held out and ranked within an evaluation candidate set $C\_u$ that contains $g\_u$ and items not observed in the training history. The candidate set is part of the protocol: ranking against every item and ranking against a sampled subset generally produce different values. The hit rate at cutoff $\ell$ is

$$
\mathrm{Hit}@\ell = \frac{1}{|\mathcal{U}|}\sum\_{u\in\mathcal{U}}\mathbf{1}\\{\mathrm{rank}\_u(g\_u)\leq\ell\\}.
$$

It records whether the held-out item appears among the first $\ell$ candidates, then averages over users. The corresponding per-user AUC is the fraction of other candidates scored below the held-out item:

$$
\mathrm{AUC}=\frac{1}{|\mathcal{U}|}\sum\_{u\in\mathcal{U}}\frac{1}{|C\_u|-1}\sum\_{j\in C\_u\setminus\\{g\_u\\}}\mathbf{1}\\{\hat y\_{u g\_u}\gt \hat y\_{uj}\\}.
$$

The formula assigns no credit to ties; a protocol that awards half credit must say so explicitly. Hit rate and AUC answer different questions, and neither corrects for the fact that a held-out click reflects both exposure and preference.

The following function calculates the hit counts and AUC for each user.

<a id="neumf-evaluator-1" name="neumf-evaluator-1"></a>

```python
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc
```

Then, the overall Hit rate and AUC are calculated as follows. Note that `evaluate_ranking` rebuilds and `sorted`-ranks each user's candidate scores in a per-user Python loop for clarity; the efficient form would score all users in a batch and select the top items with a single top-k call.

<a id="neumf-evaluator-2" name="neumf-evaluator-2"></a>

```python
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])
    for u in range(num_users):
        neg_items = list(all_items - set(candidates[int(u)]))
        user_ids, item_ids, scores = [], [], []
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        x = [torch.tensor(user_ids)]
        if seq is not None:
            x.append(seq[user_ids, :])
        x.extend([torch.tensor(item_ids)])
        test_data_iter = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(*x), shuffle=False,
            batch_size=1024)
        for values in test_data_iter:
            values = [v.to(devices[0]) for v in values]
            # `net` returns a 1-D tensor of logits per batch; ravel
            # ensures we always extend with scalars regardless of whether
            # the model emits shape (B,) or (B, 1).
            scores.extend(net(*values).detach().cpu().numpy().ravel().tolist())
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return sum(hit_rate) / len(hit_rate), sum(auc) / len(auc)
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model-3" name="training-and-evaluating-the-model-3"></a>

The training function is defined below. We train the model in the pairwise manner.

<a id="neumf-training-and-evaluating-the-model-1" name="neumf-training-and-evaluating-the-model-1"></a>

```python
#@save
def train_ranking(net, train_iter, test_iter, loss, optimizer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, values in enumerate(train_iter):
            input_data = [v.to(devices[0]) for v in values]
            p_pos = net(*input_data[:-1])
            p_neg = net(*input_data[:-2], input_data[-1])
            ls = loss(p_pos, p_neg)
            optimizer.zero_grad()
            ls.backward()
            optimizer.step()
            # Per-batch loss only; accumulating across batches inside `l`
            # turned the printed train-loss into a quadratic sum.
            metric.add(ls.item(), values[0].shape[0], values[0].numel())
            timer.stop()
        with torch.no_grad():
            if (epoch + 1) % eval_step == 0:
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

Now, we can load the MovieLens 100k dataset and train the model. Since there are only ratings in the MovieLens dataset, with some losses of accuracy, we binarize these ratings to zeros and ones. If a user rated an item, we consider the implicit feedback as one, otherwise as zero. The action of rating an item can be treated as a form of providing implicit feedback.  Here, we split the dataset in the `seq-aware` mode where users' latest interacted items are left out for test.

<a id="neumf-training-and-evaluating-the-model-2" name="neumf-training-and-evaluating-the-model-2"></a>

```python
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_iter = torch.utils.data.DataLoader(
    PRDataset(users_train, items_train, candidates, num_items,
              test_items=test_iter), batch_size,
    True, num_workers=d2l.get_dataloader_workers())
```

We then create and initialize the model. We use a three-layer MLP with constant hidden size 10.

<a id="neumf-training-and-evaluating-the-model-3" name="neumf-training-and-evaluating-the-model-3"></a>

```python
devices = d2l.try_all_gpus()
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
def init_weights(m):
    if type(m) == nn.Linear or type(m) == nn.Embedding:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)
net = net.to(devices[0])
```

The following code trains the model.

<a id="neumf-training-and-evaluating-the-model-4" name="neumf-training-and-evaluating-the-model-4"></a>

```python
lr, num_epochs, wd = 0.01, 10, 1e-5
loss = d2l.BPRLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_ranking(net, train_iter, test_iter, loss, optimizer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates)
```

### Summary <a id="summary-6" name="summary-6"></a>

* NeuMF combines coordinatewise latent-factor interactions with nonlinear features computed from concatenated user and item embeddings.
* The two branches use separate embeddings and are joined only at the prediction layer.

### Exercises <a id="exercises-6" name="exercises-6"></a>

1. Score every candidate item by its number of training interactions, with
   the same scores for every user, and evaluate this popularity ranking with
   `evaluate_ranking` by wrapping it in a module whose forward pass ignores
   the user. Report its hit rate and AUC next to those of NeuMF. How much of
   NeuMF's AUC above 0.5 does popularity alone account for?
1. Show that the GMF branch alone, with readout $\mathbf h$, computes
   $\mathbf p\_u^\top\mathrm{diag}(\mathbf h)\\,\mathbf q\_i$ and therefore
   represents exactly the scores of a dot-product model with $k$ factors.
   Then show that if the MLP branch has no activation functions, its
   contribution to the score has the form $f(u)+g(i)$, and that $f(u)$
   cancels from every score difference that BPR uses. What does the MLP
   branch need in order to model an interaction between user and item?
1. Train NeuMF with `HingeLossbRec` in place of `BPRLoss`, keeping the other
   settings, and report the hit rate and AUC. At the end of training, measure
   the fraction of training triples whose hinge loss is zero, and explain
   what that fraction means for the gradient the remaining epochs receive.
1. Train the GMF branch alone, the MLP branch alone, and NeuMF with
   `num_factors=10` and the optimizer settings above, and report the hit rate
   and AUC of each. Count the parameters of each model. Which part of NeuMF
   holds most of its parameters, and does the ablation suggest that the MLP
   branch adds accuracy?
1. `evaluate_ranking` ranks the held-out item against all unobserved items.
   The evaluation of (He et al., 2017) instead ranks it against
   100 sampled unobserved items. Implement the sampled protocol and report
   the hit rate at cutoff 10 under both protocols for NeuMF and for the
   popularity ranking of the first problem. Does the ordering of the two
   models change? Explain why a metric computed on sampled candidates need not
   preserve the ordering of the same metric on the full candidate set.

[Discussions](https://d2l.discourse.group/t/403)

## Sequence-Aware Recommender Systems <a id="sequence-aware-recommender-systems" name="sequence-aware-recommender-systems"></a>

The interaction matrix records which events occurred but discards their order. That omission matters when recent actions reveal a short-lived intent: a reader comparing cameras may want a memory card next, even if their long-run history concerns books. A sequence-aware recommender instead conditions on an ordered, often timestamped, interaction history (Quadrana et al., 2018).

Caser (Tang & Wang, 2018) represents the last $L$ items as a matrix and applies two kinds of convolution. Horizontal filters detect local patterns spanning several consecutive items; vertical filters combine the same embedding coordinate across the entire window. The resulting short-term representation is joined with a user embedding that represents longer-term preference.

### Model Architectures <a id="model-architectures" name="model-architectures"></a>

Let $S^u=(S\_1^u,\ldots,S\_{|S^u|}^u)$ be user $u$'s interactions in chronological order. To score the item at time $t$, Caser embeds the preceding $L$ items as the rows of

$$
\mathbf{E}^{(u, t)} = \begin{bmatrix} \mathbf{q}\_{S\_{t-L}^u} \\\\ \vdots \\\\ \mathbf{q}\_{S\_{t-2}^u} \\\\ \mathbf{q}\_{S\_{t-1}^u} \end{bmatrix},
$$

where $\mathbf{Q}\in\mathbb{R}^{n\times k}$ is the item-embedding matrix and $\mathbf{q}\_i$ is its $i$​th row. Thus $\mathbf{E}^{(u,t)}\in\mathbb{R}^{L\times k}$ has time along its rows and embedding coordinates along its columns. The image analogy is useful only for specifying the filter shapes; neither axis is spatial.

For horizontal filter $j$, choose a height $h\_j\in\\{1,\ldots,L\\}$ and weights $\mathbf{F}^j\in\mathbb{R}^{h\_j\times k}$. The filter scores each consecutive block of $h\_j$ items, and max pooling retains its strongest response:

$$
\begin{aligned}
c\_{j,s} &= \rho\\!\left(\langle\mathbf{F}^j,\mathbf{E}^{(u,t)}\_{s:s+h\_j-1,:}\rangle+a\_j\right),\\
o\_j &= \max\_s c\_{j,s}, \qquad j=1,\ldots,d,
\end{aligned}
$$

Here $\rho$ is an activation function and $\langle\cdot,\cdot\rangle$ is the Frobenius inner product. The $d$ pooled responses form $\mathbf{o}\in\mathbb{R}^d$. A vertical filter $\mathbf{G}^j\in\mathbb{R}^{L\times1}$ instead combines all $L$ time steps separately for each embedding coordinate. Concatenating the outputs of $d'$ such filters gives

$$
\mathbf{o}'=[\rho((\mathbf{E}^{(u,t)})^\top\mathbf{G}^1+a'\_1);\ldots;\rho((\mathbf{E}^{(u,t)})^\top\mathbf{G}^{d'}+a'\_{d'})]\in\mathbb{R}^{kd'}.
$$

The two branches are concatenated and mapped to a $k$-dimensional representation:

$$
\mathbf{z} = \phi(\mathbf{W}[\mathbf{o};\mathbf{o}'] + \mathbf{b}),
$$

where $\mathbf{W}\in\mathbb{R}^{k\times(d+kd')}$ and $\mathbf{b}\in\mathbb{R}^k$. The vector $\mathbf{z}\in\mathbb{R}^k$ summarizes the recent window.

To retain information beyond the recent window, the final score also includes a user embedding $\mathbf{p}\_u\in\mathbb{R}^k$:

$$
\hat{y}\_{uit} = \mathbf{v}\_i^\top[\mathbf{z};\mathbf{p}\_u] + b'\_i.
$$

Here $\mathbf{v}\_i\in\mathbb{R}^{2k}$ and $b'\_i$ are item-specific output parameters. The score can be trained with the BPR loss or a pairwise hinge loss; in either case, the negative items are sampled training comparisons rather than observed dislikes.

![Caser embeds the last $L$ interactions as a matrix. Horizontal filters detect patterns across consecutive items, vertical filters aggregate an embedding coordinate across the window, and a user embedding supplies longer-term information to the item score.](img/rec-caser.svg)

We first import the required libraries.

<a id="seqrec-model-architectures" name="seqrec-model-architectures"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="seqrec-model-architectures-1" name="seqrec-model-architectures-1"></a>

```python
import random
```

### Model Implementation <a id="model-implementation-3" name="model-implementation-3"></a>
The following code implements the Caser model. It consists of a vertical convolutional layer, a horizontal convolutional layer, and a full-connected layer.

<a id="seqrec-model-implementation" name="seqrec-model-implementation"></a>

```python
class Caser(nn.Module):
    def __init__(self, num_factors, num_users, num_items, L=5, d=16,
                 d_prime=4, drop_ratio=0.05):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.d_prime, self.d = d_prime, d
        # Vertical convolution layer
        self.conv_v = nn.Conv2d(1, d_prime, (L, 1))
        # Horizontal convolution layer
        h = [i + 1 for i in range(L)]
        self.conv_h = nn.ModuleList(
            [nn.Conv2d(1, d, (i, num_factors)) for i in h])
        self.max_pool = nn.ModuleList(
            [nn.MaxPool1d(L - i + 1) for i in h])
        # Fully connected layer
        self.fc1_dim_v, self.fc1_dim_h = d_prime * num_factors, d * len(h)
        self.fc = nn.Sequential(
            nn.Linear(d_prime * num_factors + d * L, num_factors),
            nn.ReLU())
        self.Q_prime = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(drop_ratio)

    def forward(self, user_id, seq, item_id):
        item_embs = self.Q(seq).unsqueeze(1)
        user_emb = self.P(user_id)
        out, out_h, out_v, out_hs = None, None, None, []
        if self.d_prime:
            out_v = self.conv_v(item_embs)
            out_v = out_v.reshape(out_v.shape[0], self.fc1_dim_v)
        if self.d:
            for conv, maxp in zip(self.conv_h, self.max_pool):
                conv_out = torch.relu(conv(item_embs)).squeeze(3)
                t = maxp(conv_out)
                pool_out = t.squeeze(2)
                out_hs.append(pool_out)
            out_h = torch.cat(out_hs, dim=1)
        out = torch.cat([out_v, out_h], dim=1)
        z = self.fc(self.dropout(out))
        x = torch.cat([z, user_emb], dim=1)
        # batch_size is 4096 here, so bare squeeze (collapsing all singleton
        # axes) is safe and produces matched shapes for the positive
        # (item_id shape (B,1)) and negative (item_id shape (B,)) paths.
        q_prime_i = self.Q_prime(item_id).squeeze()
        b = self.b(item_id).squeeze()
        res = (x * q_prime_i).sum(1) + b
        return res
```

### Sequential Dataset with Negative Sampling <a id="sequential-dataset-with-negative-sampling" name="sequential-dataset-with-negative-sampling"></a>
`SeqDataset` converts each user's chronological history into next-item examples. With a window length $L$, an example contains the user identifier, $L$ consecutive items, and the item that followed them. The implementation reserves the final interaction for testing and forms training windows only from earlier events, preventing a future item from entering a training input. It also samples an unobserved item for each positive target to construct the pairwise loss.

As in the NeuMF experiment, the negative pool excludes the known held-out
positive. This avoids a contradictory sampled label but uses the evaluation
event's identity during training; the resulting numbers illustrate the model
and metric rather than a strict untouched-test protocol.

![With nine chronological interactions and $L=5$, the final item is reserved for testing. Sliding a length-five window over the first eight interactions produces three training inputs, each paired with its observed next item and a sampled unobserved item.](img/rec-seq-data.svg)

<a id="seqrec-sequential-dataset-with-negative-sampling" name="seqrec-sequential-dataset-with-negative-sampling"></a>

```python
class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items,
                 candidates, test_items=None):
        user_ids = torch.tensor(user_ids, dtype=torch.long)
        item_ids = torch.tensor(item_ids, dtype=torch.long)
        sort_idx = sorted(range(len(user_ids)),
                          key=lambda k: user_ids[k].item())
        sort_idx = torch.tensor(sort_idx, dtype=torch.long)
        u_ids, i_ids = user_ids[sort_idx], item_ids[sort_idx]
        temp, u_ids_np = {}, u_ids.numpy()
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This is a disclosed protocol shortcut; see the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}
        [temp.setdefault(u_ids_np[i], []).append(i)
         for i, _ in enumerate(u_ids_np)]
        temp = sorted(temp.items(), key=lambda x: x[0])
        u_ids = torch.tensor([i[0] for i in temp], dtype=torch.long)
        idx = torch.tensor([i[1][0] for i in temp], dtype=torch.long)
        self.ns = ns = int(sum([c - L if c >= L + 1 else 1 for c
                                in [len(i[1]) for i in temp]]))
        self.seq_items = torch.zeros(ns, L, dtype=torch.long)
        self.seq_users = torch.zeros(ns, dtype=torch.long)
        self.seq_tgt = torch.zeros(ns, 1, dtype=torch.long)
        self.test_seq = torch.zeros(num_users, L, dtype=torch.long)
        test_users, _uid = torch.empty(num_users), None
        for i, (uid, i_seq) in enumerate(self._seq(u_ids, i_ids, idx, L + 1)):
            if uid != _uid:
                self.test_seq[uid][:] = i_seq[-L:]
                test_users[uid], _uid = uid, uid
            self.seq_tgt[i][:] = i_seq[-1:]
            self.seq_items[i][:], self.seq_users[i] = i_seq[:L], uid

    def _win(self, tensor, window_size, step_size=1):
        if len(tensor) - window_size >= 0:
            for i in range(len(tensor), 0, - step_size):
                if i - window_size >= 0:
                    yield tensor[i - window_size:i]
                else:
                    break
        else:
            yield tensor

    def _seq(self, u_ids, i_ids, idx, max_len):
        for i in range(len(idx)):
            stop_idx = None if i >= len(idx) - 1 else int(idx[i + 1])
            for s in self._win(i_ids[int(idx[i]):stop_idx], max_len):
                yield (int(u_ids[i]), s)

    def __len__(self):
        return self.ns

    def __getitem__(self, idx):
        neg = self.neg_pool[int(self.seq_users[idx])]
        i = random.randint(0, len(neg) - 1)
        return (self.seq_users[idx], self.seq_items[idx], self.seq_tgt[idx],
                neg[i])
```

### Load the MovieLens 100K dataset <a id="load-the-movielens-100k-dataset" name="load-the-movielens-100k-dataset"></a>

Afterwards, we read and split the MovieLens 100K dataset in sequence-aware mode and load the training data with sequential dataloader implemented above.

<a id="seqrec-load-the-movielens-100k-dataset" name="seqrec-load-the-movielens-100k-dataset"></a>

```python
TARGET_NUM, L, batch_size = 1, 5, 4096
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_seq_data = SeqDataset(users_train, items_train, L, num_users,
                            num_items, candidates, test_items=test_iter)
train_iter = torch.utils.data.DataLoader(train_seq_data, batch_size,
                                         shuffle=True, drop_last=True,
                                         num_workers=d2l.get_dataloader_workers())
test_seq_iter = train_seq_data.test_seq
train_seq_data[0]
```

The training data structure is shown above. The first element is the user identity, the second is the list of the last five items this user liked, the third is the target item this user liked after those five, and the fourth is a randomly sampled negative item.

### Train the Model <a id="train-the-model" name="train-the-model"></a>
Now, let's train the model. We use the same setting as NeuMF, including learning rate, optimizer, and $k$, in the last section so that the results are comparable.

<a id="seqrec-train-the-model" name="seqrec-train-the-model"></a>

```python
devices = d2l.try_all_gpus()
net = Caser(10, num_users, num_items, L)
def _init(m):
    # Match MX's `init.Normal(0.01)` semantics: initialize weights *and*
    # biases, so biases don't keep their default uniform fan-in init.
    if hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 0, 0.01)
    if hasattr(m, 'bias') and m.bias is not None:
        nn.init.zeros_(m.bias)
net.apply(_init)
net = net.to(devices[0])
lr, num_epochs, wd, optimizer = 0.04, 8, 1e-5, 'adam'
loss = d2l.BPRLoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

# `evaluate_ranking` is the bottleneck — it scores every (user, item)
# pair that the user has not interacted with, so per-epoch evaluation
# dominates total runtime. Setting `eval_step=num_epochs` defers
# evaluation to the final epoch only, which keeps the cell well under
# an hour while still reporting hit-rate / AUC for the trained model.
d2l.train_ranking(net, train_iter, test_iter, loss, trainer,
                  test_seq_iter, num_users, num_items, num_epochs,
                  devices, d2l.evaluate_ranking, candidates,
                  eval_step=num_epochs)
```

### Summary <a id="summary-7" name="summary-7"></a>
* Sequence-aware recommendation predicts the next item from an ordered interaction history rather than an unordered user--item matrix.
* Caser combines convolutional features of the recent window with a user embedding for longer-term preference.

### Exercises <a id="exercises-7" name="exercises-7"></a>

1. Session-based recommendation (Hidasi et al., 2015)
   predicts the next item within an anonymous browsing session, without a
   user identifier. List the inputs of Caser that are unavailable in this
   setting, state what the score $\hat y\_{uit}$ reduces to without
   $\mathbf p\_u$, and describe a train/test split for session data that plays
   the role of the `seq-aware` mode.
1. Show that the vertical branch with one filter and the identity activation
   computes a weighted sum of the $L$ item embeddings, and that with equal
   filter weights it does not depend on the order of the window at all. To
   which reorderings of the window is the output of one horizontal filter of
   height 1 invariant? Then shuffle the $L$ items of every row of
   `test_seq_iter` and evaluate the trained model again. How much of its hit
   rate and AUC depends on the order within the window?
1. A first-order Markov baseline scores candidate $j$ for user $u$ by the
   number of times $j$ immediately follows $u$'s most recent training item in
   the chronological training sequences of all users. Implement it, evaluate
   it with `evaluate_ranking`, and compare its hit rate and AUC with those of
   Caser and of a ranking by item popularity.
1. Remove the horizontal branch, and separately the vertical branch. The
   input size of the fully connected layer must follow the active branches;
   the code as written fails with `d=0` or `d_prime=0`. Report the hit rate
   and AUC of the full model and of the two ablations. Is the difference
   between them larger than the change you observe when you retrain the full
   model with a different random seed?
1. Train Caser with $L\in\\{1, 3, 5, 10\\}$. With $L=1$ the window holds only
   the previous item, so the model is a first-order Markov model plus a user
   embedding. Report the hit rate, the AUC, and the number of training
   windows `len(train_seq_data)` for each $L$, and explain why a change in
   accuracy with $L$ cannot be attributed to the history length alone.

[Discussions](https://d2l.discourse.group/t/404)

## Feature-Rich Recommender Systems <a id="feature-rich-recommender-systems" name="feature-rich-recommender-systems"></a>

In click-through-rate (CTR) prediction, one example is an impression: an item was displayed to a user in a particular context. Its input $\mathbf{x}$ contains user, item, and context features, and its label $y\in\\{0,1\\}$ records whether the impression produced a click. A model outputs a logit $s(\mathbf{x})$ or probability $\hat p(\mathbf{x})=\sigma(s(\mathbf{x}))$ and is commonly trained with binary log loss. Unlike interaction-only collaborative filtering, this formulation can use item attributes, device type, time, and other features that may support predictions when a user--item history is sparse (McMahan et al., 2013).

For a collection of impressions, the empirical click-through rate is

$$ \textrm{CTR} = \frac{\\#\textrm{Clicks}} {\\#\textrm{Impressions}} \times 100 \\% .$$

This aggregate rate is not itself a measure of model quality: it also changes with the population, candidate-selection policy, and display position. The prediction task is to estimate a conditional probability for each impression. Evaluation should therefore use a proper scoring rule such as held-out log loss, and any train/test split should respect the time or policy shift the model is expected to face.

<a id="ctr-feature-rich-recommender-systems" name="ctr-feature-rich-recommender-systems"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="ctr-feature-rich-recommender-systems-1" name="ctr-feature-rich-recommender-systems-1"></a>

```python
import os
from collections import defaultdict
```

### An Online Advertising Dataset <a id="an-online-advertising-dataset" name="an-online-advertising-dataset"></a>

The anonymous advertising dataset contains a binary click label followed by 34 categorical fields. The undisclosed fields may encode quantities such as an advertisement, site, application, device, time bucket, or user group; because their semantics are hidden, the experiment can test feature-interaction models but cannot support a substantive interpretation of individual coefficients. Each categorical value is mapped to an integer index within its field, with an additional index reserved for rare or unseen values.

The following code downloads the dataset from our server and saves it into the local data folder.

<a id="ctr-an-online-advertising-dataset" name="ctr-an-online-advertising-dataset"></a>

```python
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

There are a training set and a test set, consisting of 15000 and 3000 samples/lines, respectively.

### Dataset Wrapper <a id="dataset-wrapper" name="dataset-wrapper"></a>

For the convenience of data loading, we implement a `CTRDataset` which loads the advertising dataset from the CSV file and can be used by a standard data loader.

<a id="ctr-dataset-wrapper-1" name="ctr-dataset-wrapper-1"></a>

```python
#@save
class CTRDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = torch.zeros(self.NUM_FEATS, dtype=torch.long)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                instance['y'] = [float(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(sorted(feat_values))}
                                for i, feat_values in feat_mapper.items()}
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = torch.tensor(
            (0, *torch.cumsum(self.field_dims, dim=0).numpy()[:-1]))

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        feat = torch.tensor([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                             for i, v in enumerate(self.data[idx]['x'])])
        return feat + self.offsets, torch.tensor(self.data[idx]['y'])
```

The following example loads the training data and print out the first record.

<a id="ctr-dataset-wrapper-2" name="ctr-dataset-wrapper-2"></a>

```python
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

The encoded example contains one integer index per categorical field and a binary label; it does not materialize the corresponding high-dimensional one-hot vector. The wrapper can be adapted to other field-based datasets, but datasets with continuous variables require a separate numerical preprocessing path rather than categorical vocabulary lookup.

### Summary <a id="summary-8" name="summary-8"></a>
* CTR prediction is binary probabilistic prediction conditional on an observed impression and its user, item, and context features.
* Field-wise categorical indices permit sparse inputs to share compact embedding tables; aggregate CTR should not be confused with a model-evaluation metric.

### Exercises <a id="exercises-8" name="exercises-8"></a>

1. Compute the click rate of the training and of the test set. Report the
   accuracy and the log loss on the test set of the predictor that outputs
   the training click rate for every impression. These are the values that a
   CTR model trained on this data has to beat.
1. Click rates in advertising logs are typically a few percent. Suppose this
   dataset came from a log with a click rate of 2% by keeping every click and
   a fraction $r$ of the non-clicks. Find $r$ from the click rate of the
   previous problem. Show that a model calibrated on the subsampled data
   predicts $q=p/(p+r(1-p))$, where $p$ is the click probability under the
   original log, and that recovering $p$ amounts to adding $\ln r$ to the
   model's logit.
1. Build the vocabulary with `min_threshold` equal to 1, 4 (the default),
   and 16. For each, report the number of embedding rows `sum(field_dims)`
   and the fraction of test feature values that fall back to their field's
   default index. Which fields does the threshold affect most?
1. Instead of a vocabulary, a model can hash each (field, value) pair to one
   of $B$ rows of a shared table. Show that hashing $n$ distinct pairs
   uniformly occupies $B\big(1-(1-1/B)^n\big)$ rows in expectation, so that
   about $n-B(1-e^{-n/B})$ pairs land in a row that another pair already
   occupies. Count $n$ for
   the training set and evaluate this for $B=2^{14}$ and $B=2^{18}$. What does
   hashing change for a feature value that first appears after training?
1. Extend `CTRDataset` with an explicit path for continuous fields. How will
   you fit normalization or bin boundaries without leaking information from
   the test set?

[Discussions](https://d2l.discourse.group/t/405)

## Factorization Machines <a id="factorization-machines" name="factorization-machines"></a>

A linear model assigns a separate weight to every feature but cannot change the contribution of one feature according to another. Explicitly assigning a parameter to every feature pair is usually infeasible for sparse, high-dimensional inputs. A second-order factorization machine (FM) (Rendle, 2010) gives each feature a $k$-dimensional vector and uses vector inner products as pairwise coefficients. This low-rank parameterization shares statistical strength across pairs and admits a computation linear in the number of active features.

### 2-Way Factorization Machines <a id="2-way-factorization-machines" name="2-way-factorization-machines"></a>

For an input $\mathbf{x}\in\mathbb{R}^d$, a second-order FM has score

$$
\hat{y}(\mathbf{x}) = w\_0 + \sum\_{i=1}^d w\_i x\_i + \sum\_{i=1}^d\sum\_{j=i+1}^d \langle\mathbf{v}\_i, \mathbf{v}\_j\rangle x\_i x\_j.
$$

Here $w\_0\in\mathbb{R}$ is an intercept, $\mathbf{w}\in\mathbb{R}^d$ contains the linear coefficients, and the rows $\mathbf{v}\_i\in\mathbb{R}^k$ of $\mathbf{V}\in\mathbb{R}^{d\times k}$ determine the pairwise coefficients. The coefficient for $x\_ix\_j$ is not free: it must equal $\langle\mathbf{v}\_i,\mathbf{v}\_j\rangle$. For one-hot user and item features, this pairwise term contains the matrix-factorization score as a special case. Higher-order FMs require additional parameterizations; they do not follow from the second-order equation merely by increasing $k$.

### An Efficient Optimization Criterion <a id="an-efficient-optimization-criterion" name="an-efficient-optimization-criterion"></a>

Directly summing all feature pairs costs $O(kd^2)$ for a dense input. For latent coordinate $l$, expand $(\sum\_i v\_{i,l}x\_i)^2$: its cross terms count every unordered pair twice, while $\sum\_i v\_{i,l}^2x\_i^2$ contains the diagonal terms. Subtracting the diagonal and dividing by two gives

$$
\begin{aligned}
&\sum\_{i=1}^d \sum\_{j=i+1}^d \langle\mathbf{v}\_i, \mathbf{v}\_j\rangle x\_i x\_j \\
 &= \frac{1}{2} \sum\_{i=1}^d \sum\_{j=1}^d\langle\mathbf{v}\_i, \mathbf{v}\_j\rangle x\_i x\_j - \frac{1}{2}\sum\_{i=1}^d \langle\mathbf{v}\_i, \mathbf{v}\_i\rangle x\_i x\_i \\
 &= \frac{1}{2} \big (\sum\_{i=1}^d \sum\_{j=1}^d \sum\_{l=1}^k\mathbf{v}\_{i, l} \mathbf{v}\_{j, l} x\_i x\_j - \sum\_{i=1}^d \sum\_{l=1}^k \mathbf{v}\_{i, l} \mathbf{v}\_{i, l} x\_i x\_i \big)\\
 &=  \frac{1}{2} \sum\_{l=1}^k \big ((\sum\_{i=1}^d \mathbf{v}\_{i, l} x\_i) (\sum\_{j=1}^d \mathbf{v}\_{j, l}x\_j) - \sum\_{i=1}^d \mathbf{v}\_{i, l}^2 x\_i^2 \big ) \\
 &= \frac{1}{2} \sum\_{l=1}^k \big ((\sum\_{i=1}^d \mathbf{v}\_{i, l} x\_i)^2 - \sum\_{i=1}^d \mathbf{v}\_{i, l}^2 x\_i^2 \big )
 \end{aligned}
$$

The two inner sums can be accumulated in one pass. The cost is therefore $O(kd)$ for a dense vector and $O(k\\,\mathrm{nnz}(\mathbf{x}))$ when only nonzero entries are visited.

To learn the FM model, we can use the MSE loss for regression task, the cross-entropy loss for classification tasks, and the BPR loss for ranking task. Standard optimizers such as stochastic gradient descent and Adam are viable for optimization.

<a id="fm-an-efficient-optimization-criterion" name="fm-an-efficient-optimization-criterion"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="fm-an-efficient-optimization-criterion-1" name="fm-an-efficient-optimization-criterion-1"></a>

```python
import os
```

### Model Implementation <a id="model-implementation-4" name="model-implementation-4"></a>
The implementation computes the linear term and the square-of-sum identity separately. It returns logits; a loss that combines the sigmoid and binary cross-entropy avoids explicitly taking logarithms of probabilities near zero or one.

In PyTorch this loss is `BCEWithLogitsLoss`.

<a id="fm-model-implementation" name="fm-model-implementation"></a>

```python
class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)

    def forward(self, x):
        square_of_sum = self.embedding(x).sum(dim=1) ** 2
        sum_of_square = (self.embedding(x) ** 2).sum(dim=1)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)
        return x
```

### Load the Advertising Dataset <a id="load-the-advertising-dataset" name="load-the-advertising-dataset"></a>
We use the CTR data wrapper from the last section to load the online advertising dataset.

<a id="fm-load-the-advertising-dataset" name="fm-load-the-advertising-dataset"></a>

```python
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

### Train the Model <a id="train-the-model-2" name="train-the-model-2"></a>
Afterwards, we train the model. The learning rate is set to 0.02 and the embedding size is set to 20 by default. The `Adam` optimizer and the loss that combines the sigmoid and binary cross-entropy are used for model training.

<a id="fm-train-the-model" name="fm-train-the-model"></a>

```python
devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.02, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

### Summary <a id="summary-9" name="summary-9"></a>

* A second-order FM parameterizes every pair coefficient as an inner product of feature vectors, sharing parameters across sparse feature pairs.
* Its pairwise score costs $O(k\\,\mathrm{nnz}(\mathbf{x}))$ using the square-of-sum identity.

### Exercises <a id="exercises-9" name="exercises-9"></a>

1. For an input with a one-hot user field and a one-hot item field, show that
   the FM score is $w\_0+w\_u+w\_i+\langle\mathbf v\_u,\mathbf v\_i\rangle$, matrix
   factorization with biases and a global offset. Add a third one-hot field
   for the hour of the day, write out the pairwise terms, and count the
   parameters of the FM with $k=20$ for field sizes 943, 1,682, and 24. Compare
   with a model that has a free weight for every pair of features from
   different fields.
1. Show that the derivative of the pairwise term with respect to $v\_{i,l}$ is
   $x\_i\sum\_j v\_{j,l}x\_j-v\_{i,l}x\_i^2$. Explain how the sums computed in the
   forward pass give the gradient for all $k\\,\mathrm{nnz}(\mathbf x)$ active
   embedding coordinates in $O(k\\,\mathrm{nnz}(\mathbf x))$ time.
1. `train_ch13` reports accuracy only. Record the training and test log loss
   after every epoch and find the epoch at which the test log loss is lowest.
   Then train with $k\in\\{2, 8, 20\\}$ and a model without the pairwise term,
   which is logistic regression on the same features, and report the lowest
   test log loss of each. How much does the pairwise term improve on logistic
   regression on this dataset?
1. Encode MovieLens 100K as two fields, user and item, with the offset scheme
   of `CTRDataset`, train `FM` with the squared loss on the `seq-aware` split,
   and compare its test RMSE with that of `MF` on the same split. Use the
   first problem to explain why the two values should be close. Which
   additional field derived from the MovieLens data could make them differ?
1. Show that no second-order FM, for any $k$, represents the three-way
   interaction $x\_1x\_2x\_3$ of three binary features exactly on all eight
   inputs. A third-order term
   $\sum\_{i\lt j\lt l}\sum\_{f=1}^k v\_{i,f}v\_{j,f}v\_{l,f}\\,x\_ix\_jx\_l$ fixes this.
   Using the identity $e\_3=(p\_1^3-3p\_1p\_2+2p\_3)/6$ for the third elementary
   symmetric polynomial of numbers $a\_1,\ldots,a\_d$, where
   $p\_m=\sum\_i a\_i^m$, compute this term in $O(k\\,\mathrm{nnz}(\mathbf x))$
   time.

[Discussions](https://d2l.discourse.group/t/406)

## Deep Factorization Machines <a id="deep-factorization-machines" name="deep-factorization-machines"></a>

A second-order factorization machine assigns a structured coefficient to each feature pair, but its score contains no interaction involving three or more feature values at once. An MLP applied to all field embeddings can represent such joint dependence, although it does not preserve the FM's explicit pairwise term. DeepFM (Guo et al., 2017) combines these two inductive biases and shares the embedding table between them.

The distinction is architectural, not a guarantee that one branch learns only “low-order” effects and the other only “high-order” effects. Their learned roles depend on the data, regularization, and optimization.

### Model Architectures <a id="model-architectures-2" name="model-architectures-2"></a>

Suppose an example contains one categorical value from each of $f$ fields. A shared lookup table maps those values to embeddings $\mathbf{e}\_1,\ldots,\mathbf{e}\_f\in\mathbb{R}^k$. The FM branch uses the embeddings in its pairwise inner products. In parallel, the deep branch concatenates them:

$$\mathbf{z}^{(0)}=[\mathbf{e}\_1;\mathbf{e}\_2;\cdots;\mathbf{e}\_f]\in\mathbb{R}^{fk}.$$

$$
\mathbf{z}^{(\ell)}=\alpha\_\ell\\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=1,\ldots,L.
$$

Let $s\_{\mathrm{FM}}$ be the FM logit and $s\_{\mathrm{DNN}}=\mathbf{a}^\top\mathbf{z}^{(L)}+b$ the deep-branch logit. Their sum determines the click probability:

$$
\hat p(y=1\mid\mathbf{x})=\sigma(s\_{\mathrm{FM}}+s\_{\mathrm{DNN}}).
$$

![DeepFM uses one field-embedding table in two branches. The FM branch computes linear and pairwise terms; the MLP branch transforms the concatenated embeddings. Adding their logits before the sigmoid produces the click probability.](img/rec-deepfm.svg)

DeepFM is one of several ways to combine explicit interaction terms with learned nonlinear features; another applies nonlinear layers directly to interaction features (He & Chua, 2017).

<a id="deepfm-model-architectures" name="deepfm-model-architectures"></a>

```python
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

<a id="deepfm-model-architectures-1" name="deepfm-model-architectures-1"></a>

```python
import os
```

### Implementation of DeepFM <a id="implementation-of-deepfm" name="implementation-of-deepfm"></a>
The implementation of DeepFM is similar to that of FM. We keep the FM part unchanged and use an MLP block with `relu` as the activation function. Dropout is also used to regularize the model. The number of neurons of the MLP can be adjusted with the `mlp_dims` hyperparameter.

<a id="deepfm-implementation-of-deepfm" name="deepfm-implementation-of-deepfm"></a>

```python
class DeepFM(nn.Module):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        mlp_layers = []
        for dim in mlp_dims:
            mlp_layers.append(nn.Linear(input_dim, dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(p=drop_rate))
            input_dim = dim
        mlp_layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = embed_x.sum(dim=1) ** 2
        sum_of_square = (embed_x ** 2).sum(dim=1)
        inputs = embed_x.reshape(-1, self.embed_output_dim)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True) \
            + self.mlp(inputs)
        return x
```

### Training and Evaluating the Model <a id="training-and-evaluating-the-model-4" name="training-and-evaluating-the-model-4"></a>
The data loading process is the same as that of FM. We set the MLP component of DeepFM to a three-layered dense network with a pyramid structure (30-20-10). All other hyperparameters remain the same as FM.

<a id="deepfm-training-and-evaluating-the-model" name="deepfm-training-and-evaluating-the-model"></a>

```python
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.01, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

On this particular split and optimization setting, the plotted DeepFM run reaches a lower loss sooner than the FM run. This is an illustrative comparison, not evidence that DeepFM dominates FM across datasets or matched hyperparameter searches.

### Summary <a id="summary-10" name="summary-10"></a>

* DeepFM adds the logits of an FM branch and an MLP branch that share field embeddings.
* The FM supplies explicit pairwise terms; the MLP permits joint nonlinear dependence among all embedded fields.

### Exercises <a id="exercises-10" name="exercises-10"></a>

1. Write the FM pairwise term
   $\sum\_{a\lt b}\langle\mathbf e\_a,\mathbf e\_b\rangle$ as a quadratic form
   $\mathbf z^{(0)\top}\mathbf A\\,\mathbf z^{(0)}$ in the concatenated
   embeddings and give $\mathbf A$. A ReLU MLP computes a piecewise linear
   function of $\mathbf z^{(0)}$. Show that the largest error of any such
   function as an approximation of the pairwise term on the ball of radius
   $\rho$ grows at least proportionally to $\rho^2$ as $\rho\to\infty$. What
   does this suggest about adding the explicit FM term to the MLP?
1. The `FM` run of the previous section uses $k=20$ and a learning rate of
   0.02, while the DeepFM run uses $k=10$ and 0.01. Rerun both with $k=10$ and
   a learning rate of 0.01, and add a third model that keeps the linear term
   and the MLP but drops the pairwise term. Report the lowest test log loss of
   each across epochs. Does the comparison stated after the training run hold
   when the settings match?
1. DeepFM feeds the same embeddings to both branches, while NeuMF gives its
   two branches separate tables. Modify `DeepFM` so that the MLP has its own
   embedding table, and report the number of parameters and the lowest test
   log loss of both versions with the settings above. What does sharing the
   table constrain?
1. An embedding row of a feature value that occurs in $n$ training
   impressions receives a gradient from the data only in minibatches that
   contain one of them, while every weight of the MLP receives one in every
   minibatch. With 15,000 training impressions, batches of 2,048, and
   incomplete final batches dropped, compute the expected number of minibatches per epoch
   that update the row of a value with $n=4$, the default `min_threshold`.
   How does the default row of each field, which collects all rare values,
   differ? Which of the two kinds of parameters benefits more from Adam's
   per-coordinate step size?
1. Train DeepFM with `mlp_dims` set to `[30, 20, 10]`, `[100, 100]`, and
   `[400, 400, 400]`, the setting of (Guo et al., 2017). For each,
   report the number of MLP parameters and the training and lowest test log
   loss. Which setting overfits the 15,000 training impressions, and does a
   dropout rate of 0.5 change the answer?

[Discussions](https://d2l.discourse.group/t/407)
